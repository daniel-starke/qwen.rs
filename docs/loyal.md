# Loyal-6GB on the discrete GPU

[`LoyalAI/loyal-6gb`](https://huggingface.co/LoyalAI/loyal-6gb) is Qwen3.8-27B trained further to weights of -1, 0 and +1. `qcli` runs its GGUF
as downloaded, without a build, on the engine of the 27B ([qwen38-27b.md](qwen38-27b.md)). This file has what is this model's own.

```
qcli loyal-6gb.gguf --dflash 27-card/dflash.safetensors --serve 8080 --ctx 262144
```

**State:** `--generate`, `--interactive` and `--serve` with tools, both APIs, the prefix cache, drafts and contexts of up to 262144 tokens.
Text only: the file has no vision tower. It is the only GGUF that `qcli` reads; another one is refused with the reason.

## The file

| Tensors | Type | Size |
|---|---|---|
| 400 matrices of the 64 layers | TQ1_0: ternary, an f16 scale per row and 256 columns | 5.13 GB |
| output head | Q3_K | 0.55 GB |
| token embeddings | Q2_K | 0.42 GB |
| norms, convolutions, the delta-nets' two small projections | f32, f16 | |

- Sizes, layers, tokenizer and chat template are the 27B's. There is no MTP layer, although `block_count` counts one.
- **The ternary matrices are stored for a transformed input**: their input goes through a Hadamard transform in blocks of 1024 and then a sign per
  column. The loader multiplies the signs into the weights, which stay ternary, so only the transform is left at run time.
- The rows of the delta-nets' value heads are in llama.cpp's order; the loader puts them back into the checkpoint's.
- `cardbuild::loyal::Map` checks every tensor's name, shape and type, and the transform's keys, before anything is loaded.

## Engine

- **Loading** takes 1.3 s from the file cache. The GPU itself reorders the ternary matrices and the head for its kernels, weight for weight, one layer at a time.
- **Weights in VRAM**: five trits a byte, in the order in which the GPU's cooperative matrices take them. The output head stays exact in 3 bits.
  The embeddings stay in RAM and are decoded when they are looked up.
- **Inputs are int8** with a scale per row after the transform, the head's with one per 256 values.
- **A token reads all weights**; 8 positions in one call take only 10 to 15 % longer than one, which is why drafts pay so much here.

What was measured on the way to these kernels is in [optimizations.md](optimizations.md) (marked Loyal).

## Accuracy

Mean KL divergence and top-1 agreement of the engine with a float forward of the same file (gate: 0.03 and 94 % on code):

| | Code | Chat | Multilingual |
|---|---|---|---|
| prefill | 0.00039, 99.4 % | 0.00029, 99.3 % | 0.00074, 98.6 % |
| decode | 0.00041, 99.1 % | | |

Each layer alone is at most 0.025 off, where 0.15 is the limit.

**It is another model than the 27B.** The float forward of this file against the 27B's in BF16:

| | Code | Chat | Multilingual |
|---|---|---|---|
| KL divergence, same first choice | 0.32, 83.6 % | 0.72, 77.5 % | 0.82, 67.4 % |
| loss on the next token, Loyal-6GB / 27B | 0.96 / 0.68 | 1.18 / 2.07 | 2.54 / 2.32 |

## Drafts

- **The 27B's DFlash2 drafter fits**: it reads the hidden states of five layers, and those of this model are close enough. `--dflash FILE` names the
  `dflash.safetensors` of a 27B build ([qwen38-27b.md](qwen38-27b.md) "Build"); without the flag it is taken from beside the GGUF, if it is there.
- **Text that repeats the context** is drafted from there, with or without the drafter.
- **Drafts change the speed, not the text**: greedy output is the same byte for byte with and without them.

Drafts of a block of 7 that are the text's next tokens:

| | Code | Chat | Multilingual |
|---|---|---|---|
| Loyal-6GB | 2.87 | 2.38 | 0.73 |
| the 27B's float model | 3.26 | 2.46 | 0.85 |

## Speed

On the RTX 5070 Ti, beside a desktop, with the drafter loaded; prefill from the depth of the row before:

| Tokens before | Prefill, tokens/s | A token without drafts | 8 positions |
|---|---|---|---|
| 1024 | 3310 | 11.2 ms | 13.1 ms |
| 4096 | 3100 | 11.3 ms | 13.1 ms |
| 16384 | 2560 | 12.3 ms | 15.6 ms |
| 32000 | 1840 | 13.1 ms | 17.9 ms |
| 64000 | 1240 | 15.5 ms | 22.5 ms |
| 131072 | 750 | 20.0 ms | 33.6 ms |
| 262100, those of 233472 in VRAM | 290 | 68.4 ms | 87.2 ms |

Greedy decode after short prompts, 600 tokens, tokens/s and tokens/J (processor included):

| | DFlash2 | Context drafts only | No drafts |
|---|---|---|---|
| change a given file | 427, 1.5 | 310, 1.0 | 91, 0.29 |
| write a module | 291, 1.0 | 96, 0.32 | 91, 0.30 |
| prose | 185, 0.65 | 93, 0.31 | 91, 0.30 |

- **In an agent's conversation** of 6800 tokens: 356 tokens/s without thinking, 192 with it; at 3800 tokens 200 and 182.
- **Energy of the prefill**: 8.2 tokens/J for a prompt of 19035 tokens, at 2580 tokens/s.

## Memory

| Part | GiB of VRAM |
|---|---|
| weights, output head, states, work buffers | 6.1 |
| DFlash2 | 0.9 |
| keys and values, int8 | 1.0 per 32768 positions |

Beside a usual desktop all 262144 positions fit in VRAM without the drafter and about 233000 with it; the rest goes to RAM, as with the 27B.
A state for the prefix cache is 311 MB with 3220 positions. After the loss of the device the engine goes on in 2.4 s.

## Sampling

The model card asks for a presence penalty of 1.5 in conversations with tools, with temperature 1.0, top-p 0.95 and top-k 20.
`profiles/loyal-6gb.profile` sets that; copy it beside the GGUF as `loyal-6gb.profile`. Without it thinking requests have no presence penalty.
If the model changes names, ids or code that it has to repeat, lower it.

## Checks

```
nbcheck loyal-ref loyal-6gb.gguf REF long=IDS.txt chat=IDS.txt,SCORED.txt      # the float forward's reference points
nbcheck loyal-check loyal-6gb.gguf REF long,chat,multi long                    # int8 inputs, simulated
cargo run --release -p chat --features vulkan --example q35check -- loyal-6gb.gguf REF TEXT \
    layers 256 | engine 1024 | engine 1 | state | lost | drafts 512 | taken | pages 50000,75000 | depth 100000,262100
```
