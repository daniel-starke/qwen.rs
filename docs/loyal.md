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
- **A token reads all weights**; 8 positions in one call take only 10 to 15 % longer than one, which is why drafts pay so much here. More than 8 take another 40 %, as the products are then bound by their arithmetic.

What was measured on the way to these kernels is in [optimizations.md](optimizations.md) (marked Loyal).

## Accuracy

Mean KL divergence and top-1 agreement of the engine with a float forward of the same file (gate: 0.03 and 94 % on code):

| | Code | Chat | Multilingual |
|---|---|---|---|
| prefill | 0.00040, 99.2 % | 0.00030, 99.4 % | 0.00072, 98.5 % |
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
- **Drafts change the speed, not the text**: output is the same byte for byte with and without them, greedy and sampled with a seed.
- **The drafts are a tree**, as the 27B's ([qwen38-27b.md](qwen38-27b.md) "Drafts"), of 7 at most with `profiles/loyal-6gb.profile`: a tree of 8 positions takes 3 % longer than a text of 8, one of 16 40 % longer.

Drafts of a block that are the text's next tokens:

| | Code | Chat | Multilingual |
|---|---|---|---|
| one text of 7 | 2.87 | 2.38 | 0.73 |
| **tree of 7** | **3.08** | **2.70** | **0.99** |
| tree of 15 | 3.52 | 3.10 | 1.16 |
| one text of 7, the 27B's float model | 3.26 | 2.46 | 0.85 |

Along fixed texts of 3000 tokens, decode is 8 to 12 % faster with trees than with one text of 7. Where most of the text is copied from the context, they gain nothing.

## Speed

On the RTX 5070 Ti, beside a desktop, with the drafter loaded; prefill of a prompt that long, from 32000 on of 1024 tokens at that depth:

| Tokens before | Prefill, tokens/s | A token without drafts | 8 positions |
|---|---|---|---|
| 1024 | 3850 | 11.2 ms | 13.1 ms |
| 4096 | 3800 | 11.4 ms | 13.1 ms |
| 16384 | 3570 | 12.3 ms | 15.6 ms |
| 32000 | 3040 | 12.7 ms | 17.9 ms |
| 64000 | 2480 | 14.6 ms | 22.5 ms |
| 131072 | 1790 | 19.1 ms | 33.6 ms |
| 262100, those of 229376 in VRAM | 326 | 62.0 ms | 87.2 ms |

Greedy decode after short prompts, 600 tokens, tokens/s and tokens/J (processor included):

| | DFlash2 | Context drafts only | No drafts |
|---|---|---|---|
| change a given file | 285, 0.98 | 163, 0.53 | 93, 0.30 |
| write a module | 340, 1.16 | 101, 0.33 | 93, 0.31 |
| prose | 209, 0.72 | 97, 0.32 | 93, 0.30 |

- **How fast a file is changed depends on how much of it is copied**: another greedy answer to the same prompt, with longer copied parts, came at 430 tokens/s.
- **In an agent's conversation**, sampled: 232 tokens/s without thinking and 241 with it after 3900 tokens, 296 and 211 after 16000, 307 and 236 after 31000, by the text.
- **Energy of the prefill**: 10.9 tokens/J for a prompt of 19090 tokens, at 3570 tokens/s.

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
    layers 256 | engine 1024 | engine 1 | state | lost | drafts 512 | taken | trees 7,15 | along 200,3000 | depth 100000,262100
QWEN_KV_VRAM_MAX=8192 ... pages 14000,21000       # keys and values in RAM, as beyond what VRAM holds
```
