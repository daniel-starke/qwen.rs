# Muse-Glimmer-1.5-30B on the discrete GPU

[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is a dense model with a vision tower and a context of
1048576 tokens. It runs on the engine of Qwen3.8-27B ([qwen38-27b.md](qwen38-27b.md)), with kernels of its own where its layers differ. This file has what is this model's own.

```
qcli BF16_DIR --card-build OUT --card-drafter DFLASH2_DIR
qcli OUT/model.card --serve 8080 --ctx 262144
```

**State:** `--generate`, `--interactive` and `--serve` with tools, both APIs, the prefix cache, images, drafts and contexts of up to 1048576 tokens.
It passes the accuracy gate on code. No video.

## The model

| | |
|---|---|
| layers (3 with a window, then 1 that sees all positions) | 52 (39 + 13) |
| hidden size, feed-forward width | 6656, 19968 |
| attention heads, query / key-value | 32 / 2 x 128 |
| window | 2048 positions, the own one included |
| rotary embedding | base 500000, in the layers with a window only |
| trained context | 1048576 |
| vocabulary | 202048, output head of its own |

- A layer has norms before **and** behind its attention and its feed-forward part. The attention's result is multiplied by a gate, the sigmoid of a matrix of its own.
- The token embeddings pass a norm without weights. The drafter takes them without it.
- The logits are scaled and limited to 20 by a tanh. That keeps their order and changes their probabilities.
- There is no MTP layer; drafts come from a separate DFlash2 drafter.

The build, the reference points and the engine take the sizes from the checkpoint's `config.json` (`cardbuild::muse::Dims`). A checkpoint of other sizes than the kernels
take is refused with the entry and its value before any work.

## Float model and reference points

The float model runs on the GPU (`cardbuild::muse::float`), one layer at a time from the BF16 checkpoint. It agrees with `transformers` 5.26 on 250 and on 2938 tokens: hidden states
within 9e-4, KL divergence 0, the same top choice at every position. On 12589 tokens KL is 3e-6 if `transformers` computes its rotary angles in f64 too; its own in f32 are 1e-3 off at
position 12000.

Texts: `long` (code, 2938 tokens), `deep` (code, 29934), `chat` (14 conversations, 6483 of 9902 positions scored), `multi` (33 conversations in many languages, 6715 of 12589), `short` (250)
and `image` (a conversation with four images, 3196, of which 200 are scored).

```
nbcheck muse-ref BF16_DIR REF long=IDS.txt chat=IDS.txt,SCORED.txt      # the reference points
python crates/npu/scripts/muse_ref.py BF16_DIR IDS.txt DIR [--angles64] # transformers
nbcheck muse-tf REF long DIR                                            # one against the other
```

(`nbcheck` is `cargo run --release -p cardbuild --features vulkan --example nbcheck --`.)

## Format

**Every matrix is in the trellis code ([qwen4.md](qwen4.md) "Quantization") with 4 bits a weight, but the attention's keys and values, which have 8.** The inputs of all products are int8 with a scale per row,
behind a Hadamard transform in blocks of 512.

Mean KL divergence and top-1 agreement with BF16, simulated, beside the NVFP4 weights that the model's makers trained for:

| Format | Weights | Code | Chat | Multilingual |
|---|---|---|---|---|
| 4 bits | 12.34 GiB | 0.0062, 97.6 % | 0.0841, 93.3 % | 0.1212, 90.1 % |
| **4 bits, keys and values 8** | **12.43 GiB** | **0.0053, 97.5 %** | **0.0769, 93.8 %** | **0.1166, 90.0 %** |
| the output head 8 too | 13.05 GiB | 0.0051, 97.8 % | 0.0762, 93.9 % | 0.1150, 90.4 % |
| NVFP4, float inputs | 13.89 GiB | 0.0134, 96.6 % | 0.1766, 89.7 % | 0.2219, 85.5 % |
| NVFP4 with the inputs it was trained with | 13.89 GiB | 0.0192, 95.8 % | 0.1930, 88.3 % | 0.2728, 83.6 % |

- **Less than half of NVFP4's KL on every text, in 1.5 GiB less**, which is what the drafter needs.
- **Chat loses more than on the 27B (0.02) in every format**, and no single kind of matrix or quarter of the layers makes it: one of them in 8 bits still gives 0.062 to 0.082. 1 % of the
  positions carry half of the KL. Differences below about 0.01 mean nothing there.

## Build

```
qcli BF16_DIR --card-build OUT [--card-drafter DFLASH2_DIR] [--card-steps emb,weights,vis,sets]
```

It takes about 9 minutes from a fast drive: 6.3 s a layer, of which 3.5 s are the encoder and 2.4 s the calibration's forward pass, 9 s for the output head, and
2 minutes for the drafter. Everything is computed on the GPU, which needs 8 GB of free VRAM for it; the next layer is read and the last one written meanwhile.

| File | Content | Size |
|---|---|---|
| `layer-NN.safetensors` | a layer: its matrices and the factors of its norms | 11.8 GiB, all |
| `head.safetensors` | final norm, output head | 0.63 GiB |
| `dflash.safetensors` | the DFlash2 drafter, 4 bits | 1.44 GiB |
| `vision.safetensors` | vision tower and projection, f16 | 3.58 GiB |
| `emb_table.f16`, `tokenizer/`, `config.json` | token embeddings, tokenizer, sizes | 2.5 GiB |
| `model.card` | names all of these | |
| `cal/` | the build's own state, not needed afterwards | 13 GiB |

- **Calibration**: 86176 tokens of code, prose, chat and multilingual text, the conversations in this model's format.
- **A stopped build goes on** at the layer where it was, and two builds give the same bytes.
- A drafter can be added to a finished build as long as `cal/` is there.

**The build against BF16**, computed from its files:

| | Code | Chat | Multilingual |
|---|---|---|---|
| inputs float | 0.0051, 97.5 % | 0.0760, 93.3 % | 0.1164, 89.9 % |
| inputs int8, as in the engine | 0.0056, 97.2 % | 0.0750, 93.2 % | 0.1251, 89.8 % |

The gate (KL 0.03 and 94 % on code) is passed. Each layer alone is 0.017 to 0.085 off, where 0.15 is the limit.

```
nbcheck muse-check OUT REF long             # the build's layers and the whole model
nbcheck muse-drafts OUT REF KEPT long,chat,multi OUT/dflash.safetensors   # drafts taken a block
```

## Engine

`crates/chat/src/qwen35`, with this model's layers in `layers/muse.rs` and its kernels in `mu_*.glsl`. Products, pages of keys and values, states, recovery and the way VRAM is given
back are the 27B's ([qwen38-27b.md](qwen38-27b.md) "Engine").

- **Layers that see all positions** have int8 keys and values in pages of 4096 positions, in VRAM as far as they fit and in RAM beyond, which come to a ring in VRAM ahead of the layer that reads them,
  12 pages a batch. The ring is always there: a token at 130000 positions takes 1.7 times as long without it.
- **Layers with a window** have one page of 4096 positions each, which the text goes round. Window and longest call together fit in it, so no call overwrites a row that one of its positions, or a call
  after some were taken back, still reads.
- **A state for the prefix cache** has the windows' last positions as chunks of 1024 that states share, and the pages of the other layers: 253 MB after 29934 tokens, saved in 57 ms and
  restored in 8 to 20 ms, bit by bit. After the loss of the device the engine goes on in 3.3 s.
- **A position's logits are the same bit by bit** in a call of 1 to 16 positions, in a tree of drafts, and wherever the pages are.

### Drafts

- **The DFlash2 drafter** ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), 5 layers) reads the residuals of five layers and drafts blocks of 15 tokens in one pass of 3.5 ms. It is
  loaded at every context length if the build has it (`QWEN_DRAFTER=none` leaves it out): what it pushes out of VRAM are keys and values, which come ahead, so a prefill is as fast with it as without.
- **Drafts are a tree**, as the 27B's: the likeliest paths through the best tokens of the drafter's pass, up to 15 rows in a call. A row sees its own path only, in the order of positions; the rows of
  the path that is taken then move to their places. Where a call would lie on two pages of keys, the drafts are one text.
- **Text that repeats the context** is drafted from there, with or without the drafter.
- **Drafts change the speed, not the text**: greedy output and output sampled with a seed are the same byte for byte with trees, context drafts, both and none.
- **The drafter's selector adds to the output head's results as they are**, not to the scaled and limited logits: with those little more than half as many drafts are taken.

Drafts of 15 that are the text's next tokens:

| | Code | Chat | Multilingual |
|---|---|---|---|
| one text, float drafter | 5.12 | | |
| one text, 4 bits | 5.11 | 2.22 | 0.57 |
| **tree** | **5.51** | **2.86** | **0.88** |

### Images

The tower has a window of 32 x 32 patches in most of its 50 layers; an image has up to 4096 tokens ([vision.md](vision.md) "Muse-Glimmer's tower"). Its weights stay in RAM, 3.6 GiB from the first image
on. **It works in the memory of the drafter's weights**, which are copied back from RAM after each image, as the two never run together: so images need no free VRAM.

| Tokens | 64 | 256 | 1008 | 2691 (a screen of 1920 x 1080) | 4096 |
|---|---|---|---|---|---|
| time in the tower | 117 ms | 130 ms | 237 ms | 0.64 s | 1.03 s |

The first image takes about a second more, for the weights from the disk.

### Accuracy

Against BF16, with the engine's own output head (gate: KL 0.03 and 94 % on code):

| | Code | Chat | Multilingual | With images |
|---|---|---|---|---|
| prefill | 0.0057, 97.5 % | 0.0825, 93.5 % | 0.1325, 89.5 % | 0.0256, 96.0 % |
| decode, calls of 1 to 16 | 0.0058, 97.6 % | 0.0798, 93.7 % | 0.1225, 89.8 % | 0.0218, 96.5 % |

That is the simulation's accuracy, on chat and multilingual text too, which miss the gate's limits for code in every format that fits. (There a few positions make most of the mean: two ways of rounding that are 0.01 apart in it
do not differ by 0.001 where each position counts 0.5 at most.) On 29934 tokens of code the prefill has 0.0095 and 96.8 %.

### Speed

On the RTX 5070 Ti, beside a desktop, with the drafter loaded; prefill of a prompt that long, from 32000 on of 1024 tokens at that depth:

| Tokens before | Prefill, tokens/s | A token without drafts | 16 positions |
|---|---|---|---|
| 1024 | 4570 | 18.6 ms | 22.7 ms |
| 4096 | 4410 | 18.7 ms | |
| 16384 | 4230 | 19.0 ms | 25.5 ms |
| 31824 | 3730 | 19.0 ms | 27.1 ms |
| 130128 | 2540 | 22.1 ms | 42.3 ms |
| 261200 | 1780 | 38.7 ms | 62.6 ms |
| 523344 | 1120 | 76.1 ms | 103 ms |
| 1047632 | 638 | 151 ms | 184 ms |

By these rates a prompt of a million tokens takes some 17 minutes.

Greedy decode, 400 tokens (300 after the long prompts, measured before the drafts' probabilities were corrected, which gave 4 to 6 % along fixed texts), no thinking unless said:

| | Tokens/s | Tokens a call | Tokens/J |
|---|---|---|---|
| write a function with tests | 241 | 6.35 | 0.85 |
| thinking | 258 | 6.90 | 0.86 |
| prose | 115 | 2.98 | 0.39 |
| Hindi | 80 | 2.05 | 0.26 |
| Japanese | 70 | 1.80 | 0.23 |
| code after 40228 tokens | 188 | 6.00 | 0.58 |
| prose after 40226 tokens | 87 | 2.59 | 0.27 |
| without drafts | 55 to 65 | 1 | 0.20 |

- **In an agent's conversation**, sampled: 154 tokens/s without thinking and 177 with it after 4000 tokens, 157 and 156 after 16000, 155 and 145 after 65000, 94 to 144 after 130000, by the text. No other
  number of drafts and no cut-off was faster by more than the runs differ (`--tune-profile`); 3 instead of 15 are up to 45 % slower.
- **Energy of the prefill**: 13.3 tokens/J for a prompt of 17062 tokens, at 4150 tokens/s, the processor included.
- **What binds**: a token without drafts is bound by VRAM, which gives the weights at 818 GB/s. Prefill is bound by the matrix products, at 133 TMAC/s and the card's power limit: a token
  takes 25 billion multiplications, so that even the 199 TMAC/s that the card reaches without loading anything would give 7900 tokens/s. Deep in the context it is bound by the attention, at 75 TMAC/s, a single token by the bus.

## Memory

All weights are in VRAM. Windows grants 14.4 to 14.7 GiB next to a desktop:

| Part | GiB |
|---|---|
| weights, output head | 12.4 |
| work buffers, the windows' pages, the ring | 0.4 |
| DFlash2 | 1.3 |
| keys and values of the layers that see all positions | 0.21 per 32768 positions, 6.7 at 1048576 |

- **With the drafter nearly all keys and values are in RAM**, without it those of 150000 to 200000 positions fit in VRAM.
- RAM besides: 2.5 GiB of embeddings, the drafter's weights and the tower's 3.6 GiB from the first image on.
- VRAM that another application takes is given back at the next call as far as there are pages to give; beyond that Windows moves memory out until it is over, which costs speed, not the output.

## Chat format and thinking

- A reply is **messages to recipients**: `self` is the reasoning, `commentary` and `user` the text, any other name a call. [server.md](server.md) "Tool use" and "Thinking" have what the APIs make of it. `tokenizer::muse` renders
  the checkpoint's template id for id.
- Efforts are `low`, `medium`, `high` and `xhigh`. The model has no switch for thinking off: the effort is `low` then and the prompt opens the reply to the user.
- **The system turn states the date**, so a prompt cached yesterday is read again today.

Sampling is the model card's: temperature 1.0, top-p 0.95, top-k 64, with and without thinking. `profiles/muse-glimmer-1.5-30b.profile` has that and this machine's settings for the drafts; copy it beside `model.card` as
`model.profile`.

## License

The weights and the drafter are under the Apache License 2.0; a *Muse Glimmer Usage Policy* comes with them (`USAGE_POLICY.md` in the checkpoint). A build is made from both.

## Checks

```
cargo run --release -p chat --features vulkan --example q35check -- OUT/model.card REF TEXT \
    layers 1024 | layers 8,3,1,5,2,7 | engine 1024 | engine 16,3,9,1 | state | lost | recall 32768,1048576 \
    drafts 2060 | drafts 4030 | drafts 8100 | taken | trees 15,31 | calls 1000 1,8,16 | time 1024,4096 | depth 32768,262144
QWEN_KV_VRAM_MAX=8192 QWEN_DRAFTER=none ... pages 14000,25000      # keys and values in RAM against those in VRAM
python crates/npu/scripts/muse_image_ref.py BF16_DIR DIR IMAGE...   # the float tower
... REF image tower DIR                                             # grids, pixels, embeddings, the drafts after each image
```

`drafts 2060`, `4030` and `8100` are where the window leaves the text's beginning and where the text goes round the windows' page.
