# Qwen3.8-27B on the discrete GPU

`Qwen/Qwen3.8-27B` gets a build of its own for the RTX 5070 Ti, with the methods of [qwen4.md](qwen4.md). This file has what is this model's own.

**State:** the engine runs `--generate`, `--interactive` and `--serve` with tools and the prefix cache, and passes the accuracy gate on code. It drafts with the DFlash2
drafter or the MTP layer, takes images and contexts of up to 262144 tokens: keys and values that VRAM
does not hold are in RAM.

```
qcli OUT/model.card --serve 8080 --ctx 24576
```

## The model

| | |
|---|---|
| layers (3 gated delta-net, then 1 full attention) | 64 (48 + 16) |
| hidden size, feed-forward width | 5120, 17408 |
| delta-net heads, query-key / value | 16 / 48 x 128 |
| attention heads, query / key-value | 24 / 4 x 256 |
| trained context | 262144 |
| MTP layer | 1, full attention, shares the output head |

Tokenizer and chat template are those of Qwen3.8-Flash-Next, so its check texts serve here too. There are no experts: every token reads every weight.

The build, the reference points and the engine take these sizes from the checkpoint's `config.json` (`refm::Dims`); the kernels get them as specialization
constants. A `qwen3_5` checkpoint of other sizes than the kernels take (head widths, key heads, convolution taps, rotary embedding, an attention layer other than
every `full_attention_interval`th, widths that are no multiple of 1024) is refused with the reason before any work.

`Dims::from_config` reads hidden size, feed-forward width, layers, delta-net value heads, attention query and key-value heads and
`full_attention_interval`. The rest is the same in every model of the family:

| | must be |
|---|---|
| delta-net key heads, key and value head width, convolution taps | 16, 128, 128, 4 |
| attention head width, rotary dims, base, sections | 256, 64 (of 256), 1e7, interleaved MRoPE 11 / 11 / 10 |
| MTP layers | 1 |
| norm epsilon, activation, output gate | 1e-6, silu, swish, with the attention's output gate; output head not tied to the embeddings |
| layer order | the last of every `full_attention_interval` layers attention, the others delta-nets; the layers a multiple of it |
| widths | hidden size and feed-forward width multiples of 1024; value heads a multiple of the key heads, query heads of the key-value heads, query heads x 256 = value heads x 128 |

## Float model and reference points

The float model runs on the GPU (`cardbuild::qwen35`), one layer at a time from the BF16 checkpoint. It agrees with `transformers` 5.26 on
256 and on 3220 tokens: hidden states within 7e-4, KL divergence 0.000000, the same top choice at every position, the MTP layer included. `transformers` has no MTP
layer; its reference joins that library's attention layer with the input fusion of other implementations, and its
first choice is the main model's at 2865 of 3219 positions.

The set takes 9 GB: `short` (256 tokens), `long` (code, 3220), `chat`, `multi` and `deep` (32768). All have the output head's
input, of the main model and of the MTP layer; `short` and `long` the hidden states after every layer too. Writing it takes 13 minutes.

```
python crates/npu/scripts/qwen35_ref.py BF16_DIR IDS.txt DIR     # transformers
nbcheck 27-ref BF16_DIR REF long=IDS.txt chat=IDS.txt,SCORED.txt # the reference points
nbcheck 27-tf REF long DIR                                       # one against the other
nbcheck 27-bank BF16_DIR BANK                                    # all matrices in all formats, 47 minutes
nbcheck 27-mats BF16_DIR BANK REF long 0 7 32                    # layers with one matrix at a time from the bank
nbcheck 27-trial BF16_DIR BANK REF long,chat,multi all=t4,head=i8 all=i8   # the whole model, a format per matrix
```

(`nbcheck` is `cargo run --release -p cardbuild --features vulkan --example nbcheck --`.)

## Formats

The weights have 25.6 billion elements: 11.9 GiB with 4 bits each, 23.8 with 8, the MTP layer not counted (0.2 GiB with 4 bits). Two thirds are the feed-forward matrices.

| Matrices | Weights | With 4 bits |
|---|---|---|
| feed-forward: gate, up, down | 5.7 billion each | 2.66 GiB each |
| delta-net: query-key-value, z, output | 2.5, 1.5, 1.5 billion | 1.17, 0.70, 0.70 GiB |
| attention: query with gate, key and value, output | 1.0, 0.17, 0.5 billion | 0.47, 0.08, 0.23 GiB |
| output head | 1.3 billion | 0.59 GiB |

Compared were the trellis code with 4 and with 8 bits ([qwen4.md](qwen4.md) "Dense matrices in the trellis code") and int8, all in the
Hadamard basis with a scale per row and the calibration's feedback, on 89398 tokens.

**The whole model**, float activations unless stated, mean KL divergence and top-1 agreement with BF16:

| Format | Size | Code | Chat | Multilingual |
|---|---|---|---|---|
| int8 | 23.9 GiB | 0.0001, 99.8 % | 0.0006, 99.3 % | 0.0003, 99.2 % |
| **trellis code, 4 bits** | **11.9 GiB** | **0.0074, 97.6 %** | **0.0202, 95.8 %** | **0.0201, 93.2 %** |
| the same, activations int8 | 11.9 GiB | 0.0078, 97.7 % | 0.0194, 95.8 % | 0.0207, 93.2 % |
| 4 bits, output head int8 | 12.5 GiB | 0.0069, 98.0 % | 0.0188, 96.3 % | 0.0185, 93.6 % |
| 4 bits, attention's key, value and output int8 | 12.3 GiB | 0.0067, 97.8 % | 0.0275, 95.0 % | 0.0193, 93.6 % |
| 4 bits, delta-net's output int8 | 12.7 GiB | 0.0069, 97.5 % | 0.0188, 95.8 % | 0.0184, 93.6 % |
| 4 bits, delta-net's query-key-value int8 | 13.1 GiB | 0.0071, 97.6 % | 0.0187, 95.7 % | 0.0186, 93.5 % |
| 4 bits, feed-forward down int8 | 14.6 GiB | 0.0058, 98.1 % | 0.0200, 95.3 % | 0.0140, 94.3 % |
| 4 bits, layers 0 to 15 int8 | 14.8 GiB | 0.0066, 97.9 % | 0.0216, 95.4 % | 0.0194, 93.5 % |
| 4 bits, layers 16 to 31 int8 | 14.8 GiB | 0.0054, 97.6 % | 0.0167, 96.3 % | 0.0157, 94.4 % |
| 4 bits, layers 32 to 47 int8 | 14.8 GiB | 0.0053, 98.2 % | 0.0173, 96.4 % | 0.0147, 94.4 % |
| 4 bits, layers 48 to 63 int8 | 14.8 GiB | 0.0062, 97.9 % | 0.0172, 96.4 % | 0.0153, 94.2 % |

- **4 bits everywhere pass the gate** of 0.03 and 94 % on code, with a quarter of the KL it allows. On multilingual text the top-1 agreement is just below 94 %.
- **No matrix needs 8 bits.** Raising one kind or a quarter of the layers takes about 0.002 off the KL at most on code, for up to 2.8 GiB. On chat,
  raising matrices even gave a higher KL in some rows, so differences below about 0.008 mean nothing there.
- **The 8-bit code is at most 25 % more accurate than int8**, and the error of both is a tenth of that of 4 bits. One matrix at a time, the error of a layer's
  update in layer 32:

| | Trellis code, 4 bits | Trellis code, 8 bits | int8 |
|---|---|---|---|
| feed-forward down | 0.053 | 0.0054 | 0.0068 |
| feed-forward up, gate | 0.039, 0.034 | 0.0040, 0.0035 | 0.0045, 0.0040 |
| delta-net output, query-key-value, z | 0.037, 0.031, 0.020 | 0.0040, 0.0031, 0.0021 | 0.0045, 0.0036, 0.0024 |
| all | 0.091 | 0.0093 | 0.0110 |

- **int8 activations with one scale per row suffice everywhere**: with float weights they cost a KL of 0.0004 on code. That holds for the 6144 and 17408 wide inputs too,
  whose transform runs in blocks of 2048 and 1024. A scale per block takes 15 to 35 % off a layer's error and is not needed.

These are simulations in f32 and f16 products on the GPU, not an engine's figures.

**Decided: the trellis code with 4 bits for all matrices and the output head**, int8 only for the delta-net's two small projections a and b.

**8 bits also gain nothing that counts in the parts that draft.** Both were built in all three formats, with the 4-bit model before them. The MTP layer against the
float one, mean KL divergence and top-1 agreement; the DFlash2 drafter by the number of its 7 drafts that are the text's next tokens:

| | Size | Code | Chat | Multilingual |
|---|---|---|---|---|
| **MTP layer, trellis code, 4 bits** | 0.20 GiB | 0.0149, 97.1 % | 0.0254, 95.2 % | 0.0308, 92.0 % |
| trellis code, 8 bits | 0.40 GiB | 0.0129, 97.0 % | 0.0204, 95.9 % | 0.0217, 93.5 % |
| int8 | 0.40 GiB | 0.0130, 97.1 % | 0.0204, 95.9 % | 0.0217, 93.3 % |
| drafter, float | | 3.26 | 2.46 | 0.85 |
| **drafter, trellis code, 4 bits** | 0.84 GiB | 3.27 | 2.48 | 0.84 |
| trellis code, 8 bits | 1.68 GiB | 3.28 | 2.46 | 0.84 |
| int8 | 1.68 GiB | 3.27 | 2.46 | 0.86 |

The drafter's sizes are without its two tables of 0.12 GiB each, of which a step reads a few rows.

## Build

```
qcli BF16_DIR --card-build OUT [--card-drafter DFLASH2_DIR] [--card-steps emb,weights,vis,sets]
```

It takes about 36 minutes: 28 s a layer, of which 23 s are the encoder on the GPU, then the output head (1 minute), the MTP layer (40 s) and the drafter (3.5 minutes).

| File | Content | Size |
|---|---|---|
| `layer-NN.safetensors` | a layer: matrices in the trellis code with 4 bits, the delta-net's a and b in int8, norms and the like in f32 | 11.4 GiB, all |
| `head.safetensors` | final norm, output head | 0.59 GiB |
| `mtp.safetensors` | MTP layer, its input fusion as two matrices | 0.20 GiB |
| `dflash.safetensors` | DFlash2 drafter (`cardbuild::qwen35::drafter`), its input fusion as five matrices, one for each layer it reads | 1.08 GiB |
| `vision.safetensors` | vision tower, f16 | 0.90 GiB |
| `emb_table.f16`, `tokenizer/`, `config.json` | token embeddings, tokenizer, sizes | 2.37 GiB |
| `model.card` | names all of these | |
| `cal/` | the build's own state, not needed afterwards | 10 GiB |

- **Calibration**: 89398 tokens of code, prose, chat and multilingual text. The drafter sees blocks that start at every 16th of them, behind the float model's hidden states.
- **A stopped build goes on**: finished layers stay, and the hidden states before layers 6, 20, 34, 48, 62 and after the last are kept.
- **Same bytes every time**: all layers are equal to those of a second run, also when the build was stopped in between; so are the first four, the output head, the MTP layer and the drafter with 5000 MB of VRAM.

**The build against BF16**, computed from its files with float activations (decode) and int8 ones (prefill):

| | Code | Chat | Multilingual |
|---|---|---|---|
| decode | 0.0075, 97.6 % | 0.0201, 95.8 % | 0.0200, 93.4 % |
| prefill | 0.0078, 97.8 % | 0.0193, 95.7 % | 0.0207, 93.4 % |

The gate, on code, is passed in both. Multilingual text stays just below its 94 %. **Each layer alone** on the float model's input is 0.011 to 0.093 off, where 0.15 is the limit; those in the middle of the model are the worst.

```
nbcheck 27-check BF16_DIR OUT REF long,chat,multi [mtp=FILE] [dflash=FILE_OR_DIR]...   # layers, model, MTP layer, drafters
nbcheck 27-part BF16_DIR OUT t4|t8|i8 FILE [DFLASH2_DIR]                               # MTP layer or drafter in another format
```

## Engine

`crates/chat/src/qwen35`, on the device, the kernels, the saved states and the recovery that Qwen4-35B-A3B's engine has.

- **A matrix' input is int8 with a scale per row in calls of every size**, so the sums are integers and a product has the same bits for one position as in a piece. Up to 8 positions
  take the packed dot product (`pl_gemv.glsl`, and `pl_small.glsl` for the delta-net's projections of 48 rows), more the cooperative matrices (`pl_gemm.glsl`), 128 positions a workgroup. Both decode the weights as they go: there is no VRAM for a decoded layer.
- **The feed-forward input of 17408 values** does not fit a workgroup. One kernel computes the SwiGLU and its transform by blocks of 1024 with each block's largest value, a second one rounds.
- **Attention reads all keys.** A piece takes 16 queries of two heads that read the same keys a workgroup, whose four subgroups have a quarter of the columns each, and goes through the keys once, with sums that are scaled again whenever the largest score so far grows. For up to 8 positions a workgroup takes 128 keys of a key head for all queries and the 6 heads that read it, so that the keys are read once, all of them before the first product, and leaves its sums with their largest score, and a second step joins them, so a query's result does not depend on the others in its call.
- **Pieces have up to 1024 positions**, in 8 jobs of 8 layers, so that the desktop gets its turn.
- **Keys and values are int8** with a scale per row and position, in pages of 4096 positions of a layer (`layers/pages.rs`), the values in blocks of 64 positions by columns: so the cooperative matrices load both in words. VRAM holds the first ones, as many as fit; the others are in RAM,
  taken as the sequence grows. The transfer queue copies a layer's pages from RAM to a ring in VRAM, three at a time, while the layers before compute; the page that a call writes has a second place in
  VRAM. Calls that write into two pages, and the MTP layer's drafts, fetch them with kernels between the steps of the attention. The kernels add up page after page, so the logits are the same bit by
  bit wherever the pages are.
- **VRAM that another application takes** is given back page by page (to RAM) at the next call, and taken again later; an image model's job makes the engine leave the card as a whole, and it comes
  back with its sequence in 4 s.

### Drafts

| | DFlash2 | MTP layer |
|---|---|---|
| drafts | 7 at once, from the residuals of five layers | one after the other, up to 7 |
| time | about 3 ms a block | 1.7 ms a draft |
| VRAM | 0.9 GiB | 0.2 GiB, and keys and values of one more layer |
| keys and values in VRAM beside it | 12000 to 20000 positions | about 33000 |
| accepted of 7, on code | 3.26 (the build's simulation: 3.27) | |

- **One of the two is loaded**, by the rule in "Memory". `QWEN_DRAFTER=dflash` or `mtp` at load loads only that one, `none` neither.
- **Text that repeats the context is drafted from there** (`QWEN_SUFFIX`), without either.
- **Drafts change the speed, not the text.** A position's logits are the same bit by bit in a call of any size, and the delta-net's states, the keys and the drafter's state go back to the last
  accepted token. Greedy output and output sampled with a seed are the same byte for byte with DFlash2, the MTP layer, context drafts and none.
- **How many drafts a call verifies** follows from their probabilities and the measured time of a call. Knobs: `QWEN_DFLASH_N`, `QWEN_DFLASH_PMIN`, `QWEN_MTP_N`, `QWEN_MTP_PMIN`, set per mode by the
  profile (`--tune-profile`).

### Images

The vision tower runs on the GPU as Qwen4-35B-A3B's does ([qwen4.md](qwen4.md) "Images"): its weights stay in RAM and go through two slots, and no VRAM is kept for it. Its embeddings are 0.0018 and 0.0027
off the float tower's for images of 504 and 1014 tokens (limit 0.003), computed in 75 and 152 ms.

### Accuracy

Against BF16, with the engine's own output head (gate: KL 0.03 and 94 % on code):

| | Code | Chat | Multilingual |
|---|---|---|---|
| prefill | 0.0076, 97.7 % | 0.0211, 95.7 % | 0.0207, 93.4 % |
| decode | 0.0074, 97.8 % | 0.0214, 95.5 % | 0.0212, 93.6 % |

That is the simulation's accuracy: int8 keys and values with a scale per row add nothing measurable (simulated in f16: KL 0.0077 on code, 0.0189 on chat, 0.0213 on multilingual text). Each layer alone is at most 0.093 off BF16, where 0.15 is the limit, and at most 0.026 off its simulation, whose keys and values are f16.

### Speed

On the RTX 5070 Ti, beside a desktop, with DFlash2 loaded (and so the keys and values of 12288 positions in VRAM from 32000 on); prefill up to the depth given:

| Tokens before | Prefill, tokens/s | A token without drafts |
|---|---|---|
| 1024 | 2640 | 19.1 ms |
| 4096 | 2490 | 19.1 ms |
| 8192 | 2340 | 19.3 ms |
| 16384 | 2110 | 20.2 ms |
| 32000 | 1860 | 21.2 ms |
| 64000 | 1150 | 36.2 ms |
| 100000 | 1120 | 63.4 ms |
| 160000 | 583 | 108 ms |
| 262100 | 396 | 180 ms |

Greedy decode after short prompts, 600 tokens (400 for the module, 300 without drafts), tokens/s and tokens/J:

| | DFlash2 | MTP layer | No drafts |
|---|---|---|---|
| change a given file | 230, 0.78 | 203, 0.72 | 54, 0.21 |
| write a module | 196, 0.70 | 177, 0.65 | 54 |
| prose | 128, 0.44 | 111, 0.40 | 54 |

- **Energy of the prefill**: 7.0 tokens/J at 1400 tokens, 7.4 at 6900, 6.8 at 14700, the processor included. The card draws 265 to 300 W in both phases.
- **Text that repeats the context** decodes at 280 tokens/s, with any of the drafters or from the context alone.
- **In an agent's conversation** of 6400 tokens the tuned profile (`profiles/qwen3.8-27b-card.profile`) gives 134 tokens/s without thinking and 88 with it (DFlash2), 125 and 90 (MTP layer).
- **Long prompts**: a code question after 36000 tokens decodes at 102 tokens/s with DFlash2 and 107 with the MTP layer, after 78000 at 58 and 50.
- **What binds**: a token without drafts is bound by VRAM, whose weights are read at 760 GB/s of the 850 to 890 that the card reaches. Prefill is bound by the matrix products, at 84 TMAC/s, and deep in the context by the attention, whose workgroups wait for loads with few others beside them (Nsight Graphics: tensor pipe active 40 %). A token deep in the context is bound by the bus: 49 ms at 100000 positions, of which 32768 are in VRAM.
- **Other devices are out**: the NPU engine (kept in `crates/npu`, no longer run by `qcli`) reached about 130 tokens/s in prefill and 4 to 7 in decode, 1/20 of this. A split of the weights between the cores and the card would keep at
  least 3 GB of them in RAM, which alone take some 55 ms a token, three times a whole token here.

A state for the prefix cache is 271 MB with 3220 positions, 311 MB with DFlash2. It is saved in 18 to 21 ms, bit by bit. After the loss of the device the engine goes on in 3.5 s.

```
cargo run --release -p chat --features vulkan --example q35check -- OUT/model.card REF TEXT \
    layers 1024 | layers 1,8,3,20 | engine 1024 | engine 1 | state | lost | time 1024,4096 \
    pages 50000,75000 | depth 100000,262100 \
    drafts 512 | mtp 1000 | taken | tower BF16_DIR IMAGE...
```

## Memory

All weights are in VRAM, none in RAM. Windows grants 14.3 to 14.9 GiB next to a desktop, of which a reserve of 0.5 GiB stays free:

| Part | GiB |
|---|---|
| weights, output head | 11.9 |
| delta-net states | 0.15 |
| work buffers | 0.3 |
| keys and values, int8 | 1.0 per 32768 positions |
| with some in RAM: the ring and the written page | 0.24 |
| taking back drafts | 0.18 |
| DFlash2, or the MTP layer | 0.9, 0.2 |

- **What is in RAM is read for every token**, weights or keys and values: 1 GiB costs 21 to 23 ms at the bus' 46 to 51 GB/s, all weights in VRAM together about 15 ms.
- So VRAM left over is worth more for keys and values than for matrices with 8 bits. Beside a usual desktop the keys and values of about 33000 positions fit in VRAM with the MTP layer and 12000 to 20000 with DFlash2.
- The rest takes RAM, 1 GiB per 32768 positions, 8.1 GiB at 262144.
- **Which drafter**: DFlash2 if the context fits beside it, else the MTP layer if it fits beside that, else DFlash2: with the pages coming ahead the bus' time is hidden behind the layers up to
  about 28000 positions in RAM, and DFlash2's drafts read no keys.
