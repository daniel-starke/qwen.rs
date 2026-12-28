# Qwen4-35B-A3B

The engine runs `--generate`, `--interactive` and `--serve` with contexts of up to 1048576 tokens
("First tokens", "Prefill", "Long contexts", "Drafts", "Serving", "Images"); "Speed" sums up what it
reaches. Sizes are computed from the checkpoint's tensors.

`Qwen/Qwen4-35B-A3B` is a mixture of experts with 35B parameters, 3B active
per token, a 1048576-token context, a vision tower, an n-gram embedding and a
multi-token-prediction (MTP) layer. It is the first model designed for the
reference machine's RTX 5070 Ti.

Checkpoint: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B),
revision `849378c8db0d`, 33 safetensors shards, BF16, 113.6 GB.

## Requirements

- **Speed first, energy second.** Maximize tokens per second, then tokens per
  watt. Every reported configuration states both.
- **Device rule.** A phase (prefill, decode) runs on the NPU, optionally with
  the iGPU, when that reaches at least 90 % of the speed of the best solution
  that uses the discrete GPU. Otherwise the discrete GPU is used, alone or
  with the NPU and iGPU beside it.
- **At most 15.5 GiB of VRAM** for the process, everything included, and never
  more than Windows grants it (`VK_EXT_memory_budget`), which other
  applications lower.
- **The CPU cores compute no part of the model.** They run the tokenizer, the
  sampler, the n-gram reads and the submission of work.
- **Accuracy stays high.** The accuracy gate ("Reference points") is the lower bound for the
  routed experts, not a number of bits. They take 4 bits a weight in a trellis code ("A trellis
  code for the experts"); 3 bits fail the gate ("Better rounding of the experts"). Dense matrices are int8.
- **The full 1048576-token context.**
- **The n-gram table stays on disk** and is read per token, as on
  Qwen3.8-Flash-Next.

## The model

The architecture is Qwen3.8-Flash-Next's, tensor name for tensor name, with
other dimensions. [architecture.md](architecture.md) describes how that model
runs today.

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| layers (3 gated delta-net, then 1 sparse attention) | 40 (30 + 10) | 48 (36 + 12) |
| hidden size, residual streams | 2048 x 4 | 2560 x 4 |
| hyper-connection rank | 256 | 320 |
| delta-net heads, query-key / value | 16 / 32 x 128 | 16 / 48 x 128 |
| attention heads, query / key-value | 16 / 2 x 256 | 24 / 2 x 256 |
| block indexer | 4 query heads, 1 key head x 128, 512 blocks of 4 | the same |
| routed experts, active, width | 256, 8, 512 | 512, 10, 640 |
| shared expert width | 512 | 640 |
| n-gram table | 160M rows x 128, 41 GB | 320M rows x 160, 102 GB |
| trained context | 1048576 | 262144 |

- The n-gram embedding sits at the second layer. A token reads 16 rows (2- and
  3-grams, 8 hash heads each) of 256 bytes. The head offsets, sizes and hash
  multipliers come from the checkpoint and differ from Flash-Next's.
- Up to 2051 visible tokens, the sparse attention is exactly dense causal
  attention. Beyond that, a query attends to its 512 best blocks and the
  incomplete last one.
- Rotary embedding: 64 of 256 dimensions, theta 1e7, interleaved MRoPE.
- The MTP layer has sparse attention and its own 256 experts, and shares the
  output head.
- The vision tower has Flash-Next's structure with a 2048-wide merger output.

## Speed

`qcli --generate`, a request for a Python module with tests after a prompt of source code of the given length,
600 greedy tokens, the profile below, in two or three interleaved rounds. Tokens/J count the whole package and the card:

| Prompt | Prefill | Decode without drafts | Decode with drafts | Tokens a call |
|---|---|---|---|---|
| 66 tokens | (too short to time) | 157 to 159 tokens/s, 0.92 to 0.93 tokens/J | **252 to 263**, 1.27 to 1.37 | 2.3 |
| 19101 tokens | 11200 tokens/s, 33 to 36 tokens/J | 153, 0.85 to 0.89 | **254**, 1.31 | 2.4 |
| 80840 tokens | 11400, 36 | 149, 0.84 to 0.86 | **250**, 1.24 to 1.33 | 2.4 |
| 283754 tokens | 10760, 31 to 33 | 142, 0.81 | **229**, 1.16 | 2.4 |

(The last two rows' prefill was measured on prompts of 75543 and 269414 tokens.)

**The profile** (`profiles/qwen4-35b-a3b.profile`, `qcli model.card --tune-profile OUT`, 4 minutes) sets the drafts by
thinking mode and depth from a coding agent's conversation of short replies: without thinking 5 MTP drafts at most
up to 9216 positions and 2 beyond, chains cut where their probability falls below 0.1, context drafts by match length;
with thinking 2 drafts, 3 past 130048 positions. On those replies it gains 3 to 33 % over the code defaults
(7 drafts, no cut, context drafts by expected tokens per call cost); on the long answers of the table it is as fast as
they are.

## Memory

| Part | Precision | GiB |
|---|---|---|
| routed experts, 40 layers | 4 bits a weight in a trellis code, one f32 scale per row ("Quantization") | 15.0 + 0.1 |
| dense matrices (delta-net 1.01, hyper-connections 0.34, attention 0.29, shared experts 0.13, router and n-gram projections 0.04 billion weights) | int8, the router as in the checkpoint | 1.7 |
| output head | int8 | 0.5 |
| MTP layer | experts in the trellis code, rest int8 | 0.4 |
| **weights** | | **17.7** |
| delta-net states | f32 | 0.06 |
| pooled indexer keys at 1048576 tokens, MTP included | int8 | 0.35 |
| keys and values at 1048576 tokens, MTP included | int8, an f32 scale per row and head | 11.2 |
| token embedding | f16 | 0.9 |

Three consequences:

1. **The weights do not fit in VRAM.** With ~14.9 GiB granted by Windows
   next to a desktop, and the dense parts, the output head, the MTP layer, the
   indexer keys and work buffers in VRAM, roughly 11 GiB are left for experts.
   About 4 GiB of them stay in RAM.
2. **Keys and values live in RAM** at long contexts. The indexer makes that
   workable: only its pooled keys are scanned in full, and they fit in VRAM.
   A decoded token then needs 2048 selected positions per layer, 20 MiB over
   10 layers, instead of all keys and values.
3. **A decoded token reads few bytes**: 0.5 GB of routed experts, 1.8 GB of
   dense weights and 0.5 GB of output head.

## Placement

Decided by the measurements below, for prefill and decode separately:

| Part | Where |
|---|---|
| dense matrices, hyper-connections, delta-net states, output head | RTX 5070 Ti |
| experts in VRAM | RTX 5070 Ti. At load the ones the calibration texts use most ("Expert use"), after that the ones the text used last |
| experts not in VRAM, prefill | RTX 5070 Ti, swapped in while the layer before computes |
| experts not in VRAM, decode | RTX 5070 Ti, read from RAM in place |
| keys and values | VRAM in contexts of up to 32768 tokens. Beyond that RAM, with the last blocks and a cache of selected ones in VRAM ("Long contexts") |
| indexer keys | RTX 5070 Ti, int8 scores |
| n-gram table | NVMe |
| vision tower | RTX 5070 Ti, its weights in RAM ("Images") |

**Device rule.** NPU + iGPU alone would need at least 1.4 ms for a prefill
token and 0.12 s for a decoded one ("The NPU and the iGPU"). The card's sums are ~0.1 ms
and 5 to 8 ms. So neither phase comes near the 90 % that would move it off the
card, and no refinement of the kernels can change that. The vision tower is 19 to 38 times
faster on the card ("Images").

- The VRAM plan is made at load from `min(15.5 GiB, budget)` less a reserve.
  Experts take what is left after the fixed parts, so less VRAM means more
  experts in RAM, never a failed load.
- Prefill runs layer by layer over large pieces, so that each expert's
  weights, streamed or resident, are used once per piece for many tokens.
- MTP and context drafts verify several positions per pass. Positions that
  share an expert in RAM pay for it once.

### Loading

`model.card` names the parts of a build (`crates/chat`):

| Key | Value |
|---|---|
| `arch` | `qwen4` |
| `weights` | directory of `config.json`, the layers, the final mixer and the output head |
| `ngram`, `emb`, `tokenizer` | the n-gram table, the token embeddings, directory of the tokenizer |
| `mtp` | the MTP layer, for drafts (optional) |
| `vision` | the vision tower, for images (optional) |
| `gpu` | part of the adapter's name (optional, else the first discrete GPU) |

**VRAM is planned by the order of allocation.** The dense parts come first, 2.4 GiB with the
MTP layer and the output head. What else the engine keeps in VRAM follows. The experts'
slots take the rest, less 512 MiB (`QWEN_VRAM_RESERVE_MB`): 11.1 of 15.4 GiB for a context of 3220
tokens, 10.4 GiB for one of 262144, 9.3 GiB for the full 1048576.
`QWEN_VRAM_CAP_MB` lowers the limit of 15.5 GiB. With too little VRAM for any slot all experts
are read from RAM, and the model still loads.

**The grant is checked again after the load.** Windows lowers its figure only once the process
has taken memory, up to 0.1 s later. With another application holding 8 GB, the plan still saw 14.9 GiB
granted, later 7.4. So the engine frees slots in blocks of 256, the least used first, until it is
within the grant. It can do that between any two runs. Once there is room again it takes slots back, one block every half
second, since the grant falls only after memory was taken ("Recovery").

**The kernels find an expert through a table of 64-bit addresses**, one per expert, which points
into VRAM or into the imported RAM. They neither know which it is nor need a limit of 4 GiB
for a buffer, and they are as fast as with bound buffers. An exchange points the table at RAM
for the experts that lose their slots, copies beside the compute, and then points it at the slots.

The load takes 3.6 to 4.6 s from the NVMe, whose reads are the longest part. `q4load`
repeats the checks: the card computes a checksum over every expert at its address, after the
load, during and after exchanges, and after slots were given back.

```
cargo run --release -p chat --features vulkan --example q4load -- OUT/model.card
```

### Other models of the family

The build, the reference points and the engine take a model's sizes from its `config.json`
(`flash::refm::Dims`): widths, heads, layers, experts and how many of them a position takes.
What else differs is a `Model` in `cardbuild::qwen4`: its name, where its tokenizer is, the
calibration texts and how its matrices are rounded. Qwen3.8-Flash-Next's checkpoint is the
second entry: `qcli BF16_DIR --card-build OUT` builds it for the card. The kernels get the sizes
as specialization constants (`dims.glsl`), so one binary has kernels for every model.
`Layers::new` refuses sizes that they cannot compute.

`Dims::from_config` reads the sizes in which the models may differ: hidden size, layers, the
hyper-connections' mixing rank, delta-net value heads, attention query heads, routed experts,
experts per token, the expert width, the vocabulary and the n-gram table's base. Everything else
is the same in every model of the family, and a checkpoint that differs is refused with the key:

| | must be |
|---|---|
| hyper-connection streams | 4 |
| delta-net key heads, key and value head width, convolution taps | 16, 128, 128, 4 |
| attention key-value heads, head width, rotary dims | 2, 256, 64 (of 256), base 1e7 |
| indexer heads, key-value heads, head width, keys per block, budget | 4, 1, 128, 4, 2048 keys |
| shared expert width | the routed experts' width |
| PLE embedding width, convolution taps, layer | the hidden size, 4, layer 1 only |
| n-gram size, heads per n-gram | 3, 8 |
| norm epsilon, output gate, end-of-text token | 1e-6, sigmoid, 248044 |
| layer order | every fourth an attention layer, the others delta-nets |
| counts | value heads a multiple of the key heads, query heads of the key-value heads, experts per token at most the experts |

Its precisions, accuracy and state: [flash-next.md](flash-next.md).

`cargo test -p chat --features vulkan --test sizes` compares the layers of random models of both
models' widths with the host's. The VRAM limit is one for the process (`offload::vram`),
whatever models are in it.

### The dense layers

`crates/chat/src/layers.rs` computes the layers on the card: hyper-connections, delta-net,
attention, n-gram embedding, router, shared expert, the final mixer and the output head. The
routed experts are computed call by call for up to 8 positions ("First tokens") and for a whole
piece at once for more ("Prefill"). The MTP
layer: "Drafts". This section is about everything but the routed experts.

- **Calls of up to 1024 positions.** Only the experts gain from larger pieces. A piece's
  streams, MoE inputs and outputs lie side by side, and calls go through them in turns, so
  the other work buffers stay small. State and buffers for 3220 positions take 710 MiB, the
  routed experts' included.
- **Two sets of matrix kernels.** From 9 positions on cooperative matrices, up to 8 positions packed dot
  products that read each weight once. The activations are int8 with a scale per row in both; the
  hyper-connections and the router take floats. Matrices of a layer that read the same input are
  one dispatch for a few positions. All other kernels are shared, and calls of any size continue each other's state.
- **A recorded job can run again**: the position in the sequence is in a buffer.

Checked on the long text. All 41 layers are within the limits for one layer, with either
set of kernels (update error 0.02 to 0.13 and 0.02 to 0.11). They differ from the same build computed on the host
by 0.5 to 4 % of what they add in pieces, and by at most 1 % one position at a time. The whole
model: "First tokens" and "Prefill".

Time of the 40 layers without routed experts and output head, at the end of 2048 positions:

| Positions a call | 1 | 8 | 64 | 256 | 1024 |
|---|---|---|---|---|---|
| all layers | 6.8 ms | 10.2 ms | 17 ms | 22 ms | 52 ms |
| a position | 6.8 ms | 1.3 ms | 0.26 ms | 0.09 ms | 0.05 ms |

(Each step is timed by itself, which costs calls of a few positions about 1 ms.) In a call of 1024 the attention itself takes 6 % and the recurrence 4 %. One position is
some 20 steps a layer that wait for each other, most of 4 to 10 us.

```
q4layers OUT/model.card REF long 3220 1024 layers      # each layer on the reference's input
q4layers OUT/model.card REF long 2048 1,700,3 run      # in sequence, calls of these sizes in turns
q4layers OUT/model.card REF long 2048 1024 host        # the same on the host
q4layers OUT/model.card REF long 2048 1,64,1024 time   # time of each step
```

(`q4layers` is `cargo run --release -p chat --features vulkan --example q4layers --`.)

### First tokens

```
qcli OUT/model.card --generate "PROMPT" [--chat] [--think off|low|high|xhigh]
```

`crates/chat/src/engine.rs` goes from token ids to logits in calls of 1 to 8 positions. A call
is one job on the card, from the token embeddings to the output head, which does not wait for the host. The
host reads the embeddings and the n-gram rows, samples, and picks the experts to exchange. `--think medium`
is the same as `high`.

- **Experts of a few positions**: gate, up and SwiGLU; the Hadamard transform of the
  result; down and the weighted sum. Two of these three steps run beside the shared expert's. They
  follow the table of addresses, so a missing expert is read from RAM in place.
- **What is read from RAM stays.** Before a call the host empties a few slots, about as many as the last calls missed
  experts. The router's kernel gives them to the experts it finds in RAM, and the two products store
  there what they load. So an expert crosses the bus once, and the host only notes after the call who is where. The
  slots emptied are those of the experts worth least: each use counts, and 3 % less with every position since. Experts in the
  older int4 format are copied beside the next call instead.
- **The end of a prompt**, up to 16 positions, goes through the same kernels, 8 a call.

Accuracy of the engine on the whole texts, its own output head and exchanges included, against the same
build computed on the host:

| Mean KL, top-1 | Card, one position a call | Host |
|---|---|---|
| **code (`long`)** | **0.0208, 96.1 %** | **0.0222, 95.9 %** |
| chat | 0.0182, 95.9 % | 0.0166, 95.6 % |
| multilingual | 0.0594, 90.0 % | 0.0565, 90.3 % |

**The decode path passes the accuracy gate**, which is on code.

| Rates | |
|---|---|
| decode without drafts, greedy code in a chat | 157 to 159 tokens/s, 0.93 tokens/J, 0.1 cores busy |
| one token | 5.8 ms on the card in ~820 dependent steps, ~0.35 ms between two jobs |

**Less VRAM costs speed, not accuracy.** The output is the same byte for byte wherever the experts are, also
beside an application that takes 8 GB. One token at a time, on code:

| Limit for the process (`QWEN_VRAM_CAP_MB`) | Experts in VRAM | One token on the card |
|---|---|---|
| none but Windows' grant | 10.3 GiB | 6.0 ms |
| 9000 MB | 5.0 GiB | 6.9 ms |
| 7000 MB | 3.0 GiB | 8.0 ms |
| 5000 MB | 1.1 GiB | 12.6 ms |
| 2800 MB | 0 | 20.6 ms |

```
q4layers OUT/model.card REF long 3220 1 engine      # from token ids to logits, calls of these sizes
```

### Prefill

A prompt goes through the model in pieces of up to 4096 positions, layer by layer: the dense steps
in calls of up to 1024, then the routed experts of the whole piece at once, so that an expert is read once
for all its positions.

- **The card makes the lists itself**: which position takes which expert, the tiles of 128, 64, 32 and 16
  rows (an expert's rows padded to 32 from 512 positions on), the grids of the dispatches. A tile's
  workgroup stages its activations in shared memory for its four subgroups, as do the dense
  products (int8 ones in tiles of 128 positions, the hyper-connections' f16 ones of 64, fewer where a piece is short). So the host sends all layers ahead and waits only for the end.
- **Missing experts pass through slots** borrowed from the experts unused for longest. From 1024
  tokens on, the transfer queue uploads all that a layer lacks while the layer before computes, into
  two sets of slots in turns. With fewer than 64 a kernel copies those the layer's router
  chose, into one set. Between the two the transfer queue uploads some of a layer's missing
  experts, into two sets, and the kernel copies what the router chose of the others: `18 + 2.2 sqrt(tokens)` of them,
  35 a layer at 64 tokens, 42 at 128, 67 at 512, as many as the bus takes while the card computes
  (`QWEN_PREFILL_EARLY=N`: N instead, 0 = the kernel copies all). With most of the experts in RAM
  these are half of a layer's, from 128 tokens on.
- **Which ones: those that the text before used most**, each use fading by half in 2300 positions
  (`Recent::likely`; at first the calibration's order). Of the experts that a prompt of 128 tokens takes from RAM, the first 42 a layer in this order
  hold 84 %, in the calibration's 74, and the first 16 48 % instead of 32. The score that decides who stays in VRAM fades by half in 23 positions and says less about
  those that have left it.
- **With fewer slots than a layer needs** it takes several rounds: the experts of a round are uploaded while the round before
  computes, and each round has a table of its own with the others' addresses left out. Below 64 slots the rounds read 64 experts each
  from RAM in place. Without rounds a layer is one job of 0.1 s and more, in which the desktop stands still.
- **Where the time of a short prompt goes.** Uploading all that is missing, about 4 GiB with 11.4 GiB of
  experts in VRAM, takes ~90 ms whatever the length, while the card computes 16 to 256 tokens in 41 to 78
  ms. The kernel's copies leave no waits (the wall time is the card's), but they run at ~26 GB/s, the rate at
  which the card reads host memory, against the transfer queue's 46-51: 22 % of the card's time at 16
  tokens, 38 % at 256. Loading all of a copy's words before storing them did not change that rate. So every expert
  that is uploaded ahead and then chosen saves time, until the uploads take longer than the card.
- **Decode goes on with what is in VRAM then**, in the order of the prompt's last use. Giving it the experts that
  decoding the prompt would have left costs 35 to 50 ms before the second token and
  is no faster after 256, with 11.4 or 5 GiB of experts in VRAM.
- **N-gram rows** are read from the mapped table while layer 0 computes, those of the next piece while
  this one does. The 32768 rows of 2048 tokens take 30 ms from the NVMe and 1 ms from the file cache.

Prompts from all over the deep text, the same ones for every way, with the n-gram rows in the file cache:

| Tokens | Uploaded ahead | Fetched by the card | Some ahead, the rest fetched | 8 positions a call |
|---|---|---|---|---|
| 16 | 95 ms | 29 ms | | **22 ms** |
| 64 | 95 ms | 51 ms | **53 ms** | 86 ms |
| 128 | 96 ms | 74 ms | **62 ms** | 177 ms |
| 192 | 97 ms | 96 ms | **70 ms** | 263 ms |
| 256 | 97 ms | 113 ms | **76 ms** | 386 ms |
| 384 | 98 ms | 137 ms | **85 ms** | 557 ms |
| 512 | 99 ms | 157 ms | **90 ms** | 704 ms |
| 1024 | **113 ms** | 217 ms | | 1340 ms |
| 2048 | **186 ms**, 11000 tokens/s | 314 ms | | 2820 ms |

(bold: what the engine does.) Where the subject changes from prompt to prompt (code, chat, other languages by
turns), 64 tokens take 64 ms, 128 74, 256 85 and 384 92.

With `qcli`, a chat prompt of 1984 tokens takes 0.34 s with its n-gram rows on disk: 5900 tokens/s and 23
to 27 tokens/J. The card is busy for 99 % of the time once the rows are there.

Larger pieces serve long prompts: 1024, 2048 and 4096 positions a piece reach 7000, 9700 and 11400 tokens/s
at 65536 positions.

Accuracy of the engine on the whole texts in pieces of 4096, against the same build computed on the
host (in pieces of 1024, its largest):

| Mean KL, top-1 | Card | Host |
|---|---|---|
| **code (`long`)** | **0.0241, 95.9 %** | **0.0238, 96.1 %** |
| chat | 0.0177, 95.5 % | 0.0175, 95.7 % |
| multilingual | 0.0608, 90.0 % | 0.0587, 90.2 % |

**The prefill path passes the accuracy gate**, which is on code.

**Prefill and decode continue each other's state.** Pieces of 2048 give the same result to the last digit as
pieces of 4096. On the first 2048 positions of the code text, where one piece gives 0.0296 and one by one 0.0244, 1024 positions as a piece and 1024 one by one give 0.0289, pieces and calls
of 1200, 1, 300, 8, 64 and 3 in turns 0.0290. The accuracy with limits of 9000, 5000 and 2800 MB is the same to the last
digit, the generated text the same byte for byte, also beside an application that takes 8 GB. The prompt of 1984 tokens then takes:

| Limit for the process | Time |
|---|---|
| none but Windows' grant, 9000 MB, 5000 MB | 0.34, 0.33, 0.35 s |
| 2800 MB, no slots | 4.2 s |
| beside an application that holds 8 GB and keeps using it | 1.1 s |

```
q4layers OUT/model.card REF long 3220 4096 engine             # sizes above 8 are a prefill
q4layers OUT/model.card REF deep 32768 64,512,2048 prefill    # the table of times
```

### Long contexts

`crates/chat/src/layers/keys.rs`. From 2052 positions on the block indexer runs: int8 scores of all
blocks, then the 512 best of each query, in ascending order. Of equal scores the first blocks win,
so the same input always gives the same bits. Its keys, 132 bytes a block, stay in VRAM.

**Keys and values** are int8 with a scale per row and head (`kv.glsl`), 11.4 KB a position with the MTP layer's, 11.2 GiB at 1048576. A
context of up to 32768 tokens (`QWEN_KV_VRAM`) keeps them in VRAM. A longer one has them in RAM: the card writes each new
position to VRAM and copies the blocks it touched to RAM itself. Prefill and decode then read them in different ways, because they need different amounts:

- **Prefill uploads the whole layer.** 1024 queries of the deep text choose 4100 to 4800 of the ~5200 blocks
  before the last 1024, so selecting would save little. The copy queue brings an attention
  layer's keys and values while the three delta-net layers before it compute, a third of them with each
  layer's experts: in one piece they would hold up the next layer's experts in the same queue. All
  layers share the room, 1 GiB at 1048576 positions.
- **Prefill's attention takes two neighbouring queries a workgroup** (`att_uni.glsl`, `att_t.glsl`): a first
  step merges their block lists into one, ascending, with a bit for each query that reads a block, and the
  attention goes through it in parts of 64 keys with a running maximum, so that each key and value is loaded
  once for both. Two queries read 580 to 700 blocks together where each reads 513, four 670 to 970 (from 8192
  to 32768 positions): with four the extra blocks cost more than the shared loads save past ~16k positions.
- **All its products are int8**: queries with a scale per row (`heads.glsl` with `-DQ8`), so the scores are exact integers, and
  the weights of a part, times the values' scales, as 16 bits of the query's largest one there, in two matrices of bytes. It is
  within 2e-5 of the same sums on the host; with 8 bits a weight it was 5e-3 off, since the many small weights beside a large one were lost.
  The orders of dimensions, keys and value columns in the matrices are those in which a lane's elements are neighbours in memory.
  It takes 6 % of a piece.
- **Decode reads the last 1024 blocks from a ring in VRAM and older ones from a cache** of 4096 blocks a layer.
  A block that is in neither is read from RAM in place. Beside the steps after the
  attention, the card gives those blocks slots itself, by a clock: its hand passes the slots
  used since it was there last and takes the others. The host has no part in it. Simulated on the deep text, a query misses 1 to 4
  blocks; with 2048 slots 9 to 19, with 1024 19 to 40.

The deep text repeated up to 1048576 tokens, in pieces of 4096, with 64 tokens one by one at
each length. The context is laid out for all of it from the start, which leaves 9.3 GiB for experts:

| Positions | Prefill, last piece | One token on the card |
|---|---|---|
| 4096 | 9730 tokens/s | 6.1 ms |
| 32768 | 11110 tokens/s | 6.1 ms |
| 131072 | 10940 tokens/s | 6.3 ms |
| 262144 | 10310 tokens/s | 6.5 ms |
| 524288 | 9180 tokens/s | 6.7 ms |
| 1048576 | 6800 tokens/s | 7.3 ms |

All of it takes 121 s. In a context of 262144 positions, which leaves more room for experts, prefill is up to 2 %
faster at the same depth (on the deep text). The first token after a prefill, when the cache is empty, takes 1.2 to 3.2 ms longer.

**The bus limits prefill only near the full context.** The keys and values of a layer and the missing experts of four layers
are uploaded while those layers compute: up to 524288 positions the card computes for 99 % of the time a piece takes, at 1048576 for 0.52 of 0.59 s.

**Memory in that run**, as Windows counts it: at most 14.4 GiB of VRAM, where 15.5 are allowed, and 26.6 GiB of
shared memory, which are the experts, keys and values in RAM. The process has 29 GiB of RAM in use. When Windows lowers its
grant during the run, the engine gives slots back.

With `qcli`, a prompt of 19101 tokens takes 1.71 s (11200 tokens/s, 33 to 36 tokens/J), and 600 greedy tokens follow at
153 tokens/s, 254 with drafts. After a prompt of 1033747 tokens the 155 tokens of the answer come at 84 tokens/s. It had to quote two
sentences hidden at 7 % and 62 % of the prompt and to name the file that defines a certain structure. All three were right.

**Where keys, values and experts are changes no bit of the result.** The logits at 262144 positions are the same with all of them in
VRAM, which leaves room for 5.6 GiB of experts and makes a token 2.3 ms slower. So are they with limits of
9000, 5000 and 2800 MB for the process, checked up to 12288 positions, and at 1048576 with 9000 MB (3.2 GiB of experts), where
a token takes about 10 ms. The text `qcli` writes after 18367 tokens is the same byte for byte with the last two.
The parts other than experts take 3.5 GiB then, and 5.1 GiB in the full context, so a limit below that is not kept.

**int8 costs no accuracy that can be told from noise**, at depth neither. Position by position the KL to BF16 differs from that with keys and values in f16
by 0.0004 +- 0.0006 on code, -0.0004 +- 0.0003 on chat and -0.0001 +- 0.0006 on multilingual text in prefill, and by 0.0004, -0.0002 and 0.0003 one
position a call. After 245760 tokens of source code the next 16383 have a mean loss of 0.5859 with int8 and 0.5857 with f16, after the nearest 16384 alone 0.7196
and 0.7200. The figures by depth that follow were measured with f16.

**Accuracy at depth.** The whole deep text in pieces of 4096 has a KL of 0.0328 and 93.9 % top-1. That is the build,
not the engine: on its first 8192 positions, documentation and harder than the rest, the card has 0.0402 and 91.6 %, the host
0.0417 and 92.0 %.

The first 262144 tokens of `full` have reference logits of the BF16 model. **The error does not grow with the depth**:

| Positions | KL | Top-1 |
|---|---|---|
| **all 262144** | **0.0174** | **97.0 %** |
| the first 32768 | 0.0274 | 94.3 % |
| 32768 to 65536 | 0.0120 | 97.8 % |
| 65536 to 131072 | 0.0181 | 97.1 % |
| 131072 to 196608 | 0.0168 | 97.3 % |
| 196608 to 262144 | 0.0149 | 97.6 % |

Beyond that a reference takes too long to compute, since the attention of the float model grows with the square of the length. Two other
checks go up to the full context:

- **The attention itself.** The host recomputes what the last attention layer did for single queries, in f64, from the same
  keys and values. At each length of the table above the int8 codes differ by at most one step, at most 14 of the 4096 blocks that 8 queries choose are
  others, all within one f16 rounding step of the limit, and the result differs by at most 1.3e-4 in pieces (the f16 rounding of the largest weights) and 2e-7 for
  one position.
- **What the context is worth.** The last 16383 tokens of the text, predicted after all that comes before them or after the nearest 16384
  tokens only:

| Length | Mean loss, first choice right: after 16384 tokens | after all |
|---|---|---|
| 262144 | 0.442, 88.5 % | 0.281, 92.1 % |
| 524288 | 0.690, 83.6 % | 0.596, 85.1 % |
| 1048576 | 0.534, 86.6 % | 0.345, 90.8 % |

```
q4layers OUT/model.card REF full 1048576 4096 depth     # the table of times, the attention's check, a checksum of the logits
q4layers OUT/model.card REF full 1048576 4096 context   # what the context is worth
q4layers OUT/model.card REF far 262144 4096 engine      # the error by depth
```

### Drafts

Several positions in one call cost little more than one, because most of a call's time is reading weights
and waiting between steps. So a call verifies guesses at the next tokens (`Engine::verify`,
`engine/drafts.rs`): on the card 1 position takes 5.8 ms, 2 take 6.6, 4 take 8.0 and 8 take 10.9 at 4096 positions of
context; a further position adds ~0.7 ms, of which ~0.55 ms are the routed experts it adds. Guesses come from the
context, where the last tokens occurred before, or from the model's MTP layer. Drafting is on when
`model.card` names that layer; `QWEN_MTP_N=0` and `QWEN_SUFFIX=0` turn the two kinds off.

600 greedy tokens in a chat (`qcli --generate`, `--think off`, the profile of "Speed"), in turns with plain decode, two rounds:

| | Without drafts | With drafts | Tokens a call | Tokens/J |
|---|---|---|---|---|
| code | 157 to 159 tokens/s | **252 to 263** | 2.3 | 0.93 to 1.32 |
| code after a prompt of 19101 tokens | 161 | **250** | 2.3 | 0.88 to 1.26 |
| arithmetic with explanations | 165 to 166 | **249 to 252** | 2.5 | 0.89 to 1.24 |
| prose, English | 165 to 167 | **198 to 199** | 1.5 | 0.91 to 1.02 |
| prose, German | 163 to 166 | **176 to 177** | 1.6 | 0.89 to 0.94 |
| a file printed again with a change | 161 to 162 | **622** | 7.7 | 0.88 to 2.5 |

**Drafts change the speed, not the text.** Greedy output is the same byte for byte, sampled output with the same
seed too. A position's logits are the same bit by bit in a call of any size and after wrong guesses,
with keys and values in VRAM or in RAM and down to no expert in VRAM. For that the matrix kernels for a few
positions fix the order in which they add.

- **The host's share of a call.** The output head of several positions writes into VRAM and one copy step
  moves the rows to host memory in whole lines (scattered writes across the bus cost ~0.5 ms a position); the
  sampler reads the logits where the card left them, applies penalties only to the tokens they concern and
  finds the largest by blocks; a draft's choice reads only the part of the vocabulary that was computed; the
  n-gram rows of the next call's tokens are read while the card computes the drafts. Left on the host: ~0.3 ms
  of sampling a call and ~0.3 ms of draft choices, the exchange of experts between calls (~0.08 ms).
- **Going back** takes 0.27 ms. A call keeps the recurrences' states from before it and what it fed them;
  afterwards the positions that stay run through the recurrences again, all layers side by side.
  Keys and values need nothing, what is behind the sequence's end is written again.
- **The MTP layer** runs on the card, 0.6 ms a draft. It reads the model's streams at a position and the token
  after it, so its own keys and values are one position behind. A prefill fills them at the end of each
  piece, without a measurable cost. Against its BF16 version it has a KL of 0.002 on the
  long text and 0.005 on chat, as on the host.
- **Its first draft is right for 91 % of the code text's tokens**, the second for 78 % of those after a right one.
- **Short vocabulary.** The output head is most of a draft's time. Drafts are among the first 98304 tokens, which
  are 99.9 % of source code, and the control tokens. For 256 tokens after the text had another one, they may
  be any token.
- **Length of a chain.** It ends where the next draft would lower the expected tokens per ms. The layer's
  probabilities are reliable, 5 % too high at every depth. The cost of a position is measured as
  the engine runs, because it depends on the VRAM:

| Limit for the process | Code, without drafts | With drafts |
|---|---|---|
| none but Windows' grant | 148 to 155 tokens/s | 243 to 248 |
| 9000 MB | 131 | 152 to 159 |
| 7000 MB | 109 to 111 | 107 to 110 |
| 5000 MB | 73 | 65 to 66 |

With most experts in RAM, positions that choose different experts share nothing, and drafts gain nothing.

```
q4layers OUT/model.card REF long 3220 1024 drafts      # calls taken back in part: the same bit by bit?
q4layers OUT/model.card REF long 1000 1024 mtp         # the MTP layer against the reference and the host
```

### Serving

```
qcli OUT/model.card --interactive [--ctx N] [--think off|low|high|xhigh] [--no-preserve-thinking]
qcli OUT/model.card --serve 8080 [--ctx N] [--prompt-cache-mb N]
```

The context is 262144 tokens unless `--ctx` says otherwise, up to 1048576. One request runs at a time. Both APIs, tools,
thinking and the prefix cache are those of every engine ([server.md](server.md)).

**A state** (`Engine::snapshot`, `layers/keys/saved.rs`) has two parts: 67 MB that cannot be cut (recurrences, rows before for the
convolutions, the last position's streams), and 12 MB per 1024 positions of keys, values and index codes, the MTP
layer's included. The second part is in chunks of 1024 positions that
never change once they are full. All states of a conversation share them, and a chunk that is still where the card reads it is
copied in neither direction. The bus is all a restore costs:

| | Save | Restore, same conversation | Restore after another one |
|---|---|---|---|
| 10459 tokens, 190 MB | 18 ms | 6 ms | 24 ms |
| 31227 tokens, 435 MB | 41 ms | 5 ms | 38 to 55 ms |
| 260603 tokens, 3.1 GB | 7 ms (338 for 130301 new ones) | 8 ms | 199 ms |

**Restoring is exact**: what follows has the same logits bit by bit, with keys and values in VRAM or in RAM, with a limit of
5000 MB for the process, and from disk in a server with another `--ctx`.

- A long prompt leaves a state every 16384 tokens, about what the card reads in 2.5 s. 56321 tokens with three of them on the
  way take 9.8 s, 5770 tokens/s.
- A follow-up with a tool's result of up to 300 tokens starts after 0.1 to 0.2 s: the engine goes on from its own state behind the last reply.
- **The disk tier writes nothing by default.** A state must save 30 s of prefill per GB written, and this engine saves
  at most 8 s. `QWEN_CACHE_WEAR_S_PER_GB=0` writes shared prefixes anyway: 19548 tokens come back in 0.2 s
  instead of 3.3.

A Claude Code session that reads two files, runs a test, fixes the code and runs the test again takes 10 s in 7 turns, its
opening of 21000 tokens restored from a session before.

```
q4layers OUT/model.card REF far 262144 4096 state       # ways back to a state, and whether what follows is the same
```

### Images

```
qcli OUT/model.card --generate "..." --image FILE [--image FILE]...
```

In a chat `/image FILE` attaches an image, over HTTP it is a content block, also in a tool's result.
An image is scaled to 64 to 1024 tokens (`--image-max-tokens`), the lower limit being the checkpoint's. It becomes a run of placeholder
tokens, and the vision tower's output takes the place of their embeddings. Everything else is the model's way
for text, with one exception: the rotary embedding.

- **Positions have three coordinates there**, time, row and column, and rotary pair `i` turns by coordinate `i % 3`. They are the same in
  text, and the text behind an image goes on after the largest of them. The card has the coordinates of the last 8192
  positions in a ring, which the host writes before each call. Text has the same logits bit by bit as without them.
- A block of the indexer turns by its first position, which may belong to an earlier call.
- The n-grams are those of the placeholder tokens, as in `transformers`. The MTP layer gets an image's embeddings
  as the tokens that follow.
- The images' places are part of a saved state, so the prefix cache restores a conversation without its images being encoded again.

**The tower runs on the card**, in f16 with sums, residual and norms in f32 (`crates/chat/src/vision.rs`). Time and energy
for an image, against its graphs on the NPU with the attention on the iGPU:

| Tokens | Card | NPU + iGPU |
|---|---|---|
| 256 | 34 to 38 ms, 35 tokens/J | 637 ms, 7.3 tokens/J |
| 1024 | 138 ms, 30 tokens/J | 5.3 s, 3.7 tokens/J |
| 4096 | 1.1 s, 14 tokens/J | — |

- **It takes no VRAM from the experts.** Its 0.9 GB of weights stay in RAM, read with the first image (0.2 s). A block's are
  uploaded into one of two slots while the block before computes; all of them take about 20 ms, which is what a
  small image costs at least. The slots and the work buffers, 180 MB for 1024 tokens, exist only while an image is encoded and fit into
  the reserve of the VRAM plan. If they do not, experts give slots back first.
- **Attention goes through the keys twice**, for each query's largest score and for the sums, instead of keeping scores: 4096
  patches have 270 million of them a block. The values have a column of ones, so that the sum of the weights comes out of the
  same product, and rows that only fill up a tile have a score so low that their weight is 0.
- For 560 tokens the matrices take 39 ms and the attention 17.
- After a lost device the image is encoded again with the rest of the recovery.

**Accuracy.** With an image the float model equals `transformers`: KL 0, all routes and rotary
positions the same, and the tower within 4e-6. The card's tower is 0.15 to 0.25 % away from that (cosine 0.999997), the NPU's 1.4 %.
The text `image` has three images and 538 scored positions, 2343 in all, so the block indexer chooses too. The images are the float tower's there:

| KL / top-1 | Prefill | One by one |
|---|---|---|
| card | **0.0396 / 94.1 %** | |
| card, int4 build | 0.0511 / 92.6 % | 0.0479 / 92.6 % |
| the same int4 model on the host | 0.0482 / 92.8 % | 0.0498 / 92.6 % |

The first row is the build's (trellis code); the others are int4 experts', the format before the trellis code.

The text is a chat about a screenshot and a chart, and short, so these values say how far the card is from the host and are no gate.

```
q4layers OUT/model.card REF image 2343 4096 engine      # also 1, 8 and 700
q4layers OUT/model.card REF image 2343 4096 state       # the images are part of the state
q4layers OUT/model.card REF image 2343 64,1024 tower A.png B.png A.png   # the tower against the float one, and its time
```

### Recovery

**Less VRAM.** Another application that takes VRAM lowers what Windows grants, and the engine gives experts' slots back. When the
grant rises it takes them again and fills them with what the text uses. If that turns out to have been too much, it waits 10 s before the
next try, and twice as long after every further one, up to 320 s. A server answering one request after the other:

| | Before | While it is taken | Full speed again after |
|---|---|---|---|
| 9000 MB for 30 s | 190 tokens/s | 30 in the first 15 s, then 83 | 20 s |
| 14500 MB for 25 s | 220 tokens/s | 50 to 75 | 25 s |

**A lost card.** The driver gives up a device after a fault, and a job that does not return within 30 s counts
as lost too. `session.rs` then loads the model again (3.2 to 4.1 s) and feeds the sequence again: from the last saved state that the prefix cache still
has, else from its start, images included. Then it repeats the step that failed, so a request takes longer but does not fail. It keeps trying for
`QWEN_GPU_RECOVER_SECS` (15; 0 turns recovery off), after which the request fails and the next one tries again.
The text is not guaranteed to be the one without the loss, because tokens that were decoded one by one are fed again as a
prefill: over 24 positions behind 9 losses KL 0.0009, with the same first choice everywhere.

After about four faults within half a minute the driver hides the card from all programs for a minute or two.

```
q4layers OUT/model.card REF long 3220 512 lost          # one real loss and several simulated ones
```

### Swapping

Weights never change, so a swap is an upload only: RAM keeps all experts
(15 GiB), and a VRAM slot is simply overwritten. One expert is 1.6 MB, one
layer's experts 0.4 GB.

**Prefill swaps partially.** The experts that VRAM lacks pass through two sets of
slots once per piece. The alternatives for 27 % of the experts in RAM, as time
added to the expert passes of all 40 layers:

| Tokens in the piece | Expert passes, all in VRAM | Partial swap | NPU + iGPU, at best | Card reads them in place |
|---|---|---|---|---|
| 512 | 38 ms | +54 ms | +26 ms | +150 to 230 ms |
| 1024 | 51 ms | +41 ms | +43 ms | +190 to 280 ms |
| 2048 | 78 ms | +22 ms | +34 ms | +230 to 350 ms |
| 4096 | 116 ms | +9 ms | +34 ms | +270 to 400 ms |
| 8192 | 193 ms | +7 ms | +25 ms | +310 to 450 ms |
| 16384 | 347 ms | +6 ms | +10 ms | +390 to 520 ms |

(The last column differs that much between two runs.)

- The swap column counts expert passes only. In a whole layer the upload (94 ms)
  also hides behind the recurrence, the attention and the dense products, ~78 us a
  token, so from 2048 tokens on little of it should remain. The other columns
  cannot hide there: those experts are known only after the layer's router ran,
  and the next layer waits for their sum.
- For small pieces, uploading only the experts the router chose is cheaper, up to about 300
  tokens ("Prefill").
- "At best" is a perfect split between NPU and iGPU beside the card, without
  moving activations and results. With 35 % of the experts in RAM, as finer
  scales would leave, it becomes +95 ms at 4096 tokens, while the swap's upload
  grows by a third.
- Swapping everything needs pieces of 16384 tokens to hide and is never faster.

**Decode does not stop for a miss.** The card reads a missing expert in place, 28 us.
The same expert takes the iGPU 0.14 ms and the NPU 0.27 ms, after a round trip to
the host that alone costs more than the read. Between two tokens the host, which
learns the routing when the token is done, uploads the missed experts over those
not used for longest. That cuts the misses to a quarter ("Expert use").

**Nothing is exchanged between the phases.** Filling VRAM with another set of
experts takes 258 ms (10.9 GiB at 45 GB/s), but there is no need to: decode goes
on with what is there, and its own exchanges adapt the set within a few hundred tokens.

## The discrete GPU

What the RTX 5070 Ti reaches on this model's shapes, measured apart from any
engine: `cargo run --release -p offload --features vulkan --example matbench
-- xfer vread peak gemm gemv chain contend`. Every matrix form is checked
against f64 products first. Rates repeat within 2 % between rounds, power does
not always, hence the ranges. Power is the whole board's.

**Transfers.**

| | Rate |
|---|---|
| RAM to VRAM, blocks from one expert (1.6 MB) up | 46-51 GB/s |
| the same in blocks of 64 KiB | 27 GB/s |
| VRAM to RAM | 34-40 GB/s |
| one expert, with submission and wait | 80 us, 34 us of it the copy |
| a layer's 256 experts in one submission | 8.8 ms |
| a shader reading VRAM | 850-890 GB/s |
| a shader reading host memory in place, scattered 4 KB pieces | 19 GB/s |
| the same, whole experts in the decode products | 36-56 GB/s |

- The source may be the process's own pages, imported. They are 5 % slower
  than memory from the driver and need no second copy.
- Uploading at full rate slows the card's work by 2-3 % (GEMM), 4 % (GEMV) or 7 % (a
  pure read of VRAM), and the upload loses at most 8 %. Uploads can run beside
  the compute.
- A sustained upload draws ~70 W.
- Reading weights in place from a shader depends on the access pattern. Whole
  experts come at the copy engine's rate, scattered pieces at less than half of it.

**Prefill products**, in 10^12 multiply-adds per second (TMAC/s):

| | Cooperative matrix, int8 activation | Cooperative matrix, f16 activation | dp4a, int8 activation |
|---|---|---|---|
| ceiling without memory traffic | 174 | 50 (100 with sums in f16) | 35 |
| int4 expert, gate and up, 64 tokens | 38 | 28 | 23 |
| ... 128 tokens | 59 | 33 | 23 |
| ... 512 tokens | 72 | 38 | 24 |
| int4 expert, down, 128 tokens | 53 | 32 | 23 |
| int8 dense, 2048 tokens | 64 | 37 | 24 |
| 10^9 multiply-adds per joule (128 tokens and more) | 180-350 | 110-175 | 78-89 |

Cooperative matrices win everywhere, on energy too. The int8 form is the
fastest. The f16 form takes the activation as it is, without the rounding
error of int8, and still beats dp4a by a fifth to a half, at up to three quarters of its ceiling. The
int8 form stays far below its own, so loading the operands is what limits it. At 16 tokens an
expert the rate falls to 9-10 TMAC/s: prefill pieces must be large enough to
give an expert many tokens.

**Decode products** (one token, weights read once):

| | f32 activation | f16 | int8, dp4a |
|---|---|---|---|
| int4 gate and up, long run | 770 GB/s | 815 GB/s | 845 GB/s |
| int4 down, long run | 537 GB/s | 518 GB/s | 677 GB/s |
| int8 dense, long run | 846 GB/s | 853 GB/s | 856 GB/s |
| 8 experts' gate and up, waiting for the step before | 14.7 us | 13.5 us | 11.8 us |
| 8 experts' down, the same | 10.5 us | 10.4 us | 8.2 us |
| one dense 2048 x 2048, the same | 7.7 us | 7.3 us | 6.4 us |

- A long run reaches the memory's rate in every form but the down matrix, whose
  rows of 256 bytes leave half of a subgroup's lanes without work.
- A decoded token is made of small steps that wait for each other. They reach
  400-710 GB/s, so merging steps is worth as much as a faster kernel.
- int8 draws 165-240 W where the float forms draw 180-290 W.
- Verifying 2 to 8 positions at once costs little with int8 (8 positions of a dense
  matrix: 1.1 times the time of one), and much more with float activations
  (1.3 to 1.9 times). For the experts' down matrix at 8 positions, cooperative
  matrices are twice as fast as dp4a.

What follows for the placement, computed from these rates and not measured:
one pass of all 15 GiB of experts over the bus takes ~0.35 s, the ~4 GiB that
do not fit ~0.1 s. The ~2.3 billion multiply-adds of a token (attention scores
excluded) take ~40 us in prefill. A piece of 4096 tokens would thus compute
for ~0.15 s, longer than the partial swap beside it, and a complete swap would
need pieces of about 9000 tokens to hide. A decoded token reads 2.8 GB, 3.3 ms
at the memory's rate, which small steps will lengthen. The next section measures
the parts of this that are the model's own.

### The model's own work

Single steps of a layer with the model's shapes and random weights, on the
routing and the selected blocks of the reference texts. Every step is checked
against f64 results. Two rounds agree within 3 %.

```
matbench expert token recur attn index swap place --ref REF
```

**Routed experts of a prefill piece**, the whole pass: the activation
converted, each expert's tokens gathered, gate and up with SwiGLU, down, the
weighted sum. All experts in VRAM:

| Tokens in the piece | int8 activations | f16 activations |
|---|---|---|
| 512 | 80 us a token, 12.7 TMAC/s | 90 us, 11.2 |
| 1024 | 53 us, 19 | 66 us, 15 |
| 2048 | 36 us, 28 | 49 us, 21 |
| 4096 | 27 us, 37 | 40 us, 25 |
| 8192 | 23 us, 43 | 37 us, 27 |
| 16384 | 21 us, 48 | 35 us, 29 |

(Microseconds a token over all 40 layers.) An expert sees few tokens of a small
piece, half of them fewer than 57 of 4096, so small tiles limit the rate. The two
products take about 80 % of the pass from 2048 tokens on.

**Experts swapped in**, 40 passes while the next layer's experts upload into a
second set of slots, against all experts in VRAM:

| Tokens in the piece | 27 % of the experts swapped | all swapped |
|---|---|---|
| 512 | 2.3 times the time | 8.5 times the time |
| 1024 | 1.8 times | 6.4 times |
| 2048 | +30 % | 4.7 times |
| 4096 | +8 % | 3.2 times |
| 8192 | +3 % | 1.9 times |
| 16384 | +2 % | +7 % |

27 % is about what 15.5 GiB leave out. Only the expert passes compute here, so in a
whole layer more of the upload hides. The partial swap is nearly free from
pieces of 4096 tokens on, the complete one at 16384.

The prefill kernels can also read experts from host memory (`place`, on every
layer's own routing), but a tile of up to 64 tokens then takes 0.08 to 0.13 ms, 12 to 21 GB/s.
That is less than half of the copy engine's rate, so prefill copies.

**Routed experts of one token**: 1.22 ms for 40 layers, 30 us a layer (routing 4,
gate and up 14, down and sum 12). Both products merge what follows them: SwiGLU
runs in the gate and up kernel, and the down kernel gives a subgroup 4 rows of
all 8 experts, which keeps its lanes busy despite the short rows and yields the sum.
For experts in RAM:

| | Cost |
|---|---|
| read in place by the same kernels | 28 us an expert, up to 20 of the token's 320 |
| the same, 80 and 320 of them | 35 and 43 us an expert |
| copied to VRAM after the host read the routing | 38 us for every layer that waits, with or without a miss, then 77 us for the first expert and ~34 us for each further one |

So decode does not swap: the host cannot know of a miss without stopping the card in
each layer, which costs more than the misses. With the ~95 % of "Expert use" in
VRAM, ~16 experts a token miss, 0.45 ms in place.

**Delta-net recurrence** (32 heads, f32 states), step by step: 20 us a token over the 30
layers for 1024 positions, 6 us a layer for one or two tokens, 10 us for eight. A subgroup
keeps 4 columns of a state in registers for the whole piece. Loading the next
position's inputs while the current one computes saves 26 %.

Prefill takes blocks of 16 positions as matrices instead (`recur_inv.glsl`, `recur_big.glsl`), 2 us a token. Within a block the
updates are a triangular system that depends on keys, queries and rates alone, so a first step inverts those of all blocks
at once; a second goes through the blocks with 26 products of 16 x 16 tiles each. States and sums are f32, factors f16. A layer's error
against BF16 is that of the steps. The bits are others, so calls of up to 8 positions, which must have the same bits in any size, keep the steps.
The convolution before it takes 16 positions a lane (`conv_big.glsl`), so that it loads a row once and not for each of the four that read it: a quarter of the time.

**Attention** over the 512 selected blocks and the incomplete one:

| | Cost |
|---|---|
| prefill, 1024 queries | 26 us a token over the 10 layers |
| one query | 37 us a layer |
| four or eight queries | 46, 55 us a layer |
| one query, 16 or 64 of its blocks in RAM, read in place | ~0.25 us a block |
| one query, all blocks in RAM | 160-170 us a layer |

Prefill uses a cooperative matrix kernel for two queries a workgroup ("Long
contexts"), 5 us a token. For one query that leaves the card idle, and three steps of many
small workgroups take less than half the time.

**Block indexer**, int8 scores and the exact 512 best:

| Context | Prefill, a token over the 10 layers | One query, a layer |
|---|---|---|
| 32768 | 1.6 us | 12 us |
| 262144 | 7.3 us | 26 us |
| 1048576 | 31 us | 66 us |

**Consecutive tokens select nearly the same blocks.** On the deep text, a query
past position 8192 chose 1 to 32 blocks that none of the 64 queries before it
had chosen, on average (four layers looked at). From position 16384 on, only a quarter
to a third of the selected blocks lie in the last 1024 positions, and about half
in the last 4096. So keys and values in RAM need a
cache of recently selected blocks in VRAM, not only a window of recent
positions. A block is 4.2 KB.

**Sums**, computed from these rows and the rates above: a prefill token in
pieces of 4096 takes ~75 us for experts, recurrence and attention at 32768
positions, plus ~30 us for the dense products. A decoded token takes ~2.2 ms
without the dense products and the output head, whose 2.3 GB add 3 to 6 ms. Dense
work, not the experts, is the larger part of decode.

**What int8 activations cost**, the float model on the long text with nothing
but the inputs of its products rounded, one scale per row:

| Rounded | int8 | int8 after a Hadamard transform | f16 |
|---|---|---|---|
| routed experts | 0.0108, 97.0 % | 0.0082, 97.5 % | 0.0041, 98.1 % |
| the same, mixers, router and shared expert | 0.0188, 96.9 % | 0.0119, 97.0 % | 0.0060, 98.3 % |

(Mean KL divergence and top-1 agreement. The hyper-connections' inputs stay
float.) Even f16 is visible, because small errors change routes and later layers
amplify that. int8 without the transform nearly uses up the target of 0.02
before any weight is rounded. The transform, which the weights must be stored
for, costs the expert pass 1 %, and its int8 times above include it. f16 halves
the remaining error, at 1.5 times the pass from 4096 tokens on. How these errors add to
those of int4 weights: "Quantization". The one-token kernels above use f16.

## The NPU and the iGPU

The same work on the processor's own devices: Flash-Next's graphs and iGPU
kernels, built for this model's sizes. Only their speed was measured. The iGPU
kernels were also checked against f64 results, the graphs were not.

**A prefill piece of 256 positions**, one layer:

| Job | Device | Time |
|---|---|---|
| delta-net layer up to the recurrence / after it, all on the NPU | NPU | 5.4 / 5.6 ms |
| the same without what the iGPU can take | NPU | 2.0 / 3.0 ms |
| the two hyper-connections of that layer | iGPU | 4.1 ms |
| recurrence | iGPU | 1.3 ms |
| attention layer up to the attention / after it | NPU | 5.2 / 5.5 ms |

With both devices busy all the time, a delta-net layer takes 5.2 ms. The 40 layers then
cost 1.0 ms a token, without the attention itself.

**Routed experts.** The NPU runs jobs of 32 slots, a slot being one expert with up to
8, 16, 32 or 64 tokens: 2.3, 2.5, 2.7 and 3.8 ms, 1.7 TMAC/s when full. The iGPU
reaches 0.7 to 1.0 TMAC/s. On the routing of the deep text at 4096 tokens a piece, that
makes 0.7 ms a token on the NPU, 1.1 ms on the iGPU and at best 0.43 ms on both. The
card takes 27 us.

**One token**: a delta-net layer's graphs take 2.5 ms, an attention layer's 2.1 ms, the 8
experts 0.6 ms, together ~0.12 s over 40 layers without recurrence and
attention.

The processor draws 22 to 34 W in all of these, the card 230 to 310 W in its expert
passes. The card is done so much sooner that a prefill token costs about the same
energy on both: ~36 mJ on NPU and iGPU, ~30 mJ on the card (computed from these figures).

## Reference points

Checking a quantized build must not need the 113.6 GB checkpoint. One run of
the BF16 model in f32 (49 min) writes a set of reference points next to the
build output (49 GB, with `chat`, `multi` and `far` 73 GB), and every later check reads only those:

| Content | Checks |
|---|---|
| token ids of the check texts: `short` (256), `long` (3220), `deep` (32768), `chat` (8188), `multi` (7702), `full` (1048576) and `far`, its first 262144; `image` (2343) with three images | the inputs of every check |
| which positions of a text count: in `chat` and `multi` those that predict the assistant's tokens (6362 and 6431) | the same |
| residual streams before and after each layer, the MTP layer included, at all positions | one quantized layer, fed the reference's input |
| router choices and weights per layer | that rounding did not change the routing |
| block indexer choices at the attention layers | sparse attention past 2051 tokens |
| input of the output head at all positions, and the BF16 head: together the logits | KL divergence and top-1 agreement of the whole model |
| n-gram rows and the embedding layer's output | hashing and the disk table |
| expert counts over the calibration texts | which experts go to VRAM |

`crates/cardbuild/src/flash/refpts.rs` writes the set, describes its files and
holds the checks. A model to check implements its trait `Candidate`, which the
float model does.

```
nbcheck q4-ref BF16_DIR REF short=IDS.txt long=IDS.txt deep=IDS.txt   # a new set
nbcheck q4-ref BF16_DIR REF chat=IDS.txt,SCORED.txt                   # one more text
nbcheck q4-ref BF16_DIR REF image=IDS.txt+A.png+B.png                  # with images, through the float tower
nbcheck q4-ref BF16_DIR REF far:logits=IDS.txt                        # only what its logits need (`H.f32`)
nbcheck q4-check REF TEXT layers BF16_DIR [L...]   # layers, each on the reference's input
nbcheck q4-check REF TEXT run BF16_DIR             # all layers in sequence, then the logits
nbcheck q4-check REF TEXT logits FILE.f32 [P0]     # an engine's logits, no checkpoint
nbcheck q4-check REF TEXT quant OUT L...           # a build's layers (40: MTP), no checkpoint
nbcheck q4-check REF TEXT model OUT                # a whole build, from token ids to logits and MTP
nbcheck q4-counts REF OUT                          # the expert counts of a build on other calibration texts
```

(`nbcheck` is `cargo run --release -p cardbuild --features vulkan --example
nbcheck --`.) A layer check reports the error relative to what the layer adds
to the streams, its 99th percentile over the positions, the routed experts
that differ with their routing weight, and the selected blocks that differ. A
check of the logits reports the mean, 99.9th percentile and maximum of the KL
divergence, the top-1 agreement and whether the gate below is met.

The float model reproduces the set exactly: all 41 layers on the long text,
layers 2, 3, 39 and the MTP layer on the deep one, the whole model on the
short one. The logits of `transformers` pass on the short and the long text
(KL 0.000000 and 0.00027, the latter explained below). The deep text has no
such independent check: one layer's attention scores would take 64 GiB in
`transformers`, with copies more than the machine's memory.

The float model is `crates/cardbuild/src/flash/refm.rs`, shared with
Qwen3.8-Flash-Next: it takes the sizes from the checkpoint's `config.json`
and runs one layer at a time. It agrees with `transformers` 5.26 to rounding,
on a 256-token text and on one of 3220 tokens, where the attention is sparse:

| 3220 tokens | each layer fed the reference's input | all 40 layers in sequence |
|---|---|---|
| residual streams, relative error | below 2e-6, but 6e-4 and 4e-4 in two layers where one expert differs | grows to 6e-2 |
| routed experts that differ | 2 of 1.03 million | up to 2.5 % in a layer |
| selected blocks that differ | 3, in 3 queries | up to 0.4 % of the keys in a layer |
| KL divergence, top-1 agreement | 0.000000, 3220 of 3220 | 0.00027, 3214 of 3220 |
| MTP layer: KL divergence, top-1 agreement | 0.000000, 3219 of 3219 | 0.00042, 3214 of 3219 |

Two experts or blocks with almost equal scores can change places by rounding
alone, and the following layers amplify that. So a layer is judged on the
reference's input, and a KL divergence of about 0.0003 over the whole model
is the noise between two correct implementations.

`transformers` has no MTP layer. Its reference joins that library's attention
layer and final mixer, loaded with the MTP weights, with the input fusion of
SGLang's implementation: the main model's streams after token t and the
embedding of token t + 1 predict token t + 2. On the long text its first
choice is the main model's in 2854 of 3219 positions, which confirms that
arrangement. To repeat the check (`NB_FORCE=1` feeds each layer the
reference's input):

```
python crates/npu/scripts/qwen4_ref.py BF16_DIR IDS.txt LOGITS.f32 --mtp --dump DIR
NB_FORCE=1 NB_REF=DIR cargo run --release -p cardbuild --features vulkan --example nbcheck -- flash-ref BF16_DIR IDS.txt LOGITS.f32
```

The calibration texts are frozen files, as for the other builds: the seven in
`crates/cardbuild/calib`, 89391 tokens (code and documentation 43 %, conversations 41 %, poetry 16 %). They share no passage with the check
texts, which are kept as token ids in the set: documentation (short), Rust
source (long), documentation, a shader, Python and Rust (deep), 14
conversations of the smoltalk test split (chat), and 27 questions with answers in
14 languages from the Aya dataset (multi). The last two are in the model's chat
format with thinking off. `full` is this repository's source code and documentation, without the files that share
passages with the other texts. It has no reference of its own, and that of `far` is for logits only (2 GB, written in under 2 hours).

### Expert use

The 10240 routed experts of the 40 layers, ranked by how often the calibration
texts use them, and the share of the check texts' expert reads that the most
used ones cover:

| most used | short | long | deep | chat | multi |
|---|---|---|---|---|---|
| 50 % | 84.5 % | 84.1 % | 81.1 % | 70.4 % | 67.9 % |
| 70 % | 95.0 % | 93.9 % | 93.0 % | 87.7 % | 86.7 % |
| 75 % | 96.4 % | 95.5 % | 95.0 % | 90.7 % | 90.1 % |
| 80 % | 97.6 % | 97.0 % | 96.7 % | 93.3 % | 93.0 % |

With ~11 of 15 GiB of the experts in VRAM, a fixed set would thus serve about
95 % of the reads on code and 90 % in conversations. 6 experts see no calibration token
and 19 fewer than 16.

**A set that follows the text serves 99 %.** Simulated on the routing of the check texts
as if they were decoded, with the routing of a token known only when the token is done
(`nbcheck q4-experts REF TEXT FROM`). The deep text from token 8192 on, of 320
reads a token:

| How the set is chosen | 65 % in VRAM | 73 % | 80 % | Exchanged a token (73 %) |
|---|---|---|---|---|
| fixed, by the calibration texts | 31.8 misses | 20.0 | 11.5 | 0 |
| fixed, by calibration and prompt | 14.9 | 9.4 | 5.4 | 0 |
| fixed, the best possible for what follows | 9.5 | 5.1 | 2.5 | 0 |
| a miss replaces the expert unused for longest | 5.0 | 2.7 | 1.4 | 2.7 |
| scores that halve every 512 tokens | 8.2 | 4.7 | 2.5 | 1.3 |

Replacing the expert unused for longest needs no tuning and has the fewest misses of
the sets that can be had. On this text, which changes its subject, it beats even the
best fixed one. At 73 % it saves ~0.24 ms a token of misses for 4 MB of
uploads beside the compute. Started from the calibration's set without any
prompt, it averages 7.4 instead of 13.3 over the 256 tokens of the short text, 2.9 instead of 16.4
over the long one, 2.3 instead of 33.7 on `chat` and 2.3 instead of 35.8 on `multi`.

**Accuracy gate**, against BF16 on the long text, which is code, for the prefill path
and the decode path separately:

| | Limit | Target |
|---|---|---|
| mean KL divergence | 0.03 | 0.02 |
| top-1 agreement | 94 % | |

The 99.9th percentile of the KL divergence is recorded with them, because a
mean hides rare large errors. The limits are our choice. Published quantizations of
this model report, on their own texts, 0.059 and 90.4 % (`Q4_K_M`), and for another
int4 form 0.071 over all texts, 0.014 on code and 0.124 on multilingual text.
Qwen3.8-Flash-Next's NPU build, with int4 experts and dense int8, is at 0.05 and 94 % on the long text.

Chat (`chat`) and multilingual text (`multi`) are checked and reported too. They do not
decide the gate: code is the main use, so it weighs most.
A short test with real tool calls complements the gate before a release.

**One quantized layer**, fed the reference's input on the long text, may have an
update error of 0.15 and 2.5 % other experts. The 40 layers of the build and its MTP layer,
with the prefill's activations, have 0.02 to 0.13 and 0.3 to 2.2 %, and together they
pass the model's gate. On other texts one position can carry the figure:
the first token of the short text is 73 % of what layer 39 adds there, and alone
raises its error to 0.20.

## Quantization

```
qcli BF16_DIR --card-build OUT [--card-steps emb,ngram,weights,vis,sets]
```

| File | Content |
|---|---|
| `config.json`, `tokenizer/` | the checkpoint's |
| `emb_table.f16` | the token embeddings (1.0 GB) |
| `ngram.bf16` | the n-gram table in one file (41 GB), also what the calibration reads |
| `layer-NN.safetensors` | one layer: experts, their scales, how many calibration tokens each expert saw, dense matrices, vectors (454 MB) |
| `mixer.safetensors` | the final mixer |
| `head.safetensors` | the output head (0.5 GB) |
| `mtp.safetensors` | the MTP layer, like any other layer, with its input fusion (461 MB) |
| `vision.safetensors` | the vision tower, f16 (0.9 GB) |
| `model.card` | names the parts for the engine ("Loading") |
| `cal/` | the build's own state, not needed afterwards |

The finished model does not need the checkpoint: `q4-check ... model` reads nothing
else. The MTP layer is calibrated on the float model's streams after the last
layer. The vision tower is Qwen3.8-Flash-Next's with another output size. It is not quantized: f16 holds
the checkpoint's bf16 values exactly unless they are tiny. Its merger has the exact GELU, unlike
the blocks: with the tanh form the output is 1.2 % off.

**The chosen format:**

- **Routed experts**: 4 bits a weight in a trellis code, one scale per row, encoded with GPTQ's
  feedback on the calibration texts ("A trellis code for the experts"). Gate and up share the
  statistics of all tokens, down has its expert's own. Files with int4 experts still load.
- **Dense matrices and output head**: int8, one scale per row, GPTQ (the head and the
  hyper-connections' first matrices are rounded to nearest). The router stays as it is.
- **The hyper-connections' first matrices are balanced** (`weights::matrices`): every column is divided by its largest weight, relative to the mean of these. The norm before the matrix
  takes that up in its weights, the injection weights and the mix (`NAME.gain` in the file), which read the normed streams too, take it back, so in float nothing changes. In int8 a few columns with large weights would
  set the scales of all rows. It halves the error of the matrix's output on Qwen3.8-Flash-Next ([flash-next.md](flash-next.md) "Precisions"). `--card-build` does it for both models. Files without gains still load. Those with
  gains name their format `...-balanced`, so that a program that does not know them refuses them.
- **The attention's keys are prepared for int8** on the calibration texts. What a channel is on average is taken off before the rounding (`attn.k_mean`): the same offset for all keys does not change a softmax. Not for the 64 rotated
  channels, whose average turns with the position. Then each channel is divided by its root mean square to the power 0.625, which the norms' weights of keys and queries carry. The error of the scores falls by 14 % in the
  layers of Qwen3.8-Flash-Next and to a 26th in its MTP layer, where two nearly constant channels are 60 and 90 times as large as the others.
- **Neither changes the accuracy of Qwen4-35B-A3B**: on code, averaged over four ways to flip the last bits of the embeddings, 0.0236 with them and 0.0240 without in prefill, 0.0235 both in calls of 8; its MTP layer has 0.0013 instead of 0.0016. Other figures of this document
  are of a build without them.
- **Basis**: every matrix is stored for the Hadamard transform of its whole input, but
  the hyper-connections' first ones. An input whose width is no power of two is transformed
  in blocks of the largest one that divides it.
- **Prefill activations**: int8 with a scale per row in that basis, for the
  experts and the dense matrices. The router and the hyper-connections take
  theirs as they are. The files suit f16 activations too.

**An expert is 1.5 MiB in one piece**: gate, up, down. The experts are a layer file's
first tensor and start on a page, so the same bytes serve on disk, in RAM, where the
card imports them, and in VRAM. Gate and up rows are stored in the order in which the
down product wants its activation. The card's kernels compute two such layers as f64
code does, from VRAM and from imported RAM, at the speeds above:
`matbench expert token --layer FILE`.

A build that was stopped goes on where it was, with the same result byte for byte.

**The build runs on the discrete GPU** (`cardbuild::gpu`, `qwen4::oncard`), in f32 with kernels of its own
(`crates/cardbuild/src/shaders`). It takes 19 minutes once the n-gram table is copied ("The encoder"). Without a card,
or with `--card-no-gpu`, the cores do the same, far slower, since their encoder takes seconds an expert; they stay the
reference. int4 experts take a little over 7 minutes on the card and about an hour on the cores, with the local search of
"Better rounding of the experts" 14 minutes and more than 3 hours. One layer with int4 experts, 89391 tokens:

| Seconds | Cores | Card |
|---|---|---|
| float forward | 56 | 5.5 to 7.5 |
| dense matrices: statistics, factors, GPTQ | 18 to 21 | 1.5 |
| experts: statistics, factors, GPTQ | 10 | 1.7 |
| and their local search | 197 | 10.4 |

Reading the next layer (0.6 s) and writing the last one (0.7 s) hide behind that. Layer 1 takes 11 s more, since its
n-gram part runs on one core.

- **Activations stay in RAM**, the experts of a layer pass through VRAM up to 16 at a time, and each does all
  its tokens at once. The card takes up to 9 GiB, at least 3, within the limits of "Requirements".
- **The cores keep** the choice of experts and keys, and the factors of the statistics: 0.8 s of a layer's
  20, so a version for the card could gain 4 % at most.
- **Same result as the cores' but for rounding**: the streams after a layer are 3e-4 off, 4 of 89391 tokens
  take another expert, 0.01 to 0.02 % of the experts' codes differ and at most 0.4 % of a dense matrix's.
- **Same bytes from build to build**: every kernel adds in a fixed order, whatever the VRAM. Checked with
  whole builds: without and with a limit of 4000 MB, and one that lost its card three times against an undisturbed one.
- **A lost card or too little VRAM** does not end a build: the step is tried again on a new device, up to six times in
  two minutes. What the failed step had changed is computed again from the last saved streams.
- **More calibration text**, timed on layer 20 with the texts repeated: twice as much takes 37 s a layer instead of 20, four
  times 86 s, so a build with the search about 26 and 60 minutes. The experts' search grows fastest.

**Accuracy of the build**, run from its own files on the host and in the engine on the card (mean KL divergence and
top-1 agreement with BF16; prefill in pieces of 4096, decode in calls of up to 8 positions, which give the same bits as one; the
host decodes with float inputs for the dense matrices, the card with int8 ones, and has float keys and values, the card int8 ones):

| Text | Prefill, host | Prefill, card | Decode, host | Decode, card |
|---|---|---|---|---|
| **code (`long`)** | **0.0238, 96.1 %** | **0.0236, 95.6 %** | **0.0222, 95.9 %** | **0.0208, 96.1 %** |
| chat | 0.0175, 95.7 % | 0.0181, 95.5 % | 0.0166, 95.6 % | 0.0182, 95.9 % |
| multilingual | 0.0587, 90.2 % | 0.0590, 90.4 % | 0.0565, 90.3 % | 0.0594, 90.0 % |

Code passes the gate in both phases, and so would chat; multilingual text misses it, with a third less KL than int4.
All 41 layers are within their limits. The MTP layer on the reference's streams has 0.0025 on code, so nearly all of
its error on the model's own streams comes from the layers before it.

The tables below measure int4 experts calibrated as stated, the format before the trellis code.

**What the calibration texts contribute.** int4 experts by GPTQ in `nbcheck q4-trial`, calibrated
on the first texts only (`calib=TOKENS`):

| Calibration | Code | Chat | Multilingual |
|---|---|---|---|
| code, documentation, poetry and four chats, 56215 tokens | 0.0244, 95.3 % | 0.0352, 93.8 % | 0.1172, 86.7 % |
| and 33 English conversations, 68176 | 0.0239, 95.9 % | 0.0301, 94.3 % | 0.1059, 87.4 % |
| **and 73 in 16 other languages, all 89391** | **0.0243, 95.7 %** | **0.0288, 94.8 %** | **0.0951, 87.9 %** |

A fifth less error on chat and multilingual text, none of it at the cost of code. The
conversations come from another source than those of the check texts. Two builds whose
calibration differs in two words are up to 0.0008 apart on code and 0.004 on multilingual text, so
smaller differences mean nothing.

**How the format was chosen.** These comparisons were calibrated on the first 56215 tokens. All variants ran through the whole model at once, on
the long text (`nbcheck q4-trial`). First the experts alone, everything else float:

| Experts | KL | Top-1 | Size | Expert passes, 4096 tokens |
|---|---|---|---|---|
| rounded to nearest, a scale per row | 0.0282 | 95.4 % | 15.1 GiB | |
| **GPTQ, a scale per row** | 0.0241 | 96.0 % | 15.1 GiB | |
| GPTQ, a scale per 32 weights | 0.0223 | 95.8 % | +1.9 GiB | +16 % |
| GPTQ, scale and offset per 32 weights | 0.0168 | 96.4 % | +3.8 GiB, or +1.9 packed as in `Q4_K` | +30 % |
| `Q4_K`-like, no calibration | 0.0217 | 95.7 % | +1.9 GiB | |

Then with the dense matrices int8 and the activations rounded:

| Experts | Activations: experts / dense | KL | Top-1 |
|---|---|---|---|
| scale per row | float | 0.0242 | 95.6 % |
| scale per row | f16 / f16 | 0.0235 | 95.6 % |
| scale per row | int8 / f16 | 0.0235 | 95.5 % |
| **scale per row** | **int8 / int8** | **0.0253** | **95.4 %** |
| scale per 32 weights | int8 / f16 | 0.0232 | 95.6 % |
| scale and offset per 32 weights | int8 / f16 | 0.0176 | 95.8 % |
| float | int8 / f16 | 0.0116 | 97.5 % |

The same on three kinds of text, everything but the experts as in the build:

| Experts | Code | Chat | Multilingual |
|---|---|---|---|
| **GPTQ, scale per row** | **0.0244, 95.3 %** | **0.0352, 93.8 %** | **0.1172, 86.7 %** |
| GPTQ, scale per 32 weights | 0.0201, 96.1 % | 0.0250, 94.9 % | 0.0886, 88.7 % |
| GPTQ, scale and offset per 32 weights | 0.0183, 96.2 % | 0.0219, 95.5 % | 0.0745, 89.4 % |
| `Q4_K`-like, no calibration | 0.0232, 95.7 % | 0.0196, 95.5 % | 0.0668, 89.5 % |
| float | 0.0116, 97.1 % | 0.0076, 97.2 % | 0.0287, 93.2 % |

- One scale per row was kept, because code weighs most and the formats are close there. The
  price is paid elsewhere: on chat and multilingual text finer scales with offsets lower the
  KL by 36 to 44 %.
- At 32 weights a scale, the calibrated formats lead on code and the uncalibrated one on chat and
  multilingual text. There it still leads int4 per row calibrated on all texts. Finer
  scales calibrated on all texts are not tested.
- int4 per row meets the limit of 0.03 and misses the target of 0.02. Only scales
  with offsets meet the target (on code). They would cost about 8 % of the prefill, and the
  additional 1.9 GiB about twice the misses in decode (both computed). Speed comes first here.
- A mean KL is uncertain by about 0.0015 here, because few positions
  carry most of it. Differences of that size, as between f16 and int8, mean little.
- int8 experts' activations cost nothing measurable. For the dense products int8
  changes more routes than f16 (96 against 5 of 25760 in one layer) but computes 1.7
  times as fast.
- The errors do not add up: half of the final KL is there with float experts.
- On one layer, statistics of an expert's own gate and up inputs, tokens weighted by their
  routing, scales searched by GPTQ's own error and a scale per 128 weights gained 0 to 6 %.
- The hyper-connections' second matrices need GPTQ: their 256 inputs are strongly
  correlated. With it and the exact router, the dense matrices' error in one layer
  fell by half, and the routes that change from 339 to 100.
- The int8 head costs a KL of 0.00004.

### Better rounding of the experts

GPTQ decides a row's codes one after the other and never goes back. Two methods that do were
tried in int4, so neither changes the files, the kernels or the speed. **The trellis code below gains more and is the
build's**; int4 by GPTQ (`gptq`) and with the local search (`search`) can still be chosen.

- **Learned rounding**, after the idea of GSQ (Dadgarnia et al., arXiv 2604.18556, CC BY 4.0). Written from
  the paper, its code was not read. Each weight may take a code next to its first one. A
  logit per candidate is trained by gradient on the error of the whole expert, with Gumbel noise on the choice that
  fades until one candidate is left. Its code is not kept.
- **Local search**: one code at a time moves by one step if that lowers a quadratic error. For `down` that
  is the error of the output, with the activations that the rounded gate and up really make. For
  a gate or up row it is the error of the activation to first order, token by token, weighted by
  `down`'s columns, plus the error over all experts' tokens. Every row is computed by itself in an order drawn from
  a fixed seed, so the result is always the same (`cardbuild::search`).

Squared error of single experts' outputs against GPTQ's, trained on four fifths of the calibration
tokens, on the rest:

| | Training tokens | Held-out tokens | Time an expert, on the cores |
|---|---|---|---|
| rounded to nearest | +95 to +150 % | +13 to +65 % | |
| learned, with the paper's start and most of its settings | -26 % | 0 % | 3.9 s |
| learned, its start leaning to the float weight | -28 to -45 % | -14 to -17 % | 3.9 s |
| GPTQ with 0.5 instead of 0.01 damping for `down` | +6 % | -11 % | none |
| **that (damping 1) and local search** | -35 to -49 % | **-18 to -22 %** | 0.5 s |

- **An expert's few tokens are the limit, not the optimizer.** An expert sees 2800 calibration tokens on average,
  half of the experts fewer than 2100 and 4 % fewer than 256, for 3 million weights. What lowers
  the error on held-out tokens is staying close to the float weights. With half of an expert's tokens
  the gain falls from 18 to 12 %, with a quarter to 8 %.
- Simulated annealing gained nothing at a low temperature and did harm at a higher one.
- Training after the search made it worse.

The whole model, calibrated on all texts, with the prefill's activations (`nbcheck q4-trial`):

| Experts | Code | Chat | Multilingual |
|---|---|---|---|
| GPTQ (the build) | 0.0243, 95.7 % | 0.0288, 94.8 % | 0.0951, 87.9 % |
| GPTQ, damping 0.5 for `down` | 0.0235, 95.8 % | 0.0278, 94.5 % | 0.0887, 88.0 % |
| **GPTQ, damping 1, and local search** | **0.0236, 95.7 %** | **0.0248, 94.6 %** | **0.0835, 88.7 %** |
| 3 bits, GPTQ, damping 0.5 | 0.0483, 94.2 % | 0.0684, 91.5 % | 0.1972, 83.0 % |

- **Learned rounding is rejected**: the search does at least as well in an eighth of the time.
- **Local search pays on chat and multilingual text**, 14 and 12 % less KL. On code the difference is within
  the uncertainty of 0.0015. On the card it adds about 7 minutes to a build, on the cores 2.3 hours.
- **The card's search is as good.** There all rows of a matrix visit their columns in one order, on the
  cores each has its own. Held out, it takes 17.5, 21.9 and 20.7 % off GPTQ's error on three layers, the cores 18.5, 22.2 and
  20.5. A whole build with it, from its files: code 0.0231, 95.8 %; chat 0.0254, 95.0 %; multilingual 0.0840,
  88.4 %. All layers are within their limits, their error 5 % below GPTQ's on average.
- **3 bits fail the gate** by far, on code too. Formats chosen per layer are therefore not followed up.
- **More calibration text gains little.** Whole builds with the search:

| Calibration | Code | Chat | Multilingual | Build |
|---|---|---|---|---|
| the build's texts, 89391 tokens | 0.0231, 95.8 % | 0.0254, 95.0 % | 0.0840, 88.4 % | 15 min |
| and source code, conversations and sessions of the model itself, 210800 | 0.0222, 96.1 % | 0.0242, 95.4 % | 0.0854, 88.7 % | 35 min |
| more code and conversations, no sessions, about 288000 | 0.0227, 95.8 % | 0.0241, 95.3 % | 0.0789, 89.1 % | 47 min |

To repeat it (`search` = the settings above, others: `qwen4::rounding::Rounding`):

```
nbcheck q4-cal BF16_DIR CAL L...                             # the streams that enter layers L
nbcheck q4-round BF16_DIR CAL L COUNT search "sweeps=2"      # COUNT experts, with a fifth held out
nbcheck q4-trial BF16_DIR CAL REF long,chat,multi "search;dense;act=gu,down,dense,rot"
nbcheck q4-build BF16_DIR OUT card search                    # a whole build with the search
```

### A trellis code for the experts

**Decided: the experts get a trellis code of 4 bits a weight. The engine and the host read it, the build writes it** with the rounding
`trellis`, the build's default (`qcli BF16_DIR --card-build OUT`, or `nbcheck q4-build BF16_DIR OUT card trellis`). The tables below measure files of a trial
encoder outside this repository; the build's encoder does the same (see "The encoder"). An expert keeps its size. The idea
is that of CPTC (Balın, arXiv 2611.22019, CC BY 4.0), with QTIP (arXiv 2406.11235) before it; the code here is written from the papers.

A weight's level depends on 12 bits: its own 4 and the 8 that follow it. So 16 levels are within reach at each weight, but not
the same ones everywhere, and a search for the best path picks codes whose levels fit the weights far better than one fixed grid.

**The format** (`cardbuild::qwen4::trellis`, `crates/chat/src/shaders/trellis.glsl`). A layer file whose metadata say `experts` = `trellis` has it,
one without that entry has int4. Layers of both kinds work in one model.

- **Chains go through several rows.** A chain is one of a row's 32 byte columns: a byte's low half, its high half, then the byte 32 further on.
  After a row's last 32 bytes come the first ones of another row: gate `r`, gate `r + 16`, up `r`, up `r + 16`; in down `r`, `r + 16` to `r + 240`. So a chain
  has 256 weights, every load starts at a multiple of 16 bytes as the matrix kernels need it, and the rows of one load are those a kernel computes anyway.
- **The last byte of a chain follows itself.** That costs 4 % more error than ends left free. Chains within one row would cost 13 %
  in gate and up and 55 % in down, whose rows are short. Closing such chains on their own start is worse still, 25 % and 150 %.
- **The level is a sum of two scrambled 7-bit numbers**, made of shifts and XOR only. With `p` the window's low 8 bits and `q` its high 8:
  `((p << 5 & 0x60) ^ (q >> 1 & 0x7F)) + ((p << 3 & 0x78) ^ (q << 2 & 0x7C)) - 128`. The sum is rarely near its ends, as weights are.
  One word computes four levels, which go into the packed int8 dot product as they are.

| Squared error of the rounded weights, weighted as GPTQ does, against ends left free and the best levels | |
|---|---|
| levels by two products and an odd polynomial, chains as above | +4 % |
| **levels by shifts and XOR, chains as above** | **+19 %** |
| int4, nearest | +190 to +410 % |

The polynomial's levels take about 11 operations a weight, these about 3 in calls of a few positions and 6 in prefill.

**Accuracy** of the whole model on the card, the same calibration texts (the MTP layer still int4):

| Experts | Code | Chat | Multilingual |
|---|---|---|---|
| int4 (GPTQ, the build before), prefill | 0.0247, 95.5 % | 0.0293, 94.6 % | 0.0942, 87.9 % |
| polynomial levels, prefill | 0.0174, 96.1 % | 0.0167, 95.8 % | 0.0542, 90.7 % |
| **shifts and XOR, prefill** | **0.0198, 96.2 %** | **0.0175, 95.8 %** | **0.0591, 90.1 %** |
| the same on the host | 0.0197, 96.1 % | 0.0179, 95.7 % | 0.0594, 89.9 % |
| int4 (GPTQ, the build before), decode | 0.0222, 96.1 % | 0.0279, 94.7 % | 0.0905, 88.0 % |
| polynomial levels, decode | 0.0187, 96.6 % | 0.0163, 95.9 % | 0.0520, 91.0 % |
| **shifts and XOR, decode** | **0.0177, 96.3 %** | **0.0161, 95.8 %** | **0.0575, 90.1 %** |

- **Code reaches the target of 0.02 in both phases.** Multilingual text has over a third less KL than int4 and still misses the limit.
- The two kinds of levels are within the uncertainty of each other on code and chat; on multilingual text the polynomial is a little better.

**Speed**, in turns with int4, 11.4 GiB of experts in VRAM, before the decode work of "Drafts" (the absolute rates are
that time's, the comparison holds; current rates: "Speed"):

| | int4 | Polynomial levels | **Shifts and XOR** |
|---|---|---|---|
| prefill, 4096 tokens | 620 to 626 ms | 661 ms | **647 ms** |
| prefill, 2048 tokens | 309 ms | | **317 ms** |
| one position a call | 8.9 ms | 9.35 ms | **8.8 ms** |
| 8 positions a call, per position | 2.52 ms | about 20 % more | **2.46 ms** |
| 600 greedy tokens of code, with drafts | 162 tokens/s, 0.93 tokens/J | | **164 tokens/s, 0.97 tokens/J** |
| without drafts | 112 tokens/s, 0.71 tokens/J | | **112 tokens/s, 0.72 tokens/J** |

- **Prefill loses 3.4 %, decode nothing** while most experts are in VRAM. Both are within the limits set beforehand, about 8 and 5 %. So int4 with the local search is not needed.
- **Calls of a few positions take int8 activations** for these experts, with a scale per position and expert, as prefill does. That is why they
  are no slower than int4, whose codes become floats one by one.
- **With experts in RAM decode loses some**: 2 % with 1.6 GiB of them in VRAM (64.7 instead of 66.2 tokens/s, 62 instead of 66 with drafts), 6 % with none (45.3
  instead of 48.1, with drafts 42.6 instead of 47.4). The start of the next row is read once more, which for down is a sixteenth of its bytes. Prefill loses the
  same 3.4 % there.
- **What is left in prefill is arithmetic**: a tile decodes its expert's weights once, however many positions it has. Tiles of 128 rows, twice the largest,
  take 2 % off the expert pass and are not used.
- Loading what follows a second time instead of taking it from another lane was 2 % faster in VRAM and up to 5 times slower for experts read from RAM.
- No patent on trellis codes for network weights turned up in a short search of public sources. That is no legal check.
- XOR-Trellis (arXiv 2610.00432) has a similar decoder for 2 bits a weight and levels from a fixed set of 16 at most. At 4 bits the gain
  comes from having more levels than that.

**The encoder** (`cardbuild::qwen4::trellis::encode` on the cores, `cardbuild/src/shaders/trellis.glsl` on the card; `rounding::TRELLIS`):

- **A Viterbi search over the 256 states** of what follows a weight, one group of rows at a time, from the end of each chain, so that what a
  weight's level depends on is chosen before it. Each state keeps one byte a step, the code two weights on; the level and the state before
  follow from it. A choice is final 48 weights later, taken for 16 at once; paths through another state there end.
- **GPTQ's feedback along each path:** the moments of the matrix's inputs, in the encoder's order, as `U U^T` with `U` upper triangular, give
  each weight's target from the errors before it in its row. Errors already final are read from memory, those still open along the path.
- **Gate and up** for the inputs of all experts, half the mean of the diagonal added; **down** for what the coded gate and up make of the
  expert's own tokens, weighted by the square of the routing weight, its target moved to make up for their errors, the mean of the diagonal added.
  A row's scale is a fixed multiple of its root mean square.
- **On the card** a workgroup encodes a group, an invocation is a state. The factors of the moments are made on the cores (0.05 s for
  gate and up, 0.5 s for the 256 down matrices of a layer). The card and the cores choose other codes for a fifth of the bytes, near-equal
  paths, with the same error against the float weights to three digits.
- **A whole build takes 19 minutes** (1130 s: 40 layers of 26 to 28 s, 6 s forward and 20 s experts and dense matrices; final mixer, MTP layer),
  the same bytes with 4000 MB of VRAM and beside another application that takes 9 GB. The MTP layer is in the code too.
- **As accurate as the trial encoder.** Every layer's error on the held-out code text is within 2 % of the trial's. The whole model on the host:

| Build's encoder | Code | Chat | Multilingual |
|---|---|---|---|
| prefill | 0.0238, 96.1 % | 0.0175, 95.7 % | 0.0587, 90.2 % |
| decode | 0.0222, 95.9 % | 0.0166, 95.6 % | 0.0565, 90.3 % |

  Code looks worse than the trial's 0.0197, but that is the spread of the measure: the difference sits in layers 0 to 4 and in a few of the
  text's first positions, and the same layers encoded with a ridge of 0.51 instead of 0.5 give 0.0193.

- **The build's files are as fast as the trial's**, in turns with int4 (11.1 GiB of experts in VRAM): prefill of 4096 tokens 639 ms
  against 618, 600 greedy tokens of code 155 to 162 tokens/s with drafts against 155 to 160, 109 to 112 without against 110 to 111.
  Greedy text is the same with and without drafts.

```
matbench expert --trellis                               # the prefill kernels alone, against the host
nbcheck q4-build BF16_DIR OUT card trellis              # a build in the trellis code
nbcheck q4-card BF16_DIR CAL L                          # also: the encoder on the card against the cores, three experts
nbcheck q4-check REF long model OUT                     # a build in either code on the host
```

### Dense matrices in the trellis code

Dense matrices and the output head can be in the trellis code as well (`weights::DenseScheme::trellis`,
`trellis::groups_dense`), with one code (4 bits) or two (8 bits) per matrix. Both models' builds have them in int8,
which is as accurate and faster (below, and [flash-next.md](flash-next.md) "Precisions"). The build and the engine keep the code for models whose dense matrices do not fit VRAM in int8.

- **Two codes**: the second one codes what the first leaves. A file has `NAME` (bytes, `[rows][width / 2]`) with a scale per
  row in `NAME.scale`, and with 8 bits `NAME.2` and `NAME.scale2`, the latter relative to the first scales. The first scale is chosen
  for the error left after both: the hyper-connections' first matrices are heavy-tailed, and what a scale cuts off is lost.
- **Chains** go through 32 to 1 rows, the fewer the wider they are, so that each has at least 128 weights: a row is followed by the one
  16 further on, within a block of 16 times as many rows as a chain has.
- **The encoder** is the experts', with the feedback of the matrix' own inputs and a ridge of 0.02.
- **The engine** reads them in two ways. Calls of up to 8 positions decode in the product itself (`gemv_t.glsl`, `mix1.glsl` with TC). For a piece
  a layer's matrices are decoded to f16 once (`unpack.glsl`, `Layers::unpack`), into one place in VRAM that all layers share,
  152 MB for a delta-net layer of Qwen3.8-Flash-Next, and multiplied with f16 activations. All dense matrices of a model are
  in the code, or none.

**Qwen4-35B-A3B keeps int8.** A whole build with the dense matrices, the MTP layer's and the output head in the code (4 bits for the
attention queries and the delta-net's `z`, 8 for the others), in the engine against the build with int8, both with the same experts and with float inputs in calls of a few positions:

| | int8 | Trellis code |
|---|---|---|
| code, prefill | 0.0236, 95.8 % | 0.0248, 95.6 % |
| code, one position a call | 0.0230, 95.9 % | 0.0243, 95.7 % |
| chat, prefill | 0.0186, 95.4 % | 0.0175, 95.8 % |
| chat, 8 positions a call | 0.0168, 95.6 % | 0.0179, 95.6 % |
| multilingual, prefill | 0.0593, 89.9 % | 0.0594, 90.3 % |
| multilingual, 8 positions a call | 0.0589, 90.2 % | 0.0589, 90.3 % |
| prefill, 16384 positions | 7380 tokens/s | 6170 tokens/s |
| one position a call | 6.0 ms | 7.8 ms |
| 8 positions a call, per position | 1.7 ms | 2.6 ms |
| 500 greedy tokens of code, with drafts | 255 tokens/s, 1.22 tokens/J | 189 tokens/s, 0.91 tokens/J |
| experts in VRAM | 10.7 GiB | 10.3 to 10.4 GiB |

- **Accuracy is the same** within the measure's uncertainty: the error comes from the experts.
- **Nothing is won in VRAM.** The files are 0.2 GB smaller, but the place for a layer's decoded levels takes more than that.
- **More matrices at 4 bits would not help either**: a token misses about 3 of its 320 experts, so freed VRAM has little left to save.

## Chat format

The vocabulary is Qwen3.8's. The format around it is not:

| | Qwen4 | Qwen3.8 |
|---|---|---|
| efforts | `xhigh`, `high` (default), `low`, `off` | `xhigh` (default), `medium`, `low`, and a switch |
| effort instruction | always, as the first system turn: `Reasoning effort is set to high.` | a sentence for `xhigh` and `low` |
| tools | in that same system turn, with a shorter preamble; the system text is a turn of its own | before the system text, in one turn |
| thinking block | `<think>...</think>` without newlines | newlines around the text |
| tool results | `tool` turns, sorted by the order of the calls | `user` turns with `<tool_response>` |
| tool calls | the same XML form | |

**Control tokens are told apart by id.** The reference encoder tokenizes the
protocol's own markup with control tokens enabled and everything a message
contains without them, so a `<think>` in a user's text stays plain text. The
ends of a segment are token boundaries too: two text parts of one message are
encoded apart. So `crates/tokenizer/src/qwen4.rs` renders a list of segments,
not one string. The Jinja template in the checkpoint's `tokenizer-compat/`
yields the same text but not always the same ids.

The checkpoint's Python encoder is the reference: 27 conversations with its
segments and ids are checked in, and 3000 random ones (1.8 million tokens)
gave the same ids without exception. The vocabulary is not in the repository, so
the test of the ids needs the checkpoint's `tokenizer.json`; the segments are
always tested. `qwen4_reference.py` describes the random cases.

```
QWEN_TEST_QWEN4_TOKENIZER=BF16_DIR/tokenizer-compat/tokenizer.json cargo test --release -p tokenizer qwen4
python crates/tokenizer/tests/qwen4_reference.py BF16_DIR crates/tokenizer/tests/data/qwen4_chat.json
```

Video input is out of scope for now, as for the other models.

**In the server** an engine names its format (`EngineInfo::chat`), and both
APIs then render and parse it (`crates/server/src/chatfmt.rs`):

- **Prompt.** Text parts stay apart and system messages stay in place. OpenAI
  tools are rendered with all their fields. JSON is spelled as Python's
  `json.dumps` spells it, down to the numbers, since it ends up in the ids.
- **Effort.** `thinking.type` switches thinking, `output_config.effort` sets
  the level. The model's own `reasoning_effort` does both. `medium` runs as
  `high`, `max` as `xhigh`, `minimal` as `low`, `none` as `off`; off wins over
  a level. The defaults are the server's: off on `/v1/messages`, `high` on
  `/v1/chat/completions`.
- **Reply.** Think blocks and calls are told apart by token id, so a
  `<tool_call>` that the model only spells out is text. Argument types come
  from the tool's schema, also through type lists, unions and enums. Text that
  does not fit the type is passed on as text.
- **Forced call** (`tool_choice`). The prompt ends on `<think></think>` and the
  start of the call. The announced effort stays, because another first turn
  would miss the whole prefix cache.

The checkpoint's encoder and parsers are the reference here too: 16 requests
and 17 replies are checked in, and 10000 random ones of each gave the same
prompts, reasoning, content and arguments. One rule is ours: `null` is null for
every type but a string.

```
python crates/server/tests/qwen4_requests.py BF16_DIR crates/server/tests/data/qwen4_requests.json
python crates/server/tests/qwen4_requests.py BF16_DIR CASES.json --random 5000 --text FILE
QWEN_TEST_QWEN4_REQUESTS=CASES.json cargo test --release -p server qwen4
```

Sampling defaults are those of the other chat models: thinking temperature
1.0, top-p 0.95, top-k 20; without thinking 0.7, 0.8, 20 and a presence
penalty of 1.5.

## Milestones

1. **Reference.** The float model, checked against `transformers`, writes the
   reference points.
2. **Chat format.** Segmented encoding, the four efforts, tool turns, checked
   id for id against the checkpoint's encoder.
3. **Device measurements.** Expert, dense and attention kernels on the
   RTX 5070 Ti, the transfer rate from RAM, swapping against the same work on
   NPU + iGPU. They decided the placement.
4. **Quantization.** A trellis code for the experts, int8 for the rest, checked layer by
   layer and as a whole against the reference points.
5. **Engine.** Prefill and decode with the VRAM plan.
6. **Full context.** 1048576 tokens, with keys and values in RAM.
7. **Features.** MTP and context drafts, images, the prefix cache, both APIs.
8. **Tuning.** A profile for this machine ("Speed").

## Open points

- How much a full context adds to the prefix cache: a state at 1048576 tokens
  holds ~11 GiB of keys and values.
