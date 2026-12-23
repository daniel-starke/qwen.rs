# Qwen3.8-Flash-Next on the discrete GPU

`Qwen/Qwen3.8-Flash-Next` has the architecture of Qwen4-35B-A3B with other dimensions, and shares its build, reference
points, accuracy gate and engine: [qwen4.md](qwen4.md), with both models' sizes in "The model". This file has what is Flash-Next's own.
The NPU engine that ran the model before (on NPU, iGPU, cores and GPU, `crates/npu/src/flash`) is kept in the tree; `qcli` no longer runs it.

**State:** the GPU engine runs the model in all modes: `--generate`, `--interactive` and `--serve`, with the model's 262144 positions of
context, drafts, the prefix cache, images and tools. It was faster than the NPU engine in both phases and leaves the cores, the NPU and the iGPU free.

```
qcli OUT/model.card --serve 8080
```

## Build

```
qcli BF16_DIR --card-build OUT
```

`OUT` has the files listed in [qwen4.md](qwen4.md) "Quantization". The n-gram table `ngram.bf16` (102 GB) is copied from the
checkpoint; a link to an existing copy in `OUT` saves that.

A build takes a little over an hour on the RTX 5070 Ti with the checkpoint on an external drive and the n-gram table linked: 48 layers, 9 to 11 s
of each the forward pass and the most of the rest the routed experts. Without the n-gram table it writes 69 GB, 1.3 GB a layer. A stopped build goes on at
the layer where it was, and the result is the same byte for byte, also with less VRAM. It needs about 5000 MB of VRAM
(`QWEN_VRAM_CAP_MB`): the calibration tokens of one expert are computed in one piece, and the most used expert has 19028 of them.

## Precisions

| | |
|---|---|
| routed experts | trellis code, 4 bits |
| all dense matrices, output head | int8, GPTQ; the head and the hyper-connections' first matrices to nearest |
| router | as in the checkpoint |
| embeddings, n-gram table, vision tower | f16 / bf16 |

**Dense matrices in the trellis code** ([qwen4.md](qwen4.md) "Dense matrices in the trellis code") were as accurate and slower. Both builds have the same
experts and float inputs in calls of a few positions; the code had 4 bits for the attention queries and the delta-net's `z`, 8 for the others:

| | int8 | Trellis code |
|---|---|---|
| code, prefill | 0.0275, 95.7 % | 0.0276, 95.8 % |
| code, one position a call | 0.0287, 95.8 % | 0.0274, 95.4 % |
| multilingual, prefill | 0.0125, 94.9 % | 0.0131, 95.0 % |
| prefill, 8192 / 131072 positions | 3020 / 2760 tokens/s | 2890 / 2690 tokens/s |
| one token, 8192 / 131072 positions | 20.4 / 41.2 ms | 23.5 / 42.6 ms |
| 256 greedy tokens, no thinking, the same drafts | 37 tokens/s | 34 tokens/s |

**Prefill takes the mixers' output projections' input as f16** (`weights::ACT_OUT16`), calls of a few positions take it as f32, all others as int8. That input
is 6144 wide, so the transform runs in blocks of 2048, an outlier stays in its block, and one scale per row is too coarse
for the others: with int8 there the code text misses the gate, with a KL of 0.033. A scale per block repairs half of it.

## Accuracy

Against the BF16 model's reference points: mean KL divergence and top-1 agreement. The gate, 0.03 and 94 % on code, is that of
[qwen4.md](qwen4.md) "Reference points".

| | Code (3220 tokens) | Chat (6362 of 8106) | Multilingual (6685 of 7777) |
|---|---|---|---|
| prefill, pieces of 4096 | 0.0275, 95.7 % | 0.0319, 92.5 % | 0.0125, 94.9 % |
| calls of 8 positions | 0.0290, 95.4 % | 0.0448, 91.2 % | 0.0121, 94.9 % |

- **Code and multilingual text pass the gate in both phases**, code in decode by a small margin. All 48 layers and the
  MTP layer are within a layer's limits, with update errors of 0.01 to 0.08 and 0.2 to 1.1 % other experts.
- **Chat does not, which is accepted for now**, as code decides. The figure is one draw from a wide range: with the dense matrices in the trellis
  code, flipping the last bit of a quarter of the token embeddings' values gave 0.040 to 0.097. One conversation of 14 makes the
  difference, a long, repetitive reply. So a change of the build cannot be judged by this text's mean.
- The texts: Rust source for code, 14 conversations of the smoltalk test split and 32 questions with
  answers from the Aya dataset in this model's chat format. The stored set has `short`, `long`, `deep`, `chat` and `multi` and takes 105 GB.
  Its logits agree with those of an independent implementation (KL 0.00002 on code, 0 on the short text).

## Speed

Of the 14.4 GiB of VRAM in use 7.4 to 8.9 hold experts, of which there are 57.4 GiB. The others are in RAM and come over the bus.

| Positions | Prefill, last piece of 4096 | One token on the card, no drafts |
|---|---|---|
| 4096 | 3450 tokens/s | 27 ms |
| 8192 | 3260 tokens/s | 18 ms |
| 16384 | 3170 tokens/s | 22 ms |
| 32768 | 3150 tokens/s | 27 ms |
| 65536 | 3100 tokens/s | 32 ms |
| 131072 | 3010 tokens/s | 37 ms |

The time of a token depends on the text more than on the depth: it is the number of experts it misses.

With drafts, agentic coding, the settings of `profiles/qwen3.8-flash-next-card.profile` (`--tune-profile`, 9 minutes):

| Positions | Without thinking | With thinking |
|---|---|---|
| 6446 | 44 tokens/s | 40 tokens/s |
| 16107 | 33 tokens/s | 41 tokens/s |
| 65061 | 45 tokens/s | 35 tokens/s |
| 259698 | 46 tokens/s | 31 tokens/s |

**Drafts do not pay on every text.** Two greedy replies of 256 tokens behind prompts of source code took 37 tokens/s with the profile's drafts, 39 to 41 with
at most 2 a step (`QWEN_MTP_N`) and 41 to 42 without any.

**Less VRAM costs speed only**: with limits of 9000 and 7000 MB (`QWEN_VRAM_CAP_MB`; 2.0 GiB of experts and nearly none) the logits are the same bit
by bit. A token takes 50 to 64 and 72 ms. Prefill keeps its speed as long as there are slots to pass the experts through, and
reaches 240 tokens/s without any.

**Prefill is bound by the GPU's products.** The GPU is busy for 89 to 97 % of a piece, the uploads of the missing experts run beside it. The largest shares are the experts' products, over a
quarter of a piece, and the dense matrices', nearly as much, half of it those with f16 activations. Shorter rounds of uploads, which leave more experts in VRAM, do not help.

**Decode is bound by the bus and by the dense matrices' bytes.** Of ~480 experts a token 130 to 150 are missing, 2.5 MB each: at the bus'
46 GB/s that is 7 to 8 ms. The dense matrices and the head are 5 GB a token, 6 ms at the memory's rate and 8 in the many small steps. Kept reads
([qwen4.md](qwen4.md) "First tokens") took a sixth off a token. The best possible choice of the experts in VRAM, made in
hindsight, would still miss 60 to 70 a token. A position more in a call costs nearly as much as a call of its own, so drafts gain less than
on Qwen4-35B-A3B.

**Short prompts** are bound by the bus: 64 tokens take 0.5 s, 320 take 0.85 s, 900 take 1.0 s.

| The same prompt of 3221 tokens (the whole prompt), 256 tokens of reply | Prefill | Decode | Cores busy in decode |
|---|---|---|---|
| this engine | 2560-2590 tokens/s, 10.4 tokens/J | 37 tokens/s, 0.27 tokens/J; 41 tokens/s without drafts | 0.0 |
| NPU engine (NPU, iGPU, cores, GPU) | 255 tokens/s, 4.0 tokens/J | 32 tokens/s, 0.16 tokens/J | 15.8 |

## Checks

With `q4layers` ([qwen4.md](qwen4.md)) on this model:

- Drafts taken back in part: 0 of 1594 rows differ from calls of one position, also with keys and values in RAM.
- Saved states at 30459 positions: what follows is the same bit by bit after each way back.
- The last layer's attention computed again on the host, up to 131072 positions: within 4e-5.
- A lost card: the model is loaded again and the text fed again, mostly in 10 to 21 s, at times in 60 to 64. The logits afterwards have a KL of 0.003 from
  those of the undisturbed run, since the replay is a prefill, whose kernels round otherwise, also for what was decoded before.
- The server: tool calls with typed arguments and their results, thinking, images and the prefix cache.
- Images: text in test images is read back correctly. There is no comparison with the float model on images.
