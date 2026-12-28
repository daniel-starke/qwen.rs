# Architecture

qwen.rs is one Rust workspace that turns a model's BF16 checkpoint into an
HTTP endpoint on the discrete GPU. Everything between the checkpoint and the
socket is implemented here, including the quantization of the models on the
GPU, the engines and their kernels, the tokenizer, the sampler, the server and
the image generator. llama.cpp and the model's reference code in
`transformers` are references for the algorithms, but none of their code is
used.

```
                   ┌───────────────────────────────────────────────┐
  client ─────────▶│ server: HTTP/1.1, Anthropic + OpenAI APIs     │
                   │ prefix cache, tool-call translation, SSE      │
                   └──────────────────────┬────────────────────────┘
                                          │ token ids
                   ┌──────────────────────▼────────────────────────┐
                   │ decode driver: sampler, context drafts,       │
                   │ the engine's MTP / DFlash drafts              │
                   └──────────────────────┬────────────────────────┘
                                          │ model.card
                   ┌──────────────────────▼────────────────────────┐
                   │ card engines (chat):  everything on the GPU,  │
                   │ offload::card (ash, precompiled SPIR-V)       │
                   └───────────────────────────────────────────────┘
```

## Crates

| crate | role |
|---|---|
| `quant` | Host-side support: the worker pool, f16 conversion, the f32 reference kernels of the float models (attention, activations), run-time knobs, timing, energy and CPU-time meters, progress lines, calibration fits, state snapshots and the recycling allocator. |
| `offload` | The discrete GPU through raw `ash`: the device the engines, builds, image models and music run their kernels on (`card`) and the process' VRAM plan (`vram`). |
| `tokenizer` | Byte-level BPE from a checkpoint's `tokenizer.json`, BPE over the characters of a normalized text for vocabularies of SentencePiece's (`pieces`), the streaming decoder, and the chat families: each one's descriptor (`tokenizer::chat`: its turn, think, call and image tokens, the tokens that end a reply, its thinking levels and the names requests and `--think` give them, where system messages go, the model cards' sampling) and its renderer (Qwen3.8's template, Qwen4's segments, Muse-Glimmer's messages to named recipients). |
| `sampler` | Temperature, top-k, top-p, min-p, repetition / presence / frequency penalties (on the generated tokens only). |
| `imgio` / `vision` | Image decoding and resampling, the preprocessing for the vision towers (Qwen3-VL's, Muse-Glimmer's), the former's f32 reference, and the placeholder run of an image in a prompt. See [vision.md](vision.md). |
| `server` | Thread-per-connection HTTP/1.1, a hand-written JSON codec, the two chat APIs, tool use, context drafts, profiles, MCP and the Images API. Each chat family is one implementation of a small trait (render a request, the prefixes other conversations share, take a reply apart); the code around it takes its tokens from the family's descriptor. No third-party runtime dependencies. See [server.md](server.md). |
| `prefixcache` | The prefix cache of every engine, with states as parts, KV in shared pages, checkpoints, cost-based eviction and the disk tier. |
| `imagegen` | Image generation: Qwen-Image-2.1 (`qimage`, [image.md](image.md)) and MiniMax-H3-Image (`h3`, [h3image.md](h3image.md)), each with its configs, f32 reference forward, card backend and its build, over shared parts at the root (the job interface, the Qwen3-VL text encoder, condition images, ops, the card's layers). |
| `musicgen` | Music generation with ACE Music v1 Flash ([music.md](music.md)): the stages of its language model, which runs on `chat`'s engine for Qwen3.8-27B, its transformer and decoder with their kernels, the noise filter behind the decoder, loudness and sound files, what is played as a MIDI file, and its build. |
| `pdf` | Pages of PDF files as images: pdfium, loaded at run time, in a process of its own (`qcli` again) with limits on time and memory; Windows, Linux and macOS |
| `ocr` | Text recognition with GLM-OCR and PP-DocLayoutV3 ([ocr.md](ocr.md)): the preparation of prompts, images and the pages of PDF files (from `pdf`), the vision tower and the language model on the card with their kernels, drafts by its MTP layer, the layout model that finds a page's regions, the runner that reads many of them together, and the Markdown they become. |
| `asr` | Speech recognition with Cohere Transcribe 2 ([speech.md](speech.md)): WAV and FLAC files, others through a separate `ffmpeg` if there is one, and their resampling, the features, the encoder and the decoder on the card with their kernels, the heads and the alignment that time the words, the runner that writes down many recordings together, subtitles and JSON. It takes the products, the weights in RAM and some kernels from `ocr`. |
| `chat` | The engines that need the discrete GPU alone. Qwen3.8-27B's is `qwen35` ([qwen38-27b.md](qwen38-27b.md)), which runs Loyal-6GB ([loyal.md](loyal.md)) and Muse-Glimmer-1.5-30B ([muse.md](muse.md)) too, the rest is that for Qwen4-35B-A3B and Flash-Next: its loader (the VRAM plan, the routed experts in RAM and VRAM and their exchange), the prefill, the decode and its drafts in sequences of up to 1048576 positions, with keys and values in RAM beyond 32768, and the states for the prefix cache. Both engines share the bookkeeping of calls that drafts can take back in part and of the MTP layer's pending positions (`pending`). |
| `npu` | The NPU engines through Level Zero (the 27B's in `engine.rs`, Qwen3.8-Flash-Next's in `flash/`) and the SHAVE kernel toolchain (`crates/npu/NPU.md`, `crates/npu/SHAVE-DSL.md`). Kept in the tree and built with it, but `qcli` does not run them and no other crate depends on it. |
| `cardbuild` | `qcli BF16_DIR --card-build OUT`: the chat models' builds for the discrete GPU (calibration and the trellis code, on the card, with the cores as the reference), picked by the checkpoint's configs; their float references and reference points. |
| `ov` | The OpenVINO runtime, loaded at run time, and the machine-wide NPU locks; only `npu` uses them. |
| `qcli` | The binary, with argument parsing, the modes, and the choice of engine based on the model argument. See `crates/qcli/README.md` for the reference. |

`imgio` sits below `vision` so that container formats and the tower's
geometry can be tested apart.

## From a model file to an engine

A model is the data a few tables hold; the kernels and layer graphs stay
concrete code per engine.

- **The card file.** A build writes a text file of `key = value` lines that
  names its parts (`cardbuild::cardfile`). Its contents say what it is, its
  name does not count: `arch = qwen4`, `qwen35` or `muse` is a chat model
  (`model.card`), `arch = music` is ACE Music (`music.card`), a `checkpoint` line without an `arch` is an image model (`image.card`),
  anything else is refused with the reason. GLM-OCR, PP-DocLayoutV3 and Cohere Transcribe 2 have no card file: they are the directories of their checkpoints. Each chat `Arch` declares the keys
  it needs and those it may have (`chat::config`); the parser checks the file
  against that declaration.
- **The model descriptor.** `chat::Model::open` reads a chat model's card
  file and its `config.json` once: the arch, the name the APIs show, the chat
  family, the trained context, about what its prefill reaches (what the prefix
  cache weighs a recompute by), the vision tower and the drafters the file
  names. The Qwen4 family's models are the entries of `cardbuild::qwen4::MODELS`
  (by `model_type`), the one place their names, tokenizers, calibration texts,
  rounding and chat family stand.
- **The chat-format descriptor.** `tokenizer::chat::Format`, one value per
  family (Qwen3.8, Qwen4, Muse-Glimmer): turn, think, call and image tokens, the tokens that
  end a reply, the thinking levels and the names requests and `--think` give
  them, where system messages go, and the model cards' sampling. Each family's
  renderer and reply parser is one implementation of `server`'s `Codec`; the
  server code around it, `--think`, OpenCode's effort table and the built-in
  profiles take their tokens and levels from the descriptor.
- **The engine identity.** The adapter that serves an engine sets
  `EngineInfo::kind` (engine family and drafter: MTP, DFlash2 or none);
  `--tune-profile` picks its knobs by it. `name` is for display only.
- **Dispatch tables.** `cardbuild::FAMILIES` lists the chat builds: the `arch`
  its card file names, its steps, whether it takes a DFlash2 drafter, which
  checkpoints are its, whether their sizes are ones the kernels take, and the
  build. `--card-steps` and `--card-drafter` are checked against the entry
  before any work. `imagegen::model::MODELS` does the same for the image
  models: detection by the checkpoint, the `Info` the CLI, MCP and the Images
  API show (MCP's tool texts are written from it), load and build.
- **Sizes.** Each engine family reads the sizes in which its models may
  differ from `config.json` (`cardbuild::flash::refm::Dims` for the Qwen4
  family, `cardbuild::refm::Dims` for the 27B, `cardbuild::muse::Dims` for
  Muse-Glimmer; the engine that runs these two has `chat::qwen35::sizes` for both) and refuses a
  checkpoint whose other sizes, layer order, norm, gate or rotary embedding
  the kernels do not take ([qwen4.md](qwen4.md),
  [qwen38-27b.md](qwen38-27b.md)). The kernels get the sizes as
  specialization constants.
- **Knobs.** `quant::knob::KNOBS` lists every `QWEN_*` variable of the tables in
  `crates/qcli/README.md`: default, meaning, whether a profile section may set it per
  request, which engines read it, and for the tuned ones `--tune-profile`'s
  candidates. A test checks the tables against it.

All kernels are GLSL compiled offline to SPIR-V and embedded (each crate's
`src/shaders/build.sh`, which also writes `spv.sha256`: a test fails when a
GLSL source changed without a rebuild). No shader compiler is needed to build. Environment
variables that tune or switch off mechanisms are listed under "Environment
variables" in `crates/qcli/README.md`.

## Qwen3.8-27B

The checkpoint's architecture is `qwen35`, a hybrid model:

- 64 decoder layers. Every fourth (`full_attention_interval`) is full causal
  attention with grouped KV heads (24 query heads, 4 KV heads) and an output
  gate. The rest are **gated delta-net** layers. Each has a short causal conv1d and then a
  linear-attention recurrence with a 128-wide state per head.
- One more layer is the multi-token-prediction (MTP) head.
- Interleaved MRoPE, where rotary pairs cycle through the (t, h, w) coordinates.
  For text all three are the sequence position, while an image's patches share one
  `t` (see [vision.md](vision.md)).
- RMSNorm, SwiGLU MLPs, a 248k-row output head, and a 262144-token trained
  context.

`chat::qwen35` runs it with Qwen4-35B-A3B's kernels where the layers
agree: every weight in VRAM, the matrices in a trellis code of 4 bits (the
delta-nets' two small projections `a` and `b` in int8), keys and values int8
in pages that go to RAM when VRAM is full, drafts from the DFlash2 drafter or
the MTP layer. See [qwen38-27b.md](qwen38-27b.md). It also runs Loyal-6GB, a ternary
model made from the 27B, straight from its GGUF: the loader puts the weights in the kernels' order on the
card ([loyal.md](loyal.md)).

## Muse-Glimmer-1.5-30B

`meta-models/Muse-Glimmer-1.5-30B` runs on the 27B's engine, with its own kernels where its layers differ
(`chat::qwen35::layers::muse`): 52 layers of attention with heads of 128, a gate that is a matrix of
its own and norms behind the parts of a layer too. Every fourth layer sees all positions; its keys and values are in the same pages
as the 27B's. The others see the last 2048 and have one page of 4096 positions each, which the text goes
round: that is more than the window and the longest call together, so a call never overwrites a row that one of its
positions, or a call after some of them were taken back, still reads. The context goes up to 1048576 tokens.
Its DFlash2 drafter is loaded at every context length and drafts a tree (below), and its vision tower, another one than Qwen's, works in the memory of the drafter's
weights, as the two never run together. See [muse.md](muse.md).

## Qwen3.8-Flash-Next

`Qwen/Qwen3.8-Flash-Next` is a 125B mixture of experts with 6B active per
token. It has 48 layers (3 delta-net, then 1 attention with a block indexer
that selects keys past 2048 positions), 512 routed experts (top-10) plus a
shared expert in every layer, a 4-stream residual (hyper-connections), an
n-gram embedding at layer 1 and one MTP layer. The tokenizer and chat template
are the 27B's. It has Qwen4-35B-A3B's architecture with other dimensions and
runs on its engine (below), with the dense parts and the most used experts in
VRAM and the others in RAM. See [flash-next.md](flash-next.md).

## Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B` has Flash-Next's architecture with other dimensions and a
1048576-token context. It is designed for the discrete GPU. `crates/chat` runs it up
to the full context, with the prefix cache, drafts and images. A token is one job on the card, the routed
experts read from VRAM or, where they are missing, from RAM in place. A prompt goes through the
model layer by layer, and the missing experts through a few VRAM slots. In contexts of more than
32768 tokens the keys and values, int8, are in RAM: a prefill uploads a layer's in parts while the layers before compute,
decode reads recent and recently chosen blocks from VRAM and the others in place.
The MTP layer drafts on the card too, and a call that verified wrong guesses is taken back there.
The vision tower runs on the card too, with its weights uploaded block by block for each image. When the driver gives up the card, the engine is loaded again and
the sequence fed again, so a request goes on.
See [qwen4.md](qwen4.md).

## Speculative decoding

Every speculative path drafts some tokens, verifies `1 + N` positions in one
batched pass of the main model, and keeps the longest prefix (of a tree, the longest path) the main model
agrees with. Every emitted token is still sampled from the main model's
logits.

- **Context drafts** (on by default) are continuations copied from an earlier
  occurrence of the last few tokens in the prompt or the output, and on the
  server from earlier responses. Large gains on edits and tool calls.
- **MTP**: the model's own MTP layer drafts a chain.
- **DFlash2** (the 27B and Muse-Glimmer, built with `--card-drafter`) is a separately
  downloaded block drafter that reads hidden states of five target layers and
  drafts a block in one pass: 7 tokens for the 27B, 15 for Muse-Glimmer. Loyal-6GB takes the 27B's.
  The drafts are a **tree** of up to 15 tokens, the likeliest paths through the best tokens of that pass:
  each row of the call sees its own path only, a delta-net goes along every path from the state before the call,
  and the engine keeps the rows of the path that the sampled tokens take. Where branches are not worth what
  they take longer, the call is the likeliest path alone.

The engines draft with what their `model.card` names. The drafting is priced. The engine measures the cost of
a verify step per number of positions as it runs, an MTP chain or a tree is cut to the part with
the most expected tokens per millisecond (for a tree by how often the drafter was right lately), and a context draft is verified only
when its expected tokens per cost (learned per match length and position from
every draft that could have been proposed) beat the MTP steps' recent rate.
Thinking requests can use **coupled sampling** (`QWEN_FLASH_COUPLED`). Tokens are drawn by Gumbel-max with
noise fixed by the request's seed and the position, and the MTP head drafts
with the same noise, so a draft matches the sample more often without
changing the distribution sampled from.

The kernels fix the order in which a verify step sums, so a position's
logits are the same bit by bit in a call of any size, and greedy output with
drafts is byte-identical to plain decode.

## Correctness checks

- Unit tests pin the builds' and engines' kernels against host references
  (`cargo test -p chat -p cardbuild --features vulkan`).
- The chat template renderers are checked byte for byte against Jinja2 and
  the checkpoints' own Python, token ids against Hugging Face `tokenizers`
  (`crates/tokenizer/tests`).
- The card engines are measured against reference points of the BF16 model
  (`cardbuild::flash::refpts`): KL and top-1 by layer and of the logits, in
  prefill and decode (`nbcheck q4-check`, `q4layers`, `q35check`).

## Adding a model

1. **Build family.** A checkpoint of a known family with other sizes needs
   an entry in that family's table only (`cardbuild::qwen4::MODELS`), if its
   `Dims` takes the sizes. A new architecture needs a `cardbuild::FAMILIES`
   entry (match, sizes, steps, build), its float reference and reference
   points, and a new `arch` value in `cardbuild::cardfile`.
2. **Engine module.** A new `Arch` in `chat::config` with its keys, and the
   engine beside `chat::qwen35`; drafts go through `chat::pending`, the
   prefix cache through the engine's snapshot parts. An adapter in `qcli`
   sets `EngineInfo::kind`.
3. **Chat family.** A model with another chat template gets a
   `tokenizer::chat::Format`, its renderer (checked byte for byte against
   the checkpoint's template in `crates/tokenizer/tests`) and a `Codec` in
   `server`.
4. **Descriptor entry.** `chat::Model::open` gives its name, chat family,
   trained context and prefill rate.
5. **Gates.** Reference points of the BF16 model and the accuracy gate on
   code, chat and multilingual text, prefill and decode apart; drafts give the
   bytes of plain greedy decode; two builds give the same bytes; image models
   pass the image gate. Knobs it reads go into `quant::knob::KNOBS` and the
   README.
