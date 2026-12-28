# qwen.rs

A from-scratch Rust inference server for **Qwen4-35B-A3B**, **Qwen3.8-27B**,
**Muse-Glimmer-1.5-30B**, **Loyal-6GB**, **Qwen3.8-Flash-Next**, **Qwen-Image-2.1-Turbo**, **MiniMax-H3-Image**, **GLM-OCR**,
**Cohere Transcribe 2** and [**ACE Music**](https://acemusic.ai) v1 Flash. It serves an **Anthropic Messages API** and an
**OpenAI Chat Completions / llama-server**-compatible HTTP endpoint, so coding
agents such as Zed, Claude Code and OpenCode can use a local model, and it generates
images through **MCP** and the **OpenAI Images API**, songs and the text of scanned pages through **MCP**, and transcripts
and subtitles of recordings through **MCP** and **OpenAI's transcription API**.

It uses no llama.cpp, Candle or Burn. The quantization of the models from
their BF16 checkpoints, the GPU kernels, the model graphs, the vision tower,
the tokenizer, the sampler, speculative decoding and the HTTP server are all
implemented here.

**It is built for one machine**, and every number in this file was measured
on it:

| Part | Machine |
|---|---|
| CPU | Intel Core Ultra 285K (Arrow Lake, 24 cores, AVX2 and AVX-VNNI, no AVX-512) |
| GPU | NVIDIA RTX 5070 Ti 16 GB, of which the server is meant to use at most 15.5 GiB |
| RAM | 128 GiB |
| OS | Windows 11 x64 |

The goal is the most tokens per second, then the most tokens per watt.
[Qwen4-35B-A3B](docs/qwen4.md) is the model designed for this GPU and the
recommended one: it runs entirely on the RTX 5070 Ti, with a context of up to
1048576 tokens, images included, at ~11000 tokens/s of prefill and ~255
tokens/s when it writes code. Its files are built from the BF16 checkpoint on
the GPU in about 20 minutes (`qcli BF16_DIR --card-build OUT`): the routed
experts in a trellis code of 4 bits a weight, the other matrices int8.

The models were run only on Windows 11. The engines for the Intel NPU
(`crates/npu`) are kept in the tree, but `qcli` no longer runs them.

## What it does

- **Chat models.** Qwen4-35B-A3B (35B mixture of experts, 3B active per
  token, up to 1048576 tokens of context), Qwen3.8-27B (dense, hybrid
  attention and linear-attention layers), Muse-Glimmer-1.5-30B (dense, up to 1048576
  tokens of context), Loyal-6GB (a ternary model made from
  Qwen3.8-27B, 6 GiB) and Qwen3.8-Flash-Next (125B mixture of experts, 6B active
  per token). Those without a number have a 262144-token context.
- **APIs.** Anthropic `POST /v1/messages` (streaming, `count_tokens`), OpenAI
  `POST /v1/chat/completions`, llama-server's `GET /props`, and `GET /health`.
- **Tool use** on both APIs, with forced `tool_choice` and argument types
  taken from each tool's JSON schema.
- **Thinking** per request, with an effort level and a token budget.
- **Images in the conversation** (PNG, JPEG, BMP, Netpbm) on every chat model
  but Loyal-6GB.
- **Image generation** with Qwen-Image-2.1-Turbo (edits with up to 10
  reference images) or MiniMax-H3-Image (4 MP by default, edits with up to 16
  reference images), covering text to image and edits, as MCP tools for
  coding agents and as the OpenAI Images API.
- **Music generation** with ACE Music v1 Flash ([acemusic.ai](https://acemusic.ai)): songs with vocals and
  instrumentals of up to ten minutes from a description and lyrics, with their
  score, from the command line and as an MCP tool.
- **Text recognition** with GLM-OCR and PP-DocLayoutV3: pages as Markdown in reading order, with tables and
  formulas, or the fields of a form, many pages at once, from the command line and as an MCP tool.
- **Speech recognition** with Cohere Transcribe 2: recordings in 14 languages as text, as subtitles or as JSON with
  the time of every word, an hour of sound in 1.4 s, from the command line, as an MCP tool and by OpenAI's route for transcriptions.
- **Prefix cache.** A follow-up turn, an edited message or a new conversation
  with the same tools prefills only what is new, also across server restarts
  with `--prompt-cache-dir`.
- **Speculative decoding.** Drafts come from earlier text in the conversation (on
  by default), the model's own multi-token-prediction head, or the DFlash2
  drafter. Every token is still sampled from the main model.
- **Profiles.** Sampling defaults and decoding settings per thinking mode and
  context depth, tuned on this machine.

See [docs/architecture.md](docs/architecture.md) for how it works.

## Which setup to use

The model file given as the first argument picks the engine: a `model.card`
file, as `--card-build` writes it, runs the GPU engine its `arch` line names,
an `image.card` the image model of the checkpoint it names, a `music.card` ACE Music, and Loyal-6GB's GGUF
that model. GLM-OCR and Cohere Transcribe 2 run from the directories of their checkpoints, as downloaded.
Every other model is built from its BF16 checkpoint ([Model files](#model-files)).
Each model has one recommended setup, chosen by tokens per second and then by
tokens per joule (the whole processor package and the GPU counted); the NPU
and iGPU were measured too and lose in both.

**Qwen4-35B-A3B** (recommended):

| Setup | Devices | Prefill tok/s | Decode tok/s | What you need |
|---|---|---|---|---|
| **GPU** (recommended) | RTX 5070 Ti (the cores only feed it) | ~11200 at 19k tokens (33 tok/J), ~10800 at 270k | ~158 (~140 at 284k, 0.8 tok/J); with drafts ~255 on code (~230 at 284k, 1.2 tok/J) | the BF16 checkpoint (114 GB), a `--card-build` (~20 min on the GPU, 62 GB of output of which 41 GB is the n-gram table), ~20 GB of RAM while running, plus up to 11 GiB for keys and values at the full context |

- NPU + iGPU would be more than 10 times slower in both phases, so the model
  runs on the GPU only ([docs/qwen4.md](docs/qwen4.md) "Placement").
- The weights (17.7 GiB) do not fit the 15.5 GiB the process may use: the
  routed experts used least stay in RAM and are read from there. Less free
  VRAM costs speed, never the load or the output.

**Qwen3.8-27B:**

| Setup | Devices | Prefill tok/s | Decode tok/s | What you need |
|---|---|---|---|---|
| **GPU** (recommended) | RTX 5070 Ti | ~4350 (~4080 at 16k tokens), 12 tok/J | ~239 code / ~165 prose with DFlash2, 0.80 / 0.55 tok/J; 56 without drafts | the BF16 checkpoint (52 GB), a `--card-build` (36 min) with the DFlash2 drafter (3.8 GB). Up to 262144 tokens of context, ~2660 tok/s prefill at 64k and ~1180 at 262k; the keys and values VRAM cannot hold take 1 GB of RAM per 32k tokens ([docs/qwen38-27b.md](docs/qwen38-27b.md)) |

- Build it with `--card-drafter`: the DFlash2 drafter is faster and more
  efficient than the MTP layer (187 tok/s and 0.61 tok/J on code), which the
  engine takes only if the build has no DFlash2.

**Muse-Glimmer-1.5-30B:**

| Setup | Devices | Prefill tok/s | Decode tok/s | What you need |
|---|---|---|---|---|
| **GPU** | RTX 5070 Ti | ~4400 (~4200 at 16k tokens), 13 tok/J | ~241 code / ~115 prose with DFlash2, 0.85 / 0.39 tok/J; ~258 with thinking | the BF16 checkpoint (60 GB), a `--card-build` (~9 min) with the DFlash2 drafter (5.5 GB). Up to 1048576 tokens of context, ~2540 tok/s prefill at 130k and ~1780 at 261k; keys and values are in RAM, 0.2 GB per 32k tokens, beside 2.7 GB of embeddings and, from the first image on, 3.8 GB of the vision tower ([docs/muse.md](docs/muse.md)) |

- Build it with `--card-drafter`: without drafts it decodes at about 60 tok/s.
- All weights are in VRAM (4 bits, the attention's keys and values 8), with less than half of the KL that
  the makers' own NVFP4 weights have against BF16. On chat text it is further from BF16 than
  Qwen3.8-27B's build is (KL 0.08 against 0.02).

**Loyal-6GB:**

| Setup | Devices | Prefill tok/s | Decode tok/s | What you need |
|---|---|---|---|---|
| **GPU** | RTX 5070 Ti | ~3800 (~3570 at 16k tokens), 11 tok/J | ~340 code / ~209 prose with DFlash2, 1.2 / 0.72 tok/J; 93 without drafts | the GGUF (6.2 GB), no build; the DFlash2 drafter of a Qwen3.8-27B build for the drafts (1.1 GB). 6.1 GiB of VRAM, 7 with the drafter, plus 1 per 32k tokens ([docs/loyal.md](docs/loyal.md)) |

- About 1.4 times as fast as Qwen3.8-27B in half the VRAM, but another model: its next-token
  choice differs from the 27B's at one position in six on code and one in three on
  multilingual text. Text only.

**Qwen3.8-Flash-Next**:

| Setup | Devices | Prefill tok/s | Decode tok/s | What you need |
|---|---|---|---|---|
| **GPU** (recommended) | RTX 5070 Ti | ~3200 at 19k tokens (12 tok/J), ~3150 at 131k | ~31-46 in agentic coding, 0.27 tok/J | the BF16 checkpoint (336 GB), a `--card-build` (71 min, 170 GB of output with the n-gram table), ~65 GB of RAM for the experts and embeddings ([docs/flash-next.md](docs/flash-next.md)) |

- The NPU engine was 10x slower in prefill and 15 % slower in decode, with
  40 % and 60 % of the tokens per joule.
- **Images in the conversation** work on every chat model but Loyal-6GB.

The image models run on the GPU too: Qwen-Image-2.1 21x and MiniMax-H3-Image
26x as fast as on the NPU, at an eighth and a tenth of the energy ([Image generation](#image-generation-qwen-image-21)).
ACE Music writes a minute of music in 6.7 s there ([Music generation](#music-generation-ace-music-v1-flash)).

## Quick start

1. Install Rust with the `x86_64-pc-windows-gnu` target and mingw-w64 (see
   [Building](#building)).
2. Build with `cargo build --release -p qcli --features vulkan`.
3. Download the BF16 checkpoint of `Qwen/Qwen4-35B-A3B` and build its files
   (see [Model files](#model-files)):

   ```bash
   target/release/qcli.exe path/to/Qwen4-35B-A3B --card-build path/to/qwen4
   ```

4. Serve:

   ```bash
   target/release/qcli.exe path/to/qwen4/model.card --serve 8080 --ctx 1048576 --prompt-cache-dir path/to/prompt-cache
   ```

5. Connect a client: [Zed](#zed), [Claude Code](#claude-code) or [OpenCode](#opencode).

## Building

| Item | Requirement |
|---|---|
| Rust | 2021 edition, with `cargo`, developed with a nightly toolchain (1.96); CI builds with stable 1.99.1 and `RUSTC_BOOTSTRAP=1` (for cargo's `trim-paths`) |
| Linker | the `x86_64-pc-windows-gnu` target and a mingw-w64 linker (`x86_64-w64-mingw32-gcc`) |
| Vulkan | nothing to build, since the shaders are precompiled and embedded. At run time it uses the GPU driver's `vulkan-1.dll` |

```bash
cargo build --release -p qcli --features vulkan
```

The binary is `target/release/qcli.exe`. It is statically linked and loads
everything else (Vulkan, and pdfium for PDF files) at run time. Without `--features vulkan` it builds,
but runs no model. `cargo build --profile deploy -p qcli --features vulkan`
builds the same binary with link-time optimization and without debug
symbols, the form to install.

At run time it needs the NVIDIA driver with Vulkan. Text recognition reads PDF
files with pdfium's library beside `qcli`. The release bundle has it, with its licenses in
`pdfium-licenses`; in a source tree this fetches both (Windows, in Git Bash; Linux; macOS):

```bash
bash scripts/pdfium.sh target/release
```

## Model files

### Qwen4-35B-A3B

Everything is built from the BF16 checkpoint,
[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (revision
`849378c8db0d`, 33 safetensors shards, 113.6 GB), on the GPU, with no Python:

```bash
qcli path/to/Qwen4-35B-A3B --card-build path/to/qwen4
```

It takes about 20 minutes, resumes after an interruption and writes the same
bytes on every run: the 40 layers (`layer-*.safetensors`, routed experts in a
trellis code of 4 bits a weight, the rest int8), the output head, the MTP
layer, the vision tower, the token embedding, the tokenizer, the n-gram table
(`ngram.bf16`, 41 GB, read per token, so keep it on an NVMe) and
`model.card`. The checkpoint is not needed after that. Against the BF16 model
it reaches a mean KL of ~0.023 on code with the same top-1 token at ~96 % of
the positions ([docs/qwen4.md](docs/qwen4.md) "Quantization").

### Qwen3.8-27B and Qwen3.8-Flash-Next

The same command builds them from their BF16 checkpoints,
[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (revision
`1d4bf0f2ff60`, 18 safetensors shards, 52 GB) and
[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
(revision `de4b8e4d43b9`, 131 shards, 336 GB):

```bash
qcli path/to/Qwen3.8-27B-BF16 --card-build path/to/27-card --card-drafter path/to/Qwen3.8-27B-DFlash2
qcli path/to/Qwen3.8-Flash-Next-BF16 --card-build path/to/flash-card
```

The 27B's build takes 36 minutes and holds every matrix in a trellis code of
4 bits a weight (but the delta-nets' small projections `a` and `b`, int8), the MTP layer and, with `--card-drafter`, the DFlash2
drafter too ([docs/qwen38-27b.md](docs/qwen38-27b.md)). `--card-drafter`
takes the directory of the drafter's two files, pinned to the commit this
code was tested against:

| File | Bytes | SHA-256 |
|---|---|---|
| [`model.safetensors`][dflash-st] | 3848817896 | `67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c` |
| [`config.json`][dflash-cfg] | 1239 | `873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980` |

[dflash-st]: https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/resolve/50307d4c4cde6860d4eee73e2547cd786fe8e8a4/model.safetensors
[dflash-cfg]: https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/resolve/50307d4c4cde6860d4eee73e2547cd786fe8e8a4/config.json

Flash-Next's build takes 71 minutes and writes 170 GB, of which the n-gram table is 102 GB
([docs/flash-next.md](docs/flash-next.md)). Both builds calibrate on the
frozen texts in `crates/cardbuild/calib`, built into the binary, resume after
an interruption and write the same bytes on every run.

### Muse-Glimmer-1.5-30B

Built from the BF16 checkpoint,
[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (revision
`4bc2b4050e6e`, 12 safetensors shards, 59.6 GB):

```bash
qcli path/to/Muse-Glimmer-1.5-30B --card-build path/to/muse-card --card-drafter path/to/Muse-Glimmer-1.5-30B-assistant
```

It takes about 9 minutes and writes 21 GB: every matrix in a trellis code of 4 bits a weight (the
attention's keys and values 8), the vision tower and the DFlash2 drafter
([docs/muse.md](docs/muse.md)). The build's own state, `cal/` (13 GB), can be deleted afterwards.
It resumes after an interruption and writes the same bytes on every run. The drafter's two files, pinned to the
commit this code was tested against:

| File | Bytes | SHA-256 |
|---|---|---|
| [`model.safetensors`][muse-st] | 5544328424 | `8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa` |
| [`config.json`][muse-cfg] | 1173 | `95cc5118840ab82671bce4f68b05d670b27794a1c7eedc4fdfe15e39a404f92c` |

[muse-st]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/resolve/f8417c127ef82fd30337acd210ea2a89c9f9f65c/model.safetensors
[muse-cfg]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/resolve/f8417c127ef82fd30337acd210ea2a89c9f9f65c/config.json

Model and drafter are under the Apache License 2.0, with a usage policy (`USAGE_POLICY.md`) beside it.

### Loyal-6GB

| File | Bytes | SHA-256 |
|---|---|---|
| [`loyal-6gb.gguf`](https://huggingface.co/LoyalAI/loyal-6gb) | 6163839520 | `fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079` |

It runs as it is, without a build. For drafts, put the `dflash.safetensors` of a
[Qwen3.8-27B build](#qwen38-27b-and-qwen38-flash-next) beside it or name it with
`--dflash`. No other GGUF is read.

### Qwen-Image

| File | Download |
|---|---|
| `Qwen/Qwen-Image-2.1-Turbo` (BF16 diffusers layout, 30.2 GB without `assets/`) | [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo), revision `fc13ba1986fc` |

`--card-build` on the checkpoint directory writes the discrete GPU's set
(`image.card`, ~40 min), which still reads the tokenizer, the embeddings and
the VAE from the checkpoint.

### MiniMax-H3-Image

| File | Download |
|---|---|
| `MiniMaxAI/MiniMax-H3-Image` (diffusers layout, ~135 GB) | [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), revision `8ced60068623` |

Only the diffusers layout is read (`transformer_diffusers/`,
`vae_diffusers/`, `text_encoder/`, `tokenizer/`, `processor/` and the JSON
files); the native layout (`transformer/`, `vae/`,
`pdd_fused_heads.safetensors`) can be left out. `--card-build` on it writes the
discrete GPU's set (`image.card`, ~2 h), which reads the tokenizer, the
embeddings, the refiner, the small parts and the VAE from the checkpoint.

### ACE Music v1 Flash

| File | Download |
|---|---|
| `ACE-Music/ACE-Music-V1-Flash` (the directories `lm/`, `dit/` and `decoder/`, 10 GB) | [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash), revision `24af681c6be5` |

The quantized copies in it (`lm-int*`, `lm-fp8`, `lm-mxfp8`, `lm-mlx-*`) and `drafter/` can be
left out. `--card-build` on it writes `music.card` and the language model in a trellis code of
4 bits a weight (85 s, 2.2 GB); the transformer and the decoder are read from the
checkpoint. The weights are under the *ACE Music v1 Flash Community License Agreement*
([docs/music.md](docs/music.md) "License").

### GLM-OCR

| File | Download |
|---|---|
| `zai-org/GLM-OCR` (2.7 GB) | [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR), revision `2e85a62840cc` |
| `PaddlePaddle/PP-DocLayoutV3_safetensors` (0.13 GB), which finds the regions of a page | [PaddlePaddle/PP-DocLayoutV3_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors), revision `e4f489dc5365` |

Both are read as downloaded, without a build. The first job of a process reads all of GLM-OCR, so keep it
on a fast drive. The weights are under the MIT and the Apache 2.0 license.

### Cohere Transcribe 2

| File | Download |
|---|---|
| `CohereLabs/cohere-transcribe-2.0` (4.3 GB) | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), revision `e7a14c47621a` |

It is read as downloaded, without a build; `assets/`, `tests/` and `fp8_scales.safetensors` can be left out. The weights are
under the Apache 2.0 license.

## Running

The model path is always the **first** argument and paths below are
placeholders. Every example serves `http://localhost:8080` at the largest
context its setup has, ready for [Zed](#zed). Replace `--serve 8080` with
`--interactive` for a chat in the terminal, or with `--generate "PROMPT"
--max-new 64 --temp 0` for one answer.

### Qwen4-35B-A3B

```bash
qcli path/to/qwen4/model.card --serve 8080 --host 127.0.0.1 --ctx 1048576 \
    --prompt-cache-dir path/to/prompt-cache
```

- `--ctx 1048576` is the model's full context (the default is 262144). Keys
  and values of contexts up to 32768 tokens stay in VRAM, longer ones in RAM
  (up to 11 GiB at 1048576), with the blocks a token needs brought to the GPU.
  Lower `--ctx` on a machine with less RAM.
- Drafts from the model's MTP layer and from the context are on by default;
  they change the speed, not the text. `profiles/qwen4-35b-a3b.profile`
  holds this machine's settings for them (copy it beside `model.card` as
  `model.profile`, or pass `--profile`).
- Thinking takes the efforts `off`, `low`, `high` and `xhigh`; a request's
  `medium` runs as `high`.
- Images, tool use, both APIs, `--interactive` and the prefix cache work as
  on the other models. If another application takes VRAM or the driver
  loses the device, the engine loads again and replays the conversation.

### Qwen3.8-27B

```bash
qcli path/to/27-card/model.card --serve 8080 --host 127.0.0.1 --ctx 262144 \
    --prompt-cache-dir path/to/prompt-cache
```

- All weights stay in VRAM. Keys and values VRAM cannot hold go to RAM, 1 GB
  per 32k tokens, with the same output.
- Drafts come from the DFlash2 drafter, or from the MTP layer if the
  build has none, and from the context
  ([docs/qwen38-27b.md](docs/qwen38-27b.md) "Drafts").
  `profiles/qwen3.8-27b-card.profile` holds this machine's settings.

### Muse-Glimmer-1.5-30B

```bash
qcli path/to/muse-card/model.card --serve 8080 --host 127.0.0.1 --ctx 262144 \
    --prompt-cache-dir path/to/prompt-cache
```

- `--ctx` goes up to 1048576. All weights stay in VRAM; keys and values are in RAM, 0.2 GB per 32k tokens.
- Drafts come from the DFlash2 drafter, as a tree of up to 15 tokens, and from the context; they change the speed, not
  the text. `profiles/muse-glimmer-1.5-30b.profile` holds the model card's sampling and this machine's settings.
- Thinking takes the efforts `off`, `low`, `medium`, `high` and `xhigh`. The model itself has no switch for thinking off: with `off`
  the prompt asks for `low` and opens the reply to the user.
- An image has up to 4096 tokens by default (`--image-max-tokens` lowers it), so a screen of 1920x1080 is seen at its full size. No video.
- The model's prompt states the date, so the first request of a new day prefills everything.

### Loyal-6GB

```bash
qcli path/to/loyal-6gb.gguf --dflash path/to/27-card/dflash.safetensors \
    --serve 8080 --host 127.0.0.1 --ctx 262144 --prompt-cache-dir path/to/prompt-cache
```

- The weights fit in VRAM with the keys and values of the whole context, or of
  about 230000 tokens beside the drafter; the rest goes to RAM.
- `--dflash` can be left out if `dflash.safetensors` is beside the GGUF; with
  neither, drafts come from the context only.
- `profiles/loyal-6gb.profile` holds the model card's sampling (presence penalty
  1.5 with thinking too) and this machine's settings; copy it beside the GGUF.

### Qwen3.8-Flash-Next

```bash
qcli path/to/flash-card/model.card --serve 8080 --host 127.0.0.1 --prompt-cache-dir path/to/prompt-cache
```

- The dense parts and the most used experts are in VRAM, the other experts
  in RAM (~65 GB), read from there in place.
- `profiles/qwen3.8-flash-next-card.profile` holds this machine's settings.

Images, tool use, both APIs, `--interactive` and the prefix cache work on
these models (Loyal-6GB: no images) as on Qwen4-35B-A3B.

### Image generation (Qwen-Image-2.1)

`Qwen/Qwen-Image-2.1-Turbo` does text to image and edits with up to 10 reference
images, 8 denoising steps. The `image.card` set runs all of it on the
discrete GPU: 3.8 s for a 1 MP image, 5.5 s for an edit with one reference, with 14 GB
of RAM and no VRAM held between jobs.

```bash
# the discrete GPU's set (~40 min, 14 GB; needs the BF16 checkpoint only)
qcli path/to/Qwen-Image-2.1-Turbo --card-build path/to/qimage-card

# one image, or an edit with --image (repeatable)
qcli path/to/qimage-card/image.card --txt2img "a lighthouse at dusk, oil painting" -o out.png
qcli path/to/qimage-card/image.card --txt2img "make it winter" --image in.png -o out.png

# served next to a chat model (loaded on the first image job, dropped after --image-idle)
qcli path/to/qwen4/model.card --serve 8080 --image-model path/to/qimage-card/image.card --image-out-dir path/to/images
```

- **MCP** (`POST /mcp`, Streamable HTTP) offers the tools `generate_image` and
  `edit_image` (aspect or size, seed, steps, transparent background, and an
  `output_path` inside the client's roots or `--image-out-dir`), progress per
  step, cancellation. `qcli --mcp-stdio [URL]` bridges clients that only start
  commands.
- **OpenAI Images API.** `POST /v1/images/generations` and
  `/v1/images/edits` (`b64_json` responses).
- One job runs at a time across the devices. Chat requests wait while an
  image job runs, and vice versa. `qcli path/to/qimage-card/image.card --serve 8080`
  serves the image routes alone.

See [docs/image.md](docs/image.md) for details.

### Image generation (MiniMax-H3-Image)

`MiniMaxAI/MiniMax-H3-Image` does text to image and edits with up to 16
reference images (`<Picture N>` in the prompt), 6 fixed steps, 4 MP by
default and up to 16 MP. The same commands, MCP tools and routes as
Qwen-Image apply; the path picks the model, one image model per server. The
`image.card` set runs all of it on the discrete GPU: a 4 MP image in 8 s.

```bash
# the discrete GPU's set (~2 h; needs the BF16 checkpoint only)
qcli path/to/MiniMax-H3-Image --card-build path/to/h3-card

qcli path/to/h3-card/image.card --txt2img "a lighthouse at dusk, oil painting" -o out.png
qcli path/to/qwen4/model.card --serve 8080 --image-model path/to/h3-card/image.card --image-out-dir path/to/images
```

See [docs/h3image.md](docs/h3image.md) for details.

### Music generation (ACE Music v1 Flash)

ACE Music v1 Flash ([acemusic.ai](https://acemusic.ai)) makes songs with vocals and instrumentals as 48 kHz
stereo files from a description and lyrics, all on the discrete GPU: a minute of music takes
6.7 s, a song of 3:50 minutes 21 s.

```bash
# the discrete GPU's build (85 s)
qcli path/to/ACE-Music-V1-Flash --card-build path/to/music-card

# a song with its score (song.abc) and what a retake needs (song.song) beside it
qcli path/to/music-card/music.card --txt2music "warm acoustic folk, fingerpicked guitar, soft female vocal" --lyrics words.txt -o song.flac

# the score first, to edit it, then the song that follows it
qcli path/to/music-card/music.card --txt2music "warm acoustic folk" --lyrics words.txt -o song.abc
qcli path/to/music-card/music.card --txt2music "warm acoustic folk" --lyrics words.txt --score song.abc -o song.flac

# what is played as a MIDI file too (song.mid); plan, score and the transformer's texts on the standard output
qcli path/to/music-card/music.card --txt2music "warm acoustic folk" --lyrics words.txt --midi --print-text -o song.flac

# a score, edited or not, as a MIDI file, without the model
qcli path/to/music-card/music.card --score song.abc -o song.mid

# a voice that still has synthetic noise: filter more than by default
qcli path/to/music-card/music.card --txt2music "warm acoustic folk" --lyrics words.txt --noise-filter strong -o song.flac

# keep the first 42 seconds and go on from there in another way
qcli path/to/music-card/music.card --retake song.song --from 42 -o other.flac

# served next to a chat model: the MCP tool generate_music
qcli path/to/qwen4/model.card --serve 8080 --music-model path/to/music-card/music.card --image-out-dir path/to/files
```

One job runs at a time, as for images, and the model leaves the VRAM after each. See
[docs/music.md](docs/music.md) for details.

### Text recognition (GLM-OCR)

GLM-OCR reads PDFs and images of documents on the discrete GPU, with PP-DocLayoutV3 for the regions
of a page: the 41 pages of a paper in 10 s, as Markdown with tables and formulas.

```bash
# a PDF as Markdown, or some of its pages
qcli path/to/GLM-OCR --layout-model path/to/PP-DocLayoutV3 --ocr paper.pdf -o text.md
qcli path/to/GLM-OCR --layout-model path/to/PP-DocLayoutV3 --ocr paper.pdf --pages 5-9,12 -o text.md

# images of pages, in their order
qcli path/to/GLM-OCR --layout-model path/to/PP-DocLayoutV3 --ocr page1.png page2.png page3.png -o text.md

# with a comment before each page that says its number, to search and cite: <!-- page 12, printed iv -->
qcli path/to/GLM-OCR --layout-model path/to/PP-DocLayoutV3 --ocr paper.pdf --page-numbers -o text.md

# a single table as HTML, or the fields of a form as JSON
qcli path/to/GLM-OCR --ocr table.png --task table
qcli path/to/GLM-OCR --ocr card.jpg --fields '{"name": "", "date_of_birth": ""}'

# served next to a chat model: the MCP tool read_images
qcli path/to/qwen4/model.card --serve 8080 --ocr-model path/to/GLM-OCR --layout-model path/to/PP-DocLayoutV3 --image-out-dir path/to/files
```

Without `--layout-model` the text of a page **leaves out its tables**. See
[docs/ocr.md](docs/ocr.md) for details.

### Speech recognition (Cohere Transcribe 2)

Cohere Transcribe 2 writes down what is said in recordings on the discrete GPU, in 14 languages which it tells
apart itself: an hour of sound in 1.4 s, 2.3 s with the program's start.

```bash
# the text; the ending of -o picks the format: .txt, .srt, .vtt, .json (with the time of every word)
qcli path/to/cohere-transcribe-2.0 --transcribe talk.flac -o talk.txt
qcli path/to/cohere-transcribe-2.0 --transcribe talk.flac --language de -o talk.srt

# subtitles for a video (needs ffmpeg beside qcli or in PATH)
qcli path/to/cohere-transcribe-2.0 --transcribe talk.mp4 -o talk.srt

# all recordings of a directory, a file for each, without fillers and repeated words
qcli path/to/cohere-transcribe-2.0 --transcribe recordings/ --clean -o texts/

# when each word of a known text is said
qcli path/to/cohere-transcribe-2.0 --transcribe talk.flac --align script.txt -o talk.json

# served next to a chat model: the MCP tool transcribe_audio, and OpenAI's POST /v1/audio/transcriptions
qcli path/to/qwen4/model.card --serve 8080 --asr-model path/to/cohere-transcribe-2.0 --image-out-dir path/to/files
```

WAV and FLAC files are read directly. Other sound files and videos are converted by
[ffmpeg](https://ffmpeg.org) as they are read, if it is in the directory of `qcli` or in `PATH`. See
[docs/speech.md](docs/speech.md) for details.

## Clients

### Zed

The **Anthropic-compatible** provider supports everything (thinking toggle
and effort, thinking blocks, tools, images, `count_tokens`). In
`settings.json`:

```json
    "language_models": {
        "anthropic_compatible": {
            "qwen.rs": {
                "api_url": "http://localhost:8080",
                "available_models": [
                    {
                        "name": "Qwen3.8",
                        "display_name": "Qwen3.8",
                        "max_tokens": 262144,
                        "max_output_tokens": 32768,
                        "mode": {
                            "type": "adaptive"
                        },
                        "capabilities": {
                            "tools": true,
                            "images": true,
                            "prompt_caching": false
                        }
                    }
                ]
            }
        }
    }
```

- The same entry serves every model. The server does not check the request's
  `model` and echoes it back.
- Without `mode`, Zed shows no thinking toggle.
- The API key (Settings > AI > LLM Providers > qwen.rs) can be any text, or is
  one of the server's with `--api-key`.
- Zed sends `temperature: 1.0` on every request. The server drops it by
  default (`--client-ignore`), so the profile's temperature applies.

The **llama.cpp** provider works too (API URL `http://localhost:8080`, and Zed
reads the context window from `/props`), without the thinking toggle.

**Image, music, OCR and speech tools in Zed.** Start the server with `--image-model`, `--music-model`, `--ocr-model` or
`--asr-model` and
with `--image-out-dir DIR` pointing at a directory that holds your projects
(Zed declares no MCP roots, so without it no `output_path` is writable), and
add:

```json
"context_servers": { "qwen-image": { "url": "http://localhost:8080/mcp" } },
"context_server_timeout": 600
```

Zed's default timeout of 60 s cancels 1-megapixel jobs. 600 s is its
maximum. A server with `--api-key` also needs
`"headers": { "Authorization": "Bearer KEY" }` beside the `url`.

### Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=sk-local-dummy \
ANTHROPIC_MODEL=claude-sonnet-5-5 \
ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-sonnet-5-5 \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude
```

- `ANTHROPIC_MODEL` must be an id **Claude Code recognizes**, because it rejects
  unknown ones before any HTTP call. The server ignores the field and echoes
  it back.
- `ANTHROPIC_API_KEY` can be any text, or is one of the server's with `--api-key`.
- On Windows Claude Code runs commands through PowerShell, so allow rules
  for them are written `PowerShell(python:*)`; `Bash(...)` rules do not match.
- Claude Code sizes its context to the Claude model it thinks it is talking
  to (200k), not to the server's. A request longer than the context is
  refused with a 400, which Claude Code reports as "Prompt is too long":
  `/compact` then, or serve the full 262144.

### OpenCode

The server hands OpenCode its configuration (`GET /.well-known/opencode`):

```bash
opencode auth login http://127.0.0.1:8080
```

On every start OpenCode then reads it again and adds the provider `qwen-rs`
with the loaded model (`qwen-rs/Qwen4-35B-A3B`, `qwen-rs/Muse-Glimmer-1.5-30B`, ...):

- the Anthropic API, with tools, thinking blocks and images when the model
  has its vision tower;
- the context of `--ctx` as the model's limit, by which OpenCode compacts
  the conversation;
- the model's thinking efforts as variants (Qwen4-35B-A3B `low`, `high`,
  `xhigh`; the 27B and Flash-Next `low`, `medium`, `xhigh`; Muse-Glimmer all four), chosen in the TUI
  or with `opencode run --variant high` (`--thinking` shows the thinking
  blocks). Without a variant thinking is off;
- with `--image-model`, `--music-model`, `--ocr-model` or `--asr-model`, their tools as the MCP server
  `qwen-image` (without an image model `ace-music`, without that `glm-ocr`, with speech alone `cohere-transcribe`).

Notes:

- The login is kept: every later start reads the configuration again,
  following the server's model and `--ctx`. **While the server is down
  OpenCode does not start at all**, whatever the provider: it fails at once
  where the port refuses (localhost), and waits for the network's timeout
  where a firewall drops the connection. Remove the login with `opencode auth
  logout`, or configure OpenCode by hand (below) for a server that is not
  always running.
- The login runs `opencode --version` on the client, as the credential is
  not checked.
- With `--api-key`, set the environment variable `QWEN_RS_API_KEY` to one of the
  keys where OpenCode runs, permanently: it is read at every start. A login made
  before the server had keys has to be made again once.
- The URL is the one OpenCode reaches the server at. From another machine,
  start the server with `--host` on an address that machine reaches, and with
  `--api-key`. Nothing is encrypted, so do that only on a trusted network.
- Generated images and songs are written on the server's machine: an `output_path`
  from a client elsewhere names a file there.
- A prompt longer than the context is refused with a 400 that OpenCode
  recognizes as a context overflow: it compacts the conversation and goes on.
- The first prompt of a session is ~11k tokens (tools and instructions), and
  with `--prompt-cache-dir` its prefill is paid once per machine. OpenCode
  also asks the same model for a session title, which is one short extra
  request.

**By hand**, the same provider in `opencode.json` (`~/.config/opencode/`, or
the project's):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qwen-rs": {
      "npm": "@ai-sdk/anthropic",
      "name": "qwen.rs",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local"
      },
      "models": {
        "Qwen4-35B-A3B": {
          "name": "Qwen4-35B-A3B (qwen.rs)",
          "tool_call": true,
          "reasoning": true,
          "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 1048576, "output": 32768 },
          "variants": {
            "low": { "thinking": { "type": "enabled", "budgetTokens": 4096 }, "effort": "low" },
            "high": { "thinking": { "type": "enabled", "budgetTokens": 16384 }, "effort": "high" },
            "xhigh": { "thinking": { "type": "enabled", "budgetTokens": 32768 }, "effort": "max" }
          }
        }
      }
    }
  },
  "mcp": { "qwen-image": { "type": "remote", "url": "http://127.0.0.1:8080/mcp" } }
}
```

- `baseURL` ends in `/v1`, because the package appends `/messages`. The API
  key can be any text (with `--api-key` one of the server's, which the `mcp`
  entry then needs too, as `"headers": { "Authorization": "Bearer KEY" }`), and
  the model id any name, because the server does not check it. Set `limit.context` to the server's `--ctx` (1048576 in the
  Qwen4-35B-A3B example of [Running](#qwen4-35b-a3b)).
- With the server down OpenCode still starts and its other providers work;
  a request to `qwen-rs` fails and is retried. The `mcp` entry, though, makes
  every session wait for the connection where a firewall drops it (another
  machine's server), so leave it out there unless image or music generation is served.
- `effort` takes Anthropic's names: `low`, `medium`, `high` and `max` (the
  template's `xhigh`); on the 27B and Flash-Next `high` is `xhigh` too.
- The **OpenAI-compatible** package (`"npm": "@ai-sdk/openai-compatible"`
  with the same `baseURL`) works too, but OpenCode sends no thinking switch
  on it, so thinking runs at the server's default for that API (on, `xhigh`)
  unless the server is started with `--think`.

## Configuration

### Main flags

| Flag | Default | Effect |
|---|---|---|
| `--serve [PORT]`, `--host H` | 8080, 127.0.0.1 | HTTP server |
| `--api-key KEY` | none | on the server, refuse requests without one of the given keys (repeatable, all with the same scope), sent as `x-api-key` or `Authorization: Bearer`; [docs/server.md](docs/server.md#api-keys) |
| `--interactive`, `--generate [PROMPT]` | | terminal chat / one answer (`@FILE` reads the prompt from a file) |
| `--system TEXT` | | system prompt (CLI) |
| `--think off\|low\|medium\|high\|xhigh`, `--no-preserve-thinking` | CLI `medium` (Qwen4-35B-A3B's `high`, which it also takes as `medium`; Muse-Glimmer `xhigh`), server off on `/v1/messages` and on on `/v1/chat/completions` | thinking and its effort; `high` is for Qwen4-35B-A3B and Muse-Glimmer only. With `--serve`, the default of requests that do not say |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`, `--rep` | the profile's | sampling (CLI) |
| `--max-new N`, `--seed S` | 16, 1234 | tokens to generate at most, sampler seed (CLI) |
| `--profile FILE` | `QWEN_PROFILE`, else `<model>.profile` beside the model, else built in | sampling and decoding settings per thinking mode and context depth |
| `--tune-profile OUT` | | measure this machine's decoding settings and write a profile |
| `--client-ignore PREFIX=FIELD[,FIELD...]` | `*=temperature` | on the server, drop these request fields of clients whose `User-Agent` starts with `PREFIX` (`*` = all, `off` = none) |
| `--stream-ms N` | 500 | on the server, send a streamed reply's text and reasoning at most once per `N` ms (`0` = one delta per token) |
| `--prompt-cache-mb N` | 32768 | server prefix-cache budget, `0` disables it |
| `--prompt-cache-dir DIR` | off | disk tier, where shared prefixes persist across restarts |
| `--prompt-cache-disk-mb N` | `--prompt-cache-mb` | disk tier budget |
| `--prompt-cache-spill` | off | states evicted from RAM go to the disk tier (only those worth their SSD wear) |
| `--image-model image.card`, `--image-out-dir DIR`, `--image-idle SECS` | off, none, 300 | image generation next to chat on the server |
| `--music-model music.card` | off | music generation next to chat on the server; writes into the same `--image-out-dir` |
| `--ocr-model GLM_OCR_DIR`, `--layout-model PP_DOCLAYOUT_DIR` | off | text recognition next to chat on the server, as the MCP tool `read_images`; the second one for whole pages |
| `--asr-model COHERE_TRANSCRIBE_DIR` | off | speech recognition next to chat on the server, as the MCP tool `transcribe_audio` and `POST /v1/audio/transcriptions` |
| `--progress`, `--no-keep-awake` | off, keep awake | progress bars on stderr, and let Windows sleep (by default the process keeps the display and the system on) |
| `--record-requests DIR` | off | save every POST request to `DIR` on the server (`crates/server/examples/replay.rs` posts them again) |
| `--ctx N` | 262144 | context window. **Always set it for the server** (Zed reads it from `/props`) |
| `--image FILE` | | image for `--generate` / the first chat turn (repeatable) |
| `--image-max-tokens N` | 1024, Muse-Glimmer 4096 | per-image cap in tokens (the vision cost setting) |
| `--tokenize TEXT` | | print the model's token ids for `TEXT` |

[crates/qcli/README.md](crates/qcli/README.md) (in the source tree) lists the flags and the main environment variables.

### Profiles

Sampling defaults and the speculative-decoding settings come from a profile,
per thinking mode and context depth. Without one, the model cards' values
apply. Thinking uses temperature 1.0, top-p 0.95, top-k 20, and non-thinking uses 0.7,
0.8, 20 and a presence penalty of 1.5 on the generated tokens (Muse-Glimmer: 1.0, 0.95, 64 for both). A request for
temperature 0 gets no penalties it did not ask for. A request's own `top_p`
and other sampling fields take precedence, but its `temperature` is dropped
by default so the profile's applies (`--serve --client-ignore off` honors it,
as `docs/server.md` explains). A `QWEN_*` variable set in the shell wins over the profile's.

`profiles/` holds the profiles tuned on this machine
(`qwen4-35b-a3b.profile`, `qwen3.8-27b-card.profile`, `muse-glimmer-1.5-30b.profile`, `loyal-6gb.profile`,
`qwen3.8-flash-next-card.profile`); measure new ones with `--tune-profile`. A file named like the
model with `.profile` beside it is picked up by `--serve`, `--generate` and
`--interactive`. To measure a new one (it runs a coding-agent conversation
up to the context size: 4 minutes for Qwen4-35B-A3B, 8 for Muse-Glimmer to 130k tokens, 9 for Flash-Next; `--tune-quick` and
`--tune-depths 1,16384` give a first look sooner):

```bash
qcli MODEL.card --tune-profile MODEL.profile
```

`crates/server/src/profile.rs` documents the format.

### Thinking

Thinking is off by default on the Anthropic API, because reasoning tokens
cost decode time. A request enables it with `"thinking": {"type":
"enabled"}`. The OpenAI / llama-server API (`/v1/chat/completions`) turns it
on by default, as llama-server does (Zed's llama.cpp provider sends no
switch). A request turns it off with `chat_template_kwargs.enable_thinking:
false`. `--serve --think off` makes off the default of both.

## Caveats

- **The first turn prefills everything.** An agent's ~30k-token preamble is
  prefilled once; with `--prompt-cache-dir` once per machine rather than once
  per session.
- **Decode slows as the context grows**, since every token reads the keys of
  the attention layers.
- **One request at a time**, and a second one waits. An image, music, OCR or speech job holds the
  GPU, so chat waits while it runs.
- **Parallel tool calls are parsed but rarely produced.** The model nearly
  always emits one call per turn.
- **No server-side tools.** `web_search` and other tools declared by `type`
  without an `input_schema` are skipped, since nothing here could run them.
- **These models only.** The graphs, the chat templates and the vision towers
  are written for Qwen4-35B-A3B, Qwen3.8-27B, Muse-Glimmer-1.5-30B, Loyal-6GB, Qwen3.8-Flash-Next,
  Qwen-Image-2.1-Turbo, MiniMax-H3-Image, ACE Music v1 Flash, GLM-OCR, PP-DocLayoutV3 and Cohere Transcribe 2.
  Other checkpoints will not load usefully.
- **Vision limitations.** Images are resized with a Pillow-compatible bicubic filter (as
  the Hugging Face processor does; Muse-Glimmer's with Pillow's Lanczos) where llama.cpp uses bilinear, so
  pixel-exact agreement with llama.cpp is not expected.
- **The server does not fetch.** Remote `http(s)` image URLs are refused, so
  send base64 or a `data:` URL. There is no encryption, no rate limiting, no
  request size policy and, without `--api-key`, no authentication, so bind the
  server to localhost or use keys on a trusted network.

## Development

To run the tests, use `cargo test --workspace --release`, and for the GPU
engines `cargo test -p chat -p cardbuild --features vulkan -- --test-threads=1`
(the tests share the card).

The crates the build pulls in are `ash` 0.38 (only with the `vulkan` feature),
`fancy-regex` 0.13 (the tokenizer's pre-tokenizer) and `image` 0.25 (PNG /
JPEG / BMP / PNM decoding only), plus 26 transitive crates pinned in
`Cargo.lock`. No crate of the build is C code (the mingw-w64 C runtime is linked statically, see `THIRD-PARTY-NOTICES.txt`); the build scripts only write the
linker map and deflate embedded data (shaders, tables, texts) with
`miniz_oxide`, which `image` links anyway. Binaries carry no build-machine
paths (cargo `trim-paths`, nightly).

Needed only for specific tasks:

| Task | Needs |
|---|---|
| Editing a compute shader (`crates/{chat,cardbuild,imagegen,musicgen,ocr,asr}/src/shaders/*.glsl`) | `glslc` (shaderc v2026.3 or newer), then the directory's `build.sh` |
| Tests with PDF files (`cargo test -p pdf`; skipped without it) | pdfium: `bash scripts/pdfium.sh target/pdfium`, and `QWEN_PDFIUM` with the library's full path |
| GPU tests and benchmarks (`--features vulkan`, `matbench`, `spvstats`) | a Vulkan device, and for `spvstats` also `VK_KHR_pipeline_executable_properties` |
| Regenerating test fixtures (`crates/*/tests/*.py`) | Python 3 with `jinja2` (chat template), `Pillow` and `numpy` (image / vision references) |
| Image generation reference dumps (`crates/imagegen/scripts/qimage_refdump.py`) | Python 3 with `diffusers` 0.42 and `transformers` 5 (ComfyUI's embedded Python has both) |
| NPU experiments (`crates/npu/scripts`, which rewrite an OpenVINO export's graphs; `qwen4_ref.py`, `qwen35_ref.py`, `muse_ref.py` and `muse_image_ref.py` there make the GPU builds' reference data) | Python 3 with `openvino` and `numpy`, an OpenVINO export, a POSIX `sh` and PowerShell |
| Building or writing NPU SHAVE kernels (`crates/npu/shave/*.sk`) | nothing extra, because our own kernel compiler, assembler and linker are included (`cargo build --release -p npu --example shave`, with the language in `crates/npu/SHAVE-DSL.md`) |
| Adding an instruction to the SHAVE kernel language | the NPU, because `crates/npu/scripts/shavedev.py` measures it on the device (`crates/npu/NPU.md` §2 "Provenance") |

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How it works, covering crates, the card file, the model and chat-format descriptors, the engines, speculative decoding, and adding a model |
| [docs/qwen4.md](docs/qwen4.md) | Qwen4-35B-A3B on the GPU: requirements, sizes, placement, the engine and its speed, reference points, quantization, chat format |
| [docs/flash-next.md](docs/flash-next.md) | Qwen3.8-Flash-Next on the GPU: build, precisions, accuracy, speed |
| [docs/qwen38-27b.md](docs/qwen38-27b.md) | Qwen3.8-27B on the GPU: formats and their accuracy, build, drafts, speed, memory |
| [docs/muse.md](docs/muse.md) | Muse-Glimmer-1.5-30B on the GPU: format and its accuracy, build, drafts in trees, images, speed, memory, license |
| [docs/loyal.md](docs/loyal.md) | Loyal-6GB on the GPU: the ternary format, accuracy, drafts, speed, memory |
| [docs/server.md](docs/server.md) | The HTTP APIs, tool use and the model's call format, the prefix cache, clients |
| [docs/image.md](docs/image.md) | Image generation, covering the model, the card backend and its build, MCP and the Images API |
| [docs/h3image.md](docs/h3image.md) | Image generation with MiniMax-H3-Image, covering the model, the card backend and its measurements |
| [docs/music.md](docs/music.md) | Music generation with ACE Music v1 Flash, covering its use, the model, accuracy, speed and license |
| [docs/ocr.md](docs/ocr.md) | Text recognition with GLM-OCR and PP-DocLayoutV3, covering their use, their limits, the engine, accuracy and speed |
| [docs/speech.md](docs/speech.md) | Speech recognition with Cohere Transcribe 2, covering its use, subtitles, the server's routes, the engine, accuracy and speed |
| [docs/vision.md](docs/vision.md) | Running images through the model, and the invariants of the vision path |
| [docs/optimizations.md](docs/optimizations.md) | Optimization techniques that proved successful and those measured and rejected, with relative gains, to shorten work on a new model path |

In the source tree only (not in the release bundle):

| Document | Contents |
|---|---|
| [crates/qcli/README.md](crates/qcli/README.md) | Every command-line flag and environment variable |
| [crates/npu/NPU.md](crates/npu/NPU.md) | The NPU hardware and compiler as this project uses them |
| [crates/npu/SHAVE-DSL.md](crates/npu/SHAVE-DSL.md) | The SHAVE kernel language and its compiler |
| [crates/npu/compiler-patches/README.md](crates/npu/compiler-patches/README.md) | The patches to the Intel NPU compiler, and how to build it |

## License

See [LICENSE](LICENSE).

## Disclaimers

### AI assistance

This software was developed with the assistance of AI-based tools.
All design decisions and final content remain the responsibility of the human author.

Users should be aware that AI-assisted code generation may introduce subtle errors,
security vulnerabilities or suboptimal patterns that standard review processes
might not catch. Independent review and thorough testing before use in production
environments is strongly recommended.

### Affiliation

This project is an independent, open source project and is **not affiliated, associated,
authorized, endorsed by or in any way officially connected with Alibaba Group Holding Limited**,
Alibaba Cloud, **Meta Platforms, Inc.** or any of their subsidiaries or affiliates.

All product names, logos, brands, trademarks, and registered trademarks mentioned or referenced in
this project are the property of their respective owners.
