# `qcli` command-line reference

The front-end binary is `target/release/qcli.exe` (build with
`cargo build --release -p qcli --features vulkan`).

The **first argument selects the backend by what it is**:

| Argument | Backend |
|---|---|
| `<model.card>` (text file of `key = path` lines) | the engine on the discrete GPU (`crates/chat`) its `arch` names: `qwen4` (Qwen4-35B-A3B, Qwen3.8-Flash-Next), `qwen35` (Qwen3.8-27B), `muse` (Muse-Glimmer-1.5-30B, `docs/muse.md`) |
| `<loyal-6gb.gguf>` | the same engine as Qwen3.8-27B's, with the ternary weights read from the GGUF (`docs/loyal.md`); no other GGUF |
| `<bf16-checkpoint-dir>` + `--card-build OUT` | build a model's files for the discrete GPU (no inference) |
| `<image.card>` + `--txt2img` / `--serve` | image generation (`crates/imagegen`), either one image or an images-only server |
| `<music.card>` + `--txt2music` / `--retake` / `--score` / `--serve` | music generation (`crates/musicgen`), either one song or a server of music alone |
| `<glm-ocr-checkpoint-dir>` + `--ocr` / `--serve` | text recognition (`crates/ocr`), either some images or a server of OCR alone |
| `<cohere-transcribe-checkpoint-dir>` + `--transcribe` / `--serve` | speech recognition (`crates/asr`), either some recordings or a server of speech alone |
| `--mcp-stdio [URL] [--api-key KEY]` (no model) | stdio bridge to a server's MCP endpoint |
| `--version` / `-V` (no model) | print `qwen.rs <version>` |

`--image` / image blocks use the tower the `model.card` names (`vision =
FILE`). The engine drafts with what its build holds.

---

## Modes (model argument `<model.card>`)

| Flag | Effect |
|---|---|
| `--generate [<prompt>]` | One-shot generation. `@FILE` reads the prompt from a file (long prompts overflow the Windows command line). Prints a `[perf]` line (prefill / decode tok/s) plus an `[eff]` line (CPU-seconds, joules and tok/J per phase, see `QWEN_ENERGY`). |
| `--interactive` | Multi-turn chat on stdin, where only each turn's new tokens are prefilled. `/image <file>` attaches an image to your next message, `/exit` quits. |
| `--tokenize <text>` | Print the token ids of `text`, one per line. Literal `\n` is expanded, and `@FILE` reads the text from a file. |
| `--serve [PORT]` | Start the HTTP server (default port **8080**) with Anthropic `/v1/messages` (SSE), `count_tokens`, OpenAI `/v1/chat/completions`, `/v1/models`, `/props`, `/health`. The model is loaded once; one request runs at a time. |
| `--tune-profile OUT` | Measure this machine's decode knobs for agentic coding (a Claude-Code-like conversation grown to each depth, in process) and write a profile. Load flags as for `--serve`, plus `--tune-depths D,D,..`, `--tune-modes think,nothink`, `--tune-tokens N`, `--tune-rounds N`, `--tune-corpus DIR`, `--tune-quick`. |

## Generation options

Defaults shown. All apply to `--generate` / `--interactive` (and `--serve`,
where per-request JSON wins).

| Flag | Default | Meaning |
|---|---|---|
| `--chat` | off | Render the prompt through the model's chat template (on automatically for `--interactive`, and whenever `--system`, `--think` or an image is present). |
| `--system <text>` | none | System prompt, rendered as a system turn. |
| `--think off\|low\|medium\|high\|xhigh` | `medium` (Muse-Glimmer `xhigh`) | Thinking and its effort (the template's `enable_thinking` / `reasoning_effort`, and `medium` adds no instruction; Qwen4-35B-A3B calls it `high` and takes either name). `high` is for Qwen4-35B-A3B and Muse-Glimmer only. With `--serve`, it sets the default of requests that do not say (else off on `/v1/messages`, on on `/v1/chat/completions`). |
| `--no-preserve-thinking` | none | Past turns carry no reasoning (`--interactive` rewinds to the previous reply's header each turn). With `--serve` it sets the default of requests. |
| `--profile FILE` | `QWEN_PROFILE`, else `<model>.profile` beside the model, else built in | Sampling defaults and decode knobs per thinking mode and context depth (`crates/server/src/profile.rs`). |
| `--no-keep-awake` | none | Let Windows put the display and the system to sleep while `qcli` runs. By default the process holds both on until it exits (`SetThreadExecutionState`), so a long run is not suspended. Also `QWEN_KEEP_AWAKE=0`. |
| `--progress` | off | A progress bar per prefill on stderr (tokens done, tok/s, ETA), redrawn at most once per second. A prefill under a second draws none. Decode shows tokens so far, tok/s, elapsed time and (engines drafting) tok/step, in the console window's title with `--generate` / `--interactive` (the answer streams to the console, and the old title comes back afterwards) and as a stderr line with `--serve`. Also `QWEN_PROGRESS=1`. |
| `--max-new N` | 16 | Max tokens to generate. |
| `--temp T`, `--top-k K`, `--top-p P`, `--min-p P` | the profile's | Sampling (built in, thinking 1.0 / 20 / 0.95 and non-thinking 0.7 / 20 / 0.8; Muse-Glimmer 1.0 / 64 / 0.95 for both). `--temp 0` is greedy and keeps only the penalties given explicitly. |
| `--presence-penalty X`, `--rep R` | the profile's | Presence / repetition penalty on the generated tokens (built in, 1.5 presence without thinking on the Qwen models, else none). |
| `--seed S` | 1234 | Sampler seed (reproduces a run). |

## Model / resource options

| Flag | Default | Meaning |
|---|---|---|
| `--ctx N` | 262144 | Context window in tokens (Qwen4-35B-A3B and Muse-Glimmer: up to 1048576). |
| `--image <file>` | none | Attach an image (repeatable). Formats are PNG, JPEG, BMP, Netpbm. Without a vision tower in the build, an image is an error, not a silent drop. |
| `--image-max-tokens N` | 1024, Muse-Glimmer 4096 | Cost knob, in *merged* tokens, for how many text tokens the tower's output occupies (4N patches through the tower). |
| `--prompt-cache-mb N` | 32768 | MiB of states `--serve` keeps for the prefix cache (`crates/prefixcache`). 0 disables it. |
| `--prompt-cache-dir DIR` | none | Disk tier of `--serve`. Shared prefixes are written there (pack files, keyed on the model's contents) and found again after a restart. Writes are limited by flash wear (`QWEN_CACHE_WEAR_S_PER_GB`, `QWEN_CACHE_WRITE_GB_DAY`). |
| `--prompt-cache-disk-mb N` | `--prompt-cache-mb` | Budget of the disk tier. |
| `--prompt-cache-spill` | off | States evicted from RAM go to the disk tier (when worth their writes) and are read back when that beats the prefill. |

## Server options

| Flag | Default | Meaning |
|---|---|---|
| `--host H` | 127.0.0.1 | Bind address for `--serve`. |
| `--api-key KEY` | none | Repeatable. Requests need one of the given keys, as `x-api-key: KEY` or `Authorization: Bearer KEY`, else they get a 401; each key opens every route. `/health` and `/.well-known/opencode` need none. |
| `--client-ignore PREFIX=FIELD[,FIELD...]` | `*=temperature` | Repeatable. Drop these top-level request fields from clients whose `User-Agent` starts with `PREFIX` (`*` = every client), so the profile's values apply. Giving the flag replaces the default, and `off` clears it. |
| `--stream-ms N` | 500 | A streamed reply's text and reasoning go out at most once per `N` ms, each delta with everything since the last; the first delta, a switch from reasoning to text and the end go out at once. `0` sends one delta per token. |
| `--record-requests DIR` | none | Make the server write every POST to `DIR` as it arrives (`{unix ms}-{n}.req` with the request line, the headers without the API key, and the body). `cargo run --release -p server --example replay -- DIR [HOST:PORT]` posts them to a running server again, one after the other without the original gaps, and prints each one's time to first content and total. |

Run `--serve` with an explicit `--ctx`, because Zed reads the context window from
`/props`.

## Models on the discrete GPU (model argument `<model.card>`)

`model.card` is a text file of `key = path` lines that `--card-build` writes.
With `arch = qwen4` (Qwen4-35B-A3B and Qwen3.8-Flash-Next) the keys are
`weights` (the directory of the `layer-*` files), `ngram` (the n-gram table,
read per token from disk), `emb`, `tokenizer`, `mtp` (the MTP layer: drafts),
`vision` (the vision tower's weights) and `gpu` (part of the Vulkan adapter's
name; default the first discrete GPU). `arch = qwen35` (Qwen3.8-27B) has no
`ngram` and may name `dflash` (the DFlash2 drafter); `arch = muse` (Muse-Glimmer-1.5-30B) has neither `ngram`
nor `mtp`. Unknown keys are an
error.

A GGUF of Loyal-6GB takes the place of a `model.card` and has everything but a
drafter:

| Flag | Default | Effect |
|---|---|---|
| `--dflash FILE` | `dflash.safetensors` beside the GGUF, if there is one | The DFlash2 drafter to draft with: the `dflash.safetensors` of a Qwen3.8-27B build. Refused with a `model.card`, which names its own. `QWEN_DRAFTER=none` loads none. |

## Image generation (model argument `<image.card>`, or `--image-model`)

Qwen-Image-2.1 (`docs/image.md`) or MiniMax-H3-Image (`docs/h3image.md`) on the
discrete GPU, picked by the checkpoint the `image.card` names, which
`--card-build` writes from the checkpoint directory (feature `vulkan`).
MiniMax-H3-Image has 6 fixed steps (no `--steps`), a 4 MP default canvas and up
to 16 references.

| Flag | Default | Effect |
|---|---|---|
| `--txt2img PROMPT -o FILE.png` | none | One image without a server. `--image FILE` (repeatable) makes it an edit. The other options are `--size WxH` (multiples of 32), `--resolution N` (Qwen-Image: edit inputs and an unsized target at N^2 pixels, default 1024), `--seed N`, `--steps N` (0 = default, 8 steps of which the last one is for fine texture; 8 = the saved schedule, 9 = that and the texture step, 7 and 6 = faster drafts that fray small text, range 1-50), `--noise FILE.f32`. |
| `--serve [PORT]` | 8080 | With an `<image.card>` first, it serves the image routes only (`POST /mcp`, `/v1/images/generations`, `/v1/images/edits`). |
| `--card-build OUT` | none | Build an image model's files for the discrete GPU from its checkpoint directory: the text encoder and the transformer in a trellis code of 8 bits a weight, the vision tower, `OUT/image.card` (Qwen-Image ~40 min, 14 GB; MiniMax-H3-Image ~2 h). Continues after the last whole layer. `--card-parts te,dit` builds only one of the two; another name fails before any work. |
| `--image-model image.card` | none | With any other `--serve`, it serves the image routes next to chat. The model loads on the first image job and chat waits while one runs. |
| `--image-out-dir DIR` | none | Repeatable. Where MCP clients may write besides their roots. The first takes files without an `output_path`. |
| `--image-idle SECS` | 300 | Drop the image model after this long without a job. |
| `--mcp-stdio [URL]` | `http://127.0.0.1:8080` | First argument, no model. One JSON-RPC message per stdin line is POSTed to `URL/mcp`, with answers (and SSE events) one per stdout line. `--api-key KEY` for a server that needs one. |

## Music generation (model argument `<music.card>`, or `--music-model`)

ACE Music v1 Flash (acemusic.ai, `docs/music.md`) on the discrete GPU (feature `vulkan`).

| Flag | Default | Effect |
|---|---|---|
| `--txt2music DESCRIPTION -o FILE` | none | One song without a server, as `.flac` or `.wav`, its score (`.abc`) and what a retake needs (`.song`) beside it; `-o FILE.abc` writes the score alone, `-o FILE.mid` that and its MIDI file. Description and lyrics have at most 4096 characters together. |
| `--lyrics FILE\|TEXT` | none | The words, under marks such as `[Verse 1]`; without words the piece is instrumental. |
| `--duration S`, `--bpm N`, `--key K`, `--metre N`, `--language CODE` | the model's choice | Values of the plan: seconds (up to 600), tempo, key (`C minor`, `F# major`, `Bb`), beats of a bar, language of the words. |
| `--score FILE.abc`, `--no-score` | the model writes one | A score to follow, or none. `--score FILE.abc -o FILE.mid` makes a MIDI file of it without the model. |
| `--midi` | off | What is played as a MIDI file (`.mid`) beside the sound and in time with it: melodies, chords, bass and drums with their loudness, tempo, metre, key and section markers. |
| `--print-text` | off | The plan, the score and the transformer's two texts on stdout before the music is made (otherwise the plan on stderr at the end). |
| `--seed N`, `--steps N` | random, 14 | Random numbers; evaluations of the transformer. |
| `--noise-filter off\|balanced\|strong` | `balanced` | How much of the decoder's synthetic noise on voices is taken out: `strong` for a voice that still sounds noisy, `off` for the decoder's sound. |
| `--retake FILE.song --from S -o FILE` | none | Keep the first S seconds of a song and go on from there. |
| `--serve [PORT]` | 8080 | With a `<music.card>` first, it serves music alone (`POST /mcp`). |
| `--music-model music.card` | none | With any other `--serve`, the MCP tool `generate_music` next to chat. Loaded for each job, chat waits while one runs; writes into the client's roots and `--image-out-dir`. |
| `--card-build OUT` | none | On the checkpoint's directory: the language model in a trellis code of 4 bits a weight and `OUT/music.card` (85 s). |

## Text recognition (model argument `<glm-ocr-checkpoint-dir>`, or `--ocr-model`)

GLM-OCR and PP-DocLayoutV3 (`docs/ocr.md`) on the discrete GPU (feature `vulkan`), from the checkpoints as downloaded.

| Flag | Default | Effect |
|---|---|---|
| `--ocr FILE...` | none | What PDFs and images say, in their order, on stdout. PDF (with pdfium's library beside `qcli`), PNG, JPEG, BMP, Netpbm. The exit code is 1 if an image or a page could not be read. |
| `--pages LIST` | all | The pages to read of a PDF, such as `3`, `5-9,12` or `20-`. |
| `--layout-model DIR` | none | PP-DocLayoutV3's checkpoint, which finds the regions of a page; with `--ocr` and with `--serve`. |
| `--task page\|text\|table\|formula` | `page` with `--layout-model`, else `text` | A whole page as Markdown, the running text with its formulas (**tables are left out**), a table as HTML, or a formula as LaTeX. |
| `--fields FILE.json\|JSON` | none | Instead of a task: a JSON object with empty strings, which the model fills in. |
| `--prompt TEXT` | none | Instead of a task: an instruction as it is. |
| `-o FILE` | stdout | Where the text goes. |
| `--page-numbers` | off | A comment before the text of each image, `<!-- page 12, printed iv -->`: the image's number, or the page's in a call with one PDF, and, with the task `page`, the one printed on it. |
| `--first-page N` | 1 | The number of the first image or of a PDF's first page, for a document read in several calls; turns `--page-numbers` on. |
| `--image-max-tokens N` | 6144 | Tokens of an image at most; larger images are made smaller. |
| `--max-new N` | 8192 | Tokens of the text of an image or a region at most. |
| `--serve [PORT]` | 8080 | With the checkpoint first, it serves OCR alone (`POST /mcp`). |
| `--ocr-model DIR` | none | With any other `--serve`, the MCP tool `read_images` next to chat. In RAM from the first job on, in VRAM only during one; writes into the client's roots and `--image-out-dir`. |

## Speech recognition (model argument `<cohere-transcribe-checkpoint-dir>`, or `--asr-model`)

Cohere Transcribe 2 (`docs/speech.md`) on the discrete GPU (feature `vulkan`), from the checkpoint as downloaded.

| Flag | Default | Effect |
|---|---|---|
| `--transcribe FILE\|DIR...` | none | What is said in the recordings, on stdout. WAV and FLAC, and with an `ffmpeg` in the directory of `qcli` or in `PATH` all other sound files and videos; a directory stands for all such files in it. The exit code is 1 if one could not be read. |
| `--language CODE` | `auto` | `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`; by default the model finds out, which is less sure for less than 4 s. |
| `--clean` | off | Without fillers and repeated words. |
| `--format text\|srt\|vtt\|json` | the ending of `-o`, else `text` | The text, subtitles, or the text with segments and words and their times. |
| `--align FILE` | none | The text of the one recording: only the times of its words are looked for, as `json` by default. |
| `-o FILE\|DIR` | stdout | Where the result goes; into a directory a file for each recording. |
| `--serve [PORT]` | 8080 | With the checkpoint first, it serves speech alone (`POST /mcp`, `POST /v1/audio/transcriptions`). |
| `--asr-model DIR` | none | With any other `--serve`, the MCP tool `transcribe_audio` and OpenAI's route next to chat. In RAM from the first job on, in VRAM only during one; writes into the client's roots and `--image-out-dir`. |

## `--card-build` (model argument `<bf16-checkpoint-dir>`)

Build a chat model's files for the discrete GPU from its BF16 checkpoint
(`crates/cardbuild`), with no Python: Qwen4-35B-A3B (~20 min), Qwen3.8-Flash-Next
(71 min), Qwen3.8-27B (36 min) and Muse-Glimmer-1.5-30B (~9 min with its drafter). A step is skipped when its output already
exists, and a build continues after the last whole layer. On an image model's
checkpoint the same flag builds its `image.card`, on ACE Music's its `music.card` (above).

```
qcli.exe <bf16-checkpoint-dir> --card-build OUT [--card-steps a,b,..] [--card-no-gpu] [--card-drafter DFLASH2_DIR]
```

| Flag | Default | Meaning |
|---|---|---|
| `--card-build OUT` | none | Output directory (required). |
| `--card-steps a,b,..` | all | Steps to run, by the model's `arch`: `qwen4` `emb`, `ngram`, `weights`, `vis`, `sets`; `qwen35` and `muse` `emb`, `weights`, `vis`, `sets`. Another name fails before any work, with the list. |
| `--card-no-gpu` | off | Run the build on the cores, the reference (Qwen4-35B-A3B, Flash-Next; far slower). |
| `--card-drafter DFLASH2_DIR` | none | `arch = qwen35` (Qwen3.8-27B) and `muse` (Muse-Glimmer-1.5-30B): convert the DFlash2 drafter in that directory too. Refused for a model without one. |

---

## Environment variables

All `QWEN_*`. Set them in the
shell that starts `qcli.exe`. Defaults are the shipped ones, and `0` / `off` /
`no` / `false` mean "off" wherever a value is read. Most are performance
tuning and switches that turn one optimization off, so it can be compared
with the default. For those the table says what the other value runs.

### Host

| Variable | Default | Effect |
|---|---|---|
| `QWEN_THREADS` | cores (24) | Worker-pool size of the host-side helpers. Diagnostic only. |
| `QWEN_ALLOC_CACHE_MB` | 4096 | Bound on the binary's recycling allocator (frees ≥1 MiB blocks for reuse). 0 disables it. |
| `QWEN_KEEP_AWAKE` | on | `0` is the same as `--no-keep-awake` (allow display / system sleep). |
| `QWEN_ENERGY` | on | The `[eff]` line's energy part, with joules and tok/J per phase, package watts (cores, iGPU, rest incl. NPU) from the RAPL `Energy Meter` counters, the discrete GPU's joules from NVML's energy counter (a card without one has its power integrated every 100 ms). Machine-wide, not per process, and meaningless for phases under ~100 ms. `0` turns it off. |
| `QWEN_POOL_STATS` | unset | With `=1`, `--generate` prints `[pool]` lines (shard / spin / join time, per call site) after `[eff]`. |
| `QWEN_VRAM_RESERVE_MB` | 512 | VRAM left free besides what the process plans for. Too small and WDDM silently demotes VRAM to system RAM, and the engines slow down rather than fail. |

### Speculative decoding

| Variable | Default | Effect |
|---|---|---|
| `QWEN_SUFFIX` | on | Context drafts copy up to 7 tokens (Qwen3.8-27B, Loyal-6GB and Muse-Glimmer: 15) from an earlier occurrence of the last 3+ tokens and verify them like the engine's own drafts. |
| `QWEN_SUFFIX_GLOBAL_TOKENS` | 1048576 | Server only. Tokens of earlier responses kept for context drafts across requests. 0 disables it. |
| `QWEN_SUFFIX_ENGINE_MIN` | 6 | Match length a context draft needs to replace the engine's drafts, where no step costs choose. |
| `QWEN_SUFFIX_EV` | on | On engines that report step costs, a context draft is verified only when its expected tokens per step cost, learned per match-length bucket and draft position, beat the MTP steps' recent rate, and cut to the best length. `0` = the fixed `QWEN_SUFFIX_ENGINE_MIN` rule. |
| `QWEN_FLASH_COUPLED` | off | Coupled sampling on a drafting engine at temperature > 0. Tokens are drawn by Gumbel-max with noise fixed by the request's seed and position (the same distribution), and the drafter picks with the same noise, so a draft matches the sample more often. Changes the sampled text, not its distribution. |
| `QWEN_DRAFT_LOG` | unset | `1` makes a `model.card` server print one log line per drafted decode step (sources, drafts, accepted). |

### Models on the discrete GPU (`model.card` runs)

| Variable | Default | Effect |
|---|---|---|
| `QWEN_VRAM_CAP_MB` | 15872 | VRAM the process uses at most (less than Windows grants, less `QWEN_VRAM_RESERVE_MB`); a lower cap leaves more routed experts in RAM, same output. |
| `QWEN_KV_VRAM` | 32768 | Qwen4-35B-A3B, Flash-Next: contexts of up to N positions keep all keys and values in VRAM, longer ones in RAM with a ring and a cache in VRAM. Same output. |
| `QWEN_KV_VRAM_MAX` | the whole context | Qwen3.8-27B, Muse-Glimmer: the keys and values of at most N positions in VRAM (as far as they fit), the others in RAM. Same output. |
| `QWEN_DRAFTER` | DFlash2 | Qwen3.8-27B, at load: `mtp` loads the MTP layer in place of the DFlash2 drafter, which leaves more VRAM for keys and values, `none` neither. Without a DFlash2 drafter in the build, the MTP layer. Muse-Glimmer, Loyal-6GB: `none` leaves the DFlash2 drafter out. |
| `QWEN_GPU_RECOVER_SECS` | 15 | Seconds one operation keeps trying to load the model again after the device was lost. |
| `QWEN_PREFILL_EARLY` | by the length | Prompts of 64 to 1023 tokens upload this many of a layer's missing experts ahead, those that the text used most, by default 35 at 64 tokens, 42 at 128 and 67 at 512; the card reads the rest from RAM. With most experts in RAM only, the default is half a layer's experts, from 128 tokens on. `0`: the card reads all. Same output. |
| `QWEN_CARD_SHARES` | unset | `1` times every step of the card by kernel (drains after each step, so small steps look longer). |
| `QWEN_NPU_TIMING` | unset | With `--serve`, prints per request the prefill steps (reset, restore, each feed, snapshot) and a `request timeline` line (body read, parse + render + tokenize, lock wait, prefill, first token, decode split into host / context drafts / accept / verify, time after decode, idle since the previous request), an `[eff]` line (CPU-s, cores busy, CPU-ms per token for prefill and decode) and a `drafts:` line (drafts verified / accepted per source). |
| `QWEN_ENGINE_LIVE` | on | With `--serve`, a request whose prompt extends the previous request's prompt and reply continues the engine's state (no restore, the reply not prefilled again). `0` restores a prefix-cache checkpoint every time. |
| `QWEN_NPU_SPEC_DEBUG` | unset | Speculative-decoding step log of `--generate` / `--interactive`. |
| `QWEN_LOAD_TIMING` | unset | `[load] START -> END (DUR s) WHAT` per piece of a load, on one clock from process start, showing what overlaps and what the critical path is. |

### Prefix cache, profiles, server

| Variable | Default | Effect |
|---|---|---|
| `QWEN_PROFILE` | unset | The profile file when `--profile` is not given. |
| `QWEN_MTP_N` / `QWEN_DFLASH_N` | the build's | Drafts per step for a request (profile knobs): of the MTP layer / the DFlash2 drafter at most, `0` = none (the drafter stays loaded: `QWEN_DRAFTER`). Of a tree of DFlash2's drafts its tokens count, up to 15. |
| `QWEN_MTP_PMIN` / `QWEN_DFLASH_PMIN` | 0 | Profile knobs: a chain of drafts ends where the drafter's probability of all its drafts falls below this (a path of a tree likewise); by default only their expected tokens per ms end it. |
| `QWEN_CACHE_INTERVAL` | 2.5 s of prefill, a power of two | A prefix-cache checkpoint every N prompt tokens. 0 = none. |
| `QWEN_CACHE_BETA` / `QWEN_CACHE_HALF_LIFE` / `QWEN_CACHE_SHARED_WEIGHT` | 0.3 / 64 / 2 | Eviction score, with the weight of a state a kept state extends, cache operations for the recency weight to halve, and the weight of shared prefixes. |
| `QWEN_CACHE_WEAR_S_PER_GB` / `QWEN_CACHE_WRITE_GB_DAY` | 30 / 64 | For the disk tier, the prefill seconds a write must save per GB of new bytes, and the GB written per day at most (counted across restarts). |
| `QWEN_CACHE_WAIT` | 30 | Seconds a request waits for a longer state another request is storing. |
| `QWEN_PROGRESS` | unset | `1` is the same as `--progress`. |

### Text recognition

| Variable | Default | Effect |
|---|---|---|
| `QWEN_PDFIUM` | the library beside `qcli`; on Linux and macOS else the system's | pdfium's library, which draws the pages of PDF files. |

### Image generation

| Variable | Default | Effect |
|---|---|---|
| `QWEN_IMAGE_TIMING` | unset | `1` prints per-stage times of the text encoder, transformer, VAE and the memory at each stage. |
| `QWEN_IMAGE_SIGMAS` | unset | The denoising sigmas as given (an experiment that overrides `steps`). |
| `QWEN_IMAGE_MIN_AREA` | 4 MP | MiniMax-H3-Image: the canvas floor in pixels (smaller sizes are generated at it and scaled down). |

`QWEN_IMAGE_ONE` (second codes left out, to find what needs them) is described
in `docs/image.md`.

### Measurement / debug (any mode)

| Variable | Effect |
|---|---|
| `QWEN_VISION_TIMING=1` | Per-phase split of the f32 reference tower (norm / qkv+rope / attn / proj / mlp + patch count). |
| `QWEN_SERVER_DEBUG=1` | Print the exact prompt and the raw completion for every `/v1/messages` request. Look at it first when a tool call does not come back. |
