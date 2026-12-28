# Image generation (Qwen-Image-2.1)

Text to image and edits with up to 10 reference images (`crates/imagegen`),
on the command line (`--txt2img`) or served as MCP and the OpenAI Images API
(`--image-model`, `--mcp-stdio`). Everything runs on the discrete GPU, from the
set that `qcli DIR --card-build OUT` writes (`OUT/image.card`, "Card backend").
The f32 reference of every stage runs on the cores and makes the gates'
reference data ("Reference forward").

## Usage

```
# the card set (~40 min on the discrete GPU, 14 GB, feature vulkan)
qcli QWEN_IMAGE_DIR --card-build OUT

# one image, or an edit with --image (repeatable)
qcli OUT/image.card --txt2img "PROMPT" -o out.png [--size WxH] [--seed N] [--steps N]
qcli OUT/image.card --txt2img "PROMPT" --image A.png [--image B.png]... -o out.png [--resolution 1024]

# served next to a chat model, alone, or over stdio
qcli MODEL --serve 8080 --image-model OUT/image.card [--image-out-dir DIR]... [--image-idle 300]
qcli OUT/image.card --serve 8080
qcli --mcp-stdio http://127.0.0.1:8080
```

## Model and files

The model is **`Qwen/Qwen-Image-2.1-Turbo`**, the newest open release (Qwen's
own 8-step distillation of `Qwen/Qwen-Image-2.1`, BF16, license
`qwen-research`). Qwen-Image-3.0 has **no open weights** and is an API model
only (`qwen-image-3.0` / `-pro` on Alibaba Cloud Model Studio and Qwen
Studio). The code is organized so that a later open release needs new
configs plus the blocks it changes.

- **Checkpoint.** `Qwen/Qwen-Image-2.1-Turbo` in the BF16 diffusers layout
  (`model_index.json`, `processor/`, `scheduler/`, `text_encoder/` in one
  safetensors file, `transformer/` in two shards, `vae/`), commit
  `fc13ba1986fc`, 30.2 GB without `assets/`.
- **Reference code.** The reference is diffusers 0.42.1's `QwenImage21Pipeline` for the
  accuracy gates, and ComfyUI 0.37's port as a second reading
  (`comfy/ldm/qwen_image21/model.py`, `comfy/text_encoders/qwen_image21.py`,
  `comfy/ldm/wan/vae2_2.py`, `QwenImage21` in `comfy/latent_formats.py`).
  ComfyUI's embedded Python ships both.
- **Not used.** The unsloth Q4_K_M GGUF and ComfyUI's
  `qwen3vl_8b_int8_convrot` text encoder (third-party requantizations of the
  same checkpoint, while the BF16 is quantized here), and `Qwen-Image-2.1-PE-T2I` /
  `-PE-I2I` (9B prompt rewriters, because the calling agent is an LLM and writes the
  detailed prompt itself).

## The model

**Text encoder.** Qwen3-VL (`text_encoder/`, 36 layers, 4096 wide, GQA
32/8, head 128, vocab 151936, vision tower 27 blocks, 1152 wide, patch 16,
merge 2, **deepstack** mergers). Prompt:

```
<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n
<|im_start|>user\n{<imageN><|vision_start|><|image_pad|><|vision_end|> ...}{prompt}<|im_end|>\n
<|im_start|>assistant\n
```

The output is the **last layer's hidden states without the final RMSNorm**
(transformers 4.57's `hidden_states[-1]`, which Qwen tuned to), and the system
turn (everything before the second `<|im_start|>`) is dropped. For an edit,
the reference images run through the vision tower so the text tokens see
them, then their vision tokens are **dropped** and each image's position in
the remaining sequence is recorded (`image_slots`). In the DiT the image is
represented by its VAE latents at that slot instead.

**Transformer** (`QwenImage21Transformer2DModel`, 7.1B) has 32
**single-stream** blocks, 4096 wide, 32 heads x 128, SwiGLU MLP 12288
(`gate_up` fused), QK RMSNorm, 3-axis RoPE (16 / 56 / 56, theta 10000).
- `txt_in` is zero-centered RMSNorm (stored weight + 1) -> Linear -> GELU(tanh)
  -> Linear. `img_in` is Linear 64 -> 4096 (patch size 1, so one token per
  latent pixel, i.e. per 16x16 image pixels).
- Sequence = text with each reference image's latent tokens spliced in at
  its slot, then the target image's tokens. The RoPE ids are text `(p, p, p)` and
  an image `(p, h, w)` with h / w centered on 0 on its own grid, after which
  `p += max(h, w)` (details in "Edits").
- **One modulation for all blocks.** `SiLU(temb) -> Linear(4096, 4 x 4096)`
  = scale1, gate1, scale2, gate2 (gates `tanh`), no shift. A block computes
  `x += gate1 * attn(LN(x) * (1 + scale1))`, `x += gate2 * mlp(LN(x) * (1 +
  scale2))`, LayerNorm without affine.
- **Prefix rows (text + references) modulate with t = 0**, the target rows
  with the sampled t. Attention is **block-causal**. Text is causal, and an image
  block sees everything up to its end. So the prefix does not depend on the
  target or the step. Its K / V per layer are computed **once per image**
  and every step runs the target rows only, attending to `[prefix K/V,
  target]` (`causal_condition: true`, "prefix KV caching" on the card).
- The output is LayerNorm * (1 + scale) (scale from `norm_out.linear`), Linear 4096
  -> 64.

**VAE** (`AutoencoderKLQwenImage21`) uses the Wan-2.2 VAE layout with
temporal kernel 1 (all convs effectively 2-D), encoder width 96, decoder
width 144, `dim_mult` 1/2/4/8/8, 2 res blocks, z 64, **4 image channels
(RGBA)**, 16x spatial. Latents are normalized per channel with the
config's `latents_mean` / `latents_std`.

**Sampling** (Turbo) uses flow matching, Euler, CFG 1 (no negative pass) and the
8 sigmas saved in `model_index.json` `sample_sigmas`, `1.0 0.978453 0.95418
0.926626 0.89508 0.845148 0.704534 0.414568` (then 0), by default **with a step at
0.3 in place of the one at 0.895** (8 steps, see "Steps" below). The velocity form is
`x_{i+1} = x_i + (s_{i+1} - s_i) * v(x_i, s_i)`, timestep fed as `s`
(x1000 rounding as ComfyUI). The base model would use 40 steps with the
dynamic exponential shift (`base_shift 0.5 @ 256`, `max_shift 0.9 @ 8192`
tokens, `shift_terminal 0.02`), which is supported by the same scheduler code, not a
default.

### Steps

`steps` (MCP and OpenAI requests, `--txt2img --steps N`,
`imagegen::Options::steps`, `Schedule::for_steps`) works as follows. **0 / absent = the
default**: 8 steps, the saved sigmas with `REFINE_SIGMA` 0.3 inside the last interval in place
of 0.895. 8 = the saved schedule, 9 = the saved sigmas and 0.3, 7 and 6 = schedules for drafts
(below), and any other count (1-50) resamples the saved curve, terminal 0 included, piecewise
linear in the step fraction.
`QWEN_IMAGE_SIGMAS=a,b,...` overrides the schedule (an experiment).

Turbo's last saved sigma is 0.41. The jump from there to 0 leaves a fine regular dot pattern (skin,
fur, plain sky) and smooths texture away. That is the model's, not the quantization's: with float
weights the step at 0.3 changes an image by as much as with the trellis code (detail +3.3 and
+3.2 % on average, up to +13 % on skin), and the distance of the two sets is the same with and
without it (LPIPS 0.029 and 0.028).

The step does not need a ninth one. Between 1.0 and 0.85 the saved sigmas are 0.02 to 0.05
apart, and leaving one of them out changes less than rounding does. Six of the gate's jobs, against
the saved sigmas and 0.3 (LPIPS; the float noise is 0.031), detail = std of the luminance
Laplacian, dots = energy at multiples of 1/16 cycles a pixel over that beside them (log2):

| Schedule | Steps | LPIPS | Detail | Dots |
|---|---|---|---|---|
| saved + 0.3 | 9 | 0 | 0 | 0.36 |
| saved | 8 | 0.063 | -4.2 % | **0.53** |
| **without 0.895, + 0.3 (default)** | 8 | **0.012** | -0.5 % | 0.36 |
| without 0.845 / 0.927 / 0.954 / 0.978, + 0.3 | 8 | 0.013 / 0.022 / 0.054 / 0.169 | -1.2 to +1.5 % | 0.36-0.37 |
| without 0.927 and 0.845, + 0.3 | 7 | 0.029 | -1.4 % | 0.36 |
| other two left out, + 0.3 | 7 | 0.039-0.056 | -0.4 to -2.6 % | 0.34-0.37 |
| without 0.927, 0.895 and 0.705, + 0.3 | 6 | 0.072 | -5.1 % | 0.36 |

**7 and 6 steps, for drafts without small text.** From 0.7 on the velocities follow from each other, so
two steps that look ahead (`Schedule::ahead`: the velocity plus 0.21 to 0.3 times its difference to the last
one) can stand for the default's last three. 7 steps keep the default's first five, 6 move them, since the
velocities there cannot be predicted from those before. Against the default's images (the gate's 24 jobs for 7
steps, its 19 without references for 6; the float noise is 0.031):

| | LPIPS mean | worst | against the f16 reference (default 0.059) | transformer |
|---|---|---|---|---|
| 7 steps | 0.008 | 0.017 | 0.062 | -12 % |
| 6 steps | 0.045 | 0.126 | - | -25 % |

LPIPS does not see what 7 steps cost: **letters of about ten pixels fray, and now and then one becomes another**
(on a label "Kinder" became "Kincher"), while headlines, larger text and photographs stay as they are. That is why
they are not the default. A schedule has to be judged on pages with small print, at full size.

A last step at 0.2 instead of 0.3 makes skin look slightly cracked, one at 0.1 does less. 12, 16 or 25
resampled steps give another image, harsh from ~12 on and over-sharpened at 25. The model card
says other schedules than the saved one are not evaluated.

## Interface

### MCP (Streamable HTTP, `POST /mcp`)

The chat server (`crates/server/src/mcp.rs`) speaks JSON-RPC 2.0, MCP
protocol 2025-06-18 (older versions accepted), with `initialize` (it returns an
`Mcp-Session-Id`), `notifications/initialized`, `tools/list`, `tools/call`,
`ping` and `notifications/cancelled`, and it asks the client `roots/list`.
`qcli --mcp-stdio [URL]` is a stdio-to-HTTP bridge for clients that only
start commands, and that process loads no model.

Tools:

- `generate_image` `{prompt, aspect?: "1:1"|"4:3"|"3:4"|"3:2"|"2:3"|"16:9"|"9:16", width?, height?, seed?, steps?, transparent?, output_path?, return?: "path"|"inline"|"both"}`
- `edit_image` takes the same plus `images: [string]` (1-10 absolute paths or
  `data:` URLs).

**Defaults.** **1 MP** (aspect 1:1 = 1024x1024, other aspects the same area,
with sides that are multiples of 32, and an edit without a size takes its last
image's aspect), a random seed (returned), and `return` = `both` when
`output_path` is given, else `inline`.

**Results.** A text block (path, size, seed, seconds, and the model load
when this call paid for it) and an `image` block. The file is the
full-resolution PNG (RGBA when `transparent`, while `transparent: false`
composites the output over white and writes RGB). The inline image is a
preview scaled to at most 1024 px on its long side (Pillow-exact Lanczos),
so it does not flood the agent's context.

**Progress and cancellation.** `tools/call` answers as an SSE stream when
the client accepts one, else as one JSON body. Progress
(`notifications/progress` with the request's `progressToken`) goes out per
load quarter, stage and denoising step, with `progress` strictly increasing
over a `total` of 11 (load 0-1, text encoder 1, VAE encoder 1.5, step `i` at
`1 + i`, VAE 10). `notifications/cancelled` stops the job at the next stage
or step, and the request gets no response (a stream just ends), and a client
that disconnects mid-stream cancels too.

**Write paths.** `output_path` must lie inside one of the client's MCP roots
or under `--image-out-dir DIR` (repeatable). Anything else is a tool error,
reported before any work. The server asks for the roots with `roots/list`
inside the call's stream when the client declared the capability, and the
answer arrives as its own POST, is cached per session and is dropped on
`notifications/roots/list_changed`. Relative paths resolve against the first
root. Without `output_path` and with `--image-out-dir`, the server names the
file in the first such directory.

Client configuration:

```jsonc
// Zed settings.json
"context_servers": { "qwen-image": { "url": "http://localhost:8080/mcp" } },
"context_server_timeout": 600   // seconds; Zed's default of 60 cancels image jobs, 600 is its maximum
// OpenCode opencode.json
"mcp": { "qwen-image": { "type": "remote", "url": "http://localhost:8080/mcp" } }
// stdio-only clients
"command": "qcli", "args": ["--mcp-stdio", "http://localhost:8080"]
```

A server with `--api-key` needs `"headers": {"Authorization": "Bearer KEY"}`
beside the `url`, or `"--api-key", "KEY"` in the arguments of `--mcp-stdio`.

### OpenAI Images API

`POST /v1/images/generations` `{prompt, n?, size?: "WxH"|"auto", seed?, steps?,
background?: "transparent"|"opaque"|"auto", response_format?: "b64_json"}`
and `POST /v1/images/edits` (multipart `image` / `image[]` plus `prompt`, or
the same JSON with `images` as `data:` URLs) return
`{created, data: [{b64_json, seed}]}` (`crates/server/src/images.rs`).
`n` is 1-4 (seeds `seed`, `seed + 1`, ...), `size` is `WxH` (multiples of 32,
256-2048) or `auto`, and `response_format` is `b64_json` only, so there are no
`url` responses, since the server stores nothing.

## Server behavior

- `--image-model image.card` names the model. It is **loaded on the first image
  request**, not at startup. `qcli image.card --serve` serves the image routes
  alone.
- **Chat waits.** One job at a time runs on the shared devices. An image job
  queues behind running chat requests and vice versa
  (`server::images::DEVICES`, which chat requests share and an image job holds
  alone).
- **VRAM.** The model holds none between jobs. Before a job the chat
  engine frees 6 GiB (`imagegen::VRAM`; Qwen4-35B-A3B gives slots for experts back and
  takes them again over its next calls), so both stay under the process' cap.
  A chat reply is the same before and after.
- **RAM.** The model's weights (14.2 GB) stay **`--image-idle` seconds (default
  300) after the last image job**, then are dropped, and the recycling
  allocator's cached blocks with them (`quant::alloc::trim`, since otherwise up
  to `QWEN_ALLOC_CACHE_MB` of freed weights would stay resident). A job that
  fails with a device error drops the model too; the next job loads it again.

## Cost and device placement

Image generation is compute-bound throughout. At 1 MP (64 x 64 = 4096 target
tokens), each step takes matmuls of 2 x 7.0e9 x 4096 = 57 TFLOP and attention of
~9 TFLOP. The default 8 steps take ~530 TFLOP, plus the prefix (once) and the VAE decode.
The discrete GPU runs all of it ("Card backend"); the cores tokenize, look up
embeddings, resize images and submit.

## Speed and memory

- **Prefix K/V once per image.** Text + reference rows run through the 32
  blocks once, and every step runs only the target rows (8 steps x 4096 rows at
  1 MP instead of 8 x (4096 + prefix)).
- No CFG pass (Turbo, CFG 1), so one transformer pass per step.
- The text encoder needs no decode, no KV beyond the prompt, no lm_head.
- Weights stay in RAM and pass through two slots in VRAM. A job keeps the decoded layers that
  fit there and gives everything back at its end ("Card backend").

## Reference forward (f32)

`crates/imagegen` has `config` (the JSONs), `te`, `dit`, `vae`, `sched`, `rng`,
`refdump` (reads the dumps). f32 on the cores, and every
weight is read from the BF16 checkpoint per layer (per use, as the DiT's 32
blocks are re-read each step), so RSS stays at one layer plus activations.

Facts the port pins (each checked by `crates/imagegen/tests/qimage_reference.rs`):

- **Text encoder output** is the last layer **before** the final RMSNorm
  (transformers 5.x normalizes it, giving wrong conditioning and no error). The system
  turn is dropped up to the second `<|im_start|>` (14 tokens). Text-only
  positions are equal on all MRoPE axes, so this is plain rotate-half RoPE, theta 5e6.
- `txt_in.text_norm` is **zero-centered** (weight + 1), and the DiT's QK norms and
  the TE's norms are plain RMSNorm.
- Prefix rows modulate with **t = 0**, the target with the step's t, and
  modulation rows are `[scale1, gate1, scale2, gate2]`, gates `tanh`. The
  timestep embedding is `[cos, sin]` of `1000 t` (cos first), `linear_1 ->
  SiLU -> linear_2`, with no biases anywhere in the DiT.
- DiT RoPE uses the adjacent-pair (complex) layout, axes 16 / 56 / 56 = 8 / 28 / 28
  pairs (frame, height, width), theta 10000, and target ids `(txt_len, y, x)`
  with `y` in `-(h - h/2) .. h/2`. Text causal, the target block sees
  everything.
- Turbo's sigmas come from `model_index.json` `sample_sigmas` (scheduler
  `use_dynamic_shifting: false`, shift 1), so a step count does not change
  them. The model's timestep is `(sigma * 1000) / 1000` in f32, and Euler is `x +=
  (s[i+1] - s[i]) v`.
- **Initial noise** is torch's CPU `randn((1, 1, 64, h, w), generator=
  manual_seed(seed))` (`imagegen::rng`, mt19937, 24-bit uniforms, Box-Muller
  per 16), so a seed gives the diffusers / ComfyUI image (rel. diff 3e-8 from
  SLEEF vs libm in the last bit).
- **VAE.** Latents are de-normalized per channel (`latents_std`, `latents_mean`),
  `post_quant_conv`, then the decoder. RMS norms are `F.normalize` over
  channels x sqrt(C) x gamma. Up blocks 0-2 are `upsample3d` (they hold a
  `time_conv`, **unused** for one frame), block 3 `upsample2d`, block 4 none, and
  each upsampling block adds `DupUp3D` of its input, with output channel `c` at
  `(2y+a, 2x+b)` = input channel `(c ft 4 + (ft-1) 4 + 2a + b) / repeats`
  (for the first chunk, the second temporal half when `ft` = 2). Output RGBA clamped
  to [-1, 1], bytes `round((v/2 + 0.5) 255)`.

Gate measurements (512x512 = 1024 target tokens, 8 steps, 50
prompt tokens of which 36 kept, CPU f32, 24 threads):

| Check | Result |
|---|---|
| per module vs diffusers (each fed the reference's inputs) | rel. error of TE layers <= 2.2e-6, `txt_in` / temb / modulation <= 2.4e-7, DiT blocks (step 0) <= 1.4e-6, velocity steps 0-7 <= 3.0e-6, VAE stages <= 5.4e-6 (gate 1e-3) |
| image vs diffusers, same seed (own noise) | max abs pixel diff **2 / 255**, mean 0.0023, 0.001 % of values > 1 |
| time | text encoder 6.9 s, transformer 264 s (step 0 with the prefix ~41 s, then ~32 s per step), VAE 5.0 s. diffusers f32 on the same cores takes ~10 s per step, VAE 4.5 s |
| peak working set | **3.67 GB** |

The reference re-reads and widens 7.1B BF16 weights each step and runs f32
GEMMs; `qimage_stageref record` writes its stage data, which the card is
checked against ("Checks").

### Edits

`imagegen::cond` prepares the condition images,
`vision::tower::forward_deep` and `cardbuild::vis::model_deepstack` run the
text encoder's vision tower, `TextEncoder::encode_images` (`imagegen::qimage::te`) the text stack with them,
`qimage::vae::Vae::encode` their latents, `qimage::dit::layout` the joint sequence, and
the card's pipeline (`qimage::pipeline`) builds them the same way. Facts the port
pins (each checked by `crates/imagegen/tests/qimage_edit.rs`):

- **One resize feeds both encoders.** Each image is converted to RGBA and
  resized with Pillow's **Lanczos** to `calculate_dimensions(res^2,
  aspect)` (`res` = the pipeline's `output_resolution`, default 1024, sides
  `round(x / 32) * 32` with Python's half-to-even `round`). Pillow resizes
  RGBA through the **premultiplied** `RGBa` form in **fixed point** (22-bit
  taps, the horizontal pass stored back to 8 bits), and `imgio::pil` does the
  same, byte for byte. The VAE reads all four channels as `2 v / 255 - 1`, and
  the vision tower reads the copy composited **over white** (Pillow's
  `paste` with the alpha as mask, `DIV255` rounding). Qwen3-VL's processor
  resize is the identity at these sizes. The target has the **last**
  image's original aspect at `res^2` pixels unless a size is given.
- **Vision tower.** The 27B's Qwen3-VL tower plus **deepstack**. After
  blocks 8 / 16 / 24 comes a merger each (2x2 merge, LayerNorm over the merged
  4608 width, fc1, GELU, fc2 -> 4096), and every merger's GELU (the final one's
  too) is the **exact erf form** (`nn.GELU()`, not llama.cpp's tanh form,
  `VisionModel::gelu_erf`).
- **Text encoder with images.** The user turn starts with
  `<image1><|vision_start|>` + one `<|image_pad|>` per merged token +
  `<|vision_end|>` (` <image2>...` for more, and `<imageN>` is plain text). The
  pads' embeddings are the tower's rows, and the deepstack rows are **added at
  the pads after text layers 0, 1, 2**. In MRoPE, an image's tokens sit at `(t,
  t + row, t + col)`, raster over the merged grid, then `t += max(rows,
  cols)`; interleaved sections 24 / 20 / 20: rotary pair `i` reads height
  for `i % 3 == 1`, width for `i % 3 == 2` (both below 60), time otherwise.
  The output keeps the pad rows (`image_pad`), because the transformer replaces
  them.
- **VAE encoder** (one frame, 2-D). `conv_in` 4 -> 96, five down blocks of
  2 residual blocks (96, 192, 384, 768, 768). The first four downsample
  (zero pad right / bottom, 3x3 stride 2) and add `AvgDown3D` of their
  input, with channel groups of `ft * 2 * 2` values per input channel, averaged
  `in * ft * 4 / out` at a time, where `ft = 2` (blocks 1-3) puts a **zero
  frame first**, so half of each group is zeros. `downsample3d`'s
  `time_conv` is not used on the first frame. Mid block, RMS norm, SiLU,
  `conv_out` -> 128, `quant_conv`, and the latent is the **mean** (first 64
  channels), normalized `(x - latents_mean) / latents_std`.
- **Transformer sequence.** Each text-encoder pad = a **2x2 group of latent
  tokens**, so an image's `n` pads become its `4 n = h w` latent tokens in
  **raster order** (`img_in` rows), and the text rows stay. The RoPE ids
  (`QwenImage21Rope`) are text `(p, p, p)`, `p` advancing, and an image block
  takes `p` where it starts as its frame and its **own** grid centered on 0
  (`-(h - h / 2) .. h / 2`, integer as in diffusers, while ComfyUI's port shifts by
  half a token where the parity differs from the target's, not followed),
  then `p += max(h, w)`, and the target likewise after the last text.
  Attention in the prefix runs by segments, with text causal and each image block
  sees everything before it and all of itself (two images are separate
  blocks even when adjacent), and the target sees everything. The whole prefix
  (text and condition latents) modulates with `t = 0` and is computed once.

Gate measurements (one 512x384 RGBA condition image with an
alpha gradient, `--resolution 512` = 576x448 condition and target (36x28
= 1008 latent tokens each, 252 vision tokens, 1008 patches), 8 steps, 300
text-encoder tokens of which 286 kept, prefix 1042 rows, CPU f32, 24
threads):

| Check | Result |
|---|---|
| preprocessing vs Pillow | resized RGBA **byte-identical** (1032192 bytes), VAE pixels exact, vision pixels rel. 3e-8 |
| per module vs diffusers / transformers (each fed the reference's inputs) | rel. error of vision embeddings 4.3e-5, deepstack 4.7e-6 to 1.8e-5, TE layers <= 3.1e-6 (out 3.2e-6), VAE encoder stages <= 2.2e-5 (latents 5.3e-6), DiT RoPE <= 1.5e-8, blocks (step 0) <= 1.6e-6, velocity steps 0-7 <= 8.2e-7, VAE decoder 7.5e-7 (gate 1e-3) |
| image vs diffusers, same seed (own noise) | max abs pixel diff **1 / 255**, mean 0.0001 |
| time | text encoder with the vision tower 15.4 s, VAE encoder 1.5 s, transformer 301 s (step 0 with the 1042-row prefix ~70 s, then ~33-38 s per step), VAE 4.9 s, and diffusers f32 takes ~14 s per step |
| peak working set | **3.27 GB** |

Several references were tested with three images (1024x1024, 1024x1024,
1097x617) at `--resolution 384` = 384x384, 384x384, 512x288 (the target
512x288), "Put the fox from image 1 into the room of image 2, in the style
of image 3". Every resized image is byte-identical to Pillow, with text encoder
3.1e-6, vision embeddings 2.5e-5 / deepstack <= 1.8e-5, VAE encoder
stages <= 1.4e-7 rel. at `conv_in`, velocity steps 0-7 <= 3.3e-5, VAE
decoder 7.2e-7 (`tests/qimage_edit.rs` on a `qimage_refdump.py --image A --image B
--image C` dump, 278 s).

## Card backend

`image.card`, which `qcli DIR --card-build OUT` writes, runs everything on the
discrete GPU: the vision tower (`chat::vision`), the text encoder
(`imagegen::cardte`), the transformer (`imagegen::qimage::carddit`) with its
small matrices (`txt_in`, modulation, `img_in`, `proj_out`), and the VAE
(`imagegen::qimage::cardvae`). The cores tokenize, look up embeddings, resize
images and submit.

**Weights stay in RAM and stream.** A load reads four layers at a time, and the small matrices beside them.
The text encoder's and the transformer's
layers (`imagegen::card::Layers`) sit in pages the card has imported and pass
through two slots in VRAM, a layer's uploaded while the layer before computes.
So the model holds no VRAM between jobs and little during one, which is what
lets it run next to a chat model under the process' cap; a chat model in the
same process gives slots for experts back before an image job and takes them
again afterwards (`server::Engine::release_devices`). The transformer goes over its layers once
a step: as many decoded ones as fit into the VRAM left (all 32 when the model runs alone, 7 GB)
stay there for the job, the others come up again every step. The image is the same either way.

**Trellis code.** The layers' matrices are in the trellis code
(`cardbuild::qwen4::trellis`), 4 bits a weight, or 8 where the accuracy needs it:
a second code of what the first one leaves over. Every row is a group of its
own and has a scale per code, chosen by the code's error within its levels and
by what is cut off at their ends; with the root mean square alone, or one ratio
of the two scales for a whole matrix, the few rows with heavy tails dominate the
error. Rows of weights and the activations are transformed by Hadamard matrices
of 4096 (`had.glsl`, `pre.glsl`).

**Build** (`imagegen::qimage::cardbuild`). The checkpoint's own weights, as f16
through the same kernels, draw 14 calibration images (edits of earlier ones
among them). Their inputs, and pieces of the frozen calibration texts as prompts,
then go through one layer after the other; the second moments of every matrix'
inputs steer the encoder. A position counts relative to its residual: a few
tokens have activations thousands of times the others', which otherwise decide
the rounding alone and make the moments' factorization fail. A layer's file
appears once it is whole, and a build goes on after the last one.

**Products.** The card multiplies f16 matrices into f32 sums at half the rate of f16 sums and a
quarter of int8 matrices into int32 ones. What a product takes depends on how many positions
there are:

- **From 512 positions on a layer is decoded as a whole first**, into a buffer. The
  transformer's weights become int8 with a scale a row (`dec_i.glsl`) and so do its activations
  (`pre.glsl`: the modulated norm with the gated residual before it, or the SwiGLU, or the
  attention's result; the Hadamard transform; the rounding, all in one pass over a row). The
  product (`mul_i.glsl`) is exact and gives f16.
- The text encoder's activations have outliers that cost int8 twice the error, so it takes f16
  weights and activations (`mul_f.glsl`): sums over 64 elements in f16, those in f32. The
  checkpoint's own weights (the gate's reference) are not transformed and keep f32 sums.
- Prompts of fewer positions take a kernel that decodes what it multiplies (`mul.glsl`).

A workgroup shares its activations through shared memory, **each tile of a cooperative matrix in one
piece there**: rows 128 bytes apart are all in the same bank, and loading a tile takes eight times as
long. Workgroups that read the same rows of weights follow each other over 2048 positions (4096 for int8
rows of 4096 elements), so the weights come from the L2 cache.

**Attention** (`dit_att.glsl`). One pass over the keys with sums relative to the largest score so far.
Scores, weights and sums stay in registers (the lanes 4j to 4j + 3 hold the same rows of a
matrix, which `tests/card_attention.rs` checks), the keys and values are staged as above.
Queries and keys are int8 with a scale a row, their 128 channels transformed by a Hadamard matrix
(`dit_qkv.glsl`), without which the rounding raises a step's velocity error to 1.7e-2; the values
are f16.

**The prefix' keys and values** stay in VRAM if they fit there, else in RAM,
from where a layer's come up with its weights: an edit with 10 references of
1 MP has 16 GB of them.

**VAE.** Every map in VRAM (f32). A convolution is a pass that writes its input to a padded f16 map with the
RMS norm + SiLU applied (`vae_act.glsl`), and a product over the taps gathered from it with the 2x
upsampling, bias and residual inside (`vae_mm.glsl`, tiles and sums as above); the few with other
channel counts take one kernel that does it all (`vae_conv.glsl`). The mid block's attention
(`vae_att.glsl`) is one head of 1152 channels: eight subgroups have an eighth of them each, for the scores,
which add up through shared memory, and for the values; the latents' normalization is folded into `post_quant_conv` / `quant_conv`. A half's weights go up
at once for its run; the decoder's are read from the checkpoint while the first image denoises.

A map too large for one allocation (from 1.5 MP on) goes through the decoder's last
two blocks in bands of rows with 16 rows more on either side than their
convolutions reach.

| | card |
|---|---|
| 1 MP text to image, after the load | **3.8 s, 1.07 kJ** (package and discrete GPU) |
| of it: text encoder / transformer, 8 steps / VAE | 0.2 / 3.1 / 0.4 s |
| next to Qwen4-35B-A3B, once loaded | 3.9 s |
| 512x512 | 1.4 s, 0.31 kJ |
| 2048x2048 | 18.7 s, 5.8 kJ |
| edit at 1 MP with 1 / 2 / 3 references | 5.5 / 6.9 / 8.4 s, 1.4 / 1.8 / 2.3 kJ |
| edit with 10 references of 1 MP (40.9k rows of prefix) | 23 s, 6.1 kJ |
| a step at 512x512 / 1 MP / 4 MP | 0.08 / 0.35 / 2.07 s |
| VRAM during a job, least / what it takes when it is free | 2 / 9-14 GB |
| weights in RAM; load | 14.2 GB; 2 s (files in the system's cache) |

A step at 1 MP: products 71 %, attention 17 %, everything else 12 %; at 4 MP products 48 %, attention
44 %. Edits with many references are bound by attention. The products and the attention run at the
card's power limit.

**Accuracy** (the gate of "Checks"; 24 jobs at 1 MP, LPIPS against the f16 reference):

| | mean | worst | text read back |
|---|---|---|---|
| bf16 arithmetic, the float noise | 0.031 | 0.175 | 1.00 |
| **trellis code, 8 bits, int8 products (the default)** | **0.059** | 0.194 | 1.00 |
| the same with 9 steps, as the reference | 0.061 | 0.187 | 1.00 |
| trellis code, 8 bits, f16 products with f32 sums, 9 steps | 0.040 | 0.164 | 1.00 |
| text encoder at 4 bits, transformer at 8 (6 jobs) | 0.135 | 0.261 | - |
| transformer at 4 bits, text encoder at 8 (6 jobs) | 0.198 | 0.283 | - |

(The last two with one ratio of scales for a matrix. On their six jobs bf16 is at
0.045 and the set at 0.052.) So every matrix has both codes.
`qimage_stageref check s512 --free`: text encoder output 1.6e-2, velocity 1.1e-2 to
1.4e-2, image 37 dB; with the f16 weights
1.3e-3, 1.9e-4 to 6.4e-4, 55.8 dB, which is why these serve as the gate's
reference.

The gate looks at whole images. Faces of a few dozen pixels (2 x 2 latent pixels) come out malformed at
times, with the float weights as well; draw larger images for them.

## Rejected

**An NPU backend** (the transformer's blocks int8 on the NPU with an iGPU share,
the attention int8 on the cores, the VAE's convolutions and the vision tower on
the NPU): the discrete GPU is 5x as fast at less than half the energy per image.
A quantized CPU backend (Q6_K) was slower still.

**Int4 transformer weights** round to nearest per row: 3-4x int8's velocity
error and no faster on the compute-bound NPU; on the card 4-bit codes fail the
gate (the accuracy table above).

**Block cache across steps** (DBCache): the middle blocks' residual change
moves 17-47 % (rel. L2) between Turbo's steps, so a cached step's velocity
error is 2-3x the int8 backend's own, and a text prompt's image visibly
changes from two cached steps on.

**Block-sparse attention** (SpargeAttn's block-mean Q.K
predictor, top-CDF selection, self-similarity guard). Measured on the
10-reference edit's target attention (41.3k prefix + 4.1k target keys,
64-key blocks). The exact weights need, per query row, 28 % of the key
blocks for 99 % of the weight (heads 3-74 %), but a block of 16 / 64
query rows needs the union, 57 / 70 %, because the rows of a block attend
to different keys, and the target's own keys (9 % of them) take 62 % of the
weight. The predictor at 64 query rows has kept share 0.80 / 0.95 / 0.99 ->
density 0.44 / 0.49 / 0.58, output error 2.3e-1 / 1.4e-1 / 9.3e-2 (int8
attention's own 1e-2), for a masked kernel only 13-29 % faster than dense.

**Int8 queries and keys as they are**, without the transform of their channels: one step's velocity error rises to
1.7e-2, and the free image loses 5 dB. **Int8 activations in the text encoder**
double its error.

**Int8 values in the attention** (weights rounded relative to the largest one of every 32 keys): 12 % slower. The tensor
units take half the time, but turning the integer sums into floats takes more than that.

**The saved schedule** (8 steps ending at 0.41): as fast as the default, with the dot pattern ("Steps").

## Checks

| Part | Gate |
|---|---|
| f32 reference (text to image) | per-module tensors vs diffusers on the same inputs (rel. error < 1e-3 in f32), and a 512x512 image matching diffusers' for the same seed and noise (`tests/qimage_reference.rs`) |
| Edits | the same for preprocessing (Pillow-exact), vision tower with deepstack, text encoder with images, VAE encoder, slots, reference RoPE, with one and several references (`tests/qimage_edit.rs`) |
| Server | MCP (tools, progress, cancel, roots), `/v1/images/*`, `--mcp-stdio` end to end with a client (Zed) |
| A set, quick | `qimage_stageref record REF DIR` writes the f32 reference's stages, `qimage_stageref check REF OUT/image.card --free` compares every stage against them ("Card backend") |
| A quantized set | the image gate, below |

**The image gate** (`examples/qimage_gate.rs`, `scripts/gate.py`) decides whether a set
is accurate enough. 24 frozen jobs (`crates/imagegen/gate/jobs.txt`: photographs,
people, illustrations, rendered text in four languages and code, edits with one to three
references) are drawn at 1 MP with the same noise as a float reference, the checkpoint's
weights as f16 on the card (an `image.card` with `checkpoint` and `vision` only). Two
float runs that differ in rounding alone already drift apart, so the limit is relative
to that: `--bf16` rounds every matrix' input and result and the residual as bf16 arithmetic
does. A set passes when its mean LPIPS (AlexNet, v0.1) is at most the larger of
0.10 and twice that noise, and a vision model reads the rendered text back no
worse than from the reference's images.

```
qimage_gate F16/image.card REF
qimage_gate F16/image.card NOISE --refs REF --bf16
qimage_gate OUT/image.card GOT --refs REF
python crates/imagegen/scripts/gate.py REF NOISE GOT --lpips WEIGHTS --read http://127.0.0.1:8080
```

(`qimage_gate` is `cargo run --release -p imagegen --features vulkan --example qimage_gate --`, `qimage_stageref` the same with its name.)

`examples/cardbench.rs` times a step and the decoder alone, with `QWEN_CARD_SHARES=1` by kernel;
`examples/kernbench.rs` times a kernel's `.spv` files against each other. Check an edit whose reference is not square too: its latents (78 x 52)
are no multiple of the kernels' tiles. `QWEN_IMAGE_ONE=te.gu,dit.down:4-9,..` leaves
second codes out, to find what needs them.

Reference tensors for the gates come from diffusers in ComfyUI's embedded
Python (`python_embeded`, CPU, f32) through
`crates/imagegen/scripts/qimage_refdump.py`, dumped to a scratch directory.

The server is checked by `cargo test -p server` (`images::tests`,
`mcp::tests`, covering sizes, write paths, multipart, base64, the JSON-RPC routes
and argument errors) and end to end against a Flash-Next chat server with
`--image-model`:

- **Zed 1.27** (its agent on the same server's Flash-Next) ran `generate_image`
  (16:9 -> 1376x768, `output_path` `art/cat.png`, a new subdirectory of the
  `--image-out-dir`) and `edit_image` (an absolute path in, 1024x1024 out,
  the inline preview shown in the thread and described correctly by the
  model).
- Zed declares **no roots**, so writes need `--image-out-dir`. The server
  warns at startup without one, and a refused path says so. Zed sends no
  `progressToken` and **cancels a tool call after 60 s** by default (it
  drops the request without `notifications/cancelled`, and the job then
  finishes and writes its file anyway). Set `"context_server_timeout": 600`
  (Zed's maximum) in its settings. It takes effect when the server
  reconnects. A tool call needs the user's approval unless Zed's agent
  profile allows it.
- Zed's transport sends one message at a time and waits for each
  response's head, so a `tools/call` stream opens at once, not at the first
  progress message.
- Every response, streams included, says `Connection: close`, because Zed pools
  connections, and a pooled chat stream whose handler is still storing its
  prefix-cache state would take the next tool call and reset it, which
  ends Zed's MCP session for good ("server shut down" on every later
  call).
- A scripted client over HTTP had `roots/list` asked inside the call's stream
  and answered by a separate POST, the file written inside that root,
  progress per step, `notifications/cancelled` after step 3 (no response,
  job stopped at the next step), a path outside the roots refused.
- `qcli --mcp-stdio` ran initialize, `tools/list` and a refused path.
- OpenAI ran `/v1/images/generations` (JSON) and `/v1/images/edits`
  (multipart `image[]`).
- The idle unload after 300 s releases the model and 1.7 GB of the
  allocator's cached blocks, and the next call loads it again (17.6 s).
- The OpenCode configuration above is not checked end to end.

## Code layout

- `crates/imagegen` has configs (the checkpoint's JSONs), scheduler, RoPE
  ids, sequence building, the f32 reference forward of all three models,
  PNG output, the pipeline on the card.
- `crates/imagegen` (`card`, `cardte`, `qimage::{carddit, cardvae, cardbuild}`,
  `src/shaders`) has the card backend and its build, `crates/chat` (`vision`) the
  vision tower on the card.
- `crates/server` has `mcp.rs` (JSON-RPC, SSE, roots), `images.rs` (OpenAI
  routes), the device queue and the idle unload.
- `crates/qcli` has `--image-model`, `--image-out-dir`, `--mcp-stdio`,
  `--txt2img PROMPT -o FILE` for one image without a server, `--card-build`.

### Shared components

The image path is built on components the chat engines use too:

| Need | Code |
|---|---|
| safetensors / JSON configs | `cardbuild::st` (`Json`, `parse_json`, `Checkpoint`) |
| Tokenizer | `tokenizer::hfjson` (`tokenizer.json` BPE) |
| Image decode, Pillow-exact resize | `imgio` |
| Vision tower (edits) | `vision::tower` (the f32 reference, with deepstack), `chat::vision` (the card) |
| f32 GEMM for the reference | `cardbuild::la::linear` (800+ GFLOP/s) |
| Worker pool, allocator | `quant::parallel`, `quant::alloc` |
| Attention (the f32 reference) | `quant::attn` |
| f16 conversion, SiLU / activations | `quant::fp16`, `quant::act` |
| Trellis code, its encoder on the card | `cardbuild::qwen4::trellis`, `cardbuild::gpu` |
| The discrete GPU | `offload::card` |
| HTTP, hand-written JSON, SSE | `crates/server` (`lib.rs`, `openai.rs`) |
| Progress output, load timing | `quant::progress`, `quant::ltime` |
| Block-causal attention (DiT image blocks, VAE mid attention) | `quant::attn_block` (the tiled `attn_causal` kernel with every key of the query's block visible) |
| diffusers component dirs (`transformer/`, `vae/`, `text_encoder/`) | `cardbuild::st::Checkpoint::open_dir` (any `*.safetensors.index.json`, else one `*.safetensors`), and large BF16 tensors widen on the pool |
| PNG output | `imgio::save_png_rgba` (`image`'s PNG encoder, already in the `png` feature) |
