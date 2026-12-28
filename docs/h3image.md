# Image generation (MiniMax-H3-Image)

Text to image and edits with up to 16 reference images, on the interfaces of
Qwen-Image-2.1 (`docs/image.md`): `--txt2img`, MCP and the OpenAI Images
API. The `image.card` path picks the model (its checkpoint's
`model_index.json` class); one image model per server. Everything runs on the
discrete GPU ("Card backend"); the f32 reference of every stage runs on the
cores, for the per-layer gates ("Checks").

## Model and files

- **Checkpoint.** `MiniMaxAI/MiniMax-H3-Image`, commit `8ced60068623`, the
  diffusers layout: `transformer_diffusers/` (12 shards, BF16 with the
  patch projection, timestep MLP and output heads in F32),
  `vae_diffusers/` (F32), `text_encoder/` (14 shards, BF16; the repository
  keeps its own copy of MiniMax-H3's), `tokenizer/`, `processor/`,
  `modular_model_index.json` (the sampling grid). The native layout
  (`transformer/`, `vae/`, `pdd_fused_heads.safetensors`) is the same
  weights for other frameworks and is not read.
- **Reference code.** diffusers main (`MiniMaxH3ImageTransformer2DModel`,
  `AutoencoderKLMiniMaxH3Image`, `MiniMaxH3Scheduler`,
  `modular_pipelines/minimax_h3_image`), commit `750b3be2c019`; diffusers
  0.42.1 has only the H3 video model. transformers 5 for the Qwen3-VL
  text encoder.
- **Not used.** MiniMax-H3-Image-PE (prompt expander): the calling agent is
  an LLM and writes the detailed English description the model expects.

## The model

**Text encoder.** Qwen3-VL with the 32B shape (64 layers, 5120 wide, GQA
64/8, head 128, FFN 25600, MRoPE 24/20/20 interleaved, theta 5e6; vision
tower 27 blocks, 1152 wide, patch 16, merge 2, deepstack after blocks
8/16/24, out 5120). The conditioning is `hidden_states[50]`: decoder layer
49's output, **not normalized**; layers 50-63, the final norm and the
lm_head never run. The prompt goes in verbatim: no chat template, no
special tokens, at most 4096 tokens. An edit prepends `Picture i: ` and a
vision block (`<|vision_start|>`, one `<|image_pad|>` per merged token,
`<|vision_end|>`) per reference. Every row is kept, the vision blocks too
(tagged as image rows).

**Transformer** (33.1B; 19.3B of it in the block matmuls, 13B in the
per-block AdaLN projections): one packed sequence `[text | references |
target]` with **full bidirectional attention**, no cross-attention.
- Text rows: `context_embedder` (5120 -> 5376, bias), a 2-block token
  refiner (pre-norm RMSNorm, full attention over the text, no RoPE, no
  modulation), RMSNorm. Independent of the step.
- Image rows: latents patchified 2x2 (24 x 4 = 96 values per row, a row
  covers 32x32 pixels), `proj_in` (96 -> 5376, bias).
- 50 blocks, 5376 wide, 56 heads x 128 (attention width 7168), SwiGLU
  14336 (`net.0.proj`: value half, then gate half), no biases. `x +=
  gate * f(RMSNorm(x) * (1 + scale) + shift)` for attention and MLP; the
  gates are not squashed. The six modulation rows come per row from a
  `(timestep, modality)` table, each block's own `adaln_proj` (Linear 2688
  -> 3 modalities x 6 x 5376, bias) of `SiLU(temb)`; modality 0 image, 1
  text, 2 audio (unused).
- q / k: per-head RMSNorm, then rotate-half RoPE over the first 96 of 128
  channels (axes t, h, w with one shared list of 16 frequencies, theta
  1e4), the other 32 pass through. Rotary positions: text `(p, 0, 0)`;
  each image is one frame `T + j` (`T` = text rows), its `(h, w)` an
  aspect-normalized grid centered on the unit square scaled by 32 (a square
  spans `[0, 32)`), built in f64 as numpy's `linspace(endpoint=False)`.
- Timestep: `t = 1 - sigma` in [0, 1] (1 = clean), **unscaled**,
  `[cos, sin]` sinusoid (256), `linear_1 -> SiLU -> linear_2` (biases).
- Output: `norm_out` (RMSNorm * (1 + scale) + shift per timestep), then
  the step's own head `pdd_proj_out[i]` (5376 -> 96, bias): one output head
  per sampling step (Parallel Decoding Distillation).

**Sampling.** 6 fixed steps over `sample_sigmas` `1.0 0.9675 0.8875 0.75
0.5328 0.2320 0`, CFG baked in. The velocity is data-ward: `x += (sigma_i -
sigma_{i+1}) v` in f32. Each sigma is rounded through its f32 timestep and
back. Text rows take the step's `t`; references are noised once to `t =
0.999` (`0.999 x + 0.001 noise`) and held there. A step count other than 6
does not exist (one head per step).

**Canvas.** A request below `min_generation_area` (4 MP) is generated on a
canvas of the same aspect at 4 MP and resized back with Lanczos; sides are
multiples of 32. The model is trained for 4-20 MP and looks best at 16 MP.

**VAE.** Encoder: MiniMax-H3's causal video CNN over one frame (only the
last temporal slice of each 3x3x3 kernel acts), reflect padding,
GroupNorm(32), levels 128/256/256/512/512/1024, 16x down, 48 moments; the
latent is a posterior **sample** off the request's generator, rounded to
f16, normalized per channel. Decoder: a 24-layer 2-D ViT (1024 wide, 16
heads x 64, 4 registers + one zero token, 2-axis RoPE over half of each
head, residuals scaled per channel), one token per latent pixel, 16x16x3
pixels out per token, ImageNet-normalized RGB. Both run in **256-pixel
tiles with at least 64 pixels of overlap, blended linearly**; tiling is
part of the released model (it changes the output).

**References** keep their own size: resized only when the short edge is
outside 1024-2048 for the VAE, to exactly 1024 for the vision tower. The
generator draws in the pipeline's order: VAE posterior samples, target
noise, reference noise.

## Cost and placement

At the 4 MP default (2048x2048 = 64x64 = 4096 target rows, ~100 text
rows): block matmuls 2 x 19.3e9 x 4200 = 160 TFLOP per step, attention
~25 TFLOP. 16 MP (16384 rows) is ~1.1 PFLOP per step, attention a third
of it.

- **No prefix caching.** Unlike Qwen-Image the attention is bidirectional
  and the text rows take the step's timestep, so every step runs every
  row: each reference costs its 1024-4096 rows in all 6 steps.
- **AdaLN tables instead of 13B parameters.** The modulation depends only
  on the timestep, and the timesteps are fixed (6 + the reference level):
  a table of 7 x 50 x 3 x 6 x 5376 f32 (~135 MB) replaces the projections
  at run time.

## Card backend

`image.card`, which `qcli H3_DIR --card-build OUT` writes, runs everything on the
discrete GPU, as Qwen-Image's card backend (`docs/image.md` "Card backend") and on
its parts: the vision tower (`chat::vision`), the text encoder
(`imagegen::cardte`), the transformer with its refiner and small parts
(`imagegen::h3::carddit`) and the VAE (`imagegen::h3::cardvae`). The cores tokenize,
look up embeddings, cut and blend the VAE's tiles, resize images, draw the noise and
submit.

- **Layers of any width.** `card::Layers` takes the widths from the model (5120 and
  5376 here, 4096 for Qwen-Image); a matrix' inputs are transformed by Hadamard
  matrices of the largest power of 4 up to 4096 that divides their width (256 for
  5376, 1024 for 5120, 7168, 14336 and 25600).
- **Products and attention of the transformer are int8**, as Qwen-Image's: weights decoded to
  int8 with a scale a row, activations (`pre.glsl`, the modulated RMSNorm with the gated residual
  before it) with a scale a row, queries and keys after a Hadamard transform. As many decoded
  layers as fit into free VRAM stay there for a job, once the refiner has run. The refiner and the
  text encoder, whose outliers int8 does not allow, take f16.
- **The scales of the attention's result and of the SwiGLU's hidden state carry a factor of
  1/256**, which the residual's addition undoes: the hidden state reaches 3e5, and the
  products' f16 results would overflow in some steps.
- **AdaLN tables.** Made on the card from the checkpoint's projections at load, or
  read from the build's `dit/tables.safetensors` (136 MB); a row takes its timestep's
  and modality's entry, and every modulated step runs once per run of rows of one
  entry.
- **Weights stay in RAM and stream** through two slots per layer, as Qwen-Image's.
- **VAE decoder:** up to 240 tiles at once (all of a 4 MP image, two batches at 9 and 16 MP: a
  dispatch has at most 65535 workgroups, a row each), each tile's attention over its own rows; a head of 64 sits in rows of 128 with the rest 0. **Encoder:** 16 tiles at once, all
  layers in one submission. `gn.glsl` gives the group norms per tile, `vae_act.glsl` a
  convolution's f16 input with norm, SiLU and mirrored border, `vae_mm.glsl` the product;
  `quant_conv` is folded into `conv_out`. The weights of both halves are read from the checkpoint
  while the stages before them compute.
- **Build:** the checkpoint's weights as f16 draw 14 calibration jobs at 1 MP (ten
  prompts, four edits of their images), then each layer of the text encoder and the
  transformer is encoded in the trellis code with two codes (8 bits) from the second
  moments of its inputs, as Qwen-Image's build; only one of the two models' f16
  weights is in RAM while its layers are encoded. The refiner, the small parts and
  the VAE stay f16. 2 h 9 min (a text encoder layer 95 s, a block 54 s); 24 GB of
  text encoder and 20 GB of transformer in RAM, 1.2 GB tower.
- **VRAM** is held during a job only, as Qwen-Image's: next to a chat model the
  chat engine lends it and takes it back, and the image's speed is the same as alone.

| | card (8 bits) |
|---|---|
| 4 MP text to image, after the load | **8.3 s, 2.33 kJ** |
| of it: text encoder / transformer, 6 steps / VAE decoder | 1.1 / 6.6 / 0.7 s |
| next to Qwen4-35B-A3B, once loaded | 7.9 s |
| 4 MP edit with one 2048x2048 reference | 19.3 s, 5.7 kJ (VAE encoder 0.6 s, transformer 16.0 s) |
| 1 MP edit with one / two references of 1 MP | 6.7 / 12.7 s |
| 9 / 16 MP text to image: transformer / VAE decoder | 16 / 1.4 s, 35 / 2.4 s |
| 1 MP text to image (`QWEN_IMAGE_MIN_AREA`) | 3.4 s, 0.76 kJ (transformer 2.2 s) |
| load | 10.7 s (34 s cold) |

A step at 4 MP takes 1.05 s: products 72 %, attention 16 %, decoding 2 %.

**Image gate** (`docs/image.md` "Checks"; the 24 frozen jobs at 1 MP against the f16
weights on the card, edits at their last image's size):

| | LPIPS mean | worst | text read back |
|---|---|---|---|
| bf16 arithmetic, the float noise | 0.064 | 0.271 | 0.988 |
| **trellis code, 8 bits, int8 products (the default)** | **0.090** | 0.367 | 0.992 (f16: 0.992) |
| trellis code, 8 bits, f16 products | 0.073 | 0.315 | 0.992 |

The limit is the larger of 0.10 and twice the noise, 0.128: passed. Velocity of the set against
the f16 weights', every step fed the same latents (`h3bench check`):

| | int8 products | f16 products |
|---|---|---|
| 1 MP | 1.4-8.3e-2 | 0.6-2.7e-2 |
| 1 MP, one reference | 1.2-1.9e-2 | 0.5-0.8e-2 |
| 4 MP | 0.9-4.2e-2 | |

**Dotted weave on fabric.** Woven fabric (linen, upholstery) can show a small "C" repeated on the
16-pixel grid of the VAE decoder's tokens. It is the model's, not the quantization's or the
kernels': the f16 weights draw it as often and as strongly, the f32 reference decoder draws the
same one from the same latents. Which images show it, and where, depends on the seed, and any
rounding moves it as it moves the rest of the image. Tokens with the glyph, f16 / 8 bits: 1398 /
1478 over 18 images of fabrics at 1 MP, more of them with f16 in nine and with 8 bits in eight;
at 4 MP the same two of four seeds. It fades with the canvas (a woven sofa, four seeds a size,
8 bits, images with glyphs of more than 16 grey levels):

| 1 MP | 1.6 | 2.4 | 3.2 | 4 (default) | 9 | 16 |
|---|---|---|---|---|---|---|
| 4 of 4 | 4 | 4 | 4 | 2 | 1, five tokens | 0 |

So `photo-food`, drawn at 1 MP, below the sizes the model is trained for, says nothing about a set by
its napkin. For fabric ask for a larger canvas.

The checkpoint's weights as f16 on the card against the f32 reference (`h3ref`'s
`card`, every step fed the reference's latents):

| Check | s512 | e512 (one reference) |
|---|---|---|
| text encoder output | 1.0e-4 | 1.6e-2 (vision tower 6.4e-3) |
| blocks 0 / 24 / 49 of step 0 | 3.0e-4 / 5.4e-5 / 2.2e-3 | 6.0e-4 / 9.3e-5 / 3.3e-3 |
| velocity, steps 0-5 | 3.1e-3 to 4.3e-3 | 2.1e-3 to 5.7e-3 |
| VAE decoder on the reference's latents | 64.0 dB | 64.7 dB (encoder 7.8e-4) |
| free-running image | 36.6 dB | 49.0 dB |
| a step at 512x512 | 0.84 s | 2.0 s |

## Interfaces

- `qcli OUT/image.card --txt2img PROMPT -o FILE.png [--image REF]... [--size WxH]
  [--seed N]`; `qcli MODEL --serve PORT --image-model OUT/image.card` (or
  `qcli OUT/image.card --serve PORT`, images only): MCP and the OpenAI Images
  API. The path picks the model (`imagegen::Kind::of`); one image model per
  server.
- Default canvas 2048x2048, or the last reference's aspect at 4 MP for an
  edit; explicit sides 256-8192 (multiples of 32), at most 16 MP. MCP's `aspect` takes
  21:9 and 9:21 too. No
  `steps` (fixed 6), no alpha. Up to 16 references, `<Picture N>` in the
  prompt. The MCP tools state the cost of a reference.

## Rejected

- **An NPU backend** (text encoder and transformer blocks W8A8 on the NPU with
  iGPU shares, attention on the cores with a share on the discrete GPU, the VAE
  decoder f16 on the NPU): the card is 7.5x as fast at under a third of the
  energy per image. A Q6_K backend on the cores was 3x slower than that.
- **Int8 attention on the cores** (`quant::K8`) doubled a step's velocity error
  for 5 % of a 4 MP job.
- **A scale per 256 or 1024 activations** instead of one a row: a fifth off the error int8
  adds to a step, but the products take 1.35x as long, since the sums of the blocks before need
  registers. The activations have no outliers left after the transform, so what remains is
  int8's own rounding.

## Checks

`scripts/h3refdump.py` runs the official modules on the CPU in f32, each
decoder layer / block materialized from the shards right before it runs
(RSS: one layer plus activations; the text encoder alone is ~98 GB in f32),
and dumps every layer's output: the text encoder's 50 layers, the refiner,
the timestep embeddings, the AdaLN tables of blocks 0 and 49, the rotary
tables, every block of the first and last step (blocks 0 / 24 / 49 of the
others), velocities and latents of every step, the VAE's stages on the
first tile, the image. `tests/h3ref.rs` feeds each layer the reference's
input and compares its output (gate 1e-3 rel.), so one layer can be checked
in seconds (`QWEN_TEST_H3_BLOCKS=0,24,49`). `h3refdump.py` is in `crates/imagegen/scripts`.

```
python h3refdump.py --model H3_DIR --out REF/s512 --size 512 [--pylib DIFFUSERS_DIR]   # 256 target rows
python h3refdump.py --model H3_DIR --out REF/s1024 --size 1024          # 1024 rows
python h3refdump.py --model H3_DIR --out REF/e512 --size 512 --image A.png --prompt "Turn <Picture 1> into ..."
QWEN_TEST_H3_MODEL=H3_DIR QWEN_TEST_H3_REF=REF/s512 cargo test --release -p imagegen --test h3ref -- --test-threads 1 --nocapture
QWEN_TEST_H3_CARD=OUT/image.card ... --features vulkan                  # the card backend: text encoder, blocks, every step, free-running, VAE
```

Without dumps, the card backend against the checkpoint's f16 weights on the card (89 GB of RAM,
once):

```
h3bench F16/image.card record REF/t1024=1024 REF/e1024=1024,A.png       # F16/image.card: `checkpoint` and `vision` only
h3bench OUT/image.card check REF/t1024 REF/e1024                        # errors and seconds a step; QWEN_CARD_SHARES=1: by kernel
h3bench OUT/image.card vae A.png REF/vae.bin                            # both halves of the VAE against an earlier run
```

(`h3bench` is `cargo run --release -p imagegen --features vulkan --example h3bench --`.)

`--pylib` puts a diffusers checkout first on `sys.path` (an embedded
Python with a `._pth` file ignores `PYTHONPATH`). An edit dump adds the
references' gates (resize, vision tower, VAE encoder, posterior sample,
noise). `QWEN_IMAGE_MIN_AREA=1024` lets `--txt2img` generate a dump's small
canvas as given, for an image comparison.

`--min-area` defaults to 1024 in the dump script, so small canvases are
generated as given (the pipeline's default is 4 MP).
