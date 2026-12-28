# Vision

The Qwen models read images through the Qwen3-VL vision tower, which has 27 transformer
blocks over square patches (16 pixels a side), 2-D
RoPE, an interpolated learned position embedding, and a merger that turns
each 2x2 group of patches into one token of the text model. Muse-Glimmer has a tower of
its own ([below](#muse-glimmers-tower)); Loyal-6GB has none.

The tower is the file the `model.card` names (`vision = FILE`, written by
`--card-build`) and runs on the discrete GPU; without it an image is an
error.
Qwen3.8-Flash-Next has the same tower with a 2560-wide merger output. Its
n-gram embedding hashes the `<|image_pad|>` id at image positions, as the
reference implementation does.

The tower's weights stay in RAM and go to the card for each image. On Qwen3.8-27B and Muse-Glimmer with their
DFlash2 drafter the tower works in the memory of the drafter's weights, which are copied back afterwards.

```bash
# one answer about an image
qcli model.card --generate "Describe this image." --image pic.png \
    --image-max-tokens 256 --max-new 60 --temp 0

# chat, /image FILE attaches one mid-conversation
qcli model.card --interactive
```

Over HTTP, images are content blocks (see [server.md](server.md)).

## Cost

`--image-max-tokens N` (default 1024, for Muse-Glimmer 4096, which is its limit too) caps each image in *merged* tokens and
is the cost knob. An image of N tokens is 4N patches through the tower, whose
attention is O(patches²) and whose matmuls are O(patches), followed by N
tokens of text-model prefill. Which phase dominates depends on image size.

## Preprocessing

The image is resized so both sides are whole merge blocks (patch size x
merge size, which is one merged token) within the token cap, using the same
Pillow-compatible bicubic filter as the Hugging Face processor
(`crates/imgio/src/resize.rs`). Which rules apply is a property of the tower (`vision::Rules`).

The accepted formats are PNG, JPEG (progressive included), BMP and Netpbm. A photo is turned as its EXIF
note says. Transparency is ignored: a transparent pixel has the color that the file stores for it.

## Four invariants with no visible failure mode

These are the Qwen towers'. If one of these is wrong, the model gives confident nonsense instead of an
error. Each is pinned by tests and called out in the source.

1. **Patch order is merge-block major**, not raster. It goes by block row, block
   column, then the 2x2 inside the block. The projector's reshape, the 2-D
   RoPE ids and the position embedding all assume this order
   (`vision::preprocess`).
2. **The patch embedding is a Conv3d with temporal patch size 2.** A still
   image is fed as the same frame twice, so the kernel's two temporal
   slices collapse to one 2-D kernel equal to their **sum**. The build folds
   them.
3. **The learned position embedding is interpolated with
   `linspace(0, 47, n)`**, endpoints included. A center-aligned resample
   would be off by half a cell at the edges.
4. **MRoPE positions are not sequence positions.** An image's tokens share
   one `t`, while `h` and `w` sweep the merged grid. The text after the image
   resumes one past the largest coordinate the image used. A 1024-token
   image therefore advances the sequence position by 1024 but the MRoPE
   position only by `max(grid_h, grid_w)`. The engines carry both
   positions (the rotary coordinates of a call's positions, `rope.glsl`),
   and mixing them up is the trap.

## Muse-Glimmer's tower

A ViT-G/14 with 50 blocks over patches of 14 pixels, a width of 1536 and 16 heads, then a projection that makes one token of 2x2 patches. What
differs from Qwen's, and is as silent when it is wrong:

1. **The filter is Lanczos**, Pillow's to the bit (`imgio::pil`). `transformers` falls back to bicubic with an older `torchvision` or on the GPU, which changes up to
   two thirds of the bytes.
2. **The grid is the one of whole tokens (28 pixels a side) whose proportion is nearest to the image's**, of the four around its size, and at most 4096 tokens. There is no least size. Of
   two that are as good (a square image has them) the larger one is taken.
3. **The learned positions are a 32x32 table read at (row, column)**, sampled at the patches' centers, bilinear, with zeros around it. `transformers` 5.26 exchanges row and column, which is
   wrong for every image that is not square; the checkpoint's `use_ij_pos_encoding` asks for this order.
4. **RoPE turns the first half of a head's channels with the column, the second with the row**, both counted from 1.
5. **Most blocks see windows of 32x32 patches**; every fourth and the last one see the whole image. The patches go window by window, a token's four together.
6. **An image's tokens have positions as text has.** There is no MRoPE.
7. The projection's result passes the norm that the text model gives its own embeddings.

In the prompt an image is `<|image_start|>`, a `<|patch|>` for each token and `<|image_end|>`.

A screen of 1920x1080 has 2691 tokens at its full size, which take 0.64 s in the tower. `--image-max-tokens` makes images smaller; more than 4096 is cut to that.

**Accuracy.** The residual of this tower reaches 200000, more than f16 holds, and a few of its tokens react to any change: moving 0.2 % of the pixels by one step changes the embeddings by 0.06 to
0.25, computing in bf16 by 0.16 to 0.26. The engine's are 0.003 to 0.09 off the float tower's, so the limit here is what such a change of the pixels makes, not the 0.003 of Qwen's towers. Of the whole model on a
conversation with four images 95.5 % of the top choices are those of `transformers`.

## Prompt assembly

On the Qwen models an image becomes `<|vision_start|>`, one `<|image_pad|>` per merged token,
and `<|vision_end|>` in the rendered prompt. The tower's output rows replace
the placeholders' embeddings. A literal `<|image_pad|>` elsewhere in the text,
such as in a quoted file, is encoded as ordinary characters, so it cannot be
mistaken for an image. Each image is encoded once per conversation because the
prefix cache keys it by a hash of its pixels.

## Checks

The tower on the card is checked against the f32 reference tower
(`crates/vision`, weights from the checkpoint) and the reference points of
`transformers` (`q4layers ... image ... tower`, `q35check ... tower`; less
than 0.003 off). Muse-Glimmer's is checked against `crates/npu/scripts/muse_image_ref.py`, which
patches the position table's order into `transformers`: grids, pixels, embeddings, and the drafts after each
image ([muse.md](muse.md) "Checks").
