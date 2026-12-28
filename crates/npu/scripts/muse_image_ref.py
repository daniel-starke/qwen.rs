"""Muse-Glimmer-1.5-30B's images in f32 through transformers' own code: the
truth `q35check ... tower` compares preprocessing and vision tower with.

    python muse_image_ref.py BF16_DIR DUMP_DIR IMAGE[@TOKENS]... [--device cuda]

TOKENS: the cap of an image's tokens (default 4096, the checkpoint's). Of
`NAME.png@N` DUMP_DIR gets `NAME-N.txt` (the image's file, the cap, rows and columns
of patches), `NAME-N.px.f32` (the patches `[rows * columns][2 * 3 * 14 * 14]`, row by
row) and `NAME-N.emb.f32` (what the projection gives, `[tokens][w]`, without the
norm of the embeddings).

transformers 5.26 reads the position table with rows and columns exchanged, as
Muse-Glimmer 1.0 wants it; with the checkpoint's `use_ij_pos_encoding` they stand as
they are (its pull request 52262, SGLang, vLLM). It resizes with Lanczos on the host
from torchvision 0.27 on, and with a bicubic filter otherwise, which this refuses.

Needs transformers 5.26 (`models/muse_glimmer`), torchvision, torch and safetensors.
"""

import argparse
import os
import time

import torch
import torchvision
from transformers import AutoConfig, AutoImageProcessor
from transformers.image_utils import load_image
from transformers.models.muse_glimmer import modeling_muse_glimmer as M

from qwen35_ref import Shards
from qwen4_ref import load, put

torch.set_grad_enabled(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("out")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if tuple(map(int, torchvision.__version__.split(".")[:2])) < (0, 27):
        raise SystemExit("torchvision before 0.27 has no Lanczos filter")
    os.makedirs(a.out, exist_ok=True)
    dev, ck = a.device, Shards(a.dir)
    cfg = AutoConfig.from_pretrained(a.dir)
    cfg.vision_config._attn_implementation = "sdpa"
    if not getattr(cfg.vision_config, "use_ij_pos_encoding", False):
        raise SystemExit("not a checkpoint of 1.5")
    taps = M.get_vision_interpolation_indices_and_weights
    # (the caller exchanged rows and columns)
    M.get_vision_interpolation_indices_and_weights = lambda grid, **k: taps(grid[:, [0, 2, 1]], **k)

    def part(make, name):
        with torch.device("meta"):
            m = make()
        load(m, ck, name)
        return m.eval()

    tower = part(lambda: M.MuseGlimmerVisionModel(cfg.vision_config), "model.vision_tower.")
    # not in the checkpoint: computed by its constructor
    tower.rotary_emb = M.MuseGlimmerVisionRotaryEmbedding(cfg.vision_config)
    adapter = part(lambda: M.MuseGlimmerVisionAdapter(cfg), "model.vision_adapter.")
    wide = cfg.projector_hidden_size, cfg.text_config.hidden_size
    projection = part(lambda: torch.nn.Linear(*wide, bias=False), "model.vision_projection.")
    for m in (tower, adapter, projection):
        m.to(dev)
    proc = AutoImageProcessor.from_pretrained(a.dir)
    for f in a.images:
        f, _, most = f.partition("@")
        most = int(most or 4096)
        px = proc(images=[load_image(f)], max_image_tokens=most, return_tensors="pt")
        grid = px["image_grid_thw"]
        t = time.time()
        x = tower(px["pixel_values"].to(dev), grid.to(dev)).last_hidden_state
        x = projection(adapter(x)).cpu()
        name = f"{os.path.splitext(os.path.basename(f))[0]}-{most}"
        _, h, w = grid[0].tolist()
        with open(os.path.join(a.out, name + ".txt"), "w", encoding="utf-8", newline="\n") as o:
            o.write(f"{os.path.abspath(f)}\n{most} {h} {w}\n")
        put(a.out, name + ".px.f32", px["pixel_values"].float())
        put(a.out, name + ".emb.f32", x)
        rms = x.pow(2).mean(-1).sqrt()
        print(f"{name}: {h} x {w} patches, {len(x)} tokens, rms {rms.min():.3f} to {rms.max():.3f}, most {x.abs().max():.1f}, {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
