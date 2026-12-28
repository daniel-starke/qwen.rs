"""Muse-Glimmer-1.5-30B's language model (muse_glimmer) in f32 through
transformers' own model code: the truth `nbcheck muse-tf` compares the
builder's float model with.

Each layer's weights are read from the BF16 checkpoint right before it runs
and dropped after it. One sequence from its first position, no cache.

    python muse_ref.py BF16_DIR IDS.txt DUMP_DIR [--device cuda] [--angles64] [--images A.emb.f32 ...]

IDS.txt: token ids. DUMP_DIR gets the first layer's input (`X.f32`, the normed
embeddings, `[T][w]`), the hidden states after every layer (`L{l}.f32`), the
output head's input (`H.f32`) and the arg max of the logits (`top.txt`); of a
text of more than 4096 tokens, whose attention weights do not fit the card at
once (PyTorch's own attention computes them), the last two only.

`--angles64` computes the rotary angles in f64. transformers does so in f32,
where they are up to 1e-3 off at position 12000 and 2e-3 at 30000.

`--images`: what `muse_image_ref.py` wrote of the images whose runs of placeholders are in the text.

Needs transformers 5.26 (`models/muse_glimmer`), torch and safetensors.
"""

import argparse
import os

import numpy as np
import torch
from transformers import AutoConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as M

from qwen35_ref import P, Shards, streamed
from qwen4_ref import load, put

torch.set_grad_enabled(False)


def angles64(self, x, position_ids):
    """In place of the rotary embedding's `forward`."""
    c, i = self.config, torch.arange(0, self.config.head_dim, 2, dtype=torch.float64, device=x.device)
    a = position_ids[..., None].double() * c.rope_parameters["rope_theta"] ** (-i / c.head_dim)
    a = torch.cat((a, a), -1)
    return a.cos().to(x.dtype), a.sin().to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--angles64", action="store_true")
    ap.add_argument("--images", nargs="*", default=[])
    a = ap.parse_args()
    if a.angles64:
        M.MuseGlimmerTextRotaryEmbedding.forward = angles64
    os.makedirs(a.out, exist_ok=True)
    with open(a.ids, encoding="utf-8") as f:
        ids = torch.tensor([int(v) for v in f.read().split()])
    dev, ck = a.device, Shards(a.dir)
    cfg = AutoConfig.from_pretrained(a.dir).text_config
    short = len(ids) <= 4096
    cfg._attn_implementation = "eager" if short else "sdpa"

    def dump(name, x):
        put(a.out, name, x.float().cpu())

    with torch.device("meta"):
        m = M.MuseGlimmerTextModel(cfg)
    m.eval()
    # not in the checkpoint: computed by its constructor
    m.rotary_emb = M.MuseGlimmerTextRotaryEmbedding(cfg).to(dev)
    load(m.norm, ck, P + "norm.")
    m.norm.to(dev)
    # (the table stays on the host; its norm has no weights)
    emb = m.embed_tokens.embed_norm(ck.t(P + "embed_tokens.weight")[ids]).to(dev)
    if a.images:
        x = torch.cat([torch.from_numpy(np.fromfile(f, np.float32)).view(-1, cfg.hidden_size) for f in a.images])
        emb[(ids == AutoConfig.from_pretrained(a.dir).image_token_id).to(dev)] = m.embed_tokens.embed_norm(x).to(dev)
    if short:
        dump("X.f32", emb)
    streamed(m, ck, P, dev, lambda l, x: dump(f"L{l}.f32", x) if short else None)
    h = m(inputs_embeds=emb[None], use_cache=False).last_hidden_state[0]
    dump("H.f32", h)
    head = ck.t("lm_head.weight").to(dev)
    # as MuseGlimmerForConditionalGeneration has it
    cap = cfg.final_logit_softcapping
    rows = [cap * torch.tanh(x @ head.T * cfg.output_multiplier / cap) for x in h.split(256)]
    top = torch.cat([r.argmax(-1) for r in rows]).cpu()
    loss = torch.cat([r.logsumexp(-1) for r in rows]).cpu()
    of = torch.cat([r.gather(1, i[:, None].to(dev))[:, 0] for r, i in zip(rows, ids.roll(-1).split(256))]).cpu()
    with open(os.path.join(a.out, "top.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(" ".join(map(str, top.tolist())) + "\n")
    print(f"{(top[:-1] == ids[1:]).sum()} of {len(ids) - 1} next tokens of the text, loss {(loss - of)[:-1].mean():.4f}")


if __name__ == "__main__":
    main()
