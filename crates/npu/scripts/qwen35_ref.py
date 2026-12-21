"""Qwen3.8-27B (qwen3_5) in f32 through transformers' own model code: the
truth `nbcheck 27-ref` compares the builder's float model with.

Each layer's weights are read from the BF16 checkpoint right before it runs
and dropped after it. One sequence from zero state, no cache.

    python qwen35_ref.py BF16_DIR IDS.txt DUMP_DIR [--device cuda]

IDS.txt: token ids. DUMP_DIR gets the hidden states after every layer
(`L{l}.f32`, `[T][w]`), the output head's input (`H.f32`) and, of the MTP
layer, its input and output (`MF.f32`, `ML.f32`, `[T - 1][w]`) and the head's
input (`HM.f32`).

transformers has no MTP layer: its input is `mtp.fc` of the normed embedding
of token t + 1 and the normed output of the main model at token t, as in
SGLang's and vLLM's implementations; the layer is transformers' own class with
the `mtp.*` weights. Row t predicts token t + 2.

Needs transformers 5.26 (`models/qwen3_5`), torch and safetensors.
"""

import argparse
import copy
import os
import time

import torch
from transformers import AutoConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as Q

from qwen4_ref import Ck, load, put

torch.set_grad_enabled(False)

P = "model.language_model."


class Shards(Ck):
    """One shard open at a time: Windows counts an open one's size as committed memory."""

    def file(self, name):
        if self.map[name] not in self.fh:
            self.fh.clear()
        return super().file(name)


def model(cfg, dev):
    with torch.device("meta"):
        m = Q.Qwen3_5TextModel(cfg)
    m.eval()
    # not in the checkpoint: computed by its constructor
    m.rotary_emb = Q.Qwen3_5TextRotaryEmbedding(cfg).to(dev)
    return m


def streamed(m, ck, pre, dev, out):
    """Reads each layer's weights before it runs; `out(l, x)` gets its output."""
    for l, layer in enumerate(m.layers):

        def before(mod, args, kwargs, l=l):
            mod.t0 = time.time()
            load(mod, ck, f"{pre}layers.{l}.")
            mod.to(dev)

        def after(mod, args, kwargs, x, l=l):
            out(l, x[0])
            mod.to("meta")
            print(f"layer {l}: rms {x.pow(2).mean().sqrt():.4f}, {time.time() - mod.t0:.1f} s", flush=True)

        layer.register_forward_pre_hook(before, with_kwargs=True)
        layer.register_forward_hook(after, with_kwargs=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.ids, encoding="utf-8") as f:
        ids = torch.tensor([int(v) for v in f.read().split()])
    dev, ck = a.device, Shards(a.dir)
    cfg = AutoConfig.from_pretrained(a.dir).text_config
    cfg._attn_implementation = "eager"

    def norm(name):
        n = Q.Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        load(n, ck, name + ".")
        return n.to(dev)

    def dump(name, x):
        put(a.out, name, x.float().cpu())

    emb = ck.t(P + "embed_tokens.weight")[ids].to(dev)
    m = model(cfg, dev)
    m.norm = norm(P + "norm")
    streamed(m, ck, P, dev, lambda l, x: dump(f"L{l}.f32", x))
    h = m(inputs_embeds=emb[None], use_cache=False).last_hidden_state[0]
    dump("H.f32", h)
    head = ck.t("lm_head.weight").to(dev)
    top = (h @ head.T).argmax(-1).cpu()
    print(f"main: {(top[:-1] == ids[1:]).sum()} of {len(ids) - 1} next tokens of the text")

    one = copy.deepcopy(cfg)
    one.num_hidden_layers = 1
    one.layer_types = ["full_attention"]
    e, s = norm("mtp.pre_fc_norm_embedding")(emb[1:]), norm("mtp.pre_fc_norm_hidden")(h[:-1])
    x = torch.cat([e, s], -1) @ ck.t("mtp.fc.weight").to(dev).T
    dump("MF.f32", x)
    m = model(one, dev)
    m.norm = norm("mtp.norm")
    streamed(m, ck, "mtp.", dev, lambda l, x: dump("ML.f32", x))
    y = m(inputs_embeds=x[None], use_cache=False).last_hidden_state[0]
    dump("HM.f32", y)
    draft = (y @ head.T).argmax(-1).cpu()
    print(f"mtp: {(draft == top[1:]).sum()} of {len(draft)} equal the main model's choice")


if __name__ == "__main__":
    main()
