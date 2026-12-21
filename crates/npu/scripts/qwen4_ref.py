"""Qwen4-35B-A3B (qwen4_moe) in f32 through transformers' own model code: the
truth `nbcheck flash-ref` compares the builder's float model with.

The text model is built on the meta device; each layer's weights are read from
the BF16 checkpoint right before it runs and dropped after it, so the run
needs the memory of one layer (3.4 GB) and not of the model. The n-gram
table's rows are read one by one. One sequence from zero state, no cache.

    python qwen4_ref.py BF16_DIR IDS.txt OUT.f32 [--layers N] [--dump DIR] [--mtp]
        [--images FILE... [--image-tokens N]]

IDS.txt: token ids. OUT.f32: logits `[T][vocab]` f32. `--dump DIR` writes the
streams after every layer (`L{l}.f32`, `[T][4 w]`), the routed experts
(`R{l}.i64`, `[T][top k]`), the attention layers' selected key positions
(`I{l}.i32`, `[T][2051]`, unordered, -1 = none), the n-gram row ids
(`ngram_ids.i64`, `[T][16]`) and rows (`ngram_emb.f32`, `[T][w]`).

`--mtp` (with `--dump`) then runs the MTP layer over the main model's streams:
row t takes the streams after token t and the embedding of token t + 1 and
predicts token t + 2. transformers has no MTP layer; its input fusion is
SGLang's (`qwen4_exp_mtp.py`, `_fuse_residual_linear_shared`), the layer and
the final mixer are transformers' own classes with the `mtp.*` weights. Files:
the fused input `MF.f32` and the layer's output `ML.f32` (`[T - 1][4 w]`),
`MR.i64`, `MI.i32` and the logits `mtp.f32`.

`--images`: what the runs of `<|image_pad|>` in IDS.txt stand for, scaled to at
most N tokens each (default 1024). The checkpoint's image processor, vision
tower and rotary positions are transformers' own. Files: the tower's embeddings
`image_emb.f32` (`[tokens][w]`), the rotary positions `turns.u32` (`[T][3]`)
and `images.txt` (first position, columns and rows of each image).

Needs transformers 5.26 (`models/qwen4_moe`), torch and safetensors.
"""

import argparse
import copy
import json
import os
import time
import types

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as Q

torch.set_grad_enabled(False)

P = "model.language_model."


class Ck:
    def __init__(self, d):
        self.d = d
        with open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8") as f:
            self.map = json.load(f)["weight_map"]
        self.fh = {}

    def file(self, name):
        fn = self.map[name]
        if fn not in self.fh:
            self.fh[fn] = safe_open(os.path.join(self.d, fn), "pt")
        return self.fh[fn]

    def t(self, name):
        x = self.file(name).get_tensor(name)
        return x.float() if x.is_floating_point() else x

    def rows(self, name):
        return self.file(name).get_slice(name)


class NGramRows(torch.nn.Module):
    """Stands in for the n-gram table's nn.Embedding: rows from the shards."""

    def __init__(self, ck, pre, dump):
        super().__init__()
        self.ck, self.pre, self.dump = ck, pre, dump
        self.per, self.dim = ck.rows(pre + "shard_0.weight").get_shape()
        # the caller only asks for the device
        self.weight = torch.empty(0)

    def forward(self, ids):
        out = torch.empty(ids.numel(), self.dim)
        flat = ids.flatten()
        for i in flat.argsort().tolist():
            r = int(flat[i])
            out[i] = self.ck.rows(f"{self.pre}shard_{r // self.per}.weight")[r % self.per].float()
        if self.dump:
            ids.contiguous().numpy().tofile(os.path.join(self.dump, "ngram_ids.i64"))
            out.numpy().tofile(os.path.join(self.dump, "ngram_emb.f32"))
        return out.reshape(*ids.shape, self.dim)


def load(mod, ck, pre):
    """Every parameter and stored buffer of `mod` from the checkpoint."""
    sd = {}
    for n, own in mod.state_dict().items():
        x = ck.t(pre + n)
        if x.shape != own.shape:
            raise SystemExit(f"{pre}{n}: {tuple(x.shape)}, the model has {tuple(own.shape)}")
        sd[n] = x
    mod.load_state_dict(sd, assign=True)


def put(d, name, x):
    if d:
        x.contiguous().numpy().tofile(os.path.join(d, name))


def taps(layer, dump, routes, index):
    """Dump the routed experts and the selected key positions of `layer`."""
    layer.mlp.gate.register_forward_hook(lambda mod, args, out: put(dump, routes, out[2]))
    if hasattr(layer, "self_attn"):
        layer.self_attn.indexer.register_forward_hook(
            lambda mod, args, out: put(dump, index, out[0].to(torch.int32))
        )


def see(ck, cfg, d, ids, files, most, dump):
    """The images' embeddings `[tokens][w]` and the rotary positions `[3][1][T]`."""
    from PIL import Image
    from transformers import AutoImageProcessor

    size = {"shortest_edge": 65536, "longest_edge": most * 1024}
    proc = AutoImageProcessor.from_pretrained(d, size=size)
    px = proc(images=[Image.open(f).convert("RGB") for f in files], return_tensors="pt")
    grid = px["image_grid_thw"]
    with torch.device("meta"):
        v = Q.Qwen4MoeVisionModel(cfg.vision_config)
    v.eval()
    v.rotary_emb = Q.Qwen4MoeVisionRotaryEmbedding(cfg.vision_config)
    load(v, ck, "model.visual.")
    emb = v(px["pixel_values"].float(), grid_thw=grid).pooler_output
    kinds = (ids == cfg.image_token_id).int()
    me = types.SimpleNamespace(config=cfg, get_vision_position_ids=lambda *a, **k: Q.Qwen4MoeModel.get_vision_position_ids(me, *a, **k))
    turns, _ = Q.Qwen4MoeModel.get_rope_index(me, ids, kinds, image_grid_thw=grid)
    assert kinds.sum() == len(emb), f"{kinds.sum()} placeholders, {len(emb)} embeddings"
    if dump:
        put(dump, "image_emb.f32", emb)
        put(dump, "turns.u32", turns[:, 0].T.to(torch.int32))
        at, lines = 0, []
        for _, h, w in (grid // torch.tensor([1, 2, 2])).tolist():
            at += int(kinds[0, at:].argmax())
            lines.append(f"{at} {w} {h}\n")
            at += h * w
        with open(os.path.join(dump, "images.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines)
    return emb, turns


def mtp(ck, cfg, ids, h, dump, emb, turns):
    """The MTP layer over the streams `h` `[T][4 w]`; its logits' accuracy."""
    t0 = time.time()
    cfg = copy.deepcopy(cfg)
    cfg.num_hidden_layers = 1
    cfg.layer_types = ["full_attention"]
    cfg.ple_layer_ids = []
    with torch.device("meta"):
        m = Q.Qwen4MoeTextModel(cfg)
    m.eval()
    m.rotary_emb = Q.Qwen4MoeTextRotaryEmbedding(cfg)
    load(m.layers[0], ck, "mtp.layers.0.")
    load(m.hyper_connection_mixer, ck, "mtp.hyper_connection_mixer.")
    w, n = cfg.hidden_size, cfg.hc_count
    with torch.device("meta"):
        ne = Q.Qwen4MoeTextRMSNorm(w, eps=cfg.rms_norm_eps)
        # one norm over all streams, not one per stream
        nh = Q.Qwen4MoeTextRMSNorm(n * w, eps=cfg.rms_norm_eps)
    load(ne, ck, "mtp.pre_fc_norm_embedding.")
    load(nh, ck, "mtp.pre_fc_norm_hidden.")
    e = ne(emb[1:]) @ ck.t("mtp.fc_embedding.weight").T
    s = nh(h[:-1]).unflatten(-1, (n, w)) @ ck.t("mtp.fc_hidden.weight").T
    x = (e.unsqueeze(-2) + s).flatten(-2)
    put(dump, "MF.f32", x)
    taps(m.layers[0], dump, "MR.i64", "MI.i32")
    # the model repeats a one-stream embedding; its layer gets the fused streams
    m.layers[0].register_forward_pre_hook(lambda mod, args: (x[None], *args[1:]))
    m.layers[0].register_forward_hook(lambda mod, args, out: put(dump, "ML.f32", out[0]))
    pos = None if turns is None else turns[..., :-1]
    y = m(inputs_embeds=torch.zeros(1, len(x), w), position_ids=pos, use_cache=False).last_hidden_state[0]
    lg = y @ ck.t("lm_head.weight").T
    put(dump, "mtp.f32", lg)
    top = lg.argmax(-1)
    hit = (top[:-1] == ids[2:]).sum()
    print(f"mtp: {hit} of {len(ids) - 2} next-but-one tokens of the text, {time.time() - t0:.1f} s")
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--dump")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--image-tokens", type=int, default=1024)
    a = ap.parse_args()
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    with open(a.ids, encoding="utf-8") as f:
        ids = torch.tensor([[int(v) for v in f.read().split()]])
    ck = Ck(a.dir)
    full = AutoConfig.from_pretrained(a.dir)
    cfg = full.text_config
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        m = Q.Qwen4MoeTextModel(cfg)
    m.eval()
    nl = cfg.num_hidden_layers if a.layers is None else a.layers
    m.layers = m.layers[:nl]
    cfg.num_hidden_layers = nl
    # not in the checkpoint: computed by its constructor
    m.rotary_emb = Q.Qwen4MoeTextRotaryEmbedding(cfg)
    load(m.embed_tokens, ck, P + "embed_tokens.")
    load(m.hyper_connection_mixer, ck, P + "hyper_connection_mixer.")
    for l, layer in enumerate(m.layers):
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            pre = f"{P}layers.{l}.ple.ple_embedding."
            emb.ngram_embedding = NGramRows(ck, pre + "ngram_embedding.", a.dump)
            # the hash transformers derives from the config against the stored one
            mult = Q._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, emb.ple_layer_index, emb.seed)
            assert torch.equal(mult, ck.t(pre + "layer_multipliers"))
            assert emb.head_vocab_sizes == ck.t(pre + "ngram_heads_vocab_sizes").tolist()
            assert emb.head_offsets == ck.t(pre + "ngram_heads_offsets").tolist()

        def before(mod, args, kwargs, l=l):
            mod.t0 = time.time()
            load(mod, ck, f"{P}layers.{l}.")

        def after(mod, args, kwargs, out, l=l):
            put(a.dump, f"L{l}.f32", out[0])
            mod.to("meta")
            print(f"layer {l}: rms {out.pow(2).mean().sqrt():.4f}, {time.time() - mod.t0:.1f} s", flush=True)

        layer.register_forward_pre_hook(before, with_kwargs=True)
        layer.register_forward_hook(after, with_kwargs=True)
        taps(layer, a.dump, f"R{l}.i64", f"I{l}.i32")
    streams = []
    m.hyper_connection_mixer.register_forward_pre_hook(lambda mod, args: streams.append(args[0][0]))
    emb, turns = m.embed_tokens(ids), None
    if a.images:
        seen, turns = see(ck, full, a.dir, ids, a.images, a.image_tokens, a.dump)
        emb[ids == full.image_token_id] = seen
    h = m(inputs_embeds=emb, ple_input_ids=ids, position_ids=turns, use_cache=False).last_hidden_state[0]
    logits = h @ ck.t("lm_head.weight").T
    logits.numpy().tofile(a.out)
    top = logits.argmax(-1)
    print("argmax of the last 8 positions:", top[-8:].tolist())
    print(f"main: {(top[:-1] == ids[0, 1:]).sum()} of {len(top) - 1} next tokens of the text")
    del logits
    if a.mtp:
        draft = mtp(ck, cfg, ids[0], streams[0], a.dump, emb[0], turns)
        print(f"mtp: {(draft == top[1:]).sum()} of {len(draft)} equal the main model's choice")


if __name__ == "__main__":
    main()
