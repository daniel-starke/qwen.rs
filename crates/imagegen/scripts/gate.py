"""The image gate: compares the images of two `qimage_gate` runs.

    python gate.py REF GOT [GOT ...] --lpips DIR [--read URL]

DIR holds `alexnet.pth` (torchvision's alexnet-owt-7be5be79) and `alex_lin.pth`
(LPIPS v0.1's alex.pth). Prints each job's LPIPS and PSNR against REF, their mean and
the worst. With --read the jobs that show text are read back by a vision model behind
an Anthropic Messages endpoint (URL like http://127.0.0.1:8080), REF's images too: the
share of the wanted text found, 1 = all.
"""
import argparse, base64, json, os, re, unicodedata, urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

JOBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gate", "jobs.txt")


class Lpips:
    CONV = [(0, 4, 2), (3, 1, 2), (6, 1, 1), (8, 1, 1), (10, 1, 1)]  # layer, stride, padding

    def __init__(self, d):
        load = lambda n: torch.load(os.path.join(d, n), weights_only=True, map_location="cpu")
        self.net, self.lin = load("alexnet.pth"), load("alex_lin.pth")

    def features(self, x):
        x = (x - torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1)) / torch.tensor(
            [0.458, 0.448, 0.450]).view(1, 3, 1, 1)
        out = []
        for i, (n, stride, pad) in enumerate(self.CONV):
            if i in (1, 2):
                x = F.max_pool2d(x, 3, 2)
            x = F.relu(F.conv2d(x, self.net[f"features.{n}.weight"], self.net[f"features.{n}.bias"],
                                stride=stride, padding=pad))
            out.append(x / (x.pow(2).sum(1, keepdim=True).sqrt() + 1e-10))
        return out

    @torch.no_grad()
    def __call__(self, a, b):
        t = lambda v: torch.from_numpy(v).permute(2, 0, 1)[None].float() / 127.5 - 1
        d = 0.0
        for i, (x, y) in enumerate(zip(self.features(t(a)), self.features(t(b)))):
            d += F.conv2d((x - y).pow(2), self.lin[f"lin{i}.model.1.weight"]).mean().item()
        return d


def rgb(p):
    im = Image.open(p).convert("RGBA")
    white = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(white, im).convert("RGB"))


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def found(want, text):
    """1 - the least edit distance of `want` to any stretch of `text`, over its length."""
    prev = [0] * (len(text) + 1)
    for i, c in enumerate(want, 1):
        cur = [i]
        for j, d in enumerate(text, 1):
            cur.append(min(prev[j - 1] + (c != d), prev[j] + 1, cur[-1] + 1))
        prev = cur
    return max(0.0, 1 - min(prev) / len(want))


def read(url, p):
    with open(p, "rb") as f:
        img = base64.b64encode(f.read()).decode()
    ask = "Transcribe all text that is visible in this image exactly as written, line by line. Output only the text."
    body = {"model": "local", "max_tokens": 400, "seed": 1, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
        {"type": "text", "text": ask}]}]}
    r = urllib.request.Request(url + "/v1/messages", json.dumps(body).encode(),
                               {"content-type": "application/json", "x-api-key": "local"})
    with urllib.request.urlopen(r, timeout=300) as f:
        return "".join(c.get("text", "") for c in json.load(f)["content"])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("ref")
    a.add_argument("got", nargs="+")
    a.add_argument("--lpips", required=True)
    a.add_argument("--read")
    a = a.parse_args()
    with open(JOBS, encoding="utf-8") as f:
        jobs = [[c.strip() for c in l.split("|", 4)] for l in f if l.strip() and l[0] != "#"]
    net = Lpips(a.lpips)
    if a.read:
        for d in [a.ref] + a.got:
            s = {}
            for name, _, _, text, _ in jobs:
                p = os.path.join(d, name + ".png")
                if text and os.path.exists(p):
                    t = norm(read(a.read, p))
                    s[name] = np.mean([found(norm(w), t) for w in text.split(" / ")])
            print(f"text {d}: mean {np.mean(list(s.values())):.3f}", *(f"{k} {v:.2f}" for k, v in s.items()))
    for d in a.got:
        rows = []
        for name, *_ in jobs:
            p, q = (os.path.join(x, name + ".png") for x in (a.ref, d))
            if not (os.path.exists(p) and os.path.exists(q)):
                continue
            x, y = rgb(p), rgb(q)
            mse = np.mean((x.astype(np.float64) - y) ** 2)
            rows.append((name, net(x, y), 10 * np.log10(255 ** 2 / max(mse, 1e-9))))
        for r in rows:
            print("%-16s LPIPS %.4f PSNR %5.1f" % r)
        w = max(rows, key=lambda r: r[1])
        print(f"{d}: {len(rows)} jobs, LPIPS mean {np.mean([r[1] for r in rows]):.4f} worst {w[1]:.4f} "
              f"({w[0]}), PSNR mean {np.mean([r[2] for r in rows]):.1f}")


main()
