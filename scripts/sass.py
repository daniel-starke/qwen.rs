"""The machine code (SASS) the NVIDIA Vulkan driver makes of a compute shader.

    python scripts/sass.py FILE.spv [--spec A,B,..] [--arch SM120] [-o OUT.sass]
                           [--spvstats EXE]

Builds the pipeline through `spvstats` (the offload example; default
`target/release/examples/spvstats[.exe]` of this checkout) with the driver's
shader disk cache in a fresh temporary directory, unpacks the cache entry and
disassembles its code with `nvdisasm` (CUDA toolkit). Prints the driver's
register and shared-memory counts and an opcode histogram; `-o` keeps the
listing. `--spec` sets specialization constants 0, 1, ... as in spvstats (the
workgroup size first for our kernels); `--arch` is nvdisasm's name of the card
(SM120: RTX 50 series).

The cache entry (`GLCache/<hash>/<hash>/<hash>.bin`) holds zstd frames; one
decompresses to an `NVDA` `NVVM` `NVuc` container: from `NVuc` on, word 2's low
16 bits count the sections, a 32-byte table entry per section follows the
32-byte header (words: type, length, offset from `NVuc`), and section type 1
is the code, a raw instruction stream (`nvdisasm --binary`). Needs `zstd` and
`nvdisasm` on the PATH.
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ZSTD = b"\x28\xb5\x2f\xfd"


def code_sections(path, zstd):
    """The code sections (type 1) of every NVuc container in a cache file."""
    b = open(path, "rb").read()
    starts = []
    i = b.find(ZSTD)
    while i >= 0:
        starts.append(i)
        i = b.find(ZSTD, i + 1)
    starts.append(len(b))
    for a, e in zip(starts, starts[1:]):
        raw = subprocess.run([zstd, "-d", "-q", "-c"], input=b[a:e], capture_output=True).stdout
        o = raw.find(b"NVuc")
        if o < 0:
            continue
        nv = raw[o:]
        for s in range(struct.unpack_from("<I", nv, 8)[0] & 0xFFFF):
            t, length, off = struct.unpack_from("<III", nv, 32 + 32 * s)
            if t == 1 and off + length <= len(nv):
                yield nv[off:off + length]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spv")
    ap.add_argument("--spec", default="")
    ap.add_argument("--arch", default="SM120")
    ap.add_argument("-o", "--out")
    ap.add_argument("--spvstats")
    a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = a.spvstats or os.path.join(root, "target", "release", "examples",
                                     "spvstats.exe" if os.name == "nt" else "spvstats")
    zstd, nvdisasm = shutil.which("zstd"), shutil.which("nvdisasm")
    for name, p in (("spvstats", exe if os.path.exists(exe) else None), ("zstd", zstd), ("nvdisasm", nvdisasm)):
        if not p:
            sys.exit(f"{name} not found (spvstats: cargo build --release -p offload --features vulkan --example spvstats)")
    d = tempfile.mkdtemp(prefix="nvcache")
    try:
        env = dict(os.environ, __GL_SHADER_DISK_CACHE="1", __GL_SHADER_DISK_CACHE_PATH=d,
                   __GL_SHADER_DISK_CACHE_SKIP_CLEANUP="1")
        cmd = [exe] + (["--spec", a.spec] if a.spec else []) + [os.path.abspath(a.spv)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stdout + r.stderr)
        for line in r.stdout.splitlines():
            if any(k in line for k in ("Register", "Shared", "failed")):
                print(line.strip())
        codes = [c for p, _, fs in os.walk(d) for f in fs if f.endswith(".bin")
                 for c in code_sections(os.path.join(p, f), zstd)]
        if not codes:
            sys.exit("no code section in the driver's cache (is the shader disk cache disabled?)")
        # the newest entry is the pipeline just built; a fresh cache has one
        code = codes[-1]
        cp = os.path.join(d, "code.bin")
        open(cp, "wb").write(code)
        r = subprocess.run([nvdisasm, "--binary", a.arch, cp], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if a.out:
        open(a.out, "w").write(r.stdout)
    ops = {}
    for line in r.stdout.splitlines():
        p = line.split("*/", 1)
        if len(p) < 2 or not p[1].strip() or p[1].strip().startswith("."):
            continue
        w = p[1].split(";")[0].split()
        if not w:
            continue
        op = (w[1] if w[0].startswith("@") and len(w) > 1 else w[0]).split(".")[0]
        ops[op] = ops.get(op, 0) + 1
    print(f"{len(code) // 16} instructions:",
          ", ".join(f"{k} {v}" for k, v in sorted(ops.items(), key=lambda x: -x[1])[:16]))


if __name__ == "__main__":
    main()
