"""Token ids of Hugging Face `tokenizers`, for the test `ids_match_the_reference`.

    python crates/tokenizer/tests/ids_reference.py TOKENIZER.json OUT.json
        [--text FILE]... [--random N] [--seed S] [--chars]

writes the given files whole, N pieces cut from them and salted with special
tokens, whitespace and non-ASCII text, and with --chars the characters of
Unicode between others. Too large for the repository: `QWEN_TEST_TOKENIZER_IDS=OUT.json`
makes the test read it. A normalizer of the file is left out: the crate has
none."""
import argparse
import json
import random

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("tokenizer")
ap.add_argument("out")
ap.add_argument("--text", action="append", default=[])
ap.add_argument("--random", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--chars", action="store_true")
A = ap.parse_args()

TOK = Tokenizer.from_file(A.tokenizer)
TOK.normalizer = None
special = [t.content for t in TOK.get_added_tokens_decoder().values()]
texts = [open(f, encoding="utf-8", newline="").read() for f in A.text]
cases = list(texts)

rng = random.Random(A.seed)
GLUE = [
    " ", "  ", "\n", "\n\n", " \n", "\r\n", "\t", "\u3000", "\u00a0", "\u0085", "\x1c", "\0",
    "'s", "'S", "'\u017f", "'re", "'LL", "'", "\u2019s", "/", "//\n", "/\n/", "1", "12345", "\u0663", "\u00bd",
    "A", "aB", "ABc", "\u00c9", "e\u0301", "\u0301", "\u01c5", "\u02b0", "\u0130", "\u212a", "\u6771\u4eac", "\u0928\u092e\u0938\u094d\u0924\u0947",
    "\u0e2a\u0e27\u0e31\u0e2a", "\ud55c\uad6d", "\U0001f600", "\U0001f468\u200d\U0001f469", "<|", "|>", "<", "_", "==", "\ufeff",
]
for _ in range(A.random):
    out = []
    for _ in range(rng.choice((1, 2, 3, 5, 8, 13))):
        r = rng.random()
        if r < 0.6 or not texts:
            out.append(rng.choice(GLUE))
        elif r < 0.7:
            out.append(rng.choice(special[:40] + rng.sample(special, 1)))
        else:
            t = rng.choice(texts)
            s = rng.randrange(len(t))
            out.append(t[s : s + rng.choice((1, 5, 40, 400))])
    cases.append("".join(out))
if A.chars:
    # (the planes above hold ideographs, private use and nothing: every 64th)
    chars = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000 and (c < 0x20000 or c % 64 == 0)]
    for i in range(0, len(chars), 256):
        cases.append(" ".join(f"a{c}b A{c}B {c}{c} 1{c}2 .{c}. {c}\n" for c in chars[i : i + 256]))

with open(A.out, "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps({"tokenizer": A.tokenizer}, ensure_ascii=False)[:-1] + ', "cases": [\n')
    n = 0
    for i, t in enumerate(cases):
        ids = TOK.encode(t).ids
        n += len(ids)
        f.write((",\n" if i else "") + json.dumps([t, ids], ensure_ascii=False))
    f.write("\n]}\n")
print(len(cases), "texts,", n, "tokens")
