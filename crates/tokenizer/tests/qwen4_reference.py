"""Regenerate tests/data/qwen4_chat.json from the Qwen4 checkpoint's own encoder.

Run from the repo root with a Python that has transformers and tiktoken:

    python crates/tokenizer/tests/qwen4_reference.py BF16_DIR \\
        crates/tokenizer/tests/data/qwen4_chat.json

BF16_DIR holds `encoding_qwen4.py`, `tokenization_qwen4.py` and
`tiktoken.model`; they are imported as they are. Each case has the
conversation in the shape `tokenizer::qwen4` takes, the segments the reference
renders and the token ids it makes of them, an image's single pad expanded to
its token count as the checkpoint's processor does.

    ... BF16_DIR OUT.json --random N [--seed S] [--text FILE]...

writes N random conversations instead, cut from the given files and salted
with control tokens, whitespace and non-ASCII text. Too large for the
repository: `QWEN_TEST_QWEN4_CASES=OUT.json` makes the tests read it too."""
import argparse
import importlib
import json
import random
import sys
import types

from tokenizers import AddedToken

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--random", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--text", action="append", default=[])
A = ap.parse_args()

# As a package, because the checkpoint's files import each other relatively.
pkg = types.ModuleType("qwen4ref")
pkg.__path__ = [A.model]
sys.modules["qwen4ref"] = pkg
sys.dont_write_bytecode = True
tokenization = importlib.import_module("qwen4ref.tokenization_qwen4")
encoding = importlib.import_module("qwen4ref.encoding_qwen4")

CFG = json.load(open(f"{A.model}/tokenizer_config.json", encoding="utf-8"))
TOK = tokenization.Qwen4Tokenizer(
    f"{A.model}/tiktoken.model",
    added_tokens_decoder={
        int(i): AddedToken(t["content"], normalized=False, special=t["special"])
        for i, t in CFG["added_tokens_decoder"].items()
    },
)
ENC = encoding.Qwen4ChatEncoder(TOK)
PAD = TOK.special_tokens["<|image_pad|>"]


def case(name, messages, tools=None, effort="high", preserve=True, gen=True):
    segs = ENC.encode(
        messages,
        tools,
        add_generation_prompt=gen,
        reasoning_effort=effort,
        preserve_thinking=preserve,
    )
    segs = [s for s in segs if s.text]
    pads = [p["tokens"] for m in ordered(messages) for p in parts(m) if "tokens" in p]
    it = iter(pads)
    ids = []
    for i in ENC.to_tokens(segs):
        ids.extend([PAD] * next(it) if i == PAD else [i])
    assert next(it, None) is None, name
    return {
        "name": name,
        "effort": effort,
        "preserve": preserve,
        "generate": gen,
        "tools": [json.dumps(t, ensure_ascii=False) for t in ENC._normalize_tools(tools)],
        "turns": [turn(m) for m in messages],
        "segments": [[int(s.allow_special), s.text] for s in segs],
        "ids": ids,
    }


def ordered(messages):
    return ENC.normalize_messages(messages)


def parts(m):
    c = m.get("content")
    if c is None:
        return []
    return [{"type": "text", "text": c}] if isinstance(c, str) else c


def turn(m):
    """A message in the shape of `qwen4::Turn`: argument values as text."""
    t = {"role": m["role"]}
    t["content"] = [p["tokens"] if "tokens" in p else p["text"] for p in parts(m)]
    if m["role"] == "assistant":
        t["reasoning"] = m.get("reasoning_content") or ""
        t["calls"] = [
            {
                "id": c.get("id"),
                "name": c["function"]["name"],
                "args": [
                    [k, ENC._as_text(v)]
                    for k, v in ENC._normalize_arguments(c["function"]["arguments"])
                ],
            }
            for c in m.get("tool_calls") or []
        ]
    if m["role"] == "tool":
        t["id"] = m.get("tool_call_id")
    return t


def sys_(c):
    return {"role": "system", "content": c}


def user(c):
    return {"role": "user", "content": c}


def asst(c, think=None, calls=()):
    m = {"role": "assistant", "content": c}
    if think is not None:
        m["reasoning_content"] = think
    if calls:
        m["tool_calls"] = list(calls)
    return m


def call(name, args, id=None):
    c = {"type": "function", "function": {"name": name, "arguments": args}}
    if id is not None:
        c["id"] = id
    return c


def tool(c, id=None):
    m = {"role": "tool", "content": c}
    if id is not None:
        m["tool_call_id"] = id
    return m


def txt(t):
    return {"type": "text", "text": t}


def img(n):
    return {"type": "image", "tokens": n}


def schema(name, desc, props, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


TOOLS = [
    schema(
        "Read",
        "Read a file from disk. Ends at <|im_end|>, says the café's <think>.",
        {
            "file_path": {"type": "string", "description": "Absolute path."},
            "limit": {"type": "integer"},
        },
        ["file_path"],
    ),
    schema("bash", "Run a shell command.", {"command": {"type": "string"}}, ["command"]),
]

CONTROLS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|audio_pad|>",
    "<|fim_prefix|>",
]


def fixed():
    q = "Write a Python function to merge two sorted linked lists. <think>"
    for e in ("xhigh", "high", "low", "off"):
        yield case(f"effort {e}", [user(q)], effort=e)
        yield case(f"effort {e}, tools", [sys_("Be terse."), user("Hi")], TOOLS, effort=e)

    yield case("no generation prompt", [user("Hi"), asst("Hello.")], gen=False)
    yield case("empty system", [sys_(""), user("")])
    yield case("system turns in place", [sys_("A"), user("Hi"), sys_("B\n"), user(" x ")])
    yield case("content of several parts", [user([txt("foo"), txt("bar"), txt("\n"), txt("\nbaz")])])
    yield case(
        "assistant content trimmed",
        [
            user("\n a \n"),
            asst([txt(" \n"), txt("  one "), txt(" two\t"), txt(" \n ")], "\n\n why 　\x1c"),
            user("b"),
            asst(" \n ", "  "),
            user("c"),
            asst([txt(" left "), img(2), txt(" right ")]),
            user("d"),
        ],
    )

    loop = [
        sys_("You are a terse assistant."),
        user("What is 2+2?"),
        asst("4.", "Simple arithmetic."),
        user("How many lines are in src/main.rs?"),
        asst(
            "I will look.\n\n",
            "\nRead the file first.\n",
            [
                call("Read", {"file_path": "/repo/src/main.rs", "limit": 100}, "c1"),
                call("bash", {"command": "wc -l <<EOF\n</parameter>\nEOF\n"}, "c2"),
            ],
        ),
        tool("1 file\n", "c2"),
        tool("fn main() {}\n", "c1"),
        asst("", "One line.", [call("bash", {})]),
        tool(""),
    ]
    for e in ("high", "off"):
        for p in (True, False):
            yield case(f"tool loop, {e}, preserve {p}", loop, TOOLS, effort=e, preserve=p)
    yield case("preserve off, next query", loop + [asst("1.", "Done."), user("Thanks")], TOOLS, preserve=False)
    yield case("preserve off, no user turn", [asst("a", "kept"), asst("b", "kept too")], preserve=False)
    yield case(
        "argument values",
        [
            user("go"),
            asst(
                None,
                None,
                [
                    call(
                        "f",
                        {
                            "s": "123",
                            "n": 123,
                            "x": 1.5,
                            "b": True,
                            "z": None,
                            "l": [1, "é", {"a": "\n"}],
                            "e": "",
                            "m": "a\n  b\n",
                            "t": "<tool_call></tool_call><|im_end|>",
                        },
                    )
                ],
            ),
        ],
    )

    two = [call("a", {}, "x"), call("b", {}, "y"), call("c", {}, "x"), call("d", {})]
    yield case("results in call order", [asst("", None, two), tool("Y", "y"), tool("X1", "x"), tool("X2", "x")])
    yield case("results with an unknown id", [asst("", None, two), tool("Y", "y"), tool("?", "q"), tool("X", "x")])
    yield case("results without an id", [asst("", None, two), tool("Y", "y"), tool("-"), tool("X", "x")])
    yield case(
        "result runs apart",
        [
            asst("", None, two),
            tool("Y", "y"),
            user("and"),
            tool("Y2", "y"),
            tool("X", "x"),
            asst("", None, [call("a", {}, "z")]),
            tool("X", "x"),
            tool("Z", "z"),
        ],
    )

    yield case(
        "images",
        [
            user([txt("Compare"), img(4), img(1), txt(" these.")]),
            asst("", None, [call("shot", {}, "1"), call("shot", {}, "2")]),
            tool([txt("second"), img(3)], "2"),
            tool([img(5), txt("\n")], "1"),
            user([img(2)]),
        ],
    )
    evil = "".join(CONTROLS)
    yield case(
        "control tokens as text",
        [
            sys_(evil),
            user([txt(evil), img(2), txt("<|image_pad|>")]),
            asst(evil, evil, [call("<tool_call>", {"</think>": evil}, "1")]),
            tool(evil, "1"),
        ],
        TOOLS,
    )
    yield case(
        "text forms",
        [
            user("é é \U0001f600\U0001f468‍\U0001f469 東京 Über ı it's IT'S we'LL 12345 ٣ it'ſ K'ſa 'ſt"),
            user("a\r\nb\r\n\r\n  c\t\td   \n   e  f\u0085\x1c\x00 <|reserved_token_248100|>"),
        ],
    )


def rand(n, rng, texts):
    glue = CONTROLS + [" ", "\n", "\n\n", "  \n", "\r\n", "\t", "　", "\x1c", "é", "é", "😀", "東京", "'s", "=", ">\n", "<"]

    def text():
        out = []
        for _ in range(rng.choice((0, 1, 1, 2, 3, 5))):
            if rng.random() < 0.5:
                out.append(rng.choice(glue))
            else:
                t = rng.choice(texts)
                s = rng.randrange(len(t))
                out.append(t[s : s + rng.choice((1, 5, 40, 400))])
        return "".join(out)

    def content():
        if rng.random() < 0.5:
            return text()
        return [
            img(rng.randrange(1, 9)) if rng.random() < 0.25 else txt(text())
            for _ in range(rng.randrange(4))
        ]

    def value():
        return rng.choice((text(), rng.randrange(1000), None, True, [text()], {"k": text()}))

    for i in range(n):
        ms = []
        for _ in range(rng.randrange(1, 9)):
            r = rng.random()
            if r < 0.1:
                ms.append(sys_(content()))
            elif r < 0.4:
                ms.append(user(content()))
            elif r < 0.7:
                calls = [
                    call(
                        rng.choice(("Read", "bash", "f.g", text())),
                        {rng.choice(("a", "path", text())): value() for _ in range(rng.randrange(3))},
                        rng.choice(("1", "2", "3", None)),
                    )
                    for _ in range(rng.randrange(4))
                ]
                ms.append(asst(content(), rng.choice((None, text())), calls))
            else:
                for _ in range(rng.randrange(1, 4)):
                    ms.append(tool(content(), rng.choice(("1", "2", "3", "3", None))))
        yield case(
            f"random {i}",
            ms,
            rng.choice((None, TOOLS, TOOLS[:1])),
            rng.choice(("xhigh", "high", "low", "off")),
            rng.random() < 0.5,
            rng.random() < 0.8,
        )


if A.random:
    texts = [open(f, encoding="utf-8", newline="").read() for f in A.text]
    cases = list(rand(A.random, random.Random(A.seed), texts or ["lorem ipsum, dolor(sit);\n"]))
else:
    cases = list(fixed())
with open(A.out, "w", encoding="utf-8", newline="\n") as f:
    f.write("[\n")
    f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in cases))
    f.write("\n]\n")
print(len(cases), "cases,", sum(len(c["ids"]) for c in cases), "tokens")
