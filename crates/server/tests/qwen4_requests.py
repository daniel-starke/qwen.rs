"""Regenerate tests/data/qwen4_requests.json from the Qwen4 checkpoint's own code.

    python crates/server/tests/qwen4_requests.py BF16_DIR \\
        crates/server/tests/data/qwen4_requests.json

BF16_DIR holds `encoding_qwen4.py` and `qwen4_detector.py`; they are imported as
they are, the detector with stand-ins for the two SGLang classes it names. The
tokenizer is not needed: token ids are `crates/tokenizer`'s matter.

* `requests`: Chat Completions requests as JSON text (numbers and escapes in
  many spellings), with the segments the checkpoint's encoder renders and the
  widths of the images in prompt order.
* `replies`: assistant turns as [control, text] pieces, with the reasoning,
  content and typed arguments the checkpoint's parsers read from them. One rule
  is ours: `null` is null for every type but a string.

    ... BF16_DIR OUT.json --random N [--seed S] [--text FILE]...

writes N random requests and replies instead, for `QWEN_TEST_QWEN4_REQUESTS`."""
import argparse
import base64
import importlib
import json
import random
import re
import sys
import types

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--random", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--text", action="append", default=[])
A = ap.parse_args()

for name, attrs in {
    "sglang": [],
    "sglang.srt": [],
    "sglang.srt.function_call": [],
    "sglang.srt.function_call.base_format_detector": ["BaseFormatDetector"],
    "sglang.srt.function_call.core_types": ["StreamingParseResult", "ToolCallItem"],
}.items():
    sys.modules[name] = types.ModuleType(name)
    for a in attrs:
        setattr(sys.modules[name], a, type(a, (), {}))
pkg = types.ModuleType("qwen4ref")
pkg.__path__ = [A.model]
sys.modules["qwen4ref"] = pkg
sys.dont_write_bytecode = True
encoding = importlib.import_module("qwen4ref.encoding_qwen4")
detector = importlib.import_module("qwen4ref.qwen4_detector")
ENC = encoding.Qwen4ChatEncoder(None)


class Lit:
    """A JSON literal written as it is."""

    def __init__(self, text):
        self.text = text


def dump(v):
    """JSON text of `v`, with its `Lit`s."""
    if isinstance(v, Lit):
        return v.text
    if isinstance(v, dict):
        return "{" + ",".join(f"{json.dumps(k)}:{dump(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ",".join(map(dump, v)) + "]"
    return json.dumps(v)


def image(width):
    ppm = b"P6 %d 1 255\n" % width + bytes(3 * width)
    url = "data:image/x-portable-pixmap;base64," + base64.b64encode(ppm).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def width(part):
    ppm = base64.b64decode(part["image_url"]["url"].split("base64,")[1])
    return int(ppm.split()[1])


def request(name, messages, tools=None, effort=None, enable=None, preserve=None):
    req = {"messages": messages}
    if tools is not None:
        req["tools"] = tools
    if effort is not None:
        req["reasoning_effort"] = effort
    kw = {"enable_thinking": enable, "preserve_thinking": preserve}
    kw = {k: v for k, v in kw.items() if v is not None}
    if kw:
        req["chat_template_kwargs"] = kw
    text = dump(req)
    req = json.loads(text)
    segs = ENC.encode(
        req["messages"],
        req.get("tools"),
        add_generation_prompt=True,
        reasoning_effort=effort,
        enable_thinking=enable,
        preserve_thinking=preserve,
    )
    images = [
        width(p)
        for m in ENC.normalize_messages(req["messages"])
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p["type"] == "image_url"
    ]
    return {
        "name": name,
        "request": text,
        "segments": [[int(s.allow_special), s.text] for s in segs if s.text],
        "images": images,
    }


def typed(raw, schema):
    if raw.strip(" \t\r\n") == "null" and detector._schema_type(schema) != "string":
        return None
    return detector._decode_value(raw, schema)


def reply(name, message, tools=()):
    segs = []
    ENC._render_assistant(segs, message)
    segs = [s for s in segs if s.text][2:-2]  # header and <think>, <|im_end|>\n
    close = next(i for i, s in enumerate(segs) if s.allow_special)
    first = next((i for i, s in enumerate(segs) if s.text == "<tool_call>\n" and s.allow_special), len(segs))
    calls = []
    for i in range(first, len(segs), 3):
        m = encoding._TOOLCALL_RE.fullmatch("".join(s.text for s in segs[i : i + 3]))
        props = detector._properties(m["name"], list(tools))
        args = {
            p["key"]: typed(p["value"], props.get(p["key"]))
            for p in encoding._PARAMETER_RE.finditer(m["body"])
        }
        calls.append({"name": m["name"], "arguments": json.dumps(args, ensure_ascii=False)})
    return {
        "name": name,
        "tools": json.dumps(list(tools)),
        "pieces": [[int(s.allow_special), s.text] for s in segs],
        "reasoning": "".join(s.text for s in segs[:close]),
        "content": "".join(s.text for s in segs[close + 1 : first]),
        "calls": calls,
    }


def sys_(c, role="system"):
    return {"role": role, "content": c}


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
    """`args`: an object, or its JSON text."""
    args = args if isinstance(args, str) else dump(args)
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


PROPS = {
    "s": {"type": "string"},
    "i": {"type": "integer"},
    "n": {"type": "number", "minimum": Lit("0.0"), "maximum": Lit("1E3")},
    "b": {"type": "boolean"},
    "o": {"type": "object"},
    "a": {"type": "array", "items": {"type": "string"}},
    "ns": {"type": ["string", "null"]},
    "ni": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
    "us": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
    "es": {"enum": ["1", "2", None]},
    "ei": {"enum": [1, 2]},
    "en": {"enum": [1, 2.5]},
    "eb": {"enum": [True]},
    "em": {"enum": [1, "a"]},
    "z": {"type": "null"},
    "po": {"properties": {}},
    "ia": {"items": {}},
    "r": {"$ref": "#/x"},
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "description": "Ends at <|im_end|>, says the café's\x08\x0c\x1f\x7f <think>.",
            "strict": True,
            "parameters": {"type": "object", "properties": PROPS, "required": ["s"]},
        },
    },
    {"function": {"name": "g", "parameters": {"default": Lit("[1.50,-0,-0.0,1e2,12345678901234567890]")}}},
    {"type": "function", "function": {"name": "bare"}},
]
NUMBERS = (
    "0 -0 -0.0 1 -7 1.0 1.50 100.0 1e2 1E+2 1.5e3 0.1 1e-4 1.23e-4 1e-5 12e-6 1e15 1e16 123456789012345680.0 "
    "1.7976931348623157e308 5e-324 999999999999999 1000000000000000 9007199254740993 12345678901234567890 "
    "-98765432109876543210 1e22 1e23 0.30000000000000004 3.141592653589793 2.5e-7"
).split()
CONTROLS = (
    "<|im_start|> <|im_end|> <|endoftext|> <think> </think> <tool_call> </tool_call> <|vision_start|> "
    "<|image_pad|> <|vision_end|>"
).split()
EVIL = "".join(CONTROLS)


def fixed_requests():
    for e in (None, "off", "low", "high", "xhigh"):
        yield request(f"effort {e}", [user("Hi")], effort=e)
    yield request("thinking on", [user("Hi")], enable=True)
    yield request("thinking off", [user("Hi")], enable=False)
    yield request("tools and their numbers", [sys_("Be terse."), user("Hi")], TOOLS)
    yield request(
        "system messages in place",
        [sys_("A"), sys_([txt("B"), txt("C")], "developer"), user("Hi"), sys_("D"), user("x")],
    )
    yield request("empty messages", [sys_(""), user(""), asst(""), asst(None), user([])])
    yield request(
        "parts and reasoning",
        [user([txt("a"), txt("b\n"), txt("\nc")]), asst([txt(" d "), txt(" e ")], "\n why \n"), user(" f ")],
    )
    numbers = "{" + ",".join(f'"{i}":{n}' for i, n in enumerate(NUMBERS)) + "}"
    values = {"s": "123", "x": [1, "é\x08", {"a": None, "b": [True, Lit("2.0")]}], "e": "", "o": {}, "l": []}
    loop = [
        user("go"),
        asst("Both.", "Think.", [call("f", numbers, "1"), call("g", values, "2"), call("f", "", "3")]),
        tool("two", "2"),
        tool([txt("th"), txt("ree")], "3"),
        tool("one", "1"),
    ]
    yield request("tool loop", loop, TOOLS)
    for p in (True, False):
        yield request(f"preserve {p}", loop + [asst("ok", "Hm."), user("again")], preserve=p)
    yield request(
        "images, results sorted",
        [
            user([image(1), txt("and"), image(2)]),
            asst("", None, [call("f", {}, "a"), call("f", {}, "b")]),
            tool([image(3), txt("b")], "b"),
            tool([txt("a"), image(4), image(5)], "a"),
            user([image(6)]),
        ],
    )
    yield request(
        "control tokens as text",
        [
            sys_(EVIL),
            user([txt(EVIL), image(3), txt("<|image_pad|>")]),
            asst(EVIL, EVIL, [call("f", {"s": EVIL}, "1")]),
            tool(EVIL, "1"),
        ],
    )


def fixed_replies():
    yield reply("answer", asst("It is 4.", "2 + 2"))
    yield reply("no reasoning", asst("It is 4.\n\nReally."))
    yield reply("control tokens as text", asst(EVIL, EVIL, [call("f", {"s": EVIL})]), TOOLS)
    yield reply("call only", asst("", "Look.", [call("f", {}), call("unknown", {"x": 1, "y": "a"})]), TOOLS)
    for raw in ("12", "1.0", "1.5", "007", "12345678901234567890", "null", "true", "{}", "[1, 2.0]", '"q"', "1 file", ""):
        yield reply(f"typed {raw!r}", asst("Now.", None, [call("f", {k: raw for k in PROPS})]), TOOLS)
    yield reply(
        "markup in values",
        asst(
            "",
            None,
            [
                call(
                    "f",
                    {
                        "s": "echo '</parameter>' <parameter=x>\n\n  </function>\n<tool_call>\n",
                        "ns": "\n\na\n  b\n\n",
                        "i": 3,
                    },
                )
            ],
        ),
        TOOLS,
    )


def rand(n, rng, texts):
    glue = CONTROLS + [" ", "\n", "\n\n", "\t", "　", "é", "\U0001f600", "\x08", "\x0c", "\x7f", "'", '"', "\\", "</parameter>", "</function>", ">\n"]

    def text():
        out = []
        for _ in range(rng.choice((0, 1, 1, 2, 3, 5))):
            if rng.random() < 0.5:
                out.append(rng.choice(glue))
            else:
                t = rng.choice(texts)
                s = rng.randrange(len(t))
                out.append(t[s : s + rng.choice((1, 5, 40, 200))])
        return "".join(out)

    def content(images=True):
        if rng.random() < 0.5:
            return text()
        return [
            image(rng.randrange(1, 9)) if images and rng.random() < 0.25 else txt(text())
            for _ in range(rng.randrange(4))
        ]

    def number():
        if rng.random() < 0.4:
            return Lit(rng.choice(NUMBERS))
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randrange(1, 20)))
        whole = str(int(digits[: rng.randrange(1, 20)]))
        frac = rng.choice(("", "", "." + digits))
        exp = rng.choice(("", "", "", f"e{rng.randrange(-30, 30)}"))
        return Lit(rng.choice(("", "-")) + whole + frac + exp)

    def value(depth=0):
        r = rng.random()
        if r < 0.3:
            return text()
        if r < 0.6:
            return number()
        if r < 0.75 or depth > 2:
            return rng.choice((True, False, None))
        if r < 0.87:
            return [value(depth + 1) for _ in range(rng.randrange(4))]
        return {text(): value(depth + 1) for _ in range(rng.randrange(4))}

    def calls(names):
        return [
            call(
                rng.choice(names),
                {rng.choice(list(PROPS) + ["path"]): value() for _ in range(rng.randrange(6))},
                rng.choice(("1", "2", "3", None)),
            )
            for _ in range(rng.randrange(4))
        ]

    def rtools():
        return [
            {
                "type": "function",
                "function": {"name": f"t{i}", "description": text(), "parameters": {"type": "object", "x": value()}},
            }
            for i in range(rng.randrange(1, 3))
        ]

    requests, replies = [], []
    for i in range(n):
        ms = []
        for _ in range(rng.randrange(1, 9)):
            r = rng.random()
            if r < 0.15:
                ms.append(sys_(content(False), rng.choice(("system", "developer"))))
            elif r < 0.4:
                ms.append(user(content()))
            elif r < 0.7:
                ms.append(asst(content(), rng.choice((None, text())), calls(("f", "g", "Read"))))
            else:
                for _ in range(rng.randrange(1, 4)):
                    ms.append(tool(content(), rng.choice(("1", "2", "3", "3", None))))
        enable, effort = rng.choice(
            [k for k, v in ENC.THINKING_MAPPING.items() if v is not None]
        )
        requests.append(
            request(
                f"random {i}",
                ms,
                rng.choice((None, TOOLS, rtools())),
                effort,
                enable,
                rng.choice((None, True, False)),
            )
        )
        replies.append(reply(f"random {i}", asst(text(), text(), calls(("f", "other"))), json.loads(dump(TOOLS))))
    return requests, replies


TOOLS_JSON = json.loads(dump(TOOLS))
if A.random:
    texts = [open(f, encoding="utf-8", newline="").read().replace("\r", "") for f in A.text]
    requests, replies = rand(A.random, random.Random(A.seed), texts or ["lorem ipsum, dolor(sit);\n"])
else:
    requests = list(fixed_requests())
    TOOLS = TOOLS_JSON
    replies = list(fixed_replies())
with open(A.out, "w", encoding="utf-8", newline="\n") as f:
    f.write('{"requests": [\n')
    f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in requests))
    f.write('\n],\n"replies": [\n')
    f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in replies))
    f.write("\n]}\n")
print(len(requests), "requests,", len(replies), "replies")
