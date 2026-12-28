"""Regenerate tests/data/muse_requests.json from Muse-Glimmer's own chat template.

    python crates/server/tests/muse_requests.py BF16_DIR \\
        crates/server/tests/data/muse_requests.json

BF16_DIR holds `chat_template.jinja`. Each case is a Chat Completions request as
JSON text (numbers and escapes in many spellings), the text that the template
renders for it on DATE, each image as one token, and the widths of the images in
prompt order. Token ids are `crates/tokenizer`'s matter (`muse_reference.py`).

    ... BF16_DIR OUT.json --random N [--seed S] [--text FILE]...

writes N random requests instead, for `QWEN_TEST_MUSE_REQUESTS`."""
import argparse
import base64
import json
import random

import jinja2
import jinja2.ext
import jinja2.sandbox

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--random", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--text", action="append", default=[])
A = ap.parse_args()

# (the tests put today's in its place)
DATE = "2026-12-23"


class Generation(jinja2.ext.Extension):
    """`{% generation %}`, which only marks what the assistant wrote."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


def fail(message):
    raise jinja2.TemplateError(message)


# The environment of transformers' `apply_chat_template`.
ENV = jinja2.sandbox.ImmutableSandboxedEnvironment(
    trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols]
)
ENV.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
ENV.globals["raise_exception"] = fail
TEMPLATE = ENV.from_string(open(f"{A.model}/chat_template.jinja", encoding="utf-8").read())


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


def request(name, messages, tools=None, effort=None):
    req = {"messages": messages}
    if tools is not None:
        req["tools"] = tools
    if effort is not None:
        req["reasoning_effort"] = effort
    text = dump(req)
    req = json.loads(text)
    images = []
    for m in req["messages"]:
        for c in m.get("tool_calls") or []:
            c["function"]["arguments"] = json.loads(c["function"]["arguments"] or "{}")
        if isinstance(m.get("content"), list):
            images += [width(p) for p in m["content"] if p["type"] == "image_url"]
    out = TEMPLATE.render(
        messages=req["messages"],
        tools=req.get("tools"),
        reasoning_effort=effort,
        current_date=DATE,
        add_generation_prompt=True,
        bos_token="<|begin_of_text|>",
    )
    out = out.replace("<|patch|>", "<|image_start|><|patch|><|image_end|>")
    return {"name": name, "request": text, "text": out, "images": images}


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


def tool(c, id=None, name=None):
    m = {"role": "tool", "content": c}
    if id is not None:
        m["tool_call_id"] = id
    if name is not None:
        m["name"] = name
    return m


def txt(t):
    return {"type": "text", "text": t}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "description": "Ends at <|eot|>, says the \"café's\"\x08\x0c\x1f\x7f <image>.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"s": {"type": "string"}, "n": {"type": "number", "maximum": Lit("1E3")}},
                "required": ["s"],
            },
        },
    },
    {"function": {"name": "g", "parameters": {"default": Lit("[1.50,-0,-0.0,1e2,12345678901234567890]")}}},
    {"type": "function", "function": {"name": "bare"}},
    {"type": "function", "function": {"name": "none", "description": None, "parameters": {}}},
    {"type": "function", "function": {"name": "open", "parameters": {"type": "object", "additionalProperties": True}}},
]
NUMBERS = (
    "0 -0 -0.0 1 -7 1.0 1.50 100.0 1e2 1E+2 1.5e3 0.1 1e-4 1e-5 1e15 1e16 1.7976931348623157e308 5e-324 "
    "9007199254740993 12345678901234567890 1e22 0.30000000000000004"
).split()
CONTROLS = (
    "<|begin_of_text|> <|start|> <|message|> <|eom|> <|eot|> <|end_of_text|> <|patch|> <image> <video> "
    "<atem:function_calls> </atem:parameter> </tool_output> to=self"
).split()
EVIL = "".join(CONTROLS)


def fixed():
    for e in (None, "low", "medium", "high", "xhigh"):
        yield request(f"effort {e}", [user("Hi")], effort=e)
    yield request("tools and their numbers", [sys_("Be terse."), user("Hi")], TOOLS)
    yield request("empty tools", [user("Hi")], [])
    yield request(
        "system messages in place",
        [sys_([txt("Reasoning "), txt("effort")]), sys_("A"), sys_([txt("B"), txt("C")], "developer"), user("Hi"), sys_("D")],
    )
    yield request("developer first", [sys_("A", "developer"), user("Hi")])
    yield request("empty messages", [sys_(""), user(""), asst(""), asst(None), user([])])
    yield request(
        "parts and reasoning",
        [user([txt("a"), txt("b\n"), txt("\nc")]), asst([txt(" d "), txt(" e ")], "\n why \n"), user(" f ")],
    )
    numbers = "{" + ",".join(f'"{i}":{n}' for i, n in enumerate(NUMBERS)) + "}"
    values = {"s": "123", "x": [1, "é\x08", {"a": None, "b": [True, Lit("2.0")]}], "e": "", "o": {}, "l": [], "z": None}
    loop = [
        user("go"),
        asst("Both.", "Think.", [call("f", numbers, "1"), call("g", values, "2"), call("bare", "", "3")]),
        tool("two", "2"),
        tool([txt("th"), txt("ree")], "3"),
        tool("one", "1"),
        tool("other", "9"),
        tool("named", name="own"),
    ]
    yield request("tool loop", loop, TOOLS)
    yield request("tool loop, answered", loop + [asst("ok", "Hm."), user("again")], TOOLS, "high")
    yield request(
        "assistants in a row",
        [user("go"), asst(None, "One."), asst("Two."), asst(None, None, [call("f", {})]), asst(None, "Three.", [call("f", {})])],
    )
    yield request(
        "images",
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
            user([txt(EVIL), image(3), txt("<|patch|>")]),
            asst(EVIL, EVIL, [call("f", {"s": EVIL, EVIL: [EVIL]}, "1")]),
            tool(EVIL, "1"),
        ],
    )


def rand(n, rng, texts):
    glue = CONTROLS + [" ", "\n", "\n\n", "\t", "　", "é", "\U0001f600", "\x08", "\x7f", "'", '"', "\\", ">\n"]

    def text():
        out = []
        for _ in range(rng.choice((0, 1, 1, 2, 3, 5))):
            if rng.random() < 0.5:
                out.append(rng.choice(glue))
            else:
                t = rng.choice(texts)
                s = rng.randrange(len(t))
                out.append(t[s : s + rng.choice((1, 5, 40, 200))])
        # (cut texts could spell a control token over two parts, which only the template takes for one)
        return "".join(out).strip("<|>") if rng.random() < 0.9 else "x"

    def content(images=True):
        if rng.random() < 0.5:
            return text()
        return [
            image(rng.randrange(1, 9)) if images and rng.random() < 0.25 else txt(text()) for _ in range(rng.randrange(4))
        ]

    def value(depth=0):
        k = rng.randrange(8 if depth < 2 else 5)
        if k == 0:
            return Lit(rng.choice(NUMBERS))
        if k == 1:
            return rng.choice((True, False, None))
        if k < 5:
            return text()
        if k == 5:
            return [value(depth + 1) for _ in range(rng.randrange(3))]
        return {text(): value(depth + 1) for _ in range(rng.randrange(3))}

    for i in range(n):
        msgs, ids = [], 0
        if rng.random() < 0.5:
            msgs.append(sys_(content(False), rng.choice(("system", "developer"))))
        for _ in range(rng.randrange(1, 5)):
            msgs.append(user(content()))
            if rng.random() < 0.1:
                msgs.append(sys_(content(False)))
            for _ in range(rng.randrange(3)):
                calls = []
                for _ in range(rng.randrange(3)):
                    ids += 1
                    args = {text(): value() for _ in range(rng.randrange(4))}
                    calls.append(call(rng.choice(("f", "g", "ns.h", 'q"<&>\'')), args, str(ids)))
                think = text() if rng.random() < 0.5 else None
                if think is not None and not think.strip():
                    think = "why"  # (blank reasoning is none here)
                msgs.append(asst(rng.choice((None, text(), content(False))), think, calls))
                order = [c["id"] for c in calls]
                rng.shuffle(order)
                msgs += [tool(content(), o) for o in order]
        tools = rng.sample(TOOLS, rng.randrange(1, 6)) if rng.random() < 0.5 else None
        yield request(f"random {i}", msgs, tools, rng.choice((None, "low", "medium", "high", "xhigh")))


rng = random.Random(A.seed)
texts = [open(f, encoding="utf-8").read() for f in A.text] or ["The quick brown fox jumps over the lazy dog.\n" * 9]
cases = list(rand(A.random, rng, texts) if A.random else fixed())
with open(A.out, "w", encoding="utf-8", newline="\n") as f:
    f.write("[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]\n")
print(len(cases), "requests")
