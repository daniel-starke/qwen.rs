"""Regenerate tests/data/muse_chat.json from Muse-Glimmer's own chat template.

Run from the repo root with a Python that has jinja2 and tokenizers:

    python crates/tokenizer/tests/muse_reference.py BF16_DIR \\
        crates/tokenizer/tests/data/muse_chat.json

BF16_DIR holds `chat_template.jinja` and `tokenizer.json`. Each case has the
conversation in the shape `tokenizer::muse` takes, the text that the template
renders, an image's placeholder expanded to its token count as the checkpoint's
processor does, and the token ids of that text. Effort `off` is no level of the
template: it is `low`, and without tools the reply is opened to the user.

    ... BF16_DIR OUT.json --random N [--seed S] [--text FILE]...

writes N random conversations instead, cut from the given files and salted with
control tokens, markup, whitespace and non-ASCII text. Too large for the
repository: `QWEN_TEST_MUSE_CASES=OUT.json` makes the tests read it too."""
import argparse
import json
import random
import re

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--random", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--text", action="append", default=[])
A = ap.parse_args()

TOK = Tokenizer.from_file(f"{A.model}/tokenizer.json")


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


def case(name, messages, tools=None, effort="xhigh", date="2026-12-23", gen=True):
    text = TEMPLATE.render(
        messages=[strip(m) for m in messages],
        tools=tools,
        reasoning_effort="low" if effort == "off" else effort,
        current_date=date,
        add_generation_prompt=gen,
        bos_token="<|begin_of_text|>",
    )
    if gen and effort == "off" and not tools:
        text += " to=user<|message|>"
    pads = iter([p["tokens"] for m in messages for p in parts(m) if "tokens" in p])
    text = re.sub(
        r"<\|patch\|>",
        lambda _: "<|image_start|>" + "<|patch|>" * next(pads) + "<|image_end|>",
        text,
    )
    assert next(pads, None) is None, name
    return {
        "name": name,
        "effort": effort,
        "date": date,
        "generate": gen,
        "tools": [function(t) for t in tools or []],
        "turns": [turn(m) for m in messages],
        "text": text,
        "ids": TOK.encode(text, add_special_tokens=False).ids,
    }


def strip(m):
    """Without the keys that are None, as transformers passes a message on."""
    return {k: v for k, v in m.items() if v is not None}


def function(t):
    f = t.get("function", t)
    p = f.get("parameters")
    return {
        "name": f["name"],
        "description": f.get("description") or "",
        "parameters": "" if p is None else json.dumps(p, ensure_ascii=False),
    }


def parts(m):
    c = m.get("content")
    if c is None:
        return []
    return [{"type": "text", "text": c}] if isinstance(c, str) else c


def as_text(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def turn(m):
    """A message in the shape of `muse::Turn`: argument values as text."""
    t = {"role": m["role"]}
    t["content"] = [p["tokens"] if "tokens" in p else p["text"] for p in parts(m)]
    if m["role"] == "assistant":
        t["reasoning"] = m.get("reasoning_content") or ""
        t["to"] = m.get("recipient")
        t["calls"] = [
            {
                "id": c.get("id"),
                "name": c["function"]["name"],
                "args": [[k, as_text(v)] for k, v in c["function"]["arguments"].items()],
            }
            for c in m.get("tool_calls") or []
        ]
    if m["role"] == "tool":
        t["id"] = m.get("tool_call_id")
        t["name"] = m.get("name")
    return t


def sys_(c):
    return {"role": "system", "content": c}


def dev(c):
    return {"role": "developer", "content": c}


def user(c):
    return {"role": "user", "content": c}


def asst(c, think=None, calls=(), to=None):
    return {
        "role": "assistant",
        "content": c,
        "reasoning_content": think,
        "tool_calls": list(calls) or None,
        "recipient": to,
    }


def call(name, args, id=None):
    c = {"type": "function", "function": {"name": name, "arguments": args}}
    if id is not None:
        c["id"] = id
    return c


def tool(c, id=None, name=None):
    return {"role": "tool", "content": c, "tool_call_id": id, "name": name}


def txt(t):
    return {"type": "text", "text": t}


def img(n):
    return {"type": "image", "tokens": n}


def schema(name, desc, params):
    f = {"name": name}
    if desc is not None:
        f["description"] = desc
    if params is not None:
        f["parameters"] = params
    return {"type": "function", "function": f}


def obj(props, required=(), **more):
    return {"type": "object", "properties": props, "required": list(required), **more}


TOOLS = [
    schema(
        "Read",
        "Read a file from disk.\nEnds at <|eot|>, says the \"café's\" <image>.",
        obj(
            {
                "file_path": {"type": "string", "description": "Absolute path, C:\\dir\\file."},
                "limit": {"type": "integer", "default": 1.0},
            },
            ["file_path"],
        ),
    ),
    schema("bash", "Run a shell command.", obj({"command": {"type": "string"}}, ["command"])),
]

CONTROLS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "<|image_start|>",
    "<|patch|>",
    "<|image_end|>",
    "<|video|>",
    "<image>",
    "<video>",
    "<atem:function_calls>",
    "</atem:parameter>",
    "</tool_output>",
    " to=self",
]


def fixed():
    q = "Write a Python function to merge two sorted linked lists."
    for e in ("low", "medium", "high", "xhigh", "off"):
        yield case(f"effort {e}", [user(q)], effort=e)
        yield case(f"effort {e}, tools", [sys_("Be terse."), user("Hi")], TOOLS, effort=e)
    yield case("no messages", [], gen=False)
    yield case("no date", [user("Hi")], date=None)
    yield case("no generation prompt", [user("Hi"), asst("Hello.")], gen=False)
    yield case("empty contents", [sys_(""), user(""), asst(""), user([])])
    yield case("blank system text", [sys_(" \n"), user(" \n a \n ")])
    yield case("system text in parts", [sys_([txt("Be "), txt("terse.\n"), txt("")]), user("Hi")])
    yield case("system turns in place", [sys_("A"), user("Hi"), sys_("B\n"), user(" x "), dev("C")])
    yield case("developer first", [dev("A"), sys_("B"), user("Hi")])
    yield case(
        "effort named in the system text",
        [
            sys_([txt("Reasoning effort, Reasoning Effort, reasoning "), txt("effort, REASONING EFFORT, Reasoning eFFort")]),
            user("What is your reasoning effort?"),
        ],
    )
    yield case("strength set by the system text", [sys_("REASONING strength: 100."), user("Hi")], effort="low")
    yield case("effort set by the system text", [sys_("Reasoning effort: 100."), user("Hi")], TOOLS, effort="off")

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
                call("bash", {"command": "wc -l <<EOF\n</atem:parameter>\nEOF\n"}, "c2"),
            ],
        ),
        tool("1 file\n", "c2"),
        tool("fn main() {}\n", "c1"),
        asst("", "One line.", [call("bash", {})]),
        tool("", name="bash"),
    ]
    for e in ("high", "off"):
        yield case(f"tool loop, {e}", loop, TOOLS, effort=e)
    yield case("tool loop, no tools", loop + [asst("1.", "Done."), user("Thanks")], effort="off")
    yield case(
        "a turn of several messages",
        [
            user("go"),
            asst("Looking.", "Where?", to="commentary"),
            asst(None, "There.", [call("a", {}, "1"), call("b", {}, "2")]),
            asst(None, None, [call("c", {}, "3")]),
            tool("A", "1"),
            tool("B", "2"),
            tool("C", "3"),
            asst(None, "Only a thought."),
            asst("Half", to="commentary"),
            asst("Done.", to="user"),
        ],
    )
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
                            "big": 1e16,
                            "b": True,
                            "c": False,
                            "z": None,
                            "l": [1, "é", {"a": "\n<|eot|>"}],
                            "o": {},
                            "e": "",
                            "m": "a\n  b\n",
                            "t": "<|eot|><image>",
                        },
                    )
                ],
            ),
        ],
    )
    yield case(
        "names",
        [
            user("go"),
            asst(None, None, [call("a \"b\"\r\n<c>&'|<|eot|>", {"k \"<|x|>\"\n&": "v"}, "1")]),
            tool("r", "1"),
            tool("r", "un\nknown"),
            tool("r", "1", "own <name>"),
        ],
    )
    two = [call("a", {}, "x"), call("b", {}, "x")]
    yield case("results by id", [asst("", None, two), tool("X", "x"), asst("", None, [call("c", {}, "x")]), tool("X", "x")])

    odd = [
        schema("none", None, None),
        schema("empty", "", {}),
        schema("closed", "\t\b\f\x01\x7f\\", obj({}, additionalProperties=False)),
        schema("open", "é東京😀", obj({"a": {"additionalProperties": True}}, additionalProperties=True)),
        schema("inner", "additionalProperties", obj({"additionalProperties": {"type": "string"}})),
    ]
    yield case("schemas", [user("Hi")], odd)
    yield case("bare function", [user("Hi")], [schema("a.b\n<|c|>", "d", obj({}))["function"]])

    yield case(
        "images",
        [
            sys_([txt("Look: "), img(2), txt("reasoning strength"), img(1), txt(":")]),
            user([txt("Compare"), img(4), img(1), txt(" these.")]),
            asst([img(1)], None, [call("shot", {}, "1"), call("shot", {}, "2")]),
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
            user([txt(evil), img(2), txt("<|patch|>")]),
            asst(evil, evil, [call("f", {"a": evil}, "1")]),
            tool(evil, "1"),
        ],
        [schema("f", evil, obj({"a": {"description": evil}}))],
    )
    yield case("a bracket at the end", [sys_("a<"), user("b<"), asst("c<", "d<"), user("e<")])
    yield case(
        "text forms",
        [
            user("é é \U0001f600\U0001f468‍\U0001f469 東京 Über ı it's IT'S we'LL 12345 ٣ it'ſ K'ſa 'ſt HTTPServer//\n/x"),
            user("a\r\nb\r\n\r\n  c\t\td   \n   e  f\u0085\x1c\x00 <|reserved_special_token_100|>"),
        ],
    )


def rand(n, rng, texts):
    glue = CONTROLS + [" ", "\n", "\n\n", "  \n", "\r\n", "\t", "　", "\x1c", "é", "é", "😀", "東京", "'s", "=", ">\n", "<", "&", '"', "Reasoning effort", "reasoning strength:"]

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
        c = [
            img(rng.randrange(1, 9)) if rng.random() < 0.25 else txt(text())
            for _ in range(rng.randrange(4))
        ]
        # Parts that spell a control token together are one in the template's
        # text and none in ours, on purpose.
        flat = "".join(p.get("text", "\0") for p in c)
        apart = sum(p.get("text", "").count("<|") for p in c)
        return c if flat.count("<|") == apart else flat

    def value():
        return rng.choice((text(), rng.randrange(1000), None, True, [text()], {"k": text()}))

    def name():
        return rng.choice(("Read", "bash", "f.g", "x" + text()))

    for i in range(n):
        ms = []
        for _ in range(rng.randrange(1, 9)):
            r = rng.random()
            if r < 0.1:
                ms.append(rng.choice((sys_, dev))(content()))
            elif r < 0.4:
                ms.append(user(content()))
            elif r < 0.7:
                calls = [
                    call(
                        name(),
                        {rng.choice(("a", "path", text())): value() for _ in range(rng.randrange(3))},
                        rng.choice(("1", "2", "3", None)),
                    )
                    for _ in range(max(0, rng.randrange(-2, 4)))
                ]
                ms.append(asst(content(), rng.choice((None, text())), calls, rng.choice((None, "user", "commentary"))))
            else:
                for _ in range(rng.randrange(1, 4)):
                    ms.append(tool(content(), *rng.choice((("1", None), ("2", None), ("3", "n"), (None, name())))))
        yield case(
            f"random {i}",
            ms,
            rng.choice((None, TOOLS, TOOLS[:1], [schema(name(), text(), rng.choice((None, obj({text(): {"description": text()}}))))])),
            rng.choice(("xhigh", "high", "medium", "low", "off")),
            rng.choice((None, "2026-12-23", "1999-01-01")),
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
