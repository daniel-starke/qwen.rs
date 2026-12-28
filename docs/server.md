# HTTP server

`qcli MODEL --serve [PORT] [--host H]` loads the model once and serves it over
HTTP/1.1, one thread per connection. The server crate has no third-party
dependencies. Routing, JSON and SSE are hand-written
(`crates/server/src`: `http.rs`, `json.rs`, `wire.rs`).

By default there is no authentication, and there is never encryption, rate
limiting or a request-size policy, so bind the server to localhost, or start
it with API keys on a network you trust.

## API keys

`--api-key KEY` (repeatable) makes every request need one of the given keys.
All keys have the same scope: each opens every route. A key is printable ASCII
without spaces; an empty one is an error at the start.

- A request carries its key as `x-api-key: KEY` (Anthropic clients) or
  `Authorization: Bearer KEY` (OpenAI and MCP clients).
- Without a valid one it gets a 401 of the type `authentication_error`
  (`error.code` `invalid_api_key`), and the server logs the route and the
  client's address. It is neither recorded by `--record-requests` nor parsed.
- `GET /health`, `GET /.well-known/opencode` and a browser's preflight (`OPTIONS`) need no key.
  The second one tells the model's name, its context and its abilities.
- `qcli --mcp-stdio [URL] --api-key KEY` sends the key to such a server.
- Keys go over the network in clear text, as everything else does, and stand
  in the server's command line, where other programs of the machine can read
  them.

## Endpoints

| Route | Description |
|---|---|
| `POST /v1/messages` | Anthropic Messages API with `model`, `messages`, `system`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stream`, `stop_sequences`, `tools`, `tool_choice`, `thinking`. Streamed as `message_start`, `content_block_start`, `content_block_delta` (`text_delta` / `input_json_delta`), `content_block_stop`, `message_delta`, `message_stop`. |
| `POST /v1/messages/count_tokens` | `{"input_tokens": N}` for the prompt the request would render, tools included. Image blocks are not encoded for the count: an image adds none of its tokens. |
| `POST /v1/chat/completions` (also `/chat/completions`) | OpenAI Chat Completions as llama-server serves it, streamed or whole, with `tools` / `tool_calls` / `tool` messages, `image_url` parts (`data:` URLs), `stream_options.include_usage` (with `cached_tokens`), `stop`. Without `max_tokens` it generates until the context is full. |
| `GET /v1/models` (also `/models`) | The model id plus llama-server's `meta` (`n_ctx`, `n_ctx_train`, …). The id is the model's name: `Qwen4-35B-A3B` or `Qwen3.8-Flash-Next` (`arch = qwen4`, by the checkpoint's `model_type`), `Qwen3.8-27B` (`arch = qwen35`), `Muse-Glimmer-1.5-30B` (`arch = muse`), `Loyal-6GB` (its GGUF). `/props` and a response to a request that names no model carry the same id. A server of an image model alone lists that model's id (`qwen-image-2.1-turbo`, `minimax-h3-image`), one of music alone `ace-music-v1-flash`, one of OCR alone `glm-ocr`, one of speech alone `cohere-transcribe-2.0`. |
| `GET /props` | `default_generation_settings.n_ctx`, `modalities.vision`, `chat_template_caps`. |
| `GET /health` | `{"status":"ok"}` |
| `GET /.well-known/opencode` | OpenCode's configuration for the loaded model (`opencode auth login URL`), see "Clients". |
| `POST /mcp` | MCP (Streamable HTTP) with the image tools `generate_image` / `edit_image`, with `--image-model` or an image model as the first argument ([image.md](image.md)), and `generate_music`, with `--music-model` or a `music.card` as the first argument ([music.md](music.md)), and `read_images`, with `--ocr-model` (and `--layout-model` for whole pages) or a GLM-OCR checkpoint as the first argument ([ocr.md](ocr.md)), and `transcribe_audio`, with `--asr-model` or a Cohere Transcribe 2 checkpoint as the first argument ([speech.md](speech.md)). |
| `POST /v1/images/generations`, `POST /v1/images/edits` (also without `/v1`) | OpenAI Images API, under the same conditions as the image tools. |
| `POST /v1/audio/transcriptions` (also `/audio/transcriptions`) | OpenAI's transcriptions of WAV and FLAC files, and with ffmpeg of other sound files and videos, as `json`, `text`, `srt`, `vtt` or `verbose_json`, under the same conditions as `transcribe_audio` ([speech.md](speech.md) "Server"). |

Both APIs translate into one internal request and share the prompt
rendering, the tool format and the prefix cache, so a request through one
API can reuse the cached state of the other.

A prompt that leaves no room for one token in the context is refused (400)
with Anthropic's message (`prompt is too long: N tokens > M maximum`) and
OpenAI's `error.code` `context_length_exceeded`, which clients recognize as a
context overflow. Generation stops at the end of the context.

**Images.** A `content` array may carry Anthropic `image` blocks (base64) or
`data:image/...;base64,...` URLs, in a message or inside a tool result. That covers a
`tool_result`'s content, or an OpenAI `tool` message's `image_url` part (an
agent's `read_file` on a picture). An image inside a tool result goes inside
the `<tool_response>` (Muse-Glimmer: `<tool_output>`), as the chat template renders it. The engine needs
`vision` in its `model.card`; without it an image is a 400, not silently
dropped. Remote `http(s)` URLs
are refused, because the server does not fetch.

## Tool use

The API side is JSON (`tools`, `tool_use`, `tool_result`). The model side is
its chat template, where **a call is XML-style text, not JSON**:

```
<tool_call>
<function=Bash>
<parameter=command>
ls /tmp
</parameter>
</function>
</tool_call>
```

Tool definitions go into the system turn as OpenAI-shaped
`{"type":"function","function":{…}}` JSON. Tool results come back as user
turns wrapped in `<tool_response>`, and past assistant turns carry an empty
`<think>` block. Each chat family's renderer reproduces its checkpoint's own
format byte for byte: Qwen3.8's against its Jinja template
(`crates/tokenizer/tests/data/chat_template.jinja`, copied verbatim, rendered
by Jinja2), Qwen4's segments and token ids against the checkpoint's own
encoder (`qwen4_chat.json`), Muse-Glimmer's text and token ids against its
template (`muse_chat.json`, and whole requests in
`crates/server/tests/data/muse_requests.json`).

**Muse-Glimmer** writes a reply as messages to named recipients. Those to
`self` are the reasoning, those to `commentary` (what it tells the user while it
works) and to `user` are the text, with a blank line between two of them, and
any other recipient is a function:

```
<|start|>assistant to=Bash<|message|><atem:function_calls>
<atem:invoke name="Bash">
<atem:parameter name="command">ls /tmp</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|>
```

The control tokens between the messages are told apart by their ids, so text
that spells one is text. A streamed Messages reply has its blocks in the order
of the messages, and when they come back in that order the next prompt has them
as the model wrote them. A call to `GROUP.NAME` is one to `NAME` when only that is
declared. The system turn states the date, so the first request of a new day
misses the prefix cache. Results go back as turns of the function (`tool NAME`), wrapped in
`<tool_output name="NAME">`. More on the model: [muse.md](muse.md).

- **Argument types come from the schema.** The text format carries no types,
  so `<parameter=n>123</parameter>` is a string for a parameter declared
  `string` and a number for one declared `integer`. Undeclared parameters are
  parsed as JSON, and kept as text when that fails.
- **`tool_choice` is enforced structurally.** `any` seeds the assistant turn
  with `<tool_call>`, and `tool` also seeds `<function=NAME>`, so the call is
  the only continuation the format allows. `none` drops the tool preamble.
  With Muse-Glimmer, `tool` (and `any` with a single tool) opens the message to
  that function and the call, and `any` among several a call whose name is left
  to the model.
- **Special tokens follow the tokenizer's token types.** `<tool_call>`, `<think>`
  and similar are USER_DEFINED tokens. BPE must not split them, and they are
  not hidden from the output. Only CONTROL tokens are hidden.
  `qcli MODEL --tokenize TEXT` shows the ids.
- **No repetition penalty by default**, because the call format repeats
  tokens by construction.
- Tools declared by `type` without an `input_schema` (server-side tools such
  as `web_search`) are skipped.

`QWEN_SERVER_DEBUG=1` prints the exact prompt and the raw completion of every
request. Look at it first when a tool call does not come back.

## Thinking

- **Off by default on `/v1/messages`.** `"thinking": {"type": "enabled" |
  "adaptive", "budget_tokens": N}` turns it on (the budget is enforced), and so does
  a `reasoning_effort`. `output_config.effort` (`low` / `medium` / `high` / `max`) only sets the
  effort of a request that thinks. `thinking` blocks are streamed and replayed.
- **On by default on `/v1/chat/completions`**, as in llama-server, unless the
  request says otherwise (`chat_template_kwargs.enable_thinking`,
  `reasoning_effort`). Zed's llama.cpp provider sends no switch.
- **Efforts** that a model does not have run as its nearest one; an unknown name is a 400:

  | Model | Its efforts | Also taken |
  |---|---|---|
  | Qwen3.8-27B, Flash-Next, Loyal-6GB | `low`, `medium`, `xhigh` | `high` and `max` as `xhigh` |
  | Qwen4-35B-A3B | `off`, `low`, `high`, `xhigh` | `none` as `off`, `minimal` as `low`, `medium` as `high`, `max` as `xhigh` |
  | Muse-Glimmer | `off`, `low`, `medium`, `high`, `xhigh` | `none` as `off`, `minimal` as `low`, `max` as `xhigh` |

  On `/v1/chat/completions` a `reasoning_effort` of `none` turns thinking off for every model.
- The request's effort is announced in the prompt's first turn, so another
  effort misses the prefix cache. (Muse-Glimmer has it behind the system text and
  the tools, so these are read again only at the first change.)
- **Muse-Glimmer** has no switch for thinking off in its format (`xhigh` is its default). When a
  request turns thinking off, the effort is `low` and the prompt opens the reply to the user. With
  tools the model names the recipient itself, so that it can call one; what it
  still thinks is left out of the reply, but counts as output. When a budget is
  spent, the model names the next recipient, or answers if it has no tools or
  thinks again.
- `--serve --think LEVEL` sets the default of both APIs, and `--think off` turns
  it off everywhere.

## Sampling

Sampling is seeded per request. A non-standard `seed` field reproduces a run.

Requests that leave `temperature`, `top_p` or `top_k` out get the profile's
values for their thinking mode and prompt length. The built-in values are
the model cards' sets. Thinking uses 1.0 / 0.95 / 20, and non-thinking uses 0.7 / 0.8 / 20
with presence penalty 1.5. Muse-Glimmer uses 1.0 / 0.95 / 64 for both. `temperature: 0` gets no penalties it does not
ask for. `min_p`, `presence_penalty`, `frequency_penalty` and
`repetition_penalty` are accepted too and apply to the generated tokens
only. See "Profiles" in the README.

**Client field overrides.** `--client-ignore PREFIX=FIELD[,FIELD...]`
(repeatable) drops those top-level request fields from clients whose
`User-Agent` starts with `PREFIX` (`*` = every client), so the profile's
values apply instead. The default is `*=temperature` because clients send fixed
values (Zed sends `temperature: 1.0` on every request, also with thinking
off), so every client's temperature is replaced by the profile's for the
request's mode, and a request cannot ask for greedy decoding. Giving the
flag replaces the default, and `--client-ignore off` disables it.

**Streaming in chunks.** A streamed reply's text and reasoning go out at
most once per `--stream-ms N` milliseconds (default 500), each delta
carrying everything generated since the last one. The first delta goes out
at once, and a switch from reasoning to text and the end of the reply
flush what is pending. `--stream-ms 0` sends one delta per token.

**Coupled sampling.** On a drafting engine the profile can turn on
coupled sampling (`QWEN_FLASH_COUPLED`). It has the same distribution, drawn with noise fixed by seed and
position, which the MTP head's drafts share.

## Prefix cache

One cache serves every engine (`crates/prefixcache`). A request restores the
longest kept state that is a proper prefix of its prompt and prefills only
the rest. The state stays in the cache, so an edited message or a retried
turn restores from it again. Each request logs `prefix cache: reused N of M
prompt tokens`.

- **Checkpoints** are taken at the prompt's last turn, at shared prefixes
  (the tool preamble, a system turn of 1024 or more tokens), where a prompt
  branches off a cached one, and every `QWEN_CACHE_INTERVAL` tokens (default
  about 2.5 s of prefill as a power of two: 16384 on Qwen4), so an edit inside a long
  prompt replays at most to the next checkpoint.
- **Pages.** The KV is kept in pages of 256 positions, and a page equal to
  the corresponding page of another state is stored once. A conversation's
  checkpoints therefore cost one recurrent state each (Flash-Next ~113 MB,
  Qwen4 ~66 MB, the 27B ~160 MB) plus the KV once. Muse-Glimmer has no recurrent
  state but the last 2047 positions of its layers with a window, two or three chunks of
  21 MB that states share. A state is charged for the
  positions it holds, not for `--ctx`.
- **Budget and eviction.** `--prompt-cache-mb` sets the budget (default 32768, `0`
  disables it). Eviction is by cost, not LRU. The state whose loss costs the
  least prefill time per freed byte goes first (weighted by recency, hits
  and sharing).
- **On disk.** `--prompt-cache-dir DIR` (budget `--prompt-cache-disk-mb`,
  default the RAM budget) writes the shared prefixes, so a restarted server
  skips them. With `--prompt-cache-spill` every state evicted from RAM goes
  to disk too and is read back when that is faster than the prefill. Writes
  are limited for flash wear. A write must save enough prefill per GB,
  within a daily budget. On Qwen4 no state reaches the default of 30 s per GB
  (`QWEN_CACHE_WEAR_S_PER_GB`), so nothing is written. A restored state is
  bit-exact.
- **Images** are part of the key (a hash of their pixels replaces the
  placeholder ids), so an image inside a reused prefix is not encoded again.
- **Concurrent requests** on one prefix both restore it. A request that would
  extend a state while another request is still storing it waits for that
  request.

The card engines use the same cache (`snapshot` / `restore` of their state),
together with speculative decoding from their drafters and context drafts,
also from earlier responses. Two more mechanisms apply to them:

- **Live continuation** (`QWEN_ENGINE_LIVE`, default on). The engine keeps
  its state after a request, and the server remembers which tokens it holds
  (the prompt plus the reply). A request whose prompt extends them continues
  that state directly, with no reset, no restore and no second prefill of
  the reply, so an agent's next turn prefills only the tool result. Anything
  else (another conversation, an edited message, images, a failure) goes
  through the prefix cache.
- **Piece-aware checkpoints.** An engine that prefills in fixed pieces
  (Flash-Next uses 4096 tokens, each with a fixed cost) drops an interval
  checkpoint that would split a follow-up's feed into one more piece.

## Clients

**Zed**, either provider:

- Anthropic-compatible (`language_models.anthropic_compatible`, settings in
  the README) supports everything, including the thinking toggle and the effort
  selector (the model entry needs `"mode": {"type": "adaptive"}`). The model
  name is `"Qwen3.8"` on every engine (the server does not check the
  request's `model`). Changing the effort moves an instruction at the start
  of the system turn, so the first request after a change misses the prefix
  cache.
- llama.cpp uses the API URL `http://localhost:8080`. Zed reads the context window
  from `/props`, so start the server with `--ctx`. There is no thinking
  toggle, so the server's default applies.
- For image, music, OCR and speech tools, use `"context_servers": {"qwen-image": {"url":
  "http://localhost:8080/mcp"}}` with `"context_server_timeout": 600` (Zed's
  default of 60 s cancels long jobs, and 600 is its maximum). Zed declares
  no MCP roots, so start the server with `--image-out-dir DIR` (a directory
  that holds the projects). Otherwise every `output_path` is refused.

With `--api-key`, both providers take the key in Zed's settings, and the
context server needs `"headers": {"Authorization": "Bearer KEY"}` beside its
`url`.

`/v1/models` carries no `status` field on purpose. That field tells Zed it is
talking to a multi-model router, which would make Zed poll routes this
server does not have.

**Claude Code** posts to `/v1/messages?beta=true`, and the query is ignored. It
rejects unknown model ids before sending, so set `ANTHROPIC_MODEL` to an id
it knows (the server ignores the field). See the README for the full set of
variables. Its first turn is a ~30k-token prompt, and with `--prompt-cache-dir`
that prefill is paid once per machine.

**OpenCode** reads `GET /.well-known/opencode` at `opencode auth login URL`
and on every start: `auth` (the command whose output it keeps as the
credential, here `opencode --version`, and the variable it puts it in) and
`config`, merged into its global configuration. That has the provider
`qwen-rs` for the Anthropic API at the address in the request's `Host`
header (without one, the address the connection reached), the loaded model with `--ctx` as its context limit, vision when the
engine has it, the template's efforts as variants (Anthropic's `effort`,
`max` for `xhigh`, with a thinking budget; three of them, for Muse-Glimmer four), and the MCP server `qwen-image`
when image generation is served (else `ace-music` with music, `glm-ocr` with OCR, `cohere-transcribe` with speech alone). OpenCode compacts a conversation on the
overflow 400 and goes on.

OpenCode reads the document without credentials and runs `auth`'s command
without input, so neither can hand over a key. With `--api-key` the
configuration therefore takes the key from the variable `QWEN_RS_API_KEY` of
OpenCode's environment, for the provider and for the MCP server, and the login's
credential goes to `QWEN_RS_LOGIN`, which nothing reads. OpenCode keeps the
credential's variable from the login, so log in again after starting to use
keys: the older login would replace the key.

OpenCode works with either API. Its `@ai-sdk/anthropic` package (with
`baseURL` `http://127.0.0.1:8080/v1`) posts to `/v1/messages`. It sends no
`thinking` unless a model variant sets one, so thinking stays off, and a
variant's `thinking` and `effort` arrive as `thinking.budget_tokens` and
`output_config.effort`. Its `@ai-sdk/openai-compatible` package posts to
`/v1/chat/completions` with no thinking switch, so thinking is on there. Both
packages send `max_tokens` (32000 with an output limit of 32768) and no
`temperature`. See the README for the configuration.

## Concurrency

The engines run one request at a time, and a second request waits.

An image, music, OCR or speech job holds every device. Chat requests wait while it runs, and it
waits for running chat requests.

Every SSE response closes its connection (`Connection: close`), so a client
never reuses a streamed connection for another request.

## Measuring a server

- `--progress` (or `QWEN_PROGRESS=1`) draws a progress bar on stderr for each
  request's prefill.
- `QWEN_NPU_TIMING=1` (card engines) prints per request a timeline (body,
  parse and render, lock wait, prefill, first token, and decode split into
  host, drafts, accept and verify), a drafts line (verified and accepted per
  source) and the `[eff]` / `[pool]` lines (CPU time, energy, time per call
  site).
- `--record-requests DIR` saves every POST request.
  `cargo run --release -p server --example replay -- DIR [HOST:PORT]` posts
  them again and prints each one's time to first content and total time.
