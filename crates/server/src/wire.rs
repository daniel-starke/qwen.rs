//! Writing responses: HTTP replies and errors, server-sent events, and the
//! [`Wire`] a reply's events go through (Anthropic Messages here, Chat
//! Completions in `openai.rs`).

use crate::*;

pub(crate) static MSG_CTR: AtomicU64 = AtomicU64::new(0);

pub(crate) fn new_id() -> String {
	let c = MSG_CTR.fetch_add(1, Ordering::Relaxed);
	let t = std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map(|d| d.as_nanos() as u64)
		.unwrap_or(0);
	format!("msg_{:016x}{:016x}", t ^ 0x9e37_79b9_7f4a_7c15, c)
}

pub(crate) fn respond_json(
	w: &mut dyn Write,
	code: u16,
	text: &str,
	body: &str,
) -> std::io::Result<()> {
	let resp = format!(
		"HTTP/1.1 {code} {text}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
		body.len(),
		body
	);
	w.write_all(resp.as_bytes())?;
	w.flush()
}

pub(crate) fn write_error(w: &mut dyn Write, code: u16, msg: &str) -> std::io::Result<()> {
	write_error_coded(w, code, msg, None)
}

/// [`write_error`] with an OpenAI-style `error.code`, which Anthropic clients
/// ignore.
pub(crate) fn write_error_coded(
	w: &mut dyn Write,
	code: u16,
	msg: &str,
	err_code: Option<&str>,
) -> std::io::Result<()> {
	let body = format!(
		"{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":{}{}}}}}",
		jstr(msg),
		err_code.map_or(String::new(), |c| format!(",\"code\":{}", jstr(c)))
	);
	let text = if code == 404 {
		"Not Found"
	} else {
		"Bad Request"
	};
	respond_json(w, code, text, &body)
}

/// 401 for a request without a valid API key: Anthropic's error type, OpenAI's
/// `error.code`.
pub(crate) fn write_unauthorized(w: &mut dyn Write) -> std::io::Result<()> {
	let body = "{\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":\"missing or invalid API key (x-api-key: KEY or Authorization: Bearer KEY)\",\"code\":\"invalid_api_key\"}}";
	let resp = format!(
		"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nWWW-Authenticate: Bearer\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
		body.len()
	);
	w.write_all(resp.as_bytes())?;
	w.flush()
}

/// The head of every SSE response. Like every other response it says
/// `Connection: close`: the server answers one request per connection, and
/// a stream's handler keeps the socket open after the last chunk (the
/// prefix cache stores the request's state on `Drop`). Advertised as
/// keep-alive, a pooling client (Zed) sent its next request (the MCP tool
/// call right after `message_stop`) into that socket and got a connection
/// reset, which ends Zed's MCP session for good ("server shut down").
pub(crate) const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n";

pub(crate) fn sse_begin(w: &mut dyn Write) -> std::io::Result<()> {
	w.write_all(SSE_HEAD)?;
	w.flush()
}

pub(crate) fn sse_chunk(w: &mut dyn Write, text: &str) -> std::io::Result<()> {
	let chunk = format!("{:x}\r\n{}\r\n", text.len(), text);
	w.write_all(chunk.as_bytes())?;
	w.flush()
}

pub(crate) fn sse_end(w: &mut dyn Write) -> std::io::Result<()> {
	w.write_all(b"0\r\n\r\n")?;
	w.flush()
}

/// Why generation ended, in neither API's vocabulary.
#[derive(Clone, Copy, PartialEq, Debug)]
#[allow(clippy::enum_variant_names)] // the APIs' stop reasons
pub(crate) enum Stop {
	EndTurn,
	MaxTokens,
	StopSequence,
	ToolUse,
}

/// Token counts of one request.
pub(crate) struct Usage {
	pub input: usize,
	pub output: usize,
	/// Prompt tokens the prefix cache supplied instead of a prefill.
	pub cached: usize,
}

/// The response side of one API: how the start of a generation, its visible
/// text as it streams, and its end are written. Everything between - prompt,
/// prefill, sampling, tool-call parsing - is the same for every API, so
/// `generate` owns it and a `Wire` only formats.
pub(crate) trait Wire {
	/// Before the first token; the prompt is known, nothing has been generated.
	fn start(&mut self, w: &mut dyn Write, input_tokens: usize) -> std::io::Result<()>;
	/// A run of visible text (never empty).
	fn text(&mut self, w: &mut dyn Write, text: &str) -> std::io::Result<()>;
	/// A run of the reply's reasoning (never empty; only when the request
	/// asked for thinking).
	fn thinking(&mut self, w: &mut dyn Write, text: &str) -> std::io::Result<()>;
	/// The end: `full` is all the visible text, `thinking` all the reasoning,
	/// `calls` the parsed tool calls.
	fn finish(
		&mut self,
		w: &mut dyn Write,
		full: &str,
		thinking: &str,
		calls: &[tools::ParsedCall],
		stop: Stop,
		usage: &Usage,
	) -> std::io::Result<()>;
}

/// What a `thinking` block's `signature` says. Anthropic's is an encrypted
/// copy of the reasoning that clients send back unchanged; this server reads
/// the plain `thinking` text it is sent back with instead, so the signature
/// only has to be present (clients and SDKs expect the field).
pub(crate) const THINKING_SIGNATURE: &str = "qwen.rs";

/// Anthropic Messages API (`POST /v1/messages`).
pub(crate) struct AnthropicWire {
	pub(crate) stream: bool,
	pub(crate) id: String,
	pub(crate) model: String,
	/// The streamed content block that is open (`"thinking"` or `"text"`),
	/// at index `index`. A block is opened on its first character rather than
	/// up front: a turn that is nothing but a tool call should not carry an
	/// empty text block ahead of it.
	pub(crate) open: Option<&'static str>,
	/// The open block's index, or the next block's when none is open.
	pub(crate) index: usize,
}

impl AnthropicWire {
	/// Close the open block, if any; a thinking block gets its signature
	/// first, as Anthropic's do.
	fn close(&mut self, w: &mut dyn Write) -> std::io::Result<()> {
		let Some(kind) = self.open.take() else {
			return Ok(());
		};
		let i = self.index;
		if kind == "thinking" {
			let d = format!(
				"{{\"type\":\"content_block_delta\",\"index\":{i},\"delta\":{{\"type\":\"signature_delta\",\"signature\":{}}}}}",
				jstr(THINKING_SIGNATURE)
			);
			sse_chunk(
				w,
				&format!("event: content_block_delta\r\ndata: {d}\r\n\r\n"),
			)?;
		}
		sse_chunk(
			w,
			&format!(
				"event: content_block_stop\r\ndata: {{\"type\":\"content_block_stop\",\"index\":{i}}}\r\n\r\n"
			),
		)?;
		self.index += 1;
		Ok(())
	}

	/// A delta of block kind `kind` (`"thinking"` / `"text"`), opening the
	/// block (and closing another kind's) when needed.
	fn delta(&mut self, w: &mut dyn Write, kind: &'static str, text: &str) -> std::io::Result<()> {
		let mut text = text;
		if self.open != Some(kind) {
			self.close(w)?;
			// (what parts two messages of a kind is not the start of a block)
			if self.index > 0 {
				text = text.strip_prefix(GAP).unwrap_or(text);
			}
			let block = if kind == "thinking" {
				"{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}"
			} else {
				"{\"type\":\"text\",\"text\":\"\"}"
			};
			sse_chunk(
				w,
				&format!(
					"event: content_block_start\r\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{block}}}\r\n\r\n",
					self.index
				),
			)?;
			self.open = Some(kind);
		}
		let (ty, field) = if kind == "thinking" {
			("thinking_delta", "thinking")
		} else {
			("text_delta", "text")
		};
		let delta = format!(
			"{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"{ty}\",\"{field}\":{}}}}}",
			self.index,
			jstr(text)
		);
		sse_chunk(
			w,
			&format!("event: content_block_delta\r\ndata: {delta}\r\n\r\n"),
		)
	}
}

impl Wire for AnthropicWire {
	fn start(&mut self, w: &mut dyn Write, input_tokens: usize) -> std::io::Result<()> {
		if !self.stream {
			return Ok(());
		}
		sse_begin(w)?;
		let msg = format!(
			"{{\"type\":\"message_start\",\"message\":{{\"id\":{id},\"type\":\"message\",\"role\":\"assistant\",\"model\":{mn},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{it},\"output_tokens\":0}}}}}}",
			id = jstr(&self.id),
			mn = jstr(&self.model),
			it = input_tokens
		);
		sse_chunk(w, &format!("event: message_start\r\ndata: {msg}\r\n\r\n"))
	}

	fn text(&mut self, w: &mut dyn Write, text: &str) -> std::io::Result<()> {
		if self.stream {
			self.delta(w, "text", text)?;
		}
		Ok(())
	}

	fn thinking(&mut self, w: &mut dyn Write, text: &str) -> std::io::Result<()> {
		if self.stream {
			self.delta(w, "thinking", text)?;
		}
		Ok(())
	}

	fn finish(
		&mut self,
		w: &mut dyn Write,
		full: &str,
		thinking: &str,
		calls: &[tools::ParsedCall],
		stop: Stop,
		usage: &Usage,
	) -> std::io::Result<()> {
		let stop_reason = match stop {
			Stop::EndTurn => "end_turn",
			Stop::MaxTokens => "max_tokens",
			Stop::StopSequence => "stop_sequence",
			Stop::ToolUse => "tool_use",
		};
		let output_tokens = usage.output;
		if self.stream {
			self.close(w)?;
			let mut index = self.index;
			for (n, c) in calls.iter().enumerate() {
				let tid = tools::new_tool_id(n);
				// `input` starts empty and arrives as `input_json_delta`. The whole
				// object goes in one delta: it is only known once the closing tag
				// has been parsed, so there is nothing to stream incrementally and
				// pretending otherwise would just be smaller lies.
				let start = format!(
					"{{\"type\":\"content_block_start\",\"index\":{index},\"content_block\":{{\"type\":\"tool_use\",\"id\":{id},\"name\":{name},\"input\":{{}}}}}}",
					id = jstr(&tid),
					name = jstr(&c.name),
				);
				sse_chunk(
					w,
					&format!("event: content_block_start\r\ndata: {start}\r\n\r\n"),
				)?;
				let delta = format!(
					"{{\"type\":\"content_block_delta\",\"index\":{index},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{pj}}}}}",
					pj = jstr(&c.input_json()),
				);
				sse_chunk(
					w,
					&format!("event: content_block_delta\r\ndata: {delta}\r\n\r\n"),
				)?;
				sse_chunk(
					w,
					&format!(
						"event: content_block_stop\r\ndata: {{\"type\":\"content_block_stop\",\"index\":{index}}}\r\n\r\n"
					),
				)?;
				index += 1;
			}
			let md = format!(
				"{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{sr},\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{ot}}}}}",
				sr = jstr(stop_reason),
				ot = output_tokens
			);
			sse_chunk(w, &format!("event: message_delta\r\ndata: {md}\r\n\r\n"))?;
			sse_chunk(
				w,
				&format!(
					"event: message_stop\r\ndata: {}\r\n\r\n",
					"{\"type\":\"message_stop\"}"
				),
			)?;
			sse_end(w)?;
		} else {
			let mut blocks: Vec<String> = Vec::new();
			if !thinking.is_empty() {
				blocks.push(format!(
					"{{\"type\":\"thinking\",\"thinking\":{},\"signature\":{}}}",
					jstr(thinking),
					jstr(THINKING_SIGNATURE)
				));
			}
			if !full.is_empty() || (calls.is_empty() && thinking.is_empty()) {
				// An empty `content` array is not a valid message, so a turn that
				// produced nothing at all still gets one empty text block.
				blocks.push(format!("{{\"type\":\"text\",\"text\":{}}}", jstr(full)));
			}
			for (n, c) in calls.iter().enumerate() {
				blocks.push(tools::tool_use_block(&tools::new_tool_id(n), c));
			}
			let body = format!(
				"{{\"id\":{id},\"type\":\"message\",\"role\":\"assistant\",\"model\":{mn},\"content\":[{ct}],\"stop_reason\":{sr},\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{it},\"output_tokens\":{ot}}}}}",
				id = jstr(&self.id),
				mn = jstr(&self.model),
				ct = blocks.join(","),
				sr = jstr(stop_reason),
				it = usage.input,
				ot = output_tokens
			);
			respond_json(w, 200, "OK", &body)?;
		}
		Ok(())
	}
}
