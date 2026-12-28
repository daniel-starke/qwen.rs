//! From a request to a prompt: the Messages content and turns, the chat
//! family's render, image placeholder runs, encoding, and the turn cuts the
//! prefix cache shares.

use crate::*;

/// Extract plain text from an Anthropic `content` value (string or blocks).
pub(crate) fn text_of(v: Option<&Json>) -> Option<String> {
	let v = v?;
	match v {
		Json::Str(s) => Some(s.clone()),
		Json::Arr(a) => {
			let mut out = String::new();
			for item in a {
				if let Json::Obj(o) = item {
					if let Some(txt) = o
						.iter()
						.find(|(k, _)| k == "text")
						.and_then(|(_, vv)| vv.as_str())
					{
						out.push_str(txt);
					}
				}
			}
			if out.is_empty() {
				None
			} else {
				Some(out)
			}
		}
		_ => None,
	}
}

/// One piece of a message's content, in order.
pub(crate) enum Block {
	Text(String),
	/// Decoded pixels of an `image` block.
	Image(imgio::Image),
	/// An `assistant` turn's `tool_use` block, replayed back into the prompt.
	ToolUse {
		id: Option<String>,
		name: String,
		input: Json,
	},
	/// A `user` turn's `tool_result` block: its text and image parts, in
	/// order, the id of its call and the function's name, if the client says it.
	/// No format renders the id: Qwen3.8 matches results to calls by position,
	/// Qwen4's are sorted by it, Muse-Glimmer's have the name of the call.
	ToolResult {
		id: Option<String>,
		name: Option<String>,
		content: Vec<Block>,
	},
	/// An `assistant` turn's `thinking` block, replayed into its `<think>`.
	/// (`redacted_thinking` has no text to replay and is skipped.)
	Thinking(String),
}

/// Decode base64, ignoring whitespace. Anthropic image blocks carry the bytes
/// as `source.data`, so this is the only place the server needs it.
pub(crate) fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
	let mut out = Vec::with_capacity(s.len() / 4 * 3);
	let mut acc = 0u32;
	let mut nbits = 0u32;
	for c in s.bytes() {
		let v = match c {
			b'A'..=b'Z' => c - b'A',
			b'a'..=b'z' => c - b'a' + 26,
			b'0'..=b'9' => c - b'0' + 52,
			b'+' => 62,
			b'/' => 63,
			b'=' => break,
			b' ' | b'\n' | b'\r' | b'\t' => continue,
			_ => return Err(format!("invalid base64 character {:?}", c as char)),
		} as u32;
		acc = (acc << 6) | v;
		nbits += 6;
		if nbits >= 8 {
			nbits -= 8;
			out.push((acc >> nbits) as u8);
		}
	}
	Ok(out)
}

/// Split an Anthropic `content` value into ordered text and image blocks.
///
/// Accepts `{"type":"image","source":{"type":"base64","data":"..."}}` and the
/// `data:image/png;base64,...` URL form, because clients send both.
pub(crate) fn blocks_of(v: Option<&Json>) -> Result<Vec<Block>, String> {
	let v = match v {
		Some(v) => v,
		None => return Ok(Vec::new()),
	};
	match v {
		Json::Str(s) => Ok(vec![Block::Text(s.clone())]),
		Json::Arr(a) => {
			let mut out = Vec::new();
			for item in a {
				let o = match item {
					Json::Obj(o) => o,
					_ => continue,
				};
				let ty = o
					.iter()
					.find(|(k, _)| k == "type")
					.and_then(|(_, v)| v.as_str());
				match ty {
					Some("image") => {
						let src = o
							.iter()
							.find(|(k, _)| k == "source")
							.map(|(_, v)| v)
							.ok_or("image block has no source")?;
						let data = src
							.get("data")
							.and_then(|v| v.as_str())
							.or_else(|| src.get("url").and_then(|v| v.as_str()))
							.ok_or("image source has neither data nor url")?;
						// Strip a data: URL prefix if present.
						let b64 = match data.find("base64,") {
							Some(i) => &data[i + 7..],
							None => data,
						};
						if b64.starts_with("http://") || b64.starts_with("https://") {
							return Err(
								"image source url must be a data: URL; this server does not fetch remote images"
									.to_string(),
							);
						}
						let bytes = base64_decode(b64)?;
						out.push(Block::Image(imgio::decode(&bytes)?));
					}
					Some("tool_use") => {
						let name = o
							.iter()
							.find(|(k, _)| k == "name")
							.and_then(|(_, v)| v.as_str())
							.ok_or("tool_use block has no name")?
							.to_string();
						let input = o
							.iter()
							.find(|(k, _)| k == "input")
							.map(|(_, v)| v.clone())
							.unwrap_or(Json::Obj(Vec::new()));
						let id = item.get("id").and_then(|v| v.as_str());
						out.push(Block::ToolUse {
							id: id.map(str::to_string),
							name,
							input,
						});
					}
					Some("tool_result") => {
						// `content` is a string, or blocks of its own: text and
						// images (an agent reading a PNG), rendered in order
						// inside the `<tool_response>` as the template does.
						let c = o.iter().find(|(k, _)| k == "content").map(|(_, v)| v);
						let mut parts: Vec<Block> = blocks_of(c)?
							.into_iter()
							.filter(|b| matches!(b, Block::Text(_) | Block::Image(_)))
							.collect();
						let is_error = o
							.iter()
							.find(|(k, _)| k == "is_error")
							.and_then(|(_, v)| v.as_bool())
							.unwrap_or(false);
						// The model has no error channel in `<tool_response>`,
						// so say it in words. Without this a failed tool reads
						// exactly like a successful one whose output happened to
						// be a stack trace.
						if is_error {
							const ERROR: &str = "Error: ";
							match parts.first_mut() {
								Some(Block::Text(t)) => t.insert_str(0, ERROR),
								_ => parts.insert(0, Block::Text(ERROR.to_string())),
							}
						}
						let text = |k: &str| item.get(k).and_then(|v| v.as_str());
						out.push(Block::ToolResult {
							id: text("tool_use_id").map(str::to_string),
							name: text("name").map(str::to_string),
							content: parts,
						});
					}
					Some("thinking") => {
						if let Some(t) = o
							.iter()
							.find(|(k, _)| k == "thinking")
							.and_then(|(_, v)| v.as_str())
						{
							out.push(Block::Thinking(t.to_string()));
						}
					}
					Some("redacted_thinking") => {}
					_ => {
						if let Some(t) = o
							.iter()
							.find(|(k, _)| k == "text")
							.and_then(|(_, v)| v.as_str())
						{
							out.push(Block::Text(t.to_string()));
						}
					}
				}
			}
			Ok(out)
		}
		_ => Ok(Vec::new()),
	}
}

/// Where a prompt's own checkpoint goes: its last turn opening, just before
/// the assistant header; everything before it re-renders byte-identically
/// next turn, the reply after it need not (tool calls re-serialized, thinking
/// stripped), and a recurrent state cannot be cut back to a divergence.
pub(crate) fn turn_cut(tok: &Tokenizer, f: &Format, ids: &[u32]) -> usize {
	tok.token_id(f.turn_open)
		.and_then(|t| ids.iter().rposition(|&x| x == t))
		.unwrap_or(0)
}

/// Where the turns of `ids` start: at their [`Format::turn_open`].
pub(crate) fn turn_starts<'a>(
	tok: &Tokenizer,
	f: &Format,
	ids: &'a [u32],
) -> impl Iterator<Item = usize> + 'a {
	let t = tok.token_id(f.turn_open);
	(0..ids.len()).filter(move |&i| Some(ids[i]) == t)
}

/// The fused GPU layer (`QWEN_GPU_LAYER`) keeps its own KV and SSM state in
/// VRAM, outside `RunState`, so a state restored from the cache would attend
/// over whichever conversation ran last. It is off by default; with it on the
/// cache stays out of the way.
/// Token positions, ascending, where `ids` ends a prefix other conversations
/// are likely to share ([`family::Codec::shared_cuts`]). Only those long
/// enough to be worth a snapshot.
pub(crate) fn shared_cuts(tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize> {
	const MIN_TOKENS: usize = 1024;
	let mut cuts = codec(opening.family).shared_cuts(tok, opening, ids);
	cuts.retain(|&c| c >= MIN_TOKENS);
	cuts
}

/// Qwen3.8's shared prefixes: the tool preamble, and the whole system turn.
pub(crate) fn shared_cuts_qwen38(tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize> {
	let mut cuts = Vec::new();
	let (tool_json, think) = (opening.tools.as_slice(), opening.think);
	if !tool_json.is_empty() {
		// The preamble rendered on its own and compared token by token: the
		// system text that follows it can change how its last characters
		// tokenize, so the common run is where the two states agree, not the
		// rendered length. Memoized, as a client sends the same tools every
		// turn and they are ~30k tokens to encode. The reasoning effort's
		// instruction opens it, so the effort is part of the key.
		type Memo = Option<(Vec<String>, &'static str, Vec<u32>)>;
		static PRE: std::sync::Mutex<Memo> = std::sync::Mutex::new(None);
		let instr = think.instruction();
		let mut g = PRE.lock().unwrap_or_else(|e| e.into_inner());
		if g.as_ref()
			.is_none_or(|(t, i, _)| t.as_slice() != tool_json || *i != instr)
		{
			let pre = encode_prompt(
				tok,
				&QWEN38,
				&Tokenizer::build_prompt_with(&[], tool_json, think, ""),
			);
			*g = Some((tool_json.to_vec(), instr, pre));
		}
		let pre = &g.as_ref().unwrap().2;
		cuts.push(pre.iter().zip(ids).take_while(|(a, b)| a == b).count());
	}
	if opening.has_system || !tool_json.is_empty() {
		// The system turn ends where the second turn begins.
		cuts.extend(turn_starts(tok, &QWEN38, ids).nth(1));
	}
	cuts.sort_unstable();
	cuts.dedup();
	cuts
}

/// Encode a prompt rendered as one text. An image's pad token is a special
/// token only inside an image's placeholder (start + pads + end,
/// [`Format::image`]); anywhere else it is text that names the token (a rules
/// file, a tool description, a quoted error message) and is encoded as its
/// characters. Left special, such a mention counted as a run of its own and
/// the request was refused for having more runs than images.
pub(crate) fn encode_prompt(tok: &Tokenizer, f: &Format, prompt: &str) -> Vec<u32> {
	let ids = tok.encode(prompt);
	let Some(pad) = tok.token_id(f.image.pad) else {
		return ids;
	};
	if !ids.contains(&pad) {
		return ids;
	}
	let (start, end) = (tok.token_id(f.image.start), tok.token_id(f.image.end));
	let plain = tok.encode_plain(f.image.pad);
	let mut out = Vec::with_capacity(ids.len());
	let mut i = 0;
	while i < ids.len() {
		if ids[i] != pad {
			out.push(ids[i]);
			i += 1;
			continue;
		}
		let s = i;
		while i < ids.len() && ids[i] == pad {
			i += 1;
		}
		let placeholder =
			s > 0 && Some(ids[s - 1]) == start && i < ids.len() && Some(ids[i]) == end;
		if placeholder {
			out.extend_from_slice(&ids[s..i]);
		} else {
			for _ in s..i {
				out.extend_from_slice(&plain);
			}
		}
	}
	out
}

/// `(start, len)` of each image's run of pad tokens in `ids`, in prompt
/// order, checked against the grids the placeholders were sized from.
pub(crate) fn image_spans(
	tok: &Tokenizer,
	f: &Format,
	ids: &[u32],
	images: &[(imgio::Image, vision::Grid)],
) -> Result<Vec<(usize, usize)>, String> {
	if images.is_empty() {
		return Ok(Vec::new());
	}
	let pad = tok.token_id(f.image.pad).ok_or_else(|| {
		format!(
			"tokenizer: this model has no {} token, so it cannot take images",
			f.image.pad
		)
	})?;
	let mut spans = Vec::with_capacity(images.len());
	let mut i = 0;
	while i < ids.len() {
		if ids[i] != pad {
			i += 1;
			continue;
		}
		let s = i;
		while i < ids.len() && ids[i] == pad {
			i += 1;
		}
		spans.push((s, i - s));
	}
	if spans.len() != images.len()
		|| spans
			.iter()
			.zip(images)
			.any(|(s, (_, g))| s.1 != g.tokens())
	{
		return Err(format!(
			"prompt: {} images do not match the {} {} runs the prompt encoded to",
			images.len(),
			spans.len(),
			f.image.pad
		));
	}
	Ok(spans)
}

/// A request as the model reads it.
pub(crate) struct Prompt<T> {
	pub(crate) ids: Vec<u32>,
	/// The same as text, for `QWEN_SERVER_DEBUG`.
	pub(crate) text: String,
	/// What the caller kept of the images, in prompt order.
	pub(crate) images: Vec<T>,
	/// The request asked for thinking, and the reply may start with it.
	pub(crate) thinking: bool,
	/// `thinking.budget_tokens`.
	pub(crate) budget: Option<usize>,
	/// What ends the thinking for the model once the budget is spent: the first
	/// time, and if it thinks again.
	pub(crate) think_end: [Vec<u32>; 2],
	/// The reply as far as the prompt has it: within a think block, a header, or
	/// a tool call (a forced `tool_choice`).
	pub(crate) reply: tools::OutputSplitter,
	pub(crate) opening: Opening,
}

/// [`Prompt::think_end`] of a format with think blocks.
pub(crate) fn think_end(tok: &Tokenizer, f: &Format) -> [Vec<u32>; 2] {
	let end = tok.encode_segments(&[Segment::control(f.think_end)]);
	[end.clone(), end]
}

/// Render `req` (Messages shape) in the model's chat family, with the
/// server's thinking default `def`. `on_image` takes
/// an image block and returns the tokens it needs and what to keep of it.
pub(crate) fn render_request<T>(
	tok: &Tokenizer,
	family: chat::Family,
	def: Thinking,
	req: &Json,
	tool_specs: &[tools::ToolSpec],
	on_image: &mut dyn FnMut(imgio::Image) -> Result<(usize, T), String>,
) -> Result<Prompt<T>, String> {
	// `tool_choice: none` means "you may not call these", which is the same
	// prompt as having none at all.
	let choice = tools::choice_from_request(req);
	let offered = match choice {
		tools::Choice::None => &[],
		_ => tool_specs,
	};
	// What the caller keeps of each image, in the order it saw them; the
	// prompt says in which order they stand.
	let mut kept: Vec<Option<T>> = Vec::new();
	let p = codec(family).render(tok, req, def, offered, &choice, &mut |img| {
		let (tokens, x) = on_image(img)?;
		kept.push(Some(x));
		Ok(tokens)
	})?;
	let images = p
		.images
		.iter()
		.map(|&i| kept[i].take().expect("an image stands once in a prompt"))
		.collect();
	Ok(Prompt {
		ids: p.ids,
		text: p.text,
		images,
		thinking: p.thinking,
		budget: p.budget,
		think_end: p.think_end,
		reply: p.reply,
		opening: p.opening,
	})
}

/// Qwen3.8's prompt: the template's text, then its ids.
pub(crate) fn render_qwen38(
	tok: &Tokenizer,
	req: &Json,
	def: Thinking,
	tools: Vec<String>,
	// A forced `tool_choice` is honored by opening the call for the model
	// rather than by asking it to comply; see `tools::forced_prefix`.
	forced: String,
	on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
) -> Result<Prompt<usize>, String> {
	// Image blocks are replaced by their placeholder run, sized from the
	// image's grid; tool blocks become the turns the chat template expects.
	let mut images = Vec::new();
	let turns = turns_from_request(req, &mut |img| {
		images.push(images.len());
		Ok(vision::placeholder(on_image(img)?))
	})?;
	let has_system = turns
		.iter()
		.any(|t| matches!(t, Turn::System(s) if !s.trim().is_empty()));
	let ThinkReq { mut think, budget } = thinking_from_request(req, def)?;
	// A forced call is the reply's first text, so it cannot follow an open
	// think block; Anthropic refuses the combination, this server thinks
	// less instead.
	if !forced.is_empty() {
		think.effort = None;
	}
	let open = format!("{}{forced}", think.open());
	let text = Tokenizer::build_prompt_with(&turns, &tools, think, &open);
	let mut reply = match think.enabled() {
		true => tools::OutputSplitter::thinking(),
		false => tools::OutputSplitter::new(),
	};
	// The opened call is part of the prompt, so the splitter has to see it too or
	// the `<function=` it already contains would never be recognized.
	let _ = reply.push(&forced);
	Ok(Prompt {
		ids: encode_prompt(tok, &QWEN38, &text),
		text,
		images,
		thinking: think.enabled(),
		budget,
		think_end: think_end(tok, &QWEN38),
		reply,
		opening: Opening {
			family: chat::Family::Qwen38,
			system_turns: 1,
			tools,
			think,
			has_system,
		},
	})
}

/// The length of the prompt `req` renders to. Images count as empty: their
/// size is the vision tower's to say, and the real request enforces the cap.
pub(crate) fn count_tokens(loaded: &Loaded, req: &Json) -> Result<usize, String> {
	let family = loaded.chat_family();
	let specs = tools::specs_from_request(req, family);
	let def = loaded.cfg.default_thinking();
	let p = render_request(&loaded.tok, family, def, req, &specs, &mut |_| Ok((0, ())))?;
	Ok(p.ids.len())
}

/// Turn an Anthropic request's `system` + `messages` into chat template turns.
///
/// Split out of `handle_messages` because this is where a tool-use conversation
/// is most easily got subtly wrong (a result attached to the wrong turn, or an
/// assistant turn whose call is dropped, produces a prompt the model answers
/// confidently and incorrectly) and because it is the only part of the path
/// that can be tested without loading 16 GB of weights. `on_image` encodes an
/// image block and returns its placeholder text, so this stays independent of
/// the vision tower.
pub(crate) fn turns_from_request(
	req: &Json,
	on_image: &mut dyn FnMut(imgio::Image) -> Result<String, String>,
) -> Result<Vec<Turn>, String> {
	let mut turns: Vec<Turn> = Vec::new();
	if let Some(s) = text_of(req.get("system")) {
		turns.push(Turn::System(s));
	}
	let Some(arr) = req.get("messages").and_then(|v| v.as_array()) else {
		return Ok(turns);
	};
	for m in arr {
		let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
		let blocks =
			blocks_of(m.get("content")).map_err(|e| format!("invalid content block: {e}"))?;
		let mut text = String::new();
		let mut reasoning = String::new();
		let mut calls: Vec<tokenizer::ToolCall> = Vec::new();
		let mut results: Vec<String> = Vec::new();
		// Tool results first: the template renders them ahead of the turn's
		// own text, and `on_image` must see the images in prompt order.
		let (res_blocks, blocks): (Vec<Block>, Vec<Block>) = blocks
			.into_iter()
			.partition(|b| matches!(b, Block::ToolResult { .. }));
		for b in res_blocks {
			let Block::ToolResult { content: parts, .. } = b else {
				unreachable!()
			};
			let mut r = String::new();
			for p in parts {
				match p {
					Block::Text(t) => r.push_str(&t),
					Block::Image(img) => r.push_str(&on_image(img)?),
					_ => {}
				}
			}
			results.push(r);
		}
		for b in blocks {
			match b {
				Block::Text(t) => text.push_str(&t),
				Block::Thinking(t) => {
					if !reasoning.is_empty() {
						reasoning.push_str("\n\n");
					}
					reasoning.push_str(t.trim());
				}
				Block::ToolUse { name, input, .. } => calls.push(tokenizer::ToolCall {
					name,
					args: render_args(&input),
				}),
				Block::ToolResult { .. } => unreachable!(),
				Block::Image(img) => text.push_str(&on_image(img)?),
			}
		}
		// Tool results come before any prose in the same message: the template
		// renders a run of results and then the user's own turn, and a client
		// that sends both means "here is the output, and also this" in that
		// order.
		if !results.is_empty() {
			turns.push(Turn::ToolResults(results));
		}
		if role == "assistant" {
			if !text.trim().is_empty() || !calls.is_empty() || !reasoning.is_empty() {
				turns.push(Turn::Assistant {
					text,
					reasoning,
					calls,
				});
			}
		} else if !text.is_empty() {
			turns.push(Turn::User(text));
		}
	}
	Ok(turns)
}

/// Render a `tool_use.input` object into the `(name, text)` pairs the chat
/// template writes.
///
/// String values go in verbatim and everything else as JSON, spaced as the
/// template's `tojson` (Python's `json.dumps`) does: the same split
/// the template makes, and the one `tools::coerce` reverses when the call comes
/// back. A non-object `input` has no parameters to render.
pub(crate) fn render_args(input: &Json) -> Vec<(String, String)> {
	match input {
		Json::Obj(m) => m
			.iter()
			.map(|(k, v)| {
				let text = match v {
					Json::Str(s) => s.clone(),
					other => other.to_string_spaced(),
				};
				(k.clone(), text)
			})
			.collect(),
		_ => Vec::new(),
	}
}
