//! Qwen4's side of the APIs: a request as [`tokenizer::qwen4`]'s turns and
//! effort, and the tool calls of its replies.
//!
//! Reference: the checkpoint's `encoding_qwen4.py` (rendering, parsing) and
//! `qwen4_detector.py` (argument types); `tests/qwen4_requests.py` writes the
//! cases the tests compare with. What differs from Qwen3.8 here:
//!
//! * A message's text parts stay apart and system messages stay in place,
//!   because both show in the token ids.
//! * Tool results carry the id of their call, which orders them.
//! * Control tokens in a reply are told apart by id
//!   ([`crate::family::Controls`]): one that is spelled out in ordinary tokens
//!   is text.

use tokenizer::chat::{Family, Format, QWEN4};
use tokenizer::qwen4::{render_order, Call, Part, Segment, Turn};
use tokenizer::{Effort, Thinking, Tokenizer, ToolCall};

use crate::family::{Controls, Opening};
use crate::tools::{Mark, OutputSplitter, ParsedCall, ToolSpec};
use crate::{
	blocks_of, preserve_thinking, render_args, think_end, thinking_budget, Block, Json, Prompt,
};

/// Qwen4's prompt: the segments of [`tokenizer::qwen4::render`], then their
/// ids. The prompt's images are the indices of `on_image`'s calls.
pub fn render(
	tok: &Tokenizer,
	req: &Json,
	def: Thinking,
	tools: &[String],
	forced: String,
	on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
) -> Result<Prompt<usize>, String> {
	Controls::new(tok, &QWEN4)?;
	let mut seen = 0;
	let (turns, images) = turns_from_request(req, &mut |img| {
		seen += 1;
		Ok((on_image(img)?, seen - 1))
	})?;
	let effort = effort_from_request(req, def, &QWEN4)?;
	let mut segments = tokenizer::qwen4::render(
		&turns,
		tools,
		effort,
		preserve_thinking(req, def.preserve),
		true,
	);
	let mut thinking = effort.is_some();
	let open = format!("{}\n", QWEN4.call_open);
	if let Some(body) = forced.strip_prefix(&open) {
		// The call cannot follow an open think block. The effort stays
		// announced: an empty block is a reply the model gives at any effort,
		// and another first turn would miss the whole prefix cache.
		if thinking {
			segments.push(Segment::control(QWEN4.think_close));
			thinking = false;
		}
		segments.push(Segment::control(open));
		segments.push(Segment::text(body));
	}
	let mut reply = match thinking {
		true => OutputSplitter::thinking(),
		false => OutputSplitter::new(),
	};
	if let Some(body) = forced.strip_prefix(QWEN4.call_open) {
		reply.mark(Mark::CallOpen);
		reply.push_plain(body);
	}
	let system_turns = turns
		.iter()
		.take_while(|t| matches!(t, Turn::System(_)))
		.count();
	Ok(Prompt {
		ids: tok.encode_segments(&segments),
		text: segments.iter().map(|s| s.text.as_str()).collect(),
		images,
		thinking,
		budget: thinking_budget(req),
		think_end: think_end(tok, &QWEN4),
		reply,
		// The effort and the tools are the first system turn, the client's
		// system messages ahead of the conversation follow, one turn each.
		opening: Opening {
			family: Family::Qwen4,
			system_turns: 1 + system_turns,
			tools: Vec::new(),
			think: Thinking::OFF,
			has_system: system_turns > 0,
		},
	})
}

/// What an image is to the prompt: how many tokens it takes, and what the caller
/// keeps of it.
pub type OnImage<'a, T> = &'a mut dyn FnMut(imgio::Image) -> Result<(usize, T), String>;

/// The text and image blocks among `blocks` as a message's parts, and what
/// `on_image` made of the images.
pub fn parts<T>(blocks: Vec<Block>, on_image: OnImage<T>) -> Result<(Vec<Part>, Vec<T>), String> {
	let (mut parts, mut images) = (Vec::new(), Vec::new());
	for b in blocks {
		match b {
			Block::Text(t) => parts.push(Part::Text(t)),
			Block::Image(img) => {
				let (tokens, x) = on_image(img)?;
				parts.push(Part::Image(tokens));
				images.push(x);
			}
			_ => {}
		}
	}
	Ok((parts, images))
}

/// The turns of a Messages request, and what `on_image` made of its images, in
/// the order the prompt has them (tool results are sorted by their calls).
pub fn turns_from_request<T>(
	req: &Json,
	on_image: OnImage<T>,
) -> Result<(Vec<Turn>, Vec<T>), String> {
	let mut turns: Vec<Turn> = Vec::new();
	// The images of each turn.
	let mut images: Vec<Vec<T>> = Vec::new();
	let blocks = |v: Option<&Json>| blocks_of(v).map_err(|e| format!("invalid content block: {e}"));
	let mut parts = |blocks: Vec<Block>| parts(blocks, on_image);

	let (system, x) = parts(blocks(req.get("system"))?)?;
	if system
		.iter()
		.any(|p| !matches!(p, Part::Text(t) if t.is_empty()))
	{
		turns.push(Turn::System(system));
		images.push(x);
	}
	for m in req
		.get("messages")
		.and_then(|v| v.as_array())
		.unwrap_or(&[])
	{
		let blocks = blocks(m.get("content"))?;
		match m.get("role").and_then(|v| v.as_str()).unwrap_or("user") {
			"system" | "developer" => {
				let (content, x) = parts(blocks)?;
				turns.push(Turn::System(content));
				images.push(x);
			}
			"assistant" => {
				let mut reasoning = String::new();
				let mut calls = Vec::new();
				let mut rest = Vec::new();
				for b in blocks {
					match b {
						Block::Thinking(t) => {
							if !reasoning.is_empty() {
								reasoning.push_str("\n\n");
							}
							reasoning.push_str(&t);
						}
						Block::ToolUse { id, name, input } => calls.push(Call {
							id,
							call: ToolCall {
								name,
								args: render_args(&input),
							},
						}),
						b => rest.push(b),
					}
				}
				let (content, x) = parts(rest)?;
				turns.push(Turn::Assistant {
					content,
					reasoning,
					calls,
				});
				images.push(x);
			}
			_ => {
				// The results answer the calls of the turn before, so they come
				// ahead of the message's own content. A message of results
				// alone is no user turn.
				let mut rest = Vec::new();
				let mut results = false;
				for b in blocks {
					match b {
						Block::ToolResult { id, content, .. } => {
							let (content, x) = parts(content)?;
							turns.push(Turn::Tool { id, content });
							images.push(x);
							results = true;
						}
						b => rest.push(b),
					}
				}
				if !results || !rest.is_empty() {
					let (content, x) = parts(rest)?;
					turns.push(Turn::User(content));
					images.push(x);
				}
			}
		}
	}
	let images = render_order(&turns)
		.into_iter()
		.flat_map(|i| std::mem::take(&mut images[i]))
		.collect();
	Ok((turns, images))
}

/// The effort of a request to a model of the format `f` (`None`: off). `default`
/// is the server's.
///
/// * `thinking.type` turns thinking on or off; `reasoning_effort` (top level or
///   in `chat_template_kwargs`), the model's own switch, also turns it on.
///   Where the two disagree, off wins.
/// * `output_config.effort` is Anthropic's and only sets the level.
/// * Other APIs' levels have the model's nearest one (Qwen4: `medium` is `high`,
///   `max` is `xhigh`, `minimal` is `low`), and `none` is `off`
///   ([`Format::request_names`]).
pub fn effort_from_request(
	req: &Json,
	default: Thinking,
	f: &Format,
) -> Result<Option<Effort>, String> {
	let on = match req
		.get("thinking")
		.and_then(|t| t.get("type"))
		.and_then(|v| v.as_str())
	{
		Some("enabled" | "adaptive") => Some(true),
		Some("disabled") => Some(false),
		Some(o) => return Err(format!("unknown thinking type {o:?}")),
		None => None,
	};
	let own = req
		.get("reasoning_effort")
		.or_else(|| {
			req.get("chat_template_kwargs")
				.and_then(|k| k.get("reasoning_effort"))
		})
		.and_then(|v| v.as_str());
	let level = req
		.get("output_config")
		.and_then(|o| o.get("effort"))
		.and_then(|v| v.as_str())
		.or(own)
		.map(|l| {
			f.request_level(l).ok_or_else(|| {
				format!(
					"unexpected reasoning effort {l:?}: supported are {}",
					f.request_help
				)
			})
		})
		.transpose()?;
	if level == Some(None) || !on.unwrap_or(own.is_some() || default.enabled()) {
		return Ok(None);
	}
	let default = default.effort.map_or(f.default_effort, |e| f.fit(e));
	Ok(Some(level.flatten().unwrap_or(default)))
}

/// The type a parameter's schema declares, also through a list of types, a
/// union or an `enum`; empty when it says nothing. `null` counts only alone.
pub fn schema_type(schema: &Json) -> String {
	const NULL: &str = "null";
	match schema.get("type") {
		Some(Json::Str(t)) => return t.to_lowercase(),
		Some(Json::Arr(ts)) => {
			return ts
				.iter()
				.filter_map(|t| t.as_str())
				.find(|t| *t != NULL)
				.unwrap_or(NULL)
				.to_lowercase();
		}
		_ => {}
	}
	for k in ["anyOf", "oneOf"] {
		if let Some(Json::Arr(choices)) = schema.get(k) {
			return choices
				.iter()
				.map(schema_type)
				.find(|t| !t.is_empty() && t != NULL)
				.unwrap_or_default();
		}
	}
	if schema.get("properties").is_some() {
		return "object".to_string();
	}
	if schema.get("items").is_some() {
		return "array".to_string();
	}
	let Some(Json::Arr(values)) = schema.get("enum") else {
		return String::new();
	};
	let values: Vec<&Json> = values.iter().filter(|v| !matches!(v, Json::Null)).collect();
	let t = if values.is_empty() {
		NULL
	} else if values.iter().all(|v| v.as_str().is_some()) {
		"string"
	} else if values.iter().all(|v| v.as_bool().is_some()) {
		"boolean"
	} else if values.iter().all(|v| is_int(v)) {
		"integer"
	} else if values.iter().all(|v| v.as_f64().is_some()) {
		"number"
	} else {
		""
	};
	t.to_string()
}

/// A number written without a fraction or an exponent.
fn is_int(v: &Json) -> bool {
	match v {
		Json::Num(n) => n.fract() == 0.0,
		Json::Lit(_, t) => !t.contains(['.', 'e', 'E']),
		_ => false,
	}
}

/// Parse what stands between `<tool_call>` and `</tool_call>`.
///
/// A tag ends with its line, and a value ends at the first line that starts
/// with `</parameter>`, so either may stand inside a line of a value. A call
/// that `max_tokens` cut off keeps what it has.
pub fn parse_call(raw: &str, tools: &[ToolSpec]) -> Option<ParsedCall> {
	const PARAM: &str = "<parameter=";
	const CLOSE: &str = "\n</parameter>";
	let rest = &raw[raw.find("<function=")? + "<function=".len()..];
	let (name, mut body) = tag_line(rest).or_else(|| rest.split_once('>'))?;
	let name = name.trim().to_string();
	if name.is_empty() {
		return None;
	}
	let spec = tools.iter().find(|t| t.name == name);
	let mut fields: Vec<(String, Json)> = Vec::new();
	loop {
		if !body.starts_with(PARAM) {
			let Some(i) = body.find("\n<parameter=") else {
				break;
			};
			body = &body[i + 1..];
		}
		let Some((key, value)) = tag_line(&body[PARAM.len()..]) else {
			break;
		};
		let (value, next) = match value.find(CLOSE) {
			Some(i) => (&value[..i], &value[i + CLOSE.len()..]),
			None => (value.strip_suffix('\n').unwrap_or(value), ""),
		};
		let value = value.strip_suffix('\r').unwrap_or(value);
		let ty = spec
			.and_then(|s| s.params.iter().find(|(k, _)| k == key))
			.map_or("", |(_, t)| t.as_str());
		let value = typed(value, ty);
		match fields.iter_mut().find(|(k, _)| k == key) {
			Some(f) => f.1 = value,
			None => fields.push((key.to_string(), value)),
		}
		body = next;
	}
	Some(ParsedCall {
		name,
		input: Json::Obj(fields),
	})
}

/// Split behind the first `>` that ends a line.
fn tag_line(s: &str) -> Option<(&str, &str)> {
	let lf = s.find(">\n").map(|i| (i, 2));
	let crlf = s.find(">\r\n").map(|i| (i, 3));
	let (i, n) = [lf, crlf].into_iter().flatten().min()?;
	Some((&s[..i], &s[i + n..]))
}

/// A parameter's text as the type its schema declares. Text that is not of
/// that type stays text, for the tool to complain about; `null` passes for
/// every type but a string, since optional parameters are often nullable.
pub fn typed(text: &str, ty: &str) -> Json {
	let raw = || Json::Str(text.to_string());
	if ty == "string" {
		return raw();
	}
	let Ok(v) = Json::parse_all(text.as_bytes()) else {
		return raw();
	};
	let fits = match (ty, &v) {
		(_, Json::Null) => true,
		("integer", v) if is_int(v) => true,
		("integer", Json::Num(n) | Json::Lit(n, _)) if n.fract() == 0.0 => {
			return Json::parse(format!("{n:.0}").as_bytes()).unwrap_or(v);
		}
		("integer" | "null", _) => false,
		("number", v) => v.as_f64().is_some(),
		("boolean", v) => v.as_bool().is_some(),
		("object", v) => matches!(v, Json::Obj(_)),
		("array", v) => matches!(v, Json::Arr(_)),
		_ => true,
	};
	if fits {
		v
	} else {
		raw()
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::tests::{post, qwen4_server};
	use crate::{openai, render_request, tools};
	use tokenizer::qwen4::effort_name;

	fn json(s: &str) -> Json {
		Json::parse_all(s.as_bytes()).unwrap()
	}

	fn s<'a>(j: &'a Json, k: &str) -> &'a str {
		j.get(k).and_then(|v| v.as_str()).unwrap()
	}

	fn arr<'a>(j: &'a Json, k: &str) -> &'a [Json] {
		j.get(k).and_then(|v| v.as_array()).unwrap()
	}

	fn segments(j: &Json, k: &str) -> Vec<Segment> {
		arr(j, k)
			.iter()
			.map(|x| {
				let x = x.as_array().unwrap();
				Segment {
					control: x[0].as_f64() == Some(1.0),
					text: x[1].as_str().unwrap().to_string(),
				}
			})
			.collect()
	}

	/// The checked-in cases of `kind`, and the ones in the file
	/// `QWEN_TEST_QWEN4_REQUESTS` names.
	fn cases(kind: &str) -> Vec<Json> {
		let mut texts = vec![include_str!("../tests/data/qwen4_requests.json").to_string()];
		if let Ok(f) = std::env::var("QWEN_TEST_QWEN4_REQUESTS") {
			texts.push(std::fs::read_to_string(f).unwrap());
		}
		texts
			.iter()
			.flat_map(|t| arr(&json(t), kind).to_vec())
			.collect()
	}

	/// The prompt of a Messages request, as ids and as text.
	fn prompt(req: &Json) -> (Vec<u32>, String) {
		let (l, _) = qwen4_server(&[]);
		let specs = tools::specs_from_request(req, Family::Qwen4);
		let p = render_request(
			&l.tok,
			Family::Qwen4,
			Thinking::OFF,
			req,
			&specs,
			&mut |_| Ok((1, ())),
		);
		let p = p.unwrap();
		(p.ids, p.text)
	}

	/// What the checkpoint's encoder makes of a Chat Completions request.
	#[test]
	fn requests_match_the_reference_encoder() {
		let (l, _) = qwen4_server(&[]);
		for c in cases("requests") {
			let req = openai::to_messages_request(&json(s(&c, "request")), Family::Qwen4, false);
			let req = req.unwrap();
			let specs = tools::specs_from_request(&req, Family::Qwen4);
			let mut on_image = |i: imgio::Image| Ok((1, i.width as f64));
			let p = render_request(
				&l.tok,
				Family::Qwen4,
				Thinking::OFF,
				&req,
				&specs,
				&mut on_image,
			);
			let p = p.unwrap();
			let want = segments(&c, "segments");
			let text: String = want.iter().map(|s| s.text.as_str()).collect();
			assert_eq!(p.text, text, "{}", s(&c, "name"));
			assert_eq!(p.ids, l.tok.encode_segments(&want), "{}", s(&c, "name"));
			let images: Vec<f64> = arr(&c, "images")
				.iter()
				.map(|w| w.as_f64().unwrap())
				.collect();
			assert_eq!(p.images, images, "{}", s(&c, "name"));
		}
	}

	/// Replies through the whole server, against the checkpoint's parsers.
	#[test]
	fn replies_match_the_reference_parser() {
		for c in cases("replies") {
			let name = s(&c, "name");
			let (l, _) = qwen4_server(&segments(&c, "pieces"));
			let body = format!(
				r#"{{"messages":[{{"role":"user","content":"x"}}],"temperature":0,"tools":{}}}"#,
				s(&c, "tools")
			);
			let r = post(&l, "/v1/chat/completions", &body);
			let r = json(r.split_once("\r\n\r\n").unwrap().1);
			let choice = &arr(&r, "choices")[0];
			let m = choice.get("message").unwrap();
			let text = |k: &str| m.get(k).and_then(|v| v.as_str()).unwrap_or("").trim();
			assert_eq!(
				text("reasoning_content"),
				s(&c, "reasoning").trim(),
				"{name}"
			);
			assert_eq!(text("content"), s(&c, "content").trim(), "{name}");
			let calls = m
				.get("tool_calls")
				.and_then(|v| v.as_array())
				.unwrap_or(&[]);
			let got: Vec<(&str, String)> = calls
				.iter()
				.map(|c| c.get("function").unwrap())
				.map(|f| (s(f, "name"), json(s(f, "arguments")).to_string()))
				.collect();
			let want: Vec<(&str, String)> = arr(&c, "calls")
				.iter()
				.map(|f| (s(f, "name"), json(s(f, "arguments")).to_string()))
				.collect();
			assert_eq!(got, want, "{name}");
			let stop = if want.is_empty() {
				"stop"
			} else {
				"tool_calls"
			};
			assert_eq!(s(choice, "finish_reason"), stop, "{name}");
		}
	}

	/// Both APIs' switches, as the effort they announce and the prompt's end.
	#[test]
	fn thinking_fields_map_to_the_efforts() {
		let off = Thinking::OFF;
		let messages = |fields: &str| {
			let req = json(&format!("{{\"messages\":[]{fields}}}"));
			effort_from_request(&req, off, &QWEN4).map(effort_name)
		};
		for (fields, want) in [
			("", "off"),
			(
				r#","thinking":{"type":"enabled","budget_tokens":9}"#,
				"high",
			),
			(r#","thinking":{"type":"adaptive"}"#, "high"),
			(r#","thinking":{"type":"disabled"}"#, "off"),
			// Anthropic's effort is a level, not a switch
			(r#","output_config":{"effort":"high"}"#, "off"),
			(r#","reasoning_effort":"low""#, "low"),
			(
				r#","chat_template_kwargs":{"reasoning_effort":"xhigh"}"#,
				"xhigh",
			),
			(
				r#","thinking":{"type":"enabled"},"reasoning_effort":"off""#,
				"off",
			),
			(
				r#","thinking":{"type":"disabled"},"reasoning_effort":"low""#,
				"off",
			),
		] {
			assert_eq!(messages(fields), Ok(want), "{fields}");
		}
		for (level, want) in [
			("low", "low"),
			("medium", "high"),
			("high", "high"),
			("xhigh", "xhigh"),
			("max", "xhigh"),
		] {
			let f = format!(
				r#","thinking":{{"type":"adaptive"}},"output_config":{{"effort":"{level}"}}"#
			);
			assert_eq!(messages(&f), Ok(want), "{level}");
		}
		assert!(messages(r#","reasoning_effort":"lots""#).is_err());
		assert!(messages(r#","thinking":{"type":"maybe"}"#).is_err());

		for (fields, want) in [
			("", "high"),
			(r#","reasoning_effort":"none""#, "off"),
			(r#","reasoning_effort":"off""#, "off"),
			(r#","reasoning_effort":"minimal""#, "low"),
			(r#","reasoning_effort":"low""#, "low"),
			(r#","reasoning_effort":"medium""#, "high"),
			(r#","reasoning_effort":"high""#, "high"),
			(r#","reasoning_effort":"xhigh""#, "xhigh"),
			(r#","enable_thinking":false"#, "off"),
			(
				r#","chat_template_kwargs":{"enable_thinking":false}"#,
				"off",
			),
			(
				r#","chat_template_kwargs":{"enable_thinking":true}"#,
				"high",
			),
		] {
			let req = json(&format!(
				r#"{{"messages":[{{"role":"user","content":"x"}}]{fields}}}"#
			));
			let req = openai::to_messages_request(&req, Family::Qwen4, false).unwrap();
			let (_, text) = prompt(&req);
			let head =
				format!("<|im_start|>system\nReasoning effort is set to {want}.<|im_end|>\n");
			assert!(text.starts_with(&head), "{fields}: {text}");
			let closed = text.ends_with("<think></think>");
			assert!(closed == (want == "off"), "{fields}: {text}");
			assert!(closed || text.ends_with("<think>"), "{fields}: {text}");
		}
		// the server's own default
		for (def, want) in [("low", "low"), ("medium", "high"), ("xhigh", "xhigh")] {
			let def = QWEN4.thinking(def).unwrap();
			let got = effort_from_request(&json("{}"), def, &QWEN4).map(effort_name);
			assert_eq!(got, Ok(want));
		}
	}

	const TOOLS: &str = r#""tools":[{"name":"ls","description":"List","input_schema":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":["integer","null"]}}}}]"#;

	/// The same conversation through `/v1/messages`: the turns the APIs'
	/// shapes stand for are the same, ids included.
	#[test]
	fn both_apis_render_one_prompt() {
		let a = json(&format!(
			r#"{{"system":[{{"type":"text","text":"Be terse."}}],"thinking":{{"type":"enabled"}},{TOOLS},
			"messages":[{{"role":"user","content":"list"}},
			{{"role":"assistant","content":[{{"type":"thinking","thinking":"Two.","signature":"x"}},{{"type":"text","text":"ok"}},
				{{"type":"tool_use","id":"1","name":"ls","input":{{"path":"/a","n":1.0}}}},{{"type":"tool_use","id":"2","name":"ls","input":{{}}}}]}},
			{{"role":"user","content":[{{"type":"text","text":"and?"}},
				{{"type":"tool_result","tool_use_id":"2","is_error":true,"content":"no"}},
				{{"type":"tool_result","tool_use_id":"1","content":[{{"type":"text","text":"a.txt"}}]}}]}}]}}"#
		));
		let o = json(
			r#"{"tools":[{"type":"function","function":{"name":"ls","description":"List","parameters":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":["integer","null"]}}}}}],
			"messages":[{"role":"system","content":"Be terse."},{"role":"user","content":"list"},
			{"role":"assistant","content":"ok","reasoning_content":"Two.","tool_calls":[
				{"id":"1","type":"function","function":{"name":"ls","arguments":"{\"path\":\"/a\",\"n\":1.0}"}},
				{"id":"2","type":"function","function":{"name":"ls","arguments":"{}"}}]},
			{"role":"tool","tool_call_id":"2","content":"Error: no"},{"role":"tool","tool_call_id":"1","content":"a.txt"},
			{"role":"user","content":"and?"}]}"#,
		);
		let o = openai::to_messages_request(&o, Family::Qwen4, false).unwrap();
		let (a, o) = (prompt(&a), prompt(&o));
		assert_eq!(a.1, o.1);
		assert_eq!(a.0, o.0);
		assert!(a.1.contains("<parameter=n>\n1.0\n"), "{}", a.1);
		let (one, two) = (a.1.find("a.txt"), a.1.find("Error: no"));
		assert!(one < two, "{}", a.1);
	}

	/// A forced call follows an empty think block, and the announced effort
	/// stays, so that the cached prefix still fits.
	#[test]
	fn tool_choice_opens_the_call() {
		let body = |choice: &str| {
			format!(
				r#"{{"max_tokens":99,"temperature":0,"thinking":{{"type":"enabled"}},{TOOLS},"tool_choice":{choice},"messages":[{{"role":"user","content":"x"}}]}}"#
			)
		};
		let auto = prompt(&json(&body(r#"{"type":"auto"}"#)));
		let call =
			"<parameter=path>\n/tmp\n</parameter>\n<parameter=n>\n2.0\n</parameter>\n</function>\n";
		for (choice, forced, rest) in [
			(r#"{"type":"any"}"#, "", "<function=ls>\n"),
			(r#"{"type":"tool","name":"ls"}"#, "<function=ls>\n", ""),
		] {
			let (ids, text) = prompt(&json(&body(choice)));
			assert!(ids.starts_with(&auto.0));
			assert_eq!(text, format!("{}</think><tool_call>\n{forced}", auto.1));
			let (l, _) = qwen4_server(&[
				Segment::text(format!("{rest}{call}")),
				Segment::control("</tool_call>"),
			]);
			let r = post(&l, "/v1/messages", &body(choice));
			assert!(
				r.contains(r#""name":"ls","input":{"path":"/tmp","n":2}"#)
					&& r.contains(r#""stop_reason":"tool_use""#)
					&& !r.contains(r#""type":"text""#),
				"{r}"
			);
		}
		let (_, none) = prompt(&json(&body(r#"{"type":"none"}"#)));
		assert!(
			!none.contains("# Tools") && none.ends_with("<think>"),
			"{none}"
		);
	}

	/// Token by token: reasoning and text leave as they come, markers spelled
	/// in text included; the budget closes the block with its one token.
	#[test]
	fn streams_and_enforces_the_budget() {
		let reply = [
			Segment::text(" a </think> b\n"),
			Segment::control("</think>"),
			Segment::text("<tool_call> is é."),
		];
		let (l, _) = qwen4_server(&reply);
		let ask = |budget: &str| {
			let r = post(
				&l,
				"/v1/messages",
				&format!(
					r#"{{"max_tokens":99,"temperature":0,"stream":true,"thinking":{{"type":"enabled"{budget}}},"messages":[{{"role":"user","content":"x"}}]}}"#
				),
			);
			let (mut think, mut text) = (String::new(), String::new());
			for d in r.lines().filter_map(|l| l.strip_prefix("data: ")).map(json) {
				let Some(d) = d.get("delta") else { continue };
				think.push_str(d.get("thinking").and_then(|v| v.as_str()).unwrap_or(""));
				text.push_str(d.get("text").and_then(|v| v.as_str()).unwrap_or(""));
			}
			(think, text)
		};
		let want = ("a </think> b".to_string(), "<tool_call> is é.".to_string());
		assert_eq!(ask(""), want);
		// (the script goes on behind the token that was fed in its place)
		let (think, text) = ask(r#","budget_tokens":3"#);
		assert_eq!(think, "a");
		assert!(text.starts_with("/think> b"), "{text}");
	}

	/// The next turn finds the state of the one before, and another session the
	/// system turns it shares.
	#[test]
	fn prefixes_are_cached() {
		let (mut l, log) = qwen4_server(&[Segment::control("</think>"), Segment::text("Hi.")]);
		l.cache = prefixcache::Cache::new(prefixcache::Config::new(1 << 20, 100.0));
		let system = "Be terse. ".repeat(120);
		let ask = |user: &str| {
			let body = format!(
				r#"{{"max_tokens":9,"temperature":0,"system":"{system}","thinking":{{"type":"enabled"}},"messages":[{{"role":"user","content":"{user}"}}]}}"#
			);
			post(&l, "/v1/messages", &body);
			prompt(&json(&body)).1
		};
		let text = ask("one");
		ask("two");
		let shared = text.find("<|im_start|>user").unwrap();
		let shared = l.tok.encode(&text[..shared]).len();
		assert_eq!(log.lock().unwrap().restores, [shared]);
	}
}
