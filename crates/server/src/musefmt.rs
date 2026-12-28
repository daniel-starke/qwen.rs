//! Muse-Glimmer's side of the APIs: a request as [`tokenizer::muse`]'s turns, and
//! the calls of its replies.
//!
//! Reference: the checkpoint's `chat_template.jinja` for the prompt
//! (`tests/muse_requests.py` writes the cases the tests compare with) and the
//! `response_template` of its `tokenizer_config.json` for the calls. What differs
//! from the Qwen formats here:
//!
//! * A reply is messages to named recipients: `self` is thinking, `commentary` and
//!   `user` are text, any other name is a function
//!   ([`crate::tools::Mark::Header`]). The `response_template` leaves
//!   `commentary` out; here it is text, as it is written for the user.
//! * The blocks of an assistant's message keep their order, each stretch of
//!   thinking, text and calls as messages of its own, so a reply that thinks
//!   again behind a text comes back as the model wrote it.
//! * The system turn holds the date, so prompts of two days share no more than their
//!   first tokens.

use tokenizer::chat::{Family, MUSE};
use tokenizer::muse::{self, call_opening, unesc_attr, Function, To, Turn};
use tokenizer::qwen4::{Call, Part, Segment};
use tokenizer::{Thinking, Tokenizer, ToolCall};

use crate::chatfmt::{effort_from_request, parts, typed, OnImage};
use crate::family::{Controls, Opening};
use crate::tools::{Choice, Mark, OutputSplitter, ParsedCall, ToolSpec};
use crate::{blocks_of, preserve_thinking, render_args, thinking_budget, Block, Json, Prompt};

const MESSAGE: &str = "<|message|>";

/// The prompt: the segments of [`tokenizer::muse::render`], then their ids. The
/// prompt's images are the indices of `on_image`'s calls.
pub fn render(
	tok: &Tokenizer,
	req: &Json,
	def: Thinking,
	tools: &[ToolSpec],
	choice: &Choice,
	on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
) -> Result<Prompt<usize>, String> {
	Controls::of_messages(tok)?;
	let mut seen = 0;
	let preserve = preserve_thinking(req, def.preserve);
	let (turns, images) = turns_from_request(req, preserve, &mut |img| {
		seen += 1;
		Ok((on_image(img)?, seen - 1))
	})?;
	let effort = effort_from_request(req, def, &MUSE)?;
	let functions: Vec<Function> = tools
		.iter()
		.map(|t| Function {
			name: t.name.clone(),
			description: t.description.clone(),
			parameters: t.schema.clone(),
		})
		.collect();
	let mut segments = muse::render(&turns, &functions, effort, Some(&muse::today()), true)?;
	let mut thinking = effort.is_some();
	// (without thinking and functions the prompt has the header, to the user)
	let mut reply = match thinking || !tools.is_empty() {
		true => OutputSplitter::addressed(),
		false => OutputSplitter::new(),
	};
	if let Some((to, call)) = forced(tools, choice) {
		// The call is the reply's first message, so there is no thinking before it.
		// The effort stays announced: another system turn would miss the whole
		// prefix cache.
		thinking = false;
		let to = format!(" to={to}");
		reply.push_plain(&to);
		reply.mark(Mark::Body);
		reply.push_plain(&call);
		segments.extend([
			Segment::text(to),
			Segment::control(MESSAGE),
			Segment::text(call),
		]);
	}
	// Over the budget the model names the next recipient itself, as it may want to
	// call something. If it thinks again, or has nothing to call, the answer is next.
	let end = Segment::control(MUSE.think_end);
	let to_user = [
		end.clone(),
		Segment::text(" to=user"),
		Segment::control(MESSAGE),
	];
	let last = tok.encode_segments(&to_user);
	let first = match tools.is_empty() {
		true => last.clone(),
		false => tok.encode_segments(&[end]),
	};
	let system = |t: &&Turn| matches!(t, Turn::System(_) | Turn::Developer(_));
	let system_turns = turns.iter().take_while(system).count();
	Ok(Prompt {
		ids: tok.encode_segments(&segments),
		text: segments.iter().map(|s| s.text.as_str()).collect(),
		images,
		thinking,
		budget: thinking_budget(req),
		think_end: [first, last],
		reply,
		// The client's first system message is in the model's own turn, with the
		// functions and the effort; others ahead of the conversation follow it.
		opening: Opening {
			family: Family::Muse,
			system_turns: system_turns.max(1),
			tools: Vec::new(),
			think: Thinking::OFF,
			has_system: system_turns > 0,
		},
	})
}

/// The recipient and the start of the call that `choice` asks for. One of several
/// functions is the model's to name.
fn forced(tools: &[ToolSpec], choice: &Choice) -> Option<(String, String)> {
	match (choice, tools) {
		(_, []) | (Choice::Auto | Choice::None, _) => None,
		(Choice::Named(n), _) => Some(call_opening(Some(n))),
		(Choice::Any, [t]) => Some(call_opening(Some(&t.name))),
		(Choice::Any, _) => Some(call_opening(None)),
	}
}

/// The turns of a Messages request, and what `on_image` made of its images, in
/// the order the prompt has them. Without `preserve` the turns before the last user
/// message lose their thinking.
pub fn turns_from_request<T>(
	req: &Json,
	preserve: bool,
	on_image: OnImage<T>,
) -> Result<(Vec<Turn>, Vec<T>), String> {
	let mut turns: Vec<Turn> = Vec::new();
	let mut images: Vec<T> = Vec::new();
	let blocks = |v: Option<&Json>| blocks_of(v).map_err(|e| format!("invalid content block: {e}"));
	let mut content = |blocks: Vec<Block>| {
		let (parts, x) = parts(blocks, on_image)?;
		images.extend(x);
		Ok::<_, String>(parts)
	};

	let system = content(blocks(req.get("system"))?)?;
	if system.iter().any(says) {
		turns.push(Turn::System(system));
	}
	for m in req
		.get("messages")
		.and_then(|v| v.as_array())
		.unwrap_or(&[])
	{
		let blocks = blocks(m.get("content"))?;
		match m.get("role").and_then(|v| v.as_str()).unwrap_or("user") {
			"system" => turns.push(Turn::System(content(blocks)?)),
			"developer" => turns.push(Turn::Developer(content(blocks)?)),
			"assistant" => {
				let mut said = Said::default();
				for b in blocks {
					match b {
						Block::Thinking(t) => {
							if !said.content.is_empty() || !said.calls.is_empty() {
								turns.push(said.take(To::Commentary));
							}
							if !said.reasoning.is_empty() {
								said.reasoning.push_str("\n\n");
							}
							said.reasoning.push_str(&t);
						}
						Block::ToolUse { id, name, input } => said.calls.push(Call {
							id,
							call: ToolCall {
								name,
								args: render_args(&input),
							},
						}),
						b => {
							let part = content(vec![b])?;
							if part.iter().any(says) {
								if !said.calls.is_empty() {
									turns.push(said.take(To::Commentary));
								}
								said.content.extend(part);
							}
						}
					}
				}
				turns.push(said.take(To::User));
			}
			_ => {
				// The results answer the calls of the turn before, so they come
				// ahead of the message's own content. A message of results
				// alone is no user turn.
				let mut rest = Vec::new();
				let mut results = false;
				for b in blocks {
					match b {
						Block::ToolResult {
							id,
							name,
							content: c,
						} => {
							let content = content(c)?;
							turns.push(Turn::Tool { id, name, content });
							results = true;
						}
						b => rest.push(b),
					}
				}
				if !results || !rest.is_empty() {
					turns.push(Turn::User(content(rest)?));
				}
			}
		}
	}
	if !preserve {
		forget(&mut turns);
	}
	Ok((turns, images))
}

/// Whether there is anything in a part.
fn says(p: &Part) -> bool {
	!matches!(p, Part::Text(t) if t.is_empty())
}

/// A stretch of an assistant's message that is one [`Turn::Assistant`].
#[derive(Default)]
struct Said {
	reasoning: String,
	content: Vec<Part>,
	calls: Vec<Call>,
}

impl Said {
	fn take(&mut self, to: To) -> Turn {
		let s = std::mem::take(self);
		Turn::Assistant {
			reasoning: s.reasoning,
			content: s.content,
			to,
			calls: s.calls,
		}
	}
}

/// Leave out the thinking before the last user message. A tool loop after it keeps
/// its own.
fn forget(turns: &mut Vec<Turn>) {
	let user = |t: &Turn| matches!(t, Turn::User(_));
	let last = turns.iter().rposition(user).unwrap_or(0);
	let mut i = 0;
	turns.retain_mut(|t| {
		i += 1;
		match t {
			Turn::Assistant {
				reasoning,
				content,
				calls,
				..
			} if i <= last && !reasoning.is_empty() => {
				reasoning.clear();
				!content.is_empty() || !calls.is_empty()
			}
			_ => true,
		}
	});
}

const INVOKE: &str = "<atem:invoke";
const INVOKE_END: &str = "</atem:invoke>";
const PARAM: &str = "<atem:parameter";
const PARAM_END: &str = "</atem:parameter>";

/// The calls in a message to a function: one, if the model keeps to its format.
/// Spaces around a value are the value's. A call that `max_tokens` cut off keeps
/// what it has.
pub fn parse_calls(raw: &str, tools: &[ToolSpec]) -> Vec<ParsedCall> {
	let mut calls = Vec::new();
	let mut rest = raw;
	while let Some((_, name, mut body)) = tag(rest, INVOKE) {
		let name = declared(name, tools);
		let spec = tools.iter().find(|t| t.name == name);
		let mut fields: Vec<(String, Json)> = Vec::new();
		while let Some((at, key, after)) = tag(body, PARAM) {
			// (behind the call's end it is another call's)
			if body[..at].contains(INVOKE_END) {
				break;
			}
			let (text, next) = value(after);
			let ty = spec
				.and_then(|s| s.params.iter().find(|(k, _)| *k == key))
				.map_or("", |(_, t)| t.as_str());
			let v = typed(text, ty);
			match fields.iter_mut().find(|(k, _)| *k == key) {
				Some(f) => f.1 = v,
				None => fields.push((key, v)),
			}
			body = next;
		}
		calls.push(ParsedCall {
			name,
			input: Json::Obj(fields),
		});
		rest = body;
	}
	calls
}

/// The function that a call to `name` means. The template's examples have their
/// functions in groups, `GROUP.FUNCTION`, and now and then the model writes a group
/// for a function that is in none.
fn declared(name: String, tools: &[ToolSpec]) -> String {
	let known = |n: &str| tools.iter().any(|t| t.name == n);
	match name.rsplit_once('.') {
		Some((_, f)) if !known(&name) && known(f) => f.to_string(),
		_ => name,
	}
}

/// The first whole tag in `s` that begins with `open` and has a name: where it is,
/// the name, and what follows the tag.
fn tag<'a>(s: &'a str, open: &str) -> Option<(usize, String, &'a str)> {
	s.match_indices(open).find_map(|(at, _)| {
		let (head, rest) = s[at + open.len()..].split_once('>')?;
		let (name, _) = head.split_once(" name=\"")?.1.split_once('"')?;
		(!name.is_empty()).then(|| (at, unesc_attr(name), rest))
	})
}

/// A parameter's value, and what follows its closing tag. The value may have such a
/// tag itself (a file about this format), so it ends at the first one that another
/// parameter or the call's end follows.
fn value(s: &str) -> (&str, &str) {
	let ends = |rest: &str| {
		let rest = rest.trim_start();
		rest.is_empty() || rest.starts_with(PARAM) || rest.starts_with(INVOKE_END)
	};
	let split = |(i, tag): (usize, &str)| (&s[..i], &s[i + tag.len()..]);
	let mut all = s.match_indices(PARAM_END).map(split);
	let first = all.clone().next();
	all.find(|(_, rest)| ends(rest))
		.or(first)
		.unwrap_or((s, ""))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::tests::{muse_server, post};
	use crate::{jstr, openai, render_request, tools};
	use tokenizer::muse::strength;

	fn json(s: &str) -> Json {
		Json::parse_all(s.as_bytes()).unwrap()
	}

	fn s<'a>(j: &'a Json, k: &str) -> &'a str {
		j.get(k).and_then(|v| v.as_str()).unwrap_or("")
	}

	fn arr<'a>(j: &'a Json, k: &str) -> &'a [Json] {
		j.get(k).and_then(|v| v.as_array()).unwrap_or(&[])
	}

	/// The prompt of a Messages request, and the images in it as `on_image` numbers
	/// them.
	fn prompt(req: &Json) -> Prompt<f64> {
		let (l, _) = muse_server(&[]);
		let specs = tools::specs_from_request(req, Family::Muse);
		let mut width = |i: imgio::Image| Ok((1, i.width as f64));
		render_request(&l.tok, Family::Muse, Thinking::OFF, req, &specs, &mut width).unwrap()
	}

	/// What the checkpoint's template makes of a Chat Completions request.
	#[test]
	fn requests_match_the_template() {
		let mut texts = vec![include_str!("../tests/data/muse_requests.json").to_string()];
		if let Ok(f) = std::env::var("QWEN_TEST_MUSE_REQUESTS") {
			texts.push(std::fs::read_to_string(f).unwrap());
		}
		let date = |d: &str| format!("Knowledge cutoff: 2026-02-28.\n\nCurrent date: {d}.");
		for c in texts
			.iter()
			.flat_map(|t| json(t).as_array().unwrap().to_vec())
		{
			let req = json(s(&c, "request"));
			let p = prompt(&openai::to_messages_request(&req, Family::Muse, false).unwrap());
			let want = s(&c, "text").replacen(&date("2026-12-23"), &date(&muse::today()), 1);
			assert_eq!(p.text, want, "{}", s(&c, "name"));
			let images: Vec<f64> = arr(&c, "images").iter().filter_map(Json::as_f64).collect();
			assert_eq!(p.images, images, "{}", s(&c, "name"));
		}
	}

	/// A message as the model writes it behind `<|start|>assistant`, up to its end.
	fn message(to: &str, body: &str) -> [Segment; 3] {
		[
			Segment::text(format!(" to={to}")),
			Segment::control(MESSAGE),
			Segment::text(body),
		]
	}

	/// A reply of several messages.
	fn reply(messages: &[(&str, &str)]) -> Vec<Segment> {
		let mut out = Vec::new();
		for (to, body) in messages {
			if !out.is_empty() {
				out.push(Segment::control(MUSE.think_end));
			}
			out.extend(message(to, body));
		}
		out
	}

	fn call(name: &str, args: &[(&str, &str)]) -> String {
		let mut s = call_opening(Some(name)).1;
		for (k, v) in args {
			s += &format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n");
		}
		s + "</atem:invoke>\n</atem:function_calls>"
	}

	const TOOLS: &str = r#""tools":[{"name":"ls","description":"List","input_schema":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":["integer","null"]},"o":{"type":"object"}}}},{"name":"rm","input_schema":{"type":"object"}}]"#;

	fn ask(more: &str) -> String {
		format!(
			r#"{{"max_tokens":999,"temperature":0,{more},"messages":[{{"role":"user","content":"x"}}]}}"#
		)
	}

	const THINK: &str = r#""thinking":{"type":"enabled"}"#;

	/// The content blocks of a streamed Messages reply, as a client puts them
	/// together, and why it stopped.
	fn blocks(r: &str) -> (Vec<String>, String) {
		let mut out: Vec<(String, String)> = Vec::new();
		let mut stop = String::new();
		for e in r.lines().filter_map(|l| l.strip_prefix("data: ")).map(json) {
			if let Some(b) = e.get("content_block") {
				let head = match s(b, "type") {
					"tool_use" => format!(
						r#"{{"type":"tool_use","id":{},"name":{},"input":"#,
						jstr(s(b, "id")),
						jstr(s(b, "name"))
					),
					t => format!(r#"{{"type":"{t}","{t}":"#),
				};
				out.push((head, String::new()));
			}
			let Some(d) = e.get("delta") else { continue };
			stop.push_str(s(d, "stop_reason"));
			for k in ["thinking", "text", "partial_json"] {
				if let Some(b) = out.last_mut() {
					b.1.push_str(s(d, k));
				}
			}
		}
		let whole = |(head, body): (String, String)| {
			let call = head.contains("tool_use");
			format!("{head}{}}}", if call { body } else { jstr(&body) })
		};
		(out.into_iter().map(whole).collect(), stop)
	}

	/// The messages of a reply through both APIs, whole and streamed.
	#[test]
	fn replies_are_taken_apart_by_recipient() {
		let ls = call(
			"ls",
			&[("path", " /tmp "), ("n", "2"), ("o", "{\"a\": [1]}")],
		);
		let (l, _) = muse_server(&reply(&[
			("self", "Look <|eom|> first."),
			("commentary", "Looking."),
			("self", "Two."),
			("ls", &ls),
			("rm", &call("rm", &[])),
		]));
		let input = r#"{"path":" /tmp ","n":2,"o":{"a":[1]}}"#;
		let r = post(&l, "/v1/messages", &ask(&format!("{THINK},{TOOLS}")));
		for part in [
			r#""thinking":"Look <|eom|> first.\n\nTwo.""#,
			r#"{"type":"text","text":"Looking."}"#,
			&format!(r#""name":"ls","input":{input}"#),
			r#""name":"rm","input":{}"#,
			r#""stop_reason":"tool_use""#,
		] {
			assert!(r.contains(part), "{part}: {r}");
		}
		// streamed, the blocks are in the reply's order
		let stream = format!(r#"{THINK},{TOOLS},"stream":true"#);
		let (b, stop) = blocks(&post(&l, "/v1/messages", &ask(&stream)));
		assert_eq!(b.len(), 5, "{b:?}");
		assert_eq!(
			b[0],
			r#"{"type":"thinking","thinking":"Look <|eom|> first."}"#
		);
		assert_eq!(b[1], r#"{"type":"text","text":"Looking."}"#);
		assert_eq!(b[2], r#"{"type":"thinking","thinking":"Two."}"#);
		assert!(
			b[3].ends_with(&format!(r#""name":"ls","input":{input}}}"#)),
			"{b:?}"
		);
		assert!(b[4].ends_with(r#""name":"rm","input":{}}"#), "{b:?}");
		assert_eq!(stop, "tool_use");

		let (l, _) = muse_server(&reply(&[
			("self", "One."),
			("self", "Two."),
			("commentary", "Working."),
			("user", "\nDone. "),
		]));
		for stream in [false, true] {
			let r = post(
				&l,
				"/v1/chat/completions",
				&ask(&format!(r#""stream":{stream}"#)),
			);
			let (mut think, mut text) = (String::new(), String::new());
			let body = r.split_once("\r\n\r\n").unwrap().1;
			let events: Vec<Json> = match stream {
				true => (r.lines().filter_map(|l| l.strip_prefix("data: ")))
					.filter(|d| *d != "[DONE]")
					.map(json)
					.collect(),
				false => vec![json(body)],
			};
			for e in &events {
				let c = &arr(e, "choices")[0];
				let m = c.get("message").or(c.get("delta")).unwrap();
				think.push_str(s(m, "reasoning_content"));
				text.push_str(s(m, "content"));
			}
			assert_eq!(think, "One.\n\nTwo.");
			assert_eq!(text, "Working.\n\nDone. ");
			assert!(r.contains(r#""finish_reason":"stop""#), "{r}");
		}
	}

	/// Without thinking the prompt opens the answer; with functions the model names
	/// the recipient, and what it still thinks is dropped. A header that is cut off
	/// is no text.
	#[test]
	fn without_thinking() {
		let p = prompt(&json(&ask(r#""top_k":1"#)));
		assert!(p.text.ends_with("<|start|>assistant to=user<|message|>"));
		assert!(p.text.contains("Reasoning strength: 8."));
		let (l, _) = muse_server(&[Segment::text("Hi.")]);
		let r = post(&l, "/v1/messages", &ask(r#""top_k":1"#));
		assert!(
			r.contains(r#""content":[{"type":"text","text":"Hi."}]"#),
			"{r}"
		);

		let p = prompt(&json(&ask(TOOLS)));
		assert!(p.text.ends_with("<|start|>assistant"));
		let (l, _) = muse_server(&reply(&[("self", "Hm."), ("user", "Hi.")]));
		let r = post(&l, "/v1/messages", &ask(TOOLS));
		assert!(
			r.contains(r#""content":[{"type":"text","text":"Hi."}]"#),
			"{r}"
		);
		let cut = ask(TOOLS).replace("999", "3");
		let r = post(&l, "/v1/messages", &cut);
		assert!(
			r.contains(r#""content":[{"type":"text","text":""}]"#),
			"{r}"
		);
	}

	#[test]
	fn tool_choice_opens_the_call() {
		let body =
			|choice: &str, tools: &str| ask(&format!(r#"{THINK},{tools},"tool_choice":{choice}"#));
		let auto = prompt(&json(&body(r#"{"type":"auto"}"#, TOOLS)));
		assert!(auto.text.ends_with("<|start|>assistant") && auto.thinking);
		let whole = call("ls", &[("path", "/tmp")]);
		let one = r#""tools":[{"name":"ls","input_schema":{"type":"object"}}]"#;
		for (choice, tools, to, name) in [
			(r#"{"type":"any"}"#, TOOLS, "tool", None),
			(r#"{"type":"any"}"#, one, "ls", Some("ls")),
			(r#"{"type":"tool","name":"ls"}"#, TOOLS, "ls", Some("ls")),
		] {
			let open = call_opening(name).1;
			let p = prompt(&json(&body(choice, tools)));
			let end = format!("<|start|>assistant to={to}<|message|>{open}");
			assert!(p.text.ends_with(&end), "{}", p.text);
			assert!(p.text.contains("Reasoning strength: 512.") && !p.thinking);
			if tools == TOOLS {
				assert!(p.ids.starts_with(&auto.ids));
			}
			let (l, _) = muse_server(&[Segment::text(&whole[open.len()..])]);
			let r = post(&l, "/v1/messages", &body(choice, tools));
			assert!(
				r.contains(r#""name":"ls","input":{"path":"/tmp"}"#)
					&& r.contains(r#""stop_reason":"tool_use""#)
					&& !r.contains(r#""type":"text""#),
				"{r}"
			);
		}
		let none = prompt(&json(&body(r#"{"type":"none"}"#, TOOLS)));
		assert!(!none.text.contains("function_calls"), "{}", none.text);
		// nothing to call
		let p = prompt(&json(&ask(r#""tool_choice":{"type":"any"}"#)));
		assert!(p.text.ends_with("to=user<|message|>"));
	}

	/// A spent budget ends the thinking: the model names the next recipient if it
	/// has functions, and answers if it thinks again.
	#[test]
	fn the_budget_ends_the_thinking() {
		let fed = |tools: &str, reply: &[Segment]| {
			let (mut l, _) = muse_server(reply);
			l.cache = prefixcache::Cache::new(prefixcache::Config::new(1 << 20, 100.0));
			let budget = r#""thinking":{"type":"enabled","budget_tokens":3}"#;
			let body = ask(&format!("{budget}{tools}"));
			let r = post(&l, "/v1/messages", &body);
			let n = prompt(&json(&body)).ids.len();
			let held = l.held().unwrap();
			(r, l.tok.decode(&held[n..], false))
		};
		// (the script goes on behind each token that was fed in its place)
		let filler = "Once upon a time there was a thought that did not end by itself.";
		let end = "<|eom|><|start|>assistant";
		let (r, all) = fed("", &reply(&[("self", filler)]));
		let to_user = format!(" to=self<|message|>Onc{end} to=user<|message|>");
		assert!(all.starts_with(&to_user), "{all}");
		assert!(r.contains(r#""thinking":"Onc""#), "{r}");

		let mut again = message("self", "Onc").to_vec();
		// what the closing takes the place of, then another thought
		again.push(Segment::text("-".repeat(2 + "assistant".len())));
		again.extend(message("self", filler));
		let (_, all) = fed(&format!(",{TOOLS}"), &again);
		let twice =
			format!(" to=self<|message|>Onc{end} to=self<|message|>{end} to=user<|message|>");
		assert!(all.starts_with(&twice), "{all}");
	}

	/// What a client sends back of a reply is the prompt that the engine has, so
	/// the next turn goes on from there.
	#[test]
	fn replies_come_back_as_the_model_wrote_them() {
		let (mut l, log) = muse_server(&reply(&[
			("self", "\nLook.\n\n"),
			("commentary", "Looking. "),
			("self", "Two."),
			("ls", &call("ls", &[("path", "/a\n b"), ("n", "2")])),
			("rm", &call("rm", &[])),
		]));
		l.cache = prefixcache::Cache::new(prefixcache::Config::new(1 << 20, 100.0));
		let first = ask(&format!(r#"{THINK},{TOOLS},"stream":true"#));
		let (b, _) = blocks(&post(&l, "/v1/messages", &first));
		let held = l.held().unwrap();
		let more = format!(
			r#",{{"role":"assistant","content":[{}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":{},"content":"a"}}]}}]}}"#,
			b.join(","),
			jstr(s(&json(&b[3]), "id"))
		);
		let next = first.strip_suffix("]}").unwrap().to_string() + &more;
		let p = prompt(&json(&next));
		assert!(p.ids.starts_with(&held), "{}", p.text);
		assert!(p.text.contains("<|start|>tool ls<|message|>"), "{}", p.text);
		post(&l, "/v1/messages", &next);
		let g = log.lock().unwrap();
		assert_eq!((g.resets, g.restores.len()), (1, 0));
	}

	/// `preserve_thinking` off: a tool loop keeps the thinking behind the last
	/// question.
	#[test]
	fn earlier_thinking_is_left_out() {
		let req = json(
			r#"{"preserve_thinking":false,"messages":[{"role":"user","content":"a"},
			{"role":"assistant","content":[{"type":"thinking","thinking":"OLD"}]},
			{"role":"assistant","content":[{"type":"thinking","thinking":"OLD"},{"type":"text","text":"b"}]},
			{"role":"user","content":"c"},
			{"role":"assistant","content":[{"type":"thinking","thinking":"NEW"},{"type":"tool_use","id":"1","name":"f","input":{}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"1","content":"d"}]}]}"#,
		);
		let t = prompt(&req).text;
		let turns = "<|start|>user<|message|>a<|eot|><|start|>assistant to=user<|message|>b<|eot|><|start|>user<|message|>c<|eot|><|start|>assistant to=self<|message|>NEW<|eom|>";
		assert!(t.contains(turns) && !t.contains("OLD"), "{t}");
	}

	#[test]
	fn efforts_by_name() {
		for (fields, want) in [
			("", None),
			(THINK, Some(tokenizer::Effort::Xhigh)),
			(
				r#""reasoning_effort":"medium""#,
				Some(tokenizer::Effort::Medium),
			),
			(
				r#""reasoning_effort":"minimal""#,
				Some(tokenizer::Effort::Low),
			),
			(
				r#""reasoning_effort":"max""#,
				Some(tokenizer::Effort::Xhigh),
			),
			(r#""reasoning_effort":"none""#, None),
			(
				r#""thinking":{"type":"adaptive"},"output_config":{"effort":"high"}"#,
				Some(tokenizer::Effort::High),
			),
		] {
			let p = prompt(&json(&format!(r#"{{{fields}}}"#)));
			let line = format!("Reasoning strength: {}.", strength(want));
			assert!(p.text.contains(&line), "{fields}: {}", p.text);
			assert_eq!(p.thinking, want.is_some(), "{fields}");
		}
	}

	#[test]
	fn calls_are_read_from_their_markup() {
		let specs = tools::specs_from_request(&json(&format!("{{{TOOLS}}}")), Family::Muse);
		let read = |raw: &str| -> Vec<String> {
			let calls = parse_calls(raw, &specs);
			let show = |c: &ParsedCall| format!("{}{}", c.name, c.input_json());
			calls.iter().map(show).collect()
		};
		// a string stays one, spaces and all; the others are JSON if they can be
		let args = [("path", "12"), ("n", "null"), ("o", "x"), ("new", "[1]")];
		assert_eq!(
			read(&call("ls", &args)),
			[r#"ls{"path":"12","n":null,"o":"x","new":[1]}"#]
		);
		// the format's own markup in a value
		let file = "a</atem:parameter> b\n</atem:invoke>\n<atem:invoke name=\"x\">";
		assert_eq!(
			read(&call("ls", &[("path", file), ("n", "1")])),
			[format!(r#"ls{{"path":{},"n":1}}"#, jstr(file))]
		);
		// names are escaped in the prompt
		assert_eq!(
			read(&call("a & <b>", &[("&quot;k&quot;", "v")])),
			[r#"a & <b>{"\"k\"":"v"}"#]
		);
		// a group that is not declared
		assert_eq!(
			read(&call("ls.ls", &[("path", "1")])),
			[r#"ls{"path":"1"}"#]
		);
		assert_eq!(read(&call("a.b", &[])), ["a.b{}"]);
		// two in one message, and one that is cut off
		let two = call("ls", &[("path", "a")]) + &call("rm", &[("path", "b")]);
		assert_eq!(read(&two), [r#"ls{"path":"a"}"#, r#"rm{"path":"b"}"#]);
		let cut = call("ls", &[("path", "a"), ("n", "12")]);
		let cut = &cut[..cut.find("2</").unwrap()];
		assert_eq!(read(cut), [r#"ls{"path":"a","n":1}"#]);
		assert!(read("ls /tmp").is_empty() && read("<atem:invoke name=\"ls").is_empty());
	}
}
