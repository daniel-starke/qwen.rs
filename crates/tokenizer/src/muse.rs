//! Muse-Glimmer's chat format.
//!
//! Reference: the checkpoint's `chat_template.jinja`, reproduced id for id
//! (`tests/muse_reference.py`). What sets it apart from the Qwen formats:
//!
//! * An assistant's message names its **recipient**: `self` (thinking),
//!   `commentary` (what the user reads while the work goes on), `user` (the
//!   answer, which ends the turn) or a function (a call, one a message).
//!   `<|eom|>` stands between the messages of a turn, `<|eot|>` ends it.
//! * The markup of calls and results is text, not control tokens.
//! * What a message contains is changed: `<|` becomes `< |`, `<image>`
//!   becomes `< image>` ([`esc`]), names are escaped as in XML.
//! * Only control tokens are token boundaries. The text between two of them is
//!   one segment, whatever it is made of. It is encoded as text, so two parts of
//!   a message that spell a control token together stay text too, where the
//!   template would let them through.
//! * The system turn states the date: prompts of two days share no more than
//!   their first tokens.
//!
//! Left out: video, functions that are deferred or grouped in namespaces, time
//! stamps of messages, and `response_format`.

use super::hfjson::{self, J};
use super::qwen4::{Call, Part, Segment};
use super::Effort;

const BOS: &str = "<|begin_of_text|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";

/// A function the model may call.
pub struct Function {
	pub name: String,
	/// Empty: none.
	pub description: String,
	/// The JSON schema of its arguments, spelled as Python's `json.dumps` does.
	/// Empty: it takes none.
	pub parameters: String,
}

/// Whom an assistant's content is for, in a message without calls (before a
/// call it is always commentary).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum To {
	/// The answer. It ends the turn.
	#[default]
	User,
	/// The turn goes on in the next message.
	Commentary,
}

/// A message.
pub enum Turn {
	/// The first message's text joins the model's own system turn; a later one
	/// stays where it is.
	System(Vec<Part>),
	/// The same, by its other name.
	Developer(Vec<Part>),
	User(Vec<Part>),
	Assistant {
		/// The thinking ahead of the content (empty: none).
		reasoning: String,
		content: Vec<Part>,
		to: To,
		calls: Vec<Call>,
	},
	/// The result of a call. Without a `name` it has that of the call `id`, or
	/// the id itself if there is no such call.
	Tool {
		id: Option<String>,
		name: Option<String>,
		content: Vec<Part>,
	},
}

/// The number the system turn announces an effort by. Thinking off is the lowest
/// one's, with the reply opened behind the thinking ([`render`]).
pub fn strength(effort: Option<Effort>) -> u32 {
	match effort {
		None | Some(Effort::Low) => 8,
		Some(Effort::Medium) => 32,
		Some(Effort::High) => 256,
		Some(Effort::Xhigh) => 512,
	}
}

/// Render a conversation.
///
/// * `date`: today's as the system turn states it, `YYYY-MM-DD` ([`today`]).
/// * `generate`: end where the reply starts. The model names the recipient
///   itself, except with thinking off (`effort` is `None`) and no functions:
///   there the reply is opened to the user. The template knows no such switch;
///   with functions the model has to stay free to call one.
///
/// An error is a tool result that names no function.
pub fn render(
	turns: &[Turn],
	tools: &[Function],
	effort: Option<Effort>,
	date: Option<&str>,
	generate: bool,
) -> Result<Vec<Segment>, String> {
	let mut out = Out(Vec::new());
	let (own, rest) = match turns {
		[Turn::System(c) | Turn::Developer(c), rest @ ..] => (instructions(c), rest),
		_ => (Vec::new(), turns),
	};
	out.control(BOS);
	out.open("system");
	out.text(INTRO);
	if let Some(date) = date {
		out.text(&format!("\n\nCurrent date: {date}."));
	}
	if !own.is_empty() {
		out.text("\n\n");
		out.parts(&own);
	}
	if !tools.is_empty() {
		out.text("\n\n");
		out.text(TOOLS_HEAD);
		// (the metadata of the one group that functions without a namespace are in)
		out.text("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
		for f in tools {
			out.text(&function(f));
		}
		out.text(TOOLS_TAIL);
	}
	let announced = |p: &Part| match p {
		Part::Text(t) => t.to_lowercase().contains("reasoning strength:"),
		Part::Image(_) => false,
	};
	if !own.iter().any(announced) {
		out.text(&format!("\n\nReasoning strength: {}.", strength(effort)));
	}
	out.text("\n\n");
	out.text(&recipients(tools));
	out.control(EOT);

	for (i, turn) in rest.iter().enumerate() {
		match turn {
			Turn::System(c) => out.turn("system", c),
			Turn::Developer(c) => out.turn("developer", c),
			Turn::User(c) => out.turn("user", c),
			Turn::Tool { id, name, content } => {
				let name = result_name(turns, id.as_deref(), name.as_deref())
					.ok_or("a tool result without a name and without the id of its call")?;
				out.open(&format!("tool {}", esc_header(name)));
				out.text(&format!("<tool_output name=\"{}\">\n", esc_attr(name)));
				out.parts(&escaped(content));
				out.text("\n</tool_output>");
				out.control(EOT);
			}
			Turn::Assistant {
				reasoning,
				content,
				to,
				calls,
			} => {
				let content = escaped(content);
				if !reasoning.is_empty() {
					out.open("assistant to=self");
					out.text(&esc(reasoning));
					out.control(EOM);
				}
				if let Some((last, before)) = calls.split_last() {
					if !content.is_empty() {
						out.open("assistant to=commentary");
						out.parts(&content);
						out.control(EOM);
					}
					for c in before {
						out.call(c);
						out.control(EOM);
					}
					out.call(last);
					out.control(match rest.get(i + 1) {
						Some(Turn::Assistant { .. }) => EOM,
						_ => EOT,
					});
				} else if !content.is_empty() || reasoning.is_empty() {
					let (name, end) = match to {
						To::User => ("user", EOT),
						To::Commentary => ("commentary", EOM),
					};
					out.open(&format!("assistant to={name}"));
					out.parts(&content);
					out.control(end);
				}
			}
		}
	}
	if generate {
		if effort.is_none() && tools.is_empty() {
			out.open("assistant to=user");
		} else {
			out.control(START);
			out.text("assistant");
		}
	}
	Ok(out.0)
}

struct Out(Vec<Segment>);

impl Out {
	fn control(&mut self, token: &str) {
		self.0.push(Segment::control(token));
	}

	/// Text, one segment with the text before it.
	fn text(&mut self, text: &str) {
		match self.0.last_mut() {
			_ if text.is_empty() => {}
			Some(s) if !s.control => s.text.push_str(text),
			_ => self.0.push(Segment::text(text)),
		}
	}

	/// A message's header.
	fn open(&mut self, header: &str) {
		self.control(START);
		self.text(header);
		self.control(MESSAGE);
	}

	/// Parts that are [`escaped`].
	fn parts(&mut self, parts: &[Part]) {
		for p in parts {
			match p {
				Part::Text(t) => self.text(t),
				Part::Image(n) => self.control(&format!(
					"<|image_start|>{}<|image_end|>",
					"<|patch|>".repeat(*n)
				)),
			}
		}
	}

	fn turn(&mut self, role: &str, content: &[Part]) {
		self.open(role);
		self.parts(&escaped(content));
		self.control(EOT);
	}

	/// A call, up to its message's end.
	fn call(&mut self, c: &Call) {
		let c = &c.call;
		let (to, mut s) = call_opening(Some(&c.name));
		self.open(&format!("assistant to={to}"));
		for (k, v) in &c.args {
			s += &format!(
				"<atem:parameter name=\"{}\">{}</atem:parameter>\n",
				esc_attr(k),
				esc(v)
			);
		}
		self.text(&s);
		self.text("</atem:invoke>\n</atem:function_calls>");
	}
}

/// The recipient of a call's message and the start of its text, up to the
/// arguments. Without a `name` (some function has to be called, whichever) the
/// text ends where the name follows, and the recipient is the one that the system
/// turn has for all functions.
pub fn call_opening(name: Option<&str>) -> (String, String) {
	const OPEN: &str = "<atem:function_calls>\n<atem:invoke name=\"";
	match name {
		Some(n) => (esc_header(n), format!("{OPEN}{}\">\n", esc_attr(n))),
		None => ("tool".into(), OPEN.into()),
	}
}

/// Text of a message, a schema or an argument as the prompt has it: without
/// anything that looks like a control token or a placeholder of an image.
fn esc(s: &str) -> String {
	s.replace("<|", "< |")
		.replace("<image>", "< image>")
		.replace("<video>", "< video>")
}

/// A name in a message's header, which is one line.
fn esc_header(s: &str) -> String {
	esc(s).replace(['\r', '\n'], " ")
}

/// A name in the markup's quotes.
fn esc_attr(s: &str) -> String {
	esc_header(s)
		.replace('&', "&amp;")
		.replace('"', "&quot;")
		.replace('\'', "&#39;")
		.replace('<', "&lt;")
		.replace('>', "&gt;")
}

/// A name that the markup has in quotes ([`esc_attr`]'s reverse).
pub fn unesc_attr(s: &str) -> String {
	s.replace("&lt;", "<")
		.replace("&gt;", ">")
		.replace("&#39;", "'")
		.replace("&quot;", "\"")
		.replace("&amp;", "&")
}

/// A message's content, each part escaped by itself and texts that follow each
/// other joined; empty if there is nothing in it.
fn escaped(content: &[Part]) -> Vec<Part> {
	let mut out: Vec<Part> = Vec::new();
	for p in content {
		match (p, out.last_mut()) {
			(Part::Text(t), _) if t.is_empty() => {}
			(Part::Text(t), Some(Part::Text(before))) => before.push_str(&esc(t)),
			(Part::Text(t), _) => out.push(Part::Text(esc(t))),
			(Part::Image(n), _) => out.push(Part::Image(*n)),
		}
	}
	out
}

/// The caller's system text, which must not speak of the model's own setting by
/// its name.
fn instructions(content: &[Part]) -> Vec<Part> {
	let mut parts = escaped(content);
	for p in &mut parts {
		if let Part::Text(t) = p {
			*t = t
				.replace("Reasoning effort", "Reasoning strength")
				.replace("Reasoning Effort", "Reasoning Strength")
				.replace("reasoning effort", "reasoning strength")
				.replace("REASONING EFFORT", "REASONING STRENGTH");
		}
	}
	parts
}

/// The function a result is from. Of several calls with its id the last counts.
fn result_name<'a>(
	turns: &'a [Turn],
	id: Option<&'a str>,
	name: Option<&'a str>,
) -> Option<&'a str> {
	let calls = turns.iter().flat_map(|t| match t {
		Turn::Assistant { calls, .. } => &calls[..],
		_ => &[],
	});
	let called = || {
		let mut of_id = calls.filter(|c| id.is_some() && c.id.as_deref() == id);
		of_id.next_back().map(|c| c.call.name.as_str()).or(id)
	};
	name.filter(|n| !n.is_empty())
		.or_else(called)
		.filter(|n| !n.is_empty())
}

/// A function's line in the system turn. Its schema says that there are no other
/// arguments, unless it speaks of them itself.
fn function(f: &Function) -> String {
	const MORE: &str = "additionalProperties";
	let p = f.parameters.trim();
	let p = match hfjson::parse(p) {
		_ if p.is_empty() => None,
		Ok(J::Null) => None,
		Ok(J::Obj(o)) if o.is_empty() => None,
		Ok(j @ J::Obj(_)) if j.get(MORE).is_none() => p
			.strip_suffix('}')
			.map(|open| format!("{open}, \"{MORE}\": false}}")),
		_ => Some(p.to_string()),
	};
	let p = p.unwrap_or_else(|| {
		format!("{{\"type\": \"object\", \"properties\": {{}}, \"{MORE}\": false}}")
	});
	format!(
		"\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
		esc(&json_string(&f.name)),
		esc(&json_string(&f.description)),
		esc(&p)
	)
}

/// `s` as Python's `json.dumps(s, ensure_ascii=False)` writes it.
fn json_string(s: &str) -> String {
	let mut out = String::from("\"");
	for c in s.chars() {
		match c {
			'"' => out.push_str("\\\""),
			'\\' => out.push_str("\\\\"),
			'\n' => out.push_str("\\n"),
			'\r' => out.push_str("\\r"),
			'\t' => out.push_str("\\t"),
			'\x08' => out.push_str("\\b"),
			'\x0c' => out.push_str("\\f"),
			c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
			c => out.push(c),
		}
	}
	out.push('"');
	out
}

/// The end of the system turn: whom the model may write to.
fn recipients(tools: &[Function]) -> String {
	let (what, name) = match tools.first() {
		None => ("", String::new()),
		Some(f) => (
			"- \"tool\" or \"[tool name]\": the name of the tool to call.\n",
			format!("\"[func_name] (e.g., {})\", ", esc_header(&f.name)),
		),
	};
	format!("{RECIPIENTS}{what}{RECIPIENT_USER}\n# Valid recipients: \"self\", \"commentary\", {name}\"user\".")
}

/// Today's date where the machine stands, as [`render`] takes it (UTC's where
/// the system is not asked for the zone).
pub fn today() -> String {
	#[cfg(windows)]
	let (y, m, d) = {
		// SYSTEMTIME: year, month, weekday, day, hour, minute, second, ms
		#[link(name = "kernel32")]
		extern "system" {
			fn GetLocalTime(t: *mut [u16; 8]);
		}
		let mut t = [0u16; 8];
		// SAFETY: the call writes a SYSTEMTIME, eight u16
		unsafe { GetLocalTime(&mut t) };
		(t[0] as i64, t[1] as i64, t[3] as i64)
	};
	#[cfg(not(windows))]
	let (y, m, d) = {
		let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
		civil(t.map_or(0, |t| (t.as_secs() / 86400) as i64))
	};
	format!("{y:04}-{m:02}-{d:02}")
}

/// Year, month and day of the day `days` after 1970-01-01.
#[cfg(any(test, not(windows)))]
fn civil(days: i64) -> (i64, i64, i64) {
	// (years from March on, in eras of 400 years)
	let z = days + 719468;
	let era = z.div_euclid(146097);
	let doe = z.rem_euclid(146097);
	let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
	let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
	let mp = (5 * doy + 2) / 153;
	let m = if mp < 10 { mp + 3 } else { mp - 9 };
	(
		yoe + era * 400 + i64::from(m <= 2),
		m,
		doy - (153 * mp + 2) / 5 + 1,
	)
}

const INTRO: &str = "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";

const TOOLS_HEAD: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
"#;

const TOOLS_TAIL: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

const RECIPIENTS: &str = r#"Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
"#;

const RECIPIENT_USER: &str = r#"- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.
"#;

#[cfg(test)]
mod tests {
	use super::*;
	use crate::chat::MUSE;
	use crate::{Tokenizer, ToolCall};

	fn opt(j: &J, k: &str) -> Option<String> {
		match j.get(k) {
			Some(J::Str(s)) => Some(s.clone()),
			_ => None,
		}
	}

	fn s(j: &J, k: &str) -> String {
		opt(j, k).unwrap_or_else(|| panic!("no string {k}"))
	}

	fn arr<'a>(j: &'a J, k: &str) -> &'a [J] {
		match j.get(k) {
			Some(J::Arr(a)) => a,
			_ => panic!("no array {k}"),
		}
	}

	fn turn(j: &J) -> Turn {
		let content = arr(j, "content")
			.iter()
			.map(|p| match p {
				J::Str(s) => Part::Text(s.clone()),
				J::Num(n) => Part::Image(*n as usize),
				_ => panic!("not a part"),
			})
			.collect();
		match s(j, "role").as_str() {
			"system" => Turn::System(content),
			"developer" => Turn::Developer(content),
			"user" => Turn::User(content),
			"assistant" => Turn::Assistant {
				content,
				reasoning: s(j, "reasoning"),
				to: match opt(j, "to").as_deref() {
					Some("commentary") => To::Commentary,
					_ => To::User,
				},
				calls: arr(j, "calls")
					.iter()
					.map(|c| Call {
						id: opt(c, "id"),
						call: ToolCall {
							name: s(c, "name"),
							args: arr(c, "args")
								.iter()
								.map(|kv| match kv {
									J::Arr(kv) => match &kv[..] {
										[J::Str(k), J::Str(v)] => (k.clone(), v.clone()),
										_ => panic!("not two strings"),
									},
									_ => panic!("not a pair"),
								})
								.collect(),
						},
					})
					.collect(),
			},
			"tool" => Turn::Tool {
				id: opt(j, "id"),
				name: opt(j, "name"),
				content,
			},
			r => panic!("role {r}"),
		}
	}

	/// The checked-in cases, and the file `QWEN_TEST_MUSE_CASES` names.
	fn cases() -> Vec<J> {
		let mut texts = vec![include_str!("../tests/data/muse_chat.json").to_string()];
		if let Ok(f) = std::env::var("QWEN_TEST_MUSE_CASES") {
			texts.push(std::fs::read_to_string(f).unwrap());
		}
		let mut all = Vec::new();
		for t in texts {
			match hfjson::parse(&t).unwrap() {
				J::Arr(a) => all.extend(a),
				_ => panic!("not a list of cases"),
			}
		}
		all
	}

	fn rendered(c: &J) -> Vec<Segment> {
		let turns: Vec<Turn> = arr(c, "turns").iter().map(turn).collect();
		let tools: Vec<Function> = arr(c, "tools")
			.iter()
			.map(|f| Function {
				name: s(f, "name"),
				description: s(f, "description"),
				parameters: s(f, "parameters"),
			})
			.collect();
		render(
			&turns,
			&tools,
			MUSE.request_level(&s(c, "effort")).unwrap(),
			opt(c, "date").as_deref(),
			matches!(c.get("generate"), Some(J::Bool(true))),
		)
		.unwrap()
	}

	/// Byte for byte what the checkpoint's template renders, with control tokens
	/// in segments of their own and text segments between them, never two.
	#[test]
	fn text_matches_the_template() {
		for c in cases() {
			let name = s(&c, "name");
			let got = rendered(&c);
			let text: String = got.iter().map(|s| s.text.as_str()).collect();
			assert_eq!(text, s(&c, "text"), "{name}");
			for w in got.windows(2) {
				assert!(w[0].control || w[1].control, "{name}: {w:?}");
			}
			for s in &got {
				assert_eq!(s.control, s.text.starts_with("<|"), "{name}: {s:?}");
			}
		}
	}

	/// The ids, with the checkpoint's `tokenizer.json`
	/// (`QWEN_TEST_MUSE_TOKENIZER`; skipped without it).
	#[test]
	fn ids_match_the_template() {
		let path = std::env::var("QWEN_TEST_MUSE_TOKENIZER").unwrap_or_default();
		if path.is_empty() {
			eprintln!("ids_match_the_template: skipped (needs QWEN_TEST_MUSE_TOKENIZER)");
			return;
		}
		let tok = Tokenizer::from_hf_json(std::path::Path::new(&path)).unwrap();
		let (mut n, mut wrong) = (0, Vec::new());
		for c in cases() {
			let want: Vec<u32> = arr(&c, "ids")
				.iter()
				.map(|i| match i {
					J::Num(n) => *n as u32,
					_ => panic!("not an id"),
				})
				.collect();
			let got = tok.encode_segments(&rendered(&c));
			n += want.len();
			if got != want {
				let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
				let show = |ids: &[u32]| {
					let r = at.min(ids.len())..(at + 8).min(ids.len());
					format!("{:?} {:?}", &ids[r.clone()], tok.decode(&ids[r], false))
				};
				wrong.push(format!(
					"{} at {at}: {} instead of {}",
					s(&c, "name"),
					show(&got),
					show(&want)
				));
			}
		}
		eprintln!("{n} tokens, {} cases differ", wrong.len());
		assert!(wrong.is_empty(), "{:#?}", &wrong[..wrong.len().min(10)]);
	}

	/// Parts that make a control token only together are text.
	#[test]
	fn parts_cannot_spell_a_control_token() {
		let text = |t: &str| Part::Text(t.to_string());
		let turns = [Turn::User(vec![text("a<"), text("|eot|>b")])];
		let got = render(&turns, &[], None, None, false).unwrap();
		assert!(got.contains(&Segment::text("a<|eot|>b")));
	}

	#[test]
	fn a_result_needs_a_name() {
		let turns = [Turn::Tool {
			id: None,
			name: None,
			content: Vec::new(),
		}];
		assert!(render(&turns, &[], None, None, false).is_err());
	}

	#[test]
	fn dates() {
		assert_eq!(civil(0), (1970, 1, 1));
		assert_eq!(civil(11016), (2000, 2, 29));
		assert_eq!(civil(20810), (2026, 12, 23));
		assert_eq!(civil(20818), (2026, 12, 31));
		let t = today();
		assert!(t.len() == 10 && t.starts_with("20"), "{t}");
	}
}
