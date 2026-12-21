//! Qwen4's chat format.
//!
//! Reference: `encoding_qwen4.py` of the checkpoint, reproduced id for id
//! (`tests/qwen4_reference.py`). The vocabulary is Qwen3.8's; the format is
//! not, and it is defined on **segments**, not on one string:
//!
//! * Only the protocol's own markup is encoded with control tokens. What a
//!   message contains is encoded without them, so a `<think>` in a user's text
//!   or an `<|im_end|>` in a tool result stays text.
//! * Segment boundaries are token boundaries. Two text parts of one message are
//!   two segments, and joining them first can give other ids.
//!
//! [`render`] returns the segments, [`Tokenizer::encode_segments`] their ids.

use std::collections::HashMap;

use super::chat::QWEN4;
use super::{Effort, Tokenizer, ToolCall};

/// The effort as the first system turn announces it: `off`, or the level
/// ([`QWEN4`]'s, the nearest one for another).
pub fn effort_name(effort: Option<Effort>) -> &'static str {
	effort.map_or("off", |e| QWEN4.fit(e).name())
}

/// One piece of a message's content.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Part {
	Text(String),
	/// An image, as the number of `<|image_pad|>` tokens it takes.
	Image(usize),
}

/// A past function call, with the id its result refers to.
pub struct Call {
	pub id: Option<String>,
	pub call: ToolCall,
}

pub enum Turn {
	/// Stays where it is; there may be several.
	System(Vec<Part>),
	User(Vec<Part>),
	Assistant {
		content: Vec<Part>,
		/// The turn's thinking (empty: none).
		reasoning: String,
		calls: Vec<Call>,
	},
	/// The result of the call `id`.
	Tool {
		id: Option<String>,
		content: Vec<Part>,
	},
}

/// A piece of a rendered prompt. Its ends are token boundaries.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Segment {
	pub text: String,
	/// Control tokens are recognized in `text` (the protocol's markup), or are
	/// text like any other (a message's content).
	pub control: bool,
}

impl Segment {
	pub fn control(text: impl Into<String>) -> Segment {
		Segment {
			text: text.into(),
			control: true,
		}
	}

	pub fn text(text: impl Into<String>) -> Segment {
		Segment {
			text: text.into(),
			control: false,
		}
	}
}

impl Tokenizer {
	/// The ids of a segmented prompt, without a BOS.
	pub fn encode_segments(&self, segments: &[Segment]) -> Vec<u32> {
		let mut ids = Vec::new();
		for s in segments {
			if s.control {
				self.encode_control_into(&s.text, &mut ids);
			} else {
				self.encode_plain_into(&s.text, &mut ids);
			}
		}
		ids
	}
}

/// Render a conversation. `effort` is announced in the first system turn
/// (`None`: off, the reply starts behind an empty think block).
///
/// * `tools`: one JSON text per tool, `{"type": "function", "function": ...}`.
///   They join the effort in the first system turn; the caller's system text
///   is a turn of its own.
/// * `preserve`: past assistant turns keep their thinking. Without it, the ones
///   before the last user turn have an empty think block; a tool loop after it
///   keeps its own.
/// * `generate`: end on the assistant header with the think block open, or
///   closed and empty when off.
pub fn render(
	turns: &[Turn],
	tools: &[String],
	effort: Option<Effort>,
	preserve: bool,
	generate: bool,
) -> Vec<Segment> {
	let mut out = Out(Vec::new());
	out.control("<|im_start|>system\n");
	out.text(&format!(
		"Reasoning effort is set to {}.",
		effort_name(effort)
	));
	if !tools.is_empty() {
		out.control("\n\n");
		out.control(TOOLS_HEAD);
		for t in tools {
			out.text(t);
			out.control("\n");
		}
		out.control(TOOLS_TAIL);
		out.control("<tool_call>\n");
		out.text(TOOLS_EXAMPLE);
		out.control("</tool_call>");
	}
	out.control("<|im_end|>\n");

	let last_user = turns.iter().rposition(|t| matches!(t, Turn::User(_)));
	for i in render_order(turns) {
		match &turns[i] {
			Turn::System(content) => {
				out.control("<|im_start|>system\n");
				out.parts(content);
				out.control("<|im_end|>\n");
			}
			Turn::User(content) => {
				out.control("<|im_start|>user\n");
				out.parts(content);
				out.control("<|im_end|>\n");
			}
			Turn::Assistant {
				content,
				reasoning,
				calls,
			} => {
				out.control("<|im_start|>assistant\n");
				out.control("<think>");
				if preserve || last_user.is_none_or(|u| i > u) {
					out.text(reasoning.trim_matches(is_space));
				}
				out.control("</think>");
				out.parts(&trimmed(content));
				for c in calls {
					out.control("<tool_call>\n");
					// One segment for the whole body: the names continue the
					// markup's tokens (`=b` + `ash`).
					out.text(&c.call.body());
					out.control("</tool_call>");
				}
				out.control("<|im_end|>");
				out.control("\n");
			}
			Turn::Tool { content, .. } => {
				out.control("<|im_start|>tool\n");
				out.parts(content);
				out.control("\n<|im_end|>\n");
			}
		}
	}
	if generate {
		out.control("<|im_start|>assistant\n");
		out.control("<think>");
		if effort.is_none() {
			out.control("</think>");
		}
	}
	out.0
}

struct Out(Vec<Segment>);

impl Out {
	fn control(&mut self, text: &str) {
		self.0.push(Segment::control(text));
	}

	fn text(&mut self, text: &str) {
		if !text.is_empty() {
			self.0.push(Segment::text(text));
		}
	}

	fn parts(&mut self, parts: &[Part]) {
		for p in parts {
			match p {
				Part::Text(t) => self.text(t),
				Part::Image(n) => self.control(&format!(
					"<|vision_start|>{}<|vision_end|>",
					"<|image_pad|>".repeat(*n)
				)),
			}
		}
	}
}

/// Whitespace as Python's `str.strip` sees it: Unicode's and the four
/// separators U+001C to U+001F.
fn is_space(c: char) -> bool {
	c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// An assistant's content without the whitespace at its two ends, up to the
/// first and from the last image. Whitespace inside, also next to an image,
/// stays.
fn trimmed(content: &[Part]) -> Vec<Part> {
	let mut parts = content.to_vec();
	for p in parts.iter_mut() {
		let Part::Text(t) = p else { break };
		*t = t.trim_start_matches(is_space).to_string();
		if !t.is_empty() {
			break;
		}
	}
	for p in parts.iter_mut().rev() {
		let Part::Text(t) = p else { break };
		t.truncate(t.trim_end_matches(is_space).len());
		if !t.is_empty() {
			break;
		}
	}
	parts
}

/// The order `turns` are rendered in: theirs, with each run of tool results
/// sorted by the calls of the assistant turn before it. A run with a result
/// that names no known call stays as it is. Of calls with the same id the first
/// counts.
pub fn render_order(turns: &[Turn]) -> Vec<usize> {
	let mut order = Vec::with_capacity(turns.len());
	let mut calls_by_id: HashMap<&str, usize> = HashMap::new();
	let mut i = 0;
	while i < turns.len() {
		if let Turn::Assistant { calls, .. } = &turns[i] {
			calls_by_id.clear();
			for (n, c) in calls.iter().enumerate() {
				if let Some(id) = &c.id {
					calls_by_id.entry(id).or_insert(n);
				}
			}
		}
		let mut run: Vec<(Option<usize>, usize)> = Vec::new();
		while let Some(Turn::Tool { id, .. }) = turns.get(i) {
			let call = id.as_deref().and_then(|id| calls_by_id.get(id).copied());
			run.push((call, i));
			i += 1;
		}
		if run.is_empty() {
			order.push(i);
			i += 1;
			continue;
		}
		if run.iter().all(|(call, _)| call.is_some()) {
			run.sort(); // by call, then as sent
		}
		order.extend(run.iter().map(|&(_, i)| i));
	}
	order
}

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";

const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";

const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

#[cfg(test)]
mod tests {
	use super::*;
	use crate::hfjson::{self, J};

	fn s<'a>(j: &'a J, k: &str) -> &'a str {
		match j.get(k) {
			Some(J::Str(s)) => s,
			_ => panic!("no string {k}"),
		}
	}

	fn arr<'a>(j: &'a J, k: &str) -> &'a [J] {
		match j.get(k) {
			Some(J::Arr(a)) => a,
			_ => panic!("no array {k}"),
		}
	}

	fn flag(j: &J, k: &str) -> bool {
		matches!(j.get(k), Some(J::Bool(true)))
	}

	fn id(j: &J) -> Option<String> {
		match j.get("id") {
			Some(J::Str(s)) => Some(s.clone()),
			_ => None,
		}
	}

	fn text(j: &J) -> String {
		match j {
			J::Str(s) => s.clone(),
			_ => panic!("not a string"),
		}
	}

	fn num(j: &J) -> usize {
		match j {
			J::Num(n) => *n as usize,
			_ => panic!("not a number"),
		}
	}

	fn turn(j: &J) -> Turn {
		let content = arr(j, "content")
			.iter()
			.map(|p| match p {
				J::Str(s) => Part::Text(s.clone()),
				n => Part::Image(num(n)),
			})
			.collect();
		match s(j, "role") {
			"system" => Turn::System(content),
			"user" => Turn::User(content),
			"assistant" => Turn::Assistant {
				content,
				reasoning: s(j, "reasoning").to_string(),
				calls: arr(j, "calls")
					.iter()
					.map(|c| Call {
						id: id(c),
						call: ToolCall {
							name: s(c, "name").to_string(),
							args: arr(c, "args")
								.iter()
								.map(|kv| match kv {
									J::Arr(kv) => (text(&kv[0]), text(&kv[1])),
									_ => panic!("not a pair"),
								})
								.collect(),
						},
					})
					.collect(),
			},
			"tool" => Turn::Tool { id: id(j), content },
			r => panic!("role {r}"),
		}
	}

	/// The checked-in cases, and the file `QWEN_TEST_QWEN4_CASES` names.
	fn cases() -> Vec<J> {
		let mut texts = vec![include_str!("../tests/data/qwen4_chat.json").to_string()];
		if let Ok(f) = std::env::var("QWEN_TEST_QWEN4_CASES") {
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
		let tools: Vec<String> = arr(c, "tools").iter().map(text).collect();
		render(
			&turns,
			&tools,
			QWEN4.request_level(s(c, "effort")).unwrap(),
			flag(c, "preserve"),
			flag(c, "generate"),
		)
	}

	/// Segment for segment what the checkpoint's encoder renders. Its images
	/// have one pad, which its processor expands later.
	#[test]
	fn segments_match_the_reference_encoder() {
		for c in cases() {
			let want: Vec<Segment> = arr(&c, "segments")
				.iter()
				.map(|x| match x {
					J::Arr(x) => Segment {
						control: num(&x[0]) == 1,
						text: text(&x[1]),
					},
					_ => panic!("not a segment"),
				})
				.collect();
			let mut got = rendered(&c);
			for g in got.iter_mut() {
				if g.control && g.text.starts_with("<|vision_start|>") {
					g.text = "<|vision_start|><|image_pad|><|vision_end|>".to_string();
				}
			}
			assert_eq!(got, want, "{}", s(&c, "name"));
		}
	}

	/// The ids, with the checkpoint's `tokenizer-compat/tokenizer.json`
	/// (`QWEN_TEST_QWEN4_TOKENIZER`; skipped without it).
	#[test]
	fn ids_match_the_reference_encoder() {
		let path = std::env::var("QWEN_TEST_QWEN4_TOKENIZER").unwrap_or_default();
		if path.is_empty() {
			eprintln!("ids_match_the_reference_encoder: skipped (needs QWEN_TEST_QWEN4_TOKENIZER)");
			return;
		}
		let tok = Tokenizer::from_hf_json(std::path::Path::new(&path)).unwrap();
		let (mut n, mut wrong) = (0, Vec::new());
		for c in cases() {
			let want: Vec<u32> = arr(&c, "ids").iter().map(|i| num(i) as u32).collect();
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
}
