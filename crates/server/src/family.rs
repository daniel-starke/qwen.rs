//! The chat families behind one trait: how a request becomes a prompt, and how
//! a reply is taken apart. The tokens and levels each family uses are its
//! [`Format`] (`tokenizer::chat`); the code that renders and parses is the
//! family's own (Qwen3.8: `render_qwen38`, `tools::parse_call`; Qwen4:
//! [`chatfmt`]; Muse-Glimmer: [`musefmt`]).

use tokenizer::chat::{Family, Format, MUSE, QWEN4};
use tokenizer::{Thinking, Tokenizer};

use crate::tools::{Choice, Mark, ParsedCall, ToolSpec};
use crate::{chatfmt, musefmt, tools, Json, Prompt};

/// What opens a prompt, for the prefixes other conversations share
/// ([`Codec::shared_cuts`]).
pub(crate) struct Opening {
	pub family: Family,
	/// The turns ahead of the conversation (the effort's, the tools', the
	/// client's system turns).
	pub system_turns: usize,
	/// Qwen3.8: one system turn holds the effort's instruction, the tools and
	/// the system text.
	pub tools: Vec<String>,
	pub think: Thinking,
	pub has_system: bool,
}

/// A chat family's renderer and reply parser.
pub(crate) trait Codec: Sync {
	/// Render `req` (Messages shape) with the server's thinking default `def`,
	/// `tools` (none when `tool_choice` is `none`) and, if `choice` asks for a
	/// call, the reply opened with it. `on_image` takes an image block and says
	/// how many tokens it needs; the prompt's `images` are the indices of the
	/// calls, in prompt order.
	fn render(
		&self,
		tok: &Tokenizer,
		req: &Json,
		def: Thinking,
		tools: &[ToolSpec],
		choice: &Choice,
		on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
	) -> Result<Prompt<usize>, String>;

	/// Where `ids` ends a prefix other conversations are likely to share,
	/// ascending, before [`crate::plan_cuts`] filters them.
	fn shared_cuts(&self, tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize>;

	/// The ids of the markers of a reply, when they are tokens and never text.
	fn controls(&self, tok: &Tokenizer) -> Option<Controls>;

	/// The calls in what stands between the call markers, or in a message to a
	/// function.
	fn parse_calls(&self, raw: &str, tools: &[ToolSpec]) -> Vec<ParsedCall>;

	/// The type a tool parameter's schema declares, for [`tools::coerce`];
	/// empty when the text decides.
	fn param_type(&self, schema: &Json) -> String;
}

/// The codec of `family`.
pub(crate) fn codec(family: Family) -> &'static dyn Codec {
	match family {
		Family::Qwen38 => &Qwen38,
		Family::Qwen4 => &Qwen4,
		Family::Muse => &Muse,
	}
}

/// Qwen3.8's template: one text, markers recognized in it.
struct Qwen38;

impl Codec for Qwen38 {
	fn render(
		&self,
		tok: &Tokenizer,
		req: &Json,
		def: Thinking,
		tools: &[ToolSpec],
		choice: &Choice,
		on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
	) -> Result<Prompt<usize>, String> {
		let forced = tools::forced_prefix(choice);
		crate::render_qwen38(tok, req, def, json(tools), forced, on_image)
	}

	fn shared_cuts(&self, tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize> {
		crate::shared_cuts_qwen38(tok, opening, ids)
	}

	fn controls(&self, _: &Tokenizer) -> Option<Controls> {
		None
	}

	fn parse_calls(&self, raw: &str, tools: &[ToolSpec]) -> Vec<ParsedCall> {
		tools::parse_call(raw, tools).into_iter().collect()
	}

	fn param_type(&self, schema: &Json) -> String {
		// A property with no `type` is legal JSON Schema (`enum`, `anyOf`,
		// `$ref`). "" means "guess from the text" in `coerce`.
		schema
			.get("type")
			.and_then(|t| t.as_str())
			.unwrap_or_default()
			.to_string()
	}
}

/// Qwen4's format: segments, control tokens told apart by id.
struct Qwen4;

impl Codec for Qwen4 {
	fn render(
		&self,
		tok: &Tokenizer,
		req: &Json,
		def: Thinking,
		tools: &[ToolSpec],
		choice: &Choice,
		on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
	) -> Result<Prompt<usize>, String> {
		let forced = tools::forced_prefix(choice);
		chatfmt::render(tok, req, def, &json(tools), forced, on_image)
	}

	fn shared_cuts(&self, tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize> {
		system_ends(tok, &QWEN4, opening, ids)
	}

	fn controls(&self, tok: &Tokenizer) -> Option<Controls> {
		Controls::new(tok, &QWEN4).ok()
	}

	fn parse_calls(&self, raw: &str, tools: &[ToolSpec]) -> Vec<ParsedCall> {
		chatfmt::parse_call(raw, tools).into_iter().collect()
	}

	fn param_type(&self, schema: &Json) -> String {
		chatfmt::schema_type(schema)
	}
}

/// Muse-Glimmer's format: segments, and replies of messages to named recipients.
struct Muse;

impl Codec for Muse {
	fn render(
		&self,
		tok: &Tokenizer,
		req: &Json,
		def: Thinking,
		tools: &[ToolSpec],
		choice: &Choice,
		on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
	) -> Result<Prompt<usize>, String> {
		musefmt::render(tok, req, def, tools, choice, on_image)
	}

	fn shared_cuts(&self, tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize> {
		system_ends(tok, &MUSE, opening, ids)
	}

	fn controls(&self, tok: &Tokenizer) -> Option<Controls> {
		Controls::of_messages(tok).ok()
	}

	fn parse_calls(&self, raw: &str, tools: &[ToolSpec]) -> Vec<ParsedCall> {
		musefmt::parse_calls(raw, tools)
	}

	fn param_type(&self, schema: &Json) -> String {
		chatfmt::schema_type(schema)
	}
}

/// The tools as the Qwen formats have them in the prompt.
fn json(tools: &[ToolSpec]) -> Vec<String> {
	tools.iter().map(|t| t.json.clone()).collect()
}

/// Where each of the opening's system turns ends.
fn system_ends(tok: &Tokenizer, f: &Format, opening: &Opening, ids: &[u32]) -> Vec<usize> {
	let turns = crate::turn_starts(tok, f, ids).skip(1);
	turns.take(opening.system_turns).collect()
}

/// The control tokens that structure a reply, by id.
pub struct Controls(Vec<(u32, Mark)>);

impl Controls {
	/// Those of a format with think blocks and calls between markers.
	pub fn new(tok: &Tokenizer, f: &Format) -> Result<Controls, String> {
		let marks = [
			(f.think_open, Mark::ThinkOpen),
			(f.think_close, Mark::ThinkClose),
			(f.call_open, Mark::CallOpen),
			(f.call_close, Mark::CallClose),
		];
		Controls::of(tok, &marks)
	}

	/// Those of messages to named recipients (Muse-Glimmer).
	pub fn of_messages(tok: &Tokenizer) -> Result<Controls, String> {
		let marks = [
			(MUSE.turn_open, Mark::Header),
			("<|message|>", Mark::Body),
			(MUSE.think_close, Mark::End),
		];
		Controls::of(tok, &marks)
	}

	fn of(tok: &Tokenizer, marks: &[(&str, Mark)]) -> Result<Controls, String> {
		let id = |s: &str| {
			tok.token_id(s)
				.ok_or_else(|| format!("tokenizer: this model has no {s} token"))
		};
		let ids = marks.iter().map(|&(s, m)| Ok((id(s)?, m)));
		ids.collect::<Result<_, String>>().map(Controls)
	}

	pub fn mark(&self, id: u32) -> Option<Mark> {
		self.0.iter().find(|(i, _)| *i == id).map(|(_, m)| *m)
	}
}
