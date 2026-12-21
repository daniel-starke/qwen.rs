//! The chat families behind one trait: how a request becomes a prompt, and how
//! a reply is taken apart. The tokens and levels each family uses are its
//! [`Format`] (`tokenizer::chat`); the code that renders and parses is the
//! family's own (Qwen3.8: `render_qwen38`, `tools::parse_call`; Qwen4:
//! [`chatfmt`]).

use tokenizer::chat::{Family, Format, QWEN38, QWEN4};
use tokenizer::{Thinking, Tokenizer};

use crate::tools::{Mark, ParsedCall, ToolSpec};
use crate::{chatfmt, tools, Json, Prompt};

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
	fn format(&self) -> &'static Format;

	/// Render `req` (Messages shape) with the server's thinking default `def`,
	/// `tools` (their JSON, none when
	/// `tool_choice` is `none`) and the reply opened with `forced`
	/// ([`tools::forced_prefix`]). `on_image` takes an image block and says
	/// how many tokens it needs; the prompt's `images` are the indices of the
	/// calls, in prompt order.
	fn render(
		&self,
		tok: &Tokenizer,
		req: &Json,
		def: Thinking,
		tools: Vec<String>,
		forced: String,
		on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
	) -> Result<Prompt<usize>, String>;

	/// Where `ids` ends a prefix other conversations are likely to share,
	/// ascending, before [`crate::plan_cuts`] filters them.
	fn shared_cuts(&self, tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize>;

	/// The ids of the markers of a reply, when they are tokens and never text.
	fn controls(&self, tok: &Tokenizer) -> Option<Controls>;

	/// A call from what stands between the call markers.
	fn parse_call(&self, raw: &str, tools: &[ToolSpec]) -> Option<ParsedCall>;

	/// The type a tool parameter's schema declares, for [`tools::coerce`];
	/// empty when the text decides.
	fn param_type(&self, schema: &Json) -> String;
}

/// The codec of `family`.
pub(crate) fn codec(family: Family) -> &'static dyn Codec {
	match family {
		Family::Qwen38 => &Qwen38,
		Family::Qwen4 => &Qwen4,
	}
}

/// Qwen3.8's template: one text, markers recognized in it.
struct Qwen38;

impl Codec for Qwen38 {
	fn format(&self) -> &'static Format {
		&QWEN38
	}

	fn render(
		&self,
		tok: &Tokenizer,
		req: &Json,
		def: Thinking,
		tools: Vec<String>,
		forced: String,
		on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
	) -> Result<Prompt<usize>, String> {
		crate::render_qwen38(tok, req, def, tools, forced, on_image)
	}

	fn shared_cuts(&self, tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize> {
		crate::shared_cuts_qwen38(tok, opening, ids)
	}

	fn controls(&self, _: &Tokenizer) -> Option<Controls> {
		None
	}

	fn parse_call(&self, raw: &str, tools: &[ToolSpec]) -> Option<ParsedCall> {
		tools::parse_call(raw, tools)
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
	fn format(&self) -> &'static Format {
		&QWEN4
	}

	fn render(
		&self,
		tok: &Tokenizer,
		req: &Json,
		def: Thinking,
		tools: Vec<String>,
		forced: String,
		on_image: &mut dyn FnMut(imgio::Image) -> Result<usize, String>,
	) -> Result<Prompt<usize>, String> {
		chatfmt::render(tok, req, def, &tools, forced, on_image)
	}

	fn shared_cuts(&self, tok: &Tokenizer, opening: &Opening, ids: &[u32]) -> Vec<usize> {
		crate::turn_starts(tok, &QWEN4, ids)
			.skip(1)
			.take(opening.system_turns)
			.collect()
	}

	fn controls(&self, tok: &Tokenizer) -> Option<Controls> {
		Controls::new(tok, &QWEN4).ok()
	}

	fn parse_call(&self, raw: &str, tools: &[ToolSpec]) -> Option<ParsedCall> {
		chatfmt::parse_call(raw, tools)
	}

	fn param_type(&self, schema: &Json) -> String {
		chatfmt::schema_type(schema)
	}
}

/// The ids of the control tokens that structure a reply.
pub struct Controls {
	think_open: u32,
	pub think_close: u32,
	call_open: u32,
	call_close: u32,
}

impl Controls {
	pub fn new(tok: &Tokenizer, f: &Format) -> Result<Controls, String> {
		let id = |s: &str| {
			tok.token_id(s)
				.ok_or_else(|| format!("tokenizer: this model has no {s} token"))
		};
		Ok(Controls {
			think_open: id(f.think_open)?,
			think_close: id(f.think_close)?,
			call_open: id(f.call_open)?,
			call_close: id(f.call_close)?,
		})
	}

	pub fn mark(&self, id: u32) -> Option<Mark> {
		match id {
			i if i == self.think_open => Some(Mark::ThinkOpen),
			i if i == self.think_close => Some(Mark::ThinkClose),
			i if i == self.call_open => Some(Mark::CallOpen),
			i if i == self.call_close => Some(Mark::CallClose),
			_ => None,
		}
	}
}
