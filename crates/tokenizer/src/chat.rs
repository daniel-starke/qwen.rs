//! What a chat family is, as data: the tokens its prompts and replies are
//! built from, its thinking levels and their names, the turns that end a
//! reply, how system messages are placed, and the sampling its model cards
//! recommend. One value per family ([`QWEN38`], [`QWEN4`], [`MUSE`]); its
//! renderer is the family's own ([`crate::Tokenizer::build_prompt_with`],
//! [`crate::qwen4::render`], [`crate::muse::render`]).

use sampler::SampleParams;

use crate::{Effort, Thinking};

/// A chat family: the id the model's card, the engine and the server name it by.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Family {
	/// The template of Qwen3.8-27B and Qwen3.8-Flash-Next: one text, with
	/// markers recognized in it.
	#[default]
	Qwen38,
	/// Segments, with control tokens told apart by id ([`crate::qwen4`]).
	Qwen4,
	/// Muse-Glimmer's: segments, and a reply is messages to named recipients
	/// ([`crate::muse`]).
	Muse,
}

impl Family {
	pub fn format(self) -> &'static Format {
		match self {
			Family::Qwen38 => &QWEN38,
			Family::Qwen4 => &QWEN4,
			Family::Muse => &MUSE,
		}
	}
}

/// Where a request's system messages go.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum System {
	/// Joined into one system turn at the front.
	Front,
	/// Each a turn of its own, where it stands.
	InPlace,
}

/// The tokens that stand in for an image: `start`, one `pad` per token of the
/// image, `end`.
#[derive(Clone, Copy, Debug)]
pub struct ImageTokens {
	pub start: &'static str,
	pub pad: &'static str,
	pub end: &'static str,
}

/// A chat family's tokens, levels and defaults.
#[derive(Debug)]
pub struct Format {
	pub family: Family,
	/// Opens every turn: prompt checkpoints and shared prefixes are cut at it.
	pub turn_open: &'static str,
	/// Ends every turn.
	pub turn_close: &'static str,
	/// These four are one token each in the Qwen families; in [`MUSE`] they are
	/// a message's header and end, and a call's markup in text.
	pub think_open: &'static str,
	pub think_close: &'static str,
	/// What the server feeds to end a think block for the model (a spent
	/// `budget_tokens`), as the model itself writes it.
	pub think_end: &'static str,
	pub call_open: &'static str,
	pub call_close: &'static str,
	pub image: ImageTokens,
	/// Tokens that end a reply.
	pub stops: &'static [&'static str],
	/// The thinking levels the model knows, lowest first.
	pub levels: &'static [Effort],
	/// The level when thinking is on and no level is named.
	pub default_effort: Effort,
	/// The level of `--generate` and `--interactive` without `--think`.
	pub cli_effort: Effort,
	/// The names a request's effort fields may give and what each stands for
	/// (`None`: thinking off), and the error's list of them.
	pub request_names: &'static [(&'static str, Option<Effort>)],
	pub request_help: &'static str,
	/// The same for `--think`.
	pub cli_names: &'static [(&'static str, Option<Effort>)],
	pub system: System,
	/// The model cards' sampling with thinking off and on.
	pub sampling: [SampleParams; 2],
}

impl Format {
	/// The level of the request name `s`: `Some(None)` is thinking off.
	pub fn request_level(&self, s: &str) -> Option<Option<Effort>> {
		find(self.request_names, s)
	}

	/// `--think`'s value as thinking switches, preserving.
	pub fn thinking(&self, s: &str) -> Option<Thinking> {
		find(self.cli_names, s).map(|e| Thinking {
			effort: e.map(|e| self.fit(e)),
			preserve: true,
		})
	}

	/// `--think`'s names, for its error.
	pub fn cli_help(&self) -> String {
		let names: Vec<&str> = self.cli_names.iter().map(|(n, _)| *n).collect();
		names.join(", ")
	}

	/// `e` as one of the model's own levels: the nearest one, the higher of
	/// two.
	pub fn fit(&self, e: Effort) -> Effort {
		let rank = |e: Effort| e as i32;
		*self
			.levels
			.iter()
			.min_by_key(|&&l| ((rank(l) - rank(e)).abs(), -rank(l)))
			.unwrap_or(&e)
	}

	/// The model cards' sampling for thinking on or off.
	pub fn sampling(&self, think: bool) -> SampleParams {
		self.sampling[think as usize]
	}
}

fn find(names: &[(&str, Option<Effort>)], s: &str) -> Option<Option<Effort>> {
	names.iter().find(|(n, _)| *n == s).map(|(_, e)| *e)
}

const IMAGE: ImageTokens = ImageTokens {
	start: "<|vision_start|>",
	pad: "<|image_pad|>",
	end: "<|vision_end|>",
};

const STOPS: &[&str] = &["<|im_end|>", "<|endoftext|>"];

/// Qwen3.8's recommended sampling: non-thinking, thinking.
const SAMPLING: [SampleParams; 2] = [SampleParams::instruct(), SampleParams::thinking()];

/// Qwen3.8's template. Its `reasoning_effort` levels are `low`, `medium` and
/// `xhigh` (the default); other APIs' `high` and `max` are its `xhigh`.
pub const QWEN38: Format = Format {
	family: Family::Qwen38,
	turn_open: "<|im_start|>",
	turn_close: "<|im_end|>",
	think_open: "<think>",
	think_close: "</think>",
	think_end: "\n</think>\n\n",
	call_open: "<tool_call>",
	call_close: "</tool_call>",
	image: IMAGE,
	stops: STOPS,
	levels: &[Effort::Low, Effort::Medium, Effort::Xhigh],
	default_effort: Effort::Xhigh,
	// the template's open `<think>` with no instruction
	cli_effort: Effort::Medium,
	request_names: &[
		("low", Some(Effort::Low)),
		("medium", Some(Effort::Medium)),
		("high", Some(Effort::Xhigh)),
		("xhigh", Some(Effort::Xhigh)),
		("max", Some(Effort::Xhigh)),
	],
	request_help: "low, medium, high / xhigh / max",
	cli_names: &[
		("off", None),
		("none", None),
		("low", Some(Effort::Low)),
		("medium", Some(Effort::Medium)),
		("xhigh", Some(Effort::Xhigh)),
	],
	system: System::Front,
	sampling: SAMPLING,
};

/// Qwen4's format. Its levels are `low`, `high` (the default) and `xhigh`;
/// other APIs' `medium` is its `high`, `max` its `xhigh`, `minimal` its `low`.
pub const QWEN4: Format = Format {
	family: Family::Qwen4,
	turn_open: "<|im_start|>",
	turn_close: "<|im_end|>",
	think_open: "<think>",
	think_close: "</think>",
	think_end: "</think>",
	call_open: "<tool_call>",
	call_close: "</tool_call>",
	image: IMAGE,
	stops: STOPS,
	levels: &[Effort::Low, Effort::High, Effort::Xhigh],
	default_effort: Effort::High,
	cli_effort: Effort::High,
	request_names: &[
		("off", None),
		("none", None),
		("minimal", Some(Effort::Low)),
		("low", Some(Effort::Low)),
		("medium", Some(Effort::High)),
		("high", Some(Effort::High)),
		("xhigh", Some(Effort::Xhigh)),
		("max", Some(Effort::Xhigh)),
	],
	request_help: "off, low, medium / high, xhigh / max",
	cli_names: &[
		("off", None),
		("none", None),
		("low", Some(Effort::Low)),
		("medium", Some(Effort::High)),
		("high", Some(Effort::High)),
		("xhigh", Some(Effort::Xhigh)),
	],
	system: System::InPlace,
	sampling: SAMPLING,
};

/// Muse-Glimmer's format. Its levels are `low`, `medium`, `high` and `xhigh`
/// (the default); other APIs' `minimal` is its `low`, `max` its `xhigh`.
pub const MUSE: Format = Format {
	family: Family::Muse,
	turn_open: "<|start|>",
	turn_close: "<|eot|>",
	think_open: "<|start|>assistant to=self<|message|>",
	think_close: "<|eom|>",
	think_end: "<|eom|><|start|>assistant",
	call_open: "<atem:function_calls>",
	call_close: "</atem:function_calls>",
	image: ImageTokens {
		start: "<|image_start|>",
		pad: "<|patch|>",
		end: "<|image_end|>",
	},
	stops: &["<|eot|>", "<|end_of_text|>"],
	levels: &[Effort::Low, Effort::Medium, Effort::High, Effort::Xhigh],
	default_effort: Effort::Xhigh,
	cli_effort: Effort::Xhigh,
	request_names: &[
		("off", None),
		("none", None),
		("minimal", Some(Effort::Low)),
		("low", Some(Effort::Low)),
		("medium", Some(Effort::Medium)),
		("high", Some(Effort::High)),
		("xhigh", Some(Effort::Xhigh)),
		("max", Some(Effort::Xhigh)),
	],
	request_help: "off, low, medium, high, xhigh / max",
	cli_names: &[
		("off", None),
		("none", None),
		("low", Some(Effort::Low)),
		("medium", Some(Effort::Medium)),
		("high", Some(Effort::High)),
		("xhigh", Some(Effort::Xhigh)),
	],
	system: System::InPlace,
	sampling: [MUSE_SAMPLING; 2],
};

/// The model card's sampling, the same with thinking off.
const MUSE_SAMPLING: SampleParams = SampleParams {
	temperature: 1.0,
	top_p: 0.95,
	top_k: 64,
	..SampleParams::thinking()
};

#[cfg(test)]
mod tests {
	use super::*;

	/// Every name stands for one of the family's own levels.
	#[test]
	fn names_are_the_familys_levels() {
		for f in [&QWEN38, &QWEN4, &MUSE] {
			for (n, e) in f.request_names.iter().chain(f.cli_names) {
				assert!(e.is_none_or(|e| f.levels.contains(&e)), "{n}");
			}
			assert!(f.levels.contains(&f.default_effort));
			assert!(f.levels.contains(&f.cli_effort));
			for &l in f.levels {
				assert_eq!(f.fit(l), l);
			}
		}
		assert_eq!(QWEN38.fit(Effort::High), Effort::Xhigh);
		assert_eq!(QWEN4.fit(Effort::Medium), Effort::High);
		assert_eq!(QWEN4.thinking("medium").unwrap().effort, Some(Effort::High));
		assert_eq!(QWEN38.thinking("high"), None);
		assert_eq!(QWEN4.request_level("none"), Some(None));
		assert_eq!(QWEN38.request_level("none"), None);
	}
}
