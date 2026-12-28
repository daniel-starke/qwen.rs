//! What `--generate` and `--interactive` share on every engine: the options
//! of a run and the pieces of the generation prompt that `--think` and
//! `--no-preserve-thinking` change.

use std::io::Write;

use sampler::SampleParams;
use tokenizer::{Thinking, Tokenizer};

/// Everything a generation run needs beyond the model itself.
pub struct GenOptions {
	pub max_new: usize,
	pub params: SampleParams,
	pub seed: u64,
	/// Cap on merged tokens per image; none: the model's (`VisCfg::cap`).
	pub max_image_tokens: Option<usize>,
	/// The chat template's thinking switches (`--think`,
	/// `--no-preserve-thinking`).
	pub think: Thinking,
}

/// What a chat turn adds after the user turn, split where `--interactive`
/// with `preserve: false` rewinds to: the assistant header, then the rest of
/// the generation prompt (the open `<think>\n`, or the closed empty block).
pub fn open_parts(think: Thinking) -> (&'static str, &'static str) {
	let open = think.open();
	(
		Tokenizer::ASSISTANT_OPEN,
		&open[Tokenizer::ASSISTANT_OPEN.len()..],
	)
}

/// The line `--think` prints after the prompt, so the transcript shows the
/// block the template opened.
pub fn print_open(think: Thinking) {
	if think.enabled() {
		println!("<think>");
		std::io::stdout().flush().ok();
	}
}
