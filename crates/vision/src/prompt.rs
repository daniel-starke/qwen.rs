//! The tokens that stand in for an image in a prompt.
//!
//! The rendered chat text carries, in each image's place,
//! `<|vision_start|>` + `grid.tokens()` x `<|image_pad|>` + `<|vision_end|>`.
//! After BPE encoding, the i-th run of `<|image_pad|>` ids is where the i-th
//! image's embeddings go; the engines re-check its length against the grid,
//! because a template or tokenizer change that dropped or merged a
//! placeholder would otherwise misalign every image in the prompt without
//! any error.

use tokenizer::Tokenizer;

/// Control tokens the vision splice needs, resolved once against the vocab.
pub struct VisionTokens {
	pub start: u32,
	pub end: u32,
	pub pad: u32,
}

impl VisionTokens {
	pub fn resolve(tok: &Tokenizer) -> Result<VisionTokens, String> {
		let get = |s: &str| {
			tok.token_id(s).ok_or_else(|| {
				format!("tokenizer: this model has no {s} token, so it cannot take images")
			})
		};
		Ok(VisionTokens {
			start: get("<|vision_start|>")?,
			end: get("<|vision_end|>")?,
			pad: get("<|image_pad|>")?,
		})
	}
}

/// The `<|vision_start|>` + N x `<|image_pad|>` + `<|vision_end|>` run that
/// stands in for one image in the rendered text.
pub fn placeholder(tokens: usize) -> String {
	let mut s = String::with_capacity(32 + tokens * 14);
	s.push_str("<|vision_start|>");
	for _ in 0..tokens {
		s.push_str("<|image_pad|>");
	}
	s.push_str("<|vision_end|>");
	s
}
