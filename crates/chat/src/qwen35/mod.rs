//! Qwen3.8-27B on the discrete GPU, from the files of `cardbuild::qwen35::build`
//! (`docs/qwen38-27b.md`): 48 gated delta-net and 16 attention layers, each with a dense
//! feed-forward part, on a plain residual. All weights are in VRAM, and the keys and values in what
//! is left.
//!
//! Loyal-6GB is the same model in ternary weights (`docs/loyal.md`). Muse-Glimmer-1.5-30B, from the files
//! of `cardbuild::muse::build`, has attention in all layers, three of four to a window (`layers::muse`).
//!
//! - [`engine`]: from token ids to logits.
//! - [`layers`]: the layers, the output head and the sequence's state.
//! - [`sizes`]: how large the models are, and which layers they have.
//! - [`weights`]: reading the files into VRAM.

pub mod engine;
pub mod layers;
mod loyal;
pub mod sizes;
pub mod weights;

/// How the saved states of this engine lie in their files (`shaders/pages.glsl`). To be changed with that: the
/// server takes no state from disk that was saved under another name.
pub const STATES: &str = "values in blocks of 64";
