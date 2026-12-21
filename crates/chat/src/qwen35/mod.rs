//! Qwen3.8-27B on the discrete GPU, from the files of `cardbuild::qwen35::build`
//! (`docs/qwen38-27b.md`): 48 gated delta-net and 16 attention layers, each with a dense
//! feed-forward part, on a plain residual. All weights are in VRAM, and the keys and values in what
//! is left.
//!
//! - [`engine`]: from token ids to logits.
//! - [`layers`]: the layers, the output head and the sequence's state.
//! - [`weights`]: reading the files into VRAM.

pub mod engine;
pub mod layers;
pub mod weights;
