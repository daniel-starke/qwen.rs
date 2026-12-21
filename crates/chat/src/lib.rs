//! The models that run on the discrete GPU alone, from the files `cardbuild` writes:
//! Qwen4-35B-A3B and Qwen3.8-Flash-Next (`docs/qwen4.md`, sequences of up to 1048576
//! positions), and Qwen3.8-27B, whose layers are others ([`qwen35`], `docs/qwen38-27b.md`).
//!
//! - [`engine`]: from token ids to logits.
//! - [`session`]: an engine of either kind that goes on after the card was lost.
//! - [`state`]: a sequence's state for prefix caches.
//! - [`embeds`]: the tokens' embeddings, images' among them.
//! - [`config`]: the card file (`model.card`) that names the model's parts.
//! - [`model`]: what the model of a card file is (name, chat format, context, drafters).
//! - [`places`]: which routed experts are in VRAM, and in which slot.
//! - [`experts`]: the routed experts' memory: all in RAM, as many as fit in
//!   VRAM too, and the table that tells the kernels where each one is.
//! - [`weights`]: reading the files into RAM and VRAM.
//! - [`recent`]: which experts in VRAM make room for those a text misses.
//! - [`layers`]: the layers, the output head and the sequence's state.
//! - [`vision`]: the vision tower.

pub mod config;
#[cfg(feature = "vulkan")]
pub mod embeds;
#[cfg(feature = "vulkan")]
pub mod engine;
#[cfg(feature = "vulkan")]
pub mod experts;
#[cfg(feature = "vulkan")]
pub mod layers;
pub mod model;
#[cfg(feature = "vulkan")]
pub(crate) mod pending;
pub mod places;
#[cfg(feature = "vulkan")]
pub mod qwen35;
pub mod recent;
#[cfg(feature = "vulkan")]
pub mod session;
#[cfg(feature = "vulkan")]
pub mod state;
#[cfg(feature = "vulkan")]
pub mod vision;
#[cfg(feature = "vulkan")]
pub mod weights;

#[cfg(test)]
mod spv_tests {
	/// The committed SPIR-V is built from the committed GLSL (`src/shaders/build.sh`).
	#[test]
	fn spv_current() {
		offload::spvcheck::check(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")).unwrap();
	}
}
