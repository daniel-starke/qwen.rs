//! Image generation: Qwen-Image-2.1 ([`qimage`], `docs/image.md`) and
//! MiniMax-H3-Image ([`h3`], `docs/h3image.md`), one model per path
//! ([`model`]), behind one job interface ([`job`]).
//!
//! Shared by the models: the Qwen3-VL text stack both use as text encoder
//! ([`te`], its config in [`config`]), condition images and the vision
//! tower over them ([`cond`]), row-wise f32 ops and the quantized matmul
//! ([`ops`]), torch-compatible noise ([`rng`]), the converted-weight cache
//! ([`wcache`]) and the
//! reference dumps of the gates ([`refdump`]). With the feature `vulkan` the
//! discrete GPU's layers (`card`) and the text encoder on them (`cardte`).

#[cfg(feature = "vulkan")]
pub mod card;
#[cfg(feature = "vulkan")]
pub mod cardte;
pub mod cond;
pub mod config;
pub mod h3;
pub mod job;
pub mod model;
pub mod ops;
pub mod qimage;
pub mod refdump;
pub mod te;

/// VRAM that a job of the card backend asks a chat model in the same process for.
pub const VRAM: u64 = 6 << 30;

/// The parts of an image model's build (`--card-parts`), in order.
pub const PARTS: [&str; 2] = ["te", "dit"];

/// Whether `parts` (comma-separated) names only [`PARTS`]; else the error, with the list.
pub fn check_parts(parts: &str) -> Result<(), String> {
	match parts.split(',').find(|p| !PARTS.contains(p)) {
		Some(p) => Err(format!(
			"--card-parts: {p:?} is not a part of an image build ({})",
			PARTS.join(",")
		)),
		None => Ok(()),
	}
}

pub use quant::rng;

pub use job::{steps_done, ImageSrc, Options, Output, MAX_STEPS};
#[cfg(feature = "vulkan")]
pub use model::build;
pub use model::{generate, ImageModel, Info, Kind, Texts};

#[cfg(test)]
mod spv_tests {
	/// The committed SPIR-V is built from the committed GLSL (`src/shaders/build.sh`).
	#[test]
	fn spv_current() {
		offload::spvcheck::check(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")).unwrap();
	}
}
