//! Reading documents from images with GLM-OCR (`docs/ocr.md`): a vision tower makes embeddings of an
//! image, and a small language model writes what the image says.
//!
//! - [`config`]: the checkpoint's sizes.
//! - [`image`]: an image as the tower takes it.
//! - [`letters`]: how high its letters are, and how much it is enlarged for that.
//! - [`prompt`]: the tasks and their token ids.
//! - `card`: the kernels.
//! - `steps`: what a pass is made of, and running it.
//! - `weights`: the checkpoint in RAM, and in VRAM during a job.
//! - `tower`: the vision tower and the projector on the card.
//! - `text`: the language model on the card.
//! - [`regions`]: which parts of a page are read, and how.
//! - [`markdown`]: the parts of a page as one text.
//! - `layout`: the regions of a page, by a model of its own on the card.
//! - [`job`]: all of it for a number of images, by `read`.

#[cfg(feature = "vulkan")]
pub mod card;
pub mod config;
pub mod image;
pub mod job;
#[cfg(feature = "vulkan")]
pub mod layout;
pub mod letters;
pub mod markdown;
pub mod prompt;
#[cfg(feature = "vulkan")]
mod read;
pub mod regions;
#[cfg(feature = "vulkan")]
pub mod steps;
#[cfg(feature = "vulkan")]
pub mod text;
#[cfg(feature = "vulkan")]
pub mod tower;
#[cfg(feature = "vulkan")]
pub mod weights;

pub use config::is_checkpoint;
pub use regions::is_checkpoint as is_layout;

/// The model's name for people.
pub const NAME: &str = "GLM-OCR";

#[cfg(test)]
mod spv_tests {
	/// The committed SPIR-V is built from the committed GLSL (`src/shaders/build.sh`).
	#[test]
	fn spv_current() {
		offload::spvcheck::check(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")).unwrap();
	}
}
