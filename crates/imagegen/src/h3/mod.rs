//! MiniMax-H3-Image (`docs/h3image.md`): text to image and edits with up to
//! 16 reference images, on the same interfaces as Qwen-Image.
//!
//! The f32 reference of every stage on the cores, weights read from the BF16 /
//! F32 checkpoint one layer at a time: the text encoder (the Qwen3-VL stack of
//! [`crate::te`], 50 of 64 layers), the transformer ([`dit`]), the VAE
//! ([`vae`]), the packed sequence ([`layout`]). Gates: per-layer checks
//! against `scripts/h3refdump.py` dumps (`tests/h3ref.rs`).
//!
//! The model runs on the discrete GPU (`image.card`, feature `vulkan`): the
//! transformer ([`carddit`]), the VAE ([`cardvae`]), the build ([`cardbuild`]),
//! driven by [`pipeline`].

#[cfg(feature = "vulkan")]
pub mod cardbuild;
#[cfg(feature = "vulkan")]
pub mod carddit;
#[cfg(feature = "vulkan")]
pub mod cardvae;
pub mod config;
pub mod dit;
pub mod layout;
pub mod pipeline;
pub mod te;
pub mod vae;

pub use config::Config;
