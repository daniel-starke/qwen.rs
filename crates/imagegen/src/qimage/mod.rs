//! Qwen-Image-2.1 (`docs/image.md`): text to image and edits with up to
//! [`pipeline::MAX_IMAGES`] condition images.
//!
//! The f32 reference of every stage on the cores, weights read from the BF16
//! checkpoint one layer at a time (`cardbuild::st::Checkpoint`): the text
//! encoder's prompt ([`te`], on the shared stack [`crate::te`]), the
//! transformer ([`dit`]), the VAE ([`vae`]), condition images ([`cond`],
//! through the vision tower of [`crate::cond`]); the Turbo schedule
//! ([`sched`]). The gates' reference data come from it.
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
pub mod cond;
pub mod config;
pub mod dit;
pub mod pipeline;
pub mod sched;
pub mod te;
pub mod vae;

pub use config::Config;
#[cfg(feature = "vulkan")]
pub use pipeline::Model;
pub use pipeline::MAX_IMAGES;
