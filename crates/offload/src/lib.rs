//! The discrete GPU: [`card`], the device the engines, builds and image
//! models run their kernels on, and [`vram`], the one VRAM plan of the
//! process (the 15.5 GiB cap and the budget `VK_EXT_memory_budget` grants).

#[cfg(feature = "vulkan")]
pub mod card;
pub mod spvcheck;
pub mod vram;
