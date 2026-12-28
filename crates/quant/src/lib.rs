//! Host-side support for the engines, builds and tools: the worker pool
//! (`parallel`), f16 conversion, the f32 reference kernels the float models
//! and checks use (attention, activations), run-time knobs, timing, energy and
//! CPU-time meters, progress lines, calibration fits, state snapshots, rows of BF16 and int8, the
//! Fourier transform, the recycling allocator and the trellis code's level
//! function.

pub mod act;
pub mod alloc;
pub mod attn;
pub mod calib;
pub mod cputime;
pub mod energy;
pub mod fft;
pub mod fp16;
pub mod knob;
pub mod lanes;
pub mod ltime;
pub mod packed;
pub mod parallel;
pub mod progress;
pub mod rng;
pub mod rows;
pub mod snap;
#[cfg(test)]
mod tests;
pub mod trellis;

pub use act::{conv_silu, silu_mul, silu_mul_assign};
pub use attn::{
	attn_block, attn_block_rows, attn_block_rows_k8, attn_causal, attn_causal_groups,
	f16_to_f32_slice, f32_to_f16_slice, kv_extend, KvElem, K8,
};
pub use fp16::{f32_to_fp16, fp16_to_f32};
pub use parallel::par_for;
pub use rows::{bf16_to_f32_slice, f32_to_i8_row};

/// An `out_dim`-long `Vec<f32>` whose contents are **not** initialized.
///
/// For outputs that a kernel writes completely before anything reads them,
/// where zeroing first is pure memset. Only use this where the very next operation
/// fills the whole buffer: an accumulating kernel (`o[j] += ..`) still needs
/// `vec![0.0; n]`.
#[inline]
#[allow(clippy::uninit_vec)] // deliberate: see above
pub fn uninit_vec(n: usize) -> Vec<f32> {
	let mut v: Vec<f32> = Vec::with_capacity(n);
	// SAFETY: `f32` has no invalid bit patterns and no `Drop`, the capacity is
	// exactly `n`, and every caller overwrites all `n` elements before reading.
	unsafe { v.set_len(n) };
	v
}

/// Runtime CPU/env feature gates, resolved **once**.
///
/// The kernels ask per call; a `std::env::var` on Windows is a
/// `GetEnvironmentVariableW` plus a `String` allocation each time.
pub(crate) struct Features {
	pub avx2: bool,
	pub f16c: bool,
}

pub(crate) fn features() -> &'static Features {
	static F: std::sync::OnceLock<Features> = std::sync::OnceLock::new();
	F.get_or_init(|| Features {
		avx2: is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
		f16c: is_x86_feature_detected!("f16c"),
	})
}
