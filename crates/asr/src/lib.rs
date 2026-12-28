//! Speech to text with Cohere Transcribe 2 (`docs/speech.md`): an encoder hears pieces of a recording, a small
//! decoder writes down what is said, and two heads on the encoder tell when.

use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(any(feature = "vulkan", test))]
mod again;
pub mod align;
#[cfg(feature = "vulkan")]
pub mod card;
pub mod config;
pub mod convert;
#[cfg(feature = "vulkan")]
pub mod decoder;
#[cfg(feature = "vulkan")]
pub mod encoder;
mod flac;
pub mod format;
pub mod job;
pub mod mel;
mod noise;
#[cfg(feature = "vulkan")]
mod open;
pub mod prompt;
mod resample;
#[cfg(feature = "vulkan")]
mod run;
pub mod sound;
#[cfg(feature = "vulkan")]
pub mod times;
mod wav;
#[cfg(feature = "vulkan")]
pub mod weights;

pub use config::is_checkpoint;

/// The model's name for people.
pub const NAME: &str = "Cohere Transcribe 2";

/// Threads of [`many`].
const THREADS: usize = 16;

/// What `f` makes of 0, 1, .., `n` - 1, by some threads. (`f` may use the worker pool.)
pub fn many<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
	if n == 1 {
		return vec![f(0)];
	}
	let next = AtomicUsize::new(0);
	let work = || {
		let mut own = Vec::new();
		loop {
			let i = next.fetch_add(1, Ordering::Relaxed);
			if i >= n {
				return own;
			}
			own.push((i, f(i)));
		}
	};
	let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
		let all: Vec<_> = (0..n.min(THREADS)).map(|_| s.spawn(work)).collect();
		let own = |t: std::thread::ScopedJoinHandle<_>| match t.join() {
			Ok(own) => own,
			Err(e) => std::panic::resume_unwind(e),
		};
		all.into_iter().flat_map(own).collect::<Vec<_>>()
	});
	all.sort_by_key(|a| a.0);
	all.into_iter().map(|a| a.1).collect()
}

#[cfg(test)]
mod spv_tests {
	/// The committed SPIR-V is built from the committed GLSL (`src/shaders/build.sh`).
	#[test]
	fn spv_current() {
		offload::spvcheck::check(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")).unwrap();
	}
}
