//! Music generation with ACE Music v1 Flash (`docs/music.md`): a language model writes a plan, a
//! score and music tokens, a diffusion transformer turns the tokens into a latent and a decoder that
//! into sound.
//!
//! - [`stages`], [`plan`]: what the language model writes, on the card by `lm`.
//! - [`guess`]: guesses at it, which save calls.
//! - [`cond`]: the texts that the transformer is conditioned on.
//! - [`noise`], [`flow`]: its initial noise and its sampler.
//! - [`dit`], [`tower`]: the transformer and its two text encoders on the card.
//! - [`decoder`]: from the latent to sound, on the card.
//! - [`filter`]: exchanges the decoder's repeating noise, on the card.
//! - [`wave`]: loudness and sound files.
//! - [`abc`], [`midi`]: the score as notes in time, and as a MIDI file.
//! - [`played`], [`spectrum`], [`instruments`]: what is played in a finished song, for its MIDI file.
//! - [`job`]: all of it for one song; [`state`]: what a retake goes on from.

pub mod abc;
pub mod cond;
pub mod config;
#[cfg(feature = "vulkan")]
pub mod decoder;
#[cfg(feature = "vulkan")]
pub mod dit;
pub mod filter;
pub mod flow;
pub mod guess;
pub mod instruments;
pub mod job;
#[cfg(feature = "vulkan")]
pub mod lm;
pub mod midi;
pub mod noise;
pub mod plan;
pub mod played;
pub mod spectrum;
pub mod stages;
pub mod state;
#[cfg(feature = "vulkan")]
pub mod tower;
pub mod wave;

/// Music tokens, and rows of the latent, a second.
pub const RATE: usize = 25;
/// Values of a row of the latent.
pub const LATENT: usize = 128;
/// The longest song in seconds.
pub const MAX_SECONDS: usize = 600;
/// Samples a second of each of the two channels, and those of a row of the latent.
pub const SAMPLES: usize = 48_000;
pub const HOP: usize = SAMPLES / RATE;

/// Whether `dir` is the directory of the original model.
pub fn is_checkpoint(dir: &std::path::Path) -> bool {
	["lm/loop", "dit", "decoder"]
		.iter()
		.all(|d| dir.join(d).join("config.json").is_file())
}

#[cfg(test)]
mod spv_tests {
	/// The committed SPIR-V is built from the committed GLSL (`src/shaders/build.sh`).
	#[test]
	fn spv_current() {
		offload::spvcheck::check(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")).unwrap();
	}
}
