//! Writing down a number of recordings: what a caller gives and gets. `run.rs` does it on the card.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use crate::align::Trouble;
use crate::prompt::Language;
use crate::sound::Sound;

#[cfg(feature = "vulkan")]
pub use crate::{open::Opening, run::Model};

/// A recording.
#[derive(Debug, Clone)]
pub enum Source {
	File(PathBuf),
	/// a file's bytes
	Bytes(Vec<u8>),
}

/// What a file counts at most that is not read into RAM as it is, a video for instance.
const OTHER: u64 = 32 << 20;

impl Source {
	/// The size of its file, as far as that tells the room that its sound takes.
	pub fn bytes(&self) -> u64 {
		match self {
			Source::File(p) => {
				// (one that is not there takes no room)
				let n = std::fs::metadata(p).map_or(0, |m| m.len());
				let own =
					|e: &std::ffi::OsStr| ["wav", "flac"].iter().any(|o| e.eq_ignore_ascii_case(o));
				match p.extension().is_some_and(own) {
					true => n,
					false => n.min(OTHER),
				}
			}
			Source::Bytes(b) => b.len() as u64,
		}
	}

	/// Its samples as the model takes them, and what is wrong with the file; until `stop` is set.
	pub fn open(&self, stop: &AtomicBool) -> Result<(Vec<f32>, Option<String>), String> {
		let mut s = match self {
			Source::File(p) => Sound::open(p, stop)?,
			Source::Bytes(b) => Sound::decode(b, stop)?,
		};
		let damage = s.damage.take();
		Ok((s.heard(), damage))
	}
}

#[derive(Debug, Clone, Default)]
pub struct Options {
	/// `None`: the model finds out, piece by piece
	pub language: Option<Language>,
	/// without fillers and repeated words
	pub clean: bool,
	/// whether the times of the words are wanted
	pub times: bool,
	/// what is said, if that is known: only the times are looked for then
	pub text: Option<String>,
}

/// A word with its time in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
	pub text: String,
	/// whether a space goes before it
	pub spaced: bool,
	/// when it begins and ends; `None` for a sign that nobody says, and for a word that was not found
	pub at: Option<[f64; 2]>,
}

/// What is said in a recording.
#[derive(Debug, Clone, Default)]
pub struct Transcript {
	pub text: String,
	/// with [`Options::times`]
	pub words: Vec<Word>,
	/// the recording's length
	pub seconds: f64,
	/// tokens written
	pub tokens: usize,
	/// pieces of the recording whose text was cut off at the model's limit: where they begin, in seconds
	pub cut: Vec<f64>,
	pub trouble: Vec<Trouble>,
	/// what is wrong with the recording's file, whose sound may lack something
	pub damage: Option<String>,
}

impl Transcript {
	/// What a reader of it should know.
	pub fn notes(&self) -> Vec<String> {
		let mut all = Vec::new();
		if let Some(d) = &self.damage {
			all.push(format!("the file may be damaged, ffmpeg says: {d}"));
		}
		if !self.cut.is_empty() {
			let at: Vec<String> = self.cut.iter().map(|s| format!("{s:.0} s")).collect();
			all.push(format!(
				"the model came to no end in the piece from {} on, whose text may be wrong",
				at.join(", from ")
			));
		}
		let left: usize = (self.trouble.iter())
			.map(|t| match t {
				Trouble::Left(n) => *n,
				Trouble::Rough => 0,
			})
			.sum();
		if left > 0 {
			all.push(format!("{left} words were not found in the sound"));
		}
		if self.trouble.contains(&Trouble::Rough) {
			all.push(
				"some words are so close together that their times are exact to 80 ms only".into(),
			);
		}
		all
	}
}

/// How far a job is.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Progress {
	/// seconds of sound: those that are done, and all that are known of
	pub done: f64,
	pub all: f64,
	/// tokens written
	pub tokens: usize,
}

/// What the job calls between two steps; an error ends it.
pub type On<'a> = &'a mut dyn FnMut(Progress) -> Result<(), String>;

/// Without the feature `vulkan` there is none.
#[cfg(not(feature = "vulkan"))]
pub struct Model(());

#[cfg(not(feature = "vulkan"))]
pub struct Opening(());

#[cfg(not(feature = "vulkan"))]
impl Opening {
	pub fn start(_: std::sync::Arc<[Source]>) -> Opening {
		Opening(())
	}
}

#[cfg(not(feature = "vulkan"))]
impl Model {
	pub fn load(_: &std::path::Path, _: &mut dyn FnMut(usize, usize)) -> Result<Model, String> {
		Err("this program was built without the feature `vulkan`".into())
	}

	pub fn stay(&mut self, _: bool) {}

	pub fn leave(&self) -> bool {
		false
	}

	pub fn listen(
		&self,
		_: Opening,
		_: &Options,
		_: On,
	) -> Result<Vec<Result<Transcript, String>>, String> {
		Err("this program was built without the feature `vulkan`".into())
	}
}
