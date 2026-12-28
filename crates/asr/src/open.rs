//! Opening recordings: a thread reads them, cuts them into pieces and makes these' features while the card is busy or the
//! model is still being read.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use quant::ltime::span;

use crate::job::Source;
use crate::many;
use crate::mel::{features, pieces, Mel};

/// Pieces whose features are made at the same time, and how many times that before they are needed.
const FEATURES: usize = 16;
const AHEAD: usize = 6;
/// Recordings that are opened at once, and the bytes of their files unless one alone has more.
const OPEN: usize = 48;
const OPEN_BYTES: u64 = 256 << 20;

/// Where a text goes.
#[derive(Debug, Clone, Copy)]
pub enum To {
	/// recording, and which of its pieces this is
	Recording(usize, usize),
	/// a piece that is heard again, and which of its parts this is
	Again(usize, usize),
}

/// A piece of a recording, or a part of one, ready to be heard.
pub struct Piece {
	pub to: To,
	pub mel: Mel,
	/// how often it was parted
	pub depth: usize,
}

/// What the threads tell of the recordings.
pub enum Made {
	/// recordings, from the one of this number on, or why they cannot be read
	Opened(usize, Vec<Result<Opened, String>>),
	Pieces(Vec<Piece>),
}

pub struct Opened {
	pub samples: usize,
	pub pieces: Vec<Range<usize>>,
	pub damage: Option<String>,
}

/// Recordings that are being opened. Dropping it ends that.
pub struct Opening {
	pub(crate) recordings: usize,
	/// (none only while it is dropped)
	made: Option<Receiver<Made>>,
	stop: Arc<AtomicBool>,
	thread: Option<JoinHandle<()>>,
}

impl Opening {
	pub fn start(all: Arc<[Source]>) -> Opening {
		let stop = Arc::new(AtomicBool::new(false));
		let (to, made) = sync_channel(AHEAD);
		let (recordings, ended) = (all.len(), stop.clone());
		let work = move || {
			// (the features take all cores: one after the other)
			let mut first = 0;
			while first < all.len() {
				let mut bytes = 0;
				let fits = |s: &&Source| {
					bytes += s.bytes();
					bytes <= OPEN_BYTES
				};
				let n = all[first..].iter().take(OPEN).take_while(fits).count();
				let some = &all[first..first + n.max(1)];
				if prepare((first, some), &ended, &|m| to.send(m).is_ok()).is_none() {
					return;
				}
				first += some.len();
			}
		};
		Opening {
			recordings,
			made: Some(made),
			stop,
			thread: Some(std::thread::spawn(work)),
		}
	}

	pub(crate) fn made(&self) -> &Receiver<Made> {
		self.made.as_ref().expect("there until it is dropped")
	}
}

impl Drop for Opening {
	fn drop(&mut self) {
		self.stop.store(true, Ordering::Relaxed);
		// (what the thread sends next has nowhere to go)
		self.made.take();
		if let Some(t) = self.thread.take() {
			let _ = t.join();
		}
	}
}

/// Open the recordings `all`, the first one of which is number `first`, and make their pieces' features; `None` if
/// nobody wants them any more, which `stop` says while they are opened.
fn prepare(
	(first, all): (usize, &[Source]),
	stop: &AtomicBool,
	send: &dyn Fn(Made) -> bool,
) -> Option<()> {
	let mut all: Vec<Result<(Vec<f32>, Option<String>), String>> = many(all.len(), |i| {
		let _s = span(|| "asr: open".into());
		all[i].open(stop)
	});
	let mut work: Vec<(usize, usize, Range<usize>)> = Vec::new();
	let opened = |(i, x): (usize, &mut Result<(Vec<f32>, Option<String>), String>)| {
		let (x, damage) = x.as_mut().map_err(|e| e.clone())?;
		let pieces = pieces(x);
		work.extend(pieces.iter().cloned().enumerate().map(|(j, r)| (i, j, r)));
		Ok(Opened {
			samples: x.len(),
			pieces,
			damage: damage.take(),
		})
	};
	let opened = all.iter_mut().enumerate().map(opened).collect();
	send(Made::Opened(first, opened)).then_some(())?;
	for some in work.chunks(FEATURES) {
		let _s = span(|| "asr: features".into());
		let made = many(some.len(), |i| {
			let (i, index, r) = &some[i];
			Piece {
				to: To::Recording(first + i, *index),
				depth: 0,
				// (only recordings that are open have pieces)
				mel: features(all[*i].as_ref().map_or(&[][..], |x| &x.0[r.clone()])),
			}
		});
		send(Made::Pieces(made)).then_some(())?;
	}
	Some(())
}
