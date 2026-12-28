//! Writing down a number of recordings on the card. The host's threads open them, cut them into pieces and make
//! these' features (`open.rs`); the encoder hears some pieces at a time, and the decoder writes the texts of as many as there
//! is VRAM for at once. The times of the words are found when a recording's texts are there.
//!
//! What a piece's text is does not depend on the others. One that leaves something out, or is none, is heard again
//! in parts (`again.rs`), which wait with the other pieces for their turn.

use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use ocr::weights::{InVram, Stored};
use offload::card::Card;
use offload::vram;
use quant::ltime::span;
use tokenizer::pieces::Pieces;

use crate::again::{self, Why};
use crate::align::{self, Heard, Labels, FRAMES};
use crate::card::{kernels, timing, Kernels};
use crate::config::*;
use crate::decoder::{Decoder, LAST, ROWS, SLOTS};
use crate::encoder::{group, rows, Encoder, TOGETHER};
use crate::job::{On, Options, Progress, Transcript, Word};
use crate::mel::Mel;
use crate::open::{Made, Opened, Opening, Piece, To};
use crate::prompt::{self, is_unspaced};
use crate::sound::RATE;
use crate::times::Times;
use crate::weights;

/// VRAM left to the desktop.
const RESERVE: u64 = 512 << 20;
/// How often a piece is parted at most: it, and its parts.
const DEPTH: usize = 2;
/// How long nothing is said to the caller while the first recordings are opened, which may be long videos.
const WAIT: Duration = Duration::from_millis(100);

/// The model in RAM. It takes VRAM only while it listens, unless it may stay there ([`Model::stay`]).
pub struct Model {
	w: Stored,
	text: Pieces,
	labels: Pieces,
	/// the card and its kernels, made while the checkpoint was read, for the first job
	first: Mutex<Option<(Card, Kernels)>>,
	/// the model on the card between two jobs, and whether it may stay there
	there: Mutex<Option<There>>,
	stays: bool,
}

/// The model on the card.
struct There {
	card: Card,
	k: Kernels,
	v: InVram,
	encoder: Encoder,
	decoder: Decoder,
	times: Option<Times>,
}

/// A piece whose text is being written.
struct Writing {
	/// (a slot has one after the other)
	id: usize,
	piece: Piece,
	slot: usize,
	/// how much each row of what is heard was looked at
	seen: Vec<f32>,
	/// the prompt and the text so far, and how many of these the decoder has had
	ids: Vec<u32>,
	fed: usize,
	/// the row of the last call that was sent whose token comes next
	last: Option<usize>,
}

/// What was written of a piece.
#[derive(Debug, Clone, Default)]
struct Written {
	text: String,
	tokens: usize,
	/// whether it comes to no end
	full: bool,
	/// whether it comes to none or goes round in circles
	broken: bool,
}

/// A piece that is heard again in parts.
struct Again {
	to: To,
	why: Why,
	first: Written,
	parts: Vec<Written>,
	/// parts whose texts are not there yet
	left: usize,
}

/// What is known of a piece in the end.
#[derive(Default)]
struct Part {
	written: Written,
	/// the residual that the labels are read from, `[rows][E]` f16, and the logits of the words' edges
	state: Vec<u16>,
	edges: Vec<[f32; 2]>,
}

/// A recording.
#[derive(Default)]
struct Recording {
	samples: usize,
	pieces: Vec<Range<usize>>,
	damage: Option<String>,
	parts: Vec<Part>,
	/// pieces whose texts are not there yet
	left: usize,
	done: Option<Result<Transcript, String>>,
}

/// What a job works with.
struct Run<'a> {
	k: &'a Kernels,
	v: &'a InVram,
	encoder: &'a Encoder,
	decoder: &'a mut Decoder,
	times: Option<&'a Times>,
	prompt: Vec<u32>,
	o: &'a Options,
	free: Vec<usize>,
	/// pieces that wait to be heard, and those that are heard again
	waiting: VecDeque<Piece>,
	active: Vec<Writing>,
	/// texts so far, and of each call that was sent and not read the texts and their rows
	texts: usize,
	sent: VecDeque<Vec<(usize, usize)>>,
	again: Vec<Again>,
	all: Vec<Recording>,
	tokens: usize,
}

impl Model {
	/// Read the checkpoint of the directory `dir`; `step(i, n)` comes when `i` of `n` parts are there.
	pub fn load(dir: &Path, step: &mut dyn FnMut(usize, usize)) -> Result<Model, String> {
		// (before its tokenizers, whose errors say nothing about another model)
		check(dir)?;
		std::thread::scope(|s| {
			let first = s.spawn(card);
			Ok(Model {
				text: Pieces::load(&dir.join("tokenizer.json"))?,
				labels: Pieces::load(&dir.join("alignment_tokenizer").join("tokenizer.json"))?,
				w: weights::read(dir, step)?,
				// (what is wrong with the card is said when it is wanted)
				first: Mutex::new(first.join().ok().and_then(Result::ok)),
				there: Mutex::default(),
				stays: false,
			})
		})
	}

	/// Whether the model stays in VRAM after a job, for the next one, until [`Model::leave`].
	pub fn stay(&mut self, stays: bool) {
		self.stays = stays;
	}

	/// Free the VRAM; whether there was something to free.
	pub fn leave(&self) -> bool {
		lock(&self.first).take();
		lock(&self.there).take().is_some()
	}

	/// What is said in each of the recordings `all`, or why it cannot be read. An error of the whole is one of the
	/// card's, or `on`'s.
	pub fn listen(
		&self,
		all: Opening,
		o: &Options,
		on: On,
	) -> Result<Vec<Result<Transcript, String>>, String> {
		if all.recordings == 0 {
			return Ok(Vec::new());
		}
		if o.text.is_some() && all.recordings > 1 {
			return Err("a text belongs to one recording".into());
		}
		let mut place = lock(&self.there);
		let mut there = self.there(place.take(), o.times || o.text.is_some())?;
		let There {
			card,
			k,
			v,
			encoder,
			decoder,
			times,
		} = &mut there;
		let v = &*v;
		let slots = decoder.slots;
		let mut run = Run {
			k,
			v,
			encoder,
			decoder,
			times: times.as_ref().filter(|_| o.times || o.text.is_some()),
			prompt: prompt::ids(&self.text, o.language, o.clean)?,
			o,
			free: (0..slots).rev().collect(),
			waiting: VecDeque::new(),
			active: Vec::new(),
			texts: 0,
			sent: VecDeque::new(),
			again: Vec::new(),
			all: (0..all.recordings).map(|_| Recording::default()).collect(),
			tokens: 0,
		};
		let (run, filled) = std::thread::scope(|s| {
			// (the encoder starts with the first weights)
			let rest = (!v.is_full()).then(|| s.spawn(|| v.fill(card, &self.w)));
			let done = self.run(&mut run, all.made(), on);
			// (an error may have left a call on the card)
			run.decoder.settle();
			let done = done.map(|_| run.all);
			(done, rest.map_or(Ok(()), join_thread))
		});
		let all = run?;
		filled?;
		if self.stays {
			*place = Some(there);
		}
		let lost = || Err("not listened to".to_string());
		let done = all.into_iter().map(|r| r.done.unwrap_or_else(lost));
		Ok(done.collect())
	}

	/// The model's place on the card, whose weights may still have to come; `last`: that of the last job, `timed`: with
	/// the heads that time the words.
	fn there(&self, last: Option<There>, timed: bool) -> Result<There, String> {
		let _s = span(|| "asr: set-up".into());
		if let Some(mut t) = last {
			if timed && t.times.is_none() {
				t.times = Some(Times::new(&t.card)?);
			}
			return Ok(t);
		}
		let first = lock(&self.first).take();
		let (card, k) = first.map_or_else(card, Ok)?;
		let left = card.vram().left(vram::reserve(RESERVE));
		let times = if timed { Times::bytes() } else { 0 };
		let fixed = self.w.size() + Encoder::bytes() + Decoder::FIXED + times;
		let slots = left.saturating_sub(fixed) / Decoder::SLOT;
		if slots == 0 {
			const GIB: f64 = (1u64 << 30) as f64;
			return Err(format!(
				"{:.1} GiB of VRAM are free, listening takes {:.1}",
				left as f64 / GIB,
				(fixed + Decoder::SLOT) as f64 / GIB
			));
		}
		Ok(There {
			v: InVram::room(&card, &self.w)?,
			encoder: Encoder::new(&card)?,
			decoder: Decoder::new(&card, (slots as usize).min(SLOTS))?,
			times: timed.then(|| Times::new(&card)).transpose()?,
			k,
			card,
		})
	}

	fn run(&self, r: &mut Run, made: &Receiver<Made>, on: On) -> Result<(), String> {
		let mut more = true;
		loop {
			let idle = r.active.is_empty();
			while more && r.waiting.len() <= TOGETHER {
				// (nobody waits while there is something else to do)
				let m = match idle && r.waiting.is_empty() {
					true => made.recv_timeout(WAIT).map_err(|e| match e {
						RecvTimeoutError::Timeout => TryRecvError::Empty,
						RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
					}),
					false => made.try_recv(),
				};
				match m {
					Ok(Made::Pieces(p)) => r.waiting.extend(p),
					Ok(Made::Opened(first, all)) => {
						for (i, what) in all.into_iter().enumerate() {
							self.opened(r, first + i, what)?;
						}
					}
					Err(TryRecvError::Empty) => break,
					Err(TryRecvError::Disconnected) => more = false,
				}
			}
			// (many at once are heard faster, but the first ones do not wait for others)
			let (n, full) = group(r.waiting.iter().map(|p| p.mel.frames));
			let n = n.min(r.decoder.slots);
			let now = full || !more || idle;
			if n > 0 && now && r.free.len() >= n {
				let some = r.waiting.drain(..n).collect();
				self.hear(r, some)?;
			}
			on(r.progress())?;
			if !r.active.is_empty() || r.decoder.is_busy() {
				self.write(r)?;
			} else if !more && r.waiting.is_empty() {
				return Ok(());
			}
		}
	}

	/// A recording is open.
	fn opened(&self, r: &mut Run, i: usize, what: Result<Opened, String>) -> Result<(), String> {
		let rec = &mut r.all[i];
		match what {
			Err(e) => rec.done = Some(Err(e)),
			Ok(o) => {
				rec.samples = o.samples;
				rec.damage = o.damage;
				rec.left = o.pieces.len();
				rec.parts = o.pieces.iter().map(|_| Part::default()).collect();
				rec.pieces = o.pieces;
				if rec.left == 0 {
					self.finish(r, i)?;
				}
			}
		}
		Ok(())
	}

	/// The encoder's part for some pieces, which get their slots; then their texts begin.
	fn hear(&self, r: &mut Run, some: Vec<Piece>) -> Result<(), String> {
		let slots = r.free.split_off(r.free.len() - some.len());
		let all: Vec<(&Mel, usize)> = (some.iter().map(|p| &p.mel))
			.zip(slots.iter().copied())
			.collect();
		let early = r.times.is_some();
		let early = r.encoder.hear(r.k, r.v, &all, r.decoder.sound, early)?;
		// (the first time the rest of the weights may be on its way)
		r.v.wait_for(weights::LAST)?;
		if let Some(t) = r.times {
			for (p, e) in some.iter().zip(early) {
				// (the words are laid over whole pieces)
				let To::Recording(of, index) = p.to else {
					continue;
				};
				let part = &mut r.all[of].parts[index];
				part.edges = t.edges(r.k, r.v, &p.mel, &e.edges)?;
				part.state = e.labels;
			}
		}
		for (p, slot) in some.into_iter().zip(slots) {
			if r.o.text.is_some() {
				r.free.push(slot);
				self.written(r, p.to, Written::default())?;
				continue;
			}
			r.texts += 1;
			r.active.push(Writing {
				id: r.texts,
				slot,
				seen: vec![0.0; rows(p.mel.frames)],
				piece: p,
				ids: r.prompt.clone(),
				fed: 0,
				last: None,
			});
		}
		Ok(())
	}

	/// Send a call for the next tokens of all texts, as many as go into one, and read the one before. A text's next row
	/// takes its token from that one on the card, so that the card never waits for the host; a text that has come to
	/// its end is told too late for one row, which nobody reads.
	fn write(&self, r: &mut Run) -> Result<(), String> {
		let mut call = Vec::with_capacity(ROWS);
		let mut ends = Vec::with_capacity(r.active.len());
		for w in &mut r.active {
			let last = w.last.take().filter(|_| w.fed + 1 < LONGEST);
			let new = w.ids.len() - w.fed + last.is_some() as usize;
			if new == 0 || call.len() + new > ROWS {
				continue;
			}
			let tokens = w.ids[w.fed..].iter().copied();
			for t in tokens.chain(last.map(|row| LAST | row as u32)) {
				call.push([w.slot as u32, w.fed as u32, w.seen.len() as u32, t]);
				w.fed += 1;
			}
			w.last = Some(call.len() - 1);
			ends.push((w.id, call.len() - 1));
		}
		if !call.is_empty() {
			r.decoder.send(r.k, r.v, &call)?;
			r.sent.push_back(ends);
			if r.sent.len() == 1 {
				return Ok(());
			}
		}
		let ends = r.sent.pop_front().ok_or("no call to read")?;
		let best = r.decoder.take()?;
		let mut done = Vec::new();
		for (id, row) in ends {
			// (it had come to its end before this row)
			let Some(i) = r.active.iter().position(|w| w.id == id) else {
				continue;
			};
			let w = &mut r.active[i];
			r.tokens += 1;
			w.ids.push(best[row]);
			for (all, now) in w.seen.iter_mut().zip(r.decoder.seen(row)) {
				*all += now;
			}
			if best[row] == END || w.ids.len() == LONGEST {
				done.push(r.active.remove(i));
			}
		}
		for w in done {
			r.free.push(w.slot);
			self.ended(r, w)?;
		}
		Ok(())
	}

	/// The text of a piece has come to its end: it is taken, or the piece is heard again.
	fn ended(&self, r: &mut Run, w: Writing) -> Result<(), String> {
		let ids = &w.ids[r.prompt.len()..];
		let full = ids.last() != Some(&END);
		let first = Written {
			text: self.text.decode(ids).trim().to_string(),
			tokens: ids.len(),
			full,
			broken: full || again::circles(ids, w.piece.depth > 0),
		};
		let Piece { to, mel, depth } = w.piece;
		let letters = again::letters(&first.text);
		let plan = match depth < DEPTH {
			true => again::plan(&mel, &w.seen, letters, first.broken),
			false => None,
		};
		let Some((why, parts)) = plan else {
			return self.written(r, to, first);
		};
		let i = r.again.len();
		r.again.push(Again {
			to,
			why,
			first,
			parts: vec![Written::default(); parts.len()],
			left: parts.len(),
		});
		let parts = parts.into_iter().enumerate();
		r.waiting.extend(parts.map(|(n, p)| Piece {
			to: To::Again(i, n),
			mel: mel.part(p),
			depth: depth + 1,
		}));
		Ok(())
	}

	/// The text of a piece is there.
	fn written(&self, r: &mut Run, to: To, text: Written) -> Result<(), String> {
		let (i, n) = match to {
			To::Recording(i, n) => {
				let rec = &mut r.all[i];
				rec.parts[n].written = text;
				rec.left -= 1;
				return match rec.left {
					0 => self.finish(r, i),
					_ => Ok(()),
				};
			}
			To::Again(i, n) => (i, n),
		};
		let a = &mut r.again[i];
		a.parts[n] = text;
		a.left -= 1;
		if a.left > 0 {
			return Ok(());
		}
		let (parts, mut text) = (std::mem::take(&mut a.parts), std::mem::take(&mut a.first));
		let close = is_unspaced(r.o.language, &text.text);
		let texts: Vec<String> = parts.iter().map(|p| p.text.clone()).collect();
		let whole = !parts.iter().any(|p| p.broken);
		let new = whole.then(|| again::better(a.why, &text.text, &join(&texts, r.o), close));
		if let Some(new) = new.flatten() {
			(text.text, text.full, text.broken) = (new, false, false);
		}
		let to = a.to;
		self.written(r, to, text)
	}

	/// All texts of recording `i` are there.
	fn finish(&self, r: &mut Run, i: usize) -> Result<(), String> {
		let rec = &mut r.all[i];
		let parts = std::mem::take(&mut rec.parts);
		let starts: Vec<f64> = (rec.pieces.iter())
			.map(|p| p.start as f64 / RATE as f64)
			.collect();
		let texts: Vec<String> = parts.iter().map(|p| p.written.text.clone()).collect();
		let mut t = Transcript {
			seconds: rec.samples as f64 / RATE as f64,
			tokens: parts.iter().map(|p| p.written.tokens).sum(),
			cut: (parts.iter().zip(&starts))
				.filter_map(|(p, s)| p.written.full.then_some(*s))
				.collect(),
			text: join(&texts, r.o),
			damage: rec.damage.take(),
			..Transcript::default()
		};
		if let Some(text) = &r.o.text {
			t.text = text.trim().to_string();
		}
		if let Some(times) = r.times.filter(|_| !parts.is_empty()) {
			let _s = span(|| "asr: words' times".into());
			let frames: Vec<usize> = parts.iter().map(|p| p.edges.len()).collect();
			let edges: Vec<Vec<[f32; 2]>> = parts.iter().map(|p| p.edges.clone()).collect();
			let mut heard = Heard {
				frames: &frames,
				edges: &edges,
				probs: &mut |i, which| times.labels(r.k, r.v, &parts[i].state, which),
			};
			let labels = Labels {
				text: &self.text,
				labels: &self.labels,
			};
			let mut add = |a: align::Aligned, start: f64| {
				let word = |w: align::Word| Word {
					at: w.at.map(|at| at.map(|f| start + f as f64 / FRAMES)),
					text: w.text,
					spaced: w.spaced,
				};
				t.words.extend(a.words.into_iter().map(word));
				t.trouble.extend(a.trouble);
			};
			let l = r.o.language;
			match &r.o.text {
				Some(text) => add(align::whole(&labels, text, l, &mut heard)?, starts[0]),
				None => {
					let unspaced = is_unspaced(l, &t.text);
					for (i, text) in texts.iter().enumerate() {
						let mut a = align::piece(&labels, text, l, &mut heard, i)?;
						if let Some(w) = a.words.first_mut() {
							w.spaced = !unspaced;
						}
						add(a, starts[i]);
					}
				}
			}
			if let Some(w) = t.words.first_mut() {
				w.spaced = false;
			}
		}
		r.all[i].done = Some(Ok(t));
		Ok(())
	}
}

/// The card with all kernels.
fn card() -> Result<(Card, Kernels), String> {
	let _s = span(|| "asr: card".into());
	let card = Card::new(None)?;
	let k = Kernels::new(&card, &[kernels(), timing()].concat())?;
	Ok((card, k))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
	m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn join_thread<T>(t: std::thread::ScopedJoinHandle<T>) -> T {
	t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// The pieces' texts as one.
fn join(texts: &[String], o: &Options) -> String {
	let all: Vec<&str> = texts
		.iter()
		.map(String::as_str)
		.filter(|t| !t.is_empty())
		.collect();
	let close = is_unspaced(o.language, &all.concat());
	all.join(if close { "" } else { " " })
}

impl Run<'_> {
	fn progress(&self) -> Progress {
		let seconds = |n: usize| n as f64 / RATE as f64;
		let mut p = Progress {
			tokens: self.tokens,
			..Progress::default()
		};
		for r in &self.all {
			let all = seconds(r.samples);
			p.all += all;
			p.done += match (&r.done, r.pieces.len()) {
				(Some(_), _) => all,
				(None, 0) => 0.0,
				(None, n) => all * (n - r.left) as f64 / n as f64,
			};
		}
		p
	}
}
