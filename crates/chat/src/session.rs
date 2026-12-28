//! An engine ([`Core`]) that goes on after the card was lost: the driver gave the
//! device up, or a job did not return because another application keeps the card
//! busy or took its memory.
//!
//! Everything on the card is gone then, and a new engine is loaded. The
//! session notes what the sequence was made of, the tokens and the images'
//! embeddings since its start or since the state it was restored from, and feeds
//! that again, from the last saved state that still exists on. Then it
//! repeats what failed, so the caller notices the time only. The
//! logits are not the same bit by bit afterwards where tokens were fed in other calls
//! than before.

use std::ops::Range;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use crate::embeds::ImageSpan;
use quant::snap::{Chunk, Data};
use sampler::Fed;

use offload::card::Card;

use crate::config::{Arch, Config};
use crate::engine::{Engine, Stats};
use crate::qwen35;

/// How [`Core::write`] draws a token, as `sampler::sample` does.
#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
	/// the tokens that may come, and two more, which come after them where logits are equal
	pub tokens: Range<usize>,
	pub stops: [u32; 2],
	pub temperature: f32,
	/// 1 to 128
	pub top_k: usize,
	pub top_p: f32,
	/// divides the logit of a token, or multiplies a negative one, as often as it is among the last
	/// `window` ones
	pub penalty: f32,
	pub window: usize,
}

/// An engine that a [`Session`] runs.
pub trait Core: Send {
	fn pos(&self) -> usize;
	/// Positions a sequence has room for.
	fn context(&self) -> usize;
	fn vocab(&self) -> usize;
	/// The model's hidden size.
	fn width(&self) -> usize;
	/// Positions of a prefill's piece at most.
	fn piece(&self) -> usize;
	/// Positions of [`Core::verify`] at most.
	fn spec_k(&self) -> usize;
	/// Leaves in `c`, which it was loaded from, only what it uses, so that the next engine takes its
	/// states.
	fn pin(&self, _: &mut Config) {}
	fn stats(&self) -> Stats;
	/// Whether the card is lost: everything fails then, and the sequence is gone.
	fn is_lost(&self) -> bool;
	fn card(&self) -> &Card;
	fn reset(&mut self) -> Result<(), String>;
	/// Feed `ids`, and the logits after the last one.
	fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String>;
	/// Feed `ids`, among them images' placeholders.
	fn feed_mm(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) -> Result<(), String>;
	/// The embeddings of an image.
	fn encode_image(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Vec<f32>, String>;
	/// Feed the tokens of `fed`; [`Core::last`] has the logits after each of them. Only an engine whose
	/// [`Core::drafts`] are trees takes one.
	fn verify(&mut self, fed: &Fed) -> Result<(), String>;
	/// The logits of the first `rows` positions of the last call.
	fn last(&self, rows: usize) -> &[f32];
	/// Of the last [`Core::verify`] keep the rows `path`, each behind the one before it.
	fn commit(&mut self, path: &[usize]) -> Result<(), String>;
	/// `next`, the token after the last position, and guesses at what follows it.
	fn drafts(&mut self, next: u32) -> Result<Fed, String>;
	/// The sampler's noise, for drafts that follow it.
	fn set_coupling(&mut self, c: Option<sampler::Coupling>);
	/// The time of a [`Core::verify`] of 1, 2, ... positions, in ms.
	fn step_costs(&self) -> Vec<f32>;
	/// Only the logits of these tokens are needed from now on, from and to a multiple of 128; the
	/// others may be anything.
	fn only(&mut self, _: Range<usize>) -> Result<(), String> {
		Ok(())
	}
	/// Tokens that [`Core::write`] would write now, 0 if it cannot.
	fn ahead(&self) -> usize {
		0
	}
	/// Feed `next`, the token after the text `said`, and then the tokens that follow, drawn with a number
	/// of `draws` each: these tokens. The last one is not fed. None, and nothing is fed, if it cannot.
	fn write(
		&mut self,
		_next: u32,
		_said: &[u32],
		_draws: &[f32],
		_how: &Pick,
	) -> Result<Vec<u32>, String> {
		Ok(Vec::new())
	}
	/// The state after everything fed so far, and back to it.
	fn snapshot(&mut self) -> Result<Vec<Vec<Chunk>>, String>;
	fn restore(&mut self, parts: &[Vec<Chunk>]) -> Result<(), String>;
	/// Let others in this process take `bytes` of VRAM.
	fn make_room(&mut self, bytes: u64) -> Result<(), String>;
}

impl Core for Engine {
	fn pos(&self) -> usize {
		self.pos()
	}
	fn context(&self) -> usize {
		self.context()
	}
	fn vocab(&self) -> usize {
		self.vocab()
	}
	fn width(&self) -> usize {
		self.width()
	}
	fn piece(&self) -> usize {
		self.plan.piece
	}
	fn spec_k(&self) -> usize {
		self.spec_k()
	}
	fn stats(&self) -> Stats {
		self.stats
	}
	fn is_lost(&self) -> bool {
		self.is_lost()
	}
	fn card(&self) -> &Card {
		self.card()
	}
	fn reset(&mut self) -> Result<(), String> {
		self.reset()
	}
	fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
		self.forward(ids).map(<[f32]>::to_vec)
	}
	fn feed_mm(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) -> Result<(), String> {
		self.feed_mm(ids, spans)
	}
	fn encode_image(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Vec<f32>, String> {
		self.encode_image(patches, pos, hw)
	}
	fn verify(&mut self, fed: &Fed) -> Result<(), String> {
		match fed.is_text() {
			true => self.verify(&fed.ids).map(|_| ()),
			false => Err("this engine takes no trees of drafts".into()),
		}
	}
	fn last(&self, rows: usize) -> &[f32] {
		self.last(rows)
	}
	fn commit(&mut self, path: &[usize]) -> Result<(), String> {
		self.commit(path.len())
	}
	fn drafts(&mut self, next: u32) -> Result<Fed, String> {
		let d = self.drafts(next)?;
		Ok(Fed::text(std::iter::once(next).chain(d).collect()))
	}
	fn set_coupling(&mut self, c: Option<sampler::Coupling>) {
		self.set_coupling(c)
	}
	fn step_costs(&self) -> Vec<f32> {
		self.step_costs()
	}
	fn snapshot(&mut self) -> Result<Vec<Vec<Chunk>>, String> {
		self.snapshot()
	}
	fn restore(&mut self, parts: &[Vec<Chunk>]) -> Result<(), String> {
		self.restore(parts)
	}
	fn make_room(&mut self, bytes: u64) -> Result<(), String> {
		self.make_room(bytes)
	}
}

/// The engine for the model of `c`, for sequences of up to `ctx` positions.
fn load(c: &Config, ctx: usize) -> Result<Box<dyn Core>, String> {
	Ok(match c.arch {
		Arch::Qwen4 => Box::new(Engine::load(c, ctx)?),
		Arch::Qwen35 | Arch::Muse => Box::new(qwen35::engine::Engine::load(c, ctx)?),
	})
}

/// Seconds an operation keeps trying to load a new engine
/// (`QWEN_GPU_RECOVER_SECS`); 0: never.
const PATIENCE: u64 = 15;
/// Between two attempts.
const AGAIN: Duration = Duration::from_secs(2);
/// How often one operation may lose the card: it may be its own fault.
const LOSSES: usize = 2;

/// An image that was fed: its first position, columns and rows, embeddings.
struct Seen {
	start: usize,
	grid: (usize, usize),
	emb: Vec<f32>,
}

/// A saved state that somebody else keeps, or not any more.
struct Base {
	pos: usize,
	parts: Vec<Vec<Weak<Data>>>,
}

impl Base {
	fn of(pos: usize, parts: &[Vec<Chunk>]) -> Base {
		let weak = |p: &Vec<Chunk>| p.iter().map(Arc::downgrade).collect();
		Base {
			pos,
			parts: parts.iter().map(weak).collect(),
		}
	}

	fn get(&self) -> Option<Vec<Vec<Chunk>>> {
		let all = |p: &Vec<Weak<Data>>| p.iter().map(Weak::upgrade).collect();
		self.parts.iter().map(all).collect()
	}
}

/// What the sequence was made of.
#[derive(Default)]
struct Log {
	/// the position of the first token in `ids`: a restored state's, or 0
	from: usize,
	ids: Vec<u32>,
	images: Vec<Seen>,
	/// states of this sequence, the last one at the end
	bases: Vec<Base>,
}

impl Log {
	fn end(&self) -> usize {
		self.from + self.ids.len()
	}

	/// The sequence is at a state with `pos` positions.
	fn restored(pos: usize, parts: &[Vec<Chunk>]) -> Log {
		Log {
			from: pos,
			bases: vec![Base::of(pos, parts)],
			..Log::default()
		}
	}

	fn saved(&mut self, parts: &[Vec<Chunk>]) {
		// (the caches drop old states, and those before them are of no use)
		self.bases.retain(|b| b.get().is_some());
		self.bases.push(Base::of(self.end(), parts));
	}

	fn fed(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) {
		let at = self.end();
		self.images.extend(spans.iter().map(|s| Seen {
			start: at + s.start,
			grid: (s.grid_w, s.grid_h),
			emb: s.emb.to_vec(),
		}));
		self.ids.extend_from_slice(ids);
	}

	/// Where to start again: a state to restore, or none for the start of the
	/// sequence.
	fn base(&self) -> Result<Option<(usize, Vec<Vec<Chunk>>)>, String> {
		let last = self.bases.iter().rev();
		match last.filter_map(|b| Some((b.pos, b.get()?))).next() {
			Some(b) => Ok(Some(b)),
			None if self.from == 0 => Ok(None),
			None => Err("the state the sequence began with is gone".into()),
		}
	}

	/// The tokens from position `pos` on and the images among them.
	fn rest(&self, pos: usize) -> (&[u32], Vec<ImageSpan<'_>>) {
		let spans = self.images.iter().filter(|i| i.start >= pos);
		let spans = spans.map(|i| ImageSpan {
			start: i.start - pos,
			grid_w: i.grid.0,
			grid_h: i.grid.1,
			emb: &i.emb,
		});
		(&self.ids[pos - self.from..], spans.collect())
	}
}

pub struct Session {
	config: Config,
	ctx: usize,
	/// none after a loss from which no new one came yet
	eng: Option<Box<dyn Core>>,
	log: Log,
	/// tokens of the last [`Session::verify`] that [`Session::commit`] may take
	/// back
	tried: usize,
	coupling: Option<sampler::Coupling>,
	/// [`Core::only`]
	tokens: Option<Range<usize>>,
	/// the state of an engine that made room as a whole; kept, as `log` does not
	aside: Option<Vec<Vec<Chunk>>>,
	/// what was asked of the engines before this one
	before: Stats,
	vocab: usize,
	width: usize,
	piece: usize,
	spec_k: usize,
}

impl Session {
	/// For sequences of up to `ctx` positions; [`Session::context`] says for how many there is room.
	pub fn load(c: &Config, ctx: usize) -> Result<Session, String> {
		let eng = load(c, ctx)?;
		let mut config = c.clone();
		eng.pin(&mut config);
		Ok(Session {
			config,
			ctx: eng.context(),
			vocab: eng.vocab(),
			width: eng.width(),
			piece: eng.piece(),
			spec_k: eng.spec_k(),
			eng: Some(eng),
			log: Log::default(),
			tried: 0,
			coupling: None,
			tokens: None,
			aside: None,
			before: Stats::default(),
		})
	}

	/// Whether a drafter that drafts a block at once is loaded (DFlash2).
	pub fn has_dflash(&self) -> bool {
		self.config.dflash.is_some()
	}

	/// The card, for checks; none while it is lost.
	pub fn card(&self) -> Option<&Card> {
		self.eng.as_ref().map(|e| e.card())
	}

	pub fn pos(&self) -> usize {
		self.log.end()
	}

	pub fn context(&self) -> usize {
		self.ctx
	}

	pub fn vocab(&self) -> usize {
		self.vocab
	}

	/// The model's hidden size.
	pub fn width(&self) -> usize {
		self.width
	}

	/// Positions of a prefill's piece at most.
	pub fn piece(&self) -> usize {
		self.piece
	}

	pub fn spec_k(&self) -> usize {
		self.spec_k
	}

	pub fn step_costs(&self) -> Option<Vec<f32>> {
		self.eng.as_ref().map(|e| e.step_costs())
	}

	pub fn stats(&self) -> Stats {
		let now = self.eng.as_ref().map_or(Stats::default(), |e| e.stats());
		self.before.plus(now)
	}

	pub fn set_coupling(&mut self, c: Option<sampler::Coupling>) {
		self.coupling = c;
		if let Some(e) = &mut self.eng {
			e.set_coupling(c);
		}
	}

	/// [`Core::only`]
	pub fn only(&mut self, tokens: Range<usize>) -> Result<(), String> {
		self.run(|e| e.only(tokens.clone()))?;
		self.tokens = Some(tokens);
		Ok(())
	}

	/// [`Core::ahead`]
	pub fn ahead(&self) -> usize {
		self.eng.as_ref().map_or(0, |e| e.ahead())
	}

	/// [`Core::write`]
	pub fn write(
		&mut self,
		next: u32,
		said: &[u32],
		draws: &[f32],
		how: &Pick,
	) -> Result<Vec<u32>, String> {
		let new = self.run(|e| e.write(next, said, draws, how))?;
		if let Some((_, fed)) = new.split_last() {
			self.fed(&[&[next], fed].concat(), &[]);
		}
		Ok(new)
	}

	/// Feed `ids`, and the logits after the last one.
	pub fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
		let l = self.run(|e| e.forward(ids))?;
		self.fed(ids, &[]);
		Ok(l)
	}

	pub fn feed(&mut self, ids: &[u32]) -> Result<(), String> {
		self.feed_mm(ids, &[])
	}

	/// [`Core::feed_mm`]
	pub fn feed_mm(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) -> Result<(), String> {
		self.run(|e| e.feed_mm(ids, spans))?;
		self.fed(ids, spans);
		Ok(())
	}

	/// [`Core::encode_image`]
	pub fn encode_image(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Vec<f32>, String> {
		self.run(|e| e.encode_image(patches, pos, hw))
	}

	/// [`Core::verify`]: the logits where the engine keeps them, valid until
	/// its next step.
	pub fn verify(&mut self, fed: &Fed) -> Result<&[f32], String> {
		self.run(|e| e.verify(fed))?;
		self.fed(&fed.ids, &[]);
		self.tried = fed.ids.len();
		let e = self.eng.as_ref().ok_or("the card was lost")?;
		Ok(e.last(fed.ids.len()))
	}

	/// [`Core::commit`]
	pub fn commit(&mut self, path: &[usize]) -> Result<(), String> {
		let tried = std::mem::take(&mut self.tried);
		if path.len() >= tried {
			return Ok(());
		}
		if path.is_empty() {
			return Err("a call cannot be taken back as a whole".into());
		}
		let from = self.log.ids.len() - tried;
		let kept: Vec<u32> = path.iter().map(|&r| self.log.ids[from + r]).collect();
		self.log.ids.truncate(from);
		self.log.ids.extend(kept);
		// (what is fed again after a loss is without the others already)
		let end = self.log.end();
		self.run(|e| match e.pos() == end {
			true => Ok(()),
			false => e.commit(path),
		})
	}

	/// [`Core::drafts`]
	pub fn drafts(&mut self, next: u32) -> Result<Fed, String> {
		self.tried = 0;
		self.run(|e| e.drafts(next))
	}

	/// [`Core::snapshot`]
	pub fn snapshot(&mut self) -> Result<Vec<Vec<Chunk>>, String> {
		self.tried = 0;
		let s = self.run(|e| e.snapshot())?;
		self.log.saved(&s);
		Ok(s)
	}

	/// [`Core::restore`]
	pub fn restore(&mut self, parts: &[Vec<Chunk>]) -> Result<(), String> {
		self.forget();
		let pos = self.run(|e| e.restore(parts).map(|_| e.pos()))?;
		self.log = Log::restored(pos, parts);
		Ok(())
	}

	/// [`Core::make_room`], and if that is not enough the engine goes as a whole, until the next step
	/// needs it. Nothing to do while there is none.
	pub fn make_room(&mut self, bytes: u64) -> Result<(), String> {
		let Some(Err(e)) = self.eng.as_mut().map(|e| e.make_room(bytes)) else {
			return Ok(());
		};
		// (a lost card is the next step's affair)
		if self.eng.as_ref().is_some_and(|e| e.is_lost()) {
			return Err(e);
		}
		self.aside = Some(self.snapshot()?);
		if let Some(e) = self.eng.take() {
			self.before = self.before.plus(e.stats());
		}
		Ok(())
	}

	/// Start a new sequence.
	pub fn reset(&mut self) -> Result<(), String> {
		self.forget();
		self.run(|e| e.reset())
	}

	fn forget(&mut self) {
		(self.log, self.tried) = (Log::default(), 0);
	}

	fn fed(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) {
		self.tried = 0;
		self.log.fed(ids, spans);
	}

	/// `f` on the engine, and again on a new one if the card is lost meanwhile.
	fn run<T>(
		&mut self,
		mut f: impl FnMut(&mut dyn Core) -> Result<T, String>,
	) -> Result<T, String> {
		let mut losses = 0;
		if self.aside.is_some() {
			self.renew("the model made room for another one")?;
			self.aside = None;
		}
		loop {
			let e = match &mut self.eng {
				Some(e) => match f(e.as_mut()) {
					Err(m) if e.is_lost() => m,
					r => return r,
				},
				None => "the card was lost".to_string(),
			};
			losses += 1;
			if losses > LOSSES {
				return Err(format!("{e}; lost {LOSSES} times by the same step"));
			}
			self.renew(&e)?;
		}
	}

	/// A new engine with the sequence so far.
	fn renew(&mut self, why: &str) -> Result<(), String> {
		let patience = std::env::var("QWEN_GPU_RECOVER_SECS").ok();
		let patience = patience.and_then(|v| v.trim().parse().ok());
		let patience = Duration::from_secs(patience.unwrap_or(PATIENCE));
		if patience.is_zero() && self.aside.is_none() {
			return Err(why.into());
		}
		if let Some(e) = self.eng.take() {
			eprintln!("card: {why}; loading the model again");
			self.before = self.before.plus(e.stats());
			if !e.card().settle() {
				// (its memory stays taken as long as that job hangs)
				eprintln!("card: a job still hangs on the card");
			}
		}
		// (a sequence that cannot be fed again must not keep the next one waiting)
		let gone = self.log.base().err();
		if gone.is_some() {
			self.forget();
		}
		let t = Instant::now();
		loop {
			let e = match self.reload() {
				Ok(e) => {
					eprintln!(
						"card: going on after {:.1} s, {} tokens into the text",
						t.elapsed().as_secs_f64(),
						e.pos()
					);
					self.eng = Some(e);
					return gone.map_or(Ok(()), |g| Err(format!("{why}; {g}")));
				}
				Err(e) => e,
			};
			if t.elapsed() + AGAIN > patience {
				return Err(format!("{why}; no way back: {e}"));
			}
			std::thread::sleep(AGAIN);
		}
	}

	fn reload(&self) -> Result<Box<dyn Core>, String> {
		let base = self.log.base()?;
		let mut e = load(&self.config, self.ctx)?;
		if e.context() < self.ctx {
			return Err(format!(
				"VRAM for {} of {} positions only",
				e.context(),
				self.ctx
			));
		}
		e.set_coupling(self.coupling);
		if let Some(t) = &self.tokens {
			e.only(t.clone())?;
		}
		let r = (|| {
			let mut pos = 0;
			if let Some((at, parts)) = &base {
				e.restore(parts)?;
				pos = *at;
			}
			let (ids, spans) = self.log.rest(pos);
			e.feed_mm(ids, &spans)
		})();
		if r.is_err() {
			e.card().settle();
		}
		r.map(|_| e)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn state() -> Vec<Vec<Chunk>> {
		vec![vec![Arc::new(Data::U8(vec![1]))]]
	}

	#[test]
	fn a_sequence_starts_again_from_the_last_state_there_is() {
		let mut l = Log::default();
		l.fed(&[1, 2, 3], &[]);
		let a = state();
		l.saved(&a);
		l.fed(&[4, 5], &[]);
		let b = state();
		l.saved(&b);
		l.fed(&[6], &[]);
		assert_eq!(l.base().unwrap().unwrap().0, 5);
		assert_eq!(l.rest(5).0, [6]);
		drop(b);
		assert_eq!(l.base().unwrap().unwrap().0, 3);
		assert_eq!(l.rest(3).0, [4, 5, 6]);
		drop(a);
		assert!(l.base().unwrap().is_none());
		assert_eq!(l.rest(0).0.len(), 6);
	}

	#[test]
	fn a_restored_sequence_needs_its_state() {
		let s = state();
		let mut l = Log::restored(100, &s);
		let emb = [0.5; 4];
		let span = ImageSpan {
			start: 1,
			grid_w: 2,
			grid_h: 1,
			emb: &emb,
		};
		l.fed(&[7, 8, 8, 9], &[span]);
		assert_eq!(l.end(), 104);
		let (ids, spans) = l.rest(100);
		assert_eq!((ids.len(), spans.len(), spans[0].start), (4, 1, 1));
		assert!(l.rest(103).1.is_empty());
		drop(s);
		assert!(l.base().is_err());
	}
}
