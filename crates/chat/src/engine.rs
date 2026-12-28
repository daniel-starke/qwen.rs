//! The model from token ids to logits.
//!
//! A call takes up to [`FEW`] positions and is one job on the card, which does
//! not wait for the host. The card notes the experts it chose, and after the
//! job those it had to read from RAM replace the ones in VRAM that are unused for
//! longest ([`Recent`]). Their copies run beside the next call, which still finds
//! them in RAM.
//!
//! More positions are a prefill ([`Engine::prefill`]), in pieces that go through
//! the model layer by layer. Nearly every expert is needed then, so those in RAM
//! pass through a few slots: uploaded while the layer before computes, or, for few
//! positions, fetched by the card once it knows which ones a layer chose.
//! Afterwards calls go on with the experts that are in VRAM then.
//!
//! An image is a run of placeholder tokens whose embeddings are the vision
//! tower's ([`Engine::feed_mm`]); the n-grams are the placeholders'.
//!
//! The host's part of a call is looking up the token embeddings, reading the
//! n-gram rows from disk, and picking the exchanges.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::embeds::ImageSpan;
use cardbuild::flash::mrope;
use cardbuild::flash::ngram::{self, Ctx, Hash, Table};
use cardbuild::flash::{EOS, PLE_LAYER};
use offload::card::{Buf, Card, Job, Mem, Timeline};
use offload::vram;
use quant::ltime::span;
use quant::snap::{self, Chunk};

use crate::config::Config;
use crate::embeds::Embeds;
use crate::experts::LAND;
use crate::layers::{Audit, Call, Kinds, Layers, Steps, CHUNK, FEW};
use crate::recent::Recent;
use crate::state::{Kept, Saved};
use crate::vision::Tower;
use crate::weights::{Files, Weights, RESERVE};

pub(crate) mod drafts;
use crate::pending::{Back, Undoable};
use drafts::Meter;

/// Positions of a sequence at most.
pub const CTX: usize = 1 << 20;
/// Calls between two looks at what Windows grants the process.
const FIT_EVERY: usize = 64;
/// What the experts a call missed count still after another one.
const SLACK: f64 = 0.93;
/// Seconds between two steps in which the experts take VRAM that is free again.
/// What Windows grants falls only after it was taken, so they are small.
const STEP: Duration = Duration::from_millis(500);
/// How long not to try after VRAM had to be given back: at first, and at most,
/// if each try ends that way.
const PAUSE: [Duration; 2] = [Duration::from_secs(10), Duration::from_secs(320)];
/// Tokens of a prefill from which on a layer's missing experts need slots of their own.
const ROOM: usize = 128;
/// Threads that read n-gram rows: one per row of a token.
const READERS: usize = ngram::HEADS;
/// The same for a piece's.
const AHEAD_READERS: usize = 32;
/// Jobs that bring an attention layer's keys and values: one for each layer
/// between two of them.
const KEY_PARTS: usize = 3;
/// Positions of a piece at most.
pub const PIECE: usize = 4096;

/// Which positions of a call get logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Logits {
	None,
	Last,
	All,
}

/// A job that is recorded once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
	/// positions, whether they need the block indexer, their logits, whether some
	/// may be taken back
	Call(usize, bool, Logits, bool),
	/// takes back all but so many positions of the last call
	Undo(usize),
	/// the MTP layer's keys and values: row of `io.x`, rows
	Keys(usize, usize),
	/// a draft: the same, and whether it needs the block indexer, and whether it
	/// may be any token
	Draft(usize, usize, bool, bool),
}

/// What the calls asked of the experts' memory.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stats {
	pub positions: usize,
	/// experts read, once a call
	pub read: usize,
	/// those of them that were in RAM only
	pub missed: usize,
	/// experts copied to VRAM
	pub moved: usize,
	/// seconds the card computed
	pub card: f64,
}

impl Stats {
	pub fn plus(self, o: Stats) -> Stats {
		Stats {
			positions: self.positions + o.positions,
			read: self.read + o.read,
			missed: self.missed + o.missed,
			moved: self.moved + o.moved,
			card: self.card + o.card,
		}
	}
}

pub struct Engine {
	/// they use the buffers of the fields below
	jobs: HashMap<Key, (Job, Kinds)>,
	layers: Layers,
	/// `[FEW][vocab]`, host memory
	logits: Buf,
	/// `[FEW][w]` f16, mapped: the tokens the MTP layer reads
	next: Buf,
	/// `[vocab]`, host memory: its logits
	guess: Buf,
	/// where the text last had a token that is not frequent, and whether the last
	/// draft could have been one
	rare: Option<usize>,
	was_wide: bool,
	w: Weights,
	recent: Recent,
	emb: Embeds,
	/// the vision tower's file, and the tower once there was an image
	vision: Option<PathBuf>,
	tower: Option<Tower>,
	table: Table,
	hash: Hash,
	/// n-gram rows of the tokens a call will likely feed, read while the card
	/// drafts them: the hash ids of each token and its rows
	ahead: Vec<([u64; ngram::HEADS], ngram::Pending)>,
	ctx: Ctx,
	pos: usize,
	/// first position and number of the last call of the layers
	tail: (usize, usize),
	calls: usize,
	saved: Saved,
	back: Back<Ctx>,
	coupling: Option<sampler::Coupling>,
	meter: Meter,
	/// when to look for more VRAM, the pause after it had to be given back, and
	/// when some was taken last
	more: (Instant, Duration, Option<Instant>),
	/// the experts drafts used since the last exchange, numbered in their layer
	extra: Vec<u32>,
	/// experts that a call reads from RAM, about the most of the last ones
	need: f64,
	/// timelines of a prefill, over all pieces: layers computed, and what was
	/// uploaded for a layer, its missing experts and its keys and values
	lines: [Timeline; 3],
	/// what the first one reached at the end of the last piece
	sent: u64,
	pub plan: Plan,
	pub stats: Stats,
}

/// How a prefill goes about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
	/// positions of a piece at most
	pub piece: usize,
	/// positions from which on they are a piece, and not calls of [`FEW`]
	pub least: usize,
	/// tokens of a prefill from which on all missing experts are uploaded
	/// ahead of their layer; with fewer the card fetches what a layer chose
	pub ahead: usize,
	/// with fewer, from this many on, some of a layer's missing experts are
	/// uploaded ahead all the same, those most [`Recent::likely`]
	pub early_from: usize,
	/// how many: `a + b sqrt(tokens)`. As many as the bus takes while the card
	/// computes: more hold it up, of fewer it copies more itself, at half the rate
	pub early: [f64; 2],
	/// the MTP layer keeps up, for [`Engine::drafts`]; without it
	/// [`Engine::audit`] finds what a prefill's last layer left
	pub drafts: bool,
}

impl Plan {
	/// For layers of `ne` experts. `scarce`: most of them are in RAM only. The bus is
	/// the limit then up to about 1000 tokens, so what no token chooses should stay
	/// off it for longer, and the half of a layer used most is mostly chosen.
	fn of(scarce: bool, ne: usize) -> Plan {
		let (early_from, early) = match scarce {
			true => (ROOM, [(ne / 2) as f64, 0.0]),
			false => (64, [18.0, 2.2]),
		};
		Plan {
			piece: PIECE,
			least: 2 * FEW + 1,
			ahead: 1024,
			early_from,
			// `QWEN_PREFILL_EARLY=N`: N instead
			early: std::env::var("QWEN_PREFILL_EARLY")
				.ok()
				.and_then(|v| v.trim().parse().ok())
				.map_or(early, |n: u32| [n as f64, 0.0]),
			drafts: true,
		}
	}

	/// How many of a layer's missing experts a prefill of `n` tokens uploads ahead.
	fn uploads(&self, n: usize) -> usize {
		let [a, b] = self.early;
		match n {
			n if n >= self.ahead => usize::MAX,
			n if n >= self.early_from => (a + b * (n as f64).sqrt()) as usize,
			_ => 0,
		}
	}
}

/// First position and number of the calls of [`Layers::first`] for a piece of
/// `n`: as few as possible and about as long as each other, so that none is
/// left with a few positions, which take other kernels.
fn chunks(n: usize) -> Vec<(usize, usize)> {
	let per = n.div_ceil(n.div_ceil(CHUNK)).next_multiple_of(64);
	(0..n)
		.step_by(per)
		.map(|at| (at, per.min(n - at)))
		.collect()
}

impl Engine {
	/// For sequences of up to `ctx` positions.
	pub fn load(c: &Config, ctx: usize) -> Result<Engine, String> {
		if ctx == 0 || ctx > CTX {
			return Err(format!("a context of {ctx} positions, not 1 to {CTX}"));
		}
		let files = Files::open(c)?;
		let sp = span(|| "qwen4: layers".into());
		let layers = Layers::new(&files, PIECE.min(ctx), ctx)?;
		sp.end();
		let d = files.dims;
		let (table, hash) = (Table::with_dim(&c.ngram, d.w / ngram::HEADS)?, d.hash());
		if table.rows < hash.rows() {
			return Err(format!("{}: too few rows", c.ngram.display()));
		}
		// (beside the weights, whose reads take longer)
		let (w, emb) = std::thread::scope(|s| {
			let emb = s.spawn(|| Embeds::read(&c.emb, d.vocab, d.w, true));
			let w = files.load();
			(w, emb.join())
		});
		let (w, emb) = (w?, emb.map_err(|_| "a reader panicked")??);
		let logits = w.card.buf((FEW * d.vocab * 4) as u64, Mem::HostCached)?;
		let next = w.card.buf((FEW * d.w * 2) as u64, Mem::HostWc)?;
		let guess = w.card.buf((d.vocab * 4) as u64, Mem::HostCached)?;
		Ok(Engine {
			jobs: HashMap::new(),
			layers,
			logits,
			next,
			guess,
			rare: None,
			was_wide: true,
			lines: [w.card.timeline()?, w.card.timeline()?, w.card.timeline()?],
			sent: 0,
			plan: Plan {
				piece: PIECE.min(ctx),
				..Plan::of(
					2 * w.experts.places().slots() < w.experts.places().experts(),
					d.ne,
				)
			},
			recent: Recent::new(&w.experts.ranking()),
			w,
			emb,
			vision: c.vision.clone(),
			tower: None,
			table,
			hash,
			ahead: Vec::new(),
			ctx: Ctx::new(EOS),
			pos: 0,
			tail: (0, 0),
			calls: 0,
			saved: Saved::default(),
			back: Back::default(),
			coupling: None,
			meter: Engine::meter(),
			more: (Instant::now(), PAUSE[0], None),
			extra: Vec::new(),
			need: 160.0,
			stats: Stats::default(),
		})
	}

	/// Positions fed so far.
	pub fn pos(&self) -> usize {
		self.pos
	}

	/// Positions a sequence has room for.
	pub fn context(&self) -> usize {
		self.layers.context()
	}

	/// The model's hidden size.
	pub fn width(&self) -> usize {
		self.w.dims.w
	}

	pub fn vocab(&self) -> usize {
		self.w.dims.vocab
	}

	/// Start a new sequence.
	pub fn reset(&mut self) -> Result<(), String> {
		self.layers.reset()?;
		self.ctx = Ctx::new(EOS);
		self.pos = 0;
		(self.back, self.rare) = (Back::default(), None);
		self.layers.images.clear();
		self.emb.clear();
		Ok(())
	}

	/// The state after everything fed so far, for [`Engine::restore`]: where the
	/// sequence stands, then [`Layers::save`]'s parts.
	pub fn snapshot(&mut self) -> Result<Vec<Vec<Chunk>>, String> {
		self.back.tried = None;
		let row = self.one_pending()?;
		let mut at = (self.pos as u64).to_le_bytes().to_vec();
		at.extend(self.ctx.prev.iter().flat_map(|t| t.to_le_bytes()));
		at.push(self.ctx.seg);
		at.extend(mrope::to_bytes(&self.layers.images));
		let [fixed, keys] = self.layers.save(&mut self.saved, self.pos, row)?;
		Ok(vec![snap::part(at), fixed, keys])
	}

	/// Go on from a snapshot, bit by bit as after the calls before it. After an
	/// error the sequence is empty.
	pub fn restore(&mut self, parts: &[Vec<Chunk>]) -> Result<(), String> {
		let r = self.go_back(parts);
		if r.is_err() {
			self.reset()?;
		}
		r
	}

	fn go_back(&mut self, parts: &[Vec<Chunk>]) -> Result<(), String> {
		let [at, fixed, keys] = parts else {
			return Err(format!("a state of {} parts, not 3", parts.len()));
		};
		let at = snap::concat(at);
		let (Some((pos, rest)), 17..) = (at.split_first_chunk(), at.len()) else {
			return Err(format!("a state's head of {} bytes, not 17", at.len()));
		};
		let pos = u64::from_le_bytes(*pos) as usize;
		let images = mrope::from_bytes(&rest[9..], pos).ok_or("a state with other images")?;
		self.layers.restore(&mut self.saved, pos, fixed, keys)?;
		self.layers.images = images;
		self.emb.clear();
		for (t, b) in self.ctx.prev.iter_mut().zip(rest.chunks_exact(4)) {
			*t = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
		}
		self.ctx.seg = rest[8];
		self.pos = pos;
		self.back = Back::default();
		if pos > 0 {
			self.left(0, 1, pos - 1, &[]);
		}
		Ok(())
	}

	/// Feed `ids`, and the logits after the last one.
	pub fn forward(&mut self, ids: &[u32]) -> Result<&[f32], String> {
		let (pieces, few) = self.split(ids);
		match few {
			[] => self.prefill(pieces, Logits::Last)?,
			_ => {
				self.prefill(pieces, Logits::None)?;
				let last = (few.len() - 1) / FEW * FEW;
				for ids in few[..last].chunks(FEW) {
					self.call(ids, Logits::None)?;
				}
				self.call(&few[last..], Logits::Last)?;
			}
		}
		Ok(self.logits())
	}

	pub fn feed(&mut self, ids: &[u32]) -> Result<(), String> {
		let (pieces, few) = self.split(ids);
		self.prefill(pieces, Logits::None)?;
		for ids in few.chunks(FEW) {
			self.call(ids, Logits::None)?;
		}
		Ok(())
	}

	/// [`Engine::feed`] for tokens with images: the run of placeholders of each
	/// has the embeddings of its span.
	pub fn feed_mm(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) -> Result<(), String> {
		// (the MTP layer may still need those of the feed before)
		let old = self.emb.held();
		self.images(ids.len(), spans)?;
		let r = self.feed(ids);
		match r.is_ok() {
			true => self.emb.forget(old),
			false => {
				let pos = self.pos;
				self.layers.images.retain(|i| i.start < pos);
				self.emb.cut(pos);
			}
		}
		r
	}

	/// The embeddings of an image ([`Tower::encode`]).
	pub fn encode_image(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Vec<f32>, String> {
		let t = match &mut self.tower {
			Some(t) => t,
			t => {
				let p = self
					.vision
					.as_ref()
					.ok_or("this model has no vision tower")?;
				t.insert(Tower::load(&self.w.card, p)?)
			}
		};
		self.w.experts.make_room(t.needs(hw))?;
		t.encode(patches, pos, hw, None)
	}

	/// Give slots for experts back until others in this process may take `bytes` of
	/// VRAM. Later calls take them again, as after any shortage.
	pub fn make_room(&mut self, bytes: u64) -> Result<(), String> {
		self.w.experts.make_room(bytes).map(|_| ())
	}

	/// The images of the next `n` tokens, however those are fed.
	pub fn images(&mut self, n: usize, spans: &[ImageSpan<'_>]) -> Result<(), String> {
		self.layers.room(self.pos, n)?;
		let images = self.emb.give(self.pos, n, spans)?;
		self.layers.images.extend(images);
		Ok(())
	}

	/// `ids` for [`Engine::prefill`], and the rest for [`Engine::call`].
	fn split<'a>(&self, ids: &'a [u32]) -> (&'a [u32], &'a [u32]) {
		let rest = ids.len() % self.plan.piece;
		ids.split_at(match rest < self.plan.least {
			true => ids.len() - rest,
			false => ids.len(),
		})
	}

	/// Feed `ids` in pieces, with the logits of the last position if asked for
	/// (those of others: [`Engine::rows`]). Each piece goes through the layers
	/// as a whole, so that an expert is read once for all its positions.
	pub fn prefill(&mut self, ids: &[u32], out: Logits) -> Result<(), String> {
		if ids.is_empty() {
			return Ok(());
		}
		self.known(ids)?;
		self.layers.room(self.pos, ids.len())?;
		self.saved.touch(self.pos, ids.len());
		self.fit()?;
		let d = self.w.dims;
		let (nl, per) = (d.nl, d.ne);
		// all that are missing, ahead of their layer, or some of them, and the card
		// copies what it chose of the others
		let mut ahead = self.plan.uploads(ids.len());
		let mut sets = if ahead > 0 { 2 } else { 1 };
		let x = &mut self.w.experts;
		x.end()?;
		// (without room for a layer's the card would read them in place, a job of
		// many milliseconds; a few positions choose few of them)
		if !x.fits(nl, x.places().slots() / sets) {
			(ahead, sets) = match ids.len() < ROOM {
				true => (0, 1),
				false => (usize::MAX, 2),
			};
		}
		let here: Vec<bool> = (0..nl * per)
			.map(|e| x.places().slot(e as u32).is_some())
			.collect();
		let slots = self.recent.lend(x.places(), per, nl, sets);
		x.stage(&slots, sets, nl, ahead, |e| self.recent.likely(e))?;

		// the n-grams of a piece are read while the one before computes
		let mut ctxs = vec![self.ctx];
		let rows: Vec<Vec<_>> = ids
			.chunks(self.plan.piece)
			.map(|p| {
				let mut ctx = ctxs[ctxs.len() - 1];
				let r = p.iter().map(|&t| self.hash.ids(ctx.push(t, EOS)));
				let r = r.collect();
				ctxs.push(ctx);
				r
			})
			.collect();
		let mut last = vec![0u32; nl * per];
		let mut read = Vec::new();
		let (n, mut at) = (ids.chunks(self.plan.piece).len(), 0);
		let mut done = Ok(());
		for (i, p) in ids.chunks(self.plan.piece).enumerate() {
			for r in rows.iter().take(i + 2).skip(i + read.len()) {
				read.push(self.table.gather_many(r, AHEAD_READERS));
			}
			let o = if i + 1 == n { out } else { Logits::None };
			done = self.catch_up(p[0]);
			if done.is_ok() {
				done = read.remove(0).and_then(|r| self.piece(p, r, ahead, o));
			}
			if done.is_err() {
				break;
			}
			self.ctx = ctxs[i + 1];
			self.watch(p);
			self.pos += p.len();
			self.left(p.len() - 1, 1, self.pos - 1, &[]);
			self.stats.positions += p.len();
			for (l, last) in last.chunks_exact_mut(per).enumerate() {
				let seen = self.layers.chosen(l);
				for (e, (last, &t)) in last.iter_mut().zip(seen).enumerate() {
					if t > 0 {
						*last = at as u32 + t;
						self.stats.read += 1;
						self.stats.missed += !here[l * per + e] as usize;
					}
				}
			}
			at += p.len();
		}
		// (the last layer's copies are there if it chose them)
		let layers = &self.layers;
		let ok = done.is_ok();
		self.w
			.experts
			.unstage(|e, up| ok && (up || layers.chosen(e as usize / per)[e as usize % per] > 0));
		done?;
		let seen: Vec<(u32, u32)> = (0..).zip(last).filter(|&(_, t)| t > 0).collect();
		self.recent.piece(&seen, ids.len());
		Ok(())
	}

	/// One piece through all layers, from its tokens and its n-gram rows. Every
	/// layer is a job or two, sent as soon as it is recorded.
	fn piece(
		&mut self,
		ids: &[u32],
		rows: ngram::Pending,
		ahead: usize,
		out: Logits,
	) -> Result<(), String> {
		let (n, nl) = (ids.len(), self.w.dims.nl);
		let calls = chunks(n);
		for (c, &(at, k)) in calls.iter().enumerate() {
			self.layers.set_pos(c, self.pos + at, k)?;
		}
		self.embeddings(ids, self.pos);
		let (l, x) = (&self.layers, &self.w.experts);
		let from = (ahead < usize::MAX).then(|| x.from().addr);
		let ahead = ahead > 0;
		// (a wait for a value that no job signals would never end: every round of a
		// layer signals `comp`, what is uploaded for one the others)
		let base = self.sent;
		self.sent += x.rounds(nl - 1).end as u64;
		// what `comp` reaches when the first `l` layers are done
		let done_at = |l: usize| base + x.rounds(l).start as u64;
		let [comp, up, keys] = self.lines;
		let sparse = Layers::sparse(self.pos + n);
		let call = |c: usize, (at, n): (usize, usize)| Call {
			at,
			n,
			slot: c,
			sparse,
			undo: false,
		};
		// Each attention layer's keys and values go out as soon as their room is
		// free, in a part for each layer until then. The copy queue takes its jobs in
		// order: all at once they would hold up the experts of the layers between.
		let brought: Vec<Vec<Job>> = (0..nl)
			.map(|i| l.bring(i, self.pos, KEY_PARTS))
			.collect::<Result<_, _>>()?;
		let mut kept: Vec<&Job> = Vec::new();
		let mut jobs: Vec<Job> = Vec::with_capacity(2 * nl);
		let mut kinds = Vec::with_capacity(2 * nl);
		let mut copies = 0;
		let mut rows = Some(rows);
		let mut send = || -> Result<(), String> {
			for i in 0..nl {
				let mut s: Steps = Vec::new();
				if i == 0 {
					calls.iter().for_each(|&(at, k)| s.extend(l.embed(at, k)));
				}
				if i == PLE_LAYER {
					if let Some(r) = rows.take() {
						let r = r.wait()?;
						l.io.ngram.slice::<u16>(r.len()).copy_from_slice(&r);
					}
				}
				s.extend(l.unpack(i));
				for (c, &rows) in calls.iter().enumerate() {
					s.extend(l.first(i, call(c, rows)));
				}
				let rounds = x.rounds(i);
				// (the round before last was the last to read these slots; it must be
				// sent already)
				let mut upload = |r: usize| -> Result<(), String> {
					if let Some(u) = x.uploads().get(r).filter(|_| r < rounds.end) {
						let t = base + r as u64;
						u.submit_on(&[(comp, t.saturating_sub(1))], &[(up, t + 1)])?;
						copies += 1;
					}
					Ok(())
				};
				upload(rounds.start)?;
				upload(rounds.start + 1)?;
				for (k, j) in (1..=KEY_PARTS).rev().enumerate() {
					let Some(p) = brought.get(i + j - 1).and_then(|b| b.get(k)) else {
						continue;
					};
					// layer `to - 4` had the room before
					let to = i + j - 1;
					let done: &[_] = if j == 1 {
						&[(keys, done_at(to) + 1)]
					} else {
						&[]
					};
					p.submit_on(&[(comp, done_at(to - KEY_PARTS))], done)?;
					kept.push(p);
				}
				let mut wait = Vec::new();
				if !brought[i].is_empty() {
					wait.push((keys, done_at(i) + 1));
				}
				if ahead {
					let j = l.record(&s)?;
					j.submit_on(&wait, &[])?;
					jobs.push(j);
					kinds.push(l.kinds(&s));
					s = Vec::new();
					wait = Vec::new();
				}
				s.extend(l.share_out(i, n, x.round(i, rounds.start), from));
				for r in rounds.clone() {
					let t = base + r as u64;
					if ahead {
						wait.push((up, t + 1));
					}
					s.extend(l.round(i, x.round(i, r)));
					if r + 1 < rounds.end {
						let j = l.record(&s)?;
						j.submit_on(&wait, &[(comp, t + 1)])?;
						jobs.push(j);
						kinds.push(l.kinds(&s));
						(s, wait) = (Vec::new(), Vec::new());
						upload(r + 2)?;
					}
				}
				s.extend(l.add_up(n));
				calls
					.iter()
					.for_each(|&(at, k)| s.extend(l.last(at, k, true)));
				if i + 1 == nl && l.drafts() && self.plan.drafts {
					s.extend(l.unpack(nl));
					// (the token after the last position is not known yet)
					for (c, &(at, k)) in calls.iter().enumerate() {
						let k = k.min(n - 1 - at);
						let e = l.io.tokens.addr + ((at + 1) * self.w.dims.w * 2) as u64;
						s.extend(l.draft_keys(l.streams(at), e, k, c));
					}
				}
				if i + 1 == nl && out == Logits::Last {
					s.extend(l.mix(n - 1, 1));
					s.extend(l.head(n - 1, 1, self.logits.addr));
				}
				let j = l.record(&s)?;
				j.submit_on(&wait, &[(comp, base + rounds.end as u64)])?;
				jobs.push(j);
				kinds.push(l.kinds(&s));
			}
			Ok(())
		};
		let sent = send();
		// whatever was sent must end before anything it uses goes away
		let (mut card, mut ended) = (0.0, Ok(()));
		let copies = kept.into_iter().chain(&x.uploads()[..copies]);
		for (i, j) in jobs.iter().chain(copies).enumerate() {
			match j.wait() {
				Ok(s) if i < jobs.len() => {
					card += s;
					if let Err(e) = l.tally(j, &kinds[i]) {
						ended = Err(e);
					}
				}
				Ok(_) => {}
				Err(e) => ended = Err(e),
			}
		}
		self.stats.card += card;
		self.tail = calls.last().map_or((0, 0), |&(at, k)| (self.pos + at, k));
		sent.and(ended)
	}

	/// With `QWEN_CARD_SHARES`: the card's seconds by kernel since the last
	/// call, as [`Layers::shares`].
	pub fn shares(&self) -> Vec<(String, f64, usize)> {
		self.layers.shares()
	}

	/// The logits of the last call or prefill with [`Logits::Last`].
	pub fn logits(&self) -> &[f32] {
		let v = self.vocab();
		&self.logits.slice::<f32>(v)[..v]
	}

	/// [`Layers::audit`] of the last layer at up to `rows` positions of the
	/// last call, its last one among them. After a prefill only without
	/// [`Plan::drafts`].
	pub fn audit(&self, rows: usize, norms: [&[f32]; 2]) -> Result<Audit, String> {
		let n = self.tail.1;
		let rows: Vec<usize> = (1..=rows.min(n)).map(|i| i * n / rows.min(n) - 1).collect();
		self.layers
			.audit(self.w.dims.nl - 1, self.tail, &rows, norms)
	}

	/// What the process holds of VRAM and may hold.
	pub fn vram(&self) -> offload::vram::State {
		self.w.card.vram()
	}

	/// The logits of rows `at..at + n`, up to [`FEW`], of the last piece.
	pub fn rows(&mut self, at: usize, n: usize) -> Result<&[f32], String> {
		let l = &self.layers;
		let mut s = l.mix(at, n);
		s.extend(l.head(at, n, self.logits.addr));
		l.record(&s)?.run()?;
		Ok(&self.logits.slice::<f32>(FEW * self.vocab())[..n * self.vocab()])
	}

	fn known(&self, ids: &[u32]) -> Result<(), String> {
		let v = self.vocab();
		match ids.iter().find(|&&t| t as usize >= v) {
			Some(t) => Err(format!("token {t} is not one of {v}")),
			None => Ok(()),
		}
	}

	/// Keep within what Windows grants. No job may be running.
	fn fit(&mut self) -> Result<(), String> {
		let now = Instant::now();
		let (next, pause, taken) = &mut self.more;
		if self.w.experts.fit()? > 0 {
			// (too much was taken, or another application came)
			*pause = match taken.is_some_and(|t| now - t < *pause + PAUSE[0]) {
				true => (*pause * 2).min(PAUSE[1]),
				false => PAUSE[0],
			};
			*next = now + *pause;
		} else if now >= *next {
			let (keep, count) = self.w.experts.grow(vram::reserve(RESERVE))?;
			if keep < count {
				*taken = Some(now);
			}
			*next = now + STEP;
		}
		Ok(())
	}

	/// Whether the card is lost: everything fails then, and the sequence is gone.
	pub fn is_lost(&self) -> bool {
		self.w.card.is_lost()
	}

	pub fn card(&self) -> &Card {
		&self.w.card
	}

	/// The slots for experts in VRAM.
	pub fn slots(&self) -> usize {
		self.w.experts.places().slots()
	}

	/// Feed 1 to [`FEW`] tokens in one call; the logits asked for, `[vocab]` a
	/// position.
	pub fn call(&mut self, ids: &[u32], out: Logits) -> Result<&[f32], String> {
		self.few(ids, out, false)?;
		Ok(self.logits_of(match out {
			Logits::None => 0,
			Logits::Last => 1,
			Logits::All => ids.len(),
		}))
	}

	/// The logits of the first `rows` positions of the last call, `[vocab]` a
	/// position.
	pub fn last(&self, rows: usize) -> &[f32] {
		self.logits_of(rows)
	}

	fn logits_of(&self, rows: usize) -> &[f32] {
		let v = self.vocab();
		&self.logits.slice::<f32>(FEW * v)[..rows * v]
	}

	/// [`Engine::call`], which [`Layers::undo`] can take back in part if `undo`.
	fn few(&mut self, ids: &[u32], out: Logits, undo: bool) -> Result<(), String> {
		let n = ids.len();
		if n == 0 || n > FEW {
			return Err(format!("{n} tokens in one call, not 1 to {FEW}"));
		}
		self.known(ids)?;
		self.layers.room(self.pos, n)?;
		self.back.tried = None;
		self.catch_up(ids[0])?;
		self.layers.set_pos(0, self.pos, n)?;
		self.saved.touch(self.pos, n);
		if self.calls.is_multiple_of(FIT_EVERY) {
			self.fit()?;
		}
		self.calls += 1;
		let ctx = self.inputs(ids)?;
		let sparse = Layers::sparse(self.pos + n);
		self.open()?;
		self.run(Key::Call(n, sparse, out, undo))?;
		// (after an error the sequence is where it was, for the host)
		self.ctx = ctx;
		self.tail = (self.pos, n);
		self.watch(ids);
		self.left(0, n, self.pos, &ids[1..]);
		self.pos += n;
		self.stats.positions += n;
		self.exchange(n)
	}

	/// Run the job of `key`, recorded at its first use.
	fn run(&mut self, key: Key) -> Result<(), String> {
		if !self.jobs.contains_key(&key) {
			let j = match key {
				Key::Call(n, sparse, out, undo) => self.record(n, sparse, out, undo)?,
				_ => self.draft_job(key)?,
			};
			self.jobs.insert(key, j);
		}
		let (j, k) = &self.jobs[&key];
		self.stats.card += j.run()?;
		self.layers.tally(j, k)?;
		// the row a prefill ends in is another one each time
		if matches!(key, Key::Keys(row, _) | Key::Draft(row, ..) if row >= 2 * FEW) {
			self.jobs.remove(&key);
		}
		Ok(())
	}

	/// The embeddings of `ids` and of their n-grams to where the card reads
	/// them; the n-gram context behind them.
	fn inputs(&mut self, ids: &[u32]) -> Result<Ctx, String> {
		let mut ctx = self.ctx;
		let rows: Vec<_> = ids
			.iter()
			.map(|&t| self.hash.ids(ctx.push(t, EOS)))
			.collect();
		// those read ahead, as long as they are the call's
		let ahead = std::mem::take(&mut self.ahead);
		let k = ahead
			.iter()
			.zip(&rows)
			.take_while(|(a, r)| a.0 == **r)
			.count();
		let rest = match k < rows.len() {
			true => Some(self.table.gather_async(&rows[k..], READERS)?),
			false => None,
		};
		self.embeddings(ids, self.pos);
		let mut at = 0;
		for p in ahead.into_iter().take(k).map(|a| a.1).chain(rest) {
			let r = p.wait()?;
			self.layers.io.ngram.slice::<u16>(at + r.len())[at..].copy_from_slice(&r);
			at += r.len();
		}
		Ok(ctx)
	}

	/// Start reading the n-gram rows of `t`, which follows the context `c`.
	pub(super) fn read_ahead(&mut self, c: &mut Ctx, t: u32) -> Result<(), String> {
		let h = self.hash.ids(c.push(t, EOS));
		let p = self.table.gather_async(&[h], READERS)?;
		self.ahead.push((h, p));
		Ok(())
	}

	/// The embeddings of `ids`, from position `pos` on, to where the card reads
	/// them.
	fn embeddings(&self, ids: &[u32], pos: usize) {
		let to = self.layers.io.tokens.slice(ids.len() * self.w.dims.w * 2);
		self.emb.write(ids.iter().copied(), pos, to);
	}

	/// The job of a call: the streams, all layers, and the output head for the
	/// positions that need it.
	fn record(
		&self,
		n: usize,
		sparse: bool,
		out: Logits,
		undo: bool,
	) -> Result<(Job, Kinds), String> {
		let l = &self.layers;
		let experts = self.w.experts.reach();
		let mut s: Steps = l.embed(0, n);
		let c = Call {
			at: 0,
			n,
			slot: 0,
			sparse,
			undo,
		};
		for i in 0..self.w.dims.nl {
			s.extend(l.whole(i, c, experts));
		}
		let (at, rows) = match out {
			Logits::None => return Ok((l.record_few(&s)?, l.kinds(&s))),
			Logits::Last => (n - 1, 1),
			Logits::All => (0, n),
		};
		s.extend(l.mix(at, rows));
		s.extend(l.head(at, rows, self.logits.addr));
		Ok((l.record_few(&s)?, l.kinds(&s)))
	}

	/// Let the experts the last call missed replace the ones unused for longest.
	fn exchange(&mut self, n: usize) -> Result<(), String> {
		let ne = self.w.dims.ne;
		let mut seen = Vec::with_capacity(self.w.dims.nl * n * self.w.dims.topk);
		for l in 0..self.w.dims.nl {
			let at = seen.len();
			seen.extend(
				self.layers
					.seen(l, n)
					.iter()
					.map(|&e| l as u32 * ne as u32 + e),
			);
			if n > 1 {
				seen[at..].sort_unstable();
			}
		}
		let at = seen.len();
		let mtp = (self.w.dims.nl * ne) as u32;
		seen.extend(self.extra.drain(..).map(|e| mtp + e));
		seen[at..].sort_unstable();
		seen.dedup();
		let x = &mut self.w.experts;
		let in_ram = |x: &crate::experts::Experts| {
			seen.iter()
				.filter(|&&e| x.places().slot(e).is_none())
				.count()
		};
		let missed = in_ram(x);
		self.stats.read += seen.len();
		self.stats.missed += missed;
		self.recent.used(&seen, n);
		// those the card kept are there now
		self.stats.moved += x.end()?;
		self.need = (SLACK * self.need).max(missed as f64);
		if self.layers.keeps() {
			return Ok(());
		}
		let moves = self.recent.exchange(x.places(), &seen);
		self.stats.moved += moves.len();
		x.begin(&moves)
	}

	/// Empty slots for the experts that the next calls read from RAM, about as many
	/// as the last ones did. No job may be running.
	fn open(&mut self) -> Result<(), String> {
		let x = &mut self.w.experts;
		if x.is_open() || !self.layers.keeps() {
			return Ok(());
		}
		x.end()?;
		let slots = x.places().slots();
		let k = (1.2 * self.need) as usize + 8;
		let least = self.recent.least(x.places(), k.min(slots / 6).min(LAND));
		x.open(&least)
	}
}

impl Drop for Engine {
	fn drop(&mut self) {
		// (an error means that nothing is freed any more)
		let _ = self.w.experts.end();
		for t in self.lines {
			self.w.card.drop_timeline(t);
		}
		self.saved.free(&self.w.card);
		self.w.card.free(self.logits);
		self.w.card.free(self.next);
		self.w.card.free(self.guess);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_piece_is_split_into_long_calls() {
		for n in FEW + 1..=PIECE {
			let c = chunks(n);
			assert_eq!(c.len(), n.div_ceil(CHUNK), "{n}");
			assert_eq!(c.iter().map(|c| c.1).sum::<usize>(), n);
			let mut at = 0;
			for &(a, k) in &c {
				assert!(
					a == at && a % 64 == 0 && k > FEW && k <= CHUNK,
					"{n}: {c:?}"
				);
				at += k;
			}
		}
	}
}
