//! The model from token ids to logits.
//!
//! A call of up to [`Sizes::few`] positions is one job on the card. More are a piece, of up to [`CHUNK`],
//! whose layers go out in several jobs, so that the desktop gets its turn between them. The host's
//! part is looking up the token embeddings.
//!
//! Drafts (`drafts`) come from the MTP layer or from the DFlash2 drafter, whichever is loaded; text
//! that repeats the context is drafted by the caller.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::embeds::ImageSpan;
use cardbuild::flash::mrope;
use cardbuild::qwen35::looped;
use offload::card::{Buf, Card, Disp, Job, Mem, Pipe, Timeline};
use offload::vram;
use quant::ltime::span;
use quant::snap::{self, Chunk};
use sampler::Fed;

use super::layers::{page, Call, Layers, Stays, Steps, AHEAD, BATCHES, CHUNK, WINDOW};
use super::sizes::Sizes;
use super::weights::{Drafts, Files};
use crate::config::{Arch, Config};
use crate::embeds::Embeds;
use crate::engine::Stats;
use crate::pending::{Back, Undoable};
use crate::session::{Core, Pick};
use crate::state::{Kept, Saved};
use crate::vision::Tower;
use crate::weights::RESERVE;

mod drafts;
mod run;
use drafts::Spec;

/// Positions of a sequence at most, and Muse-Glimmer's.
pub const CTX: usize = 1 << 18;
pub const MUSE_CTX: usize = 1 << 20;
/// Layers of a job of a piece.
const GROUP: usize = 8;
/// Calls of a few positions between two looks at the VRAM.
const FIT_EVERY: usize = 64;
/// Bytes of the pages taken at once, time between that, and how long none is taken after a shortage:
/// twice as long each time it comes back soon, up to the second.
const MORE: u64 = 260 << 20;
const STEP: Duration = Duration::from_secs(1);
const PAUSE: [Duration; 2] = [Duration::from_secs(5), Duration::from_secs(300)];

/// Jobs that are recorded once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
	/// positions, how many of the last ones get logits, whether some may be taken back,
	/// [`Call::ahead`] and [`Call::fork`]
	Few(usize, usize, bool, bool, usize),
	/// the layers of a piece of [`CHUNK`], whether the drafter sees its positions, and [`Call::ahead`]
	Piece(bool, bool),
	/// takes back the rest of the last call
	Undo(Stays),
	/// the MTP layer's keys and values: row of the residual, rows
	Keys(usize, usize),
	/// its draft: row of the residual, or the rows of the draft before that it goes on from; rows
	/// whether it may be any token
	Draft(Result<usize, usize>, usize, bool),
	/// the drafter's block, and [`Key::Undo`] beside it; whether its drafts may be any token
	Block(Stays, bool),
	/// a run of calls whose tokens the card draws
	Run,
}

/// A job and what its steps do.
type Named = (Job, Vec<&'static str>);

/// Jobs that run one after the other.
#[derive(Default)]
struct Jobs {
	/// with the number of the batch of pages it reads, if it waits for one; they count up from 0
	steps: Vec<(Named, Option<usize>)>,
	/// the copies of these batches, for the transfer queue
	fetches: Vec<Job>,
}

impl Jobs {
	fn one(j: Named) -> Jobs {
		Jobs {
			steps: vec![(j, None)],
			fetches: Vec::new(),
		}
	}
}

pub struct Engine {
	/// they use the buffers of the fields below
	jobs: HashMap<Key, Jobs>,
	/// timelines: batches of pages that are in the ring, and that are done with; what both reached
	/// when no job runs
	lines: [Timeline; 2],
	sent: u64,
	layers: Layers,
	/// the layers' weights
	files: Files,
	/// `[few][vocab]`, host memory
	logits: Buf,
	emb: Embeds,
	/// the vision tower's file, and the tower once there was an image
	vision: Option<PathBuf>,
	tower: Option<Tower>,
	drafts: Option<Drafts>,
	spec: Spec,
	/// what a run of tokens that the card draws needs, once there was one
	own: Option<run::Own>,
	/// there was no room for that
	no_run: bool,
	pos: usize,
	/// positions a sequence may have
	ctx: usize,
	/// the tokens that get logits
	tokens: Range<usize>,
	saved: Saved,
	/// calls of a few positions so far
	calls: usize,
	/// when to take VRAM again, how long to wait after a shortage, and when some was taken last
	more: (Instant, Duration, Option<Instant>),
	pub stats: Stats,
	/// with `QWEN_CARD_SHARES`: seconds and steps by what a step does; every step is timed by itself
	/// then
	shares: Option<RefCell<HashMap<&'static str, (f64, usize)>>>,
}

impl Engine {
	/// For sequences of up to `ctx` positions.
	pub fn load(c: &Config, ctx: usize) -> Result<Engine, String> {
		let most = if c.arch == Arch::Muse { MUSE_CTX } else { CTX };
		if ctx == 0 || ctx > most {
			return Err(format!("a context of {ctx} positions, not 1 to {most}"));
		}
		let mut files = Files::open(c)?;
		if files.looped.is_some() && ctx > looped::POSITIONS {
			return Err(format!(
				"a context of {ctx} positions, this model has {}",
				looped::POSITIONS
			));
		}
		let card = files.card.clone();
		let sp = span(|| "qwen35: layers".into());
		let mut layers = Layers::new(&files)?;
		sp.end();
		// (the keys and values that the drafter displaces to RAM cost less than slower drafts)
		let drafts = Drafts::of(c)?;
		if let Some((d, p)) = drafts {
			files.draft_with(d, p)?;
			layers.draft_with(&files)?;
		}
		let drafts = drafts.map(|d| d.0);
		let (r, emb) = std::thread::scope(|s| {
			let emb = s.spawn(|| files.embeddings(&c.emb));
			(files.load(), emb.join())
		});
		r?;
		let emb = emb.map_err(|_| "a reader panicked")??;
		layers.make_keys(ctx, card.vram().left(vram::reserve(RESERVE)))?;
		let tokens = 0..files.vocab;
		let v = card.vram();
		let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
		eprintln!(
			"qwen35: {}: {:.2} GiB in use of {:.2} granted; a context of {ctx} tokens, the keys and values of {} in VRAM; drafts: {}",
			card.name,
			gib(v.used),
			gib(v.budget),
			layers.near().min(ctx),
			match drafts {
				Some(Drafts::Dflash) => "DFlash2",
				Some(Drafts::Mtp) => "MTP layer",
				None => "none",
			}
		);
		let saved = Saved::of(&layers);
		Ok(Engine {
			jobs: HashMap::new(),
			lines: [card.timeline()?, card.timeline()?],
			sent: 0,
			logits: card.buf((files.d.few * files.vocab * 4) as u64, Mem::HostCached)?,
			drafts,
			spec: Spec::new(&card, &mut files)?,
			own: None,
			no_run: false,
			layers,
			files,
			emb,
			vision: c.vision.clone(),
			tower: None,
			pos: 0,
			ctx,
			tokens,
			saved,
			calls: 0,
			more: (Instant::now() + PAUSE[0], PAUSE[0], None),
			stats: Stats::default(),
			shares: std::env::var_os("QWEN_CARD_SHARES")
				.filter(|v| v != "0")
				.map(|_| RefCell::default()),
		})
	}

	fn check(&self, ids: &[u32]) -> Result<(), String> {
		let (v, end) = (self.files.vocab, self.pos + ids.len());
		if let Some(t) = ids.iter().find(|&&t| t as usize >= v) {
			return Err(format!("token {t} is not one of {v}"));
		}
		match end > self.ctx {
			true => Err(format!("positions {} to {end} of {}", self.pos, self.ctx)),
			false => Ok(()),
		}
	}

	/// The steps `s`, so many times. `few`: a chain of small steps.
	fn record(
		&self,
		s: &[(&'static str, Vec<Disp>)],
		times: usize,
		few: bool,
	) -> Result<Named, String> {
		if std::env::var_os("QWEN_LIST_STEPS").is_some() {
			for (i, (k, d)) in s.iter().enumerate() {
				let g: Vec<_> = d.iter().map(|d| d.grid).collect();
				eprintln!("STEP {i} {k} {g:?}");
			}
			eprintln!("STEP END");
		}
		let marks = self.shares.is_some();
		let d: Vec<&[Disp]> = s.iter().map(|s| &s.1[..]).collect();
		let j = match few {
			true => self.files.card.record_chain(&d, times, marks)?,
			false => self.files.card.record_steps(&d, times, marks)?,
		};
		let names = s.iter().map(|s| s.0);
		Ok((j, names.cycle().take(times * s.len()).collect()))
	}

	/// Run jobs one after the other.
	fn run(&mut self, jobs: &Jobs) -> Result<(), String> {
		let ([came, read], base) = (self.lines, self.sent);
		let (mut sent, mut copies) = (0, 0);
		// (waits only for what a job sent before signals: else the card would not come back)
		let mut go = || -> Result<(), String> {
			let mut fetch = |upto: usize| -> Result<(), String> {
				while copies < upto.min(jobs.fetches.len()) {
					let after = (copies + 1).saturating_sub(BATCHES) as u64;
					let done = [(came, base + copies as u64 + 1)];
					jobs.fetches[copies].submit_on(&[(read, base + after)], &done)?;
					copies += 1;
				}
				Ok(())
			};
			fetch(BATCHES)?;
			for ((j, _), batch) in &jobs.steps {
				let at = batch.map(|b| base + b as u64 + 1);
				let line = |t: Timeline| at.map(|v| (t, v));
				j.submit_on(line(came).as_slice(), line(read).as_slice())?;
				sent += 1;
				if let Some(b) = batch {
					fetch(b + 1 + BATCHES)?;
				}
			}
			Ok(())
		};
		let mut done = go();
		// whatever was sent must end before anything it uses goes away
		for j in &jobs.fetches[..copies] {
			done = done.and(j.wait().map(|_| ()));
		}
		self.sent += jobs.fetches.len() as u64;
		for ((j, k), _) in &jobs.steps[..sent] {
			match j.wait() {
				Ok(s) => self.stats.card += s,
				Err(e) => {
					done = done.and(Err(e));
					continue;
				}
			}
			let Some(sh) = &self.shares else { continue };
			let mut sh = sh.borrow_mut();
			for (k, t) in k.iter().zip(j.marks()?) {
				let e = sh.entry(k).or_default();
				*e = (e.0 + t, e.1 + 1);
			}
		}
		done
	}

	/// With `QWEN_CARD_SHARES`: the card's seconds and steps by what they do since the last call, the
	/// longest first.
	pub fn shares(&self) -> Vec<(&'static str, f64, usize)> {
		let all = self.shares.as_ref().map(RefCell::take).unwrap_or_default();
		let mut v: Vec<_> = all.into_iter().map(|(k, (t, n))| (k, t, n)).collect();
		v.sort_by(|a, b| b.1.total_cmp(&a.1));
		v
	}

	/// Run the job of `key`, recorded at its first use.
	fn run_key(&mut self, key: Key) -> Result<(), String> {
		let few = self.files.d.few;
		let jobs = match self.jobs.remove(&key) {
			Some(j) => j,
			None => self.draft_job(key)?,
		};
		let done = self.run(&jobs);
		// (the row a piece ends in is another one each time)
		if !matches!(key, Key::Keys(row, _) | Key::Draft(Ok(row), ..) if row >= few) {
			self.jobs.insert(key, jobs);
		}
		done
	}

	/// Feed up to [`CHUNK`] tokens at once; the logits of the last `rows` of them, up to [`Sizes::few`].
	pub fn call(&mut self, ids: &[u32], rows: usize) -> Result<&[f32], String> {
		self.call_by(ids, rows, false, true)
	}

	/// [`Engine::call`], which [`Layers::undo`] can take back in part if `undo`. `seen`: the drafter
	/// may see its positions.
	fn call_by(
		&mut self,
		ids: &[u32],
		rows: usize,
		undo: bool,
		seen: bool,
	) -> Result<&[f32], String> {
		let (n, few) = (ids.len(), self.files.d.few);
		if n == 0 || n > CHUNK || rows > n.min(few) {
			return Err(format!("{n} tokens in a call, logits of {rows}"));
		}
		self.check(ids)?;
		self.spec.back.tried = None;
		self.settle()?;
		self.catch_up(ids[0])?;
		self.watch(ids);
		self.calls += 1;
		if n > few || self.calls.is_multiple_of(FIT_EVERY) {
			self.fit()?;
		}
		let ahead = self.reach(self.pos, n)?;
		self.layers.set_pos(0, self.pos, n)?;
		self.saved.touch(self.pos, n);
		let to = self.layers.tokens.slice(n * self.files.d.w * 2);
		self.emb.write(ids.iter().copied(), self.pos, to);
		let fork = if n <= few { self.layers.forks() } else { 0 };
		let key = match n {
			n if n <= few => Some(Key::Few(n, rows, undo, ahead, fork)),
			CHUNK => Some(Key::Piece(seen, ahead)),
			_ => None,
		};
		let known = key.and_then(|k| self.jobs.remove(&k));
		let c = Call {
			n,
			slot: 0,
			undo,
			ahead,
			fork,
		};
		let jobs = known.map_or_else(|| self.jobs_of(c, rows, seen), Ok)?;
		let done = self.run(&jobs);
		if let Some(k) = key {
			self.jobs.insert(k, jobs);
		}
		done?;
		if n > few && rows > 0 {
			self.rows(n - rows, rows)?;
		}
		match n > few {
			true => self.left(n - 1, 1, self.pos + n - 1, &[]),
			false => self.left(0, n, self.pos, &ids[1..]),
		}
		self.pos += n;
		self.stats.positions += n;
		Ok(self.last(rows))
	}

	/// Keep within what Windows grants, by pages of keys and values that go to RAM or come back. No job
	/// may be running.
	fn fit(&mut self) -> Result<(), String> {
		let (card, now) = (self.files.card.clone(), Instant::now());
		let mut gone = 0;
		while card.vram().crowded() && self.give_back(1)? > 0 {
			gone += 1;
		}
		let (next, pause, taken) = &mut self.more;
		if gone > 0 {
			// (too much was taken, or another application came)
			*pause = match taken.is_some_and(|t| now - t < *pause + PAUSE[0]) {
				true => (*pause * 2).min(PAUSE[1]),
				false => PAUSE[0],
			};
			*next = now + *pause;
		} else if now >= *next && self.layers.missing() > 0 {
			*next = now + STEP;
			let room = card.vram().left(vram::reserve(RESERVE)).min(MORE);
			let n = room as usize / page(&self.files.d);
			if n > 0 {
				*taken = Some(now);
				self.layers.take_more(n)?;
				self.jobs.clear();
			}
		}
		Ok(())
	}

	/// Let `n` pages of keys and values go from VRAM to RAM, the last ones; how many there were. The
	/// output stays the same.
	fn give_back(&mut self, n: usize) -> Result<usize, String> {
		let n = self.layers.give_back(n)?;
		if n > 0 {
			self.jobs.clear();
		}
		Ok(n)
	}

	/// Let the keys and values of only so many positions be in VRAM, for checks.
	pub fn limit(&mut self, positions: usize) -> Result<(), String> {
		self.jobs.clear();
		self.layers.limit(positions)
	}

	/// [`Core::only`]; the logits of the other tokens are old ones then.
	fn only_of(&mut self, tokens: Range<usize>) -> Result<(), String> {
		let whole = [tokens.start, tokens.end]
			.iter()
			.all(|t| t.is_multiple_of(128));
		if tokens.is_empty() || tokens.end > self.files.vocab || !whole {
			return Err(format!("no logits for the tokens {tokens:?}"));
		}
		if self.tokens != tokens {
			self.tokens = tokens;
			self.jobs.clear();
			let own = self.own.take();
			own.into_iter().for_each(|o| o.free(&self.files.card));
		}
		Ok(())
	}

	/// What drafts.
	pub fn drafter(&self) -> Option<Drafts> {
		self.drafts
	}

	/// Positions whose keys and values are in VRAM.
	pub fn near(&self) -> usize {
		self.layers.near()
	}

	/// Room for `end` positions, and jobs that read all their pages, for calls whose pages do not come
	/// ahead.
	fn room(&mut self, end: usize) -> Result<(), String> {
		if !self.layers.reach(end)? {
			self.jobs.clear();
		}
		Ok(())
	}

	/// Room for `n` positions from `pos` on, and jobs that read all their pages; [`Call::ahead`] for
	/// them.
	fn reach(&mut self, pos: usize, n: usize) -> Result<bool, String> {
		let mut same = self.layers.reach(pos + n)?;
		let ahead = self.layers.open(pos, n, &mut same)?;
		if !same {
			self.jobs.clear();
		}
		Ok(ahead)
	}

	/// Those of a call; the logits only of a few positions'.
	fn jobs_of(&self, c: Call, rows: usize, seen: bool) -> Result<Jobs, String> {
		let (l, n) = (&self.layers, c.n);
		let few = n <= l.dm.few;
		let mut jobs = Jobs::default();
		if c.ahead {
			jobs.fetches = l.fetches()?;
		}
		let mut batch = 0;
		let mut add = |s: &mut Steps| -> Result<(), String> {
			for (i, s) in l
				.fused(std::mem::take(s))
				.split(|s| s.0 == AHEAD)
				.enumerate()
			{
				let wait = (i > 0).then(|| {
					batch += 1;
					batch - 1
				});
				if !s.is_empty() {
					jobs.steps.push((self.record(s, 1, few)?, wait));
				}
			}
			Ok(())
		};
		let (mut s, nl) = (l.embed(n), l.dm.nl);
		for i in 0..nl {
			s.extend(l.enter(i, n));
			s.extend(l.layer(i, c));
			if seen {
				s.extend(l.read(i, n));
			}
			if i + 1 == nl && seen {
				s.extend(l.context(c));
			}
			if i + 1 == nl && !few && l.has_mtp() {
				// (the token after the last position is not known yet)
				let e = l.tokens.addr + (l.dm.w * 2) as u64;
				s.extend(l.draft_keys(0, e, n - 1, 0));
			}
			if !few && ((i + 1).is_multiple_of(GROUP) || i + 1 == nl) {
				add(&mut s)?;
			}
		}
		if few {
			if rows > 0 {
				s.extend(l.logits(n - rows, rows, self.logits.addr, &self.tokens));
			}
			add(&mut s)?;
		}
		Ok(jobs)
	}

	/// The logits of rows `at..at + n`, up to [`Sizes::few`], of the last call.
	pub fn rows(&mut self, at: usize, n: usize) -> Result<&[f32], String> {
		let l = &self.layers;
		let j = self.record(&l.logits(at, n, self.logits.addr, &self.tokens), 1, true)?;
		self.run(&Jobs::one(j))?;
		Ok(self.last(n))
	}

	/// The images of the next `n` tokens, however those are fed.
	pub fn images(&mut self, n: usize, spans: &[ImageSpan<'_>]) -> Result<(), String> {
		let images = self.emb.give(self.pos, n, spans)?;
		if self.files.d.by_grid() {
			self.layers.images.extend(images);
		}
		Ok(())
	}

	/// `rows`: those of the last tokens that get logits, 0 or 1.
	fn feed(&mut self, ids: &[u32], rows: usize) -> Result<(), String> {
		self.check(ids)?;
		let mut left = ids.len();
		for ids in ids.chunks(CHUNK) {
			left -= ids.len();
			let rows = if left == 0 { rows } else { 0 };
			self.call_by(ids, rows, false, left < WINDOW)?;
		}
		Ok(())
	}

	/// For checks: the residual `[n][w]` after layer `l` alone, whose sequence starts with `x`, in calls
	/// of these sizes in turns. The engine's own sequence is gone.
	pub fn one(&mut self, l: usize, x: &[f32], sizes: &[usize]) -> Result<Vec<f32>, String> {
		self.reset()?;
		let w = self.files.d.w;
		let s = self
			.files
			.card
			.buf((CHUNK * w * 4) as u64, Mem::HostCached)?;
		let mut out = Vec::with_capacity(x.len());
		let mut sizes = sizes.iter().cycle();
		let mut go = || -> Result<(), String> {
			while out.len() < x.len() {
				let at = out.len();
				let n = sizes.next().map_or(1, |&n| n.min((x.len() - at) / w));
				let (card, bytes) = (&self.files.card, (n * w * 4) as u64);
				s.slice(n * w).copy_from_slice(&x[at..at + n * w]);
				card.run_copy(&[(s, self.layers.x, vec![(0, 0, bytes)])])?;
				self.layers.reach(at / w + n)?;
				self.layers.set_pos(0, at / w, n)?;
				let steps = self.layers.layer(
					l,
					Call {
						n,
						slot: 0,
						undo: false,
						ahead: false,
						fork: 0,
					},
				);
				let steps = self.layers.fused(steps);
				self.record(&steps, 1, n <= self.files.d.few)?.0.run()?;
				card.run_copy(&[(self.layers.x, s, vec![(0, 0, bytes)])])?;
				out.extend_from_slice(s.slice::<f32>(n * w));
			}
			Ok(())
		};
		let done = go();
		self.files.card.free(s);
		done?;
		self.reset()?;
		Ok(out)
	}

	fn go_back(&mut self, parts: &[Vec<Chunk>]) -> Result<(), String> {
		let [at, fixed, keys] = parts else {
			return Err(format!("a state of {} parts, not 3", parts.len()));
		};
		let at = snap::concat(at);
		let Some((pos, rest)) = at.split_first_chunk() else {
			return Err(format!("a state's head of {} bytes", at.len()));
		};
		let pos = u64::from_le_bytes(*pos) as usize;
		let images = mrope::from_bytes(rest, pos).ok_or("a state with other images")?;
		if pos > self.ctx {
			return Err(format!("a state after {pos} positions of {}", self.ctx));
		}
		self.reach(pos.max(1) - 1, 1)?;
		self.layers.load(&mut self.saved, pos, fixed, keys)?;
		self.layers.changed();
		(self.spec.owed, self.spec.rare) = (Stays::All, None);
		self.layers.images = images;
		self.emb.clear();
		self.pos = pos;
		self.spec.back = Back::default();
		if pos > 0 {
			self.left(0, 1, pos - 1, &[]);
		}
		Ok(())
	}
}

impl Core for Engine {
	fn pos(&self) -> usize {
		self.pos
	}

	fn context(&self) -> usize {
		self.ctx
	}

	fn vocab(&self) -> usize {
		self.files.vocab
	}

	fn width(&self) -> usize {
		self.files.d.w
	}

	fn piece(&self) -> usize {
		CHUNK
	}

	fn spec_k(&self) -> usize {
		self.files.d.few
	}

	fn pin(&self, c: &mut Config) {
		if self.drafts != Some(Drafts::Dflash) {
			c.dflash = None;
		}
		if self.drafts != Some(Drafts::Mtp) {
			c.mtp = None;
		}
	}

	fn stats(&self) -> Stats {
		self.stats
	}

	fn is_lost(&self) -> bool {
		self.files.card.is_lost()
	}

	fn card(&self) -> &Card {
		&self.files.card
	}

	fn reset(&mut self) -> Result<(), String> {
		self.layers.reset()?;
		self.layers.images.clear();
		self.emb.clear();
		self.spec.back = Back::default();
		(self.spec.owed, self.spec.rare) = (Stays::All, None);
		self.pos = 0;
		Ok(())
	}

	fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
		if ids.is_empty() {
			return Err("no tokens to feed".into());
		}
		self.feed(ids, 1)?;
		Ok(self.last(1).to_vec())
	}

	fn feed_mm(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) -> Result<(), String> {
		self.check(ids)?;
		// (the MTP layer may still need those of the feed before)
		let old = self.emb.held();
		self.images(ids.len(), spans)?;
		let r = self.feed(ids, 0);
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

	fn encode_image(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Vec<f32>, String> {
		let t = match &mut self.tower {
			Some(t) => t,
			t => {
				let p = self.vision.as_ref();
				let p = p.ok_or("this model has no vision tower")?;
				t.insert(Tower::load(&self.files.card, p)?)
			}
		};
		// (an image is encoded before a text goes on, so the drafter's weights can make way for it)
		let needs = t.needs(hw);
		let drafter = self.files.dflash.as_mut().map(|d| &mut d.1);
		if let Some(d) = drafter.filter(|d| d.size() >= needs) {
			return d.lend(needs, |at| t.encode(patches, pos, hw, Some(at)));
		}
		// (the reserve is for what comes and goes, as this)
		self.make_room(needs)
			.map_err(|e| format!("an image of {} patches: {e}", hw.len()))?;
		let t = self.tower.as_mut().expect("just loaded");
		t.encode(patches, pos, hw, None)
	}

	fn verify(&mut self, fed: &Fed) -> Result<(), String> {
		self.tentative(&fed.ids, fed.after())
	}

	fn last(&self, rows: usize) -> &[f32] {
		let v = self.files.vocab;
		&self.logits.slice::<f32>(self.files.d.few * v)[..rows * v]
	}

	fn commit(&mut self, path: &[usize]) -> Result<(), String> {
		self.keep_rows(path)
	}

	fn drafts(&mut self, next: u32) -> Result<Fed, String> {
		self.guesses(next)
	}

	fn set_coupling(&mut self, c: Option<sampler::Coupling>) {
		self.spec.coupling = c;
	}

	fn step_costs(&self) -> Vec<f32> {
		self.spec.meter.costs()
	}

	fn only(&mut self, tokens: Range<usize>) -> Result<(), String> {
		self.only_of(tokens)
	}

	fn ahead(&self) -> usize {
		self.ahead_of()
	}

	fn write(
		&mut self,
		next: u32,
		said: &[u32],
		draws: &[f32],
		how: &Pick,
	) -> Result<Vec<u32>, String> {
		self.write_on(next, said, draws, how)
	}

	fn snapshot(&mut self) -> Result<Vec<Vec<Chunk>>, String> {
		self.spec.back.tried = None;
		self.settle()?;
		let row = self.one_pending()?;
		let mut at = (self.pos as u64).to_le_bytes().to_vec();
		at.extend(mrope::to_bytes(&self.layers.images));
		let [fixed, keys] = self.layers.save(&mut self.saved, self.pos, row)?;
		Ok(vec![snap::part(at), fixed, keys])
	}

	/// After an error the sequence is empty.
	fn restore(&mut self, parts: &[Vec<Chunk>]) -> Result<(), String> {
		let r = self.go_back(parts);
		if r.is_err() {
			self.reset()?;
		}
		r
	}

	fn make_room(&mut self, bytes: u64) -> Result<(), String> {
		let card = self.files.card.clone();
		let left = card.vram().left(0);
		if left + self.layers.held() < bytes {
			return Err(format!(
				"{} MB of VRAM are needed, {} are left, and the weights have to stay",
				bytes >> 20,
				left >> 20
			));
		}
		while card.vram().left(0) < bytes && self.give_back(1)? > 0 {}
		Ok(())
	}
}

impl Drop for Engine {
	fn drop(&mut self) {
		self.jobs.clear();
		for t in self.lines {
			self.files.card.drop_timeline(t);
		}
		self.saved.free(&self.files.card);
		self.files.card.free(self.logits);
		self.spec.free(&self.files.card);
		self.own
			.take()
			.into_iter()
			.for_each(|o| o.free(&self.files.card));
	}
}
