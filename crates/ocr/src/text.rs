//! The language model on the card: prompts of several images at once, then a few positions a call of as
//! many sequences.
//!
//! 16 layers of attention and SwiGLU, an RMS norm before and behind either. Products are f16, their sums,
//! the residual and the norms f32. Keys and values are f16 in pages of [`PAGE`] positions for all layers
//! ([`Keys`]), so that a sequence takes no more than it needs.
//!
//! What a row of a call comes to does not depend on the other rows: its products are summed in a fixed
//! order, and its attention goes page by page.
//!
//! A call ([`Text::step`]) also drafts: the MTP layer behind the others makes a token of the state at a
//! position and the token behind it, and goes on from its own state for the next. The main model checks
//! these tokens in the same submission, each as if it had been fed alone, and the longest run of right ones
//! stays.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use offload::card::{Buf, Card, Disp, Job, Mem};
use quant::ltime::span;

use crate::card::{few, many, push, Kernel, Kernels, Laid, Pool, Then, RUN};
use crate::config::*;
use crate::prompt::Prompt;
use crate::steps::{self, Steps};
use crate::weights::{InVram, Weights};

/// Positions of a page (`keys.glsl`).
pub const PAGE: usize = 256;
/// Bytes of a layer's keys and values in a page.
const LAYER: usize = 2 * HKV * PAGE * DA * 2;
/// Pages that are allocated at once.
const BLOCK: usize = 16;
/// Sequences at the same time, and the pages of one at most.
pub const SEQS: usize = 64;
const PAGES: usize = 512;
/// Rows of prompts that go through together at most; one prompt has no more.
pub const PROMPT: usize = 8192;
/// Rows of the main model in a call at most, those of one sequence, and the drafts among these.
pub const FEW: usize = 256;
pub const GROUP: usize = 8;
pub const DRAFTS: usize = GROUP - 1;
/// Pages that such a call reads at most.
pub const TASKS: usize = 1536;
/// The parts of a call that the host describes: one for each draft, and the main model.
const PHASES: usize = DRAFTS + 1;
const MAIN: usize = DRAFTS;
/// Positions in time that there are rotations of: a prompt and a reply have less.
pub const TIMES: usize = 16384;
/// Where the tokens of a call are ([`Few::ids`]): those that the MTP layer starts from, the next one of each
/// sequence, the drafts, and the best ones behind each row.
const NEW: usize = FEW;
const DRAFTED: usize = NEW + SEQS;
const BEST: usize = DRAFTED + DRAFTS * SEQS;
const IDS: usize = BEST + FEW;
/// A prompt starts at a multiple of so many rows, which is what the attention writes at once.
const START: usize = 16;
/// From so many queries on a subgroup takes two blocks of them.
const BOTH: usize = 512;
/// Multiply-adds of a job at most, so that the desktop gets its turn.
const JOB: f64 = 4e12;
/// Values of the rotation of a row: a cosine and a sine for each pair of a head's channels.
const TURN: usize = DA;
/// Rows of the matrix of queries, keys and values.
const QKV: usize = (HQ + 2 * HKV) * DA;
/// No position.
const NONE: u32 = u32::MAX;

/// The kernels of the language model.
pub fn kernels() -> Vec<Kernel> {
	use Kernel::*;
	let mut v = vec![Heads(true), Heads(false), Att(true), Att(false), Att0, Att1];
	for laid in [Laid::Rows, Laid::Tiles] {
		v.extend([Norm(W, false, true, laid), Norm(W, true, true, laid)]);
	}
	v.push(Norm(W, true, true, Laid::Sums));
	v.extend([Pick, Guess, Embed, Join(true), Join(false)]);
	for k in [HQ * DA, FF, 2 * W] {
		v.extend(many::<Kernel>(k, Then::F32).chain(few(k, Then::F32)));
	}
	for then in [Then::F16, Then::Glu] {
		v.extend(many::<Kernel>(W, then).chain(few(W, then)));
	}
	v.extend(few::<Kernel>(W, Then::F32).chain(few(W / 4, Then::F16)));
	v
}

/// The pages of keys and values in VRAM.
struct Keys {
	card: Card,
	blocks: Vec<Buf>,
	free: Vec<u64>,
	/// bytes of a page
	bytes: usize,
	/// pages there may be
	most: usize,
}

impl Keys {
	fn take(&mut self) -> Result<u64, String> {
		if let Some(p) = self.free.pop() {
			return Ok(p);
		}
		let n = BLOCK.min(self.most.saturating_sub(self.blocks.len() * BLOCK));
		if n == 0 {
			return Err("no VRAM for more keys and values".into());
		}
		let b = self.card.buf((n * self.bytes) as u64, Mem::Vram)?;
		self.blocks.push(b);
		// (the first one is taken first)
		let all = (0..n).rev().map(|i| b.addr + (i * self.bytes) as u64);
		self.free.extend(all);
		self.free.pop().ok_or_else(|| "no page".into())
	}

	/// Pages that can still be taken.
	fn left(&self) -> usize {
		let more = self.most.saturating_sub(self.blocks.len() * BLOCK);
		self.free.len() + more
	}
}

impl Drop for Keys {
	fn drop(&mut self) {
		for b in self.blocks.drain(..) {
			self.card.free(b);
		}
	}
}

/// A sequence: what is fed of it.
pub struct Seq {
	/// its place in the table of pages
	slot: usize,
	pages: Vec<u64>,
	/// positions with keys and values
	len: usize,
	/// the position in time of the next token
	time: u32,
	/// the tokens behind the last positions that the MTP layer has not had yet, the last one is the next
	/// token; the states at these positions lie one after the other from row `state` on
	held: Vec<u32>,
	state: usize,
}

impl Seq {
	/// Positions fed.
	pub fn len(&self) -> usize {
		self.len
	}

	pub fn is_empty(&self) -> bool {
		self.len == 0
	}

	/// For checks: go on with `id` instead of the token that the model has chosen.
	pub fn force(&mut self, id: u32) {
		if let Some(t) = self.held.last_mut() {
			*t = id;
		}
	}

	/// Pages that its next call with `k` drafts takes.
	pub fn wants(&self, k: usize) -> usize {
		(self.len + 1 + k)
			.div_ceil(PAGE)
			.saturating_sub(self.pages.len())
	}
}

/// What the calls of a few positions work on. The host describes the rows of each of the [`PHASES`].
struct Few {
	pool: Pool,
	/// `[PHASES][FEW]`: `heads.glsl`'s
	info: Buf,
	/// `[PHASES][TASKS]`: `att0.glsl`'s
	tasks: Buf,
	/// `[PHASES][FEW]`: the first of a row's tasks, their number, its place in the group
	parts: Buf,
	/// `[PHASES]`: the grid of `att0.glsl`
	grid: Buf,
	/// `[PHASES][FEW]`: where a row's token and its state are; the main model's have tokens only
	from: Buf,
	/// tokens and logits, as `pick.glsl` writes them
	ids: Buf,
	/// `[FEW][VOCAB]`
	logits: u64,
	/// `[FEW + SEQS][W]` f16 in tiles: the states at the rows of the last call, then those at the ends of prompts by
	/// slot
	states: u64,
	x: u64,
	h: u64,
	/// `[FEW][W / 4]` f16 in tiles: the sums of each 4 elements of the states that drafts are made of
	fours: u64,
	big: u64,
	glu: u64,
	y: u64,
	q: u64,
	sums: u64,
	tops: u64,
	/// the rotations by position in time
	turns: u64,
	rotations: &'static [f32],
}

/// A sequence in a call: which one it is, its drafts, and its first row of the main model.
struct Part {
	i: usize,
	k: usize,
	row: usize,
}

/// Rows of a sequence at consecutive positions, which attend together: `n` from position `at` on. They are
/// rows `first`, `first` + 1, .. of a phase, but the last one is row `last`.
struct Group<'a> {
	s: &'a Seq,
	at: usize,
	n: usize,
	first: usize,
	last: usize,
}

/// What a job of a call is recorded for: the rows of the MTP layer's first pass, the drafts that each of its
/// passes makes, and the rows of the main model; multiples of 16, which is what the products take at once.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Class {
	first: usize,
	drafts: [usize; DRAFTS],
	rows: usize,
}

/// The model on the card.
pub struct Text {
	jobs: HashMap<Class, Job>,
	/// with `QWEN_CARD_SHARES`: the seconds of a call's steps by name, and the calls
	shares: Option<(HashMap<&'static str, (f64, usize)>, usize)>,
	names: HashMap<Class, Vec<&'static str>>,
	few: Few,
	keys: Keys,
	/// the pages' addresses `[SEQS][PAGES]`
	table: Buf,
	_pool: Pool,
	slots: Vec<bool>,
	k: Arc<Kernels>,
	pub v: Arc<InVram>,
	pub cfg: Config,
	card: Card,
}

/// What the steps of a layer work on, whatever the number of positions.
struct Work {
	n: usize,
	/// the products are those for a few positions, whose inputs are in tiles
	few: bool,
	x: u64,
	h: u64,
	big: u64,
	glu: u64,
	y: u64,
}

impl Text {
	/// Bytes of VRAM that it takes besides the weights and the keys and values, rounded up.
	pub const FIXED: u64 = 288 << 20;

	/// Bytes of the keys and values of `n` positions.
	pub fn bytes(c: &Config, n: usize) -> u64 {
		(n.div_ceil(PAGE) * (c.layers + c.mtp as usize) * LAYER) as u64
	}

	/// `room`: bytes of VRAM for keys and values at most.
	pub fn new(card: &Card, k: Kernels, w: &Weights, room: u64) -> Result<Text, String> {
		let v = Arc::new(InVram::new(card, &w.all)?);
		Text::with(card, k, v, &w.cfg, room)
	}

	/// [`Text::new`] with the weights `v`, which may still be on their way.
	pub fn with(
		card: &Card,
		k: Kernels,
		v: Arc<InVram>,
		cfg: &Config,
		room: u64,
	) -> Result<Text, String> {
		let _s = span(|| "ocr: language model".into());
		let mut pool = Pool::new(card);
		let table = pool.get(SEQS * PAGES * 8, Mem::Bar)?;
		let bytes = Text::bytes(cfg, PAGE) as usize;
		Ok(Text {
			jobs: HashMap::new(),
			shares: steps::marks().then(Default::default),
			names: HashMap::new(),
			few: Few::new(card)?,
			keys: Keys {
				card: card.clone(),
				blocks: Vec::new(),
				free: Vec::new(),
				bytes,
				most: (room / bytes as u64) as usize,
			},
			table,
			_pool: pool,
			slots: vec![false; SEQS],
			k: Arc::new(k),
			v,
			cfg: cfg.clone(),
			card: card.clone(),
		})
	}

	pub fn kernels(&self) -> &Arc<Kernels> {
		&self.k
	}

	/// Pages that can still be taken.
	pub fn left(&self) -> usize {
		self.keys.left()
	}

	/// A sequence without positions.
	pub fn start(&mut self) -> Result<Seq, String> {
		let slot = self.slots.iter().position(|s| !s);
		let slot = slot.ok_or("too many sequences")?;
		self.slots[slot] = true;
		Ok(Seq {
			slot,
			pages: Vec::new(),
			len: 0,
			time: 0,
			held: Vec::new(),
			state: 0,
		})
	}

	/// Its pages are free again.
	pub fn end(&mut self, s: Seq) {
		self.slots[s.slot] = false;
		self.keys.free.extend(s.pages);
	}

	/// Pages for `n` positions more.
	fn grow(&mut self, s: &mut Seq, n: usize) -> Result<(), String> {
		let want = (s.len + n).div_ceil(PAGE);
		if want > PAGES || s.len + n > self.cfg.context {
			return Err(format!("a sequence of {} positions", s.len + n));
		}
		while s.pages.len() < want {
			let p = self.keys.take()?;
			self.table.slice::<u64>(SEQS * PAGES)[s.slot * PAGES + s.pages.len()] = p;
			s.pages.push(p);
		}
		Ok(())
	}

	/// How the products of `w` want their input.
	fn laid(w: &Work) -> Laid {
		match w.few {
			true => Laid::Tiles,
			false => Laid::Rows,
		}
	}

	/// The norm of the residual by `name` to `h`.
	fn norm(&self, w: &Work, name: &str) -> Result<Disp<'_>, String> {
		let a = [0, 0, w.x, self.v.at(name, &[W])?, w.h, 0];
		let k = Kernel::Norm(W, false, true, Text::laid(w));
		Ok(self.k.disp(k, push(&a, &[0]), [1, w.n, 1]))
	}

	/// A part's result `y` through its norm `behind` to the residual, and that through `before` to `to`; what a
	/// draft is made of has its sums too.
	fn add(&self, w: &Work, behind: &str, before: &str, to: u64) -> Result<Disp<'_>, String> {
		let laid = match before {
			"mtp.norm" => Laid::Sums,
			_ => Text::laid(w),
		};
		let [behind, before] = [behind, before].map(|n| self.v.at(n, &[W]));
		let a = [w.y, behind?, w.x, before?, to, self.few.fours];
		let k = Kernel::Norm(W, true, true, laid);
		Ok(self.k.disp(k, push(&a, &[0]), [1, w.n, 1]))
	}

	/// The steps of layer `l`, whose input is in `h` already, with what `attention` makes of the heads in
	/// `big` to `h`. `after`: the norm of what comes next, and where its result goes.
	fn layer<'a>(
		&'a self,
		w: &Work,
		l: usize,
		attention: Steps<'a>,
		(after, to): (&str, u64),
	) -> Result<Steps<'a>, String> {
		let name = |s: &str| format!("layers.{l}.{s}");
		let mul = |s: &str, shape, then, xy| {
			Ok::<_, String>(vec![match w.few {
				true => self.k.few(&self.v, &name(s), shape, then, xy, w.n)?,
				false => self.k.mul(&self.v, &name(s), shape, then, xy, w.n)?,
			}])
		};
		let mut s = vec![("qkv", mul("qkv", [QKV, W], Then::F16, [w.h, w.big])?)];
		s.extend(attention);
		s.extend([
			("out", mul("out", [W, HQ * DA], Then::F32, [w.h, w.y])?),
			(
				"norm",
				vec![self.add(w, &name("norm2"), &name("norm3"), w.h)?],
			),
		]);
		s.push(("gate, up", mul("gu", [2 * FF, W], Then::Glu, [w.h, w.glu])?));
		s.extend([
			("down", mul("down", [W, FF], Then::F32, [w.glu, w.y])?),
			("norm", vec![self.add(w, &name("norm4"), after, to)?]),
		]);
		Ok(s)
	}

	/// Feed the prompts `all`, each with its image's embeddings, to sequences without positions: the best
	/// token behind each. Together they have [`PROMPT`] rows at most ([`rows`]).
	pub fn prompts(
		&mut self,
		seqs: &mut [Seq],
		all: &[(&Prompt, &[f32])],
		w: &Weights,
	) -> Result<Vec<u32>, String> {
		let _s = span(|| format!("ocr: {} prompts", all.len()));
		let mut at = Vec::new();
		let mut n = 0;
		for ((p, e), s) in all.iter().zip(seqs.iter_mut()) {
			let tokens = p.grid[0] * p.grid[1];
			if e.len() != tokens * W || !s.is_empty() || p.ids.is_empty() {
				return Err("a prompt without its image, or behind another".into());
			}
			self.grow(s, p.ids.len())?;
			at.push(n..n + p.ids.len());
			n += p.ids.len().next_multiple_of(START);
		}
		let far = |p: &Prompt| p.positions().1 as usize > TIMES;
		if n > PROMPT || all.len() > SEQS || all.iter().any(|a| far(a.0)) {
			return Err(format!("prompts of {n} rows, {PROMPT} are possible"));
		}
		let room = n.next_multiple_of(RUN);
		let mut pool = Pool::new(&self.card);
		let last = all.len().next_multiple_of(64);
		let [x, h, big, glu, y, heads, ends] = pool.areas([
			room * W * 4,
			room * W * 2,
			room * QKV * 2,
			room * FF * 2,
			room * W * 4,
			room * QKV * 2,
			last * W * 2,
		])?;
		// (the MTP layer looks at the row behind the last one too)
		let host = pool.get((room + 1) * W * 4, Mem::HostWc)?;
		let turns = pool.get(room * TURN * 4, Mem::HostWc)?;
		let info = pool.get(room * 16, Mem::HostWc)?;
		let (hx, ht) = (
			host.slice::<f32>((room + 1) * W),
			turns.slice::<f32>(room * TURN),
		);
		let hi = info.slice::<[u32; 4]>(room);
		hi.fill([0, NONE, 0, 0]);
		for (((p, e), s), r) in all.iter().zip(seqs.iter_mut()).zip(&at) {
			let (pos, next) = p.positions();
			let rows = |r: Range<usize>| r.start * W..r.end * W;
			let image = r.start + p.from..r.start + p.from + p.grid[0] * p.grid[1];
			hx[rows(image.clone())].copy_from_slice(e);
			for (i, (&id, pos)) in p.ids.iter().zip(&pos).enumerate() {
				let row = r.start + i;
				if !image.contains(&row) {
					w.embedding(id, &mut hx[rows(row..row + 1)]);
				}
				turn(self.few.rotations, *pos, &mut ht[row * TURN..][..TURN]);
				hi[row] = [(s.slot * PAGES) as u32, i as u32, 0, 0];
			}
			hx[rows(r.end..r.end.next_multiple_of(START))].fill(0.0);
			(s.len, s.time) = (p.ids.len(), next);
			s.state = FEW + s.slot;
		}
		hx[n * W..].fill(0.0);
		// (`x` is the first of the areas)
		let areas = pool.at(x).ok_or("no areas")?;
		self.card
			.run_copy(&[(host, areas, vec![(0, 0, (room * W * 4) as u64)])])?;
		let part = |i: usize| heads + (i * room * HKV * DA * 2) as u64;
		let (q, k, v) = (part(0), part(2), part(3));
		let work = Work {
			n,
			few: false,
			x,
			h,
			big,
			glu,
			y,
		};
		let split = |l: usize| {
			let a = [big, turns.addr, info.addr, self.table.addr, q, k, v];
			let p = push(&a, &[room, l]);
			self.k.disp(Kernel::Heads(true), p, [4, n, 1])
		};
		let mut parts = vec![vec![("norm", vec![self.norm(&work, "layers.0.norm1")?])]];
		for l in 0..self.cfg.layers {
			let split = split(l);
			let each = at.iter().map(|r| {
				let row = |a: u64, width: usize| a + (r.start * width * 2) as u64;
				let many = r.len() >= BOTH;
				let to = row(h, HQ * DA);
				let mut p = push(&[row(q, DA), row(k, DA), row(v, DA), 0, 0, to], &[]);
				// (one range of keys, each up to the query's own)
				p.extend([room, 0, room, r.len(), 0, 0, 1, r.len()].map(|n| n as u32));
				let groups = r.len().div_ceil(64 * (1 + many as usize));
				self.k.disp(Kernel::Att(many), p, [groups, HQ, 1])
			});
			let att = vec![("heads", vec![split]), ("attention", each.collect())];
			let after = match l + 1 == self.cfg.layers {
				true => "norm".to_string(),
				false => format!("layers.{}.norm1", l + 1),
			};
			parts.push(self.layer(&work, l, att, (&after, h))?);
		}
		// the last row of each prompt: side by side for the head, and by slot for the drafts
		let mut ended = Vec::new();
		for (i, (r, s)) in at.iter().zip(seqs.iter()).enumerate() {
			let x = x + ((r.end - 1) * W * 4) as u64;
			for (h, row) in [(ends, i), (self.few.states, FEW + s.slot)] {
				let a = [0, 0, x, self.v.at("norm", &[W])?, h, 0];
				let k = Kernel::Norm(W, false, true, Laid::Tiles);
				ended.push(self.k.disp(k, push(&a, &[row]), [1, 1, 1]));
			}
		}
		let xy = [ends, self.few.logits];
		let head = (self.k).few(&self.v, "head", [VOCAB, W], Then::F32, xy, all.len())?;
		parts.push(vec![("norm", ended), ("head", vec![head])]);
		parts.push(vec![("pick", vec![self.pick(BEST, all.len())])]);
		if self.cfg.mtp {
			// only its keys and values are needed; those of a prompt's last position come with the next call,
			// once its next token is known
			let l = self.cfg.layers;
			let [we, wh] = ["mtp.token", "mtp.state"].map(|n| self.v.at(n, &[W]));
			let p = push(&[host.addr, we?, h, wh?, big, 0, 0], &[]);
			let join = self.k.disp(Kernel::Join(true), p, [1, n, 1]);
			let mul = |name: &str, shape, then, xy| {
				let d = self.k.mul(&self.v, name, shape, then, xy, n)?;
				Ok::<_, String>(vec![d])
			};
			let (norm, qkv) = (format!("layers.{l}.norm1"), format!("layers.{l}.qkv"));
			parts.push(vec![
				("join", vec![join]),
				("join", mul("mtp.join", [W, 2 * W], Then::F32, [big, x])?),
				("norm", vec![self.norm(&work, &norm)?]),
				("qkv", mul(&qkv, [QKV, W], Then::F16, [h, big])?),
				("heads", vec![split(l)]),
			]);
		}
		let pairs: f64 = at.iter().map(|r| (r.len() as f64).powi(2)).sum();
		let cost =
			pairs / 2.0 * (2 * HQ * DA) as f64 + (n * (QKV + 2 * HQ * DA + 3 * FF) * W) as f64;
		let group = ((JOB / cost) as usize).clamp(1, parts.len());
		steps::run(&self.card, "ocr", parts, group)?;
		let best = self.ids(BEST, all.len());
		for (s, &t) in seqs.iter_mut().zip(&best) {
			s.held = vec![t];
		}
		Ok(best)
	}

	/// The best tokens of `n` rows of logits, to place `at` of the ids.
	fn pick(&self, at: usize, n: usize) -> Disp<'_> {
		let a = [self.few.logits, self.few.ids.addr + 8 * at as u64];
		self.k.disp(Kernel::Pick, push(&a, &[]), [1, n, 1])
	}

	/// `n` tokens from place `at` of the ids on.
	fn ids(&self, at: usize, n: usize) -> Vec<u32> {
		let all = self.few.ids.slice::<[u32; 2]>(IDS);
		all[at..at + n].iter().map(|v| v[0]).collect()
	}

	/// For checks: the logits of the first `n` rows of the last call, `[n][VOCAB]`.
	pub fn logits(&self, n: usize) -> Result<Vec<f32>, String> {
		let bytes = (n * VOCAB * 4) as u64;
		let mut p = Pool::new(&self.card);
		let to = p.get(bytes as usize, Mem::HostCached)?;
		let from = self.few.pool.at(self.few.logits).ok_or("no areas")?;
		self.card.run_copy(&[(from, to, vec![(0, 0, bytes)])])?;
		Ok(to.slice::<f32>(n * VOCAB).to_vec())
	}

	/// The next tokens of each sequence, at least one, with `k` drafts each: none for all of them, or at least
	/// one. All sequences that go on must be there: the states at their last positions are the last call's.
	/// Together they have [`FEW`] rows (`1 + k` each) at most and read [`TASKS`] pages.
	pub fn step(&mut self, seqs: &mut [&mut Seq], k: &[usize]) -> Result<Vec<Vec<u32>>, String> {
		let g = seqs.len();
		let rows = g + k.iter().sum::<usize>();
		let drafts = k.iter().any(|&k| k > 0);
		let can = k.iter().all(|&k| k <= DRAFTS && (k > 0) == drafts) && (!drafts || self.cfg.mtp);
		if g == 0 || g > SEQS || g != k.len() || rows > FEW || !can {
			return Err(format!("a call of {g} sequences with {k:?} drafts"));
		}
		for (s, k) in seqs.iter_mut().zip(k) {
			self.grow(s, 1 + k)?;
			if s.held.is_empty() || s.time as usize + 1 + k > TIMES {
				return Err("a sequence that cannot go on".into());
			}
		}
		// those with the most drafts come first: a pass of the MTP layer is for the first ones of them
		let mut call: Vec<Part> = (0..g).map(|i| Part { i, k: k[i], row: 0 }).collect();
		call.sort_by_key(|p| std::cmp::Reverse(p.k));
		let mut row = 0;
		for p in &mut call {
			p.row = row;
			row += 1 + p.k;
		}
		let up = |n: usize| n.next_multiple_of(16);
		let held: usize = seqs.iter().map(|s| s.held.len()).sum();
		let class = Class {
			first: if drafts { up(held) } else { 0 },
			drafts: std::array::from_fn(|c| up(k.iter().filter(|&&k| k > c).count())),
			rows: up(rows),
		};
		self.describe(seqs, &call, class)?;
		if !self.jobs.contains_key(&class) {
			let j = self.record(class)?;
			self.jobs.insert(class, j);
		}
		self.jobs[&class].run()?;
		if let Some((all, calls)) = &mut self.shares {
			for (n, t) in self.names[&class].iter().zip(self.jobs[&class].marks()?) {
				let a = all.entry(n).or_default();
				*a = (a.0 + t, a.1 + 1);
			}
			*calls += 1;
		}
		let best = self.ids(BEST, rows);
		let ids = self.few.ids.slice::<[u32; 2]>(IDS);
		let mut all = vec![Vec::new(); g];
		for (at, p) in call.iter().enumerate() {
			let best = &best[p.row..][..1 + p.k];
			let draft = |c: usize| ids[DRAFTED + c * SEQS + at][0];
			let right = (0..p.k).take_while(|&c| draft(c) == best[c]).count();
			// (a right draft is the best token before it)
			let new = best[..=right].to_vec();
			let s = &mut seqs[p.i];
			s.len += new.len();
			s.time += new.len() as u32;
			(s.held, s.state) = (new.clone(), p.row);
			all[p.i] = new;
		}
		Ok(all)
	}

	/// Tell the card what the rows of a call are.
	fn describe(&self, seqs: &[&mut Seq], call: &[Part], class: Class) -> Result<(), String> {
		let f = &self.few;
		let ids = f.ids.slice::<[u32; 2]>(IDS);
		let from = f.from.slice::<[u32; 2]>(PHASES * FEW);
		// the rows of phase `p`: groups of `n` rows of a sequence from position `at` on, whose row r is `row(r)`
		let phase = |p: usize, most: usize, groups: &[Group]| {
			let info = &mut f.info.slice::<[u32; 4]>(PHASES * FEW)[p * FEW..][..most];
			let parts = &mut f.parts.slice::<[u32; 4]>(PHASES * FEW)[p * FEW..][..most];
			let tasks = &mut f.tasks.slice::<[u32; 4]>(PHASES * TASKS)[p * TASKS..][..TASKS];
			// (rows without a token: their queries go where no group's are)
			info.fill([0, NONE, SEQS as u32, 0]);
			parts.fill([0; 4]);
			let mut task = 0;
			for (
				i,
				&Group {
					s,
					at,
					n,
					first,
					last,
				},
			) in groups.iter().enumerate()
			{
				let pages = (at + n).div_ceil(PAGE);
				if task + pages > TASKS {
					return Err(format!("a call that reads more than {TASKS} pages"));
				}
				let base = (s.slot * PAGES) as u32;
				for j in 0..pages {
					let (page, first) = (base + j as u32, (j * PAGE) as u32);
					tasks[task + j] = [i as u32, page, first, at as u32];
				}
				for r in 0..n {
					let time = s.time as usize + at + r - s.len;
					let to = if r + 1 == n { last } else { first + r };
					info[to] = [base, (at + r) as u32, (r << 16 | i) as u32, time as u32];
					parts[to] = [task as u32, pages as u32, r as u32, 0];
				}
				task += pages;
			}
			f.grid.slice::<[u32; 3]>(PHASES)[p] = [8, task as u32, 1];
			Ok(())
		};
		let mut groups: Vec<Group> = Vec::with_capacity(call.len());
		if class.first > 0 {
			// a group's last row is where the draft is made of it: these rows come first
			from[..class.first].fill([0; 2]);
			let mut first = call.len();
			for (last, p) in call.iter().enumerate() {
				let s = &*seqs[p.i];
				let n = s.held.len();
				for (r, &t) in s.held.iter().enumerate() {
					let to = if r + 1 == n { last } else { first + r };
					ids[to] = [t, 0];
					from[to] = [to as u32, (s.state + r) as u32];
				}
				let at = s.len - n;
				groups.push(Group {
					s,
					at,
					n,
					first,
					last,
				});
				first += n - 1;
			}
			phase(0, class.first, &groups)?;
			for c in 1..DRAFTS {
				let more = call.iter().take_while(|p| p.k > c).enumerate();
				groups.clear();
				groups.extend(more.map(|(i, p)| {
					let s = &*seqs[p.i];
					let at = s.len + c - 1;
					Group {
						s,
						at,
						n: 1,
						first: i,
						last: i,
					}
				}));
				if groups.is_empty() {
					break;
				}
				phase(c, class.drafts[c], &groups)?;
				let from = &mut from[c * FEW..][..class.drafts[c]];
				for (i, to) in from.iter_mut().enumerate() {
					*to = [(DRAFTED + (c - 1) * SEQS + i) as u32, i as u32];
				}
			}
			groups.clear();
		}
		let from = &mut from[MAIN * FEW..][..class.rows];
		from.fill([NEW as u32, 0]);
		for (i, p) in call.iter().enumerate() {
			let s = &*seqs[p.i];
			let (at, n, first) = (s.len, 1 + p.k, p.row);
			groups.push(Group {
				s,
				at,
				n,
				first,
				last: first + p.k,
			});
			ids[NEW + i] = [s.held[s.held.len() - 1], 0];
			from[first] = [(NEW + i) as u32, 0];
			for c in 0..p.k {
				from[first + 1 + c] = [(DRAFTED + c * SEQS + i) as u32, 0];
			}
		}
		phase(MAIN, class.rows, &groups)
	}

	/// The attention of phase `p` in layer `l`.
	fn attention(&self, p: usize, l: usize, n: usize) -> Steps<'_> {
		let f = &self.few;
		let row = (p * FEW * 16) as u64;
		let info = f.info.addr + row;
		let a = [f.big, f.turns, info, self.table.addr, f.q, 0, 0];
		let split = self
			.k
			.disp(Kernel::Heads(false), push(&a, &[0, l]), [4, n, 1]);
		let tasks = f.tasks.addr + (p * TASKS * 16) as u64;
		let a = [f.q, tasks, self.table.addr, f.sums, f.tops];
		let mut pages = self.k.disp(Kernel::Att0, push(&a, &[l]), [0; 3]);
		pages.args = Some((f.grid, 12 * p as u64));
		let a = [f.sums, f.tops, f.parts.addr + row, f.h];
		let sum = self.k.disp(Kernel::Att1, push(&a, &[]), [4, n, 1]);
		vec![
			("heads", vec![split]),
			("attention", vec![pages]),
			("pages' sums", vec![sum]),
		]
	}

	/// The job of a call.
	fn record(&mut self, class: Class) -> Result<Job, String> {
		let mut steps: Steps = Vec::new();
		for (c, &n) in class.drafts.iter().enumerate().filter(|d| *d.1 > 0) {
			let rows = if c == 0 { class.first } else { n };
			steps.extend(self.draft(c, rows, n)?);
		}
		steps.extend(self.check(class.rows)?);
		let names: Vec<&str> = steps.iter().map(|s| s.0).collect();
		let steps: Vec<&[Disp]> = steps.iter().map(|s| &s.1[..]).collect();
		let marks = self.shares.is_some();
		let job = self.card.record_chain(&steps, 1, marks)?;
		self.names.insert(class, names);
		Ok(job)
	}

	fn work(&self, n: usize) -> Work {
		let f = &self.few;
		Work {
			n,
			few: true,
			x: f.x,
			h: f.h,
			big: f.big,
			glu: f.glu,
			y: f.y,
		}
	}

	/// The head and the choice of a token for the first `n` rows of `states`.
	fn head(&self, states: u64, n: usize, to: usize) -> Result<Steps<'_>, String> {
		let xy = [states, self.few.logits];
		let head = (self.k).few(&self.v, "head", [VOCAB, W], Then::F32, xy, n)?;
		Ok(vec![("head", vec![head]), ("pick", vec![self.pick(to, n)])])
	}

	/// The steps of draft `c` from `n` rows, of which the first `groups` get one.
	fn draft(&self, c: usize, n: usize, groups: usize) -> Result<Steps<'_>, String> {
		let (f, w, l) = (&self.few, self.work(n), self.cfg.layers);
		let [table, we, wh] = [
			self.v.at("table", &[VOCAB, W])?,
			self.v.at("mtp.token", &[W])?,
			self.v.at("mtp.state", &[W])?,
		];
		// (the first one goes on from the main model's states, the others from the layer's own)
		let states = if c == 0 { f.states } else { f.h };
		let from = f.from.addr + (c * FEW * 8) as u64;
		let a = [table, we, states, wh, f.big, f.ids.addr, from];
		let join = self.k.disp(Kernel::Join(false), push(&a, &[]), [1, n, 1]);
		let xy = [f.big, f.x];
		let mul = (self.k).few(&self.v, "mtp.join", [W, 2 * W], Then::F32, xy, n)?;
		let mut s = vec![
			("join", vec![join]),
			("join", vec![mul]),
			("norm", vec![self.norm(&w, &format!("layers.{l}.norm1"))?]),
		];
		s.extend(self.layer(&w, l, self.attention(c, l, n), ("mtp.norm", f.h))?);
		// (nearly the logits, then the exact ones of the best tokens by these)
		let (shape, xy) = ([VOCAB, W / 4], [f.fours, f.logits]);
		let guess = (self.k).few(&self.v, "mtp.guess", shape, Then::F16, xy, groups)?;
		let to = f.ids.addr + 8 * (DRAFTED + c * SEQS) as u64;
		let a = [f.logits, self.v.at("head", &[VOCAB, W])?, f.h, to];
		let pick = (self.k).disp(Kernel::Guess, push(&a, &[]), [1, groups, 1]);
		s.extend([("guess", vec![guess]), ("pick", vec![pick])]);
		Ok(s)
	}

	/// The steps of the main model for `n` rows.
	fn check(&self, n: usize) -> Result<Steps<'_>, String> {
		let (f, w) = (&self.few, self.work(n));
		let from = f.from.addr + (MAIN * FEW * 8) as u64;
		let a = [self.v.at("table", &[VOCAB, W])?, f.ids.addr, from, f.x];
		let embed = self.k.disp(Kernel::Embed, push(&a, &[]), [1, n, 1]);
		let mut s = vec![
			("embed", vec![embed]),
			("norm", vec![self.norm(&w, "layers.0.norm1")?]),
		];
		for l in 0..self.cfg.layers {
			let next = format!("layers.{}.norm1", l + 1);
			let after = match l + 1 == self.cfg.layers {
				true => ("norm", f.states),
				false => (&next[..], f.h),
			};
			s.extend(self.layer(&w, l, self.attention(MAIN, l, n), after)?);
		}
		s.extend(self.head(f.states, n, BEST)?);
		Ok(s)
	}
}

impl Drop for Text {
	fn drop(&mut self) {
		if let Some((all, calls)) = self.shares.take().filter(|s| s.1 > 0) {
			let mut all: Vec<_> = all.into_iter().collect();
			all.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
			eprintln!("  [ocr] a call of a few positions, of {calls}:");
			for (n, (t, k)) in all {
				let (t, k) = (1e3 * t / calls as f64, k / calls);
				eprintln!("  [ocr] {n:12} {t:8.3} ms, {k} steps");
			}
		}
	}
}

/// Rows that prompts of these lengths take together.
pub fn rows(all: impl Iterator<Item = usize>) -> usize {
	all.map(|n| n.next_multiple_of(START)).sum()
}

impl Few {
	fn new(card: &Card) -> Result<Few, String> {
		let mut p = Pool::new(card);
		let room = (TIMES * TURN * 4) as u64;
		// (one group more, of the rows without a token; the joined states are as wide as 2 W)
		let [logits, states, x, h, fours, big, glu, y, q, sums, tops, turns] = p.areas([
			FEW * VOCAB * 4,
			(FEW + SEQS) * W * 2,
			FEW * W * 4,
			FEW * W * 2,
			FEW * W / 4 * 2,
			FEW * QKV * 2,
			FEW * FF * 2,
			FEW * W * 4,
			(SEQS + 1) * HQ * GROUP * DA * 2,
			TASKS * HQ * GROUP * DA * 4,
			TASKS * HQ * GROUP * 8,
			room as usize,
		])?;
		let all = p.at(logits).ok_or("no areas")?;
		let from = p.get(room as usize, Mem::HostWc)?;
		let rotations = rotations();
		from.slice::<f32>(TIMES * TURN).copy_from_slice(rotations);
		card.run_copy(&[(from, all, vec![(0, turns - all.addr, room)])])?;
		Ok(Few {
			info: p.get(PHASES * FEW * 16, Mem::Bar)?,
			tasks: p.get(PHASES * TASKS * 16, Mem::Bar)?,
			parts: p.get(PHASES * FEW * 16, Mem::Bar)?,
			grid: p.get(PHASES * 12, Mem::Bar)?,
			from: p.get(PHASES * FEW * 8, Mem::Bar)?,
			ids: p.get(IDS * 8, Mem::HostCached)?,
			turns,
			rotations,
			logits,
			states,
			x,
			h,
			fours,
			big,
			glu,
			y,
			q,
			sums,
			tops,
			pool: p,
		})
	}
}

/// The rotations of queries and keys at each position in time `[TIMES][TURN]`: the cosine and the sine for each
/// pair of channels.
pub(crate) fn rotations() -> &'static [f32] {
	static ALL: OnceLock<Vec<f32>> = OnceLock::new();
	ALL.get_or_init(|| {
		let f = |i: usize| THETA.powf(-(2.0 * i as f64) / DA as f64);
		let f: [f64; DA / 2] = std::array::from_fn(f);
		let one = |t: usize| f.iter().map(move |f| t as f64 * f);
		(0..TIMES)
			.flat_map(one)
			.flat_map(|v| [v.cos() as f32, v.sin() as f32])
			.collect()
	})
}

/// The rotation at a position in time, by row and by column, from those at each position in time.
fn turn(all: &[f32], pos: [u32; 3], to: &mut [f32]) {
	let mut at = 0;
	for (pos, n) in pos.into_iter().zip(SECTIONS) {
		let part = at..at + 2 * n;
		to[part.clone()].copy_from_slice(&all[pos as usize * TURN..][part]);
		at += 2 * n;
	}
}
