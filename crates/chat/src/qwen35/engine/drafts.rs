//! Speculative decoding: calls that can be taken back in part, and what is guessed for them.
//!
//! The MTP layer's keys and values are one position behind the model's ([`crate::pending`]) until the
//! next token is known. It drafts one token after the other, each from the one before. The DFlash2 drafter drafts
//! [`Sizes::block`] - 1 at once, and a selector picks a path through the best tokens of each position.

use std::time::Instant;

use crate::engine::drafts::{mtp_keep, mtp_may_grow};
use sampler::{in_place, Coupling, Fed};

use super::super::layers::{PG, TOPS};
use super::super::weights::Tables;
use super::*;
use crate::engine::drafts::{least, most, top, Costs, Meter, FREQUENT, SURE, WIDE};
use crate::layers::SLOTS;
use crate::pending::{Back, Tried, Undoable};

/// The entry of [`Layers::set_pos`] for drafts.
const SLOT: usize = SLOTS - 1;
/// Width of the selector.
const RANK: usize = 256;

/// What a call takes longer in ms if it is a tree.
const FORK: f32 = 0.4;

/// Expected times in ms: of the calls of the 27B, of Loyal-6GB and of Muse-Glimmer, with the drafter or
/// the MTP layer.
fn costs(d: &Sizes, loyal: bool, dflash: bool) -> Costs {
	let (call, each, block, beyond) = match (d.window, loyal) {
		(Some(_), _) => (18.0, 0.35, 3.4, [1.2, 0.3]),
		(None, true) => (10.7, 0.2, 2.5, [3.5, 0.6]),
		(None, false) => (17.4, 0.6, 2.5, [1.2, 0.2]),
	};
	let (draft, drafts) = if dflash { (0.0, block) } else { (1.3, 0.0) };
	Costs {
		call,
		each,
		draft,
		drafts,
		most: d.few,
		beyond,
	}
}

/// How the drafts that were worth their time turned out in the last calls, the older ones counting less.
#[derive(Default)]
struct Past {
	taken: f32,
	expected: f32,
}

impl Past {
	/// What a call still counts after another one.
	const KEEP: f32 = 0.95;

	fn add(&mut self, expected: f32, taken: usize) {
		self.taken = self.taken * Self::KEEP + taken as f32;
		self.expected = self.expected * Self::KEEP + expected;
	}

	/// By how much the drafts' probabilities are to be corrected: they are too high in languages that the
	/// drafter knows less.
	fn trust(&self) -> f32 {
		((self.taken + 1.0) / (self.expected + 1.0)).clamp(0.3, 1.5)
	}
}

pub(super) struct Spec {
	/// `[few][w]` f16, mapped: the embeddings a draft reads
	next: Buf,
	/// `[vocab]` f32, host memory: the logits of the MTP layer's draft
	guess: Buf,
	/// the selector's `[block - 1][RANK]` f32, host memory
	hidden: Buf,
	/// `[block - 1][TOPS + 1][2]`, host memory: the largest logits of the drafter's positions, f32, with their
	/// tokens, and the sum of e^(v - largest) over all
	tops: Buf,
	/// what stays of the last call, if the card is not told yet: the drafter's next block does that beside
	/// its own work, anything else before it ([`Engine::settle`])
	pub owed: Stays,
	/// the last position with a token that is not a frequent one
	pub rare: Option<usize>,
	/// whether the last drafts could be any token
	was_wide: bool,
	tables: Option<Tables>,
	/// nothing but the position goes back with a call
	pub back: Back<()>,
	pub coupling: Option<sampler::Coupling>,
	pub meter: Meter,
	past: Past,
	/// drafts of the last block that were worth their time, and how many of them were expected to be right
	hoped: Option<(usize, f32)>,
}

impl Spec {
	pub fn new(card: &Card, f: &mut Files) -> Result<Spec, String> {
		let m = f.d.block - 1;
		let tables = f.tables.take();
		let costs = costs(&f.d, f.loyal.is_some(), tables.is_some());
		Ok(Spec {
			next: card.buf((f.d.few * f.d.w * 2) as u64, Mem::HostWc)?,
			guess: card.buf((f.vocab * 4) as u64, Mem::HostCached)?,
			hidden: card.buf((m * RANK * 4) as u64, Mem::HostCached)?,
			tops: card.buf((m * (TOPS + 1) * 8) as u64, Mem::HostCached)?,
			owed: Stays::All,
			rare: None,
			was_wide: true,
			back: Back::default(),
			coupling: None,
			meter: Meter::new(costs),
			past: Past::default(),
			hoped: None,
			tables,
		})
	}

	pub fn free(&self, card: &Card) {
		for b in [self.next, self.guess, self.hidden, self.tops] {
			card.free(b);
		}
	}
}

/// `QWEN_DFLASH_N`: drafts of the drafter's at most.
fn most_of_block() -> usize {
	quant::knob::parse("QWEN_DFLASH_N").unwrap_or(usize::MAX)
}

/// `QWEN_DFLASH_PMIN`: as `QWEN_MTP_PMIN`.
fn least_of_block() -> f32 {
	quant::knob::parse("QWEN_DFLASH_PMIN").unwrap_or(0.0)
}

/// The streams are the residual's rows; positions that drafts may read get their pages first.
impl Undoable for Engine {
	type State = ();

	fn back(&mut self) -> &mut Back<()> {
		&mut self.spec.back
	}

	fn has_mtp(&self) -> bool {
		self.layers.has_mtp()
	}

	fn embed_next(&self, ids: impl Iterator<Item = u32>, pos: usize) {
		let d = &self.files.d;
		let to = self.spec.next.slice(d.few * d.w * 2);
		self.emb.write(ids, pos, to);
	}

	fn run_keys(&mut self, row: usize, pos: usize, n: usize) -> Result<(), String> {
		self.room(pos + n)?;
		self.layers.set_pos(SLOT, pos, n)?;
		self.saved.touch(pos, n);
		self.run_key(Key::Keys(row, n))
	}

	fn run_undo(&mut self, n: usize) -> Result<(), String> {
		if !self.layers.has_deltas() {
			return Ok(());
		}
		self.spec.owed = Stays::First(n);
		match self.spec.tables.is_some() {
			true => Ok(()),
			false => self.settle(),
		}
	}

	fn kept(&mut self, t: Tried<()>, n: usize) {
		self.pos = t.pos + n;
	}
}

impl Engine {
	/// Take back on the card what [`Undoable::keep`] left to later.
	pub(super) fn settle(&mut self) -> Result<(), String> {
		match std::mem::replace(&mut self.spec.owed, Stays::All) {
			Stays::All => Ok(()),
			s => self.run_key(Key::Undo(s)),
		}
	}

	/// Notes where `ids`, fed next, have a token that is not a frequent one.
	pub(super) fn watch(&mut self, ids: &[u32]) {
		let seldom = FREQUENT..self.files.d.control();
		let rare = |&t: &u32| seldom.contains(&(t as usize));
		if let Some(i) = ids.iter().rposition(rare) {
			self.spec.rare = Some(self.pos + i);
		}
	}

	/// Whether drafts may be any token, and not only the frequent ones: for a while after the text had
	/// another.
	fn wide(&mut self) -> bool {
		let near = |p: usize| p <= self.pos && self.pos - p < WIDE;
		let (wide, v) = (self.spec.rare.is_some_and(near), self.files.vocab);
		if !wide && self.spec.was_wide {
			// nothing writes these then
			let control = self.files.d.control();
			self.spec.guess.slice::<f32>(v)[FREQUENT..control].fill(f32::NEG_INFINITY);
		}
		self.spec.was_wide = wide;
		wide
	}

	/// Feed `ids`, up to [`Sizes::few`], all of them with logits, which follow each other as `after` says
	/// ([`Fed`]); [`Engine::keep_rows`] says which stay.
	pub(super) fn tentative(&mut self, ids: &[u32], after: &[usize]) -> Result<(), String> {
		let (pos, t, few) = (self.pos, Instant::now(), self.files.d.few);
		if ids.len() > few {
			return Err(format!("{} tokens to verify, not 1 to {few}", ids.len()));
		}
		if !in_place(after) && !self.may_fork() {
			return Err("no place for a tree of drafts".into());
		}
		self.layers.shape(after);
		let done = self.call_by(ids, ids.len(), ids.len() > 1, true);
		let done = done.map(|_| ());
		self.layers.shape(&[]);
		done?;
		let more = if in_place(after) { 0.0 } else { FORK };
		let ms = 1e3 * t.elapsed().as_secs_f64() - more as f64;
		self.spec.meter.add(ids.len(), ms);
		// (drafts of the caller's say nothing about the drafter)
		self.spec.hoped = self.spec.hoped.filter(|h| h.0 + 1 == ids.len());
		self.tried(ids, pos, ());
		Ok(())
	}

	/// Whether the next call of a few positions may be a tree: its rows' keys and values then have to be in
	/// one page. (The MTP layer reads the rows of a text.)
	pub fn may_fork(&self) -> bool {
		let l = &self.layers;
		l.may_fork() && !l.has_mtp() && self.pos % PG + self.files.d.few <= PG
	}

	/// Of the last call, which [`Engine::tentative`] fed, the text takes the rows `path`, each behind the one
	/// before it.
	pub(super) fn keep_rows(&mut self, path: &[usize]) -> Result<(), String> {
		if let Some((_, expected)) = self.spec.hoped.take() {
			self.spec.past.add(expected, path.len() - 1);
		}
		if in_place(path) {
			return self.keep(path.len());
		}
		let t = self.spec.back.tried.take();
		let t = t.ok_or("no call to keep a path of")?;
		let rises = path[0] == 0 && path.windows(2).all(|p| p[0] < p[1]);
		if !rises || path[path.len() - 1] >= t.ids.len() {
			return Err(format!("no path of a call of {}: {path:?}", t.ids.len()));
		}
		self.layers.keep_path(t.pos, path);
		self.spec.owed = Stays::Path;
		self.pos = t.pos + path.len();
		Ok(())
	}

	/// `next`, the token after the last position and not fed yet, and guesses at what follows it: as many as
	/// are worth their time, up to [`Sizes::few`] less 1.
	pub(super) fn guesses(&mut self, next: u32) -> Result<Fed, String> {
		self.check(&[next])?;
		(self.spec.back.tried, self.spec.hoped) = (None, None);
		let room = (self.ctx - self.pos - 1).min(self.files.d.few - 1);
		if self.spec.tables.is_some() {
			let t = self.tree(next, room.min(most_of_block()), self.may_fork())?;
			let s = &mut self.spec;
			let t = worth(t, s.past.trust(), &s.meter.costs(), FORK);
			s.hoped = Some((t.len(), t.iter().map(|n| n.p).sum()));
			return Ok(in_order(next, &t));
		}
		let (mut out, ps) = self.chain(next, room.min(most()))?;
		out.truncate(mtp_keep(&ps, &self.spec.meter.costs()));
		Ok(Fed::text(std::iter::once(next).chain(out).collect()))
	}

	/// Up to `most` of the drafter's, and of each the probability that it and all before it are right.
	fn block(&mut self, next: u32, most: usize) -> Result<(Vec<u32>, Vec<f32>), String> {
		match most > 0 && self.run_block(next)? {
			true => Ok(self.path(next, most)),
			false => Ok(Default::default()),
		}
	}

	/// The drafter's block behind `next`; false without a drafter.
	fn run_block(&mut self, next: u32) -> Result<bool, String> {
		let Some(t) = &self.spec.tables else {
			return Ok(false);
		};
		let ids = std::iter::once(next).chain(std::iter::repeat_n(t.mask, self.files.d.block - 1));
		self.embed_next(ids, self.pos);
		self.layers.place(SLOT, self.pos);
		let stays = std::mem::replace(&mut self.spec.owed, Stays::All);
		let wide = self.wide();
		self.run_key(Key::Block(stays, wide))?;
		Ok(true)
	}

	/// What the last block left for the selector.
	fn guide(&self) -> Guide<'_> {
		let (s, m) = (&self.spec, self.files.d.block - 1);
		Guide {
			tables: s.tables.as_ref().expect("the drafter's tables"),
			hidden: s.hidden.slice(m * RANK),
			tops: s.tops.slice(m * (TOPS + 1)),
		}
	}

	/// The selector's path through the block's logits.
	fn path(&self, next: u32, most: usize) -> (Vec<u32>, Vec<f32>) {
		let (s, g) = (&self.spec, self.guide());
		let coupling = s.coupling.filter(|c| c.params.temperature > 0.0);
		let least = least_of_block();
		let (mut out, mut ps, mut before, mut all) = (Vec::new(), Vec::new(), next, 1f32);
		for j in 0..most {
			let (c, share) = g.after(j, before);
			let top = c.iter().copied().max_by(|a, b| a.0.total_cmp(&b.0));
			let (m, first) = top.expect("candidates");
			let p = share / c.iter().map(|c| (c.0 - m).exp()).sum::<f32>();
			all *= SURE * p;
			if all < least {
				break;
			}
			before = match coupling {
				Some(k) => k.pick_of(&c, (self.pos + 1 + j) as u64),
				None => first,
			};
			out.push(before);
			ps.push(all);
		}
		(out, ps)
	}

	/// The same from the MTP layer, which stops where no more are worth their time.
	fn chain(&mut self, next: u32, most: usize) -> Result<(Vec<u32>, Vec<f32>), String> {
		let (mut out, mut ps, mut all) = (Vec::new(), Vec::new(), 1f32);
		let Some(p) = self.spec.back.pend.clone().filter(|p| !p.fed && most > 0) else {
			return Ok((out, ps));
		};
		let wide = self.wide();
		let parts = self.layers.drafted(wide);
		self.embed_next(p.next.iter().copied().chain([next]), p.pos + 1);
		self.saved.touch(p.pos, p.n + most);
		let (least, costs) = (least(), self.spec.meter.costs());
		let (mut pos, mut n, mut row) = (p.pos, p.n, Ok(p.row));
		if let Some(p) = &mut self.spec.back.pend {
			p.fed = true;
		}
		loop {
			self.room(pos + n)?;
			self.layers.set_pos(SLOT, pos, n)?;
			self.run_key(Key::Draft(row, n, wide))?;
			(pos, row, n) = (pos + n, Err(n), 1);
			// (the token drafted is the second after the row's position)
			let l = &self.spec.guess.slice::<f32>(self.files.vocab)[..];
			let (t, z) = top(l, &parts);
			let t = match self.spec.coupling.filter(|c| c.params.temperature > 0.0) {
				Some(c) => c.pick(l, (pos + 1) as u64).0,
				None => t,
			};
			all *= SURE / z;
			if all < least {
				break;
			}
			out.push(t);
			ps.push(all);
			if out.len() == most || !mtp_may_grow(&ps, &costs, most - out.len(), SURE) {
				break;
			}
			self.embed_next([t].into_iter(), pos + 1);
		}
		Ok((out, ps))
	}

	/// The logits of the first draft after the last call's positions, which `next` follows, or what the
	/// drafter left of a whole block's, for checks.
	pub fn first_draft(&mut self, next: u32) -> Result<&[f32], String> {
		let (v, m) = (self.files.vocab, self.files.d.block - 1);
		// (all of them are computed then)
		self.spec.rare = Some(self.pos);
		if self.spec.tables.is_some() {
			self.block(next, 1)?;
			return Ok(self.spec.tops.slice(2 * m * (TOPS + 1)));
		}
		self.chain(next, 1)?;
		Ok(self.spec.guess.slice(v))
	}

	/// All drafts after `next`, whatever they are worth, for checks.
	pub fn all_drafts(&mut self, next: u32) -> Result<Vec<u32>, String> {
		let most = (self.ctx - self.pos - 1).min(self.files.d.block - 1);
		Ok(self.block(next, most)?.0)
	}

	/// Up to `most` drafts after `next`, those with the likeliest paths, the likeliest first: a tree, or one
	/// text if not `forks`. (DDTree, arXiv 2604.12989, with the
	/// selector's word on each token by the one before it.)
	pub fn tree(&mut self, next: u32, most: usize, forks: bool) -> Result<Vec<Node>, String> {
		if most == 0 || !self.run_block(next)? {
			return Ok(Vec::new());
		}
		let (g, blocks) = (self.guide(), self.files.d.block - 1);
		let coupling = self.spec.coupling.filter(|c| c.params.temperature > 0.0);
		let (pos, least) = (self.pos as u64 + 1, least_of_block());
		// what may come next: the probability of its path, or a bound of it for the first child of a node
		// whose children are not known yet; the node it follows, which of its children it is
		let mut open: Vec<(f32, usize, usize)> = vec![(SURE, 0, 0)];
		let mut out: Vec<Node> = Vec::new();
		// by node, `next` being the first: depth, children, the likeliest first
		let mut depth = vec![0];
		let mut kids: Vec<Option<Vec<(f32, u32)>>> = vec![None];
		while out.len() < most {
			let best = (0..open.len()).max_by(|&a, &b| open[a].0.total_cmp(&open[b].0));
			let Some((p, after, k)) = best.map(|i| open.swap_remove(i)) else {
				break;
			};
			if p < least {
				break;
			}
			let d = depth[after];
			let above = if after == 0 { 1.0 } else { out[after - 1].p };
			let Some(c) = &kids[after] else {
				let before = if after == 0 {
					next
				} else {
					out[after - 1].token
				};
				let c = g.children(d, before, coupling.map(|c| (c, pos + d as u64)));
				open.extend(c.first().map(|c| (above * c.0, after, 0)));
				kids[after] = Some(c);
				continue;
			};
			let token = c[k].1;
			if forks {
				open.extend(c.get(k + 1).map(|c| (above * c.0, after, k + 1)));
			}
			out.push(Node { token, after, p });
			depth.push(d + 1);
			kids.push(None);
			if d + 1 < blocks {
				open.push((p * SURE, out.len(), 0));
			}
		}
		Ok(out)
	}

	pub(super) fn draft_job(&self, key: Key) -> Result<Jobs, String> {
		let (l, s) = (&self.layers, &self.spec);
		let (e, y) = (s.next.addr, s.guess.addr);
		let steps = match key {
			Key::Undo(s) => l.undo(s),
			Key::Keys(row, n) => l.draft_keys(row, e, n, SLOT),
			Key::Draft(row, n, wide) => {
				let c = Call {
					n,
					slot: SLOT,
					undo: false,
					ahead: false,
					fork: 0,
				};
				l.draft(row, e, c, y, wide)
			}
			Key::Block(stays, wide) => l.block(e, SLOT, [s.tops.addr, s.hidden.addr], stays, wide),
			Key::Few(..) | Key::Piece(..) | Key::Run => unreachable!("not a draft's"),
		};
		Ok(Jobs::one(self.record(&l.fused(steps), 1, true)?))
	}
}

/// Row `i` of a table `[..][RANK]` f16.
fn row(t: &[u8], i: u32) -> [f32; RANK] {
	let r = t[i as usize * RANK * 2..][..RANK * 2].chunks_exact(2);
	let (mut half, mut v) = ([0u16; RANK], [0f32; RANK]);
	for (h, b) in half.iter_mut().zip(r) {
		*h = u16::from_le_bytes([b[0], b[1]]);
	}
	quant::f16_to_f32_slice(&half, &mut v);
	v
}

/// A draft of a tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
	pub token: u32,
	/// what it follows: 0 the certain token, i + 1 node i, an earlier one
	pub after: usize,
	/// the probability that it and all on the way to it are right
	pub p: f32,
}

/// The nodes of the likeliest text through the tree `t`.
fn likeliest(t: &[Node]) -> Vec<usize> {
	// (a node's first child found is its likeliest)
	let first = |at: usize| t.iter().position(|n| n.after == at);
	std::iter::successors(first(0), |&i| first(i + 1)).collect()
}

/// Of the tree `t`, the likeliest nodes first, or of the likeliest text through it, so many nodes that the most
/// tokens a ms are expected, if their probabilities are to be taken times `trust`. `c`: the times of calls of 1, 2, ...
/// positions, `fork`: what a tree takes longer.
fn worth(t: Vec<Node>, trust: f32, c: &[f32], fork: f32) -> Vec<Node> {
	let main = likeliest(&t).into_iter().zip(0..);
	let text: Vec<Node> = main.map(|(i, after)| Node { after, ..t[i] }).collect();
	let best = |t: &[Node]| {
		let (mut tokens, mut forks, mut best) = (1.0, false, (1.0 / c[0], 0));
		for (i, n) in t.iter().enumerate() {
			tokens += trust * n.p;
			forks |= n.after != i;
			let rate = tokens / (c[i + 1] + if forks { fork } else { 0.0 });
			if rate > best.0 {
				best = (rate, i + 1);
			}
		}
		best
	};
	let (a, b) = (best(&t), best(&text));
	let (mut t, n) = if b.0 >= a.0 { (text, b.1) } else { (t, a.1) };
	t.truncate(n);
	t
}

/// The tree `t` behind `next` with the likeliest text through it first: if that is taken, its rows are where
/// they belong.
fn in_order(next: u32, t: &[Node]) -> Fed {
	let main = likeliest(t);
	let rest = (0..t.len()).filter(|i| !main.contains(i));
	let order: Vec<usize> = main.iter().copied().chain(rest).collect();
	let mut place = vec![0; t.len() + 1];
	for (to, &i) in (1..).zip(&order) {
		place[i + 1] = to;
	}
	let ids = std::iter::once(next).chain(order.iter().map(|&i| t[i].token));
	let after = order.iter().map(|&i| place[t[i].after]);
	Fed::tree(ids.collect(), after.collect())
}

/// How often the drafter's `i`-th best token is the text's if it gives it the probability `p`, as counted on code, chat
/// and multilingual text for the drafters of all three models: the best one is right less often than it says, unless it is
/// nearly certain, and the unlikely others more often.
fn as_it_is(i: usize, p: f32) -> f32 {
	match i {
		0 => p * (0.7 + 0.3 * ((p - 0.8) / 0.14).clamp(0.0, 1.0)),
		_ => p.powf(0.8).min(0.1).max(0.92 * p),
	}
}

/// What a block of the drafter left: `tops.glsl`'s best tokens of each position and the selector's vectors.
struct Guide<'a> {
	tables: &'a Tables,
	hidden: &'a [f32],
	/// `[..][TOPS + 1]`: a logit's bits and its token, the largest first, and the sum of e^(v - largest) over
	/// all logits of the position
	tops: &'a [[u32; 2]],
}

impl Guide<'_> {
	/// The best tokens at position `j` of the block if `before` is the one before it, with the selector's word
	/// on them, and the share of all probability that they had without it.
	fn after(&self, j: usize, before: u32) -> (Vec<(f32, u32)>, f32) {
		let (t, h) = (self.tables, &self.hidden[j * RANK..][..RANK]);
		let (c, sum) = self.tops[j * (TOPS + 1)..][..TOPS + 1].split_at(TOPS);
		let mut c: Vec<_> = c.iter().map(|c| (f32::from_bits(c[0]), c[1])).collect();
		let m = c[0].0;
		let share = c.iter().map(|c| (c.0 - m).exp()).sum::<f32>() / f32::from_bits(sum[0][0]);
		let mut by = row(&t.before, before);
		by.iter_mut().zip(h).for_each(|(a, h)| *a *= h);
		for (z, id) in &mut c {
			// (sixteen sums side by side, which the cores have registers for)
			let (with, mut s) = (row(&t.after, *id), [0f32; 16]);
			for (a, b) in by.chunks_exact(16).zip(with.chunks_exact(16)) {
				s.iter_mut()
					.zip(a.iter().zip(b))
					.for_each(|(s, (a, b))| *s += a * b);
			}
			*z += s.iter().sum::<f32>();
		}
		(c, share)
	}

	/// The same tokens with the probability that each is the text's, the likeliest first; `noise`: what the
	/// sampler draws the token with, and its position.
	fn children(&self, j: usize, before: u32, noise: Option<(Coupling, u64)>) -> Vec<(f32, u32)> {
		let (mut c, share) = self.after(j, before);
		if let Some((k, pos)) = noise {
			k.lean(&mut c, pos);
		}
		c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
		let m = c[0].0;
		let sum = c.iter().map(|c| (c.0 - m).exp()).sum::<f32>();
		let part = share * SURE / sum;
		let p = |(i, c): (usize, &(f32, u32))| (as_it_is(i, (c.0 - m).exp() * part), c.1);
		c.iter().enumerate().map(p).collect()
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn corrected_probabilities_keep_their_order() {
		for i in 0..2 {
			let p: Vec<f32> = (0..=95).map(|p| as_it_is(i, p as f32 / 100.0)).collect();
			assert!(p.windows(2).all(|w| w[0] <= w[1]) && p[0] == 0.0);
			// (what a first child is taken for until it is known)
			assert!(p[95] <= SURE + 1e-6, "{}", p[95]);
		}
		assert!(as_it_is(0, 0.6) < 0.5 && as_it_is(1, 0.005) > 0.01);
	}

	#[test]
	fn a_tree_is_as_large_as_it_is_worth() {
		let n = |token, after, p| Node { token, after, p };
		let t = vec![
			n(11, 0, 0.6),
			n(21, 0, 0.3),
			n(12, 1, 0.2),
			n(13, 3, 0.02),
			n(22, 2, 0.01),
		];
		let c = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5];
		// all that is likely, with its branch
		assert_eq!(worth(t.clone(), 1.0, &c, 0.0), t[..3]);
		// the branch is not worth what a tree costs: the text alone
		let text = [t[0], Node { after: 1, ..t[2] }];
		assert_eq!(worth(t.clone(), 1.0, &c, 3.0), text);
		// drafts that come out wrong more often than they should
		assert_eq!(worth(t.clone(), 0.1, &c, 0.0), t[..1]);
		assert_eq!(worth(Vec::new(), 1.0, &c, 0.0), []);
		let mut past = Past::default();
		assert_eq!(past.trust(), 1.0);
		(0..50).for_each(|_| past.add(5.0, 2));
		assert!((past.trust() - 0.4).abs() < 0.05);
	}

	#[test]
	fn the_likeliest_text_of_a_tree_comes_first() {
		let n = |token, after, p| Node { token, after, p };
		// 1 -> 11 -> 12 -> 13 and 21 behind 1, 22 behind 21, 14 behind 11
		let t = [
			n(11, 0, 0.6),
			n(12, 1, 0.5),
			n(21, 0, 0.3),
			n(13, 2, 0.2),
			n(22, 3, 0.15),
			n(14, 1, 0.05),
		];
		let f = in_order(1, &t);
		assert_eq!(f.ids, [1, 11, 12, 13, 21, 22, 14]);
		assert_eq!(f.after(), [0, 1, 2, 0, 4, 1]);
		assert_eq!(in_order(1, &t[..2]), Fed::text(vec![1, 11, 12]));
		assert_eq!(in_order(1, &[]), Fed::text(vec![1]));
	}
}
