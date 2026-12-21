//! Speculative decoding: calls that can be taken back in part, and what is guessed for them.
//!
//! The MTP layer's keys and values are one position behind the model's ([`crate::pending`]) until the
//! next token is known. It drafts one token after the other, each from the one before. The DFlash2 drafter drafts
//! [`BLOCK`] - 1 at once, and a selector picks a path through the best tokens of each position.

use std::time::Instant;

use crate::engine::drafts::{mtp_keep, mtp_may_grow};
use quant::fp16_to_f32;

use super::super::layers::BLOCK;
use super::super::weights::Tables;
use super::*;
use crate::engine::drafts::{least, most, top, Costs, Meter, SURE};
use crate::layers::SLOTS;
use crate::pending::{Back, Tried, Undoable};

/// The entry of [`Layers::set_pos`] for drafts.
const SLOT: usize = SLOTS - 1;
/// Width of the selector.
const RANK: usize = 256;

/// Expected times with the MTP layer and with the drafter, in ms.
const MTP: Costs = Costs {
	call: 18.5,
	each: 0.5,
	draft: 1.7,
	drafts: 0.0,
};
const DFLASH: Costs = Costs {
	call: 18.5,
	each: 0.5,
	draft: 0.0,
	drafts: 3.9,
};

pub(super) struct Spec {
	/// `[FEW][5120]` f16, mapped: the embeddings a draft reads
	next: Buf,
	/// `[BLOCK - 1][vocab]` f32 and the selector's `[BLOCK - 1][RANK]`, host memory
	guess: Buf,
	hidden: Buf,
	tables: Option<Tables>,
	/// nothing but the position goes back with a call
	pub back: Back<()>,
	pub coupling: Option<sampler::Coupling>,
	pub meter: Meter,
}

impl Spec {
	pub fn new(card: &Card, f: &mut Files) -> Result<Spec, String> {
		let m = BLOCK - 1;
		let tables = f.tables.take();
		Ok(Spec {
			next: card.buf((FEW * f.d.w * 2) as u64, Mem::HostWc)?,
			guess: card.buf((m * f.vocab * 4) as u64, Mem::HostCached)?,
			hidden: card.buf((m * RANK * 4) as u64, Mem::HostCached)?,
			back: Back::default(),
			coupling: None,
			meter: Meter::new(if tables.is_some() { DFLASH } else { MTP }),
			tables,
		})
	}

	pub fn free(&self, card: &Card) {
		for b in [self.next, self.guess, self.hidden] {
			card.free(b);
		}
	}
}

/// `QWEN_DFLASH_N`: drafts of the drafter's at most.
fn most_of_block() -> usize {
	quant::knob::parse("QWEN_DFLASH_N").unwrap_or(BLOCK - 1)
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
		self.emb
			.write(ids, pos, self.spec.next.slice(FEW * self.files.d.w * 2));
	}

	fn run_keys(&mut self, row: usize, pos: usize, n: usize) -> Result<(), String> {
		self.room(pos + n)?;
		self.layers.set_pos(SLOT, pos, n)?;
		self.saved.touch(pos, n);
		self.run_key(Key::Keys(row, n))
	}

	fn run_undo(&mut self, n: usize) -> Result<(), String> {
		self.run_key(Key::Undo(n))
	}

	fn kept(&mut self, t: Tried<()>, n: usize) {
		self.pos = t.pos + n;
	}
}

impl Engine {
	/// Feed `ids`, up to [`FEW`], all of them with logits; [`Undoable::keep`] says how many stay.
	pub(super) fn tentative(&mut self, ids: &[u32]) -> Result<(), String> {
		let (pos, t) = (self.pos, Instant::now());
		if ids.len() > FEW {
			return Err(format!("{} tokens to verify, not 1 to {FEW}", ids.len()));
		}
		self.call_by(ids, ids.len(), ids.len() > 1, true)?;
		let ms = 1e3 * t.elapsed().as_secs_f64();
		self.spec.meter.add(ids.len(), ms);
		self.tried(ids, pos, ());
		Ok(())
	}

	/// Guesses at what follows `next`, the token after the last position and not fed yet: as many as are
	/// worth their time, up to [`FEW`] less 1.
	pub(super) fn guesses(&mut self, next: u32) -> Result<Vec<u32>, String> {
		self.check(&[next])?;
		self.spec.back.tried = None;
		let room = (self.ctx - self.pos - 1).min(FEW - 1);
		let (mut out, ps) = match self.spec.tables.is_some() {
			true => self.block(next, room.min(most_of_block()))?,
			false => self.chain(next, room.min(most()))?,
		};
		out.truncate(mtp_keep(&ps, &self.spec.meter.costs()));
		Ok(out)
	}

	/// Up to `most` of the drafter's, and of each the probability that it and all before it are right.
	fn block(&mut self, next: u32, most: usize) -> Result<(Vec<u32>, Vec<f32>), String> {
		let Some(t) = self.spec.tables.as_ref().filter(|_| most > 0) else {
			return Ok(Default::default());
		};
		let ids = std::iter::once(next).chain(std::iter::repeat_n(t.mask, BLOCK - 1));
		self.embed_next(ids, self.pos);
		self.layers.place(SLOT, self.pos);
		self.run_key(Key::Block)?;
		Ok(self.path(next, most))
	}

	/// The selector's path through the block's logits.
	fn path(&self, next: u32, most: usize) -> (Vec<u32>, Vec<f32>) {
		let (s, v) = (&self.spec, self.files.vocab);
		let t = s.tables.as_ref().expect("the drafter's tables");
		let hidden = s.hidden.slice::<f32>((BLOCK - 1) * RANK);
		let rows = s.guess.slice::<f32>((BLOCK - 1) * v).chunks_exact(v);
		let coupling = s.coupling.filter(|c| c.params.temperature > 0.0);
		let least = least_of_block();
		let (mut out, mut ps, mut before, mut all) = (Vec::new(), Vec::new(), next, 1f32);
		for (j, (l, h)) in rows.zip(hidden.chunks_exact(RANK)).take(most).enumerate() {
			let (mut c, sum) = best(l, t.best);
			let m = c[0].0;
			let share = c.iter().map(|c| (c.0 - m).exp()).sum::<f32>() / sum;
			let by: Vec<f32> = row(&t.before, before).zip(h).map(|(a, h)| a * h).collect();
			for (z, id) in &mut c {
				*z += by
					.iter()
					.zip(row(&t.after, *id))
					.map(|(a, b)| a * b)
					.sum::<f32>();
			}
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
			self.run_key(Key::Draft(row, n))?;
			(pos, row, n) = (pos + n, Err(n), 1);
			// (the token drafted is the second after the row's position)
			let l = &self.spec.guess.slice::<f32>(self.files.vocab)[..];
			let (t, z) = top(l, std::slice::from_ref(&(0..l.len())));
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

	/// The logits of the first draft after the last call's positions, which `next` follows, for checks.
	pub fn first_draft(&mut self, next: u32) -> Result<&[f32], String> {
		let v = self.files.vocab;
		match self.spec.tables.is_some() {
			true => drop(self.block(next, 1)?),
			false => drop(self.chain(next, 1)?),
		}
		Ok(&self.spec.guess.slice::<f32>(v)[..v])
	}

	/// All drafts after `next`, whatever they are worth, for checks.
	pub fn all_drafts(&mut self, next: u32) -> Result<Vec<u32>, String> {
		let most = (self.ctx - self.pos - 1).min(FEW - 1);
		Ok(self.block(next, most)?.0)
	}

	pub(super) fn draft_job(&self, key: Key) -> Result<Jobs, String> {
		let (l, s) = (&self.layers, &self.spec);
		let (e, y) = (s.next.addr, s.guess.addr);
		let steps = match key {
			Key::Undo(n) => l.undo(n),
			Key::Keys(row, n) => l.draft_keys(row, e, n, SLOT),
			Key::Draft(row, n) => {
				let c = Call {
					n,
					slot: SLOT,
					undo: false,
					ahead: false,
				};
				l.draft(row, e, c, y)
			}
			Key::Block => l.block(e, SLOT, y, s.hidden.addr),
			Key::Few(..) | Key::Piece(..) => unreachable!("not a draft's"),
		};
		Ok(Jobs::one(self.record(&l.fused(steps), true)?))
	}
}

/// Row `i` of a table `[..][RANK]` f16.
fn row(t: &[u8], i: u32) -> impl Iterator<Item = f32> + '_ {
	let r = t[i as usize * RANK * 2..][..RANK * 2].chunks_exact(2);
	r.map(|b| fp16_to_f32(u16::from_le_bytes([b[0], b[1]])))
}

/// The `k` largest values of `l` and their places, the largest first, and the sum of e^(v - largest).
fn best(l: &[f32], k: usize) -> (Vec<(f32, u32)>, f32) {
	const BLOCK: usize = 1024;
	let most = |b: &[f32]| {
		let mut m = [f32::NEG_INFINITY; 16];
		for c in b.chunks(16) {
			let m = m.iter_mut().zip(c);
			m.for_each(|(m, &v)| *m = if v > *m { v } else { *m });
		}
		m.into_iter().fold(f32::NEG_INFINITY, f32::max)
	};
	let mut blocks: Vec<(f32, usize)> = l.chunks(BLOCK).map(most).zip(0..).collect();
	blocks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
	let first = blocks[0].0;
	let (mut c, mut sum): (Vec<(f32, u32)>, f32) = (Vec::new(), 0.0);
	for (m, b) in blocks {
		let least = c.get(k - 1).map_or(f32::NEG_INFINITY, |c| c.0);
		// (what is e^-16 of the first adds nothing that matters)
		let low = least.min(first - 16.0);
		if m <= low {
			break;
		}
		let at = b * BLOCK;
		for (&v, i) in l[at..(at + BLOCK).min(l.len())].iter().zip(at as u32..) {
			if v > first - 16.0 {
				sum += (v - first).exp();
			}
			if v > least {
				c.push((v, i));
			}
		}
		c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
		c.truncate(k);
	}
	(c, sum)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_best_tokens_come_first() {
		let l: Vec<f32> = (0..5000).map(|i| ((i * 37) % 5003) as f32 * 0.01).collect();
		let (c, sum) = best(&l, 16);
		let mut all: Vec<(f32, u32)> = l.iter().copied().zip(0..).collect();
		all.sort_by(|a, b| b.0.total_cmp(&a.0));
		assert_eq!(c, all[..16]);
		let want: f32 = l.iter().map(|v| (v - c[0].0).exp()).sum();
		assert!((sum / want - 1.0).abs() < 1e-4, "{sum} {want}");
	}
}
