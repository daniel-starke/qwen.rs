//! What of the layers a saved state ([`crate::state`]) has.
//!
//! Its part of a fixed size: the recurrences, the rows before for the convolutions, the indexer's
//! last rows, and with an MTP layer the last position's streams, which it has not had yet. The
//! chunks have the indexer's keys too.

use super::*;
use crate::state::{Kept, Place, Saved, SEG};
use quant::snap::Chunk;

impl Kept for Layers {
	fn card(&self) -> &Card {
		&self.card
	}

	/// The state of a fixed size. `row`: where the last position's streams are
	/// in `io.x`.
	fn fixed(&self, row: usize) -> Vec<Place> {
		let mut v = Vec::new();
		for l in &self.layers {
			v.extend(l.ple.as_ref().map(|p| p.1));
			match &l.mixer {
				Mixer::Delta { st, hist, .. } => v.extend([*st, *hist]),
				Mixer::Attn { kv, .. } => v.push(kv.old),
			}
		}
		let mut v: Vec<Place> = v.into_iter().map(|b| (b, 0, b.size)).collect();
		if self.drafts() {
			let len = (self.dims.hcw() * 4) as u64;
			v.push((self.io.x, row as u64 * len, len));
		}
		v
	}

	/// The first `n` positions of chunk `seg`: per layer the keys, the values,
	/// and the codes and scales of the complete blocks.
	fn chunk(&self, seg: usize, n: usize) -> Vec<Place> {
		let vals = (self.keys.blocks * IBLK * ROW) as u64;
		let (at, len) = ((seg * SEG * ROW) as u64, (n * ROW) as u64);
		let (b, k) = ((seg * SEG / IBLK) as u64, (n / IBLK) as u64);
		self.kvs()
			.flat_map(|kv| {
				let all = kv.far.unwrap_or(kv.near);
				[
					(all, at, len),
					(all, vals + at, len),
					(kv.codes, b * 128, k * 128),
					(kv.scales, b * 4, k * 4),
				]
			})
			.filter(|p| p.2 > 0)
			.collect()
	}
}

impl Layers {
	fn kvs(&self) -> impl Iterator<Item = &Kv> {
		self.layers.iter().filter_map(|l| match &l.mixer {
			Mixer::Attn { kv, .. } => Some(&**kv),
			_ => None,
		})
	}

	/// Back to a state of [`Kept::save`]. One that is not for these layers is
	/// refused before anything changes; after another error the state is lost.
	pub fn restore(
		&self,
		s: &mut Saved,
		pos: usize,
		fixed: &[Chunk],
		keys: &[Chunk],
	) -> Result<(), String> {
		self.room(pos, 0)?;
		self.load(s, pos, fixed, keys)?;
		self.refill(pos)
	}

	/// For calls of a few positions from `pos` on: the ring's blocks from host
	/// memory, and an empty cache.
	fn refill(&self, pos: usize) -> Result<(), String> {
		let runs = ring_runs(pos);
		let (vals, near) = (self.keys.blocks, RING + CACHE);
		let (mut dirs, mut c) = (Vec::new(), Vec::new());
		for kv in self.kvs() {
			let (Some(far), Some(dir)) = (kv.far, kv.dir) else {
				continue;
			};
			dirs.push(dir);
			let block = (IBLK * ROW) as u64;
			let r = runs.iter().flat_map(|&(b, n)| {
				[(0, 0), (vals, near)].map(|(from, to)| {
					let at = |b: usize| b as u64 * block;
					(at(from + b), at(to + b % RING), at(n))
				})
			});
			c.push((far, kv.near, r.collect()));
		}
		if dirs.is_empty() {
			return Ok(());
		}
		self.card.record_zero(&dirs)?.run()?;
		match runs.is_empty() {
			true => Ok(()),
			false => self.card.run_copy(&c).map(|_| ()),
		}
	}
}

/// The blocks, first and number, that the ring holds of `pos` positions, the
/// incomplete one too, in runs that lie side by side in it.
fn ring_runs(pos: usize) -> Vec<(usize, usize)> {
	let end = pos.div_ceil(IBLK);
	let from = end.saturating_sub(RING);
	let wrap = end.next_multiple_of(RING).saturating_sub(RING).max(from);
	[(from, wrap - from), (wrap, end - wrap)]
		.into_iter()
		.filter(|r| r.1 > 0)
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_ring_is_refilled_with_the_last_blocks() {
		for pos in (0..3 * RING * IBLK).step_by(37).chain([
			1,
			RING * IBLK,
			RING * IBLK + 1,
			2 * RING * IBLK,
		]) {
			let mut ring = vec![None; RING];
			for (b, n) in ring_runs(pos) {
				assert!(b % RING + n <= RING, "{pos}");
				(b..b + n).for_each(|b| ring[b % RING] = Some(b));
			}
			let end = pos.div_ceil(IBLK);
			for b in end.saturating_sub(RING)..end {
				assert_eq!(ring[b % RING], Some(b), "{pos}");
			}
		}
	}
}
