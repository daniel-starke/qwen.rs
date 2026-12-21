//! A sequence's state as the host keeps it, and back: for prefix caches.
//!
//! Two parts. The first is what cannot be cut, as the recurrences and the rows before for
//! the convolutions. The second is the keys and values in chunks of [`SEG`] positions of all
//! attention layers. A full chunk never changes, so the states of a
//! conversation share it, and one whose content is still where the layers read
//! it is not copied again in either direction.

use std::mem::MaybeUninit;
use std::sync::{Arc, Weak};

use quant::snap::{Chunk, Data};

use offload::card::{Buf, Card, Mem};

/// Positions of a chunk: whole blocks.
pub const SEG: usize = 1024;
/// Bytes from which on a thread helps copying, and threads at most.
const SHARE: usize = 4 << 20;
const THREADS: usize = 8;

/// Where some bytes of the state are: buffer, first byte, number.
pub type Place = (Buf, u64, u64);

/// What of the layers' keys and values is known to equal a chunk.
#[derive(Default)]
pub struct Saved {
	/// mapped room for what passes through, made on first use
	stage: Option<Buf>,
	held: Vec<Weak<Data>>,
}

impl Saved {
	/// Positions `pos..pos + n` are about to be written.
	pub fn touch(&mut self, pos: usize, n: usize) {
		let last = (pos + n).div_ceil(SEG).min(self.held.len());
		for h in self.held.iter_mut().take(last).skip(pos / SEG) {
			*h = Weak::new();
		}
	}

	fn holds(&self, seg: usize) -> Option<Chunk> {
		self.held.get(seg)?.upgrade()
	}

	fn set(&mut self, seg: usize, c: Weak<Data>) {
		if self.held.len() <= seg {
			self.held.resize(seg + 1, Weak::new());
		}
		self.held[seg] = c;
	}

	pub fn free(&mut self, card: &Card) {
		if let Some(b) = self.stage.take() {
			card.free(b);
		}
	}
}

/// Copies each slice to its place, by several threads if it is much.
fn copy(mut v: Vec<(&[u8], &mut [MaybeUninit<u8>])>) {
	let all: usize = v.iter().map(|(a, _)| a.len()).sum();
	let per = all.div_ceil((all / SHARE).clamp(1, THREADS)).max(1);
	std::thread::scope(|s| {
		while !v.is_empty() {
			let (mut part, mut room) = (Vec::new(), per);
			while room > 0 {
				let Some((a, b)) = v.pop() else { break };
				assert_eq!(a.len(), b.len());
				let n = a.len().min(room);
				let (a0, a1) = a.split_at(n);
				let (b0, b1) = b.split_at_mut(n);
				part.push((a0, b0));
				if !a1.is_empty() {
					v.push((a1, b1));
				}
				room -= n;
			}
			let run = move || {
				for (a, b) in part {
					// SAFETY: as long as each other, and `b` is borrowed alone
					unsafe {
						std::ptr::copy_nonoverlapping(a.as_ptr(), b.as_mut_ptr().cast(), a.len())
					}
				}
			};
			match v.is_empty() {
				true => run(),
				false => drop(s.spawn(run)),
			}
		}
	});
}

/// The mapped bytes at `p`.
fn mapped(p: &Place) -> &mut [u8] {
	&mut p.0.slice::<u8>((p.1 + p.2) as usize)[p.1 as usize..]
}

/// Gives each place that is not mapped one in `stage`, and says what to copy
/// between the two.
fn staged(v: &[Place], stage: Buf) -> (Vec<Place>, Vec<(Place, u64)>) {
	let (mut at, mut via) = (0, Vec::new());
	let places = v.iter().map(|&p| match p.0.ptr.is_null() {
		true => {
			via.push((p, at));
			at += p.2;
			(stage, at - p.2, p.2)
		}
		false => p,
	});
	(places.collect(), via)
}

fn bytes(v: &[Place]) -> usize {
	v.iter().map(|p| p.2 as usize).sum()
}

/// Layers whose state can be saved.
pub trait Kept {
	fn card(&self) -> &Card;

	/// The state of a fixed size. `row`: where the last position is among the rows of the last call,
	/// if something of that is kept.
	fn fixed(&self, row: usize) -> Vec<Place>;

	/// The first `n` positions of chunk `seg` of the keys and values.
	fn chunk(&self, seg: usize, n: usize) -> Vec<Place>;

	fn stage(&self, s: &mut Saved) -> Result<Buf, String> {
		if let Some(b) = s.stage {
			return Ok(b);
		}
		let n = bytes(&self.fixed(0)).max(bytes(&self.chunk(0, SEG)));
		let b = self.card().buf(n as u64, Mem::HostCached)?;
		s.stage = Some(b);
		Ok(b)
	}

	/// The bytes at `v`, one after the other.
	fn read(&self, v: &[Place], stage: Buf) -> Result<Chunk, String> {
		let (from, via) = staged(v, stage);
		let c: Vec<_> = via
			.iter()
			.map(|&((b, at, n), to)| (b, stage, vec![(at, to, n)]))
			.collect();
		if !c.is_empty() {
			self.card().run_copy(&c)?;
		}
		let n = bytes(v);
		let mut out: Vec<u8> = Vec::new();
		out.try_reserve_exact(n)
			.map_err(|_| format!("no memory for {n} bytes of state"))?;
		let mut rest = &mut out.spare_capacity_mut()[..n];
		let mut parts = Vec::new();
		for p in &from {
			let (to, r) = rest.split_at_mut(p.2 as usize);
			parts.push((&*mapped(p), to));
			rest = r;
		}
		copy(parts);
		// SAFETY: the parts cover all `n` bytes
		unsafe { out.set_len(n) };
		Ok(Arc::new(Data::U8(out)))
	}

	/// [`Kept::read`] back.
	fn write(&self, v: &[Place], stage: Buf, mut b: &[u8]) -> Result<(), String> {
		let (to, via) = staged(v, stage);
		let mut parts = Vec::new();
		for p in &to {
			let (from, r) = b.split_at(p.2 as usize);
			let m = mapped(p);
			// SAFETY: written only, with initialized bytes
			let m = unsafe { &mut *(m as *mut [u8] as *mut [MaybeUninit<u8>]) };
			parts.push((from, m));
			b = r;
		}
		copy(parts);
		let c: Vec<_> = via
			.iter()
			.map(|&((b, at, n), from)| (stage, b, vec![(from, at, n)]))
			.collect();
		match c.is_empty() {
			true => Ok(()),
			false => self.card().run_copy(&c).map(|_| ()),
		}
	}

	/// The state after `pos` positions; `row`: as for [`Kept::fixed`], 0 after [`Kept::load`]. No
	/// job may be running, here and in [`Kept::load`].
	fn save(&self, s: &mut Saved, pos: usize, row: usize) -> Result<[Vec<Chunk>; 2], String> {
		let stage = self.stage(s)?;
		let fixed = self.read(&self.fixed(row), stage)?;
		let mut keys = Vec::with_capacity(pos.div_ceil(SEG));
		for seg in 0..pos.div_ceil(SEG) {
			let n = SEG.min(pos - seg * SEG);
			if let (SEG, Some(c)) = (n, s.holds(seg)) {
				keys.push(c);
				continue;
			}
			let c = self.read(&self.chunk(seg, n), stage)?;
			if n == SEG {
				s.set(seg, Arc::downgrade(&c));
			}
			keys.push(c);
		}
		Ok([vec![fixed], keys])
	}

	/// Back to a state of [`Kept::save`]. One that is not for these layers is
	/// refused before anything changes; after another error the state is lost.
	fn load(
		&self,
		s: &mut Saved,
		pos: usize,
		fixed: &[Chunk],
		keys: &[Chunk],
	) -> Result<(), String> {
		let segs = pos.div_ceil(SEG);
		let places = |i: usize| self.chunk(i, SEG.min(pos - i * SEG));
		let [f] = fixed else {
			return Err(format!("a state in {} chunks, not 1", fixed.len()));
		};
		if f.len() != bytes(&self.fixed(0))
			|| keys.len() != segs
			|| keys
				.iter()
				.enumerate()
				.any(|(i, c)| c.len() != bytes(&places(i)))
		{
			return Err(format!("not a state after {pos} positions"));
		}
		let stage = self.stage(s)?;
		for (i, c) in keys.iter().enumerate() {
			if s.holds(i).is_some_and(|h| Arc::ptr_eq(&h, c)) {
				continue;
			}
			s.set(i, Weak::new());
			self.write(&places(i), stage, c.bytes())?;
			if (i + 1) * SEG <= pos {
				s.set(i, Arc::downgrade(c));
			}
		}
		self.write(&self.fixed(0), stage, f.bytes())
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn written_positions_are_not_held() {
		let c: Chunk = Arc::new(Data::U8(Vec::new()));
		let mut s = Saved::default();
		let fill = |s: &mut Saved| (0..5).for_each(|i| s.set(i, Arc::downgrade(&c)));
		let held = |s: &Saved| (0..6).map(|i| s.holds(i).is_some()).collect::<Vec<_>>();
		fill(&mut s);
		s.touch(SEG, 1);
		assert_eq!(held(&s), [true, false, true, true, true, false]);
		fill(&mut s);
		s.touch(2 * SEG - 1, SEG + 1);
		assert_eq!(held(&s), [true, false, false, true, true, false]);
		s.touch(4 * SEG, 100 * SEG);
		assert_eq!(held(&s), [true, false, false, true, false, false]);
	}

	#[test]
	fn copies_arrive_whole() {
		let a: Vec<u8> = (0..3 * SHARE + 50).map(|i| (i % 251) as u8).collect();
		let mut b = vec![MaybeUninit::new(0u8); a.len()];
		let mut v = Vec::new();
		let (mut from, mut to) = (&a[..], &mut b[..]);
		for n in [7, SHARE - 1, 0, 2 * SHARE, 1] {
			let (f, f1) = from.split_at(n);
			let (t, t1) = to.split_at_mut(n);
			v.push((f, t));
			(from, to) = (f1, t1);
		}
		v.push((from, to));
		copy(v);
		// SAFETY: initialized above
		assert!(a
			.iter()
			.zip(&b)
			.all(|(a, b)| *a == unsafe { b.assume_init() }));
	}
}
