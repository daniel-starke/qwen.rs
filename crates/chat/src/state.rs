//! A sequence's state as the host keeps it, and back: for prefix caches.
//!
//! Two parts. The first is what cannot be cut, as the recurrences and the rows before for
//! the convolutions, and behind it the keys and values of the layers that see the last positions
//! only ([`Round`]). The second is those of all other attention layers. Both keys and values are in
//! chunks of [`SEG`] positions. A full chunk never changes, so the states of a
//! conversation share it, and one whose content is still where the layers read
//! it is not copied again in either direction.

use std::mem::MaybeUninit;
use std::ops::Range;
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

/// The keys and values of layers that see the last positions only: their places are taken again when
/// the text has gone round them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Round {
	/// positions before its own that a position sees
	pub before: usize,
	/// chunks that there are places for: more than `before` and a call touch
	pub chunks: usize,
}

impl Round {
	/// The first chunk that what follows `pos` positions sees.
	fn first(&self, pos: usize) -> usize {
		pos.saturating_sub(self.before) / SEG
	}
}

/// Chunks by the places that hold what they do.
#[derive(Default)]
struct Held {
	/// which one, and it
	places: Vec<(usize, Weak<Data>)>,
	/// places that the chunks go round; 0: each has its own
	round: usize,
}

impl Held {
	fn place(&self, seg: usize) -> usize {
		match self.round {
			0 => seg,
			n => seg % n,
		}
	}

	fn touch(&mut self, pos: usize, n: usize) {
		let end = (pos + n).div_ceil(SEG);
		let end = match self.round {
			0 => end.min(self.places.len()),
			_ => end,
		};
		for seg in pos / SEG..end {
			let i = self.place(seg);
			if let Some(p) = self.places.get_mut(i) {
				p.1 = Weak::new();
			}
		}
	}

	fn get(&self, seg: usize) -> Option<Chunk> {
		let (of, c) = self.places.get(self.place(seg))?;
		c.upgrade().filter(|_| *of == seg)
	}

	fn set(&mut self, seg: usize, c: Weak<Data>) {
		let i = self.place(seg);
		if self.places.len() <= i {
			self.places.resize(i + 1, (0, Weak::new()));
		}
		self.places[i] = (seg, c);
	}
}

/// What of the layers' keys and values is known to equal a chunk.
#[derive(Default)]
pub struct Saved {
	/// mapped room for what passes through, made on first use
	stage: Option<Buf>,
	all: Held,
	/// of the layers with a [`Round`]
	last: Held,
}

impl Saved {
	/// For the layers `k`.
	pub fn of(k: &impl Kept) -> Saved {
		let last = Held {
			round: k.round().map_or(0, |r| r.chunks),
			..Held::default()
		};
		Saved {
			last,
			..Saved::default()
		}
	}

	/// Positions `pos..pos + n` are about to be written.
	pub fn touch(&mut self, pos: usize, n: usize) {
		self.all.touch(pos, n);
		self.last.touch(pos, n);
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

	/// Of layers that see the last positions only, if there are any; they are not in [`Kept::chunk`].
	fn round(&self) -> Option<Round> {
		None
	}

	/// [`Kept::chunk`] of those layers.
	fn last_chunk(&self, _seg: usize, _n: usize) -> Vec<Place> {
		Vec::new()
	}

	fn stage(&self, s: &mut Saved) -> Result<Buf, String> {
		if let Some(b) = s.stage {
			return Ok(b);
		}
		let all = [self.fixed(0), self.chunk(0, SEG), self.last_chunk(0, SEG)];
		let n = all.iter().map(|v| bytes(v)).max().unwrap_or(0);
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

	/// The chunks of a state after `pos` positions: of layers with a [`Round`], and of the others.
	fn segments(&self, pos: usize) -> [Range<usize>; 2] {
		let end = pos.div_ceil(SEG);
		[self.round().map_or(end, |r| r.first(pos))..end, 0..end]
	}

	/// The state after `pos` positions; `row`: as for [`Kept::fixed`], 0 after [`Kept::load`]. No
	/// job may be running, here and in [`Kept::load`].
	fn save(&self, s: &mut Saved, pos: usize, row: usize) -> Result<[Vec<Chunk>; 2], String> {
		let stage = self.stage(s)?;
		let mut fixed = Vec::new();
		// (an empty chunk would tie all states on a disk to the first one that had it)
		let own = self.fixed(row);
		if !own.is_empty() {
			fixed.push(self.read(&own, stage)?);
		}
		let [last, all] = self.segments(pos).map(|r| (r, pos));
		let recent = |i: usize, n: usize| self.last_chunk(i, n);
		fixed.extend(save_keys(self, &mut s.last, last, stage, recent)?);
		let keys = save_keys(self, &mut s.all, all, stage, |i, n| self.chunk(i, n))?;
		Ok([fixed, keys])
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
		let own = self.fixed(0);
		let (f, recent) = fixed.split_at(fixed.len().min(!own.is_empty() as usize));
		let [last, all] = self.segments(pos);
		let fits = |segs: &Range<usize>, c: &[Chunk], at: &dyn Fn(usize, usize) -> Vec<Place>| {
			let whole = |(i, c): (usize, &Chunk)| c.len() == bytes(&at(i, SEG.min(pos - i * SEG)));
			segs.len() == c.len() && segs.clone().zip(c).all(whole)
		};
		if f.iter().map(|c| c.len()).sum::<usize>() != bytes(&own)
			|| !fits(&last, recent, &|i, n| self.last_chunk(i, n))
			|| !fits(&all, keys, &|i, n| self.chunk(i, n))
		{
			return Err(format!("not a state after {pos} positions"));
		}
		let stage = self.stage(s)?;
		let (last, all) = ((last, pos), (all, pos));
		let at = |i: usize, n: usize| self.last_chunk(i, n);
		load_keys(self, &mut s.last, last, stage, recent, at)?;
		load_keys(self, &mut s.all, all, stage, keys, |i, n| self.chunk(i, n))?;
		f.iter()
			.try_for_each(|f| self.write(&own, stage, f.bytes()))
	}
}

/// The chunks `segs` of the state of `k` after `pos` positions, whose places `at` says.
fn save_keys(
	k: &(impl Kept + ?Sized),
	held: &mut Held,
	(segs, pos): (Range<usize>, usize),
	stage: Buf,
	at: impl Fn(usize, usize) -> Vec<Place>,
) -> Result<Vec<Chunk>, String> {
	let one = |seg: usize| {
		let n = SEG.min(pos - seg * SEG);
		if let (SEG, Some(c)) = (n, held.get(seg)) {
			return Ok(c);
		}
		let c = k.read(&at(seg, n), stage)?;
		if n == SEG {
			held.set(seg, Arc::downgrade(&c));
		}
		Ok(c)
	};
	segs.map(one).collect()
}

/// [`save_keys`] back.
fn load_keys(
	k: &(impl Kept + ?Sized),
	held: &mut Held,
	(segs, pos): (Range<usize>, usize),
	stage: Buf,
	keys: &[Chunk],
	at: impl Fn(usize, usize) -> Vec<Place>,
) -> Result<(), String> {
	for (seg, c) in segs.zip(keys) {
		if held.get(seg).is_some_and(|h| Arc::ptr_eq(&h, c)) {
			continue;
		}
		held.set(seg, Weak::new());
		let n = SEG.min(pos - seg * SEG);
		k.write(&at(seg, n), stage, c.bytes())?;
		if n == SEG {
			held.set(seg, Arc::downgrade(c));
		}
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn written_positions_are_not_held() {
		let c: Chunk = Arc::new(Data::U8(Vec::new()));
		let mut s = Held::default();
		let fill = |s: &mut Held| (0..5).for_each(|i| s.set(i, Arc::downgrade(&c)));
		let held = |s: &Held| (0..6).map(|i| s.get(i).is_some()).collect::<Vec<_>>();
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
	fn places_that_the_text_goes_round_hold_the_last_chunk() {
		let c: Chunk = Arc::new(Data::U8(Vec::new()));
		let mut s = Held {
			round: 4,
			..Held::default()
		};
		let held = |s: &Held| (0..10).filter(|&i| s.get(i).is_some()).collect::<Vec<_>>();
		(0..6).for_each(|i| s.set(i, Arc::downgrade(&c)));
		assert_eq!(held(&s), [2, 3, 4, 5]);
		// writing chunk 6 takes the place of 2, and 5 may be written on
		s.touch(6 * SEG - 1, 2);
		assert_eq!(held(&s), [3, 4]);
		// (another sequence's first chunks)
		s.touch(0, 1);
		assert_eq!(held(&s), [3]);
		s.touch(100 * SEG, 9 * SEG);
		assert!(held(&s).is_empty());
	}

	/// What a position sees is saved, and still there: after a call that was taken back too.
	#[test]
	fn a_window_is_in_its_last_chunks() {
		let r = Round {
			before: 2047,
			chunks: 4,
		};
		for pos in (0..9 * SEG).chain([1 << 20]) {
			let (first, end) = (r.first(pos), pos.div_ceil(SEG));
			assert!(first * SEG <= pos.saturating_sub(r.before) && end - first <= 3);
			// (up to 16 positions behind `pos` were written, which took these places)
			assert!(first * SEG >= (pos + 16).saturating_sub(r.chunks * SEG));
		}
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
