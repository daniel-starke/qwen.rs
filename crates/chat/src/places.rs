//! Which routed experts are in VRAM, and in which slot. An expert is numbered
//! `layer * experts of a layer + expert`, the MTP layer's after the others'.

/// Not in VRAM.
const NONE: u32 = u32::MAX;

/// The experts' places. VRAM holds copies, RAM holds every expert, so a slot
/// can be given to another expert at any time.
#[derive(Debug, Clone, PartialEq)]
pub struct Places {
	/// per expert its slot
	slot: Vec<u32>,
	/// per slot its expert
	owner: Vec<u32>,
}

/// The experts by how often the calibration texts used them, most used first.
pub fn rank(counts: &[f32]) -> Vec<u32> {
	let mut r: Vec<u32> = (0..counts.len() as u32).collect();
	r.sort_by(|&a, &b| {
		counts[b as usize]
			.total_cmp(&counts[a as usize])
			.then(a.cmp(&b))
	});
	r
}

impl Places {
	/// The first `slots` experts of a ranking in VRAM.
	pub fn new(ranked: &[u32], slots: usize) -> Places {
		let owner = ranked[..slots.min(ranked.len())].to_vec();
		let mut slot = vec![NONE; ranked.len()];
		for (s, &e) in owner.iter().enumerate() {
			slot[e as usize] = s as u32;
		}
		Places { slot, owner }
	}

	/// The slot of expert `e`, if it is in VRAM.
	pub fn slot(&self, e: u32) -> Option<u32> {
		Some(self.slot[e as usize]).filter(|&s| s != NONE)
	}

	/// The expert in slot `s`.
	pub fn owner(&self, s: u32) -> Option<u32> {
		Some(self.owner[s as usize]).filter(|&e| e != NONE)
	}

	/// Empty slot `s`; its expert, now in RAM only.
	pub fn evict(&mut self, s: u32) -> Option<u32> {
		let e = self.owner(s)?;
		self.owner[s as usize] = NONE;
		self.slot[e as usize] = NONE;
		Some(e)
	}

	/// Expert `e` is in the empty slot `s` now.
	pub fn settle(&mut self, e: u32, s: u32) {
		debug_assert!(self.owner(s).is_none() && self.slot(e).is_none());
		self.owner[s as usize] = e;
		self.slot[e as usize] = s;
	}

	/// Keep the first `slots` slots only; the experts that were in the others.
	pub fn shrink(&mut self, slots: usize) -> Vec<u32> {
		let gone = (slots..self.slots())
			.filter_map(|s| self.evict(s as u32))
			.collect();
		self.owner.truncate(slots);
		gone
	}

	/// More slots behind the others, empty ones.
	pub fn grow(&mut self, by: usize) {
		self.owner.resize(self.slots() + by, NONE);
	}

	pub fn experts(&self) -> usize {
		self.slot.len()
	}

	pub fn slots(&self) -> usize {
		self.owner.len()
	}

	/// What keeps `moves`, pairs of an expert and the slot it is to get, from
	/// being made: an expert that is in VRAM, or one or a slot named twice.
	pub fn refuse(&self, moves: &[(u32, u32)]) -> Option<String> {
		let (mut e, mut s): (Vec<u32>, Vec<u32>) = moves.iter().copied().unzip();
		if let Some(e) = e
			.iter()
			.find(|&&e| e as usize >= self.experts() || self.slot(e).is_some())
		{
			return Some(format!("expert {e} is in VRAM or does not exist"));
		}
		if let Some(s) = s.iter().find(|&&s| s as usize >= self.slots()) {
			return Some(format!("there is no slot {s}"));
		}
		for (what, v) in [("expert", &mut e), ("slot", &mut s)] {
			v.sort_unstable();
			if let Some(w) = v.windows(2).find(|w| w[0] == w[1]) {
				return Some(format!("{what} {} is named twice", w[0]));
			}
		}
		None
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_most_used_experts_get_the_slots() {
		let r = rank(&[3.0, 9.0, 0.0, 9.0, 4.0]);
		assert_eq!(r, [1, 3, 4, 0, 2]);
		let p = Places::new(&r, 3);
		assert_eq!((p.slot(1), p.slot(4), p.slot(0)), (Some(0), Some(2), None));
		// no room at all, and more than needed
		assert_eq!(Places::new(&r, 0).slot(1), None);
		assert_eq!(Places::new(&r, 9).slots(), 5);
	}

	#[test]
	fn a_slot_changes_hands() {
		let mut p = Places::new(&[1, 3, 4, 0, 2], 3);
		assert_eq!(p.evict(1), Some(3));
		assert_eq!((p.slot(3), p.owner(1), p.evict(1)), (None, None, None));
		p.settle(2, 1);
		assert_eq!((p.slot(2), p.owner(1)), (Some(1), Some(2)));
	}

	#[test]
	fn slots_are_given_back_from_the_end() {
		let mut p = Places::new(&[1, 3, 4, 0, 2], 4);
		p.evict(2);
		assert_eq!(p.shrink(1), [3, 0]);
		assert_eq!((p.slots(), p.slot(1), p.slot(0)), (1, Some(0), None));
		assert!(p.shrink(5).is_empty() && p.slots() == 1);
		p.grow(2);
		assert_eq!((p.slots(), p.owner(0), p.owner(2)), (3, Some(1), None));
		p.settle(0, 2);
		assert_eq!(p.slot(0), Some(2));
	}

	#[test]
	fn impossible_moves_are_refused() {
		let p = Places::new(&[1, 3, 4, 0, 2], 3);
		assert_eq!(p.refuse(&[(0, 0), (2, 1)]), None);
		for (m, e) in [
			(vec![(1, 2)], "is in VRAM"),
			(vec![(7, 2)], "is in VRAM or does not exist"),
			(vec![(0, 3)], "no slot 3"),
			(vec![(0, 1), (0, 2)], "expert 0 is named twice"),
			(vec![(0, 1), (2, 1)], "slot 1 is named twice"),
		] {
			assert!(p.refuse(&m).unwrap().contains(e), "{m:?}");
		}
	}
}
