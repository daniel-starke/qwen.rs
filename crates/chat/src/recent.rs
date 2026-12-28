//! How often the text used each expert lately, and so which of those in VRAM make
//! room for others.

use crate::places::Places;

/// What a use counts still after each position that follows. Near 1 an expert
/// stays for how often it is used, near 0 for how lately.
const KEEP: f64 = 0.97;
/// The same for what a prompt may use of the experts that are not in VRAM: they
/// were all used long ago, so how often says more than how lately.
const KEEP_LONG: f64 = 0.9997;

/// Every expert's uses, which fade.
struct Uses {
	keep: f64,
	/// per expert the sum of its uses, each in the weight of its position
	score: Vec<f64>,
	/// the weight of a use now. It grows, so that nothing has to fade
	now: f64,
}

impl Uses {
	/// `n` positions more.
	fn go_on(&mut self, n: usize) {
		self.now /= self.after(n);
		if self.now > 1e200 {
			self.score.iter_mut().for_each(|s| *s /= self.now);
			self.now = 1.0;
		}
	}

	/// What a use counts after `n` positions. The limit keeps it above 0.
	fn after(&self, n: usize) -> f64 {
		self.keep.powi(n.min(1 << 12) as i32)
	}

	/// Expert `e` was used `ago` positions ago.
	fn add(&mut self, e: u32, ago: usize) {
		self.score[e as usize] += self.now * self.after(ago);
	}
}

/// The uses of all experts, also of those in RAM only: one that comes back is worth
/// what it was used for before.
pub struct Recent {
	lately: Uses,
	long: Uses,
	/// per expert the call that used it last
	last: Vec<u64>,
	call: u64,
}

impl Recent {
	/// Nothing is used yet: those first in the `ranking` count most.
	pub fn new(ranking: &[u32]) -> Recent {
		let n = ranking.len();
		let mut score = vec![0.0; n];
		for (i, &e) in ranking.iter().enumerate() {
			score[e as usize] = 1e-3 * (n - i) as f64 / n as f64;
		}
		let uses = |keep| Uses {
			keep,
			score: score.clone(),
			now: 1.0,
		};
		Recent {
			lately: uses(KEEP),
			long: uses(KEEP_LONG),
			last: vec![0; n],
			call: 0,
		}
	}

	/// `n` positions more.
	fn go_on(&mut self, n: usize) {
		self.call += 1;
		self.lately.go_on(n);
		self.long.go_on(n);
	}

	/// Expert `e` was used `ago` positions ago.
	fn add(&mut self, e: u32, ago: usize) {
		self.lately.add(e, ago);
		self.long.add(e, ago);
	}

	/// A call of `n` positions used the experts `seen`, each named once.
	pub fn used(&mut self, seen: &[u32], n: usize) {
		self.go_on(n);
		for &e in seen {
			self.add(e, 0);
			self.last[e as usize] = self.call;
		}
	}

	/// A prefill of `n` positions used the experts `seen`, each with its last
	/// position plus 1.
	pub fn piece(&mut self, seen: &[(u32, u32)], n: usize) {
		self.go_on(n);
		for &(e, p) in seen {
			self.add(e, n - p as usize);
		}
	}

	/// How likely a prompt is to use the expert `e`, compared with others that are
	/// not in VRAM.
	pub fn likely(&self, e: u32) -> f64 {
		self.long.score[e as usize]
	}

	/// What the expert in slot `s` is worth; an empty slot is worth nothing.
	fn worth(&self, places: &Places, s: u32) -> f64 {
		places
			.owner(s)
			.map_or(-1.0, |e| self.lately.score[e as usize])
	}

	/// The `k` slots worth least, in no order.
	pub fn least(&self, places: &Places, k: usize) -> Vec<u32> {
		let mut v: Vec<(f64, u32)> = (0..places.slots() as u32)
			.map(|s| (self.worth(places, s), s))
			.collect();
		let by = |a: &(f64, u32), b: &(f64, u32)| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1));
		if k < v.len() {
			v.select_nth_unstable_by(k, by);
			v.truncate(k);
		}
		v.into_iter().map(|v| v.1).collect()
	}

	/// The slots, the one worth least first.
	fn sorted(&self, places: &Places) -> Vec<u32> {
		let mut v: Vec<(f64, u32)> = (0..places.slots() as u32)
			.map(|s| (self.worth(places, s), s))
			.collect();
		v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
		v.into_iter().map(|v| v.1).collect()
	}

	/// After [`Recent::used`] with `seen`: which of those that are in RAM only
	/// should get which slots. An expert of the same call keeps its slot.
	pub fn exchange(&self, places: &Places, seen: &[u32]) -> Vec<(u32, u32)> {
		let missing = seen.iter().filter(|&&e| places.slot(e).is_none());
		let mut free = self.sorted(places);
		free.retain(|&s| {
			places
				.owner(s)
				.is_none_or(|e| self.last[e as usize] < self.call)
		});
		missing.copied().zip(free).collect()
	}

	/// Slots for a prefill to pass experts through, `sets` sets in which each of
	/// the first `layers` layers of `per` experts finds room for all it has in
	/// RAM only. Their experts join those, so the slots worth least are
	/// taken, but not from a layer that would no longer fit. If there are too
	/// few slots for that, all of them.
	pub fn lend(&self, places: &Places, per: usize, layers: usize, sets: usize) -> Vec<u32> {
		let layer = |s: u32| Some(places.owner(s)? as usize / per).filter(|&l| l < layers);
		let mut missing = vec![per; layers];
		(0..places.slots() as u32)
			.filter_map(layer)
			.for_each(|l| missing[l] -= 1);
		let most = places.slots() / sets;
		let mut each = missing.iter().copied().max().unwrap_or(0);
		if each == 0 {
			return Vec::new();
		}
		let order = self.sorted(places);
		while each <= most {
			let mut m = missing.clone();
			let got: Vec<u32> = order
				.iter()
				.copied()
				.filter(|&s| match layer(s) {
					Some(l) if m[l] == each => false,
					Some(l) => {
						m[l] += 1;
						true
					}
					None => true,
				})
				.take(sets * each)
				.collect();
			if got.len() == sets * each {
				return got;
			}
			each += 1;
		}
		order.into_iter().take(sets * most).collect()
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Make the moves, as `Experts` does.
	fn apply(p: &mut Places, moves: &[(u32, u32)]) {
		assert_eq!(p.refuse(moves), None);
		for &(e, s) in moves {
			p.evict(s);
			p.settle(e, s);
		}
	}

	#[test]
	fn a_miss_replaces_the_expert_worth_least() {
		let rank = [0, 1, 2, 3, 4, 5];
		let mut p = Places::new(&rank, 3);
		let mut r = Recent::new(&rank);
		// the lowest ranked goes first
		r.used(&[0, 5], 1);
		let m = r.exchange(&p, &[0, 5]);
		assert_eq!(m, [(5, 2)]);
		apply(&mut p, &m);
		// 1 was never used, then 0, whose use is older
		r.used(&[5, 3, 4], 1);
		let m = r.exchange(&p, &[5, 3, 4]);
		assert_eq!(m, [(3, 1), (4, 0)]);
		apply(&mut p, &m);
		// used twice: 5 stays though 3 and 4 are as late
		r.used(&[2], 1);
		let m = r.exchange(&p, &[2]);
		assert!(m == [(2, 1)] || m == [(2, 0)]);
	}

	#[test]
	fn a_call_does_not_take_its_own_experts_slots() {
		let rank = [0, 1, 2, 3, 4, 5];
		let p = Places::new(&rank, 2);
		let mut r = Recent::new(&rank);
		r.used(&[4, 5, 3, 1], 1);
		assert_eq!(r.exchange(&p, &[4, 5, 3, 1]), [(4, 0)]);
		let none = Places::new(&rank, 0);
		assert!(r.exchange(&none, &[0, 1]).is_empty());
	}

	#[test]
	fn uses_fade_with_the_positions() {
		let rank: Vec<u32> = (0..8).collect();
		let mut p = Places::new(&rank, 4);
		let mut r = Recent::new(&rank);
		for _ in 0..3 {
			r.used(&[3], 1);
		}
		r.used(&[0, 1, 2], 1);
		assert!(!r.least(&p, 3).contains(&3));
		// a hundred positions on one late use is worth more than three old ones
		r.piece(&[(0, 100), (1, 99), (2, 98)], 100);
		assert_eq!(r.least(&p, 1), [3]);
		assert_eq!(r.sorted(&p), [3, 2, 1, 0]);
		// an empty slot comes before all
		p.evict(0);
		assert_eq!(r.sorted(&p), [0, 3, 2, 1]);
		// the numbers stay finite
		for _ in 0..40 {
			r.piece(&[(1, 4096)], 4096);
		}
		for u in [&r.lately, &r.long] {
			assert!(u.score.iter().all(|s| s.is_finite()) && u.now.is_finite());
		}
		assert_eq!(r.sorted(&p)[3], 1);
		assert_eq!(r.least(&p, 9).len(), 4);
	}

	#[test]
	fn a_prompt_likely_uses_what_was_used_often() {
		let rank: Vec<u32> = (0..4).collect();
		let mut r = Recent::new(&rank);
		assert!(r.likely(0) > r.likely(1));
		// 2 ten times, then 3 once, both long ago
		for _ in 0..10 {
			r.used(&[2], 1);
		}
		r.used(&[3], 1);
		r.used(&[], 1000);
		assert!(r.likely(2) > r.likely(3) && r.likely(3) > r.likely(0));
	}

	#[test]
	fn a_prefill_gets_slots_for_what_is_missing() {
		// three layers of 4, the last one not part of the prefill
		let v = [0, 1, 2, 4, 5, 6, 8, 3, 7, 9, 10, 11];
		let p = Places::new(&v, 7);
		let r = Recent::new(&v);
		// 1 is missing in each of the two, and the last layer's goes first
		assert_eq!(r.lend(&p, 4, 2, 1), [6]);
		// two sets of 1 take one of a layer's, so it has to be 2 and then 3
		assert_eq!(r.lend(&p, 4, 2, 2), [6, 5, 4, 3, 2, 1]);
		// enough of the last layer's: none of the others' is taken
		let v = [0, 1, 2, 8, 4, 9, 5, 6, 3, 7, 10, 11];
		let p = Places::new(&v, 8);
		assert_eq!(Recent::new(&v).lend(&p, 4, 2, 2), [5, 3]);
		// too few slots for a layer's 4 experts twice: all there are
		let v = [0, 1, 2, 4, 5, 6, 8, 3, 7, 9, 10, 11];
		let few = Places::new(&v, 3);
		assert_eq!(Recent::new(&v).lend(&few, 4, 2, 2), [2, 1]);
		let all: Vec<u32> = (0..12).collect();
		let r = Recent::new(&all);
		for slots in [12, 0] {
			let p = Places::new(&all, slots);
			assert!(r.lend(&p, 4, 3, 2).is_empty());
		}
	}
}
