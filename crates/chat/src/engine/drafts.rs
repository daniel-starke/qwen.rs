//! Speculative decoding: calls that can be taken back in part, and the MTP
//! layer's drafts.
//!
//! [`Engine::verify`] feeds the sampled token and guesses at what follows it, and
//! [`Engine::commit`] keeps those that were right. The call leaves what going
//! back needs on the card, so that it costs a small job there and no copy.
//!
//! The MTP layer's keys and values are one position behind the model's
//! ([`crate::pending`]) until the next token is known.
//! [`Engine::drafts`] catches up and goes on alone from its own streams; the
//! keys and values of that are overwritten later, like those of a guess that
//! was wrong.

use super::*;
use crate::pending::{Back, Tried, Undoable};

/// What calls of Qwen4's engine cost while nothing was measured.
const COSTS: Costs = Costs {
	call: 7.7,
	each: 1.7,
	draft: 1.0,
	drafts: 0.0,
	most: FEW,
	beyond: [0.0, 1.0],
};

/// The entry of [`Layers::set_pos`] for the MTP layer.
const SLOT: usize = crate::layers::SLOTS - 1;
/// Rows of `io` the MTP layer computes, the last one always at the end: behind
/// those of a call, which must stay.
const END: usize = 2 * FEW;
/// Tokens below this one are 99.9 % of source code, and the output head is most
/// of a draft's time.
pub(crate) const FREQUENT: usize = 98304;
/// The first token of the last part of the vocabulary, which has the control
/// tokens: a multiple of the 32 rows a workgroup takes.
pub(crate) const CONTROL: usize = 248032;
/// Positions after a token between the two for which drafts may be any token.
pub(crate) const WIDE: usize = 256;

/// The streams are rows of `io.x`; a call taken back restores the n-gram
/// context from before it.
impl Undoable for Engine {
	type State = Ctx;

	fn back(&mut self) -> &mut Back<Ctx> {
		&mut self.back
	}

	fn has_mtp(&self) -> bool {
		self.layers.drafts() && self.plan.drafts
	}

	fn embed_next(&self, ids: impl Iterator<Item = u32>, pos: usize) {
		self.emb
			.write(ids, pos, self.next.slice(FEW * self.w.dims.w * 2));
	}

	fn run_keys(&mut self, row: usize, pos: usize, n: usize) -> Result<(), String> {
		self.layers.set_pos(SLOT, pos, n)?;
		self.saved.touch(pos, n);
		self.run(Key::Keys(row, n))
	}

	fn run_undo(&mut self, n: usize) -> Result<(), String> {
		self.run(Key::Undo(n))
	}

	fn kept(&mut self, t: Tried<Ctx>, n: usize) {
		self.pos = t.pos + n;
		self.ctx = t.state;
		t.ids[..n].iter().for_each(|&t| {
			self.ctx.push(t, EOS);
		});
	}
}

impl Engine {
	/// Positions of [`Engine::verify`] at most.
	pub fn spec_k(&self) -> usize {
		FEW
	}

	/// The time of a [`Engine::verify`] of 1, 2, ... positions with the drafts for
	/// it, in ms.
	pub fn step_costs(&self) -> Vec<f32> {
		self.meter.costs()
	}

	/// A meter that knows nothing yet.
	pub(super) fn meter() -> Meter {
		Meter::new(COSTS)
	}

	/// The sampler's noise, for drafts that follow it.
	pub fn set_coupling(&mut self, c: Option<sampler::Coupling>) {
		self.coupling = c;
	}

	/// Feed `ids`, up to [`Engine::spec_k`]; the logits after each of them.
	/// [`Engine::commit`] says how many stay; without it all do.
	pub fn verify(&mut self, ids: &[u32]) -> Result<&[f32], String> {
		let (pos, ctx, t) = (self.pos, self.ctx, Instant::now());
		self.few(ids, Logits::All, ids.len() > 1)?;
		self.meter.add(ids.len(), 1e3 * t.elapsed().as_secs_f64());
		self.tried(ids, pos, ctx);
		Ok(self.logits_of(ids.len()))
	}

	/// Keep the first `n` positions of the last [`Engine::verify`].
	pub fn commit(&mut self, n: usize) -> Result<(), String> {
		self.keep(n)
	}

	/// Guesses at what follows `next`, the token after the last position and not
	/// fed yet: as many as are worth their time, up to [`Engine::spec_k`] less 1.
	/// None without an MTP layer.
	pub fn drafts(&mut self, next: u32) -> Result<Vec<u32>, String> {
		self.known(&[next])?;
		self.back.tried = None;
		// the call that follows feeds `next` and the drafts: their n-gram rows
		// are read while the card drafts
		self.ahead.clear();
		let mut c = self.ctx;
		self.read_ahead(&mut c, next)?;
		let room = self.context().saturating_sub(self.pos + 1);
		let most = most().min(FEW - 1).min(room);
		let Some(p) = self.back.pend.clone().filter(|p| !p.fed && most > 0) else {
			return Ok(Vec::new());
		};
		self.embed_next(p.next.iter().copied().chain([next]), p.pos + 1);
		self.saved.touch(p.pos, p.n + most);
		let wide = self.wide();
		let (least, costs) = (least(), self.meter.costs());
		let (mut out, mut ps, mut all) = (Vec::new(), Vec::new(), 1f32);
		let mut at = (p.pos, p.n, p.row);
		loop {
			let (pos, n, row) = at;
			self.layers.set_pos(SLOT, pos, n)?;
			self.open()?;
			self.run(Key::Draft(row, n, Layers::sparse(pos + n), wide))?;
			self.extra
				.extend_from_slice(self.layers.seen(self.w.dims.nl, n));
			// (the token drafted is the second after the row's position)
			let (t, prob) = self.pick((pos + n + 1) as u64);
			all *= SURE * prob;
			if all < least {
				break;
			}
			out.push(t);
			ps.push(all);
			self.read_ahead(&mut c, t)?;
			if out.len() == most || !mtp_may_grow(&ps, &costs, most - out.len(), SURE) {
				break;
			}
			self.embed_next([t].into_iter(), pos + n + 1);
			at = (pos + n, 1, END - 1);
		}
		if let Some(p) = &mut self.back.pend {
			p.fed = true;
		}
		out.truncate(mtp_keep(&ps, &costs));
		Ok(out)
	}

	/// The token to draft at position `pos` from the logits, and the probability
	/// of the most likely one.
	fn pick(&self, pos: u64) -> (u32, f32) {
		let l = &self.guess.slice::<f32>(self.vocab())[..];
		// (the rest is minus infinity unless drafts may be any token)
		let (t, z) = match self.was_wide {
			true => top(l, std::slice::from_ref(&(0..l.len()))),
			false => top(l, &[0..FREQUENT, CONTROL..l.len()]),
		};
		let t = match self.coupling.filter(|c| c.params.temperature > 0.0) {
			Some(c) => c.pick(l, pos).0,
			None => t,
		};
		(t, 1.0 / z)
	}

	/// Whether drafts may be any token, and not only the frequent ones: for a
	/// while after the text had another.
	fn wide(&mut self) -> bool {
		let wide = self
			.rare
			.is_some_and(|p| p <= self.pos && self.pos - p < WIDE);
		if !wide && self.was_wide {
			// nothing writes these then
			self.guess.slice::<f32>(self.vocab())[FREQUENT..CONTROL].fill(f32::NEG_INFINITY);
		}
		self.was_wide = wide;
		wide
	}

	/// Notes where the text last had a token that is not a frequent one.
	pub(super) fn watch(&mut self, ids: &[u32]) {
		let rare = |&t: &u32| (FREQUENT..CONTROL).contains(&(t as usize));
		if let Some(i) = ids.iter().rposition(rare) {
			self.rare = Some(self.pos + i);
		}
	}

	pub(super) fn draft_job(&self, key: Key) -> Result<(Job, Kinds), String> {
		let (l, e) = (&self.layers, self.next.addr);
		let s = match key {
			Key::Undo(n) => l.undo(n),
			Key::Keys(row, n) => l.draft_keys(l.streams(row), e, n, SLOT),
			Key::Draft(row, n, sparse, wide) => {
				let c = Call {
					at: END - n,
					n,
					slot: SLOT,
					sparse,
					undo: false,
				};
				let table = self.w.experts.reach();
				let mut s = l.draft(l.streams(row), e, c, table);
				let y = self.guess.addr;
				s.extend(match wide {
					true => l.head(END - 1, 1, y),
					false => l.head_of(END - 1, &[0..FREQUENT, CONTROL..self.vocab()], y),
				});
				s
			}
			Key::Call(..) => unreachable!("not a draft's"),
		};
		Ok((l.record_few(&s)?, l.kinds(&s)))
	}
}

/// The index of the largest value of `l` in `parts` (ascending; the rest is
/// minus infinity), and the sum of e^(v - largest): only those are read.
pub(crate) fn top(l: &[f32], parts: &[std::ops::Range<usize>]) -> (u32, f32) {
	const BLOCK: usize = 1024;
	let most = |b: &[f32]| {
		let mut m = [f32::NEG_INFINITY; 16];
		for c in b.chunks(16) {
			m.iter_mut()
				.zip(c)
				.for_each(|(m, &v)| *m = if v > *m { v } else { *m });
		}
		m.into_iter().fold(f32::NEG_INFINITY, f32::max)
	};
	// the blocks of the parts: where each is, its largest value
	let blocks: Vec<(std::ops::Range<usize>, f32)> = parts
		.iter()
		.flat_map(|r| {
			(r.start..r.end).step_by(BLOCK).map(|at| {
				let b = at..(at + BLOCK).min(r.end);
				(b.clone(), most(&l[b]))
			})
		})
		.collect();
	let m = blocks.iter().map(|b| b.1).fold(f32::NEG_INFINITY, f32::max);
	// (what is e^-16 of the first adds nothing that matters)
	let near = |v: f32| v > m - 16.0;
	let z = blocks
		.iter()
		.filter(|b| near(b.1))
		.flat_map(|b| l[b.0.clone()].iter().filter(|&&v| near(v)))
		.map(|v| (v - m).exp())
		.sum();
	let i = blocks.iter().find(|b| b.1 == m).map_or(0, |b| {
		b.0.start + l[b.0.clone()].iter().position(|&v| v == m).unwrap_or(0)
	});
	(i as u32, z)
}

/// `QWEN_MTP_N`: drafts at most; 0: none.
pub(crate) fn most() -> usize {
	quant::knob::parse("QWEN_MTP_N").unwrap_or(FEW - 1)
}

/// `QWEN_MTP_PMIN`: the least probability of a draft and all before it. By
/// default only [`Meter::costs`] end a chain.
pub(crate) fn least() -> f32 {
	quant::knob::parse("QWEN_MTP_PMIN").unwrap_or(0.0)
}

/// How often a draft is right whose MTP layer gives it the probability 1: what it
/// says is that much too high, at every probability and place in a chain.
pub(crate) const SURE: f32 = 0.95;

/// Expected times, in ms.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Costs {
	/// of a call with nearly all its experts in VRAM, and a position's share of it. No position is
	/// taken to cost less
	pub call: f64,
	pub each: f64,
	/// of a draft and of what the host does for a position
	pub draft: f64,
	/// of all drafts for a call together, however many are kept
	pub drafts: f64,
	/// positions of a call at most
	pub most: usize,
	/// what a call of more than [`FEW`] positions, whose matrix kernels are others, takes longer while nothing
	/// was measured, and the part of `each` that each of those takes
	pub beyond: [f64; 2],
}

impl Costs {
	/// As how many positions a call of `n` counts on the line through the times of those of up to [`FEW`].
	fn on_line(&self, n: usize) -> f64 {
		let rest = n.saturating_sub(FEW);
		(n - rest) as f64 + self.beyond[1] * rest as f64
	}
}

/// What calls cost by their positions, a line through the times of the last ones.
/// A position more costs little while the experts are in VRAM, and nearly as
/// much as a call of its own when most are read from RAM.
pub(crate) struct Meter {
	of: Costs,
	/// sums over the calls of up to [`FEW`] positions: 1, positions, their square, ms, ms times positions
	sums: [f64; 5],
	/// over the longer ones: 1, ms beyond the line through the others, which grow with the keys that every
	/// position reads
	long: [f64; 2],
}

impl Meter {
	/// What a call still counts after another one.
	const KEEP: f64 = 0.98;

	pub fn new(of: Costs) -> Meter {
		Meter {
			of,
			sums: [0.0; 5],
			long: [0.0; 2],
		}
	}

	pub fn add(&mut self, n: usize, ms: f64) {
		let (a, b) = self.line();
		let (long, n) = (n > FEW, self.of.on_line(n));
		// (a stall says nothing about the next call)
		let ms = ms.min(3.0 * (a + b * n));
		self.long.iter_mut().for_each(|s| *s *= Self::KEEP);
		if long {
			self.long[0] += 1.0;
			self.long[1] += ms - (a + b * n);
			return;
		}
		let new = [1.0, n, n * n, ms, ms * n];
		for (s, v) in self.sums.iter_mut().zip(new) {
			*s = *s * Self::KEEP + v;
		}
	}

	fn line(&self) -> (f64, f64) {
		// Two calls of the sizes 1 and 2 as expected, but as much slower as the
		// others were, so that the line always has a slope. Larger ones would
		// outweigh what was measured.
		let mut s = self.sums;
		let slower = match s[0] > 0.0 {
			true => s[3] / (self.of.call * s[0] + self.of.each * s[1]),
			false => 1.0,
		};
		for n in [1.0, 2.0] {
			let ms = slower * (self.of.call + self.of.each * n);
			let one = [1.0, n, n * n, ms, ms * n];
			s.iter_mut().zip(one).for_each(|(s, v)| *s += v);
		}
		let [c, x, xx, y, xy] = s;
		let b = ((c * xy - x * y) / (c * xx - x * x)).max(self.of.each);
		(((y - b * x) / c).max(0.0), b)
	}

	/// What a call of more than [`FEW`] positions takes beyond the line: at first what is expected.
	fn beyond(&self) -> f64 {
		let ([n, ms], more) = (self.long, self.of.beyond[0]);
		((ms + 2.0 * more) / (n + 2.0)).max(0.0)
	}

	/// The time of a call of 1 to [`Costs::most`] positions with the drafts for it. A chain
	/// of drafts ends where its next one would lower the tokens a ms.
	pub fn costs(&self) -> Vec<f32> {
		let (a, b) = self.line();
		let (o, beyond) = (&self.of, self.beyond());
		let cost = |n: usize| {
			let more = if n > FEW { beyond } else { 0.0 };
			(a + more + b * o.on_line(n) + o.drafts + o.draft * n as f64) as f32
		};
		(1..=self.of.most).map(cost).collect()
	}
}

/// Of a chain with the probabilities `ps` (each that every draft up to it
/// is accepted), the number of drafts with the most expected tokens per
/// unit of step cost `c` (the first strict maximum).
pub fn mtp_keep(ps: &[f32], c: &[f32]) -> usize {
	let mut best = (0, 1.0 / c[0]);
	let mut e = 1f32;
	for (i, p) in ps.iter().enumerate() {
		e += p;
		let r = e / c[(i + 1).min(c.len() - 1)];
		if r > best.1 {
			best = (i + 1, r);
		}
	}
	best.0
}

/// False when no chain grown from `ps` by up to `room` drafts can change
/// [`mtp_keep`]'s choice: every further draft's probability is at most the
/// last one's times `qmax` (the bound of the drafts' acceptance estimate), so the
/// expected tokens of a longer prefix are bounded. Lets the chain stop
/// before running drafts the cost model would drop.
pub fn mtp_may_grow(ps: &[f32], c: &[f32], room: usize, qmax: f32) -> bool {
	let Some(&last) = ps.last() else {
		return room > 0;
	};
	let k = mtp_keep(ps, c);
	let best = (1.0 + ps[..k].iter().sum::<f32>()) / c[k.min(c.len() - 1)];
	let (mut e, mut q) = (1.0 + ps.iter().sum::<f32>(), last);
	for m in 1..=room {
		q *= qmax;
		e += q;
		// a margin over the rounding of `mtp_keep`'s sums
		if e * 1.001 / c[(ps.len() + m).min(c.len() - 1)] > best {
			return true;
		}
	}
	false
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn longer_calls_have_costs_of_their_own() {
		let of = Costs {
			call: 17.5,
			each: 0.6,
			draft: 0.0,
			drafts: 2.5,
			most: 2 * FEW,
			beyond: [2.0, 0.2],
		};
		let mut m = Meter::new(of);
		// as expected; then a third slower, and longer calls more than that
		for (slower, more) in [(1.0, 2.0), (1.33, 6.0)] {
			let ms = |n: usize| {
				let more = if n > FEW { more } else { 0.0 };
				slower * (of.call + of.each * of.on_line(n)) + more
			};
			let sizes = (0..400).map(|i| i * 5 % 16 + 1);
			sizes.for_each(|n| m.add(n, ms(n)));
			let c = m.costs();
			assert_eq!(c.len(), 16);
			for (i, c) in c.iter().enumerate() {
				let want = ms(i + 1) + of.drafts;
				assert!((*c as f64 - want).abs() < 0.3, "{}: {c} {want}", i + 1);
			}
		}
	}

	#[test]
	fn costs_follow_the_calls() {
		let mut m = Meter::new(COSTS);
		let close = |m: &Meter, call: f64, each: f64| {
			let (a, b) = m.line();
			assert!((a - call).abs() < 0.1 * (call + each) && (b - each).abs() < 0.1 * each);
		};
		close(&m, COSTS.call, COSTS.each);
		// experts in RAM: positions share next to nothing
		for i in 0..300 {
			let n = i % 3 + 1;
			m.add(n, 1.0 + 24.0 * n as f64);
		}
		close(&m, 1.0, 24.0);
		m.add(1, 1e6);
		assert!(m.line().0 + m.line().1 < 40.0);
		// calls of one size only: the slope falls back to what is expected
		for _ in 0..1000 {
			m.add(1, 11.0);
		}
		let (a, b) = m.line();
		assert!((a + b - 11.0).abs() < 0.5 && (COSTS.each..3.0).contains(&b));
	}

	// (`top` takes a list of parts; one range is the whole row)
	#[allow(clippy::single_range_in_vec_init)]
	#[test]
	fn the_most_likely_token_and_its_share() {
		let mut l: Vec<f32> = (0..5000).map(|i| ((i * 37) % 101) as f32 * 0.05).collect();
		l[3217] = 9.0;
		l[17] = 8.5;
		let (i, z) = top(&l, &[0..l.len()]);
		let all: f32 = l.iter().map(|v| (v - 9.0).exp()).sum();
		assert_eq!(i, 3217);
		assert!((z / all - 1.0).abs() < 1e-4, "{z} {all}");
		// nothing but one part is there
		l[..4096].fill(f32::NEG_INFINITY);
		assert!(top(&l, &[0..l.len()]).0 >= 4096);
		// parts: the same as the whole row when the rest is minus infinity
		let mut l: Vec<f32> = (0..5000).map(|i| ((i * 53) % 97) as f32 * 0.1).collect();
		l[1000..4000].fill(f32::NEG_INFINITY);
		let whole = top(&l, &[0..l.len()]);
		let some = top(&l, &[0..1000, 4000..5000]);
		assert_eq!(whole.0, some.0);
		assert_eq!(whole.1.to_bits(), some.1.to_bits());
	}
}
