//! Dense matrices in the trellis code, by the card from their weights to the packed codes, chain by
//! chain ([`Steps::chain`]): what [`crate::qwen4::weights::coded`] does with [`Steps::trellis`],
//! several times as fast. The search is the same, but its sums are rounded differently, so some codes
//! are others that cost as much.

use crate::gpu::{At, Chains, El, Gpu, Steps};
use crate::qwen4::trellis as tr;
use crate::qwen4::weights::Coded;

/// Whether the kernels take rows of `k` weights: their chains are whole blocks of [`tr::STEP`].
pub fn takes(k: usize) -> bool {
	k.is_multiple_of(tr::COLUMNS * tr::STEP)
}

impl Gpu {
	/// `w` `[..][k]` (its rows transformed with `rot`) in the trellis code, with `fine` in both codes;
	/// `m` `[k][k]` and `d` `[k]`: the feedback.
	pub fn coded(
		&mut self,
		w: &[f32],
		k: usize,
		rot: bool,
		[m, d]: [At; 2],
		fine: bool,
	) -> Result<Coded, String> {
		assert!(takes(k));
		// whole groups, as many as the card takes at once
		let block = 16 * tr::span(k);
		let most = ((96 << 20) / (k * block)).max(1) * block;
		let mut out = Coded {
			n: w.len() / k,
			k,
			rot,
			q: Vec::with_capacity(w.len() / 2),
			s: Vec::new(),
			q2: Vec::new(),
			s2: Vec::new(),
		};
		let mark = self.mark();
		let order: Vec<u32> = tr::order(k).iter().map(|&c| c as u32).collect();
		let order = self.put(&order)?;
		for w in w.chunks(most * k) {
			let start = self.mark();
			let n = w.len() / k;
			// (the product takes whole blocks of rows)
			let all = n.next_multiple_of(16);
			let (wa, e) = (self.put(w)?, self.alloc(all * k)?);
			let mut s = Steps::default();
			if rot {
				s.hadamard(wa, wa, n, k, false).then();
			}
			s.el(
				El::Permute,
				[Some(wa), Some(order), Some(e), None],
				[n, k],
				[0, 0],
			);
			let rest = [None, None, Some(e.plus(n * k)), None];
			s.el(El::Zero, rest, [all - n, k], [0, 0]);
			// (the weights are in `e` from here on)
			let (codes, packed) = (wa, wa.plus(n * k / 2));
			let mut j = Chains {
				n: all,
				k,
				s: self.alloc(n)?,
				m,
				d,
				t: self.alloc(all * k / tr::COLUMNS)?,
				c: codes,
				e,
				rows: Vec::new(),
			};
			let groups = tr::groups_dense(n, k);
			for cr in 1..=tr::span(k) {
				let of: Vec<_> = groups.iter().filter(|g| g.len() == cr).collect();
				if of.is_empty() {
					continue;
				}
				let rows = of.iter().flat_map(|g| g.iter().rev().map(|&r| r as u32));
				let rows = self.put(&rows.collect::<Vec<_>>())?;
				j.rows.push((rows, of.len(), cr));
			}
			// the second code is one of the errors that the first one leaves
			for second in [false, true].into_iter().take(1 + fine as usize) {
				s.then().fit(e, j.s, [n, k], fine && !second);
				(0..tr::COLUMNS).for_each(|c| _ = s.chain(&j, c));
				let to = [Some(codes), None, Some(packed), None];
				s.then().el(El::Nibbles, to, [n, k / 8], [0, 0]);
				self.run(&s)?;
				s = Steps::default();
				let (q, v): (&mut Vec<u8>, Vec<f32>) = match second {
					false => (&mut out.q, self.download(j.s, n)?),
					true => (&mut out.q2, self.download(j.s, n)?),
				};
				let at = q.len();
				q.resize(at + n * k / 2, 0);
				self.download_to(packed, &mut q[at..])?;
				match second {
					false => out.s.extend(v),
					true => {
						let first = &out.s[out.s2.len()..];
						let by: Vec<f32> = v.iter().zip(first).map(|(a, b)| a / b).collect();
						out.s2.extend(by);
					}
				}
			}
			self.reset(&start);
		}
		self.reset(&mark);
		Ok(out)
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::la;
	use crate::qwen4::trellis::Feedback;
	use crate::qwen4::weights::{Cores, Solve};
	use crate::search::Rng;

	fn random(r: &mut Rng, n: usize, by: f32) -> Vec<f32> {
		let mut one = || (r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
		(0..n).map(|_| (one() + one() + one()) * by).collect()
	}

	/// Matrices by the card and by the cores: the same scales, the same error of what they make of
	/// their inputs, and nearly the same feedback.
	#[test]
	fn chains_are_as_good_as_the_cores() {
		let Ok(mut g) = Gpu::new() else {
			eprintln!("no card: skipped");
			return;
		};
		let mut r = Rng(5);
		// groups of 8 rows, of 4 (whole and cut short), of 1; a row of several blocks of rows
		for (n, k) in [(256, 1024), (200, 2048), (72, 6656), (40, 512)] {
			let x = random(&mut r, 2 * k * k, 1.0);
			// inputs whose neighbours are alike
			let x: Vec<f32> = (0..x.len()).map(|i| x[i] + 0.8 * x[i ^ 1]).collect();
			let w = random(&mut r, n * k, 0.2);
			let y = la::linear(&x, 2 * k, k, &w, n);
			let h = Solve::moments(&mut g, &x, k, true).unwrap();
			let f = Feedback::new(&h, k, 0.02, true).unwrap();
			let mark = g.mark();
			let ha = g.put(&h).unwrap();
			let at = g.feedback(ha, k, &[0.02]).unwrap();
			let (m, d): (Vec<f32>, Vec<f32>) = (
				g.download(at[0], k * k).unwrap(),
				g.download(at[1], k).unwrap(),
			);
			let off = |a: &[f32], b: &[f32]| {
				let e = a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2));
				(e.sum::<f64>() / b.iter().map(|&b| (b as f64).powi(2)).sum::<f64>()).sqrt()
			};
			assert!(off(&m, &f.m) < 1e-3 && off(&d, &f.d) < 1e-3, "{k}");
			for fine in [false, true] {
				let a = g.coded(&w, k, true, at, fine).unwrap();
				let b = Cores.trellis(w.clone(), k, true, &f, fine).unwrap();
				let same = a.s.iter().zip(&b.s);
				let same = same.filter(|(a, b)| (*a / *b - 1.0).abs() < 1e-4).count();
				assert!(same * 100 >= n * 99, "{n} x {k}: {same} scales");
				let e = [a, b].map(|c| off(&la::linear(&x, 2 * k, k, &c.float(), n), &y));
				eprintln!("{n} x {k}, fine {fine}: card {} cores {}", e[0], e[1]);
				assert!((e[0] / e[1] - 1.0).abs() < 0.02, "{e:?}");
			}
			g.reset(&mark);
		}
	}

	/// Moments that no small ridge makes positive are refused, those that a larger one does are not.
	#[test]
	fn moments_that_are_not_positive() {
		let Ok(mut g) = Gpu::new() else {
			eprintln!("no card: skipped");
			return;
		};
		let k = 512;
		let mut h = vec![0f32; k * k];
		(0..k).for_each(|i| h[i * (k + 1)] = if i == 300 { -0.05 } else { 1.0 });
		let h = g.put(&h).unwrap();
		assert!(g.feedback(h, k, &[0.02]).is_err());
		let [_, d] = g.feedback(h, k, &[0.02, 0.08]).unwrap();
		let d: Vec<f32> = g.download(d, k).unwrap();
		assert!(d.iter().all(|d| *d > 0.0));
	}
}
