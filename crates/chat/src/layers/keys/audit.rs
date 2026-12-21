//! What an attention layer's last call chose and summed, computed again on the
//! host in f64: a check at depths that no reference point reaches.

use cardbuild::flash::refm::{DA, EPS, ID, IH};
use cardbuild::half::f16_to_f32;

use super::*;

/// How far the card is from the host.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Audit {
	pub queries: usize,
	/// steps between the int8 codes of a query, or of a key the call completed,
	/// and the host's, at most
	pub codes: i32,
	/// blocks chosen that the host does not choose
	pub other: usize,
	/// how far the score of such a block is from the 512th best, at most,
	/// relative to that
	pub tie: f64,
	/// error of the attention's results over the blocks chosen, relative to them
	pub error: f64,
}

/// The codes of one vector and the value of a step: normalized, weighted,
/// rotated to the coordinates `p`.
fn codes(x: &[f64], w: &[f32], p: [u32; 3]) -> (Vec<i32>, f64) {
	let r = (x.iter().map(|v| v * v).sum::<f64>() / ID as f64 + EPS as f64).sqrt();
	let mut x: Vec<f64> = x.iter().zip(w).map(|(x, w)| x / r * *w as f64).collect();
	let half = RD / 2;
	for j in 0..half {
		let (s, c) = (p[j % 3] as f64 * 1e7f64.powf(-(j as f64) / half as f64)).sin_cos();
		let (a, b) = (x[j], x[j + half]);
		(x[j], x[j + half]) = (a * c - b * s, a * s + b * c);
	}
	let step = x.iter().fold(1e-20, |m: f64, v| m.max(v.abs())) / 127.0;
	let c = x.iter().map(|v| (v / step).round_ties_even() as i32);
	(c.collect(), step)
}

impl Layers {
	/// Checks the last call of layer `l`, the `n` positions from `pos` on, at
	/// its `rows`. No other attention layer may have run since. `norms`: the weights of the
	/// indexer's norms, of the queries and of the keys.
	pub fn audit(
		&self,
		l: usize,
		(pos, n): (usize, usize),
		rows: &[usize],
		norms: [&[f32]; 2],
	) -> Result<Audit, String> {
		let Mixer::Attn { kv, .. } = &self.layers[l].mixer else {
			return Err(format!("layer {l} has no attention"));
		};
		let (ks, card, wide) = (&self.keys, &self.card, self.dims.out());
		let mut r = Audit {
			queries: rows.len(),
			..Default::default()
		};
		let mut apart = |a: &[i8], b: &[i32]| {
			let d = a.iter().zip(b).map(|(a, b)| (*a as i32 - b).abs());
			r.codes = r.codes.max(d.max().unwrap_or(0));
		};
		// (the third part of `side`: `Layers::routes`)
		let part = (CHUNK + TILE) * HKV * DA;
		let side: Vec<f32> = card.download(self.w.side, 2 * part + n * (IH + 1) * ID)?;
		let x = |t: usize, h: usize| {
			let r = &side[2 * part + (t * (IH + 1) + h) * ID..][..ID];
			r.iter().map(|&v| v as f64)
		};
		let nb = (pos + n) / IBLK;
		let keys: Vec<i8> = card.download(kv.codes, nb * ID)?;
		let steps: Vec<f32> = card.download(kv.scales, nb)?;
		for b in pos.div_ceil(IBLK)..nb {
			let mut k = vec![0f64; ID];
			for j in 0..IBLK {
				let x = x(b * IBLK + j - pos, IH);
				k.iter_mut().zip(x).for_each(|(k, x)| *k += x / IBLK as f64);
			}
			apart(
				&keys[b * ID..][..ID],
				&codes(&k, norms[1], mrope(&self.images, b * IBLK)).0,
			);
		}
		let sel: Vec<u32> = card.download(ks.sel, n * ITOP)?;
		let heads: Vec<u16> = card.download(self.w.heads, n * wide)?;
		let out: Vec<f32> = card.download(self.w.out, n * wide)?;
		let own: Vec<u16>;
		let kv16 = match &kv.far {
			Some(b) => &*b.slice::<u16>(b.size as usize / 2),
			None => {
				own = card.download(kv.near, kv.near.size as usize / 2)?;
				&own[..]
			}
		};
		let row = |of: usize, p: usize, g: usize| {
			let at = (of * ks.blocks * IBLK + p) * HKV * DA + g * DA;
			kv16[at..][..DA].iter().map(|&v| f16_to_f32(v) as f64)
		};
		let (mut err, mut sum) = (0.0, 0.0);
		for &t in rows {
			let p = pos + t;
			let all = (p + 1) / IBLK;
			let mut q = Vec::new();
			for h in 0..IH {
				q.push(codes(
					&x(t, h).collect::<Vec<_>>(),
					norms[0],
					mrope(&self.images, p),
				));
			}
			let chosen: Vec<u32> = match all > ITOP {
				true => sel[t * ITOP..][..ITOP].to_vec(),
				false => (0..all as u32).collect(),
			};
			if all > ITOP {
				let score = |b: usize| {
					let k = &keys[b * ID..][..ID];
					let of = |(c, s): &(Vec<i32>, f64)| {
						let d: i32 = c.iter().zip(k).map(|(a, b)| a * *b as i32).sum();
						d.max(0) as f64 * s
					};
					q.iter().map(of).sum::<f64>() * steps[b] as f64
				};
				let scores: Vec<f64> = (0..all).map(score).collect();
				let mut best = scores.clone();
				best.select_nth_unstable_by(ITOP - 1, |a, b| b.total_cmp(a));
				let limit = best[ITOP - 1];
				if !chosen.is_sorted_by(|a, b| a < b) || chosen[ITOP - 1] as usize >= all {
					return Err(format!("position {p}: not {ITOP} blocks in order"));
				}
				for &b in &chosen {
					if scores[b as usize] < limit {
						r.other += 1;
						r.tie = r.tie.max(1.0 - scores[b as usize] / limit);
					}
				}
			}
			let seen: Vec<usize> = chosen
				.iter()
				.flat_map(|&b| b as usize * IBLK..(b as usize + 1) * IBLK)
				.chain(all * IBLK..=p)
				.collect();
			for h in 0..wide / DA {
				let g = h / (wide / DA / HKV);
				let q = &heads[t * wide + h * DA..][..DA];
				let q: Vec<f64> = q.iter().map(|&v| f16_to_f32(v) as f64).collect();
				let s: Vec<f64> = seen
					.iter()
					.map(|&p| row(0, p, g).zip(&q).map(|(a, b)| a * b).sum())
					.collect();
				let m = s.iter().fold(f64::MIN, |m, &v| m.max(v));
				let z: f64 = s.iter().map(|v| (v - m).exp()).sum();
				let mut y = vec![0f64; DA];
				for (&p, s) in seen.iter().zip(&s) {
					let w = (s - m).exp() / z;
					y.iter_mut()
						.zip(row(1, p, g))
						.for_each(|(y, v)| *y += w * v);
				}
				for (a, b) in out[t * wide + h * DA..][..DA].iter().zip(&y) {
					err += (*a as f64 - b).powi(2);
					sum += b * b;
				}
			}
		}
		r.error = (err / sum).sqrt();
		Ok(r)
	}
}

impl std::fmt::Display for Audit {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		write!(
			f,
			"{} queries: codes within {}, {} other blocks (scores within {:.1e}), attention within {:.1e}",
			self.queries, self.codes, self.other, self.tie, self.error
		)
	}
}
