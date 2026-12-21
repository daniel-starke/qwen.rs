//! Rounding by local search: codes of a matrix changed one at a time while that lowers a
//! quadratic error, from a given start.
//!
//! For `e = w - s q` of one row the error is `e P e^T + sum_t v_t (e x_t)^2 + 2 e b`: `P` is shared
//! by all rows, the samples `x` have weights `v` of the row's own, `b` is an error from elsewhere that
//! this matrix can make up for. Rows are independent, and the effect of
//! a change is known from sums that only an accepted one has to update. Every row draws from
//! a seed of its own, so the result does not depend on the threads.

use crate::la;
use quant::parallel::par_for;

/// splitmix64
pub struct Rng(pub u64);

impl Rng {
	pub fn draw(&mut self) -> u64 {
		self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
		z ^ (z >> 31)
	}

	pub fn below(&mut self, n: usize) -> usize {
		(((self.draw() >> 32) * n as u64) >> 32) as usize
	}

	pub fn shuffle(&mut self, v: &mut [u32]) {
		for i in (1..v.len()).rev() {
			v.swap(i, self.below(i + 1));
		}
	}
}

/// The samples of one row's error: `x` `[k][t]` and the rows' weights `v` `[n][t]`.
pub struct Own<'a> {
	pub x: &'a [f32],
	pub v: &'a [f32],
}

struct Ptr<T>(*mut T);
// SAFETY: every use hands disjoint ranges to the tasks.
unsafe impl<T> Sync for Ptr<T> {}

impl<T> Ptr<T> {
	/// # Safety
	/// `at..at + n` must be inside the allocation and no other task's.
	#[allow(clippy::mut_from_ref)]
	unsafe fn part(&self, at: usize, n: usize) -> &mut [T] {
		std::slice::from_raw_parts_mut(self.0.add(at), n)
	}
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
	y.iter_mut().zip(x).for_each(|(y, x)| *y = x.mul_add(a, *y));
}

/// `sum a b`.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
	let mut s = [0f32; 32];
	let (ca, cb) = (a.chunks_exact(32), b.chunks_exact(32));
	let rest: f32 = ca
		.remainder()
		.iter()
		.zip(cb.remainder())
		.map(|(a, b)| a * b)
		.sum();
	for (a, b) in ca.zip(cb) {
		for i in 0..32 {
			s[i] = a[i].mul_add(b[i], s[i]);
		}
	}
	s.iter().sum::<f32>() + rest
}

/// Improve the codes `q` `[n][k]` in `lo..=hi` of `w` with the row scales `s` in `sweeps` passes over
/// all weights; `p` `[k][k]`, `b` `[n][k]`.
#[allow(clippy::too_many_arguments)]
pub fn search(
	w: &[f32],
	q: &mut [i8],
	s: &[f32],
	(lo, hi): (i8, i8),
	p: &[f32],
	own: Option<Own>,
	b: Option<&[f32]>,
	(sweeps, seed): (usize, u64),
) -> Result<(), String> {
	if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
		return Err("the search needs AVX2 and FMA".into());
	}
	let n = s.len();
	let k = w.len() / n;
	assert!(q.len() == w.len() && p.len() == k * k);
	let pq = Ptr(q.as_mut_ptr());
	let own = own.as_ref();
	par_for(n, |r| {
		let pq = &pq;
		// SAFETY: task r owns row r; the features are checked above
		unsafe {
			row(
				&w[r * k..][..k],
				pq.part(r * k, k),
				s[r],
				r,
				(lo, hi),
				p,
				own,
				b.map(|b| &b[r * k..][..k]),
				(sweeps, seed),
			)
		}
	});
	Ok(())
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn row(
	w: &[f32],
	q: &mut [i8],
	s: f32,
	r: usize,
	(lo, hi): (i8, i8),
	p: &[f32],
	own: Option<&Own>,
	b: Option<&[f32]>,
	(sweeps, seed): (usize, u64),
) {
	let k = w.len();
	let t = own.map_or(0, |x| x.x.len() / k);
	let v = own.map_or(&[][..], |x| &x.v[r * t..][..t]);
	let xi = |i: usize| own.map_or(&[][..], |x| &x.x[i * t..][..t]);
	// the curvature of every weight's error
	let diag: Vec<f32> = (0..k)
		.map(|i| p[i * k + i] + xi(i).iter().zip(v).map(|(x, v)| x * x * v).sum::<f32>())
		.collect();
	let mut rng = Rng(seed ^ (r as u64 + 1).wrapping_mul(0x9e6c_63d0_876a_3f6b));
	let mut order: Vec<u32> = (0..k as u32).collect();
	// `z = e P`, `y = v (e x)`
	let (mut z, mut y) = (vec![0f32; k], vec![0f32; t]);
	let product = |e: &[f32], z: &mut [f32], y: &mut [f32]| {
		z.fill(0.0);
		y.fill(0.0);
		for (i, &e) in e.iter().enumerate() {
			axpy(z, e, &p[i * k..][..k]);
			axpy(y, e, xi(i));
		}
		y.iter_mut().zip(v).for_each(|(y, v)| *y *= v);
	};
	let mut vx = vec![0f32; t];
	for _ in 0..sweeps {
		let e: Vec<f32> = w.iter().zip(&*q).map(|(w, &q)| w - q as f32 * s).collect();
		product(&e, &mut z, &mut y);
		if let Some(b) = b {
			axpy(&mut z, 1.0, b);
		}
		rng.shuffle(&mut order);
		for &i in &order {
			let i = i as usize;
			let g = z[i] + dot(&y, xi(i));
			let d = if g > 0.0 { 1i8 } else { -1 };
			let to = q[i] + d;
			if to < lo || to > hi {
				continue;
			}
			let h = d as f32 * s;
			if h * h * diag[i] - 2.0 * h * g >= 0.0 {
				continue;
			}
			q[i] = to;
			axpy(&mut z, -h, &p[i * k..][..k]);
			if t > 0 {
				vx.iter_mut()
					.zip(xi(i))
					.zip(v)
					.for_each(|((o, x), v)| *o = x * v);
				axpy(&mut y, -h, &vx);
			}
		}
	}
}

/// `x^T diag(c) x` of the rows `x` `[..][k]`, with `ridge` of its mean diagonal added to the diagonal.
pub fn gram(x: &[f32], k: usize, c: &[f32], ridge: f32) -> Vec<f32> {
	let mut x = x.to_vec();
	for (x, c) in x.chunks_exact_mut(k).zip(c) {
		let c = c.sqrt();
		x.iter_mut().for_each(|x| *x *= c);
	}
	let s = c.len();
	let t = la::transpose(&x, s, k);
	let mut h = la::linear(&t, k, s, &t, k);
	let d = (0..k).map(|i| h[i * (k + 1)]).sum::<f32>() / k as f32 * ridge;
	(0..k).for_each(|i| h[i * (k + 1)] += d);
	h
}

#[cfg(test)]
mod tests {
	use super::*;

	fn rnd(n: usize, seed: u64) -> Vec<f32> {
		let mut r = Rng(seed);
		(0..n)
			.map(|_| (r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
			.collect()
	}

	/// The shared matrix and the samples say the same error.
	#[test]
	fn both_forms_lower_the_error() {
		let (n, k, s) = (6, 32, 50);
		let (w, x) = (rnd(n * k, 1), rnd(s * k, 2));
		let c: Vec<f32> = rnd(s, 3).iter().map(|v| v + 0.6).collect();
		let h = gram(&x, k, &c, 0.0);
		let error = |q: &[i8], sc: &[f32]| {
			let e: Vec<f32> = (0..n * k).map(|i| w[i] - q[i] as f32 * sc[i / k]).collect();
			let y = la::linear(&x, s, k, &e, n);
			y.iter()
				.enumerate()
				.map(|(i, v)| v * v * c[i / n])
				.sum::<f32>()
		};
		let sc0 = vec![0.5 / 4.0; n];
		let q0: Vec<i8> = w.iter().map(|w| (w * 8.0).round() as i8).collect();
		let before = error(&q0, &sc0);
		let (xt, v) = (la::transpose(&x, s, k), c.repeat(n));
		for shared in [true, false] {
			let run = || {
				let mut q = q0.clone();
				let own = Own { x: &xt, v: &v };
				let zero = vec![0f32; k * k];
				let (p, own) = if shared {
					(&h, None)
				} else {
					(&zero, Some(own))
				};
				search(&w, &mut q, &sc0, (-4, 4), p, own, None, (12, 7)).unwrap();
				q
			};
			let q = run();
			assert!(run() == q);
			let after = error(&q, &sc0);
			assert!(after < 0.8 * before, "{before} {after}");
			// no single step is left that lowers the error
			for i in 0..n * k {
				for d in [-1, 1] {
					let mut q = q.clone();
					q[i] += d;
					assert!(q[i].abs() > 4 || error(&q, &sc0) > after * 0.9999);
				}
			}
		}
	}
}
