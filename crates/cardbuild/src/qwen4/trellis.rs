//! A trellis code of 4 bits a weight for the routed experts and the dense matrices, after CPTC (arXiv
//! 2611.22019); written from the paper. The level function and the chain order
//! are `quant::trellis`'s; the kernels' decoder is `crates/chat/src/shaders/trellis.glsl`.
//!
//! A weight's level, -128 to 123, depends on a window of 12 bits: its own 4 and
//! the 8 that follow in its chain. A chain is one of the 32 byte columns of a
//! group of rows, every 32nd byte of one row after the other: a byte's low
//! half, its high half, the next byte of the chain. The last byte follows itself.
//! The kernels so load what follows 32 bytes as 32 bytes that start at a multiple
//! of 16, and all rows of a group but the last together.
//!
//! The groups, by an expert's stored rows ([`follow`]): four of gate and up, `r`
//! and `r + 16` of each, and 16 of down, `r` to `r + 240`. A chain should be
//! long, since its end costs about as much as 4 bits less for two weights.
//!
//! A dense matrix has groups of [`span`] rows, `r`, `r + 16` and so on ([`follow_dense`]).

/// Byte columns of a row, one chain each.
pub const COLUMNS: usize = 32;

pub use quant::trellis::{follow, level};

/// The scale of a row of this root mean square that suits the levels best.
pub fn scale(rms: f32) -> f32 {
	rms * 1.28 / 52.242
}

/// A scale for each row of `k` weights: the best of some from [`scale`]'s on, by the code's
/// error within its levels and what is cut off at their ends (few rows have weights that far
/// out, but those lose much).
pub fn scales(w: &[f32], k: usize) -> Vec<f32> {
	scales_by(w, k, tries(false))
}

/// [`scales`] of a first code that a second one follows. That one takes nearly all of the first
/// one's error, but not what is cut off.
pub fn scales_first(w: &[f32], k: usize) -> Vec<f32> {
	scales_by(w, k, tries(true))
}

/// The code's error in levels that [`scales`] count, and how many they try; `first`: those of
/// [`scales_first`].
pub fn tries(first: bool) -> (f32, usize) {
	match first {
		false => (3.1, 24),
		true => (3.1 * 0.076, 36),
	}
}

/// `error`: the code's error in levels; as many scales are tried, each a tenth larger.
fn scales_by(w: &[f32], k: usize, (error, tries): (f32, usize)) -> Vec<f32> {
	/// the last level
	const LAST: f32 = 123.0;
	let mut s = vec![0f32; w.len() / k];
	let p = s.as_mut_ptr() as usize;
	quant::par_for(s.len(), |r| {
		let w = &w[r * k..][..k];
		let rms = (w.iter().map(|v| v * v).sum::<f32>() / k as f32).sqrt();
		let (mut s, mut best) = (scale(rms).max(1e-20), (f32::MAX, 0.0));
		for _ in 0..tries {
			let cut = |v: &f32| (v.abs() - LAST * s).max(0.0).powi(2);
			let e = k as f32 * (error * s).powi(2) + w.iter().map(cut).sum::<f32>();
			if e < best.0 {
				best = (e, s);
			}
			s *= 1.1;
		}
		// SAFETY: a row is one task's
		unsafe { *(p as *mut f32).add(r) = best.1.max(1e-20) };
	});
	s
}

/// All levels, by window.
pub fn levels() -> &'static [i8; 4096] {
	static L: std::sync::OnceLock<[i8; 4096]> = std::sync::OnceLock::new();
	L.get_or_init(|| std::array::from_fn(|i| level(i as u32)))
}

/// The levels of an expert's packed codes: gate and up `[2 fe][w]`, then down
/// `[w][fe]`, in stored order.
pub fn decode(c: &[u8], fe: usize, w: usize) -> Vec<i8> {
	let (gu, dn) = c.split_at(fe * w);
	let mut out = Vec::with_capacity(2 * c.len());
	for (m, gu, k) in [(gu, true, w / 2), (dn, false, fe / 2)] {
		for (r, row) in m.chunks_exact(k).enumerate() {
			decode_row(m, row, follow(r, gu, fe), &mut out);
		}
	}
	out
}

/// Appends the levels of `row` of the codes `m`, which row `next` follows.
fn decode_row(m: &[u8], row: &[u8], next: Option<usize>, out: &mut Vec<i8>) {
	let (l, k) = (levels(), row.len());
	let next = next.map(|r| &m[r * k..][..COLUMNS]);
	for (i, &b) in row.iter().enumerate() {
		let n = match row.get(i + COLUMNS) {
			Some(&n) => n,
			None => next.map_or(b, |n| n[i + COLUMNS - k]),
		};
		let v = b as usize | (n as usize) << 8;
		out.extend([l[v & 4095], l[v >> 4]]);
	}
}

/// Rows of a chain of a dense matrix with rows of `k` weights: so many that it has 128 weights or
/// more.
pub fn span(k: usize) -> usize {
	(256 * COLUMNS / k).next_power_of_two()
}

/// [`follow`] for a dense matrix of `n` rows of `k` weights.
pub fn follow_dense(r: usize, n: usize, k: usize) -> Option<usize> {
	(!(r / 16 + 1).is_multiple_of(span(k)) && r + 16 < n).then_some(r + 16)
}

/// [`groups`] of a dense matrix.
pub fn groups_dense(n: usize, k: usize) -> Vec<Vec<usize>> {
	(0..n)
		.filter(|&r| (r / 16).is_multiple_of(span(k)))
		.map(|r| std::iter::successors(Some(r), |&r| follow_dense(r, n, k)).collect())
		.collect()
}

/// The levels `[..][k]` of a dense matrix' packed codes `[..][k / 2]`.
pub fn decode_dense(c: &[u8], k: usize) -> Vec<i8> {
	let n = c.len() / (k / 2);
	let mut out = vec![0i8; 2 * c.len()];
	let p = out.as_mut_ptr() as usize;
	quant::par_for(n, |r| {
		let row = &c[r * (k / 2)..][..k / 2];
		let mut l = Vec::with_capacity(k);
		decode_row(c, row, follow_dense(r, n, k), &mut l);
		// SAFETY: a row is one task's
		unsafe { std::ptr::copy_nonoverlapping(l.as_ptr(), (p as *mut i8).add(r * k), k) };
	});
	out
}

/// The encoder ([`encode`]): a decision on a weight is final this many weights after it, and is
/// taken for this many weights at once.
pub const DELAY: usize = 48;
pub const STEP: usize = 16;
/// Weights whose choice is open at most.
pub const OPEN: usize = DELAY + STEP;

/// The order in which the encoder visits a row of `k` weights: entry `j` is the column of
/// the `j`th. The chains from the last, each from its end, so that what a weight's
/// level depends on is chosen before it.
pub fn order(k: usize) -> Vec<usize> {
	let l = k / COLUMNS;
	(0..k)
		.map(|j| {
			let (c, p) = ((k - 1 - j) / l, (k - 1 - j) % l);
			2 * (p / 2 * COLUMNS + c) + p % 2
		})
		.collect()
}

/// The groups of an expert's `n` stored rows of gate and up (`gu`) or down, each in the order of
/// [`follow`].
pub fn groups(n: usize, gu: bool, fe: usize) -> Vec<Vec<usize>> {
	let next: Vec<_> = (0..n).map(|r| follow(r, gu, fe)).collect();
	let mut first = vec![true; n];
	next.iter().flatten().for_each(|&r| first[r] = false);
	(0..n)
		.filter(|&r| first[r])
		.map(|r| std::iter::successors(Some(r), |&r| next[r]).collect())
		.collect()
}

/// GPTQ's feedback for the encoder: the second moments `H` of a matrix' inputs, in the
/// encoder's [`order`], as `U U^T` with `U` upper triangular. A weight's error `e_j` then
/// costs `d_j (e_j + sum_(i < j) M_ij e_i)^2` with `M = U / diag(U)`.
pub struct Feedback {
	pub k: usize,
	/// `[k][k]`: row `j` holds `M_ij`, `i < j`, zero beyond; empty: all zero
	pub m: Vec<f32>,
	/// `[k]`, 1 in the mean
	pub d: Vec<f32>,
}

impl Feedback {
	/// Of moments that nothing is known of: each weight to its nearest path.
	pub fn none(k: usize) -> Feedback {
		Feedback {
			k,
			m: Vec::new(),
			d: vec![1.0; k],
		}
	}

	/// Of the moments `h` `[k][k]` with `ridge` times the mean of their diagonal added; those of
	/// no input count as the identity. `all`: factor on all cores, else on the calling one.
	pub fn new(h: &[f32], k: usize, ridge: f32, all: bool) -> Result<Feedback, String> {
		let o = order(k);
		let add = ridged(h, k, ridge);
		// in the reverse of the encoder's order, so that a lower factor is its upper one
		let at = |a: usize, b: usize| {
			let v = h[o[k - 1 - a] * k + o[k - 1 - b]];
			match a == b {
				true => v.mul_add(add.0, add.1),
				false => v * add.0,
			}
		};
		let (mut m, mut d) = (vec![0f32; k * k], vec![0f32; k]);
		if all {
			let mut r = vec![0f32; k * k];
			let p = r.as_mut_ptr() as usize;
			quant::par_for(k, |a| {
				// SAFETY: a row is one task's
				let r = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(a * k), k) };
				(0..=a).for_each(|b| r[b] = at(a, b));
			});
			crate::la::cholesky_lower(&mut r, k)?;
			// (its columns become rows)
			let t = crate::la::transpose(&r, k, k);
			drop(r);
			let (pm, pd) = (m.as_mut_ptr() as usize, d.as_mut_ptr() as usize);
			quant::par_for(k, |j| {
				let a = k - 1 - j;
				let l = &t[a * k..][..k];
				let p = l[a] as f64;
				// SAFETY: as above
				let m = unsafe { std::slice::from_raw_parts_mut((pm as *mut f32).add(j * k), j) };
				unsafe { *(pd as *mut f32).add(j) = (p * p) as f32 };
				let of = |i: usize| (l[k - 1 - i] as f64 / p) as f32;
				m.iter_mut().enumerate().for_each(|(i, m)| *m = of(i));
			});
		} else {
			let mut l = vec![0f64; k * k];
			for a in 0..k {
				(0..=a).for_each(|b| l[a * k + b] = at(a, b) as f64);
			}
			crate::la::cholesky64(&mut l, k)?;
			for j in 0..k {
				let a = k - 1 - j;
				let p = l[a * k + a];
				d[j] = (p * p) as f32;
				for i in 0..j {
					m[j * k + i] = (l[(k - 1 - i) * k + a] / p) as f32;
				}
			}
		}
		let mean = d.iter().sum::<f32>() / k as f32;
		d.iter_mut().for_each(|d| *d /= mean);
		Ok(Feedback { k, m, d })
	}
}

/// How [`Feedback::new`] changes moments: `h a + b` on the diagonal, `h a` elsewhere.
pub fn ridged(h: &[f32], k: usize, ridge: f32) -> (f32, f32) {
	let mean = (0..k).map(|i| h[i * (k + 1)] as f64).sum::<f64>() / k as f64;
	match mean > 0.0 {
		true => (1.0, (mean * ridge as f64) as f32),
		false => (0.0, 1.0),
	}
}

/// The codes and levels of the rows `group` of `w` `[..][k]` (scales `s`), one group as [`groups`]
/// has it, by Viterbi over the 256 states of what follows a weight, with GPTQ's
/// feedback `f` along each path. Written to the rows' places in `codes` and `levels`. The
/// card's kernel (`cardbuild/src/shaders/trellis.glsl`) does the same.
pub fn encode(
	w: &[f32],
	s: &[f32],
	f: (&[f32], &[f32]),
	group: &[usize],
	codes: &mut [u8],
	levels: &mut [i8],
) {
	let k = f.1.len();
	let rows: Vec<usize> = group.iter().rev().copied().collect();
	let (l, o, lv) = (k / COLUMNS, order(k), self::levels());
	let all = rows.len() * l;
	let (m, d) = f;
	let none = vec![0f32; if m.is_empty() { k } else { 0 }];
	// errors in the encoder's order; weights where not yet chosen
	let mut e: Vec<Vec<f32>> = rows
		.iter()
		.map(|&r| o.iter().map(|&c| w[r * k + c]).collect())
		.collect();
	let mut ring = vec![[0u8; 256]; OPEN];
	let (mut ct, mut mc) = ([(0f32, 0f32); 256], [0f32; OPEN]);
	for j0 in (0..k).step_by(l) {
		let mut cost = [0f32; 256];
		let (mut c0, mut jr) = (0, 0);
		for g in 0..all {
			let (ri, j) = (g / l, j0 + g % l);
			let low = c0.max(ri * l);
			let (r, sc) = (rows[ri], s[rows[ri]]);
			let mj = if m.is_empty() {
				&none[..]
			} else {
				&m[j * k..][..k]
			};
			let x: f32 = (0..j).map(|i| mj[i] * e[ri][i]).sum();
			let base = w[r * k + o[j]] + x;
			for (i, mc) in mc[..g - low].iter_mut().enumerate() {
				*mc = -sc * mj[j0 + low - ri * l + i];
			}
			for (a, ct) in ct.iter_mut().enumerate() {
				let (mut t, mut st, mut p) = (base, a, jr);
				for &mc in mc[..g - low].iter().rev() {
					p = (p + OPEN - 1) % OPEN;
					let b = ring[p][st] as usize;
					t += mc * lv[b << 8 | st] as f32;
					st = b * 16 + (st >> 4);
				}
				*ct = (cost[a], t);
			}
			for (a, cost) in cost.iter_mut().enumerate() {
				let (mut best, mut bb) = (f32::MAX, 0);
				for b in 0..16 {
					let (c, t) = ct[b * 16 + (a >> 4)];
					let y = t - sc * lv[b << 8 | a] as f32;
					let c = c + d[j] * y * y;
					// (the chain's last byte follows itself)
					if if g < 2 { b == a & 15 } else { c < best } {
						(best, bb) = (c, b);
					}
				}
				*cost = best;
				ring[jr][a] = bb as u8;
			}
			jr = (jr + 1) % OPEN;
			let last = g + 1 == all;
			if !(g + 1).is_multiple_of(STEP) && !last {
				continue;
			}
			let (mut mi, mut mn) = (0, f32::MAX);
			for (a, &c) in cost.iter().enumerate() {
				if c < mn {
					(mi, mn) = (a, c);
				}
			}
			cost.iter_mut().for_each(|c| *c -= mn);
			let c = if last {
				all
			} else {
				(g + 1).saturating_sub(DELAY)
			};
			if c <= c0 {
				continue;
			}
			// the states at weight c - 1; paths through another than the best's end
			let back = |mut st: usize, mut p: usize, n: usize| {
				for _ in 0..n {
					p = (p + OPEN - 1) % OPEN;
					st = ring[p][st] as usize * 16 + (st >> 4);
				}
				st
			};
			let at: Vec<usize> = (0..256).map(|a| back(a, jr, g + 1 - c)).collect();
			let sb = at[mi];
			for (cost, &at) in cost.iter_mut().zip(&at) {
				if at != sb {
					*cost = 1e30;
				}
			}
			let (mut st, mut p) = (sb, (jr + OPEN - (g + 1 - c)) % OPEN);
			for i in (c0..c).rev() {
				p = (p + OPEN - 1) % OPEN;
				let b = ring[p][st] as usize;
				let (ri, col) = (i / l, j0 + i % l);
				let (r, v) = (rows[ri], lv[b << 8 | st]);
				codes[r * k + o[col]] = (st & 15) as u8;
				levels[r * k + o[col]] = v;
				e[ri][col] = w[r * k + o[col]] - s[r] * v as f32;
				st = b * 16 + (st >> 4);
			}
			c0 = c;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn levels_are_as_the_kernels_compute_them() {
		for w in 0..4096u32 {
			// `trellis.glsl`'s `pair`: two windows of a byte and what follows it
			let v = (w * 0x1003) & 0xFFFF;
			let z = v & 0xFFF | (v & 0xFFF0) << 12;
			let h = (((z << 5) & 0x0060_0060) ^ ((z >> 5) & 0x007F_007F))
				+ (((z << 3) & 0x0078_0078) ^ ((z >> 2) & 0x007C_007C))
				+ 0x0080_0080;
			assert_eq!((h as i8, (h >> 16) as i8), (level(v), level(v >> 4)), "{v}");
		}
		let l = levels();
		assert_eq!((l.iter().max(), l.iter().min()), (Some(&123), Some(&-128)));
		let var = l.iter().map(|&l| (l as f32).powi(2)).sum::<f32>() / 4096.0;
		let mean = l.iter().map(|&l| l as f32).sum::<f32>() / 4096.0;
		assert!((scale(1.0) * (var - mean * mean).sqrt() - 1.28).abs() < 1e-3);
	}

	/// The kernels' copies of the level function (encoder, the engine's `pair` and `four`)
	/// over all windows.
	#[cfg(feature = "vulkan")]
	#[test]
	fn kernel_levels_are_level() {
		let Ok(mut g) = crate::gpu::Gpu::new() else {
			eprintln!("no card: skipped");
			return;
		};
		let o = g.alloc(4 * 4096).unwrap();
		g.run(crate::gpu::Steps::default().levels(o)).unwrap();
		let got: Vec<u32> = g.download(o, 4 * 4096).unwrap();
		for (k, name) in ["encoder", "pair low", "pair high", "four"]
			.iter()
			.enumerate()
		{
			for w in 0..4096u32 {
				assert_eq!(
					got[k * 4096 + w as usize] as i32,
					level(w) as i32,
					"{name} {w}"
				);
			}
		}
	}

	fn rnd(n: usize, seed: u64) -> Vec<f32> {
		let mut r = crate::search::Rng(seed);
		(0..n)
			.map(|_| {
				// (about normal)
				(0..4)
					.map(|_| (r.draw() >> 40) as f32 / (1u64 << 24) as f32)
					.sum::<f32>() - 2.0
			})
			.collect()
	}

	/// `(w - q)^T h (w - q)` over the rows, relative to `w^T h w`.
	fn error(w: &[f32], q: &[f32], h: &[f32], k: usize) -> f64 {
		let (mut e, mut n) = (0f64, 0f64);
		for (w, q) in w.chunks_exact(k).zip(q.chunks_exact(k)) {
			for i in 0..k {
				for j in 0..k {
					let hij = h[i * k + j] as f64;
					e += hij * ((w[i] - q[i]) * (w[j] - q[j])) as f64;
					n += hij * (w[i] * w[j]) as f64;
				}
			}
		}
		e / n
	}

	#[test]
	fn codes_decode_to_the_encoders_levels() {
		let (fe, w) = (64, 256);
		let x = rnd(600 * w, 1);
		let x: Vec<f32> = x
			.chunks_exact(w)
			.flat_map(|r| {
				(0..w)
					.map(|i| r[i] + 0.7 * r[(i + 1) % w])
					.collect::<Vec<_>>()
			})
			.collect();
		let mut h = vec![0f32; w * w];
		super::super::weights::gram(&mut h, &x, w);
		let mut c = Vec::new();
		let mut want = Vec::new();
		let mut err = [0f64; 2];
		for (gu, n, k) in [(true, 2 * fe, w), (false, w, fe)] {
			let wt = rnd(n * k, 2 + k as u64);
			let sc: Vec<f32> = wt
				.chunks_exact(k)
				.map(|r| scale((r.iter().map(|v| v * v).sum::<f32>() / k as f32).sqrt()))
				.collect();
			let hk: Vec<f32> = match gu {
				true => h.clone(),
				false => (0..k * k)
					.map(|i| (i % (k + 1) == 0) as u32 as f32)
					.collect(),
			};
			for (j, hh) in [hk.clone(), vec![0.0; k * k]].iter().enumerate() {
				let f = Feedback::new(hh, k, 0.01, j == 0).unwrap();
				let (mut q, mut l) = (vec![0u8; n * k], vec![0i8; n * k]);
				for g in groups(n, gu, fe) {
					encode(&wt, &sc, (&f.m, &f.d), &g, &mut q, &mut l);
				}
				let lv: Vec<f32> = l
					.iter()
					.enumerate()
					.map(|(i, &l)| l as f32 * sc[i / k])
					.collect();
				if gu {
					err[j] = error(&wt, &lv, &hk, k);
				} else {
					assert!(
						error(&wt, &lv, &hk, k) < 0.012,
						"{}",
						error(&wt, &lv, &hk, k)
					);
				}
				if j == 0 {
					c.extend(q.chunks_exact(2).map(|p| p[0] | p[1] << 4));
					want.extend(l);
				}
			}
		}
		assert!(decode(&c, fe, w) == want);
		// the feedback lowers the error where it counts
		assert!(err[0] < 0.8 * err[1], "{err:?}");
	}

	#[test]
	fn dense_groups_cover_all_rows_once() {
		for (n, k, len) in [
			(10240, 2560, 4),
			(48, 2560, 3),
			(320, 10240, 1),
			(10240, 320, 32),
			(2560, 640, 16),
			(8, 2048, 1),
		] {
			let g = groups_dense(n, k);
			assert_eq!(g.iter().map(Vec::len).max(), Some(len), "{n} rows of {k}");
			let mut all = g.concat();
			all.sort_unstable();
			assert!(all == (0..n).collect::<Vec<_>>(), "{n} rows of {k}");
		}
	}

	#[test]
	fn groups_cover_all_rows_once() {
		for (gu, n, len) in [(true, 1024, 4), (false, 2048, 16)] {
			let mut seen = vec![0; n];
			let next: Vec<_> = (0..n).map(|r| follow(r, gu, 512)).collect();
			for r in (0..n).filter(|r| !next.contains(&Some(*r))) {
				let g: Vec<_> = std::iter::successors(Some(r), |&r| next[r]).collect();
				assert_eq!(g.len(), len);
				g.iter().for_each(|&r| seen[r] += 1);
			}
			assert!(seen.iter().all(|&s| s == 1));
		}
	}

	#[test]
	fn windows_go_on_in_the_next_row() {
		let (fe, w) = (512, 2048);
		let c: Vec<u8> = (0..3 * fe * w / 2)
			.map(|i| (i * 7 + i / 251) as u8)
			.collect();
		let d = decode(&c, fe, w);
		let of = |b: u8, n: u8| {
			let v = b as u32 | (n as u32) << 8;
			[level(v), level(v >> 4)]
		};
		let at = |b: usize| [d[2 * b], d[2 * b + 1]];
		let (k, dn) = (w / 2, fe * w);
		// within a row; gate 5 to gate 21 to up 5 to up 21, where it ends
		assert_eq!(at(70), of(c[70], c[102]));
		for (r, n) in [
			(5, Some(21)),
			(21, Some(517)),
			(517, Some(533)),
			(533, None),
		] {
			let b = r * k + k - 32 + 9;
			let n = n.map_or(c[b], |n: usize| c[n * k + 9]);
			assert_eq!(at(b), of(c[b], n), "{r}");
		}
		for (r, n) in [(3, Some(19)), (240, None), (300, Some(316))] {
			let b = dn + r * 256 + 224 + 31;
			let n = n.map_or(c[b], |n: usize| c[dn + n * 256 + 31]);
			assert_eq!(at(b), of(c[b], n), "{r}");
		}
	}
}
