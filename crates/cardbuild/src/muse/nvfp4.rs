//! NVFP4 (`qat_quantization_spec.json` of the NVFP4 checkpoint): blocks of [`BLOCK`] values in E2M1,
//! an E4M3 scale a block, and an f32 factor for all blocks of a matrix, or of a row of activations.
//!
//! A checkpoint has a matrix `[n][k]` as `NAME.weight` `U8` `[n][k / 2]`, the even element of a row
//! in a byte's low half, `NAME.weight_scale` `F8_E4M3` `[n][k / 16]` and `NAME.weight_scale_2`, the
//! factor. Its norms are bf16 and not those of the BF16 checkpoint.

use super::Dims;
use crate::st::{Checkpoint, Json};

/// Values of a scale.
pub const BLOCK: usize = 16;
/// The largest E2M1 value, the largest E4M3 one, and the smallest above zero.
const FP4_MAX: f32 = 6.0;
const FP8_MAX: f32 = 448.0;
const FP8_MIN: f32 = 1.0 / 512.0;

/// The value of an E2M1 code: a sign, two bits of exponent, one of mantissa.
pub fn fp4(c: u8) -> f32 {
	const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
	let v = V[(c & 7) as usize];
	if c & 8 != 0 {
		-v
	} else {
		v
	}
}

/// The value of an E4M3 code; it has no infinities.
pub fn fp8(c: u8) -> f32 {
	let (e, m) = ((c >> 3 & 15) as i32, (c & 7) as f32);
	let v = match (e, c & 7) {
		(15, 7) => f32::NAN,
		(0, _) => m / 512.0,
		_ => (1.0 + m / 8.0) * 2f32.powi(e - 7),
	};
	if c & 0x80 != 0 {
		-v
	} else {
		v
	}
}

/// The code of the E2M1 value nearest to `v`, of two as near the one with an even mantissa.
fn to_fp4(v: f32) -> u8 {
	let a = v.abs();
	let q = match a {
		a if a < 2.0 => (a * 2.0).round_ties_even(),
		a if a < 4.0 => 2.0 + a.round_ties_even(),
		_ => (4.0 + (a / 2.0).round_ties_even()).min(7.0),
	} as u8;
	q | (v.is_sign_negative() as u8) << 3
}

/// The same for E4M3 and `v` from [`FP8_MIN`] to [`FP8_MAX`].
fn to_fp8(v: f32) -> u8 {
	let e = ((v.to_bits() >> 23) as i32 - 127).max(-6);
	// (a mantissa rounded up to 16 is the next exponent's first)
	let m = (v / 2f32.powi(e - 3)).round_ties_even() as i32;
	(((e + 6) << 3) + m) as u8
}

/// The factor for values up to `most`.
pub fn factor(most: f32) -> f32 {
	most.max(1e-12) / (FP4_MAX * FP8_MAX)
}

/// The codes and scales of `x` with the factor `g`: two values a byte.
pub fn nearest(x: &[f32], g: f32) -> (Vec<u8>, Vec<u8>) {
	let (mut q, mut s) = (Vec::with_capacity(x.len() / 2), Vec::new());
	for b in x.chunks_exact(BLOCK) {
		let most = b.iter().fold(0f32, |m, v| m.max((v / g).abs()));
		let c = to_fp8((most / FP4_MAX).clamp(FP8_MIN, FP8_MAX));
		let one = |v: f32| to_fp4(v / g / fp8(c));
		q.extend(b.chunks_exact(2).map(|v| one(v[0]) | one(v[1]) << 4));
		s.push(c);
	}
	(q, s)
}

/// A matrix `[n][k]` as a checkpoint has it.
pub struct Mat {
	pub n: usize,
	pub k: usize,
	/// codes `[n][k / 2]`
	pub q: Vec<u8>,
	/// scales `[n][k / 16]`
	pub s: Vec<u8>,
	pub g: f32,
}

impl Mat {
	/// The matrix `NAME.weight`.
	pub fn read(ck: &Checkpoint, name: &str, n: usize, k: usize) -> Result<Mat, String> {
		let get = |what: &str, dtype: &str, row: usize| {
			let t = format!("{name}.{what}");
			if ck.dtype(&t)? != dtype || ck.shape(&t)? != [n, row] {
				let (d, s) = (ck.dtype(&t)?, ck.shape(&t)?);
				return Err(format!("{t}: {d} {s:?}, expected {dtype} [{n}, {row}]"));
			}
			ck.bytes(&t, 0, n)
		};
		let q = get("weight", "U8", k / 2)?;
		let s = get("weight_scale", "F8_E4M3", k / BLOCK)?;
		if s.iter().any(|&c| !(1..0x7F).contains(&c)) {
			return Err(format!("{name}.weight_scale: not all are positive numbers"));
		}
		let g = ck.vec(&format!("{name}.weight_scale_2"), 1)?[0];
		Ok(Mat { n, k, q, s, g })
	}

	/// Its values.
	pub fn float(&self) -> Vec<f32> {
		let k = self.k;
		let mut w = vec![0f32; self.n * k];
		let p = w.as_mut_ptr() as usize;
		quant::par_for(self.n, |r| {
			// SAFETY: a row is one task's
			let w = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r * k), k) };
			let (q, s) = (&self.q[r * k / 2..], &self.s[r * k / BLOCK..]);
			for (b, w) in w.chunks_exact_mut(BLOCK).enumerate() {
				let s = fp8(s[b]) * self.g;
				for (i, w) in w.iter_mut().enumerate() {
					*w = fp4(q[(b * BLOCK + i) / 2] >> (4 * (i % 2)) & 15) * s;
				}
			}
		});
		w
	}
}

/// `x` as a row of activations with a factor of its own stands for it, as the model was trained.
pub fn rounded(x: &[f32]) -> Vec<f32> {
	let g = factor(x.iter().fold(0f32, |m, v| m.max(v.abs())));
	let (q, s) = nearest(x, g);
	Mat {
		n: 1,
		k: x.len(),
		q,
		s,
		g,
	}
	.float()
}

/// The NVFP4 checkpoint `dir` of a model of the sizes `d`.
pub fn open(dir: &std::path::Path, d: &Dims) -> Result<Checkpoint, String> {
	let ck = Checkpoint::open(dir)?;
	let its = Dims::of(&ck)?;
	if its != *d {
		return Err(format!("{}: of other sizes: {its:?}", dir.display()));
	}
	let of = ck.config.get("quantization_config");
	let by = of.and_then(|q| q.get("quant_method")).and_then(Json::str);
	match by {
		Some("modelopt") => Ok(ck),
		_ => Err(format!("{}: not quantized by ModelOpt", dir.display())),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The formats' tables by their definitions, and every code the nearest of its own value.
	#[test]
	fn codes_and_values_belong_together() {
		assert_eq!(
			[0x01, 0x07, 0x08, 0x0F].map(fp8),
			[1.0 / 512.0, 7.0 / 512.0, 1.0 / 64.0, 15.0 / 512.0]
		);
		assert_eq!([0x38, 0x39, 0x7E, 0xB8].map(fp8), [1.0, 1.125, 448.0, -1.0]);
		assert!(fp8(0x7F).is_nan());
		for c in 0..16 {
			assert_eq!(to_fp4(fp4(c)), c);
		}
		for c in 1..0x7F {
			assert_eq!(to_fp8(fp8(c)), c, "{c:#x}");
			assert!(c == 1 || fp8(c) > fp8(c - 1));
		}
	}

	/// Halves go to the even mantissa, all else to the nearest.
	#[test]
	fn rounding_is_to_the_nearest_even() {
		let to = |v: f32| fp4(to_fp4(v));
		for (v, want) in [
			(0.25, 0.0),
			(0.75, 1.0),
			(1.25, 1.0),
			(1.75, 2.0),
			(2.5, 2.0),
			(3.5, 4.0),
			(5.0, 4.0),
			(5.01, 6.0),
			(9.0, 6.0),
			(-0.76, -1.0),
		] {
			assert_eq!(to(v), want, "{v}");
		}
		let near = |v: f32, n: u32, by: &dyn Fn(u8) -> f32| {
			(1..n as u8)
				.map(|c| (by(c) - v).abs())
				.fold(f32::MAX, f32::min)
		};
		for i in 0..4000 {
			let v = i as f32 * 0.0015;
			assert_eq!((to(v) - v).abs(), near(v, 8, &fp4).min(v), "{v}");
			let v = 2f32.powf(i as f32 / 4000.0 * 17.0 - 9.0);
			assert_eq!((fp8(to_fp8(v)) - v).abs(), near(v, 0x7F, &fp8), "{v}");
		}
		assert_eq!([1.0625, 1.1875].map(|v| fp8(to_fp8(v))), [1.0, 1.25]);
		assert_eq!(fp8(to_fp8(1.99)), 2.0);
	}

	/// Values that codes stand for come back, whichever half of a byte they are in.
	#[test]
	fn a_matrix_is_what_its_codes_say() {
		let mut r = crate::search::Rng(3);
		let (n, k) = (5, 64);
		let q: Vec<u8> = (0..n * k / 2).map(|_| (r.draw() >> 40) as u8).collect();
		let s: Vec<u8> = (0..n * k / 16).map(|i| 0x30 + i as u8).collect();
		let m = Mat {
			n,
			k,
			q,
			s,
			g: 0.25,
		};
		let w = m.float();
		for (i, &w) in w.iter().enumerate() {
			let c = m.q[i / 2] >> (4 * (i % 2)) & 15;
			assert_eq!(w, fp4(c) * fp8(m.s[i / 16]) * 0.25);
		}
		// (a block whose largest code is 6 has the scale that the nearest codes get)
		let x: Vec<f32> = w
			.chunks_exact(16)
			.flat_map(|b| {
				[
					&[b[0].signum() * b.iter().fold(0f32, |m, v| m.max(v.abs())).max(0.1)],
					&b[1..],
				]
				.concat()
			})
			.collect();
		let (q, s) = nearest(&x, 0.25);
		let twice = Mat {
			n,
			k,
			q,
			s,
			g: 0.25,
		}
		.float();
		let (q, s) = nearest(&twice, 0.25);
		assert_eq!(
			Mat {
				n,
				k,
				q,
				s,
				g: 0.25
			}
			.float(),
			twice
		);
	}

	#[test]
	fn a_row_of_activations_keeps_its_largest_value() {
		let x: Vec<f32> = (0..64)
			.map(|i| ((i * 37 % 64) as f32 - 31.0) * 0.01)
			.collect();
		let y = rounded(&x);
		let most = |x: &[f32]| x.iter().fold(0f32, |m, v| m.max(v.abs()));
		assert!((most(&x) - most(&y)).abs() < 1e-6 * most(&x));
		assert!(x
			.iter()
			.zip(&y)
			.all(|(a, b)| (a - b).abs() <= most(&x) / 6.0));
		assert_eq!(rounded(&[0.0; 16]), [0.0; 16]);
	}
}
