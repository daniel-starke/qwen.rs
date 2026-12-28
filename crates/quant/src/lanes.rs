//! Functions of eight numbers at once, written so that the compiler makes vectors of them where the caller is compiled for
//! these (`#[target_feature(enable = "avx2")]`). The bits are the same with and without.

/// Eight numbers.
pub type L = [f32; 8];

#[inline(always)]
pub fn map(a: L, f: impl Fn(f32) -> f32) -> L {
	let mut r = a;
	r.iter_mut().for_each(|v| *v = f(*v));
	r
}

#[inline(always)]
pub fn map2(a: L, b: L, f: impl Fn(f32, f32) -> f32) -> L {
	let mut r = a;
	r.iter_mut().zip(b).for_each(|(v, b)| *v = f(*v, b));
	r
}

#[inline(always)]
fn poly(x: f32, c: &[f32]) -> f32 {
	c.iter().fold(0.0, |s, c| s * x + c)
}

/// The natural logarithm of a positive normal number, to 2 units in the last place.
#[inline(always)]
pub fn ln(x: f32) -> f32 {
	// x = m 2^e with m from sqrt(1/2) to sqrt(2)
	let bits = x.to_bits().wrapping_sub(0x3f35_04f3);
	let e = (bits as i32 >> 23) as f32;
	let m = f32::from_bits((bits & 0x007f_ffff) + 0x3f35_04f3) - 1.0;
	let z = m * m;
	let p = poly(
		m,
		&[
			7.037_683_6e-2,
			-1.151_461e-1,
			1.167_699_9e-1,
			-1.242_014_1e-1,
			1.424_932_3e-1,
			-1.666_805_7e-1,
			2.000_071_5e-1,
			-2.499_999_4e-1,
			3.333_333e-1,
		],
	);
	// (ln 2 in two parts, the first one exact with every e)
	m + (m * z * p - 2.121_944_4e-4 * e - 0.5 * z) + 0.693_359_4 * e
}

/// The sine and the cosine of `t` turns, for `t` from 0 to 1.
#[inline(always)]
pub fn sin_cos(t: f32) -> (f32, f32) {
	// the nearest quarter, and what is left in radians
	let q = (t * 4.0 + 0.5).floor();
	let a = (t - q * 0.25) * std::f32::consts::TAU;
	let z = a * a;
	let s = a + a * z * poly(z, &[-1.951_529_6e-4, 8.332_161e-3, -1.666_665_5e-1]);
	let c = 1.0 - 0.5 * z + z * z * poly(z, &[2.443_315_7e-5, -1.388_731_6e-3, 4.166_664_6e-2]);
	let q = q as i32;
	let (s, c) = if q & 1 == 1 { (c, s) } else { (s, c) };
	let sign = |v: f32, on: i32| if on & 2 == 2 { -v } else { v };
	(sign(s, q), sign(c, q + 1))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn near_the_exact_ones() {
		for i in 1..200_000u32 {
			let x = i as f32 * 1.7e-5 * (1 << (i % 24)) as f32;
			let want = (x as f64).ln();
			let off = (ln(x) as f64 - want).abs();
			assert!(off <= 2.4e-7 * want.abs().max(1.0), "ln {x}: {off:e}");
		}
		assert_eq!(ln(1.0), 0.0);
		for i in 0..100_000 {
			let t = i as f32 / 100_000.0;
			let (s, c) = (t as f64 * std::f64::consts::TAU).sin_cos();
			let (a, b) = sin_cos(t);
			let off = (a as f64 - s).abs().max((b as f64 - c).abs());
			assert!(off < 2.5e-7, "{t}: {off:e}");
		}
	}
}
