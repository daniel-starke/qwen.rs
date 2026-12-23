//! The initial noise as the original program draws it from a seed: Threefry-2x32 with 20 rounds
//! over a counter, and its uniform values turned into normal ones by the inverse error function.

/// `rows` rows of [`crate::LATENT`] standard normal values.
pub fn seeded(rows: usize, seed: u64) -> Vec<f32> {
	let half = rows * crate::LATENT / 2;
	let (hi, lo) = ((seed >> 32) as u32, seed as u32);
	let keys = [hi, lo, hi ^ lo ^ 0x1BD1_1BDA];
	const TURNS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
	let one = |i: usize| -> (f32, f32) {
		let mut l = (i as u32).wrapping_add(hi);
		let mut r = ((half + i) as u32).wrapping_add(lo);
		for block in 0..5usize {
			for turn in TURNS[block % 2] {
				l = l.wrapping_add(r);
				r = l ^ r.rotate_left(turn);
			}
			l = l.wrapping_add(keys[(block + 1) % 3]);
			r = r
				.wrapping_add(keys[(block + 2) % 3])
				.wrapping_add(block as u32 + 1);
		}
		(normal(l), normal(r))
	};
	let mut out = vec![0f32; 2 * half];
	const PART: usize = 1 << 12;
	let p = out.as_mut_ptr() as usize;
	quant::par_for(half.div_ceil(PART), |part| {
		for i in part * PART..((part + 1) * PART).min(half) {
			let (a, b) = one(i);
			// SAFETY: both are within `out`, and one task's
			unsafe {
				*(p as *mut f32).add(i) = a;
				*(p as *mut f32).add(half + i) = b;
			}
		}
	});
	out
}

fn normal(bits: u32) -> f32 {
	let most = 1.0 - f32::EPSILON / 2.0;
	let u = (bits as f32 * 2f32.powi(-32)).min(most);
	(erf_inv((u * 2.0 - most) as f64) * std::f64::consts::SQRT_2) as f32
}

/// By its series, whose terms cancel: 1e-9 off at |x| = 4, the largest here.
fn erf(x: f64) -> f64 {
	let (mut term, mut sum, mut n) = (x, x, 0.0);
	while term.abs() > 1e-17 * sum.abs() {
		n += 1.0;
		term *= -x * x / n;
		sum += term / (2.0 * n + 1.0);
	}
	sum * std::f64::consts::FRAC_2_SQRT_PI
}

fn erf_inv(y: f64) -> f64 {
	// a rational approximation, and two of Newton's steps
	let poly = |c: &[f64], z: f64| c.iter().rev().fold(0.0, |s, c| s * z + c);
	let mut x = if y.abs() <= 0.7 {
		let z = y * y;
		let a = [0.886226899, -1.645349621, 0.914624893, -0.140543331];
		let b = [1.0, -2.118377725, 1.442710462, -0.329097515, 0.012229801];
		y * poly(&a, z) / poly(&b, z)
	} else {
		let z = (-((1.0 - y.abs()) / 2.0).ln()).sqrt();
		let c = [-1.970840454, -1.624906493, 3.429567803, 1.641345311];
		let d = [1.0, 3.543889200, 1.637067800];
		(poly(&c, z) / poly(&d, z)).copysign(y)
	};
	for _ in 0..2 {
		x -= (erf(x) - y) / (std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp());
	}
	x
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_inverse_is_one() {
		for y in [-0.999_999_9, -0.9, -0.3, 0.0, 1e-6, 0.69, 0.71, 0.999_999] {
			assert!((erf(erf_inv(y)) - y).abs() < 1e-9, "{y}");
		}
	}

	#[test]
	fn normal_values() {
		let v = seeded(750, 42);
		let n = v.len() as f64;
		let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
		let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
		assert!(
			mean.abs() < 0.01 && (var - 1.0).abs() < 0.02,
			"{mean} {var}"
		);
		// the values of a seed do not depend on each other's number only
		assert_ne!(seeded(2, 1)[..8], seeded(2, 2)[..8]);
	}
}
