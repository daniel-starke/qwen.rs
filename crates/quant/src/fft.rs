//! The fast Fourier transform, for the spectra of sound.

use crate::lanes::L;

/// The transform of `n` complex values, a power of two, in place.
pub struct Transform {
	n: usize,
	turns: Vec<[f32; 2]>,
}

impl Transform {
	pub fn new(n: usize) -> Transform {
		let turn = |i: usize| {
			let (s, c) = (-std::f64::consts::TAU * i as f64 / n as f64).sin_cos();
			[c as f32, s as f32]
		};
		Transform {
			n,
			turns: (0..n / 2).map(turn).collect(),
		}
	}

	/// [`Transform::run`] of eight at once: `[place][real, imaginary][which]`.
	#[inline(always)]
	pub fn run8(&self, x: &mut [[L; 2]]) {
		let n = self.n;
		assert_eq!(x.len(), n);
		let bits = n.trailing_zeros();
		for i in 0..n {
			let j = i.reverse_bits() >> (usize::BITS - bits);
			if i < j {
				x.swap(i, j);
			}
		}
		let mut half = 1;
		while half < n {
			let step = n / 2 / half;
			for part in x.chunks_exact_mut(2 * half) {
				let (a, b) = part.split_at_mut(half);
				for ((a, b), t) in a.iter_mut().zip(b).zip(self.turns.iter().step_by(step)) {
					for l in 0..8 {
						let v = [
							b[0][l] * t[0] - b[1][l] * t[1],
							b[0][l] * t[1] + b[1][l] * t[0],
						];
						(b[0][l], b[1][l]) = (a[0][l] - v[0], a[1][l] - v[1]);
						(a[0][l], a[1][l]) = (a[0][l] + v[0], a[1][l] + v[1]);
					}
				}
			}
			half *= 2;
		}
	}

	pub fn run(&self, x: &mut [[f32; 2]]) {
		let n = self.n;
		let bits = n.trailing_zeros();
		for i in 0..n {
			let j = i.reverse_bits() >> (usize::BITS - bits);
			if i < j {
				x.swap(i, j);
			}
		}
		let mut half = 1;
		while half < n {
			let step = n / 2 / half;
			for part in x.chunks_exact_mut(2 * half) {
				let (a, b) = part.split_at_mut(half);
				for ((a, b), t) in a.iter_mut().zip(b).zip(self.turns.iter().step_by(step)) {
					let v = [b[0] * t[0] - b[1] * t[1], b[0] * t[1] + b[1] * t[0]];
					*b = [a[0] - v[0], a[1] - v[1]];
					*a = [a[0] + v[0], a[1] + v[1]];
				}
			}
			half *= 2;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn eight_at_once_are_the_same() {
		let n = 128;
		let f = Transform::new(n);
		let of = |i: usize, l: usize| [((i * i + l) as f32).sin(), ((i * (l + 3)) as f32).cos()];
		let mut all: Vec<[L; 2]> = (0..n)
			.map(|i| [0, 1].map(|c| std::array::from_fn(|l| of(i, l)[c])))
			.collect();
		f.run8(&mut all);
		for l in 0..8 {
			let mut one: Vec<[f32; 2]> = (0..n).map(|i| of(i, l)).collect();
			f.run(&mut one);
			assert!(one.iter().zip(&all).all(|(a, b)| *a == [b[0][l], b[1][l]]));
		}
	}

	#[test]
	fn a_tone_has_one_line() {
		let n = 64;
		let f = Transform::new(n);
		let tone = |i: usize| (std::f64::consts::TAU * 5.0 * i as f64 / n as f64).cos() as f32;
		let mut x: Vec<[f32; 2]> = (0..n).map(|i| [tone(i), 0.0]).collect();
		f.run(&mut x);
		for (k, v) in x.iter().enumerate() {
			let want = if k == 5 || k == n - 5 { 32.0 } else { 0.0 };
			assert!((v[0].hypot(v[1]) - want).abs() < 1e-4, "{k}: {v:?}");
		}
	}
}
