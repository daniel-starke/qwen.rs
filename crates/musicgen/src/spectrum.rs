//! Spectra over time for listening to a finished song ([`crate::played`]): the transform, medians that part
//! tones from noise, and peaks.

/// A table of values by time and frequency.
pub struct Map {
	/// steps of time, and values of each
	pub rows: usize,
	pub width: usize,
	pub v: Vec<f32>,
}

impl Map {
	pub fn new(rows: usize, width: usize) -> Map {
		Map {
			rows,
			width,
			v: vec![0.0; rows * width],
		}
	}

	pub fn row(&self, t: usize) -> &[f32] {
		&self.v[t * self.width..][..self.width]
	}

	/// Makes every row by `f(t, row)`, on all cores.
	pub fn fill(&mut self, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
		let (p, w) = (self.v.as_mut_ptr() as usize, self.width);
		quant::par_for(self.rows, |t| {
			// SAFETY: a row is one task's
			f(t, unsafe {
				std::slice::from_raw_parts_mut((p as *mut f32).add(t * w), w)
			});
		});
	}

	/// Makes every value of the one before by `f(t, k, value)`, on all cores.
	pub fn fill_with(&mut self, f: impl Fn(usize, usize, f32) -> f32 + Sync + Send) {
		self.fill(|t, row| {
			let all = row.iter_mut().enumerate();
			all.for_each(|(k, v)| *v = f(t, k, *v));
		});
	}

	/// The medians over `2 half + 1` steps of time.
	pub fn median_time(&self, half: usize) -> Map {
		let mut turned = Map::new(self.width, self.rows);
		turned.fill(|k, out| {
			let line: Vec<f32> = (0..self.rows).map(|t| self.v[t * self.width + k]).collect();
			medians(&line, half, out);
		});
		let mut out = Map::new(self.rows, self.width);
		out.fill(|t, row| {
			for (k, v) in row.iter_mut().enumerate() {
				*v = turned.v[k * self.rows + t];
			}
		});
		out
	}

	/// The medians over `2 half + 1` frequencies.
	pub fn median_width(&self, half: usize) -> Map {
		let mut out = Map::new(self.rows, self.width);
		out.fill(|t, row| medians(self.row(t), half, row));
		out
	}
}

/// The median of the values around each one, fewer at the ends.
fn medians(x: &[f32], half: usize, out: &mut [f32]) {
	let mut near: Vec<f32> = Vec::with_capacity(2 * half + 2);
	let place = |near: &[f32], v: f32| near.partition_point(|n| *n < v);
	for v in &x[..half.min(x.len())] {
		near.insert(place(&near, *v), *v);
	}
	for (i, o) in out.iter_mut().enumerate() {
		if let Some(v) = x.get(i + half) {
			near.insert(place(&near, *v), *v);
		}
		if i > half {
			let old = place(&near, x[i - half - 1]);
			near.remove(old);
		}
		*o = near[near.len() / 2];
	}
}

/// The transform of `N` values, a power of two.
struct Transform {
	n: usize,
	turns: Vec<[f32; 2]>,
}

impl Transform {
	fn new(n: usize) -> Transform {
		let turn = |i: usize| {
			let (s, c) = (-std::f64::consts::TAU * i as f64 / n as f64).sin_cos();
			[c as f32, s as f32]
		};
		Transform {
			n,
			turns: (0..n / 2).map(turn).collect(),
		}
	}

	fn run(&self, x: &mut [[f32; 2]]) {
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

/// The levels of `x` by frequency, the first `width` of `n / 2`, in windows of `n` samples around every
/// `hop`th one. A tone of amplitude 1 has 1/2.
pub fn levels(x: &[f32], n: usize, hop: usize, width: usize) -> Map {
	let fft = Transform::new(n);
	let window: Vec<f32> = (0..n)
		.map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()) as f32)
		.collect();
	let scale = 2.0 / n as f32;
	let mut out = Map::new(x.len() / hop + 1, width);
	out.fill(|t, row| {
		let from = (t * hop) as isize - (n / 2) as isize;
		let at = |i: usize| {
			let k = usize::try_from(from + i as isize).ok();
			k.and_then(|k| x.get(k)).copied().unwrap_or(0.0)
		};
		let mut z: Vec<[f32; 2]> = (0..n).map(|i| [at(i) * window[i], 0.0]).collect();
		fft.run(&mut z);
		for (v, z) in row.iter_mut().zip(&z) {
			*v = z[0].hypot(z[1]) * scale;
		}
	});
	out
}

/// Where `x` is over `least` and nowhere higher within `near` places.
pub fn peaks(x: &[f32], near: usize, least: f32) -> Vec<usize> {
	let top = |i: &usize| {
		let around = &x[i.saturating_sub(near)..(i + near + 1).min(x.len())];
		x[*i] > least && around.iter().all(|v| *v <= x[*i])
	};
	(0..x.len()).filter(top).collect()
}

/// The value that the part `q` of all of `x` is below.
pub fn quantile(mut x: Vec<f32>, q: f32) -> f32 {
	if x.is_empty() {
		return 0.0;
	}
	x.sort_unstable_by(f32::total_cmp);
	let at = q * (x.len() - 1) as f32;
	let (i, part) = (at as usize, at.fract());
	x[i] + part * (x[(i + 1).min(x.len() - 1)] - x[i])
}

/// A filter of `2 half + 1` taps that lets frequencies below `to` pass, of `rate` samples a second.
pub fn low_pass(half: usize, to: f64, rate: f64) -> Vec<f32> {
	let tap = |i: usize| {
		let x = i as f64 - half as f64;
		let w = 0.54 - 0.46 * (std::f64::consts::PI * i as f64 / half as f64).cos();
		let a = std::f64::consts::TAU * to / rate;
		w * if x == 0.0 { a } else { (a * x).sin() / x } / std::f64::consts::PI
	};
	let h: Vec<f64> = (0..=2 * half).map(tap).collect();
	let all: f64 = h.iter().sum();
	h.iter().map(|v| (v / all) as f32).collect()
}

/// Every `step`th sample of `x` through the filter `h`.
pub fn filtered(x: &[f32], h: &[f32], step: usize) -> Vec<f32> {
	let half = h.len() / 2;
	let mut out = Map::new(x.len().div_ceil(step), 1);
	out.fill(|i, o| {
		let at = i * step;
		let (from, skip) = (at.saturating_sub(half), half.saturating_sub(at));
		o[0] = x[from..].iter().zip(&h[skip..]).map(|(x, h)| x * h).sum();
	});
	out.v
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn tones_stand_at_their_frequency() {
		let x: Vec<f32> = (0..9600)
			.map(|i| (std::f32::consts::TAU * 1500.0 * i as f32 / 48_000.0).cos())
			.collect();
		let m = levels(&x, 1024, 240, 513);
		assert_eq!((m.rows, m.width), (41, 513));
		let r = m.row(20);
		assert!((r[32] - 0.5).abs() < 1e-3 && r[31] > 0.2 && r[40] < 1e-3);
	}

	#[test]
	fn medians_peaks_and_parts() {
		let mut out = [0.0; 5];
		medians(&[1.0, 9.0, 2.0, 3.0, 8.0], 1, &mut out);
		assert_eq!(out, [9.0, 2.0, 3.0, 3.0, 8.0]);
		let m = Map {
			rows: 3,
			width: 2,
			v: vec![1.0, 5.0, 7.0, 6.0, 2.0, 9.0],
		};
		assert_eq!(m.median_time(1).row(1), [2.0, 6.0]);
		assert_eq!(peaks(&[0.0, 3.0, 1.0, 2.0, 0.0], 2, 0.5), [1]);
		assert_eq!(quantile(vec![4.0, 1.0, 2.0, 3.0], 0.5), 2.5);
	}

	#[test]
	fn filters() {
		let h = low_pass(127, 2600.0, 48_000.0);
		let tone = |f: f32| -> Vec<f32> {
			let w = std::f32::consts::TAU * f / 48_000.0;
			(0..4800).map(|i| (w * i as f32).cos()).collect()
		};
		let most = |f: f32| {
			filtered(&tone(f), &h, 8)[100..500]
				.iter()
				.fold(0f32, |a, b| a.max(b.abs()))
		};
		assert!((most(300.0) - 1.0).abs() < 0.02 && most(6000.0) < 0.01);
	}
}
