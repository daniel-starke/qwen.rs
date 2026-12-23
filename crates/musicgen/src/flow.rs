//! The sampler: the flow from noise (time 1) to the latent (time 0), integrated with a multistep method
//! of second order that evaluates the transformer once a step: it goes on along the line through the
//! last two velocities, and once the velocity there is known, the step is taken again with the parabola
//! through three.
//!
//! The times are those of a cosine. Its small steps are where the errors come from: the first ones decide
//! what the song becomes, so what is off there grows, and near the end the velocity turns fastest.

/// Evaluations of the transformer by default: at least as close to the exact flow as the original's 32, by
/// the latent and by the sound (with 12 the sound is further off).
pub const STEPS: usize = 14;

/// How the flow is integrated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
	/// with so many evaluations
	Multistep(usize),
	/// as the original does, for checks: the midpoint method over so many equal intervals
	Midpoint(usize),
}

impl Sampler {
	/// The times at which the transformer is evaluated, in order.
	pub fn evaluations(self) -> Vec<f32> {
		match self {
			Sampler::Multistep(n) => (0..n).map(|i| time(i, n) as f32).collect(),
			Sampler::Midpoint(n) => {
				let t = |i: usize| (1.0 - i as f64 / (2 * n) as f64) as f32;
				(0..2 * n).map(t).collect()
			}
		}
	}

	/// The latent from `noise`. `velocity(i, time, state)`: the transformer at evaluation `i`.
	pub fn run(
		self,
		noise: &[f32],
		mut velocity: impl FnMut(usize, f32, &[f32]) -> Result<Vec<f32>, String>,
	) -> Result<Vec<f32>, String> {
		let n = match self {
			Sampler::Multistep(n) => return multistep(noise, n, velocity),
			Sampler::Midpoint(n) => n,
		};
		let (mut x, t) = (noise.to_vec(), self.evaluations());
		let to = |x: &[f32], v: &[f32], by: f32| -> Vec<f32> {
			x.iter().zip(v).map(|(x, v)| x - by * v).collect()
		};
		for i in (0..2 * n).step_by(2) {
			let half = to(&x, &velocity(i, t[i], &x)?, 0.5 / n as f32);
			x = to(&x, &velocity(i + 1, t[i + 1], &half)?, 1.0 / n as f32);
		}
		Ok(x)
	}
}

/// The time after `i` of `n` steps.
fn time(i: usize, n: usize) -> f64 {
	match i == n {
		true => 0.0,
		false => (std::f64::consts::FRAC_PI_2 * i as f64 / n as f64)
			.cos()
			.powi(2),
	}
}

/// The integral from `a` to `b` of the polynomial through values at the times `at`, up to three, as
/// their weights.
fn weights(at: &[f64], a: f64, b: f64) -> Vec<f64> {
	// (Simpson's rule is exact for a parabola)
	let points = [(a, 1.0), ((a + b) / 2.0, 4.0), (b, 1.0)];
	let one = |j: usize| -> f64 {
		let line = |t: f64| -> f64 {
			let others = at.iter().enumerate().filter(|o| o.0 != j);
			others.map(|(_, o)| (t - o) / (at[j] - o)).product()
		};
		points.iter().map(|&(t, w)| w * line(t)).sum::<f64>() * (b - a) / 6.0
	};
	(0..at.len()).map(one).collect()
}

/// [`Sampler::run`] with [`Sampler::Multistep`].
fn multistep(
	noise: &[f32],
	steps: usize,
	mut velocity: impl FnMut(usize, f32, &[f32]) -> Result<Vec<f32>, String>,
) -> Result<Vec<f32>, String> {
	// the last velocities and their times, up to three
	let mut last: Vec<(f64, Vec<f32>)> = Vec::new();
	let go = |x: &[f32], v: &[(f64, Vec<f32>)], a: f64, b: f64| -> Vec<f32> {
		let at: Vec<f64> = v.iter().map(|v| v.0).collect();
		let mut y = x.to_vec();
		for (w, (_, v)) in weights(&at, a, b).into_iter().zip(v) {
			y.iter_mut().zip(v).for_each(|(y, v)| *y += w as f32 * v);
		}
		y
	};
	// the state at the step before, and what it is thought to be now
	let (mut before, mut x) = (noise.to_vec(), noise.to_vec());
	for i in 0..steps {
		let now = time(i, steps);
		last.push((now, velocity(i, now as f32, &x)?));
		if i > 0 {
			before = go(&before, &last, time(i - 1, steps), now);
		}
		if last.len() == 3 {
			last.remove(0);
		}
		x = go(&before, &last, now, time(i + 1, steps));
	}
	Ok(x)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn second_order_from_one_to_zero() {
		// dx/dt = x has x(0) = x(1) / e
		for way in [Sampler::Multistep, |n| Sampler::Midpoint(n / 2)] {
			let off = |n| {
				let v = |_: usize, _: f32, x: &[f32]| Ok(x.to_vec());
				(way(n).run(&[1.0], v).unwrap()[0] - (-1f32).exp()).abs()
			};
			let (a, b) = (off(8), off(16));
			assert!(a < 8e-3 && b < a / 3.0, "{:?}: {a} {b}", way(8));
		}
	}

	#[test]
	fn times() {
		let t = Sampler::Multistep(12).evaluations();
		assert_eq!((t.len(), t[0], t[6]), (12, 1.0, 0.5));
		assert!(t.windows(2).all(|t| t[0] > t[1]) && t[11] > 0.0);
		assert!(1.0 - t[1] < 0.02 && t[11] < 0.02);
		let t = Sampler::Midpoint(16).evaluations();
		assert_eq!((t.len(), t[0], t[1], t[31]), (32, 1.0, 0.96875, 0.03125));
	}
}
