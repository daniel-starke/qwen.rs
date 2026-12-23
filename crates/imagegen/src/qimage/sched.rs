//! Flow-matching Euler schedule (diffusers `FlowMatchEulerDiscreteScheduler`
//! as `QwenImage21Pipeline` drives it).
//!
//! Turbo saves its 8 sigmas in `model_index.json` `sample_sigmas`; with the
//! scheduler's `use_dynamic_shifting: false` and `shift: 1` they are used as
//! given (a step count does not change them). The base model (no
//! `sample_sigmas`) takes `linspace(1, 1 / n, n)` and the exponential shift
//! with `mu` interpolated from the image's token count. A terminal 0 is
//! appended. Computed in f32 like the scheduler's tensors.

use super::config::SchedCfg;

/// The sigmas Turbo saves.
const TURBO: [f64; 8] = [
	1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
];

/// A step after Turbo's saved ones: the last of them is at 0.41, and the jump from there to 0
/// leaves a fine dot pattern and smooths texture away (waxy skin, soft fur), with float weights
/// too; a step at 0.3 keeps the composition and removes both. 0.2 / 0.1: harsher / weaker
/// (`docs/image.md` "Steps").
pub const REFINE_SIGMA: f32 = 0.3;

/// The saved step that the default Turbo schedule leaves out for it, 0.895: its neighbours are
/// 0.03 and 0.05 away, and the image without it differs less from the one with all of them
/// than float rounding makes it.
const SPARE: usize = 4;

/// Turbo in 7 steps, on request only: sigmas and [`Schedule::ahead`]. The first steps, in which
/// the composition forms, are the default's; two steps that look ahead stand for its last three.
/// Whole images hardly differ, but letters of a few pixels fray, now and then into others
/// (`docs/image.md` "Steps").
const FAST: [(f32, f32); 7] = [
	(1.0, 0.0),
	(0.978453, 0.0),
	(0.95418, 0.0),
	(0.926626, 0.0),
	(0.845148, 0.0),
	(0.69, 0.21),
	(0.33, 0.3),
];

/// In 6, on request only: one step less where the composition forms, which moves it a little.
const FASTER: [(f32, f32); 6] = [
	(1.0, 0.0),
	(0.978453, 0.0),
	(0.95, 0.0),
	(0.89, 0.0),
	(0.69, 0.25),
	(0.31, 0.3),
];

pub struct Schedule {
	/// `n + 1` sigmas, the last 0.
	pub sigmas: Vec<f32>,
	/// What a step adds to its velocity of the difference to the one before it (a two-step
	/// method); steps without an entry add nothing.
	pub ahead: Vec<f32>,
}

impl Schedule {
	pub fn new(
		cfg: &SchedCfg,
		sample: Option<&[f64]>,
		steps: usize,
		image_tokens: usize,
	) -> Schedule {
		let mut s: Vec<f32> = match sample {
			Some(v) => v.iter().map(|&x| x as f32).collect(),
			None => (0..steps)
				.map(|i| {
					let a = 1.0f64;
					let b = 1.0 / steps as f64;
					(a + (b - a) * i as f64 / (steps.max(2) - 1) as f64) as f32
				})
				.collect(),
		};
		if cfg.dynamic {
			let m = (cfg.max_shift - cfg.base_shift) / (cfg.max_seq - cfg.base_seq);
			let mu = image_tokens as f64 * m + (cfg.base_shift - m * cfg.base_seq);
			let e = mu.exp();
			for v in &mut s {
				*v = (e / (e + (1.0 / *v as f64 - 1.0))) as f32;
			}
		} else {
			let sh = cfg.shift as f32;
			for v in &mut s {
				*v = sh * *v / (1.0 + (sh - 1.0) * *v);
			}
		}
		if let Some(term) = cfg.shift_terminal {
			let last = *s.last().unwrap() as f64;
			let k = (1.0 - last) / (1.0 - term);
			for v in &mut s {
				*v = (1.0 - (1.0 - *v as f64) / k) as f32;
			}
		}
		s.push(0.0);
		Schedule::plain(s)
	}

	/// Euler steps over `sigmas`.
	pub fn plain(sigmas: Vec<f32>) -> Schedule {
		Schedule {
			sigmas,
			ahead: Vec::new(),
		}
	}

	/// A job's schedule for `steps` (0 = the default). With `sample_sigmas`
	/// (Turbo): the default is those sigmas with a step at [`REFINE_SIGMA`]
	/// inside the last interval in place of the one numbered [`SPARE`] (8 steps),
	/// `sample.len()` gives them as saved, one more the saved ones and that
	/// step, 7 and 6 of Turbo's own [`FAST`] and [`FASTER`], any other count resamples the saved
	/// curve ([`Schedule::resample`]: changes the composition, harsher from ~12
	/// on). Without: `steps` (default 40) as [`Schedule::new`].
	pub fn for_steps(
		cfg: &SchedCfg,
		sample: Option<&[f64]>,
		steps: usize,
		image_tokens: usize,
	) -> Schedule {
		let Some(v) = sample else {
			return Schedule::new(cfg, None, if steps == 0 { 40 } else { steps }, image_tokens);
		};
		let mut s = Schedule::new(cfg, sample, steps, image_tokens);
		let n = v.len();
		let own: Option<&[(f32, f32)]> = match steps {
			_ if v != TURBO => None,
			7 => Some(&FAST),
			6 => Some(&FASTER),
			_ => None,
		};
		if let Some(own) = own {
			Schedule {
				sigmas: own.iter().map(|s| s.0).chain([0.0]).collect(),
				ahead: own.iter().map(|s| s.1).collect(),
			}
		} else if steps == 0 || steps == n + 1 {
			if REFINE_SIGMA < s.sigmas[n - 1] {
				s.sigmas.insert(n, REFINE_SIGMA);
				if steps == 0 && n > SPARE + 1 {
					s.sigmas.remove(SPARE);
				}
			}
			s
		} else if steps == n {
			s
		} else {
			s.resample(steps)
		}
	}

	/// The same curve at `n` steps: the sigmas (terminal 0 included) as a
	/// piecewise-linear function of the step fraction, sampled at `j / n`.
	pub fn resample(&self, n: usize) -> Schedule {
		let m = self.steps();
		let mut s: Vec<f32> = (0..n)
			.map(|j| {
				let u = j as f64 * m as f64 / n as f64;
				let k = (u.floor() as usize).min(m - 1);
				let f = u - k as f64;
				(self.sigmas[k] as f64 * (1.0 - f) + self.sigmas[k + 1] as f64 * f) as f32
			})
			.collect();
		s.push(0.0);
		Schedule::plain(s)
	}

	pub fn steps(&self) -> usize {
		self.sigmas.len() - 1
	}

	/// The transformer's timestep at step `i`: `sigma * 1000 / 1000` in f32
	/// (the pipeline hands the scheduler's `timesteps / 1000`).
	pub fn t(&self, i: usize, train_steps: f64) -> f32 {
		let ts = self.sigmas[i] * train_steps as f32;
		ts / train_steps as f32
	}

	/// Step `i` with its velocity `v` and that of the step before, `last` (empty at the first):
	/// `x += (sigma[i+1] - sigma[i]) (v + ahead[i] (v - last))`.
	pub fn step(&self, i: usize, x: &mut [f32], v: &[f32], last: &[f32]) {
		let d = self.sigmas[i + 1] - self.sigmas[i];
		let r = self.ahead.get(i).copied().unwrap_or(0.0);
		if r == 0.0 {
			for (a, &b) in x.iter_mut().zip(v) {
				*a += d * b;
			}
			return;
		}
		assert_eq!(last.len(), v.len(), "the velocity of the step before");
		for ((a, &b), &l) in x.iter_mut().zip(v).zip(last) {
			*a += d * (b + r * (b - l));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn cfg() -> SchedCfg {
		SchedCfg {
			train_steps: 1000.0,
			shift: 1.0,
			dynamic: false,
			base_seq: 256.0,
			max_seq: 8192.0,
			base_shift: 0.5,
			max_shift: 0.9,
			shift_terminal: None,
		}
	}

	#[test]
	fn turbo_default_refines_in_eight_steps() {
		let of = |n| Schedule::for_steps(&cfg(), Some(&TURBO), n, 4096);
		let mut nine = of(9).sigmas;
		assert_eq!(nine.len(), 10);
		assert_eq!(nine[7..], [0.414568, REFINE_SIGMA, 0.0]);
		let s = of(0);
		assert_eq!((s.steps(), s.ahead.len()), (8, 0));
		assert_eq!(nine.remove(SPARE), 0.89508);
		assert_eq!(s.sigmas, nine);
	}

	#[test]
	fn fewer_steps_look_ahead_at_the_end() {
		for steps in [7, 6] {
			let s = Schedule::for_steps(&cfg(), Some(&TURBO), steps, 4096);
			assert_eq!((s.steps(), s.ahead.len()), (steps, steps));
			assert!(s.sigmas.windows(2).all(|w| w[0] > w[1]));
			let ahead = s.ahead.iter().map(|a| *a > 0.0);
			assert!(ahead.eq((0..steps).map(|i| i >= steps - 2)));
		}
	}

	#[test]
	fn a_step_looks_ahead_along_the_last_two_velocities() {
		let s = Schedule {
			sigmas: vec![1.0, 0.5, 0.0],
			ahead: vec![0.0, 0.5],
		};
		let mut x = [1.0f32, 2.0];
		s.step(0, &mut x, &[2.0, 0.0], &[]);
		assert_eq!(x, [0.0, 2.0]);
		s.step(1, &mut x, &[1.0, 2.0], &[2.0, 0.0]);
		assert_eq!(x, [-0.25, 0.5]);
	}

	#[test]
	fn other_saved_sigmas_get_a_refinement_step() {
		let own = [1.0, 0.8, 0.5];
		let s = Schedule::for_steps(&cfg(), Some(&own), 0, 4096);
		assert_eq!(s.sigmas, [1.0, 0.8, 0.5, REFINE_SIGMA, 0.0]);
	}

	#[test]
	fn turbo_eight_is_the_saved_schedule() {
		let s = Schedule::for_steps(&cfg(), Some(&TURBO), 8, 4096);
		let want: Vec<f32> = TURBO.iter().map(|&x| x as f32).chain([0.0]).collect();
		assert_eq!(s.sigmas, want);
	}

	#[test]
	fn other_counts_resample_the_curve() {
		let s = Schedule::for_steps(&cfg(), Some(&TURBO), 16, 4096);
		assert_eq!(s.steps(), 16);
		assert_eq!(s.sigmas[0], 1.0);
		assert_eq!(s.sigmas[2], 0.978453);
		assert!(s.sigmas.windows(2).all(|w| w[0] > w[1]));
	}

	#[test]
	fn base_model_default_is_forty() {
		assert_eq!(Schedule::for_steps(&cfg(), None, 0, 4096).steps(), 40);
		assert_eq!(Schedule::for_steps(&cfg(), None, 20, 4096).steps(), 20);
	}
}
