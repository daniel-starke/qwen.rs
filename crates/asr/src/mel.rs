//! What the model takes of a sound: pieces of up to 35 seconds, cut where it is quiet, and of each one the
//! logarithms of 128 bands' energies every 10 ms, each band with a mean of 0 and a deviation of 1.

use std::ops::Range;
use std::sync::OnceLock;

use quant::fft::Transform;
use quant::lanes;

use crate::noise;
use crate::sound::RATE;

/// Bands, and samples from one frame to the next.
pub const BANDS: usize = 128;
pub const HOP: usize = 160;
/// Samples of a piece at most, and those before that end among which it is cut.
pub const PIECE: usize = 35 * RATE;
const SEARCH: usize = 5 * RATE;
/// Samples whose energy tells how quiet a place is.
const QUIET: usize = 1600;
/// Samples of a window, and of its transform.
const WINDOW: usize = 400;
const FFT: usize = 512;
/// Samples of silence around a piece, and frames whose spectra are computed together.
const SILENCE: usize = WINDOW;
const AT_ONCE: usize = 16;
/// The noise that is added, and how much of a sample is taken off the next one.
const DITHER: f32 = 1e-5;
const EMPHASIS: f32 = 0.97;
/// What keeps the logarithm and the deviation from 0.
const LEAST: f32 = 1.0 / (1 << 24) as f32;
const EPS: f32 = 1e-5;
/// Frames that have a deviation.
const FRAMES: usize = 2;

/// The pieces that a sound is written down in, one after the other. A sound that is too short to hold
/// anything has none.
pub fn pieces(x: &[f32]) -> Vec<Range<usize>> {
	let mut all = Vec::new();
	let mut at = 0;
	while x.len() - at > PIECE {
		let end = at + PIECE;
		let cut = quietest(x, end - SEARCH..end);
		all.push(at..cut);
		at = cut;
	}
	all.push(at..x.len());
	all.retain(|r| r.len() / HOP >= FRAMES);
	all
}

/// Where the quietest tenth of a second of `r` begins.
fn quietest(x: &[f32], r: Range<usize>) -> usize {
	let power = |i: &usize| x[*i..i + QUIET].iter().map(|v| v * v).sum::<f32>();
	let starts = (r.start..r.end - QUIET).step_by(QUIET);
	let mut best = (f32::INFINITY, r.start);
	for i in starts {
		let p = power(&i);
		if p < best.0 {
			best = (p, i);
		}
	}
	best.1
}

/// The features of a piece.
#[derive(Debug, Clone, PartialEq)]
pub struct Mel {
	/// `[frames][BANDS]`
	pub v: Vec<f32>,
	pub frames: usize,
}

/// What is the same for all pieces.
struct Tables {
	fft: Transform,
	window: Vec<f32>,
	/// for each band its first line and the weights from there on
	bands: Vec<(usize, Vec<f32>)>,
}

/// Hertz by the scale of Slaney's auditory toolbox: even up to 1000, by ratios beyond.
fn hertz(m: f64) -> f64 {
	match m < 15.0 {
		true => m * 200.0 / 3.0,
		false => 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp(),
	}
}

fn tables() -> &'static Tables {
	static ALL: OnceLock<Tables> = OnceLock::new();
	ALL.get_or_init(|| {
		let most = 15.0 + 27.0 * 8f64.ln() / 6.4f64.ln();
		let edge = |i: usize| hertz(most * i as f64 / (BANDS + 1) as f64);
		let line = RATE as f64 / FFT as f64;
		let band = |b: usize| {
			let [lo, mid, hi] = [b, b + 1, b + 2].map(edge);
			let of = |k: usize| {
				let f = k as f64 * line;
				let v = ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid));
				(v.max(0.0) * 2.0 / (hi - lo)) as f32
			};
			let first = (lo / line) as usize;
			let last = ((hi / line).ceil() as usize).min(FFT / 2);
			(first, (first..=last).map(of).collect())
		};
		let window = |i: usize| {
			let a = std::f64::consts::TAU * i as f64 / (WINDOW - 1) as f64;
			(0.5 - 0.5 * a.cos()) as f32
		};
		Tables {
			fft: Transform::new(FFT),
			window: (0..WINDOW).map(window).collect(),
			bands: (0..BANDS).map(band).collect(),
		}
	})
}

/// The features of the piece `x`, of [`FRAMES`] frames at least.
pub fn features(x: &[f32]) -> Mel {
	#[cfg(target_arch = "x86_64")]
	if std::is_x86_feature_detected!("avx2") {
		#[target_feature(enable = "avx2")]
		fn vectors(x: &[f32]) -> Mel {
			made(x)
		}
		// SAFETY: the feature is checked
		return unsafe { vectors(x) };
	}
	made(x)
}

#[inline(always)]
fn made(x: &[f32]) -> Mel {
	let t = tables();
	// (with silence before the sound and behind it: a window's middle is where its frame begins)
	let mut own = vec![0f32; x.len() + 2 * SILENCE];
	let within = &mut own[SILENCE..][..x.len()];
	noise::noise(within);
	for (n, x) in within.iter_mut().zip(x) {
		*n = x + DITHER * *n;
	}
	for i in (1..x.len()).rev() {
		within[i] -= EMPHASIS * within[i - 1];
	}
	let frames = x.len() / HOP;
	let mut v = vec![0f32; frames * BANDS];
	let mut z = [[[0f32; 8]; 2]; FFT];
	let mut power = [[[0f32; 8]; 2]; FFT / 2 + 1];
	for (i, to) in v.chunks_mut(AT_ONCE * BANDS).enumerate() {
		// two frames are the real and the imaginary part of one transform, and eight of these go at once
		let first = i * AT_ONCE * HOP + SILENCE - WINDOW / 2;
		for f in 0..AT_ONCE {
			// (behind the last frame there may be nothing)
			let from = own.get(first + f * HOP..).unwrap_or(&[]);
			let of = |k: usize| from.get(k).copied().unwrap_or(0.0);
			for (k, (z, w)) in z.iter_mut().zip(&t.window).enumerate() {
				z[f % 2][f / 2] = of(k) * w;
			}
		}
		z[WINDOW..].fill([[0.0; 8]; 2]);
		t.fft.run8(&mut z);
		for (k, p) in power.iter_mut().enumerate() {
			let (a, b) = (z[k], z[(FFT - k) % FFT]);
			for l in 0..8 {
				// the real frame's line is half of a + b*, the imaginary one's half of a - b* turned
				let sum = [a[0][l] + b[0][l], a[1][l] - b[1][l]];
				let off = [a[0][l] - b[0][l], a[1][l] + b[1][l]];
				p[0][l] = 0.25 * (sum[0] * sum[0] + sum[1] * sum[1]);
				p[1][l] = 0.25 * (off[0] * off[0] + off[1] * off[1]);
			}
		}
		for (b, (first, w)) in t.bands.iter().enumerate() {
			let mut all = [[LEAST; 8]; 2];
			for (p, w) in power[*first..].iter().zip(w) {
				for (all, p) in all.iter_mut().zip(p) {
					*all = lanes::map2(*all, *p, |a, p| a + p * w);
				}
			}
			let all = all.map(|a| lanes::map(a, lanes::ln));
			for (f, row) in to.chunks_exact_mut(BANDS).enumerate() {
				row[b] = all[f % 2][f / 2];
			}
		}
	}
	let mut m = Mel { v, frames };
	m.normalize();
	m
}

impl Mel {
	/// Each band with a mean of 0 and a deviation of 1.
	#[inline(always)]
	fn normalize(&mut self) {
		let (v, frames) = (&mut self.v, self.frames as f64);
		let (mut mean, mut off) = ([0f64; BANDS], [0f64; BANDS]);
		for row in v.as_chunks::<BANDS>().0 {
			mean.iter_mut().zip(row).for_each(|(m, v)| *m += *v as f64);
		}
		mean.iter_mut().for_each(|m| *m /= frames);
		for row in v.as_chunks::<BANDS>().0 {
			for ((o, m), v) in off.iter_mut().zip(&mean).zip(row) {
				*o += (*v as f64 - m) * (*v as f64 - m);
			}
		}
		let deviation = off.map(|o| (o / (frames - 1.0)).sqrt() as f32 + EPS);
		let mean = mean.map(|m| m as f32);
		for row in v.as_chunks_mut::<BANDS>().0 {
			for ((v, m), d) in row.iter_mut().zip(&mean).zip(&deviation) {
				*v = (*v - m) / d;
			}
		}
	}

	/// The features of a part of the piece, as if it were one by itself.
	pub fn part(&self, r: Range<usize>) -> Mel {
		let mut m = Mel {
			v: self.v[r.start * BANDS..r.end * BANDS].to_vec(),
			frames: r.len(),
		};
		m.normalize();
		m
	}

	/// How loud each frame is, the mean over the bands.
	pub fn loudness(&self) -> Vec<f32> {
		let mean = |f: &[f32]| f.iter().sum::<f32>() / BANDS as f32;
		self.v.chunks_exact(BANDS).map(mean).collect()
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_long_sound_is_cut_where_it_is_quiet() {
		let mut x = vec![0.5f32; 80 * RATE];
		// (the search goes in steps of a tenth of a second from 30 s on)
		x[32 * RATE..32 * RATE + QUIET].fill(0.01);
		let all = pieces(&x);
		assert_eq!(all[0], 0..32 * RATE);
		// equally loud everywhere: the first place
		assert_eq!(all[1], 32 * RATE..62 * RATE);
		assert_eq!(all[2], 62 * RATE..80 * RATE);
		assert_eq!(pieces(&x[..PIECE]).len(), 1);
		assert_eq!(pieces(&x[..PIECE + 1]).len(), 2);
		assert!(pieces(&x[..HOP]).is_empty() && pieces(&[]).is_empty());
	}

	#[test]
	fn bands_are_normalized() {
		let n = 3 * RATE;
		let x: Vec<f32> = (0..n)
			.map(|i| ((i * i) as f32 * 1e-4).sin() * 0.3)
			.collect();
		let m = features(&x);
		assert_eq!((m.frames, m.v.len()), (300, 300 * BANDS));
		for b in [0, 64, 127] {
			let of: Vec<f32> = m.v.iter().skip(b).step_by(BANDS).copied().collect();
			let mean = of.iter().sum::<f32>() / 300.0;
			let off = of.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 299.0;
			assert!(
				mean.abs() < 1e-4 && (off - 1.0).abs() < 1e-3,
				"{b}: {mean} {off}"
			);
		}
		// silence is no trouble
		assert!(features(&[0.0; 1600]).v.iter().all(|v| v.is_finite()));
	}
}
