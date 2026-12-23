//! What is played in a finished song, as notes for a MIDI file ([`crate::midi::played`]): the score's melodies
//! where they are heard, the chords as they are struck, the bass line and the drums, each as loud as in the sound.
//!
//! The score says which notes the melodies have, which chord and key there is and where the bars are; the rest is
//! filtered out of the sound. Tones and noise are parted by medians over time and frequency. Tones are taken apart
//! into pitches with fixed spectra ([`tones`]), the bass is followed by its period below 260 Hz ([`bass`]), drums are
//! told by where noise begins in three bands and by how often a place of the bar is struck. No part of this is a
//! trained model: a kick may be taken for a bass note, and chords can have a wrong note.

use crate::abc::{Tune, WHOLE};
use crate::instruments::{loudness, Band, VOICE};
use crate::midi::{self, Clock, Part, Struck};
use crate::spectrum::{filtered, levels, low_pass, peaks, quantile, Map};
use crate::SAMPLES;

/// Steps a second of what pitches there are, and of attacks.
const TONES: usize = 50;
const ATTACKS: usize = 200;
/// The pitches that tones are taken apart into.
const LOW: usize = 28;
const HIGH: usize = 97;
/// The bass's.
const BASS: std::ops::Range<usize> = 28..53;
/// The chords'.
const CHORDS: std::ops::Range<usize> = 46..82;
/// Overtones that a note may be mistaken for, in semitones over it.
const OVER: [usize; 4] = [12, 19, 24, 28];

/// What the measured loudness of each kind of notes is off, in dB, by what nineteen songs sound like when their
/// notes are played again.
const CHORDS_OFF: f32 = 6.0;
const BASS_OFF: f32 = -1.5;
/// The bass notes of an instrument that has chords too.
const LEFT_HAND_OFF: f32 = -6.5;

/// A drum: its key in General MIDI, how far an attack has to stand out, the loudness of a stroke of velocity 100
/// with what the measured one is off.
struct Drum {
	key: u8,
	least: f32,
	loudness: f32,
}
const KICK: Drum = Drum {
	key: 36,
	least: 2.6,
	loudness: -28.4 - 3.0,
};
const SNARE: Drum = Drum {
	key: 38,
	least: 2.8,
	loudness: -22.2 + 10.5,
};
const HAT: Drum = Drum {
	key: 42,
	least: 1.7,
	loudness: -30.0 + 6.0,
};
/// The snare's loudness against the whole sound's from which on there are drums, if the description names them
/// and if it does not say.
const DRUMS: f32 = -12.0;
const DRUMS_UNSAID: f32 = -3.0;

fn hertz(pitch: usize) -> f64 {
	440.0 * 2f64.powf((pitch as f64 - 69.0) / 12.0)
}

/// How loud a tone of `f` Hz is heard against one of 1 kHz (the A curve).
fn heard(f: f64) -> f64 {
	let q = f.max(1.0).powi(2);
	let low = ((q + 107.7f64.powi(2)) * (q + 737.9f64.powi(2))).sqrt();
	1.26 * 12194f64.powi(2) * q * q / ((q + 20.6f64.powi(2)) * low * (q + 12194f64.powi(2)))
}

fn db(energy: f64) -> f32 {
	(10.0 * (energy + 1e-12).log10()) as f32
}

/// `[0, 0]`, then how far each value is over the one two steps before.
fn rises(x: &[f32]) -> Vec<f32> {
	let up = x.windows(3).map(|w| (w[2] - w[0]).max(0.0));
	[0.0; 2].into_iter().chain(up).collect()
}

/// How much of each pitch from [`LOW`] on there is, by [`TONES`] steps a second, and the energy in dB of one unit
/// of each.
struct Tones {
	of: Map,
	unit: Vec<f32>,
}

/// The spectrum of a pitch: pieces of it and the bins that they begin at.
type Pieces = Vec<(usize, Vec<f32>)>;

fn tones(x: &[f32]) -> Tones {
	const N: usize = 8192;
	const WIDTH: usize = 1024;
	let hz = SAMPLES as f64 / N as f64;
	// tones last over time, attacks and noise go over all frequencies
	let mut s = levels(x, N, SAMPLES / TONES, WIDTH);
	let (long, wide) = (s.median_time(4), s.median_width(12));
	s.fill_with(|t, k, v| {
		let (a, b) = (long.row(t)[k].powi(2), wide.row(t)[k].powi(2));
		v * a / (a + b + 1e-12) + 1e-7
	});
	drop((long, wide));

	// two spectra for each pitch, whose overtones fall slowly and fast
	let spectrum = |pitch: usize, fall: f64| -> Pieces {
		let mut one = vec![0f64; WIDTH];
		let mut pieces = Vec::new();
		for h in 1..=12 {
			let f = hertz(pitch) * h as f64;
			let wide = 4.0 + 0.004 * f;
			let from = ((f - 4.0 * wide) / hz).max(0.0) as usize;
			let to = (((f + 4.0 * wide) / hz) as usize + 1).min(WIDTH);
			for (k, v) in one.iter_mut().enumerate().take(to).skip(from) {
				let d = (k as f64 * hz - f) / wide;
				*v += (h as f64).powf(-fall) * (-0.5 * d * d).exp();
			}
			match pieces.last_mut() {
				Some((_, end)) if *end >= from => *end = to.max(*end),
				_ if from < to => pieces.push((from, to)),
				_ => {}
			}
		}
		let all: f64 = one.iter().sum();
		let cut =
			|(a, b): (usize, usize)| (a, one[a..b].iter().map(|v| (v / all) as f32).collect());
		pieces.into_iter().map(cut).collect()
	};
	let spectra: Vec<Pieces> = (LOW..HIGH)
		.flat_map(|p| [spectrum(p, 0.7), spectrum(p, 1.6)])
		.collect();
	let unit = spectra.chunks_exact(2).map(|two| {
		let mut mean = vec![0f64; WIDTH];
		for (from, v) in two.iter().flatten() {
			let to = mean[*from..].iter_mut();
			to.zip(v).for_each(|(m, v)| *m += *v as f64 / 2.0);
		}
		let heard = mean
			.iter()
			.enumerate()
			.map(|(k, m)| (m * heard(k as f64 * hz)).powi(2));
		db(heard.sum::<f64>() * 1.5)
	});
	let unit = unit.collect();

	// the amounts that explain a step's spectrum best, by the rule of Lee and Seung
	let mut of = Map::new(s.rows, HIGH - LOW);
	of.fill(|t, out| {
		let v = s.row(t);
		let mut much = vec![v.iter().sum::<f32>() / spectra.len() as f32; spectra.len()];
		let mut y = vec![0f32; WIDTH];
		for _ in 0..40 {
			y.fill(1e-7);
			for (a, spectrum) in much.iter().zip(&spectra) {
				for (from, piece) in spectrum {
					let to = y[*from..].iter_mut();
					to.zip(piece).for_each(|(y, p)| *y += a * p);
				}
			}
			y.iter_mut().zip(v).for_each(|(y, v)| *y = v / *y);
			for (a, spectrum) in much.iter_mut().zip(&spectra) {
				let sum: f32 = spectrum
					.iter()
					.map(|(from, piece)| {
						let y = &y[*from..];
						piece.iter().zip(y).map(|(p, y)| p * y).sum::<f32>()
					})
					.sum();
				*a *= sum / 1.02;
			}
		}
		for (o, two) in out.iter_mut().zip(much.chunks_exact(2)) {
			*o = two[0] + two[1];
		}
	});
	Tones { of, unit }
}

impl Tones {
	fn step(&self, at: f64) -> usize {
		((at * TONES as f64).round().max(0.0) as usize).min(self.of.rows - 1)
	}

	fn at(&self, pitch: usize, step: usize) -> f32 {
		self.of.row(step)[pitch - LOW]
	}

	/// How much of `pitch` there is from `from` to `to`.
	fn much(&self, pitch: usize, from: f64, to: f64) -> f32 {
		if !(LOW..HIGH).contains(&pitch) {
			return 0.0;
		}
		let (a, b) = (self.step(from), self.step(to));
		let all = (a..=a.max(b)).map(|t| self.at(pitch, t)).collect();
		quantile(all, 0.8)
	}

	fn mean(&self, pitch: usize, from: f64, to: f64) -> f32 {
		let (a, b) = (self.step(from), self.step(to));
		(a..=b).map(|t| self.at(pitch, t)).sum::<f32>() / (b + 1 - a) as f32
	}

	fn level(&self, pitch: usize, much: f32) -> f32 {
		20.0 * much.max(1e-9).log10() + self.unit[pitch - LOW]
	}
}

/// A note of the score: from when to when in seconds, and its pitch.
type Written = (f64, f64, usize);

/// How much later the score is than the sound, by the score's time.
struct Offset(Vec<(f64, f64)>);

impl Offset {
	/// By where the pitches of the score's melodies, and less so of its chords, begin to sound.
	fn find(tones: &Tones, melody: &[Written], chords: &[Written], bar: f64, last: f64) -> Offset {
		const FROM: isize = -(TONES as isize);
		const TO: isize = 3 * TONES as isize;
		/// steps from one stretch to the next at most, and what each costs
		const MOVE: usize = 6;
		const COST: f32 = 0.6;
		let n = (TO - FROM + 1) as usize;
		let span = (4.0 / bar).round().max(1.0) * bar;
		let stretches = (((last + 3.0) / span).ceil() as usize).max(1);
		let (rows, width) = (tones.of.rows, tones.of.width);
		let floor: Vec<f32> = (0..width)
			.map(|p| quantile((0..rows).map(|t| tones.of.row(t)[p]).collect(), 0.6))
			.collect();
		let floor = quantile(floor, 0.6).max(1e-9);
		// sums over time, for means
		let mut sums = vec![0f64; (rows + 1) * width];
		for t in 0..rows {
			for p in 0..width {
				let v = (tones.of.row(t)[p] + floor).ln() as f64;
				sums[(t + 1) * width + p] = sums[t * width + p] + v;
			}
		}
		let mean = |p: usize, a: isize, b: isize| {
			let (a, b) = (a.clamp(0, rows as isize - 1), b.clamp(1, rows as isize));
			let (a, b) = (a as usize, (b as usize).max(a as usize + 1));
			((sums[b * width + p] - sums[a * width + p]) / (b - a) as f64) as f32
		};
		let mut fits = vec![vec![0f32; n]; stretches];
		let mut told = vec![false; stretches];
		let mut count = |notes: &[Written], weight: f32, octaves: &[usize]| {
			for &(at, _, pitch) in notes {
				let g = (at / span) as usize;
				for p in octaves.iter().map(|o| pitch + o) {
					if g >= stretches || !(LOW..HIGH).contains(&p) {
						continue;
					}
					let t = (at * TONES as f64).round() as isize;
					for (i, fit) in fits[g].iter_mut().enumerate() {
						let t = t - (FROM + i as isize);
						let up = mean(p - LOW, t + 1, t + 6) - mean(p - LOW, t - 6, t - 1);
						*fit += weight * up.clamp(0.0, 2.5);
					}
					told[g] |= weight == 1.0;
				}
			}
		};
		count(melody, 1.0, &[0]);
		count(chords, 0.25, &[0, 12]);

		// the best way through all stretches
		let mut best = fits[0].clone();
		let mut came = Vec::new();
		for fit in &fits[1..] {
			let from: Vec<usize> = (0..n)
				.map(|i| {
					let near = i.saturating_sub(MOVE)..(i + MOVE + 1).min(n);
					let worth = |j: usize| best[j] - COST * i.abs_diff(j) as f32;
					near.max_by(|a, b| worth(*a).total_cmp(&worth(*b)))
						.unwrap_or(i)
				})
				.collect();
			best = (0..n)
				.map(|i| best[from[i]] - COST * i.abs_diff(from[i]) as f32 + fit[i])
				.collect();
			came.push(from);
		}
		let mut i = (0..n)
			.max_by(|a, b| best[*a].total_cmp(&best[*b]))
			.unwrap_or(0);
		let mut way = vec![i];
		for from in came.iter().rev() {
			i = from[i];
			way.push(i);
		}
		way.reverse();
		let point = |(g, i): (usize, usize)| {
			let o = (FROM + i as isize) as f64 / TONES as f64;
			((g as f64 + 0.5) * span, o)
		};
		let all: Vec<(f64, f64)> = way.into_iter().enumerate().map(point).collect();
		let sure: Vec<(f64, f64)> = (all.iter().zip(&told))
			.filter_map(|(p, t)| t.then_some(*p))
			.collect();
		Offset::through(if sure.len() > 1 { sure } else { all })
	}

	/// One offset or an even drift where the points are as near to it as they are exact, else the points
	/// smoothed.
	fn through(p: Vec<(f64, f64)>) -> Offset {
		let n = p.len() as f64;
		let o = |f: fn(f64, f64) -> f64, start: f64| p.iter().map(|p| p.1).fold(start, f);
		if o(f64::max, f64::MIN) - o(f64::min, f64::MAX) < 0.045 {
			let mut all: Vec<f64> = p.iter().map(|p| p.1).collect();
			all.sort_by(f64::total_cmp);
			return Offset(vec![(0.0, all[all.len() / 2])]);
		}
		let (mt, mo) = (
			p.iter().map(|p| p.0).sum::<f64>() / n,
			p.iter().map(|p| p.1).sum::<f64>() / n,
		);
		let up = p.iter().map(|p| (p.0 - mt) * (p.1 - mo)).sum::<f64>()
			/ p.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>();
		let line = |t: f64| mo + up * (t - mt);
		if p.iter().all(|p| (line(p.0) - p.1).abs() < 0.05) {
			return Offset([0.0, 1e4].map(|t| (t, line(t))).to_vec());
		}
		let at = |i: usize| p[i.min(p.len() - 1)].1;
		let smooth = |i: usize| (at(i.saturating_sub(1)) + 2.0 * at(i) + at(i + 1)) / 4.0;
		Offset((0..p.len()).map(|i| (p[i].0, smooth(i))).collect())
	}

	/// Moves the sound's time at every place of the score.
	fn later(&mut self, by: f64) {
		self.0.iter_mut().for_each(|p| p.1 -= by);
	}

	/// The sound's time at the score's.
	fn sound(&self, t: f64) -> f64 {
		let i = self.0.partition_point(|p| p.0 <= t);
		let o = match (i.checked_sub(1).map(|i| self.0[i]), self.0.get(i)) {
			(Some(a), Some(b)) => a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0),
			(Some(p), None) | (None, Some(&p)) => p.1,
			(None, None) => 0.0,
		};
		t - o
	}
}

/// The bass line: from when to when, and the pitch.
fn bass(x: &[f32]) -> Vec<Written> {
	const RATE: usize = 6000;
	const WINDOW: usize = 600;
	const HOP: usize = 60;
	/// what no note costs, and what another one does
	const NONE: f32 = 0.42;
	const OTHER: f32 = 0.55;
	let y = filtered(x, &low_pass(127, 2600.0, SAMPLES as f64), SAMPLES / RATE);
	let (high, low) = (
		low_pass(300, 260.0, RATE as f64),
		low_pass(300, 35.0, RATE as f64),
	);
	let band: Vec<f32> = high.iter().zip(&low).map(|(h, l)| h - l).collect();
	let y = filtered(&y, &band, 1);
	let period = |p: usize| RATE as f64 / hertz(p);
	let longest = period(BASS.start) as usize + 2;
	let steps = y.len().saturating_sub(WINDOW + longest) / HOP;
	if steps == 0 {
		return Vec::new();
	}
	// how far the sound is from repeating itself with the period of each pitch (the measure of YIN), and last how
	// strong it is
	let mut costs = Map::new(steps, BASS.len() + 1);
	costs.fill(|t, out| {
		let s = &y[t * HOP..][..WINDOW + longest];
		let energy = |a: usize| s[a..a + WINDOW].iter().map(|v| v * v).sum::<f32>();
		let first = energy(0);
		let (mut sum, mut moved) = (0f32, first);
		let mut d = vec![1f32; longest + 1];
		for lag in 1..longest {
			moved += s[lag + WINDOW - 1].powi(2) - s[lag - 1].powi(2);
			let same: f32 = s[..WINDOW].iter().zip(&s[lag..]).map(|(a, b)| a * b).sum();
			let off = (first + moved - 2.0 * same).max(0.0);
			sum += off;
			d[lag] = off * lag as f32 / sum.max(1e-12);
		}
		for (o, p) in out.iter_mut().zip(BASS) {
			let near = 2f64.powf(0.4 / 12.0);
			let (a, b) = (
				(period(p) / near) as usize,
				(period(p) * near).ceil() as usize,
			);
			let least = d[a..=b.min(longest)]
				.iter()
				.copied()
				.fold(f32::MAX, f32::min);
			// (twice the period is one too)
			*o = least + 0.02 * ((BASS.end - 1 - p) as f32 / 12.0);
		}
		out[BASS.len()] = (first / WINDOW as f32).sqrt();
	});
	let strong: Vec<f32> = (0..steps).map(|t| costs.row(t)[BASS.len()]).collect();
	let least = 0.08 * quantile(strong.clone(), 0.95);
	costs.fill_with(|t, p, v| match p {
		p if p == BASS.len() => NONE,
		_ if strong[t] < least => 1.0,
		_ => v,
	});
	// the cheapest way through time
	let mut best = costs.row(0).to_vec();
	let lowest = |v: &[f32]| {
		(0..v.len())
			.min_by(|a, b| v[*a].total_cmp(&v[*b]))
			.unwrap_or(0)
	};
	let mut came = Vec::with_capacity(steps);
	for t in 1..steps {
		let j = lowest(&best);
		let change = best[j] + OTHER;
		came.push(
			(0..best.len())
				.map(|i| if best[i] <= change { i } else { j })
				.collect::<Vec<_>>(),
		);
		best.iter_mut()
			.zip(costs.row(t))
			.for_each(|(b, c)| *b = b.min(change) + c);
	}
	let mut way = vec![lowest(&best)];
	for from in came.iter().rev() {
		way.push(from[way[way.len() - 1]]);
	}
	way.reverse();
	// a new stroke of the same note
	let log: Vec<f32> = strong.iter().map(|e| (e + 1e-4).ln()).collect();
	let up = |t: usize| {
		if t == 0 || t >= steps {
			0.0
		} else {
			(log[t] - log[t - 1]).max(0.0)
		}
	};
	let up: Vec<f32> = (0..steps)
		.map(|t| (t.saturating_sub(2)..t + 2).map(up).sum())
		.collect();
	let strokes = peaks(&up, 9, 0.45);
	let mut notes = Vec::new();
	let mut from = 0;
	let time = |t: usize| (t * HOP + WINDOW / 2) as f64 / RATE as f64;
	for t in 1..=steps {
		let stroke = t - from > 8 && strokes.binary_search(&t).is_ok();
		if t == steps || way[t] != way[from] || stroke {
			if way[from] < BASS.len() && t - from >= 7 {
				notes.push((time(from), time(t), BASS.start + way[from]));
			}
			from = t;
		}
	}
	notes
}

/// The attacks in a sound.
struct Attacks {
	/// what is no tone, by frequency
	noise: Map,
	/// when something in the middle begins, in seconds
	times: Vec<f64>,
	/// how the bass's range rises
	low: Vec<f32>,
	/// the whole sound's mean energy as it is heard
	all: f64,
}

const WINDOW: usize = 1024;

fn bins(from: f64, to: f64) -> std::ops::Range<usize> {
	let bin = |f: f64| (f * WINDOW as f64 / SAMPLES as f64).ceil() as usize;
	bin(from)..bin(to)
}

impl Attacks {
	fn find(x: &[f32]) -> Attacks {
		let mut s = levels(x, WINDOW, SAMPLES / ATTACKS, WINDOW / 2 + 1);
		let heard: Vec<f64> = (0..s.width)
			.map(|k| heard(k as f64 * SAMPLES as f64 / WINDOW as f64))
			.collect();
		let energy = |v: (&f32, &f64)| (*v.0 as f64 * v.1).powi(2);
		let all = (0..s.rows).map(|t| s.row(t).iter().zip(&heard).map(energy).sum::<f64>());
		let all = all.sum::<f64>() / s.rows as f64;
		let up = |bins: std::ops::Range<usize>| {
			let mut on = Map::new(s.rows, 1);
			on.fill(|t, o| {
				let Some(before) = t.checked_sub(2) else {
					return;
				};
				let (a, b) = (&s.row(before)[bins.clone()], &s.row(t)[bins.clone()]);
				let up =
					|(a, b): (&f32, &f32)| ((300.0 * b).ln_1p() - (300.0 * a).ln_1p()).max(0.0);
				o[0] = a.iter().zip(b).map(up).sum::<f32>() / a.len() as f32;
			});
			on.v
		};
		let (on, low) = (up(bins(180.0, 5000.0)), up(bins(40.0, 400.0)));
		let (mean, spread) = spread(&on);
		let times = peaks(&on, 10, mean + 0.6 * spread);
		let (long, wide) = (s.median_time(20), s.median_width(15));
		s.fill_with(|t, k, v| {
			let (a, b) = (long.row(t)[k].powi(2), wide.row(t)[k].powi(2));
			v * b / (a + b + 1e-12)
		});
		Attacks {
			noise: s,
			times: times.iter().map(|t| *t as f64 / ATTACKS as f64).collect(),
			low,
			all,
		}
	}

	/// The attack nearest to `at` within `by`, else `at`.
	fn near(&self, at: f64, by: f64) -> f64 {
		let i = self.times.partition_point(|t| *t < at);
		let near = [
			i.checked_sub(1).map(|i| self.times[i]),
			self.times.get(i).copied(),
		];
		let near = near.into_iter().flatten().filter(|t| (t - at).abs() < by);
		near.min_by(|a, b| (a - at).abs().total_cmp(&(b - at).abs()))
			.unwrap_or(at)
	}

	/// The attack within `by` of `at` at which the bass's range rises most, else `at`.
	fn low_near(&self, at: f64, by: f64) -> f64 {
		let rise = |t: &f64| {
			let i = (t * ATTACKS as f64).round() as usize;
			let around = i.saturating_sub(3)..(i + 5).min(self.low.len());
			around.map(|i| self.low[i]).fold(0f32, f32::max)
		};
		let near = self.times.iter().copied().filter(|t| (t - at).abs() < by);
		near.max_by(|a, b| rise(a).total_cmp(&rise(b)))
			.unwrap_or(at)
	}

	/// How noise rises between two frequencies.
	fn rises(&self, from: f64, to: f64) -> Vec<f32> {
		let bins = bins(from, to);
		let much = |t: usize| {
			let all = self.noise.row(t)[bins.clone()].iter();
			all.map(|v| (300.0 * v).ln_1p()).sum::<f32>() / bins.len() as f32
		};
		rises(&(0..self.noise.rows).map(much).collect::<Vec<_>>())
	}

	/// The energy between two frequencies as it is heard around the time `at`, in dB.
	fn level(&self, from: f64, to: f64, at: f64) -> f32 {
		let i = (at * ATTACKS as f64) as usize;
		let energy = |t: usize| {
			let row = self.noise.row(t);
			let one = |k: usize| {
				let f = k as f64 * SAMPLES as f64 / WINDOW as f64;
				(row[k] as f64 * heard(f)).powi(2)
			};
			bins(from, to).map(one).sum::<f64>()
		};
		let around = i.saturating_sub(2)..(i + 8).min(self.noise.rows);
		db(around.map(energy).fold(0.0, f64::max))
	}

	/// The strokes of `drum`, which `rises` tells and whose energy lies between two frequencies. `grid` has the
	/// sixteenths in the sound's time by their number, of which `places` make a pattern.
	fn strokes(
		&self,
		drum: &Drum,
		rises: &[f32],
		energy: (f64, f64),
		(grid, places): (&[(i64, f64)], i64),
	) -> Vec<Struck> {
		let spread = spread(rises).1 + 1e-9;
		let most: Vec<(f32, f64)> = grid
			.iter()
			.map(|&(_, at)| {
				let step = |t: f64| ((t * ATTACKS as f64).max(0.0) as usize).min(rises.len());
				let near = step(at - 0.045)..(step(at + 0.045) + 1).min(rises.len());
				let top = near.rev().max_by(|a, b| rises[*a].total_cmp(&rises[*b]));
				top.map_or((0.0, at), |i| {
					(rises[i] / spread, i as f64 / ATTACKS as f64)
				})
			})
			.collect();
		// how strongly each place of the pattern is struck as a rule
		let usual: Vec<f32> = (0..places)
			.map(|p| {
				let here = grid
					.iter()
					.zip(&most)
					.filter(|(g, _)| g.0.rem_euclid(places) == p);
				quantile(here.map(|(_, m)| m.0).collect(), 0.5)
			})
			.collect();
		let top = usual.iter().copied().fold(1e-9, f32::max);
		let mut out = Vec::new();
		for (&(n, _), &(much, at)) in grid.iter().zip(&most) {
			let rule = usual[n.rem_euclid(places) as usize] / top;
			if much * (0.35 + 0.65 * rule) > drum.least {
				out.push(Struck {
					at,
					end: at + 0.05,
					pitch: drum.key,
					level: self.level(energy.0, energy.1, at) - drum.loudness,
				});
			}
		}
		out
	}
}

/// Mean and standard deviation.
fn spread(x: &[f32]) -> (f32, f32) {
	let n = x.len().max(1) as f32;
	let mean = x.iter().sum::<f32>() / n;
	let square = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
	(mean, square.sqrt())
}

/// The parts of `sound`, left and right by turns, whose score is `tune` with `bpm` quarter notes a minute at its
/// start and which `about` describes, and how the score's time goes with the sound's.
pub fn listen(tune: &Tune, bpm: Option<f64>, about: &str, sound: &[f32]) -> (Vec<Part>, Clock) {
	let gain = crate::wave::gain(sound);
	let x: Vec<f32> = sound
		.chunks_exact(2)
		.map(|s| (s[0] + s[1]) / 2.0 * gain)
		.collect();
	let last = x.len() as f64 / SAMPLES as f64;
	let band = Band::of(about);
	let time = midi::seconds(tune, bpm);

	// the score in seconds
	let voices: Vec<(&str, bool, Vec<Written>)> = tune
		.voices
		.iter()
		.filter(|v| !v.notes.is_empty())
		.map(|v| {
			let down = midi::down(v);
			let note = |n: &crate::abc::Note| {
				let p = n.pitch.saturating_sub(down) as usize;
				(time(n.at), time(n.at + n.len), p)
			};
			(&v.name[..], down > 0, v.notes.iter().map(note).collect())
		})
		.collect();
	let melody: Vec<Written> = voices.iter().flat_map(|v| v.2.clone()).collect();
	let chords: Vec<(f64, f64, Vec<u8>)> = midi::chords(tune)
		.into_iter()
		.map(|c| (time(c.at), time(c.end), c.notes))
		.collect();
	let chord_notes: Vec<Written> = chords
		.iter()
		.flat_map(|c| c.2.iter().map(|n| (c.0, c.1, midi::in_chords(*n) as usize)))
		.collect();
	let key = tune.keys.first().map_or(0, |k| k.1.sharps);
	let key = [0, 2, 4, 5, 7, 9, 11].map(|n| (key * 7 + n).rem_euclid(12) as u8);
	let (n, d) = tune.metres.first().map_or((4, 4), |m| m.1);
	let bar = WHOLE * n as i64 / d as i64;

	let tones = tones(&x);
	let attacks = Attacks::find(&x);
	let low = bass(&x);
	let mut offset = Offset::find(&tones, &melody, &chord_notes, time(bar), last);
	// (steps of tones are coarser than attacks)
	let late = melody.iter().filter_map(|n| {
		let at = offset.sound(n.0);
		let near = attacks.near(at, 0.07);
		(near != at).then_some((near - at) as f32)
	});
	offset.later(quantile(late.collect(), 0.5) as f64);
	let clock = Clock::new(tune, |t| offset.sound(time(t)), last);

	// melodies: the score's notes at their attacks
	let mut parts = Vec::new();
	let mut heard: Vec<Struck> = Vec::new();
	for (name, sung, notes) in &voices {
		let program = if *sung { VOICE } else { band.lead };
		let struck = notes.iter().filter_map(|&(at, end, p)| {
			let (from, end) = (offset.sound(at), offset.sound(end));
			if from < -0.1 || from > last - 0.05 || !(LOW..HIGH).contains(&p) {
				return None;
			}
			let at = attacks.near(from, 0.07).max(0.0);
			let to = end.min(at + 0.3);
			let much = tones.much(p, at + 0.02, to) + 0.7 * tones.much(p + 12, at + 0.02, to);
			Some(Struck {
				at,
				end: (end + at - from).max(at + 0.06),
				pitch: p as u8,
				level: tones.level(p, much) - loudness(program),
			})
		});
		let struck: Vec<Struck> = struck.collect();
		heard.extend(struck.iter().cloned());
		parts.push(Part {
			name: name.to_string(),
			program: Some(program),
			notes: struck,
		});
	}

	let mut struck = struck_chords(&tones, &attacks, &heard, &low, (&chords, &key));
	struck
		.iter_mut()
		.for_each(|n| n.level += CHORDS_OFF - loudness(band.chords));
	let low = low.iter().map(|&(at, end, p)| {
		let at = attacks.low_near(at, 0.11);
		let to = end.min(at + 0.3);
		let over = [(0, 1.0), (12, 1.0), (19, 0.6), (24, 0.4)].map(|(over, part)| {
			let much = tones.much(p + over, at + 0.03, to) * part;
			much as f64 * 10f64.powf(tones.unit[p + over - LOW] as f64 / 20.0)
		});
		let level = db(over.iter().map(|v| v * v).sum());
		let off = match band.bass {
			Some(b) => BASS_OFF - loudness(b),
			None => LEFT_HAND_OFF - loudness(band.chords),
		};
		Struck {
			at,
			end,
			pitch: p as u8,
			level: level + off,
		}
	});
	let mut line: Vec<Struck> = low.collect();
	// (one string: a note ends where the next begins, and of two at one attack the first is a slip)
	for i in 1..line.len() {
		line[i - 1].end = line[i - 1].end.min(line[i].at);
	}
	line.retain(|n| n.end - n.at > 0.04);
	if band.bass.is_none() {
		struck.append(&mut line);
	}
	parts.push(Part {
		name: midi::CHORD_TRACK.into(),
		program: Some(band.chords),
		notes: struck,
	});
	parts.push(Part {
		name: "Bass".into(),
		program: band.bass,
		notes: line,
	});
	let step = WHOLE / 16;
	let grid: Vec<(i64, f64)> = (0..)
		.map(|n| (n, offset.sound(time(n * step))))
		.take_while(|g| g.1 < last - 0.05)
		.filter(|g| g.1 >= 0.0)
		.collect();
	let places = (bar * if time(bar) < 3.0 { 2 } else { 1 } / step).max(1);
	parts.push(Part {
		name: "Drums".into(),
		program: None,
		notes: drums(&attacks, band.drums, (&grid, places)),
	});
	parts.retain(|p| !p.notes.is_empty());
	(parts, clock)
}

/// The chords as they are struck: pitches of the chord or the key that begin at an attack and are neither the
/// melody's nor the bass's nor their overtones.
fn struck_chords(
	tones: &Tones,
	attacks: &Attacks,
	melody: &[Struck],
	low: &[Written],
	(chords, key): (&[(f64, f64, Vec<u8>)], &[u8]),
) -> Vec<Struck> {
	let rows = tones.of.rows;
	let most = |t: usize| tones.of.row(t).iter().copied().fold(0.0, f32::max);
	let usual = quantile((0..rows).map(most).collect(), 0.7);
	let mut out: Vec<Struck> = Vec::new();
	for &at in &attacks.times {
		let chord = chords.iter().find(|c| c.0 - 0.05 <= at && at < c.1 - 0.05);
		let chord = chord.map_or(&[][..], |c| &c.2);
		let mut taken = [false; 128];
		let mut take = |p: usize, over: &[usize]| {
			taken[p] = true;
			over.iter().for_each(|o| taken[(p + o).min(127)] = true);
		};
		for m in melody.iter().filter(|m| m.at - 0.04 <= at && at < m.end) {
			take(m.pitch as usize, &OVER);
			take((m.pitch as usize).saturating_sub(12), &[]);
		}
		let now = low.iter().filter(|l| l.0 - 0.05 <= at && at < l.1);
		now.for_each(|l| take(l.2, &OVER[..2]));
		let mut new: Vec<(f32, usize, f32)> = Vec::new();
		for p in CHORDS {
			let class = (p % 12) as u8;
			let least = match () {
				_ if taken[p] => continue,
				_ if chord.contains(&class) => 0.09,
				_ if key.contains(&class) => 0.2,
				_ => continue,
			};
			let now = tones.mean(p, at + 0.05, at + 0.15);
			let before = tones.mean(p, at - 0.12, at - 0.03);
			if now - before > least * usual && now > 1.5 * before {
				new.push((now - before, p, now));
			}
		}
		new.sort_by(|a, b| b.0.total_cmp(&a.0));
		let mut kept: Vec<(f32, usize, f32)> = Vec::new();
		for n in new {
			let over = |k: &&(f32, usize, f32)| {
				n.1.checked_sub(k.1).is_some_and(|d| OVER.contains(&d)) && n.0 < 0.6 * k.0
			};
			if !kept.iter().any(|k| over(&k)) {
				kept.push(n);
			}
		}
		for (_, p, now) in kept.into_iter().take(5) {
			let from = tones.step(at + 0.1);
			let ends = |t: &usize| tones.at(p, *t) <= 0.3 * tones.at(p, from);
			let last = (tones.step(at) + 2 * TONES).min(rows - 1);
			let end = (from..last).find(ends).unwrap_or(last);
			out.push(Struck {
				at,
				end: (end as f64 / TONES as f64 - 0.04).max(at + 0.08),
				pitch: p as u8,
				level: tones.level(p, now),
			});
		}
	}
	// a note ends where it is struck again
	out.sort_by(|a, b| (a.pitch.cmp(&b.pitch)).then(a.at.total_cmp(&b.at)));
	for i in 1..out.len() {
		if out[i].pitch == out[i - 1].pitch {
			out[i - 1].end = out[i - 1].end.min(out[i].at - 0.005);
		}
	}
	out.retain(|n| n.end - n.at > 0.04);
	out
}

fn drums(attacks: &Attacks, said: Option<bool>, grid: (&[(i64, f64)], i64)) -> Vec<Struck> {
	let (high, low) = (attacks.rises(1500.0, 6000.0), attacks.rises(170.0, 300.0));
	let both: Vec<f32> = high
		.iter()
		.zip(&low)
		.map(|(h, l)| 0.6 * h + 0.4 * l)
		.collect();
	let mut all = attacks.strokes(&SNARE, &both, (150.0, 8000.0), grid);
	let level = quantile(all.iter().map(|s| s.level + SNARE.loudness).collect(), 0.5);
	let least = match said {
		Some(false) => return Vec::new(),
		Some(true) => DRUMS,
		None => DRUMS_UNSAID,
	};
	if all.is_empty() || level - db(attacks.all) < least {
		return Vec::new();
	}
	let kick = attacks.rises(35.0, 110.0);
	all.extend(attacks.strokes(&KICK, &kick, (30.0, 160.0), grid));
	let hat = attacks.rises(8000.0, 16_000.0);
	all.extend(attacks.strokes(&HAT, &hat, (6000.0, 16_000.0), grid));
	all
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Eight bars at 120 quarter notes a minute: a melody, a chord struck twice a bar.
	const SCORE: &str = "X:1\nM:4/4\nL:1/8\nQ:1/4=120\nV: Ins name=\"Ins Melody\"\nK:C\n\"C\"c2e2g2e2|\"F\"f2a2c'2a2|\"G\"g2b2d'2b2|\"C\"c'2g2e2c2|\"C\"c2e2g2e2|\"F\"f2a2c'2a2|\"G\"g2b2d'2b2|\"C\"c'2g2e2c2|\n";
	/// The sound begins so much later in the score.
	const EARLY: f64 = 0.5;

	struct Sound(Vec<f32>);

	impl Sound {
		/// A note with overtones that dies away.
		fn tone(&mut self, at: f64, len: f64, pitch: usize, loud: f32) {
			let from = ((at - EARLY) * SAMPLES as f64) as isize;
			for i in 0..(len * SAMPLES as f64) as isize {
				let Some(k) = usize::try_from(from + i).ok().filter(|k| *k < self.0.len()) else {
					continue;
				};
				let t = i as f64 / SAMPLES as f64;
				let one = |h: usize| {
					(std::f64::consts::TAU * hertz(pitch) * h as f64 * t).sin() / h as f64
				};
				let fade = (t * 200.0).min(1.0) * (-3.0 * t).exp() * ((len - t) * 100.0).min(1.0);
				self.0[k] += loud * ((1..6).map(one).sum::<f64>() * fade) as f32;
			}
		}

		/// Noise as a snare makes it.
		fn noise(&mut self, at: f64, loud: f32) {
			let from = ((at - EARLY) * SAMPLES as f64) as isize;
			let mut s = 1u32;
			for i in 0..SAMPLES as isize / 10 {
				s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
				let v = (s >> 8) as f32 / (1 << 23) as f32 - 1.0;
				if let Some(o) = usize::try_from(from + i)
					.ok()
					.and_then(|k| self.0.get_mut(k))
				{
					*o += loud * v * (-(i as f32) / 1500.0).exp();
				}
			}
		}

		fn stereo(&self) -> Vec<f32> {
			self.0.iter().flat_map(|v| [*v; 2]).collect()
		}
	}

	/// The score's melody, chords on the second and fourth quarter, a bass on the first and third with a note that
	/// the score does not have, and a snare on the second and fourth if `snare`.
	fn song(snare: bool) -> Vec<f32> {
		let tune = Tune::read(SCORE);
		let time = midi::seconds(&tune, None);
		let mut s = Sound(vec![0.0; (15.5 * SAMPLES as f64) as usize]);
		for n in &tune.voices[0].notes {
			s.tone(time(n.at), time(n.len), n.pitch as usize, 0.2);
		}
		for (i, c) in midi::chords(&tune).iter().enumerate() {
			let bar = 2.0 * i as f64;
			for at in [bar + 0.5, bar + 1.5] {
				for n in &c.notes {
					s.tone(at, 0.4, midi::in_chords(*n) as usize, 0.12);
				}
				if snare {
					s.noise(at, 0.3);
				}
			}
			s.tone(bar, 0.9, 36 + c.root as usize % 8, 0.3);
			s.tone(bar + 1.0, 0.9, 38, 0.3);
		}
		s.stereo()
	}

	fn part<'a>(parts: &'a [Part], name: &str) -> &'a [Struck] {
		parts
			.iter()
			.find(|p| p.name == name)
			.map_or(&[], |p| &p.notes)
	}

	#[test]
	fn a_song_is_heard() {
		let tune = Tune::read(SCORE);
		let about = "Piano melody, electric bass and drums.";
		let (parts, _) = listen(&tune, None, about, &song(true));
		// the melody where it sounds, but for the note before the beginning
		let melody = part(&parts, "Ins Melody");
		assert_eq!(melody.len(), 31);
		let near = |a: f64, b: f64| (a - b).abs() < 0.04;
		assert!(melody
			.iter()
			.zip(1..)
			.all(|(n, i)| near(n.at, i as f64 / 2.0 - EARLY)));
		// the bass with its second notes
		let low = part(&parts, "Bass");
		let second = low.iter().filter(|n| n.pitch == 38);
		assert_eq!(second.count(), 8);
		let first = (0..8).filter(|i| low.iter().any(|n| near(n.at, 2.0 * *i as f64 - EARLY)));
		assert_eq!(first.count(), 7);
		// chords where they are struck, not held from the bar's beginning
		let chords = part(&parts, "Chords");
		let on = |n: &&Struck| near((n.at + EARLY).rem_euclid(1.0), 0.5);
		assert!(chords.len() > 24 && chords.iter().filter(on).count() * 10 > chords.len() * 9);
		let drums = part(&parts, "Drums");
		let snare = |t: f64| drums.iter().any(|n| n.pitch == SNARE.key && near(n.at, t));
		let struck = (0..15).filter(|i| snare(*i as f64)).count();
		assert!(struck > 12, "{struck}");
	}

	#[test]
	fn nothing_is_made_up() {
		let tune = Tune::read(SCORE);
		let (parts, _) = listen(&tune, None, "Piano melody.", &song(false));
		assert!(part(&parts, "Drums").is_empty() && part(&parts, "Bass").is_empty());
		// low notes are the piano's
		assert!(part(&parts, "Chords").iter().any(|n| n.pitch == 38));
		let (parts, _) = listen(&tune, None, "Piano, no drums.", &song(true));
		assert!(part(&parts, "Drums").is_empty());
		// silence, and a sound of no length to speak of
		for n in [2 * SAMPLES, 2] {
			let (parts, _) = listen(&tune, None, "", &vec![0.0; n]);
			assert!(parts.iter().all(|p| p.name != "Drums"));
		}
	}

	#[test]
	fn offsets() {
		let even = Offset::through(
			(0..9)
				.map(|i| (4.0 * i as f64, 0.9 + 0.02 * (i % 2) as f64))
				.collect(),
		);
		assert_eq!((even.0.len(), even.sound(100.0)), (1, 99.1));
		let drift = Offset::through((0..9).map(|i| (4.0 * i as f64, 0.1 * i as f64)).collect());
		assert!((drift.sound(80.0) - 78.0).abs() < 1e-6);
		let bent = [0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.6, 0.9]
			.iter()
			.zip(0..)
			.map(|(o, i)| (4.0 * i as f64, *o));
		let bent = Offset::through(bent.collect());
		assert!(bent.sound(2.0) == 2.0 && bent.sound(24.0) < 23.5);
	}
}
