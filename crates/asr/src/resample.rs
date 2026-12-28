//! Sound at another rate: a filter with linear phase that keeps what is below nine tenths of the lower rate's
//! half and lets nothing from that half on through, 120 dB down, as `soxr` at its high quality.

/// The end of what passes, by half the lower rate.
const PASS: f64 = 0.913;
/// The filter's reach on either side, in samples of the lower rate, and the shape of its window for 120 dB.
const REACH: f64 = 90.0;
const BETA: f64 = 12.27;

fn gcd(a: usize, b: usize) -> usize {
	if b == 0 {
		a
	} else {
		gcd(b, a % b)
	}
}

/// The modified Bessel function of order 0.
fn bessel(x: f64) -> f64 {
	let (mut term, mut sum, mut n) = (1.0, 1.0, 1.0);
	while term > 1e-17 * sum {
		term *= (x / 2.0 / n).powi(2);
		sum += term;
		n += 1.0;
	}
	sum
}

/// `x` at `from` samples a second as it is at `to`.
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
	let g = gcd(from, to);
	let (up, down) = (to / g, from / g);
	// of an input sample: the lower rate, the filter's reach
	let low = (to as f64 / from as f64).min(1.0);
	let reach = REACH / low;
	let half = reach.ceil() as usize;
	let taps = 2 * half;
	let cut = low * (1.0 + PASS) / 2.0;
	let all = bessel(BETA);
	let tap = |d: f64| {
		let w = (1.0 - (d / reach).powi(2)).max(0.0).sqrt();
		let a = std::f64::consts::PI * d;
		let s = if d == 0.0 { cut } else { (a * cut).sin() / a };
		s * bessel(BETA * w) / all
	};
	// for each place between two samples the taps of those around it
	let mut table = vec![0f32; up * taps];
	let p = Out(table.as_mut_ptr());
	quant::par_for(up, |i| {
		let p = &p;
		let place = i as f64 / up as f64;
		for k in 0..taps {
			// SAFETY: a place's taps are one task's
			unsafe { *p.0.add(i * taps + k) = tap(place + half as f64 - 1.0 - k as f64) as f32 };
		}
	});
	let n = (x.len() * up).div_ceil(down);
	let mut y = vec![0f32; n];
	let p = Out(y.as_mut_ptr());
	const PART: usize = 1 << 14;
	quant::par_for(n.div_ceil(PART), |part| {
		let p = &p;
		for i in part * PART..((part + 1) * PART).min(n) {
			let at = i * down;
			let h = &table[at % up * taps..][..taps];
			// (the first sample under the filter, which may be before the sound)
			let first = (at / up) as isize + 1 - half as isize;
			let skip = (-first).max(0) as usize;
			let xs = &x[(first.max(0) as usize).min(x.len())..];
			// SAFETY: a sample is one task's
			unsafe { *p.0.add(i) = dot(&h[skip.min(taps)..], xs) };
		}
	});
	y
}

/// What the threads write, each a part of its own.
struct Out(*mut f32);
// SAFETY: as `resample` uses it
unsafe impl Sync for Out {}

/// The sum of the products of as many values as both have.
fn dot(a: &[f32], b: &[f32]) -> f32 {
	const N: usize = 16;
	let n = a.len().min(b.len());
	let (a, b) = (&a[..n], &b[..n]);
	let mut s = [0f32; N];
	let (pa, pb) = (a.chunks_exact(N), b.chunks_exact(N));
	let rest: f32 = pa
		.remainder()
		.iter()
		.zip(pb.remainder())
		.map(|(a, b)| a * b)
		.sum();
	for (a, b) in pa.zip(pb) {
		for i in 0..N {
			s[i] += a[i] * b[i];
		}
	}
	s.iter().sum::<f32>() + rest
}

#[cfg(test)]
mod tests {
	use super::*;

	fn tone(hz: f64, rate: usize, n: usize) -> Vec<f32> {
		let one = |i: usize| (std::f64::consts::TAU * hz * i as f64 / rate as f64).sin() as f32;
		(0..n).map(one).collect()
	}

	#[test]
	fn a_tone_stays_or_goes() {
		for from in [8000, 11025, 22050, 44100, 48000, 96000] {
			let n = from;
			let y = resample(&tone(440.0, from, n), from, 16000);
			assert_eq!(y.len(), 16000);
			let want = tone(440.0, 16000, 16000);
			// (the ends are heard with silence around them)
			for i in 400..15600 {
				assert!(
					(y[i] - want[i]).abs() < 3e-6,
					"{from}, {i}: {} {}",
					y[i],
					want[i]
				);
			}
			// what the new rate cannot hold is gone
			if from > 16000 {
				let y = resample(&tone(8100.0, from, n), from, 16000);
				assert!(y[400..15600].iter().all(|v| v.abs() < 3e-6), "{from}");
			}
		}
	}

	#[test]
	fn short_sounds() {
		assert!(resample(&[], 44100, 16000).is_empty());
		assert_eq!(resample(&[0.5; 3], 44100, 16000).len(), 2);
		assert_eq!(resample(&[0.5; 3], 8000, 16000).len(), 6);
	}
}
