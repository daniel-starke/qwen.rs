//! From samples to a file: one gain for the whole song to a common loudness, a soft limit for its
//! peaks, and 24-bit WAV or FLAC.
//!
//! The loudness is that of ITU-R BS.1770 (K weighting, blocks of 400 ms, both gates). The limit works
//! at four times the sample rate, so that peaks between two samples count too.

use std::path::Path;

use crate::SAMPLES;

/// The loudness of a song, LUFS.
const TARGET: f64 = -16.0;
/// Samples between two blocks' starts of the loudness.
const STEP: usize = SAMPLES / 10;
/// The K weighting's two filters at 48 kHz: b0 b1 b2, a1 a2.
const WEIGHT: [[f64; 5]; 2] = [
	[
		1.53512485958697,
		-2.69169618940638,
		1.19839281085285,
		-1.69065929318241,
		0.73248077421585,
	],
	[1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621],
];
/// Taps of the resampler on either side of the middle, and how much faster it runs.
const HALF: usize = 135;
const UP: usize = 4;
/// Where the limit begins to bend, and what it never reaches, dB.
const KNEE: f32 = -2.0;
const LIMIT: f32 = -0.01;

/// The gain that brings `sound`, left and right by turns, to [`TARGET`]; 1 for silence.
pub fn gain(sound: &[f32]) -> f32 {
	let one = |side: usize| {
		let mut power = vec![0f64; (sound.len() / 2).div_ceil(STEP)];
		let mut z = [[0f64; 2]; 2];
		for (i, x) in sound.iter().skip(side).step_by(2).enumerate() {
			let mut x = *x as f64;
			for (c, z) in WEIGHT.iter().zip(&mut z) {
				let y = c[0] * x + z[0];
				z[0] = c[1] * x - c[3] * y + z[1];
				z[1] = c[2] * x - c[4] * y;
				x = y;
			}
			power[i / STEP] += x * x / STEP as f64;
		}
		power
	};
	let [mut power, right] = std::thread::scope(|s| {
		let right = s.spawn(|| one(1));
		[one(0), right.join().expect("no panic")]
	});
	power.iter_mut().zip(right).for_each(|(a, b)| *a += b);
	// (a rest at the end is no step; a sound shorter than a block is one)
	if power.len() > 4 && !(sound.len() / 2).is_multiple_of(STEP) {
		power.pop();
	}
	power.resize(power.len().max(4), 0.0);
	let blocks: Vec<f64> = power
		.windows(4)
		.map(|w| w.iter().sum::<f64>() / 4.0)
		.collect();
	let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
	let least = 10f64.powf((-70.0 + 0.691) / 10.0);
	let heard: Vec<f64> = blocks.into_iter().filter(|&b| b > least).collect();
	if heard.is_empty() {
		return 1.0;
	}
	let gate = mean(&heard) * 0.1;
	let loud: Vec<f64> = heard.into_iter().filter(|&b| b >= gate).collect();
	let lufs = -0.691 + 10.0 * mean(&loud).log10();
	10f64.powf((TARGET - lufs) / 20.0) as f32
}

/// The resampler's taps: a windowed sinc.
fn taps() -> [f32; 2 * HALF + 1] {
	use std::f64::consts::PI;
	std::array::from_fn(|i| {
		let p = (i as f64 - HALF as f64) * 0.95 / UP as f64;
		let sinc = if p == 0.0 {
			1.0
		} else {
			(PI * p).sin() / (PI * p)
		};
		let w = (p.clamp(-32.0, 32.0) * PI / 64.0).cos();
		(sinc * w * w * 0.95 / UP as f64) as f32
	})
}

/// `y += h x`, element by element.
fn add_times(y: &mut [f32], x: &[f32], h: f32) {
	#[inline(always)]
	fn plain(y: &mut [f32], x: &[f32], h: f32) {
		y.iter_mut().zip(x).for_each(|(y, x)| *y += h * x);
	}
	#[cfg(target_arch = "x86_64")]
	{
		#[target_feature(enable = "avx2")]
		fn wide(y: &mut [f32], x: &[f32], h: f32) {
			plain(y, x, h);
		}
		if std::arch::is_x86_feature_detected!("avx2") {
			// SAFETY: the processor has them
			return unsafe { wide(y, x, h) };
		}
	}
	plain(y, x, h);
}

/// The channel `side` of `sound` times `gain`, its peaks bent below the limit.
fn limited(sound: &[f32], side: usize, gain: f32) -> Vec<f32> {
	let h = taps();
	let db = |v: f32| 10f32.powf(v / 20.0);
	let (knee, most) = (db(KNEE), db(LIMIT));
	let room = most - knee;
	// samples of a part, and those around it that its values at four times the rate reach to: these
	// stand by phase, `UP m + p` at `m` of phase `p`, so that every tap is one pass over neighbours
	const PART: usize = 4096;
	const REACH: isize = HALF.div_ceil(UP) as isize;
	let len = sound.len() / 2;
	let mut out = vec![0f32; len];
	let p = out.as_mut_ptr() as usize;
	quant::par_for(len.div_ceil(PART), |part| {
		let (from, to) = (part * PART, ((part + 1) * PART).min(len));
		let (first, n) = (from as isize - REACH, to - from + 2 * REACH as usize);
		let within = |m: isize| (0..len as isize).contains(&m);
		let x: Vec<f32> = (first - REACH..first + n as isize + REACH)
			.map(|k| {
				if within(k) {
					sound[2 * k as usize + side]
				} else {
					0.0
				}
			})
			.collect();
		let fine: [Vec<f32>; UP] = std::array::from_fn(|phase| {
			let mut v = vec![0f32; n];
			// the samples k with |UP (m - k) + phase| <= HALF, the first one first
			for k in -REACH..=REACH {
				let tap = phase as isize - UP as isize * k + HALF as isize;
				if (0..h.len() as isize).contains(&tap) {
					add_times(&mut v, &x[(REACH + k) as usize..], h[tap as usize]);
				}
			}
			for (m, v) in v.iter_mut().enumerate() {
				*v = *v * UP as f32 * gain;
				if !within(first + m as isize) {
					*v = 0.0;
				} else if v.abs() > knee {
					*v = (most - room * (-(v.abs() - knee) / room).exp()).copysign(*v);
				}
			}
			v
		});
		let mut sum = vec![0f32; to - from];
		let start = UP * REACH as usize - HALF;
		for (i, h) in h.iter().enumerate() {
			let at = start + i;
			add_times(&mut sum, &fine[at % UP][at / UP..], *h);
		}
		// SAFETY: a part's samples are one task's
		let out = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(from), to - from) };
		out.iter_mut()
			.zip(sum)
			.for_each(|(o, s)| *o = s.clamp(-1.0, 1.0));
	});
	out
}

/// The listening copy of `sound` in 24 bits a sample, each channel by itself.
pub fn master(sound: &[f32]) -> [Vec<i32>; 2] {
	let gain = gain(sound);
	std::array::from_fn(|side| {
		let full = (1 << 23) as f32;
		let int = |v: f32| ((v * full).round_ties_even() as i32).clamp(-(1 << 23), (1 << 23) - 1);
		limited(sound, side, gain).into_iter().map(int).collect()
	})
}

/// Writes `sound` as the file's extension says: `.wav` or `.flac`.
pub fn save(path: &Path, sound: &[f32]) -> Result<(), String> {
	if let Some(v) = sound.iter().find(|v| !v.is_finite()) {
		return Err(format!("the decoder made a sample of {v}"));
	}
	let form = Form::of(path)?;
	let b = form.encode(&master(sound));
	std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))
}

/// A sound file's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
	Wav,
	Flac,
}

impl Form {
	pub fn of(path: &Path) -> Result<Form, String> {
		let e = path.extension().and_then(|e| e.to_str()).unwrap_or("");
		match e.to_ascii_lowercase().as_str() {
			"wav" => Ok(Form::Wav),
			"flac" => Ok(Form::Flac),
			_ => Err(format!("{}: want .flac or .wav", path.display())),
		}
	}

	pub fn encode(self, sides: &[Vec<i32>; 2]) -> Vec<u8> {
		match self {
			Form::Wav => wav(sides),
			Form::Flac => flac::encode(sides),
		}
	}
}

/// 24-bit little-endian samples, left and right by turns.
fn interleaved(sides: &[Vec<i32>; 2]) -> Vec<u8> {
	let mut all = vec![0u8; 6 * sides[0].len()];
	let pairs = sides[0].iter().zip(&sides[1]);
	for (to, (l, r)) in all.chunks_exact_mut(6).zip(pairs) {
		to[..3].copy_from_slice(&l.to_le_bytes()[..3]);
		to[3..].copy_from_slice(&r.to_le_bytes()[..3]);
	}
	all
}

fn wav(sides: &[Vec<i32>; 2]) -> Vec<u8> {
	let n = sides[0].len() as u32 * 6;
	let mut b = Vec::with_capacity(44 + n as usize);
	b.extend(b"RIFF");
	b.extend((36 + n).to_le_bytes());
	b.extend(b"WAVEfmt ");
	b.extend(16u32.to_le_bytes());
	b.extend([1u16, 2].iter().flat_map(|v| v.to_le_bytes()));
	b.extend(
		[SAMPLES as u32, SAMPLES as u32 * 6]
			.iter()
			.flat_map(|v| v.to_le_bytes()),
	);
	b.extend([6u16, 24].iter().flat_map(|v| v.to_le_bytes()));
	b.extend(b"data");
	b.extend(n.to_le_bytes());
	b.extend(interleaved(sides));
	b
}

mod flac {
	//! A FLAC encoder: blocks of 4096 samples, each channel (or middle and side) predicted linearly from
	//! its last samples, the rest in Rice codes by partitions.

	use super::interleaved;
	use crate::SAMPLES;

	const BLOCK: usize = 4096;
	const BITS: u32 = 24;
	/// Samples the predictor sees, the bits of its coefficients, partitions as a power of 2.
	const ORDER: usize = 12;
	const PRECISION: u32 = 14;
	const PARTS: u32 = 6;

	#[derive(Default)]
	struct Bits {
		b: Vec<u8>,
		acc: u64,
		n: u32,
	}

	impl Bits {
		fn put(&mut self, v: u64, n: u32) {
			// (at most 32 at once, on top of at most 7)
			debug_assert!(n <= 32);
			self.acc = self.acc << n | (v & ((1u64 << n) - 1));
			self.n += n;
			while self.n >= 8 {
				self.n -= 8;
				self.b.push((self.acc >> self.n) as u8);
			}
		}

		fn signed(&mut self, v: i64, n: u32) {
			self.put(v as u64, n);
		}

		fn rice(&mut self, v: i64, k: u32) {
			let u = ((v << 1) ^ (v >> 63)) as u64;
			let mut q = u >> k;
			while q >= 32 {
				self.put(0, 32);
				q -= 32;
			}
			self.put(1, q as u32 + 1);
			self.put(u, k);
		}

		fn end(&mut self) {
			if self.n > 0 {
				self.put(0, 8 - self.n);
			}
		}
	}

	fn crc8(b: &[u8]) -> u8 {
		b.iter().fold(0u8, |c, b| {
			(0..8).fold(c ^ b, |c, _| c << 1 ^ if c & 0x80 != 0 { 7 } else { 0 })
		})
	}

	fn crc16(b: &[u8]) -> u16 {
		b.iter().fold(0u16, |c, &b| {
			(0..8).fold(c ^ (b as u16) << 8, |c, _| {
				c << 1 ^ if c & 0x8000 != 0 { 0x8005 } else { 0 }
			})
		})
	}

	/// A block's number as UTF-8 writes a character's.
	fn number(b: &mut Bits, v: u32) {
		if v < 0x80 {
			return b.put(v as u64, 8);
		}
		let more = (1..6).find(|&n| v < 1 << (5 * n + 6)).unwrap_or(5);
		let head = (0xff00u32 >> (more + 1)) & 0xff;
		b.put((head | v >> (6 * more)) as u64, 8);
		for i in (0..more).rev() {
			b.put((0x80 | (v >> (6 * i) & 0x3f)) as u64, 8);
		}
	}

	/// Coefficients for the last [`ORDER`] samples, the newest first, and their shift.
	fn predictor(x: &[i64]) -> Option<([i64; ORDER], u32)> {
		let n = x.len();
		// (Welch's window)
		let w = |i: usize| 1.0 - ((2 * i + 1) as f64 / n as f64 - 1.0).powi(2);
		let y: Vec<f64> = x
			.iter()
			.enumerate()
			.map(|(i, &v)| v as f64 * w(i))
			.collect();
		let mut r = [0f64; ORDER + 1];
		for (l, r) in r.iter_mut().enumerate() {
			*r = y[l..].iter().zip(&y).map(|(a, b)| a * b).sum();
		}
		if r[0] <= 0.0 {
			return None;
		}
		let (mut a, mut e) = ([0f64; ORDER], r[0] * (1.0 + 1e-9));
		for i in 0..ORDER {
			let s: f64 = (0..i).map(|j| a[j] * r[i - j]).sum();
			let k = (r[i + 1] - s) / e;
			let old = a;
			a[i] = k;
			(0..i).for_each(|j| a[j] = old[j] - k * old[i - 1 - j]);
			e *= 1.0 - k * k;
			if e <= 0.0 {
				return None;
			}
		}
		let most = a.iter().fold(0f64, |m, v| m.max(v.abs()));
		let shift = PRECISION as i32 - 2 - most.log2().floor() as i32;
		if shift < 0 {
			return None;
		}
		let shift = shift.min(15) as u32;
		let hi = (1i64 << (PRECISION - 1)) - 1;
		let mut left = 0f64;
		let q = a.map(|a| {
			let v = a * (1u32 << shift) as f64 + left;
			let q = (v.round() as i64).clamp(-hi - 1, hi);
			left = v - q as f64;
			q
		});
		Some((q, shift))
	}

	/// How a channel's samples are predicted.
	enum Way {
		Constant,
		Verbatim,
		Fixed(usize),
		Linear([i64; ORDER], u32),
	}

	/// The differences' order-th differences.
	fn fixed(x: &[i64], order: usize) -> Vec<i64> {
		let mut d = x.to_vec();
		for o in 0..order {
			(o + 1..d.len()).rev().for_each(|i| d[i] -= d[i - 1]);
		}
		d
	}

	fn linear(x: &[i64], a: &[i64; ORDER], shift: u32) -> Vec<i64> {
		let mut d = x.to_vec();
		for i in ORDER..x.len() {
			let p: i64 = a
				.iter()
				.zip(x[i - ORDER..i].iter().rev())
				.map(|(a, x)| a * x)
				.sum();
			d[i] = x[i] - (p >> shift);
		}
		d
	}

	/// The best partitions of the rest `d` behind `order` samples: their number as a power of 2, their
	/// parameters, the bits they take.
	fn partitions(d: &[i64], order: usize) -> (u32, Vec<u32>, u64) {
		let n = d.len();
		let fits = |p: u32| n.is_multiple_of(1 << p) && n >> p > order;
		let one = |p: u32| {
			let size = n >> p;
			let (mut ks, mut bits) = (Vec::with_capacity(1 << p), 0u64);
			for i in 0..1usize << p {
				let part = &d[(i * size).max(order)..(i + 1) * size];
				let sum: u64 = part.iter().map(|v| (v << 1 ^ v >> 63) as u64).sum();
				let cost = |k: u32| part.len() as u64 * (k as u64 + 1) + (sum >> k);
				let mean = sum / part.len().max(1) as u64;
				let near = 63 - mean.max(1).leading_zeros();
				let best = (near.saturating_sub(1)..=near + 1).min_by_key(|&k| cost(k));
				let k = best.unwrap_or(0).min(30);
				ks.push(k);
				bits += 5 + cost(k);
			}
			(p, ks, bits)
		};
		let all = (0..=PARTS).filter(|&p| fits(p)).map(one);
		all.min_by_key(|p| p.2)
			.unwrap_or((0, vec![30], u64::MAX / 2))
	}

	/// A channel's part of a block, and its bits.
	struct Sub {
		way: Way,
		d: Vec<i64>,
		parts: (u32, Vec<u32>, u64),
		bits: u64,
	}

	impl Sub {
		fn new(x: &[i64], width: u32) -> Sub {
			let whole = |way, bits| Sub {
				way,
				d: x.to_vec(),
				parts: (0, Vec::new(), 0),
				bits,
			};
			if x.iter().all(|v| *v == x[0]) {
				return whole(Way::Constant, width as u64);
			}
			let mut best = whole(Way::Verbatim, x.len() as u64 * width as u64);
			let mut offer = |way: Way, order: usize, d: Vec<i64>, head: u64| {
				let parts = partitions(&d, order);
				let bits = head + order as u64 * width as u64 + parts.2;
				// (what a decoder may take in 32 bits)
				let wide = d[order..].iter().any(|v| v.unsigned_abs() >= 1 << 30);
				if bits < best.bits && !wide {
					best = Sub {
						way,
						d,
						parts,
						bits,
					};
				}
			};
			for o in (0..=4).filter(|&o| o < x.len()) {
				offer(Way::Fixed(o), o, fixed(x, o), 6);
			}
			if x.len() > 2 * ORDER {
				if let Some((a, s)) = predictor(x) {
					let head = 15 + ORDER as u64 * PRECISION as u64;
					offer(Way::Linear(a, s), ORDER, linear(x, &a, s), head);
				}
			}
			best
		}

		fn write(&self, b: &mut Bits, width: u32) {
			let order = match self.way {
				Way::Constant => {
					b.put(0, 8);
					return b.signed(self.d[0], width);
				}
				Way::Verbatim => {
					b.put(1 << 1, 8);
					return self.d.iter().for_each(|&v| b.signed(v, width));
				}
				Way::Fixed(o) => {
					b.put((8 | o as u64) << 1, 8);
					o
				}
				Way::Linear(..) => {
					b.put((32 | (ORDER as u64 - 1)) << 1, 8);
					ORDER
				}
			};
			// the first samples: a fixed predictor's are differences too
			let mut first = self.d[..order].to_vec();
			if let Way::Fixed(_) = self.way {
				for o in (0..order).rev() {
					(o + 1..order).for_each(|i| first[i] += first[i - 1]);
				}
			}
			first.iter().for_each(|&v| b.signed(v, width));
			if let Way::Linear(a, s) = &self.way {
				b.put(PRECISION as u64 - 1, 4);
				b.put(*s as u64, 5);
				a.iter().for_each(|&a| b.signed(a, PRECISION));
			}
			let (p, ks, _) = &self.parts;
			b.put(1, 2);
			b.put(*p as u64, 4);
			let size = self.d.len() >> p;
			for (i, &k) in ks.iter().enumerate() {
				b.put(k as u64, 5);
				let part = &self.d[(i * size).max(order)..(i + 1) * size];
				part.iter().for_each(|&v| b.rice(v, k));
			}
		}
	}

	fn frame(l: &[i32], r: &[i32], number_of: u32) -> Vec<u8> {
		let wide = |x: &[i32]| x.iter().map(|&v| v as i64).collect::<Vec<i64>>();
		let (l, r) = (wide(l), wide(r));
		let mid: Vec<i64> = l.iter().zip(&r).map(|(l, r)| (l + r) >> 1).collect();
		let side: Vec<i64> = l.iter().zip(&r).map(|(l, r)| l - r).collect();
		let subs = [
			Sub::new(&l, BITS),
			Sub::new(&r, BITS),
			Sub::new(&mid, BITS),
			Sub::new(&side, BITS + 1),
		];
		// the channels' assignments: left right, left side, side right, middle side
		let ways = [(1u64, 0, 1), (8, 0, 3), (9, 3, 1), (10, 2, 3)];
		let best = ways
			.into_iter()
			.min_by_key(|w| subs[w.1].bits + subs[w.2].bits);
		let (code, a, c) = best.expect("four ways");
		let mut b = Bits::default();
		b.put(0xfff8, 16);
		b.put(0b0111, 4);
		b.put(0b1010, 4);
		b.put(code, 4);
		b.put(0b1100, 4);
		number(&mut b, number_of);
		b.put(l.len() as u64 - 1, 16);
		let crc = crc8(&b.b);
		b.put(crc as u64, 8);
		for i in [a, c] {
			subs[i].write(&mut b, BITS + (i == 3) as u32);
		}
		b.end();
		let crc = crc16(&b.b);
		b.put(crc as u64, 16);
		b.b
	}

	pub fn encode(sides: &[Vec<i32>; 2]) -> Vec<u8> {
		let n = sides[0].len();
		let mut frames = vec![Vec::new(); n.div_ceil(BLOCK)];
		let p = frames.as_mut_ptr() as usize;
		let digest = std::thread::scope(|s| {
			let digest = s.spawn(|| super::md5(&interleaved(sides)));
			quant::par_for(frames.len(), |i| {
				let r = i * BLOCK..((i + 1) * BLOCK).min(n);
				let f = frame(&sides[0][r.clone()], &sides[1][r], i as u32);
				// SAFETY: a block is one task's
				unsafe { *(p as *mut Vec<u8>).add(i) = f };
			});
			digest.join().expect("no panic")
		});
		let mut b = Bits::default();
		b.b.extend(b"fLaC");
		b.put(0x80, 8);
		b.put(34, 24);
		b.put(BLOCK as u64, 16);
		b.put(BLOCK as u64, 16);
		let size = |f: fn(usize, usize) -> usize, s| frames.iter().map(Vec::len).fold(s, f) as u64;
		b.put(
			if frames.is_empty() {
				0
			} else {
				size(usize::min, usize::MAX)
			},
			24,
		);
		b.put(size(usize::max, 0), 24);
		b.put(SAMPLES as u64, 20);
		b.put(1, 3);
		b.put(BITS as u64 - 1, 5);
		b.put(n as u64 >> 32, 4);
		b.put(n as u64, 32);
		b.b.extend(digest);
		frames.iter().for_each(|f| b.b.extend(f));
		b.b
	}
}

/// The MD5 digest of `b`.
fn md5(b: &[u8]) -> [u8; 16] {
	const TURNS: [[u32; 4]; 4] = [
		[7, 12, 17, 22],
		[5, 9, 14, 20],
		[4, 11, 16, 23],
		[6, 10, 15, 21],
	];
	let k: [u32; 64] =
		std::array::from_fn(|i| ((i as f64 + 1.0).sin().abs() * 2f64.powi(32)) as u32);
	let mut h = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
	let mut block = |block: &[u8]| {
		let m: [u32; 16] =
			std::array::from_fn(|i| u32::from_le_bytes(block[4 * i..][..4].try_into().unwrap()));
		let [mut a, mut b, mut c, mut d] = h;
		// a quarter of the turns: which word each takes, and how it mixes
		let mut quarter = |q: usize, word: fn(usize) -> usize, mix: fn(u32, u32, u32) -> u32| {
			for i in 0..16 {
				let t = a
					.wrapping_add(mix(b, c, d))
					.wrapping_add(k[16 * q + i])
					.wrapping_add(m[word(i) % 16]);
				(a, d, c) = (d, c, b);
				b = b.wrapping_add(t.rotate_left(TURNS[q][i % 4]));
			}
		};
		quarter(0, |i| i, |b, c, d| b & c | !b & d);
		quarter(1, |i| 5 * i + 1, |b, c, d| d & b | !d & c);
		quarter(2, |i| 3 * i + 5, |b, c, d| b ^ c ^ d);
		quarter(3, |i| 7 * i, |b, c, d| c ^ (b | !d));
		for (h, v) in h.iter_mut().zip([a, b, c, d]) {
			*h = h.wrapping_add(v);
		}
	};
	let whole = b.chunks_exact(64);
	let mut end = whole.remainder().to_vec();
	whole.for_each(&mut block);
	end.push(0x80);
	end.resize((end.len() + 8).next_multiple_of(64) - 8, 0);
	end.extend((b.len() as u64 * 8).to_le_bytes());
	end.chunks_exact(64).for_each(block);
	let mut out = [0; 16];
	for (o, h) in out.chunks_exact_mut(4).zip(h) {
		o.copy_from_slice(&h.to_le_bytes());
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	fn sine(db: f64, seconds: usize) -> Vec<f32> {
		let a = 10f64.powf(db / 20.0);
		let at = |i: usize| (i as f64 * 997.0 * std::f64::consts::TAU / SAMPLES as f64).sin() * a;
		(0..seconds * SAMPLES)
			.flat_map(|i| [at(i) as f32; 2])
			.collect()
	}

	#[test]
	fn loudness_of_a_tone() {
		// EBU Tech 3341: 1 kHz in both channels at -23 dBFS is -23 LUFS
		let g = 20.0 * gain(&sine(-23.0, 5)).log10();
		assert!((g - 7.0).abs() < 0.1, "{g}");
		assert_eq!(gain(&vec![0.0; 9600]), 1.0);
	}

	#[test]
	fn peaks_stay_below_the_limit() {
		let twice = |x: &[f32]| x.iter().flat_map(|&v| [v; 2]).collect::<Vec<f32>>();
		let x: Vec<f32> = sine(3.0, 1).iter().step_by(2).copied().collect();
		let y = limited(&twice(&x), 1, 1.0);
		assert!(y.iter().all(|v| v.abs() <= 1.0));
		let x: Vec<f32> = sine(-12.0, 1).iter().step_by(2).copied().collect();
		let y = limited(&twice(&x), 0, 1.0);
		let off = x[500..40000]
			.iter()
			.zip(&y[500..])
			.map(|(a, b)| (a - b).abs());
		assert!(off.fold(0.0, f32::max) < 2e-3);
	}

	#[test]
	fn digests() {
		let of = |s: &str| {
			let h = md5(s.as_bytes());
			h.iter().map(|b| format!("{b:02x}")).collect::<String>()
		};
		assert_eq!(of(""), "d41d8cd98f00b204e9800998ecf8427e");
		assert_eq!(of("abc"), "900150983cd24fb0d6963f7d28e17f72");
		let long = "1234567890".repeat(8);
		assert_eq!(of(&long), "57edf4a22be3c955ac49da2e2107b67a");
	}
}
