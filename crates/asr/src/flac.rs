//! FLAC files (RFC 9639): all of the format but for a stream in an Ogg file. Each frame's checksums are looked at,
//! the digest of the whole is not.

use crate::sound::Sound;

/// Bits, the highest of a byte first.
struct Bits<'a> {
	b: &'a [u8],
	/// the next byte, and those bits of the ones before that are left, at the top
	at: usize,
	held: u64,
	n: u32,
}

const SHORT: &str = "FLAC: a frame ends too early";

impl<'a> Bits<'a> {
	fn new(b: &'a [u8], at: usize) -> Bits<'a> {
		Bits {
			b,
			at,
			held: 0,
			n: 0,
		}
	}

	fn fill(&mut self) {
		while self.n <= 56 {
			let Some(&b) = self.b.get(self.at) else {
				return;
			};
			self.held |= (b as u64) << (56 - self.n);
			self.at += 1;
			self.n += 8;
		}
	}

	/// The next `n` bits, 32 at most.
	fn get(&mut self, n: u32) -> Result<u32, String> {
		if n == 0 {
			return Ok(0);
		}
		if self.n < n {
			self.fill();
			if self.n < n {
				return Err(SHORT.into());
			}
		}
		let v = (self.held >> (64 - n)) as u32;
		self.held <<= n;
		self.n -= n;
		Ok(v)
	}

	/// A signed value of `n` bits, 33 at most.
	fn signed(&mut self, n: u32) -> Result<i64, String> {
		if n == 0 {
			return Ok(0);
		}
		let v = match n > 32 {
			true => (self.get(n - 32)? as u64) << 32 | self.get(32)? as u64,
			false => self.get(n)? as u64,
		};
		Ok((v << (64 - n)) as i64 >> (64 - n))
	}

	/// The zeros before the next one, which is read too.
	fn zeros(&mut self) -> Result<u32, String> {
		let mut all = 0;
		loop {
			if self.n == 0 {
				self.fill();
				if self.n == 0 {
					return Err(SHORT.into());
				}
			}
			let z = self.held.leading_zeros().min(self.n);
			all += z;
			if z < self.n {
				// (all 64 bits may go, and that is no shift)
				self.held = self.held << z << 1;
				self.n -= z + 1;
				return Ok(all);
			}
			(self.held, self.n) = (0, 0);
		}
	}

	/// The byte that the next whole one is.
	fn byte(&self) -> usize {
		self.at - (self.n / 8) as usize
	}

	/// To the next whole byte.
	fn align(&mut self) {
		let n = self.n % 8;
		self.held <<= n;
		self.n -= n;
	}
}

fn crc(b: &[u8], poly: u32, bits: u32) -> u32 {
	let mut table = [0u32; 256];
	for (i, t) in table.iter_mut().enumerate() {
		let mut v = (i as u32) << (bits - 8);
		for _ in 0..8 {
			v = v << 1 ^ if v >> (bits - 1) & 1 == 1 { poly } else { 0 };
		}
		*t = v;
	}
	let mask = (1u32 << bits) - 1;
	b.iter().fold(0, |c, &b| {
		(c << 8 ^ table[((c >> (bits - 8)) as u8 ^ b) as usize]) & mask
	})
}

/// What the first block says of the whole stream.
struct Info {
	rate: usize,
	channels: usize,
	bits: u32,
	/// samples of a channel, 0 if that is not known
	samples: u64,
}

/// A frame's header.
struct Head {
	/// samples of a channel
	block: usize,
	/// how the channels are stored: below 8 their number less 1, then left and side, side and right, middle and
	/// side
	ways: u32,
	bits: u32,
}

fn head(r: &mut Bits, info: &Info) -> Result<Head, String> {
	let from = r.byte();
	let bad = |e: &str| Err(format!("FLAC: {e}"));
	if r.get(15)? != 0x7ffc {
		return bad("no frame where one should be");
	}
	r.get(1)?;
	let (size, rate) = (r.get(4)?, r.get(4)?);
	let (ways, depth) = (r.get(4)?, r.get(3)?);
	r.get(1)?;
	// the frame's or its first sample's number, as UTF-8 writes one
	let first = r.get(8)?;
	for _ in 1..(first as u8).leading_ones() {
		r.get(8)?;
	}
	let block = match size {
		0 => return bad("a block of an unknown size"),
		1 => 192,
		2..=5 => 576 << (size - 2),
		6 => r.get(8)? as usize + 1,
		7 => r.get(16)? as usize + 1,
		_ => 256 << (size - 8),
	};
	match rate {
		12 => r.get(8)?,
		13 | 14 => r.get(16)?,
		15 => return bad("a rate that is none"),
		_ => 0,
	};
	let bits = match depth {
		0 => info.bits,
		3 => return bad("samples of an unknown width"),
		d => [8, 12, 0, 16, 20, 24, 32][d as usize - 1],
	};
	let sum = crc(&r.b[from..r.byte()], 0x07, 8);
	if ways > 10 || r.get(8)? != sum {
		return bad("a broken frame");
	}
	let channels = if ways < 8 { ways as usize + 1 } else { 2 };
	if channels != info.channels {
		return bad("frames of different channels");
	}
	Ok(Head { block, ways, bits })
}

/// The rest behind a prediction of `order` samples, to `x` from there on.
fn rest(r: &mut Bits, order: usize, x: &mut [i64]) -> Result<(), String> {
	let wide = match r.get(2)? {
		0 => 4,
		1 => 5,
		_ => return Err("FLAC: a rest of an unknown kind".into()),
	};
	let parts = 1usize << r.get(4)?;
	let size = x.len() / parts;
	if !x.len().is_multiple_of(parts) || size < order {
		return Err("FLAC: a rest in odd parts".into());
	}
	for i in 0..parts {
		let part = &mut x[if i == 0 { order } else { i * size }..(i + 1) * size];
		let k = r.get(wide)?;
		if k == (1 << wide) - 1 {
			let n = r.get(5)?;
			for v in part {
				*v = r.signed(n)?;
			}
			continue;
		}
		for v in part {
			let u = (r.zeros()? as u64) << k | r.get(k)? as u64;
			*v = (u >> 1) as i64 ^ -((u & 1) as i64);
		}
	}
	Ok(())
}

/// A channel of a frame, of samples of `bits` bits.
fn channel(r: &mut Bits, mut bits: u32, x: &mut [i64]) -> Result<(), String> {
	if r.get(1)? != 0 {
		return Err("FLAC: a broken channel".into());
	}
	let kind = r.get(6)? as usize;
	let low = match r.get(1)? {
		0 => 0,
		_ => r.zeros()? + 1,
	};
	if low >= bits {
		return Err("FLAC: samples without bits".into());
	}
	bits -= low;
	let n = x.len();
	let order = match kind {
		8..=12 => kind - 8,
		32.. => kind - 31,
		_ => 0,
	};
	if order > n {
		return Err("FLAC: a block shorter than its prediction".into());
	}
	for v in &mut x[..order] {
		*v = r.signed(bits)?;
	}
	match kind {
		0 => x.fill(r.signed(bits)?),
		1 => {
			for v in x.iter_mut() {
				*v = r.signed(bits)?;
			}
		}
		8..=12 => {
			rest(r, order, x)?;
			for i in order..n {
				let p = match order {
					0 => 0,
					1 => x[i - 1],
					2 => 2 * x[i - 1] - x[i - 2],
					3 => 3 * (x[i - 1] - x[i - 2]) + x[i - 3],
					_ => 4 * (x[i - 1] + x[i - 3]) - 6 * x[i - 2] - x[i - 4],
				};
				x[i] = x[i].wrapping_add(p);
			}
		}
		32.. => {
			let width = r.get(4)? + 1;
			let shift = r.signed(5)?;
			if width == 16 || shift < 0 {
				return Err("FLAC: a broken prediction".into());
			}
			// (those of the samples from the oldest to the newest)
			let mut a = vec![0i64; order];
			for a in a.iter_mut().rev() {
				*a = r.signed(width)?;
			}
			rest(r, order, x)?;
			for i in order..n {
				let of = x[i - order..i].iter().zip(&a);
				let p = of.fold(0i64, |s, (x, a)| s.wrapping_add(x.wrapping_mul(*a)));
				x[i] = x[i].wrapping_add(p >> shift);
			}
		}
		_ => return Err("FLAC: a channel of an unknown kind".into()),
	}
	if low > 0 {
		x.iter_mut().for_each(|v| *v <<= low);
	}
	Ok(())
}

/// The blocks before the first frame: what they say, and where they end.
fn blocks(b: &[u8]) -> Result<(Info, usize), String> {
	let (mut at, mut info) = (4, None);
	loop {
		let Some(&[kind, a, c, d]) = b.get(at..at + 4) else {
			return Err("FLAC: the file ends before its sound".into());
		};
		let size = (a as usize) << 16 | (c as usize) << 8 | d as usize;
		at += 4;
		let part = b
			.get(at..at + size)
			.ok_or("FLAC: the file ends before its sound")?;
		if kind & 127 == 0 && size >= 34 {
			let mut r = Bits::new(part, 10);
			info = Some(Info {
				rate: r.get(20)? as usize,
				channels: r.get(3)? as usize + 1,
				bits: r.get(5)? + 1,
				samples: (r.get(4)? as u64) << 32 | r.get(32)? as u64,
			});
		}
		at += size;
		if kind & 128 != 0 {
			break;
		}
	}
	Ok((info.ok_or("FLAC: nothing says what the sound is")?, at))
}

/// The frames of `b` that begin from byte `at` up to `end`: their samples, and where the next one begins.
fn frames(b: &[u8], mut at: usize, end: usize, info: &Info) -> Result<(Vec<f32>, usize), String> {
	let mut samples = Vec::new();
	let mut x: Vec<Vec<i64>> = vec![Vec::new(); info.channels];
	while at < end {
		// (some programs write tags behind the sound)
		if b[at..].starts_with(b"TAG") || b[at..].starts_with(b"APETAGEX") {
			return Ok((samples, b.len()));
		}
		let mut r = Bits::new(b, at);
		let h = head(&mut r, info)?;
		for (c, x) in x.iter_mut().enumerate() {
			x.resize(h.block, 0);
			let side = matches!((h.ways, c), (8, 1) | (9, 0) | (10, 1));
			channel(&mut r, h.bits + side as u32, x)?;
		}
		r.align();
		let last = r.byte();
		if r.get(16)? != crc(&b[at..last], 0x8005, 16) {
			return Err("FLAC: a broken frame".into());
		}
		at = last + 2;
		let scale = 1.0 / (info.channels as f64 * 2f64.powi(h.bits as i32 - 1));
		samples.extend((0..h.block).map(|i| {
			let all: i64 = match h.ways {
				// left and right from the difference and one of them, or from their middle
				8 => 2 * x[0][i] - x[1][i],
				9 => 2 * x[1][i] + x[0][i],
				10 => x[0][i] << 1 | x[1][i] & 1,
				_ => x.iter().map(|x| x[i]).sum(),
			};
			(all as f64 * scale) as f32
		}));
	}
	Ok((samples, at))
}

/// Bytes of a part of a large file, whose parts are read at the same time.
const PART: usize = 2 << 20;

/// [`frames`] from `at` to the end by several threads. Where a part begins no frame has to, and nothing but its
/// checksums tells one from other bytes: `None` if the parts do not fit together.
fn in_parts(b: &[u8], at: usize, info: &Info) -> Option<Vec<f32>> {
	let n = (b.len() - at).div_ceil(PART);
	let part = |i: usize| -> Option<(usize, Vec<f32>, usize)> {
		let (from, end) = (at + i * PART, (at + (i + 1) * PART).min(b.len()));
		let mut starts =
			(from..end).filter(|&p| b[p] == 0xff && b[p..].len() > 1 && b[p + 1] >> 2 == 62);
		starts.find_map(|p| {
			// (a broken frame behind the first ones is no reason to look for another start)
			frames(b, p, p + 1, info).ok()?;
			frames(b, p, end, info).ok().map(|(s, next)| (p, s, next))
		})
	};
	let mut parts = crate::many(n, part);
	let mut all = Vec::with_capacity(parts.iter().flatten().map(|p| p.1.len()).sum());
	let mut next = at;
	for p in parts.drain(..) {
		// (a frame may be longer than a part)
		if next >= b.len() {
			break;
		}
		let (first, samples, end) = p?;
		if first != next {
			return None;
		}
		all.extend(samples);
		next = end;
	}
	Some(all)
}

pub fn decode(b: &[u8]) -> Result<Sound, String> {
	let (info, at) = blocks(b)?;
	let large = b.len() - at > 2 * PART;
	let samples = match large.then(|| in_parts(b, at, &info)).flatten() {
		Some(s) => s,
		None => one_by_one(b, at, &info)?,
	};
	Ok(Sound {
		rate: info.rate,
		samples,
		damage: None,
	})
}

/// [`frames`] from `at` on; what stands behind the last sample that the file has does not count.
fn one_by_one(b: &[u8], mut at: usize, info: &Info) -> Result<Vec<f32>, String> {
	let mut all = Vec::new();
	while at < b.len() {
		match frames(b, at, at + 1, info) {
			Ok((s, next)) => {
				all.extend(s);
				at = next;
			}
			Err(_) if info.samples > 0 && all.len() as u64 >= info.samples => break,
			Err(e) => return Err(format!("{e}, after {} samples", all.len())),
		}
	}
	Ok(all)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Writes bits, the highest first.
	#[derive(Default)]
	struct Out(Vec<bool>);

	impl Out {
		fn put(&mut self, v: i64, n: u32) -> &mut Out {
			self.0.extend((0..n).rev().map(|i| v >> i & 1 == 1));
			self
		}

		fn rice(&mut self, v: i64, k: u32) -> &mut Out {
			let u = (v << 1 ^ v >> 63) as u64;
			self.0.extend((0..u >> k).map(|_| false));
			self.0.push(true);
			self.put((u & ((1 << k) - 1)) as i64, k)
		}

		fn bytes(&self) -> Vec<u8> {
			let one =
				|b: &[bool]| (0..8).fold(0, |v, i| v << 1 | *b.get(i).unwrap_or(&false) as u8);
			self.0.chunks(8).map(one).collect()
		}
	}

	/// A file of 16 bits at 8000 Hz with one frame of 8 samples, whose channels `f` writes.
	fn file(channels: u32, ways: i64, f: impl Fn(&mut Out)) -> Vec<u8> {
		let mut o = Out::default();
		o.put(0x80, 8).put(34, 24).put(8, 16).put(8, 16).put(0, 48);
		o.put(8000, 20)
			.put(channels as i64 - 1, 3)
			.put(15, 5)
			.put(8, 36);
		o.put(0, 64).put(0, 64);
		let mut b = b"fLaC".to_vec();
		b.extend(o.bytes());
		let mut o = Out::default();
		o.put(0xfff8, 16)
			.put(6, 4)
			.put(0, 4)
			.put(ways, 4)
			.put(4, 3)
			.put(0, 1);
		o.put(0, 8).put(7, 8);
		let sum = crc(&o.bytes(), 7, 8);
		o.put(sum as i64, 8);
		f(&mut o);
		let mut frame = o.bytes();
		let sum = crc(&frame, 0x8005, 16);
		frame.extend((sum as u16).to_be_bytes());
		b.extend(frame);
		b
	}

	fn whole(b: &[u8]) -> Vec<i32> {
		let s = decode(b).unwrap();
		assert_eq!((s.rate, s.samples.len()), (8000, 8));
		s.samples.iter().map(|v| (v * 32768.0) as i32).collect()
	}

	#[test]
	fn runs_of_zeros_of_any_length() {
		for before in 0..9 {
			for n in 0..200 {
				let mut o = Out::default();
				o.put(0, before);
				// (what is left of the first run would end the second one too early)
				for n in [n, 150] {
					(0..n).for_each(|_| {
						o.put(0, 1);
					});
					o.put(1, 1);
				}
				let b = o.bytes();
				let mut r = Bits::new(&b, 0);
				r.get(before).unwrap();
				assert_eq!((r.zeros(), r.zeros()), (Ok(n), Ok(150)), "{before}, {n}");
			}
		}
	}

	#[test]
	fn every_kind_of_channel() {
		let x = [10, 12, 15, 19, 24, 30, 37, 45];
		// a constant, and the samples as they are, with two low bits that are 0
		assert_eq!(
			whole(&file(1, 0, |o| {
				o.put(0, 8).put(-7, 16);
			})),
			[-7; 8]
		);
		let wasted = file(1, 0, |o| {
			o.put(0b11, 8).put(1, 2);
			x.iter().for_each(|&v| {
				o.put(v, 14);
			});
		});
		assert_eq!(whole(&wasted), x.map(|v| 4 * v as i32));
		// second differences, in two parts, one of them not as Rice codes
		let fixed = file(1, 0, |o| {
			o.put(10 << 1, 8)
				.put(10, 16)
				.put(12, 16)
				.put(0, 2)
				.put(1, 4);
			o.put(1, 4).rice(1, 1).rice(1, 1).put(15, 4).put(2, 5);
			(0..4).for_each(|_| {
				o.put(1, 2);
			});
		});
		assert_eq!(whole(&fixed), x.map(|v| v as i32));
		// twice the last sample less the one before, as a prediction with 5 bits and a shift of 1
		let linear = file(1, 0, |o| {
			o.put(33 << 1, 8)
				.put(10, 16)
				.put(12, 16)
				.put(4, 4)
				.put(1, 5)
				.put(4, 5)
				.put(-2, 5);
			o.put(1, 2).put(0, 4).put(0, 5);
			(0..6).for_each(|_| {
				o.rice(1, 0);
			});
		});
		assert_eq!(whole(&linear), x.map(|v| v as i32));
	}

	#[test]
	fn channels_are_averaged_however_they_are_stored() {
		// left 9, right 4: the side is 5, the middle 6 (and a half)
		for (ways, a, b, bits) in [
			(1, 9, 4, [16, 16]),
			(8, 9, 5, [16, 17]),
			(9, 5, 4, [17, 16]),
			(10, 6, 5, [16, 17]),
		] {
			let f = file(2, ways, |o| {
				o.put(0, 8).put(a, bits[0]).put(0, 8).put(b, bits[1]);
			});
			let s = decode(&f).unwrap();
			assert!(
				s.samples.iter().all(|v| *v == 6.5 / 32768.0),
				"{ways}: {s:?}"
			);
		}
	}

	/// The sound of a file with frames of all lengths, more than the parts have.
	#[test]
	fn a_large_file_is_read_in_parts() {
		let head = file(1, 0, |o| {
			o.put(0, 8).put(1, 16);
		});
		// (without its one frame, and without a word on how many samples there are)
		let mut b = head[..42].to_vec();
		b[22..26].fill(0);
		let mut want = Vec::new();
		let mut v = 1i64;
		while b.len() < 5 * PART {
			let mut o = Out::default();
			let n = 1 + v as usize % 4000;
			o.put(0xfff8, 16)
				.put(7, 4)
				.put(0, 4)
				.put(0, 4)
				.put(4, 3)
				.put(0, 1);
			o.put(0, 8).put(n as i64 - 1, 16);
			let sum = crc(&o.bytes(), 7, 8);
			o.put(sum as i64, 8).put(2, 8);
			for _ in 0..n {
				// (every value, those of a frame's first bytes too)
				v = (v * 1_103_515_245 + 12345) % (1 << 31);
				let x = (v >> 8) as i16;
				o.put(x as i64, 16);
				want.push(x as f32 / 32768.0);
			}
			let f = o.bytes();
			let sum = crc(&f, 0x8005, 16);
			b.extend(f);
			b.extend((sum as u16).to_be_bytes());
		}
		assert!(decode(&b).unwrap().samples == want);
		let (info, at) = blocks(&b).unwrap();
		assert!(in_parts(&b, at, &info).unwrap() == want);
		// one broken frame is an error in either way
		let at = b.len() / 2;
		b[at] ^= 1;
		assert!(decode(&b).is_err_and(|e| e.contains("broken frame")));
	}

	#[test]
	fn broken_files_are_refused() {
		let good = file(1, 0, |o| {
			o.put(0, 8).put(-7, 16);
		});
		for at in [60, 45, good.len() - 1] {
			let mut b = good.clone();
			b[at.min(good.len() - 1)] ^= 4;
			assert!(decode(&b).is_err(), "{at}");
		}
		for n in [3, 20, 44, good.len() - 1] {
			assert!(decode(&good[..n]).is_err(), "{n}");
		}
	}
}
