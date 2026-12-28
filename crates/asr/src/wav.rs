//! WAV files: PCM of 8 to 32 bits and floating point.

use std::io::Read;

use crate::sound::{Refused, Sound};

/// Bytes that are read at once.
const BLOCK: usize = 1 << 18;

fn u16_at(b: &[u8], i: usize) -> usize {
	b[i] as usize | (b[i + 1] as usize) << 8
}

fn u32_at(b: &[u8], i: usize) -> usize {
	u16_at(b, i) | u16_at(b, i + 2) << 16
}

/// What a `fmt ` chunk says.
struct Form {
	float: bool,
	channels: usize,
	rate: usize,
	/// bytes of a sample
	bytes: usize,
}

impl Form {
	fn read(b: &[u8]) -> Result<Form, Refused> {
		if b.len() < 16 {
			return Err("WAV: a broken fmt chunk".into());
		}
		let (bits, block) = (u16_at(b, 14), u16_at(b, 12));
		// (the extensible form has the actual one in the first bytes of a GUID)
		let kind = match u16_at(b, 0) {
			0xfffe if b.len() >= 26 => u16_at(b, 24),
			k => k,
		};
		let f = Form {
			float: kind == 3,
			channels: u16_at(b, 2),
			rate: u32_at(b, 4),
			bytes: bits.div_ceil(8),
		};
		let known = match kind {
			1 => (1..=4).contains(&f.bytes),
			3 => matches!(f.bytes, 4 | 8),
			_ => false,
		};
		if !known {
			return Err(Refused::Kind(format!(
				"a WAV file of format {kind} with {bits} bits"
			)));
		}
		if f.channels == 0 || block != f.channels * f.bytes {
			return Err(format!("WAV: {} channels in {block} bytes", f.channels).into());
		}
		Ok(f)
	}

	/// A sample from -1 to 1.
	fn sample(&self, b: &[u8]) -> f32 {
		match (self.float, b) {
			(true, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
			(true, _) => {
				let mut all = [0; 8];
				all.copy_from_slice(b);
				f64::from_le_bytes(all) as f32
			}
			(_, &[a]) => (a as f32 - 128.0) / 128.0,
			_ => {
				let v = b.iter().rev().fold(0u32, |v, &b| v << 8 | b as u32);
				let up = 32 - 8 * b.len() as u32;
				((v << up) as i32) as f32 / 2f32.powi(31)
			}
		}
	}
}

/// A sample of 16 bits from -1 to 1.
fn half(b: &[u8; 2]) -> f32 {
	i16::from_le_bytes(*b) as f32 / 32768.0
}

/// Fills `b` as far as there is something: the bytes read.
fn fill(r: &mut impl Read, b: &mut [u8]) -> Result<usize, Refused> {
	let mut n = 0;
	while n < b.len() {
		match r.read(&mut b[n..]) {
			Ok(0) => break,
			Ok(k) => n += k,
			Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
			Err(e) => return Err(format!("WAV: {e}").into()),
		}
	}
	Ok(n)
}

/// Reads `n` bytes that nobody wants.
fn skip(r: &mut impl Read, n: u64) -> Result<(), Refused> {
	let skipped = std::io::copy(&mut r.take(n), &mut std::io::sink());
	skipped.map_err(|e| format!("WAV: {e}"))?;
	Ok(())
}

/// The sound that `r` has, of `most` bytes as far as that is known.
pub fn decode(mut r: impl Read, most: usize) -> Result<Sound, Refused> {
	let mut head = [0; 12];
	if fill(&mut r, &mut head)? < 12 || &head[8..] != b"WAVE" {
		return Err("WAV: the file is too short or holds something else".into());
	}
	let open = matches!(u32_at(&head, 4), 0 | 0xffff_ffff);
	let mut form = None;
	let mut next = [0; 8];
	while fill(&mut r, &mut next)? == 8 {
		let size = u32_at(&next, 4);
		let padded = (size + size % 2) as u64;
		match (&next[..4], &form) {
			(b"fmt ", _) => {
				let mut b = vec![0; size.min(64)];
				let n = fill(&mut r, &mut b)?;
				form = Some(Form::read(&b[..n])?);
				skip(&mut r, padded - n as u64)?;
			}
			(b"data", None) => break,
			(b"data", Some(f)) => {
				// (a file written to a pipe, or one of more than 4 GiB, does not know its size)
				let all = size == 0xffff_ffff || (size == 0 && open);
				let size = if all { usize::MAX } else { size };
				return data(f, r.take(size as u64), size.min(most));
			}
			_ => skip(&mut r, padded)?,
		}
	}
	Err("WAV: no sound in it".into())
}

/// The samples of a `data` chunk, of about `size` bytes.
fn data(f: &Form, mut r: impl Read, size: usize) -> Result<Sound, Refused> {
	let step = f.channels * f.bytes;
	let one = |b: &[u8]| {
		let all: f32 = b.chunks_exact(f.bytes).map(|b| f.sample(b)).sum();
		all / f.channels as f32
	};
	let mut samples: Vec<f32> = Vec::with_capacity(size / step);
	let mut b = vec![0; (BLOCK / step).max(1) * step];
	loop {
		let n = fill(&mut r, &mut b)?;
		match (f.float, f.bytes, f.channels) {
			// (by far the most files are of these kinds: the same values, by vectors)
			(false, 2, 1) => samples.extend(b[..n].as_chunks::<2>().0.iter().map(half)),
			(false, 2, 2) => {
				let two = b[..n].as_chunks::<4>().0.iter();
				samples.extend(two.map(|b| (half(&[b[0], b[1]]) + half(&[b[2], b[3]])) / 2.0));
			}
			_ => samples.extend(b[..n].chunks_exact(step).map(one)),
		}
		if n < b.len() {
			break;
		}
	}
	if f.float && samples.iter().any(|v| !v.is_finite()) {
		return Err("WAV: a sample is no number".into());
	}
	Ok(Sound {
		rate: f.rate,
		samples,
		damage: None,
	})
}

#[cfg(test)]
pub(crate) mod tests {
	use super::*;

	pub fn file(kind: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
		let mut b = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
		let block = channels * (bits / 8);
		b.extend(kind.to_le_bytes());
		b.extend(channels.to_le_bytes());
		b.extend(rate.to_le_bytes());
		b.extend((rate * block as u32).to_le_bytes());
		b.extend(block.to_le_bytes());
		b.extend(bits.to_le_bytes());
		b.extend(b"LIST\x03\0\0\0abc\0data");
		b.extend((data.len() as u32).to_le_bytes());
		b.extend(data);
		b
	}

	#[test]
	fn all_widths() {
		let of = |k, c, bits, d: &[u8]| {
			let b = file(k, c, 8000, bits, d);
			decode(&b[..], b.len()).unwrap().samples
		};
		assert_eq!(of(1, 1, 8, &[128, 0, 192]), [0.0, -1.0, 0.5]);
		assert_eq!(of(1, 1, 16, &[0, 0x40, 0, 0x80]), [0.5, -1.0]);
		assert_eq!(of(1, 1, 24, &[0, 0, 0x40, 0, 0, 0x80]), [0.5, -1.0]);
		assert_eq!(of(1, 1, 32, &[0, 0, 0, 0xc0]), [-0.5]);
		assert_eq!(of(3, 1, 32, &0.25f32.to_le_bytes()), [0.25]);
		assert_eq!(of(3, 1, 64, &0.25f64.to_le_bytes()), [0.25]);
		// two channels are averaged, and half a sample at the end is left out
		assert_eq!(of(1, 2, 16, &[0, 0x40, 0, 0, 1, 2, 3]), [0.25]);
	}

	#[test]
	fn a_size_that_is_not_known() {
		let mut b = file(1, 1, 16000, 16, &[0, 0x40, 0, 0x40]);
		let at = b.len() - 8;
		b[at..at + 4].fill(0xff);
		assert_eq!(decode(&b[..], b.len()).unwrap().samples.len(), 2);
	}

	/// What gives a few bytes at a time, as a pipe does.
	struct Drops<'a>(&'a [u8]);

	impl Read for Drops<'_> {
		fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
			let n = b.len().min(7).min(self.0.len());
			b[..n].copy_from_slice(&self.0[..n]);
			self.0 = &self.0[n..];
			Ok(n)
		}
	}

	#[test]
	fn a_pipe_gives_the_same() {
		let v: Vec<u8> = (0..2 * BLOCK + 3).map(|i| (i * i / 7) as u8).collect();
		let b = file(1, 3, 44100, 16, &v);
		let of = decode(Drops(&b), 0).unwrap();
		assert_eq!(of, decode(&b[..], b.len()).unwrap());
		assert_eq!(of.samples.len(), v.len() / 6);
	}

	#[test]
	fn what_is_not_read_is_said() {
		let e = |b: &[u8]| decode(b, 0).unwrap_err().why();
		let kind = decode(&file(7, 1, 8000, 8, &[0])[..], 0).unwrap_err();
		assert!(matches!(kind, Refused::Kind(e) if e.contains("format 7")));
		assert!(e(&file(1, 0, 8000, 16, &[0])).contains("0 channels"));
		assert!(e(&file(1, 1, 8000, 16, &[])[..30]).contains("broken fmt"));
		assert!(e(b"RIFF\0\0\0\0WAVEdata\0\0\0\0").contains("no sound"));
		assert!(e(&file(3, 1, 8000, 32, &f32::NAN.to_le_bytes())).contains("no number"));
	}
}
