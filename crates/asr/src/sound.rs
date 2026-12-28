//! Sound files as the model hears them: one channel, 16000 samples a second. WAV and FLAC are read here, other
//! kinds and videos by `ffmpeg` if there is one (`convert.rs`); without it they are refused by name.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::AtomicBool;

use crate::{convert, flac, resample, wav};

/// Samples a second that the model takes.
pub const RATE: usize = 16_000;

/// A file's sound, its channels averaged.
#[derive(Debug, Clone, PartialEq)]
pub struct Sound {
	pub rate: usize,
	/// from -1 to 1
	pub samples: Vec<f32>,
	/// what `ffmpeg` found wrong with the file and went on
	pub damage: Option<String>,
}

/// Why a file is not read here.
#[derive(Debug, PartialEq)]
pub(crate) enum Refused {
	/// it is of another kind, which this names
	Kind(String),
	Broken(String),
}

impl From<String> for Refused {
	fn from(e: String) -> Refused {
		Refused::Broken(e)
	}
}

impl From<&str> for Refused {
	fn from(e: &str) -> Refused {
		Refused::Broken(e.into())
	}
}

impl Refused {
	pub(crate) fn why(self) -> String {
		match self {
			Refused::Kind(e) | Refused::Broken(e) => e,
		}
	}
}

impl Sound {
	/// The sound in a file's bytes, until `stop` is set.
	pub fn decode(b: &[u8], stop: &AtomicBool) -> Result<Sound, String> {
		known(read(b).or_else(|e| other(e, |p| convert::bytes(p, b, stop)))?)
	}

	/// The sound of a file, until `stop` is set.
	pub fn open(p: &Path, stop: &AtomicBool) -> Result<Sound, String> {
		let er = |e: String| format!("{}: {e}", p.display());
		let io = |e: std::io::Error| er(e.to_string());
		// (a video is not taken into RAM to see that it is one)
		let kind = {
			let mut f = File::open(p).map_err(io)?;
			let mut b = head(&mut f).map_err(io)?;
			let n = tag(&b);
			if n > 0 {
				f.seek(SeekFrom::Start(n as u64)).map_err(io)?;
				let behind = head(&mut f).map_err(io)?;
				if is_flac(&behind) {
					b = behind;
				}
			}
			b
		};
		let sound = match is_flac(&kind) || is_wav(&kind) {
			true => read(&std::fs::read(p).map_err(io)?),
			false => Err(refused(&kind)),
		};
		let sound = sound.or_else(|e| other(e, |by| convert::file(by, p, stop)));
		sound.and_then(known).map_err(er)
	}

	/// The samples at [`RATE`].
	pub fn heard(self) -> Vec<f32> {
		match self.rate {
			RATE => self.samples,
			r => resample::resample(&self.samples, r, RATE),
		}
	}
}

/// A sound whose rate can be one.
fn known(s: Sound) -> Result<Sound, String> {
	match s.rate {
		1000..=768_000 => Ok(s),
		r => Err(format!("{r} samples a second")),
	}
}

/// The first bytes of a file, which tell its kind.
fn head(f: &mut File) -> std::io::Result<Vec<u8>> {
	let mut b = Vec::new();
	f.take(16).read_to_end(&mut b)?;
	Ok(b)
}

fn is_flac(b: &[u8]) -> bool {
	b.starts_with(b"fLaC")
}

fn is_wav(b: &[u8]) -> bool {
	matches!(
		b,
		[
			b'R',
			b'I',
			b'F',
			b'F',
			_,
			_,
			_,
			_,
			b'W',
			b'A',
			b'V',
			b'E',
			..
		]
	) || b.starts_with(b"RF64")
}

/// The bytes of an ID3 tag, which some programs put before FLAC too; 0 if there is none.
fn tag(b: &[u8]) -> usize {
	match b {
		[b'I', b'D', b'3', _, _, _, s @ ..] if s.len() >= 4 => {
			10 + (s[..4].iter()).fold(0, |n, &v| n << 7 | (v & 127) as usize)
		}
		_ => 0,
	}
}

/// WAV and FLAC.
fn read(b: &[u8]) -> Result<Sound, Refused> {
	let behind = b.get(tag(b)..).unwrap_or(&[]);
	if is_flac(behind) {
		Ok(flac::decode(behind)?)
	} else if is_wav(b) {
		wav::decode(b, b.len())
	} else {
		Err(refused(b))
	}
}

/// The sound of a file that is not read here: what `by` makes of it with `ffmpeg`, if it is of another kind.
fn other(why: Refused, by: impl FnOnce(&Path) -> Result<Sound, String>) -> Result<Sound, String> {
	match (why, convert::program()) {
		(Refused::Broken(e), _) => Err(e),
		(Refused::Kind(_), Some(p)) => by(&p),
		(Refused::Kind(kind), None) => Err(format!(
			"{kind}: only WAV and FLAC are read without ffmpeg, which is neither beside this program nor in PATH"
		)),
	}
}

/// What these bytes are.
fn refused(b: &[u8]) -> Refused {
	let kind = match b {
		[] => return "an empty file".into(),
		[b'I', b'D', b'3', ..] | [0xff, 0xe2..=0xff, ..] => "an MP3 or AAC file",
		[b'O', b'g', b'g', b'S', ..] => "an Ogg file (Opus or Vorbis)",
		[_, _, _, _, b'f', b't', b'y', b'p', ..] => "an MP4 or M4A file",
		[0x1a, 0x45, 0xdf, 0xa3, ..] => "a Matroska or WebM file",
		[0x30, 0x26, 0xb2, 0x75, ..] => "a WMA file",
		[b'F', b'O', b'R', b'M', ..] => "an AIFF file",
		[b'R', b'I', b'F', b'F', _, _, _, _, b'A', b'V', b'I', ..] => "an AVI file",
		_ => "not a sound file, or none of a known kind",
	};
	Refused::Kind(kind.into())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn other_kinds_are_named() {
		for (b, e) in [
			(&b"OggS...."[..], "Opus"),
			(b"ID3\x04\0\0\0\0\0\0....", "MP3"),
			(b"\0\0\0\x20ftypisom", "M4A"),
			(b"RIFF\0\0\0\0AVI LIST", "AVI"),
			(b"hello", "none of a known kind"),
		] {
			let Refused::Kind(got) = read(b).unwrap_err() else {
				panic!("{e}");
			};
			assert!(got.contains(e), "{got}");
		}
		for (b, e) in [
			(&b""[..], "empty"),
			(b"RIFF\0\0\0\0WAVE", "no sound"),
			(b"fLaC", "FLAC"),
		] {
			let got = read(b).unwrap_err();
			assert!(
				matches!(&got, Refused::Broken(g) if g.contains(e)),
				"{got:?}"
			);
		}
	}

	#[test]
	fn a_file_is_read_as_its_bytes_are() {
		let d = std::env::temp_dir().join(format!("qcli-sound-test-{}", std::process::id()));
		let wav = wav::tests::file(1, 1, 8000, 16, &[0, 0x40, 0, 0x80]);
		let never = AtomicBool::new(false);
		std::fs::write(&d, &wav).unwrap();
		let of = Sound::open(&d, &never).unwrap();
		assert_eq!((of.rate, of.samples.as_slice()), (8000, &[0.5, -1.0][..]));
		assert_eq!(of, Sound::decode(&wav, &never).unwrap());
		std::fs::write(&d, b"").unwrap();
		let e = Sound::open(&d, &never).unwrap_err();
		assert!(
			e.contains("empty") && e.starts_with(&*d.to_string_lossy()),
			"{e}"
		);
		std::fs::remove_file(&d).unwrap();
		assert!(Sound::open(&d, &never).is_err());
	}

	#[test]
	fn a_tag_before_flac() {
		let b = b"ID3\x04\0\0\0\0\x01\x02";
		assert_eq!((tag(b), tag(b"ID3"), tag(b"fLaC")), (140, 0, 0));
	}
}
