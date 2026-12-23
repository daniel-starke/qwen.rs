//! The file beside a song that a retake goes on from: what the song was made of and its latent.

use std::path::Path;

use cardbuild::qwen4::file::{self, Tensor};
use cardbuild::st::Checkpoint;

use crate::cond::Condition;
use crate::stages::{Song, TOKENS};
use crate::LATENT;

/// The file's extension.
pub const EXTENSION: &str = "song";
const FORMAT: &str = "music-song";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
	pub song: Song,
	pub seed: u64,
	/// a row of [`LATENT`] for every music token
	pub latent: Vec<f32>,
}

fn text(name: &str, t: &str) -> Tensor {
	Tensor {
		name: name.into(),
		dtype: "U8",
		shape: vec![t.len()],
		data: t.as_bytes().to_vec(),
	}
}

impl State {
	pub fn save(&self, p: &Path) -> Result<(), String> {
		let (s, c) = (&self.song, &self.song.condition);
		let mut t = vec![
			text("caption", &s.caption),
			text("lyrics", &s.lyrics),
			text("plan", &s.plan),
			text("condition.caption", &c.caption),
			text("condition.lyrics", &c.lyrics),
			text("condition.seconds", &c.seconds.to_string()),
		];
		let may = [
			("score", &s.score),
			("condition.bpm", &c.bpm),
			("condition.metre", &c.metre),
			("condition.key", &c.key),
			("condition.language", &c.language),
		];
		t.extend(may.iter().filter_map(|(n, v)| Some(text(n, v.as_deref()?))));
		t.push(Tensor {
			name: "tokens".into(),
			dtype: "U8",
			shape: vec![s.tokens.len(), 2],
			data: s
				.tokens
				.iter()
				.flat_map(|&t| (t as u16).to_le_bytes())
				.collect(),
		});
		let mut half = vec![0u16; self.latent.len()];
		quant::f32_to_f16_slice(&self.latent, &mut half);
		t.push(Tensor {
			name: "latent".into(),
			dtype: "F16",
			shape: vec![self.latent.len() / LATENT, LATENT],
			data: half.iter().flat_map(|v| v.to_le_bytes()).collect(),
		});
		let meta = [
			("format", FORMAT.to_string()),
			("seed", self.seed.to_string()),
		];
		file::write(p, &meta, &t)
	}

	pub fn read(p: &Path) -> Result<State, String> {
		let f = Checkpoint::open_file(p)?;
		let no = |what: &str| format!("{}: {what}", p.display());
		if f.meta("format") != Some(FORMAT) {
			return Err(no("not a song's file"));
		}
		let raw = |n: &str| match f.shape(n)?[0] {
			0 => Ok(Vec::new()),
			rows => f.bytes(n, 0, rows),
		};
		let get = |n: &str| String::from_utf8(raw(n)?).map_err(|_| no("a text that is none"));
		let may = |n: &str| match f.has(n) {
			true => get(n).map(Some),
			false => Ok(None),
		};
		let tokens = raw("tokens")?;
		let tokens = tokens
			.chunks_exact(2)
			.map(|b| u16::from_le_bytes([b[0], b[1]]) as u32);
		let song = Song {
			caption: get("caption")?,
			lyrics: get("lyrics")?,
			plan: get("plan")?,
			score: may("score")?,
			condition: Condition {
				caption: get("condition.caption")?,
				lyrics: get("condition.lyrics")?,
				seconds: get("condition.seconds")?
					.parse()
					.map_err(|_| no("no length"))?,
				bpm: may("condition.bpm")?,
				metre: may("condition.metre")?,
				key: may("condition.key")?,
				language: may("condition.language")?,
			},
			tokens: tokens.collect(),
		};
		let half: Vec<u16> = raw("latent")?
			.chunks_exact(2)
			.map(|b| u16::from_le_bytes([b[0], b[1]]))
			.collect();
		let mut latent = vec![0f32; half.len()];
		quant::f16_to_f32_slice(&half, &mut latent);
		if song.tokens.iter().any(|&t| t as usize >= TOKENS) {
			return Err(no("a music token that there is not"));
		}
		if latent.len() != song.tokens.len() * LATENT {
			return Err(no("its latent has another length"));
		}
		let seed = f.meta("seed").and_then(|s| s.parse().ok());
		Ok(State {
			song,
			seed: seed.ok_or_else(|| no("no seed"))?,
			latent,
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_song_comes_back() {
		let p = std::env::temp_dir().join(format!("state-{}.song", std::process::id()));
		let mut s = State {
			song: Song {
				caption: "A \"song\"\\ é".into(),
				lyrics: "[Verse]\nla\n".into(),
				plan: "<think>\nbpm: 90\n</think>".into(),
				score: Some("X:1\nK:C\nabc|\n".into()),
				condition: Condition {
					seconds: 60.5,
					key: Some("B♭ major".into()),
					..Condition::default()
				},
				tokens: vec![0, 32767, 258],
			},
			seed: u64::MAX,
			latent: (0..3 * LATENT).map(|i| i as f32 * 0.25).collect(),
		};
		for _ in 0..2 {
			s.save(&p).unwrap();
			assert_eq!(State::read(&p).unwrap(), s);
			(s.song.score, s.song.tokens, s.latent) = (None, Vec::new(), Vec::new());
		}
		s.song.tokens = vec![TOKENS as u32];
		s.latent = vec![0.0; LATENT];
		s.save(&p).unwrap();
		assert!(State::read(&p).is_err());
		std::fs::write(&p, "no such file").unwrap();
		assert!(State::read(&p).is_err());
		std::fs::remove_file(&p).unwrap();
	}
}
