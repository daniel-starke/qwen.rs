//! Guesses at how a text goes on, for scores and plans: what followed the same tokens before, in this text
//! and in the scores of the songs that a build is calibrated on. They say how many tokens a call of the
//! language model gives, never what is written.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Tokens that a guess depends on at most.
const CONTEXT: usize = 6;
/// What a token of the known scores counts, against one of the text itself.
const KNOWN: f32 = 0.1;
/// What the guess of a shorter context counts among the tokens that followed a longer one.
const SHORTER: f32 = 2.0;
/// The probability of a guess and all before it from which on it is worth its time: a further position
/// of a call takes a fourteenth of the call's time.
const LEAST: f32 = 0.17;

/// The songs that a build is calibrated on (`calib/README.md`).
const SONGS: &[u8] = include_bytes!("../calib/songs.ids");

/// Their tokens.
pub fn songs() -> Vec<Vec<u32>> {
	unpacked(SONGS)
}

/// Sequences of tokens as bytes: three for each, `0xFFFFFF` after a sequence.
pub fn packed(ids: &[Vec<u32>]) -> Vec<u8> {
	let all = ids.iter().flat_map(|s| s.iter().chain([&0xFF_FFFF]));
	all.flat_map(|t| t.to_le_bytes().into_iter().take(3))
		.collect()
}

/// The sequences of [`packed`].
pub fn unpacked(b: &[u8]) -> Vec<Vec<u32>> {
	let ids = b
		.chunks_exact(3)
		.map(|b| u32::from_le_bytes([b[0], b[1], b[2], 0]));
	let ids: Vec<u32> = ids.collect();
	let mut all: Vec<_> = ids
		.split(|&t| t == 0xFF_FFFF)
		.map(<[u32]>::to_vec)
		.collect();
	all.pop();
	all
}

/// What followed: by the tokens before it, tokens and how often.
#[derive(Default)]
struct Followed(HashMap<u64, Vec<(u32, f32)>>);

/// The last `n` tokens of `t` as a key.
fn key(t: &[u32], n: usize) -> u64 {
	let mix = |h: u64, t: &u32| {
		(h ^ *t as u64)
			.wrapping_mul(0x9e37_79b9_7f4a_7c15)
			.rotate_left(29)
	};
	t[t.len() - n..].iter().fold(n as u64, mix)
}

impl Followed {
	/// `t` came after `before`.
	fn add(&mut self, before: &[u32], t: u32) {
		for n in 1..=CONTEXT.min(before.len()) {
			let all = self.0.entry(key(before, n)).or_default();
			match all.iter_mut().find(|a| a.0 == t) {
				Some(a) => a.1 += 1.0,
				None => all.push((t, 1.0)),
			}
		}
	}

	fn after(&self, key: u64) -> &[(u32, f32)] {
		self.0.get(&key).map_or(&[], |v| v)
	}
}

/// The scores of [`songs`], between the tokens that end the plan and that begin the music.
fn known() -> &'static Followed {
	static ALL: OnceLock<Followed> = OnceLock::new();
	ALL.get_or_init(|| {
		let mut all = Followed::default();
		for s in songs() {
			let music = s.iter().position(|&t| t >= MUSIC).unwrap_or(s.len());
			let plan = s[..music].iter().rposition(|&t| t == PLANNED);
			let score = &s[plan.map_or(music, |p| p + 1)..music];
			for i in 1..score.len() {
				all.add(&score[..i], score[i]);
			}
		}
		all
	})
}

/// `</think>` and the first music token.
const PLANNED: u32 = 248069;
const MUSIC: u32 = 248077;

/// Makes what [`Guesses`] know ready, which takes some hundredths of a second.
pub fn prepare() {
	known();
}

/// The guesses for a text.
#[derive(Default)]
pub struct Guesses {
	own: Followed,
	text: Vec<u32>,
}

impl Guesses {
	/// The text goes on with `t`.
	pub fn push(&mut self, t: u32) {
		self.own.add(&self.text, t);
		self.text.push(t);
	}

	/// The likeliest token after `before`, and its probability.
	fn best(&self, before: &[u32]) -> Option<(u32, f32)> {
		let mut p: Vec<(u32, f32)> = Vec::new();
		for n in 1..=CONTEXT.min(before.len()) {
			let k = key(before, n);
			let known = known().after(k).iter().map(|a| (a.0, KNOWN * a.1));
			let new: Vec<(u32, f32)> = self.own.after(k).iter().copied().chain(known).collect();
			if new.is_empty() {
				break;
			}
			let all = new.iter().map(|a| a.1).sum::<f32>() + SHORTER;
			p.iter_mut().for_each(|a| a.1 *= SHORTER / all);
			for (t, c) in new {
				match p.iter_mut().find(|a| a.0 == t) {
					Some(a) => a.1 += c / all,
					None => p.push((t, c / all)),
				}
			}
		}
		p.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))
	}

	/// What follows, up to `most` tokens, as far as it is worth trying.
	pub fn next(&self, most: usize) -> Vec<u32> {
		let mut t = self.text[self.text.len().saturating_sub(CONTEXT)..].to_vec();
		let (from, mut all) = (t.len(), 1f32);
		while t.len() < from + most {
			let Some((next, p)) = self.best(&t) else {
				break;
			};
			all *= p;
			if all < LEAST {
				break;
			}
			t.push(next);
		}
		t.split_off(from)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn what_repeats_is_guessed() {
		let mut g = Guesses::default();
		assert!(g.next(7).is_empty());
		// (tokens that no score has)
		const T: u32 = 1 << 20;
		for t in [1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5, 9, 1, 2] {
			g.push(T + t);
		}
		assert_eq!(g.next(4), [3, 4, 5, 9].map(|t| T + t));
		assert_eq!(g.next(1), [T + 3]);
		g.push(T + 77);
		assert!(g.next(7).is_empty());
	}

	#[test]
	fn scores_are_known() {
		// how the known ones go on after their first tokens, in a new text
		let s = songs().into_iter().next().unwrap();
		let plan = s.iter().rposition(|&t| t == PLANNED).unwrap();
		let mut g = Guesses::default();
		s[plan + 1..][..12].iter().for_each(|&t| g.push(t));
		assert!(!g.next(7).is_empty());
		assert_eq!(unpacked(&packed(&songs())), songs());
	}
}
