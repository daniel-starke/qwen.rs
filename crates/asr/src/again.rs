//! What a text leaves out. The decoder sometimes skips a sentence, most often one that somebody says a second time,
//! and is as sure of the rest as ever; but it never looked at that part of the sound. Such a piece is heard again in
//! parts, cut where the gap begins and ends, and the first text gets what it lacks from theirs. A text that goes round
//! in circles is replaced by those of the piece's halves.

use std::ops::Range;

use crate::config::SHRINK;
use crate::mel::Mel;

/// Rows (80 ms) of sound that a gap has at least, and how much a row in one is looked at at most, by all tokens.
const LEAST: usize = 20;
const LOOKS: f32 = 0.2;
/// Rows of the shortest part, and how far a cut may be from the gap's end for a quieter place.
const SHORT: usize = 16;
const NEAR: usize = 6;
/// Frames whose loudness tells how quiet a place is.
const QUIET: usize = 10;
/// The rows on both sides that a row's loudness is compared with, where between the quietest and the loudest of them
/// silence ends, and how far these are apart at least, as a share of the piece's; and where between those of the
/// piece it ends anyway: a part with nothing but noise is made as loud as speech, and words may be heard in it.
const AROUND: usize = 25;
const SILENCE: f32 = 0.2;
const EVEN: f32 = 0.2;
const FLOOR: f32 = 0.1;
/// Words that a text gets at once at least, characters of one without spaces, and how many letters of all that the
/// gap has room for.
const WORDS: usize = 3;
const CHARS: usize = 9;
const ENOUGH: f64 = 0.35;
/// A run of up to so many tokens is a circle if it is there so often and has so many tokens in all; in a part, whose
/// text may be made up of noise, fewer do.
const ROUND: usize = 16;
const CIRCLE: [usize; 2] = [6, 24];
const IN_PART: [usize; 2] = [4, 8];

/// The loudness that a share of all has at most.
fn share(sorted: &[f32], of: f32) -> f32 {
	sorted[((sorted.len() - 1) as f32 * of) as usize]
}

/// Which rows of the encoder have a sound, by the loudness of the frames: what is loud for its surroundings, since one
/// speaker may be far quieter than the next, unless these are all alike.
fn sounds(loud: &[f32]) -> Vec<bool> {
	let mean = |f: &[f32]| f.iter().sum::<f32>() / f.len() as f32;
	let rows: Vec<f32> = loud.chunks(SHRINK).map(mean).collect();
	let range = |r: &[f32]| {
		let mut all = r.to_vec();
		all.sort_by(f32::total_cmp);
		[share(&all, 0.1), share(&all, 0.9)]
	};
	let [low, high] = range(&rows);
	let (even, floor) = (EVEN * (high - low), low + FLOOR * (high - low));
	let one = |i: usize| {
		let near = i.saturating_sub(AROUND)..(i + AROUND + 1).min(rows.len());
		let [low, high] = range(&rows[near]);
		high - low > even && rows[i] > floor.max(low + SILENCE * (high - low))
	};
	(0..rows.len()).map(one).collect()
}

/// The stretches of rows with a sound that no token was written from; `seen`: how much each row was looked at.
fn gaps(seen: &[f32], sounds: &[bool]) -> Vec<Range<usize>> {
	let n = seen.len().min(sounds.len());
	let near = |i: usize| {
		let r = i.saturating_sub(1)..(i + 2).min(n);
		seen[r].iter().sum::<f32>() / 3.0
	};
	let mut all = Vec::new();
	let (mut first, mut end, mut count) = (0, 0, 0);
	// (silence neither counts nor ends a gap)
	for i in (0..n).filter(|&i| sounds[i]) {
		if near(i) < LOOKS {
			if count == 0 {
				first = i;
			}
			(count, end) = (count + 1, i + 1);
			continue;
		}
		if count >= LEAST {
			all.push(first..end);
		}
		count = 0;
	}
	if count >= LEAST {
		all.push(first..end);
	}
	all
}

/// The middle of the quietest place among the frames `r`.
fn quietest(loud: &[f32], r: Range<usize>) -> usize {
	let at = |i: usize| loud[i..i + QUIET].iter().sum::<f32>();
	let starts = r.start..r.end.min(loud.len()).saturating_sub(QUIET);
	let best = starts.min_by(|&a, &b| at(a).total_cmp(&at(b)));
	best.unwrap_or(r.start) + QUIET / 2
}

/// Parts of a piece between cuts near the rows `at`, in frames; fewer where they would be too short.
fn parts(loud: &[f32], at: &[usize]) -> Vec<Range<usize>> {
	let (n, short) = (loud.len(), SHORT * SHRINK);
	let (mut all, mut last) = (Vec::new(), 0);
	for f in at.iter().map(|r| r * SHRINK) {
		if f < last + short || f + short > n {
			continue;
		}
		let near = NEAR * SHRINK;
		let cut = quietest(loud, (f - near).max(last + QUIET)..f + near);
		all.push(last..cut);
		last = cut;
	}
	all.push(last..n);
	all
}

/// Whether the text of the tokens `ids` goes round in circles; `part`: it is one of a part.
pub fn circles(ids: &[u32], part: bool) -> bool {
	let [times, all] = if part { IN_PART } else { CIRCLE };
	(1..=ROUND).any(|n| {
		let mut run = 0;
		(n..ids.len()).any(|i| {
			run = if ids[i] == ids[i - n] { run + 1 } else { 0 };
			run + n >= all.max(n * times)
		})
	})
}

/// Why a piece is heard again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Why {
	/// its text leaves out sounds for so many letters
	Gap(f64),
	/// its text is none
	Broken,
}

/// Whether the piece `m` should be heard again, and in which parts (frames). `broken`: its text comes to no end or
/// goes round in circles; `seen`: how much its rows were looked at for `letters` letters.
pub fn plan(
	m: &Mel,
	seen: &[f32],
	letters: usize,
	broken: bool,
) -> Option<(Why, Vec<Range<usize>>)> {
	let loud = m.loudness();
	let (why, at) = if broken {
		(Why::Broken, vec![m.frames / SHRINK / 2])
	} else if letters > 0 {
		let sounds = sounds(&loud);
		let gaps = gaps(seen, &sounds);
		let of = |r: &Range<usize>| sounds[r.clone()].iter().filter(|&&s| s).count();
		let lost: usize = gaps.iter().map(of).sum();
		let all = of(&(0..sounds.len()));
		let each = letters as f64 / (all - lost).max(1) as f64;
		let at = gaps.iter().flat_map(|g| [g.start, g.end]).collect();
		(Why::Gap(each * lost as f64), at)
	} else {
		return None;
	};
	let parts = parts(&loud, &at);
	(parts.len() > 1).then_some((why, parts))
}

/// The letters and digits of a text.
pub fn letters(s: &str) -> usize {
	s.chars().filter(|c| c.is_alphanumeric()).count()
}

/// The words of a text, or its characters.
fn words(s: &str, close: bool) -> Vec<&str> {
	match close {
		true => s.split("").filter(|c| !c.is_empty()).collect(),
		false => s.split_whitespace().collect(),
	}
}

/// The runs in which `b` differs from `a`, by the fewest changes: places in `a`, places in `b`.
fn changes(a: &[String], b: &[String]) -> Vec<[Range<usize>; 2]> {
	let w = b.len() + 1;
	let mut d = vec![0u32; (a.len() + 1) * w];
	for i in (0..=a.len()).rev() {
		for j in (0..=b.len()).rev() {
			d[i * w + j] = match (a.get(i), b.get(j)) {
				(None, _) => (b.len() - j) as u32,
				(_, None) => (a.len() - i) as u32,
				(Some(x), Some(y)) if x == y => d[(i + 1) * w + j + 1],
				_ => {
					let next = [(i + 1) * w + j + 1, (i + 1) * w + j, i * w + j + 1];
					1 + next.map(|k| d[k]).into_iter().min().unwrap_or(0)
				}
			};
		}
	}
	let mut all: Vec<[Range<usize>; 2]> = Vec::new();
	let (mut i, mut j) = (0, 0);
	while i < a.len() || j < b.len() {
		let here = d[i * w + j];
		let (ni, nj) = if i < a.len() && j < b.len() && a[i] == b[j] {
			(i, j) = (i + 1, j + 1);
			continue;
		} else if j < b.len() && d[i * w + j + 1] + 1 == here {
			(i, j + 1)
		} else if i < a.len() && j < b.len() && d[(i + 1) * w + j + 1] + 1 == here {
			(i + 1, j + 1)
		} else {
			(i + 1, j)
		};
		match all.last_mut() {
			Some(r) if r[0].end == i && r[1].end == j => (r[0].end, r[1].end) = (ni, nj),
			_ => all.push([i..ni, j..nj]),
		}
		(i, j) = (ni, nj);
	}
	all
}

/// The text `old` with what it lacks of `new`; `close`: they have no spaces between words. Where they have other
/// words for the same it stays as it is, and so does what has digits: a number takes few looks and long to say, and a
/// part may have it in words.
fn filled(old: &str, new: &str, close: bool) -> String {
	let (a, b) = (words(old, close), words(new, close));
	let plain = |w: &&str| {
		let s = w.chars().filter(|c| c.is_alphanumeric());
		match s.flat_map(char::to_lowercase).collect::<String>() {
			s if s.is_empty() => w.to_string(),
			s => s,
		}
	};
	let [pa, pb] = [&a, &b].map(|w| w.iter().map(plain).collect::<Vec<_>>());
	let least = if close { CHARS } else { WORDS };
	let number = |w: &str| w.contains(char::is_numeric);
	let (mut all, mut at) = (Vec::new(), 0);
	for [i, j] in changes(&pa, &pb) {
		if j.len() >= i.len() + least && !a[i.clone()].iter().any(|w| number(w)) {
			all.extend_from_slice(&a[at..i.start]);
			all.extend_from_slice(&b[j]);
			at = i.end;
		}
	}
	all.extend_from_slice(&a[at..]);
	all.join(if close { "" } else { " " })
}

/// The better text of a piece: `old`, or what it becomes by the one of its parts, `new`, none of which is broken.
pub fn better(why: Why, old: &str, new: &str, close: bool) -> Option<String> {
	match why {
		Why::Broken => Some(new.to_string()),
		Why::Gap(room) => {
			let all = filled(old, new, close);
			let more = letters(&all).saturating_sub(letters(old));
			(more > 0 && more as f64 >= ENOUGH * room).then_some(all)
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::mel::BANDS;

	/// Features that are loud but in the frames `quiet`.
	fn mel(frames: usize, quiet: &[Range<usize>]) -> Mel {
		let row = |f: usize| {
			let q = quiet.iter().any(|r| r.contains(&f));
			[if q { -2.0 } else { 0.5 + (f % 7) as f32 * 0.01 }; BANDS]
		};
		Mel {
			v: (0..frames).flat_map(row).collect(),
			frames,
		}
	}

	#[test]
	fn a_gap_is_cut_out_where_it_is_quiet() {
		// 400 rows, of which 100 to 160 are not looked at; silence in frames 770..800 and 1300..1330
		let m = mel(3200, &[770..800, 1300..1330]);
		let mut seen = vec![1.0; 400];
		seen[100..160].fill(0.01);
		let (why, parts) = plan(&m, &seen, 330, false).unwrap();
		assert!(matches!(why, Why::Gap(room) if (50.0..70.0).contains(&room)));
		assert_eq!(parts.len(), 3);
		assert!((770..800).contains(&parts[0].end), "{parts:?}");
		assert!((1300..1330).contains(&parts[1].end), "{parts:?}");
		assert_eq!((parts[0].start, parts[2].end), (0, 3200));
		// one that is too short, silence, and a text that says nothing
		seen[100..145].fill(1.0);
		assert_eq!(plan(&m, &seen, 330, false), None);
		let silent = mel(3200, &[700..1000, 1000..1400]);
		seen[90..170].fill(0.0);
		assert_eq!(plan(&silent, &seen, 330, false), None);
		assert_eq!(plan(&m, &[0.0; 400], 0, false), None);
	}

	#[test]
	fn a_gap_at_an_end_leaves_two_parts() {
		let m = mel(3200, &[]);
		let mut seen = vec![1.0; 400];
		seen[300..].fill(0.0);
		let (_, parts) = plan(&m, &seen, 330, false).unwrap();
		assert_eq!(parts.len(), 2);
		let (why, parts) = plan(&m, &[1.0; 400], 330, true).unwrap();
		assert_eq!((why, parts.len()), (Why::Broken, 2));
		// too short for two parts
		assert_eq!(plan(&mel(200, &[]), &[1.0; 25], 9, true), None);
	}

	#[test]
	fn circles_are_found() {
		let by = |n: usize, times: usize| {
			let round = (0..times).flat_map(|_| 10..10 + n as u32);
			[1, 2, 3]
				.into_iter()
				.chain(round)
				.chain([4, 5])
				.collect::<Vec<u32>>()
		};
		for (n, times) in [(1, 24), (5, 6), (16, 6)] {
			assert!(circles(&by(n, times), false), "{n} {times}");
		}
		for (n, times) in [(1, 12), (5, 4), (200, 1)] {
			assert!(!circles(&by(n, times), false), "{n} {times}");
		}
		assert!(circles(&by(3, 4), true) && circles(&by(1, 8), true));
		assert!(!circles(&by(1, 5), true) && !circles(&by(9, 3), true));
	}

	#[test]
	fn a_text_gets_what_it_lacks() {
		let old = "It is late. We go home, said he.";
		let new = "It is late. The shop has closed by now. We go home, said she.";
		let all = "It is late. The shop has closed by now. We go home, said he.";
		assert_eq!(filled(old, new, false), all);
		assert_eq!(
			better(Why::Gap(27.0), old, new, false).as_deref(),
			Some(all)
		);
		// far less than there is room for, nothing new, and less than before
		assert_eq!(better(Why::Gap(99.0), old, new, false), None);
		assert_eq!(better(Why::Gap(9.0), old, old, false), None);
		assert_eq!(better(Why::Gap(9.0), old, "It is late.", false), None);
		assert_eq!(filled("", "one two three", false), "one two three");
		// a number in words
		let (old, new) = (
			"It fell by 40.4% again.",
			"It fell by forty point four per cent again.",
		);
		assert_eq!(filled(old, new, false), old);
		// the same sentence twice
		assert_eq!(
			filled("Go on.", "Go on. Go on. Go on now.", false),
			"Go on. Go on. Go on now."
		);
		let old = "地球は丸い。鳥は飛ぶ。";
		let new = "地球は丸い。羽を持ち空を飛べる。鳥は飛ぷ。";
		assert_eq!(
			filled(old, new, true),
			"地球は丸い。羽を持ち空を飛べる。鳥は飛ぶ。"
		);
	}
}
