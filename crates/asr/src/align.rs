//! When each word is said: its labels are laid over the rows of the encoder (80 ms) so that their probabilities
//! are the largest, and then its start and its end go to the frames near by (10 ms) that look most like one.
//!
//! As the reference does it (`align_word_timestamps` of `transformers`), `torchaudio`'s `forced_align` included.

use tokenizer::pieces::{Pieces, SPACE};

use crate::config::{BLANK, SHRINK};
use crate::prompt::{is_unspaced, Language};

/// How far a word's start or end may move from where the labels put it, what each frame of that costs, and the
/// frames of the shortest word.
const WINDOW: usize = 48;
const PENALTY: f64 = 0.05;
const SHORTEST: usize = 6;
/// Frames a second.
pub const FRAMES: f64 = 100.0;

/// A word of a text, or a token of one without spaces.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
	pub text: String,
	/// whether a space goes before it
	pub spaced: bool,
	/// its first frame and the one behind its last; `None`: nothing in it can be heard, or it was not found
	pub at: Option<[usize; 2]>,
}

/// Why words have no times, or less exact ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trouble {
	/// so many words at the end of the text are not in the sound, or it is too fast for them
	Left(usize),
	/// the times are those of the rows of 80 ms
	Rough,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Aligned {
	pub words: Vec<Word>,
	pub trouble: Vec<Trouble>,
}

/// What was heard of a recording.
pub struct Heard<'a> {
	/// frames of each piece
	pub frames: &'a [usize],
	/// at each frame of a piece the logits of a word that begins and of one that ends
	pub edges: &'a [Vec<[f32; 2]>],
	/// the logarithms of the probabilities of some labels at each row of a piece, `[rows][labels]`
	pub probs: &'a mut dyn FnMut(usize, &[u32]) -> Result<Vec<f32>, String>,
}

/// The tokenizers: the text's, and the labels'.
pub struct Labels<'a> {
	pub text: &'a Pieces,
	pub labels: &'a Pieces,
}

/// Whether a character only says which form the one before it has, as in the names of people and places in Japanese:
/// nobody says it.
fn picks_a_form(c: char) -> bool {
	matches!(c as u32, 0xfe00..=0xfe0f | 0xe0100..=0xe01ef)
}

/// A text without regard to case.
fn folded(s: &str) -> String {
	let lower = |s: &str| s.chars().flat_map(char::to_lowercase).collect::<String>();
	let one = |c: char| match c {
		// (whose capital is the one of i)
		'ı' => c.to_string(),
		_ => lower(&c.to_uppercase().collect::<String>()),
	};
	lower(s).chars().map(one).collect()
}

impl Labels<'_> {
	/// The words of `text`, and the labels of each.
	fn of(&self, text: &str, l: Option<Language>) -> Vec<(Word, Vec<u32>)> {
		let labels = |s: &str| {
			let s: String = s.chars().filter(|&c| !picks_a_form(c)).collect();
			let all = self.labels.encode(&folded(&self.text.plain(&s)));
			let all = all.into_iter().filter(|&l| l as usize != BLANK);
			all.collect::<Vec<u32>>()
		};
		let word = |text: String, spaced: bool| {
			let l = labels(&text);
			let at = None;
			(Word { text, spaced, at }, l)
		};
		if !is_unspaced(l, text) {
			let all = text.split_whitespace();
			return all.map(|w| word(w.to_string(), true)).collect();
		}
		let all = self.text.split(text);
		let one = |t: String| match t.strip_prefix(SPACE) {
			Some(t) => (t.to_string(), true),
			None => (t, false),
		};
		let mut words: Vec<(Word, Vec<u32>)> = Vec::new();
		let mut space = false;
		for (t, spaced) in all.into_iter().map(one) {
			space |= spaced;
			if !t.is_empty() {
				words.push(word(t, space && !words.is_empty()));
				space = false;
			}
		}
		words
	}
}

/// Labels that repeat the one before: each needs a row more.
fn repeats(labels: &[u32]) -> usize {
	labels.windows(2).filter(|w| w[0] == w[1]).count()
}

/// The likeliest way through the rows `lp` `[rows][n]` that has the labels `to`, places among the `n`, in their
/// order: the place of each row's label, `blank` between them. There must be a row for each label and one for each
/// repeated one.
fn way(lp: &[f32], n: usize, to: &[usize], blank: usize) -> Vec<usize> {
	let rows = lp.len() / n;
	let (count, states) = (to.len(), 2 * to.len() + 1);
	let need = count + to.windows(2).filter(|w| w[0] == w[1]).count();
	debug_assert!(rows >= need && rows > 0);
	let label = |s: usize| {
		if s.is_multiple_of(2) {
			blank
		} else {
			to[s / 2]
		}
	};
	let mut back = vec![0u8; rows * states];
	let mut last = vec![f32::NEG_INFINITY; states];
	let mut now = last.clone();
	// the states that a way can be in from which it still gets to the end, and those it can have got to
	let mut start = (rows == need) as usize;
	let mut end = if states == 1 { 1 } else { 2 };
	for s in start..end {
		last[s] = lp[label(s)];
	}
	for t in 1..rows {
		if rows - t <= need {
			if start % 2 == 1 && start / 2 + 1 < count && to[start / 2] != to[start / 2 + 1] {
				start += 1;
			}
			start += 1;
		}
		if t <= need {
			if end % 2 == 0 && end < 2 * count && to[end / 2 - 1] != to[end / 2] {
				end += 1;
			}
			end += 1;
		}
		now.fill(f32::NEG_INFINITY);
		let (lp, back) = (&lp[t * n..][..n], &mut back[t * states..][..states]);
		for s in start..end.min(states) {
			let stay = last[s];
			let step = if s > 0 {
				last[s - 1]
			} else {
				f32::NEG_INFINITY
			};
			// (over the blank between two labels that differ)
			let skip = match s % 2 == 1 && s > 1 && to[s / 2] != to[s / 2 - 1] {
				true => last[s - 2],
				false => f32::NEG_INFINITY,
			};
			let (best, from) = if skip > step && skip > stay {
				(skip, 2)
			} else if step > stay && step > skip {
				(step, 1)
			} else {
				(stay, 0)
			};
			now[s] = best + lp[label(s)];
			back[s] = from;
		}
		std::mem::swap(&mut last, &mut now);
	}
	let mut s = match states > 1 && last[states - 1] <= last[states - 2] {
		true => states - 2,
		false => states - 1,
	};
	let mut out = vec![blank; rows];
	for t in (0..rows).rev() {
		out[t] = label(s);
		s -= back[t * states + s] as usize;
	}
	out
}

/// The runs of labels in a way: their first row and the one behind the last.
fn runs(way: &[usize], blank: usize) -> Vec<[usize; 2]> {
	let mut all: Vec<[usize; 2]> = Vec::new();
	for (t, &l) in way.iter().enumerate() {
		if l == blank {
			continue;
		}
		match all.last_mut() {
			Some(r) if t > 0 && way[t - 1] == l => r[1] = t + 1,
			_ => all.push([t, t + 1]),
		}
	}
	all
}

/// Labels without repetition, the blank behind them, and the places of `labels` among these.
fn few(labels: &[u32]) -> (Vec<u32>, Vec<usize>) {
	let mut all = labels.to_vec();
	all.sort_unstable();
	all.dedup();
	let at = |l: &u32| all.partition_point(|a| a < l);
	let places = labels.iter().map(at).collect();
	all.push(BLANK as u32);
	(all, places)
}

/// The text `text` over piece `i`.
pub fn piece(
	t: &Labels,
	text: &str,
	l: Option<Language>,
	h: &mut Heard,
	i: usize,
) -> Result<Aligned, String> {
	let words = t.of(text, l);
	let labels: Vec<u32> = words.iter().flat_map(|w| w.1.clone()).collect();
	let need = labels.len() + repeats(&labels);
	let rows = h.frames[i].div_ceil(SHRINK);
	if labels.is_empty() {
		return Ok(finish(words, &[], h, &[i], Vec::new()));
	}
	// (for faster speech each row counts twice)
	let Some(split) = [1, 2].into_iter().find(|s| rows * s >= need) else {
		return Ok(finish(words, &[], h, &[i], Vec::new()));
	};
	let (which, to) = few(&labels);
	let mut lp = (h.probs)(i, &which)?;
	if split > 1 {
		let twice = |r: &[f32]| [r, r].concat();
		lp = lp.chunks_exact(which.len()).flat_map(twice).collect();
	}
	let blank = which.len() - 1;
	let step = SHRINK / split;
	let spans = runs(&way(&lp, which.len(), &to, blank), blank);
	let spans: Vec<_> = spans.iter().map(|s| s.map(|t| t * step)).collect();
	Ok(finish(words, &spans, h, &[i], Vec::new()))
}

/// The text `text` over all pieces of a recording.
pub fn whole(
	t: &Labels,
	text: &str,
	l: Option<Language>,
	h: &mut Heard,
) -> Result<Aligned, String> {
	let all: Vec<usize> = (0..h.frames.len()).collect();
	if all.len() == 1 {
		return piece(t, text, l, h, 0);
	}
	let words = t.of(text, l);
	let labels: Vec<u32> = words.iter().flat_map(|w| w.1.clone()).collect();
	let spans = across(&labels, h)?;
	// where each row begins, and its piece ends
	let (mut starts, mut ends, mut at) = (Vec::new(), Vec::new(), 0);
	for &n in h.frames {
		starts.extend((0..n.div_ceil(SHRINK)).map(|r| at + r * SHRINK));
		at += n;
		ends.resize(starts.len(), at);
	}
	let frames = |[a, b]: [usize; 2]| [starts[a], (starts[b - 1] + SHRINK).min(ends[b - 1])];
	let spans: Vec<_> = spans.into_iter().map(frames).collect();
	Ok(finish(words, &spans, h, &all, Vec::new()))
}

/// The rows of the labels over all pieces, of as many as the sound holds. What is left of them is laid over the
/// pieces from the first that is not done on, and two more; where a blank lies on both sides of a cut, all up to it
/// is done.
fn across(labels: &[u32], h: &mut Heard) -> Result<Vec<[usize; 2]>, String> {
	let rows: Vec<usize> = h.frames.iter().map(|f| f.div_ceil(SHRINK)).collect();
	let all = rows.len();
	let (mut spans, mut first, mut done) = (Vec::new(), 0, 0);
	for cut in 1..=all {
		if done == labels.len() {
			break;
		}
		let to = (cut + 2).min(all);
		let held: usize = rows[first..to].iter().sum();
		let end = match to == all {
			true => labels.len(),
			false => labels.len().min(done + held),
		};
		let part = &labels[done..end];
		let need = part.len() + repeats(part);
		let (which, places) = few(part);
		let mut lp = Vec::with_capacity((held + need) * which.len());
		for i in first..to {
			lp.extend((h.probs)(i, &which)?);
		}
		if to < all || held < need {
			// rows that anything goes with: labels that the sound does not hold end up there
			lp.resize(lp.len() + need * which.len(), 0.0);
		}
		let blank = which.len() - 1;
		let way = way(&lp, which.len(), &places, blank);
		let end: usize = rows[first..cut].iter().sum();
		if cut < all && !(way[end - 1] == blank && way[end] == blank) {
			continue;
		}
		let before: usize = rows[..first].iter().sum();
		let kept = runs(&way[..end], blank);
		done += kept.len();
		spans.extend(kept.iter().map(|s| s.map(|t| t + before)));
		first = cut;
	}
	Ok(spans)
}

/// The words with the times that the spans of their labels give them, in frames of the pieces `of` as one.
fn finish(
	words: Vec<(Word, Vec<u32>)>,
	spans: &[[usize; 2]],
	h: &Heard,
	of: &[usize],
	mut trouble: Vec<Trouble>,
) -> Aligned {
	let all: usize = of.iter().map(|&i| h.frames[i]).sum();
	let (mut out, mut at, mut left) = (Vec::new(), 0, 0);
	for (mut w, labels) in words {
		if !labels.is_empty() {
			// (a word that is not there as a whole is not, nor are those behind it)
			match spans.get(at..at + labels.len()).filter(|_| left == 0) {
				Some(s) => w.at = Some([s[0][0], s[labels.len() - 1][1]]),
				None => left += 1,
			}
			at += labels.len();
		}
		out.push(w);
	}
	let anchors: Vec<[usize; 2]> = out.iter().filter_map(|w| w.at).collect();
	let edges = of.iter().flat_map(|&i| &h.edges[i][..h.frames[i]]);
	let places = place(&edges.copied().collect::<Vec<_>>(), &anchors);
	if left > 0 {
		trouble.push(Trouble::Left(left));
	}
	if places.is_none() {
		trouble.push(Trouble::Rough);
	}
	let rough = anchors.iter().map(|&[a, b]| [a, b.min(all)]);
	let mut places = places.unwrap_or_else(|| rough.collect()).into_iter();
	for at in out.iter_mut().filter_map(|w| w.at.as_mut()) {
		*at = places.next().unwrap_or(*at);
	}
	Aligned {
		words: out,
		trouble,
	}
}

/// Where the words begin and end by the logits `edges` of either at each frame, near the `anchors`: the places with
/// the largest sum of the probabilities' logarithms less what it costs to move, each word [`SHORTEST`] frames long
/// at least and none before the last one's end. `None` if there are no such places.
fn place(edges: &[[f32; 2]], anchors: &[[usize; 2]]) -> Option<Vec<[usize; 2]>> {
	const NEVER: f64 = -1e18;
	// (the last word may end behind the last frame)
	let positions = edges.len() + 1;
	let score = |t: usize, end: usize| {
		let v = edges[t.min(edges.len() - 1)][end] as f64;
		// the logarithm of the logistic function
		v.min(0.0) - (-v.abs()).exp().ln_1p()
	};
	// for each edge its first position, and for each one from there on the best of the last edge's
	let mut from: Vec<(usize, Vec<usize>)> = Vec::new();
	let (mut first, mut best, mut best_at): (usize, Vec<f64>, Vec<usize>) = Default::default();
	let mut values: Vec<f64> = Vec::new();
	for (i, &anchor) in anchors.iter().flatten().enumerate() {
		let end = i % 2;
		let low = anchor.saturating_sub(WINDOW);
		let high = (anchor + WINDOW).min(positions - 1);
		if low > high {
			return None;
		}
		let gap = if end == 1 { SHORTEST } else { 0 };
		let mut back = Vec::new();
		values.clear();
		for p in low..=high {
			let own = score(p, end) - PENALTY * p.abs_diff(anchor) as f64;
			if i == 0 {
				values.push(own);
				continue;
			}
			let last = (p.checked_sub(gap)).and_then(|p| p.checked_sub(first));
			let last = last.map(|l| l.min(best.len() - 1));
			let before = last.map_or(NEVER, |l| best[l]);
			values.push(match before > NEVER / 2.0 {
				true => own + before,
				false => NEVER,
			});
			back.push(last.map_or(0, |l| best_at[l]));
		}
		if values.iter().all(|&v| v < NEVER / 2.0) {
			return None;
		}
		from.push((first, back));
		first = low;
		(best, best_at) = (Vec::new(), Vec::new());
		let mut top = (f64::NEG_INFINITY, 0);
		for (at, &v) in values.iter().enumerate() {
			// (of equal ones the last)
			if v >= top.0 {
				top = (v, at);
			}
			best.push(top.0);
			best_at.push(top.1);
		}
	}
	let mut at = 0;
	for (i, v) in values.iter().enumerate() {
		if *v > values[at] {
			at = i;
		}
	}
	let mut path = Vec::new();
	for (start, back) in from.iter().rev() {
		path.push(first + at);
		if !back.is_empty() {
			(at, first) = (back[at], *start);
		}
	}
	path.reverse();
	Some(path.chunks_exact(2).map(|p| [p[0], p[1]]).collect())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn case_does_not_count() {
		assert_eq!(
			folded("Straße GROẞ Σας ΌΣΟΣ ırmak"),
			"strasse gross σασ όσοσ ırmak"
		);
	}

	/// Rows of 3 labels of which `best` has nearly all of the probability.
	fn rows(best: &[usize]) -> Vec<f32> {
		let one = |&b: &usize| (0..3).map(move |i| if i == b { -0.1 } else { -3.0 });
		best.iter().flat_map(one).collect()
	}

	#[test]
	fn labels_find_their_rows() {
		// (2 is the blank)
		let w = way(&rows(&[2, 0, 0, 2, 1, 2]), 3, &[0, 1], 2);
		assert_eq!(w, [2, 0, 0, 2, 1, 2]);
		assert_eq!(runs(&w, 2), [[1, 3], [4, 5]]);
		// one label twice needs a blank between, though no row looks like one
		let w = way(&rows(&[0, 0, 0]), 3, &[0, 0], 2);
		assert_eq!(w, [0, 2, 0]);
		// as many rows as labels
		assert_eq!(way(&rows(&[2, 2]), 3, &[0, 1], 2), [0, 1]);
		assert_eq!(way(&rows(&[0]), 3, &[1], 2), [1]);
	}

	/// Logits of edges that are sure at `at` and small elsewhere.
	fn edges(n: usize, at: &[[usize; 2]]) -> Vec<[f32; 2]> {
		let mut v = vec![[-9.0f32; 2]; n];
		for &[a, b] in at {
			v[a][0] = 9.0;
			if b < n {
				v[b][1] = 9.0;
			}
		}
		v
	}

	#[test]
	fn edges_are_near_the_anchors() {
		let e = edges(200, &[[13, 44], [47, 90]]);
		let found = place(&e, &[[16, 40], [40, 96]]).unwrap();
		assert_eq!(found, [[13, 44], [47, 90]]);
		// too far away
		let found = place(&e, &[[100, 145]]).unwrap();
		assert_eq!(found, [[100, 145]]);
		// words that do not fit one after the other
		assert_eq!(place(&edges(8, &[]), &[[0, 8], [0, 8]]), None);
		assert_eq!(place(&e, &[]), Some(Vec::new()));
	}
}
