//! Reads a score in ABC notation (version 2.1) as notes in time: the voices, chord names, section
//! marks, and changes of tempo, metre and key.
//!
//! The model writes two voices of single notes by turns, some bars each, with chord names over the
//! first one and lines as `% chorus` between the sections. Scores that people write or edit may have
//! more: tuplets, broken rhythm, notes in brackets, inline fields. What has no sound here is passed
//! over: decorations, grace notes, words, slurs, overlays (`&`). A repeat is played once.

use std::collections::HashMap;

use crate::plan;

/// Time is counted in these parts of a whole note, of which tuplets of 3, 5 and 7 take whole numbers.
pub const WHOLE: i64 = 80640;
/// Numbers in a length, and bars of a rest, at most.
const MOST: i64 = 4096;

#[derive(Clone, Debug, PartialEq)]
pub struct Note {
	pub at: i64,
	pub len: i64,
	/// 60 for the middle C
	pub pitch: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
	/// flats are negative
	pub sharps: i32,
	pub minor: bool,
}

#[derive(Debug, Default)]
pub struct Tune {
	pub title: String,
	pub voices: Vec<Voice>,
	/// What stands over the notes as chords do, in order; an empty name where a chord ends without
	/// another, behind the others of its time.
	pub chords: Vec<(i64, String)>,
	/// The sections' names.
	pub marks: Vec<(i64, String)>,
	/// Quarter notes a minute.
	pub tempos: Vec<(i64, f64)>,
	pub metres: Vec<(i64, (u32, u32))>,
	pub keys: Vec<(i64, Key)>,
	pub end: i64,
}

#[derive(Clone, Debug)]
pub struct Voice {
	id: String,
	pub name: String,
	pub notes: Vec<Note>,
	/// where it has come to
	at: i64,
	unit: i64,
	metre: (u32, u32),
	sharps: i32,
	/// signs of this bar by the note's letter
	signs: HashMap<u8, i32>,
	/// the notes just written, by place in the staff, and their length without what a tie added
	last: Vec<(i32, usize)>,
	last_len: i64,
	/// those that the next notes prolong
	tied: Vec<(i32, usize)>,
	/// a factor for the next note's length, from a broken rhythm
	broken: Option<(i64, i64)>,
	/// a factor for the lengths of so many notes, from a tuplet
	tuplet: Option<(i64, i64, i64)>,
	has_chords: bool,
}

/// Letters by the circle of fifths, and their semitones over C.
const FIFTHS: &[u8; 7] = b"FCGDAEB";
const SEMITONES: [(u8, i32); 7] = [
	(b'C', 0),
	(b'D', 2),
	(b'E', 4),
	(b'F', 5),
	(b'G', 7),
	(b'A', 9),
	(b'B', 11),
];

/// Semitones of the letter `l`, a capital, over C.
pub fn semitone(l: u8) -> Option<i32> {
	SEMITONES.iter().find(|s| s.0 == l).map(|s| s.1)
}

/// The key of a `K:` field; none if it names no tonic.
fn key(field: &str) -> Option<Key> {
	let mut c = field.trim().chars();
	let l = c.next()?;
	let tonic = FIFTHS.iter().position(|f| *f as char == l)? as i32 - 1;
	let rest = c.as_str();
	let (sign, rest) = match rest.chars().next() {
		Some(s @ ('#' | '♯')) => (7, &rest[s.len_utf8()..]),
		Some(s @ ('b' | '♭')) => (-7, &rest[s.len_utf8()..]),
		_ => (0, rest),
	};
	let mode: String = rest
		.trim_start()
		.chars()
		.take_while(|c| c.is_alphabetic())
		.collect();
	let mode = mode.to_lowercase();
	let of = |names: &[&str]| names.iter().any(|n| mode.starts_with(n));
	let (minor, shift) = match () {
		_ if of(&["maj", "ion"]) => (false, 0),
		_ if of(&["mix"]) => (false, -1),
		_ if mode == "m" || of(&["min", "aeo"]) => (true, -3),
		_ if of(&["dor"]) => (true, -2),
		_ if of(&["phr"]) => (true, -4),
		_ if of(&["loc"]) => (true, -5),
		_ if of(&["lyd"]) => (false, 1),
		_ => (false, 0),
	};
	Some(Key {
		sharps: tonic + sign + shift,
		minor,
	})
}

fn metre(field: &str) -> Option<(u32, u32)> {
	match field.trim() {
		"C" => return Some((4, 4)),
		"C|" => return Some((2, 2)),
		_ => {}
	}
	let (a, b) = field.split_once('/')?;
	let n = a.trim().trim_matches(['(', ')']).split('+');
	let n = n
		.map(|n| n.trim().parse::<u32>().ok())
		.sum::<Option<u32>>()?;
	let d = b.trim().parse::<u32>().ok()?;
	((1..=64).contains(&n) && d.is_power_of_two() && d <= 64).then_some((n, d))
}

/// The unit of length of an `L:` field.
fn unit(field: &str) -> Option<i64> {
	let (a, b) = field.trim().split_once('/').unwrap_or((field.trim(), "1"));
	let (a, b) = (a.parse::<i64>().ok()?, b.parse::<i64>().ok()?);
	((1..=16).contains(&a) && (1..=512).contains(&b)).then(|| WHOLE * a / b)
}

/// The digits of `b` from `i` on, which moves behind them.
fn number(b: &[u8], i: &mut usize) -> Option<i64> {
	let from = *i;
	let mut n = 0i64;
	while let Some(d) = b.get(*i).filter(|c| c.is_ascii_digit()) {
		n = (n * 10 + (d - b'0') as i64).min(MOST);
		*i += 1;
	}
	(*i > from).then_some(n)
}

/// A factor as `3`, `3/2`, `/` or `//`.
fn factor(b: &[u8], i: &mut usize) -> (i64, i64) {
	let n = number(b, i).unwrap_or(1);
	let mut d = 1;
	while b.get(*i) == Some(&b'/') {
		*i += 1;
		d = (d * number(b, i).unwrap_or(2).max(1)).min(MOST);
	}
	(n, d)
}

/// The value of `name` or `nm` of a `V:` field.
fn voice_name(field: &str) -> Option<&str> {
	[" name=\"", " nm=\""]
		.iter()
		.find_map(|k| Some(field.split_once(k)?.1.split_once('"')?.0))
}

impl Voice {
	fn new(id: &str, like: &Voice) -> Voice {
		Voice {
			id: id.into(),
			name: id.into(),
			..like.clone()
		}
	}

	/// What a voice begins with.
	fn blank() -> Voice {
		Voice {
			id: String::new(),
			name: "Melody".into(),
			notes: Vec::new(),
			at: 0,
			unit: 0,
			metre: (4, 4),
			sharps: 0,
			signs: HashMap::new(),
			last: Vec::new(),
			last_len: 0,
			tied: Vec::new(),
			broken: None,
			tuplet: None,
			has_chords: false,
		}
	}

	/// The unit of length without an `L:` field.
	fn default_unit(&mut self) {
		if self.unit == 0 {
			let short = self.metre.0 * 4 < self.metre.1 * 3;
			self.unit = WHOLE / if short { 16 } else { 8 };
		}
	}

	/// The length of the next note or rest, `f` units.
	fn length(&mut self, f: (i64, i64)) -> i64 {
		let mut len = self.unit * f.0 / f.1;
		if let Some((n, d)) = self.broken.take() {
			len = len * n / d;
		}
		if let Some((n, d, left)) = self.tuplet {
			len = len * n / d;
			self.tuplet = (left > 1).then_some((n, d, left - 1));
		}
		len
	}

	/// Notes at once, by place in the staff, sign and whether a tie follows it, for `len`; none are a
	/// rest.
	fn notes(&mut self, all: &[(i32, Option<i32>, bool)], len: i64) {
		let tied = std::mem::take(&mut self.tied);
		self.last.clear();
		self.last_len = len;
		for &(place, sign, on) in all {
			let letter = b"CDEFGAB"[place.rem_euclid(7) as usize];
			if let Some(s) = sign {
				self.signs.insert(letter, s);
			}
			// (a tied note keeps its sign over the bar)
			let old = tied.iter().find(|t| t.0 == place);
			let n = match (old, sign) {
				(Some(&(_, n)), None) => {
					self.notes[n].len += len;
					n
				}
				_ => {
					let fifth = FIFTHS.iter().position(|f| *f == letter).unwrap_or(0) as i32;
					let own = (self.sharps - fifth + 6).div_euclid(7);
					let shift = self.signs.get(&letter).copied().unwrap_or(own);
					let p = 60 + 12 * place.div_euclid(7) + semitone(letter).unwrap_or(0) + shift;
					// (a tie to a note with a sign of its own may still be to the same pitch)
					let same = old.filter(|o| self.notes[o.1].pitch as i32 == p);
					if let Some(&(_, n)) = same {
						self.notes[n].len += len;
						n
					} else {
						if len == 0 || !(0..128).contains(&p) {
							continue;
						}
						self.notes.push(Note {
							at: self.at,
							len,
							pitch: p as u8,
						});
						self.notes.len() - 1
					}
				}
			};
			self.last.push((place, n));
			if on {
				self.tied.push((place, n));
			}
		}
		self.at += len;
	}

	/// `>` or `<`, `n` of them: the note before takes from the next one, or gives to it.
	fn uneven(&mut self, longer: bool, n: u32) {
		let half = 1i64 << n.min(3);
		let (short, long) = ((1, half), (2 * half - 1, half));
		let (this, next) = if longer { (long, short) } else { (short, long) };
		let more = self.last_len * this.0 / this.1 - self.last_len;
		for (_, n) in &self.last {
			self.notes[*n].len += more;
		}
		self.at += more;
		self.last_len += more;
		self.broken = Some(next);
	}

	fn bar(&self) -> i64 {
		WHOLE * self.metre.0 as i64 / self.metre.1 as i64
	}
}

/// Reads a note's place in the staff, 0 for the middle C, and its sign from `i` on, which moves behind
/// them.
fn note(b: &[u8], i: &mut usize) -> Option<(i32, Option<i32>)> {
	let (mut at, mut sign) = (*i, None);
	while let Some(c) = b.get(at) {
		let s = match c {
			b'^' => 1,
			b'_' => -1,
			b'=' => 0,
			_ => break,
		};
		sign = Some(sign.unwrap_or(0) + s);
		at += 1;
	}
	let l = b
		.get(at)
		.filter(|l| matches!(l, b'A'..=b'G' | b'a'..=b'g'))?;
	at += 1;
	let step = b"CDEFGAB"
		.iter()
		.position(|c| *c == l.to_ascii_uppercase())?;
	let mut place = step as i32 + if l.is_ascii_lowercase() { 7 } else { 0 };
	while let Some(c) = b.get(at) {
		place += match c {
			b'\'' => 7,
			b',' => -7,
			_ => break,
		};
		at += 1;
	}
	*i = at;
	Some((place, sign))
}

/// Puts changes in order. Each voice may say the same one, and one may take back what the header says.
fn last_of_each_time<T: Copy>(all: &mut Vec<(i64, T)>) {
	all.sort_by_key(|c| c.0);
	all.dedup_by(|later, first| {
		let same = later.0 == first.0;
		if same {
			first.1 = later.1;
		}
		same
	});
}

impl Tune {
	/// Of a text in ABC notation, of its first tune.
	pub fn read(text: &str) -> Tune {
		let mut t = Tune::default();
		// what new voices begin with, the voice that is written, and whether the header is over
		let (mut head, mut now, mut body) = (Voice::blank(), None, false);
		for line in text.lines() {
			let line = line.trim();
			if let Some(c) = line.strip_prefix('%') {
				let c = c.trim();
				if body && !c.is_empty() && !line.starts_with("%%") {
					t.marks.push((t.latest(), c.into()));
				}
				continue;
			}
			let b = line.as_bytes();
			if line.starts_with("+:") {
				continue;
			}
			if b.len() > 1 && b[0].is_ascii_alphabetic() && b[1] == b':' {
				if b[0] == b'X' && body {
					break;
				}
				let field = line[2..].split('%').next().unwrap_or("");
				t.field(b[0], field, &mut head, &mut now, body);
				body |= b[0] == b'K';
			} else if body && !line.is_empty() {
				t.music(line, &mut head, &mut now);
			}
		}
		t.end = t.latest();
		t.chords.sort_by_key(|c| (c.0, c.1.is_empty()));
		t.marks.dedup();
		last_of_each_time(&mut t.tempos);
		last_of_each_time(&mut t.metres);
		last_of_each_time(&mut t.keys);
		t
	}

	/// Where the furthest voice has come to.
	fn latest(&self) -> i64 {
		self.voices.iter().map(|v| v.at).max().unwrap_or(0)
	}

	/// The voice `now`, a first one if there is none.
	fn voice(&mut self, head: &mut Voice, now: &mut Option<usize>) -> usize {
		*now.get_or_insert_with(|| {
			if self.voices.is_empty() {
				head.default_unit();
				self.voices.push(head.clone());
			}
			0
		})
	}

	fn field(
		&mut self,
		name: u8,
		value: &str,
		head: &mut Voice,
		now: &mut Option<usize>,
		body: bool,
	) {
		if name == b'V' {
			let id = value.split_whitespace().next().unwrap_or("");
			let i = self.voices.iter().position(|v| v.id == id);
			let i = i.unwrap_or_else(|| {
				self.voices.push(Voice::new(id, head));
				self.voices.len() - 1
			});
			if body {
				self.voices[i].default_unit();
			}
			if let Some(n) = voice_name(value) {
				self.voices[i].name = n.into();
			}
			*now = Some(i);
			return;
		}
		if name == b'T' && self.title.is_empty() {
			self.title = value.trim().into();
		}
		if name == b'P' && body && !value.trim().is_empty() {
			self.marks.push((self.latest(), value.trim().into()));
		}
		// a field of the header is for all voices, a later one for the voice it stands in
		let of = match body {
			true => {
				let i = self.voice(head, now);
				i..i + 1
			}
			false => 0..self.voices.len(),
		};
		let at = if body { self.voices[of.start].at } else { 0 };
		let all = self.voices[of].iter_mut().chain((!body).then_some(head));
		match name {
			b'L' => {
				if let Some(u) = unit(value) {
					all.for_each(|v| v.unit = u);
				}
			}
			b'M' => {
				if let Some(m) = metre(value) {
					all.for_each(|v| v.metre = m);
					self.metres.push((at, m));
				}
			}
			b'K' => {
				let k = key(value);
				all.for_each(|v| {
					v.default_unit();
					if let Some(k) = k {
						v.sharps = k.sharps;
					}
				});
				self.keys.extend(k.map(|k| (at, k)));
			}
			b'Q' => self.tempos.extend(plan::tempo(value).map(|q| (at, q))),
			_ => {}
		}
	}

	/// A line of notes.
	fn music(&mut self, line: &str, head: &mut Voice, now: &mut Option<usize>) {
		let b = line.as_bytes();
		// the place behind the next `c`
		let past = |i: usize, c: u8| b[i..].iter().position(|x| *x == c).map(|n| i + n + 1);
		let mut i = 0;
		while i < b.len() {
			let n = self.voice(head, now);
			let c = b[i];
			i += 1;
			match c {
				b'%' => break,
				b'"' => {
					let Some(end) = past(i, b'"') else { continue };
					let name = line[i..end - 1].trim();
					// (the others are remarks and where they stand)
					if !name.is_empty() && !name.starts_with(['^', '_', '<', '>', '@']) {
						let v = &mut self.voices[n];
						v.has_chords = true;
						self.chords.push((v.at, name.into()));
					}
					i = end;
				}
				b'!' | b'+' => i = past(i, c).unwrap_or(i),
				b'{' => i = past(i, b'}').unwrap_or(i),
				b'[' if b.get(i).is_some_and(u8::is_ascii_alphabetic)
					&& b.get(i + 1) == Some(&b':') =>
				{
					let Some(end) = past(i, b']') else { continue };
					self.field(b[i], &line[i + 2..end - 1], head, now, true);
					i = end;
				}
				b'[' => {
					let (mut all, mut first) = (Vec::new(), None);
					let from = i;
					while let Some((place, sign)) = note(b, &mut i) {
						let f = factor(b, &mut i);
						first.get_or_insert(f);
						let on = b.get(i) == Some(&b'-');
						i += on as usize;
						all.push((place, sign, on));
					}
					// (the first bar of an ending also begins with a bracket)
					let (Some(f), Some(b']')) = (first, b.get(i)) else {
						i = from;
						continue;
					};
					i += 1;
					let g = factor(b, &mut i);
					let v = &mut self.voices[n];
					let len = v.length((f.0 * g.0, f.1 * g.1));
					v.notes(&all, len);
				}
				b'|' => self.voices[n].signs.clear(),
				b'-' => {
					let v = &mut self.voices[n];
					v.tied.clone_from(&v.last);
				}
				b'(' if b.get(i).is_some_and(u8::is_ascii_digit) => {
					let p = number(b, &mut i).unwrap_or(0);
					let mut more = [None; 2];
					for m in &mut more {
						if b.get(i) == Some(&b':') {
							i += 1;
							*m = number(b, &mut i);
						}
					}
					let v = &mut self.voices[n];
					let compound = v.metre.1 == 8 && v.metre.0.is_multiple_of(3);
					let q = more[0].unwrap_or(match p {
						2 | 4 | 8 => 3,
						3 | 6 => 2,
						_ if compound => 3,
						_ => 2,
					});
					if p > 0 && q > 0 {
						v.tuplet = Some((q, p, more[1].unwrap_or(p).max(1)));
					}
				}
				b'>' | b'<' => {
					let more = b[i..].iter().take_while(|x| **x == c).count();
					i += more;
					self.voices[n].uneven(c == b'>', 1 + more as u32);
				}
				b'z' | b'x' => {
					let f = factor(b, &mut i);
					let v = &mut self.voices[n];
					let len = v.length(f);
					v.notes(&[], len);
				}
				b'Z' | b'X' => {
					let bars = number(b, &mut i).unwrap_or(1);
					let v = &mut self.voices[n];
					// a voice with chords names them in every bar that has one
					if v.has_chords {
						self.chords.push((v.at, String::new()));
					}
					let len = v.bar() * bars;
					v.notes(&[], len);
				}
				b'^' | b'_' | b'=' | b'A'..=b'G' | b'a'..=b'g' => {
					i -= 1;
					let Some((place, sign)) = note(b, &mut i) else {
						i += 1;
						continue;
					};
					let f = factor(b, &mut i);
					let v = &mut self.voices[n];
					let len = v.length(f);
					v.notes(&[(place, sign, false)], len);
				}
				_ => {}
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	const HEAD: &str = "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=90\n";

	/// Notes of the voice `v` as start, length and pitch, in sixteenths.
	fn notes(t: &Tune, v: usize) -> Vec<(i64, i64, u8)> {
		let u = WHOLE / 16;
		let one = |n: &Note| (n.at / u, n.len / u, n.pitch);
		t.voices[v].notes.iter().map(one).collect()
	}

	#[test]
	fn as_the_model_writes() {
		let t = Tune::read(&format!(
			"{HEAD}V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\nV: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:A\n% intro\nV: Vocal\nZ|\"A\"z8c4^c'4|\nV: Ins\nz12c,4|Z|\n% verse\nV: Vocal\n\"D/F#\"f16-|f4z4\"E\"=g8|Z|\nV: Ins\nZ3|\n"
		));
		assert_eq!(
			(t.voices.len(), t.voices[0].name.as_str()),
			(2, "Vocal Melody")
		);
		assert_eq!(t.voices[1].name, "Ins Melody");
		// (C, F and G are sharp in A major)
		let vocal = [(24, 4, 73), (28, 4, 85), (32, 20, 78), (56, 8, 79)];
		assert_eq!(notes(&t, 0), vocal);
		assert_eq!(notes(&t, 1), [(12, 4, 61)]);
		let bar = WHOLE;
		let chords = [
			(bar, "A"),
			(2 * bar, "D/F#"),
			(3 * bar + bar / 2, "E"),
			(4 * bar, ""),
		];
		assert_eq!(t.chords, chords.map(|c| (c.0, c.1.to_string())));
		assert_eq!(t.marks, [(0, "intro".into()), (2 * bar, "verse".into())]);
		assert_eq!((t.tempos.len(), t.tempos[0]), (1, (0, 90.0)));
		assert_eq!((t.metres, t.end), (vec![(0, (4, 4))], 5 * bar));
		let a = Key {
			sharps: 3,
			minor: false,
		};
		assert_eq!(t.keys, [(0, a)]);
	}

	#[test]
	fn signs_last_for_a_bar_and_a_tie() {
		let t = Tune::read(&format!(
			"{HEAD}K:Gm\nB2^F2F2=B2B2f2^c4-|c2c2F2|_E2__E2^^C2"
		));
		let pitches: Vec<u8> = notes(&t, 0).iter().map(|n| n.2).collect();
		assert_eq!(pitches, [70, 66, 66, 71, 71, 78, 73, 72, 65, 63, 62, 62]);
		assert_eq!(notes(&t, 0)[6], (12, 6, 73));
		// a tie to a note with a sign, one to another pitch, and a rest
		let t = Tune::read(&format!("{HEAD}K:C\n^c4-|^c4 d4-e4 f4-z4f4"));
		let n = [
			(0, 8, 73),
			(8, 4, 74),
			(12, 4, 76),
			(16, 4, 77),
			(24, 4, 77),
		];
		assert_eq!(notes(&t, 0), n);
	}

	#[test]
	fn lengths() {
		let t = Tune::read(&format!(
			"{HEAD}K:C\nC/D3/2E//F C4>D4 E4<<F4 (3G4A4B4 [CE-G]4E2 c8"
		));
		let u = WHOLE / 16;
		let lens: Vec<i64> = t.voices[0].notes.iter().map(|n| n.len * 12 / u).collect();
		let half = [6, 18, 3, 12, 72, 24, 12, 84, 32, 32, 32, 48, 72, 48, 96];
		assert_eq!(lens, half);
		// (without L: by the metre)
		for (m, u) in [("2/4", 16), ("6/8", 8), ("C|", 8)] {
			let t = Tune::read(&format!("X:1\nM:{m}\nK:C\nC"));
			assert_eq!(t.end, WHOLE / u, "{m}");
		}
	}

	#[test]
	fn what_people_write() {
		let t = Tune::read(
			"X:1\nT:A tune % so named\nM:3/4\nL:1/8\nK:C clef=treble\nP:A\n|:!f!c2 {de}(d2 .e2)|[1 \"^slow\"\"Am\"f6:|[K:G][M:2/4][Q:1/2=60]f4 \\\nw: la la\n+: la\n%%staves 1\n[V:2]\"C\"[L:1/4]F2 % end\n\nX:2\nK:C\nccc",
		);
		assert_eq!((t.title.as_str(), t.voices.len()), ("A tune", 2));
		let pitches = |v: usize| {
			t.voices[v]
				.notes
				.iter()
				.map(|n| n.pitch)
				.collect::<Vec<_>>()
		};
		assert_eq!(pitches(0), [72, 74, 76, 77, 78]);
		assert_eq!(pitches(1), [65]);
		let bar = WHOLE * 3 / 4;
		assert_eq!(t.metres, [(0, (3, 4)), (2 * bar, (2, 4))]);
		assert_eq!(t.tempos, [(2 * bar, 120.0)]);
		assert_eq!(t.chords, [(0, "C".into()), (bar, "Am".into())]);
		assert_eq!(t.marks, [(0, "A".into())]);
		assert_eq!(t.end, 2 * bar + WHOLE / 2);
		// no text makes it stop or run away
		for bad in [
			"",
			"K:",
			"K:C\n\"",
			"K:C\n[",
			"K:C\n^",
			"K:C\n(3",
			"K:C\n>>c-",
			"K:C\né[Q:♭]",
		] {
			assert!(Tune::read(bad).voices.iter().all(|v| v.notes.len() < 2));
		}
		let t = Tune::read("K:C\nZ99999999999999999999c99999999999999999999/0");
		assert_eq!(t.end, MOST * (WHOLE + WHOLE / 8));
	}

	#[test]
	fn keys() {
		let of = |k: &str| key(k).map(|k| (k.sharps, k.minor));
		for (k, want) in [
			("C", (0, false)),
			("D#m", (6, true)),
			("Bb", (-2, false)),
			("F#", (6, false)),
			("Ab minor", (-7, true)),
			("E dorian", (2, true)),
			("GMix clef=bass", (0, false)),
			("G clef=bass", (1, false)),
		] {
			assert_eq!(of(k), Some(want), "{k}");
		}
		assert_eq!((of("none"), of("clef=bass"), of("")), (None, None, None));
	}
}
