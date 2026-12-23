//! A score ([`file`]), or what is played in a song ([`played`]), as a Standard MIDI File, as sequencers and notation programs expect one: format 1, 480 ticks a
//! quarter; tempo, metre, key and the sections as markers in the first track, then one track with its own
//! channel and instrument for each voice, for the chords and for their bass notes.
//!
//! The chords are the names over the score, played in one range so that each moves little to the next;
//! their names stand beside them as text. The voices are the score's notes, the sung one an octave lower:
//! the model writes it an octave above what it sings, as tenors are written.

use crate::abc::{semitone, Tune, Voice, WHOLE};

/// Ticks of a quarter note.
const TICKS: i64 = 480;
/// The latest tick: distances have 28 bits.
const MOST: i64 = 1 << 27;

/// How a track sounds: the instrument (General MIDI, from 0) and how hard its notes are struck.
struct Sound(u8, u8);
/// Voice Oohs, Acoustic Grand Piano, Electric Piano 1, Electric Bass (finger).
const VOCAL: Sound = Sound(53, 96);
const MELODY: Sound = Sound(0, 88);
const CHORDS: Sound = Sound(4, 60);
const BASS: Sound = Sound(33, 80);

/// Semitones from a sung note as it is written down to its sound.
const SUNG: u8 = 12;
/// The lowest notes of the chords and of the bass; each stays within an octave from there.
const CHORDS_FROM: u8 = 52;
const BASS_FROM: u8 = 28;
/// The channel of percussion, which no track here has.
const DRUMS: usize = 9;

/// Kinds of chords and their notes in semitones over the root. A longer name counts for the notes that it
/// begins with.
const KINDS: &[(&str, &[u8])] = &[
	("", &[0, 4, 7]),
	("maj", &[0, 4, 7]),
	("m", &[0, 3, 7]),
	("5", &[0, 7]),
	("6", &[0, 4, 7, 9]),
	("m6", &[0, 3, 7, 9]),
	("7", &[0, 4, 7, 10]),
	("maj7", &[0, 4, 7, 11]),
	("m7", &[0, 3, 7, 10]),
	("mmaj7", &[0, 3, 7, 11]),
	("m7b5", &[0, 3, 6, 10]),
	("7b5", &[0, 4, 6, 10]),
	("7#5", &[0, 4, 8, 10]),
	("dim", &[0, 3, 6]),
	("dim7", &[0, 3, 6, 9]),
	("aug", &[0, 4, 8]),
	("aug7", &[0, 4, 8, 10]),
	("sus", &[0, 5, 7]),
	("sus2", &[0, 2, 7]),
	("sus4", &[0, 5, 7]),
	("7sus", &[0, 5, 7, 10]),
	("7sus2", &[0, 2, 7, 10]),
	("9sus", &[0, 5, 7, 10, 2]),
	("add9", &[0, 4, 7, 2]),
	("madd9", &[0, 3, 7, 2]),
	("69", &[0, 4, 7, 9, 2]),
	("9", &[0, 4, 7, 10, 2]),
	("maj9", &[0, 4, 7, 11, 2]),
	("m9", &[0, 3, 7, 10, 2]),
	("11", &[0, 7, 10, 2, 5]),
	("m11", &[0, 3, 7, 10, 2, 5]),
	("13", &[0, 4, 7, 10, 2, 9]),
	("maj13", &[0, 4, 7, 11, 2, 9]),
	("m13", &[0, 3, 7, 10, 2, 9]),
];

/// The note that `t` begins with, 0 for C, and what follows it.
fn root(t: &str) -> Option<(u8, &str)> {
	let n = semitone(*t.as_bytes().first()?)?;
	let rest = &t[1..];
	let (shift, rest) = match rest.chars().next() {
		Some(c @ ('#' | '♯')) => (1, &rest[c.len_utf8()..]),
		Some(c @ ('b' | '♭')) => (-1, &rest[c.len_utf8()..]),
		_ => (0, rest),
	};
	Some(((n + shift).rem_euclid(12) as u8, rest))
}

/// The notes of the chord `name` and its bass, 0 for C; none if that is no chord.
fn chord(name: &str) -> Option<(Vec<u8>, u8)> {
	let (name, bass) = match name.split_once('/') {
		// (C6/9 has no bass)
		Some((n, b)) => (n, root(b.trim()).filter(|b| b.1.is_empty())),
		None => (name, None),
	};
	let (root, kind) = root(name.trim())?;
	let kind: String = kind.chars().filter(|c| !"(), ".contains(*c)).collect();
	let kind = kind
		.replace("major", "maj")
		.replace("minor", "m")
		.replace("min", "m")
		.replace('M', "maj")
		.replace(['Δ', '△'], "maj7")
		.replace("maj77", "maj7")
		.replace("ø7", "ø")
		.replace('ø', "m7b5")
		.replace('°', "dim")
		.replace('+', "aug")
		.replace('♭', "b")
		.replace('♯', "#");
	let kind = match kind.strip_prefix('-') {
		Some(k) => format!("m{k}"),
		None => kind,
	};
	let known = KINDS.iter().filter(|k| kind.starts_with(k.0));
	let (is, notes) = known.max_by_key(|k| k.0.len())?;
	// (a word like Chorus begins like a chord too)
	let more = ["add", "sus", "no", "omit", "alt"];
	let more = more
		.iter()
		.fold(kind[is.len()..].to_string(), |k, m| k.replace(m, ""));
	if !more.chars().all(|c| "0123456789#b".contains(c)) {
		return None;
	}
	let notes = notes.iter().map(|n| (root + n) % 12).collect();
	Some((notes, bass.map_or(root, |b| b.0)))
}

/// The note `n`, 0 for C, within the octave from `from` on.
fn within(n: u8, from: u8) -> u8 {
	from + (n + 120 - from) % 12
}

fn ticks(t: i64) -> i64 {
	(t * TICKS * 4 + WHOLE / 2) / WHOLE
}

/// The channel of the track `n` behind the first one.
fn channel(n: usize) -> u8 {
	let c = (n - 1) % 15;
	(c + (c >= DRUMS) as usize) as u8
}

/// A number in pieces of 7 bits, all but the last one marked.
fn put_number(out: &mut Vec<u8>, n: u32) {
	for i in (0..4).rev() {
		let rest = n >> (7 * i);
		if rest > 0 || i == 0 {
			out.push((rest & 127) as u8 | if i > 0 { 128 } else { 0 });
		}
	}
}

/// Events by tick; at the same one ends of notes come before beginnings.
#[derive(Default)]
struct Track {
	events: Vec<(i64, u8, Vec<u8>)>,
	drums: bool,
}

impl Track {
	/// The first track of the tune's file up to the tick `end`, with these tempos.
	fn first(tune: &Tune, tempos: &[(i64, u32)], end: i64) -> Track {
		let mut first = Track::default();
		if !tune.title.is_empty() {
			first.meta(0, 3, tune.title.as_bytes());
		}
		for (at, us) in tempos {
			first.meta(*at, 0x51, &us.to_be_bytes()[1..]);
		}
		for (at, (n, d)) in &tune.metres {
			// clocks of a beat, 24 a quarter: in 6/8 and its like three eighths
			let compound = *d >= 8 && *n > 3 && n % 3 == 0;
			let beat = (96 / d).max(1) * if compound { 3 } else { 1 };
			let data = [*n as u8, d.trailing_zeros() as u8, beat as u8, 8];
			first.meta(ticks(*at), 0x58, &data);
		}
		for (at, k) in &tune.keys {
			// (a key of more than 7 signs is written as its neighbour of fewer)
			let s = match k.sharps {
				8.. => k.sharps - 12,
				..=-8 => k.sharps + 12,
				s => s,
			};
			first.meta(ticks(*at), 0x59, &[s as i8 as u8, k.minor as u8]);
		}
		for (at, m) in &tune.marks {
			first.meta(ticks(*at), 6, m.as_bytes());
		}
		first.events.retain(|e| e.0 <= end);
		first
	}

	/// A track named `name` that plays on `channel`.
	fn new(name: &str, channel: u8, sound: &Sound) -> Track {
		let mut t = Track::default();
		t.meta(0, 3, name.as_bytes());
		t.events.push((0, 0, vec![0xC0 | channel, sound.0]));
		t
	}

	fn meta(&mut self, at: i64, kind: u8, data: &[u8]) {
		let mut e = vec![0xFF, kind];
		put_number(&mut e, data.len() as u32);
		e.extend(data);
		self.events.push((at, 1, e));
	}

	/// A note from `at` to `end` in the score's time.
	fn note(&mut self, channel: u8, pitch: u8, (at, end): (i64, i64), sound: &Sound) {
		let from = ticks(at);
		self.strike(channel, pitch, (from, ticks(end).max(from + 1)), sound.1);
	}

	/// A note from one tick to another.
	fn strike(&mut self, channel: u8, pitch: u8, (from, to): (i64, i64), velocity: u8) {
		let on = vec![0x90 | channel, pitch, velocity];
		self.events.push((from, 2, on));
		self.events.push((to, 0, vec![0x80 | channel, pitch, 64]));
	}

	/// The track as it stands in a file, up to the tick `end`.
	fn write(mut self, out: &mut Vec<u8>, end: i64) {
		self.events.sort_by_key(|e| (e.0, e.1));
		let (mut b, mut at) = (Vec::new(), 0);
		for (t, _, e) in &self.events {
			put_number(&mut b, (t - at) as u32);
			b.extend(e);
			at = *t;
		}
		put_number(&mut b, (end - at).max(0) as u32);
		b.extend([0xFF, 0x2F, 0]);
		out.extend(b"MTrk");
		out.extend((b.len() as u32).to_be_bytes());
		out.extend(b);
	}
}

/// Semitones from the notes of `v` down to their sound.
pub fn down(v: &Voice) -> u8 {
	let name = v.name.to_lowercase();
	let sung = ["voc", "voice", "sing"].iter().any(|s| name.contains(s));
	if sung {
		SUNG
	} else {
		0
	}
}

/// A chord of the score.
pub struct Chord {
	pub at: i64,
	pub end: i64,
	pub name: String,
	/// 0 for C
	pub notes: Vec<u8>,
	pub root: u8,
}

/// The chords of `tune` in order. Names that are none change nothing; an empty one and N.C. end the chord before.
pub fn chords(tune: &Tune) -> Vec<Chord> {
	let none = |n: &str| ["", "N.C.", "NC", "N.C", "N"].contains(&n);
	let named = tune.chords.iter().map(|(at, n)| (*at, n, chord(n)));
	let mut named: Vec<_> = named.filter(|c| c.2.is_some() || none(c.1)).collect();
	named.dedup_by_key(|c| c.0);
	let ends = named.iter().skip(1).map(|c| c.0).chain([tune.end]);
	let ends: Vec<i64> = ends.collect();
	let all = named.into_iter().zip(ends);
	all.filter_map(|((at, name, chord), end)| {
		let (notes, root) = chord.filter(|_| at < end)?;
		Some(Chord {
			at,
			end,
			name: name.clone(),
			notes,
			root,
		})
	})
	.collect()
}

/// The pitch that the note `n` of a chord, 0 for C, has in the chords' track of a score.
pub fn in_chords(n: u8) -> u8 {
	within(n, CHORDS_FROM)
}

/// The name of that track.
pub const CHORD_TRACK: &str = "Chords";

/// The tempos of `tune` in quarter notes a minute, whose first one is `bpm` if that is given.
fn tempos(tune: &Tune, bpm: Option<f64>) -> Vec<(i64, f64)> {
	let given = bpm.filter(|b| b.is_finite() && *b > 0.0).map(|b| (0, b));
	let own = tune.tempos.iter().copied();
	let own = own.filter(|t| given.is_none() || t.0 > 0);
	given.into_iter().chain(own).collect()
}

/// The score's time in seconds.
pub fn seconds(tune: &Tune, bpm: Option<f64>) -> impl Fn(i64) -> f64 {
	let mut all = tempos(tune, bpm);
	if all.first().is_none_or(|t| t.0 > 0) {
		all.insert(0, (0, 120.0));
	}
	move |t| {
		let ends = all.iter().skip(1).map(|n| n.0).chain([i64::MAX]);
		let part = |((from, bpm), to): (&(i64, f64), i64)| {
			(t.min(to) - from).max(0) as f64 * 4.0 / WHOLE as f64 * 60.0 / bpm
		};
		all.iter().zip(ends).map(part).sum()
	}
}

/// A note as it is played.
#[derive(Clone, Debug)]
pub struct Struck {
	/// seconds of the sound
	pub at: f64,
	pub end: f64,
	pub pitch: u8,
	/// how much louder in dB it is than one of velocity 100 at full volume
	pub level: f32,
}

/// A track of what is played.
pub struct Part {
	pub name: String,
	/// none for drums
	pub program: Option<u8>,
	pub notes: Vec<Struck>,
}

/// Where the score's bars are in the sound.
pub struct Clock(Vec<(f64, i64)>);

impl Clock {
	/// Of a sound of `last` seconds, `sound` telling its time by the score's. A song may begin within the score's
	/// first bars: the file takes them faster, and is with the sound from its start.
	pub fn new(tune: &Tune, sound: impl Fn(i64) -> f64, last: f64) -> Clock {
		let mut lines = vec![(0.0, 0)];
		let mut at = 0;
		loop {
			let metre = tune.metres.iter().rev().find(|m| m.0 <= at);
			let (n, d) = metre.map_or((4, 4), |m| m.1);
			at += WHOLE * n as i64 / d as i64;
			let t = sound(at);
			let before = lines[lines.len() - 1];
			// (the first tempo is at most two and a half times the score's)
			let least = match lines.len() {
				1 => 0.4 * (t - sound(0)),
				_ => before.0 + 0.05,
			};
			if t >= least {
				lines.push((t, at));
				if t >= last {
					return Clock(lines);
				}
			}
		}
	}

	/// The tick at the time `t` of the sound.
	fn ticks(&self, t: f64) -> i64 {
		let lines = &self.0;
		let i = lines
			.partition_point(|l| l.0 <= t)
			.clamp(1, lines.len() - 1);
		let ((a, from), (b, to)) = (lines[i - 1], lines[i]);
		let at = from as f64 + (to - from) as f64 * (t - a) / (b - a);
		ticks(at.round() as i64).max(0)
	}

	/// Microseconds of a quarter note from which tick on.
	fn tempos(&self) -> Vec<(i64, u32)> {
		let mut out: Vec<(i64, u32)> = Vec::new();
		// where the file is
		let mut now = 0.0;
		for w in self.0.windows(2) {
			let quarters = (w[1].1 - w[0].1) as f64 * 4.0 / WHOLE as f64;
			let us = ((w[1].0 - now) / quarters * 1e6).clamp(1.0, 0xFF_FFFF as f64);
			let old = out.last().map(|l| l.1 as f64);
			// (a tempo stays while the file keeps with the sound)
			let stays = old.filter(|o| (us - o).abs() * quarters < 1e4);
			if stays.is_none() {
				out.push((ticks(w[0].1), us.round() as u32));
			}
			now += quarters * stays.unwrap_or(us.round()) / 1e6;
		}
		out
	}
}

/// The MIDI file of what is played in `sound`, left and right by turns, the song of the score `abc` with `bpm`
/// quarter notes a minute that `about` describes ([`crate::played`]). It runs with the sound from its start.
pub fn played(abc: &str, bpm: Option<f64>, about: &str, sound: &[f32]) -> Result<Vec<u8>, String> {
	let tune = Tune::read(abc);
	if sound.is_empty() || ticks(tune.end) > MOST {
		return file(abc, bpm);
	}
	let (mut parts, clock) = crate::played::listen(&tune, bpm, about, sound);
	let end = clock.ticks(sound.len() as f64 / 2.0 / crate::SAMPLES as f64);
	let mut tracks = vec![Track::first(&tune, &clock.tempos(), end)];
	let names = chords(&tune);
	if !names.is_empty() && parts.iter().all(|p| p.name != CHORD_TRACK) {
		parts.push(Part {
			name: CHORD_TRACK.into(),
			program: Some(CHORDS.0),
			notes: Vec::new(),
		});
	}
	// a part's volume is that of its loud notes, which have velocity 100
	let loud =
		|p: &Part| crate::spectrum::quantile(p.notes.iter().map(|n| n.level).collect(), 0.75);
	let sounding = parts.iter().filter(|p| !p.notes.is_empty());
	let most = sounding.map(loud).fold(f32::MIN, f32::max);
	let gain = |db: f32| 10f32.powf(db / 40.0);
	for p in &mut parts {
		let mine = loud(p);
		let volume = (127.0 * gain(mine - most)).round().clamp(16.0, 127.0) as u8;
		// (drums have a channel of their own)
		let pitched = tracks.iter().filter(|t| !t.drums).count();
		let c = p.program.map_or(DRUMS as u8, |_| channel(pitched));
		let mut t = Track {
			drums: p.program.is_none(),
			..Track::default()
		};
		t.meta(0, 3, p.name.as_bytes());
		t.events.push((0, 0, vec![0xB0 | c, 7, volume]));
		if let Some(program) = p.program {
			t.events.push((0, 0, vec![0xC0 | c, program]));
		}
		if p.name == CHORD_TRACK {
			for n in names.iter().filter(|n| ticks(n.at) < end) {
				t.meta(ticks(n.at), 1, n.name.as_bytes());
			}
		}
		p.notes.sort_by(|a, b| a.at.total_cmp(&b.at));
		let mut ends = [-1i64; 128];
		for n in &p.notes {
			let key = n.pitch.min(127);
			let (from, to) = (clock.ticks(n.at), clock.ticks(n.end).min(end));
			let to = to.max(from + 20);
			// (measured differences are softened: a note's loudness is known less well than a part's)
			let velocity = (100.0 * gain(0.8 * (n.level - mine))).round();
			if ends[key as usize] <= from {
				ends[key as usize] = to;
				t.strike(c, key, (from, to), velocity.clamp(18.0, 124.0) as u8);
			}
		}
		tracks.push(t);
	}
	if parts.iter().all(|p| p.notes.is_empty()) {
		return file(abc, bpm);
	}
	Ok(whole(tracks, end))
}

/// The MIDI file of the score `abc`. It begins with `bpm` quarter notes a minute, the song's tempo, or
/// without that as the score says.
pub fn file(abc: &str, bpm: Option<f64>) -> Result<Vec<u8>, String> {
	let tune = Tune::read(abc);
	let end = ticks(tune.end);
	if end > MOST {
		return Err("the score is too long for a MIDI file".into());
	}
	let tempos = tempos(&tune, bpm).into_iter().map(|(at, q)| {
		let us = (60e6 / q).round().clamp(1.0, 0xFF_FFFF as f64) as u32;
		(ticks(at), us)
	});
	let tempos: Vec<(i64, u32)> = tempos.collect();
	let mut tracks = vec![Track::first(&tune, &tempos, end)];
	for v in tune.voices.iter().filter(|v| !v.notes.is_empty()) {
		let down = down(v);
		let sound = if down > 0 { &VOCAL } else { &MELODY };
		let c = channel(tracks.len());
		let mut t = Track::new(&v.name, c, sound);
		for n in &v.notes {
			t.note(c, n.pitch.saturating_sub(down), (n.at, n.at + n.len), sound);
		}
		tracks.push(t);
	}

	let named = chords(&tune);
	if !named.is_empty() {
		let (c, low) = (channel(tracks.len()), channel(tracks.len() + 1));
		let mut chords = Track::new(CHORD_TRACK, c, &CHORDS);
		let mut bass = Track::new("Bass", low, &BASS);
		for n in &named {
			chords.meta(ticks(n.at), 1, n.name.as_bytes());
			for p in &n.notes {
				chords.note(c, in_chords(*p), (n.at, n.end), &CHORDS);
			}
			bass.note(low, within(n.root, BASS_FROM), (n.at, n.end), &BASS);
		}
		tracks.extend([chords, bass]);
	}
	if tracks.len() == 1 {
		return Err("the score has no notes".into());
	}

	Ok(whole(tracks, end))
}

/// A file of these tracks up to the tick `end`.
fn whole(tracks: Vec<Track>, end: i64) -> Vec<u8> {
	let mut out = b"MThd\0\0\0\x06\0\x01".to_vec();
	out.extend((tracks.len() as u16).to_be_bytes());
	out.extend((TICKS as u16).to_be_bytes());
	tracks.into_iter().for_each(|t| t.write(&mut out, end));
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The tracks of a file as events with their ticks, read as a sequencer does.
	fn tracks(f: &[u8]) -> Vec<Vec<(u32, Vec<u8>)>> {
		assert_eq!(&f[..10], b"MThd\0\0\0\x06\0\x01");
		assert_eq!(u16::from_be_bytes([f[12], f[13]]), 480);
		let mut rest = &f[14..];
		let mut all = Vec::new();
		while !rest.is_empty() {
			assert_eq!(&rest[..4], b"MTrk");
			let n = u32::from_be_bytes(rest[4..8].try_into().unwrap()) as usize;
			let (b, next) = rest[8..].split_at(n);
			let (mut i, mut at, mut t) = (0, 0, Vec::new());
			let number = |i: &mut usize| {
				let mut n = 0u32;
				loop {
					n = n << 7 | (b[*i] & 127) as u32;
					*i += 1;
					if b[*i - 1] < 128 {
						return n;
					}
				}
			};
			while i < b.len() {
				at += number(&mut i);
				let from = i;
				i += match b[i] >> 4 {
					0xC => 2,
					0x8 | 0x9 => 3,
					0xF => {
						i += 2;
						number(&mut i) as usize
					}
					e => panic!("event {e:x}"),
				};
				t.push((at, b[from..i].to_vec()));
			}
			assert_eq!(t.last().unwrap().1, [0xFF, 0x2F, 0]);
			all.push(t);
			rest = next;
		}
		assert_eq!(all.len(), u16::from_be_bytes([f[10], f[11]]) as usize);
		all
	}

	const SCORE: &str = "X:1\nT:\nM:6/8\nL:1/16\nQ:1/4=120\nV: Vocal name=\"Vocal Melody\"\nV: Ins name=\"Ins Melody\"\nK:Gm\n% verse\nV: Vocal\n\"Gm\"B6B6|\"Cm7/G\"z6\"Hey\"\"F\"A6|Z|\nV: Ins\nZ3|\n";

	#[test]
	fn a_song() {
		let t = tracks(&file(SCORE, None).unwrap());
		// (the second voice has no notes)
		assert_eq!(t.len(), 4);
		let bar = 1440;
		let first = [
			(0, vec![0xFF, 0x51, 3, 0x07, 0xA1, 0x20]),
			(0, vec![0xFF, 0x58, 4, 6, 3, 36, 8]),
			(0, vec![0xFF, 0x59, 2, 0xFE, 1]),
			(0, [&[0xFF, 6, 5][..], b"verse"].concat()),
			(3 * bar, vec![0xFF, 0x2F, 0]),
		];
		assert_eq!(t[0], first);
		let vocal = [
			(0, [&[0xFF, 3, 12][..], b"Vocal Melody"].concat()),
			(0, vec![0xC0, 53]),
			(0, vec![0x90, 58, 96]),
			(720, vec![0x80, 58, 64]),
			(720, vec![0x90, 58, 96]),
			(bar, vec![0x80, 58, 64]),
			(bar + 720, vec![0x90, 57, 96]),
			(2 * bar, vec![0x80, 57, 64]),
			(3 * bar, vec![0xFF, 0x2F, 0]),
		];
		// (a program may come before the name at the same tick)
		let mut got = t[1].clone();
		got[..2].sort_by_key(|e| e.1[0] != 0xFF);
		assert_eq!(got, vocal);
		let on = |t: &[(u32, Vec<u8>)]| -> Vec<(u32, u8)> {
			let on = t.iter().filter(|e| e.1[0] >> 4 == 9);
			on.map(|e| (e.0, e.1[1])).collect()
		};
		let mut chords = on(&t[2]);
		chords.sort();
		let want = [
			(0, vec![55, 58, 62]),
			(bar, vec![55, 58, 60, 63]),
			(bar + 720, vec![53, 57, 60]),
		];
		let want = want.iter().flat_map(|(t, n)| n.iter().map(|n| (*t, *n)));
		assert_eq!(chords, want.collect::<Vec<_>>());
		assert_eq!(on(&t[3]), [(0, 31), (bar, 31), (bar + 720, 29)]);
		let names = t[2].iter().filter(|e| e.1[..2] == [0xFF, 1]);
		let names: Vec<_> = names.map(|e| String::from_utf8_lossy(&e.1[3..])).collect();
		assert_eq!(names, ["Gm", "Cm7/G", "F"]);
		// the last chord ends with the rest behind it
		assert_eq!(t[3][t[3].len() - 2].0, 2 * bar);
	}

	#[test]
	fn an_instrument_is_as_written() {
		let t = tracks(&file("V: Ins name=\"Ins Melody\"\nK:C\nC", None).unwrap());
		assert!(t[1].iter().any(|e| e.1 == [0x90, 60, 88]));
	}

	#[test]
	fn tempo_and_nothing() {
		let tempo = |s: &str, b: Option<f64>| {
			let t = tracks(&file(s, b).unwrap());
			let e = t[0].iter().find(|e| e.1[1] == 0x51)?;
			Some(u32::from_be_bytes([0, e.1[3], e.1[4], e.1[5]]))
		};
		assert_eq!(tempo("K:C\nc", Some(60.0)), Some(1_000_000));
		assert_eq!(tempo("K:C\nc", None), None);
		assert_eq!(tempo("Q:90\nK:C\nc", Some(120.0)), Some(500_000));
		assert!(file("K:C\nz4|", None).unwrap_err().contains("no notes"));
		assert!(file(&format!("K:C\n{}c", "Z4096|".repeat(40)), None).is_err());
	}

	#[test]
	fn a_clock_keeps_with_the_sound() {
		let tune = Tune::read("M:4/4\nQ:1/4=120\nK:C\nc8|c8|c8|c8|");
		let time = seconds(&tune, None);
		// the sound begins 1.5 s into the first bar of 2 s, and is even from there
		let clock = Clock::new(&tune, |t| time(t) - 1.5, 5.0);
		assert_eq!((clock.ticks(0.0), clock.ticks(2.5)), (0, 2 * 1920));
		let tempos = clock.tempos();
		assert_eq!(tempos, [(0, 312_500), (2 * 1920, 500_000)]);
		// a drift is followed within 10 ms
		let clock = Clock::new(&tune, |t| time(t) * 1.01, 60.0);
		let (mut now, all) = (0.0, clock.tempos());
		for (i, (at, us)) in all.iter().enumerate() {
			let end = all.get(i + 1).map_or(28 * 1920, |n| n.0);
			now += (end - at) as f64 / 480.0 * *us as f64 / 1e6;
		}
		assert!((now - 28.0 * 2.02).abs() < 0.01 && all.len() < 3);
		let far = seconds(&Tune::read("Q:60\nK:C\nc8|[Q:120]c8|"), None);
		assert_eq!((far(WHOLE), far(2 * WHOLE)), (4.0, 6.0));
	}

	#[test]
	fn names_of_chords() {
		for (name, notes, bass) in [
			("C", &[0, 4, 7][..], 0),
			("D#m", &[3, 6, 10], 3),
			("Bb", &[10, 2, 5], 10),
			("Bm7b5", &[11, 2, 5, 9], 11),
			("Dbmaj7", &[1, 5, 8, 0], 1),
			("DbM7", &[1, 5, 8, 0], 1),
			("CΔ", &[0, 4, 7, 11], 0),
			("A-7", &[9, 0, 4, 7], 9),
			("Amin7", &[9, 0, 4, 7], 9),
			("Am(maj7)", &[9, 0, 4, 8], 9),
			("G7sus4", &[7, 0, 2, 5], 7),
			("G7b9", &[7, 11, 2, 5], 7),
			("C6/9", &[0, 4, 7, 9], 0),
			("F/C", &[5, 9, 0], 0),
			("A♭/E♭", &[8, 0, 3], 3),
		] {
			assert_eq!(chord(name), Some((notes.to_vec(), bass)), "{name}");
		}
		for no in [
			"", "N.C.", "Chorus", "Bridge", "Fade", "Guitar", "Ad lib", "♭", "am",
		] {
			assert_eq!(chord(no), None, "{no}");
		}
	}
}
