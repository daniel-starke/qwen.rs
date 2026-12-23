//! Which instruments a plan's description names, as General MIDI has them, for the tracks of a MIDI file that
//! is made from the sound ([`crate::played`]).

/// Instruments of General MIDI, from 0.
pub const VOICE: u8 = 53;
const PIANO: u8 = 0;
const ELECTRIC_PIANO: u8 = 4;
const ORGAN: u8 = 16;
const NYLON: u8 = 24;
const STEEL: u8 = 25;
const CLEAN: u8 = 27;
const DISTORTED: u8 = 30;
const UPRIGHT_BASS: u8 = 32;
const BASS: u8 = 33;
const SLAP_BASS: u8 = 36;
const SYNTH_BASS: u8 = 38;
const VIOLIN: u8 = 40;
const STRINGS: u8 = 48;
const TRUMPET: u8 = 56;
const SAX: u8 = 65;
const FLUTE: u8 = 73;
const SYNTH: u8 = 81;
const PAD: u8 = 89;

/// The loudness in dB of a note in the middle of an instrument's range, struck with velocity 100 at full
/// volume, as Windows' synthesizer plays it.
pub fn loudness(program: u8) -> f32 {
	match program {
		PIANO => -23.0,
		ELECTRIC_PIANO | ORGAN => -24.0,
		NYLON => -23.0,
		STEEL => -20.5,
		CLEAN => -21.3,
		DISTORTED | TRUMPET => -20.0,
		UPRIGHT_BASS => -30.5,
		BASS => -31.5,
		SLAP_BASS => -26.0,
		SYNTH_BASS => -27.5,
		VIOLIN => -21.0,
		SAX => -20.5,
		FLUTE => -15.0,
		SYNTH => -16.5,
		PAD => -28.0,
		VOICE => -18.0,
		_ => -22.5,
	}
}

#[derive(Debug, PartialEq)]
pub struct Band {
	/// what has the melody, and what the chords
	pub lead: u8,
	pub chords: u8,
	pub bass: Option<u8>,
	/// none if the text does not say
	pub drums: Option<bool>,
}

/// Words before one that say that it is not there.
const NONE: [&str; 6] = ["no", "not", "without", "devoid", "lacks", "lacking"];

/// A sentence as its words.
struct Sentence<'a>(Vec<&'a str>);

impl Sentence<'_> {
	/// The places of words that `is` picks and nothing before them denies, and whether any are denied.
	fn places(&self, is: impl Fn(&str) -> bool) -> (Vec<usize>, bool) {
		let all = (0..self.0.len()).filter(|i| is(self.0[*i]));
		let denied = |i: &usize| {
			self.0[i.saturating_sub(10)..*i]
				.iter()
				.any(|w| NONE.contains(w))
		};
		let (no, yes): (Vec<usize>, Vec<usize>) = all.partition(denied);
		(yes, !no.is_empty())
	}

	fn near(&self, i: usize, back: usize, starts: &[&str]) -> bool {
		let before = &self.0[i.saturating_sub(back)..i];
		before
			.iter()
			.any(|w| starts.iter().any(|s| w.starts_with(s)))
	}

	fn next(&self, i: usize, starts: &[&str]) -> bool {
		let w = self.0.get(i + 1);
		w.is_some_and(|w| starts.iter().any(|s| w.starts_with(s)))
	}

	/// The instrument that the word at `i` names, and whether it plays chords. A guitar of no kind is one
	/// of a band or `alone`.
	fn instrument(&self, i: usize, alone: bool) -> Option<(u8, bool)> {
		let w = self.0[i].strip_suffix('s').unwrap_or(self.0[i]);
		Some(match w {
			"guitar" if self.near(i, 1, &["bass"]) => return None,
			"guitar" if self.near(i, 4, &["distort", "overdriv"]) => (DISTORTED, true),
			"guitar" if self.near(i, 4, &["nylon", "classical"]) => (NYLON, true),
			"guitar" if self.near(i, 4, &["electric", "clean"]) => (CLEAN, true),
			"guitar" if alone || self.near(i, 4, &["acoustic", "steel"]) => (STEEL, true),
			"guitar" => (CLEAN, true),
			"piano" if self.near(i, 1, &["electric"]) => (ELECTRIC_PIANO, true),
			"piano" => (PIANO, true),
			"rhode" | "wurlitzer" => (ELECTRIC_PIANO, true),
			"organ" | "hammond" => (ORGAN, true),
			"violin" | "fiddle" => (VIOLIN, false),
			"orchestra" => (STRINGS, true),
			"string" if self.0[i] == "strings" => (STRINGS, true),
			"string" if self.next(i, &["ensemble", "section", "orchestra", "quartet", "pad"]) => {
				(STRINGS, true)
			}
			"trumpet" | "horn" | "bras" => (TRUMPET, false),
			"sax" | "saxophone" => (SAX, false),
			"flute" => (FLUTE, false),
			"pad" => (PAD, true),
			"synth" | "synthesizer" if !self.next(i, &["pad", "bass", "drum"]) => (SYNTH, true),
			_ => return None,
		})
	}
}

impl Band {
	/// Of a description in English.
	pub fn of(text: &str) -> Band {
		let text = text.to_lowercase();
		let word = |c: char| !c.is_alphanumeric() && c != '-';
		let all: Vec<Sentence> = text
			.split(['.', ';'])
			.map(|s| Sentence(s.split(word).filter(|w| !w.is_empty()).collect()))
			.collect();
		let said = |is: &dyn Fn(&str) -> bool| -> Option<bool> {
			let each: Vec<(bool, bool)> = all
				.iter()
				.map(|s| s.places(is))
				.map(|(yes, no)| (!yes.is_empty(), no))
				.collect();
			match each.iter().any(|e| e.0) {
				true => Some(true),
				false => each.iter().any(|e| e.1).then_some(false),
			}
		};
		let starts = |w: &str, all: &[&str]| all.iter().any(|a| w.starts_with(a));
		let drums = said(&|w| {
			starts(w, &["drum", "percuss", "kick", "snare", "cymbal", "hi-hat"])
				|| ["beat", "beats"].contains(&w)
		});
		let low = |w: &str| (w.contains("bass") && !w.contains("bassoon")) || w.starts_with("808");
		let has = |w: &str| said(&|x| x.starts_with(w)) == Some(true);
		let alone = drums != Some(true);

		// the first instruments of all, and the one nearest to a word for the melody
		let mut found: Vec<(u8, bool)> = Vec::new();
		let mut lead: Option<(usize, u8)> = None;
		for s in &all {
			let (named, _) = s.places(|_| true);
			let named: Vec<(usize, (u8, bool))> = named
				.iter()
				.filter_map(|&i| Some((i, s.instrument(i, alone)?)))
				.collect();
			for (i, w) in s.0.iter().enumerate() {
				let far = match *w {
					"lead" => 0,
					_ if w.starts_with("melod") && !s.next(i, &["fill"]) => 2,
					_ if w.starts_with("solo") => 4,
					_ => continue,
				};
				for (at, of) in &named {
					let d = at.abs_diff(i);
					if d < 13 && lead.is_none_or(|l| d + far < l.0) {
						lead = Some((d + far, of.0));
					}
				}
			}
			found.extend(named.iter().map(|n| n.1));
		}
		let lead = lead.map(|l| l.1).or(found.first().map(|f| f.0));
		let lead = lead.unwrap_or(PIANO);
		let mut chords = found.iter().filter(|f| f.1).map(|f| f.0);
		let other = chords.clone().find(|c| *c != lead);
		let kind = || {
			let of = |s: &Sentence, w: &[&str]| s.places(low).0.iter().any(|i| s.near(*i, 2, w));
			let is = |w: &[&str]| all.iter().any(|s| of(s, w));
			let sub = |w: &str| w.starts_with("sub-") || w.starts_with("808");
			match () {
				_ if is(&["upright", "acoustic"]) || (is(&["double"]) && drums != Some(true)) => {
					UPRIGHT_BASS
				}
				_ if is(&["slap"]) || has("slap") => SLAP_BASS,
				_ if is(&["synth", "sub"]) || said(&|w| low(w) && sub(w)) == Some(true) => {
					SYNTH_BASS
				}
				_ => BASS,
			}
		};
		Band {
			lead,
			chords: other.or(chords.next()).unwrap_or(PIANO),
			bass: (said(&low) == Some(true)).then(kind),
			drums,
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn bands() {
		for (text, lead, chords, bass, drums) in [
			(
				"A Bossa Nova driven by an intricate nylon-string acoustic guitar that provides rhythmic chording and melodic fills. A smooth walking upright bass line and light hand percussion. The lead melody is carried entirely by a virtuosic flute.",
				FLUTE, NYLON, Some(UPRIGHT_BASS), Some(true),
			),
			(
				"Folk driven by two steel-string guitars, without any percussion or bass for emphasis.",
				STEEL, STEEL, None, Some(false),
			),
			(
				"A classic blues-rock track driven by an expressive lead electric guitar, with string bends. Steady drums and foundational bass.",
				CLEAN, CLEAN, Some(BASS), Some(true),
			),
			(
				"House with a bright synth lead, dreamy piano chords over synth pads, a kick drum and a rolling sub-bassline.",
				SYNTH, PIANO, Some(SYNTH_BASS), Some(true),
			),
			(
				"An expressive violin lead over a rich string ensemble.",
				VIOLIN, STRINGS, None, None,
			),
			("Solo piano.", PIANO, PIANO, None, None),
			("Heavy distorted guitars, a bass guitar and double bass drums.", DISTORTED, DISTORTED, Some(BASS), Some(true)),
			("", PIANO, PIANO, None, None),
		] {
			let want = Band {
				lead,
				chords,
				bass,
				drums,
			};
			assert_eq!(Band::of(text), want, "{text}");
		}
	}
}
