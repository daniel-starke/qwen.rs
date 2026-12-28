//! A transcript as text, as subtitles (SRT, WebVTT) and as JSON.

use crate::job::{Transcript, Word};
use crate::prompt::{is_unspaced, Language};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
	#[default]
	Text,
	Srt,
	Vtt,
	Json,
}

impl Format {
	pub const NAMES: [&'static str; 4] = ["text", "srt", "vtt", "json"];

	/// By its name or the ending of a file.
	pub fn of(s: &str) -> Option<Format> {
		Some(match s.to_ascii_lowercase().as_str() {
			"text" | "txt" => Format::Text,
			"srt" => Format::Srt,
			"vtt" => Format::Vtt,
			"json" => Format::Json,
			_ => return None,
		})
	}

	/// The ending of its files.
	pub fn ending(self) -> &'static str {
		match self {
			Format::Text => "txt",
			f => Format::NAMES[f as usize],
		}
	}

	/// Whether it needs the words' times.
	pub fn timed(self) -> bool {
		self != Format::Text
	}
}

/// Columns of a subtitle's line, and those where most characters take two.
const WIDE: usize = 42;
const WIDE_HAN: usize = 36;
/// Seconds that a subtitle stands at most, and at least if the next one leaves it the time.
const LONGEST: f64 = 7.0;
const SHORTEST: f64 = 1.0;
/// A pause that no subtitle goes across, and one that is a good place to part them.
const SILENCE: f64 = 1.5;
const PAUSE: f64 = 0.35;

/// What stands on the screen for a time in seconds: one line or two.
#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
	pub at: [f64; 2],
	pub lines: Vec<String>,
}

/// A word with a time, whatever is known of it.
struct Timed<'a> {
	w: &'a Word,
	at: [f64; 2],
}

/// Words that have none get times: a sign stands with the word before it, one that opens something with the word
/// behind it, others share the time between their neighbors.
fn timed(words: &[Word], seconds: f64) -> Vec<Timed<'_>> {
	let mut all: Vec<Timed> = Vec::new();
	let mut i = 0;
	while i < words.len() {
		if let Some(at) = words[i].at {
			all.push(Timed { w: &words[i], at });
			i += 1;
			continue;
		}
		let n = words[i..].iter().take_while(|w| w.at.is_none()).count();
		let run = &words[i..i + n];
		let from = all.last().map_or(0.0, |t| t.at[1]);
		let to = words.get(i + n).and_then(|w| w.at);
		let to = to.map_or(seconds, |at| at[0]).max(from);
		let said = |w: &Word| w.text.chars().any(char::is_alphanumeric);
		let count = run.iter().filter(|w| said(w)).count().max(1);
		let open = |w: &&Word| !said(w) && w.text.ends_with(opens);
		let open = match i + n < words.len() {
			true => run.iter().rev().take_while(open).count(),
			false => 0,
		};
		let mut at = from;
		for (k, w) in run.iter().enumerate() {
			if k == n - open {
				at = to;
			}
			let end = match said(w) {
				true => at + (to - from) / count as f64,
				false => at,
			};
			all.push(Timed { w, at: [at, end] });
			at = end;
		}
		i += n;
	}
	all
}

/// Whether a character is as wide as two others: Chinese, Japanese, Korean.
fn is_wide(c: char) -> bool {
	matches!(c as u32,
		0x1100..=0x115f | 0x2e80..=0xa4cf | 0xac00..=0xd7a3 | 0xf900..=0xfaff | 0xfe30..=0xfe6f
		| 0xff00..=0xff60 | 0xffe0..=0xffe6 | 0x1aff0..=0x1b2ff | 0x20000..=0x3fffd)
}

/// Whether a character belongs to the one before it, in a text without spaces: signs that close something, small kana
/// and what makes a sound longer or repeats a character.
fn closes(c: char) -> bool {
	"、。，．､｡,.!?！？‼⁇⁈⁉:;：；)]}）］｝」』｣】》〉〕”’…‥・･ー々〻ゝゞヽヾ%％\
	ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶｧｨｩｪｫｬｭｮｯｰﾞﾟ"
		.contains(c)
}

/// Whether it belongs to the one behind it.
fn opens(c: char) -> bool {
	"([{（［｛「『｢【《〈〔“‘".contains(c)
}

/// Whether two words are not to be parted, so that no line begins or ends with a sign that cannot stand there.
fn holds(w: &Word, next: Option<&Word>) -> bool {
	next.is_some_and(|n| !n.spaced && (n.text.starts_with(closes) || (w.text.ends_with(opens))))
}

/// The columns that a text takes.
fn columns(s: &str) -> usize {
	s.chars().map(|c| 1 + is_wide(c) as usize).sum()
}

/// How a word ends: a sentence, a part of one, or neither.
fn ends(w: &Word) -> u8 {
	let last = w.text.trim_end_matches([
		'"', '\'', '»', '”', '’', ')', ']', '」', '』', '）', '］', '｣', '】', '》', '〉', '〕',
	]);
	match last.chars().last() {
		Some(
			'.' | '!' | '?' | '…' | '‥' | '。' | '｡' | '！' | '？' | '؟' | '．' | '‼' | '⁇' | '⁈'
			| '⁉',
		) => 2,
		// (the Greek question mark is a semicolon)
		Some(',' | ';' | ':' | '،' | '؛' | '、' | '､' | '，' | '；' | '：' | '–' | '—') => {
			1
		}
		_ => 0,
	}
}

/// Whether a word belongs to the one behind it: a short one does, as articles and prepositions are; in a text without
/// spaces all do but where Japanese goes from a word's ending to the next word, from hiragana to other signs.
fn leans(w: &Word, next: Option<&Word>) -> bool {
	let kana = |c: Option<char>| c.is_some_and(|c| ('ぁ'..='ゟ').contains(&c));
	ends(w) == 0
		&& match next {
			Some(n) if !n.spaced => !kana(w.text.chars().last()) || kana(n.text.chars().next()),
			_ => w.text.chars().count() <= 3,
		}
}

/// The words as one text.
fn text(words: &[Timed]) -> String {
	let mut s = String::new();
	for (i, t) in words.iter().enumerate() {
		if i > 0 && t.w.spaced {
			s.push(' ');
		}
		s.push_str(&t.w.text);
	}
	s
}

/// The place to part a subtitle's words in two lines of `wide` columns at most: both about as long, better
/// behind a sentence or a part of one.
fn fold(words: &[Timed], wide: usize) -> Option<usize> {
	let chars = |w: &[Timed]| columns(&text(w));
	let cost = |&i: &usize| {
		let (a, b) = (chars(&words[..i]), chars(&words[i..]));
		let (last, next) = (words[i - 1].w, Some(words[i].w));
		let place = 2 - ends(last) as usize + leans(last, next) as usize;
		let fits = a <= wide && b <= wide && !holds(last, next);
		fits.then(|| a.abs_diff(b) + 8 * place)
	};
	let all = (1..words.len()).filter_map(|i| cost(&i).map(|c| (c, i)));
	all.min().map(|b| b.1)
}

/// The words as subtitles: parted where sentences end and where the speaker pauses, none too long to be read.
pub fn cues(t: &Transcript) -> Vec<Cue> {
	let words = timed(&t.words, t.seconds);
	let n = words.len();
	let signs = t.text.chars().filter(|&c| is_wide(c)).count();
	let wide = match 2 * signs > t.text.chars().count() {
		true => WIDE_HAN,
		false => WIDE,
	};
	// the length of the words before each one, and how good a place it is to end behind it
	let mut upto = vec![0];
	for w in &words {
		let last = upto[upto.len() - 1];
		upto.push(last + columns(&w.w.text) + w.w.spaced as usize);
	}
	let gap = |i: usize| {
		words
			.get(i + 1)
			.map_or(f64::MAX, |w| w.at[0] - words[i].at[1])
	};
	let next = |i: usize| words.get(i + 1).map(|w| w.w);
	let behind = |i: usize| match (ends(words[i].w), gap(i)) {
		(_, g) if g >= SILENCE => 0.0,
		_ if holds(words[i].w, next(i)) => 100.0,
		(2, _) => 0.0,
		(1, g) if g >= PAUSE => 2.0,
		(1, _) => 4.0,
		(_, g) if g >= PAUSE => 5.0,
		_ => 12.0 + 4.0 * leans(words[i].w, next(i)) as u8 as f64,
	};
	// the cheapest way to part the words up to each one: its cost, and where its last subtitle begins
	let mut best: Vec<(f64, usize)> = vec![(0.0, 0)];
	for end in 1..=n {
		let mut b = (f64::INFINITY, end - 1);
		let mut sentences = 0.0;
		for from in (0..end).rev() {
			if from + 1 < end {
				// (none goes across a silence)
				if gap(from) >= SILENCE {
					break;
				}
				sentences += (ends(words[from].w) == 2) as u8 as f64;
			}
			let time = words[end - 1].at[1] - words[from].at[0];
			let long = upto[end] - upto[from];
			let one = end - from == 1;
			if !one && (long > 2 * wide + 1 || time > LONGEST) {
				break;
			}
			if !one && long > wide + 1 && fold(&words[from..end], wide).is_none() {
				continue;
			}
			// (a short one is hard to read, one of two sentences hard to follow)
			let short = 6.0 * (1.4 - time).max(0.0);
			let c = best[from].0 + 3.0 + behind(end - 1) + short + 4.0 * sentences;
			if c < b.0 {
				b = (c, from);
			}
		}
		best.push(b);
	}
	let mut parts = Vec::new();
	let mut end = n;
	while end > 0 {
		let from = best[end].1;
		parts.push(from..end);
		end = from;
	}
	parts.reverse();
	let mut all: Vec<Cue> = Vec::new();
	for p in parts {
		let w = &words[p];
		let whole = text(w);
		let lines = match fold(w, wide).filter(|_| columns(&whole) > wide) {
			Some(i) => vec![text(&w[..i]), text(&w[i..])],
			None => vec![whole],
		};
		all.push(Cue {
			at: [w[0].at[0], w[w.len() - 1].at[1]],
			lines,
		});
	}
	for i in 0..all.len() {
		let next = all.get(i + 1).map_or(t.seconds, |c| c.at[0]);
		let c = &mut all[i].at;
		c[1] = c[1].max((c[0] + SHORTEST).min(next));
	}
	all
}

/// Hours, minutes, seconds and thousandths.
fn clock(s: f64, point: char) -> String {
	let ms = (s * 1000.0).round() as u64;
	let (h, m, s) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60);
	format!("{h:02}:{m:02}:{s:02}{point}{:03}", ms % 1000)
}

/// A text in JSON's quotes.
pub fn quoted(s: &str) -> String {
	let mut out = String::from("\"");
	for c in s.chars() {
		match c {
			'"' => out.push_str("\\\""),
			'\\' => out.push_str("\\\\"),
			'\n' => out.push_str("\\n"),
			c if (c as u32) < 32 => out.push_str(&format!("\\u{:04x}", c as u32)),
			c => out.push(c),
		}
	}
	out + "\""
}

/// Hundredths of a second at most.
fn number(s: f64) -> String {
	let s = format!("{s:.2}");
	let s = s.trim_end_matches('0');
	match s.strip_suffix('.') {
		Some(s) => format!("{s}.0"),
		None => s.to_string(),
	}
}

/// The fields of a transcript's object in JSON, without its brackets, as OpenAI's `verbose_json` has them; `words`,
/// `segments`: with these.
pub fn fields(t: &Transcript, l: Option<Language>, words: bool, segments: bool) -> String {
	let language = l.map_or("unknown".into(), |l| l.name().to_lowercase());
	let language = quoted(&language);
	let mut s = format!(
		"\"text\":{},\"language\":{language},\"duration\":{}",
		quoted(&t.text),
		number(t.seconds)
	);
	let list = |all: Vec<String>| format!("[{}]", all.join(","));
	if segments {
		let joined = if is_unspaced(l, &t.text) { "" } else { " " };
		let one = |(i, c): (usize, Cue)| {
			format!(
				"{{\"id\":{i},\"start\":{},\"end\":{},\"text\":{}}}",
				number(c.at[0]),
				number(c.at[1]),
				quoted(&c.lines.join(joined))
			)
		};
		let all = cues(t).into_iter().enumerate().map(one).collect();
		s += &format!(",\"segments\":{}", list(all));
	}
	if words {
		let one = |w: &Word| {
			w.at.map(|[a, b]| {
				format!(
					"{{\"word\":{},\"start\":{},\"end\":{}}}",
					quoted(&w.text),
					number(a),
					number(b)
				)
			})
		};
		let all = t.words.iter().filter_map(one).collect();
		s += &format!(",\"words\":{}", list(all));
	}
	s
}

/// Those of several recordings with their names: the texts one after the other, or a list of objects. Subtitles
/// belong to one recording.
pub fn together(
	all: &[(&str, &Transcript)],
	l: Option<Language>,
	f: Format,
) -> Result<String, String> {
	match f {
		Format::Text => {
			let one = |(n, t): &(&str, &Transcript)| format!("==> {n} <==\n{}\n", t.text);
			Ok(all.iter().map(one).collect::<Vec<_>>().join("\n"))
		}
		Format::Json => {
			let one = |(n, t): &(&str, &Transcript)| {
				format!("{{\"file\":{},{}}}", quoted(n), fields(t, l, true, true))
			};
			let all: Vec<String> = all.iter().map(one).collect();
			Ok(format!("[{}]\n", all.join(",\n")))
		}
		_ => Err("subtitles are those of one recording".into()),
	}
}

/// The transcript in a format, with a line's end at the end.
pub fn write(t: &Transcript, l: Option<Language>, f: Format) -> String {
	let mut s = String::new();
	match f {
		Format::Text => s = t.text.clone() + "\n",
		Format::Json => s = format!("{{{}}}\n", fields(t, l, true, true)),
		Format::Srt => {
			for (i, c) in cues(t).iter().enumerate() {
				let [a, b] = c.at.map(|s| clock(s, ','));
				s += &format!("{}\n{a} --> {b}\n{}\n\n", i + 1, c.lines.join("\n"));
			}
		}
		Format::Vtt => {
			s += "WEBVTT\n\n";
			for c in cues(t) {
				let [a, b] = c.at.map(|s| clock(s, '.'));
				let text = c.lines.join("\n");
				let text = text
					.replace('&', "&amp;")
					.replace('<', "&lt;")
					.replace('>', "&gt;");
				s += &format!("{a} --> {b}\n{text}\n\n");
			}
		}
	}
	s
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Words of 0.3 s each, `+S` a pause of S seconds before the next.
	fn said(text: &str, spaced: bool) -> Transcript {
		let mut t = Transcript::default();
		let mut at = 0.0;
		for w in text.split_whitespace() {
			if let Some(s) = w.strip_prefix('+') {
				at += s.parse::<f64>().unwrap();
				continue;
			}
			let sign = !w.chars().any(char::is_alphanumeric);
			t.words.push(Word {
				text: w.into(),
				spaced: spaced && !t.words.is_empty(),
				at: (!sign).then_some([at, at + 0.3]),
			});
			at += if sign { 0.0 } else { 0.3 };
		}
		t.seconds = at;
		t.text = t
			.words
			.iter()
			.map(|w| w.text.as_str())
			.collect::<Vec<_>>()
			.join(" ");
		t
	}

	fn lines(t: &Transcript) -> Vec<String> {
		cues(t).iter().map(|c| c.lines.join("|")).collect()
	}

	#[test]
	fn subtitles_end_where_sentences_do() {
		let t = said(
			"This is the first sentence of the text. And here comes another one, which is so long that it does \
			not fit in one subtitle, so that it has to go on in the next one.",
			true,
		);
		assert_eq!(
			lines(&t),
			[
				"This is the first sentence of the text.",
				"And here comes another one, which is so|long that it does not fit in one subtitle,",
				"so that it has to go on in the next one."
			]
		);
	}

	#[test]
	fn silence_parts_them_and_short_ones_stay() {
		let t = said("One two three four +2 five six.", true);
		let c = cues(&t);
		assert_eq!(lines(&t), ["One two three four", "five six."]);
		// (0.6 s are too short to read, but the sound ends there)
		assert!((c[1].at[1] - c[1].at[0] - 0.6).abs() < 1e-9, "{c:?}");
		let c = cues(&Transcript { seconds: 60.0, ..t });
		assert!((c[1].at[1] - c[1].at[0] - 1.0).abs() < 1e-9, "{c:?}");
		assert_eq!(lines(&said("Yes. No. Yes.", true)), ["Yes. No. Yes."]);
		assert!(cues(&Transcript::default()).is_empty());
	}

	#[test]
	fn signs_and_lost_words_get_a_time() {
		let mut t = said("a - b c", true);
		t.words[3].at = None;
		t.seconds = 2.0;
		let all = timed(&t.words, t.seconds);
		assert_eq!(all[1].at, [0.3, 0.3]);
		assert_eq!(all[3].at, [0.6, 2.0]);
		assert_eq!(lines(&t), ["a - b c"]);
	}

	#[test]
	fn signs_without_spaces() {
		let one = "天 気 が い い か ら 、 散 歩 し ま し ょ う 。 ";
		let t = said(&one.repeat(3), false);
		let all = lines(&t);
		assert_eq!(all[0], "天気がいいから、散歩しましょう。");
		assert_eq!(all.len(), 3);
		// (their characters take two columns: 36 of them in two lines)
		let t = said(&"あ い う え お か き く け こ ".repeat(5), false);
		let all = lines(&t);
		assert!(
			all.iter()
				.all(|l| l.split('|').all(|l| l.chars().count() <= 18)),
			"{all:?}"
		);
	}

	#[test]
	fn no_line_begins_with_a_sign_that_closes() {
		// each sign is a word: without the rule the text would be parted in the middle
		let t = said(
			"ア イ ウ エ オ カ キ ク ケ フ ェ シ ス セ ソ タ チ ツ テ ト",
			false,
		);
		assert_eq!(lines(&t), ["アイウエオカキクケ|フェシスセソタチツテト"]);
		let t = said(
			"ア イ ウ エ オ カ キ ク ケ 「 シ ス セ ソ タ チ ツ テ ト 」",
			false,
		);
		assert_eq!(lines(&t), ["アイウエオカキクケ|「シスセソタチツテト」"]);
		// what opens stands with what follows, across a silence too
		let t = said("ア 。 「 +2 イ 」", false);
		assert_eq!(lines(&t), ["ア。", "「イ」"]);
		// none of many subtitles does
		let t = said(&"ゲ ー ム キ ャ ン プ 、 ".repeat(11), false);
		let all = lines(&t);
		assert!(all.len() > 2, "{all:?}");
		let bad = |l: &String| l.split('|').any(|l| l.starts_with(closes));
		assert!(!all.iter().any(bad), "{all:?}");
		// but a word behind a space may begin with anything
		assert!(!holds(
			&said("a", true).words[0],
			said("b (c) ...d", true).words.last()
		));
	}

	#[test]
	fn formats() {
		let mut t = said("Is a<b & \"c\"?", true);
		t.words[1].at = Some([3661.5, 3662.0]);
		t.seconds = 3665.25;
		t.words.truncate(2);
		t.words[0].at = Some([3661.0, 3661.25]);
		let en = Language::of("en").unwrap();
		assert_eq!(
			write(&t, en, Format::Srt),
			"1\n01:01:01,000 --> 01:01:02,000\nIs a<b\n\n"
		);
		assert_eq!(
			write(&t, en, Format::Vtt),
			"WEBVTT\n\n01:01:01.000 --> 01:01:02.000\nIs a&lt;b\n\n"
		);
		assert_eq!(
			write(&t, en, Format::Json),
			"{\"text\":\"Is a<b & \\\"c\\\"?\",\"language\":\"english\",\"duration\":3665.25,\"segments\":[{\"id\":0,\
			\"start\":3661.0,\"end\":3662.0,\"text\":\"Is a<b\"}],\"words\":[{\"word\":\"Is\",\"start\":3661.0,\
			\"end\":3661.25},{\"word\":\"a<b\",\"start\":3661.5,\"end\":3662.0}]}\n"
		);
		assert_eq!(write(&t, en, Format::Text), "Is a<b & \"c\"?\n");
		let two = [("a.wav", &t), ("b.wav", &t)];
		let all = together(&two, en, Format::Text).unwrap();
		assert!(
			all.starts_with("==> a.wav <==\nIs a<b & \"c\"?\n\n==> b.wav <=="),
			"{all}"
		);
		let all = together(&two, en, Format::Json).unwrap();
		assert!(all.starts_with("[{\"file\":\"a.wav\",\"text\":"), "{all}");
		assert!(together(&two, en, Format::Srt).is_err());
		assert_eq!(
			(Format::of("SRT"), Format::of("doc")),
			(Some(Format::Srt), None)
		);
	}
}
