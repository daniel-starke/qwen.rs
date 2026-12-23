//! The two texts that the diffusion transformer is conditioned on, as it was trained with: the
//! description with the plan's values, and the lyrics with their language.

/// What a plan says of a song.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Condition {
	pub caption: String,
	pub lyrics: String,
	pub seconds: f64,
	pub bpm: Option<String>,
	pub metre: Option<String>,
	pub key: Option<String>,
	pub language: Option<String>,
}

/// The languages told by the script of the lyrics when the plan names none, most telling first: the
/// first and last characters of its ranges.
const SCRIPTS: [(&str, &[(char, char)]); 13] = [
	("ja", &[('\u{3040}', '\u{30ff}')]),
	("ko", &[('\u{1100}', '\u{11ff}'), ('\u{ac00}', '\u{d7af}')]),
	("zh", &[('\u{3400}', '\u{9fff}')]),
	("th", &[('\u{0e00}', '\u{0e7f}')]),
	("hi", &[('\u{0900}', '\u{097f}')]),
	("bn", &[('\u{0980}', '\u{09ff}')]),
	("pa", &[('\u{0a00}', '\u{0a7f}')]),
	("ta", &[('\u{0b80}', '\u{0bff}')]),
	("te", &[('\u{0c00}', '\u{0c7f}')]),
	("he", &[('\u{0590}', '\u{05ff}')]),
	("ar", &[('\u{0600}', '\u{06ff}')]),
	("el", &[('\u{0370}', '\u{03ff}')]),
	("ru", &[('\u{0400}', '\u{04ff}')]),
];

/// `text` without what stands in square brackets.
fn sung(text: &str) -> String {
	let (mut out, mut rest) = (String::new(), text);
	while let Some(a) = rest.find('[') {
		out.push_str(&rest[..a]);
		match rest[a..].find(']') {
			Some(b) => {
				out.push(' ');
				rest = &rest[a + b + 1..];
			}
			None => {
				out.push('[');
				rest = &rest[a + 1..];
			}
		}
	}
	out + rest
}

/// The language's code: `zxx` without sung words, else the plan's first, else by the script, else
/// English.
fn language(planned: Option<&str>, lyrics: &str) -> String {
	let words = sung(lyrics);
	if words.trim().is_empty() {
		return "zxx".into();
	}
	let first = planned.unwrap_or("").split(',').next().unwrap_or("").trim();
	let none = ["", "unknown", "und", "zxx", "None", "none", "null", "N/A"];
	if !none.contains(&first) {
		return first.into();
	}
	let has = |r: &[(char, char)]| {
		let of = |c: &char| r.iter().any(|(a, b)| (a..=b).contains(&c));
		words.chars().filter(of).count() * 5 >= words.chars().filter(|c| c.is_alphabetic()).count()
	};
	let letters = words.chars().any(char::is_alphabetic);
	let found = SCRIPTS.iter().find(|(_, r)| letters && has(r));
	found.map_or("en", |f| f.0).into()
}

fn meta(v: &Option<String>) -> &str {
	let t = v.as_deref().unwrap_or("").trim();
	match ["", "-1", "None", "none", "null", "N/A"].contains(&t) {
		true => "N/A",
		false => t,
	}
}

impl Condition {
	/// The description's text and the lyrics'.
	pub fn texts(&self) -> [String; 2] {
		let metre = meta(&self.metre).replace("time signature", "");
		let metre = match metre.trim() {
			"" => "N/A",
			m => m,
		};
		let caption = format!(
			"# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {metre}\n- keyscale: {}\n- duration: {} seconds\n<|endoftext|>\n",
			self.caption,
			meta(&self.bpm),
			meta(&self.key),
			self.seconds.ceil()
		);
		let lyrics = format!(
			"# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n",
			language(self.language.as_deref(), &self.lyrics),
			self.lyrics
		);
		[caption, lyrics]
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_trained_texts() {
		let c = Condition {
			caption: "A song.".into(),
			lyrics: "[Verse]\nla la".into(),
			seconds: 60.2,
			bpm: Some("120".into()),
			metre: Some("4 time signature".into()),
			key: None,
			language: Some("en, fr".into()),
		};
		let [a, b] = c.texts();
		assert!(a.ends_with("# Caption\nA song.\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: N/A\n- duration: 61 seconds\n<|endoftext|>\n"));
		assert_eq!(
			b,
			"# Languages\nen\n\n# Lyric\n[Verse]\nla la<|endoftext|>\n"
		);
	}

	#[test]
	fn languages() {
		assert_eq!(language(Some("de"), "[Intro]\n[Solo - Guitar]"), "zxx");
		assert_eq!(language(Some("unknown"), "[Verse]\n今天就要出发"), "zh");
		assert_eq!(language(None, "桜の花が咲く"), "ja");
		assert_eq!(language(None, "Привет, мир"), "ru");
		assert_eq!(language(None, "hello"), "en");
		assert_eq!(language(Some("no"), "[a hei"), "no");
	}
}
