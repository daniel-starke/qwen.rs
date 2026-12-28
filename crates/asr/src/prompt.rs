//! What the model is told before it writes: the language, and whether to write down every sound.

use tokenizer::pieces::Pieces;

/// The languages: their codes, and their names.
pub const LANGUAGES: [(&str, &str); 14] = [
	("ar", "Arabic"),
	("de", "German"),
	("el", "Greek"),
	("en", "English"),
	("es", "Spanish"),
	("fr", "French"),
	("it", "Italian"),
	("ja", "Japanese"),
	("ko", "Korean"),
	("nl", "Dutch"),
	("pl", "Polish"),
	("pt", "Portuguese"),
	("vi", "Vietnamese"),
	("zh", "Chinese"),
];

/// A language that the model knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Language(usize);

impl Language {
	/// By its code, with or without a region, or its name; `None` for `auto`.
	pub fn of(s: &str) -> Result<Option<Language>, String> {
		let l = s.trim().to_ascii_lowercase();
		if l.is_empty() || l == "auto" {
			return Ok(None);
		}
		let code = l.split(['-', '_']).next().unwrap_or(&l);
		let is = |(c, n): &(&str, &str)| *c == code || n.eq_ignore_ascii_case(&l);
		match LANGUAGES.iter().position(is) {
			Some(i) => Ok(Some(Language(i))),
			None => {
				let all: Vec<&str> = LANGUAGES.iter().map(|l| l.0).collect();
				Err(format!(
					"language {s:?}: want auto or one of {}",
					all.join(", ")
				))
			}
		}
	}

	pub fn code(self) -> &'static str {
		LANGUAGES[self.0].0
	}

	pub fn name(self) -> &'static str {
		LANGUAGES[self.0].1
	}
}

/// Whether a text in this language has no spaces between words; without a language its own letters tell, those of
/// Chinese and Japanese against all others.
pub fn is_unspaced(l: Option<Language>, text: &str) -> bool {
	match l {
		Some(l) => matches!(l.code(), "ja" | "zh"),
		None => {
			let letters = text.chars().filter(|c| c.is_alphabetic());
			let (mut all, mut han) = (0, 0);
			for c in letters {
				all += 1;
				han += is_han_or_kana(c) as usize;
			}
			2 * han > all
		}
	}
}

/// Han characters with all their extensions, the signs that stand for one (`々`, `〆`, `〇`, `〻`), kana and bopomofo.
fn is_han_or_kana(c: char) -> bool {
	matches!(c as u32,
		0x3005..=0x3007 | 0x3021..=0x3029 | 0x3031..=0x3035 | 0x3038..=0x303c | 0x3040..=0x312f
		| 0x31a0..=0x31bf | 0x31f0..=0x31ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff
		| 0xff66..=0xff9f | 0x1aff0..=0x1b16f | 0x20000..=0x3fffd)
}

/// The prompt's tokens; `clean`: without fillers and repeated words.
pub fn ids(p: &Pieces, l: Option<Language>, clean: bool) -> Result<Vec<u32>, String> {
	let language = l.map_or("unklang", Language::code);
	let all = [
		"▁",
		"<|startofcontext|>",
		"<|startoftranscript|>",
		"<|pnc|>",
		if clean { "<|clean|>" } else { "<|verbatim|>" },
		&format!("<|{language}|>"),
	];
	let id = |t: &str| p.id(t).ok_or_else(|| format!("tokenizer.json: no {t}"));
	all.into_iter().map(id).collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn languages_by_any_name() {
		let of = |s| Language::of(s).unwrap().map(Language::code);
		assert_eq!(
			(of("de"), of("pt-BR"), of("ZH_cn")),
			(Some("de"), Some("pt"), Some("zh"))
		);
		assert_eq!((of("greek"), of("auto"), of("")), (Some("el"), None, None));
		assert!(Language::of("sv").unwrap_err().contains("one of ar, de"));
	}

	#[test]
	fn texts_without_spaces() {
		let ja = Language::of("ja").unwrap();
		assert!(is_unspaced(ja, "") && !is_unspaced(Language::of("ko").unwrap(), "한국어"));
		assert!(is_unspaced(None, "これはRustです") && !is_unspaced(None, "Tokyo 東京 is large"));
		assert!(!is_unspaced(None, "") && !is_unspaced(None, "한국어 문장"));
		// signs that repeat a character or stand for one, and characters outside the first plane
		assert!(
			is_unspaced(None, "人々") && is_unspaced(None, "〇〆") && is_unspaced(None, "𠮷𰻞ㄅ")
		);
	}
}
