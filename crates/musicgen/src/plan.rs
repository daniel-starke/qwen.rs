//! What the language model writes before the music: the plan, a small YAML mapping between `<think>`
//! and `</think>`, and the score in ABC notation. Both are changed only where a request or the score
//! says so, everything else stays as it was written.

/// The plan's fields in the order that the model writes them.
const FIELDS: [&str; 6] = [
	"bpm",
	"caption",
	"duration",
	"keyscale",
	"language",
	"timesignature",
];
const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// A field: its name, its value, and where both stand in the text, the last line's end not included.
#[derive(Debug, Clone, PartialEq)]
struct Field {
	name: String,
	value: String,
	at: std::ops::Range<usize>,
	/// the value as it is written, up to its first line's end
	line: String,
}

/// The fields of the plan `text`, `<think>` to `</think>`.
fn fields(text: &str) -> Result<Vec<Field>, String> {
	let start = text.find(OPEN).ok_or("the plan does not begin")? + OPEN.len();
	let end = text.find(CLOSE).ok_or("the plan does not end")?;
	let mut all: Vec<Field> = Vec::new();
	let mut at = start;
	for line in text[start..end].split_inclusive('\n') {
		let (from, body) = (at, line.trim_end_matches(['\n', '\r']));
		at += line.len();
		if body.trim().is_empty() {
			continue;
		}
		if body.starts_with([' ', '\t']) {
			let f = all.last_mut().ok_or("the plan begins with a value")?;
			f.at.end = from + body.len();
			continue;
		}
		let (name, value) = body
			.split_once(':')
			.filter(|(n, v)| {
				let plain = |c: char| c.is_ascii_lowercase() || c == '_';
				!n.is_empty() && n.chars().all(plain) && (v.is_empty() || v.starts_with(' '))
			})
			.ok_or_else(|| format!("the plan's line {body:?} is no field"))?;
		if all.iter().any(|f| f.name == name) {
			return Err(format!("the plan has two values for {name}"));
		}
		all.push(Field {
			name: name.into(),
			value: String::new(),
			at: from..from + body.len(),
			line: value.trim().into(),
		});
	}
	for f in &mut all {
		let whole = &text[f.at.clone()][f.name.len() + 1..];
		f.value = scalar(whole)?;
	}
	match all.is_empty() {
		true => Err("the plan is empty".into()),
		false => Ok(all),
	}
}

/// Lines folded as YAML does: an end of a line is a space, an empty line an end of a line.
fn folded(text: &str) -> String {
	let mut out = String::new();
	let mut empty = 0;
	for (i, l) in text.trim().lines().map(str::trim).enumerate() {
		if l.is_empty() {
			empty += 1;
			continue;
		}
		match (i, empty) {
			(0, _) => {}
			(_, 0) => out.push(' '),
			(_, n) => out.extend(std::iter::repeat_n('\n', n)),
		}
		empty = 0;
		out.push_str(l);
	}
	out
}

/// A plain or quoted scalar.
fn scalar(text: &str) -> Result<String, String> {
	let t = text.trim();
	let quoted = |q: char| t.len() > 1 && t.starts_with(q) && t.ends_with(q);
	if quoted('\'') {
		return Ok(folded(&t[1..t.len() - 1]).replace("''", "'"));
	}
	if !quoted('"') {
		return match t.starts_with(['\'', '"', '{', '[', '&', '*', '!', '|', '>', '%', '@', '`']) {
			true => Err(format!("the plan's value {t:?} is no text")),
			false => Ok(folded(t)),
		};
	}
	// (an escaped end of a line joins without a space)
	let t = folded(&t[1..t.len() - 1]).replace("\\ ", "");
	let (mut out, mut c) = (String::new(), t.chars());
	while let Some(ch) = c.next() {
		if ch != '\\' {
			out.push(ch);
			continue;
		}
		let e = c.next().ok_or("the plan's value ends in an escape")?;
		let mut code = |n: usize| {
			let hex: String = c.by_ref().take(n).collect();
			let v = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32);
			v.ok_or_else(|| format!("the plan's escape {hex:?}"))
		};
		out.push(match e {
			'n' => '\n',
			't' => '\t',
			'x' => code(2)?,
			'u' => code(4)?,
			'U' => code(8)?,
			'"' | '\\' | '/' => e,
			_ => return Err(format!("the plan's escape {e:?}")),
		});
	}
	Ok(out)
}

/// A plan as the model wrote it.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
	/// `<think>` to `</think>`
	pub text: String,
	fields: Vec<Field>,
}

impl Plan {
	/// Of what was written up to and with `</think>`.
	pub fn read(text: &str) -> Result<Plan, String> {
		let end = text.find(CLOSE).ok_or("the plan does not end")? + CLOSE.len();
		let text = text[..end].to_string();
		Ok(Plan {
			fields: fields(&text)?,
			text,
		})
	}

	/// The value of a field that says something.
	pub fn get(&self, name: &str) -> Option<&str> {
		let f = self.fields.iter().find(|f| f.name == name)?;
		let none = ["", "N/A", "null", "~"].contains(&f.value.as_str());
		let hollow = name == "caption" && f.value.eq_ignore_ascii_case("none");
		(!none && !hollow).then_some(f.value.as_str())
	}

	/// The song's length in seconds as planned.
	pub fn seconds(&self) -> Result<f64, String> {
		let v = self.get("duration").and_then(|v| v.parse::<f64>().ok());
		v.filter(|v| v.is_finite())
			.ok_or_else(|| "the plan has no length".into())
	}

	/// The same plan with this value.
	pub fn with(&self, name: &str, value: &str) -> Result<Plan, String> {
		let new = format!("{name}: {value}");
		let text = match self.fields.iter().find(|f| f.name == name) {
			Some(f) => [&self.text[..f.at.start], &new, &self.text[f.at.end..]].concat(),
			None => {
				let end = self.text.find(CLOSE).ok_or("the plan does not end")?;
				let body = self.text[..end].trim_end();
				format!("{body}\n{new}\n{}", &self.text[end..])
			}
		};
		Plan::read(&text)
	}

	/// Where the plan departs from the `given` values, in the order of its fields: the text up to there
	/// with the first of them as given, from which the model goes on. None if it has them all.
	pub fn corrected(&self, given: &[(&'static str, String)]) -> Option<String> {
		let place = |n: &str| FIELDS.iter().position(|f| *f == n);
		for name in FIELDS {
			let Some((_, value)) = given.iter().find(|g| g.0 == name) else {
				continue;
			};
			let cut = match self.fields.iter().find(|f| f.name == name) {
				Some(f) if f.line == *value => continue,
				Some(f) => f.at.start,
				None => {
					let later = self.fields.iter().filter(|f| place(&f.name) > place(name));
					let first = later.map(|f| f.at.start).min();
					first.or(self.text.find(CLOSE))?
				}
			};
			return Some(format!("{}{name}: {value}\n", &self.text[..cut]));
		}
		None
	}
}

/// `value` as YAML writes a language's code, of which one would be a truth value otherwise.
pub fn language(code: &str) -> String {
	match ["no", "on", "off", "yes", "y", "n"].contains(&code) {
		true => format!("'{code}'"),
		false => code.into(),
	}
}

/// The score up to its last whole bar; empty without a key and one bar with a note or a rest.
pub fn whole_bars(score: &str) -> &str {
	let mut at = 0;
	let mut body = None;
	for line in score.split_inclusive('\n') {
		at += line.len();
		if line.starts_with("K:") && line.ends_with('\n') {
			body = Some(at);
			break;
		}
	}
	let Some(start) = body else { return "" };
	// (bars in comments, fields and quoted chords are none)
	let (mut at, mut end, mut notes) = (start, 0, false);
	for line in score[start..].split_inclusive('\n') {
		let t = line.trim_start().as_bytes();
		let field =
			t.first() == Some(&b'%') || (t.len() > 1 && t[0].is_ascii_alphabetic() && t[1] == b':');
		let (mut quoted, b) = (false, line.as_bytes());
		let mut i = 0;
		while !field && i < b.len() {
			match b[i] {
				b'"' if quoted || line[i + 1..].contains('"') => quoted = !quoted,
				b'%' if !quoted => break,
				b'|' if !quoted => {
					let more = b.get(i + 1).is_some_and(|c| b"|]:".contains(c));
					i += more as usize;
					if notes {
						end = at + i + 1;
					}
				}
				b':' if !quoted && b.get(i + 1) == Some(&b'|') => {
					i += 1;
					if notes {
						end = at + i + 1;
					}
				}
				c if !quoted => notes |= matches!(c, b'A'..=b'G' | b'a'..=b'g' | b'z' | b'Z'),
				_ => {}
			}
			i += 1;
		}
		at += line.len();
	}
	&score[..end]
}

/// A key as a plan has it, `B♭ major`, from that or from the short form of a score, `Bb` or `Bbm`.
pub fn key(k: &str) -> Option<String> {
	let (note, rest) = k.trim().split_at_checked(1)?;
	let sign = rest.chars().next().filter(|c| "#b♯♭".contains(*c));
	let mode = rest[sign.map_or(0, char::len_utf8)..].trim();
	let minor = ["m", "min", "minor"].contains(&mode);
	if !"ABCDEFG".contains(note) || !(minor || ["", "maj", "major"].contains(&mode)) {
		return None;
	}
	let sign = match sign {
		Some('b' | '♭') => "♭",
		Some(_) => "#",
		None => "",
	};
	let mode = if minor { "minor" } else { "major" };
	Some(format!("{note}{sign} {mode}"))
}

fn ratio(t: &str) -> Option<(u32, u32)> {
	let (a, b) = t.split_once('/')?;
	Some((
		a.trim().parse().ok()?,
		b.trim().parse().ok().filter(|b| *b > 0)?,
	))
}

/// Quarter notes a minute of a score's `Q:` field, as `1/4=90`, `90` or `"Slow" 1/8=120`.
pub fn tempo(field: &str) -> Option<f64> {
	// (what stands in quotes is for people)
	let q = field.split('"').step_by(2).collect::<String>();
	let ((a, b), n) = match q.split_once('=') {
		Some((u, n)) => (ratio(u)?, n),
		None => ((1, 4), &q[..]),
	};
	let n = n.trim().parse::<f64>().ok()?;
	let bpm = n * 4.0 * a as f64 / b as f64;
	(bpm.is_finite() && bpm > 0.0).then_some(bpm)
}

/// What the header of a score says of the plan's fields.
pub fn header(score: &str) -> Vec<(&'static str, String)> {
	let line = |k: &str| {
		let l = score.lines().find_map(|l| l.strip_prefix(k));
		l.map(str::trim)
	};
	let mut out = Vec::new();
	if let Some(k) = line("K:").and_then(key) {
		out.push(("keyscale", k));
	}
	if let Some((n, _)) = line("M:").and_then(ratio) {
		out.push(("timesignature", n.to_string()));
	}
	if let Some(bpm) = line("Q:").and_then(tempo) {
		out.push(("bpm", ((bpm * 10.0).round() / 10.0).to_string()));
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	const PLAN: &str = "<think>\nbpm: 98\ncaption: 'It''s a song\n  of two lines.'\nduration: 60\nkeyscale: B♭ major\nlanguage: en\ntimesignature: 4\n</think>";

	#[test]
	fn reads_and_changes_fields() {
		let p = Plan::read(&format!("{PLAN} rest")).unwrap();
		assert_eq!(p.text, PLAN);
		assert_eq!(p.get("caption"), Some("It's a song of two lines."));
		assert_eq!(p.seconds(), Ok(60.0));
		let q = p.with("duration", "72.5").unwrap();
		assert_eq!(q.text, PLAN.replace("60", "72.5"));
		let q = p.with("caption", "Short").unwrap();
		assert!(q.text.contains("98\ncaption: Short\nduration"));
		let q = Plan::read("<think>\nbpm: 90\n</think>").unwrap();
		assert_eq!(
			q.with("language", "de").unwrap().text,
			"<think>\nbpm: 90\nlanguage: de\n</think>"
		);
		for bad in [
			"bpm: 90",
			"<think>\n</think>",
			"<think>\nno field\n</think>",
		] {
			assert!(Plan::read(bad).is_err(), "{bad}");
		}
	}

	#[test]
	fn scalars() {
		assert_eq!(
			scalar(" \"a\\u266d \\\"b\\\"\\\n  \\ c\"").unwrap(),
			"a♭ \"b\"c"
		);
		assert_eq!(scalar(" a\n  b\n\n  c").unwrap(), "a b\nc");
		assert!(scalar(" [1, 2]").is_err());
	}

	#[test]
	fn given_values_come_in_order() {
		let p = Plan::read(PLAN).unwrap();
		let same = [("bpm", "98".to_string()), ("duration", "60".into())];
		assert_eq!(p.corrected(&same), None);
		let other = [
			("timesignature", "3".to_string()),
			("duration", "90".into()),
		];
		let want = PLAN.split("duration").next().unwrap().to_string() + "duration: 90\n";
		assert_eq!(p.corrected(&other), Some(want));
		let p = Plan::read("<think>\nbpm: 98\nlanguage: en\n</think>").unwrap();
		let want = "<think>\nbpm: 98\nkeyscale: C major\n".to_string();
		assert_eq!(p.corrected(&[("keyscale", "C major".into())]), Some(want));
	}

	#[test]
	fn scores() {
		let s = "X:1\nM:3/4\nQ:1/8=180\nK:F#m\nV: Vocal\n\"A|m\"z4 A2|B3 % a | b\nc2|]d";
		assert_eq!(whole_bars(s), &s[..s.len() - 1]);
		assert_eq!(whole_bars("X:1\nK:C\nV: A|B\n"), "");
		assert_eq!(whole_bars("abc|"), "");
		let h = header(s);
		assert_eq!(h[0], ("keyscale", "F# minor".into()));
		assert_eq!(h[1], ("timesignature", "3".into()));
		assert_eq!(h[2], ("bpm", "90".into()));
		assert_eq!(header("K:Bb\nQ:98")[0].1, "B♭ major");
		assert_eq!(tempo("\"Allegro\" 3/8 = 80"), Some(120.0));
		assert_eq!((tempo("\"Slow\""), tempo("1/4=0")), (None, None));
		assert_eq!(key("B♭ minor"), key("Bbm"));
		assert_eq!((key("H"), key("C dorian"), key("")), (None, None, None));
	}
}
