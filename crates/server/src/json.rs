//! The minimal JSON codec of the API: [`Json`], read from request bodies and
//! written compact or spaced as Python spells it (prompts).

#[derive(Debug, Clone)]
pub enum Json {
	Null,
	Bool(bool),
	Num(f64),
	/// A number `fnum` would write differently than Python does, with
	/// Python's spelling: `1.0`, or an integer an `f64` cannot hold.
	Lit(f64, String),
	Str(String),
	Arr(Vec<Json>),
	Obj(Vec<(String, Json)>),
}

impl Json {
	pub fn parse(b: &[u8]) -> Result<Json, String> {
		Jp::new(b).parse()
	}

	/// [`Self::parse`], refusing text behind the value.
	pub(crate) fn parse_all(b: &[u8]) -> Result<Json, String> {
		let mut p = Jp::new(b);
		let v = p.parse()?;
		p.skip_ws();
		if p.i < b.len() {
			return Err(format!("text behind the value at byte {}", p.i));
		}
		Ok(v)
	}

	pub fn as_str(&self) -> Option<&str> {
		if let Json::Str(s) = self {
			Some(s)
		} else {
			None
		}
	}
	pub fn as_f64(&self) -> Option<f64> {
		match self {
			Json::Num(n) | Json::Lit(n, _) => Some(*n),
			_ => None,
		}
	}
	pub fn as_bool(&self) -> Option<bool> {
		if let Json::Bool(b) = self {
			Some(*b)
		} else {
			None
		}
	}
	pub fn as_array(&self) -> Option<&[Json]> {
		if let Json::Arr(a) = self {
			Some(a)
		} else {
			None
		}
	}
	pub fn get(&self, key: &str) -> Option<&Json> {
		if let Json::Obj(o) = self {
			for (k, v) in o {
				if k == key {
					return Some(v);
				}
			}
		}
		None
	}

	/// Serialize back to JSON text.
	///
	/// Needed in two places tool use added: a tool definition is rendered into
	/// the prompt verbatim (the chat template's `tool | tojson`), and a parsed
	/// `tool_use.input` goes back out in the response. Object key order is
	/// preserved from the parse, which keeps the prompt byte-stable for a given
	/// request: worth having when the prefix is what the KV cache keys on.
	#[allow(clippy::inherent_to_string)] // no `Display`: `{}` would hide which form
	pub fn to_string(&self) -> String {
		let mut o = String::new();
		self.write(&mut o, false);
		o
	}

	/// Same, with `", "` / `": "` separators instead of bare commas and colons.
	///
	/// This is the one that renders tool definitions into the prompt. Python's
	/// `json.dumps` defaults to those separators and that is what `tojson`
	/// produces in the chat template the model was trained against, so the
	/// compact form would put every tool schema in front of the model in a
	/// spacing it never saw. Cheap to match; not obviously free to ignore.
	pub fn to_string_spaced(&self) -> String {
		let mut o = String::new();
		self.write(&mut o, true);
		o
	}

	fn write(&self, o: &mut String, sep: bool) {
		match self {
			Json::Null => o.push_str("null"),
			Json::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
			Json::Num(n) => o.push_str(&fnum(*n)),
			Json::Lit(_, t) => o.push_str(t),
			Json::Str(s) => o.push_str(&jstr(s)),
			Json::Arr(a) => {
				o.push('[');
				for (i, v) in a.iter().enumerate() {
					if i > 0 {
						o.push_str(if sep { ", " } else { "," });
					}
					v.write(o, sep);
				}
				o.push(']');
			}
			Json::Obj(m) => {
				o.push('{');
				for (i, (k, v)) in m.iter().enumerate() {
					if i > 0 {
						o.push_str(if sep { ", " } else { "," });
					}
					o.push_str(&jstr(k));
					o.push_str(if sep { ": " } else { ":" });
					v.write(o, sep);
				}
				o.push('}');
			}
		}
	}
}

/// Render a number the way JSON expects: integral values without a `.0` tail,
/// which matters because these land in a *prompt*; a schema that said
/// `"maxLength": 100.0` would be describing something subtly different to the
/// model than `"maxLength": 100`. Non-finite values are not representable in
/// JSON and become `null`.
pub(crate) fn fnum(n: f64) -> String {
	if !n.is_finite() {
		return "null".to_string();
	}
	if n == n.trunc() && n.abs() < 1e15 {
		return format!("{}", n as i64);
	}
	format!("{n}")
}

/// The number literal `s` (value `n`) as Python's `json.dumps(json.loads(s))`
/// spells it, which is what the chat templates put into a prompt: an integer
/// keeps all its digits, a float its `.0`, or an exponent from 1e16 on and
/// below 1e-4.
pub(crate) fn python_number(s: &str, n: f64) -> String {
	if !s.contains(['.', 'e', 'E']) {
		return if s == "-0" { "0" } else { s }.to_string();
	}
	if !n.is_finite() {
		return s.to_string(); // (Python's `Infinity` is not JSON)
	}
	// The shortest digits that read back as `n`. Where two such numbers are
	// equally close, Python takes the even one: what rounding to that many
	// digits gives.
	let mut sci = format!("{n:e}");
	let digits = sci.split_once('e').unwrap().0;
	let decimals = digits.split_once('.').map_or(0, |(_, f)| f.len());
	let even = format!("{n:.decimals$e}");
	if even.parse() == Ok(n) {
		sci = even;
	}
	let (mantissa, exp) = sci.split_once('e').unwrap();
	let exp: i32 = exp.parse().unwrap();
	if (-4..16).contains(&exp) {
		let decimals = (decimals as i32 - exp).max(1) as usize;
		format!("{n:.decimals$}")
	} else {
		let sign = if exp < 0 { '-' } else { '+' };
		format!("{mantissa}e{sign}{:02}", exp.abs())
	}
}

pub(crate) struct Jp<'a> {
	b: &'a [u8],
	i: usize,
}

impl<'a> Jp<'a> {
	fn new(b: &'a [u8]) -> Self {
		Jp { b, i: 0 }
	}

	fn parse(&mut self) -> Result<Json, String> {
		self.value()
	}

	fn skip_ws(&mut self) {
		while self.i < self.b.len() {
			match self.b[self.i] {
				b' ' | b'\t' | b'\n' | b'\r' => self.i += 1,
				_ => break,
			}
		}
	}

	fn value(&mut self) -> Result<Json, String> {
		self.skip_ws();
		if self.i >= self.b.len() {
			return Err("unexpected end of input".into());
		}
		match self.b[self.i] {
			b'{' => self.object(),
			b'[' => self.array(),
			b'"' => Ok(Json::Str(self.string()?)),
			b't' | b'f' => self.boolean(),
			b'n' => self.null(),
			b'-' | b'0'..=b'9' => self.number(),
			_ => Err(format!("unexpected byte {}", self.b[self.i] as char)),
		}
	}

	fn object(&mut self) -> Result<Json, String> {
		self.i += 1; // '{'
		let mut out = Vec::new();
		self.skip_ws();
		if self.i < self.b.len() && self.b[self.i] == b'}' {
			self.i += 1;
			return Ok(Json::Obj(out));
		}
		loop {
			self.skip_ws();
			if self.i >= self.b.len() || self.b[self.i] != b'"' {
				return Err("expected object key".into());
			}
			let key = self.string()?;
			self.skip_ws();
			if self.i >= self.b.len() || self.b[self.i] != b':' {
				return Err("expected ':'".into());
			}
			self.i += 1;
			let val = self.value()?;
			out.push((key, val));
			self.skip_ws();
			if self.i >= self.b.len() {
				return Err("unexpected eof in object".into());
			}
			match self.b[self.i] {
				b',' => self.i += 1,
				b'}' => {
					self.i += 1;
					break;
				}
				_ => return Err("expected ',' or '}'".into()),
			}
		}
		Ok(Json::Obj(out))
	}

	fn array(&mut self) -> Result<Json, String> {
		self.i += 1; // '['
		let mut out = Vec::new();
		self.skip_ws();
		if self.i < self.b.len() && self.b[self.i] == b']' {
			self.i += 1;
			return Ok(Json::Arr(out));
		}
		loop {
			let v = self.value()?;
			out.push(v);
			self.skip_ws();
			if self.i >= self.b.len() {
				return Err("unexpected eof in array".into());
			}
			match self.b[self.i] {
				b',' => self.i += 1,
				b']' => {
					self.i += 1;
					break;
				}
				_ => return Err("expected ',' or ']'".into()),
			}
		}
		Ok(Json::Arr(out))
	}

	fn boolean(&mut self) -> Result<Json, String> {
		if self.b[self.i..].starts_with(b"true") {
			self.i += 4;
			Ok(Json::Bool(true))
		} else if self.b[self.i..].starts_with(b"false") {
			self.i += 5;
			Ok(Json::Bool(false))
		} else {
			Err("invalid literal".into())
		}
	}

	fn null(&mut self) -> Result<Json, String> {
		if self.b[self.i..].starts_with(b"null") {
			self.i += 4;
			Ok(Json::Null)
		} else {
			Err("invalid literal".into())
		}
	}

	fn number(&mut self) -> Result<Json, String> {
		let start = self.i;
		while self.i < self.b.len() {
			let c = self.b[self.i];
			if c == b'-' || c == b'+' || c == b'.' || c == b'e' || c == b'E' || c.is_ascii_digit() {
				self.i += 1;
			} else {
				break;
			}
		}
		let s =
			std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "number utf8".to_string())?;
		// JSON's grammar is narrower than Rust's: no `007`, `1.` or `.5`.
		let digits = s.strip_prefix('-').unwrap_or(s);
		let whole = digits.bytes().take_while(u8::is_ascii_digit).count();
		let fraction = digits[whole..].strip_prefix('.');
		let bad = whole == 0
			|| (whole > 1 && digits.starts_with('0'))
			|| fraction.is_some_and(|f| !f.starts_with(|c: char| c.is_ascii_digit()));
		let n = s.parse::<f64>().ok().filter(|_| !bad);
		let n = n.ok_or_else(|| format!("invalid number {s}"))?;
		let text = python_number(s, n);
		Ok(if text == fnum(n) {
			Json::Num(n)
		} else {
			Json::Lit(n, text)
		})
	}

	fn string(&mut self) -> Result<String, String> {
		self.i += 1; // opening quote
		let mut out = String::new();
		while self.i < self.b.len() {
			let c = self.b[self.i];
			if c == b'"' {
				self.i += 1;
				return Ok(out);
			}
			if c == b'\\' {
				self.i += 1;
				if self.i >= self.b.len() {
					return Err("bad escape".into());
				}
				let e = self.b[self.i];
				self.i += 1;
				match e {
					b'"' => out.push('"'),
					b'\\' => out.push('\\'),
					b'/' => out.push('/'),
					b'b' => out.push('\u{0008}'),
					b'f' => out.push('\u{000C}'),
					b'n' => out.push('\n'),
					b'r' => out.push('\r'),
					b't' => out.push('\t'),
					b'u' => {
						let cp = self.hex4()?;
						if (0xD800..=0xDBFF).contains(&cp) {
							if self.i + 1 < self.b.len()
								&& self.b[self.i] == b'\\'
								&& self.b[self.i + 1] == b'u'
							{
								self.i += 2;
								let lo = self.hex4()?;
								if (0xDC00..=0xDFFF).contains(&lo) {
									let c = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
									match char::from_u32(c) {
										Some(ch) => out.push(ch),
										None => return Err("bad codepoint".into()),
									}
								} else {
									return Err("bad low surrogate".into());
								}
							} else {
								return Err("expected low surrogate".into());
							}
						} else if (0xDC00..=0xDFFF).contains(&cp) {
							return Err("unexpected low surrogate".into());
						} else {
							match char::from_u32(cp) {
								Some(ch) => out.push(ch),
								None => return Err("bad codepoint".into()),
							}
						}
					}
					_ => return Err("bad escape".into()),
				}
			} else {
				// The run up to the next quote or escape, validated once.
				// (Validating the rest of the body for every character made
				// a request quadratic in its size: 13 s for a 1 MB image.)
				let run = self.b[self.i..]
					.iter()
					.position(|&c| c == b'"' || c == b'\\')
					.unwrap_or(self.b.len() - self.i);
				out.push_str(
					std::str::from_utf8(&self.b[self.i..self.i + run])
						.map_err(|_| "utf8".to_string())?,
				);
				self.i += run;
			}
		}
		Err("unterminated string".into())
	}

	fn hex4(&mut self) -> Result<u32, String> {
		if self.i + 4 > self.b.len() {
			return Err("bad unicode escape".into());
		}
		let mut v = 0u32;
		for _ in 0..4 {
			let c = self.b[self.i];
			let d = match c {
				b'0'..=b'9' => c - b'0',
				b'a'..=b'f' => c - b'a' + 10,
				b'A'..=b'F' => c - b'A' + 10,
				_ => return Err("bad hex".into()),
			};
			v = v * 16 + d as u32;
			self.i += 1;
		}
		Ok(v)
	}
}

/// Render a Rust string as a JSON double-quoted, escaped string literal.
pub(crate) fn jstr(s: &str) -> String {
	let mut o = String::with_capacity(s.len() + 2);
	o.push('"');
	for c in s.chars() {
		match c {
			'"' => o.push_str("\\\""),
			'\\' => o.push_str("\\\\"),
			'\n' => o.push_str("\\n"),
			'\r' => o.push_str("\\r"),
			'\t' => o.push_str("\\t"),
			'\u{8}' => o.push_str("\\b"),
			'\u{c}' => o.push_str("\\f"),
			c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
			c => o.push(c),
		}
	}
	o.push('"');
	o
}
