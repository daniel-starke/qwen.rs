//! A tokenizer whose vocabulary comes from SentencePiece, read from a checkpoint's `tokenizer.json`: BPE over the
//! characters of a text that its normalizer has gone over, spaces written as `▁`; a character that the
//! vocabulary lacks is taken as its bytes.
//!
//! Of the normalizer's steps [`Step`] has those that such files use. Its table of characters is applied as
//! SentencePiece does it, the longest entry first; Hugging Face's `tokenizers` takes the shortest one, which loses
//! the second accent of a letter whose accents are characters of their own.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;

use crate::hfjson::{self, J};

/// What stands for a space, and before the first word.
pub const SPACE: char = '▁';

/// What the normalizer does, one after the other.
enum Step {
	Table(Table),
	/// a text that goes before one that is not empty
	Before(String),
	Replace(String, String),
	Pattern(fancy_regex::Regex, String),
	/// spaces go at the start, at the end
	Strip(bool, bool),
}

/// SentencePiece's `precompiled_charsmap`: characters, alone or several, and what they become.
struct Table {
	/// a trie as a double array (`darts-clone`)
	trie: Vec<u32>,
	/// the results, a 0 behind each
	text: Vec<u8>,
}

impl Table {
	fn new(b: &[u8]) -> Result<Table, String> {
		let bad = || "tokenizer.json: a broken precompiled_charsmap".to_string();
		let n = b.get(..4).ok_or_else(bad)?;
		let n = u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize;
		let trie = b.get(4..4 + n).filter(|_| n > 0).ok_or_else(bad)?;
		let one = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
		Ok(Table {
			trie: trie.chunks_exact(4).map(one).collect(),
			text: b[4 + n..].to_vec(),
		})
	}

	/// The longest entry that `s` starts with: its bytes there, and the place of what it becomes.
	fn find(&self, s: &[u8]) -> Option<(usize, usize)> {
		let next = |unit: u32| ((unit >> 10) << ((unit & 1 << 9) >> 6)) as usize;
		let mut at = next(*self.trie.first()?);
		let mut best = None;
		for (i, &c) in s.iter().enumerate() {
			at ^= c as usize;
			let Some(&unit) = self.trie.get(at) else {
				break;
			};
			if c == 0 || unit & (1 << 31 | 0xff) != c as u32 {
				break;
			}
			at ^= next(unit);
			if unit >> 8 & 1 == 1 {
				let to = self.trie.get(at).map(|v| v & !(1 << 31));
				best = to.map(|to| (i + 1, to as usize)).or(best);
			}
		}
		best
	}

	fn apply(&self, s: &str) -> String {
		self.parts(s).into_iter().map(|p| p.0).collect()
	}

	/// What the entries make of `s`, each with the part of `s` that it is made of.
	fn parts<'a>(&self, s: &'a str) -> Vec<(String, &'a str)> {
		let mut out = Vec::with_capacity(s.len());
		let mut at = 0;
		while let Some(c) = s[at..].chars().next() {
			let found = self.find(&s.as_bytes()[at..]);
			let (to, n) = match found.filter(|(n, _)| s.is_char_boundary(at + n)) {
				Some((n, to)) => {
					let to = self.text.get(to..).unwrap_or(&[]);
					let end = to.iter().position(|&b| b == 0).unwrap_or(to.len());
					(String::from_utf8_lossy(&to[..end]).into_owned(), n)
				}
				None => (c.to_string(), c.len_utf8()),
			};
			out.push((to, &s[at..at + n]));
			at += n;
		}
		out
	}
}

fn base64(s: &str) -> Result<Vec<u8>, String> {
	let mut out = Vec::with_capacity(s.len() / 4 * 3);
	let (mut v, mut n) = (0u32, 0);
	for b in s.bytes().filter(|&b| b != b'=') {
		let d = match b {
			b'A'..=b'Z' => b - b'A',
			b'a'..=b'z' => b - b'a' + 26,
			b'0'..=b'9' => b - b'0' + 52,
			b'+' => 62,
			b'/' => 63,
			_ => return Err("tokenizer.json: broken base64".into()),
		};
		v = v << 6 | d as u32;
		n += 6;
		if n >= 8 {
			n -= 8;
			out.push((v >> n) as u8);
		}
	}
	Ok(out)
}

fn steps(j: &J, to: &mut Vec<Step>) -> Result<(), String> {
	let text = |j: &J, k: &str| {
		let t = j.get(k).and_then(J::str).map(str::to_string);
		t.ok_or_else(|| format!("tokenizer.json: a normalizer without {k}"))
	};
	let on = |k: &str| matches!(j.get(k), Some(J::Bool(true)));
	to.push(match text(j, "type")?.as_str() {
		"Sequence" => {
			if let Some(J::Arr(a)) = j.get("normalizers") {
				a.iter().try_for_each(|j| steps(j, to))?;
			}
			return Ok(());
		}
		"Precompiled" => Step::Table(Table::new(&base64(&text(j, "precompiled_charsmap")?)?)?),
		"Prepend" => Step::Before(text(j, "prepend")?),
		"Strip" => Step::Strip(on("strip_left"), on("strip_right")),
		"Replace" => {
			let p = j.get("pattern").ok_or("tokenizer.json: no pattern")?;
			let by = text(j, "content")?;
			match p.get("Regex").and_then(J::str) {
				Some(r) => {
					let r = fancy_regex::Regex::new(r).map_err(|e| format!("{r}: {e}"))?;
					Step::Pattern(r, by)
				}
				None => Step::Replace(text(p, "String")?, by),
			}
		}
		k => {
			return Err(format!(
				"tokenizer.json: the normalizer {k} is not known here"
			))
		}
	});
	Ok(())
}

pub struct Pieces {
	steps: Vec<Step>,
	vocab: Vec<String>,
	ids: HashMap<String, u32>,
	/// two tokens that become one: the merge's rank, and that one
	merges: HashMap<(u32, u32), (u32, u32)>,
	/// the tokens of the 256 bytes
	bytes: Vec<u32>,
	of_byte: HashMap<u32, u8>,
	unknown: u32,
	special: HashSet<u32>,
}

impl Pieces {
	/// The tokenizer of a `tokenizer.json`.
	pub fn load(path: &Path) -> Result<Pieces, String> {
		let er = |e: String| format!("{}: {e}", path.display());
		let text = std::fs::read_to_string(path).map_err(|e| er(e.to_string()))?;
		Pieces::parse(&text).map_err(er)
	}

	fn parse(text: &str) -> Result<Pieces, String> {
		let j = hfjson::parse(text)?;
		let hf = hfjson::read(&j)?;
		let mut all = Vec::new();
		if let Some(n @ J::Obj(_)) = j.get("normalizer") {
			steps(n, &mut all)?;
		}
		let ids: HashMap<String, u32> = (0..).zip(&hf.vocab).map(|(i, v)| (v.clone(), i)).collect();
		let id = |s: &str| {
			let id = ids.get(s).copied();
			id.ok_or_else(|| format!("the vocabulary has no {s}"))
		};
		let bytes: Vec<u32> = (0..256)
			.map(|b| id(&format!("<0x{b:02X}>")))
			.collect::<Result<_, _>>()?;
		let mut merges = HashMap::new();
		for (rank, m) in (0..).zip(&hf.merges) {
			let (a, b) = m.split_once(' ').ok_or("a broken merge")?;
			merges.insert((id(a)?, id(b)?), (rank, id(&format!("{a}{b}"))?));
		}
		Ok(Pieces {
			steps: all,
			unknown: id("<unk>")?,
			of_byte: bytes.iter().copied().zip(0..=255).collect(),
			bytes,
			merges,
			special: (0..)
				.zip(&hf.types)
				.filter(|t| *t.1 == 3)
				.map(|t| t.0)
				.collect(),
			vocab: hf.vocab,
			ids,
		})
	}

	/// The token that is `s`.
	pub fn id(&self, s: &str) -> Option<u32> {
		self.ids.get(s).copied()
	}

	/// The text as the merges see it, spaces as [`SPACE`].
	pub fn normalize(&self, text: &str) -> String {
		let mut s = text.to_string();
		for step in &self.steps {
			s = match step {
				Step::Table(t) => t.apply(&s),
				Step::Before(p) if !s.is_empty() => p.clone() + &s,
				Step::Before(_) => s,
				Step::Replace(a, b) => s.replace(a.as_str(), b),
				Step::Pattern(p, by) => p.replace_all(&s, fancy_regex::NoExpand(by)).into_owned(),
				Step::Strip(l, r) => {
					let t = if *l { s.trim_start() } else { &s };
					(if *r { t.trim_end() } else { t }).to_string()
				}
			};
		}
		s
	}

	/// The text with each character in its plain form, by the table alone.
	pub fn plain(&self, text: &str) -> String {
		let tables = self.steps.iter().filter_map(|s| match s {
			Step::Table(t) => Some(t),
			_ => None,
		});
		tables.fold(text.to_string(), |s, t| t.apply(&s))
	}

	/// The normalized text in the smallest parts, each with the part of `text` that it is made of; `None` if a step
	/// looks at more than one character after the table.
	fn parts<'a>(&self, text: &'a str) -> Option<Vec<(String, &'a str)>> {
		let (mut all, rest) = match self.steps.split_first() {
			Some((Step::Table(t), rest)) => (t.parts(text), rest),
			_ => {
				let one = |(i, c): (usize, char)| (c.to_string(), &text[i..i + c.len_utf8()]);
				(text.char_indices().map(one).collect(), &self.steps[..])
			}
		};
		for step in rest {
			match step {
				Step::Before(p) => {
					if all.iter().any(|p| !p.0.is_empty()) {
						all.insert(0, (p.clone(), ""));
					}
				}
				Step::Replace(a, b) if a.chars().count() == 1 => {
					all.iter_mut()
						.for_each(|p| p.0 = p.0.replace(a.as_str(), b));
				}
				_ => return None,
			}
		}
		Some(all)
	}

	/// The tokens of a text, each as the part of `text` that it stands for, spaces as [`SPACE`]: the bytes of a
	/// character that the vocabulary lacks are together, and so are the tokens of one that the normalizer makes
	/// several of.
	pub fn split(&self, text: &str) -> Vec<String> {
		let tokens = self.tokens(text);
		let Some(parts) = self.parts(text) else {
			return tokens;
		};
		let mut all = Vec::new();
		let mut parts = parts.into_iter().filter(|p| !p.0.is_empty());
		// what tokens and parts since the last cut are: the bytes of both, and the text's own
		let (mut plain, mut upto, mut own) = (String::new(), 0, String::new());
		for t in tokens {
			plain += &t;
			while upto < plain.len() {
				let Some((p, o)) = parts.next() else { break };
				upto += p.len();
				own += o;
			}
			if upto > plain.len() {
				continue;
			}
			let is_space = |c: char| c == SPACE || c.is_whitespace();
			let space = if plain.starts_with(SPACE) { "▁" } else { "" };
			all.push(match plain.chars().all(|c| c == SPACE) {
				true => std::mem::take(&mut plain),
				false => space.to_string() + own.trim_matches(is_space),
			});
			(upto, own) = (0, String::new());
			plain.clear();
		}
		all
	}

	/// The tokens of a text as texts, which together are the normalized text.
	fn tokens(&self, text: &str) -> Vec<String> {
		let mut all: Vec<String> = Vec::new();
		let mut bytes: Vec<u8> = Vec::new();
		for id in self.encode(text) {
			if let Some(&b) = self.of_byte.get(&id) {
				bytes.push(b);
				if let Ok(s) = std::str::from_utf8(&bytes) {
					all.push(s.to_string());
					bytes.clear();
				}
				continue;
			}
			all.push(self.vocab[id as usize].clone());
		}
		all
	}

	/// The tokens of a text; what looks like a special token in it is text.
	pub fn encode(&self, text: &str) -> Vec<u32> {
		let s = self.normalize(text);
		let mut ids: Vec<u32> = Vec::with_capacity(s.len());
		let mut buf = [0; 4];
		for c in s.chars() {
			let c = &*c.encode_utf8(&mut buf);
			match self.ids.get(c) {
				Some(&id) => ids.push(id),
				None => ids.extend(c.bytes().map(|b| self.bytes[b as usize])),
			}
		}
		self.merge(ids)
	}

	/// Merges two neighbors at a time: those of the lowest rank, of equal ones the first.
	fn merge(&self, mut ids: Vec<u32>) -> Vec<u32> {
		const NONE: usize = usize::MAX;
		let n = ids.len();
		let mut next: Vec<usize> = (1..=n).map(|i| if i < n { i } else { NONE }).collect();
		let mut last: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
		let mut gone = vec![false; n];
		let mut heap = BinaryHeap::new();
		let of = |ids: &[u32], a: usize, b: usize| {
			let m = self.merges.get(&(ids[a], ids[b]));
			m.map(|&(rank, to)| Reverse((rank, a, to, ids[a], ids[b])))
		};
		heap.extend((1..n).filter_map(|b| of(&ids, b - 1, b)));
		while let Some(Reverse((_, a, to, x, y))) = heap.pop() {
			let b = next[a];
			// (one of the two may have become another since)
			if gone[a] || b == NONE || (ids[a], ids[b]) != (x, y) {
				continue;
			}
			(ids[a], gone[b], next[a]) = (to, true, next[b]);
			if next[a] != NONE {
				last[next[a]] = a;
				heap.extend(of(&ids, a, next[a]));
			}
			if last[a] != NONE {
				heap.extend(of(&ids, last[a], a));
			}
		}
		let left = ids.iter().zip(gone).filter(|(_, g)| !g);
		left.map(|(&id, _)| id).collect()
	}

	/// The text of tokens without the space before the first word; special ones are left out.
	pub fn decode(&self, ids: &[u32]) -> String {
		let mut b: Vec<u8> = Vec::new();
		for id in ids.iter().filter(|id| !self.special.contains(id)) {
			match (self.of_byte.get(id), self.vocab.get(*id as usize)) {
				(Some(&v), _) => b.push(v),
				(_, Some(t)) => b.extend(t.replace(SPACE, " ").bytes()),
				_ => {}
			}
		}
		let s = String::from_utf8_lossy(&b);
		s.strip_prefix(' ').unwrap_or(&s).to_string()
	}

	/// The token for what the vocabulary does not have.
	pub fn unknown(&self) -> u32 {
		self.unknown
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A vocabulary of the bytes, `▁`, some letters and what `merges` makes of them.
	fn small(normalizer: &str, letters: &str, merges: &[[&str; 2]]) -> Pieces {
		let mut v = vec!["<unk>".to_string(), "<|end|>".into()];
		v.extend((0..256).map(|b| format!("<0x{b:02X}>")));
		v.push(SPACE.to_string());
		v.extend(letters.chars().map(String::from));
		v.extend(merges.iter().map(|m| m.concat()));
		let q = |s: &str| format!("{s:?}");
		let vocab: Vec<String> = (0..)
			.zip(&v)
			.map(|(i, v): (u32, _)| format!("{}:{i}", q(v)))
			.collect();
		let merges: Vec<String> = merges
			.iter()
			.map(|[a, b]| format!("[{},{}]", q(a), q(b)))
			.collect();
		let j = format!(
			r#"{{"normalizer":{normalizer},"added_tokens":[{{"id":1,"content":"<|end|>","special":true}}],
			"model":{{"type":"BPE","vocab":{{{}}},"merges":[{}]}}}}"#,
			vocab.join(","),
			merges.join(",")
		);
		Pieces::parse(&j).unwrap()
	}

	const PLAIN: &str = r#"{"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},
		{"type":"Replace","pattern":{"String":" "},"content":"▁"}]}"#;

	#[test]
	fn merges_go_by_rank() {
		let p = small(
			PLAIN,
			"abc",
			&[["b", "c"], ["a", "b"], ["▁", "a"], ["▁a", "bc"], ["a", "a"]],
		);
		let of = |s: &str| {
			let ids = p.encode(s);
			let all: Vec<&str> = ids.iter().map(|&i| &*p.vocab[i as usize]).collect();
			all.join("|")
		};
		assert_eq!(of("abc ab"), "▁abc|▁|ab");
		assert_eq!(of("aaa"), "▁a|aa");
		assert_eq!(of("aé"), "▁a|<0xC3>|<0xA9>");
		assert_eq!(of(""), "");
		for s in ["abc ab", "aé c", "ü"] {
			assert_eq!(p.decode(&p.encode(s)), s);
		}
		assert_eq!(p.decode(&[1, p.id("▁a").unwrap(), 1]), "a");
	}

	/// A table with the entries `all` as a trie: a node's children lie at its base xor the letter.
	fn table(all: &[(&str, &str)]) -> Table {
		let mut text = Vec::new();
		// (a base for each node, 256 apart, so that no two get in each other's way)
		let mut nodes: Vec<Vec<u8>> = vec![Vec::new()];
		for (from, _) in all {
			for n in 1..=from.len() {
				let node = from.as_bytes()[..n].to_vec();
				if !nodes.contains(&node) {
					nodes.push(node);
				}
			}
		}
		let base = |i: usize| 256 * (i + 1);
		let mut trie = vec![0u32; base(nodes.len())];
		trie[0] = (base(0) as u32) << 10;
		for (i, node) in nodes.iter().enumerate().skip(1) {
			let (&c, above) = node.split_last().unwrap();
			let above = nodes.iter().position(|n| n == above).unwrap();
			let at = base(above) ^ c as usize;
			let to = all.iter().find(|a| a.0.as_bytes() == node);
			trie[at] = ((at ^ base(i)) as u32) << 10 | (to.is_some() as u32) << 8 | c as u32;
			if let Some((_, to)) = to {
				trie[base(i)] = 1 << 31 | text.len() as u32;
				text.extend(to.bytes().chain([0]));
			}
		}
		Table { trie, text }
	}

	#[test]
	fn words_keep_the_characters_of_the_text() {
		let mut p = small(PLAIN, "あ株,.()1", &[["あ", "株"], [".", "."]]);
		let t = table(&[
			("，", ","),
			("…", "..."),
			("㈱", "(株)"),
			("１", "1"),
			("か\u{3099}", "が"),
			("\u{3000}", " "),
			("\n", " "),
			("\u{feff}", ""),
		]);
		p.steps.insert(0, Step::Table(t));
		let of = |s: &str| p.split(s).join("|");
		assert_eq!(p.normalize("あ，㈱"), "▁あ,(株)");
		// the table's forms are not the text's, and a character of several tokens is one
		assert_eq!(of("あ株，１あ…"), "▁|あ株|，|１|あ|…");
		assert_eq!(of("あ㈱あ"), "▁|あ|㈱|あ");
		// one that the vocabulary lacks, and one of two characters
		assert_eq!(of("鷗か\u{3099}あ"), "▁|鷗|か\u{3099}|あ");
		// spaces of any kind are spaces, and what is nothing is nothing
		assert_eq!(of("\u{feff}あ\u{3000}あ\nあ"), "▁|あ|▁|あ|▁|あ");
		assert_eq!(of(""), "");
		assert_eq!(of("\u{feff}"), "");
	}

	#[test]
	fn a_pattern_and_strip() {
		let n = r#"{"type":"Sequence","normalizers":[
			{"type":"Replace","pattern":{"Regex":"[[\\p{P}]&&[^.]]|\\.(?!\\p{Nd})|(?<!\\p{Nd})\\."},"content":""},
			{"type":"Strip","strip_left":true,"strip_right":true}]}"#;
		let p = small(n, "a", &[]);
		assert_eq!(p.normalize(" \"a, 3.5. \u{bf}b?\" "), "a 3.5 b");
	}

	#[test]
	fn the_longest_entry_of_a_table_wins() {
		// a trie of "a" -> "1", "ab" -> "2" by hand: a node's children lie at its base xor the letter
		let mut trie = vec![0u32; 1024];
		let unit =
			|base_xor: u32, leaf: bool, c: u8| base_xor << 10 | (leaf as u32) << 8 | c as u32;
		trie[0] = 256 << 10;
		let a = 256 ^ b'a' as usize;
		trie[a] = unit((a ^ 512) as u32, true, b'a');
		trie[512] = 1 << 31;
		let b = 512 ^ b'b' as usize;
		trie[b] = unit((b ^ 768) as u32, true, b'b');
		trie[768] = 1 << 31 | 2;
		let t = Table {
			trie,
			text: b"1\x002\0".to_vec(),
		};
		assert_eq!(t.apply("abaéb"), "21éb");
	}
}
