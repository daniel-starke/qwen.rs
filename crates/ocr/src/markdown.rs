//! A page's regions as Markdown, much as the makers' SDK writes them: titles with `#`, formulas in `$$` with
//! their numbers as tags, tables in HTML, and a comment where a picture is, with the text in it behind that.

use std::collections::{HashMap, HashSet};

use crate::job::Reply;
use crate::regions::{self, Class, Region, Use};

/// A region and what it says.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
	pub region: Region,
	pub text: String,
}

/// What a part is written as.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
	Text,
	Formula,
	Number,
	Other,
}

/// The parts of a job's pages, given with their width and height, without running titles and footers: what another
/// page has in the same place too, but for its numbers, and titles that stand in the text as well. Of the others at
/// the top, one that stands where the text of the other pages begins or that has a section's number is a title
/// itself.
pub fn settled(pages: Vec<([usize; 2], Vec<Part>)>) -> Vec<Vec<Part>> {
	let regions = |p: &([usize; 2], Vec<Part>)| p.1.iter().map(|p| p.region).collect();
	let regions: Vec<Vec<Region>> = pages.iter().map(regions).collect();
	let some: Vec<_> = pages
		.iter()
		.zip(&regions)
		.map(|(p, r)| (p.0, &r[..]))
		.collect();
	let starts = regions::starts(&some);
	let name = |p: &Part| {
		let letters: String = p.text.chars().filter(|c| c.is_alphabetic()).collect();
		// (a chapter's number has none)
		let bare = letters.is_empty();
		if bare {
			p.text.trim().into()
		} else {
			letters
		}
	};
	let mut seen: HashMap<(Class, String), usize> = HashMap::new();
	let mut titles = HashSet::new();
	for (_, parts) in &pages {
		let edge = parts.iter().filter(|p| p.region.class.how().edge());
		let own: HashSet<_> = edge.map(|p| (p.region.class, name(p))).collect();
		own.into_iter()
			.for_each(|t| *seen.entry(t).or_default() += 1);
		let title = |c: Class| matches!(c, Class::DocTitle | Class::ParagraphTitle);
		titles.extend(parts.iter().filter(|p| title(p.region.class)).map(name));
	}
	let once = |p: &Part| seen[&(p.region.class, name(p))] == 1;
	let title = |p: &Part, height: usize, start: Option<f32>| {
		let [_, top, _, bottom] = p.region.area;
		let middle = (top + bottom) as f32 / 2.0;
		let within = start.is_some_and(|s| middle >= s * height as f32);
		!titles.contains(&name(p)) && (within || sectioned(p.text.trim()))
	};
	let mut out = Vec::with_capacity(pages.len());
	for ((size, mut parts), start) in pages.into_iter().zip(starts) {
		parts.retain_mut(|p| {
			let stays = match p.region.class.how() {
				Use::Header if once(p) && title(p, size[1], start) => Class::ParagraphTitle,
				Use::Footer if once(p) => Class::Footnote,
				Use::Header | Use::Footer => return false,
				_ => return true,
			};
			p.region.class = stays;
			true
		});
		out.push(parts);
	}
	out
}

/// Whether a line begins with a section's number of two parts at least, such as `A.6` or `2.1.`.
fn sectioned(t: &str) -> bool {
	let Some((n, rest)) = t
		.trim_start_matches(['#', ' '])
		.split_once(char::is_whitespace)
	else {
		return false;
	};
	let mut parts = n.strip_suffix('.').unwrap_or(n).split('.');
	let number = |p: &str| (1..=3).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit());
	let letter = |p: &str| p.len() == 1 && p.bytes().all(|b| b.is_ascii_uppercase());
	let first = parts.next().is_some_and(|p| number(p) || letter(p));
	let more: Vec<&str> = parts.collect();
	let named = rest.trim_start().starts_with(char::is_alphabetic);
	first && !more.is_empty() && more.into_iter().all(number) && named
}

/// The number that is printed on a page, by the surest of its parts that are one.
pub fn printed(parts: &[Part]) -> Option<String> {
	let mut some: Vec<&Part> = parts
		.iter()
		.filter(|p| p.region.class.how() == Use::Number)
		.collect();
	some.sort_by(|a, b| b.region.score.total_cmp(&a.region.score));
	some.iter().find_map(|p| page_number(&p.text))
}

/// The page number in `- 12 -`, `Page 12 of 40`, `iv` or `A-3`.
fn page_number(t: &str) -> Option<String> {
	let t = bare(t.trim());
	let t = match t.split_once(char::is_whitespace) {
		Some((word, n)) if ["page", "p.", "seite", "s."].contains(&&*word.to_lowercase()) => n,
		_ => t,
	};
	let t = [" of ", " von ", "/"]
		.iter()
		.find_map(|m| t.split_once(m))
		.map_or(t, |t| t.0);
	let t = t.trim_matches(|c: char| !c.is_alphanumeric());
	let roman = |set: &str| !t.is_empty() && t.chars().all(|c| set.contains(c));
	let is = t.contains(|c: char| c.is_numeric()) || roman("ivxlcdm") || roman("IVXLCDM");
	let plain = t
		.chars()
		.all(|c| c.is_alphanumeric() || matches!(c, '.' | '-' | ':'));
	// (`--` would end the comment that it goes into)
	(is && plain && t.chars().count() <= 10 && !t.contains("--")).then(|| t.to_string())
}

/// The texts of a job's images as one. With `numbers`, those of the images, a comment before each text says the
/// image's number and the one that is printed on it, also where there is no text.
pub fn document(all: &[Result<Reply, String>], numbers: Option<&[usize]>) -> String {
	let Some(numbers) = numbers else {
		let some = all.iter().flatten().map(|r| r.text.clone());
		return joined(&some.collect::<Vec<_>>());
	};
	let one = |(n, r): (&usize, &Result<Reply, String>)| {
		let Ok(r) = r else {
			return format!("<!-- page {n}, not read -->");
		};
		let printed = r.printed.as_ref();
		let printed = printed.map_or(String::new(), |p| format!(", printed {p}"));
		format!("<!-- page {n}{printed} -->\n\n{}", r.text)
			.trim_end()
			.to_string()
	};
	joined(&numbers.iter().zip(all).map(one).collect::<Vec<_>>())
}

/// The parts of page `page` (from 1 on) in the order they are read.
pub fn page(parts: &[Part], page: usize) -> String {
	let mut all: Vec<(Kind, String)> = Vec::new();
	for p in parts {
		let c = p.region.class;
		let text = p.text.trim();
		let one = match c {
			Class::Image | Class::Chart => {
				let [a, b, c2, d] = p.region.area;
				let t = format!("<!-- {} on page {page}: {a},{b} to {c2},{d} -->", c.name());
				all.push((Kind::Other, t));
				// (of a photo the model says a few dots)
				if !text.contains(char::is_alphanumeric) {
					continue;
				}
				(Kind::Other, prose(&spaced(&shortened(text))))
			}
			_ if text.is_empty() || c.how().edge() => continue,
			Class::Table => (Kind::Other, text.to_string()),
			Class::DisplayFormula | Class::InlineFormula => {
				(Kind::Formula, format!("$$\n{}\n$$", bare(text)))
			}
			Class::FormulaNumber => (Kind::Number, bare_number(text).to_string()),
			Class::DocTitle => (Kind::Other, format!("# {}", title(text))),
			Class::ParagraphTitle => (Kind::Other, format!("## {}", title(text))),
			_ => (Kind::Text, prose(&spaced(&shortened(text)))),
		};
		all.push(one);
	}
	let all = hyphens(numbers(all));
	let all: Vec<String> = all.into_iter().map(|a| a.1).collect();
	all.join("\n\n")
}

/// Texts of several pages as one: between them an empty line.
pub fn joined(pages: &[String]) -> String {
	let some = pages.iter().filter(|p| !p.is_empty()).cloned();
	some.collect::<Vec<_>>().join("\n\n")
}

/// The text of a region that was read in pieces: of each, what it says and whether its first line goes on from
/// the last one of the piece before.
pub fn rejoined(pieces: &[(&str, bool)]) -> String {
	let mut out = String::new();
	for &(t, goes_on) in pieces {
		let t = t.trim();
		if out.is_empty() || t.is_empty() {
			out += t;
			continue;
		}
		let block = |t: &str| t.contains("```") || t.contains("$$") || point(t).is_some();
		if !goes_on || block(t) || out.ends_with("```") || out.ends_with("$$") {
			out.push('\n');
		} else if parted(&out) && goes_on_small(t) {
			out.pop();
		} else if !(out.ends_with(together) && t.starts_with(together)) {
			out.push(' ');
		}
		out += t;
	}
	out
}

/// Whether a text ends within a word.
fn parted(t: &str) -> bool {
	let word = |t: &str| t.ends_with(|c: char| c.is_ascii_alphabetic());
	t.strip_suffix('-').is_some_and(word)
}

fn goes_on_small(t: &str) -> bool {
	t.starts_with(|c: char| c.is_ascii_lowercase())
}

/// Whether `c` is of a script without spaces between words: Chinese, Japanese and their marks.
fn together(c: char) -> bool {
	matches!(c, '\u{3000}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{ff00}'..='\u{ff60}')
}

/// What is behind the mark of a list's point.
fn point(l: &str) -> Option<&str> {
	["·", "•", "* "].iter().find_map(|m| l.strip_prefix(m))
}

/// A formula without the marks around it.
fn bare(t: &str) -> &str {
	let marks = [("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")];
	for (a, b) in marks {
		if let Some(t) = t.strip_prefix(a).and_then(|t| t.strip_suffix(b)) {
			return t.trim();
		}
	}
	t
}

/// `(2.1)` as `2.1`.
fn bare_number(t: &str) -> &str {
	let t = bare(t);
	let ends = [('(', ')'), ('（', '）')];
	let of = |&(a, b): &(char, char)| t.strip_prefix(a)?.strip_suffix(b);
	ends.iter().find_map(of).unwrap_or(t).trim()
}

/// A title in one line, without a mark of its own.
fn title(t: &str) -> String {
	let t = t.trim_start_matches('#').trim_start();
	let t = t.strip_prefix("- ").or(t.strip_prefix("* ")).unwrap_or(t);
	t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Lines of dots and the like at three of them.
fn shortened(t: &str) -> String {
	let mut out = String::with_capacity(t.len());
	let (mut last, mut run) = ('\0', 0);
	for c in t.chars() {
		run = if c == last { run + 1 } else { 1 };
		last = c;
		if run <= 3 || !matches!(c, '.' | '·' | '_') {
			out.push(c);
		}
	}
	out
}

/// `$ x $` as `$x$`, apart from the words beside it.
fn spaced(t: &str) -> String {
	let parts: Vec<&str> = t.split('$').collect();
	// (an odd one is no formula, nor is `$$`, and code is code)
	if parts.len().is_multiple_of(2) || t.contains("$$") || t.contains("```") || t.contains("\\$") {
		return t.to_string();
	}
	// (nor are two sums of money: `$5.4B and $1.5B`)
	let digit = |t: &str| t.starts_with(|c: char| c.is_ascii_digit());
	if (1..parts.len())
		.step_by(2)
		.any(|i| digit(parts[i]) && digit(parts[i + 1]))
	{
		return t.to_string();
	}
	let mut out = String::with_capacity(t.len() + 8);
	for (i, p) in parts.iter().enumerate() {
		if i % 2 == 1 {
			out += &format!("${}$", p.trim());
			let next = parts[i + 1].chars().next();
			if next.is_some_and(char::is_alphanumeric) {
				out.push(' ');
			}
			continue;
		}
		out += p;
		let more = i + 1 < parts.len();
		if more && p.chars().last().is_some_and(char::is_alphanumeric) {
			out.push(' ');
		}
	}
	out
}

/// Running text: a point of a list has Markdown's mark, lines are paragraphs.
fn prose(t: &str) -> String {
	if t.contains("```") {
		// (a block that the region cuts off is closed)
		let open = !t.matches("```").count().is_multiple_of(2);
		return if open { format!("{t}\n```") } else { t.into() };
	}
	let mut lines: Vec<String> = Vec::new();
	for l in t.lines().map(str::trim).filter(|l| !l.is_empty()) {
		lines.push(match point(l) {
			Some(l) => format!("- {}", l.trim_start()),
			None => apart(l),
		});
	}
	lines.join("\n\n")
}

/// `1.Text` as `1. Text`, but `1.2` as it is.
fn apart(l: &str) -> String {
	let n = l.bytes().take_while(u8::is_ascii_digit).count();
	let mut rest = l[n..].chars();
	let sep = rest.next();
	let next = rest.next();
	let word = next.is_some_and(|c| c.is_alphabetic());
	match sep {
		Some(s @ ('.' | ')')) if (1..=3).contains(&n) && word => {
			format!("{}{s} {}", &l[..n], rest_of(l, n + s.len_utf8()))
		}
		_ => l.to_string(),
	}
}

fn rest_of(l: &str, at: usize) -> &str {
	&l[at..]
}

/// A formula's number goes into it, be it before or behind it; one without a formula stays as text.
fn numbers(all: Vec<(Kind, String)>) -> Vec<(Kind, String)> {
	let mut out: Vec<(Kind, String)> = Vec::new();
	let mut tagged = false;
	let mut held: Option<String> = None;
	let tag = |f: &str, n: &str| format!("{} \\tag{{{n}}}\n$$", f.trim_end_matches("\n$$"));
	for (kind, t) in all {
		match kind {
			Kind::Number => {
				let free = out.last().is_some_and(|l| l.0 == Kind::Formula) && !tagged;
				match out.last_mut().filter(|_| free) {
					Some(l) => (l.1, tagged) = (tag(&l.1, &t), true),
					None => out.extend(held.replace(t).map(|n| (Kind::Text, format!("({n})")))),
				}
			}
			Kind::Formula => {
				tagged = held.is_some();
				let t = match held.take() {
					Some(n) => tag(&t, &n),
					None => t,
				};
				out.push((kind, t));
			}
			_ => {
				out.extend(held.take().map(|n| (Kind::Text, format!("({n})"))));
				out.push((kind, t));
			}
		}
	}
	out.extend(held.map(|n| (Kind::Text, format!("({n})"))));
	out
}

/// A word that is parted at the end of a text goes on in the next text of the page.
fn hyphens(all: Vec<(Kind, String)>) -> Vec<(Kind, String)> {
	let mut out: Vec<(Kind, String)> = Vec::new();
	let mut open: Option<usize> = None;
	for (kind, t) in all {
		if kind != Kind::Text {
			out.push((kind, t));
			continue;
		}
		let parted = parted(&t);
		match open.filter(|_| goes_on_small(&t)) {
			Some(i) => {
				let first: &mut String = &mut out[i].1;
				first.pop();
				first.push_str(&t);
				open = parted.then_some(i);
			}
			None => {
				out.push((kind, t));
				open = parted.then_some(out.len() - 1);
			}
		}
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	fn part(class: Class, text: &str) -> Part {
		Part {
			region: Region {
				class,
				score: 1.0,
				area: [1, 2, 30, 40],
			},
			text: text.into(),
		}
	}

	#[test]
	fn a_page_with_everything() {
		use Class::*;
		let all = [
			part(DocTitle, "# A\ntitle"),
			part(ParagraphTitle, "1 Intro"),
			part(Text, "The multi-"),
			part(Image, ""),
			part(Chart, "10 20"),
			part(Chart, "..."),
			part(Text, "modal part of $ x $and\n•one\n1.Two\n7.4.1 three"),
			part(DisplayFormula, "$$ a = b $$"),
			part(FormulaNumber, "(2.1)"),
			part(FormulaNumber, "（3）"),
			part(DisplayFormula, "\\[c\\]"),
			part(Table, "<table><tr><td>1</td></tr></table>"),
			part(Text, " "),
			part(FormulaNumber, "(4)"),
		];
		let want = "# A title\n\n## 1 Intro\n\nThe multimodal part of $x$ and\n\n- one\n\n1. Two\n\n7.4.1 three\n\n\
			<!-- image on page 3: 1,2 to 30,40 -->\n\n<!-- chart on page 3: 1,2 to 30,40 -->\n\n10 20\n\n<!-- chart on page 3: 1,2 to 30,40 -->\n\n$$\na = b \\tag{2.1}\n$$\n\n$$\nc \\tag{3}\n$$\n\n\
			<table><tr><td>1</td></tr></table>\n\n(4)";
		assert_eq!(page(&all, 3), want);
	}

	#[test]
	fn a_title_is_told_from_a_running_title() {
		let mut head = part(Class::Header, "A.6 Chart QA");
		head.region.area = [295, 203, 490, 235];
		let mut text = part(Class::Text, "It is.");
		text.region.area = [295, 300, 490, 330];
		// (pages whose text begins at `top`)
		let of = |n: usize, top: usize, t: &str| {
			let mut other = text.clone();
			other.region.area = [295, top, 490, top + 30];
			let mut head = head.clone();
			head.text = t.into();
			let mut all = vec![([1700, 2200], vec![other]); n];
			all.push(([1700, 2200], vec![head, text.clone()]));
			page(&settled(all)[n], 1)
		};
		assert_eq!(of(4, 200, "Chart QA"), "## Chart QA\n\nIt is.");
		assert_eq!(of(4, 260, "Chart QA"), "It is.");
		assert_eq!(of(4, 260, "A.6 Chart QA"), "## A.6 Chart QA\n\nIt is.");
		assert_eq!(of(0, 0, "A.6 Chart QA"), "## A.6 Chart QA\n\nIt is.");
		assert_eq!(of(0, 0, "Chart QA"), "It is.");
		// (two pages have it)
		let two = vec![([1700, 2200], vec![head.clone(), text.clone()]); 2];
		assert_eq!(page(&settled(two)[1], 1), "It is.");
		// (it runs above its own section; and the numbers of two chapters)
		let section = part(Class::ParagraphTitle, "A.6 Chart QA");
		let own = settled(vec![([1700, 2200], vec![head.clone(), section])]);
		assert_eq!(page(&own[0], 1), "## A.6 Chart QA");
		let mut all = vec![([1700, 2200], vec![text.clone()]); 4];
		for n in ["1", "2"] {
			let mut head = head.clone();
			(head.text, head.region.area) = (n.into(), [295, 400, 490, 430]);
			all.push(([1700, 2200], vec![head]));
		}
		let all = settled(all);
		assert_eq!(
			(page(&all[4], 1), page(&all[5], 1)),
			("## 1".into(), "## 2".into())
		);
		for t in ["2.1. The method", "10.2.3 Results"] {
			assert!(sectioned(t), "{t}");
		}
		for t in [
			"34 CHAPTER 3",
			"2 Methods",
			"v1.2 of it",
			"12.5 % more",
			"A.6",
			"arXiv 1.2",
		] {
			assert!(!sectioned(t), "{t}");
		}
	}

	#[test]
	fn a_footer_that_stands_on_one_page_is_a_note() {
		let foot = |t: &str| {
			(
				[1700, 2200],
				vec![part(Class::Text, "a"), part(Class::Footer, t)],
			)
		};
		let all = settled(vec![
			foot("ACME 1 of 3"),
			foot("2. see b.org"),
			foot("ACME 2 of 3"),
		]);
		let all: Vec<String> = all.iter().map(|p| page(p, 1)).collect();
		assert_eq!(all, ["a", "a\n\n2. see b.org", "a"]);
	}

	#[test]
	fn printed_page_numbers() {
		for (t, want) in [
			("32", Some("32")),
			("- 12 -", Some("12")),
			("$ 7 $", Some("7")),
			("Page 3 of 10", Some("3")),
			("Seite 4 von 9", Some("4")),
			("5/12", Some("5")),
			("xiv", Some("xiv")),
			("A-3", Some("A-3")),
			("S. 12", Some("12")),
			("1--2", None),
			("Preprint", None),
			("1 Introduction", None),
			("...", None),
		] {
			assert_eq!(page_number(t).as_deref(), want, "{t}");
		}
		let mut all = [
			part(Class::Number, "7"),
			part(Class::Number, "8"),
			part(Class::Text, "9"),
		];
		all[0].region.score = 0.5;
		assert_eq!(printed(&all).as_deref(), Some("8"));
		assert_eq!(page(&all, 1), "9");
	}

	#[test]
	fn a_document_says_its_pages() {
		let of = |text: &str, printed: Option<&str>| {
			Ok(Reply {
				text: text.into(),
				tokens: 1,
				end: crate::job::End::Done,
				printed: printed.map(String::from),
			})
		};
		let all = [
			of("a", Some("iv")),
			Err("no".into()),
			of("", None),
			of("b", None),
		];
		assert_eq!(document(&all, None), "a\n\nb");
		assert_eq!(
			document(&all, Some(&[12, 13, 14, 20])),
			"<!-- page 12, printed iv -->\n\na\n\n<!-- page 13, not read -->\n\n<!-- page 14 -->\n\n<!-- page 20 -->\n\nb"
		);
	}

	#[test]
	fn pieces_make_one_text() {
		let all = [
			("A. God-", false),
			("bole, B. C", true),
			("New", false),
			("line.", true),
		];
		assert_eq!(rejoined(&all), "A. Godbole, B. C\nNew line.");
		assert_eq!(rejoined(&[("一二，", false), ("三", true)]), "一二，三");
		assert_eq!(
			rejoined(&[("one", false), ("", true), ("• two", true)]),
			"one\n• two"
		);
	}

	#[test]
	fn text_stays_what_it_is() {
		assert_eq!(shortened("a.......b __ ...."), "a...b __ ...");
		assert_eq!(spaced("costs 5$ or 6$ or 7$"), "costs 5$ or 6$ or 7$");
		let money = "Netflix: $5.4B - FOX: $1.5B, a loss of -$3.1B or $608M";
		assert_eq!(spaced(money), money);
		assert_eq!(spaced("of $ 2x $and"), "of $2x$ and");
		assert_eq!(prose("```c\na\n b"), "```c\na\n b\n```");
		assert_eq!(
			(apart("3.14"), apart("e.g. so")),
			("3.14".into(), "e.g. so".into())
		);
		// (a dash is no parted word)
		let all = [part(Class::Text, "from 1 -"), part(Class::Text, "to")];
		assert_eq!(page(&all, 1), "from 1 -\n\nto");
		assert_eq!(joined(&["a".into(), String::new(), "b".into()]), "a\n\nb");
	}
}
