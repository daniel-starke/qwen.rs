//! From what the layout model finds to the parts of a page that are read: overlapping regions are merged, as
//! the makers' SDK does it, and each one's class says how it is read.

use std::path::Path;

use cardbuild::st::{parse_json, Json};
use imgio::Image;

use crate::prompt::Task;

/// Pixels of a side of the page that the layout model takes.
pub const SIDE: usize = 800;
/// How sure the model must be of a region, and of one where it is sure of none.
pub const SURE: f32 = 0.3;
pub const WEAK: f32 = 0.05;

/// Whether `dir` is a checkpoint of the layout model, PP-DocLayoutV3.
pub fn is_checkpoint(dir: &Path) -> bool {
	let text = std::fs::read(dir.join("config.json"));
	let json = text.ok().and_then(|t| parse_json(&t).ok());
	json.is_some_and(|j| j.get("model_type").and_then(Json::str) == Some("pp_doclayout_v3"))
}

/// The classes of the layout model, by their numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Class {
	Abstract,
	Algorithm,
	AsideText,
	Chart,
	Content,
	DisplayFormula,
	DocTitle,
	FigureTitle,
	Footer,
	FooterImage,
	Footnote,
	FormulaNumber,
	Header,
	HeaderImage,
	Image,
	InlineFormula,
	Number,
	ParagraphTitle,
	Reference,
	ReferenceContent,
	Seal,
	Table,
	Text,
	VerticalText,
	VisionFootnote,
}

/// What becomes of a region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Use {
	Read(Task),
	/// a picture: its place is kept, and the text in it is read
	Picture,
	/// a running title, or a title that the model takes for one: the other pages tell ([`starts`])
	Header,
	/// a running line at the foot, or a note that the model takes for one: the other pages tell
	Footer,
	/// a page's printed number
	Number,
	/// not part of the text, such as notes in the margin
	Leave,
}

impl Use {
	/// Whether it stands around the text of a page.
	pub fn edge(&self) -> bool {
		matches!(self, Use::Header | Use::Footer | Use::Number | Use::Leave)
	}
}

impl Class {
	const ALL: [(Class, &'static str); 25] = {
		use Class::*;
		[
			(Abstract, "abstract"),
			(Algorithm, "algorithm"),
			(AsideText, "aside_text"),
			(Chart, "chart"),
			(Content, "content"),
			(DisplayFormula, "display_formula"),
			(DocTitle, "doc_title"),
			(FigureTitle, "figure_title"),
			(Footer, "footer"),
			(FooterImage, "footer_image"),
			(Footnote, "footnote"),
			(FormulaNumber, "formula_number"),
			(Header, "header"),
			(HeaderImage, "header_image"),
			(Image, "image"),
			(InlineFormula, "inline_formula"),
			(Number, "number"),
			(ParagraphTitle, "paragraph_title"),
			(Reference, "reference"),
			(ReferenceContent, "reference_content"),
			(Seal, "seal"),
			(Table, "table"),
			(Text, "text"),
			(VerticalText, "vertical_text"),
			(VisionFootnote, "vision_footnote"),
		]
	};

	pub fn of(number: usize) -> Option<Class> {
		Class::ALL.get(number).map(|c| c.0)
	}

	pub fn name(self) -> &'static str {
		Class::ALL[self as usize].1
	}

	/// How a region of it is read.
	pub fn how(self) -> Use {
		use Class::*;
		match self {
			Table => Use::Read(Task::Table),
			DisplayFormula | InlineFormula => Use::Read(Task::Formula),
			Chart | Image => Use::Picture,
			Header => Use::Header,
			Number => Use::Number,
			Footer => Use::Footer,
			AsideText | Reference | FooterImage | HeaderImage => Use::Leave,
			// (footnotes too, which the SDK leaves out: they are text of the page)
			_ => Use::Read(Task::Text),
		}
	}

	/// Whether a tall region of it may be read in several pieces: running text, whose lines are one like the
	/// other.
	pub fn runs(self) -> bool {
		use Class::*;
		matches!(self, Abstract | Text | Footnote | ReferenceContent)
	}
}

/// A region as the layout model finds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
	pub class: usize,
	pub score: f32,
	/// left, top, right, bottom, by the page's width and height
	pub area: [f32; 4],
	/// the smaller, the earlier it is read; among those that are not sure only their place between these counts
	pub order: f32,
}

/// A region of a page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Region {
	pub class: Class,
	pub score: f32,
	/// left, top, right, bottom in pixels
	pub area: [usize; 4],
}

/// A part of a text: its first and last row of pixels, and whether its first line goes on from the last one of
/// the part above, in the same paragraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
	pub top: usize,
	pub bottom: usize,
	pub goes_on: bool,
}

/// A line of a text: its rows of pixels, how far it goes to the left and to the right, and the rows of its
/// last sign.
#[derive(Debug, Clone, Copy)]
struct Line {
	top: usize,
	bottom: usize,
	left: usize,
	right: usize,
	sign: [usize; 2],
}

/// As bright as pixels may differ in a row of nothing, and as they must for ink.
const SAME: u8 = 32;
pub(crate) const INK: u8 = 64;

/// How bright a pixel is.
pub(crate) fn light(p: &[u8]) -> u8 {
	((p[0] as u32 + 2 * p[1] as u32 + p[2] as u32) / 4) as u8
}

/// The lines of the text `img`: the rows of pixels between those that are nothing but background.
fn lines(img: &Image) -> Vec<Line> {
	let rows: Vec<Vec<u8>> = img
		.rgb
		.chunks_exact(img.width * 3)
		.map(|r| r.chunks_exact(3).map(light).collect())
		.collect();
	let ends = |r: &[u8]| {
		let ends = (u8::MAX, u8::MIN);
		r.iter().fold(ends, |e, &v| (e.0.min(v), e.1.max(v)))
	};
	let mut ground: Vec<u8> = rows
		.iter()
		.map(|r| ends(r))
		.filter(|e| e.1 - e.0 <= SAME)
		.map(|e| e.1)
		.collect();
	if ground.is_empty() {
		return Vec::new();
	}
	ground.sort_unstable();
	let ground = ground[ground.len() / 2];
	let ink = |v: &u8| v.abs_diff(ground) > INK;
	let mut all: Vec<Line> = Vec::new();
	let mut open = false;
	for (y, r) in rows.iter().enumerate() {
		let (dark, bright) = ends(r);
		let empty = dark.abs_diff(ground).max(bright.abs_diff(ground)) <= SAME;
		if !empty {
			if !open {
				all.push(Line {
					top: y,
					bottom: y,
					left: img.width,
					right: 0,
					sign: [y, y],
				});
			}
			if let Some(l) = all.last_mut() {
				let left = r.iter().position(ink).unwrap_or(img.width);
				let right = r.iter().rposition(ink).unwrap_or(0);
				(l.bottom, l.left, l.right) = (y, l.left.min(left), l.right.max(right));
			}
		}
		open = !empty;
	}
	for l in &mut all {
		let is = |x: usize, y: &usize| ink(&rows[*y][x]);
		let column = |x: usize| (l.top..=l.bottom).filter(|y| is(x, y)).collect::<Vec<_>>();
		let sign = (0..=l.right)
			.rev()
			.map(column)
			.take_while(|c| !c.is_empty());
		l.sign = sign
			.flatten()
			.fold([l.bottom, l.top], |e, y| [e[0].min(y), e[1].max(y)]);
	}
	all
}

/// The text `img` in pieces of about `size` lines, cut where nothing but background is between two lines. One
/// piece if it is not much longer, or has no such places.
pub fn pieces(img: &Image, size: usize) -> Vec<Piece> {
	let whole = Piece {
		top: 0,
		bottom: img.height,
		goes_on: false,
	};
	let all = lines(img);
	let n = (all.len() + size / 2) / size;
	if n < 2 {
		return vec![whole];
	}
	let mut high: Vec<usize> = all.iter().map(|l| l.bottom + 1 - l.top).collect();
	high.sort_unstable();
	let high = high[high.len() / 2];
	// (the bar of a fraction and what is above and below it are no lines, nor are two that touch)
	let plain = |l: &Line| (3 * high..=8 * high).contains(&(5 * (l.bottom + 1 - l.top)));
	let left = all.iter().map(|l| l.left).min().unwrap_or(0);
	let right = all.iter().map(|l| l.right).max().unwrap_or(0);
	// (a line that ends early ends its paragraph, one that starts further in begins one)
	let goes_on = |k: usize| all[k - 1].right + 6 * high >= right && all[k].left <= left + high;
	let mut out = vec![whole];
	let mut last = 0;
	for i in 1..n {
		let best = i * all.len() / n;
		let fits = |&k: &usize| {
			k > last && plain(&all[k - 1]) && plain(&all[k]) && all[k].top - all[k - 1].bottom > 2
		};
		let near = (best.saturating_sub(size / 3)..=best + size / 3).filter(|&k| k < all.len());
		// (the end of a paragraph is best, a parted word worst: nobody can say whether its hyphen stays; and
		// the model may drop a comma that nothing comes behind)
		let bad = |&k: &usize| {
			let l = all[k - 1];
			let [top, bottom] = l.sign;
			let low = 2 * (top - l.top) >= high;
			let cost = match goes_on(k) {
				false => 0,
				true if 2 * (bottom + 1 - top) > high => 1,
				true if low => 2,
				true => 3,
			};
			(cost, k.abs_diff(best))
		};
		let Some(k) = near.filter(fits).min_by_key(bad) else {
			continue;
		};
		let at = (all[k - 1].bottom + 1 + all[k].top) / 2;
		if let Some(p) = out.last_mut() {
			p.bottom = at;
		}
		out.push(Piece {
			top: at,
			bottom: img.height,
			goes_on: goes_on(k),
		});
		last = k;
	}
	out
}

/// `img` as the layout model takes it: [`SIDE`] x [`SIDE`] pixels `[..][3]`, each made of 4 x 4 of the image's
/// however much smaller it gets, as OpenCV's cubic filter does.
pub fn page(img: &Image) -> Vec<u8> {
	let cubic = |x: f64| {
		const A: f64 = -0.75;
		let x = x.abs();
		match x {
			_ if x < 1.0 => ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0,
			_ if x < 2.0 => ((x - 5.0) * x + 8.0) * x * A - 4.0 * A,
			_ => 0.0,
		}
	};
	let taps = |n: usize| -> Vec<[(usize, f32); 4]> {
		let of = |i: usize| {
			let at = (i as f64 + 0.5) * n as f64 / SIDE as f64 - 0.5;
			let lo = at.floor();
			std::array::from_fn(|k| {
				let p = lo + k as f64 - 1.0;
				(p.clamp(0.0, n as f64 - 1.0) as usize, cubic(at - p) as f32)
			})
		};
		(0..SIDE).map(of).collect()
	};
	let (rows, cols) = (taps(img.height), taps(img.width));
	let mut out = vec![0u8; SIDE * SIDE * 3];
	for (line, r) in out.chunks_exact_mut(SIDE * 3).zip(&rows) {
		for (to, c) in line.chunks_exact_mut(3).zip(&cols) {
			let mut v = [0f32; 3];
			for &(y, a) in r {
				let mut s = [0f32; 3];
				for &(x, b) in c {
					let p = &img.rgb[(y * img.width + x) * 3..][..3];
					(0..3).for_each(|i| s[i] += b * p[i] as f32);
				}
				(0..3).for_each(|i| v[i] += a * s[i]);
			}
			(0..3).for_each(|i| to[i] = v[i].clamp(0.0, 255.0).round_ties_even() as u8);
		}
	}
	out
}

/// Width times height, and that of what two areas share.
fn size(a: &[f32; 4]) -> f32 {
	(a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0)
}

fn shared(a: &[f32; 4], b: &[f32; 4]) -> [f32; 4] {
	[
		a[0].max(b[0]),
		a[1].max(b[1]),
		a[2].min(b[2]),
		a[3].min(b[3]),
	]
}

/// How much two areas are the same, their last pixels counted.
fn alike(a: &[f32; 4], b: &[f32; 4]) -> f32 {
	let n = |a: &[f32; 4]| (a[2] - a[0] + 1.0).max(0.0) * (a[3] - a[1] + 1.0).max(0.0);
	let both = n(&shared(a, b));
	both / (n(a) + n(b) - both)
}

/// Whether most of `a` is in `b`.
fn within(a: &[f32; 4], b: &[f32; 4]) -> bool {
	size(a) > 0.0 && size(&shared(a, b)) / size(a) >= 0.8
}

/// The regions of a page of `width` x `height` pixels, in the order they are read: of those that are nearly
/// the same the surest, no picture that is all of the page, none that is within another one; and where none of
/// these is but ink, those that the model is less sure of. `found` comes in that order.
pub fn merged(found: &[Found], img: &Image) -> Vec<Region> {
	let (width, height) = (img.width, img.height);
	let (w, h) = (width as f32, height as f32);
	let mut all: Vec<(Class, f32, [f32; 4], usize)> = Vec::new();
	let mut weak = Vec::new();
	for (i, f) in found.iter().enumerate() {
		let [a, b, c, d] = f.area;
		if let Some(class) = Class::of(f.class) {
			let to = if f.score >= SURE { &mut all } else { &mut weak };
			to.push((class, f.score, [a * w, b * h, c * w, d * h], i));
		}
	}
	all.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.3.cmp(&a.3)));
	let mut kept: Vec<(Class, f32, [f32; 4], usize)> = Vec::new();
	for r in all {
		let most = |k: &(Class, f32, [f32; 4], usize)| if k.0 == r.0 { 0.6 } else { 0.98 };
		if kept.iter().all(|k| alike(&k.2, &r.2) < most(k)) {
			kept.push(r);
		}
	}
	if kept.len() > 1 {
		let most = w * h * if width > height { 0.82 } else { 0.93 };
		let page = [0.0, 0.0, w, h];
		let fits = |r: &(Class, f32, [f32; 4], usize)| {
			r.0 != Class::Image || size(&shared(&r.2, &page)) <= most
		};
		if kept.iter().any(fits) {
			kept.retain(fits);
		}
	}
	// a picture that is a part of another one is read with that; else pictures and seals stay wherever they are, and what has a list of references in it gives way to that
	let stays = |c: Class| matches!(c, Class::Image | Class::Seal | Class::Chart);
	let gone = |i: usize| {
		let r = &kept[i];
		let others = || (0..kept.len()).filter(move |&j| j != i).map(|j| &kept[j]);
		let picture = |c: Class| c.how() == Use::Picture;
		let part = picture(r.0)
			&& others().any(|o| {
				picture(o.0) && within(&r.2, &o.2) && (size(&o.2), o.3) > (size(&r.2), r.3)
			});
		let inside = !stays(r.0) && others().any(|o| o.0 != Class::Reference && within(&r.2, &o.2));
		let list = others().any(|o| o.0 == Class::Reference && within(&o.2, &r.2))
			&& !(r.0 == Class::Reference && others().any(|o| within(&r.2, &o.2)));
		part || inside || list
	};
	let mut all: Vec<_> = (0..kept.len())
		.filter(|&i| !gone(i))
		.map(|i| kept[i])
		.collect();
	let whole = |a: &[f32; 4]| {
		let at = |i: usize, most: usize| a[i].clamp(0.0, most as f32) as usize;
		[at(0, width), at(1, height), at(2, width), at(3, height)]
	};
	// (a page without a sure one is read as a whole)
	if all.iter().all(|r| r.0.how().edge()) {
		weak.clear();
	}
	weak.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.3.cmp(&b.3)));
	for mut r in weak {
		// (the box around a list of references is none of its entries)
		let apart = |o: &(Class, f32, [f32; 4], usize)| {
			o.0 == Class::Reference || size(&shared(&o.2, &r.2)) <= 0.2 * size(&o.2).min(size(&r.2))
		};
		// (a sign alone is no text: the box at the end of a proof)
		let (wide, high) = (r.2[2] - r.2[0], r.2[3] - r.2[1]);
		let signs = wide.max(high) >= 1.5 * wide.min(high);
		let read = matches!(r.0.how(), Use::Read(_));
		if read && signs && all.iter().all(apart) && written(img, whole(&r.2)) {
			// (nor is it sure of a title)
			if matches!(r.0, Class::DocTitle | Class::ParagraphTitle) {
				r.0 = Class::Text;
			}
			all.push(r);
		}
	}
	all.sort_by_key(|r| r.3);
	all.iter()
		.map(|r| Region {
			class: r.0,
			score: r.1,
			area: whole(&r.2),
		})
		.filter(|r| r.area[0] < r.area[2] && r.area[1] < r.area[3])
		.collect()
}

/// Whether as much of `area` of `img` is ink as in a text.
fn written(img: &Image, [a, b, c, d]: [usize; 4]) -> bool {
	let row = |y: usize| img.rgb[(y * img.width + a) * 3..(y * img.width + c) * 3].chunks_exact(3);
	let mut many = [0usize; 256];
	(b..d)
		.flat_map(row)
		.for_each(|p| many[light(p) as usize] += 1);
	let n = many.iter().sum::<usize>();
	let mut seen = 0;
	let ground = many.iter().position(|m| {
		seen += m;
		2 * seen > n
	});
	let Some(ground) = ground else {
		return false;
	};
	let ink = |v: &usize| v.abs_diff(ground) > INK as usize;
	let ink: usize = (0..256).filter(ink).map(|v| many[v]).sum();
	100 * ink >= 3 * n
}

/// Pages of one size that tell where their text begins.
const TELL: usize = 4;

/// For each page, given by its size and regions, where the text of the pages of its size begins, by their
/// height: a running title stands above that. A quarter of the pages may begin higher, where a running title
/// was taken for something else. `None` if too few pages tell.
pub fn starts(pages: &[([usize; 2], &[Region])]) -> Vec<Option<f32>> {
	let body = |r: &&Region| !r.class.how().edge();
	let top = |(size, all): &([usize; 2], &[Region])| {
		let top = all.iter().filter(body).map(|r| r.area[1]).min();
		top.map(|t| t as f32 / size[1] as f32)
	};
	let tops: Vec<Option<f32>> = pages.iter().map(top).collect();
	let alike = |a: &[usize; 2], b: &[usize; 2]| (0..2).all(|i| 50 * a[i].abs_diff(b[i]) <= a[i]);
	let of = |(size, _): &([usize; 2], &[Region])| {
		let some = pages.iter().zip(&tops).filter(|(p, _)| alike(size, &p.0));
		let mut some: Vec<f32> = some.filter_map(|(_, t)| *t).collect();
		some.sort_by(f32::total_cmp);
		(some.len() >= TELL).then(|| some[some.len() / 4])
	};
	pages.iter().map(of).collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Lines of ink of these widths, each of 20 rows of pixels with 10 empty ones behind it.
	fn text(widths: &[usize]) -> Image {
		let mut rgb = Vec::new();
		for w in widths {
			for y in 0..30 {
				let ink = |x: usize| y < 20 && (5..5 + w).contains(&x);
				rgb.extend((0..200).flat_map(|x| [if ink(x) { 0u8 } else { 250 }; 3]));
			}
		}
		Image::from_rgb(200, 30 * widths.len(), rgb).unwrap()
	}

	#[test]
	fn a_long_text_is_cut_between_its_lines() {
		let one = |n: usize| pieces(&text(&vec![180; n]), 10);
		assert_eq!(one(14).len(), 1);
		let all = one(20);
		assert_eq!(all.len(), 2);
		assert_eq!((all[0].top, all[1].bottom), (0, 600));
		assert_eq!((all[0].bottom, all[1].top), (295, 295));
		assert!(!all[0].goes_on && all[1].goes_on);
		// (the end of a paragraph is a better place, even if it is not in the middle)
		let mut widths = vec![180; 20];
		widths[7] = 40;
		let all = pieces(&text(&widths), 10);
		assert_eq!((all[1].top, all[1].goes_on), (8 * 30 - 5, false));
	}

	#[test]
	fn less_sure_regions_fill_what_is_left() {
		// (lines of ink on the upper half of 200 x 600 pixels)
		let mut img = text(&[180; 10]);
		img.rgb.resize(200 * 600 * 3, 250);
		img.height = 600;
		let found = |class: Class, score: f32, [top, bottom]: [f32; 2]| Found {
			class: class as usize,
			score,
			area: [0.0, top / 600.0, 1.0, bottom / 600.0],
			order: 0.0,
		};
		let all = [
			found(Class::Text, 0.9, [0.0, 100.0]),
			// over the one before, on ink of its own, over that one, no text, and where nothing is
			found(Class::Text, 0.29, [50.0, 140.0]),
			found(Class::ParagraphTitle, 0.2, [120.0, 200.0]),
			found(Class::Table, 0.1, [110.0, 290.0]),
			found(Class::Header, 0.2, [210.0, 290.0]),
			found(Class::Text, 0.2, [310.0, 500.0]),
		];
		let r = merged(&all, &img);
		let r: Vec<_> = r.iter().map(|r| (r.class, r.area[1], r.area[3])).collect();
		assert_eq!(r, [(Class::Text, 0, 100), (Class::Text, 120, 200)]);
		// (a sign alone)
		let mut sign = found(Class::Text, 0.2, [120.0, 145.0]);
		sign.area[2] = 0.125;
		assert_eq!(merged(&[all[0], sign], &img).len(), 1);
		// (nothing is sure)
		assert!(merged(&all[1..], &img).is_empty());
	}

	#[test]
	fn pages_tell_where_their_text_begins() {
		let region = |class: Class, top: usize| Region {
			class,
			score: 1.0,
			area: [0, top, 100, top + 20],
		};
		let page = |top: usize| [region(Class::Header, 50), region(Class::Text, top)];
		let regions = [page(100), page(300), page(104), page(102), page(60)];
		let mut all: Vec<_> = regions.iter().map(|r| ([500, 1000], &r[..])).collect();
		// (a page of another size, and one title that was taken for text)
		all.push(([1000, 500], &regions[0][..]));
		let s = starts(&all);
		assert_eq!((s[0], s[4], s[5]), (Some(0.1), Some(0.1), None));
		assert_eq!(starts(&all[..3]), [None; 3]);
	}

	#[test]
	fn a_text_without_gaps_is_one_piece() {
		let mut img = text(&[180; 40]);
		// (a line down the page, as beside a quotation)
		for row in img.rgb.chunks_exact_mut(600) {
			row[..6].fill(0);
		}
		assert_eq!(pieces(&img, 10).len(), 1);
		let empty = Image::from_rgb(4, 4, vec![255; 48]).unwrap();
		assert_eq!(pieces(&empty, 10).len(), 1);
	}
}
