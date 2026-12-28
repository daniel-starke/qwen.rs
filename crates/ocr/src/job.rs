//! Reading a number of images: what a caller gives and gets. `read.rs` does it on the card.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use imgio::Image;

use crate::image;
use crate::prompt::Task;

#[cfg(feature = "vulkan")]
pub use crate::read::Model;

/// An image to read.
#[derive(Clone)]
pub enum Source {
	File(PathBuf),
	/// a file's bytes
	Bytes(Vec<u8>),
	Image(Image),
	/// a page of a PDF, from 0 on
	Page(Arc<pdf::Document>, usize),
	/// one that cannot be read, and why
	Broken(String),
}

impl Source {
	/// The image; `stop` ends the wait for a page of a PDF.
	pub fn open(&self, stop: &AtomicBool) -> Result<Image, String> {
		let decode = |b: &[u8]| match is_pdf(b) {
			true => Err("a PDF in the place of an image".to_string()),
			false => imgio::decode_over_white(b),
		};
		match self {
			Source::File(p) => {
				let er = |e: String| format!("{}: {e}", p.display());
				let b = std::fs::read(p).map_err(|e| er(e.to_string()))?;
				decode(&b).map_err(er)
			}
			Source::Bytes(b) => decode(b),
			Source::Image(i) => Ok(i.clone()),
			Source::Page(d, i) => {
				let p = d.page(*i, stop)?;
				Image::from_rgb(p.width, p.height, p.rgb)
			}
			Source::Broken(e) => Err(e.clone()),
		}
	}

	/// The PDF that this is as a whole; what is no PDF comes back.
	fn pdf(
		self,
		by: &mut Option<Arc<pdf::Renderer>>,
	) -> Result<Result<pdf::Document, Source>, String> {
		let input = match self {
			Source::File(p) if starts_as_pdf(&p) => pdf::Input::File(p),
			Source::Bytes(b) if is_pdf(&b) => pdf::Input::Bytes(b),
			other => return Ok(Err(other)),
		};
		let by = match by {
			Some(by) => by.clone(),
			none => none.insert(pdf::Renderer::new()?).clone(),
		};
		Ok(Ok(pdf::Document::new(by, input)))
	}
}

fn is_pdf(b: &[u8]) -> bool {
	pdf::is_pdf(b) && imgio::format_name(b) == "unknown"
}

/// (One that cannot be opened is none: whoever opens it as an image says why.)
fn starts_as_pdf(p: &std::path::Path) -> bool {
	use std::io::Read;
	let mut b = Vec::new();
	let f = std::fs::File::open(p);
	let n = f.and_then(|f| f.take(pdf::HEAD as u64).read_to_end(&mut b));
	n.is_ok() && is_pdf(&b)
}

/// Pages of a PDF that may be asked for.
const SHEETS: usize = 1_000_000;

/// Which pages of a PDF: single ones, and first and last ones of several, in this order. None: all.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pages(Vec<(usize, Option<usize>)>);

impl Pages {
	/// From a text such as `3`, `5-9,12` or `20-`.
	pub fn of(text: &str) -> Result<Pages, String> {
		let number = |t: &str| t.trim().parse().ok().filter(|&n: &usize| n > 0);
		let one = |t: &str| match t.split_once('-') {
			None => number(t).map(|n| (n, Some(n))),
			Some((a, b)) if b.trim().is_empty() => Some((number(a)?, None)),
			Some((a, b)) => Some((number(a)?, Some(number(b)?))).filter(|(a, b)| Some(*a) <= *b),
		};
		let all: Option<Vec<_>> = text.split(',').map(one).collect();
		let er = || format!("{text:?}: want pages such as 3, 5-9,12 or 20-");
		all.map(Pages).ok_or_else(er)
	}

	/// The pages, from 1 on, of a PDF that has `n`. A range may end behind the last one, but not begin there.
	fn among(&self, n: usize) -> Result<Vec<usize>, String> {
		if n == 0 {
			return Err("the PDF has no pages".into());
		}
		if self.0.is_empty() {
			return Ok((1..=n).collect());
		}
		let mut all = Vec::new();
		for &(a, b) in &self.0 {
			if a > n {
				return Err(format!("there is no page {a}, the PDF has {n}"));
			}
			all.extend(a..=b.unwrap_or(n).min(n));
			// (a list may name them again and again)
			if all.len() > SHEETS {
				return Err(format!("more than {SHEETS} pages are asked for"));
			}
		}
		Ok(all)
	}
}

/// An image of a job, or a page of one of its PDFs.
pub struct Sheet {
	pub image: Source,
	/// for messages
	pub name: String,
	pub number: usize,
}

/// The images and the pages `which` of the PDFs among `files`, which have names. A PDF alone gives its pages
/// their numbers in it, else they are counted through; `first` is the number of the first one. A PDF that
/// cannot be read is one sheet that says why. An error: there are more than `most`.
pub fn sheets(
	files: Vec<(Source, String)>,
	which: &Pages,
	first: usize,
	most: usize,
	stop: &AtomicBool,
) -> Result<Vec<Sheet>, String> {
	let alone = files.len() == 1;
	let mut by = None;
	let mut all: Vec<Sheet> = Vec::new();
	for (source, name) in files {
		let next = all.len();
		let mut add = |image, name, number| {
			all.push(Sheet {
				image,
				name,
				number,
			})
		};
		let pdf = match source.pdf(&mut by) {
			Ok(Err(image)) => {
				add(image, name, first + next);
				continue;
			}
			Ok(Ok(d)) => {
				let n = d.pages(stop);
				n.and_then(|n| which.among(n)).map(|p| (Arc::new(d), p))
			}
			Err(e) => Err(e),
		};
		match pdf {
			Ok((_, pages)) if next + pages.len() > most => {
				return Err(format!(
					"{name}: {} pages, {most} images and pages are possible in a call: ask for some of them with pages, such as 1-{most}",
					pages.len()
				));
			}
			Ok((d, pages)) => {
				for (i, p) in pages.into_iter().enumerate() {
					let number = if alone { p - 1 } else { next + i };
					let name = format!("{name}, page {p}");
					add(Source::Page(d.clone(), p - 1), name, first + number);
				}
			}
			Err(e) => add(Source::Broken(e), name, first + next),
		}
	}
	if all.len() > most {
		return Err(format!(
			"{} images and pages, {most} are possible in a call",
			all.len()
		));
	}
	Ok(all)
}

/// What to do with it.
#[derive(Clone)]
pub struct Page {
	pub image: Source,
	pub task: Task,
	/// its number in comments
	pub number: usize,
}

#[derive(Debug, Clone)]
pub struct Options {
	/// tokens of an image and of a reply at most
	pub image_tokens: usize,
	pub reply: usize,
	/// whether an image with small letters is shown to the model larger than it is
	pub enlarge: bool,
	/// whether to read the numbers that are printed on pages
	pub printed: bool,
}

impl Default for Options {
	fn default() -> Options {
		Options {
			image_tokens: image::MOST,
			reply: REPLY,
			enlarge: true,
			printed: false,
		}
	}
}

/// Tokens of a reply at most, unless the caller says otherwise, and at all.
pub const REPLY: usize = 8192;
pub const REPLY_MOST: usize = 8192;

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
	Done,
	/// it has as many tokens as it may have
	Full,
	/// it said the same again and again; all but the first time is left out
	Loop,
}

#[derive(Debug, Clone)]
pub struct Reply {
	pub text: String,
	pub tokens: usize,
	pub end: End,
	/// the number that is printed on the page, if it was asked for
	pub printed: Option<String>,
}

/// How far a job is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Progress {
	/// images: those that are done, and all
	pub done: usize,
	pub all: usize,
	/// tokens written
	pub tokens: usize,
}

/// What the job calls between two steps; an error ends it.
pub type On<'a> = &'a mut dyn FnMut(Progress) -> Result<(), String>;

/// Without the feature `vulkan` there is none.
#[cfg(not(feature = "vulkan"))]
pub struct Model(());

#[cfg(not(feature = "vulkan"))]
impl Model {
	pub fn load(
		_: &std::path::Path,
		_: Option<&std::path::Path>,
		_: &mut dyn FnMut(usize, usize),
	) -> Result<Model, String> {
		Err("this program was built without the feature `vulkan`".into())
	}

	pub fn read(
		&self,
		_: &[Page],
		_: &Options,
		_: On,
	) -> Result<Vec<Result<Reply, String>>, String> {
		Err("this program was built without the feature `vulkan`".into())
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_pdf_is_told_from_an_image() {
		let never = AtomicBool::new(false);
		let pdf = Source::Bytes(b"%PDF-1.7 ...".to_vec());
		let e = pdf.open(&never).unwrap_err();
		assert!(e.contains("a PDF"), "{e}");
		assert!(matches!(pdf.pdf(&mut None), Ok(Ok(_))));
		// (a picture may say that word)
		let ppm = Source::Bytes(b"P6 2 1 255\n%PDF-1".to_vec());
		assert!(matches!(
			ppm.clone().pdf(&mut None),
			Ok(Err(Source::Bytes(_)))
		));
		assert_eq!(ppm.open(&never).unwrap().rgb, b"%PDF-1");
		let none = Source::File("no such file.png".into());
		assert!(none.open(&never).unwrap_err().contains("no such file"));
		assert!(matches!(none.pdf(&mut None), Ok(Err(Source::File(_)))));
	}

	#[test]
	fn some_pages_of_a_pdf() {
		let of = |t: &str, n| Pages::of(t).and_then(|p| p.among(n));
		assert_eq!(of("5-7, 2,9-", 10), Ok(vec![5, 6, 7, 2, 9, 10]));
		assert_eq!(of("3", 3), Ok(vec![3]));
		assert_eq!(of("2-200", 4), Ok(vec![2, 3, 4]));
		assert_eq!(Pages::default().among(2), Ok(vec![1, 2]));
		assert!(of("4", 3).unwrap_err().contains("the PDF has 3"));
		assert!(of("1-", 0).unwrap_err().contains("no pages"));
		assert!(of(&vec!["1-"; 300].join(","), 9999).is_err());
		for bad in ["", "0", "a", "3-2", "-4", "1,,2", "1-2-3", "0-2"] {
			assert!(of(bad, 9).is_err(), "{bad}");
		}
	}

	#[test]
	fn images_are_counted_through() {
		let never = AtomicBool::new(false);
		let image = |n: usize| {
			let i = Image::from_rgb(1, 1, vec![0; 3]).unwrap();
			(0..n)
				.map(move |k| (Source::Image(i.clone()), format!("i{k}")))
				.collect::<Vec<_>>()
		};
		let all = sheets(image(3), &Pages::default(), 5, 3, &never).unwrap();
		let all: Vec<_> = all.iter().map(|s| (s.name.as_str(), s.number)).collect();
		assert_eq!(all, [("i0", 5), ("i1", 6), ("i2", 7)]);
		let e = sheets(image(3), &Pages::default(), 1, 2, &never)
			.err()
			.unwrap();
		assert!(e.contains("3 images and pages, 2 are possible"), "{e}");
	}
}
