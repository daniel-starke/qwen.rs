//! Reading images on the server (`docs/ocr.md` "Server"): the model of `--ocr-model` is read into RAM for
//! the first job and stays there; it has VRAM only during a job. A job holds the devices alone, as an image
//! job does ([`DEVICES`]). MCP (`mcp.rs`) runs the jobs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use ocr::job::{self, End, Model, Options, Page, Pages, Progress, Source, REPLY_MOST};
use ocr::prompt::Task;

use crate::images::DEVICES;
use crate::{jstr, Json};

/// What `--ocr-model` configures.
#[derive(Clone, Debug)]
pub struct OcrCfg {
	/// The checkpoint's directory.
	pub dir: PathBuf,
	/// That of the layout model (`--layout-model`), which finds the regions of a page.
	pub layout: Option<PathBuf>,
	/// Directories an MCP client may write into besides its roots.
	pub out_dirs: Vec<PathBuf>,
}

type MakeRoom = Box<dyn Fn() + Send + Sync>;

/// The reader of one server.
pub struct Ocr {
	pub(crate) cfg: OcrCfg,
	model: Mutex<Option<Model>>,
	make_room: OnceLock<MakeRoom>,
}

/// What a call asks for.
pub(crate) struct Job {
	/// images and PDFs with their names for messages
	files: Vec<(Source, String)>,
	/// pages of the PDFs
	pages: Pages,
	/// number of the first image or page
	first: usize,
	task: Task,
	o: Options,
	/// whether the text is in the answer though it is saved
	text: bool,
}

/// The tasks that there are, `pages` with a layout model.
fn names(pages: bool) -> &'static [&'static str] {
	let without = (!pages) as usize;
	&Task::NAMES[without..]
}

/// The tool's name.
pub(crate) const TOOL: &str = "read_images";
/// Images and pages of a call at most, and the number of the first one.
const MOST: usize = 200;
const FIRST_MOST: usize = 1_000_000;

impl Ocr {
	pub(crate) fn new(cfg: OcrCfg) -> Ocr {
		Ocr {
			cfg,
			model: Mutex::new(None),
			make_room: OnceLock::new(),
		}
	}

	/// Set what runs before each job, once no chat request runs.
	pub(crate) fn on_job(&self, f: impl Fn() + Send + Sync + 'static) {
		let _ = self.make_room.set(Box::new(f));
	}
}

/// What an MCP client is told; `pages`: whether there is a layout model.
pub(crate) fn instructions(pages: bool) -> String {
	let what = match pages {
		true => "gives the text of PDFs, scanned pages, screenshots and photos of documents as Markdown in reading order, with titles, tables (HTML), formulas (LaTeX) and the places of pictures; or a single table or formula, or the values of a form as JSON.",
		false => "gives the running text of PDFs, scanned pages, screenshots and photos of documents with formulas as LaTeX, a table as HTML, or the values of a form as JSON. The task text leaves out tables on a page: call it again with the task table for pages that have one.",
	};
	format!(
		"Local text recognition (OCR) with {} on this machine: {TOOL} {what} Give all pages of a document in one call: they are read together, which is much faster. A PDF is given as it is, up to {MOST} pages a call; pages picks some of them.",
		ocr::NAME
	)
}

/// The tool's description, `path` that of `output_path`.
pub(crate) fn tool_json(path: &str, pages: bool) -> String {
	let (about, task) = match pages {
		true => (
			"whole pages as Markdown in reading order, print or handwriting in many languages, with tables (HTML) and formulas (LaTeX); or the values of given fields (JSON). Running titles are left out, page numbers too unless page_numbers is set, a picture is a comment with its page and pixels, followed by the text in it.",
			"page (default): everything on a page as Markdown. text: an image of running text alone; table: an image of one table; formula: an image of one formula.",
		),
		false => (
			"running text in many languages, print or handwriting, with formulas (LaTeX); a table (HTML); or the values of given fields (JSON). One task a call: text leaves tables out.",
			"text (default): the running text of a page with its formulas; tables and pictures on it are LEFT OUT without a note. table: the table of an image or page, without the text around it. formula: an image of one formula.",
		),
	};
	let about = format!(
		"Read what images and PDF files say with {} (local OCR): {about} Returns the texts in the order of the images and pages, or saves them to output_path.",
		ocr::NAME
	);
	let text = |d: &str| format!("{{\"type\":\"string\",\"description\":{}}}", jstr(d));
	let props = [
		("images", format!(
			"{{\"type\":\"array\",\"items\":{{\"type\":\"string\"}},\"minItems\":1,\"maxItems\":{MOST},\"description\":{}}}",
			jstr(&format!("Images and PDF files in the order of their texts: absolute file paths or data: URLs (PNG, JPEG, BMP, Netpbm, PDF). A call reads {MOST} images and pages at most."))
		)),
		("pages", text("The pages to read of a PDF, such as 5-9,12 or 201-400; a range may end behind the last page. Default: all.")),
		("task", format!(
			"{{\"type\":\"string\",\"enum\":[{}],\"description\":{}}}",
			names(pages).iter().map(|n| jstr(n)).collect::<Vec<_>>().join(","),
			jstr(task)
		)),
		("fields", format!(
			"{{\"type\":[\"object\",\"string\"],\"description\":{}}}",
			jstr("Instead of task: a JSON object with empty strings as values, e.g. {\"name\": \"\", \"address\": {\"city\": \"\"}}. The model fills in what the image says.")
		)),
		("prompt", text("Instead of task: an instruction as it is. The model knows few others than those of task and fields.")),
		("page_numbers", format!(
			"{{\"type\":\"boolean\",\"description\":{}}}",
			jstr("true: a comment before the text of each image, such as <!-- page 12, printed iv -->, with its number (the page's own in a call with one PDF, else counted through) and, with the task page, the number printed on it. Use it for texts that are searched or cited later. Default false.")
		)),
		("first_page", format!(
			"{{\"type\":\"integer\",\"minimum\":1,\"maximum\":{FIRST_MOST},\"description\":{}}}",
			jstr("The number of the first image, for a document whose images are read in several calls: 201 for its second 200 pages. Turns page_numbers on. A PDF read in parts with pages does not need it. Default 1.")
		)),
		("output_path", text(path)),
		("return", format!(
			"{{\"type\":\"string\",\"enum\":[\"text\",\"path\",\"both\"],\"description\":{}}}",
			jstr("text: return the text; path: only save it (default when output_path is given); both.")
		)),
	];
	let props: Vec<String> = props
		.iter()
		.map(|(k, v)| format!("{}:{v}", jstr(k)))
		.collect();
	format!(
		"{{\"name\":\"{TOOL}\",\"title\":\"Read images\",\"description\":{},\"inputSchema\":{{\"type\":\"object\",\"properties\":{{{}}},\"required\":[\"images\"]}}}}",
		jstr(&about),
		props.join(",")
	)
}

/// The image that the argument `s` names, and its name for messages.
fn source(s: &str) -> Result<(Source, String), String> {
	if let Some(rest) = s.strip_prefix("data:") {
		let b = rest.split_once(";base64,");
		let (_, b) = b.ok_or("images: a data: URL must be base64")?;
		return Ok((
			Source::Bytes(crate::base64_decode(b)?),
			"a data: URL".into(),
		));
	}
	if s.starts_with("http://") || s.starts_with("https://") {
		return Err("images: remote URLs are not fetched; give a path or a data: URL".into());
	}
	let p = match s.starts_with("file://") {
		true => crate::mcp::uri_path(s).ok_or_else(|| format!("images: {s}: no file URL"))?,
		false => PathBuf::from(s),
	};
	if !p.is_absolute() {
		return Err(format!("image {s}: give an absolute path or a data: URL"));
	}
	Ok((Source::File(p), s.to_string()))
}

/// The job that the arguments `a` ask for.
/// `pages`: whether there is a layout model.
pub(crate) fn job_of(a: &Json, pages: bool) -> Result<Job, String> {
	let text = |k: &str| {
		let v = a.get(k).and_then(Json::as_str);
		v.filter(|v| !v.trim().is_empty())
	};
	let list = a.get("images").and_then(Json::as_array);
	let list = list.ok_or("images is required")?;
	if list.is_empty() || list.len() > MOST {
		return Err(format!("images: 1 to {MOST} are possible"));
	}
	let fields = match a.get("fields") {
		None | Some(Json::Null) => None,
		Some(o @ Json::Obj(_)) => Some(o.to_string()),
		Some(Json::Str(s)) if s.trim().is_empty() => None,
		Some(Json::Str(s)) => match Json::parse(s.as_bytes()) {
			Ok(Json::Obj(_)) => Some(s.clone()),
			_ => return Err("fields: want a JSON object".into()),
		},
		Some(_) => return Err("fields: want a JSON object".into()),
	};
	let task = match (text("task"), fields, text("prompt")) {
		(None, None, None) if pages => Task::Page,
		(None, None, None) => Task::Text,
		(Some(t), None, None) => Task::of(t)
			.filter(|_| names(pages).contains(&t))
			.ok_or_else(|| format!("task {t:?}: want one of {}", names(pages).join(", ")))?,
		(None, Some(f), None) => Task::Form(f),
		(None, None, Some(p)) => Task::Free(p.into()),
		_ => return Err("give one of task, fields and prompt".into()),
	};
	let to = text("output_path").is_some();
	let back = match (text("return"), to) {
		(None, _) => !to,
		(Some("text" | "both"), _) => true,
		(Some("path"), true) => false,
		(Some("path"), false) => return Err("return: path needs output_path".into()),
		(Some(r), _) => return Err(format!("return {r:?}: want text, path or both")),
	};
	let files = list
		.iter()
		.map(|v| source(v.as_str().ok_or("images: want strings")?))
		.collect::<Result<_, _>>()?;
	let which = match a.get("pages") {
		None | Some(Json::Null) => Pages::default(),
		// (a single one may come as a number)
		Some(p) => Pages::of(&p.as_str().map_or_else(|| p.to_string(), String::from))
			.map_err(|e| format!("pages: {e}"))?,
	};
	let numbers = match a.get("page_numbers") {
		None | Some(Json::Null) => None,
		Some(Json::Bool(b)) => Some(*b),
		Some(_) => return Err("page_numbers: want true or false".into()),
	};
	let first = match a.get("first_page") {
		None | Some(Json::Null) => None,
		Some(n) => {
			let n = n.as_f64().filter(|n| n.fract() == 0.0);
			let n = n.filter(|n| (1.0..=FIRST_MOST as f64).contains(n));
			Some(n.ok_or(format!("first_page: want 1 to {FIRST_MOST}"))? as usize)
		}
	};
	let o = Options {
		reply: REPLY_MOST,
		printed: numbers.unwrap_or(first.is_some()),
		..Options::default()
	};
	Ok(Job {
		files,
		pages: which,
		first: first.unwrap_or(1),
		task,
		o,
		text: back,
	})
}

/// Runs the job `j`, writes the text to `out` if that is given, and gives the parts of the answer.
/// `progress(images done, all, message)`.
pub(crate) fn run(
	m: &Ocr,
	j: &Job,
	out: Option<&Path>,
	cancel: &AtomicBool,
	progress: &mut dyn FnMut(f64, f64, &str),
) -> Result<Vec<String>, String> {
	let t0 = Instant::now();
	let canceled = || match cancel.load(Ordering::Relaxed) {
		true => Err("canceled".to_string()),
		false => Ok(()),
	};
	// (this takes no device)
	let sheets = job::sheets(j.files.clone(), &j.pages, j.first, MOST, cancel)?;
	let page = |s: job::Sheet| {
		let p = Page {
			image: s.image,
			task: j.task.clone(),
			number: s.number,
		};
		(p, s.name)
	};
	let (pages, names): (Vec<Page>, Vec<String>) = sheets.into_iter().map(page).unzip();
	let _devices = DEVICES.write().unwrap_or_else(|e| e.into_inner());
	canceled()?;
	if let Some(f) = m.make_room.get() {
		f();
	}
	let bar = quant::progress::Stages::start("ocr");
	let total = pages.len() as f64;
	let mut model = m.model.lock().unwrap_or_else(|e| e.into_inner());
	let model = match &mut *model {
		Some(m) => m,
		none => {
			progress(0.0, total, "loading the model");
			let new = Model::load(&m.cfg.dir, m.cfg.layout.as_deref(), &mut |i, n| {
				bar.update("load", i, n)
			})?;
			eprintln!("ocr: model in RAM in {:.1} s", t0.elapsed().as_secs_f64());
			none.insert(new)
		}
	};
	let (mut last, mut told, mut tokens) = (Progress::default(), Instant::now(), 0);
	let all = model.read(&pages, &j.o, &mut |p| {
		canceled()?;
		tokens = p.tokens;
		bar.update("read", p.done, p.all);
		if p.done != last.done || told.elapsed().as_millis() > 1000 {
			(last, told) = (p, Instant::now());
			let t = t0.elapsed().as_secs_f64();
			let text = format!(
				"{} of {} images, {} tokens ({t:.0} s)",
				p.done, p.all, p.tokens
			);
			progress(p.done as f64, total, &text);
		}
		Ok(())
	})?;
	drop(bar);
	let (mut notes, mut read) = (Vec::new(), 0);
	for (name, r) in names.iter().zip(&all) {
		match r {
			Ok(r) => {
				read += 1;
				match r.end {
					End::Done => {}
					End::Full => notes.push(format!("{name}: cut off after {} tokens.", r.tokens)),
					End::Loop => notes.push(format!(
						"{name}: the model repeated itself, the repetitions are cut."
					)),
				}
			}
			// (the text of the others must not move to its place unseen)
			Err(e) => notes.push(format!(
				"{name}: not read: {}",
				e.replace(&format!("{name}: "), "")
			)),
		}
	}
	let t = t0.elapsed().as_secs_f64();
	eprintln!(
		"ocr: {read} of {} images, {tokens} tokens in {t:.1} s",
		pages.len()
	);
	if read == 0 {
		return Err(notes.join("\n"));
	}
	let numbers: Vec<usize> = pages.iter().map(|p| p.number).collect();
	let text = ocr::markdown::document(&all, j.o.printed.then_some(&numbers[..]));
	let mut parts = Vec::new();
	if let Some(p) = out {
		std::fs::write(p, text.clone() + "\n").map_err(|e| format!("{}: {e}", p.display()))?;
		notes.insert(
			0,
			format!(
				"Saved {}: the text of {read} images, {} characters, {t:.1} s.",
				p.display(),
				text.chars().count()
			),
		);
	}
	if !notes.is_empty() {
		parts.push(notes.join("\n"));
	}
	if j.text {
		parts.push(match text.is_empty() {
			true => "(no text)".into(),
			false => text,
		});
	}
	Ok(parts)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn of(a: &str) -> Result<Job, String> {
		job_of(&Json::parse(a.as_bytes()).unwrap(), false)
	}

	#[test]
	fn arguments() {
		let file = if cfg!(windows) { "C:/a.png" } else { "/a.png" };
		let with = |more: &str| of(&format!("{{\"images\":[\"{file}\"]{more}}}"));
		let j = with("").unwrap();
		assert!(j.text && j.files.len() == 1 && j.task == Task::Text);
		assert_eq!((j.files[0].1.as_str(), &j.pages), (file, &Pages::default()));
		let a = Json::parse(format!("{{\"images\":[\"{file}\"]}}").as_bytes()).unwrap();
		assert_eq!(job_of(&a, true).unwrap().task, Task::Page);
		let j = with(r#","task":"table","output_path":"t.md""#).unwrap();
		assert!(!j.text && j.task == Task::Table);
		assert!(
			with(r#","output_path":"t.md","return":"both""#)
				.unwrap()
				.text
		);
		// fields as an object or as its text
		for f in [r#"{"name":""}"#, r#""{\"name\":\"\"}""#] {
			let j = with(&format!(",\"fields\":{f}")).unwrap();
			assert_eq!(j.task, Task::Form(r#"{"name":""}"#.into()));
		}
		let j = of(r#"{"images":["data:image/png;base64,AAAA"],"prompt":"OCR:"}"#).unwrap();
		assert!(matches!(&j.files[0].0, Source::Bytes(b) if b == &[0; 3]));
		let j = with(r#","page_numbers":true"#).unwrap();
		assert_eq!((j.o.printed, j.first), (true, 1));
		let j = with(r#","first_page":201"#).unwrap();
		assert_eq!((j.o.printed, j.first), (true, 201));
		assert!(!with("").unwrap().o.printed);
		for (p, want) in [(r#""5-9,12""#, "5-9,12"), ("7", "7")] {
			let j = with(&format!(",\"pages\":{p}")).unwrap();
			assert_eq!(j.pages, Pages::of(want).unwrap());
		}
		for (more, e) in [
			(r#","page_numbers":"yes""#, "true or false"),
			(r#","pages":"9-5""#, "want pages such as"),
			(r#","pages":true"#, "want pages such as"),
			(r#","first_page":0"#, "want 1 to"),
			(r#","first_page":1.5"#, "want 1 to"),
			(r#","task":"poem""#, "want one of text"),
			(r#","task":"text","prompt":"a""#, "give one of"),
			(r#","fields":"name""#, "JSON object"),
			(r#","fields":[1]"#, "JSON object"),
			(r#","return":"path""#, "needs output_path"),
		] {
			let got = with(more).err().unwrap();
			assert!(got.contains(e), "{more}: {got}");
		}
		for (a, e) in [
			("{}", "images is required"),
			(r#"{"images":[]}"#, "1 to"),
			(r#"{"images":["a.png"]}"#, "absolute path"),
			(r#"{"images":["https://a/b.png"]}"#, "not fetched"),
		] {
			let got = of(a).err().unwrap();
			assert!(got.contains(e), "{a}: {got}");
		}
	}

	#[test]
	fn the_tool_is_json() {
		for (pages, tasks) in [(false, 3), (true, 4)] {
			let t = Json::parse(tool_json("where", pages).as_bytes()).unwrap();
			assert_eq!(t.get("name").and_then(Json::as_str), Some(TOOL));
			let p = t.get("inputSchema").and_then(|s| s.get("properties"));
			let task = p.and_then(|p| p.get("task")).and_then(|t| t.get("enum"));
			assert_eq!(task.and_then(Json::as_array).map(|a| a.len()), Some(tasks));
		}
	}
}
