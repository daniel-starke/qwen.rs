//! `qcli GLM_OCR_DIR --ocr FILE...`: what images and PDFs say, on the discrete GPU without a server. The text goes
//! to stdout or to `-o FILE`, that of several files in their order. With `--layout-model` the images are pages,
//! whose regions are found first; the task `text` alone leaves out the tables of a page.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use ocr::job::{self, End, Model, Options, Page, Pages, Progress, Source, REPLY_MOST};
use ocr::prompt::Task;
use quant::progress;

const USAGE: &str = "usage: <GLM-OCR checkpoint directory> --ocr IMAGE|PDF... [--pages 5-9,12] [--layout-model PP-DocLayoutV3 checkpoint directory] [--task page|text|table|formula] [--fields FILE.json|JSON] [--prompt TEXT] [-o FILE] [--page-numbers] [--first-page N] [--image-max-tokens N] [--max-new N] [--progress]";

/// Number of the first image or page at most.
const FIRST_MOST: usize = 1_000_000;

/// Run it; the process exit code.
pub fn main(dir: &str, args: &[String]) -> i32 {
	match run(Path::new(dir), args) {
		Ok(0) => 0,
		Ok(n) => {
			eprintln!("error: {n} images or pages could not be read");
			1
		}
		Err(e) => {
			eprintln!("error: {e}");
			1
		}
	}
}

/// What the arguments ask for.
struct Asked {
	files: Vec<String>,
	/// of the PDFs
	pages: Pages,
	/// number of the first image or page
	first: usize,
	task: Task,
	out: Option<String>,
	o: Options,
	layout: Option<String>,
}

fn parse(args: &[String]) -> Result<Asked, String> {
	let mut a = Asked {
		files: Vec::new(),
		pages: Pages::default(),
		first: 1,
		task: Task::default(),
		out: None,
		o: Options::default(),
		layout: None,
	};
	let mut task = None;
	let mut it = args.iter().peekable();
	while let Some(arg) = it.next() {
		if arg == "--ocr" {
			while let Some(i) = it.next_if(|a| !a.starts_with('-')) {
				a.files.push(i.clone());
			}
			continue;
		}
		if arg == "--progress" {
			progress::set_enabled(true);
			continue;
		}
		if arg == "--page-numbers" {
			a.o.printed = true;
			continue;
		}
		let val = it.next();
		let val = val.ok_or_else(|| format!("{arg} needs a value\n{USAGE}"))?;
		let number = |most: usize| match val.parse::<usize>() {
			Ok(n) if (1..=most).contains(&n) => Ok(n),
			_ => Err(format!("{arg} {val}: want 1 to {most}")),
		};
		let mut set = |t: Task| match task.replace(t) {
			None => Ok(()),
			Some(_) => Err("one of --task, --fields and --prompt is possible".to_string()),
		};
		match arg.as_str() {
			"--task" => {
				let names = Task::NAMES.join(", ");
				set(Task::of(val).ok_or_else(|| format!("--task {val}: want one of {names}"))?)?;
			}
			"--fields" => {
				let json = match Path::new(val).is_file() {
					true => std::fs::read_to_string(val).map_err(|e| format!("{val}: {e}"))?,
					false => val.clone(),
				};
				if !json.trim_start().starts_with(['{', '[']) {
					return Err(format!("--fields {val}: neither a file nor JSON"));
				}
				set(Task::Form(json))?;
			}
			"--prompt" => set(Task::Free(val.clone()))?,
			"--layout-model" => a.layout = Some(val.clone()),
			"-o" | "--out" => a.out = Some(val.clone()),
			"--image-max-tokens" => a.o.image_tokens = number(ocr::image::MOST)?,
			"--max-new" => a.o.reply = number(REPLY_MOST)?,
			"--pages" => a.pages = Pages::of(val).map_err(|e| format!("--pages {e}"))?,
			"--first-page" => (a.first, a.o.printed) = (number(FIRST_MOST)?, true),
			_ => return Err(format!("unknown option {arg} (with --ocr)\n{USAGE}")),
		}
	}
	if a.files.is_empty() {
		return Err(format!("--ocr needs images or PDFs\n{USAGE}"));
	}
	// (a page is read as one if it can be)
	a.task = task.unwrap_or(match a.layout {
		Some(_) => Task::Page,
		None => Task::Text,
	});
	if a.task == Task::Page && a.layout.is_none() {
		return Err("--task page needs --layout-model DIR (PP-DocLayoutV3)".into());
	}
	Ok(a)
}

/// The images and pages that could not be read.
fn run(dir: &Path, args: &[String]) -> Result<usize, String> {
	let a = parse(args)?;
	let files = a.files.iter();
	let files = files.map(|f| (Source::File(f.into()), f.clone())).collect();
	let never = AtomicBool::new(false);
	let sheets = job::sheets(files, &a.pages, a.first, usize::MAX, &never)?;
	let t0 = std::time::Instant::now();
	// (to open the counters takes a while)
	let e0 = std::thread::spawn(quant::energy::now);
	let bar = progress::Stages::start("ocr");
	let layout = a.layout.as_ref().map(Path::new);
	let model = Model::load(dir, layout, &mut |i, n| bar.update("load", i, n))?;
	let loaded = t0.elapsed().as_secs_f64();
	let e0 = e0.join().unwrap_or_default();
	let t1 = std::time::Instant::now();
	let page = |s: job::Sheet| {
		let p = Page {
			image: s.image,
			task: a.task.clone(),
			number: s.number,
		};
		(p, s.name)
	};
	let (pages, names): (Vec<Page>, Vec<String>) = sheets.into_iter().map(page).unzip();
	let mut tokens = 0;
	let all = model.read(&pages, &a.o, &mut |p: Progress| {
		tokens = p.tokens;
		bar.update("read", p.done, p.all);
		Ok(())
	})?;
	drop(bar);
	let (s, e) = (t1.elapsed().as_secs_f64(), quant::energy::now().since(&e0));
	let mut failed = 0;
	for (i, r) in names.iter().zip(&all) {
		match r {
			Ok(r) => match r.end {
				End::Done => {}
				End::Full => eprintln!("{i}: cut off after {} tokens (--max-new)", r.tokens),
				End::Loop => eprintln!("{i}: the model repeated itself, the repetitions are cut"),
			},
			Err(e) => {
				failed += 1;
				eprintln!("{i}: {}", e.trim_start_matches(&format!("{i}: ")));
			}
		}
	}
	let numbers: Vec<usize> = pages.iter().map(|p| p.number).collect();
	let numbers = a.o.printed.then_some(&numbers[..]);
	let text = ocr::markdown::document(&all, numbers) + "\n";
	match &a.out {
		Some(o) => std::fs::write(o, text).map_err(|e| format!("{o}: {e}"))?,
		None => {
			use std::io::Write;
			// (a reader that has gone is no error)
			let mut to = std::io::stdout();
			let _ = to.write_all(text.as_bytes()).and_then(|_| to.flush());
		}
	}
	eprintln!(
		"[ocr] {} images, {tokens} tokens in {s:.2} s after {loaded:.1} s of loading",
		pages.len()
	);
	if let Some(j) = e.total() {
		eprintln!(
			"[eff] {:.2} kJ (discrete GPU {:.2}), {:.0} W, {:.1} tokens/J, with the loading",
			j / 1e3,
			e.gpu.unwrap_or(0.0) / 1e3,
			j / (loaded + s),
			tokens as f64 / j
		);
	}
	Ok(failed)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn of(a: &[&str]) -> Result<Asked, String> {
		parse(&a.iter().map(|a| a.to_string()).collect::<Vec<_>>())
	}

	#[test]
	fn arguments() {
		let a = of(&["--ocr", "a.png", "b.jpg", "--task", "table", "-o", "t.md"]).unwrap();
		assert_eq!((a.files.len(), a.task), (2, Task::Table));
		assert_eq!(a.out.as_deref(), Some("t.md"));
		let a = of(&["--ocr", "a.png", "--layout-model", "dir"]).unwrap();
		assert_eq!((a.task, a.layout.as_deref()), (Task::Page, Some("dir")));
		let a = of(&["--ocr", "a.png", "--page-numbers", "-o", "t.md"]).unwrap();
		assert_eq!((a.o.printed, a.first, a.files.len()), (true, 1, 1));
		let a = of(&["--ocr", "a.png", "--first-page", "201"]).unwrap();
		assert_eq!((a.o.printed, a.first), (true, 201));
		assert_eq!(a.pages, Pages::default());
		let a = of(&["--ocr", "a.pdf", "--pages", "5-9,12"]).unwrap();
		assert_eq!(a.pages, Pages::of("5-9,12").unwrap());
		let a = of(&["--ocr", "a.png", "--fields", "{\"name\": \"\"}"]).unwrap();
		assert_eq!(a.task, Task::Form("{\"name\": \"\"}".into()));
		for (a, e) in [
			(&["--ocr"][..], "needs images"),
			(&["--ocr", "a", "--task", "poem"], "want one of page"),
			(&["--ocr", "a", "--task", "page"], "needs --layout-model"),
			(&["--ocr", "a", "--task", "text", "--prompt", "b"], "one of"),
			(&["--ocr", "a", "--fields", "name"], "neither a file"),
			(&["--ocr", "a", "--pages", "9-5"], "want pages such as"),
			(&["--ocr", "a", "--max-new", "0"], "want 1 to"),
			(&["--ocr", "a", "--first-page", "0"], "want 1 to"),
			(&["--ocr", "a", "--steps", "3"], "unknown option"),
			(&["--ocr", "a", "-o"], "needs a value"),
		] {
			let got = of(a).err().unwrap();
			assert!(got.contains(e), "{a:?}: {got}");
		}
	}
}
