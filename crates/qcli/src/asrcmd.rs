//! `qcli COHERE_TRANSCRIBE_DIR --transcribe AUDIO...`: what is said in recordings, on the discrete GPU without a
//! server, as text, subtitles or JSON with the times of the words. A directory stands for the WAV and FLAC files
//! in it, and with `ffmpeg` for those of other kinds and for videos. The result goes to stdout or to `-o`: a file, or a directory with a file for each recording. `--align` looks for the times of a text that is there already.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use asr::convert;
use asr::format::{self, Format};
use asr::job::{Model, Opening, Options, Progress, Source, Transcript};
use asr::prompt::Language;
use quant::progress;

const USAGE: &str = "usage: <Cohere Transcribe 2 checkpoint directory> --transcribe AUDIO.wav|.flac|DIR... (others and videos by ffmpeg, beside this program or in PATH) [--language CODE|auto] [--clean] [--format text|srt|vtt|json] [--align TEXT.txt] [-o FILE|DIR] [--progress]";

/// Run it; the process exit code.
pub fn main(dir: &str, args: &[String]) -> i32 {
	match run(Path::new(dir), args) {
		Ok(0) => 0,
		Ok(n) => {
			eprintln!("error: {n} recordings could not be read");
			1
		}
		Err(e) => {
			eprintln!("error: {e}");
			1
		}
	}
}

/// What the arguments ask for.
#[derive(Debug, Default)]
struct Asked {
	sounds: Vec<String>,
	format: Format,
	out: Option<String>,
	align: Option<String>,
	o: Options,
}

fn parse(args: &[String]) -> Result<Asked, String> {
	let mut a = Asked::default();
	let mut format = None;
	let mut it = args.iter().peekable();
	while let Some(arg) = it.next() {
		match arg.as_str() {
			"--transcribe" => {
				while let Some(i) = it.next_if(|a| !a.starts_with('-')) {
					a.sounds.push(i.clone());
				}
				continue;
			}
			"--progress" => {
				progress::set_enabled(true);
				continue;
			}
			"--clean" => {
				a.o.clean = true;
				continue;
			}
			_ => {}
		}
		let val = it.next();
		let val = val.ok_or_else(|| format!("{arg} needs a value\n{USAGE}"))?;
		match arg.as_str() {
			"--language" => a.o.language = Language::of(val)?,
			"--format" => {
				let names = Format::NAMES.join(", ");
				let f = Format::of(val);
				format = Some(f.ok_or_else(|| format!("--format {val}: want one of {names}"))?);
			}
			"--align" => a.align = Some(val.clone()),
			"-o" | "--out" => a.out = Some(val.clone()),
			_ => return Err(format!("unknown option {arg} (with --transcribe)\n{USAGE}")),
		}
	}
	if a.sounds.is_empty() {
		return Err(format!("--transcribe needs recordings\n{USAGE}"));
	}
	let ending = a.out.as_ref().and_then(|o| Path::new(o).extension());
	let ending = ending.and_then(|e| Format::of(&e.to_string_lossy()));
	a.format = match format.or(ending) {
		Some(Format::Text) if a.align.is_some() => {
			return Err("--align finds times: want --format srt, vtt or json".into())
		}
		Some(f) => f,
		None if a.align.is_some() => Format::Json,
		None => Format::Text,
	};
	a.o.times = a.format.timed();
	Ok(a)
}

/// The recordings that could not be read.
fn run(dir: &Path, args: &[String]) -> Result<usize, String> {
	let mut a = parse(args)?;
	a.sounds = found(&a.sounds, convert::program().is_some())?;
	if a.align.is_some() && a.sounds.len() > 1 {
		return Err("--align takes one recording, whose text it is".into());
	}
	let folder = a
		.out
		.as_ref()
		.map(PathBuf::from)
		.filter(|o| o.is_dir() || a.out.as_ref().is_some_and(|o| o.ends_with(['/', '\\'])));
	let several = a.sounds.len() > 1;
	if several && folder.is_none() && matches!(a.format, Format::Srt | Format::Vtt) {
		return Err("subtitles of several recordings need -o DIR, a directory".into());
	}
	if let Some(t) = &a.align {
		let text = std::fs::read(t).map_err(|e| format!("{t}: {e}"))?;
		let text = String::from_utf8(text).map_err(|_| format!("{t}: not in UTF-8"))?;
		let text = text.trim_start_matches('\u{feff}').trim().to_string();
		if text.is_empty() {
			return Err(format!("{t}: no text in it"));
		}
		a.o.text = Some(text);
	}
	let t0 = std::time::Instant::now();
	// (to open the counters takes a while)
	let e0 = std::thread::spawn(quant::energy::now);
	let bar = progress::Stages::start("transcribe");
	// (the recordings are opened while the checkpoint is read)
	let sources = a.sounds.iter().map(|s| Source::File(s.into()));
	let sources = Opening::start(sources.collect());
	let model = Model::load(dir, &mut |i, n| bar.update("load", i, n))?;
	let loaded = t0.elapsed().as_secs_f64();
	let e0 = e0.join().unwrap_or_default();
	let t1 = std::time::Instant::now();
	let mut last = Progress::default();
	let all = model.listen(sources, &a.o, &mut |p| {
		last = p;
		bar.update("listen", p.done as usize, p.all as usize);
		Ok(())
	})?;
	drop(bar);
	let (s, e) = (t1.elapsed().as_secs_f64(), quant::energy::now().since(&e0));
	let mut failed = 0;
	for (name, r) in a.sounds.iter().zip(&all) {
		match r {
			Ok(t) => t.notes().iter().for_each(|n| eprintln!("{name}: {n}")),
			Err(e) => {
				failed += 1;
				eprintln!("{name}: {}", e.trim_start_matches(&format!("{name}: ")));
			}
		}
	}
	match folder {
		Some(d) => {
			std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
			// (a small file takes half a millisecond, most of it the system's)
			let paths = names(&d, &a.sounds, a.format);
			let write = |i: usize| match &all[i] {
				Ok(t) => std::fs::write(&paths[i], format::write(t, a.o.language, a.format))
					.map_err(|e| format!("{}: {e}", paths[i].display())),
				Err(_) => Ok(()),
			};
			asr::many(all.len(), write)
				.into_iter()
				.collect::<Result<Vec<()>, String>>()?;
		}
		None => {
			let good: Vec<(&str, &Transcript)> = (a.sounds.iter().zip(&all))
				.filter_map(|(n, t)| t.as_ref().ok().map(|t| (n.as_str(), t)))
				.collect();
			let text = match several {
				true => format::together(&good, a.o.language, a.format)?,
				false => good.first().map_or(String::new(), |t| {
					format::write(t.1, a.o.language, a.format)
				}),
			};
			match &a.out {
				Some(o) if !good.is_empty() => {
					std::fs::write(o, text).map_err(|e| format!("{o}: {e}"))?
				}
				Some(_) => {}
				None => {
					use std::io::Write;
					// (a reader that has gone is no error)
					let mut to = std::io::stdout();
					let _ = to.write_all(text.as_bytes()).and_then(|_| to.flush());
				}
			}
		}
	}
	eprintln!(
		"[transcribe] {:.1} s of sound, {} tokens in {s:.2} s ({:.0} times as fast) after {loaded:.1} s of loading",
		last.all,
		last.tokens,
		last.all / s
	);
	if let Some(j) = e.total() {
		eprintln!(
			"[eff] {:.2} kJ (discrete GPU {:.2}), {:.0} W, {:.1} s of sound/J, with the loading",
			j / 1e3,
			e.gpu.unwrap_or(0.0) / 1e3,
			j / (loaded + s),
			last.all / j
		);
	}
	Ok(failed)
}

/// The recordings, with the files of a directory in its place, by their names; `more`: those too that `ffmpeg` reads.
fn found(sounds: &[String], more: bool) -> Result<Vec<String>, String> {
	let known = |e: &std::ffi::OsStr| {
		let is = |k: &&str| e.eq_ignore_ascii_case(k);
		["wav", "flac"].iter().any(is) || (more && convert::ENDINGS.iter().any(is))
	};
	let mut all = Vec::new();
	for s in sounds {
		if !Path::new(s).is_dir() {
			all.push(s.clone());
			continue;
		}
		let er = |e: std::io::Error| format!("{s}: {e}");
		let mut files = Vec::new();
		for f in std::fs::read_dir(s).map_err(er)? {
			let p = f.map_err(er)?.path();
			if p.extension().is_some_and(known) && !p.is_dir() {
				files.push(p.to_string_lossy().into_owned());
			}
		}
		if files.is_empty() {
			return Err(match more {
				true => format!("{s}: no recordings in it"),
				false => format!("{s}: no WAV or FLAC files in it (others need ffmpeg, beside this program or in PATH)"),
			});
		}
		files.sort();
		all.extend(files);
	}
	Ok(all)
}

/// The files in `d` for the texts of `sounds`, each by its recording's name; those of the same name get a number. (To some
/// systems names in capitals are the same.)
fn names(d: &Path, sounds: &[String], f: Format) -> Vec<PathBuf> {
	let mut all: Vec<PathBuf> = Vec::new();
	let mut taken = HashSet::new();
	let mut last: HashMap<String, usize> = HashMap::new();
	for s in sounds {
		let stem = Path::new(s)
			.file_stem()
			.unwrap_or_default()
			.to_string_lossy();
		let mut name = stem.to_string();
		let n = last.entry(name.to_lowercase()).or_insert(1);
		while !taken.insert(name.to_lowercase()) {
			*n += 1;
			name = format!("{stem}-{n}");
		}
		all.push(d.join(format!("{name}.{}", f.ending())));
	}
	all
}

#[cfg(test)]
mod tests {
	use super::*;

	fn of(a: &[&str]) -> Result<Asked, String> {
		parse(&a.iter().map(|a| a.to_string()).collect::<Vec<_>>())
	}

	#[test]
	fn arguments() {
		let a = of(&[
			"--transcribe",
			"a.wav",
			"b.flac",
			"--language",
			"de",
			"--clean",
		])
		.unwrap();
		assert_eq!(
			(a.sounds.len(), a.format, a.o.times),
			(2, Format::Text, false)
		);
		assert_eq!(
			(a.o.language.map(|l| l.code()), a.o.clean),
			(Some("de"), true)
		);
		// the format is that of the file, unless it is said
		let a = of(&["--transcribe", "a.wav", "-o", "a.SRT"]).unwrap();
		assert_eq!((a.format, a.o.times), (Format::Srt, true));
		let a = of(&["--transcribe", "a.wav", "-o", "a.txt", "--format", "json"]).unwrap();
		assert_eq!(a.format, Format::Json);
		let a = of(&["--transcribe", "a.wav", "--align", "a.txt"]).unwrap();
		assert_eq!(
			(a.format, a.align.as_deref()),
			(Format::Json, Some("a.txt"))
		);
		for (a, e) in [
			(&["--transcribe"][..], "needs recordings"),
			(
				&["--transcribe", "a", "--language", "xx"],
				"want auto or one of",
			),
			(
				&["--transcribe", "a", "--format", "doc"],
				"want one of text",
			),
			(
				&["--transcribe", "a", "--align", "t", "-o", "b.txt"],
				"finds times",
			),
			(&["--transcribe", "a", "--task", "b"], "unknown option"),
			(&["--transcribe", "a", "-o"], "needs a value"),
		] {
			let got = of(a).err().unwrap();
			assert!(got.contains(e), "{a:?}: {got}");
		}
	}

	#[test]
	fn a_directory_stands_for_its_recordings() {
		let d = std::env::temp_dir().join(format!("qcli-asr-{}", std::process::id()));
		std::fs::create_dir_all(&d).unwrap();
		for f in ["b.WAV", "a.flac", "c.txt", "d.Mp4"] {
			std::fs::write(d.join(f), b"").unwrap();
		}
		let of = |a: &[&str], more: bool| {
			let a: Vec<String> = a.iter().map(|a| a.to_string()).collect();
			let name = |p: &String| Path::new(p).file_name().unwrap().to_owned();
			found(&a, more).map(|all| all.iter().map(name).collect::<Vec<_>>())
		};
		let dir = d.to_string_lossy();
		let all = of(&["x.wav", &dir], false).unwrap();
		assert_eq!(all, ["x.wav", "a.flac", "b.WAV"]);
		let all = of(&["x.mp3", &dir], true).unwrap();
		assert_eq!(all, ["x.mp3", "a.flac", "b.WAV", "d.Mp4"]);
		std::fs::remove_file(d.join("a.flac")).unwrap();
		std::fs::remove_file(d.join("b.WAV")).unwrap();
		assert!(of(&[&dir], false).unwrap_err().contains("no WAV"));
		assert_eq!(of(&[&dir], true).unwrap(), ["d.Mp4"]);
		std::fs::remove_file(d.join("d.Mp4")).unwrap();
		assert!(of(&[&dir], true).unwrap_err().contains("no recordings"));
		std::fs::remove_dir_all(&d).unwrap();
	}

	#[test]
	fn a_file_for_each_recording() {
		let all = ["x/a.wav", "y/a.flac", "b.wav"].map(String::from);
		let all = names(Path::new("out"), &all, Format::Vtt);
		let all: Vec<_> = all.iter().map(|p| p.file_name().unwrap()).collect();
		assert_eq!(all, ["a.vtt", "a-2.vtt", "b.vtt"]);
		let all = ["a.wav", "A.flac", "a-2.wav", "x/a.wav", "a-2.flac"].map(String::from);
		let all = names(Path::new("out"), &all, Format::Text);
		let all: Vec<_> = all.iter().map(|p| p.file_name().unwrap()).collect();
		assert_eq!(
			all,
			["a.txt", "A-2.txt", "a-2-2.txt", "a-3.txt", "a-2-3.txt"]
		);
	}
}
