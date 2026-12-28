//! Writing down speech on the server (`docs/speech.md` "Server"): the model of `--asr-model` is read into RAM for
//! the first job and stays there; it has VRAM only during a job, or for [`STAY`] after one if the server has no other
//! model. A job holds the devices alone, as an image job does ([`DEVICES`]). MCP (`mcp.rs`) runs the jobs, and OpenAI's route for transcriptions lives here.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use asr::format::{self, Format};
use asr::job::{Model, Opening, Options, Progress, Source, Transcript};
use asr::prompt::{Language, LANGUAGES};

use crate::images::{multipart, DEVICES};
use crate::{jstr, respond_json, write_error, Json};

/// What `--asr-model` configures.
#[derive(Clone, Debug)]
pub struct AsrCfg {
	/// The checkpoint's directory.
	pub dir: PathBuf,
	/// Directories an MCP client may write into besides its roots.
	pub out_dirs: Vec<PathBuf>,
	/// Whether the model stays in VRAM for a while after a job: nobody else wants it.
	pub stays: bool,
}

/// How long the model stays in VRAM after a job if it may.
const STAY: Duration = Duration::from_secs(300);

type MakeRoom = Box<dyn Fn() + Send + Sync>;

/// The writer of one server.
pub struct Asr {
	pub(crate) cfg: AsrCfg,
	kept: Arc<Kept>,
	make_room: OnceLock<MakeRoom>,
}

/// The model, and the end of the last job if it is still in VRAM since then.
#[derive(Default)]
struct Kept {
	model: Mutex<Option<Model>>,
	since: Mutex<Option<Instant>>,
}

impl Kept {
	/// The model has done a job and stays: a thread frees its VRAM once nobody has wanted it for `stay`. (The caller
	/// has the model, as that thread when it does so.)
	fn stay(self: &Arc<Kept>, stay: Duration) {
		let last = lock(&self.since).replace(Instant::now());
		if last.is_some() {
			return;
		}
		let kept = self.clone();
		std::thread::spawn(move || loop {
			let left = |k: &Kept| {
				let since = lock(&k.since).map_or(stay, |s| s.elapsed());
				stay.saturating_sub(since)
			};
			std::thread::sleep(left(&kept));
			let model = lock(&kept.model);
			if left(&kept).is_zero() {
				*lock(&kept.since) = None;
				if model.as_ref().is_some_and(Model::leave) {
					eprintln!("transcribe: out of VRAM again");
				}
				return;
			}
		});
	}
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
	m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a call asks for.
#[derive(Debug)]
pub(crate) struct Job {
	sounds: Arc<[Source]>,
	/// the recordings' names for messages
	names: Vec<String>,
	format: Format,
	o: Options,
	/// whether the text is in the answer though it is saved
	text: bool,
}

/// The tool's name, and the model's for a list of models.
pub(crate) const TOOL: &str = "transcribe_audio";
pub(crate) const ID: &str = "cohere-transcribe-2.0";
/// Recordings of a call at most.
const MOST: usize = 200;

impl Asr {
	pub(crate) fn new(cfg: AsrCfg) -> Asr {
		Asr {
			cfg,
			kept: Arc::default(),
			make_room: OnceLock::new(),
		}
	}

	/// Set what runs before each job, once no chat request runs.
	pub(crate) fn on_job(&self, f: impl Fn() + Send + Sync + 'static) {
		let _ = self.make_room.set(Box::new(f));
	}

	/// What is said in `sounds`, once the devices are free. `tell(done, all, message)`: seconds of sound.
	fn listen(
		&self,
		sounds: &Arc<[Source]>,
		o: &Options,
		cancel: &AtomicBool,
		tell: &mut dyn FnMut(f64, f64, &str),
	) -> Result<Vec<Result<Transcript, String>>, String> {
		let t0 = Instant::now();
		let _devices = DEVICES.write().unwrap_or_else(|e| e.into_inner());
		let canceled = || match cancel.load(Ordering::Relaxed) {
			true => Err("canceled".to_string()),
			false => Ok(()),
		};
		canceled()?;
		if let Some(f) = self.make_room.get() {
			f();
		}
		let bar = quant::progress::Stages::start("transcribe");
		let mut opening = Opening::start(sounds.clone());
		let mut model = lock(&self.kept.model);
		let model = match &mut *model {
			Some(m) => m,
			none => {
				tell(0.0, 1.0, "loading the model");
				let mut new = Model::load(&self.cfg.dir, &mut |i, n| bar.update("load", i, n))?;
				new.stay(self.cfg.stays);
				eprintln!(
					"transcribe: model in RAM in {:.1} s",
					t0.elapsed().as_secs_f64()
				);
				none.insert(new)
			}
		};
		let (mut last, mut told) = (Progress::default(), Instant::now());
		let mut on = |p: Progress| {
			canceled()?;
			bar.update("listen", p.done as usize, p.all as usize);
			if told.elapsed().as_millis() > 1000 {
				told = Instant::now();
				let t = t0.elapsed().as_secs_f64();
				let text = format!("{:.0} of {:.0} s of sound ({t:.0} s)", p.done, p.all);
				tell(p.done, p.all, &text);
			}
			last = p;
			Ok(())
		};
		let mut all = model.listen(opening, o, &mut on);
		// (a card that was there since the last job may be lost meanwhile, by a new driver for instance)
		let was_there = lock(&self.kept.since).is_some();
		if all.is_err() && was_there && !cancel.load(Ordering::Relaxed) {
			opening = Opening::start(sounds.clone());
			all = model.listen(opening, o, &mut on);
		}
		let all = all?;
		if self.cfg.stays {
			self.kept.stay(STAY);
		}
		drop(bar);
		eprintln!(
			"transcribe: {} recordings, {:.1} s of sound, {} tokens in {:.1} s",
			sounds.len(),
			last.all,
			last.tokens,
			t0.elapsed().as_secs_f64()
		);
		Ok(all)
	}
}

/// The files that are read, with `ffmpeg` or without it.
fn kinds(ffmpeg: bool) -> &'static str {
	match ffmpeg {
		true => "WAV, FLAC, MP3, M4A, Opus and other sound files, and videos",
		false => "only WAV and FLAC files",
	}
}

/// What an MCP client is told.
pub(crate) fn instructions() -> String {
	let kinds = kinds(asr::convert::program().is_some());
	format!(
		"Local speech recognition with {} on this machine: {TOOL} writes down what is said in recordings ({kinds}, of any length, 14 languages) as text, as subtitles (SRT, WebVTT) or as JSON with the times of sentences and words, and finds when each word of a known text is said.",
		asr::NAME
	)
}

/// The tool's description, `path` that of `output_path`.
pub(crate) fn tool_json(path: &str) -> String {
	described(path, asr::convert::program().is_some())
}

fn described(path: &str, ffmpeg: bool) -> String {
	let read = match ffmpeg {
		true => format!("Reads {}.", kinds(true)),
		false => format!(
			"Reads {}: convert others first, e.g. ffmpeg -i in.mp4 out.flac.",
			kinds(false)
		),
	};
	let about = format!(
		"Write down what is said in recordings with {} (local speech recognition), or make subtitles of it, or find when each word of a known text is said. It does not tell speakers apart and does not translate. An hour of sound takes a few seconds. Returns the text or saves it to output_path. {read}",
		asr::NAME
	);
	let text = |d: &str| format!("{{\"type\":\"string\",\"description\":{}}}", jstr(d));
	let one_of = |all: Vec<String>, d: &str| {
		format!(
			"{{\"type\":\"string\",\"enum\":[{}],\"description\":{}}}",
			all.join(","),
			jstr(d)
		)
	};
	let codes = std::iter::once("auto").chain(LANGUAGES.iter().map(|l| l.0));
	let props = [
		("audio", format!(
			"{{\"type\":\"array\",\"items\":{{\"type\":\"string\"}},\"minItems\":1,\"maxItems\":{MOST},\"description\":{}}}",
			jstr("The recordings: absolute file paths or data: URLs. Give all of them in one call, that is faster.")
		)),
		("language", one_of(
			codes.map(jstr).collect(),
			"The language that is spoken in all of them. auto (default): the model finds out; name it for recordings of less than 4 seconds."
		)),
		("clean", format!(
			"{{\"type\":\"boolean\",\"description\":{}}}",
			jstr("true: leave out fillers such as \"uh\" and repeated words. Default false: every word as it is said.")
		)),
		("format", one_of(
			Format::NAMES.iter().map(|n| jstr(n)).collect(),
			"text (default): the text alone. srt, vtt: subtitles, of one recording. json: the text, its length in seconds, segments and words with their start and end in seconds."
		)),
		("text", text("What is said in the recording, if that is known: only the times of its words are looked for. For one recording, with the format json (default then), srt or vtt.")),
		("output_path", text(path)),
		("return", one_of(
			["text", "path", "both"].map(jstr).to_vec(),
			"text: return the text; path: only save it (default when output_path is given); both."
		)),
	];
	let props: Vec<String> = props
		.iter()
		.map(|(k, v)| format!("{}:{v}", jstr(k)))
		.collect();
	format!(
		"{{\"name\":\"{TOOL}\",\"title\":\"Transcribe audio\",\"description\":{},\"inputSchema\":{{\"type\":\"object\",\"properties\":{{{}}},\"required\":[\"audio\"]}}}}",
		jstr(&about),
		props.join(",")
	)
}

/// The recording that the argument `s` names, and its name for messages.
fn source(s: &str) -> Result<(Source, String), String> {
	if let Some(rest) = s.strip_prefix("data:") {
		let b = rest.split_once(";base64,");
		let (_, b) = b.ok_or("audio: a data: URL must be base64")?;
		let b = crate::base64_decode(b)?;
		return Ok((Source::Bytes(b), "a data: URL".into()));
	}
	if s.starts_with("http://") || s.starts_with("https://") {
		return Err("audio: remote URLs are not fetched; give a path or a data: URL".into());
	}
	let p = match s.starts_with("file://") {
		true => crate::mcp::uri_path(s).ok_or_else(|| format!("audio: {s}: no file URL"))?,
		false => PathBuf::from(s),
	};
	if !p.is_absolute() {
		return Err(format!("audio {s}: give an absolute path or a data: URL"));
	}
	Ok((Source::File(p), s.to_string()))
}

/// The job that the arguments `a` ask for; `ending`: that of `output_path`.
pub(crate) fn job_of(a: &Json, ending: &str) -> Result<Job, String> {
	let text = |k: &str| {
		let v = a.get(k).and_then(Json::as_str);
		v.filter(|v| !v.trim().is_empty())
	};
	let list: Vec<&Json> = match a.get("audio") {
		Some(Json::Arr(l)) => l.iter().collect(),
		// (some models give the one path alone)
		Some(s @ Json::Str(_)) => vec![s],
		_ => return Err("audio is required".into()),
	};
	if list.is_empty() || list.len() > MOST {
		return Err(format!("audio: 1 to {MOST} are possible"));
	}
	let known = text("text").map(|t| t.trim().to_string());
	let format = match text("format") {
		Some(f) => {
			let names = Format::NAMES.join(", ");
			Format::of(f).ok_or_else(|| format!("format {f:?}: want one of {names}"))?
		}
		None if known.is_some() => {
			let f = Format::of(ending).filter(|f| f.timed());
			f.unwrap_or(Format::Json)
		}
		None => Format::of(ending).unwrap_or_default(),
	};
	if known.is_some() && !format.timed() {
		return Err("text: its words' times need the format json, srt or vtt".into());
	}
	if list.len() > 1 && (known.is_some() || matches!(format, Format::Srt | Format::Vtt)) {
		return Err("subtitles and text are for one recording: call once for each".into());
	}
	let clean = match a.get("clean") {
		None | Some(Json::Null) => false,
		Some(Json::Bool(b)) => *b,
		Some(_) => return Err("clean: want true or false".into()),
	};
	let to = text("output_path").is_some();
	let back = match (text("return"), to) {
		(None, _) => !to,
		(Some("text" | "both"), _) => true,
		(Some("path"), true) => false,
		(Some("path"), false) => return Err("return: path needs output_path".into()),
		(Some(r), _) => return Err(format!("return {r:?}: want text, path or both")),
	};
	let (mut sounds, mut names) = (Vec::new(), Vec::new());
	for v in list {
		let (s, name) = source(v.as_str().ok_or("audio: want strings")?)?;
		sounds.push(s);
		names.push(name);
	}
	Ok(Job {
		sounds: sounds.into(),
		names,
		format,
		o: Options {
			language: Language::of(text("language").unwrap_or("auto"))?,
			clean,
			times: format.timed(),
			text: known,
		},
		text: back,
	})
}

/// Runs the job `j`, writes the text to `out` if that is given, and gives the parts of the answer.
/// `progress(seconds done, all, message)`.
pub(crate) fn run(
	m: &Asr,
	j: &Job,
	out: Option<&Path>,
	cancel: &AtomicBool,
	progress: &mut dyn FnMut(f64, f64, &str),
) -> Result<Vec<String>, String> {
	let t0 = Instant::now();
	let all = m.listen(&j.sounds, &j.o, cancel, progress)?;
	let (mut notes, mut good) = (Vec::new(), Vec::new());
	for (name, r) in j.names.iter().zip(&all) {
		match r {
			Ok(t) => {
				notes.extend(t.notes().iter().map(|n| format!("{name}: {n}.")));
				good.push((name.as_str(), t));
			}
			Err(e) => notes.push(format!(
				"{name}: not read: {}",
				e.replace(&format!("{name}: "), "")
			)),
		}
	}
	let (Some(first), l) = (good.first(), j.o.language) else {
		return Err(notes.join("\n"));
	};
	let text = match j.sounds.len() {
		1 => format::write(first.1, l, j.format),
		_ => format::together(&good, l, j.format)?,
	};
	let mut parts = Vec::new();
	if let Some(p) = out {
		std::fs::write(p, &text).map_err(|e| format!("{}: {e}", p.display()))?;
		let seconds: f64 = good.iter().map(|t| t.1.seconds).sum();
		notes.insert(
			0,
			format!(
				"Saved {}: {seconds:.0} s of sound, {} characters, {:.1} s.",
				p.display(),
				text.chars().count(),
				t0.elapsed().as_secs_f64()
			),
		);
	}
	if !notes.is_empty() {
		parts.push(notes.join("\n"));
	}
	if j.text {
		parts.push(match text.trim() {
			"" => "(nothing is said)".into(),
			t => t.to_string(),
		});
	}
	Ok(parts)
}

/// What a request to OpenAI's route asks for.
#[derive(Debug)]
struct Asked {
	sound: Vec<u8>,
	o: Options,
	/// `json`, `text`, `srt`, `verbose_json` or `vtt`
	format: String,
	words: bool,
	segments: bool,
	stream: bool,
}

/// `model`, `prompt` and `temperature` are taken and have no effect: there is one model, which takes no other
/// words and always writes the likeliest text. `transcript_mode` (`verbatim`, `clean`) is ours.
fn asked(content_type: &str, body: &[u8]) -> Result<Asked, String> {
	if !content_type.starts_with("multipart/form-data") {
		return Err("want multipart/form-data with the field file".into());
	}
	let mut parts = multipart(content_type, body)?;
	let file = parts.iter().position(|p| p.0 == "file");
	let file = file.ok_or("the field file is required")?;
	let sound = parts.swap_remove(file).2;
	let all = |k: &str| {
		let of = parts.iter().filter(|p| p.0 == k);
		of.map(|p| String::from_utf8_lossy(&p.2).trim().to_string())
			.filter(|v| !v.is_empty())
			.collect::<Vec<String>>()
	};
	let one = |k: &str| all(k).into_iter().next();
	let format = one("response_format").unwrap_or("json".into());
	let known = ["json", "text", "srt", "verbose_json", "vtt"];
	if !known.contains(&format.as_str()) {
		return Err(format!(
			"response_format {format:?}: want one of {}",
			known.join(", ")
		));
	}
	let mut fine = all("timestamp_granularities[]");
	fine.extend(all("timestamp_granularities"));
	if let Some(g) = fine.iter().find(|g| *g != "word" && *g != "segment") {
		return Err(format!(
			"timestamp_granularities {g:?}: want word or segment"
		));
	}
	let words = fine.iter().any(|g| g == "word");
	let clean = match one("transcript_mode").as_deref() {
		None | Some("verbatim") => false,
		Some("clean") => true,
		Some(m) => return Err(format!("transcript_mode {m:?}: want verbatim or clean")),
	};
	Ok(Asked {
		sound,
		o: Options {
			language: Language::of(&one("language").unwrap_or_default())?,
			clean,
			times: !matches!(format.as_str(), "json" | "text"),
			text: None,
		},
		segments: !words || fine.iter().any(|g| g == "segment"),
		words,
		format,
		stream: one("stream").as_deref() == Some("true"),
	})
}

/// The body of an answer, and its type.
fn answer(t: &Transcript, a: &Asked) -> (&'static str, String) {
	let l = a.o.language;
	match a.format.as_str() {
		"json" => (
			"application/json",
			format!("{{\"text\":{}}}", jstr(&t.text)),
		),
		"verbose_json" => (
			"application/json",
			format!(
				"{{\"task\":\"transcribe\",{}}}",
				format::fields(t, l, a.words, a.segments)
			),
		),
		"srt" => ("application/x-subrip", format::write(t, l, Format::Srt)),
		"vtt" => ("text/vtt", format::write(t, l, Format::Vtt)),
		_ => ("text/plain", t.text.clone() + "\n"),
	}
}

/// `POST /v1/audio/transcriptions`.
pub(crate) fn handle(
	w: &mut dyn Write,
	m: &Asr,
	content_type: &str,
	body: &[u8],
) -> std::io::Result<()> {
	let mut a = match asked(content_type, body) {
		Ok(a) => a,
		Err(e) => return write_error(w, 400, &e),
	};
	let sound = Arc::from([Source::Bytes(std::mem::take(&mut a.sound))]);
	let never = AtomicBool::new(false);
	let all = m.listen(&sound, &a.o, &never, &mut |_, _, _| ());
	let t = match all.map(|mut a| a.remove(0)) {
		Ok(Ok(t)) => t,
		// (a recording that cannot be read is the client's, the rest is ours)
		Ok(Err(e)) => return write_error(w, 400, &e),
		Err(e) => {
			let body = format!(
				"{{\"error\":{{\"type\":\"server_error\",\"message\":{}}}}}",
				jstr(&e)
			);
			return respond_json(w, 500, "Internal Server Error", &body);
		}
	};
	t.notes().iter().for_each(|n| eprintln!("transcribe: {n}"));
	if a.stream && a.format == "json" {
		let text = jstr(&t.text);
		w.write_all(crate::SSE_HEAD)?;
		for ev in [
			format!("{{\"type\":\"transcript.text.delta\",\"delta\":{text}}}"),
			format!("{{\"type\":\"transcript.text.done\",\"text\":{text}}}"),
		] {
			let ev = format!("data: {ev}\n\n");
			w.write_all(format!("{:x}\r\n{ev}\r\n", ev.len()).as_bytes())?;
		}
		w.write_all(b"0\r\n\r\n")?;
		return w.flush();
	}
	let (kind, body) = answer(&t, &a);
	let head = format!(
		"HTTP/1.1 200 OK\r\nContent-Type: {kind}; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
		body.len()
	);
	w.write_all(head.as_bytes())?;
	w.write_all(body.as_bytes())?;
	w.flush()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn arguments() {
		let file = if cfg!(windows) { "C:/a.wav" } else { "/a.wav" };
		let of = |a: &str, e: &str| job_of(&Json::parse(a.as_bytes()).unwrap(), e);
		let with = |more: &str, e: &str| of(&format!("{{\"audio\":[\"{file}\"]{more}}}"), e);
		let j = with("", "").unwrap();
		assert!(j.text && !j.o.times && j.format == Format::Text && j.names == [file]);
		assert_eq!(
			of(&format!("{{\"audio\":\"{file}\"}}"), "").unwrap().names,
			[file]
		);
		let j = with(
			r#","language":"de","clean":true,"output_path":"a.srt""#,
			"srt",
		)
		.unwrap();
		assert!(!j.text && j.o.times && j.o.clean && j.format == Format::Srt);
		assert_eq!(j.o.language.map(|l| l.code()), Some("de"));
		// the times of a known text
		let j = with(r#","text":" a b ""#, "").unwrap();
		assert_eq!((j.format, j.o.text.as_deref()), (Format::Json, Some("a b")));
		let j = of(r#"{"audio":["data:audio/wav;base64,AAAA"]}"#, "").unwrap();
		assert!(matches!(&j.sounds[0], Source::Bytes(b) if b == &[0; 3]));
		for (more, e) in [
			(r#","format":"doc""#, "want one of text"),
			(r#","language":"xx""#, "want auto or one of"),
			(r#","text":"a","format":"text""#, "need the format"),
			(r#","clean":"yes""#, "true or false"),
			(r#","return":"path""#, "needs output_path"),
		] {
			let got = with(more, "").unwrap_err();
			assert!(got.contains(e), "{more}: {got}");
		}
		for (a, e) in [
			("{}".to_string(), "audio is required"),
			(r#"{"audio":[]}"#.into(), "1 to"),
			(r#"{"audio":["a.wav"]}"#.into(), "absolute path"),
			(r#"{"audio":["https://a/b.wav"]}"#.into(), "not fetched"),
			(
				format!(r#"{{"audio":["{file}","{file}"],"format":"vtt"}}"#),
				"one recording",
			),
		] {
			let got = of(&a, "").unwrap_err();
			assert!(got.contains(e), "{a}: {got}");
		}
	}

	#[test]
	fn the_tool_is_json() {
		let about = |ffmpeg| {
			let t = Json::parse(described("where", ffmpeg).as_bytes()).unwrap();
			t.get("description")
				.and_then(Json::as_str)
				.unwrap()
				.to_string()
		};
		assert!(about(false).contains("only WAV and FLAC files: convert"));
		assert!(about(true).contains("and videos.") && !about(true).contains("convert"));
		let t = Json::parse(tool_json("where").as_bytes()).unwrap();
		assert_eq!(t.get("name").and_then(Json::as_str), Some(TOOL));
		let p = t.get("inputSchema").and_then(|s| s.get("properties"));
		let l = p
			.and_then(|p| p.get("language"))
			.and_then(|t| t.get("enum"));
		assert_eq!(l.and_then(Json::as_array).map(|a| a.len()), Some(15));
	}

	fn form(fields: &[(&str, &str)]) -> Result<Asked, String> {
		let mut b = String::new();
		for (k, v) in fields {
			let file = if *k == "file" {
				"; filename=\"a.wav\""
			} else {
				""
			};
			b += &format!(
				"--X\r\nContent-Disposition: form-data; name=\"{k}\"{file}\r\n\r\n{v}\r\n"
			);
		}
		asked(
			"multipart/form-data; boundary=X",
			(b + "--X--\r\n").as_bytes(),
		)
	}

	#[test]
	fn requests() {
		let a = form(&[("model", "whisper-1"), ("file", "abc"), ("language", "en")]).unwrap();
		assert_eq!(
			(a.sound.as_slice(), a.format.as_str()),
			(&b"abc"[..], "json")
		);
		assert!(!a.o.times && !a.stream && a.o.language.is_some());
		let a = form(&[
			("file", "abc"),
			("response_format", "verbose_json"),
			("timestamp_granularities[]", "word"),
			("transcript_mode", "clean"),
		]);
		let a = a.unwrap();
		assert!(a.o.times && a.words && !a.segments && a.o.clean);
		assert!(
			form(&[("file", "a"), ("response_format", "srt")])
				.unwrap()
				.o
				.times
		);
		for (f, e) in [
			(&[("model", "a")][..], "file is required"),
			(
				&[("file", "a"), ("response_format", "doc")],
				"want one of json",
			),
			(&[("file", "a"), ("language", "xx")], "want auto"),
			(
				&[("file", "a"), ("timestamp_granularities[]", "line")],
				"word or segment",
			),
		] {
			let got = form(f).unwrap_err();
			assert!(got.contains(e), "{got}");
		}
		assert!(asked("application/json", b"{}")
			.unwrap_err()
			.contains("multipart"));
	}

	#[test]
	fn answers() {
		let t = Transcript {
			text: "a \"b\"".into(),
			seconds: 1.5,
			..Transcript::default()
		};
		let mut a = form(&[("file", "x")]).unwrap();
		assert_eq!(answer(&t, &a).1, r#"{"text":"a \"b\""}"#);
		a.format = "text".into();
		assert_eq!(answer(&t, &a), ("text/plain", "a \"b\"\n".into()));
		a.format = "verbose_json".into();
		let j = Json::parse(answer(&t, &a).1.as_bytes()).unwrap();
		assert_eq!(j.get("duration").and_then(Json::as_f64), Some(1.5));
		assert!(j.get("segments").is_some() && j.get("words").is_none());
	}
}
