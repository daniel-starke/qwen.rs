//! Music generation on the server (`docs/music.md` "Server"): the model named by `--music-model` is
//! loaded for each job and dropped after it. A job holds the devices alone, as an image job does
//! ([`DEVICES`]). MCP (`mcp.rs`) runs the jobs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use musicgen::filter::Level;
use musicgen::job::{self, Options};
use musicgen::stages::Song;
use musicgen::state::State;

use crate::images::{random_seed, DEVICES};
use crate::{jstr, Json};

/// What `--music-model` configures.
#[derive(Clone, Debug)]
pub struct MusicCfg {
	/// The model's `music.card`.
	pub card: PathBuf,
	/// Directories an MCP client may write into besides its roots.
	pub out_dirs: Vec<PathBuf>,
}

type MakeRoom = Box<dyn Fn() + Send + Sync>;

/// Music generation of one server.
pub struct Music {
	pub(crate) cfg: MusicCfg,
	make_room: OnceLock<MakeRoom>,
}

/// What a call asks for.
#[derive(Default)]
pub(crate) struct Job {
	pub make: Options,
	/// the plan, the score and the transformer's texts in the answer
	pub texts: bool,
}

/// The tool's name.
pub(crate) const TOOL: &str = "generate_music";
/// The stages of a job in their order, as `musicgen` names them.
const STAGES: [&str; 5] = ["plan", "score", "music", "transformer", "decoder"];

impl Music {
	pub(crate) fn new(cfg: MusicCfg) -> Music {
		Music {
			cfg,
			make_room: OnceLock::new(),
		}
	}

	/// Set what runs before each job, once no chat request runs.
	pub(crate) fn on_job(&self, f: impl Fn() + Send + Sync + 'static) {
		let _ = self.make_room.set(Box::new(f));
	}
}

/// What an MCP client is told.
pub(crate) fn instructions() -> String {
	format!(
		"Local music generation with {} on this machine: generate_music makes a song with vocals or an instrumental from a description and lyrics, as a 48 kHz stereo file, with its score in ABC notation beside it. A minute of music takes about 8 seconds.",
		job::NAME
	)
}

/// The tool's description, `path` that of `output_path`.
pub(crate) fn tool_json(path: &str) -> String {
	let about = format!(
		"Generate a song or an instrumental with {} (local). Saves the sound to output_path (.flac or .wav), the score beside it (.abc) and a .song file for retakes. With an output_path that ends in .abc only the score is written, which can be edited and given back as score; with one that ends in .mid the score also as a MIDI file, or a given score turned into one without the model.",
		job::NAME
	);
	let text = |d: &str| format!("{{\"type\":\"string\",\"description\":{}}}", jstr(d));
	let number = |d: &str| format!("{{\"type\":\"number\",\"description\":{}}}", jstr(d));
	let flag = |d: &str| format!("{{\"type\":\"boolean\",\"description\":{}}}", jstr(d));
	let props = [
		("description", text("The music in a sentence or two of English: genre, mood, instruments, tempo, the voice (e.g. \"warm acoustic folk, fingerpicked guitar, soft female vocal\"). Required unless retake_song is given.")),
		("lyrics", text("The words, each part under a mark like [Verse 1], [Chorus], [Bridge], [Guitar Solo], [Outro]. Any language. Without words the piece is instrumental.")),
		("duration", number("Seconds, up to 600. The model chooses when absent.")),
		("bpm", number("Tempo.")),
		("key", text("Key, e.g. C minor, F# major, Bb.")),
		("beats", number("Beats of a bar, e.g. 3 or 4.")),
		("language", text("The lyrics' language as a code, e.g. en, de, ja.")),
		("score", text("A score in ABC notation to follow; its tempo, key and metre count. Without it the model writes one.")),
		("seed", "{\"type\":\"integer\",\"description\":\"Seed for a reproducible song (random when absent; returned).\"}".into()),
		("retake_song", text("Absolute path of a .song file: go on with that song from retake_from on, with another seed.")),
		("retake_from", number("Seconds of retake_song to keep.")),
		("noise_filter", format!("{{\"type\":\"string\",\"enum\":[{}],\"description\":{}}}", Level::NAMES.map(jstr).join(","), jstr("How much of the decoder's synthetic noise on voices is taken out: balanced by default, strong for a voice that still sounds noisy."))),
		("midi", flag("Also save what is played as a MIDI file (.mid) beside the sound and in time with it: melodies, chords, bass and drums on tracks of their own, with their loudness, tempo, key, metre and section markers. Made by filtering the sound with the score's help: single notes may be wrong.")),
		("return_text", flag("Return the texts written on the way to the music: the plan, the whole score in ABC notation, and the description and lyrics as the transformer is told them. By default only the plan is returned.")),
		("output_path", text(path)),
	];
	let props: Vec<String> = props
		.iter()
		.map(|(k, v)| format!("{}:{v}", jstr(k)))
		.collect();
	format!(
		"{{\"name\":\"{TOOL}\",\"title\":\"Generate music\",\"description\":{},\"inputSchema\":{{\"type\":\"object\",\"properties\":{{{}}},\"required\":[\"output_path\"]}}}}",
		jstr(&about),
		props.join(",")
	)
}

/// The job that the arguments `a` ask for; the sound goes to a file with the extension `ext`.
pub(crate) fn job_of(a: &Json, ext: &str) -> Result<Job, String> {
	let text = |k: &str| {
		let v = a.get(k).and_then(Json::as_str);
		v.filter(|v| !v.trim().is_empty()).map(String::from)
	};
	let number = |k: &str| match a.get(k).and_then(Json::as_f64) {
		Some(v) if v.is_finite() && v >= 0.0 => Ok(Some(v)),
		Some(v) => Err(format!("{k}: {v} is out of range")),
		None => Ok(None),
	};
	let key = text("key").map(|k| {
		let v = musicgen::plan::key(&k);
		v.ok_or_else(|| format!("key {k:?}: want one as C minor, F# major or Bb"))
	});
	let flag = |k: &str| a.get(k).and_then(Json::as_bool).unwrap_or(false);
	let mut o = Options {
		midi: flag("midi"),
		..Options::default()
	};
	o.file(ext);
	if let Some(f) = text("noise_filter") {
		o.filter = Level::of(&f)?;
	}
	let r = &mut o.request;
	r.caption = text("description").unwrap_or_default();
	r.lyrics = text("lyrics").unwrap_or_default();
	r.seconds = number("duration")?;
	r.bpm = number("bpm")?;
	r.key = key.transpose()?;
	r.metre = number("beats")?.map(|v| v as u32);
	r.language = text("language");
	r.score = text("score").map(|s| s.replace("\r\n", "\n"));
	r.abc = true;
	r.seed = number("seed")?.map_or_else(random_seed, |s| s as u64);
	o.retake = match (text("retake_song"), number("retake_from")?) {
		(None, _) => None,
		(Some(_), None) => return Err("retake_song needs retake_from".into()),
		(Some(p), Some(from)) => {
			let p = Path::new(&p);
			if !p.is_absolute() {
				return Err(format!(
					"retake_song {}: give an absolute path",
					p.display()
				));
			}
			Some((State::read(p)?, from))
		}
	};
	if !["flac", "wav", "abc", "mid"].contains(&ext) {
		return Err("output_path: want a .flac, .wav, .abc or .mid file".into());
	}
	o.check()?;
	if o.retake.is_none() && o.request.caption.is_empty() && o.converted().is_none() {
		return Err("description is required".into());
	}
	Ok(Job {
		make: o,
		texts: flag("return_text"),
	})
}

/// Runs the job `j` and writes its files; what the client is told of it. `progress(at, message)`: `at`
/// counts up to [`TOTAL`].
pub(crate) fn run(
	m: &Music,
	j: &Job,
	out: &Path,
	cancel: &AtomicBool,
	progress: &mut dyn FnMut(f64, &str),
) -> Result<String, String> {
	let t0 = Instant::now();
	let o = &j.make;
	if let Some(midi) = o.converted() {
		std::fs::write(out, midi?).map_err(|e| format!("{}: {e}", out.display()))?;
		return Ok(format!(
			"Saved {}: the score as a MIDI file.",
			out.display()
		));
	}
	let _devices = DEVICES.write().unwrap_or_else(|e| e.into_inner());
	if cancel.load(Ordering::Relaxed) {
		return Err("canceled".into());
	}
	if let Some(f) = m.make_room.get() {
		f();
	}
	let bar = quant::progress::Stages::start("music");
	let (mut last, mut at) = ((String::new(), Instant::now()), 0f64);
	let mut on = |stage: &str, i, n| {
		if cancel.load(Ordering::Relaxed) {
			return Err("canceled".into());
		}
		bar.update(stage, i, n);
		// (a stage may have hundreds of steps a second)
		if last.0 != stage || last.1.elapsed().as_millis() > 500 {
			last = (stage.into(), Instant::now());
			// (while a part is loaded it stays where it is)
			let done = if n > 0 { i as f64 / n as f64 } else { 0.0 };
			let now = STAGES.iter().position(|s| *s == stage);
			at = at.max(now.map_or(0.0, |s| s as f64 + done));
			let t = t0.elapsed().as_secs_f64();
			progress(at, &format!("{stage} ({t:.0} s)"));
		}
		Ok(())
	};
	let made = job::generate(&m.cfg.card, o, &mut on, &mut |_: &Song| ());
	drop(bar);
	let made = made?;
	let mut files = made.save(out)?;
	// (the song is there without it)
	let mut without = String::new();
	if o.midi {
		match made.save_midi(out) {
			Ok(p) => files.push(p),
			Err(e) => without = format!("No MIDI file: {e}.\n"),
		}
	}
	let files: Vec<String> = files.iter().map(|p| p.display().to_string()).collect();
	let (s, t) = (&made.state.song, t0.elapsed().as_secs_f64());
	let what = match o.score_only {
		true => "score".into(),
		false => format!("{:.1} s of music", s.seconds()),
	};
	eprintln!("music: {what}, seed {} in {t:.1} s", made.state.seed);
	let texts = match j.texts {
		true => s.texts(),
		false => format!("The model's plan:\n{}", s.plan),
	};
	Ok(format!(
		"Saved {}: {what}, seed {}, {t:.1} s.\n{without}{texts}",
		files.join(", "),
		made.state.seed
	))
}

/// Where the progress of [`run`] ends.
pub(crate) const TOTAL: f64 = STAGES.len() as f64;

#[cfg(test)]
mod tests {
	use super::*;

	fn of(a: &str, ext: &str) -> Result<Job, String> {
		job_of(&Json::parse(a.as_bytes()).unwrap(), ext)
	}

	#[test]
	fn arguments() {
		let o = of(
			r#"{"description":"folk","lyrics":"la","duration":60,"key":"Bbm","beats":3,"seed":7}"#,
			"flac",
		);
		let j = o.unwrap();
		let (o, r) = (&j.make, &j.make.request);
		assert!(!j.texts && !o.midi);
		assert_eq!((r.seconds, r.metre, r.seed), (Some(60.0), Some(3), 7));
		assert_eq!(r.key.as_deref(), Some("B♭ minor"));
		assert!(r.abc && !o.score_only);
		assert_eq!(o.filter, Level::Balanced);
		let o = of(r#"{"description":"folk"}"#, "abc").unwrap().make;
		assert!(o.score_only && !o.midi);
		let o = of(r#"{"description":"folk"}"#, "mid").unwrap().make;
		assert!(o.score_only && o.midi && o.converted().is_none());
		let o = of(r#"{"score":"K:C\nc|"}"#, "mid").unwrap().make;
		assert!(o.converted().unwrap().is_ok());
		let j = of(
			r#"{"description":"folk","noise_filter":"off","midi":true,"return_text":true}"#,
			"wav",
		);
		let j = j.unwrap();
		assert!(j.texts && j.make.midi && !j.make.score_only);
		assert_eq!(j.make.filter, Level::Off);
		for (a, ext, e) in [
			(r#"{"lyrics":"la"}"#, "flac", "description is required"),
			(r#"{"description":"a"}"#, "mp3", ".flac, .wav, .abc or .mid"),
			(r#"{"description":"a","key":"H"}"#, "wav", "key"),
			(
				r#"{"description":"a","noise_filter":"on"}"#,
				"wav",
				"noise filter",
			),
			(
				r#"{"description":"a","score":"X:1"}"#,
				"abc",
				"the model writes",
			),
			(r#"{"retake_song":"a.song"}"#, "wav", "retake_from"),
			(
				r#"{"retake_song":"a.song","retake_from":3}"#,
				"wav",
				"absolute",
			),
			(
				r#"{"description":"a","duration":-1}"#,
				"wav",
				"out of range",
			),
		] {
			let got = of(a, ext).err().unwrap();
			assert!(got.contains(e), "{a}: {got}");
		}
	}

	#[test]
	fn the_tool_is_json() {
		let t = Json::parse(tool_json("where").as_bytes()).unwrap();
		assert_eq!(t.get("name").and_then(Json::as_str), Some(TOOL));
		let p = t
			.get("inputSchema")
			.and_then(|s| s.get("properties"))
			.unwrap();
		assert!(p.get("lyrics").is_some() && p.get("output_path").is_some());
		for k in ["midi", "return_text"] {
			let t = p.get(k).and_then(|k| k.get("type")).and_then(Json::as_str);
			assert_eq!(t, Some("boolean"), "{k}");
		}
	}
}
