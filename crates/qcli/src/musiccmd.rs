//! `qcli MUSIC.card --txt2music DESCRIPTION -o FILE.flac`: one song on the discrete GPU without a
//! server, or its score alone. Beside the sound go the score (`.abc`), with `--midi` what is played
//! (`.mid`), and what a retake needs (`.song`). `--score FILE.abc -o FILE.mid` makes a MIDI file without the model.

use std::path::Path;

/// Options that take a value, and the others.
const USAGE: &str = "usage: <music.card> --txt2music DESCRIPTION -o FILE.flac|.wav|.abc|.mid [--lyrics FILE|TEXT] [--duration S] [--bpm N] [--key K] [--metre N] [--language CODE] [--score FILE.abc | --no-score] [--midi] [--print-text] [--seed N] [--steps N] [--noise-filter off|balanced|strong] [--progress]
       <music.card> --retake FILE.song --from S -o FILE.flac|.wav [--duration S] [--midi] [--print-text] [--seed N] [--steps N] [--noise-filter off|balanced|strong] [--progress]
       <music.card> --score FILE.abc -o FILE.mid [--bpm N]";

#[cfg(not(feature = "vulkan"))]
pub fn main(_: &str, _: &[String]) -> i32 {
	let _ = (USAGE, Path::new(""));
	eprintln!("error: this program was built without the feature `vulkan`");
	1
}

/// The file `v`, or `v` itself if there is none.
#[cfg(feature = "vulkan")]
fn file_or(v: String) -> Result<String, String> {
	match Path::new(&v).is_file() {
		true => std::fs::read_to_string(&v).map_err(|e| format!("{v}: {e}")),
		false => Ok(v),
	}
}

/// Run it; the process exit code.
#[cfg(feature = "vulkan")]
pub fn main(card: &str, args: &[String]) -> i32 {
	match run(Path::new(card), args) {
		Ok(()) => 0,
		Err(e) => {
			eprintln!("error: {e}");
			1
		}
	}
}

#[cfg(feature = "vulkan")]
fn run(card: &Path, args: &[String]) -> Result<(), String> {
	use std::io::Write;

	use musicgen::job::{generate, Options};
	use musicgen::stages::Song;
	use musicgen::state::State;
	use quant::progress;

	let mut o = Options::default();
	let r = &mut o.request;
	r.abc = true;
	let (mut out, mut seed, mut from, mut old) = (None, None, None, None);
	let mut print = false;
	let mut it = args.iter();
	while let Some(a) = it.next() {
		let mut val = || {
			it.next()
				.cloned()
				.ok_or_else(|| format!("{a} needs a value\n{USAGE}"))
		};
		let number = |v: String| {
			let n = v.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0);
			n.ok_or_else(|| format!("{a} {v}: want a number"))
		};
		match a.as_str() {
			"--txt2music" => r.caption = val()?,
			"-o" | "--out" => out = Some(val()?),
			"--lyrics" => r.lyrics = file_or(val()?)?,
			"--duration" => r.seconds = Some(number(val()?)?),
			"--bpm" => r.bpm = Some(number(val()?)?),
			"--key" => {
				let k = val()?;
				let key = musicgen::plan::key(&k);
				r.key =
					Some(key.ok_or_else(|| format!("--key {k}: want one as Bb, F#m or C minor"))?);
			}
			"--metre" => r.metre = Some(number(val()?)? as u32),
			"--language" => r.language = Some(val()?),
			"--score" => {
				let p = val()?;
				let t = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?;
				r.score = Some(t.replace("\r\n", "\n"));
			}
			"--no-score" => r.abc = false,
			"--midi" => o.midi = true,
			"--print-text" => print = true,
			"--seed" => seed = Some(number(val()?)? as u64),
			"--steps" => o.steps = number(val()?)? as usize,
			"--noise-filter" => o.filter = musicgen::filter::Level::of(&val()?)?,
			"--retake" => old = Some(State::read(Path::new(&val()?))?),
			"--from" => from = Some(number(val()?)?),
			"--progress" => progress::set_enabled(true),
			a => return Err(format!("unknown option {a}\n{USAGE}")),
		}
	}
	let out = out.ok_or_else(|| format!("no -o FILE\n{USAGE}"))?;
	let out = Path::new(&out);
	o.retake = match (old, from) {
		(None, None) => None,
		(Some(s), Some(f)) => Some((s, f)),
		_ => return Err("--retake FILE.song and --from SECONDS go together".into()),
	};
	o.file(&out.extension().unwrap_or_default().to_string_lossy());
	o.check()?;
	if let Some(midi) = o.converted() {
		std::fs::write(out, midi?).map_err(|e| format!("{}: {e}", out.display()))?;
		eprintln!("[music] {}: from the score", out.display());
		return Ok(());
	}
	if o.retake.is_none() && o.request.caption.trim().is_empty() {
		return Err(format!("no description\n{USAGE}"));
	}
	if !o.score_only {
		musicgen::wave::Form::of(out)?;
	}
	o.request.seed = seed.unwrap_or_else(|| {
		let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
		t.map_or(0, |d| d.as_nanos() as u64) % 1_000_000_007
	});

	let t0 = std::time::Instant::now();
	// (to open the counters takes a while)
	let e0 = std::thread::spawn(quant::energy::now);
	let bar = progress::Stages::start("music");
	let mut last = String::new();
	let mut on = |stage: &str, i, n| {
		bar.update(stage, i, n);
		if last != stage && !progress::enabled() {
			let t = progress::fmt_secs(t0.elapsed().as_secs_f64(), 1);
			eprintln!("[music] {stage} ({t})");
			last = stage.into();
		}
		Ok(())
	};
	let mut written = |s: &Song| {
		if print {
			progress::clear();
			// (a reader that has gone does not end the song)
			let mut to = std::io::stdout();
			let _ = to.write_all(s.texts().as_bytes()).and_then(|_| to.flush());
		}
	};
	let done = generate(card, &o, &mut on, &mut written);
	drop(bar);
	let made = done?;
	let song = &made.state.song;
	if !print {
		eprintln!("{}", song.plan);
	}
	made.save(out)?;
	let midi = match o.midi {
		true => made.save_midi(out).map(|_| ()),
		false => Ok(()),
	};
	let midi = midi.map_err(|e| format!("no MIDI file: {e}"));
	if o.score_only {
		eprintln!("[music] {}: seed {}", out.display(), made.state.seed);
		return midi;
	}
	let t = t0.elapsed().as_secs_f64();
	let e = e0.join().unwrap_or_default();
	let e = quant::energy::now().since(&e);
	let [lm, dit, dec] = made.secs;
	eprintln!(
		"[music] {}: {:.1} s of music, seed {}, in {t:.1} s: language model {lm:.1} s, transformer {dit:.1} s, decoder {dec:.1} s",
		out.display(),
		song.seconds(),
		made.state.seed
	);
	if let Some(j) = e.total() {
		eprintln!(
			"[eff] {:.2} kJ (discrete GPU {:.2}), {:.0} W",
			j / 1e3,
			e.gpu.unwrap_or(0.0) / 1e3,
			j / t
		);
	}
	midi
}

/// `qcli ACE_MUSIC_DIR --card-build OUT`.
pub fn card_build(dir: &str, out: Option<&String>) -> i32 {
	#[cfg(feature = "vulkan")]
	{
		let Some(out) = out else {
			eprintln!("usage: <checkpoint-dir> --card-build OUT");
			return 2;
		};
		let t = std::time::Instant::now();
		let say = &mut |s: &str| eprintln!("[{:6.1}] {s}", t.elapsed().as_secs_f64());
		match musicgen::job::build(Path::new(dir), Path::new(out), say) {
			Ok(()) => 0,
			Err(e) => {
				eprintln!("card build: {e}");
				1
			}
		}
	}
	#[cfg(not(feature = "vulkan"))]
	{
		let _ = (dir, out);
		eprintln!("card build: this program was built without the feature `vulkan`");
		1
	}
}
