//! The parts of ACE Music v1 Flash against dumps of the original program.
//!
//! ```text
//! acecheck enc MODELS DIR       both text encoders
//! acecheck dit MODELS DIR SEED [w]  the latent of a song, `w`: and every layer of its first evaluation
//! acecheck dit16 MODELS DIR SEED [w]  the same in f16
//! acecheck dit-song MODELS FILE.song [SECONDS [w]]  the latent of a song of our own (its first seconds) against
//!     f16's, `w`: and every layer of its first evaluation, where both have the same input
//! acecheck lm  MODELS DIR       the language model's float forward
//! acecheck dec MODELS DIR       the sound of the dump's latent
//! acecheck lm-build MODELS OUT FORMAT SONG...   the language model, calibrated on songs (JSON, or one .ids)
//! acecheck lm-check MODELS OUT SONG...          its logits against the checkpoint's
//! acecheck lm-ref MODELS REF SONG...            reference points for `chat`'s q35check
//! acecheck lm-write LM OUT LIST                  songs of a list by the build LM (`calib/songs.txt`)
//! acecheck lm-draw LM - LIST                 whether music tokens that the card draws are the host's sampler's
//! acecheck render MODELS OUT.flac SONG            the sound of a song's music tokens (JSON)
//! acecheck filter IN.f32 OUT.f32 off|balanced|strong   the noise filter on a sound, left and right by turns
//! acecheck midi SONG.song IN.f32 OUT.mid        the MIDI file of what is played in a sound, left and right by turns
//! acecheck lm-prompt LM - SONG...                whether the music's prompt has the original's tokens
//! ```

use cardbuild::gpu::Gpu;
use cardbuild::qwen35::build::{Format, Formats, DECIDED};
use cardbuild::qwen35::looped;
use cardbuild::st::{parse_json, Json};
use musicgen::cond::Condition;
use musicgen::decoder::Decoder;
use musicgen::dit::{off, Dit};
use musicgen::filter::{Filter, Level};
use musicgen::flow::Sampler::{Midpoint, Multistep};
use musicgen::flow::STEPS;
use musicgen::lm::Lm;
use musicgen::stages::{Request, Song, Stages, Writer};
use musicgen::{noise, wave};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn floats(p: &Path) -> Vec<f32> {
	let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
	let one = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
	b.chunks_exact(4).map(one).collect()
}

fn ids(p: &Path) -> Vec<u32> {
	floats(p).iter().map(|v| v.to_bits()).collect()
}

/// What is played in the sound `x` of the song `song`, as a MIDI file.
fn midi(song: &Path, x: &Path, out: &str) -> Result<(), String> {
	let (s, x) = (musicgen::state::State::read(song)?, floats(x));
	let t = Instant::now();
	let m = s.song.midi(&x)?;
	println!("{:.2} s", t.elapsed().as_secs_f64());
	std::fs::write(out, m).map_err(|e| format!("{out}: {e}"))
}

fn language(models: &Path, dir: &Path) -> Result<(), String> {
	let (ck, d, lo) = musicgen::lm::open(&models.join("lm"))?;
	println!(
		"{:.2e} off: random rows",
		off(&lo.initial, &floats(&dir.join("initial.f32")))
	);
	let t = ids(&dir.join("ids.i32"));
	let h = looped::forward(&ck, d, &lo, &t, &mut |v, x| {
		println!(
			"{:.2e} off: visit {v}",
			off(x, &floats(&dir.join(format!("L{v}.f32"))))
		);
		Ok(())
	})?;
	println!(
		"{:.2e} off: head's input",
		off(&h, &floats(&dir.join("H.f32")))
	);
	Ok(())
}

/// The plan's first and last token.
const PLAN: [u32; 2] = [248068, 248069];

/// A song of the original program: all of its tokens, and which positions foretell its parts.
fn song(p: &str) -> Result<looped::Part, String> {
	let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
	let j = parse_json(&b)?;
	let list = |k: &str| -> Vec<u32> {
		let v = j.get(k).map_or(&[][..], Json::arr);
		v.iter().filter_map(Json::num).map(|v| v as u32).collect()
	};
	let mut ids = list("prefix");
	let n = ids.len();
	ids.extend(list("ids"));
	let at = |t: u32| {
		ids.iter()
			.position(|&i| i == t)
			.ok_or(format!("{p}: no plan"))
	};
	let (a, b) = (at(PLAN[0])?, at(PLAN[1])?);
	Ok(looped::Part {
		name: Path::new(p)
			.file_stem()
			.unwrap_or_default()
			.to_string_lossy()
			.into(),
		parts: vec![
			("plan", a..b),
			("score", b..n - 1),
			("music", n - 1..ids.len() - 1),
		],
		ids,
	})
}

fn json(p: &str) -> Result<Json, String> {
	parse_json(&std::fs::read(p).map_err(|e| format!("{p}: {e}"))?)
}

/// The text `k` of `j`.
fn text(j: &Json, k: &str) -> String {
	j.get(k).and_then(Json::str).unwrap_or("").into()
}

fn render(models: &Path, out: &Path, songs: &[String]) -> Result<(), String> {
	let [p] = songs else {
		return Err("no song".into());
	};
	let j = json(p)?;
	let c = j.get("condition").ok_or("no condition")?;
	let may = |k: &str| match c.get(k) {
		Some(Json::Null) | None => None,
		Some(v) => v.str().map(String::from).or(v.num().map(|n| n.to_string())),
	};
	let c = Condition {
		caption: text(c, "caption"),
		lyrics: text(c, "lyrics"),
		seconds: c.get("duration_seconds").and_then(Json::num).unwrap_or(0.0),
		bpm: may("bpm"),
		metre: may("timesignature"),
		key: may("keyscale"),
		language: may("vocal_language"),
	};
	let codes = j.get("music_tokens").map_or(&[][..], Json::arr);
	let codes: Vec<u32> = codes
		.iter()
		.filter_map(Json::num)
		.map(|v| v as u32)
		.collect();
	let seed = j
		.get("options")
		.and_then(|o| o.get("seed"))
		.and_then(Json::num);
	let noise = noise::seeded(codes.len(), seed.unwrap_or(0.0) as u64);
	let mut dit = Dit::load(&models.join("dit"), false)?;
	let texts = c.encode(&mut dit)?;
	let texts = [&texts[0][..], &texts[1]];
	let z = dit.latent(&codes, texts, &noise, &[], Multistep(STEPS), &mut |_, _| {
		Ok(())
	})?;
	drop(dit);
	let mut g = Gpu::new()?;
	let d = Decoder::load(&g.card().clone(), &models.join("decoder"))?;
	let y = d.decode(&mut g, &z, &mut |_, _| Ok(()))?;
	wave::save(out, &y)
}

fn prompts(lm: &Path, songs: &[String]) -> Result<(), String> {
	let t = tokenizer::Tokenizer::from_hf_json(&lm.join("tokenizer").join("tokenizer.json"))?;
	for p in songs {
		let j = json(p)?;
		let o = j.get("options").ok_or("no options")?;
		let s = Song {
			caption: text(o, "caption"),
			lyrics: text(o, "lyrics"),
			plan: text(&j, "plan"),
			score: j.get("abc").and_then(Json::str).map(String::from),
			..Song::default()
		};
		let t0 = Instant::now();
		let ids = t.encode(&s.prompt()?);
		let want = j.get("prefix").map_or(&[][..], Json::arr);
		let same = ids
			.iter()
			.zip(want)
			.take_while(|(a, b)| b.num() == Some(**a as f64));
		println!(
			"{p}: {} tokens, {} of the original's {} the same, {:.0} ms",
			ids.len(),
			same.count(),
			want.len(),
			1e3 * t0.elapsed().as_secs_f64()
		);
	}
	Ok(())
}

/// The songs of a list: `@ SECONDS` or `@ -`, a line of description, the lyrics.
fn requests(p: &str) -> Result<Vec<Request>, String> {
	let t = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
	let t = t.replace("\r\n", "\n");
	let songs = t
		.strip_prefix("@ ")
		.ok_or("no list of songs")?
		.split("\n@ ");
	let one = |(i, s): (usize, &str)| {
		let (seconds, rest) = s.split_once('\n')?;
		let (caption, lyrics) = rest.split_once('\n').unwrap_or((rest, ""));
		Some(Request {
			caption: caption.into(),
			lyrics: lyrics.into(),
			seconds: seconds.parse().ok(),
			abc: !lyrics.starts_with("[Instrumental]"),
			seed: 2000 + i as u64,
			..Request::default()
		})
	};
	let all = songs
		.enumerate()
		.map(|s| one(s).ok_or("a song without a description"));
	Ok(all.collect::<Result<_, _>>()?)
}

/// The model without tokens that the card draws by itself.
struct Hosted<'a>(&'a mut Lm);

impl Writer for Hosted<'_> {
	fn start(&mut self, ids: &[u32], tokens: std::ops::Range<usize>) -> Result<&[f32], String> {
		self.0.start(ids, tokens)
	}
	fn go(&mut self, id: u32, drafts: &[u32]) -> Result<&[f32], String> {
		self.0.go(id, drafts)
	}
	fn keep(&mut self, n: usize) -> Result<(), String> {
		self.0.keep(n)
	}
	fn context(&self) -> usize {
		self.0.context()
	}
}

fn drawn(lm: &Path, rest: &[String]) -> Result<(), String> {
	let [list] = rest else {
		return Err("no list of songs".into());
	};
	let mut m = Lm::load(lm)?;
	let tokenizer = m.tokenizer.clone();
	for (i, r) in requests(list)?.iter().enumerate() {
		let song = |m: &mut dyn Writer| -> Result<Song, String> {
			let mut s = Stages::new(m, &tokenizer)?;
			let mut song = s.compose(r, &mut |_, _, _| Ok(()))?;
			s.play(&mut song, r.seconds, r.seed, &mut |_, _, _| Ok(()))?;
			Ok(song)
		};
		let (a, b) = (song(&mut m)?.tokens, song(&mut Hosted(&mut m))?.tokens);
		let same = a.iter().zip(&b).take_while(|(a, b)| a == b).count();
		println!(
			"{i}: {} music tokens by the card, {} by the host, the first {same} the same",
			a.len(),
			b.len()
		);
	}
	Ok(())
}

/// Writes the songs of a list to `out`: the plan and score to read, and all tokens to one file as
/// [`musicgen::guess::unpacked`] takes them.
fn write(lm: &Path, out: &Path, rest: &[String]) -> Result<(), String> {
	let [list] = rest else {
		return Err("no list of songs".into());
	};
	let t0 = Instant::now();
	let mut m = Lm::load(lm)?;
	println!("load {:.1} s", t0.elapsed().as_secs_f64());
	std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
	let mut all = Vec::new();
	for (i, r) in requests(list)?.iter().enumerate() {
		let tokenizer = m.tokenizer.clone();
		let mut s = Stages::new(&mut m, &tokenizer)?;
		let mut n = [0; 3];
		let mut count = |s, at: usize, _| {
			n[s as usize] = at;
			Ok(())
		};
		let t0 = Instant::now();
		let mut song = s.compose(r, &mut count)?;
		let t1 = t0.elapsed().as_secs_f64();
		s.play(&mut song, r.seconds, r.seed, &mut count)?;
		let t = t0.elapsed().as_secs_f64() - t1;
		println!(
			"{i}: plan and score {} + {} tokens in {t1:.1} s, {:.0} s of music in {t:.1} s, {:.0} tokens/s",
			n[0],
			n[1],
			song.seconds(),
			song.tokens.len() as f64 / t
		);
		let first = tokenizer.token_id("<|00000|>").unwrap_or(0);
		let mut ids = tokenizer.encode(&song.prompt()?);
		ids.extend(song.tokens.iter().map(|t| t + first));
		all.push(ids);
		let t = format!("{}\n\n{}\n", song.plan, song.score.unwrap_or_default());
		std::fs::write(out.join(format!("{i:02}.txt")), t).map_err(|e| e.to_string())?;
	}
	println!("{} tokens", all.iter().map(Vec::len).sum::<usize>());
	std::fs::write(out.join("songs.ids"), musicgen::guess::packed(&all)).map_err(|e| e.to_string())
}

fn build(models: &Path, out: &Path, rest: &[String]) -> Result<(), String> {
	let [f, songs @ ..] = rest else {
		return Err("no format".into());
	};
	let f = Format::parse(f)?;
	let ids = match songs {
		[f] if f.ends_with(".ids") => {
			musicgen::guess::unpacked(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)
		}
		_ => (songs.iter().map(|s| Ok(song(s)?.ids))).collect::<Result<Vec<_>, String>>()?,
	};
	let f = Formats {
		layers: f,
		head: f,
		..DECIDED
	};
	musicgen::lm::build(&models.join("lm"), &ids, out, &f, &mut |m| println!("{m}"))
}

fn reference(models: &Path, out: &Path, songs: &[String]) -> Result<(), String> {
	let (ck, d, lo) = musicgen::lm::open(&models.join("lm"))?;
	let songs = songs
		.iter()
		.map(|s| song(s))
		.collect::<Result<Vec<_>, _>>()?;
	looped::write_ref(&ck, d, &lo, out, &songs)
}

fn compare(models: &Path, out: &Path, songs: &[String]) -> Result<(), String> {
	let (ck, d, lo) = musicgen::lm::open(&models.join("lm"))?;
	let songs = songs
		.iter()
		.map(|s| song(s))
		.collect::<Result<Vec<_>, _>>()?;
	looped::check(&ck, d, &lo, out, &songs, &mut |m| println!("{m}"))
}

fn decode(models: &Path, dir: &Path) -> Result<(), String> {
	let mut g = Gpu::new()?;
	let t0 = Instant::now();
	let d = Decoder::load(&g.card().clone(), &models.join("decoder"))?;
	println!("load {:.2} s", t0.elapsed().as_secs_f64());
	let z = floats(&dir.join("latent.f32"));
	for (i, (name, [h, w, c], x)) in d.maps(&mut g, &z)?.into_iter().enumerate() {
		// theirs is `[channels][rows][columns]`
		let f = match name.as_str() {
			"left" | "right" => format!("dec-{name}.f32"),
			_ => format!("dec-in{i}.f32"),
		};
		if let Ok(true) = dir.join(&f).try_exists() {
			let t = floats(&dir.join(&f));
			let cs = t.len() / (h * w);
			let at = |i: usize| x[i % (h * w) * c + i / (h * w)];
			let ours: Vec<f32> = (0..cs * h * w).map(at).collect();
			if name == "left" || name == "right" {
				let raw: Vec<u8> = ours.iter().flat_map(|v| v.to_le_bytes()).collect();
				std::fs::write(dir.join(format!("ours-{name}.f32")), raw)
					.map_err(|e| e.to_string())?;
			}
			println!("{:.2e} off: {name} [{h}][{w}][{cs}]", off(&ours, &t));
		}
	}
	for _ in 0..2 {
		let t0 = Instant::now();
		let y = d.decode(&mut g, &z, &mut |_, _| Ok(()))?;
		let t = t0.elapsed().as_secs_f64();
		let [full, half] = ["f32", "f16"].map(|n| floats(&dir.join(format!("pcm-{n}.f32"))));
		let db = |a: &[f32]| -20.0 * off(a, &full).log10();
		println!(
			"{:.1} s of sound in {t:.2} s, {} samples of {}: {:.1} dB, the original in f16 {:.1} dB",
			y.len() as f64 / 96e3,
			y.len(),
			full.len(),
			db(&y),
			db(&half)
		);
		let t0 = Instant::now();
		let raw: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
		std::fs::write(dir.join("ours.f32"), raw).map_err(|e| e.to_string())?;
		wave::save(&dir.join("ours.flac"), &y)?;
		wave::save(&dir.join("ours.wav"), &y)?;
		println!("files {:.2} s", t0.elapsed().as_secs_f64());
	}
	Ok(())
}

/// The latent of the song `p`, or of its first `secs` seconds, in int8 against the one in f16, for which
/// no dump is needed.
fn own(models: &Path, p: &Path, rest: &[String]) -> Result<(), String> {
	let s = musicgen::state::State::read(p)?;
	let secs = rest.first().and_then(|s| s.parse::<usize>().ok());
	let most = secs.map_or(usize::MAX, |s| s * musicgen::RATE);
	let codes = &s.song.tokens[..s.song.tokens.len().min(most)];
	let noise = noise::seeded(codes.len(), s.seed);
	let mut want = Vec::new();
	let layers = Arc::new(Mutex::new(Vec::new()));
	for exact in [true, false] {
		let mut dit = Dit::load(&models.join("dit"), exact)?;
		if rest.len() > 1 {
			let (all, mut at) = (layers.clone(), 0);
			dit.watch = Some(Box::new(move |i, n, x| {
				let mut all = all.lock().unwrap();
				if i == 0 && exact {
					all.push(x.to_vec());
				} else if i == 0 && at < all.len() {
					println!("{:.2e} off: {n}", off(x, &all[at]));
					at += 1;
				}
			}));
		}
		let texts = s.song.condition.encode(&mut dit)?;
		// (the second time without what a first one costs)
		for _ in 0..if exact { 1 } else { 3 } {
			dit.shares();
			let t0 = Instant::now();
			let z = dit.latent(
				codes,
				[&texts[0], &texts[1]],
				&noise,
				&[],
				Multistep(STEPS),
				&mut |_, _| Ok(()),
			)?;
			let t = t0.elapsed().as_secs_f64();
			if exact {
				println!("{} rows in f16: {t:.2} s", codes.len());
				want = z;
				continue;
			}
			println!("in int8: {t:.3} s, {:.3e} off", off(&z, &want));
		}
		for (k, t, n) in dit.shares() {
			println!("    {k:10} {:9.1} ms in {n} steps", 1e3 * t);
		}
	}
	Ok(())
}

/// The sound `from` through the filter, to `to`.
fn filter(from: &Path, to: &Path, level: &str) -> Result<(), String> {
	let (mut g, mut x) = (Gpu::new()?, floats(from));
	let f = Filter::load(&g.card().clone())?;
	let t0 = Instant::now();
	f.run(&mut g, &mut x, Level::of(level)?)?;
	println!(
		"{:.1} s of sound in {:.3} s",
		x.len() as f64 / 96e3,
		t0.elapsed().as_secs_f64()
	);
	let raw: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
	std::fs::write(to, raw).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let [what, models, dir, rest @ ..] = &a[..] else {
		return Err("acecheck enc|dit MODELS DIR".into());
	};
	let (models, dir) = (Path::new(models), Path::new(dir));
	let t0 = Instant::now();
	match what.as_str() {
		"dec" => return decode(models, dir),
		"lm" => return language(models, dir),
		"lm-build" => return build(models, dir, rest),
		"lm-check" => return compare(models, dir, rest),
		"lm-ref" => return reference(models, dir, rest),
		"render" => return render(models, dir, rest),
		"midi" => return midi(models, dir, rest.first().map_or("", |s| s)),
		"filter" => return filter(models, dir, rest.first().map_or("", |s| s)),
		"lm-prompt" => return prompts(models, rest),
		"lm-write" => return write(models, dir, rest),
		"lm-draw" => return drawn(models, rest),
		"dit-song" => return own(models, dir, rest),
		_ => {}
	}
	let mut dit = Dit::load(&models.join("dit"), what == "dit16")?;
	println!("load {:.1} s", t0.elapsed().as_secs_f64());
	match what.as_str() {
		"enc" => {
			for (i, n) in ["prompt", "lyric"].into_iter().enumerate() {
				let text = std::fs::read_to_string(dir.join(format!("{n}.txt")));
				let ours = dit.tokens_of(i, &text.map_err(|e| e.to_string())?);
				let theirs = ids(&dir.join(format!("{n}.i32")));
				let t0 = Instant::now();
				let x = dit.encode(i, &theirs)?;
				println!(
					"{n}: {} tokens, the same: {}; {:.2e} off, {:.2} s",
					theirs.len(),
					ours == theirs,
					off(&x, &floats(&dir.join(format!("enc-{n}.f32")))),
					t0.elapsed().as_secs_f64()
				);
			}
		}
		"dit" | "dit16" => {
			let codes = ids(&dir.join("codes.i32"));
			let seed: u64 = rest.first().and_then(|s| s.parse().ok()).unwrap_or(0);
			let noise = noise::seeded(codes.len(), seed);
			let first = floats(&dir.join("in0.f32"));
			println!("noise {:.2e} off", off(&noise, &first));
			let texts = ["prompt", "lyric"].map(|n| floats(&dir.join(format!("enc-{n}.f32"))));
			if rest.len() > 1 {
				let dir = dir.to_path_buf();
				dit.watch = Some(Box::new(move |i, n, x| {
					let f = if n == "v" { format!("v{i}") } else { n.into() };
					if (n == "v" && i < 3) || i == 0 {
						println!(
							"{:.2e} off: {f}",
							off(x, &floats(&dir.join(f.clone() + ".f32")))
						);
					}
				}));
			}
			let t0 = Instant::now();
			let z = dit.latent(
				&codes,
				[&texts[0], &texts[1]],
				&noise,
				&[],
				Midpoint(16),
				&mut |_, _| Ok(()),
			)?;
			let raw: Vec<u8> = z.iter().flat_map(|v| v.to_le_bytes()).collect();
			if let Ok(p) = std::env::var("ACE_OUT") {
				std::fs::write(p, raw).map_err(|e| e.to_string())?;
			}
			println!(
				"latent of {} rows: {:.2e} off, {:.2} s",
				codes.len(),
				off(&z, &floats(&dir.join("latent.f32"))),
				t0.elapsed().as_secs_f64()
			);
			for (k, t, n) in dit.shares() {
				println!("    {k:10} {:9.1} ms in {n} steps", 1e3 * t);
			}
		}
		w => return Err(format!("{w}?")),
	}
	Ok(())
}
