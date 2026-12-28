//! Checks of Cohere Transcribe 2 against dumps of `transformers`: `asrcheck CHECKPOINT DUMPS CHECK NAME...`
//!
//! A dump is `DUMPS/NAME.json` with `DUMPS/NAME.{mel,sub,b0,b8,b24,b47,enc,logits,ctc,bound}.f32`. CHECK is
//!
//! - `model`: the residual behind blocks and the decoder's logits, whose tokens are the dump's
//! - `alone`: whether a recording's residual and logits have the same bits by itself and together with others, in groups and
//!   calls of several sizes
//! - `speed`: how long the encoder takes for a full group of the pieces of the sound file NAME, and the decoder for calls of
//!   some rows, `TIMES` times each (100); with `ONLY` = `encoder` or a number of rows only that
//! - `sound`: for each file of the folder `DUMPS` its samples' number and the CRC-32 of these in 16 bits, to compare with
//!   those of another decoder
//! - `job`: the texts and the words' times as a job gives them, all recordings together, against the dump's `MODE`
//!   (`verbatim`); with `ALIGN` the times of the dump's text

use std::path::Path;

use asr::card::{kernels, timing, Kernels};
use asr::config::*;
use asr::decoder::Decoder;
use asr::encoder::{rows, Encoder};
use asr::mel::{features, pieces, Mel, BANDS};
use asr::sound::Sound;
use asr::times::Times;
use asr::weights;
use cardbuild::st::{parse_json, Json};
use ocr::weights::InVram;
use offload::card::Card;

/// Nobody ends a check.
static NEVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn floats(p: &Path) -> Vec<f32> {
	let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
	let one = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
	b.chunks_exact(4).map(one).collect()
}

/// The norm of the difference by that of `b`.
fn off(a: &[f32], b: &[f32]) -> f64 {
	assert_eq!(a.len(), b.len());
	let sq = |v: f64| v * v;
	let d: f64 = a.iter().zip(b).map(|(a, b)| sq((a - b) as f64)).sum();
	(d / b.iter().map(|&b| sq(b as f64)).sum::<f64>()).sqrt()
}

/// The best token, and the Kullback-Leibler divergence of the tokens drawn by `b` from those by `a`.
fn far(a: &[f32], b: &[f32]) -> (bool, f64) {
	let log = |v: &[f32]| {
		let m = v.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
		let z: f64 = v.iter().map(|&x| (x as f64 - m).exp()).sum();
		(m, z.ln())
	};
	let ((ma, za), (mb, zb)) = (log(a), log(b));
	let each = a.iter().zip(b).map(|(&a, &b)| {
		let (a, b) = (a as f64 - ma - za, b as f64 - mb - zb);
		a.exp() * (a - b)
	});
	let top = |v: &[f32], m: f64| v.iter().position(|&x| x as f64 == m);
	(top(a, ma) == top(b, mb), each.sum())
}

fn main() -> Result<(), String> {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let [dir, dumps, check, names @ ..] = &a[..] else {
		return Err("asrcheck CHECKPOINT DUMPS CHECK NAME...".into());
	};
	let (dir, dumps) = (Path::new(dir), Path::new(dumps));
	match check.as_str() {
		"model" => model(dir, dumps, names),
		"alone" => alone(dir, dumps, names),
		"job" => job(dir, dumps, names),
		"speed" => speed(dir, Path::new(&names[0])),
		"sound" => sound(dumps),
		_ => Err(format!("no check {check}")),
	}
}

fn json(dumps: &Path, name: &str) -> Json {
	let b = std::fs::read(dumps.join(format!("{name}.json"))).unwrap();
	parse_json(&b).unwrap()
}

fn model(dir: &Path, dumps: &Path, names: &[String]) -> Result<(), String> {
	let t0 = std::time::Instant::now();
	let w = weights::read(dir, &mut |_, _| ())?;
	eprintln!("read in {:.2} s", t0.elapsed().as_secs_f64());
	let card = Card::new(None)?;
	let k = Kernels::new(&card, &[kernels(), timing()].concat())?;
	let v = InVram::new(&card, &w)?;
	let e = Encoder::new(&card)?;
	let mut d = Decoder::new(&card, 4)?;
	let times = Times::new(&card)?;
	for name in names {
		let j = json(dumps, name);
		let file = j.get("file").and_then(Json::str).unwrap();
		let x = Sound::open(Path::new(file), &NEVER)?.heard();
		let all = pieces(&x);
		assert_eq!(all.len(), 1);
		let mut m = features(&x[all[0].clone()]);
		let of = |k: &str| floats(&dumps.join(format!("{name}.{k}.f32")));
		let want = of("mel");
		println!("{name}: features {:.2e}", off(&m.v, &want[..m.v.len()]));
		if std::env::var_os("THEIRS").is_some() {
			m = Mel {
				v: want[..m.frames * BANDS].to_vec(),
				..m
			};
		}
		let early = e.hear(&k, &v, &[(&m, 1)], d.sound, true)?;
		let n = rows(m.frames);
		let half = |v: &[u16]| v.iter().map(|&v| quant::fp16_to_f32(v)).collect::<Vec<_>>();
		println!(
			"  block 8 {:.2e}",
			off(&half(&early[0].labels), &of("b8")[..n * E])
		);
		println!(
			"  block 24 {:.2e}",
			off(&half(&early[0].edges), &of("b24")[..n * E])
		);
		println!(
			"  block 47 {:.2e}",
			off(&e.residual(n * E)?, &of("b47")[..n * E])
		);
		// the logarithms of the probabilities of 1000 labels where they are over e^-10, and the edges' logits
		let ctc = of("ctc");
		let which: Vec<u32> = (0..999).map(|i| i * 14).chain([BLANK as u32]).collect();
		let got = times.labels(&k, &v, &early[0].labels, &which)?;
		let (mut worst, mut mean, mut count) = (0f64, 0.0, 0);
		for (want, got) in ctc.chunks_exact(LABELS).zip(got.chunks_exact(which.len())) {
			let all: f64 = want.iter().map(|&v| (v as f64).exp()).sum();
			for (&l, &g) in which.iter().zip(got) {
				let w = want[l as usize] as f64 - all.ln();
				if w > -10.0 {
					let d = (w - g as f64).abs();
					(worst, mean, count) = (worst.max(d), mean + d, count + 1);
				}
			}
		}
		println!(
			"  labels {:.1e} off, at most {worst:.1e}",
			mean / count as f64
		);
		let bound = of("bound");
		let got = times.edges(&k, &v, &m, &early[0].edges)?;
		println!("  edges {:.2e}", off(&got.concat(), &bound[..2 * m.frames]));
		let ids = j.get("verbatim").and_then(|v| v.get("ids")).unwrap();
		let ids: Vec<u32> = ids.arr()[0]
			.arr()
			.iter()
			.filter_map(Json::num)
			.map(|v| v as u32)
			.collect();
		let want = of("logits");
		let steps = want.len() / VOCAB;
		let first = ids.len() - steps;
		let (mut right, mut all, mut worst) = (0, 0.0, 0f64);
		let row = |i: usize| [1, i as u32, n as u32, ids[i]];
		let prompt: Vec<_> = (0..first).map(row).collect();
		for s in 0..steps {
			let call = if s == 0 {
				prompt.clone()
			} else {
				vec![row(first + s - 1)]
			};
			let best = d.step(&k, &v, &call)?;
			let last = call.len() - 1;
			let l = d.logits(call.len())?;
			let (same, kl) = far(&want[s * VOCAB..][..VOCAB], &l[last * VOCAB..][..VOCAB]);
			right += (same && best[last] == ids[first + s]) as usize;
			(all, worst) = (all + kl, worst.max(kl));
		}
		println!(
			"  {steps} tokens: {right} right, KL {:.2e}, at most {worst:.2e}",
			all / steps as f64
		);
	}
	Ok(())
}

fn alone(dir: &Path, dumps: &Path, names: &[String]) -> Result<(), String> {
	let w = weights::read(dir, &mut |_, _| ())?;
	let card = Card::new(None)?;
	let k = Kernels::new(&card, &[kernels(), timing()].concat())?;
	let v = InVram::new(&card, &w)?;
	let e = Encoder::new(&card)?;
	let mut d = Decoder::new(&card, 64)?;
	let mels: Vec<Mel> = (names.iter())
		.map(|name| {
			let j = json(dumps, name);
			let file = j.get("file").and_then(Json::str).unwrap();
			let x = Sound::open(Path::new(file), &NEVER)?.heard();
			Ok(features(&x[pieces(&x)[0].clone()]))
		})
		.collect::<Result<_, String>>()?;
	// a text of made up tokens
	let ids: Vec<u32> = (0..40).map(|i| 100 + i * 37).collect();
	for (name, m) in names.iter().zip(&mels) {
		let n = rows(m.frames);
		let mut first: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;
		for others in [0, 1, 3, 7, 11] {
			// (it is the last one, behind the others)
			let mut all: Vec<(&Mel, usize)> =
				(0..others).map(|i| (&mels[i % mels.len()], i)).collect();
			all.push((m, others));
			let fits = asr::encoder::group(all.iter().map(|m| m.0.frames)).0;
			if fits < all.len() {
				continue;
			}
			e.hear(&k, &v, &all, d.sound, false)?;
			let before: usize = (all[..others].iter())
				.map(|m| rows(m.0.frames).next_multiple_of(16))
				.sum();
			let residual = e.residual((before + n) * E)?.split_off(before * E);
			// its rows behind those of others, one a call for each text
			let mut logits = Vec::new();
			for (at, &id) in ids.iter().enumerate() {
				let row = |s: usize| [s as u32, at as u32, rows(all[s].0.frames) as u32, id];
				let many = [1, 17, 40, 60][at % 4].min(others * 60);
				let mut call: Vec<_> = (0..others).map(row).collect();
				// (and rows that nobody reads, to fill the call up)
				call.extend((others + 1..(others + 1).max(many)).map(|s| [s as u32, 0, 9, 5]));
				call.push(row(others));
				d.step(&k, &v, &call)?;
				logits.push(d.logits(call.len())?.split_off((call.len() - 1) * VOCAB));
			}
			let Some((r, l)) = &first else {
				first = Some((residual, logits));
				continue;
			};
			let bits = |a: &[f32], b: &[f32]| {
				let other = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits();
				a.iter().zip(b).filter(|&p| other(p)).count()
			};
			let steps: Vec<usize> = (0..ids.len())
				.filter(|&i| bits(&l[i], &logits[i]) > 0)
				.collect();
			println!(
				"{name} with {others}: {} values of the residual differ, the logits of {} of {} tokens {steps:?}",
				bits(r, &residual),
				steps.len(),
				ids.len()
			);
		}
	}
	Ok(())
}

fn speed(dir: &Path, file: &Path) -> Result<(), String> {
	let times: usize = (std::env::var("TIMES").ok()).map_or(100, |t| t.parse().unwrap());
	let only = std::env::var("ONLY").ok();
	let wanted = |what: &str| only.as_ref().is_none_or(|o| o == what);
	let w = weights::read(dir, &mut |_, _| ())?;
	let card = Card::new(None)?;
	let k = Kernels::new(&card, &[kernels(), timing()].concat())?;
	let v = InVram::new(&card, &w)?;
	let e = Encoder::new(&card)?;
	let mut d = Decoder::new(&card, 192)?;
	let x = Sound::open(file, &NEVER)?.heard();
	let mels: Vec<Mel> = (pieces(&x).into_iter().take(48))
		.map(|p| features(&x[p]))
		.collect();
	let n = asr::encoder::group(mels.iter().map(|m| m.frames)).0;
	let all: Vec<(&Mel, usize)> = mels[..n].iter().zip(0..).collect();
	let took = |what: &str, one: &mut dyn FnMut() -> Result<(), String>| -> Result<(), String> {
		let (e, t) = (quant::energy::now(), std::time::Instant::now());
		let mut ms = Vec::new();
		for _ in 0..times {
			let t = std::time::Instant::now();
			one()?;
			ms.push(1e3 * t.elapsed().as_secs_f64());
		}
		let (t, e) = (t.elapsed().as_secs_f64(), quant::energy::now().since(&e));
		ms.sort_by(f64::total_cmp);
		println!(
			"{what}: {:.3} ms, {:.0} W of the card",
			ms[times / 2],
			e.gpu.unwrap_or(0.0) / t
		);
		Ok(())
	};
	// (every slot has something, which its row looks at)
	for first in (0..192).step_by(n) {
		let some = mels[..n].iter().zip(first..192).collect::<Vec<_>>();
		e.hear(&k, &v, &some, d.sound, false)?;
	}
	if wanted("encoder") {
		let mut one = || e.hear(&k, &v, &all, d.sound, false).map(|_| ());
		took(&format!("encoder, {n} pieces"), &mut one)?;
	}
	for r in [1usize, 16, 64, 192] {
		if !wanted(&r.to_string()) {
			continue;
		}
		let row = |i: usize| {
			[
				i as u32,
				60,
				rows(mels[i % n].frames) as u32,
				1000 + i as u32,
			]
		};
		let call: Vec<_> = (0..r).map(row).collect();
		let mut one = || d.step(&k, &v, &call).map(|_| ());
		took(&format!("decoder, {r} rows"), &mut one)?;
	}
	Ok(())
}

fn job(dir: &Path, dumps: &Path, names: &[String]) -> Result<(), String> {
	use asr::job::{Model, Opening, Options, Source, Transcript};
	let mode = std::env::var("MODE").unwrap_or("verbatim".into());
	let align = std::env::var_os("ALIGN").is_some();
	let m = Model::load(dir, &mut |_, _| ())?;
	let dumps: Vec<(&String, Json)> = names.iter().map(|n| (n, json(dumps, n))).collect();
	let text = |j: &Json, k: &str| j.get(k).and_then(Json::str).map(str::to_string);
	let source = |j: &Json| Source::File(text(j, "file").unwrap().into());
	// (those of a language go together)
	let mut by: Vec<(Option<String>, Vec<usize>)> = Vec::new();
	for (i, (_, j)) in dumps.iter().enumerate() {
		let l = text(j, "language");
		match by.iter_mut().find(|b| b.0 == l && !align) {
			Some(b) => b.1.push(i),
			None => by.push((l, vec![i])),
		}
	}
	let (mut same, mut words, mut near, mut exact) = (0, 0, 0, 0);
	for (l, all) in &by {
		let ours = |i: usize| dumps[i].1.get(&mode).unwrap();
		let o = Options {
			language: asr::prompt::Language::of(l.as_deref().unwrap_or("auto"))?,
			clean: mode == "clean",
			times: true,
			text: align.then(|| text(ours(all[0]), "text").unwrap()),
		};
		let sources = Opening::start(all.iter().map(|&i| source(&dumps[i].1)).collect());
		for (t, &i) in m.listen(sources, &o, &mut |_| Ok(()))?.into_iter().zip(all) {
			let t: Transcript = t?;
			let want = ours(i);
			let right = Some(&t.text) == text(want, "text").as_ref();
			same += right as usize;
			if !right {
				println!(
					"{}:\n  {}\n  {}",
					dumps[i].0,
					text(want, "text").unwrap(),
					t.text
				);
				continue;
			}
			let of = want
				.get(if align { "forced" } else { "words" })
				.unwrap()
				.arr();
			let got: Vec<_> = t.words.iter().filter(|w| w.at.is_some()).collect();
			if got.len() != of.len() || !t.trouble.is_empty() {
				println!(
					"{}: {} words, not {}; {:?}",
					dumps[i].0,
					got.len(),
					of.len(),
					t.trouble
				);
			}
			let mut told = 0;
			for (g, w) in got.iter().zip(of) {
				let w = w.arr();
				let at = g.at.unwrap();
				let off = (0..2)
					.map(|e| (at[e] - w[e + 1].num().unwrap()).abs())
					.fold(0.0, f64::max);
				words += 1;
				near += (off < 0.0101) as usize;
				exact += (off < 0.001) as usize;
				let odd = Some(g.text.as_str()) != w[0].str() || off > 0.0101;
				told += odd as usize;
				if odd && told < 4 {
					println!(
						"  {}: {} {at:?}, not {:?} {:?} {:?}",
						dumps[i].0,
						g.text,
						w[0].str(),
						w[1].num(),
						w[2].num()
					);
				}
			}
		}
	}
	println!("{same} of {} texts are the same; of {words} words {exact} have the same times, {near} within 10 ms", names.len());
	Ok(())
}

fn sound(dir: &Path) -> Result<(), String> {
	let files = std::fs::read_dir(dir).map_err(|e| e.to_string())?;
	let mut files: Vec<_> = files.map(|f| f.unwrap().path()).collect();
	files.sort();
	let lines = std::sync::Mutex::new(Vec::new());
	quant::par_for(files.len(), |i| {
		let name = files[i].file_name().unwrap().to_string_lossy().to_string();
		let line = match Sound::open(&files[i], &NEVER) {
			Err(e) => format!("{name} {e}"),
			Ok(s) => {
				let two = |v: &f32| ((v * 32768.0).round() as i16).to_le_bytes();
				let mut c = !0u32;
				for b in s.samples.iter().flat_map(two) {
					c ^= b as u32;
					for _ in 0..8 {
						c = c >> 1 ^ if c & 1 == 1 { 0xedb8_8320 } else { 0 };
					}
				}
				format!("{name} {} {:08x}", s.samples.len(), !c)
			}
		};
		lines.lock().unwrap().push(line);
	});
	let mut lines = lines.into_inner().unwrap();
	lines.sort();
	lines.iter().for_each(|l| println!("{l}"));
	Ok(())
}
