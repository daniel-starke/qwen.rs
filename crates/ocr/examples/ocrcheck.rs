//! Checks of GLM-OCR against dumps of `transformers`: `ocrcheck CHECKPOINT DUMPS CHECK NAME=IMAGE=TASK...`
//!
//! A dump is a folder `DUMPS/NAME` with `ids.u32`, `grid.txt`, `patches.f32`, `pos.i64`, `vis.f32`, `text.u32`,
//! `logits.f32`. CHECK is
//!
//! - `prep`: prompt, positions, patches
//! - `tower`: the embeddings of the dump's patches, relative to those of the dump
//! - `text`: the dump's reply fed token by token behind the dump's embeddings: KL and top-1 against its logits
//! - `read`: the reply of our own to the image
//! - `layout`: the layout model of the folder `LAYOUT` against dumps of it
//! - `job`: the replies as a job gives them, `TIMES=N` times each
//! - `batch`: those to all images at once, with `DRAFTS=N` drafts a call, and `TIMES=N` times each of them

use std::path::Path;

use ocr::card::Kernels;
use ocr::config::{PLEN, VOCAB};
use ocr::prompt::{Prompt, Task};
use ocr::text::{self, Text};
use ocr::weights::{InVram, Weights};
use ocr::{image, tower};
use offload::card::Card;
use tokenizer::Tokenizer;

fn read<T: Copy>(p: &Path) -> Vec<T> {
	let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
	let n = b.len() / std::mem::size_of::<T>();
	let mut v = Vec::with_capacity(n);
	// SAFETY: plain values, as many as the bytes have
	unsafe {
		std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len());
		v.set_len(n);
	}
	v
}

/// The norm of the difference by that of `b`.
fn off(a: &[f32], b: &[f32]) -> f64 {
	assert_eq!(a.len(), b.len());
	let sq = |v: f64| v * v;
	let d: f64 = a.iter().zip(b).map(|(a, b)| sq((a - b) as f64)).sum();
	(d / b.iter().map(|&b| sq(b as f64)).sum::<f64>()).sqrt()
}

fn top(v: &[f32]) -> u32 {
	let mut best = 0;
	for (i, x) in v.iter().enumerate() {
		if *x > v[best] {
			best = i;
		}
	}
	best as u32
}

/// The Kullback-Leibler divergence of the tokens drawn by `b` from those by `a`.
fn far(a: &[f32], b: &[f32]) -> f64 {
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
	each.sum()
}

/// The dump's patches, whose two frames are the same.
fn dumped(dir: &Path) -> Vec<f32> {
	let all: Vec<f32> = read(&dir.join("patches.f32"));
	let n = PLEN / 3;
	let one = |p: &[f32]| {
		(0..3)
			.flat_map(|c| p[c * 2 * n..][..n].to_vec())
			.collect::<Vec<_>>()
	};
	all.chunks_exact(2 * PLEN).flat_map(one).collect()
}

fn main() -> Result<(), String> {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let [dir, dumps, check, jobs @ ..] = &a[..] else {
		return Err("ocrcheck CHECKPOINT DUMPS CHECK NAME=IMAGE=TASK...".into());
	};
	let dir = Path::new(dir);
	let jobs: Vec<(&str, &str, Task)> = jobs
		.iter()
		.map(|j| {
			let p: Vec<&str> = j.splitn(3, '=').collect();
			(
				p[0],
				p[1],
				Task::of(p[2]).unwrap_or(Task::Free(p[2].into())),
			)
		})
		.collect();
	if check == "layout" {
		return layout(Path::new(dumps), &jobs);
	}
	let t0 = std::time::Instant::now();
	let w = match check.as_str() {
		"prep" | "job" => None,
		_ => Some(Weights::read(dir, &mut |_, _| ())?),
	};
	if w.is_some() {
		eprintln!("read in {:.2} s", t0.elapsed().as_secs_f64());
	}
	let card = Card::new(None)?;
	let tok = Tokenizer::from_hf_json(&dir.join("tokenizer.json"))?;
	let cfg = ocr::config::Config::read(dir)?;
	if check == "job" {
		return job(dir, Path::new(dumps), &jobs);
	}
	if check == "batch" {
		return batch(&card, w.as_ref().unwrap(), &tok, Path::new(dumps), &jobs);
	}
	for (name, img, task) in &jobs {
		let d = Path::new(dumps).join(name);
		let img = imgio::load(img)?;
		let g = image::grid(img.width, img.height, image::MOST)?;
		let p = Prompt::new(&tok, cfg.image, &g, task);
		match check.as_str() {
			"prep" => {
				let t = std::time::Instant::now();
				let ours = image::patches(&img, &g);
				let t = t.elapsed().as_secs_f64();
				let ids: Vec<u32> = read(&d.join("ids.u32"));
				let pos: Vec<i64> = read(&d.join("pos.i64"));
				let (at, _) = p.positions();
				let n = at.len();
				let same = (0..n).all(|i| (0..3).all(|k| pos[k * n + i] == at[i][k] as i64));
				let theirs = dumped(&d);
				let far = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs());
				println!(
					"{name}: {} x {} tokens, ids {}, positions {}, patches off by {:.2e} (at most {:.3}), {:.0} ms",
					g.mw,
					g.mh,
					ids == p.ids,
					same,
					off(&ours, &theirs),
					far.fold(0.0, f32::max),
					1e3 * t
				);
			}
			"tower" => {
				let w = w.as_ref().unwrap();
				let k = Kernels::new(&card, &tower::kernels())?;
				let v = InVram::new(&card, &w.all)?;
				let patches = tower::halves(&dumped(&d));
				let one = || tower::Input {
					patches: &patches,
					grid: g,
				};
				let want: Vec<f32> = read(&d.join("vis.f32"));
				let mut t = f64::MAX;
				let mut got = Vec::new();
				for _ in 0..number("TIMES", 3) {
					let t0 = std::time::Instant::now();
					got = tower::encode(&card, &k, &v, cfg.blocks, &[one()])?;
					t = t.min(t0.elapsed().as_secs_f64());
				}
				let row = |i: usize| i * 1536..(i + 1) * 1536;
				let worst = (0..g.tokens()).map(|i| off(&got[0][row(i)], &want[row(i)]));
				println!(
					"{name}: {} patches in {:.1} ms, off by {:.5}, the worst token by {:.5}",
					g.patches(),
					1e3 * t,
					off(&got[0], &want),
					worst.fold(0.0, f64::max)
				);
			}
			"text" | "read" => {
				let w = w.as_ref().unwrap();
				let mut all = text::kernels();
				all.extend(tower::kernels());
				let k = Kernels::new(&card, &all)?;
				let mut t = Text::new(&card, k, w, 2 << 30)?;
				let own = check == "read";
				let t0 = std::time::Instant::now();
				let vis = match own {
					false => read::<f32>(&d.join("vis.f32")),
					true => {
						let patches = tower::halves(&image::patches(&img, &g));
						let one = tower::Input {
							patches: &patches,
							grid: g,
						};
						let blocks = cfg.blocks;
						tower::encode(&card, t.kernels(), &t.v, blocks, &[one])?.remove(0)
					}
				};
				let t1 = std::time::Instant::now();
				let mut s = [t.start()?];
				let first = t.prompts(&mut s, &[(&p, &vis)], w)?.remove(0);
				let t2 = std::time::Instant::now();
				let [mut s] = s;
				let want: Vec<u32> = read(&d.join("text.u32"));
				let logits: Vec<f32> = match own {
					true => Vec::new(),
					false => read(&d.join("logits.f32")),
				};
				let (mut kl, mut same) = (0.0, 0);
				let mut next = first;
				let mut row = t.logits(1)?;
				let mut said: Vec<u32> = Vec::new();
				for i in 0..8192 {
					let mut id = next;
					if !own {
						let r = &logits[i * VOCAB..][..VOCAB];
						kl += far(r, &row);
						assert_eq!(top(&row), id);
						same += (top(r) == id) as usize;
						if top(r) != id {
							let ahead = |v: &[f32]| v[top(r) as usize] - v[id as usize];
							let (a, b) = (ahead(r), ahead(&row));
							println!(
								"{name}: token {i} is {id}, not {}: ahead by {a:.4}, here {b:.4}",
								top(r)
							);
						}
						id = want[i];
					}
					said.push(id);
					if cfg.stops.contains(&id) || said.len() == want.len() && !own {
						break;
					}
					s.force(id);
					next = t.step(&mut [&mut s], &[0])?[0][0];
					if !own {
						row = t.logits(1)?;
					}
				}
				let s3 = t2.elapsed().as_secs_f64();
				t.end(s);
				let n = said.len();
				let ends = said.iter().zip(&want).take_while(|(a, b)| a == b).count();
				println!(
					"{name}: image {:.0} ms, prompt of {} {:.1} ms, {n} tokens at {:.0} tokens/s; {}",
					1e3 * (t1 - t0).as_secs_f64(),
					p.ids.len(),
					1e3 * (t2 - t1).as_secs_f64(),
					n as f64 / s3,
					match own {
						true => format!("the first {ends} of {} are the dump's", want.len()),
						false => format!("KL {:.6}, top-1 {:.4}", kl / n as f64, same as f64 / n as f64),
					}
				);
				if own && std::env::var_os("SHOW").is_some() {
					println!("{}", tok.decode(&said, true));
				}
			}
			c => return Err(format!("no check {c}")),
		}
	}
	Ok(())
}

/// Runs the layout model on the dumps' pixels.
fn layout(dumps: &Path, jobs: &[(&str, &str, Task)]) -> Result<(), String> {
	use ocr::layout::{read as load, Layout, Seen};
	use ocr::regions::SIDE;
	let dir = std::env::var("LAYOUT").map_err(|_| "LAYOUT: no folder")?;
	let t = std::time::Instant::now();
	let w = load(Path::new(&dir))?;
	eprintln!(
		"read in {:.2} s, {} MB",
		t.elapsed().as_secs_f64(),
		w.size() >> 20
	);
	let card = Card::new(None)?;
	let t = std::time::Instant::now();
	let l = Layout::new(&card, &w)?;
	eprintln!("on the card in {:.2} s", t.elapsed().as_secs_f64());
	for (name, img, _) in jobs {
		let d = dumps.join(name);
		let px: Vec<u8> = read(&d.join("px.u8"));
		let n = SIDE * SIDE;
		let page: Vec<u8> = (0..n)
			.flat_map(|i| [px[i], px[n + i], px[2 * n + i]])
			.collect();
		let img = imgio::load(img)?;
		let ours = ocr::regions::page(&img);
		let far = ours.iter().zip(&page).map(|(a, b)| a.abs_diff(*b)).max();
		if let Ok(to) = std::env::var("KEEP") {
			let p = Path::new(&to).join(format!("{name}.px.u8"));
			std::fs::write(p, &ours).map_err(|e| e.to_string())?;
		}
		let seen = Seen::default();
		l.find(&[&page[..]], 0.3, Some(&seen))?;
		let mut t = f64::MAX;
		let mut found = Vec::new();
		for _ in 0..5 {
			let t0 = std::time::Instant::now();
			found = l.find(&[&page[..]; 8], 0.3, None)?.remove(0);
			t = t.min(t0.elapsed().as_secs_f64() / 8.0);
		}
		println!(
			"{name}: {} found in {:.1} ms, pixels off by {}",
			found.len(),
			1e3 * t,
			far.unwrap_or(0)
		);
		for (n, v) in seen.take() {
			let want: Vec<f32> = read(&d.join(format!("{n}.f32")));
			println!("  {n:10} {:9} off by {:.5}", v.len(), off(&v, &want));
			if let Ok(to) = std::env::var("KEEP") {
				let b: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
				let p = Path::new(&to).join(format!("{name}.{n}.f32"));
				std::fs::write(p, b).map_err(|e| e.to_string())?;
			}
		}
		let want = std::fs::read_to_string(d.join("regions.txt")).map_err(|e| e.to_string())?;
		// class, score, then the area
		let listed: Vec<(&str, Vec<f32>)> = want
			.lines()
			.map(|l| {
				let (class, rest) = l.split_once(' ').unwrap_or((l, ""));
				(
					class,
					rest.split(' ').filter_map(|n| n.parse().ok()).collect(),
				)
			})
			.collect();
		// (a picture within another one is read with that, which the reference lists as well)
		let within = |a: &[f32], b: &[f32]| {
			let side = |i: usize| (a[i + 2].min(b[i + 2]) - a[i].max(b[i])).max(0.0);
			a != b && side(0) * side(1) >= 0.8 * (a[2] - a[0]) * (a[3] - a[1])
		};
		let picture = |w: &(&str, Vec<f32>)| matches!(w.0, "image" | "chart");
		let part = |w: &(&str, Vec<f32>)| {
			picture(w)
				&& listed
					.iter()
					.any(|o| picture(o) && within(&w.1[1..], &o.1[1..]))
		};
		let want: Vec<_> = listed.iter().filter(|w| !part(w)).cloned().collect();
		// with the dump's pixels, and with those of our own
		for (what, page) in [("dump's", &page), ("own", &ours)] {
			let found = l.find(&[&page[..]], 0.3, None)?.remove(0);
			let all = ocr::regions::merged(&found, &img);
			let far = |r: &ocr::regions::Region, w: &(&str, Vec<f32>)| {
				let d = r
					.area
					.iter()
					.zip(&w.1[1..])
					.map(|(a, b)| (*a as f32 - b).abs());
				match r.class.name() == w.0 {
					true => d.fold(0.0, f32::max),
					false => 1e9,
				}
			};
			let same = all.len() == want.len();
			let worst = all
				.iter()
				.zip(&want)
				.map(|(a, b)| far(a, b))
				.fold(0.0, f32::max);
			let score = all.iter().zip(&want).map(|(a, b)| (a.score - b.1[0]).abs());
			println!(
				"  {what} pixels: {} regions, {} in the reference{}, at most {worst} pixels off, scores {:.3}",
				all.len(),
				want.len(),
				if same { "" } else { " <-- others" },
				score.fold(0.0, f32::max)
			);
			let moved = all.iter().zip(&want).position(|(a, b)| far(a, b) > 3.0);
			if let Some(i) = moved.filter(|_| same) {
				for i in i.saturating_sub(1)..(i + 4).min(all.len()) {
					let (a, b) = (&all[i], &want[i]);
					println!(
						"    {i}: {} {:?} | {} {:?}",
						a.class.name(),
						a.area,
						b.0,
						&b.1[1..]
					);
				}
			}
			if !same || worst > 3.0 {
				for r in &all {
					if !want.iter().any(|w| far(r, w) <= 3.0) {
						println!(
							"    ours alone: {} {:.3} {:?}",
							r.class.name(),
							r.score,
							r.area
						);
					}
				}
				for w in &want {
					if !all.iter().any(|r| far(r, w) <= 3.0) {
						println!("    the reference's alone: {} {:?}", w.0, w.1);
					}
				}
			}
		}
	}
	Ok(())
}

fn number(name: &str, or: usize) -> usize {
	let v = std::env::var(name).ok();
	v.and_then(|v| v.parse().ok()).unwrap_or(or)
}

fn job(dir: &Path, dumps: &Path, jobs: &[(&str, &str, Task)]) -> Result<(), String> {
	use ocr::job::{Model, Options, Page, Source};
	let m = Model::load(
		dir,
		std::env::var_os("LAYOUT").as_ref().map(Path::new),
		&mut |_, _| (),
	)?;
	let mut pages = Vec::new();
	for _ in 0..number("TIMES", 1) {
		let before = pages.len();
		pages.extend(jobs.iter().enumerate().map(|(i, (_, img, task))| Page {
			image: Source::File(img.into()),
			task: task.clone(),
			number: before + i + 1,
		}));
	}
	let t = std::time::Instant::now();
	let mut last = Default::default();
	// (the dumps are those of the images as they are)
	let o = Options {
		enlarge: false,
		..Options::default()
	};
	let all = m.read(&pages, &o, &mut |p| {
		last = p;
		Ok(())
	})?;
	let s = t.elapsed().as_secs_f64();
	if let Some(to) = std::env::var_os("OUT") {
		let texts: Vec<String> = all.iter().flatten().map(|r| r.text.clone()).collect();
		std::fs::write(to, ocr::markdown::joined(&texts)).map_err(|e| e.to_string())?;
	}
	let mut first = std::collections::HashMap::new();
	for (i, r) in all.iter().enumerate() {
		let name = jobs[i % jobs.len()].0;
		match r {
			Ok(r) => {
				let want = std::fs::read_to_string(dumps.join(name).join("text.txt"));
				let other = first.entry(name).or_insert_with(|| r.text.clone()) != &r.text;
				if i < jobs.len() || other {
					let same = want.is_ok_and(|w| w.trim() == r.text);
					println!("{name}: {} tokens, {:?}, the dump's text {same}, another than before {other}", r.tokens, r.end);
				}
			}
			Err(e) => println!("{name}: {e}"),
		}
	}
	println!("{} images in {s:.2} s, {:?}", all.len(), last);
	Ok(())
}

fn batch(
	card: &Card,
	w: &Weights,
	tok: &Tokenizer,
	dumps: &Path,
	jobs: &[(&str, &str, Task)],
) -> Result<(), String> {
	let (k, times) = (number("DRAFTS", 0), number("TIMES", 1));
	let mut all = text::kernels();
	all.extend(tower::kernels());
	let mut t = Text::new(card, Kernels::new(card, &all)?, w, 9 << 30)?;
	let mut ready = Vec::new();
	for (name, img, task) in jobs {
		let img = imgio::load(img)?;
		let g = image::grid(img.width, img.height, image::MOST)?;
		let patches = tower::halves(&image::patches(&img, &g));
		let one = tower::Input {
			patches: &patches,
			grid: g,
		};
		let e = tower::encode(card, t.kernels(), &t.v, w.cfg.blocks, &[one])?.remove(0);
		let p = Prompt::new(tok, w.cfg.image, &g, task);
		let want: Vec<u32> = read(&dumps.join(name).join("text.u32"));
		ready.extend((0..times).map(|_| (*name, p.clone(), e.clone(), want.clone())));
	}
	let t0 = std::time::Instant::now();
	let (mut seqs, mut said) = (Vec::new(), Vec::new());
	for r in &ready {
		let mut s = [t.start()?];
		said.push(t.prompts(&mut s, &[(&r.1, &r.2)], w)?);
		seqs.extend(s.map(Some));
	}
	let t1 = t0.elapsed().as_secs_f64();
	// (to open the counters takes a while)
	let (e0, mut calls) = (quant::energy::now(), 0);
	let t2 = std::time::Instant::now();
	while seqs.iter().any(|s| s.is_some()) {
		let at: Vec<usize> = (0..seqs.len()).filter(|&i| seqs[i].is_some()).collect();
		let mut on: Vec<_> = seqs.iter_mut().flatten().collect();
		let k = vec![k; on.len()];
		let new = t.step(&mut on, &k)?;
		calls += 1;
		for (i, new) in at.into_iter().zip(new) {
			for id in new {
				said[i].push(id);
				if w.cfg.stops.contains(&id) || said[i].len() >= 8192 {
					t.end(seqs[i].take().unwrap());
					break;
				}
			}
		}
	}
	let s = t2.elapsed().as_secs_f64();
	let n: usize = said.iter().map(Vec::len).sum();
	let e = quant::energy::now().since(&e0).gpu.unwrap_or(0.0);
	for (r, said) in ready.iter().zip(&said) {
		let same = said.iter().zip(&r.3).take_while(|(a, b)| a == b).count();
		if same < r.3.len() {
			println!(
				"{}: {} tokens, the first {same} of {} are the dump's",
				r.0,
				said.len(),
				r.3.len()
			);
		}
	}
	println!(
		"{} pages, {k} drafts: prompts {:.0} ms, {n} tokens in {calls} calls, {:.2} tokens a call and page, {:.2} ms a call, {:.0} tokens/s, {:.1} tokens/J",
		ready.len(),
		1e3 * t1,
		n as f64 / calls as f64 / ready.len() as f64,
		1e3 * s / calls as f64,
		n as f64 / s,
		n as f64 / e
	);
	Ok(())
}
