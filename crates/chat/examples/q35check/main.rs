//! Checks the engine of Qwen3.8-27B, Loyal-6GB, ACE Music's language model and Muse-Glimmer against the
//! reference points (`docs/qwen38-27b.md`).
//!
//!     cargo run --release -p chat --features vulkan --example q35check --
//!         MODEL.card REF TEXT layers SIZES [L...]
//!         MODEL.card REF TEXT engine SIZES
//!         MODEL.card REF TEXT state
//!         MODEL.card REF TEXT lost
//!         MODEL.card REF TEXT pages|depth N[,N...]
//!         MODEL.card REF TEXT recall N[,N...]
//!         MODEL.card REF TEXT time N[,N...]
//!         MODEL.card REF TEXT calls N SIZES
//!         MODEL.card REF TEXT drafts N
//!         MODEL.card REF TEXT mtp N
//!         MODEL.card REF TEXT taken
//!         MODEL.card REF TEXT trees N[,N...]
//!         MODEL.card REF TEXT along FROM,N
//!         MODEL.card REF TEXT tower BF16_DIR IMAGE...
//!         MODEL.card REF TEXT tower DUMP_DIR
//!
//! `layers` feeds layers the reference's input in calls of SIZES positions in turns, and compares the
//! results with the float model's and with the same layers of the build simulated. `engine` is the
//! engine from token ids to logits. `state` saves the state in two places and goes on: what
//! follows must be the same bit by bit after each way back to it. `lost` loses the device on the way
//! and compares the logits after it. `pages` feeds the repeated text up to these depths, and again with all
//! keys and values in RAM, with the same logits bit by bit; the context must be more than VRAM holds, or
//! than `QWEN_KV_VRAM_MAX`. `depth` times pieces, tokens and calls of as many as drafts are checked with at these depths, and `recall` says
//! whether a passage from the text's beginning is known there. Both repeat the chunks of a state of 16384
//! positions instead of feeding all that text, so delta-nets and windows see what does not belong there.
//! `time` takes prompts of N tokens from the text and 64 tokens one by one after them (`QWEN_CARD_SHARES`:
//! by step). `calls` times calls of SIZES positions after N, and a block of the drafter's (likewise).
//!
//! `drafts` feeds the text from position N on one by one, and then again in calls with wrong tokens that
//! are taken back: the logits and the first drafts must be the same bit by bit, also after a state saved
//! right behind that; and it says what calls cost. `mtp` compares the MTP layer's logits of the first N positions with the float model's, `taken`
//! counts the DFlash2 drafter's drafts that are the text's next tokens, as `nbcheck 27-check` and `muse-drafts` do.
//! `trees` does that for trees of N drafts. `along` decodes N tokens from position FROM on as if the model wrote the text,
//! with as many drafts as the engine finds worth their time: how fast that is, whatever the model would write.
//! Without a drafter `drafts` compares the logits alone. `tower` compares the vision tower with the float one on images:
//! Muse-Glimmer's with what `muse_image_ref.py` wrote to DUMP_DIR, and the preparation of the images too.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cardbuild::muse;
use cardbuild::qwen35::{check, dims_in, Text};
use chat::config::{Arch, Config};
use chat::embeds::ImageSpan;
use chat::qwen35::engine::Engine;
use chat::qwen35::layers::CHUNK;
use chat::qwen35::sizes::Sizes;
use chat::session::{Core, Session};
use chat::state::SEG;
use quant::snap::{Chunk, Data};
use sampler::Fed;
use tokenizer::chat::MUSE;

type Res<T> = Result<T, String>;

/// The error of `y` against `want`, relative to what `want` adds to `x`.
fn off(y: &[f32], want: &[f32], x: &[f32]) -> f64 {
	let d = |a: &[f32], b: &[f32]| -> f64 {
		let s = a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2));
		s.sum()
	};
	(d(y, want) / d(x, want)).sqrt()
}

/// The sizes of the model that the reference points `dir` are of, and the cap of its logits.
fn model(c: &Config, dir: &Path) -> Res<(Sizes, Option<(f32, f32)>)> {
	Ok(match c.arch {
		Arch::Muse => {
			let d = muse::check::dims_in(dir)?;
			(d.into(), Some((muse::CAP, muse::OUT as f32)))
		}
		_ => (dims_in(dir)?.into(), None),
	})
}

fn layers(c: &Config, dir: &Path, t: &Text, sizes: &[usize], ls: &[usize]) -> Res<()> {
	let d = model(c, dir)?.0;
	let all: Vec<usize> = (0..d.nl).collect();
	let ls = if ls.is_empty() { &all } else { ls };
	let x = ls.iter().map(|&l| Ok((l, check::before(dir, &t.name, l)?)));
	let x = x.collect::<Res<Vec<_>>>()?;
	// (a GGUF has no build to simulate: its own float model is the reference)
	let sim = match (c.gguf(), c.arch) {
		(Some(_), _) => Vec::new(),
		(_, Arch::Muse) => muse::check::alone(&c.weights, &x)?,
		_ => check::alone(&c.weights, &x)?,
	};
	let mut e = Engine::load(c, t.ids.len())?;
	let mut worst = [0f64; 2];
	for (i, (l, x)) in x.iter().enumerate() {
		let y = e.one(*l, x, sizes)?;
		let want = check::before(dir, &t.name, l + 1)?;
		let sim = sim.get(i).unwrap_or(&want);
		let v = [off(&y, &want, x), off(&y, sim, x)];
		println!(
			"layer {l:2} {:6} {:.4} off the reference (simulated {:.4}), {:.5} off the simulation",
			match d.is_attn(*l) {
				true => "attn",
				false if d.window.is_some() => "window",
				false => "delta",
			},
			v[0],
			off(sim, &want, x),
			v[1],
		);
		worst = [worst[0].max(v[0]), worst[1].max(v[1])];
	}
	println!("at most {:.4} and {:.5}", worst[0], worst[1]);
	Ok(())
}

fn engine(c: &Config, dir: &Path, t: &Text, sizes: &[usize]) -> Res<()> {
	let (d, cap) = model(c, dir)?;
	let mut e = Engine::load(c, t.ids.len())?;
	give_images(c, &mut e, &dir.join(&t.name).join("images.txt"), &t.ids)?;
	let (v, few, mut held, mut turn) = (e.vocab(), e.spec_k(), Vec::new(), sizes.iter().cycle());
	let k = check::score(dir, t, (d.w, cap), (false, usize::MAX), |_, n| {
		while held.len() < n * v {
			let at = e.pos();
			let k = turn.next().map_or(1, |&k| k.min(t.ids.len() - at));
			e.call(&t.ids[at..at + k], 0)?;
			for r in (0..k).step_by(few) {
				held.extend_from_slice(e.rows(r, few.min(k - r))?);
			}
		}
		let rest = held.split_off(n * v);
		Ok(std::mem::replace(&mut held, rest))
	})?;
	println!("{} in calls of {sizes:?}: {k}", t.name);
	Ok(())
}

/// The images of a text that has some, whose files `list` names, through the engine's tower to where
/// their runs of placeholders are in `ids`.
fn give_images(c: &Config, e: &mut Engine, list: &Path, ids: &[u32]) -> Res<()> {
	let Ok(files) = std::fs::read_to_string(list) else {
		return Ok(());
	};
	let (vc, grid) = chat::vision::describe(c.vision.as_ref().ok_or("no vision tower")?)?;
	let pad = c.tokenizer()?.token_id(MUSE.image.pad);
	let (mut seen, mut at) = (Vec::new(), 0);
	for f in files.lines() {
		let img = imgio::load(f)?;
		let g = vc.grid([img.width, img.height], None)?;
		let p = vc.prepare(&img, &g, &grid);
		let run = ids[at..].iter().position(|&t| Some(t) == pad);
		let start = at + run.ok_or("fewer runs of placeholders than images")?;
		at = start + g.tokens();
		seen.push((start, g, e.encode_image(&p.patches, &p.pos, &p.hw)?));
	}
	let spans: Vec<ImageSpan> = seen
		.iter()
		.map(|(start, g, emb)| ImageSpan {
			start: *start,
			grid_w: g.mw,
			grid_h: g.mh,
			emb,
		})
		.collect();
	e.images(ids.len(), &spans)
}

/// The logits after each of `ids`, one by one.
fn ones(e: &mut dyn FnMut(&[u32]) -> Res<Vec<f32>>, ids: &[u32]) -> Res<Vec<Vec<f32>>> {
	ids.chunks(1).map(e).collect()
}

fn same(what: &str, a: &[Vec<f32>], b: &[Vec<f32>]) -> Res<()> {
	let differ = a.iter().zip(b).filter(|(a, b)| a != b).count();
	println!("{what}: {differ} of {} rows differ", a.len());
	match differ {
		0 => Ok(()),
		_ => Err(format!("{what}: not the same")),
	}
}

fn state(c: &Config, t: &Text) -> Res<()> {
	const ONES: usize = 16;
	let (n, ids) = (t.ids.len(), &t.ids);
	let (a, b) = (n / 2 + 3, n - ONES);
	let mut e = Engine::load(c, n)?;
	let go = |e: &mut Engine, from: usize| -> Res<Vec<Vec<f32>>> {
		let first = e.forward(&ids[from..b])?;
		let mut v = ones(&mut |i| e.forward(i), &ids[b..])?;
		v.push(first);
		Ok(v)
	};
	e.forward(&ids[..a])?;
	let half = e.snapshot()?;
	let want = go(&mut e, a)?;
	let t0 = Instant::now();
	let end = e.snapshot()?;
	let bytes: usize = end.iter().flatten().map(|c| c.len()).sum();
	println!(
		"a state after {n} positions: {:.0} MB, saved in {:.0} ms",
		bytes as f64 / 1e6,
		1e3 * t0.elapsed().as_secs_f64()
	);
	let t0 = Instant::now();
	e.restore(&half)?;
	println!("back in {:.0} ms", 1e3 * t0.elapsed().as_secs_f64());
	same("back in the same sequence", &go(&mut e, a)?, &want)?;
	e.reset()?;
	e.forward(&ids[7..b])?;
	let t0 = Instant::now();
	e.restore(&half)?;
	println!(
		"back from another one in {:.0} ms",
		1e3 * t0.elapsed().as_secs_f64()
	);
	same("back from another sequence", &go(&mut e, a)?, &want)?;
	// (the one with more room takes the same drafter)
	let mut c = c.clone();
	e.pin(&mut c);
	drop(e);
	let mut e = Engine::load(&c, n + 5000)?;
	e.restore(&half)?;
	same("in another engine with more room", &go(&mut e, a)?, &want)
}

/// The logits after a piece, of single tokens and of a call of a few at these depths with the keys
/// and values in VRAM as far as they fit and again with all of them in RAM: bit by bit the same. The
/// text is repeated as often as it takes.
fn pages(c: &Config, t: &Text, depths: &[usize]) -> Res<()> {
	const ONES: usize = 16;
	let most = depths.iter().copied().max().unwrap_or(0) + ONES + MOST;
	let ids: Vec<u32> = t.ids.iter().copied().cycle().take(most).collect();
	let mut e = Engine::load(c, most)?;
	let few = e.spec_k();
	let mut want: Vec<Vec<f32>> = Vec::new();
	let mut differ = 0;
	for far in [false, true] {
		e.reset()?;
		if far {
			e.limit(0)?;
		}
		let mut i = 0;
		for &n in depths {
			let (t0, from) = (Instant::now(), e.pos());
			let mut rows = vec![e.forward(&ids[from..n])?];
			let fed = (n - from) as f64 / t0.elapsed().as_secs_f64();
			let t0 = Instant::now();
			rows.extend(ones(&mut |i| e.forward(i), &ids[n..n + ONES])?);
			let one = 1e3 * t0.elapsed().as_secs_f64() / ONES as f64;
			let state = e.snapshot()?;
			let t0 = Instant::now();
			verify(&mut e, &ids[n + ONES..n + ONES + few])?;
			let all = 1e3 * t0.elapsed().as_secs_f64();
			rows.push(e.last(few).to_vec());
			e.restore(&state)?;
			println!(
				"{n} positions, those of {} in VRAM: {fed:.0} tok/s, then a token in {one:.1} ms, {few} in {all:.1}",
				e.near().min(n)
			);
			for r in rows {
				match far {
					true => differ += (r != want[i]) as usize,
					false => want.push(r),
				}
				i += 1;
			}
		}
	}
	println!("{differ} of {} rows differ", want.len());
	match differ {
		0 => Ok(()),
		_ => Err("not the same".into()),
	}
}

/// Positions of a call that drafts are checked with, at most of any model.
const MOST: usize = 16;

/// Positions of the state that deeper ones are made of, and its chunks.
const BASE: usize = 16 * SEG;

/// A state after `segs` chunks of positions: what is not in chunks is `base`'s, and chunk `i` is its
/// chunk `of(i)`.
fn deeper(base: &[Vec<Chunk>], segs: usize, of: impl Fn(usize) -> usize) -> Res<Vec<Vec<Chunk>>> {
	let [at, fixed, keys] = base else {
		return Err(format!("a state of {} parts", base.len()));
	};
	let mut at = quant::snap::concat(at).to_vec();
	at[..8].copy_from_slice(&((segs * SEG) as u64).to_le_bytes());
	let keys = (0..segs).map(|i| keys[of(i)].clone()).collect();
	Ok(vec![vec![Arc::new(Data::U8(at))], fixed.clone(), keys])
}

fn depth(c: &Config, t: &Text, depths: &[usize]) -> Res<()> {
	const PIECES: usize = 4;
	const ONES: usize = 16;
	const CALLS: usize = 4;
	let most = depths.iter().copied().max().unwrap_or(0).max(BASE);
	let mut e = Engine::load(c, most)?;
	let few = e.spec_k();
	e.feed_mm(&t.ids[..BASE], &[])?;
	let base = e.snapshot()?;
	let ms = |f: &mut dyn FnMut() -> Res<()>| -> Res<f64> {
		let t = Instant::now();
		f()?;
		Ok(1e3 * t.elapsed().as_secs_f64())
	};
	for &n in depths {
		let segs = n.saturating_sub(PIECES * CHUNK + ONES + CALLS * few) / SEG;
		let took = ms(&mut || e.restore(&deeper(&base, segs, |i| i % (BASE / SEG))?))?;
		let mut ids = t.ids[BASE..].iter().copied();
		let mut times = [PIECES, ONES, CALLS]
			.into_iter()
			.zip([CHUNK, 1, few])
			.map(|(times, k)| {
				let mut one = || {
					let v: Vec<u32> = ids.by_ref().take(k).collect();
					ms(&mut || match k {
						CHUNK => e.feed_mm(&v, &[]),
						_ => verify(&mut e, &v),
					})
				};
				(0..times).map(|_| one()).collect::<Res<Vec<_>>>()
			})
			.collect::<Res<Vec<_>>>()?;
		let [piece, one, all] = [0, 1, 2].map(|i| mid(&mut times[i]));
		println!(
			"{} positions, those of {} in VRAM: {:.0} tok/s, a token in {one:.1} ms, {few} in {all:.1} (state back in {took:.0} ms)",
			e.pos(),
			e.near().min(n),
			1e3 * CHUNK as f64 / piece,
		);
		for (k, t, n) in e.shares() {
			println!("    {k:18} {:8.3} ms in {n} steps", 1e3 * t);
		}
	}
	Ok(())
}

/// Whether the model goes on with a passage of the text's beginning when it comes again at these
/// depths, and without the passage there.
fn recall(c: &Config, t: &Text, depths: &[usize]) -> Res<()> {
	// where the passage is, how much of it is given and asked for, and the text before it comes again
	const FROM: usize = 4 * SEG + 900;
	const GIVEN: usize = 32;
	const ASKED: usize = 256;
	const BETWEEN: usize = 4 * SEG;
	let (first, last) = (FROM / SEG, (FROM + GIVEN + ASKED) / SEG);
	let own = |i: usize| if i < 8 { i } else { 8 + i % 8 };
	let most = depths
		.iter()
		.copied()
		.max()
		.unwrap_or(0)
		.max(BASE + BETWEEN);
	let mut e = Engine::load(c, most)?;
	e.feed_mm(&t.ids[..BASE], &[])?;
	let (base, v, few) = (e.snapshot()?, e.vocab(), e.spec_k());
	for &n in depths {
		let segs = (n.saturating_sub(BETWEEN + GIVEN + ASKED) / SEG).max(BASE / SEG);
		for with in [true, false] {
			let of = |i| match (first..=last).contains(&i) && !with {
				true => 8 + i % 8,
				false => own(i),
			};
			e.restore(&deeper(&base, segs, of)?)?;
			e.feed_mm(&t.ids[BASE..BASE + BETWEEN], &[])?;
			let ids = &t.ids[FROM..FROM + GIVEN + ASKED];
			e.feed_mm(&ids[..GIVEN - 1], &[])?;
			let (mut sum, mut right) = (0f64, 0);
			for (i, k) in ids[GIVEN - 1..GIVEN + ASKED - 1].chunks(few).enumerate() {
				verify(&mut e, k)?;
				let next = &ids[GIVEN + i * few..];
				for (l, &want) in e.last(k.len()).chunks_exact(v).zip(next) {
					let top = l.iter().copied().fold(f32::MIN, f32::max);
					let all: f64 = l.iter().map(|&x| ((x - top) as f64).exp()).sum();
					sum += all.ln() - (l[want as usize] - top) as f64;
					right += (l[want as usize] == top) as usize;
				}
			}
			println!(
				"at {} positions, the passage {}: {right} of {ASKED} tokens right, NLL {:.3}",
				e.pos(),
				if with { "at 5000" } else { "not there" },
				sum / ASKED as f64
			);
		}
	}
	Ok(())
}

fn lost(c: &Config, t: &Text) -> Res<()> {
	let (n, ids) = (t.ids.len().min(3 * CHUNK), &t.ids);
	let mut s = Session::load(c, n + 64)?;
	let mut run = |broken: bool| -> Res<Vec<Vec<f32>>> {
		s.reset()?;
		s.feed(&ids[..CHUNK])?;
		let _kept = s.snapshot()?;
		s.feed(&ids[CHUNK..2 * CHUNK])?;
		let mut out = Vec::new();
		for (i, t) in ids[2 * CHUNK..n].iter().take(24).enumerate() {
			if broken && (i == 0 || i == 16) {
				s.card().ok_or("no engine")?.give_up();
			}
			out.push(s.forward(&[*t])?);
		}
		Ok(out)
	};
	let want = run(false)?;
	let t0 = Instant::now();
	let got = run(true)?;
	println!("two losses: {:.1} s", t0.elapsed().as_secs_f64());
	let top = |v: &Vec<f32>| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
	let agree = want.iter().zip(&got).filter(|(a, b)| top(a) == top(b));
	let most = want.iter().zip(&got).flat_map(|(a, b)| a.iter().zip(b));
	let most = most.map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
	println!(
		"top choices the same: {} of {}; logits at most {most} apart",
		agree.count(),
		want.len()
	);
	// (an image model's job)
	let next = ids[2 * CHUNK + 24];
	let state = s.snapshot()?;
	let a = s.forward(&[next])?;
	s.restore(&state)?;
	drop(state);
	s.make_room(6 << 30)?;
	let left = offload::card::Card::new(None)?.vram().left(0);
	let t0 = Instant::now();
	let b = s.forward(&[next])?;
	println!(
		"{:.1} GiB of room made, back after {:.1} s",
		left as f64 / (1u64 << 30) as f64,
		t0.elapsed().as_secs_f64()
	);
	same("after making room", &[b], &[a])
}

fn time(c: &Config, t: &Text, sizes: &[usize]) -> Res<()> {
	const ROUNDS: usize = 5;
	const ONES: usize = 64;
	let most = sizes.iter().copied().max().unwrap_or(0) + ONES;
	if most > t.ids.len() {
		return Err(format!("the text has only {} tokens", t.ids.len()));
	}
	let mut e = Engine::load(c, most)?;
	for &n in sizes {
		let mut v = [Vec::new(), Vec::new()];
		for round in 0..ROUNDS {
			let from = round * 997 % (t.ids.len() - n - ONES + 1);
			let ids = &t.ids[from..from + n + ONES];
			e.reset()?;
			for (i, part) in [&ids[..n], &ids[n..]].into_iter().enumerate() {
				let (t0, card) = (Instant::now(), e.stats.card);
				match i {
					0 => drop(e.forward(part)?),
					_ => drop(ones(&mut |i| e.forward(i), part)?),
				}
				let per = 1.0 / part.len() as f64;
				// (the first round wakes the card)
				if round > 0 {
					v[i].push([
						t0.elapsed().as_secs_f64() * per,
						(e.stats.card - card) * per,
					]);
				}
				let sh = e.shares();
				if round + 1 == ROUNDS {
					let all: f64 = sh.iter().map(|s| s.1).sum();
					for (k, t, n) in sh {
						println!(
							"    {k:10} {:5.1} % {:8.3} ms in {n} steps",
							100.0 * t / all,
							1e3 * t
						);
					}
				}
			}
		}
		let mid = |v: &mut Vec<[f64; 2]>| {
			v.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
			v[v.len() / 2]
		};
		let [p, d] = v.each_mut().map(mid);
		println!(
			"{n} tokens: {:.0} tok/s ({:.0} on the card); then a token in {:.2} ms ({:.2} on the card)",
			1.0 / p[0],
			1.0 / p[1],
			1e3 * d[0],
			1e3 * d[1]
		);
	}
	Ok(())
}

fn calls(c: &Config, t: &Text, from: usize, sizes: &[usize]) -> Res<()> {
	const TIMES: usize = 24;
	let room = from + (TIMES + 1) * (2 * sizes.len() + 6) + 2 * MOST;
	let ids: Vec<u32> = t.ids.iter().copied().cycle().take(room).collect();
	let mut e = Engine::load(c, room)?;
	e.feed_mm(&ids[..from], &[])?;
	let run = |e: &mut Engine, what: String, one: &mut dyn FnMut(&mut Engine) -> Res<f64>| {
		// (the first one is recorded)
		one(e)?;
		e.shares();
		let mut ms = (0..TIMES).map(|_| one(e)).collect::<Res<Vec<_>>>()?;
		println!("{what}: {:.2} ms", mid(&mut ms));
		for (k, t, n) in e.shares() {
			let t = 1e3 * t / TIMES as f64;
			println!("    {k:18} {t:8.3} ms in {} steps", n / TIMES);
		}
		Ok::<(), String>(())
	};
	for &k in sizes {
		run(&mut e, format!("a call of {k}"), &mut |e| {
			let (at, t) = (e.pos(), Instant::now());
			verify(e, &ids[at..at + k])?;
			let ms = 1e3 * t.elapsed().as_secs_f64();
			e.commit(&[0])?;
			Ok(ms)
		})?;
	}
	let few = e.spec_k();
	if e.may_fork() {
		for &k in sizes.iter().filter(|&&k| k > 4) {
			run(&mut e, format!("a tree of {k}"), &mut |e| {
				let at = e.pos();
				let (fed, _) = a_tree(&ids[at..at + 4], k, 3);
				let t = Instant::now();
				e.verify(&fed)?;
				let ms = 1e3 * t.elapsed().as_secs_f64();
				e.commit(&[0])?;
				Ok(ms)
			})?;
		}
		let mut host = Vec::new();
		run(
			&mut e,
			"a block and its tree, 4 rows moved".into(),
			&mut |e| {
				let at = e.pos();
				let (fed, path) = a_tree(&ids[at..at + 4], few, 3);
				e.verify(&fed)?;
				e.commit(&path)?;
				e.shares();
				let t = Instant::now();
				let card = e.stats.card;
				e.tree(ids[e.pos()], few - 1, true)?;
				let ms = 1e3 * t.elapsed().as_secs_f64();
				host.push(ms - 1e3 * (e.stats.card - card));
				Ok(ms)
			},
		)?;
		println!("    of it not on the card: {:.2} ms", mid(&mut host));
	}
	if e.drafter().is_some() {
		run(&mut e, "a block of drafts".into(), &mut |e| {
			let t = Instant::now();
			e.all_drafts(ids[e.pos()])?;
			Ok(1e3 * t.elapsed().as_secs_f64())
		})?;
	}
	Ok(())
}

/// Positions that [`drafts`] feeds.
const AGAIN: usize = 240;

fn mid(v: &mut [f64]) -> f64 {
	v.sort_unstable_by(f64::total_cmp);
	v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn verify(e: &mut Engine, ids: &[u32]) -> Res<()> {
	Core::verify(e, &Fed::text(ids.to_vec()))
}

/// A tree of `k` tokens with the text `right` in it, and the rows of that. The others are wrong and follow
/// any of the ones before them.
fn a_tree(right: &[u32], k: usize, seed: u32) -> (Fed, Vec<usize>) {
	let mut x = seed.wrapping_mul(2_654_435_761) | 1;
	let mut any = |n: usize| {
		x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
		(x >> 8) as usize % n
	};
	let (mut ids, mut after, mut path) = (vec![right[0]], Vec::new(), vec![0]);
	while ids.len() < k {
		let (left, room) = (right.len() - path.len(), k - ids.len());
		if left > 0 && (left == room || any(2) == 0) {
			after.push(path[path.len() - 1]);
			path.push(ids.len());
			ids.push(right[path.len() - 1]);
		} else {
			after.push(any(ids.len()));
			ids.push(any(100_000) as u32);
		}
	}
	(Fed::tree(ids, after), path)
}

fn drafts(c: &Config, t: &Text, from: usize) -> Res<()> {
	let (ids, end) = (&t.ids, from + AGAIN);
	if end + MOST > ids.len() {
		return Err(format!("the text has only {} tokens", ids.len()));
	}
	let mut e = Engine::load(c, end + 2 * MOST)?;
	let (v, few) = (e.vocab(), e.spec_k());
	e.feed_mm(&ids[..from], &[])?;
	let start = e.snapshot()?;
	let ms = |t: Instant| 1e3 * t.elapsed().as_secs_f64();
	let (mut want, mut first, mut draft) = (Vec::new(), Vec::new(), Vec::new());
	for at in from..end {
		verify(&mut e, &ids[at..at + 1])?;
		want.push(e.last(1).to_vec());
		if e.drafter().is_some() {
			let t = Instant::now();
			first.push(e.first_draft(ids[at + 1])?.to_vec());
			draft.push(ms(t));
		}
	}
	e.restore(&start)?;
	let (mut at, mut turn, mut rows, mut other, mut looked, mut trees) = (from, 0, 0, 0, 0, 0);
	let (mut call, mut back) = (vec![Vec::new(); few + 1], Vec::new());
	while at + few <= end {
		let k = turn * 5 % few + 1;
		let fork = turn % 2 > 0 && e.may_fork();
		// (half of a tree's rows at most, so that it has branches)
		let keep = (turn * 3 % few + 1).min(if fork { k.div_ceil(2) } else { k });
		let (feed, path) = match fork {
			true => a_tree(&ids[at..at + keep], k, turn as u32),
			false => {
				let mut feed = ids[at..at + k].to_vec();
				let wrong = feed[keep..].iter_mut();
				wrong.for_each(|t| *t = (*t * 7 + 13) % 100_000);
				(Fed::text(feed), (0..keep).collect())
			}
		};
		trees += !feed.is_text() as usize;
		let t = Instant::now();
		e.verify(&feed)?;
		call[k].push(ms(t));
		let got = path.iter().map(|r| &e.last(k)[r * v..][..v]);
		rows += got.zip(&want[at - from..]).filter(|(a, b)| a != b).count();
		let t = Instant::now();
		e.commit(&path)?;
		if keep < k {
			back.push(ms(t));
		}
		at += keep;
		turn += 1;
		// (without drafts now and then: the MTP layer catches up later)
		if turn % 3 > 0 && e.drafter().is_some() {
			looked += 1;
			other += (e.first_draft(ids[at])? != &first[at - 1 - from][..]) as usize;
		}
	}
	// a state saved right after a call was taken back in part
	e.restore(&start)?;
	let mut feed = ids[from..from + few].to_vec();
	feed[2..].fill(ids[from]);
	match e.may_fork() {
		true => {
			let (feed, path) = a_tree(&ids[from..from + 2], few, 1);
			e.verify(&feed)?;
			e.commit(&path)?;
		}
		false => {
			verify(&mut e, &feed)?;
			e.commit(&[0, 1])?;
		}
	}
	let state = e.snapshot()?;
	e.reset()?;
	e.restore(&state)?;
	verify(&mut e, &ids[from + 2..from + 3])?;
	same(
		"saved after taking back",
		&[e.last(1).to_vec()],
		&want[2..3],
	)?;
	println!(
		"{turn} calls, {trees} of them trees: {rows} of {} rows differ, {other} of {looked} first drafts",
		at - from
	);
	for (k, v) in call.iter_mut().enumerate().skip(1) {
		println!("a call of {k}: {:.2} ms", mid(v));
	}
	println!(
		"taking back {:.2} ms, a draft or a block {:.2} ms",
		mid(&mut back),
		mid(&mut draft)
	);
	for (k, t, n) in e.shares() {
		println!("    {k:18} {:8.3} ms in {n} steps", 1e3 * t);
	}
	match rows + other {
		0 => Ok(()),
		_ => Err("not the same".into()),
	}
}

fn mtp(c: &Config, dir: &Path, t: &Text, most: usize) -> Res<()> {
	let mut e = Engine::load(c, t.ids.len())?;
	if e.drafter() != Some(chat::qwen35::weights::Drafts::Mtp) {
		return Err("the MTP layer is not loaded: QWEN_DRAFTER=mtp".into());
	}
	let (d, cap) = model(c, dir)?;
	let k = check::score(dir, t, (d.w, cap), (true, most), |p, n| {
		let mut out = Vec::new();
		for at in p..p + n {
			e.call(&t.ids[at..at + 1], 0)?;
			out.extend_from_slice(e.first_draft(t.ids[at + 1])?);
		}
		Ok(out)
	})?;
	println!("{}, MTP layer: {k}", t.name);
	Ok(())
}

fn taken(c: &Config, t: &Text) -> Res<()> {
	let (ids, n) = (&t.ids, t.ids.len());
	let mut e = Engine::load(c, n + MOST)?;
	let (few, mut sum, mut blocks) = (e.spec_k(), 0, 0);
	let at = t.scored.iter().copied().step_by(8);
	for p in at.filter(|&p| p > 0 && p + few <= n) {
		e.feed_mm(&ids[e.pos()..p], &[])?;
		let d = e.all_drafts(ids[p])?;
		let right = d.iter().zip(&ids[p + 1..]).take_while(|(a, b)| a == b);
		sum += right.count();
		blocks += 1;
	}
	println!(
		"{}: {:.3} drafts taken a block, {blocks} blocks",
		t.name,
		sum as f64 / blocks as f64
	);
	Ok(())
}

/// Tokens of the text that trees of so many drafts would have, and what a chain has.
fn trees(c: &Config, t: &Text, sizes: &[usize]) -> Res<()> {
	let (ids, n) = (&t.ids, t.ids.len());
	let mut e = Engine::load(c, n + MOST)?;
	let few = e.spec_k();
	let (mut sums, mut blocks, mut took) = (vec![0; sizes.len() + 1], 0, 0f64);
	let at = t.scored.iter().copied().step_by(8);
	for p in at.filter(|&p| p > 0 && p + few <= n) {
		e.feed_mm(&ids[e.pos()..p], &[])?;
		let d = e.all_drafts(ids[p])?;
		let right = d.iter().zip(&ids[p + 1..]).take_while(|(a, b)| a == b);
		sums[0] += right.count();
		let most = *sizes.iter().max().expect("sizes");
		let t0 = Instant::now();
		let tree = e.tree(ids[p], most, true)?;
		took += t0.elapsed().as_secs_f64();
		for (s, &m) in sums[1..].iter_mut().zip(sizes) {
			let (mut node, mut i) = (0, p + 1);
			// (a tree's first nodes are the smaller tree)
			while let Some(k) = (0..m.min(tree.len()))
				.find(|&k| tree[k].after == node && i < n && tree[k].token == ids[i])
			{
				(node, i) = (k + 1, i + 1);
				*s += 1;
			}
		}
		blocks += 1;
	}
	println!(
		"{}: chain {:.3}; {:.2} ms a tree with its block",
		t.name,
		sums[0] as f64 / blocks as f64,
		1e3 * took / blocks as f64
	);
	for (s, m) in sums[1..].iter().zip(sizes) {
		println!("  a tree of {m:3}: {:.3}", *s as f64 / blocks as f64);
	}
	Ok(())
}

fn along(c: &Config, t: &Text, from: usize, n: usize) -> Res<()> {
	let end = (from + n).min(t.ids.len() - 1);
	let mut e = Engine::load(c, end + MOST)?;
	e.feed_mm(&t.ids[..from], &[])?;
	let (t0, mut calls, mut rows, mut trees) = (Instant::now(), 0, 0, 0);
	while e.pos() < end {
		let at = e.pos();
		let fed = e.drafts(t.ids[at])?;
		e.verify(&fed)?;
		let mut path = vec![0];
		while let Some(k) = fed.next(path[path.len() - 1], t.ids[at + path.len()]) {
			path.push(k);
			if at + path.len() > end {
				break;
			}
		}
		e.commit(&path)?;
		calls += 1;
		rows += fed.ids.len();
		trees += !fed.is_text() as usize;
	}
	let (s, n) = (t0.elapsed().as_secs_f64(), (e.pos() - from) as f64);
	println!(
		"{} from {from} on: {:.1} tok/s, {:.3} tokens a call of {:.1} positions, {:.0} % trees",
		t.name,
		n / s,
		n / calls as f64,
		rows as f64 / calls as f64,
		100.0 * trees as f64 / calls as f64
	);
	Ok(())
}

/// `f` five times: the last result and the middle time in ms.
fn five<T>(mut f: impl FnMut() -> Res<T>) -> Res<(T, f64)> {
	let mut times = Vec::new();
	let mut one = || -> Res<T> {
		let t0 = Instant::now();
		let v = f()?;
		times.push(1e3 * t0.elapsed().as_secs_f64());
		Ok(v)
	};
	for _ in 0..4 {
		one()?;
	}
	let v = one()?;
	Ok((v, mid(&mut times)))
}

/// Muse-Glimmer's tower and the images it is given, against transformers'. The drafter, in whose memory it
/// works, must draft the same after it, and a lost device change nothing.
fn muse_tower(c: &Config, t: &Text, dir: &Path) -> Res<()> {
	let p = c.vision.as_ref().ok_or("no vision tower")?;
	let (vc, grid) = chat::vision::describe(p)?;
	let mut e = Session::load(c, 2048)?;
	let half = t.ids.len().min(1024) / 2;
	e.feed(&t.ids[..half])?;
	let drafts = e.drafts(t.ids[half])?;
	let mut last = None;
	let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
	let floats = |p: &Path| -> Res<Vec<f32>> {
		let b = read(p)?;
		let v = b.chunks_exact(4);
		Ok(v.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
			.collect())
	};
	let all = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
	let mut all: Vec<_> = all.filter_map(|f| Some(f.ok()?.path())).collect();
	all.retain(|p| p.extension().is_some_and(|e| e == "txt"));
	all.sort();
	for p in all {
		let about = String::from_utf8(read(&p)?).map_err(|e| e.to_string())?;
		let (f, n) = about.split_once('\n').ok_or("no image")?;
		let n: Vec<usize> = n
			.split_whitespace()
			.filter_map(|v| v.parse().ok())
			.collect();
		let img = imgio::load(f)?;
		let g = vc.grid([img.width, img.height], Some(n[0]))?;
		if [g.gh, g.gw] != n[1..] {
			println!("{f} in {}: {} x {} patches, not {n:?}", n[0], g.gh, g.gw);
			continue;
		}
		let ours = vc.prepare(&img, &g, &grid);
		// (theirs: row by row, two frames of each)
		let (px, plen) = (floats(&p.with_extension("px.f32"))?, vc.plen());
		let theirs = ours.hw.iter().flat_map(|&(r, c)| {
			let i = r as usize * g.gw + c as usize;
			&px[2 * i * plen..][..plen]
		});
		let theirs: Vec<f32> = theirs.copied().collect();
		let steps = |a: f32, b: f32| ((a - b).abs() * 127.5).round() as usize;
		let d = ours.patches.iter().zip(&theirs).map(|(a, b)| steps(*a, *b));
		let (most, other) = d.fold((0, 0), |(m, n), d| (m.max(d), n + (d > 0) as usize));
		let want = floats(&p.with_extension("emb.f32"))?;
		let (got, ms) = five(|| e.encode_image(&theirs, &ours.pos, &ours.hw))?;
		let own = e.encode_image(&ours.patches, &ours.pos, &ours.hw)?;
		if e.drafts(t.ids[half])? != drafts {
			return Err("other drafts after an image".into());
		}
		// (the model normalizes them)
		let normed = |v: &[f32]| -> Vec<f32> {
			let row = |r: &[f32]| {
				let m = r.iter().map(|v| v * v).sum::<f32>() / r.len() as f32;
				let s = (m + 1e-5).powf(-0.5);
				r.iter().map(|v| v * s).collect::<Vec<_>>()
			};
			v.chunks_exact(vc.proj).flat_map(row).collect()
		};
		let raw = own;
		let (want, got, own) = (normed(&want), normed(&got), normed(&raw));
		let zero = vec![0f32; want.len()];
		println!(
			"{}: {} tokens in {ms:.0} ms, {:.5} off the float tower, from our own pixels {:.5}; {:.3} % of these differ, by {most} at most",
			p.file_stem().and_then(|s| s.to_str()).unwrap_or(""),
			g.tokens(),
			off(&got, &want, &zero),
			off(&own, &want, &zero),
			100.0 * other as f64 / theirs.len() as f64,
		);
		last = Some((ours, raw));
	}
	let (p, want) = last.ok_or("no images")?;
	e.card().ok_or("no engine")?.give_up();
	let got = e.encode_image(&p.patches, &p.pos, &p.hw)?;
	println!("{} drafts, the same after each image", drafts.ids.len() - 1);
	match got == want {
		true => Ok(()),
		false => Err("another result after a loss".into()),
	}
}

fn tower(c: &Config, t: &Text, files: &[String]) -> Res<()> {
	if let (Arch::Muse, [dir]) = (c.arch, files) {
		return muse_tower(c, t, Path::new(dir));
	}
	let [ck, files @ ..] = files else {
		return Err("tower BF16_DIR IMAGE...".into());
	};
	let m = cardbuild::vis::model(&cardbuild::st::Checkpoint::open(Path::new(ck))?)?;
	let mut e = Engine::load(c, 2048)?;
	for f in files {
		let img = imgio::load(f)?;
		let g = m.grid_for(img.width, img.height, vision::DEFAULT_MAX_TOKENS)?;
		let c = &m.cfg;
		let patches = vision::patchify(&img, &g, c.patch_size, c.merge_size, c.mean, c.std);
		let pos = vision::tower::position_embedding(c, &m.pos_w, &g);
		let hw = vision::patch_positions(&g, c.merge_size);
		let (got, ms) = five(|| e.encode_image(&patches, &pos, &hw))?;
		let want = vision::tower::forward(&m, &patches, &g);
		let zero = vec![0f32; want.len()];
		println!(
			"{f}: {} tokens in {ms:.0} ms, {:.5} off the float tower",
			g.tokens(),
			off(&got, &want, &zero)
		);
	}
	Ok(())
}

fn main() -> Res<()> {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let [model, dir, text, what, rest @ ..] = &a[..] else {
		return Err(
			"MODEL.card REF TEXT layers|engine|state|lost|pages|depth|recall|time|calls|drafts|mtp|taken|tower ...".into(),
		);
	};
	let nums = |s: &str| -> Res<Vec<usize>> {
		let n = |v: &str| v.parse().map_err(|_| format!("{v}: no number"));
		s.split(',').map(n).collect()
	};
	let (c, dir) = (Config::parse(model)?, Path::new(dir));
	if what == "tower" {
		return tower(&c, &Text::open(dir, text)?, rest);
	}
	let sizes = rest.first().map_or(Ok(vec![CHUNK]), |s| nums(s))?;
	let t = Text::open(dir, text)?;
	match what.as_str() {
		"layers" => {
			let ls = rest.iter().skip(1).map(|l| nums(l));
			layers(&c, dir, &t, &sizes, &ls.collect::<Res<Vec<_>>>()?.concat())
		}
		"engine" => engine(&c, dir, &t, &sizes),
		"state" => state(&c, &t),
		"lost" => lost(&c, &t),
		"pages" => pages(&c, &t, &sizes),
		"depth" => depth(&c, &t, &sizes),
		"trees" => trees(&c, &t, &sizes),
		"along" => match sizes[..] {
			[from, n] => along(&c, &t, from, n),
			_ => Err("along FROM,N".into()),
		},
		"recall" => recall(&c, &t, &sizes),
		"time" => time(&c, &t, &sizes),
		"calls" => {
			let k = rest.get(1).ok_or("calls N SIZES")?;
			calls(&c, &t, sizes[0], &nums(k)?)
		}
		"drafts" => drafts(&c, &t, sizes[0]),
		"mtp" => mtp(&c, dir, &t, sizes[0]),
		"taken" => taken(&c, &t),
		w => Err(format!("{w}: no check")),
	}
}
