//! Checks Qwen3.8-27B's engine against the reference points (`docs/qwen38-27b.md`).
//!
//!     cargo run --release -p chat --features vulkan --example q35check --
//!         MODEL.card REF TEXT layers SIZES [L...]
//!         MODEL.card REF TEXT engine SIZES
//!         MODEL.card REF TEXT state
//!         MODEL.card REF TEXT lost
//!         MODEL.card REF TEXT pages|depth N[,N...]
//!         MODEL.card REF TEXT time N[,N...]
//!         MODEL.card REF TEXT drafts N
//!         MODEL.card REF TEXT mtp N
//!         MODEL.card REF TEXT taken
//!         MODEL.card REF TEXT tower BF16_DIR IMAGE...
//!
//! `layers` feeds layers the reference's input in calls of SIZES positions in turns, and compares the
//! results with the float model's and with the same layers of the build simulated. `engine` is the
//! engine from token ids to logits. `state` saves the state in two places and goes on: what
//! follows must be the same bit by bit after each way back to it. `lost` loses the device on the way
//! and compares the logits after it. `depth` times pieces, tokens and calls of 8 at these depths of the
//! repeated text; `pages` does so again with all keys and values in RAM, with the same logits bit by bit. `time` takes prompts of N tokens from the text and 64
//! tokens one by one after them (`QWEN_CARD_SHARES`: by step).
//!
//! `drafts` feeds the text from position N on one by one, and then again in calls with wrong tokens that
//! are taken back: the logits and the first drafts must be the same bit by bit, also after a state saved
//! right behind that; and it says what calls cost. `mtp` compares the MTP layer's logits of the first N positions with the float model's, `taken`
//! counts the DFlash2 drafter's drafts that are the text's next tokens, as `nbcheck 27-check` does.
//! `tower` compares the vision tower with the float one on images.

use std::path::Path;
use std::time::Instant;

use cardbuild::qwen35::{check, dims_in, Text};
use chat::config::Config;
use chat::qwen35::engine::Engine;
use chat::qwen35::layers::{CHUNK, FEW};
use chat::session::{Core, Session};

type Res<T> = Result<T, String>;

/// The error of `y` against `want`, relative to what `want` adds to `x`.
fn off(y: &[f32], want: &[f32], x: &[f32]) -> f64 {
	let d = |a: &[f32], b: &[f32]| -> f64 {
		let s = a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2));
		s.sum()
	};
	(d(y, want) / d(x, want)).sqrt()
}

fn layers(c: &Config, dir: &Path, t: &Text, sizes: &[usize], ls: &[usize]) -> Res<()> {
	let d = dims_in(dir)?;
	let all: Vec<usize> = (0..d.nl).collect();
	let ls = if ls.is_empty() { &all } else { ls };
	let x = ls.iter().map(|&l| Ok((l, check::before(dir, &t.name, l)?)));
	let x = x.collect::<Res<Vec<_>>>()?;
	// (a GGUF has no build to simulate: its own float model is the reference)
	let sim = match c.gguf() {
		Some(_) => Vec::new(),
		None => check::alone(&c.weights, &x)?,
	};
	let mut e = Engine::load(c, t.ids.len())?;
	let mut worst = [0f64; 2];
	for (i, (l, x)) in x.iter().enumerate() {
		let y = e.one(*l, x, sizes)?;
		let want = check::before(dir, &t.name, l + 1)?;
		let sim = sim.get(i).unwrap_or(&want);
		let v = [off(&y, &want, x), off(&y, sim, x)];
		println!(
			"layer {l:2} {:5} {:.4} off the reference (simulated {:.4}), {:.5} off the simulation",
			if d.is_attn(*l) { "attn" } else { "delta" },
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
	let mut e = Engine::load(c, t.ids.len())?;
	let (v, mut held, mut turn) = (e.vocab(), Vec::new(), sizes.iter().cycle());
	let k = check::score(dir, t, (false, usize::MAX), |_, n| {
		while held.len() < n * v {
			let at = e.pos();
			let k = turn.next().map_or(1, |&k| k.min(t.ids.len() - at));
			e.call(&t.ids[at..at + k], 0)?;
			for r in (0..k).step_by(FEW) {
				held.extend_from_slice(e.rows(r, FEW.min(k - r))?);
			}
		}
		let rest = held.split_off(n * v);
		Ok(std::mem::replace(&mut held, rest))
	})?;
	println!("{} in calls of {sizes:?}: {k}", t.name);
	Ok(())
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
/// and values in VRAM as far as they fit and, with `far`, again with all of them in RAM: bit by bit
/// the same. The text is repeated as often as it takes.
fn pages(c: &Config, t: &Text, depths: &[usize], far: bool) -> Res<()> {
	const ONES: usize = 16;
	let most = depths.iter().copied().max().unwrap_or(0) + ONES + FEW;
	let ids: Vec<u32> = t.ids.iter().copied().cycle().take(most).collect();
	let mut e = Engine::load(c, most)?;
	let mut want: Vec<Vec<f32>> = Vec::new();
	let mut differ = 0;
	for &far in if far { &[false, true][..] } else { &[false] } {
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
			e.verify(&ids[n + ONES..n + ONES + FEW])?;
			let few = 1e3 * t0.elapsed().as_secs_f64();
			rows.push(e.last(FEW).to_vec());
			e.restore(&state)?;
			println!(
				"{n} positions, those of {} in VRAM: {fed:.0} tok/s, then a token in {one:.1} ms, {FEW} in {few:.1}",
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
	if far {
		println!("{differ} of {} rows differ", want.len());
	}
	match differ {
		0 => Ok(()),
		_ => Err("not the same".into()),
	}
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

/// Positions that [`drafts`] feeds.
const AGAIN: usize = 160;

fn mid(v: &mut [f64]) -> f64 {
	v.sort_unstable_by(f64::total_cmp);
	v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn drafts(c: &Config, t: &Text, from: usize) -> Res<()> {
	let (ids, end) = (&t.ids, from + AGAIN);
	if end + FEW > ids.len() {
		return Err(format!("the text has only {} tokens", ids.len()));
	}
	let mut e = Engine::load(c, end + 2 * FEW)?;
	let v = e.vocab();
	e.feed_mm(&ids[..from], &[])?;
	let start = e.snapshot()?;
	let ms = |t: Instant| 1e3 * t.elapsed().as_secs_f64();
	let (mut want, mut first, mut draft) = (Vec::new(), Vec::new(), Vec::new());
	for at in from..end {
		e.verify(&ids[at..at + 1])?;
		want.push(e.last(1).to_vec());
		if e.drafter().is_some() {
			let t = Instant::now();
			first.push(e.first_draft(ids[at + 1])?.to_vec());
			draft.push(ms(t));
		}
	}
	e.restore(&start)?;
	let (mut at, mut turn, mut rows, mut other, mut looked) = (from, 0, 0, 0, 0);
	let (mut call, mut back) = (vec![Vec::new(); FEW + 1], Vec::new());
	while at + FEW <= end {
		let k = turn * 5 % FEW + 1;
		let keep = (turn * 3 % FEW + 1).min(k);
		let mut feed = ids[at..at + k].to_vec();
		let wrong = feed[keep..].iter_mut();
		wrong.for_each(|t| *t = (*t * 7 + 13) % 100_000);
		let t = Instant::now();
		e.verify(&feed)?;
		call[k].push(ms(t));
		let got = e.last(keep).chunks_exact(v);
		rows += got.zip(&want[at - from..]).filter(|(a, b)| a != b).count();
		let t = Instant::now();
		e.commit(keep)?;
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
	let mut feed = ids[from..from + FEW].to_vec();
	feed[2..].fill(ids[from]);
	e.verify(&feed)?;
	e.commit(2)?;
	let state = e.snapshot()?;
	e.reset()?;
	e.restore(&state)?;
	e.verify(&ids[from + 2..from + 3])?;
	same(
		"saved after taking back",
		&[e.last(1).to_vec()],
		&want[2..3],
	)?;
	println!(
		"{turn} calls: {rows} of {} rows differ, {other} of {looked} first drafts",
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
	let k = check::score(dir, t, (true, most), |p, n| {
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
	let mut e = Engine::load(c, n + FEW)?;
	let (mut sum, mut blocks) = (0, 0);
	let at = t.scored.iter().copied().step_by(FEW);
	for p in at.filter(|&p| p > 0 && p + FEW <= n) {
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

fn tower(c: &Config, files: &[String]) -> Res<()> {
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
		let mut times = Vec::new();
		let mut got = Vec::new();
		for _ in 0..5 {
			let t0 = Instant::now();
			got = e.encode_image(&patches, &pos, &hw)?;
			times.push(1e3 * t0.elapsed().as_secs_f64());
		}
		let want = vision::tower::forward(&m, &patches, &g);
		let zero = vec![0f32; want.len()];
		println!(
			"{f}: {} tokens in {:.0} ms, {:.5} off the float tower",
			g.tokens(),
			mid(&mut times),
			off(&got, &want, &zero)
		);
	}
	Ok(())
}

fn main() -> Res<()> {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let [model, dir, text, what, rest @ ..] = &a[..] else {
		return Err(
			"MODEL.card REF TEXT layers|engine|state|lost|pages|depth|time|drafts|mtp|taken|tower ...".into(),
		);
	};
	let nums = |s: &str| -> Res<Vec<usize>> {
		let n = |v: &str| v.parse().map_err(|_| format!("{v}: no number"));
		s.split(',').map(n).collect()
	};
	let (c, dir) = (Config::parse(model)?, Path::new(dir));
	if what == "tower" {
		return tower(&c, rest);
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
		"pages" => pages(&c, &t, &sizes, true),
		"depth" => pages(&c, &t, &sizes, false),
		"time" => time(&c, &t, &sizes),
		"drafts" => drafts(&c, &t, sizes[0]),
		"mtp" => mtp(&c, dir, &t, sizes[0]),
		"taken" => taken(&c, &t),
		w => Err(format!("{w}: no check")),
	}
}
