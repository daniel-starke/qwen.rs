//! Checks the layers the card computes against the reference points
//! (`docs/qwen4.md`).
//!
//!     cargo run --release -p chat --features vulkan --example q4layers --
//!         MODEL.card REF TEXT N SIZES layers [L...]
//!         MODEL.card REF TEXT N SIZES run
//!         MODEL.card REF TEXT N SIZES host
//!         MODEL.card REF TEXT N SIZES engine
//!         MODEL.card REF TEXT N SIZES time
//!         MODEL.card REF TEXT N SIZES prefill
//!         MODEL.card REF TEXT N SIZE depth
//!         MODEL.card REF TEXT N SIZE context
//!         MODEL.card REF TEXT N SIZE state
//!         MODEL.card REF TEXT N SIZES mtp
//!         MODEL.card REF TEXT N SIZE drafts
//!         MODEL.card REF TEXT N SIZE lost
//!         MODEL.card REF TEXT N SIZES tower IMAGE...
//!
//! The first N positions of TEXT, in calls of SIZES positions (`1024`, or a
//! list taken in turns: `1,700,3`). `layers` feeds each layer the reference's
//! input and compares the result with the reference and with the same layer
//! computed on the host. `run` feeds each layer the one before it and ends in
//! the logits, through the reference's head; `host` is the same model on the same positions
//! computed on the host, to compare `run` with. `engine` is the engine from token ids
//! to logits, with its own head and its exchange of experts; there a size of more
//! than 8 is a prefill, up to 4096. `time` runs a layer of each kind,
//! each size at the end of the N positions, until the card keeps its clocks,
//! and prints the median time of each step. `prefill` times prompts of SIZES
//! tokens from the text's N, another part of it each time: with the experts uploaded
//! ahead, with those fetched that a layer chose, and in calls of 8. `depth`
//! repeats the text up to N positions, in pieces of SIZE, and at every doubling
//! takes 64 tokens one by one (`Q4_ONES=N`: N of them; `Q4_CALL=K`: in calls of K,
//! another checksum); it times both
//! (`QWEN_CARD_SHARES`: by kernel), computes the last layer's attention again
//! on the host for some of the positions, and prints a checksum of the
//! logits, which must not depend on where the keys and values are
//! (`QWEN_KV_VRAM`) or on the VRAM for experts (`QWEN_VRAM_CAP_MB`). `context`
//! predicts the last 16384 of the N tokens twice, after all tokens before them and
//! after the 16384 before them only: what comes from far away should help. `state`
//! saves the engine's state after two parts of N positions and goes on: what
//! follows must be the same bit by bit after each way back to it. `mtp` compares
//! the MTP layer on the reference's streams with the reference's and with the
//! host's. `drafts` takes the second half of the N positions, after a prefill in
//! pieces of SIZE, one by one, and then in calls of 1 to 8 with wrong guesses that
//! are taken back: the logits must be the same bit by bit. It counts how many of the
//! MTP layer's drafts are the text's tokens, and times calls and drafts. `lost`
//! loses the device several times on the way through the text, the first time for
//! real, with a kernel that writes where nothing is, and compares the logits after each with
//! those of an undisturbed run. `tower` compares the vision tower's embeddings of
//! the text's images, whose files it names, with those in the reference, the
//! float tower's, times the first one scaled to at most SIZES tokens, and loses the
//! device before it once more.

use std::sync::Arc;
use std::time::Instant;

use cardbuild::flash::mrope::Img;
use cardbuild::flash::refm::{self as fr, is_attn, Dims};
use cardbuild::flash::refpts::{self, Candidate, Choice, Ref, Text};
use cardbuild::qwen4::{layer_path, weights, Quantized};
use cardbuild::st::Checkpoint;
use chat::config::Config;
use chat::embeds::ImageSpan;
use chat::engine::{Engine, Logits, PIECE};
use chat::experts::Reach;
use chat::layers::{Call, Layers, CHUNK, FEW};
use chat::session::Session;
use chat::weights::{read_direct, Files, Weights};
use offload::card::{Buf, Card, Disp, Job, Mem, Pages};
use quant::snap::{Chunk, Data};
use sampler::Fed;

type Res<T> = Result<T, String>;

/// The card's layers.
struct Mixed {
	card: Card,
	layers: Layers,
	w: Weights,
	d: Dims,
	sizes: Vec<usize>,
	emb: Pages,
	/// seconds of the longest job with routed experts of a piece
	longest: f64,
}

fn put<T: Copy>(card: &Card, b: Buf, v: &[T]) -> Res<()> {
	let n = size_of_val(v) as u64;
	let s = card.buf(n, Mem::HostWc)?;
	s.slice::<T>(v.len()).copy_from_slice(v);
	let r = card.run_copy(&[(s, b, vec![(0, 0, n)])]);
	card.free(s);
	r.map(|_| ())
}

impl Mixed {
	/// `(first row, rows)` of the calls for `s` positions.
	fn calls(&self, s: usize) -> Vec<(usize, usize)> {
		let (mut at, mut v) = (0, Vec::new());
		for &n in self.sizes.iter().cycle() {
			let n = n.min(s - at);
			if n == 0 {
				break;
			}
			v.push((at, n));
			at += n;
		}
		v
	}
}

impl Candidate for Mixed {
	fn layer(&mut self, l: usize, x: &mut [f32], e: &[f32], s: usize) -> Res<Choice> {
		let (w, card) = (self.d.w, self.card.clone());
		self.layers.reset()?;
		put(&card, self.layers.io.x, x)?;
		let ng = self.layers.io.ngram.slice::<u16>(s * w);
		for (a, v) in ng.iter_mut().zip(e) {
			*a = (v.to_bits() >> 16) as u16;
		}
		let few = self.few();
		let attn = l == self.d.nl || is_attn(l);
		let mut keys = Vec::new();
		if !few {
			self.run(&self.layers.unpack(l))?;
		}
		for (at, n) in self.calls(s) {
			self.layers.set_pos(0, at, n)?;
			let c = Call {
				at,
				n,
				slot: 0,
				sparse: Layers::sparse(at + n),
				undo: false,
			};
			let steps = match few {
				true => self.layers.whole(l, c, self.w.experts.reach()),
				false => {
					for j in self.layers.bring(l, at, 1)? {
						j.run()?;
					}
					self.layers.first(l, c)
				}
			};
			let j: Job = self.layers.record(&steps)?;
			j.run()?;
			if attn {
				keys.extend(self.layers.attended(at, n)?);
			}
		}
		if !few {
			// the routed experts of all of them at once
			self.near(l)?;
			let table = self.w.experts.table().addr;
			let mut steps = self.layers.pass(l, s, table, None);
			for at in (0..s).step_by(CHUNK) {
				steps.extend(self.layers.last(at, CHUNK.min(s - at), true));
			}
			self.sound(l, s)?;
			let s = self.layers.record(&steps)?.run()?;
			self.longest = self.longest.max(s);
		}
		let picks: Vec<[u32; 2]> = card.download(self.layers.io.picks, s * self.d.topk)?;
		let routes: fr::Routes = picks
			.chunks_exact(self.d.topk)
			.map(|r| {
				r.iter()
					.map(|p| (p[0] as u16, f32::from_bits(p[1])))
					.collect()
			})
			.collect();
		x.copy_from_slice(&card.download::<f32>(self.layers.io.x, x.len())?);
		Ok(Choice { routes, keys })
	}

	fn mix(&mut self, x: &[f32], s: usize) -> Res<Vec<f32>> {
		put(&self.card, self.layers.io.x, x)?;
		self.run(&self.layers.unpack_mixer())?;
		for (at, n) in self.calls(s) {
			let j = self.layers.record(&self.layers.mix(at, n))?;
			j.run()?;
		}
		self.card.download(self.layers.io.xm, s * self.d.w)
	}

	fn mtp(&mut self, h: &[f32], next: &[u32]) -> Res<Vec<f32>> {
		let (s, row) = (next.len(), self.d.w * 2);
		put(&self.card, self.layers.io.x, h)?;
		let to = self.layers.io.tokens.slice::<u8>(s * row);
		for (&t, to) in next.iter().zip(to.chunks_exact_mut(row)) {
			to.copy_from_slice(&self.emb.bytes()[t as usize * row..][..row]);
		}
		self.run(&self.layers.unpack(self.d.nl))?;
		for (at, n) in self.calls(s) {
			let e = self.layers.io.tokens.addr + (at * row) as u64;
			let s = self.layers.draft_input(self.layers.streams(at), e, at, n);
			self.layers.record(&s)?.run()?;
		}
		let mut x = self.card.download::<f32>(self.layers.io.x, h.len())?;
		self.layer(self.d.nl, &mut x, &[], s)?;
		self.run(&self.layers.unpack(self.d.nl))?;
		for (at, n) in self.calls(s) {
			let j = self.layers.record(&self.layers.draft_mix(at, n))?;
			j.run()?;
		}
		self.card.download(self.layers.io.xm, s * self.d.w)
	}
}

impl Mixed {
	/// All experts of layer `l` to VRAM. A piece that reads many from RAM in place is a job of many
	/// seconds, in which the desktop stands still.
	fn near(&mut self, l: usize) -> Res<()> {
		let ne = self.d.ne;
		let x = &mut self.w.experts;
		let p = x.places();
		let missing = (l * ne..(l + 1) * ne).map(|e| e as u32);
		let missing: Vec<u32> = missing.filter(|&e| p.slot(e).is_none()).collect();
		let others =
			(0..p.slots() as u32).filter(|&s| p.owner(s).is_none_or(|e| e as usize / ne != l));
		let moves: Vec<(u32, u32)> = missing.iter().copied().zip(others).collect();
		if moves.len() < missing.len() {
			return Err(format!("VRAM has no room for the experts of layer {l}"));
		}
		x.begin(&moves)?;
		x.end().map(|_| ())
	}

	/// Whether the routes of `s` positions name experts and their weights and inputs are numbers.
	fn sound(&self, l: usize, s: usize) -> Res<()> {
		let k = self.d.topk;
		let p: Vec<[u32; 2]> = self.card.download(self.layers.io.picks, s * k)?;
		let xm: Vec<f32> = self.card.download(self.layers.io.xm, s * self.d.w)?;
		let bad = |t: &usize| {
			let of = |p: &[u32; 2]| p[0] as usize >= self.d.ne || !f32::from_bits(p[1]).is_finite();
			p[t * k..][..k].iter().any(of)
		};
		let lost = |t: &usize| {
			xm[t * self.d.w..][..self.d.w]
				.iter()
				.any(|v| !v.is_finite())
		};
		let (bad, lost): (Vec<_>, Vec<_>) =
			((0..s).filter(bad).collect(), (0..s).filter(lost).collect());
		match (bad.first(), lost.first()) {
			(None, None) => Ok(()),
			(a, b) => Err(format!(
				"layer {l}: {} positions with impossible routes (first {a:?}), {} with a MoE input that is no number (first {b:?})",
				bad.len(),
				lost.len()
			)),
		}
	}

	fn run(&self, s: &[Vec<Disp>]) -> Res<()> {
		if !s.is_empty() {
			self.layers.record(s)?.run()?;
		}
		Ok(())
	}

	/// Whether all calls are of a few positions, which have kernels of their own.
	fn few(&self) -> bool {
		self.sizes.iter().all(|&n| n <= FEW)
	}
}

/// The images of the text for the engine, as the reference has them.
fn give(e: &mut Engine, t: &Text) -> Res<()> {
	if t.images.is_empty() {
		return Ok(());
	}
	let (x, w) = (t.embeddings()?, t.d.w);
	let span = |i: &Img| ImageSpan {
		start: i.start,
		grid_w: i.gw,
		grid_h: i.gh,
		emb: &x[i.start * w..][..i.tokens() * w],
	};
	e.images(t.ids.len(), &t.images.iter().map(span).collect::<Vec<_>>())
}

/// The engine on a whole text, in calls of these sizes in turns.
fn engine(c: &Config, r: &Ref, t: &Text, sizes: &[usize]) -> Res<()> {
	let mut e = Engine::load(c, t.ids.len())?;
	give(&mut e, t)?;
	let (v, mut held, mut turn) = (e.vocab(), Vec::new(), sizes.iter().cycle());
	// the first value of `held` the check has not had
	let mut next = 0;
	let start = Instant::now();
	let mut spent = 0.0;
	let parts = if t.ids.len() >= 65536 { 8 } else { 1 };
	let (kl, deep) = refpts::check_engine(r, t, parts, |p, n| {
		// calls end where they like, the check asks for blocks of its own
		let t0 = Instant::now();
		if held.len() < next + n * v {
			held.drain(..next);
			next = 0;
		}
		while held.len() < next + n * v {
			let at = e.pos();
			let k = turn.next().map_or(1, |&k| k.min(t.ids.len() - at));
			let ids = &t.ids[at..at + k];
			if k <= FEW {
				held.extend_from_slice(e.call(ids, Logits::All)?);
				continue;
			}
			e.prefill(ids, Logits::None)?;
			for at in (0..k).step_by(FEW) {
				held.extend_from_slice(e.rows(at, FEW.min(k - at))?);
			}
		}
		spent += t0.elapsed().as_secs_f64();
		debug_assert!(p + n <= e.pos());
		next += n * v;
		Ok(held[next - n * v..next].to_vec())
	})?;
	println!("{kl}");
	if parts > 1 {
		deep.iter().for_each(|(p, kl)| println!("from {p}: {kl}"));
	}
	let (s, n) = (e.stats, t.ids.len() as f64);
	println!(
		"a position: {:.2} ms, {:.2} of it on the card; {:.1} experts, {:.2} of them in RAM, {:.2} exchanged ({:.0} s in all)",
		1e3 * spent / n,
		1e3 * s.card / n,
		s.read as f64 / n,
		s.missed as f64 / n,
		s.moved as f64 / n,
		start.elapsed().as_secs_f64()
	);
	Ok(())
}

/// Prompts of these sizes from all over the text, each way of their prefill in
/// turns. All ways go through the same prompts, each from another one on, so that
/// the experts of a prompt have left VRAM when the next way comes to it.
fn prefill(c: &Config, t: &Text, sizes: &[usize]) -> Res<()> {
	// Q4_ROUNDS=N: N rounds, and prompts, instead of 8
	let rounds = std::env::var("Q4_ROUNDS").ok().and_then(|v| v.parse().ok());
	let rounds: usize = rounds.unwrap_or(8).max(1);
	// Q4_NEAR=1: prompts that follow each other in the text, and so use much the same experts
	let near = std::env::var_os("Q4_NEAR").is_some();
	// Q4_WAYS=NAME,...: these ways only
	let only = std::env::var("Q4_WAYS").ok();
	let mut e = Engine::load(c, sizes.iter().copied().max().unwrap_or(0) + 1)?;
	let plan = e.plan;
	for &n in sizes {
		if n > t.ids.len() {
			return Err(format!("the text has only {} tokens", t.ids.len()));
		}
		// Q4_EARLY=K,...: also with the K most likely experts of a layer
		// uploaded ahead, and the card fetching what it chose of the others
		let early: Vec<usize> = std::env::var("Q4_EARLY")
			.map(|v| v.split(',').filter_map(|k| k.trim().parse().ok()).collect())
			.unwrap_or_default();
		let mut ways = vec![
			("ahead".to_string(), n, 9, 0, [0.0; 2]),
			("fetched".to_string(), usize::MAX, 9, 0, [0.0; 2]),
			(
				"default".to_string(),
				plan.ahead,
				plan.least,
				plan.early_from,
				plan.early,
			),
			("by 8".to_string(), 0, n + 1, 0, [0.0; 2]),
		];
		ways.extend(
			early
				.iter()
				.map(|&k| (format!("early {k}"), usize::MAX, 9, 0, [k as f64, 0.0])),
		);
		if let Some(o) = &only {
			ways.retain(|w| o.split(',').any(|o| o == w.0));
		}
		let mut all = vec![Vec::new(); ways.len()];
		// QWEN_CARD_SHARES: the card's time by kernel, per way
		let mut shares = vec![std::collections::HashMap::<String, (f64, usize)>::new(); ways.len()];
		// (the first round finds the calibration's experts: it does not count)
		for round in 0..rounds + 1 {
			for (i, (_, ahead, least, early_from, early)) in ways.iter().enumerate() {
				let prompt = (round + i * rounds / ways.len()) % rounds;
				let from = match near {
					true => prompt * n % (t.ids.len() - n + 1),
					false => prompt * (t.ids.len() - n) / rounds,
				};
				e.plan = chat::engine::Plan {
					ahead: *ahead,
					least: *least,
					early: *early,
					early_from: *early_from,
					..plan
				};
				e.reset()?;
				let (s, t0) = (e.stats, Instant::now());
				e.forward(&t.ids[from..from + n])?;
				let wall = t0.elapsed().as_secs_f64();
				let sh = e.shares();
				if round > 0 {
					for (k, t, c) in sh {
						let e = shares[i].entry(k).or_default();
						*e = (e.0 + t, e.1 + c);
					}
					let d = |a: usize, b: usize| (a - b) as f64;
					all[i].push([
						1e3 * wall,
						1e3 * (e.stats.card - s.card),
						d(e.stats.missed, s.missed),
					]);
				}
			}
		}
		for ((what, ..), s) in ways.iter().zip(&shares) {
			let mut s: Vec<_> = s.iter().collect();
			s.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
			let sum: f64 = s.iter().map(|x| x.1 .0).sum();
			if sum > 0.0 {
				let r = rounds as f64;
				println!(
					"{n:>5} tokens, {what}: {:.1} ms on the card by kernel",
					1e3 * sum / r
				);
				for (k, (t, c)) in s.iter().take(24) {
					let (t, c) = (t / r, *c as f64 / r);
					println!(
						"    {:>5.1} % {:>7.2} ms {c:>6} steps  {k}",
						100.0 * t * r / sum,
						1e3 * t
					);
				}
			}
		}
		for ((what, ..), v) in ways.iter().zip(all) {
			let mean = v.iter().map(|v| v[0]).sum::<f64>() / v.len() as f64;
			let m = [0, 1, 2].map(|k| {
				let mut v: Vec<f64> = v.iter().map(|v| v[k]).collect();
				v.sort_unstable_by(f64::total_cmp);
				v[v.len() / 2]
			});
			println!(
				"{n:>5} tokens, {what:<8}: {:>7.1} ms (mean {mean:.1}), {:>6.0} tokens/s, {:>7.1} ms on the card, {:.0} experts used from RAM",
				m[0],
				1e3 * n as f64 / m[0],
				m[1],
				m[2]
			);
		}
	}
	Ok(())
}

/// The text over and over up to `n` positions.
fn depth(c: &Config, r: &Ref, t: &Text, n: usize, piece: usize) -> Res<()> {
	// Q4_ONES=N: N tokens one by one instead of 64 (a profiler's window)
	let all1: usize = std::env::var("Q4_ONES")
		.ok()
		.and_then(|v| v.parse().ok())
		.unwrap_or(64);
	let ids: Vec<u32> = t.ids.iter().copied().cycle().take(n).collect();
	let t0 = Instant::now();
	let mut e = Engine::load(c, n)?;
	println!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
	e.plan.drafts = false;
	let f = Checkpoint::open_file(&layer_path(&c.weights, r.d.nl - 1))?;
	let norms = [
		f.vec("attn.index_q_norm", 128)?,
		f.vec("attn.index_k_norm", 128)?,
	];
	let audit = |e: &Engine| e.audit(8, [&norms[0], &norms[1]]);
	let mut sum = 0xcbf2_9ce4_8422_2325u64;
	let mut add = |v: &[f32]| {
		for v in v {
			sum = (sum ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
		}
	};
	let start = Instant::now();
	let (mut to, mut checks) = (4096.min(n), Vec::new());
	loop {
		while e.pos() + all1 < to {
			let k = piece.min(to - all1 - e.pos());
			let (at, t0, s) = (e.pos(), Instant::now(), e.stats.card);
			e.prefill(&ids[at..at + k], Logits::Last)?;
			let (last, card) = (t0.elapsed().as_secs_f64(), e.stats.card - s);
			add(e.logits());
			let sh = e.shares();
			if at + k + all1 >= to {
				// QWEN_CARD_SHARES: the piece's time on the card by kernel
				let sh: Vec<String> = sh
					.iter()
					.take(10)
					.map(|(k, t, n)| {
						format!(
							"{k} {:.1} % ({n} x {:.0} us)",
							100.0 * t / card,
							1e6 * t / *n as f64
						)
					})
					.collect();
				if !sh.is_empty() {
					println!("{to:>7}: {}", sh.join(", "));
				}
				print!(
					"{to:>7}: {k} tokens in {:.0} ms ({:.0} on the card), {:.0} tokens/s; ",
					1e3 * last,
					1e3 * card,
					k as f64 / last
				);
				checks.push(audit(&e)?);
			}
		}
		let (mut v, mut first) = (Vec::new(), 0.0);
		e.shares();
		// Q4_CALL=K: the 64 tokens in calls of K with the logits of all, as a
		// verify step has them (another checksum)
		let k: usize = std::env::var("Q4_CALL")
			.ok()
			.and_then(|k| k.parse().ok())
			.unwrap_or(1);
		let ones = all1 / k;
		for i in 0..ones {
			let (at, s) = (e.pos(), e.stats.card);
			match k {
				1 => add(e.call(&ids[at..at + 1], Logits::Last)?),
				_ => add(e.call(&ids[at..at + k], Logits::All)?),
			}
			let d = e.stats.card - s;
			v.push(d);
			first = if i == 0 { d } else { first };
		}
		checks.push(audit(&e)?);
		// QWEN_CARD_SHARES: the calls' time on the card by kernel
		let sh = e.shares();
		let all: f64 = sh.iter().map(|s| s.1).sum();
		let sh: Vec<String> = sh
			.iter()
			.map(|(k, t, n)| format!("{k} {:.0} us ({})", 1e6 * t / ones as f64, n / ones))
			.collect();
		if !sh.is_empty() {
			println!(
				"{to:>7}: one: {:.2} ms: {}",
				1e3 * all / ones as f64,
				sh.join(", ")
			);
		}
		v.sort_unstable_by(f64::total_cmp);
		let g = |b: u64| b as f64 / (1u64 << 30) as f64;
		let m = e.vram();
		println!(
			"one: {:.2} ms on the card (the first {:.2}); {:.2} GiB of {:.2}",
			1e3 * v[ones / 2],
			1e3 * first,
			g(m.used),
			g(m.budget)
		);
		if to == n {
			break;
		}
		to = (2 * to).min(n);
	}
	let spent = start.elapsed().as_secs_f64();
	checks.iter().for_each(|c| println!("{c}"));
	println!(
		"{} positions in {:.1} s, checksum {sum:016x}",
		e.pos(),
		spent
	);
	Ok(())
}

/// Ways back to a saved state, and whether the engine goes on as before.
fn state(c: &Config, t: &Text, n: usize, piece: usize) -> Res<()> {
	const ONES: usize = 20;
	const MORE: usize = 1500;
	let ids: Vec<u32> = t.ids.iter().copied().cycle().take(n).collect();
	let mut e = Engine::load(c, n)?;
	e.plan.piece = piece;
	// (both end within a block)
	let end = n
		.checked_sub(MORE + 2 * ONES)
		.filter(|&e| e > 64)
		.ok_or("too few positions")?;
	let (end, mid) = (end / 4 * 4 - 1, end / 8 * 4 + 2);
	let on = |e: &mut Engine| -> Res<Vec<u32>> {
		let mut v = Vec::new();
		for part in [ONES, MORE, ONES] {
			let ids = &ids[e.pos()..e.pos() + part];
			for ids in ids.chunks(if part == MORE { MORE } else { 1 }) {
				v.extend(e.forward(ids)?.iter().map(|v| v.to_bits()));
			}
		}
		Ok(v)
	};
	let ms = |t: Instant| 1e3 * t.elapsed().as_secs_f64();
	let save = |e: &mut Engine| -> Res<Vec<Vec<Chunk>>> {
		let t = Instant::now();
		let s = e.snapshot()?;
		let all: usize = s.iter().flatten().map(|c| c.len()).sum();
		println!(
			"saved after {} positions in {:.1} ms, {:.0} MB",
			e.pos(),
			ms(t),
			all as f64 / 1e6
		);
		Ok(s)
	};
	e.feed(&ids[..mid])?;
	let half = save(&mut e)?;
	e.feed(&ids[mid..end])?;
	let whole = save(&mut e)?;
	let again = save(&mut e)?;
	let shared = |a: &[Chunk], b: &[Chunk]| {
		let same = |(a, b): &(&Chunk, &Chunk)| Arc::ptr_eq(a, b);
		a.iter().zip(b).filter(same).count()
	};
	println!(
		"chunks shared: {} and {} of {}",
		shared(&half[2], &whole[2]),
		shared(&whole[2], &again[2]),
		whole[2].len()
	);
	let want = on(&mut e)?;
	let mut failed = 0;
	let mut check = |e: &mut Engine, what: &str, t: f64| -> Res<()> {
		let same = on(e)? == want;
		failed += !same as usize;
		println!(
			"{what}: {t:.1} ms, {}",
			if same { "the same" } else { "DIFFERENT" }
		);
		Ok(())
	};
	let back = |e: &mut Engine, s: &[Vec<Chunk>]| -> Res<f64> {
		let t = Instant::now();
		e.restore(s)?;
		Ok(ms(t))
	};
	let t = back(&mut e, &whole)?;
	check(&mut e, "back from what followed", t)?;
	let other: Vec<u32> = ids[..end].iter().rev().copied().collect();
	e.reset()?;
	e.feed(&other)?;
	let t = back(&mut e, &whole)?;
	check(&mut e, "back from another sequence", t)?;
	let copied: Vec<Vec<Chunk>> = whole
		.iter()
		.map(|p| {
			let copy = |c: &Chunk| Arc::new(Data::U8(c.bytes().to_vec()));
			p.iter().map(copy).collect()
		})
		.collect();
	let t = back(&mut e, &copied)?;
	check(&mut e, "a copy of the state", t)?;
	let t = back(&mut e, &half)?;
	e.feed(&ids[mid..end])?;
	check(&mut e, "from half of it on", t)?;
	if e.restore(&whole[..2]).is_ok() || e.pos() != 0 {
		return Err("half a state was taken".into());
	}
	match failed {
		0 => Ok(()),
		n => Err(format!("{n} continuations differ")),
	}
}

/// [`state`] for a text with images: right after the last one.
fn state_seen(c: &Config, t: &Text, piece: usize) -> Res<()> {
	const ONES: usize = 40;
	let (n, v) = (t.ids.len(), &t.images);
	let mut e = Engine::load(c, n)?;
	e.plan.piece = piece;
	let end = v.iter().map(|i| i.start + i.tokens()).max().unwrap_or(0);
	if end + ONES > n {
		return Err("too few positions after the last image".into());
	}
	let on = |e: &mut Engine| -> Res<Vec<u32>> {
		let mut v = Vec::new();
		for i in 0..ONES {
			v.extend(
				e.forward(&t.ids[end + i..][..1])?
					.iter()
					.map(|v| v.to_bits()),
			);
		}
		v.extend(e.forward(&t.ids[end + ONES..])?.iter().map(|v| v.to_bits()));
		Ok(v)
	};
	give(&mut e, t)?;
	e.feed(&t.ids[..end])?;
	let saved = e.snapshot()?;
	let want = on(&mut e)?;
	e.reset()?;
	e.feed(&t.ids[..end])?;
	let blind = on(&mut e)?;
	e.restore(&saved)?;
	let same = on(&mut e)? == want;
	println!(
		"back to {end} positions with {} images: {}; without the images: {}",
		v.len(),
		if same { "the same" } else { "DIFFERENT" },
		if blind == want {
			"THE SAME"
		} else {
			"different"
		}
	);
	match same && blind != want {
		true => Ok(()),
		false => Err("the images are not part of the state".into()),
	}
}

/// Calls that are taken back in part, and the MTP layer's drafts.
fn drafts(c: &Config, t: &Text, n: usize, piece: usize) -> Res<()> {
	let ids: Vec<u32> = t.ids.iter().copied().cycle().take(n).collect();
	let mut e = Engine::load(c, n + FEW)?;
	e.plan.piece = piece;
	// Q4_ONES=N: the last N positions instead of the second half
	let ones = std::env::var("Q4_ONES").ok().and_then(|v| v.parse().ok());
	let mid = n - ones.unwrap_or(n - n / 2).clamp(2 * FEW, n - 1);
	let v = e.vocab();
	let hash = |r: &[f32]| {
		r.iter().fold(0xcbf2_9ce4_8422_2325u64, |s, v| {
			(s ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
		})
	};
	e.feed(&ids[..mid])?;
	let start = e.snapshot()?;
	// one by one: the logits, and the first drafts after each position
	let (mut want, mut first) = (Vec::new(), Vec::new());
	for at in mid..n - FEW {
		want.push(hash(e.verify(&ids[at..at + 1])?));
		first.push(e.drafts(ids[at + 1])?);
	}
	// right[i]: drafts number i that were the text's, of those with all before right
	let (mut right, mut tried) = ([0usize; FEW], [0usize; FEW]);
	for (at, d) in (mid..).zip(&first) {
		for (i, t) in d.iter().enumerate() {
			tried[i] += 1;
			if ids[at + 2 + i] != *t {
				break;
			}
			right[i] += 1;
		}
	}
	println!("drafts right: {right:?} of {tried:?}");
	e.restore(&start)?;
	let (mut differ, mut other, mut at, mut turn) = (0, 0, mid, 0);
	let (mut call, mut back) = (vec![Vec::new(); FEW + 1], Vec::new());
	let ms = |t: Instant| 1e3 * t.elapsed().as_secs_f64();
	while at + FEW < n - FEW {
		let (k, keep) = (turn * 5 % FEW + 1, turn * 3 % FEW + 1);
		let keep = keep.min(k);
		let mut feed = ids[at..at + k].to_vec();
		feed[keep..]
			.iter_mut()
			.for_each(|t| *t = (*t * 7 + 13) % 100_000);
		let t = Instant::now();
		let rows = e.verify(&feed)?;
		let same = rows.chunks_exact(v).zip(&want[at - mid..]).take(keep);
		differ += same.filter(|(r, w)| hash(r) != **w).count();
		call[k].push(ms(t));
		let t = Instant::now();
		e.commit(keep)?;
		if keep < k {
			back.push(ms(t));
		}
		at += keep;
		turn += 1;
		// (without drafts now and then: the MTP layer catches up later)
		if turn % 3 > 0 {
			let d = e.drafts(ids[at])?;
			other += (d.first() != first[at - 1 - mid].first()) as usize;
		}
	}
	println!(
		"{turn} calls: {differ} of {} rows differ, {other} first drafts",
		at - mid
	);
	let mid = |v: &mut Vec<f64>| {
		v.sort_unstable_by(f64::total_cmp);
		v.get(v.len() / 2).copied().unwrap_or(0.0)
	};
	for (k, v) in call.iter_mut().enumerate().skip(1) {
		print!("{k}: {:.2} ms  ", mid(v));
	}
	println!("back: {:.2} ms", mid(&mut back));
	match differ {
		0 => Ok(()),
		n => Err(format!("{n} rows differ")),
	}
}

/// Makes the driver give up the device: a kernel writes where nothing is. After
/// about four of these in a short time the driver hides the card from all
/// programs for a minute or two.
fn fault(card: &Card) -> Res<()> {
	let p = card.pipe(include_bytes!("../../src/shaders/embed.spv"), &[])?;
	let at = 0x7fff_dead_0000u64;
	let d = Disp {
		pipe: &p,
		bufs: Vec::new(),
		push: [at as u32, (at >> 32) as u32].repeat(2),
		grid: [4, 1024, 1],
		args: None,
	};
	match card.record_steps(&[&[d]], 1, false)?.run() {
		Ok(_) => Err("the device survived the fault".into()),
		Err(e) => {
			println!("{e}");
			Ok(())
		}
	}
}

/// A session that loses the card against one that does not.
fn lost(c: &Config, t: &Text, piece: usize) -> Res<()> {
	const ONES: usize = 24;
	let n = t.ids.len();
	let (x, w) = (t.embeddings()?, t.d.w);
	let mut s = Session::load(c, n + FEW)?;
	let v = s.vocab();
	// the end of each piece, which no image crosses
	let mut cuts: Vec<usize> = (piece..n - ONES).step_by(piece).collect();
	cuts.retain(|&p| {
		t.images
			.iter()
			.all(|i| p <= i.start || p >= i.start + i.tokens())
	});
	cuts.push(n - ONES);
	let mut losses = 0;
	let mut lose = |s: &mut Session| -> Res<()> {
		losses += 1;
		let card = s.card().ok_or("no engine")?;
		match losses {
			1 => fault(card),
			_ => {
				card.give_up();
				Ok(())
			}
		}
	};
	let mut run = |broken: bool| -> Res<Vec<Vec<f32>>> {
		s.reset()?;
		let (mut at, mut out) = (0, Vec::new());
		let mut kept = None;
		for (k, &to) in cuts.iter().enumerate() {
			let spans: Vec<ImageSpan> = t
				.images
				.iter()
				.filter(|i| i.start >= at && i.start < to)
				.map(|i| ImageSpan {
					start: i.start - at,
					grid_w: i.gw,
					grid_h: i.gh,
					emb: &x[i.start * w..][..i.tokens() * w],
				})
				.collect();
			if broken && k % 2 == 0 {
				lose(&mut s)?;
			}
			s.feed_mm(&t.ids[at..to], &spans)?;
			// (half of them are gone by the time they are needed)
			let state = s.snapshot()?;
			kept = (k % 3 > 0).then_some(state);
			at = to;
		}
		for i in 0..ONES {
			// the token and wrong guesses after it
			out.push(s.verify(&Fed::text(vec![t.ids[at], 11, 7]))?[..v].to_vec());
			if broken && i % 8 == 3 {
				lose(&mut s)?;
			}
			s.commit(&[0])?;
			at += 1;
			if broken && i % 8 == 7 {
				lose(&mut s)?;
			}
			if at < n {
				s.drafts(t.ids[at])?;
			}
			if s.pos() != at {
				return Err(format!("{} positions, not {at}", s.pos()));
			}
		}
		drop(kept);
		Ok(out)
	};
	let (want, got) = (run(false)?, run(true)?);
	let (mut kl, mut same, mut worst) = (0.0, 0, 0f64);
	for (a, b) in want.iter().zip(&got) {
		let (k, top) = cardbuild::kl_row(a, b);
		kl += k;
		worst = worst.max(k);
		same += top as usize;
	}
	println!(
		"{} positions: KL {:.5} from the undisturbed run, {worst:.5} at most, top-1 {same}",
		got.len(),
		kl / got.len() as f64
	);
	Ok(())
}

/// The vision tower on the text's images, and the time an image takes.
fn tower(c: &Config, t: &Text, files: &[String], sizes: &[usize]) -> Res<()> {
	const ROUNDS: usize = 9;
	let p = c.vision.as_ref().ok_or("no vision tower")?;
	let (vc, grid) = chat::vision::describe(p)?;
	let mut e = Session::load(c, 4096)?;
	let see = |e: &mut Session, f: &str, most: usize| -> Res<(Vec<f32>, vision::Grid, f64)> {
		let img = imgio::load(f)?;
		let g = vc.grid([img.width, img.height], Some(most))?;
		let p = vc.prepare(&img, &g, &grid);
		let t0 = Instant::now();
		let v = e.encode_image(&p.patches, &p.pos, &p.hw)?;
		Ok((v, g, 1e3 * t0.elapsed().as_secs_f64()))
	};
	if files.len() != t.images.len() || files.is_empty() {
		return Err(format!("the text has {} images", t.images.len()));
	}
	let (x, w) = (t.embeddings()?, t.d.w);
	for (f, i) in files.iter().zip(&t.images) {
		let (v, g, ms) = see(&mut e, f, vision::DEFAULT_MAX_TOKENS)?;
		if (g.mw, g.mh) != (i.gw, i.gh) {
			return Err(format!("{f}: not the text's image"));
		}
		let want = &x[i.start * w..][..i.tokens() * w];
		let (mut d, mut a, mut b, mut ab) = (0f64, 0f64, 0f64, 0f64);
		for (v, w) in v.iter().zip(want).map(|(v, w)| (*v as f64, *w as f64)) {
			d += (v - w) * (v - w);
			a += v * v;
			b += w * w;
			ab += v * w;
		}
		println!(
			"{f}: {} x {} tokens in {ms:.0} ms, {:.5} off, cosine {:.7}",
			g.mw,
			g.mh,
			(d / b).sqrt(),
			ab / (a * b).sqrt()
		);
	}
	for &n in sizes {
		let (mut v, mut tokens) = (Vec::new(), 0);
		for _ in 0..ROUNDS {
			let (_, g, ms) = see(&mut e, &files[0], n)?;
			tokens = g.tokens();
			v.push(ms);
		}
		v.sort_unstable_by(f64::total_cmp);
		println!(
			"{tokens} tokens: {:.1} ms ({:.1} to {:.1})",
			v[ROUNDS / 2],
			v[0],
			v[ROUNDS - 1]
		);
	}
	let (want, ..) = see(&mut e, &files[0], vision::DEFAULT_MAX_TOKENS)?;
	e.card().ok_or("no engine")?.give_up();
	let (v, ..) = see(&mut e, &files[0], vision::DEFAULT_MAX_TOKENS)?;
	match v == want {
		true => Ok(()),
		false => Err("another result after a loss".into()),
	}
}

/// The last tokens of the text after all that comes before them, and after the
/// nearest of it only.
fn context(c: &Config, t: &Text, piece: usize) -> Res<()> {
	const LAST: usize = 16384;
	let ids = &t.ids;
	let from = ids.len().saturating_sub(LAST);
	let mut e = Engine::load(c, ids.len())?;
	let v = e.vocab();
	for start in [from.saturating_sub(LAST), 0] {
		e.reset()?;
		for p in ids[start..from].chunks(piece) {
			e.prefill(p, Logits::None)?;
		}
		let (mut loss, mut top, mut n) = (0.0, 0, 0);
		for p in ids[from..].chunks(piece) {
			let pos = e.pos() + start;
			e.prefill(p, Logits::None)?;
			for at in (0..p.len()).step_by(FEW) {
				let rows = e.rows(at, FEW.min(p.len() - at))?;
				for (r, &next) in rows
					.chunks_exact(v)
					.zip(&ids[(pos + at + 1).min(ids.len())..])
				{
					let m = r.iter().fold(f32::MIN, |m, &x| m.max(x));
					let z: f64 = r.iter().map(|&x| ((x - m) as f64).exp()).sum();
					loss += z.ln() - (r[next as usize] - m) as f64;
					top += (r[next as usize] == m) as usize;
					n += 1;
				}
			}
		}
		println!(
			"{n} tokens after {} others: loss {:.4}, {:.2} % are the first choice",
			from - start,
			loss / n as f64,
			100.0 * top as f64 / n as f64
		);
	}
	Ok(())
}

/// The difference of two results relative to what the layer added to `x0`.
fn apart(a: &[f32], b: &[f32], x0: &[f32]) -> f64 {
	let (mut e, mut u) = (0f64, 0f64);
	for ((a, b), x) in a.iter().zip(b).zip(x0) {
		e += ((a - b) as f64).powi(2);
		u += ((b - x) as f64).powi(2);
	}
	(e / u).sqrt()
}

/// The median seconds of the steps of layer `l` over `n` positions, the last
/// ones of `s`, with the routed experts if `table` is theirs.
fn time(
	m: &Layers,
	card: &Card,
	l: usize,
	s: usize,
	n: usize,
	table: Option<Reach>,
) -> Res<Vec<f64>> {
	m.reset()?;
	m.set_pos(0, s - n, n)?;
	let c = Call {
		at: s - n,
		n,
		slot: 0,
		sparse: Layers::sparse(s),
		undo: false,
	};
	let steps = match table {
		Some(t) => m.whole(l, c, t),
		None => {
			let mut v = m.unpack(l);
			v.extend(m.first(l, c));
			v.extend(m.last(s - n, n, true));
			v
		}
	};
	let r: Vec<&[Disp]> = steps.iter().map(Vec::as_slice).collect();
	let j = card.record_steps(&r, 1, true)?;
	let (t0, mut all) = (Instant::now(), vec![Vec::new(); steps.len()]);
	// (an idle card takes about half a second to its full clocks)
	while t0.elapsed().as_secs_f64() < 1.5 {
		j.run()?;
		if t0.elapsed().as_secs_f64() > 1.0 {
			let v = j.marks()?;
			all.iter_mut().zip(v).for_each(|(a, v)| a.push(v));
		}
	}
	Ok(all
		.into_iter()
		.map(|mut v| {
			v.sort_unstable_by(f64::total_cmp);
			v[v.len() / 2]
		})
		.collect())
}

fn main() -> Res<()> {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let usage =
		"q4layers MODEL.card REF TEXT N SIZES layers|run|host|engine|time|prefill|depth|context|state|mtp|drafts|lost|tower [L... | IMAGE...]";
	let [npu, refs, text, n, sizes, what, ls @ ..] = &a[..] else {
		return Err(usage.into());
	};
	let num = |s: &str| s.parse::<usize>().map_err(|_| format!("{s}: {usage}"));
	let c = Config::parse(npu)?;
	let r = Ref::open(refs.as_ref())?;
	let mut t: Text = r.text(text)?;
	let all = num(n)?;
	t.truncate(all);
	let sizes = sizes.split(',').map(num).collect::<Res<Vec<_>>>()?;
	let max = match what.as_str() {
		"engine" | "prefill" | "depth" | "context" | "state" | "drafts" | "lost" => PIECE,
		"tower" => usize::MAX,
		_ => CHUNK,
	};
	if sizes.iter().any(|&n| n == 0 || n > max) {
		return Err(format!("sizes are 1 to {max}"));
	}
	if what == "depth" {
		return depth(&c, &r, &t, all, sizes[0]);
	}
	if what == "state" && !t.images.is_empty() {
		return state_seen(&c, &t, sizes[0]);
	}
	if what == "state" {
		return state(&c, &t, all, sizes[0]);
	}
	if what == "drafts" {
		return drafts(&c, &t, all, sizes[0]);
	}
	if what == "lost" {
		return lost(&c, &t, sizes[0]);
	}
	if what == "tower" {
		return tower(&c, &t, ls, &sizes);
	}
	if what == "context" {
		return context(&c, &t, sizes[0]);
	}
	if what == "prefill" {
		return prefill(&c, &t, &sizes);
	}
	let few = sizes.iter().all(|&n| n <= FEW);
	let mut host = Quantized::open(&c.weights)?;
	if few {
		host.act8 = weights::ACT_DECODE;
	}
	host.turns = t.turns();
	if what == "host" {
		println!(
			"{}",
			refpts::check_run(&r, &t, &mut host, &mut |_, _| ())?.0
		);
		return Ok(());
	}
	if what == "engine" {
		return engine(&c, &r, &t, &sizes);
	}
	let s = t.ids.len();
	let mut files = Files::open(&c)?;
	let ls = ls.iter().map(|l| num(l)).collect::<Res<Vec<_>>>()?;
	if what == "layers" && !ls.is_empty() {
		files.only(&ls);
	}
	let mut layers = Layers::new(&files, s, s)?;
	layers.images = t.images.clone();
	println!(
		"{s} positions of {text}; state and work buffers {:.0} MiB",
		layers.vram() as f64 / (1u64 << 20) as f64
	);
	let w = files.load()?;
	let mut m = Mixed {
		card: w.card.clone(),
		layers,
		d: w.dims,
		emb: read_direct(&c.emb, 0, w.dims.vocab * w.dims.w * 2)?,
		w,
		sizes,
		longest: 0.0,
	};
	if what == "mtp" {
		println!("card: {}", refpts::check_mtp(&r, &t, &mut m, None)?);
		println!("host: {}", refpts::check_mtp(&r, &t, &mut host, None)?);
		return Ok(());
	}
	if what == "time" {
		// the streams are not a text's, so neither are the routes: let them
		// all lead to experts in VRAM
		let (x, all) = (&m.w.experts, m.w.experts.places().experts());
		let own = x.table();
		let at = own.slice::<u64>(all);
		let near: Vec<u64> = (0..all)
			.filter(|&e| x.places().slot(e as u32).is_some())
			.map(|e| at[e])
			.collect();
		if near.is_empty() {
			return Err("no expert is in VRAM".into());
		}
		let table: Vec<u64> = (0..all).map(|e| near[e % near.len()]).collect();
		let table = m.card.upload(&table)?;
		for &n in &m.sizes {
			let mut sum = 0.0;
			// how many layers of its kind a layer stands for
			for (l, of) in [(1, 1), (2, m.d.nl - m.d.nl / 4 - 1), (3, m.d.nl / 4)] {
				let table = (n <= FEW).then_some(Reach {
					table: table.addr,
					..m.w.experts.reach()
				});
				let v = time(&m.layers, &m.card, l, s, n, table)?;
				let t: f64 = v.iter().sum();
				sum += t * of as f64;
				let v: Vec<String> = v.iter().map(|v| format!("{:.1}", 1e6 * v)).collect();
				println!(
					"{n} positions, layer {l}: {:.1} us: {}",
					1e6 * t,
					v.join(" ")
				);
			}
			println!(
				"{n} positions, {} layers: {:.2} ms, {:.1} us a position",
				m.d.nl,
				1e3 * sum,
				1e6 * sum / n as f64
			);
		}
		m.card.free(table);
		return Ok(());
	}
	if what == "run" {
		let mut each = |l: usize, r: &refpts::LayerReport| println!("layer {l}: {r}");
		let (kl, _) = refpts::check_run(&r, &t, &mut m, &mut each)?;
		println!("{kl}");
		return Ok(());
	}
	let ls = match ls.is_empty() {
		true => (0..m.w.layers.len()).collect(),
		false => ls,
	};
	let mut failed = 0;
	for l in ls {
		let rep = refpts::check_layer(&t, &mut m, l)?;
		let (input, e) = (t.input(l)?, t.ngram()?);
		let (mut x, mut y) = (input.clone(), input.clone());
		let (cx, n) = (m.layer(l, &mut x, &e, t.len(l))?, t.len(l));
		let cy = host.layer(l, &mut y, &e, n)?;
		let other: usize = cx
			.routes
			.iter()
			.zip(&cy.routes)
			.map(|(a, b)| a.iter().filter(|p| b.iter().all(|q| q.0 != p.0)).count())
			.sum();
		failed += !rep.pass() as usize;
		println!(
			"layer {l}: {}: {rep}; from the host's {:.1e}, {other} other experts",
			if rep.pass() { "passed" } else { "FAILED" },
			apart(&x, &y, &input)
		);
	}
	println!("longest pass: {:.1} ms", 1e3 * m.longest);
	match failed {
		0 => Ok(()),
		n => Err(format!("{n} layers are outside their limits")),
	}
}
