//! The vision tower and the projector on the card: an image's patches to the embeddings that take the
//! place of its tokens.
//!
//! 24 blocks in which every patch sees all others of its image, then a matrix over the four patches of a
//! token and a SwiGLU. Products are f16, their sums, the residual and the norms f32. Several images go
//! through together, one after the other in the rows of all buffers; only the attention tells them apart.

use std::ops::Range;

use offload::card::{Card, Mem};
use quant::ltime::span;
use vision::Grid;

use crate::card::{many, push, Kernel, Kernels, Laid, Pool, Then, RUN};
use crate::config::*;
use crate::steps::{self, Steps};
use crate::weights::{InVram, PLEN_UP};

/// Patches that go through together at most: the largest image's.
pub const ROWS: usize = 4 * crate::image::MOST;
/// An image starts at a multiple of so many rows, which is what the attention writes at once.
const START: usize = 16;
/// Rows that the buffers have room for multiples of: a product writes so many tokens, of four rows each.
const ROOM: usize = 4 * RUN;
/// Rows whose SwiGLU is in VRAM at the same time.
const PIECE: usize = 5 * ROOM;
/// From so many queries on a subgroup takes two blocks of them.
const BOTH: usize = 512;
/// Multiply-adds of a job at most, so that the desktop gets its turn.
const JOB: f64 = 4e12;

/// The kernels of the tower.
pub fn kernels() -> Vec<Kernel> {
	use Kernel::*;
	let mut v = vec![HeadsV, LnGelu, AttV(true), AttV(false)];
	v.push(Norm(E, false, true, Laid::Rows));
	for (k, then) in [
		(PLEN_UP, Then::F32),
		(E, Then::F16),
		(E, Then::Add),
		(E, Then::Glu),
		(EF, Then::Add),
		(MERGE * MERGE * E, Then::F16),
		(W, Then::F32),
		(W, Then::Glu),
		(FF, Then::F32),
	] {
		v.extend(many::<Kernel>(k, then));
	}
	v
}

/// An image for the tower.
pub struct Input<'a> {
	/// `[grid.patches()][PLEN_UP]` f16 ([`halves`])
	pub patches: &'a [u16],
	pub grid: Grid,
}

/// The addresses that the steps work on.
struct Work {
	/// the residual `[rows][E]` f32
	x: u64,
	/// a norm's or the attention's result `[rows][E]` f16
	h: u64,
	/// results of wide matrices, f16
	big: u64,
	glu: u64,
	/// `[EH][room][ED]` f16
	qkv: [u64; 3],
	places: u64,
	turns: u64,
	/// rows from one head to the next
	room: usize,
}

/// Where each image's rows are, and how many there are.
fn layout(images: &[Input]) -> (Vec<Range<usize>>, usize) {
	let mut n = 0;
	let all = images.iter().map(|i| {
		let r = n..n + i.grid.patches();
		n = r.end.next_multiple_of(START);
		r
	});
	(all.collect(), n)
}

fn pieces(all: usize, most: usize) -> impl Iterator<Item = Range<usize>> {
	(0..all).step_by(most).map(move |a| a..(a + most).min(all))
}

/// The steps of block `l` for `n` rows.
fn block<'a>(
	k: &'a Kernels,
	v: &InVram,
	w: &Work,
	l: usize,
	images: &[Range<usize>],
	n: usize,
) -> Result<Steps<'a>, String> {
	let name = |s: &str| format!("blocks.{l}.{s}");
	let mul = |s: &str, shape: [usize; 2], then: Then, xy: [u64; 2], n: usize| {
		Ok::<_, String>(vec![k.mul(v, &name(s), shape, then, xy, n)?])
	};
	let norm = |s: &str| {
		let a = [0, 0, w.x, v.at(&name(s), &[E])?, w.h, 0];
		let d = k.disp(
			Kernel::Norm(E, false, true, Laid::Rows),
			push(&a, &[0]),
			[1, n, 1],
		);
		Ok::<_, String>(("norm", vec![d]))
	};
	let [q, key, val] = w.qkv;
	let turned = v.at(&name("turned"), &[2, ED])?;
	let a = [w.big, turned, w.places, w.turns, q, key, val];
	let heads = k.disp(Kernel::HeadsV, push(&a, &[w.room]), [1, n, 1]);
	let attention = images.iter().map(|r| {
		let row = |a: u64| a + (r.start * ED * 2) as u64;
		let to = w.h + (r.start * E * 2) as u64;
		let many = r.len() >= BOTH;
		// (one range of keys, all of them)
		let mut p = push(&[row(q), row(key), row(val), 0, 0, to], &[]);
		p.extend([w.room, 0, w.room, r.len(), 0, 0, 0, r.len()].map(|n| n as u32));
		let groups = r.len().div_ceil(64 * (1 + many as usize));
		k.disp(Kernel::AttV(many), p, [groups, EH, 1])
	});
	let mut s = vec![
		norm("norm1")?,
		(
			"qkv",
			mul("qkv", [3 * EH * ED, E], Then::F16, [w.h, w.big], n)?,
		),
		("heads", vec![heads]),
		("attention", attention.collect()),
		("out", mul("out", [E, E], Then::Add, [w.h, w.x], n)?),
		norm("norm2")?,
	];
	for r in pieces(n, PIECE) {
		let row = |a: u64, bytes: usize| a + (r.start * E * bytes) as u64;
		let up = [row(w.h, 2), w.glu];
		let down = [w.glu, row(w.x, 4)];
		s.extend([
			("gate, up", mul("gu", [2 * EF, E], Then::Glu, up, r.len())?),
			("down", mul("down", [E, EF], Then::Add, down, r.len())?),
		]);
	}
	Ok(s)
}

/// The steps behind the last block, for the tokens of `n` rows: their embeddings `[tokens][W]` f32 are in `x`
/// then.
fn project<'a>(k: &'a Kernels, v: &InVram, w: &Work, n: usize) -> Result<Steps<'a>, String> {
	let tokens = n / 4;
	let mul = |s: &str, shape: [usize; 2], then: Then, xy: [u64; 2]| {
		Ok::<_, String>(vec![k.mul(v, s, shape, then, xy, tokens)?])
	};
	let norm = [0, 0, w.x, v.at("post", &[E])?, w.h, 0];
	let norm = k.disp(
		Kernel::Norm(E, false, true, Laid::Rows),
		push(&norm, &[0]),
		[1, n, 1],
	);
	let ln = [w.x, v.at("merger.norm", &[2, W])?, w.h];
	Ok(vec![
		("norm", vec![norm]),
		// (a token's four patches are side by side)
		(
			"project",
			mul("shrink", [W, 4 * E], Then::F16, [w.h, w.big])?,
		),
		("project", mul("merger", [W, W], Then::F32, [w.big, w.x])?),
		(
			"norm",
			vec![k.disp(Kernel::LnGelu, push(&ln, &[]), [1, tokens, 1])],
		),
		(
			"project",
			mul("merger.gu", [2 * FF, W], Then::Glu, [w.h, w.glu])?,
		),
		(
			"project",
			mul("merger.down", [W, FF], Then::F32, [w.glu, w.x])?,
		),
	])
}

/// Bytes of the areas in VRAM for `n` rows: `x`, `h`, `big`, `glu`, queries, keys and values.
fn sizes(n: usize) -> [usize; 5] {
	let n = n.next_multiple_of(ROOM);
	let piece = n.min(PIECE);
	let tokens = n / 4;
	[
		// (the projector's f32 results of a token are there too, narrower than its four rows)
		n * E * 4,
		n * E * 2,
		// (the patches are there first)
		n * 3 * E * 2,
		(piece * EF).max(tokens * FF) * 2,
		3 * n * E * 2,
	]
}

/// Bytes of VRAM that these images need besides the weights.
pub fn needs(images: &[Input]) -> u64 {
	sizes(layout(images).1)
		.iter()
		.map(|&s| s as u64 + 4096)
		.sum()
}

/// The values of patches `[..][PLEN]` as [`Input`] has them.
pub fn halves(patches: &[f32]) -> Vec<u16> {
	let mut v = vec![0; patches.len() / PLEN * PLEN_UP];
	let to = v.chunks_exact_mut(PLEN_UP);
	for (from, to) in patches.chunks_exact(PLEN).zip(to) {
		quant::f32_to_f16_slice(from, &mut to[..PLEN]);
	}
	v
}

/// The embeddings `[tokens][W]` of each image. Together they have [`ROWS`] patches at most.
pub fn encode(
	card: &Card,
	k: &Kernels,
	v: &InVram,
	blocks: usize,
	images: &[Input],
) -> Result<Vec<Vec<f32>>, String> {
	let (at, n) = layout(images);
	if n == 0 {
		return Ok(Vec::new());
	}
	let _s = span(|| format!("ocr: tower, {} images", images.len()));
	let room = n.next_multiple_of(ROOM);
	let mut pool = Pool::new(card);
	let [x, h, big, glu, qkv] = pool.areas(sizes(n))?;
	// (`x` is the first of the areas)
	let areas = pool.at(x).ok_or("no areas")?;
	// both go through VRAM: a kernel would read each patch several times over the bus
	let patches = pool.get(n * PLEN_UP * 2, Mem::HostWc)?;
	let out = pool.get(n / 4 * W * 4, Mem::HostCached)?;
	let most = images.iter().map(|i| i.grid.gh.max(i.grid.gw)).max();
	let places = pool.get(room * 4, Mem::Bar)?;
	let turns = pool.get(most.unwrap_or(0) * 32 * 4, Mem::Bar)?;
	let (px, pl) = (patches.slice::<u16>(n * PLEN_UP), places.slice(room));
	pl.fill(0);
	for (i, r) in images.iter().zip(&at) {
		if i.patches.len() != r.len() * PLEN_UP {
			return Err(format!("{} values of {} patches", i.patches.len(), r.len()));
		}
		let end = r.end.next_multiple_of(START);
		let (to, behind) = px[r.start * PLEN_UP..end * PLEN_UP].split_at_mut(i.patches.len());
		to.copy_from_slice(i.patches);
		behind.fill(0);
		let hw = vision::patch_positions(&i.grid, MERGE);
		for ((r, c), to) in hw.into_iter().zip(&mut pl[r.start..]) {
			*to = r << 16 | c;
		}
	}
	turn(turns.slice(most.unwrap_or(0) * 32));
	card.run_copy(&[(patches, areas, vec![(0, big - x, patches.size)])])?;
	let part = (room * E * 2) as u64;
	let w = Work {
		x,
		h,
		big,
		glu,
		qkv: [qkv, qkv + part, qkv + 2 * part],
		places: places.addr,
		turns: turns.addr,
		room,
	};
	let first = k.mul(v, "patch", [E, PLEN_UP], Then::F32, [big, x], n)?;
	let mut parts = vec![vec![("patch", vec![first])]];
	for l in 0..blocks {
		parts.push(block(k, v, &w, l, &at, n)?);
	}
	parts.push(project(k, v, &w, n)?);
	// (what a block costs: its scores and weighted values, its matrices)
	let pairs: f64 = at.iter().map(|r| (r.len() as f64).powi(2)).sum();
	let cost = pairs * 2.0 * E as f64 + (n * 16 * E * E) as f64;
	let group = ((JOB / cost) as usize).clamp(1, parts.len());
	steps::run(card, "ocr", parts, group)?;
	card.run_copy(&[(areas, out, vec![(0, 0, out.size)])])?;
	let all = out.slice::<f32>(n / 4 * W);
	let of = |r: &Range<usize>| all[r.start / 4 * W..r.end / 4 * W].to_vec();
	Ok(at.iter().map(of).collect())
}

/// The cosines and sines of the places 0, 1, ...: `[place][2][16]`.
fn turn(to: &mut [f32]) {
	for (p, to) in to.chunks_exact_mut(32).enumerate() {
		let (cos, sin) = to.split_at_mut(16);
		for (i, (c, s)) in cos.iter_mut().zip(sin).enumerate() {
			let a = p as f64 / THETA.powf(i as f64 / 16.0);
			(*c, *s) = (a.cos() as f32, a.sin() as f32);
		}
	}
}
