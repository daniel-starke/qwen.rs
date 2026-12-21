//! The vision tower on the card: an image's patches to the embeddings that take
//! the place of its placeholder tokens.
//!
//! Its weights ([`cardbuild::qwen4::tower`]) stay in RAM, 0.9 GB in pages the card
//! has imported, read with the first image. They pass through two slots in VRAM, a
//! block's uploaded while the block before computes, and the slots and the work
//! buffers exist only while an image is encoded. So the tower takes nothing
//! from the experts: what it needs meanwhile is within the plan's reserve.
//!
//! Everything is computed in f16 with sums, the residual and the norms in f32.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use cardbuild::qwen4::tower::{FORMAT, HEAD, ROWS};
use cardbuild::st::Checkpoint;
use cardbuild::vis::VisCfg;
use offload::card::{Buf, Card, Disp, Job, Mem, Pages, Pipe, Timeline};
use quant::ltime::span;

use crate::layers::{push, spv, Pool};
use crate::weights::read_direct;

// the sizes the kernels are written for
const E: usize = 1152;
const HEADS: usize = 16;
const HD: usize = 72;
/// values of a patch, width of the MLP and of a merged token
const PATCH: usize = 768;
const FF: usize = 4352;
const MERGED: usize = 4 * E;
/// width of the projections and of the attention's result, with the heads' room
const QKV: usize = 3 * HEADS * HEAD;
const OUT: usize = HEADS * HEAD;

/// Blocks of 16 rows and of 16 positions [`Kernel::Mul`] computes at once.
const TILE: [usize; 2] = [4, 4];
/// The same for the queries of [`Kernel::Att`].
const QUERIES: usize = 2;
/// Patches the work buffers come in multiples of: a matrix of the merger writes
/// tiles of 64 tokens.
const ROOM: usize = 4 * 16 * TILE[1];
/// Slots the weights pass through.
const SLOTS: usize = 2;
/// Threads that read them.
const READERS: usize = 4;

/// What becomes of a matrix's result (`vis_mul.glsl`'s ACT).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Then {
	F16 = 0,
	GeluTanh = 1,
	GeluErf = 2,
	Add = 3,
	F32 = 4,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kernel {
	/// width of the input
	Mul(usize, Then),
	Norm,
	/// over a merged token
	NormWide,
	Rope,
	Att,
}

/// What the weights that are in VRAM at the same time compute.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Does {
	Patch,
	Block(usize),
	/// the first or the second matrix of deepstack merger `.0`
	Deep(usize, usize),
	Merger(usize),
}

/// The parts of a tower of `layers` blocks with deepstack mergers after the blocks
/// `deep`, in the order they run in.
fn plan(layers: usize, deep: &[usize]) -> Vec<Does> {
	let mut v = vec![Does::Patch];
	for l in 0..layers {
		v.push(Does::Block(l));
		for j in (0..deep.len()).filter(|&j| deep[j] == l) {
			v.extend([Does::Deep(j, 0), Does::Deep(j, 1)]);
		}
	}
	v.extend([Does::Merger(0), Does::Merger(1)]);
	v
}

/// Weights that are in VRAM at the same time.
struct Part {
	pages: Pages,
	/// the card's view of them
	buf: Buf,
}

/// What the files says about a tensor: its part, where it is there, its shape.
struct Tensor {
	part: usize,
	at: u64,
	shape: Vec<usize>,
}

pub struct Tower {
	card: Card,
	parts: Vec<Part>,
	tensors: HashMap<String, Tensor>,
	pipes: HashMap<Kernel, Pipe>,
	/// parts computed and parts uploaded, over all images
	lines: [Timeline; 2],
	sent: u64,
	plan: Vec<Does>,
	/// deepstack mergers
	deep: usize,
	proj: usize,
	path: PathBuf,
}

/// A tower's configuration and its learned position grid, without the card.
pub fn describe(p: &Path) -> Result<(VisCfg, Vec<f32>), String> {
	let (f, c) = open(p)?;
	let pos = f.mat("pos", c.n_pos, c.embd)?;
	Ok((c, pos))
}

fn open(p: &Path) -> Result<(Checkpoint, VisCfg), String> {
	if p.is_dir() {
		return Err(format!(
			"{}: a directory, not a tower for the card; build this model's with --card-steps vis,sets",
			p.display()
		));
	}
	let f = Checkpoint::open_file(p)?;
	let t = f
		.meta("config")
		.filter(|_| f.meta("format") == Some(FORMAT));
	let t = t.ok_or_else(|| format!("{}: not a {FORMAT} file", p.display()))?;
	let c = VisCfg::of(t, p)?;
	Ok((f, c))
}

/// What tensor `n` is for; none of the parts has the position grid.
fn part_of(n: &str) -> Option<Does> {
	match n.split('.').collect::<Vec<_>>()[..] {
		["patch", ..] => Some(Does::Patch),
		["blocks", l, ..] => Some(Does::Block(l.parse().ok()?)),
		["deep", j, "2", ..] => Some(Does::Deep(j.parse().ok()?, 1)),
		["deep", j, ..] => Some(Does::Deep(j.parse().ok()?, 0)),
		["merger", "2", ..] => Some(Does::Merger(1)),
		["merger", ..] => Some(Does::Merger(0)),
		_ => None,
	}
}

/// The addresses a part's steps work on.
#[derive(Clone, Copy)]
struct Work {
	/// the patches `[n][768]` f16
	patches: u64,
	/// the residual `[n][1152]` f32
	x: u64,
	/// a norm's result `[n][1152]` f16
	h: u64,
	/// the widest results, f16
	big: u64,
	/// the attention's queries, keys, values `[16][n][80]` f16 each
	qkv: [u64; 3],
	/// cosines and sines of the patches' places
	cs: u64,
	/// the embeddings, f32, then the deepstack mergers'
	out: u64,
	/// bytes of each
	part: u64,
}

impl Tower {
	pub fn load(card: &Card, p: &Path) -> Result<Tower, String> {
		let _sp = span(|| "qwen4: vision tower".into());
		let (f, c) = open(p)?;
		let er = |e: String| format!("{}: {e}", p.display());
		if [c.patch, c.merge, c.embd, c.heads, c.proj % ROWS] != [16, 2, E, HEADS, 0] {
			return Err(er(format!("the kernels are not for {c:?}")));
		}
		// each part's bytes in the file
		let plan = plan(c.layers, &c.deep);
		let mut at: Vec<Option<Range<u64>>> = vec![None; plan.len()];
		let mut tensors = HashMap::new();
		for n in f.names() {
			let Some(part) = part_of(n) else {
				continue;
			};
			let part = plan.iter().position(|&p| p == part).unwrap_or(plan.len());
			let shape = f.shape(n)?.to_vec();
			let size = if f.dtype(n)? == "F16" { 2 } else { 4 };
			let start = f.offset(n).ok_or_else(|| er(format!("no {n}")))?;
			let end = start + (shape.iter().product::<usize>() * size) as u64;
			let r = at
				.get_mut(part)
				.ok_or_else(|| er(format!("{n} is too much")))?;
			*r = Some(match r {
				Some(r) => r.start.min(start)..r.end.max(end),
				None => start..end,
			});
			tensors.insert(
				n.to_string(),
				Tensor {
					part,
					at: start,
					shape,
				},
			);
		}
		// (reads and imports take whole pages)
		let page = Pages::ALIGN as u64;
		let at: Vec<Range<u64>> = at
			.into_iter()
			.map(|r| r.map(|r| r.start / page * page..r.end))
			.collect::<Option<_>>()
			.ok_or_else(|| er("a part of the tower is missing".into()))?;
		for t in tensors.values_mut() {
			t.at -= at[t.part].start;
		}
		let pages = read(p, &at)?;
		let mut t = Tower {
			card: card.clone(),
			parts: Vec::new(),
			tensors,
			pipes: HashMap::new(),
			lines: [card.timeline()?, card.timeline()?],
			sent: 0,
			deep: c.deep.len(),
			plan,
			proj: c.proj,
			path: p.to_path_buf(),
		};
		for pages in pages {
			let buf = card.import(pages.ptr(), pages.bytes().len() as u64)?;
			t.parts.push(Part { pages, buf });
		}
		use Kernel::*;
		for (k, spv, spec) in [
			(Norm, spv!("vis_norm"), &[][..]),
			(NormWide, spv!("vis_normw"), &[]),
			(Rope, spv!("vis_rope"), &[]),
			(Att, spv!("vis_att"), &[QUERIES as u32]),
		] {
			t.pipes.insert(k, card.pipe(spv, spec)?);
		}
		for (k, then) in [
			(PATCH, Then::Add),
			(E, Then::F16),
			(OUT, Then::Add),
			(E, Then::GeluTanh),
			(FF, Then::Add),
			(MERGED, Then::GeluErf),
			(MERGED, Then::F32),
		] {
			let spec = [k, then as usize, TILE[0], TILE[1]].map(|v| v as u32);
			let p = card.pipe(spv!("vis_mul"), &spec)?;
			t.pipes.insert(Mul(k, then), p);
		}
		Ok(t)
	}

	/// Bytes of a slot.
	fn slot(&self) -> usize {
		let all = self.parts.iter().map(|p| p.pages.bytes().len());
		all.max().unwrap_or(0)
	}

	/// Bytes of VRAM that [`Tower::encode`] takes for `n` patches.
	pub fn needs(&self, n: usize) -> u64 {
		let rows: usize = sizes(n.next_multiple_of(ROOM)).iter().sum();
		(SLOTS * self.slot() + rows) as u64
	}

	/// The address of tensor `name`, of this shape, with its part at `base`.
	fn tensor(&self, name: &str, shape: &[usize], base: u64) -> Result<u64, String> {
		match self.tensors.get(name) {
			Some(t) if t.shape == shape && t.at.is_multiple_of(16) => Ok(base + t.at),
			Some(t) => Err(format!(
				"{}: {name} is {:?}, not {shape:?}",
				self.path.display(),
				t.shape
			)),
			None => Err(format!("{}: no {name}", self.path.display())),
		}
	}

	fn d(&self, k: Kernel, push: Vec<u32>, x: usize, y: usize) -> Disp<'_> {
		Disp {
			pipe: &self.pipes[&k],
			bufs: Vec::new(),
			push,
			grid: [x as u32, y as u32, 1],
			args: None,
		}
	}

	/// The steps of part `i`, whose weights are at `base`, for `n` patches.
	fn steps(&self, i: usize, base: u64, w: &Work, n: usize) -> Result<Vec<Disp<'_>>, String> {
		let mul = |name: &str, [rows, k]: [usize; 2], then: Then, x: u64, y: u64, n: usize| {
			let m = self.tensor(name, &[rows, k], base)?;
			let b = self.tensor(&format!("{name}.bias"), &[rows], base)?;
			let p = push(&[m, b, x, y], &[rows as u32]);
			let [r, t] = TILE.map(|v| 16 * v);
			Ok::<_, String>(self.d(Kernel::Mul(k, then), p, rows / r, n.div_ceil(t)))
		};
		let norm = |name: &str| {
			let m = self.tensor(name, &[2, E], base)?;
			Ok::<_, String>(self.d(Kernel::Norm, push(&[w.x, m, w.h], &[]), 1, n))
		};
		let tokens = n / 4;
		let shape = [self.proj, MERGED];
		let block = match self.plan[i] {
			Does::Patch => {
				let m = [E, PATCH];
				return Ok(vec![mul("patch", m, Then::Add, w.patches, w.x, n)?]);
			}
			Does::Merger(0) => {
				// (a token's four patches are side by side)
				return Ok(vec![
					norm("merger.norm")?,
					mul("merger.1", [MERGED; 2], Then::GeluErf, w.h, w.big, tokens)?,
				]);
			}
			Does::Merger(_) => {
				return Ok(vec![mul(
					"merger.2",
					shape,
					Then::F32,
					w.big,
					w.out,
					tokens,
				)?]);
			}
			Does::Deep(j, 0) => {
				let name = |s: &str| format!("deep.{j}.{s}");
				let m = self.tensor(&name("norm"), &[2, MERGED], base)?;
				let a = push(&[w.x, m, w.h], &[]);
				return Ok(vec![
					self.d(Kernel::NormWide, a, 1, tokens),
					mul(&name("1"), [MERGED; 2], Then::GeluErf, w.h, w.big, tokens)?,
				]);
			}
			Does::Deep(j, _) => {
				let (name, to) = (format!("deep.{j}.2"), w.out + (1 + j as u64) * w.part);
				return Ok(vec![mul(&name, shape, Then::F32, w.big, to, tokens)?]);
			}
			Does::Block(l) => l,
		};
		let name = |s: &str| format!("blocks.{block}.{s}");
		let all = n.next_multiple_of(16 * QUERIES);
		let [q, k, v] = w.qkv;
		let rope = push(&[w.big, w.cs, q, k, v], &[n as u32, all as u32]);
		let att = push(&[q, k, v, w.big], &[all as u32]);
		Ok(vec![
			norm(&name("norm1"))?,
			mul(&name("qkv"), [QKV, E], Then::F16, w.h, w.big, n)?,
			self.d(Kernel::Rope, rope, 1, all),
			self.d(Kernel::Att, att, all / (16 * QUERIES), HEADS),
			mul(&name("out"), [E, OUT], Then::Add, w.big, w.x, n)?,
			norm(&name("norm2"))?,
			mul(&name("up"), [FF, E], Then::GeluTanh, w.h, w.big, n)?,
			mul(&name("down"), [E, FF], Then::Add, w.big, w.x, n)?,
		])
	}

	/// One image: `patches` `[n][768]` (normalized pixels, merge-block order),
	/// `pos` `[n][1152]` (the position embedding of each), `hw` each one's row and
	/// column -> `[n / 4][proj]`. [`Tower::needs`] says how much VRAM must be free.
	pub fn encode(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Vec<f32>, String> {
		Ok(self.encode_deep(patches, pos, hw)?.0)
	}

	/// [`Tower::encode`] with what each deepstack merger gives.
	#[allow(clippy::type_complexity)]
	pub fn encode_deep(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
		let n = hw.len();
		if n == 0 || !n.is_multiple_of(4) || patches.len() != n * PATCH || pos.len() != n * E {
			return Err(format!(
				"an image of {n} patches with {} values and {} of their places",
				patches.len(),
				pos.len()
			));
		}
		let card = self.card.clone();
		let mut p = Pool {
			card: &card,
			bufs: Vec::new(),
		};
		let room = n.next_multiple_of(ROOM);
		let [x, h, big, qkv] = sizes(room);
		let slots = [p.vram(self.slot())?, p.vram(self.slot())?];
		let x = p.vram(x)?;
		let qkv = p.vram(qkv)?;
		let host = [
			p.get(room * PATCH * 2, Mem::HostWc)?,
			p.get(room * 2 * HD * 4, Mem::HostWc)?,
			p.get(n * E * 4, Mem::HostWc)?,
		];
		let each = room / 4 * self.proj;
		let out = p.get((1 + self.deep) * each * 4, Mem::HostCached)?;
		let part = (room * HEADS * HEAD * 2) as u64;
		let w = Work {
			patches: host[0].addr,
			x: x.addr,
			h: p.vram(h)?.addr,
			big: p.vram(big)?.addr,
			qkv: [0, 1, 2].map(|i| qkv.addr + i * part),
			cs: host[1].addr,
			out: out.addr,
			part: (each * 4) as u64,
		};
		quant::f32_to_f16_slice(patches, host[0].slice(patches.len()));
		turns(hw, host[1].slice(n * HD));
		host[2].slice::<f32>(pos.len()).copy_from_slice(pos);

		// (a wait for a value that no job signals would never end: a part's
		// upload is sent before its steps, and those before the next one's)
		let [comp, up] = self.lines;
		let base = self.sent;
		self.sent += self.parts.len() as u64;
		let (mut jobs, mut copies): (Vec<Job>, Vec<Job>) = (Vec::new(), Vec::new());
		let mut send = || -> Result<(), String> {
			for (i, part) in self.parts.iter().enumerate() {
				let (to, t) = (slots[i % SLOTS], base + i as u64);
				let mut c = vec![(part.buf, to, vec![(0, 0, part.buf.size)])];
				if i == 0 {
					c.push((host[2], x, vec![(0, 0, host[2].size)]));
				}
				let s = self.steps(i, to.addr, &w, n)?;
				let (c, j) = (card.record_copy(&c)?, card.record(&s, 1, true)?);
				// the part before last was the last to read this slot
				c.submit_on(&[(comp, t.saturating_sub(1))], &[(up, t + 1)])?;
				copies.push(c);
				j.submit_on(&[(up, t + 1)], &[(comp, t + 1)])?;
				jobs.push(j);
			}
			Ok(())
		};
		let sent = send();
		// whatever was sent must end before anything it uses goes away
		let mut ended = Ok(());
		for j in copies.iter().chain(&jobs) {
			if let Err(e) = j.wait() {
				ended = Err(e);
			}
		}
		sent.and(ended)?;
		let all = out.slice::<f32>((1 + self.deep) * each);
		let mut v = all
			.chunks_exact(each)
			.map(|v| v[..n / 4 * self.proj].to_vec());
		let first = v.next().unwrap_or_default();
		Ok((first, v.collect()))
	}
}

/// Bytes of the work buffers for `n` patches: the residual, a norm's result, the
/// widest results, the attention's inputs.
fn sizes(n: usize) -> [usize; 4] {
	[n * E * 4, n * E * 2, n * FF * 2, n * QKV * 2]
}

/// The cosines, then the sines of each patch: half the channels turn with its
/// row and half with its column.
fn turns(hw: &[(u32, u32)], to: &mut [f32]) {
	let axis = HD / 4;
	let most = hw.iter().map(|p| p.0.max(p.1)).max().unwrap_or(0);
	let table: Vec<[f32; 2]> = (0..=most)
		.flat_map(|p| {
			(0..axis).map(move |k| {
				let a = p as f64 / 10000f64.powf(k as f64 / axis as f64);
				[a.cos() as f32, a.sin() as f32]
			})
		})
		.collect();
	for (&(r, c), to) in hw.iter().zip(to.chunks_exact_mut(HD)) {
		for (at, p) in [(0, r), (axis, c)] {
			for (k, [cos, sin]) in table[p as usize * axis..][..axis].iter().enumerate() {
				to[at + k] = *cos;
				to[2 * axis + at + k] = *sin;
			}
		}
	}
}

/// These bytes of a file, each range in pages of its own.
fn read(p: &Path, at: &[Range<u64>]) -> Result<Vec<Pages>, String> {
	let next = AtomicUsize::new(0);
	let mut all: Vec<(usize, Pages)> = std::thread::scope(|s| {
		let work = || {
			let mut v = Vec::new();
			while let Some((i, r)) = {
				let i = next.fetch_add(1, Relaxed);
				at.get(i).map(|r| (i, r))
			} {
				v.push((i, read_direct(p, r.start, (r.end - r.start) as usize)?));
			}
			Ok::<_, String>(v)
		};
		let t: Vec<_> = (0..READERS).map(|_| s.spawn(work)).collect();
		let mut all = Vec::new();
		for t in t {
			all.extend(t.join().map_err(|_| "a reader panicked")??);
		}
		Ok::<_, String>(all)
	})?;
	all.sort_by_key(|v| v.0);
	Ok(all.into_iter().map(|v| v.1).collect())
}

impl Drop for Tower {
	fn drop(&mut self) {
		for p in self.parts.drain(..) {
			self.card.free(p.buf);
		}
		for t in self.lines {
			self.card.drop_timeline(t);
		}
		for (_, p) in self.pipes.drain() {
			self.card.drop_pipe(p);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn tensors_belong_to_the_part_that_uses_them() {
		for (n, p) in [
			("pos", None),
			("patch.bias", Some(Does::Patch)),
			("blocks.0.qkv", Some(Does::Block(0))),
			("blocks.26.down.bias", Some(Does::Block(26))),
			("deep.1.norm", Some(Does::Deep(1, 0))),
			("deep.1.2.bias", Some(Does::Deep(1, 1))),
			("merger.norm", Some(Does::Merger(0))),
			("merger.1.bias", Some(Does::Merger(0))),
			("merger.2", Some(Does::Merger(1))),
		] {
			assert_eq!(part_of(n), p, "{n}");
		}
		let p = plan(3, &[1]);
		assert_eq!(p.len(), 8);
		assert_eq!(
			p[2..5],
			[Does::Block(1), Does::Deep(0, 0), Does::Deep(0, 1)]
		);
	}

	#[test]
	fn patches_turn_as_in_the_float_tower() {
		let c = vision::VisionConfig {
			image_size: 0,
			patch_size: 16,
			n_embd: E,
			n_ff: 0,
			n_layer: 0,
			n_head: HEADS,
			proj_dim: 0,
			merge_size: 2,
			eps: 1e-6,
			mean: [0.5; 3],
			std: [0.5; 3],
			n_pos: 0,
		};
		let hw = [(0, 0), (3, 1), (62, 127)];
		let (cos, sin) = vision::tower::rope_tables_at(&c, &hw);
		let mut t = vec![0f32; hw.len() * HD];
		turns(&hw, &mut t);
		for (i, t) in t.chunks_exact(HD).enumerate() {
			let want = cos[i * 36..][..36].iter().chain(&sin[i * 36..][..36]);
			assert!(t.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{i}");
		}
	}
}
