//! Vision towers on the card: an image's patches to the embeddings that take
//! the place of its placeholder tokens.
//!
//! A tower's weights ([`cardbuild::qwen4::tower`], [`cardbuild::muse::tower`]) stay in RAM, 0.9 GB
//! (Muse-Glimmer: 3.7) in pages the card has imported, read with the first image. They pass through two
//! slots in VRAM, a part's uploaded while the part before computes. The slots and the work buffers exist
//! only while an image is encoded: in memory that the caller lends ([`Tower::needs`]), or in the plan's
//! reserve.
//!
//! Everything is computed in f16 with sums, the residual and the norms in f32. What the parts
//! compute is in `qwen` (Qwen3-VL's towers) and `muse`.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use cardbuild::qwen4::tower::FORMAT;
use cardbuild::st::Checkpoint;
use cardbuild::vis::VisCfg;
use offload::card::{Buf, Card, Disp, Job, Mem, Pages, Pipe, Timeline};
use quant::ltime::span;
use vision::Rules;

use crate::layers::{push, spv, Pool};
use crate::weights::read_direct;

mod muse;
mod qwen;

/// Blocks of 16 rows and of 16 positions [`Kernel::Mul`] computes at once.
const TILE: [usize; 2] = [4, 4];
/// Slots the weights pass through.
const SLOTS: usize = 2;
/// Threads that read them.
const READERS: usize = 4;
/// Where the areas of the memory for an image begin.
const ALIGN: usize = 4096;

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
	/// Muse-Glimmer's: [`Kernel::Mul`] for widths of whole 64s, more rows and positions at once
	Wide(usize, Then),
	/// the norm behind the patches' embedding, which adds their places' to it
	First,
	/// queries, keys or values by head (`vis_heads.glsl`'s WHAT)
	Heads(muse::What),
	/// for many queries, for few
	Windows(bool),
}

/// What the weights that are in VRAM at the same time compute.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Does {
	Patch,
	Block(usize),
	/// the two halves of a block of Muse-Glimmer's
	Attention(usize),
	Mlp(usize),
	/// the first or the second matrix of deepstack merger `.0`
	Deep(usize, usize),
	/// a matrix of the merger
	Merger(usize),
}

/// The parts of a tower in the order they run in.
fn plan(c: &VisCfg) -> Vec<Does> {
	let mut v = vec![Does::Patch];
	for l in 0..c.layers {
		match c.rules {
			Rules::Qwen => v.push(Does::Block(l)),
			Rules::Muse => v.extend([Does::Attention(l), Does::Mlp(l)]),
		}
		for j in (0..c.deep.len()).filter(|&j| c.deep[j] == l) {
			v.extend([Does::Deep(j, 0), Does::Deep(j, 1)]);
		}
	}
	let mergers = match c.rules {
		Rules::Qwen => 2,
		Rules::Muse => 3,
	};
	v.extend((0..mergers).map(Does::Merger));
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

/// Steps: what the dispatches that run beside each other are called, and they.
type Steps<'a> = Vec<(&'static str, Vec<Disp<'a>>)>;

/// An image's embeddings, and those of each deepstack merger.
type Seen = (Vec<f32>, Vec<Vec<f32>>);

pub struct Tower {
	card: Card,
	cfg: VisCfg,
	parts: Vec<Part>,
	tensors: HashMap<String, Tensor>,
	pipes: HashMap<Kernel, Pipe>,
	/// parts computed and parts uploaded, over all images
	lines: [Timeline; 2],
	sent: u64,
	plan: Vec<Does>,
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
fn part_of(rules: Rules, n: &str) -> Option<Does> {
	let muse = rules == Rules::Muse;
	match n.split('.').collect::<Vec<_>>()[..] {
		["patch", ..] => Some(Does::Patch),
		["blocks", l, "norm2" | "up" | "down", ..] if muse => Some(Does::Mlp(l.parse().ok()?)),
		["blocks", l, ..] if muse => Some(Does::Attention(l.parse().ok()?)),
		["blocks", l, ..] => Some(Does::Block(l.parse().ok()?)),
		["deep", j, "2", ..] => Some(Does::Deep(j.parse().ok()?, 1)),
		["deep", j, ..] => Some(Does::Deep(j.parse().ok()?, 0)),
		["merger", "2", ..] => Some(Does::Merger(1)),
		["merger", "3", ..] => Some(Does::Merger(2)),
		["merger", ..] => Some(Does::Merger(0)),
		_ => None,
	}
}

/// VRAM for an image, handed out from its start on.
struct Room {
	buf: Buf,
	used: u64,
}

impl Room {
	/// Where the next `bytes` are in the buffer.
	fn take(&mut self, bytes: usize) -> u64 {
		let at = self.used;
		self.used += bytes.next_multiple_of(ALIGN) as u64;
		debug_assert!(self.used <= self.buf.size);
		at
	}
}

impl Tower {
	pub fn load(card: &Card, p: &Path) -> Result<Tower, String> {
		let _sp = span(|| "qwen4: vision tower".into());
		let (f, c) = open(p)?;
		let er = |e: String| format!("{}: {e}", p.display());
		let fits = match c.rules {
			Rules::Qwen => qwen::fits(&c),
			Rules::Muse => muse::fits(&c),
		};
		if !fits {
			return Err(er(format!("the kernels are not for {c:?}")));
		}
		// each part's bytes in the file
		let plan = plan(&c);
		let mut at: Vec<Option<Range<u64>>> = vec![None; plan.len()];
		let mut tensors = HashMap::new();
		for n in f.names() {
			let Some(part) = part_of(c.rules, n) else {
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
			plan,
			cfg: c,
			path: p.to_path_buf(),
		};
		for pages in pages {
			let buf = card.import(pages.ptr(), pages.bytes().len() as u64)?;
			t.parts.push(Part { pages, buf });
		}
		match t.cfg.rules {
			Rules::Qwen => qwen::pipes(&mut t)?,
			Rules::Muse => muse::pipes(&mut t)?,
		}
		Ok(t)
	}

	fn add(&mut self, k: Kernel, spv: &[u8], spec: &[u32]) -> Result<(), String> {
		let p = self.card.pipe(spv, spec)?;
		self.pipes.insert(k, p);
		Ok(())
	}

	/// The kernels of matrices with rows of `k`.
	fn add_muls(&mut self, all: &[(usize, Then)]) -> Result<(), String> {
		for &(k, then) in all {
			let spec = [k, then as usize, TILE[0], TILE[1]].map(|v| v as u32);
			self.add(Kernel::Mul(k, then), spv!("vis_mul"), &spec)?;
		}
		Ok(())
	}

	/// Bytes of a slot.
	fn slot(&self) -> usize {
		let all = self.parts.iter().map(|p| p.pages.bytes().len());
		all.max().unwrap_or(0)
	}

	/// Bytes of the areas for an image whose patches are at these rows and columns.
	fn sizes(&self, hw: &[(u32, u32)]) -> Vec<usize> {
		let mut v = vec![self.slot(); SLOTS];
		v.extend(match self.cfg.rules {
			Rules::Qwen => qwen::sizes(hw.len()).to_vec(),
			Rules::Muse => muse::sizes(hw).to_vec(),
		});
		v
	}

	/// Bytes of VRAM that [`Tower::encode`] takes for an image whose patches are at these rows and
	/// columns.
	pub fn needs(&self, hw: &[(u32, u32)]) -> u64 {
		let all = self.sizes(hw).into_iter();
		all.map(|n| n.next_multiple_of(ALIGN) as u64).sum()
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

	/// `y = f(m x + b)` for `n` positions, with the matrix `name` `[rows][k]` of the part at `base`.
	fn mul(
		&self,
		(base, name): (u64, &str),
		[rows, k]: [usize; 2],
		then: Then,
		[x, y]: [u64; 2],
		n: usize,
	) -> Result<Disp<'_>, String> {
		let m = self.tensor(name, &[rows, k], base)?;
		let b = self.tensor(&format!("{name}.bias"), &[rows], base)?;
		let p = push(&[m, b, x, y], &[rows as u32]);
		let [r, t] = TILE.map(|v| 16 * v);
		Ok(self.d(Kernel::Mul(k, then), p, rows / r, n.div_ceil(t)))
	}

	/// One image: `patches` `[n][3 * patch * patch]` (normalized pixels, merge-block order),
	/// `pos` `[n][embd]` (the position embedding of each), `hw` each one's row and
	/// column -> `[n / 4][proj]`. `lent`: VRAM to work in, at least [`Tower::needs`]; what is there is
	/// overwritten. Without it so much must be free.
	pub fn encode(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
		lent: Option<Buf>,
	) -> Result<Vec<f32>, String> {
		Ok(self.encode_deep(patches, pos, hw, lent)?.0)
	}

	/// [`Tower::encode`] with what each deepstack merger gives.
	pub fn encode_deep(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
		lent: Option<Buf>,
	) -> Result<Seen, String> {
		let (n, c) = (hw.len(), &self.cfg);
		let whole = n > 0 && n.is_multiple_of(4);
		if !whole || patches.len() != n * c.plen() || pos.len() != n * c.embd {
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
		let needs = self.needs(hw);
		let buf = match lent {
			Some(b) if b.size < needs => return Err(format!("{} bytes, not {needs}", b.size)),
			Some(b) => b,
			None => p.vram(needs as usize)?,
		};
		let room = Room { buf, used: 0 };
		match self.cfg.rules {
			Rules::Qwen => self.encode_qwen(&mut p, room, patches, pos, hw),
			Rules::Muse => self.encode_muse(&mut p, room, patches, pos, hw),
		}
	}

	/// Run all parts. `steps` makes those of part `i`, whose weights it finds at an address. The weights
	/// go through `slots`, places in `buf`; `first` (from, to where in `buf`) goes with the first part's.
	fn run<'a>(
		&'a self,
		sent: u64,
		(buf, slots): (Buf, [u64; SLOTS]),
		first: Option<(Buf, u64)>,
		steps: impl Fn(usize, u64) -> Result<Steps<'a>, String>,
	) -> Result<(), String> {
		// (a wait for a value that no job signals would never end: a part's
		// upload is sent before its steps, and those before the next one's)
		let (card, [comp, up]) = (&self.card, self.lines);
		let marks = std::env::var_os("QWEN_CARD_SHARES").is_some_and(|v| v != "0");
		let (mut jobs, mut copies): (Vec<(Job, Vec<_>)>, Vec<Job>) = (Vec::new(), Vec::new());
		let mut send = || -> Result<(), String> {
			for (i, part) in self.parts.iter().enumerate() {
				let (to, t) = (slots[i % SLOTS], sent + i as u64);
				let mut c = vec![(part.buf, buf, vec![(0, to, part.buf.size)])];
				if let (0, Some((b, to))) = (i, first) {
					c.push((b, buf, vec![(0, to, b.size)]));
				}
				let s = steps(i, buf.addr + to)?;
				let d: Vec<&[Disp]> = s.iter().map(|s| &s.1[..]).collect();
				let (c, j) = (card.record_copy(&c)?, card.record_steps(&d, 1, marks)?);
				// the part before last was the last to read this slot
				c.submit_on(&[(comp, t.saturating_sub(1))], &[(up, t + 1)])?;
				copies.push(c);
				j.submit_on(&[(up, t + 1)], &[(comp, t + 1)])?;
				jobs.push((j, s.iter().map(|s| s.0).collect()));
			}
			Ok(())
		};
		let sent = send();
		// whatever was sent must end before anything it uses goes away
		let mut ended = Ok(());
		for j in copies.iter().chain(jobs.iter().map(|j| &j.0)) {
			if let Err(e) = j.wait() {
				ended = Err(e);
			}
		}
		sent.and(ended)?;
		if marks {
			let mut all: HashMap<&str, (f64, usize)> = HashMap::new();
			for (j, names) in &jobs {
				for (n, t) in names.iter().zip(j.marks()?) {
					let e = all.entry(n).or_default();
					*e = (e.0 + t, e.1 + 1);
				}
			}
			let mut all: Vec<_> = all.into_iter().collect();
			all.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
			for (n, (t, k)) in all {
				eprintln!("  [tower] {n:12} {:8.2} ms, {k} steps", 1e3 * t);
			}
		}
		Ok(())
	}
}

/// The angles' cosines and sines of `places` 0, 1, ... at half the channels of a head of `hd`: a quarter
/// of them each.
fn angles(hd: usize, places: usize) -> impl Iterator<Item = [f32; 2]> {
	let axis = hd / 4;
	(0..places).flat_map(move |p| {
		(0..axis).map(move |k| {
			let a = p as f64 / 10000f64.powf(k as f64 / axis as f64);
			[a.cos() as f32, a.sin() as f32]
		})
	})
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
		for (n, p, m) in [
			("pos", None, None),
			("patch.bias", Some(Does::Patch), Some(Does::Patch)),
			("patch.norm", Some(Does::Patch), Some(Does::Patch)),
			(
				"blocks.0.qkv",
				Some(Does::Block(0)),
				Some(Does::Attention(0)),
			),
			(
				"blocks.26.down.bias",
				Some(Does::Block(26)),
				Some(Does::Mlp(26)),
			),
			(
				"blocks.3.norm1",
				Some(Does::Block(3)),
				Some(Does::Attention(3)),
			),
			("blocks.3.norm2", Some(Does::Block(3)), Some(Does::Mlp(3))),
			("merger.norm", Some(Does::Merger(0)), Some(Does::Merger(0))),
			(
				"merger.1.bias",
				Some(Does::Merger(0)),
				Some(Does::Merger(0)),
			),
			("merger.2", Some(Does::Merger(1)), Some(Does::Merger(1))),
		] {
			assert_eq!(part_of(Rules::Qwen, n), p, "{n}");
			assert_eq!(part_of(Rules::Muse, n), m, "{n}");
		}
		let of = |n| part_of(Rules::Qwen, n);
		assert_eq!(of("deep.1.norm"), Some(Does::Deep(1, 0)));
		assert_eq!(of("deep.1.2.bias"), Some(Does::Deep(1, 1)));
		assert_eq!(part_of(Rules::Muse, "merger.3"), Some(Does::Merger(2)));
		let mut c = VisCfg {
			layers: 3,
			deep: vec![1],
			..VisCfg::default()
		};
		let p = plan(&c);
		assert_eq!(p.len(), 8);
		assert_eq!(
			p[2..5],
			[Does::Block(1), Does::Deep(0, 0), Does::Deep(0, 1)]
		);
		(c.rules, c.deep) = (Rules::Muse, Vec::new());
		assert_eq!(plan(&c).len(), 1 + 2 * 3 + 3);
	}
}
