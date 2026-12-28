//! The transformer's layers over a whole sequence in int8: weights, activations, keys and values, each
//! row in the Hadamard basis with a scale of its own; the queries are f16, the sums between them f32.
//!
//! The kernels are those of the 27B's engine (`chat`) and of the image models' (`imagegen`), with four
//! differences: the delta-nets start from nothing and every other one goes from the last row to the
//! first (`delta_conv.glsl`, `recur_big.glsl` with `-DWHOLE`), the attention sees all rows, and the last layers
//! read learned keys and values too (`refine.glsl`).

use std::cell::RefCell;
use std::collections::HashMap;

use cardbuild::gpu::{At, Gpu};
use cardbuild::la::block;
use cardbuild::qwen35::{small_at, Small};
use cardbuild::refm::{Dims, D, DA, HK, RD, THETA};
use cardbuild::st::Checkpoint;
use offload::card::{Card, Disp, Job, Pipe};

/// Rows that a kernel computes at once at most: it writes that many.
pub const TILE: usize = 128;
/// Rows of a page of keys and values, and of a rope table (`pages.glsl`, `rope.glsl`).
const PAGE: usize = 4096;
const ROPE: usize = 1024;
/// Rows that the recurrence takes at once, and a lane of the convolution, and the values that a head's
/// need (`recur_m.glsl`).
const TURN: usize = 16;
const BLOCK: usize = 576;
/// Layers of a submission, for the desktop's turn.
const GROUP: usize = 6;

macro_rules! spv {
	($p:literal) => {
		include_bytes!(concat!("shaders/", $p, ".spv")).as_slice()
	};
}

/// What a matrix' input is made of (`act.glsl`'s PRE).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Pre {
	/// rows of bf16: a matrix itself
	Bf = 1,
	/// the attention's result, gated
	Gate = 4,
	/// a normalized row
	Norm = 9,
	/// the recurrence's result, normalized by heads and gated
	Heads = 10,
	/// a normalized row, something added to it before
	AddNorm = 11,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kernel {
	/// by width
	Act(usize, Pre),
	/// by width, and whether the result is f32
	Mul(usize, bool),
	Small,
	Rate,
	/// the recurrence's blocks, and it; whether from the last row to the first
	Block(bool),
	/// whether from the last row to the first
	Conv(bool),
	Recur(bool),
	Heads,
	Att,
	Glu,
	/// by the heads' width
	Refine(usize),
}

/// What a layer does otherwise than in a model that writes text.
#[derive(Clone, Copy, Default)]
pub struct Kind {
	/// its delta-net goes from the last row to the first
	pub back: bool,
	/// learned keys and values, `[heads][16][width]` each ([`cardbuild::qwen35::Refiner`])
	pub refiner: Option<[At; 2]>,
}

/// An int8 matrix `[rows][k]` and its rows' scales.
#[derive(Clone, Copy)]
struct Mat {
	w: At,
	s: At,
	rows: usize,
	k: usize,
}

// (one value a layer: the size difference costs nothing)
#[allow(clippy::large_enum_variant)]
enum Mixer {
	Delta {
		qkv: Mat,
		z: Mat,
		a: Mat,
		b: Mat,
		conv: At,
		bias: At,
		coef: At,
		norm: At,
		back: bool,
	},
	Attn {
		q: Mat,
		k: Mat,
		v: Mat,
		q_norm: At,
		k_norm: At,
	},
}

struct Layer {
	norm: At,
	mixer: Mixer,
	out: Mat,
	ff_norm: At,
	/// gate, then up
	gu: Mat,
	down: Mat,
	/// learned keys and values
	refiner: Option<[At; 2]>,
}

/// Rows of a sequence between the kernels.
struct Work {
	/// `[ff]` int8 and a scale: what a matrix multiplies with
	act: At,
	ts: At,
	/// `[nqkv]` or `[2 ff]` f16, or `[2 wo]` f32
	big: At,
	/// `[wo]` f32: the delta-net's gate; keys, then values; an output matrix' result
	side: At,
	/// `[nqkv]` f16: the convolution's result, or the attention's queries
	heads: At,
	/// `[16][D]` f16: the delta-net's plain queries
	plain: At,
	out: At,
	a: At,
	b: At,
	rate: At,
	/// `[h][BLOCK]` f16 for every [`TURN`] rows: `recur_inv.glsl`'s
	blocks: At,
	/// `[hq]` vec2, for the attention
	state: At,
	/// the addresses of the pages, then as many zeros
	table: At,
	/// 0
	zero: At,
}

type Steps<'a> = Vec<(&'static str, Vec<Disp<'a>>)>;

/// The layers with their weights in VRAM.
pub struct Tower {
	card: Card,
	d: Dims,
	pipes: HashMap<Kernel, Pipe>,
	layers: Vec<Layer>,
	rope: [At; 2],
	count: At,
	/// with `QWEN_CARD_SHARES`: seconds and steps by what a step does
	shares: Option<RefCell<HashMap<&'static str, (f64, usize)>>>,
}

/// The jobs of [`Tower::jobs`], and what their steps do.
pub struct Jobs(Vec<(Job, Vec<&'static str>)>);

/// Cosines, then sines of position `i step` (`rope.glsl`).
fn rope(step: usize) -> Vec<f32> {
	let half = RD / 2;
	let row = |i: usize| {
		let turn = move |j: usize| (i * step) as f64 * THETA.powf(-(j as f64) / half as f64);
		let cos = (0..half).map(move |j| turn(j).cos() as f32);
		cos.chain((0..half).map(move |j| turn(j).sin() as f32))
	};
	(0..ROPE).flat_map(row).collect()
}

fn push(a: &[Option<At>], n: &[u32]) -> Vec<u32> {
	let a = a.iter().map(|a| a.map_or(0, |a| a.addr()));
	let mut v: Vec<u32> = a.flat_map(|a| [a as u32, (a >> 32) as u32]).collect();
	v.extend(n);
	v
}

/// `act.glsl`'s constants for rows of `k` values: int8 with a scale per row.
fn act_spec(k: usize, pre: Pre) -> [u32; 7] {
	let all = k.div_ceil(128);
	let turns = all.div_ceil(32);
	let sgs = all.div_ceil(turns) as u32;
	[
		32 * sgs,
		sgs,
		pre as u32,
		0,
		k as u32,
		block(k) as u32,
		turns as u32,
	]
}

fn pipes(card: &Card, d: &Dims) -> Result<HashMap<Kernel, Pipe>, String> {
	use Kernel::*;
	let mut all = HashMap::new();
	let dims = [
		(16, d.w / 4),
		(17, d.w),
		(18, 64),
		(19, d.h),
		(20, d.hq),
		(21, 32),
		(22, 1),
		(23, 128),
	];
	let dims = dims.map(|(i, v)| (i, v as u32));
	let mut add = |k: Kernel, spv: &[u8], spec: &[u32]| -> Result<(), String> {
		if let std::collections::hash_map::Entry::Vacant(e) = all.entry(k) {
			e.insert(card.pipe_with(spv, spec, &dims)?);
		}
		Ok(())
	};
	for (k, pre, s) in [
		(d.w, Pre::Bf, spv!("act")),
		(d.wo(), Pre::Bf, spv!("act")),
		(d.ff, Pre::Bf, spv!("act")),
		(d.wo(), Pre::Gate, spv!("act")),
		(d.w, Pre::Norm, spv!("act_n")),
		(d.w, Pre::AddNorm, spv!("act_n")),
		(d.wo(), Pre::Heads, spv!("act_n")),
	] {
		add(Act(k, pre), s, &act_spec(k, pre))?;
	}
	for (k, wide) in [(d.w, true), (d.w, false), (d.wo(), true), (d.ff, true)] {
		let s = if wide { spv!("mul_w") } else { spv!("mul") };
		add(Mul(k, wide), s, &[k as u32, 2, 8, run(k) as u32])?;
	}
	let (b, w) = (block(d.ff), d.w as u32);
	// (`pre.glsl` divides by the root of the next smaller power of 4)
	let bits = b.trailing_zeros();
	let f = if bits % 2 == 1 { 0.5f32.sqrt() } else { 1.0 };
	let glu = [d.ff as u32, bits, b as u32 / 16, b as u32, f.to_bits()];
	add(Glu, spv!("glu"), &glu)?;
	add(Small, spv!("small"), &[32, w, 1, 1, 1])?;
	add(Rate, spv!("rate"), &[d.h.next_multiple_of(32) as u32])?;
	for back in [false, true] {
		add(Conv(back), spv!("delta_conv"), &[back as u32, TURN as u32])?;
		add(Block(back), spv!("recur_inv"), &[back as u32])?;
		add(Recur(back), spv!("recur_big"), &[back as u32])?;
	}
	add(Heads, spv!("heads"), &[d.hkv as u32])?;
	add(Att, spv!("att"), &[d.hkv as u32])?;
	for k in [D, DA] {
		add(Refine(k), spv!("refine"), &[k as u32, w / 4])?;
	}
	Ok(all)
}

/// Runs of tiles of positions whose products take the same rows of weights (`mul_i.glsl`'s ZP).
fn run(k: usize) -> usize {
	if k > 4096 {
		16
	} else {
		32
	}
}

fn disp(pipe: &Pipe, push: Vec<u32>, grid: [usize; 3]) -> Disp<'_> {
	Disp {
		pipe,
		bufs: Vec::new(),
		push,
		grid: grid.map(|g| g as u32),
		args: None,
	}
}

/// A layer's matrices as the checkpoint has them, bf16: name, rows, width.
fn matrices(d: &Dims, attn: bool) -> Vec<(&'static str, usize, usize)> {
	let all = cardbuild::qwen35::matrices(d, attn);
	all.into_iter().map(|m| (m.tensor, m.n, m.k)).collect()
}

impl Tower {
	/// Layers of the sizes `d` whose tensors' names start with `prefix(l)`; `kinds`: what each does
	/// otherwise than in a model that writes text.
	pub fn load(
		g: &mut Gpu,
		ck: &Checkpoint,
		d: Dims,
		prefix: &(dyn Fn(usize) -> String + Sync),
		kinds: Vec<Kind>,
	) -> Result<Tower, String> {
		let card = g.card().clone();
		let pipes = pipes(&card, &d)?;
		let rope = [g.put(&rope(1))?, g.put(&rope(ROPE))?];
		let count = g.put(&(0..256).map(|i| i as f32).collect::<Vec<_>>())?;
		let mut t = Tower {
			card,
			d,
			pipes,
			layers: Vec::with_capacity(d.nl),
			rope,
			count,
			shares: std::env::var_os("QWEN_CARD_SHARES")
				.filter(|v| v != "0")
				.map(|_| RefCell::default()),
		};
		let read = |l: usize| -> Result<(Small, Vec<Vec<u8>>), String> {
			let (p, attn) = (prefix(l), d.is_attn(l));
			let one = |&(n, rows, k): &(&str, usize, usize)| {
				let n = format!("{p}.{n}.weight");
				match (ck.dtype(&n)?, ck.shape(&n)?) {
					("BF16", s) if s == [rows, k] => ck.bytes(&n, 0, rows),
					(t, s) => Err(format!("{n}: {t} {s:?}")),
				}
			};
			let mats = matrices(&d, attn)
				.iter()
				.map(one)
				.collect::<Result<_, _>>()?;
			Ok((small_at(ck, &d, attn, &p)?, mats))
		};
		std::thread::scope(|s| {
			// (the next layers are read while the card transforms one)
			let (tx, rx) = std::sync::mpsc::sync_channel(2);
			s.spawn(move || {
				for l in 0..d.nl {
					if tx.send(read(l)).is_err() {
						break;
					}
				}
			});
			for (l, kind) in kinds.into_iter().enumerate() {
				let (small, mats) = rx.recv().map_err(|_| "a reader panicked")??;
				let layer = t.layer(g, l, &small, &mats, kind)?;
				t.layers.push(layer);
			}
			Ok::<(), String>(())
		})?;
		Ok(t)
	}

	/// Layer `l` from the checkpoint's values.
	fn layer(
		&self,
		g: &mut Gpu,
		l: usize,
		small: &Small,
		mats: &[Vec<u8>],
		kind: Kind,
	) -> Result<Layer, String> {
		let d = &self.d;
		let mut at = HashMap::new();
		for (n, _, v) in small {
			at.insert(*n, g.put(v)?);
		}
		// (gate and up are one matrix)
		let dims = matrices(d, d.is_attn(l));
		let mut to = Vec::new();
		for &(_, rows, k) in &dims {
			to.push(Mat {
				w: g.alloc(rows * k / 4)?,
				s: g.alloc(rows)?,
				rows,
				k,
			});
		}
		let n = to.len();
		let (gate, up) = (n - 3, n - 2);
		let gu = Mat {
			w: g.alloc(2 * d.ff * d.w / 4)?,
			s: g.alloc(2 * d.ff)?,
			rows: 2 * d.ff,
			k: d.w,
		};
		to[gate] = Mat { rows: d.ff, ..gu };
		to[up] = Mat {
			w: gu.w.plus(d.ff * d.w / 4),
			s: gu.s.plus(d.ff),
			..to[gate]
		};
		let start = g.mark();
		let mut steps = Vec::new();
		for (m, b) in to.iter().zip(mats) {
			let from = g.put(b)?;
			let a = [Some(from), None, None, Some(m.w), Some(m.s), None, None];
			let k = &self.pipes[&Kernel::Act(m.k, Pre::Bf)];
			steps.push(disp(k, push(&a, &[]), [1, m.rows, 1]));
		}
		self.card.record_steps(&[&steps], 1, false)?.run()?;
		g.reset(&start);
		let mixer = match d.is_attn(l) {
			true => Mixer::Attn {
				q: to[0],
				k: to[1],
				v: to[2],
				q_norm: at["attn.q_norm"],
				k_norm: at["attn.k_norm"],
			},
			false => Mixer::Delta {
				qkv: to[0],
				z: to[1],
				a: to[2],
				b: to[3],
				conv: at["delta.conv"],
				bias: at["delta.dt_bias"],
				coef: at["delta.a_coef"],
				norm: at["delta.norm"],
				back: kind.back,
			},
		};
		Ok(Layer {
			norm: at["mixer_norm"],
			mixer,
			out: to[n - 4],
			ff_norm: at["mlp_norm"],
			gu,
			down: to[n - 1],
			refiner: kind.refiner,
		})
	}

	/// Room for `n` rows.
	fn work(&self, g: &mut Gpu, n: usize) -> Result<Work, String> {
		let (d, c) = (&self.d, n.next_multiple_of(TILE));
		let pages = n.div_ceil(PAGE);
		let page = 2 * d.hkv * PAGE * (DA + 4);
		let keys = g.alloc(pages * page / 4)?;
		// (the attention multiplies the scales behind the last row by 0, which must not be infinite)
		let scales = 2 * d.hkv * PAGE;
		for p in 1..=pages {
			g.upload(keys.plus(p * page / 4 - scales), &vec![0f32; scales])?;
		}
		let mut table: Vec<u64> = (0..pages)
			.map(|p| keys.addr() + (p * page) as u64)
			.collect();
		table.resize(2 * pages, 0);
		Ok(Work {
			act: g.alloc(c * d.ff / 4)?,
			ts: g.alloc(c)?,
			big: g.alloc(c * (d.nqkv() / 2).max(2 * d.wo()).max(d.ff))?,
			side: g.alloc(c * d.wo().max(2 * d.kv()).max(d.w))?,
			heads: g.alloc(c * d.nqkv() / 2)?,
			plain: g.alloc(c * 16 * D / 2)?,
			out: g.alloc(c * d.wo())?,
			a: g.alloc(c * d.h)?,
			b: g.alloc(c * d.h)?,
			rate: g.alloc(c * d.h * 2)?,
			blocks: g.alloc(c / TURN * d.h * BLOCK / 2)?,
			state: g.alloc(c * d.hq * 2)?,
			table: g.put(&table)?,
			zero: g.put(&[0u32; 4])?,
		})
	}

	fn d(&self, k: Kernel, a: &[Option<At>], c: &[usize], grid: [usize; 3]) -> Disp<'_> {
		let c: Vec<u32> = c.iter().map(|&c| c as u32).collect();
		disp(&self.pipes[&k], push(a, &c), grid)
	}

	fn act(&self, w: &Work, k: usize, pre: Pre, a: [Option<At>; 3], n: usize) -> Disp<'_> {
		let a = [a[0], a[1], a[2], Some(w.act), Some(w.ts), None, None];
		self.d(Kernel::Act(k, pre), &a, &[], [1, n, 1])
	}

	fn mul(&self, w: &Work, m: &Mat, y: At, wide: bool, n: usize) -> Disp<'_> {
		let a = [m.w, m.s, w.act, w.ts, y].map(Some);
		let z = run(m.k);
		let grid = [z, m.rows / TILE, n.div_ceil(TILE * z)];
		self.d(Kernel::Mul(m.k, wide), &a, &[m.rows, n], grid)
	}

	fn delta(&self, w: &Work, l: &Layer, n: usize) -> Steps<'_> {
		let Mixer::Delta {
			qkv,
			z,
			a,
			b,
			conv,
			bias,
			coef,
			norm,
			back,
		} = &l.mixer
		else {
			return Vec::new();
		};
		let d = &self.d;
		let small = |m: &Mat, y: At| {
			let a = [m.w, m.s, w.act, w.ts, y].map(Some);
			self.d(
				Kernel::Small,
				&a,
				&[m.rows],
				[m.rows / 16, n.div_ceil(16), 1],
			)
		};
		let project = vec![
			self.mul(w, qkv, w.big, false, n),
			self.mul(w, z, w.side, true, n),
			small(a, w.a),
			small(b, w.b),
		];
		let plain = l.refiner.map(|_| w.plain);
		let c = [Some(w.big), Some(*conv), Some(w.heads), plain];
		let r = [w.a, w.b, *bias, *coef, w.rate].map(Some);
		let runs = n.div_ceil(TURN);
		let conv = vec![
			self.d(Kernel::Conv(*back), &c, &[n], [d.nqkv() / (8 * D), runs, 1]),
			self.d(Kernel::Rate, &r, &[], [1, n, 1]),
		];
		let s = [w.heads, w.rate, w.blocks].map(Some);
		let blocks = self.d(Kernel::Block(*back), &s, &[n], [HK, runs, 1]);
		let s = [w.heads, w.blocks, w.out].map(Some);
		let recur = self.d(Kernel::Recur(*back), &s, &[n], [2 * d.h, 1, 1]);
		let gated = [Some(w.out), Some(w.side), Some(*norm)];
		vec![
			("project", project),
			("conv", conv),
			("blocks", vec![blocks]),
			("recur", vec![recur]),
			("gated", vec![self.act(w, d.wo(), Pre::Heads, gated, n)]),
		]
	}

	fn attention(&self, w: &Work, l: &Layer, n: usize) -> Steps<'_> {
		let Mixer::Attn {
			q,
			k,
			v,
			q_norm,
			k_norm,
		} = &l.mixer
		else {
			return Vec::new();
		};
		let (d, pages) = (&self.d, n.div_ceil(PAGE));
		let vals = w.side.plus(n.next_multiple_of(TILE) * d.kv());
		let project = vec![
			self.mul(w, q, w.big, true, n),
			self.mul(w, k, w.side, true, n),
			self.mul(w, v, vals, true, n),
		];
		let [lo, hi] = self.rope;
		let none = w.table.plus(2 * pages);
		let h = [
			w.big, w.side, vals, *q_norm, *k_norm, lo, hi, w.heads, w.table, none, w.zero,
		];
		let heads = self.d(Kernel::Heads, &h.map(Some), &[], [d.hq + 2 * d.hkv, n, 1]);
		let a = [w.heads, w.table, w.out, self.count, w.zero, w.state].map(Some);
		let att = self.d(
			Kernel::Att,
			&a,
			&[n, 0, pages, 1],
			[d.hq / 2, n.div_ceil(16), 1],
		);
		let gated = [Some(w.out), Some(w.big), None];
		vec![
			("project", project),
			("heads", vec![heads]),
			("attention", vec![att]),
			("gated", vec![self.act(w, d.wo(), Pre::Gate, gated, n)]),
		]
	}

	/// Layer `i` over the `n` rows `x` `[n][w]`; the last layer's result lies in `side` still, to be
	/// added by what comes next. `from`: the first row that the refiner changes.
	fn steps(&self, w: &Work, i: usize, x: At, [n, from]: [usize; 2]) -> Steps<'_> {
		let (l, d) = (&self.layers[i], &self.d);
		let norm = |v: At, first: bool| {
			let (pre, add) = match first {
				true => (Pre::Norm, None),
				false => (Pre::AddNorm, Some(w.side)),
			};
			(
				"norm",
				vec![self.act(w, d.w, pre, [Some(x), add, Some(v)], n)],
			)
		};
		let mut s = vec![norm(l.norm, i == 0)];
		s.extend(self.delta(w, l, n));
		s.extend(self.attention(w, l, n));
		s.push(("out", vec![self.mul(w, &l.out, w.side, true, n)]));
		if let Some([k, v]) = l.refiner {
			// (the attention's queries are divided by 16 already)
			let (q, width, f) = match d.is_attn(i) {
				true => (w.heads, DA, 1f32),
				false => (w.plain, D, 1.0 / 16.0),
			};
			let a = [q, k, v, x].map(Some);
			let c = [from, f.to_bits() as usize];
			let r = self.d(Kernel::Refine(width), &a, &c, [1, n - from, 1]);
			s.last_mut().expect("a step").1.push(r);
		}
		s.push(norm(l.ff_norm, false));
		s.push(("gate, up", vec![self.mul(w, &l.gu, w.big, false, n)]));
		let a = [w.big, w.act, w.ts].map(Some);
		s.push(("glu", vec![self.d(Kernel::Glu, &a, &[], [1, n, 1])]));
		s.push(("down", vec![self.mul(w, &l.down, w.side, true, n)]));
		s
	}

	/// The jobs that put the `n` rows `x` through all layers, in place but for what [`Jobs`] leaves at the
	/// second place, `[n][w]`, to be added. Their room is `g`'s from here on.
	pub fn jobs(
		&self,
		g: &mut Gpu,
		x: At,
		[n, from]: [usize; 2],
		each: bool,
	) -> Result<(Jobs, At), String> {
		let w = self.work(g, n)?;
		let mut jobs = Vec::new();
		let marks = self.shares.is_some();
		let all: Vec<usize> = (0..self.layers.len()).collect();
		for ls in all.chunks(if each { 1 } else { GROUP }) {
			let s: Steps = ls
				.iter()
				.flat_map(|&l| self.steps(&w, l, x, [n, from]))
				.collect();
			let d: Vec<&[Disp]> = s.iter().map(|s| &s.1[..]).collect();
			let names = s.iter().map(|s| s.0).collect();
			jobs.push((self.card.record_steps(&d, 1, marks)?, names));
		}
		Ok((Jobs(jobs), w.side))
	}

	/// Runs them; `seen` comes after each.
	pub fn run(
		&self,
		jobs: &Jobs,
		mut seen: impl FnMut(usize) -> Result<(), String>,
	) -> Result<(), String> {
		for (i, (j, names)) in jobs.0.iter().enumerate() {
			j.run()?;
			if let Some(sh) = &self.shares {
				for (k, t) in names.iter().zip(j.marks()?) {
					let mut sh = sh.borrow_mut();
					let e = sh.entry(k).or_default();
					*e = (e.0 + t, e.1 + 1);
				}
			}
			seen(i)?;
		}
		Ok(())
	}

	/// With `QWEN_CARD_SHARES`: the card's seconds and steps by what they do, the longest first.
	pub fn shares(&self) -> Vec<(&'static str, f64, usize)> {
		let all = self.shares.as_ref().map(RefCell::take).unwrap_or_default();
		let mut v: Vec<_> = all.into_iter().map(|(k, (t, n))| (k, t, n)).collect();
		v.sort_by(|a, b| b.1.total_cmp(&a.1));
		v
	}
}

impl Drop for Tower {
	fn drop(&mut self) {
		self.card.settle();
		for (_, p) in self.pipes.drain() {
			self.card.drop_pipe(p);
		}
	}
}
