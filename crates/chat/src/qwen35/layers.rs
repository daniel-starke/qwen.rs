//! The layers on the card. A call is up to [`CHUNK`] positions; the layers' state (the recurrence,
//! the rows before for the convolutions, keys and values) goes on from call to call.
//!
//! The matrices are in the trellis code and stay so: the kernels decode what they multiply. Their
//! inputs are int8 with a scale per row in calls of any size, so the sums are integers, and only the
//! attention of up to [`FEW`] positions has kernels that round otherwise than a piece's.
//!
//! Keys and values are int8, in pages that are in VRAM or in RAM (`pages`).
//!
//! A call of a few positions can be taken back in part ([`Call::undo`], [`Layers::undo`]), for drafts
//! that turn out wrong. They come from the MTP layer (`mtp`) or from the DFlash2 drafter (`dflash`).

mod dflash;
mod mtp;
mod pages;

pub use dflash::{BLOCK, WINDOW};
use pages::Pages;
pub use pages::{page, AHEAD, BATCHES};

use std::collections::HashMap;

use cardbuild::flash::mrope::{mrope, Img};
use cardbuild::refm::{Dims, D, DA};
use offload::card::{Buf, Card, Disp, Mem, Pipe};

use super::weights::{Drafts, Files};
pub use crate::layers::FEW;
use crate::layers::{
	act_spec, addr, push, rope, spv, Layers as Family, Pool, COORDS, GATED, PLAIN, ROPE, SLOTS,
	SPLIT,
};
use crate::state::{Kept, Place, SEG};
use crate::weights::Dense;

/// Positions of a call at most.
pub const CHUNK: usize = 1024;
/// Positions a matrix kernel computes at once at most: it writes that many rows.
const TILE: usize = 128;
/// Keys a workgroup of a few queries' attention takes (`pl_att1.glsl`).
const KEYS: usize = 256;
/// Blocks of the feed-forward part's transform.
const HAD: usize = 1024;
/// `act.glsl`'s PRE with NORM: the layers' norms, the delta-net's gated one.
const NORM: u32 = 9;
const DELTA: u32 = 10;
const ADD_NORM: u32 = 11;

/// A matrix in VRAM and its row scales.
#[derive(Clone, Copy)]
struct Mat {
	w: u64,
	s: u64,
	rows: usize,
	k: usize,
}

struct Delta {
	qkv: Mat,
	z: Mat,
	a: Mat,
	b: Mat,
	o: Mat,
	conv: u64,
	bias: u64,
	coef: u64,
	norm: u64,
	/// `[h][D][D]`
	st: Buf,
	/// the last 3 rows of the projections
	hist: Buf,
	undo: Undo,
}

/// What a delta-net keeps of a call with [`Call::undo`]: its state from before and what the state was
/// computed from, `[FEW]` rows each.
struct Undo {
	st: Buf,
	hist: Buf,
	big: Buf,
	heads: Buf,
	rate: Buf,
}

struct Attn {
	q: Mat,
	k: Mat,
	v: Mat,
	o: Mat,
	q_norm: u64,
	k_norm: u64,
}

// (one value a layer, made once: the size difference costs nothing)
#[allow(clippy::large_enum_variant)]
enum Mixer {
	Delta(Delta),
	Attn(Attn),
}

struct Layer {
	norm: u64,
	mixer: Mixer,
	ff_norm: u64,
	gate: Mat,
	up: Mat,
	down: Mat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kernel {
	Embed,
	Add,
	/// width, and what comes before the transform (`act.glsl`'s PRE)
	Act(usize, u32),
	Norm,
	/// width, positions at once, whether the results are f16
	Mul(usize, usize, bool),
	/// width, positions, subgroups of a workgroup, whether the results are f16
	Few(usize, usize, u32, bool),
	/// int8 weights; the same for so many positions, up to [`FEW`]
	Small,
	SmallFew(usize),
	Conv,
	Hist,
	Rate,
	Recur,
	Heads,
	Att,
	/// the two steps of a few queries' attention, the first for so many rows of 16
	AttFew(usize),
	AttSum,
	Page,
	Glu,
	Quant,
	Copy,
	/// the drafter's
	DfConv,
	DfHeads,
	DfAtt,
}

/// Steps: what the dispatches that run beside each other are called, and they.
pub type Steps<'a> = Vec<(&'static str, Vec<Disp<'a>>)>;

/// The rows of a call, whose first position is in `slot` ([`Layers::set_pos`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Call {
	pub n: usize,
	pub slot: usize,
	/// keep what [`Layers::undo`] needs, of up to [`FEW`] positions
	pub undo: bool,
	/// the pages in RAM come ahead, as [`Layers::open`] allows
	pub ahead: bool,
}

/// Where a matrix' input is: int8 rows, their scales.
type At = [u64; 2];

/// Rows of a call, of the widths of [`Dims`]:
struct Work {
	/// `[2 wo]` f32: the widest projection
	big: Buf,
	/// `[ff]` f16 or `[wo]` f32: the second one, later an output matrix' result
	side: Buf,
	/// `[nqkv]` f32 or `[ff]` f16: what the recurrence or the attention reads, the SwiGLU
	heads: Buf,
	/// `[wo]` f32: the mixer's result
	out: Buf,
	/// `[ff]` int8 and a scale: what a matrix multiplies with
	act: Buf,
	ts: Buf,
	/// the SwiGLU's largest magnitudes by block
	most: Buf,
	a: Buf,
	b: Buf,
	rate: Buf,
	/// `[FEW][vocab]`, copied to host memory in whole lines
	logits: Buf,
}

pub struct Layers {
	card: Card,
	/// the model's sizes
	pub dm: Dims,
	/// the MTP layer last, if it is used
	layers: Vec<Layer>,
	norm: u64,
	head: Mat,
	mtp: Option<mtp::Fusion>,
	dflash: Option<dflash::Drafter>,
	pipes: HashMap<Kernel, Pipe>,
	w: Work,
	/// `[CHUNK][w]` f32: the residual
	pub x: Buf,
	/// the same f16, mapped: the token embeddings
	pub tokens: Buf,
	pos: Buf,
	/// the first with the coordinates of [`COORDS`] positions behind it, mapped
	rope: [Buf; 2],
	/// 0, 1, 2, ...
	count: Buf,
	keys: Option<Pages>,
	/// the images of the sequence; to be there before [`Layers::set_pos`]
	pub images: Vec<Img>,
	bufs: Vec<Buf>,
}

fn mat(f: &Dense, name: &str, rows: usize, k: usize) -> Result<Mat, String> {
	Ok(Mat {
		w: addr(f, name, "U8", &[rows, k / 2])?,
		s: addr(f, &format!("{name}.scale"), "F32", &[rows])?,
		rows,
		k,
	})
}

impl Layer {
	fn new(f: &super::weights::Layer, dm: &Dims, l: usize, p: &mut Pool) -> Result<Layer, String> {
		let attn = l == dm.nl || dm.is_attn(l);
		let (w, ff, h, nq, wo, kv) = (dm.w, dm.ff, dm.h, dm.nqkv(), dm.wo(), dm.kv());
		let d = &f.file;
		let v = |n: &str, shape: &[usize]| addr(d, n, "F32", shape);
		let mixer = match &f.small {
			_ if attn => Mixer::Attn(Attn {
				q: mat(d, "attn.q", 2 * dm.hq * DA, w)?,
				k: mat(d, "attn.k", kv, w)?,
				v: mat(d, "attn.v", kv, w)?,
				o: mat(d, "attn.o", w, wo)?,
				q_norm: v("attn.q_norm", &[DA])?,
				k_norm: v("attn.k_norm", &[DA])?,
			}),
			Some([a, b]) => {
				let small = |b: &Buf, s: &str| -> Result<Mat, String> {
					Ok(Mat {
						w: b.addr,
						s: v(s, &[h])?,
						rows: h,
						k: w,
					})
				};
				Mixer::Delta(Delta {
					qkv: mat(d, "delta.qkv", nq, w)?,
					z: mat(d, "delta.z", wo, w)?,
					a: small(a, "delta.a.scale")?,
					b: small(b, "delta.b.scale")?,
					o: mat(d, "delta.o", w, wo)?,
					conv: v("delta.conv", &[nq, 4])?,
					bias: v("delta.dt_bias", &[h])?,
					coef: v("delta.a_coef", &[h])?,
					norm: v("delta.norm", &[D])?,
					st: p.vram(h * D * D * 4)?,
					hist: p.vram(3 * nq * 4)?,
					undo: Undo {
						st: p.vram(h * D * D * 4)?,
						hist: p.vram(3 * nq * 4)?,
						big: p.vram(FEW * nq * 4)?,
						heads: p.vram(FEW * nq * 4)?,
						rate: p.vram(FEW * h * 8)?,
					},
				})
			}
			None => return Err(format!("layer {l}: a delta-net without its small matrices")),
		};
		Ok(Layer {
			norm: v("mixer_norm", &[w])?,
			mixer,
			ff_norm: v("mlp_norm", &[w])?,
			gate: mat(d, "mlp.gate", ff, w)?,
			up: mat(d, "mlp.up", ff, w)?,
			down: mat(d, "mlp.down", w, ff)?,
		})
	}
}

/// `dims.glsl`'s sizes of the hyper-connections and the experts, which no kernel here reads.
const UNREAD: [usize; 4] = [64, 32, 1, 128];

/// `dims.glsl`'s constants by number for rows of `w`: the width, the delta-net's and the attention's
/// heads of `d`, [`UNREAD`].
fn dims(d: &Dims, w: usize) -> [(u32, u32); 8] {
	let [rank, ne, topk, fe] = UNREAD;
	let v = [w / 4, w, rank, d.h, d.hq, ne, topk, fe];
	std::array::from_fn(|i| (16 + i as u32, v[i] as u32))
}

fn pipes(card: &Card, d: &Dims) -> Result<HashMap<Kernel, Pipe>, String> {
	use Kernel::*;
	let mut all = HashMap::new();
	let mut add = |k: Kernel, spv: &[u8], spec: &[u32], w: usize| -> Result<(), String> {
		all.insert(k, card.pipe_with(spv, spec, &dims(d, w))?);
		Ok(())
	};
	let (wd, ffd, nq, wo) = (d.w, d.ff, d.nqkv(), d.wo());
	let hk = [d.hkv as u32];
	let (ff, w) = ([ffd as u32], wd as u32);
	for (k, s, spec) in [
		(Embed, spv!("pl_emb"), &[][..]),
		(Add, spv!("pl_add"), &[]),
		(Conv, spv!("conv"), &[]),
		(Rate, spv!("rate"), &[d.h.next_multiple_of(32) as u32]),
		(Recur, spv!("recur"), &[]),
		(Heads, spv!("pl_heads"), &hk),
		(Att, spv!("pl_att"), &hk),
		(AttFew(1), spv!("pl_att1_0"), &[d.hkv as u32, 1]),
		(AttFew(2), spv!("pl_att1_0"), &[d.hkv as u32, 2]),
		(AttFew(3), spv!("pl_att1_0"), &[d.hkv as u32, 3]),
		(AttSum, spv!("pl_att1_1"), &hk),
		(Page, spv!("pl_page"), &hk),
		(Glu, spv!("pl_glu"), &ff),
		(Quant, spv!("pl_quant"), &ff),
		(Copy, spv!("copy"), &[]),
		(Norm, spv!("pl_norm"), &[w / 8]),
		(DfConv, spv!("df_conv"), &[]),
		(DfHeads, spv!("df_heads"), &dflash::HEADS),
		(DfAtt, spv!("df_att"), &dflash::HEADS),
		(Small, spv!("gemm"), &[32, w, 1, 1, 1]),
	] {
		add(k, s, spec, wd)?;
	}
	// (its rows are the projections')
	add(Hist, spv!("hist"), &[3], nq / 4)?;
	for (pre, k, s) in [
		(PLAIN, wd, spv!("act")),
		(PLAIN, dflash::WO, spv!("act")),
		(NORM, wd, spv!("act_n")),
		(ADD_NORM, wd, spv!("act_n")),
		(DELTA, wo, spv!("act_n")),
		(GATED, wo, spv!("act")),
	] {
		add(Act(k, pre), s, &act_spec(k, pre, SPLIT), wd)?;
	}
	for n in 1..=FEW {
		add(SmallFew(n), spv!("pl_small"), &[w / 16, n as u32], wd)?;
	}
	// (only gate's and up's results are f16; the drafter's output matrix takes few positions only)
	for (k, half, many) in [
		(wd, false, true),
		(wd, true, true),
		(wo, false, true),
		(ffd, false, true),
		(dflash::WO, false, false),
	] {
		let (k32, h) = (k as u32, half as u32);
		for bt in [1, 2, 4, 8].into_iter().filter(|_| many) {
			let at_once = 16 * bt as usize;
			add(
				Mul(k, at_once, half),
				spv!("pl_gemm"),
				&[k32, bt, h, rows_at_once(at_once) as u32 / 16],
				wd,
			)?;
		}
		for np in 1..=FEW {
			for sg in [1, 2, 4, 8] {
				let spec = [32 * sg, k32, np as u32, h];
				add(Few(k, np, sg, half), spv!("pl_gemv"), &spec, wd)?;
			}
		}
	}
	Ok(all)
}

/// Positions a matrix kernel computes at once, of `n`.
fn tile(n: usize) -> usize {
	match n {
		0..=16 => 16,
		17..=32 => 32,
		// (a tile of 128 takes as long as 1.4 of 64)
		33..=64 => 64,
		129..=192 => 64,
		_ => TILE,
	}
}

/// Rows of a matrix that a subgroup computes for a tile of so many positions: most of its time is
/// decoding them, so as many positions as registers hold share that.
fn rows_at_once(tile: usize) -> usize {
	if tile == TILE {
		32
	} else {
		64
	}
}

impl Layers {
	/// Without drafts, [`Layers::draft_with`], and room for keys and values, [`Layers::make_keys`].
	pub fn new(f: &Files) -> Result<Layers, String> {
		let (card, dm) = (&f.card, f.d);
		let (w, ff, h, nq, wo) = (dm.w, dm.ff, dm.h, dm.nqkv(), dm.wo());
		let mut p = Pool {
			card,
			bufs: Vec::new(),
		};
		let c = CHUNK + TILE;
		let near = rope(1);
		let rope = [
			p.get(near.len() * 4 + COORDS * 16, Mem::Bar)?,
			card.upload(&rope(ROPE))?,
		];
		p.bufs.push(rope[1]);
		rope[0].slice::<f32>(near.len()).copy_from_slice(&near);
		let count = card.upload(&(0..256).map(|i| i as f32).collect::<Vec<_>>())?;
		p.bufs.push(count);
		let work = Work {
			big: p.vram(c * 2 * wo * 4)?,
			side: p.vram(c * ff * 2)?,
			heads: p.vram(c * nq * 4)?,
			out: p.vram(c * wo * 4)?,
			act: p.vram(c * ff)?,
			ts: p.vram(2 * c * 4)?,
			most: p.vram(c * ff / HAD * 4)?,
			a: p.vram(c * h * 4)?,
			b: p.vram(c * h * 4)?,
			rate: p.vram(c * h * 8)?,
			logits: p.vram(FEW * f.vocab * 4)?,
		};
		let x = p.vram(c * w * 4)?;
		let tokens = p.get(c * w * 2, Mem::HostWc)?;
		let pos = p.get(SLOTS * 4, Mem::Bar)?;
		let mut layers = Vec::with_capacity(dm.nl);
		for (l, f) in f.layers.iter().enumerate() {
			layers.push(Layer::new(f, &dm, l, &mut p)?);
		}
		Ok(Layers {
			card: card.clone(),
			dm,
			layers,
			norm: addr(&f.head, "norm", "F32", &[w])?,
			head: mat(&f.head, "lm_head", f.vocab, w)?,
			mtp: None,
			dflash: None,
			pipes: pipes(card, &dm)?,
			w: work,
			x,
			tokens,
			pos,
			rope,
			count,
			keys: None,
			images: Vec::new(),
			bufs: std::mem::take(&mut p.bufs),
		})
	}

	/// What drafts, if `f` has it.
	pub fn draft_with(&mut self, f: &Files) -> Result<(), String> {
		let card = self.card.clone();
		let mut p = Pool {
			card: &card,
			bufs: Vec::new(),
		};
		let dm = self.dm;
		if let Some(f) = f.layers.get(dm.nl) {
			self.layers.push(Layer::new(f, &dm, dm.nl, &mut p)?);
			self.mtp = Some(mtp::Fusion::new(&f.file, dm.w, &mut p)?);
		}
		if let Some(f) = &f.dflash {
			self.dflash = Some(dflash::Drafter::new(f, &dm, &mut p)?);
		}
		self.bufs.append(&mut p.bufs);
		Ok(())
	}

	/// Back to the start of a sequence, no job running.
	pub fn reset(&self) -> Result<(), String> {
		let z: Vec<Buf> = self.fixed(0).into_iter().map(|p| p.0).collect();
		self.card.record_zero(&z)?.run().map(|_| ())
	}

	/// The position of the first row of calls with `slot` that use no keys of the model's.
	pub fn place(&self, slot: usize, pos: usize) {
		self.pos.slice::<u32>(SLOTS)[slot] = pos as u32;
	}

	/// The position in the sequence of the first row of calls with `slot`, for `n` rows. No job that
	/// reads the slot may be running.
	pub fn set_pos(&self, slot: usize, pos: usize, n: usize) -> Result<(), String> {
		let (end, room) = (pos + n, self.pages().used * pages::PG);
		if end > room {
			return Err(format!("positions {pos} to {end} of {room}"));
		}
		self.place(slot, pos);
		// (behind the table, which is as large as the other one)
		let at = self.rope[1].size as usize / 16;
		let turns = &mut self.rope[0].slice::<[u32; 4]>(at + COORDS)[at..];
		for p in pos..end {
			let [t, h, w] = mrope(&self.images, p);
			turns[p % COORDS] = [t, h, w, 0];
		}
		Ok(())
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

	/// `y = m x` for the `n` rows in `w.act`; `half`: as f16.
	fn mul(&self, m: &Mat, y: u64, n: usize, half: bool) -> Disp<'_> {
		self.mul_by(m, self.acts(), y, n, half)
	}

	fn acts(&self) -> At {
		[self.w.act.addr, self.w.ts.addr]
	}

	/// The same for rows `x` elsewhere.
	fn mul_by(&self, m: &Mat, x: At, y: u64, n: usize, half: bool) -> Disp<'_> {
		let a = [m.w, m.s, x[0], x[1], y];
		let p = push(&a, &[m.rows as u32]);
		if n <= FEW {
			let sg = Family::subgroups(m.rows as u32);
			let k = Kernel::Few(m.k, n, sg, half);
			return self.d(k, p, m.rows / (4 * sg as usize), 1);
		}
		let t = tile(n);
		self.d(
			Kernel::Mul(m.k, t, half),
			p,
			m.rows / (4 * rows_at_once(t)),
			n.div_ceil(t),
		)
	}

	/// The same with int8 weights.
	fn small(&self, m: &Mat, y: u64, n: usize) -> Disp<'_> {
		let a = [m.w, m.s, self.w.act.addr, self.w.ts.addr, y];
		let p = push(&a, &[m.rows as u32]);
		match n <= FEW {
			true => self.d(Kernel::SmallFew(n), p, m.rows / 4, 1),
			false => self.d(Kernel::Small, p, m.rows / 16, n.div_ceil(16)),
		}
	}

	/// The input of a matrix, transformed and rounded, to `w.act`.
	fn act(&self, (k, pre): (usize, u32), a: [u64; 3], n: usize) -> Disp<'_> {
		self.act_to((k, pre), a, self.acts(), n)
	}

	fn act_to(&self, (k, pre): (usize, u32), x: [u64; 3], to: At, n: usize) -> Disp<'_> {
		let p = push(&[x[0], x[1], x[2], 0, to[1], 0, to[0]], &[]);
		self.d(Kernel::Act(k, pre), p, 1, n)
	}

	/// `x += y`, rows of the hidden size.
	fn add(&self, x: u64, y: u64, n: usize) -> Disp<'_> {
		self.d(Kernel::Add, push(&[x, y], &[]), self.dm.w / 1024, n)
	}

	/// `y` = the rows `x` normalized, times `w`.
	fn norm(&self, x: u64, w: u64, y: u64, n: usize) -> Disp<'_> {
		self.d(Kernel::Norm, push(&[x, w, y], &[]), 1, n)
	}

	/// `x` = the f16 rows `e`.
	fn embed_to(&self, x: u64, e: u64, n: usize) -> Disp<'_> {
		self.d(Kernel::Embed, push(&[x, e], &[]), self.dm.w / 1024, n)
	}

	/// `s` with every sum that the next step normalizes in that step.
	pub fn fused<'a>(&'a self, s: Steps<'a>) -> Steps<'a> {
		let (is, w) = (
			|d: &Disp, k: Kernel| std::ptr::eq(d.pipe, &self.pipes[&k]),
			self.dm.w,
		);
		let mut out: Steps = Vec::with_capacity(s.len());
		for mut step in s {
			let last = out.last().map(|l| &l.1[..]);
			if let (Some([a]), [n]) = (last, &mut step.1[..]) {
				let same = a.push[..2] == n.push[..2] && a.grid[1] == n.grid[1];
				if is(a, Kernel::Add) && is(n, Kernel::Act(w, NORM)) && same {
					n.push[2..4].copy_from_slice(&a.push[2..4]);
					n.pipe = &self.pipes[&Kernel::Act(w, ADD_NORM)];
					out.pop();
				}
			}
			out.push(step);
		}
		out
	}

	/// The residual from `tokens`.
	pub fn embed(&self, n: usize) -> Steps<'_> {
		let d = self.embed_to(self.x.addr, self.tokens.addr, n);
		vec![("embed", vec![d])]
	}

	/// Layer `l` over the rows of `c`, in place.
	pub fn layer(&self, l: usize, c: Call) -> Steps<'_> {
		self.layer_on(l, self.x.addr, c)
	}

	/// The same over the rows `x`.
	fn layer_on(&self, l: usize, x: u64, c: Call) -> Steps<'_> {
		let (n, w, at, wd) = (c.n, &self.w, &self.layers[l], self.dm.w);
		assert!(n > 0 && n <= CHUNK, "{n} positions");
		assert!(!c.undo || n <= FEW, "{n} positions to take back");
		let side = w.side.addr;
		let mut s: Steps = vec![("norm", vec![self.act((wd, NORM), [x, 0, at.norm], n)])];
		let o = match &at.mixer {
			Mixer::Delta(m) => {
				s.extend(self.recurrence(m, c));
				&m.o
			}
			Mixer::Attn(m) => {
				s.extend(self.attention(m, l, c));
				&m.o
			}
		};
		s.push(("out", vec![self.mul(o, side, n, false)]));
		s.push(("add", vec![self.add(x, side, n)]));
		s.push(("norm", vec![self.act((wd, NORM), [x, 0, at.ff_norm], n)]));
		s.extend(self.feed_forward([&at.gate, &at.up, &at.down], n));
		s.push(("add", vec![self.add(x, side, n)]));
		s
	}

	/// The feed-forward part (gate, up, down) from its input in `w.act` to its result in `w.side`.
	fn feed_forward(&self, [gate, up, down]: [&Mat; 3], n: usize) -> Steps<'_> {
		let w = &self.w;
		let (big, side, heads) = (w.big.addr, w.side.addr, w.heads.addr);
		let mut s: Steps = Vec::new();
		let both = [(gate, big), (up, side)];
		let both = both.map(|(m, y)| self.mul(m, y, n, true));
		s.push(("gate, up", both.into()));
		let p = push(&[big, side, heads, w.most.addr], &[]);
		s.push(("glu", vec![self.d(Kernel::Glu, p, self.dm.ff / HAD, n)]));
		let p = push(&[heads, w.most.addr, w.act.addr, w.ts.addr], &[]);
		s.push(("glu", vec![self.d(Kernel::Quant, p, self.dm.ff / HAD, n)]));
		s.push(("down", vec![self.mul(down, side, n, false)]));
		s
	}

	/// A delta-net from its input in `w.act` to that of its output matrix there.
	fn recurrence(&self, m: &Delta, c: Call) -> Steps<'_> {
		let (n, w, u) = (c.n, &self.w, &m.undo);
		let [big, heads, rate, st0, hist0] = match c.undo {
			true => [u.big, u.heads, u.rate, u.st, u.hist].map(|b| b.addr),
			false => [w.big.addr, w.heads.addr, w.rate.addr, 0, 0],
		};
		let (side, a, b, out) = (w.side.addr, w.a.addr, w.b.addr, w.out.addr);
		let conv = push(&[big, m.hist.addr, m.conv, heads], &[]);
		let rates = push(&[a, b, m.bias, m.coef, rate], &[]);
		vec![
			(
				"project",
				vec![
					self.mul(&m.qkv, big, n, false),
					self.mul(&m.z, side, n, false),
					self.small(&m.a, a, n),
					self.small(&m.b, b, n),
				],
			),
			(
				"conv",
				vec![
					self.d(Kernel::Conv, conv, self.dm.nqkv() / (8 * D), n),
					self.d(Kernel::Rate, rates, 1, n),
				],
			),
			(
				"recur",
				vec![
					self.recur([m.st.addr, heads, rate, out, st0], n, false),
					self.hist([big, m.hist.addr, hist0], n, false),
				],
			),
			(
				"gated",
				vec![self.act((self.dm.wo(), DELTA), [out, side, m.norm], n)],
			),
		]
	}

	/// The recurrence from `st` on, over `n` rows. `kept`: where the state before goes, or with `back`
	/// where the rows start from.
	fn recur(&self, a: [u64; 5], n: usize, back: bool) -> Disp<'_> {
		let p = push(&a, &[n as u32, back as u32]);
		self.d(Kernel::Recur, p, 32 * self.dm.h, 1)
	}

	/// The last rows of the projections `x` to `h`; `kept`, `back` likewise.
	fn hist(&self, a: [u64; 3], n: usize, back: bool) -> Disp<'_> {
		let p = push(&a, &[n as u32, back as u32]);
		self.d(Kernel::Hist, p, self.dm.nqkv() / 2048, 1)
	}

	/// After a call with [`Call::undo`]: the state as if it had had only its first `n` positions. Keys
	/// and values need nothing: what is behind the sequence's end is written again before it is read.
	pub fn undo(&self, n: usize) -> Steps<'_> {
		assert!(n > 0 && n < FEW, "{n} positions");
		let mut s = Vec::new();
		for l in &self.layers {
			if let Mixer::Delta(m) = &l.mixer {
				let u = &m.undo;
				let a = [m.st.addr, u.heads.addr, u.rate.addr, 0, u.st.addr];
				s.push(self.recur(a, n, true));
				s.push(self.hist([u.big.addr, m.hist.addr, u.hist.addr], n, true));
			}
		}
		vec![("undo", s)]
	}

	/// The projections of layer `l` from its input in `w.act`, and their heads: queries to `w.heads`,
	/// keys and values to where they stay. `keys`: those two alone.
	fn heads(&self, m: &Attn, l: usize, c: Call, keys: bool) -> Steps<'_> {
		let (w, n) = (&self.w, c.n);
		let pos = self.pos.addr + 4 * c.slot as u64;
		let (big, k) = (w.big.addr, w.side.addr);
		let v = k + ((CHUNK + TILE) * self.dm.kv() * 4) as u64;
		let [lo, hi] = self.rope.map(|b| b.addr);
		let heads = w.heads.addr;
		let [own, also] = self.own(l);
		let a = [big, k, v, m.q_norm, m.k_norm, lo, hi, heads, own, also, pos];
		let mut all = vec![self.mul(&m.k, k, n, false), self.mul(&m.v, v, n, false)];
		if !keys {
			all.insert(0, self.mul(&m.q, big, n, false));
		}
		// (without queries those heads are of no use to anybody)
		let d = self.d(
			Kernel::Heads,
			push(&a, &[]),
			self.dm.hq + 2 * self.dm.hkv,
			n,
		);
		vec![("project", all), ("heads", vec![d])]
	}

	/// The attention of layer `l` from its input in `w.act` to that of its output matrix there.
	fn attention(&self, m: &Attn, l: usize, c: Call) -> Steps<'_> {
		let (w, n) = (&self.w, c.n);
		let (big, out) = (w.big.addr, w.out.addr);
		let mut s = self.heads(m, l, c, false);
		s.extend(self.over_pages(l, c));
		s.push((
			"gated",
			vec![self.act((self.dm.wo(), GATED), [out, big, 0], n)],
		));
		s
	}

	/// The logits `[vocab]` f32 of rows `at..at + n` of the residual, up to [`FEW`], at the address `y`
	/// in host memory.
	pub fn logits(&self, at: usize, n: usize, y: u64) -> Steps<'_> {
		assert!(n > 0 && n <= FEW && at + n <= CHUNK, "rows {at}+{n}");
		self.logits_of(self.x.addr + (at * self.dm.w * 4) as u64, self.norm, n, y)
	}

	/// Those of the rows `x`, whose final norm is `norm`.
	fn logits_of(&self, x: u64, norm: u64, n: usize, y: u64) -> Steps<'_> {
		let to = self.w.logits.addr;
		let words = n * self.head.rows / 4;
		vec![
			("norm", vec![self.act((self.dm.w, NORM), [x, 0, norm], n)]),
			("head", vec![self.mul(&self.head, to, n, false)]),
			("copy", vec![self.copy(to, y, words)]),
		]
	}

	/// `words` of 16 bytes from `from` to `to`.
	fn copy(&self, from: u64, to: u64, words: usize) -> Disp<'_> {
		let p = push(&[from, to], &[words as u32]);
		self.d(Kernel::Copy, p, words.div_ceil(256), 1)
	}
}

impl Kept for Layers {
	fn card(&self) -> &Card {
		&self.card
	}

	/// With the MTP layer the last position's row, which that has not had, and the drafter's keys and
	/// values.
	fn fixed(&self, row: usize) -> Vec<Place> {
		let of = |l: &Layer| match &l.mixer {
			Mixer::Delta(m) => vec![(m.st, 0, m.st.size), (m.hist, 0, m.hist.size)],
			Mixer::Attn(_) => Vec::new(),
		};
		let mut v: Vec<Place> = self.layers.iter().flat_map(of).collect();
		if self.mtp.is_some() {
			let n = (self.dm.w * 4) as u64;
			v.push((self.x, row as u64 * n, n));
		}
		v.extend(self.dflash.iter().map(|d| (d.kv, 0, d.kv.size)));
		v
	}

	fn chunk(&self, seg: usize, n: usize) -> Vec<Place> {
		self.places(seg, n)
	}
}

impl Drop for Layers {
	fn drop(&mut self) {
		self.free_keys();
		for b in self.bufs.drain(..) {
			self.card.free(b);
		}
		for (_, p) in self.pipes.drain() {
			self.card.drop_pipe(p);
		}
	}
}
