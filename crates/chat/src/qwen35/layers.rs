//! The layers on the card. A call is up to [`CHUNK`] positions; the layers' state (the recurrence,
//! the rows before for the convolutions, keys and values) goes on from call to call.
//!
//! The matrices are in the trellis code and stay so: the kernels decode what they multiply. Their
//! inputs are int8 with a scale per row in calls of any size, so the sums are integers, and only the
//! attention of up to [`Sizes::few`] positions has kernels that round otherwise than a piece's.
//!
//! Loyal-6GB's are ternary (`tn_code.glsl`), and its output head Q3_K (`q3_code.glsl`), whose input
//! is not in the transform's basis.
//!
//! Keys and values are int8, in pages that are in VRAM or in RAM (`pages`).
//!
//! Muse-Glimmer's layers are in `muse`.
//!
//! A call of a few positions can be taken back in part ([`Call::undo`], [`Layers::undo`]), for drafts
//! that turn out wrong. They come from the MTP layer (`mtp`) or from the DFlash2 drafter (`dflash`).

mod dflash;
mod mtp;
mod muse;
mod pages;
mod tree;

pub use dflash::{PEAK, TOPS, WINDOW};
use pages::Pages;
pub use pages::{page, AHEAD, BATCHES, PG};
pub use tree::Stays;

use std::collections::HashMap;
use std::ops::Range;

use cardbuild::flash::mrope::{mrope, Img};
use cardbuild::la::block;
use cardbuild::qwen35::looped;
use cardbuild::qwen4::trellis;
use cardbuild::refm::{D, DA};
use offload::card::{Buf, Card, Disp, Mem, Pipe};

use super::loyal::{q3_bytes, Q3, TERNARY};
use super::sizes::Sizes;
use super::weights::Files;
use crate::engine::drafts::FREQUENT;
use crate::layers::{
	act_spec, addr, push, rope, spv, Pool, COORDS, FEW, GATED, PLAIN, RECUR_BLOCK, ROPE, RUN,
	SLOTS, SPLIT,
};
use crate::state::{Kept, Place, Round, SEG};
use crate::weights::Dense;

/// Positions of a call at most.
pub const CHUNK: usize = 1024;
/// Positions a matrix kernel computes at once at most: it writes that many rows.
const TILE: usize = 128;
/// Blocks of the transform of a ternary matrix' input.
const HAD: usize = 1024;

/// Those of the feed-forward part's, of `ff` values.
fn blocks(ff: usize, ternary: bool) -> usize {
	match ternary {
		true => HAD,
		false => block(ff),
	}
}
/// `pl_mid.glsl`'s constants for a feed-forward part of `ff` values: K, the transform's blocks, those of a
/// subgroup, as few as a workgroup of the most invocations allows, and its invocations.
fn mid_spec(ff: usize) -> [u32; 4] {
	const MOST: usize = 1024;
	let b = block(ff);
	let all = ff / b;
	let fits = |n: &usize| all.is_multiple_of(*n) && all / n * 32 <= MOST;
	let n = (1..=all).find(fits).unwrap_or(all);
	[ff, b, n, all / n * 32].map(|v| v as u32)
}
/// `act.glsl`'s PRE with NORM: the layers' norms, the delta-net's gated one.
const NORM: u32 = 9;
const DELTA: u32 = 10;
const ADD_NORM: u32 = 11;

/// How a matrix' weights are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Code {
	/// the trellis code (or int8, for [`Layers::small`]), a scale per row
	Trellis,
	/// `tn_code.glsl`, a scale per row and 256 columns
	Ternary,
	/// `q3_code.glsl`, the scales between the weights
	Q3,
}

/// A matrix in VRAM and its scales.
#[derive(Clone, Copy)]
struct Mat {
	w: u64,
	s: u64,
	rows: usize,
	k: usize,
	code: Code,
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
/// computed from, `[few]` rows each.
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
	/// Muse-Glimmer's
	Muse(muse::Attn),
}

struct Layer {
	norm: u64,
	mixer: Mixer,
	ff_norm: u64,
	/// norms of what the mixer and the feed-forward part add to the residual, if there are any
	post: Option<[u64; 2]>,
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
	/// embeddings as they are, where [`Kernel::Embed`] normalizes them
	Raw,
	/// width, positions at once
	Mul(usize, usize),
	/// gate and up of a feed-forward part, and the SwiGLU of their results: the same two
	Glued(usize, usize),
	/// width, positions, subgroups of a workgroup and rows of each ([`shared_out`]), whether the results are
	/// f16
	Few(usize, usize, [usize; 2], bool),
	/// width and whether the results are f16: up to [`MOST_FEW`] positions, where `Few` has none
	Some(usize, bool),
	/// int8 weights; the same for so many positions, up to [`FEW`] or [`MOST_FEW`]
	Small,
	SmallFew(usize),
	Conv,
	Hist,
	Rate,
	Recur,
	/// for a piece: `crate::layers`' kernels of the same names
	ConvBig,
	RecurInv,
	RecurBig,
	/// `Rate` and `Recur` in one, for a few positions
	RecurFew,
	/// the same for a call that is a tree, and `Hist` and `Recur` for the path that stays of one
	/// (of the recurrence with so many places for states that several rows follow)
	ConvTree,
	RecurTree(usize),
	HistPath,
	RecurPath,
	Heads,
	/// the same with the queries int8, for [`Kernel::Att`]
	HeadsPiece,
	Att,
	/// the two steps of a few queries' attention
	AttFew,
	AttSum,
	/// in a call that is a tree: the first one for the keys next to the call's rows, and the second
	AttTree,
	AttSumTree,
	Page,
	Store,
	Glu,
	Quant,
	/// both in one, behind [`Kernel::Glued`]
	Mid,
	/// before a layer that runs more than once; whether it is the first time
	Enter(bool),
	/// `Act`, `Mul`, `Few` and `Quant` for ternary matrices, `Few` always for [`FEW`] or [`MOST_FEW`] positions
	TnAct(usize, u32),
	TnMul(usize, usize, bool),
	TnFew(usize, usize, bool),
	TnQuant,
	/// the input of a Q3_K output head, and the head for so many positions, up to [`FEW`]
	Q3Norm,
	Q3Few(usize),
	Copy,
	/// Muse-Glimmer's own: `Add` with a norm; `Heads`, and whether they are rotated; `Att`,
	/// `AttFew` and `AttSum` for a window; `Copy` of logits, whose size is limited
	AddNormed,
	MuseHeads(bool),
	Window,
	WindowFew,
	WindowSum,
	Capped,
	/// behind a call that was a tree: the kept rows' keys and values to their places, the model's and the
	/// drafter's
	Move,
	MoveRing,
	/// the drafter's
	Peaks,
	Tops,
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
	/// keep what [`Layers::undo`] needs, of up to [`Sizes::few`] positions
	pub undo: bool,
	/// the page it writes has its second place, and the others in RAM come ahead if there is a ring for
	/// them, as [`Layers::open`] allows
	pub ahead: bool,
	/// not 0: the rows are a tree, for which some kernels are others ([`Layers::forks`])
	pub fork: usize,
}

/// Where a matrix' input is: int8 rows, their scales.
type At = [u64; 2];

/// Rows of a call, of the widths of [`Sizes`]:
struct Work {
	/// `[nqkv]` or `[2 wo]` f32: the widest projection; `[ff]` f16
	big: Buf,
	/// `[ff]` f16 or `[wo]` f32: the second one, later an output matrix' result
	side: Buf,
	/// `[nqkv]` f32: what the recurrence or the attention reads
	heads: u64,
	/// `[ff]` f16: the SwiGLU
	glu: u64,
	/// `[wo]` f32: the mixer's result
	out: Buf,
	/// `[ff]` int8 and a scale: what a matrix multiplies with
	act: Buf,
	ts: Buf,
	/// `[ff / 256][CHUNK + TILE]` i32: the sums of 256 values of `act` each, for ternary matrices
	sums: Buf,
	/// the SwiGLU's largest magnitudes by block
	most: Buf,
	a: Buf,
	b: Buf,
	rate: Buf,
	/// `recur_inv.glsl`'s blocks of positions
	blocks: Buf,
	/// `[few][vocab]`, copied to host memory in whole lines
	logits: Buf,
}

pub struct Layers {
	card: Card,
	/// the model's sizes
	pub dm: Sizes,
	/// the MTP layer last, if it is used
	layers: Vec<Layer>,
	norm: u64,
	head: Mat,
	entry: Option<Entry>,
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
	/// how the rows of a call follow each other, if it may be a tree ([`Layers::shape`])
	tree: Option<Buf>,
	keys: Option<Pages>,
	/// the images of the sequence, if their positions go by their rows and columns ([`Sizes::by_grid`]); to
	/// be there before [`Layers::set_pos`]
	pub images: Vec<Img>,
	bufs: Vec<Buf>,
}

/// What the residual is made of before the layers that run more than once (`pl_loop.glsl`).
struct Entry {
	visits: looped::Visits,
	projection: Mat,
	scale: u64,
	decay: u64,
	eps: f32,
	/// the random rows, one a position
	first: u64,
	/// `[CHUNK][w]` f32: what was written before the first visit
	write: Buf,
}

impl Entry {
	fn new((f, v): &(Dense, looped::Visits), w: usize, p: &mut Pool) -> Result<Entry, String> {
		let n = looped::POSITIONS;
		Ok(Entry {
			visits: v.clone(),
			projection: mat(f, "projection", w, w)?,
			scale: addr(f, "scale", "F32", &[w])?,
			decay: addr(f, "decay", "F32", &[w])?,
			eps: v.eps,
			first: addr(f, "initial", "F16", &[n, w])?,
			write: p.vram((CHUNK + TILE) * w * 4)?,
		})
	}
}

fn mat(f: &Dense, name: &str, rows: usize, k: usize) -> Result<Mat, String> {
	let scale = format!("{name}.scale");
	let (w, s, code) = match f.tensor(name)?.dtype.as_str() {
		TERNARY => (
			addr(f, name, TERNARY, &[rows, k])?,
			addr(f, &scale, "F16", &[k / 256, rows])?,
			Code::Ternary,
		),
		Q3 => (addr(f, name, Q3, &[rows, k])?, 0, Code::Q3),
		_ if !rows.is_multiple_of(16 * trellis::span(k)) => {
			return Err(format!("{name}: {rows} rows do not fill their chains"))
		}
		_ => (
			addr(f, name, "U8", &[rows, k / 2])?,
			addr(f, &scale, "F32", &[rows])?,
			Code::Trellis,
		),
	};
	Ok(Mat {
		w,
		s,
		rows,
		k,
		code,
	})
}

impl Layer {
	fn new(f: &super::weights::Layer, dm: &Sizes, l: usize, p: &mut Pool) -> Result<Layer, String> {
		let attn = l == dm.nl || dm.is_attn(l);
		let (w, ff, h, nq, wo, kv) = (dm.w, dm.ff, dm.h, dm.nqkv(), dm.wo(), dm.kv());
		let d = &f.file;
		let v = |n: &str, shape: &[usize]| addr(d, n, "F32", shape);
		let small = match &f.small {
			Some([a, b]) => Some([a.addr, b.addr]),
			None if attn || f.fine.is_some() => None,
			// (made with the columns in the order of the activations)
			None => Some([
				addr(d, "delta.a", "I8", &[h, w])?,
				addr(d, "delta.b", "I8", &[h, w])?,
			]),
		};
		let mixer = match small {
			_ if f.fine.is_some() => Mixer::Muse(muse::Attn::new(f, dm)?),
			_ if attn => Mixer::Attn(Attn {
				q: mat(d, "attn.q", 2 * dm.hq * DA, w)?,
				k: mat(d, "attn.k", kv, w)?,
				v: mat(d, "attn.v", kv, w)?,
				o: mat(d, "attn.o", w, wo)?,
				q_norm: v("attn.q_norm", &[DA])?,
				k_norm: v("attn.k_norm", &[DA])?,
			}),
			Some([a, b]) => {
				let small = |w8: u64, s: &str| -> Result<Mat, String> {
					Ok(Mat {
						w: w8,
						s: v(s, &[h])?,
						rows: h,
						k: w,
						code: Code::Trellis,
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
						big: p.vram(dm.few * nq * 4)?,
						heads: p.vram(dm.few * nq * 4)?,
						rate: p.vram(dm.few * h * 8)?,
					},
				})
			}
			None => return Err(format!("layer {l}: a delta-net without its small matrices")),
		};
		Ok(Layer {
			norm: v("mixer_norm", &[w])?,
			mixer,
			ff_norm: v("mlp_norm", &[w])?,
			post: match dm.window {
				Some(_) => Some([v("mixer_post_norm", &[w])?, v("mlp_post_norm", &[w])?]),
				None => None,
			},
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
fn dims(d: &Sizes, w: usize) -> [(u32, u32); 8] {
	let [rank, ne, topk, fe] = UNREAD;
	let v = [w / 4, w, rank, d.h, d.hq, ne, topk, fe];
	std::array::from_fn(|i| (16 + i as u32, v[i] as u32))
}

/// The kernels for ternary matrices and a Q3_K head.
fn ternary_pipes(card: &Card, d: &Sizes, all: &mut Pipes) -> Result<(), String> {
	use Kernel::*;
	let mut add = |k: Kernel, spv: &[u8], spec: &[u32], w: usize| -> Result<(), String> {
		all.insert(k, card.pipe_with(spv, spec, &dims(d, w))?);
		Ok(())
	};
	let (wd, ffd, wo, xs) = (d.w, d.ff, d.wo(), (CHUNK + TILE) as u32);
	for (pre, k) in [(NORM, wd), (ADD_NORM, wd), (DELTA, wo), (GATED, wo)] {
		let mut s = act_spec(k, pre, 0).to_vec();
		s[5] = HAD as u32;
		s.push(xs);
		add(TnAct(k, pre), spv!("act_t"), &s, wd)?;
	}
	add(TnQuant, spv!("pl_quant_t"), &[ffd as u32, xs], wd)?;
	for (k, half) in [(wd, false), (wd, true), (wo, false), (ffd, false)] {
		let (k32, h) = (k as u32, half as u32);
		for np in [FEW, MOST_FEW] {
			let few = [
				32 * TN_SG as u32,
				k32,
				tn_few(k, np, half) as u32,
				h,
				xs,
				np as u32,
			];
			add(TnFew(k, np, half), spv!("tn_gemv"), &few, wd)?;
		}
		for bt in [1, 2, 4] {
			let s = [32 * TN_SG as u32, k32, TN_MUL as u32, bt, h, xs];
			add(TnMul(k, 16 * bt as usize, half), spv!("tn_gemm"), &s, wd)?;
		}
	}
	let w = wd as u32;
	add(Q3Norm, spv!("q3_norm"), &[w / 8], wd)?;
	for np in 1..=FEW {
		add(
			Q3Few(np),
			spv!("q3_gemv"),
			&[32 * Q3_SG as u32, w, np as u32],
			wd,
		)?;
	}
	Ok(())
}

/// Tiles of 16 rows of a subgroup for a piece, whose workgroups take [`TN_TILE`] positions at most: with more
/// of either the sums do not fit the registers. [`TN_SG`]: subgroups of a workgroup, which share the columns for a
/// few positions, so the same number for any of them. [`Q3_SG`]: those of the Q3_K head, 32 rows each.
const TN_MUL: usize = 2;
const TN_SG: usize = 4;
const TN_TILE: usize = 64;
const Q3_SG: usize = 4;

/// Tiles of 16 rows of a workgroup for up to `np` positions and rows of `k`. Every workgroup loads all their
/// activations, for 16 positions five times the bytes of the weights of one tile; but there have to be enough
/// workgroups for the whole card, of which gate and up, whose results are f16, have more than that, and matrices with
/// long rows fewer.
fn tn_few(k: usize, np: usize, half: bool) -> usize {
	match k > 8192 {
		true => 1,
		false => np / FEW * (1 + half as usize),
	}
}

/// Kernels by what they do.
type Pipes = HashMap<Kernel, Pipe>;

/// The products with matrices in the trellis code of these widths; whether the results are f16, and
/// whether there are products for more than [`Sizes::few`] positions too.
fn products(
	card: &Card,
	d: &Sizes,
	widths: &[(usize, bool, bool)],
	all: &mut Pipes,
) -> Result<(), String> {
	use std::collections::hash_map::Entry::Vacant;
	let mut add = |k: Kernel, spv: &[u8], spec: &[u32]| -> Result<(), String> {
		// (two of the widths may be the same)
		if let Vacant(e) = all.entry(k) {
			e.insert(card.pipe_with(spv, spec, &dims(d, d.w))?);
		}
		Ok(())
	};
	for &(k, half, many) in widths {
		let (k32, h) = (k as u32, half as u32);
		for bt in [1, 2, 4, 8].into_iter().filter(|_| many) {
			let at_once = 16 * bt as usize;
			let spec = [k32, bt, rows_at_once(at_once) as u32 / 16];
			// (only gate's and up's results are f16)
			match half {
				true => add(Kernel::Glued(k, at_once), spv!("pl_gemm_glu"), &spec)?,
				false => add(Kernel::Mul(k, at_once), spv!("pl_gemm"), &spec)?,
			}
		}
		for np in 1..=d.few.min(FEW) {
			for [sg, r] in SHARES.into_iter().filter(|s| shares(np).contains(s)) {
				let spec = [32 * sg as u32, k32, np as u32, h, r as u32];
				add(Kernel::Few(k, np, [sg, r], half), spv!("pl_gemv"), &spec)?;
			}
		}
		if d.few > FEW {
			let spec = [k32, MOST_FEW as u32 / 8, h];
			add(Kernel::Some(k, half), spv!("pl_gemm16"), &spec)?;
		}
	}
	Ok(())
}

/// All others; `coded`: those for matrices in the trellis code too.
fn pipes(card: &Card, d: &Sizes, coded: bool) -> Result<Pipes, String> {
	use Kernel::*;
	let mut all = HashMap::new();
	let mut add = |k: Kernel, spv: &[u8], spec: &[u32], w: usize| -> Result<(), String> {
		// (two of the widths may be the same)
		if let std::collections::hash_map::Entry::Vacant(e) = all.entry(k) {
			e.insert(card.pipe_with(spv, spec, &dims(d, w))?);
		}
		Ok(())
	};
	let (wd, ffd, nq, wo) = (d.w, d.ff, d.nqkv(), d.wo());
	let hk = [d.hkv as u32];
	let (keys, many) = (pages::keys(d) as u32, pages::many(d) as u32);
	let few = [hk[0], 0, keys, many, 0, d.few as u32];
	let (b, w) = (blocks(ffd, !coded) as u32, wd as u32);
	let (glu, quant, mid) = ([ffd as u32, b, b / 4], [ffd as u32, 0, b], mid_spec(ffd));
	for (k, s, spec) in [
		(Embed, spv!("pl_emb"), &[][..]),
		(Add, spv!("pl_add"), &[]),
		(Conv, spv!("conv"), &[]),
		(Rate, spv!("rate"), &[d.h.next_multiple_of(32) as u32]),
		(Recur, spv!("recur"), &[]),
		(ConvBig, spv!("conv_big"), &[]),
		(RecurInv, spv!("recur_inv"), &[]),
		(RecurBig, spv!("recur_big"), &[]),
		(RecurFew, spv!("pl_recur"), &[]),
		(ConvTree, spv!("conv_t"), &[]),
		(RecurTree(1), spv!("pl_recur_t"), &[1]),
		(RecurTree(2), spv!("pl_recur_t"), &[2]),
		(RecurTree(3), spv!("pl_recur_t"), &[3]),
		(RecurPath, spv!("recur_t"), &[1]),
		(Heads, spv!("pl_heads"), &hk),
		(HeadsPiece, spv!("pl_heads_q"), &hk),
		(Att, spv!("pl_att"), &hk),
		(AttFew, spv!("pl_att1_0"), &few),
		(AttSum, spv!("pl_att1_1"), &few),
		(AttTree, spv!("pl_att1_t0"), &few),
		(AttSumTree, spv!("pl_att1_t1"), &few),
		(Move, spv!("pl_move"), &hk),
		(MoveRing, spv!("mu_dfmove"), &[]),
		(Page, spv!("pl_page"), &hk),
		(Store, spv!("pl_store"), &hk),
		(Glu, spv!("pl_glu"), &glu),
		(Quant, spv!("pl_quant"), &quant),
		(Mid, spv!("pl_mid"), &mid),
		(Copy, spv!("copy"), &[]),
		(Norm, spv!("pl_norm"), &[w / 8]),
		(Small, spv!("gemm"), &[32, w, 1, 1, 1]),
		(Enter(false), spv!("pl_loop"), &[w / 8, 0]),
		(Enter(true), spv!("pl_loop"), &[w / 8, 1]),
	] {
		add(k, s, spec, wd)?;
	}
	// (its rows are the projections')
	add(Hist, spv!("hist"), &[3], nq / 4)?;
	add(HistPath, spv!("hist_t"), &[3], nq / 4)?;
	for n in (1..=FEW).chain([MOST_FEW]) {
		add(SmallFew(n), spv!("pl_small"), &[w / 16, n as u32], wd)?;
	}
	if !coded {
		return Ok(all);
	}
	for (k, s) in [(DfHeads, spv!("df_heads")), (DfAtt, spv!("df_att"))] {
		add(k, s, &dflash::HEADS, wd)?;
	}
	add(DfConv, spv!("df_conv"), &[], wd)?;
	add(Peaks, spv!("peaks"), &[], wd)?;
	add(Tops, spv!("tops"), &[], wd)?;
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
	// (only gate's and up's results are f16; the drafter's output matrix takes few positions only)
	let widths = [
		(wd, false, true),
		(wd, true, true),
		(wo, false, true),
		(ffd, false, true),
		(dflash::WO, false, false),
	];
	products(card, d, &widths, &mut all)?;
	Ok(all)
}

/// Subgroups of a workgroup for a few positions, and rows of each.
const SHARES: [[usize; 2]; 5] = [[8, 4], [4, 4], [2, 4], [1, 4], [1, 2]];
/// Workgroups of such a product at least, if it has the rows, for one or two positions and for more. With
/// fewer some of the card's cores get one more than others, for which all wait; with more the inputs are
/// loaded more often, which counts by positions.
const EVEN: [usize; 2] = [1024, 512];
/// Positions that `pl_gemm16.glsl` computes, whether there are as many or fewer.
const MOST_FEW: usize = 16;

/// Those of [`SHARES`] that `n` positions may take.
fn shares(n: usize) -> &'static [[usize; 2]] {
	match n {
		0..=2 => &SHARES,
		_ => &SHARES[..4],
	}
}

/// Those of [`SHARES`] for a matrix of so many rows and `n` positions.
fn shared_out(rows: usize, n: usize) -> [usize; 2] {
	let (even, shares) = (EVEN[(n > 2) as usize], shares(n));
	let fits = shares.iter().find(|[sg, r]| rows / (sg * r) >= even);
	*fits.unwrap_or(&shares[shares.len() - 1])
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

/// Workgroups of rows that all tiles of positions go over before the next ones, of `groups` with `bytes`
/// of weights each: as many as the card's L2 cache holds beside those of a second product, so that the weights
/// come from VRAM once.
fn run_of(groups: usize, bytes: usize) -> usize {
	const CACHED: usize = 12 << 20;
	let runs = (1..=groups).filter(|r| groups.is_multiple_of(*r));
	let fits = runs.take_while(|r| r * bytes <= CACHED).last();
	// (runs far shorter than that would only wait for each other)
	match fits {
		Some(r) if 4 * r * bytes >= CACHED => r,
		_ => groups,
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
		let turns = if dm.window.is_some() {
			muse::turns
		} else {
			rope
		};
		let near = turns(1);
		let rope = [
			p.get(near.len() * 4 + COORDS * 16, Mem::Bar)?,
			card.upload(&turns(ROPE))?,
		];
		p.bufs.push(rope[1]);
		rope[0].slice::<f32>(near.len()).copy_from_slice(&near);
		// (there may be no delta-nets, but no buffer of 0 bytes)
		let of_delta = |n: usize| (c * n).max(16);
		let block = blocks(ff, f.loyal.is_some()).min(HAD);
		// (Muse-Glimmer's queries, int8 and a scale a head, are behind the projections in `big`, and the SwiGLU
		// takes the place of its gate: the memory is worth more as room for keys)
		let queries = if dm.window.is_some() {
			wo + dm.hq * 4
		} else {
			0
		};
		let big = c
			* (nq * 4)
				.max(wo * 8 + queries)
				.max(ff * 2)
				.max(dflash::CONTEXT);
		let big = p.vram(big)?;
		let (heads, glu) = match dm.window {
			Some(_) => (big.addr + (c * wo * 8) as u64, big.addr),
			None => {
				let b = p.vram(c * (nq * 4).max(ff * 2))?;
				(b.addr, b.addr)
			}
		};
		let work = Work {
			big,
			side: p.vram(c * (ff * 2).max(wo * 4).max(w * 4))?,
			heads,
			glu,
			out: p.vram(c * wo * 4)?,
			act: p.vram(c * ff)?,
			ts: p.vram(2 * c * 4)?,
			sums: p.vram(c * ff / 256 * 4)?,
			most: p.vram(c * ff / block * 4)?,
			a: p.vram(of_delta(h * 4))?,
			b: p.vram(of_delta(h * 4))?,
			rate: p.vram(of_delta(h * 8))?,
			blocks: p.vram(of_delta(h * RECUR_BLOCK / RUN))?,
			logits: p.vram(dm.few * f.vocab * 4)?,
		};
		// (ACE Music has no drafter, and shorter calls)
		let tree = match dm.few > FEW {
			true => Some(p.get(tree::TREE * 4, Mem::Bar)?),
			false => None,
		};
		if let Some(t) = tree {
			t.slice::<u32>(tree::TREE).fill(0);
		}
		let x = p.vram(c * w * 4)?;
		let tokens = p.get(c * w * 2, Mem::HostWc)?;
		let pos = p.get(SLOTS * 4, Mem::Bar)?;
		let mut layers = Vec::with_capacity(dm.nl);
		for (l, &of) in f.visits.iter().enumerate() {
			layers.push(Layer::new(&f.layers[of], &dm, l, &mut p)?);
		}
		let entry = match &f.looped {
			None => None,
			Some(f) => Some(Entry::new(f, w, &mut p)?),
		};
		let mut all = match dm.window {
			Some(n) => muse::pipes(card, &dm, n)?,
			None => pipes(card, &dm, f.loyal.is_none())?,
		};
		if f.loyal.is_some() {
			ternary_pipes(card, &dm, &mut all)?;
		}
		Ok(Layers {
			card: card.clone(),
			dm,
			layers,
			norm: addr(&f.head, "norm", "F32", &[w])?,
			head: mat(&f.head, "lm_head", f.vocab, w)?,
			entry,
			mtp: None,
			dflash: None,
			pipes: all,
			w: work,
			x,
			tokens,
			pos,
			rope,
			tree,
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
		let vocab = f.vocab;
		if let Some(f) = &f.dflash {
			if !self.pipes.contains_key(&Kernel::DfAtt) {
				for (k, p) in pipes(&card, &dm, true)? {
					if let Some(old) = self.pipes.insert(k, p) {
						card.drop_pipe(old);
					}
				}
			}
			self.dflash = Some(dflash::Drafter::new(f, (&dm, vocab), &mut p)?);
		}
		self.bufs.append(&mut p.bufs);
		Ok(())
	}

	/// Back to the start of a sequence, no job running. (Keys and values stay: nobody sees rows that
	/// were not written since.)
	pub fn reset(&self) -> Result<(), String> {
		let z: Vec<Buf> = self.fixed(0).into_iter().map(|p| p.0).collect();
		if z.is_empty() {
			return Ok(());
		}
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
		if m.code != Code::Trellis {
			return self.mul_acts(m, y, n, half);
		}
		let a = [m.w, m.s, x[0], x[1], y];
		let p = push(&a, &[m.rows as u32]);
		if n <= self.dm.few && n > FEW {
			return self.d(Kernel::Some(m.k, half), p, m.rows / 16, 1);
		}
		if n <= self.dm.few {
			let [sg, r] = shared_out(m.rows, n);
			let k = Kernel::Few(m.k, n, [sg, r], half);
			return self.d(k, p, m.rows / (sg * r), 1);
		}
		let t = tile(n);
		let (groups, tiles) = (m.rows / (4 * rows_at_once(t)), n.div_ceil(t));
		let run = match tiles {
			1 => groups,
			_ => run_of(groups, 2 * rows_at_once(t) * m.k),
		};
		debug_assert!(!half, "f16 results of a piece are `glued`'s");
		let mut d = self.d(Kernel::Mul(m.k, t), p, run, tiles);
		d.grid[2] = (groups / run) as u32;
		d
	}

	/// The SwiGLU of the products of `gate` and `up` with the input in `w.act`, a part of it (`glu.glsl`), for
	/// more than a few positions.
	fn glued(&self, gate: &Mat, up: &Mat, y: u64, n: usize) -> Disp<'_> {
		let [x, ts] = self.acts();
		let mut p = push(&[gate.w, gate.s, x, ts, y], &[gate.rows as u32, 0]);
		p.extend(push(&[up.w, up.s], &[]));
		let t = tile(n);
		let (groups, tiles) = (gate.rows / (2 * rows_at_once(t)), n.div_ceil(t));
		let run = match tiles {
			1 => groups,
			_ => run_of(groups, 2 * rows_at_once(t) * gate.k),
		};
		let mut d = self.d(Kernel::Glued(gate.k, t), p, run, tiles);
		d.grid[2] = (groups / run) as u32;
		d
	}

	/// [`Layers::mul`] for the other codes. A ternary matrix writes [`FEW`] rows at least.
	fn mul_acts(&self, m: &Mat, y: u64, n: usize, half: bool) -> Disp<'_> {
		let (w, r) = (&self.w, m.rows as u32);
		if m.code == Code::Q3 {
			let [x, ts] = self.head_acts();
			let p = push(&[m.w, x, ts, y], &[r]);
			let groups = m.rows / (32 * Q3_SG);
			if n <= FEW {
				return self.d(Kernel::Q3Few(n), p, groups, 1);
			}
			// (two times as many, the second time with weights from the cache)
			let run = run_of(groups, q3_bytes(32 * Q3_SG, m.k));
			let mut d = self.d(Kernel::Q3Few(FEW), p, run, 2);
			d.grid[2] = (groups / run) as u32;
			return d;
		}
		let a = [m.w, m.s, w.act.addr, w.sums.addr, w.ts.addr, y];
		let p = push(&a, &[r]);
		if n <= self.dm.few {
			let np = if n > FEW { MOST_FEW } else { FEW };
			let groups = m.rows / (16 * tn_few(m.k, np, half));
			return self.d(Kernel::TnFew(m.k, np, half), p, groups, 1);
		}
		let t = tile(n).min(TN_TILE);
		self.d(
			Kernel::TnMul(m.k, t, half),
			p,
			m.rows / (16 * TN_MUL * TN_SG),
			n.div_ceil(t),
		)
	}

	/// Where the input of a Q3_K head is, behind that of the other matrices of [`Sizes::few`] positions,
	/// which may be computed beside it.
	fn head_acts(&self) -> At {
		[
			self.w.act.addr + (self.dm.few * self.dm.ff) as u64,
			self.w.ts.addr + (4 * CHUNK) as u64,
		]
	}

	/// The same with int8 weights.
	fn small(&self, m: &Mat, y: u64, n: usize) -> Disp<'_> {
		let a = [m.w, m.s, self.w.act.addr, self.w.ts.addr, y];
		let p = push(&a, &[m.rows as u32]);
		if n > self.dm.few {
			return self.d(Kernel::Small, p, m.rows / 16, n.div_ceil(16));
		}
		let np = if n > FEW { MOST_FEW } else { n };
		self.d(Kernel::SmallFew(np), p, m.rows / 4, 1)
	}

	/// The input of a matrix, transformed and rounded, to `w.act`.
	fn act(&self, (k, pre): (usize, u32), a: [u64; 3], n: usize) -> Disp<'_> {
		self.act_to((k, pre), a, self.acts(), n)
	}

	/// The input of the matrix `m` from `a`, as `pre` has it, to `w.act`.
	fn act_for(&self, m: &Mat, pre: u32, a: [u64; 3], n: usize) -> Disp<'_> {
		if m.code != Code::Ternary {
			return self.act((m.k, pre), a, n);
		}
		let w = &self.w;
		let p = [
			a[0],
			a[1],
			a[2],
			w.act.addr,
			w.ts.addr,
			w.sums.addr,
			w.act.addr,
		];
		self.d(Kernel::TnAct(m.k, pre), push(&p, &[]), 1, n)
	}

	fn act_to(&self, (k, pre): (usize, u32), x: [u64; 3], to: At, n: usize) -> Disp<'_> {
		let p = push(&[x[0], x[1], x[2], 0, to[1], 0, to[0]], &[]);
		self.d(Kernel::Act(k, pre), p, 1, n)
	}

	/// `x += y`, rows of the hidden size.
	fn add(&self, x: u64, y: u64, n: usize) -> Disp<'_> {
		self.d(Kernel::Add, push(&[x, y], &[]), self.by_row(), n)
	}

	/// Workgroups that share a row of the hidden size, in the kernels that take a part of it each.
	fn by_row(&self) -> usize {
		match self.dm.w.is_multiple_of(1024) {
			true => self.dm.w / 1024,
			false => self.dm.w / 512,
		}
	}

	/// `y` = the rows `x` normalized, times `w`.
	fn norm(&self, x: u64, w: u64, y: u64, n: usize) -> Disp<'_> {
		self.d(Kernel::Norm, push(&[x, w, y], &[]), 1, n)
	}

	/// `x` = the f16 rows `e`, normalized if the model does that.
	fn embed_to(&self, x: u64, e: u64, n: usize) -> Disp<'_> {
		if self.dm.window.is_some() {
			return self.d(Kernel::Embed, push(&[e, 0, x], &[]), 1, n);
		}
		self.raw_to(x, e, n)
	}

	/// `x` = the f16 rows `e` as they are.
	fn raw_to(&self, x: u64, e: u64, n: usize) -> Disp<'_> {
		let k = match self.dm.window {
			Some(_) => Kernel::Raw,
			None => Kernel::Embed,
		};
		self.d(k, push(&[x, e], &[]), self.by_row(), n)
	}

	/// `s` with every sum that the next step normalizes in that step.
	pub fn fused<'a>(&'a self, s: Steps<'a>) -> Steps<'a> {
		let w = self.dm.w;
		let is = |d: &Disp, k: Kernel| self.pipes.get(&k).is_some_and(|p| std::ptr::eq(d.pipe, p));
		let norms = [
			[Kernel::Act(w, NORM), Kernel::Act(w, ADD_NORM)],
			[Kernel::TnAct(w, NORM), Kernel::TnAct(w, ADD_NORM)],
		];
		let mut out: Steps = Vec::with_capacity(s.len());
		for mut step in s {
			let last = out.last().map(|l| &l.1[..]);
			if let (Some([a]), [n]) = (last, &mut step.1[..]) {
				if is(a, Kernel::AddNormed) && self.add_and_norm(a, n) {
					out.pop();
					out.push(step);
					continue;
				}
				let same = a.push[..2] == n.push[..2] && a.grid[1] == n.grid[1];
				let both = norms.iter().find(|k| is(n, k[0])).map(|k| k[1]);
				if let (true, Some(both)) = (is(a, Kernel::Add) && same, both) {
					n.push[2..4].copy_from_slice(&a.push[2..4]);
					n.pipe = &self.pipes[&both];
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

	/// What is before layer `l` over `n` rows, whose first position is in slot 0: the first of those
	/// that run more than once start from a residual made anew.
	pub fn enter(&self, l: usize, n: usize) -> Steps<'_> {
		let Some((e, first)) = self
			.entry
			.as_ref()
			.and_then(|e| Some((e, e.visits.entry(l)?)))
		else {
			return Vec::new();
		};
		let (w, m) = (&self.w, &e.projection);
		let a = [
			self.x.addr,
			e.write.addr,
			e.decay,
			w.side.addr,
			e.scale,
			e.first,
			self.pos.addr,
		];
		let d = self.d(Kernel::Enter(first), push(&a, &[e.eps.to_bits()]), 1, n);
		let mut s: Steps = Vec::new();
		if first {
			s.push((
				"enter",
				vec![self.act((m.k, PLAIN), [self.x.addr, 0, 0], n)],
			));
			s.push(("enter", vec![self.mul(m, w.side.addr, n, false)]));
		}
		s.push(("enter", vec![d]));
		s
	}

	/// Layer `l` over the rows of `c`, in place.
	pub fn layer(&self, l: usize, c: Call) -> Steps<'_> {
		self.layer_on(l, self.x.addr, c)
	}

	/// The same over the rows `x`.
	fn layer_on(&self, l: usize, x: u64, c: Call) -> Steps<'_> {
		let (n, w, at) = (c.n, &self.w, &self.layers[l]);
		assert!(n > 0 && n <= CHUNK, "{n} positions");
		assert!(!c.undo || n <= self.dm.few, "{n} positions to take back");
		let side = w.side.addr;
		let first = match &at.mixer {
			Mixer::Delta(m) => &m.qkv,
			Mixer::Attn(m) => &m.q,
			Mixer::Muse(m) => &m.q,
		};
		let norm = |m: &Mat, w: u64| ("norm", vec![self.act_for(m, NORM, [x, 0, w], n)]);
		let mut s: Steps = vec![norm(first, at.norm)];
		let o = match &at.mixer {
			Mixer::Delta(m) => {
				s.extend(self.recurrence(m, c));
				&m.o
			}
			Mixer::Attn(m) => {
				s.extend(self.attention(m, l, c));
				&m.o
			}
			Mixer::Muse(m) => {
				s.extend(self.muse_attention(m, l, c));
				&m.o
			}
		};
		let add = |i: usize| match at.post {
			Some(p) => self.add_normed(x, side, p[i], n),
			None => self.add(x, side, n),
		};
		s.push(("out", vec![self.mul(o, side, n, false)]));
		s.push(("add", vec![add(0)]));
		s.push(norm(&at.gate, at.ff_norm));
		s.extend(self.feed_forward([&at.gate, &at.up, &at.down], n));
		s.push(("add", vec![add(1)]));
		s
	}

	/// The feed-forward part (gate, up, down) from its input in `w.act` to its result in `w.side`.
	fn feed_forward(&self, [gate, up, down]: [&Mat; 3], n: usize) -> Steps<'_> {
		let w = &self.w;
		let (big, side, glu) = (w.big.addr, w.side.addr, w.glu);
		let mut s: Steps = Vec::new();
		if down.code != Code::Ternary && n > self.dm.few {
			s.push(("gate, up", vec![self.glued(gate, up, big, n)]));
			let p = push(&[big, w.act.addr, w.ts.addr], &[]);
			s.push(("glu", vec![self.d(Kernel::Mid, p, 1, n)]));
			s.push(("down", vec![self.mul(down, side, n, false)]));
			return s;
		}
		let both = [(gate, big), (up, side)];
		let both = both.map(|(m, y)| self.mul(m, y, n, true));
		s.push(("gate, up", both.into()));
		let p = push(&[big, side, glu, w.most.addr], &[]);
		let b = blocks(self.dm.ff, down.code == Code::Ternary);
		s.push(("glu", vec![self.d(Kernel::Glu, p, self.dm.ff / b, n)]));
		let a = [glu, w.most.addr, w.act.addr, w.ts.addr, w.sums.addr];
		let (k, a) = match down.code {
			Code::Ternary => (Kernel::TnQuant, &a[..]),
			_ => (Kernel::Quant, &a[..4]),
		};
		let groups = self.dm.ff / b.min(1024);
		s.push(("glu", vec![self.d(k, push(a, &[]), groups, n)]));
		s.push(("down", vec![self.mul(down, side, n, false)]));
		s
	}

	/// A delta-net from its input in `w.act` to that of its output matrix there.
	fn recurrence(&self, m: &Delta, c: Call) -> Steps<'_> {
		let (n, w, u) = (c.n, &self.w, &m.undo);
		let [big, heads, rate, st0, hist0] = match c.undo {
			true => [u.big, u.heads, u.rate, u.st, u.hist].map(|b| b.addr),
			false => [w.big.addr, w.heads, w.rate.addr, 0, 0],
		};
		let (side, a, b, out) = (w.side.addr, w.a.addr, w.b.addr, w.out.addr);
		let mut conv = push(&[big, m.hist.addr, m.conv, heads], &[]);
		let rates = push(&[a, b, m.bias, m.coef, rate], &[]);
		let hist = self.hist([big, m.hist.addr, hist0], n, false);
		let groups = self.dm.nqkv() / (8 * D);
		let project = vec![
			self.mul(&m.qkv, big, n, false),
			self.mul(&m.z, side, n, false),
			self.small(&m.a, a, n),
			self.small(&m.b, b, n),
		];
		let mut s: Steps = vec![("project", project)];
		if n <= self.dm.few {
			let mut kernels = (Kernel::Conv, Kernel::RecurFew);
			let kept = if c.undo { rate } else { 0 };
			let mut p = push(&[m.st.addr, heads, kept, out, st0], &[n as u32, 0]);
			p.extend(push(&[a, b, m.bias, m.coef], &[]));
			if c.fork > 0 {
				assert!(c.undo, "a tree of which all stays");
				conv.extend(push(&[self.shape_of(c)], &[]));
				p.extend(push(&[self.walk_at(false)], &[]));
				kernels = (Kernel::ConvTree, Kernel::RecurTree(c.fork));
			}
			s.push(("conv", vec![self.d(kernels.0, conv, groups, n)]));
			let recur = self.d(kernels.1, p, 32 * self.dm.h, 1);
			s.push(("recur", vec![recur, hist]));
		} else {
			// in blocks of positions
			conv.push(n as u32);
			let (runs, blocks) = (n.div_ceil(RUN), w.blocks.addr);
			let conv = self.d(Kernel::ConvBig, conv, groups, runs);
			s.push(("conv", vec![conv, self.d(Kernel::Rate, rates, 1, n)]));
			let inv = push(&[heads, rate, blocks], &[n as u32]);
			let inv = self.d(Kernel::RecurInv, inv, 16, runs);
			s.push(("recur", vec![inv, hist]));
			let go = push(&[m.st.addr, heads, blocks, out], &[n as u32]);
			let go = self.d(Kernel::RecurBig, go, 2 * self.dm.h, 1);
			s.push(("recur", vec![go]));
		}
		s.push((
			"gated",
			vec![self.act_for(&m.o, DELTA, [out, side, m.norm], n)],
		));
		s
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

	/// Whether [`Layers::undo`] has anything to do.
	pub fn has_deltas(&self) -> bool {
		self.dm.h > 0
	}

	/// After a call with [`Call::undo`]: the state as if it had had only the rows that stay. Keys and values
	/// of its first ones need nothing: what is behind the sequence's end is written again before it is read,
	/// and a window's page has room for the rows that a call takes the place of. Those of a path are to be
	/// moved, in the first steps, which nothing else that reads or writes them may run beside.
	pub fn undo(&self, stays: Stays) -> Steps<'_> {
		let mut s = match stays {
			Stays::All => return Vec::new(),
			Stays::First(n) => {
				assert!(n > 0 && n < self.dm.few, "{n} positions");
				Vec::new()
			}
			Stays::Path => self.moves(),
		};
		let deltas = self.undo_deltas(stays);
		if !deltas.is_empty() {
			s.push(("undo", deltas));
		}
		s
	}

	/// The delta-nets' part of [`Layers::undo`].
	fn undo_deltas(&self, stays: Stays) -> Vec<Disp<'_>> {
		let mut s = Vec::new();
		for l in &self.layers {
			let Mixer::Delta(m) = &l.mixer else { continue };
			let u = &m.undo;
			let a = [m.st.addr, u.heads.addr, u.rate.addr, 0, u.st.addr];
			let h = [u.big.addr, m.hist.addr, u.hist.addr];
			let n = if let Stays::First(n) = stays { n } else { 0 };
			let mut both = [self.recur(a, n, true), self.hist(h, n, true)];
			if stays == Stays::Path {
				for (d, k) in both.iter_mut().zip([Kernel::RecurPath, Kernel::HistPath]) {
					d.pipe = &self.pipes[&k];
					d.push.extend(push(&[self.walk_at(true)], &[]));
				}
			}
			s.extend(both);
		}
		s
	}

	/// The projections of layer `l` from its input in `w.act`, and their heads: queries to `w.heads`,
	/// keys and values to where they stay. `keys`: those two alone.
	fn heads(&self, m: &Attn, l: usize, c: Call, keys: bool) -> Steps<'_> {
		let (w, n) = (&self.w, c.n);
		let pos = self.pos.addr + 4 * c.slot as u64;
		let (big, k) = (w.big.addr, w.side.addr);
		let v = k + ((CHUNK + TILE) * self.dm.kv() * 4) as u64;
		let [lo, hi] = self.rope.map(|b| b.addr);
		let heads = w.heads;
		let [own, also] = self.own(l, c.ahead);
		let tree = self.shape_of(c);
		let a = [
			big, k, v, m.q_norm, m.k_norm, lo, hi, heads, own, also, pos, tree,
		];
		let mut all = vec![self.mul(&m.k, k, n, false), self.mul(&m.v, v, n, false)];
		if !keys {
			all.insert(0, self.mul(&m.q, big, n, false));
		}
		// (without queries those heads are of no use to anybody)
		let kernel = match n > self.dm.few {
			true => Kernel::HeadsPiece,
			false => Kernel::Heads,
		};
		let d = self.d(kernel, push(&a, &[]), self.dm.hq + 2 * self.dm.hkv, n);
		vec![("project", all), ("heads", vec![d])]
	}

	/// The attention of layer `l` from its input in `w.act` to that of its output matrix there.
	fn attention(&self, m: &Attn, l: usize, c: Call) -> Steps<'_> {
		let (w, n) = (&self.w, c.n);
		let (big, out) = (w.big.addr, w.out.addr);
		let mut s = self.heads(m, l, c, false);
		s.extend(self.over_pages(l, c));
		s.push(("gated", vec![self.act_for(&m.o, GATED, [out, big, 0], n)]));
		s
	}

	/// The logits `[vocab]` f32 of rows `at..at + n` of the residual, up to [`Sizes::few`], at the address `y`
	/// in host memory; only those of `tokens` are computed.
	pub fn logits(&self, at: usize, n: usize, y: u64, tokens: &Range<usize>) -> Steps<'_> {
		assert!(
			n > 0 && n <= self.dm.few && at + n <= CHUNK,
			"rows {at}+{n}"
		);
		let x = self.x.addr + (at * self.dm.w * 4) as u64;
		let copy = match self.dm.window {
			Some(_) => Kernel::Capped,
			None => Kernel::Copy,
		};
		self.logits_of((x, self.norm), n, (y, copy), std::slice::from_ref(tokens))
	}

	/// All tokens.
	fn all(&self) -> Vec<Range<usize>> {
		std::iter::once(0..self.head.rows).collect()
	}

	/// The tokens that drafts are computed for: all if `wide`, else the frequent and the control ones,
	/// from multiples of [`PEAK`] on.
	pub fn drafted(&self, wide: bool) -> Vec<Range<usize>> {
		match wide {
			true => self.all(),
			false => vec![0..FREQUENT, self.dm.control() / PEAK * PEAK..self.head.rows],
		}
	}

	/// Those of the rows `x`, whose final norm is `norm`, for the tokens `parts` only, which start at
	/// multiples of 128 and end there or with the last one. They go where they are among all, by the
	/// kernel `copy`.
	fn logits_of(
		&self,
		(x, norm): (u64, u64),
		n: usize,
		(y, copy): (u64, Kernel),
		parts: &[Range<usize>],
	) -> Steps<'_> {
		let to = self.w.logits.addr;
		let (m, vocab) = (&self.head, self.head.rows);
		let act = match self.head.code {
			Code::Q3 => {
				let [q, ts] = self.head_acts();
				self.d(Kernel::Q3Norm, push(&[x, norm, q, ts], &[]), 1, n)
			}
			_ => self.act((self.dm.w, NORM), [x, 0, norm], n),
		};
		let copy = |from: u64, to: u64, words: usize| self.copy_by(copy, from, to, words);
		let row = |(t, r): (usize, &Range<usize>)| {
			let at = 4 * (t * vocab + r.start) as u64;
			copy(to + at, y + at, r.len() / 4)
		};
		let copies = match parts {
			[all] if all.len() == vocab => vec![copy(to, y, n * vocab / 4)],
			_ => {
				let rows = (0..n).flat_map(|t| parts.iter().map(move |r| (t, r)));
				rows.map(row).collect()
			}
		};
		vec![
			("norm", vec![act]),
			(
				"head",
				parts.iter().map(|r| self.head_of(m, r, to, n)).collect(),
			),
			("copy", copies),
		]
	}

	/// The rows `r` of the output head `m` for the `n` rows of its input.
	fn head_of(&self, m: &Mat, r: &Range<usize>, y: u64, n: usize) -> Disp<'_> {
		let at = |bytes: usize| (r.start * bytes) as u64;
		let part = Mat {
			w: m.w
				+ at(match m.code {
					Code::Q3 => q3_bytes(32, m.k) / 32,
					_ => m.k / 2,
				}),
			s: m.s + at(4),
			rows: r.len(),
			..*m
		};
		let mut d = self.mul(&part, y + at(4), n, false);
		// (the last constant is what the rows of the result are apart)
		*d.push.last_mut().expect("constants") = m.rows as u32;
		d
	}

	/// `pl_pick.glsl` for logits of `per` vec4 a lane.
	pub fn pick_pipe(&self, per: u32) -> Result<Pipe, String> {
		let dims = dims(&self.dm, self.dm.w);
		self.card.pipe_with(spv!("pl_pick"), &[per], &dims)
	}

	/// Its constants: the addresses of its state, the tokens drawn and the embeddings, then the numbers.
	pub fn pick_push(&self, [io, to, emb]: [u64; 3], n: &[u32]) -> Vec<u32> {
		let a = [self.w.logits.addr, io, to, emb, self.x.addr, self.pos.addr];
		push(&a, n)
	}

	pub fn pick<'a>(&self, pipe: &'a Pipe, push: Vec<u32>) -> Disp<'a> {
		Disp {
			pipe,
			bufs: Vec::new(),
			push,
			grid: [1; 3],
			args: None,
		}
	}

	/// `words` of 16 bytes from `from` to `to`.
	fn copy(&self, from: u64, to: u64, words: usize) -> Disp<'_> {
		self.copy_by(Kernel::Copy, from, to, words)
	}

	fn copy_by(&self, k: Kernel, from: u64, to: u64, words: usize) -> Disp<'_> {
		let p = push(&[from, to], &[words as u32]);
		self.d(k, p, words.div_ceil(256), 1)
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
			Mixer::Attn(_) | Mixer::Muse(_) => Vec::new(),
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

	fn round(&self) -> Option<Round> {
		self.dm.window.map(|n| Round {
			before: n - 1,
			chunks: pages::PG / SEG,
		})
	}

	fn last_chunk(&self, seg: usize, n: usize) -> Vec<Place> {
		self.window_places(seg, n)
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

#[cfg(test)]
mod tests {
	use super::*;

	/// The few positions that share a kernel of their own have workgroups that take all rows.
	#[test]
	fn a_few_positions_have_their_kernels() {
		for n in 1..=FEW {
			for rows in [256, 1664, 19968, 202_048] {
				let s = shared_out(rows, n);
				assert!(shares(n).contains(&s) && rows.is_multiple_of(s[0] * s[1]));
			}
		}
	}

	/// Runs take all rows, and those of the large matrices fit the cache.
	#[test]
	fn runs_of_rows_fit_the_cache() {
		// (rows, columns, workgroups of a run)
		for (rows, k, want) in [
			(19968, 6656, 26),
			(6656, 19968, 4),
			(6656, 4096, 26),
			(256, 6656, 2),
			(17408, 5120, 34),
			(5120, 17408, 10),
		] {
			let (groups, bytes) = (rows / 128, 64 * k);
			let r = run_of(groups, bytes);
			assert!(groups.is_multiple_of(r), "{rows} x {k}: {r}");
			assert_eq!(r, want, "{rows} x {k}");
		}
	}
}
