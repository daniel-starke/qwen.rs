//! The layers on the card: the hyper-connections, the delta-net and attention
//! mixers, the n-gram embedding, the router, the shared and the routed experts,
//! and the output head.
//!
//! [`Layers::whole`] lists the steps of a layer for up to [`FEW`] positions.
//! More are a piece: [`Layers::first`] goes from a layer's input streams to its
//! MoE's input, routes and shared expert, for up to [`CHUNK`] positions at a
//! time, [`Layers::pass`] computes the routed experts of all of them at once, and
//! [`Layers::last`] adds the MoE's output to the streams.
//! [`Layers::embed`] comes before the layers, [`Layers::mix`] and
//! [`Layers::head`] after them. [`Layers::record`] makes a job of steps. A job can run again: where the sequence stands is in a buffer
//! ([`Layers::set_pos`]), not in the job.
//!
//! Positions come in pieces, whose streams, MoE inputs, routes and MoE outputs
//! the buffers of [`Layers`] hold side by side. The layers' own state (the
//! recurrence, the rows before for the convolutions, keys and values) goes on
//! from call to call.
//!
//! Dense matrices are int8 or in the trellis code, all of a model's the same. Those in the
//! code a few positions multiply with as they are. For a piece a layer's are decoded to f16 first
//! ([`Layers::unpack`]), into a place that all layers share, and the activations are f16 too.
//!
//! Up to [`FEW`] positions take other matrix kernels than a piece does. The activations of int8
//! matrices are int8 with a scale per row in both, but where a piece takes them as f16
//! ([`Pipes::out16`]) and with matrices in the code a few positions take f32. Everything else is the same.
//!
//! A call of a few positions can be taken back in part ([`Call::undo`],
//! [`Layers::undo`]), for drafts that turn out wrong.

mod keys;
mod moe;
mod mtp;

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use cardbuild::flash::mrope::{mrope, Img};
use cardbuild::flash::refm::{is_attn, Dims, D, DA, HKV, IBLK, ITOP, RD};
use cardbuild::flash::PLE_LAYER;
use cardbuild::la::block;
use cardbuild::qwen4::layer::Code;
use cardbuild::qwen4::trellis::span;
use offload::card::{Buf, Card, Disp, Job, Mem, Pipe};

use crate::experts::Reach;
use crate::weights::{Dense, Files, Tensor};
pub use keys::{Audit, STATES};

/// Positions of [`Layers::first`] at most. The experts want larger pieces; the
/// rest gains nothing from them, and its work buffers grow with them.
pub const CHUNK: usize = 1024;
/// Positions of one call that the kernels for single positions take.
pub const FEW: usize = 8;
/// Entries of [`Layers::set_pos`].
pub const SLOTS: usize = 64;
/// Positions that a lane of `conv_big.glsl` takes, and that a block of the recurrence of a piece has.
pub(crate) const RUN: usize = 16;
/// Bytes that `recur_inv.glsl` makes of a value head's 16 positions.
pub(crate) const RECUR_BLOCK: usize = 1152;
/// Positions up to which attention over all blocks is the model's: it keeps
/// the best 512 and the incomplete one.
pub const DENSE_CTX: usize = ITOP * IBLK + IBLK - 1;

/// Positions a piece's matrix kernels compute at once, at most: they write
/// that many rows, whatever the call asks for.
const TILE: usize = 64;
/// Subgroups of a workgroup of int8 and f16-activation products of a piece
/// (`gemm.glsl -DSM`): they share the activations they load.
const SGX: u32 = 4;
/// Positions these compute at once, at most.
const TILEX: usize = 128;

/// Whether int8 and f16-activation products of a piece share their
/// activations between [`SGX`] subgroups; `QWEN_GEMM_SG=1`: a subgroup a
/// workgroup.
fn staged() -> bool {
	static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*S.get_or_init(|| std::env::var("QWEN_GEMM_SG").map_or(true, |v| v.trim() != "1"))
}

/// Whether a hyper-connection's mix of a few positions transforms the inner
/// values itself (`mix1.glsl -DMID`); `QWEN_MIX_MID=0`: a step of its own.
fn mix_mid() -> bool {
	static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*S.get_or_init(|| std::env::var("QWEN_MIX_MID").map_or(true, |v| v.trim() != "0"))
}

/// Positions a workgroup of the mix of a few takes at most (`QWEN_MIX_NP`).
fn mix_np() -> usize {
	static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
	(*S.get_or_init(|| {
		std::env::var("QWEN_MIX_NP")
			.ok()
			.and_then(|v| v.trim().parse().ok())
			.unwrap_or(1)
	}))
	.clamp(1, FEW)
}

/// Workgroups a matrix kernel for a few positions leaves at least, where it
/// can (`QWEN_FEW_WGS=N`; 0: always [`SG1`] subgroups).
fn few_wgs() -> u32 {
	static S: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
	*S.get_or_init(|| {
		std::env::var("QWEN_FEW_WGS")
			.ok()
			.and_then(|v| v.trim().parse().ok())
			.unwrap_or(512)
	})
}

/// Workgroups of a few queries' attention that share a query's blocks for its
/// values: `att1.glsl`'s SPLIT.
const ATT_SPLIT: usize = 8;

/// Positions of a rope table.
pub(crate) const ROPE: usize = 1024;
/// Positions whose rotary coordinates the card has: more than those of a piece
/// and the block before it.
pub(crate) const COORDS: usize = 8192;

/// Width of the attention's keys, or values.
const KV: usize = HKV * DA;
/// Values a subgroup of `act.glsl` takes of a row in one turn, and its
/// invocations in a workgroup at most.
const SUB: usize = 128;
const MOST: usize = 1024;

/// What the engine needs of the model's sizes beyond [`Dims`].
trait Sizes {
	/// Width of either mixer's output before its last matrix.
	fn out(&self) -> usize;
	/// Width of the widest projection.
	fn big(&self) -> usize;
	/// Bytes of a recurrence's state.
	fn state(&self) -> usize;
	/// The constants of `dims.glsl`, by number.
	fn spec(&self) -> [(u32, u32); 8];
	/// Whether the kernels can compute a model of these sizes.
	fn fit(&self) -> bool;
}

impl Sizes for Dims {
	fn out(&self) -> usize {
		self.h * D
	}

	fn big(&self) -> usize {
		self.hcw().max(2 * self.out())
	}

	fn state(&self) -> usize {
		self.h * D * D * 4
	}

	fn spec(&self) -> [(u32, u32); 8] {
		let v = [
			self.w / 4,
			self.w,
			self.rank,
			self.h,
			self.hq,
			self.ne,
			self.topk,
			self.fe,
		];
		std::array::from_fn(|i| (16 + i as u32, v[i] as u32))
	}

	fn fit(&self) -> bool {
		// rows and widths in whole tiles, stored experts in whole groups
		self.w.is_multiple_of(512)
			&& self.w / 4 <= MOST
			&& self.fe.is_multiple_of(128)
			&& self.rank.is_multiple_of(TILE)
			&& self.rank <= 512
			&& self.ne.is_multiple_of(32)
			&& self.ne <= MOST
			&& self.topk <= 32
			&& self.h.is_multiple_of(16)
			&& self.h <= 64
			// both mixers end in matrices of one width, and the delta-net's
			// projection is as wide as the streams
			&& self.hq * DA == self.out()
			&& self.nqkv() == self.hcw()
			&& self.hq / HKV <= 2 * HEADS
	}
}

/// Heads whose values a workgroup of a few queries' attention sums at most
/// (`att1.glsl`'s HP): of more, half of them.
const HEADS: usize = 8;

/// Heads of a key / value head's that a workgroup sums, and the workgroups of a
/// query: for halves of the columns, parts of the heads and both key / value heads.
fn heads_at_once(d: &Dims) -> (usize, usize) {
	let all = d.hq / HKV;
	let at_once = if all > HEADS { all / 2 } else { all };
	(at_once, 2 * (all / at_once) * HKV)
}

/// The constants of `act.glsl` for rows of `k` values: invocations, subgroups,
/// the input and the form, then the width, the transform's blocks and the vec4
/// an invocation takes.
pub(crate) fn act_spec(k: usize, pre: u32, out: u32) -> [u32; 7] {
	let all = k.div_ceil(SUB);
	let turns = all.div_ceil(MOST / 32);
	let sgs = all.div_ceil(turns) as u32;
	[
		32 * sgs,
		sgs,
		pre,
		out,
		k as u32,
		block(k) as u32,
		turns as u32,
	]
}

/// A matrix in VRAM and its row scales (0: it has none).
#[derive(Clone, Copy)]
struct Mat {
	w: u64,
	s: u64,
	rows: u32,
	k: u32,
	code: Option<Coded>,
}

/// What a matrix in the trellis code has beyond [`Mat`].
#[derive(Clone, Copy)]
struct Coded {
	/// the second code and its scales, or 0
	w2: u64,
	s2: u64,
	/// where [`Layers::unpack`] puts its levels
	to: u64,
	/// the rows this [`Mat`] is of are from here on, of so many
	first: u32,
	all: u32,
}

impl Coded {
	/// Codes of a weight.
	fn codes(&self) -> u32 {
		1 + (self.w2 != 0) as u32
	}
}

#[derive(Clone, Copy)]
struct Hc {
	norm: u64,
	down: Mat,
	up: Mat,
	/// 0: the final mixer
	inject: u64,
	/// what the mix multiplies the normed streams with
	gain: u64,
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
}

struct Attn {
	q: Mat,
	k: Mat,
	v: Mat,
	o: Mat,
	q_norm: u64,
	k_norm: u64,
	/// what is taken off the keys before they are rounded
	k_mean: u64,
	/// the block indexer's projection and norms
	index: Mat,
	index_q_norm: u64,
	index_k_norm: u64,
}

struct Ple {
	key: Mat,
	value: Mat,
	key_norm: u64,
	query_norm: u64,
	conv_norm: u64,
	conv: u64,
}

impl Hc {
	fn mats(&self) -> [Mat; 2] {
		[self.down, self.up]
	}
}

/// A mixer's weights and its state.
enum Mixer {
	Delta {
		w: Delta,
		/// `[32][128][128]`, the value columns of each head
		st: Buf,
		/// the last 3 rows of the projections
		hist: Buf,
		undo: Box<Undo>,
	},
	Attn {
		w: Attn,
		kv: Box<keys::Kv>,
	},
}

/// What a delta-net layer keeps of a call with [`Call::undo`]: its state from
/// before and what the state was computed from, `[FEW]` rows each.
struct Undo {
	st: Buf,
	hist: Buf,
	big: Buf,
	heads: Buf,
	rate: Buf,
}

impl Undo {
	fn new(d: &Dims, p: &mut Pool) -> Result<Undo, String> {
		Ok(Undo {
			st: p.vram(d.state())?,
			hist: p.vram(3 * d.hcw() * 4)?,
			big: p.vram(FEW * d.hcw() * 4)?,
			heads: p.vram(FEW * d.hcw() * 4)?,
			rate: p.vram(FEW * d.h * 8)?,
		})
	}
}

struct Layer {
	/// with the last 9 rows its convolution reads, and for [`Call::undo`] the
	/// rows of a call and the 9 before
	ple: Option<(Ple, Buf, [Buf; 2])>,
	mixer_hc: Hc,
	mixer: Mixer,
	moe_hc: Hc,
	router: Mat,
	gate: Mat,
	up: Mat,
	down: Mat,
	switch: u64,
	/// the routed experts' scales, and what their codes stand for
	scales: u64,
	code: Code,
}

/// A matrix kernel by its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
	/// int8 weights, activations of [`Pipes::act`]
	Int8,
	/// int8 weights, f16 activations
	F16,
	/// the same for a mixer's output projection ([`Pipes::out16`])
	Out,
	/// f32 weights and activations
	F32,
	/// the trellis code's levels as f16, f16 activations, and the same for what
	/// [`Kind::F16`] is for with int8 weights
	Levels,
	LevelsHc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kernel {
	Embed,
	Norm,
	/// what comes before the transform (`act.glsl`'s PRE) and its form (OUT)
	Act(u32, u32),
	/// kind, width, positions at once: 1 to 8, or a tile's 16, 32 or 64
	Mul(Kind, u32, usize),
	/// kind, width, positions (1 to 8), subgroups of a workgroup
	Few(Kind, u32, usize, u32),
	/// up to 4 int8 matrices of a width on the same activations: positions, subgroups
	Many(u32, usize, u32),
	/// [`Kernel::Few`] for the trellis code with so many codes a weight
	FewT(Kind, u32, usize, u32, u32),
	/// kind (int8 or f16 activations), width, rows of a subgroup and positions at once: [`SGX`]
	/// subgroups share the activations
	MulX(Kind, u32, u32, usize),
	/// codes a weight: a matrix' levels for a piece
	Unpack(u32),
	/// positions at once
	Mix(usize),
	/// [`Kernel::Mix`] of a few positions with the inner values' transform
	MixMid(usize),
	Conv,
	/// rows kept
	Hist(u32),
	Rate,
	Recur,
	/// for a piece: the convolution's rows as f16, what its blocks of positions need, the recurrence over them
	ConvBig,
	RecurInv,
	RecurBig,
	Inject,
	Route,
	/// the same, with slots for the experts in RAM
	RouteKeep,
	Heads,
	/// with a piece's queries as int8
	HeadsPiece,
	/// queries taken together: the blocks they read, their attention
	Uni,
	AttT,
	/// step
	Att1(usize),
	/// the block indexer: queries, keys, the incomplete block's rows, scores of
	/// so many times 4 queries at once, the best
	IxQ,
	IxK,
	IxOld,
	Idx(u32),
	TopK,
	/// the cache of keys and values: who gets which slot, the copies; a call's own to host memory
	KvPlan,
	KvCopy,
	KvStore,
	Ple,
	PleConv,
	/// the MTP layer's input: norms, sum
	FuseNorm,
	FuseAdd,
	/// 16-byte words from VRAM to host memory
	Copy,
	/// the routed experts of a few positions: gate and up, down
	OneGu(Code),
	OneDn(Code),
	/// the routed experts of a piece: who takes which, experts copied from host
	/// memory, the activations by expert, the products by rows of a tile, the sum
	Lists,
	Fetch,
	Gather,
	ExGu(Code, usize),
	ExDn(Code, usize),
	Sum,
	/// a kernel that is not one of [`Pipes`]
	Other,
}

// `act.glsl`'s PRE
pub(crate) const PLAIN: u32 = 0;
const BF16: u32 = 1;
const MID: u32 = 2;
const DELTA: u32 = 3;
pub(crate) const GATED: u32 = 4;
const GLU: u32 = 5;
const SWITCH: u32 = 6;
const ROUTED: u32 = 7;
const ROUTED16: u32 = 8;
// its OUT for experts in the trellis code, and with int8 activations for the shared one
pub(crate) const SPLIT: u32 = 3;
const SPLIT8: u32 = 4;

/// Subgroups of a matrix kernel for a few positions that share a workgroup,
/// of 4 rows each.
const SG1: u32 = 8;
/// Subgroups of a workgroup of a matrix kernel for a few positions, by size.
const SGS: [u32; 4] = [1, 2, 4, 8];
/// Tiles below which a piece's matrix kernels take smaller ones: large ones
/// load the operands less often, but too few leave the card idle.
const TILES: usize = 256;

macro_rules! spv {
	($n:literal) => {
		include_bytes!(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/src/shaders/",
			$n,
			".spv"
		))
		.as_slice()
	};
}
pub(crate) use spv;

/// The pipelines of all [`Kernel`]s.
struct Pipes {
	card: Card,
	dims: Dims,
	all: HashMap<Kernel, Pipe>,
}

impl Pipes {
	/// For a model of the sizes `d`. `codes`: of the layers' routed experts. `dense`: the widths
	/// and the codes a weight of its dense matrices, if they are in the trellis code.
	fn new(
		card: &Card,
		d: &Dims,
		codes: &[Code],
		dense: &HashSet<(u32, u32)>,
	) -> Result<Pipes, String> {
		let mut p = Pipes {
			card: card.clone(),
			dims: *d,
			all: HashMap::new(),
		};
		use Kernel::*;
		for (k, s) in [
			(Embed, spv!("embed")),
			(Norm, spv!("norm")),
			(Conv, spv!("conv")),
			(Recur, spv!("recur")),
			(ConvBig, spv!("conv_big")),
			(RecurInv, spv!("recur_inv")),
			(RecurBig, spv!("recur_big")),
			(Inject, spv!("inject")),
			(Route, spv!("route")),
			(RouteKeep, spv!("route_k")),
			(Heads, spv!("heads")),
			(HeadsPiece, spv!("heads_q")),
			(IxQ, spv!("ix_q")),
			(IxK, spv!("ix_k")),
			(IxOld, spv!("ix_old")),
			(TopK, spv!("topk")),
			(KvPlan, spv!("kv_plan")),
			(KvCopy, spv!("kv_copy")),
			(KvStore, spv!("kv_store")),
			(Ple, spv!("ple")),
			(PleConv, spv!("ple_conv")),
			(FuseNorm, spv!("fuse_norm")),
			(FuseAdd, spv!("fuse_add")),
			(Copy, spv!("copy")),
		] {
			p.add(k, s, &[])?;
		}
		p.add(Rate, spv!("rate"), &[d.h.next_multiple_of(32) as u32])?;
		let t = keys::together() as u32;
		p.add(Uni, spv!("att_uni"), &[t])?;
		p.add(AttT, spv!("att_t"), &[t])?;
		let hp = heads_at_once(d).0 as u32;
		for (i, s) in [
			spv!("att1_0"),
			spv!("att1_1"),
			spv!("att1_2"),
			spv!("att1_3"),
		]
		.into_iter()
		.enumerate()
		{
			p.add(Att1(i), s, &[32 * hp, hp])?;
		}
		for (code, gu, dn) in [
			(Code::Int4, spv!("one_gu"), spv!("one_dn")),
			(Code::Trellis, spv!("one_gut"), spv!("one_dnt")),
		] {
			if codes.contains(&code) {
				p.add(OneGu(code), gu, &[64])?;
				if code == Code::Trellis {
					for (pre, k, o) in [
						(SWITCH, d.w, SPLIT),
						(SWITCH, d.w, SPLIT8),
						(ROUTED, d.fe, SPLIT),
					] {
						p.add(Act(pre, o), spv!("act"), &act_spec(k, pre, o))?;
					}
				}
				p.add(OneDn(code), dn, &[64])?;
			}
		}
		for bt in [2, 4] {
			p.add(Idx(bt), spv!("idx"), &[bt, 32 * keys::SG])?;
		}
		for h in [3, 9] {
			p.add(Hist(h), spv!("hist"), &[h])?;
		}
		for (pre, width) in [
			(PLAIN, d.w),
			(BF16, d.w),
			(MID, d.rank),
			(DELTA, d.out()),
			(GATED, d.out()),
			(GLU, d.fe),
			(SWITCH, d.w),
			(ROUTED, d.fe),
		] {
			// (the routed experts' stay int8)
			let coded = !dense.is_empty() && pre != SWITCH && pre != ROUTED;
			let out16 = Self::out16(d) && (pre == DELTA || pre == GATED);
			for out in [if pre == MID || coded || out16 { 2 } else { 0 }, 1] {
				p.add(Act(pre, out), spv!("act"), &act_spec(width, pre, out))?;
			}
		}
		if dense.is_empty() {
			p.add_int8()?;
		} else {
			p.add_coded(dense)?;
		}
		p.add_products(
			Kind::F32,
			&[d.w],
			spv!("gemm_rt"),
			Some(spv!("gemv_rt")),
			None,
		)?;
		p.add_moe(codes)?;
		Ok(p)
	}

	/// The products with int8 weights.
	fn add_int8(&mut self) -> Result<(), String> {
		use Kernel::*;
		let d = self.dims;
		let p = self;
		p.add_products(
			Kind::Int8,
			&[d.w, d.out(), d.fe],
			spv!("gemm"),
			Some(spv!("gemv_i")),
			Some(spv!("gemm_x")),
		)?;
		for np in 1..=FEW {
			for sg in SGS {
				let spec = [32 * sg, d.w as u32, np as u32];
				p.add(Many(d.w as u32, np, sg), spv!("gemv_im"), &spec)?;
			}
		}
		p.add_products(
			Kind::F16,
			&[d.hcw()],
			spv!("gemm_xf"),
			Some(spv!("gemv_xf")),
			Some(spv!("gemm_xs")),
		)?;
		if Self::out16(&d) {
			let shared = Some(spv!("gemm_xs"));
			p.add_products(
				Kind::Out,
				&[d.out()],
				spv!("gemm_xf"),
				Some(spv!("gemv")),
				shared,
			)?;
		}
		for b in [1, 2, 4] {
			p.add(Mix(16 * b as usize), spv!("mix"), &[32, b])?;
		}
		let (mix, mid) = match d.rank > 256 {
			true => (spv!("mix1_l"), spv!("mix1_mid_l")),
			false => (spv!("mix1"), spv!("mix1_mid")),
		};
		for np in 1..=FEW {
			p.add(Mix(np), mix, &[32 * SG1, np as u32])?;
			let spec = [32 * SG1, np as u32, block(d.rank) as u32];
			p.add(MixMid(np), mid, &spec)?;
		}
		Ok(())
	}

	/// The products with weights in the trellis code, of these widths and codes a weight.
	fn add_coded(&mut self, dense: &HashSet<(u32, u32)>) -> Result<(), String> {
		use Kernel::*;
		let d = self.dims;
		let p = self;
		p.add_products(
			Kind::Levels,
			&[d.w, d.out(), d.fe],
			spv!("gemm_w"),
			None,
			Some(spv!("gemm_ws")),
		)?;
		p.add_products(
			Kind::LevelsHc,
			&[d.hcw()],
			spv!("gemm_w"),
			None,
			Some(spv!("gemm_ws")),
		)?;
		for c in [1, 2] {
			p.add(Unpack(c), spv!("unpack"), &[c])?;
		}
		for b in [1, 2, 4] {
			p.add(Mix(16 * b as usize), spv!("mix_w"), &[32, b])?;
		}
		for &(k, c) in dense {
			let chain = span(k as usize) as u32;
			if k as usize == d.rank {
				for np in 1..=FEW {
					let spec = [32 * SG1, np as u32, block(d.rank) as u32, c, chain];
					p.add(Mix(np), spv!("mix1_t"), &spec)?;
					p.add(MixMid(np), spv!("mix1_mid_t"), &spec)?;
				}
				continue;
			}
			let (kind, spv) = match k as usize == d.hcw() {
				true => (Kind::F16, spv!("gemv_t_xf")),
				false => (Kind::Int8, spv!("gemv_t")),
			};
			for np in 1..=FEW {
				for sg in SGS {
					let spec = [32 * sg, k, np as u32, Self::parts(kind), c, chain];
					p.add(FewT(kind, k, np, sg, c), spv, &spec)?;
				}
			}
		}
		Ok(())
	}

	/// The products of one kind with matrices of the widths `ks`: for a piece, for a few positions
	/// and with shared activations.
	fn add_products(
		&mut self,
		kind: Kind,
		ks: &[usize],
		gemm: &[u8],
		gemv: Option<&[u8]>,
		shared: Option<&[u8]>,
	) -> Result<(), String> {
		use Kernel::*;
		let parts = Self::parts(kind);
		for k in ks.iter().map(|&k| k as u32) {
			for b in [1, 2, 4] {
				let spec = [32, k, b, b, parts];
				self.add(Mul(kind, k, 16 * b as usize), gemm, &spec)?;
			}
			if let Some(gemv) = gemv {
				for np in 1..=FEW {
					for sg in SGS {
						let spec = [32 * sg, k, np as u32, parts];
						self.add(Few(kind, k, np, sg), gemv, &spec)?;
					}
				}
			}
			if let Some(x) = shared {
				for &(_, rows, np) in Self::tiles(kind) {
					let spec = [32 * SGX, k, rows / 16, np as u32 / 16, parts];
					self.add(MulX(kind, k, rows, np), x, &spec)?;
				}
			}
		}
		Ok(())
	}

	fn add(&mut self, k: Kernel, spv: &[u8], spec: &[u32]) -> Result<(), String> {
		let p = self.card.pipe_with(spv, spec, &self.dims.spec())?;
		self.all.insert(k, p);
		Ok(())
	}

	/// Sums in which a matrix kernel leaves each of its results. The one with
	/// f16 activations, a hyper-connection's first, has 256 wide rows.
	fn parts(k: Kind) -> u32 {
		match k {
			Kind::F16 | Kind::LevelsHc => 4,
			_ => 1,
		}
	}

	/// The tiles of products whose subgroups share the activations: from how many blocks of
	/// 16 rows x 16 positions x [`Pipes::parts`] on, rows of a subgroup, positions. Large ones load
	/// the operands less often and hold more sums (f32 ones, more than 4 blocks of them, slow the
	/// f16 products down); small ones spread few blocks over the card.
	fn tiles(kind: Kind) -> &'static [(usize, u32, usize)] {
		match kind {
			Kind::F16 | Kind::Out | Kind::LevelsHc => &[(2048, 16, 64), (1024, 16, 32)],
			_ => &[(8192, 32, TILEX), (2048, 16, TILEX), (1024, 16, 64)],
		}
	}

	/// The one of these for `n` positions of `rows` rows, if one fits.
	fn tile(kind: Kind, n: usize, rows: u32) -> Option<(u32, usize)> {
		let all = n.div_ceil(16) * (rows / 16 * Self::parts(kind)) as usize;
		let fits = |&&(least, r, np): &&(usize, u32, usize)| {
			// (more than half of a tile's positions are there)
			all >= least && rows.is_multiple_of(r * SGX) && 2 * n > np
		};
		let t = Self::tiles(kind).iter().find(fits);
		t.map(|&(_, r, np)| (r, np))
	}

	/// Whether a piece takes the input of the mixers' output projections, with int8 weights, as f16
	/// (`Act8::out16`): where it is transformed in blocks, an outlier stays in its own, and one int8 scale a
	/// row is too coarse for the others.
	fn out16(d: &Dims) -> bool {
		!d.out().is_power_of_two()
	}

	fn get(&self, k: Kernel) -> &Pipe {
		&self.all[&k]
	}

	/// The kernel of `p`, if it is one of these.
	fn kernel(&self, p: &Pipe) -> Option<Kernel> {
		self.all
			.iter()
			.find(|(_, q)| std::ptr::eq(*q, p))
			.map(|(k, _)| *k)
	}
}

impl Drop for Pipes {
	fn drop(&mut self) {
		for (_, p) in self.all.drain() {
			self.card.drop_pipe(p);
		}
	}
}

/// The rows `at..at + n` of a piece that some steps are for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Call {
	pub at: usize,
	pub n: usize,
	/// where the first one's position is ([`Layers::set_pos`])
	pub slot: usize,
	/// with the block indexer: [`Layers::sparse`] of the positions' end
	pub sparse: bool,
	/// so that [`Layers::undo`] can take a part of the rows back, up to [`FEW`]
	pub undo: bool,
}

/// Steps of a job: the dispatches of one run beside each other.
pub type Steps<'a> = Vec<Vec<Disp<'a>>>;

/// The buffers of a piece, rows of positions.
pub struct Piece {
	/// the streams `[4][2048]`
	pub x: Buf,
	/// the token embeddings `[2048]` f16, mapped, for [`Layers::embed`]
	pub tokens: Buf,
	/// the n-gram embeddings `[2048]` bf16, mapped
	pub ngram: Buf,
	/// the MoE's input `[2048]`, or the output head's ([`Layers::mix`])
	pub xm: Buf,
	/// the 8 chosen experts: number and weight
	pub picks: Buf,
	/// the shared expert's output `[2048]`
	pub shared: Buf,
	/// room for the routed experts' sum `[2048]`
	pub routed: Buf,
	/// the MoE's injection logits, in parts `[4][4]`
	part: Buf,
}

/// Results that only one call's steps hand on, rows of its positions.
struct Work {
	xn: Buf,
	part: Buf,
	/// `[4][256]`: a hyper-connection's inner values in parts
	raw: Buf,
	mid: Buf,
	/// the mixer's input, later its output
	mixed: Buf,
	act: Buf,
	/// the shared expert's activation between its matrices
	glu: Buf,
	/// the routed experts' `[8][512]`, as computed and transformed
	eh: Buf,
	et: Buf,
	/// experts in the trellis code: the int8 activations of gate and up
	/// `[2048]` and of down `[8][512]`, and their scales
	gx: Buf,
	gs: Buf,
	dx: Buf,
	ds: Buf,
	ts: Buf,
	/// `[8192]`: the widest projection
	big: Buf,
	/// `[4096]`: the second one, or two of half the width
	side: Buf,
	a: Buf,
	b: Buf,
	/// `[8192]`: what the recurrence reads, the attention's queries
	heads: Buf,
	rate: Buf,
	/// `recur_inv.glsl`'s blocks of 16 positions
	blocks: Buf,
	/// the mixer's result `[4096]`
	out: Buf,
	scores: Buf,
	switch: Buf,
	logits: Buf,
	gate: Buf,
	/// the picks of a few positions as the routed gate and up resolved them:
	/// `[FEW][8]` of an expert's address, number and weight
	res: Buf,
	/// `[FEW][vocab]`: the output head's, copied to host memory in whole lines
	head: Buf,
}

pub struct Layers {
	card: Card,
	layers: Vec<Layer>,
	dims: Dims,
	/// those of them that are the model's, without the MTP layer
	nl: usize,
	mixer: Hc,
	fusion: Option<mtp::Fusion>,
	head: Mat,
	/// whether the dense matrices are in the trellis code
	coded: bool,
	pipes: Pipes,
	/// positions of a piece, positions with keys and values
	piece: usize,
	ctx: usize,
	/// rows the buffers of `io` have room for
	rows: usize,
	pub io: Piece,
	/// per layer the experts [`Layers::whole`] chose, `[FEW][8]`, cached host
	/// memory
	seen: Buf,
	/// for more than [`FEW`] positions
	moe: Option<moe::Moe>,
	keys: keys::Keys,
	w: Work,
	pos: Buf,
	/// the first with the coordinates of [`COORDS`] positions behind it, mapped
	rope: [Buf; 2],
	/// the images of the sequence, whose positions stand elsewhere in the rotary
	/// embedding than at their number; to be there before [`Layers::set_pos`]
	pub images: Vec<Img>,
	/// everything allocated here
	bufs: Vec<Buf>,
	/// with `QWEN_CARD_SHARES`: the card's seconds and steps by kernel (the
	/// first of a step); every step is timed by itself then
	shares: Option<RefCell<HashMap<Kernel, (f64, usize)>>>,
}

/// The kernels of a job's steps, for [`Layers::tally`].
pub struct Kinds(Vec<Option<Kernel>>);

/// `card.buf` that remembers what it made.
pub(crate) struct Pool<'a> {
	pub card: &'a Card,
	pub bufs: Vec<Buf>,
}

impl Pool<'_> {
	pub fn get(&mut self, bytes: usize, kind: Mem) -> Result<Buf, String> {
		let b = self.card.buf(bytes as u64, kind)?;
		self.bufs.push(b);
		Ok(b)
	}

	pub fn vram(&mut self, bytes: usize) -> Result<Buf, String> {
		self.get(bytes, Mem::Vram)
	}
}

impl Drop for Pool<'_> {
	fn drop(&mut self) {
		for b in self.bufs.drain(..) {
			self.card.free(b);
		}
	}
}

/// The address of a tensor of this type and shape.
pub(crate) fn addr(f: &Dense, name: &str, dtype: &str, shape: &[usize]) -> Result<u64, String> {
	let t = f.tensor(name)?;
	if t.dtype != dtype || t.shape != shape || !t.addr.is_multiple_of(16) {
		let p = f.path().display();
		return Err(format!("{p}: {name} is {t:?}, not {dtype} {shape:?}"));
	}
	Ok(t.addr)
}

/// `to`: where the levels of a matrix in the trellis code go for a piece; moved on behind them.
fn mat(f: &Dense, name: &str, rows: usize, k: usize, to: &Cell<u64>) -> Result<Mat, String> {
	let s = addr(f, &format!("{name}.scale"), "F32", &[rows])?;
	let (rows32, k32) = (rows as u32, k as u32);
	if f.tensor(name)?.dtype == "I8" {
		return Ok(Mat {
			w: addr(f, name, "I8", &[rows, k])?,
			s,
			rows: rows32,
			k: k32,
			code: None,
		});
	}
	let codes = |n: &str| addr(f, n, "U8", &[rows, k / 2]);
	let second = format!("{name}.2");
	let (w2, s2) = match f.tensor(&second).is_ok() {
		true => (
			codes(&second)?,
			addr(f, &format!("{name}.scale2"), "F32", &[rows])?,
		),
		false => (0, 0),
	};
	Ok(Mat {
		w: codes(name)?,
		s,
		rows: rows32,
		k: k32,
		code: Some(Coded {
			w2,
			s2,
			to: to.replace(to.get() + (2 * rows * k) as u64),
			first: 0,
			all: rows32,
		}),
	})
}

/// Bytes that the levels of a file's matrices in the trellis code take as f16, without the
/// output head's, which a piece has no use for.
fn levels(f: &Dense) -> usize {
	let one = |(n, t): (&str, &Tensor)| match t.dtype == "U8" && !n.ends_with(".2") {
		true => 4 * t.shape.iter().product::<usize>(),
		false => 0,
	};
	f.tensors().map(one).sum()
}

/// Where there are ones and zeros for what older files do not have.
#[derive(Clone, Copy)]
struct Plain {
	ones: u64,
	zeros: u64,
}

impl Plain {
	fn new(d: &Dims, p: &mut Pool) -> Result<Plain, String> {
		let ones = d.hcw();
		let v: Vec<f32> = (0..ones + KV).map(|i| (i < ones) as u8 as f32).collect();
		let b = p.card.upload(&v)?;
		p.bufs.push(b);
		Ok(Plain {
			ones: b.addr,
			zeros: b.addr + 4 * ones as u64,
		})
	}
}

fn hc(
	f: &Dense,
	d: &Dims,
	name: &str,
	inject: bool,
	to: &Cell<u64>,
	plain: Plain,
) -> Result<Hc, String> {
	let (hcw, rank) = (d.hcw(), d.rank);
	let n = |s: &str| format!("{name}.{s}");
	Ok(Hc {
		norm: addr(f, &n("norm"), "F32", &[hcw])?,
		down: mat(f, &n("down"), rank, hcw, to)?,
		up: mat(f, &n("up"), hcw, rank, to)?,
		inject: match inject {
			true => addr(f, &n("inject"), "F32", &[4, hcw])?,
			false => 0,
		},
		gain: match f.tensor(&n("gain")) {
			Ok(_) => addr(f, &n("gain"), "F32", &[hcw])?,
			Err(_) => plain.ones,
		},
	})
}

impl Layer {
	/// `to`: as for [`mat`]; `plain`: for what its file does not have.
	fn new(
		f: &Dense,
		l: usize,
		d: &Dims,
		kv: &keys::Keys,
		p: &mut Pool,
		to: &Cell<u64>,
		plain: Plain,
	) -> Result<Layer, String> {
		let v = |n: &str, shape: &[usize]| addr(f, n, "F32", shape);
		let (w, hcw, fe, out) = (d.w, d.hcw(), d.fe, d.out());
		let ple = match l == PLE_LAYER {
			true => Some((
				Ple {
					key: mat(f, "ple.key", hcw, w, to)?,
					value: mat(f, "ple.value", w, w, to)?,
					key_norm: v("ple.key_norm", &[hcw])?,
					query_norm: v("ple.query_norm", &[hcw])?,
					conv_norm: v("ple.conv_norm", &[hcw])?,
					conv: v("ple.conv", &[hcw, 4])?,
				},
				p.vram(9 * hcw * 4)?,
				[p.vram(FEW * hcw * 4)?, p.vram(9 * hcw * 4)?],
			)),
			false => None,
		};
		// (the MTP layer is an attention layer)
		let mixer = if l == d.nl || is_attn(l) {
			Mixer::Attn {
				w: Attn {
					q: mat(f, "attn.q", 2 * out, w, to)?,
					k: mat(f, "attn.k", KV, w, to)?,
					v: mat(f, "attn.v", KV, w, to)?,
					o: mat(f, "attn.o", w, out, to)?,
					q_norm: v("attn.q_norm", &[256])?,
					k_norm: v("attn.k_norm", &[256])?,
					k_mean: match f.tensor("attn.k_mean") {
						Ok(_) => v("attn.k_mean", &[HKV, DA])?,
						Err(_) => plain.zeros,
					},
					index: mat(f, "attn.index", 5 * 128, w, to)?,
					index_q_norm: v("attn.index_q_norm", &[128])?,
					index_k_norm: v("attn.index_k_norm", &[128])?,
				},
				kv: Box::new(kv.layer(p)?),
			}
		} else {
			Mixer::Delta {
				w: Delta {
					qkv: mat(f, "delta.qkv", hcw, w, to)?,
					z: mat(f, "delta.z", out, w, to)?,
					a: mat(f, "delta.a", d.h, w, to)?,
					b: mat(f, "delta.b", d.h, w, to)?,
					o: mat(f, "delta.o", w, out, to)?,
					conv: v("delta.conv", &[hcw, 4])?,
					bias: v("delta.dt_bias", &[d.h])?,
					coef: v("delta.a_coef", &[d.h])?,
					norm: v("delta.norm", &[128])?,
				},
				st: p.vram(d.state())?,
				hist: p.vram(3 * hcw * 4)?,
				undo: Box::new(Undo::new(d, p)?),
			}
		};
		Ok(Layer {
			ple,
			mixer_hc: hc(f, d, "mixer_hc", true, to, plain)?,
			mixer,
			moe_hc: hc(f, d, "moe_hc", true, to, plain)?,
			router: Mat {
				w: v("router", &[d.ne, w])?,
				s: 0,
				rows: d.ne as u32,
				k: w as u32,
				code: None,
			},
			gate: mat(f, "shared.gate", fe, w, to)?,
			up: mat(f, "shared.up", fe, w, to)?,
			down: mat(f, "shared.down", w, fe, to)?,
			switch: v("shared.switch", &[w])?,
			scales: v("experts.scale", &[d.ne, 2 * fe + w])?,
			code: f.code(),
		})
	}

	/// The matrices of its file but the router.
	fn mats(&self) -> Vec<Mat> {
		let mut v = vec![self.gate, self.up, self.down];
		v.extend(self.ple.iter().flat_map(|p| [p.0.key, p.0.value]));
		v.extend([&self.mixer_hc, &self.moe_hc].iter().flat_map(|h| h.mats()));
		match &self.mixer {
			Mixer::Delta { w, .. } => v.extend([w.qkv, w.z, w.a, w.b, w.o]),
			Mixer::Attn { w, .. } => v.extend([w.q, w.k, w.v, w.o, w.index]),
		}
		v
	}
}

/// Cosines, then sines of position `i * step` for a table of `heads.glsl`.
pub(crate) fn rope(step: usize) -> Vec<f32> {
	let half = RD / 2;
	let mut v = vec![0f32; ROPE * RD];
	for (i, r) in v.chunks_exact_mut(RD).enumerate() {
		for j in 0..half {
			let a = (i * step) as f64 * 1e7f64.powf(-(j as f64) / half as f64);
			(r[j], r[half + j]) = (a.cos() as f32, a.sin() as f32);
		}
	}
	v
}

/// Push constants: addresses, then numbers.
pub(crate) fn push(a: &[u64], n: &[u32]) -> Vec<u32> {
	let mut v: Vec<u32> = a
		.iter()
		.flat_map(|&a| [a as u32, (a >> 32) as u32])
		.collect();
	v.extend(n);
	v
}

impl Layers {
	/// For pieces of up to `piece` positions and sequences of up to `ctx`.
	/// To be made between [`Files::open`] and [`Files::load`], so that the
	/// experts get the VRAM this leaves.
	pub fn new(f: &Files, piece: usize, ctx: usize) -> Result<Layers, String> {
		let d = &f.dims;
		if !d.fit() {
			return Err(format!("the kernels are not for a model of {d:?}"));
		}
		if piece == 0 || ctx == 0 || ctx > ROPE * ROPE {
			return Err(format!(
				"no room for {piece} positions at once, {ctx} in all"
			));
		}
		let card = &f.card;
		let mut p = Pool {
			card,
			bufs: Vec::new(),
		};
		// the matrix kernels write whole tiles
		let (n, c) = (piece.next_multiple_of(TILE) + TILE, CHUNK + TILE);
		let (w0, hcw, topk, fe, out) = (d.w, d.hcw(), d.topk, d.fe, d.out());
		let (hp, per) = heads_at_once(d);
		// where a layer's matrices are for a piece, or the final mixer's
		let most = f.layers().iter().chain([f.mixer()]).map(levels).max();
		let most = most.unwrap_or(0);
		let coded = most > 0;
		let slot = match coded && piece > FEW {
			true => p.vram(most)?.addr,
			false => 0,
		};
		let io = Piece {
			x: p.vram(n * hcw * 4)?,
			tokens: p.get(n * w0 * 2, Mem::HostWc)?,
			ngram: p.get(n * w0 * 2, Mem::HostWc)?,
			xm: p.vram(n * w0 * 4)?,
			picks: p.vram(n * topk * 8)?,
			// (a part of a piece may start anywhere in it)
			shared: p.vram((n + TILEX - TILE) * w0 * 4)?,
			routed: p.vram(n * w0 * 4)?,
			part: p.vram(n * 64)?,
		};
		let w = Work {
			xn: p.vram(c * hcw * 2)?,
			part: p.vram(c * 64)?,
			raw: p.vram(c * d.rank * 4 * 4)?,
			mid: p.vram(c * d.rank * 2)?,
			mixed: p.vram(c * w0 * 4)?,
			act: p.vram(c * out * if coded || Pipes::out16(d) { 2 } else { 1 })?,
			glu: p.vram(c * fe * 4)?,
			eh: p.vram(FEW * topk * fe * 4)?,
			et: p.vram(FEW * topk * fe * 4)?,
			gx: p.vram(FEW * w0)?,
			gs: p.vram(FEW * 4)?,
			dx: p.vram(FEW * topk * fe)?,
			ds: p.vram(FEW * topk * 4)?,
			ts: p.vram(c * 4)?,
			big: p.vram(c * d.big() * 4)?,
			side: p.vram(c * out * 4)?,
			a: p.vram(c * d.h * 4)?,
			b: p.vram(c * d.h * 4)?,
			heads: p.vram(c * hcw * 4)?,
			rate: p.vram(c * d.h * 8)?,
			blocks: p.vram(c.div_ceil(RUN) * d.h * RECUR_BLOCK)?,
			out: p.vram(c * out * 4)?,
			scores: p.vram(FEW * (d.hq * 520 + per * ATT_SPLIT * hp * 32) * 16)?,
			switch: p.vram(c * 4)?,
			logits: p.vram(c * d.ne * 4)?,
			gate: p.vram(c * 16)?,
			res: p.vram(FEW * topk * 24)?,
			head: p.vram(FEW * d.vocab * 4)?,
		};
		let moe = match piece > FEW {
			true => Some(moe::Moe::new(&mut p, d, n, f.layers().len())?),
			false => None,
		};
		let pos = p.get(SLOTS * 4, Mem::Bar)?;
		let seen = p.get(f.layers().len() * FEW * topk * 4, Mem::HostCached)?;
		let keys = keys::Keys::new(&mut p, piece, ctx)?;
		let plain = Plain::new(d, &mut p)?;
		let mut layers = Vec::new();
		for (l, f) in f.layers().iter().enumerate() {
			layers.push(Layer::new(f, l, d, &keys, &mut p, &Cell::new(slot), plain)?);
		}
		let codes: Vec<Code> = layers.iter().map(|l| l.code).collect();
		let near = rope(1);
		let rope = [
			p.get((near.len() * 4) + COORDS * 16, Mem::Bar)?,
			card.upload(&rope(ROPE))?,
		];
		rope[0].slice::<f32>(near.len()).copy_from_slice(&near);
		p.bufs.push(rope[1]);
		let fusion = match f.layers().get(d.nl) {
			Some(f) => {
				// (behind the matrices of its layer)
				let all: Vec<Mat> = layers[d.nl].mats();
				let used: usize = all.iter().map(|m| 2 * (m.rows * m.k) as usize).sum();
				Some(mtp::Fusion::new(
					f,
					d,
					&Cell::new(slot + used as u64),
					plain,
				)?)
			}
			None => None,
		};
		let mixer = hc(f.mixer(), d, "mixer", false, &Cell::new(slot), plain)?;
		let head = mat(f.head(), "lm_head", d.vocab, d.w, &Cell::new(0))?;
		let mut mats: Vec<Mat> = layers.iter().flat_map(Layer::mats).collect();
		mats.extend(fusion.iter().flat_map(|f| f.mats()));
		mats.extend(mixer.mats());
		mats.push(head);
		let dense: HashSet<(u32, u32)> = mats
			.iter()
			.filter_map(|m| Some((m.k, m.code?.codes())))
			.collect();
		if coded != mats.iter().all(|m| m.code.is_some()) {
			return Err("some dense matrices are in the trellis code, others are not".into());
		}
		let s = Layers {
			card: card.clone(),
			layers,
			dims: *d,
			nl: d.nl,
			fusion,
			mixer,
			head,
			coded,
			pipes: Pipes::new(card, d, &codes, &dense)?,
			piece,
			ctx,
			rows: n,
			io,
			seen,
			moe,
			keys,
			w,
			pos,
			rope,
			images: Vec::new(),
			bufs: std::mem::take(&mut p.bufs),
			shares: std::env::var_os("QWEN_CARD_SHARES")
				.filter(|v| v != "0")
				.map(|_| RefCell::default()),
		};
		s.reset()?;
		Ok(s)
	}

	/// Back to the start of a sequence, no job running.
	pub fn reset(&self) -> Result<(), String> {
		let mut z = Vec::new();
		for l in &self.layers {
			z.extend(l.ple.as_ref().map(|p| p.1));
			match &l.mixer {
				Mixer::Delta { st, hist, .. } => z.extend([*st, *hist]),
				Mixer::Attn { kv, .. } => z.extend(kv.state()),
			}
		}
		self.card.record_zero(&z)?.run().map(|_| ())
	}

	/// The position in the sequence of the first row of calls with `slot`,
	/// for `n` rows. No job that reads the slot may be running.
	pub fn set_pos(&self, slot: usize, pos: usize, n: usize) -> Result<(), String> {
		self.room(pos, n)?;
		self.pos.slice::<u32>(SLOTS)[slot] = pos as u32;
		let at = ROPE * RD / 4;
		let turns = &mut self.rope[0].slice::<[u32; 4]>(at + COORDS)[at..];
		// (a block's key turns by its first position, which a call before may have had)
		for p in pos / IBLK * IBLK..pos + n {
			let [t, h, w] = mrope(&self.images, p);
			turns[p % COORDS] = [t, h, w, 0];
		}
		self.keys.set_pos(slot, pos, n);
		Ok(())
	}

	/// Positions a sequence has room for.
	pub fn context(&self) -> usize {
		self.ctx
	}

	/// Whether a sequence of `pos` positions can go on by `n`.
	pub fn room(&self, pos: usize, n: usize) -> Result<(), String> {
		match pos + n > self.ctx {
			true => Err(format!("positions {pos} to {} of {}", pos + n, self.ctx)),
			false => Ok(()),
		}
	}

	/// `QWEN_LIST_STEPS=1`: prints the kernels of each step, to name the dispatches of a profiler's
	/// trace or of a crash report in the order they were recorded.
	fn list(&self, s: &[Vec<Disp>]) {
		if std::env::var_os("QWEN_LIST_STEPS").is_some() {
			for (i, st) in s.iter().enumerate() {
				let k: Vec<String> = st
					.iter()
					.map(|d| {
						let k = self.pipes.kernel(d.pipe).unwrap_or(Kernel::Other);
						let [x, y, z] = d.grid;
						format!("{k:?}@{x},{y},{z}")
					})
					.collect();
				eprintln!("STEP {i} {}", k.join(";"));
			}
			eprintln!("STEP END");
		}
	}

	pub fn record(&self, s: &[Vec<Disp>]) -> Result<Job, String> {
		self.list(s);
		let s: Vec<&[Disp]> = s.iter().map(Vec::as_slice).collect();
		self.card.record_steps(&s, 1, self.shares.is_some())
	}

	/// [`Layers::record`] for a call of a few positions: a chain of small
	/// steps, [`Card::record_chain`].
	pub fn record_few(&self, s: &[Vec<Disp>]) -> Result<Job, String> {
		self.list(s);
		let s: Vec<&[Disp]> = s.iter().map(Vec::as_slice).collect();
		self.card.record_chain(&s, 1, self.shares.is_some())
	}

	/// What [`Layers::tally`] needs of the steps `s` (nothing without
	/// `QWEN_CARD_SHARES`).
	pub fn kinds(&self, s: &[Vec<Disp>]) -> Kinds {
		Kinds(match self.shares {
			Some(_) => s
				.iter()
				.map(|s| s.first().and_then(|d| self.pipes.kernel(d.pipe)))
				.collect(),
			None => Vec::new(),
		})
	}

	/// Add the steps' times of a job that ended, recorded by
	/// [`Layers::record`] from the steps of `k`.
	pub fn tally(&self, j: &Job, k: &Kinds) -> Result<(), String> {
		let Some(sh) = &self.shares else {
			return Ok(());
		};
		let mut sh = sh.borrow_mut();
		for (k, t) in k.0.iter().zip(j.marks()?) {
			let e = sh.entry(k.unwrap_or(Kernel::Other)).or_default();
			*e = (e.0 + t, e.1 + 1);
		}
		Ok(())
	}

	/// The times [`Layers::tally`] added up since the last call: kernel,
	/// seconds, steps, the longest first.
	pub fn shares(&self) -> Vec<(String, f64, usize)> {
		let Some(sh) = &self.shares else {
			return Vec::new();
		};
		let mut v: Vec<_> = sh
			.take()
			.into_iter()
			.map(|(k, (t, n))| (format!("{k:?}"), t, n))
			.collect();
		v.sort_by(|a, b| b.1.total_cmp(&a.1));
		v
	}

	fn d(&self, k: Kernel, push: Vec<u32>, x: usize, y: usize) -> Disp<'_> {
		Disp {
			pipe: self.pipes.get(k),
			bufs: Vec::new(),
			push,
			grid: [x as u32, y as u32, 1],
			args: None,
		}
	}

	/// Subgroups of a workgroup of a matrix kernel for a few positions: as
	/// many as leave [`FEW_WGS`] workgroups or more, which spread over the card.
	pub(crate) fn subgroups(rows: u32) -> u32 {
		match few_wgs() {
			0 => SG1,
			w => SGS
				.into_iter()
				.rev()
				.find(|sg| rows / (4 * sg) >= w)
				.unwrap_or(1),
		}
	}

	/// Whether `n` positions take the kernels for a few.
	fn few(n: usize) -> bool {
		n <= FEW
	}

	/// Positions a kernel computes at once, of `n`, and as many of its `rows`,
	/// which it computes in `parts` each.
	fn at_once(n: usize, rows: usize, parts: usize) -> usize {
		if Self::few(n) {
			return n;
		}
		let all = n.div_ceil(16) * (rows / 16 * parts);
		[4, 2]
			.into_iter()
			.find(|b| rows.is_multiple_of(16 * b) && all >= TILES * b * b)
			.unwrap_or(1)
			* 16
	}

	/// `y = m x` for `n` rows.
	fn mul(&self, kind: Kind, m: &Mat, x: u64, y: u64, n: usize) -> Disp<'_> {
		self.mul_by(kind, m, [x, self.w.ts.addr], y, n)
	}

	/// The same with the activation's scales named too.
	fn mul_by(&self, kind: Kind, m: &Mat, [x, ts]: [u64; 2], y: u64, n: usize) -> Disp<'_> {
		let few = Self::few(n);
		// what a piece multiplies with is decoded
		let (kind, weights) = match m.code {
			Some(c) if !few => match kind {
				Kind::F16 => (Kind::LevelsHc, c.to),
				_ => (Kind::Levels, c.to),
			},
			_ => (kind, m.w),
		};
		let parts = Pipes::parts(kind);
		let shared = match few || kind == Kind::F32 || !staged() {
			true => None,
			false => Pipes::tile(kind, n, m.rows),
		};
		let np = match shared {
			Some((_, np)) => np,
			None => Self::at_once(n, m.rows as usize, parts as usize),
		};
		let sg = Self::subgroups(m.rows);
		let rows = match few {
			true => 4 * sg,
			false => np as u32,
		};
		let (mut at, mut sizes) = (vec![weights, m.s, x, ts, y], vec![m.rows]);
		let (pipe, rows) = match (m.code, shared) {
			(Some(c), _) if few => {
				at.extend([c.w2, c.s2]);
				sizes.extend([c.first, c.all]);
				(Kernel::FewT(kind, m.k, np, sg, c.codes()), rows)
			}
			(_, Some((r, np))) => (Kernel::MulX(kind, m.k, r, np), r * SGX),
			_ if few => (Kernel::Few(kind, m.k, np, sg), rows),
			_ => (Kernel::Mul(kind, m.k, np), rows),
		};
		debug_assert!(m.rows.is_multiple_of(rows));
		Disp {
			pipe: self.pipes.get(pipe),
			bufs: Vec::new(),
			push: push(&at, &sizes),
			grid: [m.rows / rows, n.div_ceil(np) as u32, parts],
			args: None,
		}
	}

	/// The products of up to 4 matrices with the same activations `x`, each to its address. For a few
	/// positions of int8 matrices they are one dispatch.
	fn mul_all(&self, m: &[(&Mat, u64)], [x, ts]: [u64; 2], n: usize) -> Vec<Disp<'_>> {
		if !Self::few(n) || self.coded {
			let one = |&(m, y): &(&Mat, u64)| self.mul_by(Kind::Int8, m, [x, ts], y, n);
			return m.iter().map(one).collect();
		}
		let k = m[0].0.k;
		debug_assert!(m.len() <= 4 && m.iter().all(|(m, _)| m.k == k));
		let most = Self::subgroups(m.iter().map(|(m, _)| m.rows).sum());
		let fits = |sg: u32| m.iter().all(|(m, _)| m.rows.is_multiple_of(4 * sg));
		let sg = SGS.into_iter().rev().find(|&sg| sg <= most && fits(sg));
		let sg = sg.unwrap_or(1);
		let (mut at, mut parts, mut wgs) = (vec![x, ts], [0; 4], 0);
		for (part, (m, y)) in parts.iter_mut().zip(m) {
			at.extend([m.w, m.s, *y]);
			*part = m.rows << 16 | wgs;
			wgs += m.rows / (4 * sg);
		}
		at.resize(14, 0);
		vec![Disp {
			pipe: self.pipes.get(Kernel::Many(k, n, sg)),
			bufs: Vec::new(),
			push: push(&at, &parts),
			grid: [wgs, 1, 1],
			args: None,
		}]
	}

	/// The matrices of layer `l` (the MTP layer last, with what it has beside a layer's), decoded for
	/// pieces: to come before its steps for more than [`FEW`] positions, with no other layer's between. No steps
	/// for int8 matrices.
	pub fn unpack(&self, l: usize) -> Steps<'_> {
		let mut m = self.layers[l].mats();
		if l == self.nl {
			m.extend(self.fusion().mats());
		}
		self.unpacked(&m)
	}

	/// The same for [`Layers::mix`].
	pub fn unpack_mixer(&self) -> Steps<'_> {
		self.unpacked(&self.mixer.mats())
	}

	fn unpacked(&self, m: &[Mat]) -> Steps<'_> {
		let one = |m: &Mat| {
			let c = m.code?;
			let (k, nq) = (m.k as usize, m.k / 32);
			let p = push(&[m.w, c.w2, c.s2, c.to], &[m.rows, nq, span(k) as u32]);
			let wgs = (m.rows * nq).div_ceil(128) as usize;
			Some(self.d(Kernel::Unpack(c.codes()), p, wgs, 1))
		};
		let s: Vec<Disp> = m.iter().filter_map(one).collect();
		match s.is_empty() {
			true => Vec::new(),
			false => vec![s],
		}
	}

	/// The transformed activation of a matrix, from up to three inputs, in
	/// `w.act`, or a buffer of its own for a hyper-connection's and the experts'
	/// down matrices.
	fn act(&self, pre: u32, from: [u64; 3], n: usize) -> Disp<'_> {
		let w = &self.w;
		let o = match pre {
			MID => w.mid,
			GLU => w.glu,
			ROUTED => w.et,
			_ => w.act,
		};
		self.act_to(pre, from, [o.addr, w.ts.addr], n)
	}

	/// The same for the trellis code's experts of a few positions: int8 in
	/// two halves to `q`, the scales to `ts`, and what the shared expert's matrices take to `o`
	/// unless it is 0.
	fn act_split(&self, pre: u32, from: [u64; 3], [o, q, ts]: [u64; 3], n: usize) -> Disp<'_> {
		let [a, b, c] = from;
		let p = push(&[a, b, c, o, ts, self.w.switch.addr, q], &[]);
		let out = if o == 0 || self.coded { SPLIT } else { SPLIT8 };
		self.d(Kernel::Act(pre, out), p, 1, n)
	}

	/// The same to `o`, its scales to `ts`.
	fn act_to(&self, pre: u32, from: [u64; 3], [o, ts]: [u64; 2], n: usize) -> Disp<'_> {
		let out = match (Self::few(n), pre) {
			// (a row per expert, so more rows than positions)
			(true, _) if self.coded => 1,
			(true, MID | SWITCH) | (_, ROUTED) => 1,
			(true, DELTA | GATED) if Pipes::out16(&self.dims) => 1,
			(true, _) => 0,
			(false, MID) => 2,
			// (the routed experts', which stay int8)
			(false, SWITCH) => 0,
			(false, DELTA | GATED) if Pipes::out16(&self.dims) => 2,
			(false, _) => 2 * self.coded as u32,
		};
		let [a, b, c] = from;
		let p = push(&[a, b, c, o, ts, self.w.switch.addr, 0], &[]);
		self.d(Kernel::Act(pre, out), p, 1, n)
	}

	/// The hyper-connection `h` over the streams `x`: the mix to `o`, the
	/// injection logits to `part`.
	fn hc(&self, h: &Hc, x: u64, o: u64, part: u64, n: usize) -> Steps<'_> {
		let w = &self.w;
		let last = (h.inject == 0) as u32;
		let np = Self::at_once(n, 4 * self.dims.w, 1);
		let cols = if Self::few(n) { 4 * SG1 as usize } else { 16 };
		let mut s = vec![
			vec![self.d(
				Kernel::Norm,
				push(&[x, h.norm, h.inject, w.xn.addr, part], &[last]),
				4,
				n,
			)],
			vec![self.mul(Kind::F16, &h.down, w.xn.addr, w.raw.addr, n)],
		];
		// a few positions: every workgroup of the mix transforms the inner
		// values itself
		let (k, m) = match Self::few(n) && mix_mid() {
			true => (Kernel::MixMid(np), w.raw.addr),
			false => {
				s.push(vec![self.act(MID, [w.raw.addr, 0, 0], n)]);
				(Kernel::Mix(np), w.mid.addr)
			}
		};
		let (k, np) = match k {
			Kernel::MixMid(np) | Kernel::Mix(np) if Self::few(n) => {
				let np = np.min(mix_np());
				(
					if mix_mid() {
						Kernel::MixMid(np)
					} else {
						Kernel::Mix(np)
					},
					np,
				)
			}
			k => (k, np),
		};
		let mut at = vec![h.up.w, h.up.s, m, w.xn.addr, o, h.gain];
		match h.up.code {
			Some(c) if Self::few(n) => at.extend([c.w2, c.s2]),
			Some(c) => at[0] = c.to,
			None => {}
		}
		let mix = push(&at, &[n as u32]);
		s.push(vec![self.d(k, mix, self.dims.w / cols, n.div_ceil(np))]);
		s
	}

	/// The last rows of `x` and those before in `h`. With `kept` those before
	/// go there, or are taken from there if `back`.
	fn hist(&self, keep: u32, [x, h, kept]: [u64; 3], n: usize, back: bool) -> Disp<'_> {
		let p = push(&[x, h, kept], &[n as u32, back as u32]);
		self.d(Kernel::Hist(keep), p, self.dims.w / 512, 1)
	}

	/// The recurrence from `st` on, over `n` rows of `x` and `rate`. `kept`,
	/// `back`: the same.
	fn recur(&self, [st, x, rate, o, kept]: [u64; 5], n: usize, back: bool) -> Disp<'_> {
		let p = push(&[st, x, rate, o, kept], &[n as u32, back as u32]);
		self.d(Kernel::Recur, p, 32 * self.dims.h, 1)
	}

	/// After a call with [`Call::undo`]: the state as if it had had only its first
	/// `n` positions. Keys and values need nothing: what is behind the
	/// sequence's end is never read and written again.
	pub fn undo(&self, n: usize) -> Steps<'_> {
		assert!(n > 0 && n < FEW, "{n} positions");
		let mut s = Vec::new();
		for l in &self.layers[..self.nl] {
			if let Some((_, h, [x, kept])) = &l.ple {
				s.push(self.hist(9, [x.addr, h.addr, kept.addr], n, true));
			}
			if let Mixer::Delta {
				st, hist, undo: u, ..
			} = &l.mixer
			{
				let a = [st.addr, u.heads.addr, u.rate.addr, 0, u.st.addr];
				s.push(self.recur(a, n, true));
				let a = [u.big.addr, hist.addr, u.hist.addr];
				s.push(self.hist(3, a, n, true));
			}
		}
		vec![s]
	}

	fn inject(&self, x: u64, y: u64, r: Option<u64>, part: u64, n: usize) -> Disp<'_> {
		let p = push(&[x, y, r.unwrap_or(0), part], &[r.is_some() as u32]);
		self.d(Kernel::Inject, p, 4, n)
	}

	fn check(&self, at: usize, n: usize) {
		let room = if Self::few(n) { self.rows } else { self.piece };
		assert!(n > 0 && n <= CHUNK && at + n <= room, "rows {at}+{n}");
	}

	/// The streams of rows `at..at + n` from `io.tokens`.
	pub fn embed(&self, at: usize, n: usize) -> Steps<'_> {
		self.check(at, n);
		let a = [
			self.io.x.addr + (at * self.dims.hcw() * 4) as u64,
			self.io.tokens.addr + (at * self.dims.w * 2) as u64,
		];
		vec![vec![self.d(Kernel::Embed, push(&a, &[]), 4, n)]]
	}

	/// Layer `l` (the MTP layer last) over the rows of `c`, up to its MoE:
	/// `io.x` in place, `io.xm`, `io.picks`, `io.shared`.
	pub fn first(&self, l: usize, c: Call) -> Steps<'_> {
		let mut s = self.routes(l, c, None);
		s.extend(self.shared(l, c.at, c.n).map(|d| vec![d]));
		s
	}

	/// All of layer `l` over the rows of `c`, up to [`FEW`];
	/// `experts` is [`crate::experts::Experts::reach`]. The
	/// experts chosen are in [`Layers::seen`] afterwards.
	pub fn whole(&self, l: usize, c: Call, experts: Reach) -> Steps<'_> {
		let Call { at, n, .. } = c;
		assert!(Self::few(n), "{n} positions");
		let seen = self.seen.addr + (l * FEW * self.dims.topk * 4) as u64;
		let mut s = self.routes(l, c, Some((seen, experts)));
		// the shared expert's steps beside the routed ones'
		let [glu, down] = self.shared(l, at, n);
		let [gu, act, sum] = self.routed(l, at, n, experts.table);
		s.extend([vec![glu, gu], vec![down, act], vec![sum]]);
		s.extend(self.last(at, n, true));
		s
	}

	/// Whether [`Layers::whole`] keeps the experts it reads from RAM.
	pub fn keeps(&self) -> bool {
		self.layers.iter().all(|l| l.code == Code::Trellis)
	}

	/// The experts layer `l` chose in the last run of [`Layers::whole`], for `n`
	/// positions.
	pub fn seen(&self, l: usize, n: usize) -> &[u32] {
		let all = self.layers.len() * FEW * self.dims.topk;
		&self.seen.slice::<u32>(all)[l * FEW * self.dims.topk..][..n * self.dims.topk]
	}

	/// The routed experts' sum for a few positions, from the MoE's transformed
	/// input in `w.act` or `w.gx`.
	fn routed(&self, l: usize, at: usize, n: usize, experts: u64) -> [Disp<'_>; 3] {
		let (w, io, scales) = (&self.w, &self.io, self.layers[l].scales);
		let code = self.layers[l].code;
		let tab = experts + (l * self.dims.ne * 8) as u64;
		let picks = io.picks.addr + (at * self.dims.topk * 8) as u64;
		let y = io.routed.addr + (at * self.dims.w * 4) as u64;
		// the activations of gate and up and of down, and their scales
		let (gu, dn, act, rows) = match code {
			Code::Int4 => (
				vec![tab, scales, picks, w.act.addr, w.eh.addr],
				vec![tab, scales, picks, w.et.addr, y],
				self.act(ROUTED, [w.eh.addr, 0, 0], n * self.dims.topk),
				4,
			),
			Code::Trellis => {
				let to = [0, w.dx.addr, w.ds.addr];
				(
					vec![w.res.addr, scales, w.gx.addr, w.gs.addr, w.eh.addr],
					vec![w.res.addr, scales, w.dx.addr, w.ds.addr, y],
					self.act_split(ROUTED, [w.eh.addr, 0, 0], to, n * self.dims.topk),
					2,
				)
			}
		};
		let mut gu = self.d(
			Kernel::OneGu(code),
			push(&gu, &[]),
			self.dims.fe / 4,
			self.dims.topk,
		);
		gu.grid[2] = n as u32;
		// (a subgroup takes `rows` of down)
		let dn = self.d(
			Kernel::OneDn(code),
			push(&dn, &[]),
			self.dims.w / (2 * rows),
			n,
		);
		[gu, act, dn]
	}

	/// The shared expert's steps after its first two matrices.
	fn shared(&self, l: usize, at: usize, n: usize) -> [Disp<'_>; 2] {
		let w = &self.w;
		let y = self.io.shared.addr + (at * self.dims.w * 4) as u64;
		[
			self.act(GLU, [w.big.addr, w.side.addr, 0], n),
			self.mul(Kind::Int8, &self.layers[l].down, w.glu.addr, y, n),
		]
	}

	/// Where an attention layer's projections go: keys, values, the indexer's.
	fn sides(&self) -> [u64; 3] {
		let part = ((CHUNK + TILE) * KV * 4) as u64;
		[0, 1, 2].map(|i| self.w.side.addr + i * part)
	}

	/// The projections for [`Layers::sides`], from `w.act`.
	fn key_rows(&self, m: &Attn, sides: [u64; 3], n: usize) -> Vec<Disp<'_>> {
		let to = [(&m.k, sides[0]), (&m.v, sides[1]), (&m.index, sides[2])];
		self.mul_all(&to, [self.w.act.addr, self.w.ts.addr], n)
	}

	/// [`Layers::first`] up to the routes and the shared expert's first two
	/// matrices. With `few` the experts' numbers go to the address it has too,
	/// and those in RAM get a slot.
	fn routes(&self, l: usize, c: Call, few: Option<(u64, Reach)>) -> Steps<'_> {
		let Call {
			at,
			n,
			slot,
			sparse,
			undo,
		} = c;
		self.check(at, n);
		assert!(!undo || Self::few(n), "{n} positions");
		let first = l * self.dims.ne;
		let (l, w, io) = (&self.layers[l], &self.w, &self.io);
		let row = |b: Buf, bytes: usize| b.addr + (at * bytes) as u64;
		let x = row(io.x, self.dims.hcw() * 4);
		let (big, side, heads, out, act) = (
			w.big.addr,
			w.side.addr,
			w.heads.addr,
			w.out.addr,
			w.act.addr,
		);
		let mut s: Steps = Vec::new();
		let mut kept = None;
		if let Some((p, h, [rows, before])) = &l.ple {
			let (o, before) = match undo {
				true => (rows.addr, before.addr),
				false => (heads, 0),
			};
			s.push(vec![self.act(
				BF16,
				[row(io.ngram, self.dims.w * 2), 0, 0],
				n,
			)]);
			s.push(self.mul_all(&[(&p.key, big), (&p.value, side)], [act, w.ts.addr], n));
			let a = [
				x,
				big,
				side,
				p.key_norm,
				p.query_norm,
				p.conv_norm,
				w.gate.addr,
				o,
			];
			s.push(vec![self.d(Kernel::Ple, push(&a, &[]), 4, n)]);
			let a = [x, side, w.gate.addr, o, h.addr, p.conv];
			s.push(vec![self.d(Kernel::PleConv, push(&a, &[]), 4, n)]);
			kept = Some(self.hist(9, [o, h.addr, before], n, false));
		}
		let at0 = s.len();
		s.extend(self.hc(&l.mixer_hc, x, w.mixed.addr, w.part.addr, n));
		s[at0].extend(kept);
		s.push(vec![self.act(PLAIN, [w.mixed.addr, 0, 0], n)]);
		let mut beside = Vec::new();
		let wo = match &l.mixer {
			Mixer::Delta {
				w: m,
				st,
				hist,
				undo: u,
			} => {
				let (big, heads, rate) = match undo {
					true => (u.big.addr, u.heads.addr, u.rate.addr),
					false => (big, heads, w.rate.addr),
				};
				let [st0, hist0] = match undo {
					true => [u.st.addr, u.hist.addr],
					false => [0; 2],
				};
				let to = [
					(&m.qkv, big),
					(&m.z, side),
					(&m.a, w.a.addr),
					(&m.b, w.b.addr),
				];
				s.push(self.mul_all(&to, [act, w.ts.addr], n));
				let rates = [w.a.addr, w.b.addr, m.bias, m.coef, rate];
				let few = Self::few(n);
				let mut a = push(&[big, hist.addr, m.conv, heads], &[]);
				let conv = match few {
					true => (Kernel::Conv, n),
					false => {
						a.push(n as u32);
						(Kernel::ConvBig, n.div_ceil(RUN))
					}
				};
				s.push(vec![
					self.d(conv.0, a, self.dims.nqkv() / (8 * D), conv.1),
					self.d(Kernel::Rate, push(&rates, &[]), 1, n),
				]);
				let hist = self.hist(3, [big, hist.addr, hist0], n, false);
				if few {
					s.push(vec![
						self.recur([st.addr, heads, rate, out, st0], n, false),
						hist,
					]);
				} else {
					let m = w.blocks.addr;
					let inv = push(&[heads, rate, m], &[n as u32]);
					let go = push(&[st.addr, heads, m, out], &[n as u32]);
					s.push(vec![
						self.d(Kernel::RecurInv, inv, 16, n.div_ceil(RUN)),
						hist,
					]);
					s.push(vec![self.d(Kernel::RecurBig, go, 2 * self.dims.h, 1)]);
				}
				s.push(vec![self.act(DELTA, [out, side, m.norm], n)]);
				&m.o
			}
			Mixer::Attn { w: m, kv } => {
				let sides = self.sides();
				let to = [
					(&m.q, big),
					(&m.k, sides[0]),
					(&m.v, sides[1]),
					(&m.index, sides[2]),
				];
				s.push(self.mul_all(&to, [act, w.ts.addr], n));
				let (steps, then) = self.attention(m, kv, sides, n, slot, sparse);
				s.extend(steps);
				beside = then;
				s.push(vec![self.act(GATED, [out, big, 0], n)]);
				&m.o
			}
		};
		let kind = match Pipes::out16(&self.dims) && !self.coded {
			true => Kind::Out,
			false => Kind::Int8,
		};
		s.push(vec![self.mul(kind, wo, act, w.mixed.addr, n)]);
		let at = s.len() - 2;
		for (s, d) in s[at..].iter_mut().zip(beside) {
			s.push(d);
		}
		s.push(vec![self.inject(x, w.mixed.addr, None, w.part.addr, n)]);
		let xm = row(io.xm, self.dims.w * 4);
		// a piece's routed experts read this of all its positions
		let xq = match (&self.moe, Self::few(n)) {
			(Some(m), false) => [row(m.xq, self.dims.w), row(m.qs, 4)],
			_ => [act, w.ts.addr],
		};
		// the shared expert's activation is another one if it is f16
		let own = self.coded && !Self::few(n);
		s.extend(self.hc(&l.moe_hc, x, xm, row(io.part, 64), n));
		let router = self.mul(Kind::F32, &l.router, xm, w.logits.addr, n);
		let from = [xm, 0, l.switch];
		let (split, few_int8) = (l.code == Code::Trellis, Self::few(n) && !self.coded);
		let mut acts = match (split, Self::few(n)) {
			(true, true) => {
				vec![self.act_split(SWITCH, from, [act, w.gx.addr, w.gs.addr], n)]
			}
			_ => vec![self.act_to(SWITCH, from, xq, n)],
		};
		// (int4 experts of a few positions take f32, the shared expert int8)
		let xq = match (few_int8, split) {
			(true, true) => [act, w.gs.addr],
			(true, false) => {
				let to = [w.gx.addr, w.gs.addr];
				acts.push(self.act_to(PLAIN, [xm, 0, 0], to, n));
				to
			}
			_ => xq,
		};
		acts.push(router);
		s.push(acts);
		if own {
			let at = s.len() - 1;
			s[at].push(self.act(PLAIN, [xm, 0, 0], n));
		}
		let xq = if own { [act, w.ts.addr] } else { xq };
		let seen = few.map_or(0, |f| f.0);
		let mut a = vec![w.logits.addr, row(io.picks, self.dims.topk * 8), seen];
		let mut route = Kernel::Route;
		let mut base = Vec::new();
		if let Some((_, r)) = few.filter(|_| l.code == Code::Trellis) {
			route = Kernel::RouteKeep;
			a.extend([
				r.table + first as u64 * 8,
				r.claim + first as u64 * 4,
				r.land,
				r.landed,
				w.res.addr,
			]);
			base.push(first as u32);
		}
		let mut p = self.mul_all(&[(&l.gate, big), (&l.up, side)], xq, n);
		p.push(self.d(route, push(&a, &base), 1, n));
		s.push(p);
		s
	}

	/// Adds the MoE's output to rows `at..at + n` of the streams: `io.shared`,
	/// and `io.routed` if `routed`.
	pub fn last(&self, at: usize, n: usize, routed: bool) -> Steps<'_> {
		self.check(at, n);
		let row = |b: Buf, bytes: usize| b.addr + (at * bytes) as u64;
		let io = &self.io;
		vec![vec![self.inject(
			row(io.x, self.dims.hcw() * 4),
			row(io.shared, self.dims.w * 4),
			routed.then(|| row(io.routed, self.dims.w * 4)),
			row(io.part, 64),
			n,
		)]]
	}

	/// The final mixer over rows `at..at + n` of the streams: the output
	/// head's input in `io.xm`.
	pub fn mix(&self, at: usize, n: usize) -> Steps<'_> {
		self.mix_by(&self.mixer, at, n)
	}

	fn mix_by(&self, h: &Hc, at: usize, n: usize) -> Steps<'_> {
		self.check(at, n);
		let row = |b: Buf, bytes: usize| b.addr + (at * bytes) as u64;
		self.hc(
			h,
			row(self.io.x, self.dims.hcw() * 4),
			row(self.io.xm, self.dims.w * 4),
			0,
			n,
		)
	}

	/// The logits `[vocab]` f32 of rows `at..at + n` of `io.xm`, up to [`FEW`],
	/// at the address `y`.
	pub fn head(&self, at: usize, n: usize, y: u64) -> Steps<'_> {
		self.check(at, n);
		assert!(Self::few(n), "{n} positions");
		let x = self.io.xm.addr + (at * self.dims.w * 4) as u64;
		let act = vec![self.act(PLAIN, [x, 0, 0], n)];
		// (one row's writes hide behind the weights' reads; more do not)
		if n == 1 {
			return vec![
				act,
				vec![self.mul(Kind::Int8, &self.head, self.w.act.addr, y, n)],
			];
		}
		let all = n * self.head.rows as usize;
		vec![
			act,
			vec![self.mul(Kind::Int8, &self.head, self.w.act.addr, self.w.head.addr, n)],
			vec![self.copy(self.w.head.addr, y, all)],
		]
	}

	/// `n` floats from `from` in VRAM to `y` in host memory: the products'
	/// scattered writes of a few rows each would cross the bus line by line.
	fn copy(&self, from: u64, y: u64, n: usize) -> Disp<'_> {
		debug_assert!(n.is_multiple_of(4));
		let words = (n / 4) as u32;
		Disp {
			pipe: self.pipes.get(Kernel::Copy),
			bufs: Vec::new(),
			push: push(&[from, y], &[words]),
			grid: [words.div_ceil(256), 1, 1],
			args: None,
		}
	}

	/// [`Layers::head`] for one row, the tokens `parts` only, which start and end
	/// at multiples of 32. They go where they are among all.
	pub fn head_of(&self, at: usize, parts: &[std::ops::Range<usize>], y: u64) -> Steps<'_> {
		self.check(at, 1);
		let x = self.io.xm.addr + (at * self.dims.w * 4) as u64;
		let part = |r: &std::ops::Range<usize>| {
			let mut m = Mat {
				rows: r.len() as u32,
				..self.head
			};
			match &mut m.code {
				Some(c) => c.first = r.start as u32,
				None => {
					m.w += (r.start * self.dims.w) as u64;
					m.s += (r.start * 4) as u64;
				}
			}
			let y = y + (r.start * 4) as u64;
			self.mul(Kind::Int8, &m, self.w.act.addr, y, 1)
		};
		vec![
			vec![self.act(PLAIN, [x, 0, 0], 1)],
			parts.iter().map(part).collect(),
		]
	}

	/// Bytes of VRAM the layers' state and the work buffers take.
	pub fn vram(&self) -> u64 {
		let b = |b: &&Buf| b.ptr.is_null();
		self.bufs.iter().filter(b).map(|b| b.size).sum()
	}
}

impl Drop for Layers {
	fn drop(&mut self) {
		for b in self.bufs.drain(..) {
			self.card.free(b);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn tiles_cover_the_positions_and_fit_the_matrix() {
		// (rows, parts)
		for (rows, parts) in [
			(32, 1),
			(48, 1),
			(256, 4),
			(320, 4),
			(512, 1),
			(640, 1),
			(2048, 1),
			(10240, 1),
		] {
			for n in 1..=CHUNK {
				let np = Layers::at_once(n, rows, parts);
				// a pipeline of that size exists, and the last tile ends in
				// the buffers' room for it
				assert!(np <= TILE, "{n} {rows}");
				assert!(n.next_multiple_of(np) <= CHUNK + TILE);
				if n <= FEW {
					assert_eq!(np, n);
				} else {
					// as many rows as positions
					assert!(np.is_power_of_two() && np >= 16 && rows % np == 0);
				}
				for kind in [Kind::Int8, Kind::F16, Kind::Out] {
					if let Some((r, np)) = Pipes::tile(kind, n, rows as u32) {
						assert!(np <= TILEX && (rows as u32).is_multiple_of(r * SGX));
						assert!(n.next_multiple_of(np) <= CHUNK);
					}
				}
			}
		}
	}

	#[test]
	fn the_kernels_fit_the_models_of_the_family() {
		let flash = Dims::FLASH_NEXT;
		let qwen4 = Dims {
			w: 2048,
			nl: 40,
			rank: 256,
			h: 32,
			hq: 16,
			ne: 256,
			topk: 8,
			fe: 512,
			ngram_base: 10_000_000,
			..flash
		};
		assert!(flash.fit() && qwen4.fit());
		assert_eq!((flash.out(), flash.big()), (6144, 12288));
		assert_eq!(
			(heads_at_once(&qwen4), heads_at_once(&flash)),
			((8, 4), (6, 8))
		);
		assert!(!Dims { hq: 20, ..flash }.fit());
		// 48 subgroups do not fit a workgroup
		assert_eq!(act_spec(6144, 3, 0), [768, 24, 3, 0, 6144, 2048, 2]);
		assert_eq!(act_spec(320, 2, 1), [96, 3, 2, 1, 320, 64, 1]);
		assert_eq!(act_spec(2048, 0, 1), [512, 16, 0, 1, 2048, 2048, 1]);
	}

	#[test]
	fn push_constants_hold_low_words_first() {
		assert_eq!(push(&[0x1_0000_0002, 3], &[4]), [2, 1, 3, 0, 4]);
	}
}
