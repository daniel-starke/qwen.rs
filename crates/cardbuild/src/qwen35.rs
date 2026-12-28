//! Qwen3.8-27B (`qwen3_5`) for the discrete GPU: its float model on the card ([`Net`], the same as
//! [`crate::refm`] on the cores), reference points ([`write_ref`]), every matrix in every format
//! ([`bank`]) and the whole model with a format per matrix ([`trial`]). Its build is [`build`], that
//! of its DFlash2 drafter [`drafter`].
//!
//! A directory of reference points (f32, `s` positions of a text):
//!
//! | file | content |
//! |---|---|
//! | `config.json` | the checkpoint's; written last, marks the set complete |
//! | `head.bf16` | output head `[vocab][w]` |
//! | `TEXT/ids.txt`, `scored.txt` | as in [`crate::flash::refpts`] |
//! | `TEXT/H.f32`, `HM.f32` | the head's input `[s][w]`, of the main model and of the MTP layer (`s - 1`) |
//! | `TEXT/X.f32`, `L{l}.f32` | short texts: the embeddings, and the hidden states after layer `l` `[s][w]` |
//! | `TEXT/MF.f32`, `ML.f32` | short texts: the MTP layer's input and output `[s - 1][w]` |

pub mod build;
pub mod check;
pub mod drafter;
pub mod looped;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use quant::ltime::span;

use crate::flash::refpts::{self, Kl};
use crate::gptq;
use crate::gpu::{mode, At, El, Gpu, Steps};
use crate::la::{self, Acc};
use crate::qwen4::file::{self, Tensor};
use crate::qwen4::layer::{self, Dense};
use crate::qwen4::trellis::{self, Feedback};
use crate::qwen4::weights::{Mat, Solve};
use crate::refm::{self, Dims, CONV, D, DA};
use crate::st::Checkpoint;

/// Whether `ck` is a checkpoint of the family (`qwen3_5`); [`Dims::of`] tells whether its sizes are
/// ones the build takes.
pub fn is_model(ck: &Checkpoint) -> bool {
	ck.config.get("model_type").and_then(|v| v.str()) == Some("qwen3_5")
}

/// Positions of the feed-forward part, and queries of the attention, that are computed at once.
pub(crate) const CHUNK: usize = 4096;
/// Texts up to this length have their hidden states in the reference points.
pub(crate) const SHORT: usize = 4096;

/// A matrix `[n][k]` of a layer, and which of the layer's four inputs ([`taps`]) it reads.
pub struct Matrix {
	pub name: &'static str,
	pub tensor: &'static str,
	pub n: usize,
	pub k: usize,
	pub(crate) tap: usize,
}

/// The widths of what a layer's matrices read: the mixer's projections, its output projection,
/// gate and up, down.
pub fn taps(d: &Dims) -> [usize; 4] {
	[d.w, d.wo(), d.w, d.ff]
}

/// The matrices of a layer.
pub fn matrices(d: &Dims, attn: bool) -> Vec<Matrix> {
	let t = taps(d);
	let m = |name, tensor, n, tap: usize| Matrix {
		name,
		tensor,
		n,
		k: t[tap],
		tap,
	};
	let (w, ff) = (d.w, d.ff);
	let mixer = match attn {
		true => vec![
			m("attn.q", "self_attn.q_proj", 2 * d.hq * DA, 0),
			m("attn.k", "self_attn.k_proj", d.kv(), 0),
			m("attn.v", "self_attn.v_proj", d.kv(), 0),
			m("attn.o", "self_attn.o_proj", w, 1),
		],
		false => vec![
			m("delta.qkv", "linear_attn.in_proj_qkv", d.nqkv(), 0),
			m("delta.z", "linear_attn.in_proj_z", d.wo(), 0),
			m("delta.a", "linear_attn.in_proj_a", d.h, 0),
			m("delta.b", "linear_attn.in_proj_b", d.h, 0),
			m("delta.o", "linear_attn.out_proj", w, 1),
		],
	};
	let mlp = [
		m("mlp.gate", "mlp.gate_proj", ff, 2),
		m("mlp.up", "mlp.up_proj", ff, 2),
		m("mlp.down", "mlp.down_proj", w, 3),
	];
	mixer.into_iter().chain(mlp).collect()
}

/// The tensors' prefix of layer `l` (`d.nl`: the MTP layer).
fn prefix(d: &Dims, l: usize) -> String {
	match l == d.nl {
		true => "mtp.layers.0".into(),
		false => format!("model.language_model.layers.{l}"),
	}
}

/// Whether layer `l` (`d.nl`: the MTP layer) is an attention layer.
pub(crate) fn is_attn(d: &Dims, l: usize) -> bool {
	l == d.nl || d.is_attn(l)
}

/// How an input is rounded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
	Float,
	/// int8 after the Hadamard transform, a scale per row
	Row,
	/// the same with a scale per block of the transform ([`la::block`])
	Block,
}

/// What a layer has beside its matrices: name, row width and values, as [`small_at`] reads them.
pub type Small = Vec<(&'static str, usize, Vec<f32>)>;

/// The names and widths in [`Small`].
pub(crate) fn small_names(d: &Dims, attn: bool) -> Vec<(&'static str, usize)> {
	match attn {
		true => vec![
			("mixer_norm", d.w),
			("mlp_norm", d.w),
			("attn.q_norm", DA),
			("attn.k_norm", DA),
		],
		false => vec![
			("mixer_norm", d.w),
			("mlp_norm", d.w),
			("delta.conv", CONV),
			("delta.dt_bias", d.h),
			("delta.a_coef", d.h),
			("delta.norm", D),
		],
	}
}

/// The vectors of layer `l` (`nl`: the MTP layer).
fn small(ck: &Checkpoint, l: usize) -> Result<Small, String> {
	let d = Dims::of(ck)?;
	small_at(ck, &d, is_attn(&d, l), &prefix(&d, l))
}

/// Those of a layer whose tensors' names start with `p`, in a model of the sizes `d`.
pub fn small_at(ck: &Checkpoint, d: &Dims, attn: bool, p: &str) -> Result<Small, String> {
	let nq = d.nqkv();
	let norm = |n: &str, k: usize| refm::norm_w(ck, &format!("{p}.{n}.weight"), k);
	let v = |n: &str, k: usize| ck.vec(&format!("{p}.linear_attn.{n}"), k);
	let of = |n: &str, k: usize| match n {
		"mixer_norm" => norm("input_layernorm", k),
		"mlp_norm" => norm("post_attention_layernorm", k),
		"attn.q_norm" => norm("self_attn.q_norm", k),
		"attn.k_norm" => norm("self_attn.k_norm", k),
		"delta.conv" => v("conv1d.weight", nq * k),
		"delta.dt_bias" => v("dt_bias", k),
		"delta.a_coef" => Ok(v("A_log", k)?.iter().map(|a| -a.exp()).collect()),
		_ => v("norm.weight", k),
	};
	small_names(d, attn)
		.into_iter()
		.map(|(n, k)| Ok((n, k, of(n, k)?)))
		.collect()
}

/// What a layer has beside its matrices, in VRAM.
pub struct Consts {
	attn: bool,
	ln1: At,
	ln2: At,
	/// convolution, bias, coefficients, norm; or the norms of q and k, cosines and sines
	c: [At; 4],
}

/// The weights are f16 and the product's are too ([`Steps::mul`]), far faster than in f32.
pub(crate) const HALF: u32 = 1 << 31;

/// Where the matrices are, as [`matrices`] has them, and [`mode::BF`], [`HALF`] or 0 for f32.
pub type Weights = Vec<(At, u32)>;

/// What a layer does otherwise than in a model that writes text.
#[derive(Clone, Copy, Default)]
pub struct Way {
	/// Its attention sees all positions, not only those before.
	pub full: bool,
	/// Its delta-net goes from the last position to the first: the positions' numbers in that order,
	/// u32.
	pub back: Option<At>,
	pub refiner: Option<Refiner>,
}

/// Learned keys and values that the mixer's queries read beside the sequence, for an update of the
/// mixer's result.
#[derive(Clone, Copy)]
pub struct Refiner {
	/// `[heads][ROWS][width]`, the width that of the mixer's query heads; the keys for a score
	/// divided by 16, the values with their scale
	pub k: At,
	pub v: At,
	/// The first position that is updated.
	pub from: usize,
}

impl Refiner {
	pub const ROWS: usize = 16;
}

/// Per scored position the KL divergence, and whether the arg max agrees.
pub(crate) type Scores = Vec<(f64, bool)>;

/// The card and the layers' forward on it, for a model of the sizes `d`.
pub struct Net {
	g: Gpu,
	pub d: Dims,
	/// The matrices are folded (Loyal-6GB's, [`crate::loyal`]): each reads its input in the
	/// Hadamard transform's basis, in blocks of this many values.
	pub fold: Option<usize>,
}

impl Net {
	pub fn new(d: Dims) -> Result<Net, String> {
		Ok(Net {
			g: Gpu::new()?,
			d,
			fold: None,
		})
	}

	pub fn g(&mut self) -> &mut Gpu {
		&mut self.g
	}

	/// The card with nothing in its memory.
	pub fn into_gpu(mut self) -> Gpu {
		self.g.clear();
		self.g
	}

	/// Those that `small` has of a layer, for texts of up to `most` positions.
	pub fn consts(&mut self, small: &Small, most: usize) -> Result<Consts, String> {
		let g = &mut self.g;
		let at = small
			.iter()
			.map(|s| g.put(&s.2))
			.collect::<Result<Vec<_>, _>>()?;
		let c = match at[2..] {
			[q, k] => {
				let f = refm::inv_freq();
				let cs: Vec<f32> = (0..most)
					.flat_map(|p| f.map(|w| (p as f64 * w).sin_cos()))
					.flat_map(|(s, c)| [c as f32, s as f32])
					.collect();
				let cs = g.put(&cs)?;
				[q, k, cs, cs]
			}
			[conv, bias, coef, norm] => [conv, bias, coef, norm],
			_ => return Err("a layer has 4 or 6 vectors".into()),
		};
		Ok(Consts {
			attn: at.len() == 4,
			ln1: at[0],
			ln2: at[1],
			c,
		})
	}

	/// The checkpoint's matrices of layer `l`, bf16.
	fn float(&mut self, ck: &Checkpoint, l: usize) -> Result<Weights, String> {
		let d = self.d;
		self.float_at(ck, is_attn(&d, l), &prefix(&d, l))
	}

	/// The matrices of a layer whose tensors' names start with `p`, for products with f16 weights.
	pub fn half_at(&mut self, ck: &Checkpoint, attn: bool, p: &str) -> Result<Weights, String> {
		let ms = matrices(&self.d, attn);
		let put = |m: &Matrix| {
			let w = ck.mat(&format!("{p}.{}.weight", m.tensor), m.n, m.k)?;
			self.put_mat(&w, m.n)
		};
		ms.iter().map(put).collect()
	}

	/// The same as the checkpoint has them, bf16.
	pub fn float_at(&mut self, ck: &Checkpoint, attn: bool, p: &str) -> Result<Weights, String> {
		let d = self.d;
		let mut out = Vec::new();
		for m in matrices(&d, attn) {
			let mut b = vec![0u8; m.n * m.k * 2];
			let n = format!("{p}.{}.weight", m.tensor);
			if ck.dtype(&n)? != "BF16" {
				return Err(format!("{n}: {}, expected BF16", ck.dtype(&n)?));
			}
			ck.read_into(&n, &mut b)?;
			out.push((self.g.put(&b)?, mode::BF));
		}
		Ok(out)
	}

	/// `y[n][rows] = x[n][k] w[rows][k]^T`; `x` and `y` have room for a multiple of 64 positions.
	pub fn mul(s: &mut Steps, x: At, w: (At, u32), y: At, [n, rows, k]: [usize; 3]) {
		match w.1 {
			HALF => s.mul(x, w.0, y, [n, rows, k]),
			m => s.gemm((x, k), (w.0, k), (y, rows), [n, rows, k], m),
		};
	}

	/// [`put_mat`].
	pub fn put_mat(&mut self, w: &[f32], rows: usize) -> Result<(At, u32), String> {
		put_mat(&mut self.g, w, rows)
	}

	/// `x` `[n][k]` as `act` rounds it, in `r`; with `fold`, transformed in blocks of that many.
	pub(crate) fn rounded(
		s: &mut Steps,
		x: At,
		r: At,
		[n, k]: [usize; 2],
		act: Act,
		fold: Option<usize>,
	) -> At {
		if let Some(f) = fold {
			s.then().hadamard_in(x, r, n, k, f, false).then();
			match act {
				Act::Float => {}
				Act::Row => _ = s.act8(r, n * k, k).then(),
				Act::Block => _ = s.act8(r, n * k, f).then(),
			}
			return r;
		}
		let b = match act {
			Act::Float => return x,
			Act::Row => k,
			Act::Block => la::block(k),
		};
		s.then().hadamard(x, r, n, k, false).then();
		s.act8(r, n * k, b).then().hadamard(r, r, n, k, false);
		s.then();
		r
	}

	/// Adds the second moments of `x`, transformed, to those at `grams`.
	fn tap(s: &mut Steps, x: At, r: At, [n, k]: [usize; 2], grams: Option<&[At; 4]>, t: usize) {
		if let Some(g) = grams {
			Self::moments(s, x, r, [n, k], g[t]);
		}
	}

	/// Room that [`Net::moments`] needs to work in for `n` values.
	pub(crate) fn room(n: usize) -> usize {
		n + n / 2
	}

	/// Adds those of `x` `[n][k]` to `to`; `x` has room for a multiple of 64 rows, `r` [`Net::room`]
	/// for them.
	pub(crate) fn moments(s: &mut Steps, x: At, r: At, [n, k]: [usize; 2], to: At) {
		let all = n.next_multiple_of(64);
		s.then().hadamard(x, r, n, k, false);
		let rest = [None, None, Some(r.plus(n * k)), None];
		s.el(El::Zero, rest, [all - n, k], [0, 0]).then();
		let halves = r.plus(all * k);
		s.el(
			El::Halves,
			[Some(r), None, Some(halves), None],
			[all, k / 2],
			[0, 0],
		);
		s.then().gram_half(halves, to, all, k).then();
	}

	/// A layer over the sequence `x` `[n][w]` from zero state, in place.
	pub(crate) fn layer(
		&mut self,
		c: &Consts,
		ws: &Weights,
		act: &[Act; 4],
		x: &mut [f32],
		grams: Option<&[At; 4]>,
	) -> Result<(), String> {
		let start = self.g.mark();
		let xs = self.g.put(x)?;
		self.over(c, ws, act, (xs, x.len() / self.d.w), grams, &Way::default())?;
		self.g.download_to(xs, x)?;
		self.g.reset(&start);
		Ok(())
	}

	/// A layer over the `n` rows `xs` `[n][w]` in VRAM from zero state, in place.
	pub fn over(
		&mut self,
		c: &Consts,
		ws: &Weights,
		act: &[Act; 4],
		(xs, n): (At, usize),
		grams: Option<&[At; 4]>,
		way: &Way,
	) -> Result<(), String> {
		let d = self.d;
		let (w, ff, wo, nq, t) = (d.w, d.ff, d.wo(), d.nqkv(), taps(&d));
		let (hq, hkv, nh) = (d.hq, d.hkv, d.h);
		let (fold, g) = (self.fold, &mut self.g);
		// (the positions a product reads and writes)
		let all = n.next_multiple_of(64);
		let start = g.mark();
		let y = g.alloc(all.min(CHUNK) * w)?;
		let keep = g.mark();
		// the mixer
		let r = g.alloc(Self::room(all * wo))?;
		let (xn, o) = (g.alloc(all * w)?, g.alloc(all * wo)?);
		let mut s = Steps::default();
		s.norm((xs, w), (c.ln1, 1), xn, [n, w]);
		// (the rows `a` of so many values in the delta-net's order, or back)
		let turned = |s: &mut Steps, g: &mut Gpu, a: At, k: usize| -> Result<At, String> {
			let Some(back) = way.back.filter(|_| !c.attn) else {
				return Ok(a);
			};
			let to = g.alloc(all * k)?;
			let at = [Some(a), Some(back), Some(to), None];
			s.then().el(El::Gather, at, [n, k], [0, 0]).then();
			Ok(to)
		};
		let xn = turned(&mut s, g, xn, w)?;
		// the queries of the refiner: where, how far apart a head's rows and the heads are, a head's
		// width
		let refined;
		Self::tap(&mut s, xn, r, [n, t[0]], grams, 0);
		let xa = Self::rounded(&mut s, xn, r, [n, w], act[0], fold);
		let ms = matrices(&d, c.attn);
		let m0 = |s: &mut Steps, i: usize, to: At| {
			let nk = ms[i].n;
			Self::mul(s, xa, ws[i], to, [n, nk, w]);
		};
		let iout = if c.attn { 3 } else { 4 };
		if c.attn {
			let (qg, q) = (g.alloc(all * 2 * wo)?, g.alloc(n * wo)?);
			let kv = hkv * DA;
			let (k0, k, v) = (g.alloc(all * kv)?, g.alloc(n * kv)?, g.alloc(all * kv)?);
			s.then();
			m0(&mut s, 0, qg);
			m0(&mut s, 1, k0);
			m0(&mut s, 2, v);
			s.then()
				.norm_turn((qg, 2 * DA), c.c[0], c.c[2], q, [n, hq, DA])
				.norm_turn((k0, DA), c.c[1], c.c[2], k, [n, hkv, DA]);
			refined = (q, DA, n * DA, DA);
			let one = n * n.min(CHUNK);
			let heads = (g.free().1 as usize / (4 * one) / 2).clamp(1, hq);
			let sc = (0..heads)
				.map(|_| g.alloc(one))
				.collect::<Result<Vec<_>, _>>()?;
			for t0 in (0..n).step_by(CHUNK) {
				let m = CHUNK.min(n - t0);
				for h0 in (0..hq).step_by(heads) {
					let hs = h0..(h0 + heads).min(hq);
					s.then();
					for h in hs.clone() {
						let kh = h / (hq / hkv);
						let q = (q.plus((h * n + t0) * DA), DA);
						let k = (k.plus(kh * n * DA), DA);
						s.gemm(q, k, (sc[h - h0], n), [m, n, DA], 0);
					}
					s.then();
					for h in hs.clone() {
						match way.full {
							true => s.soft_all(sc[h - h0], [m, n]),
							false => s.soft_causal(sc[h - h0], t0, [m, n]),
						};
					}
					s.then();
					for h in hs {
						let v = (v.plus(h / (hq / hkv) * DA), hkv * DA);
						let o = (o.plus(t0 * wo + h * DA), wo);
						s.gemm((sc[h - h0], n), v, o, [m, DA, n], mode::TB);
					}
				}
			}
			let gate = [Some(o), Some(qg.plus(DA)), Some(o), None];
			s.then().el(El::Gate, gate, [n, wo], [DA, 2 * DA]);
		} else {
			let (qkv, cv) = (g.alloc(all * nq)?, g.alloc(n * nq)?);
			let (z, a) = (g.alloc(all * wo)?, g.alloc(n * wo)?);
			let (pa, pb) = (g.alloc(n * nh)?, g.alloc(n * nh)?);
			let gate = [Some(o), Some(z), Some(o), None];
			s.then();
			m0(&mut s, 0, qkv);
			m0(&mut s, 1, z);
			m0(&mut s, 2, pa);
			m0(&mut s, 3, pb);
			s.then()
				.conv(qkv, c.c[0], cv, [n, nq])
				.then()
				.recur([cv, pa, pb, c.c[1], c.c[2], a], n, nh)
				.then()
				.norm((a, D), (c.c[3], 1), o, [n * nh, D])
				.then()
				.el(El::GateSilu, gate, [n, wo], [0, 0]);
			let q = g.alloc(if way.refiner.is_some() { n * w } else { 0 })?;
			if way.refiner.is_some() {
				s.conv_queries(qkv, c.c[0], q, [n, nq]);
			}
			refined = (q, w, D, D);
		}
		let more = match way.refiner {
			None => None,
			Some(f) => {
				let (q, ld, next, k) = refined;
				let u = g.alloc(all * w)?;
				let sc = g.alloc(w / k * n * Refiner::ROWS)?;
				let one = |h: usize| (sc.plus(h * n * Refiner::ROWS), Refiner::ROWS);
				let of = |a: At, h: usize| (a.plus(h * Refiner::ROWS * k), k);
				s.then();
				for h in 0..w / k {
					let dims = [n, Refiner::ROWS, k];
					s.gemm((q.plus(h * next), ld), of(f.k, h), one(h), dims, 0);
				}
				s.then().soft_all(sc, [w / k * n, Refiner::ROWS]).then();
				for h in 0..w / k {
					let dims = [n, k, Refiner::ROWS];
					s.gemm(one(h), of(f.v, h), (u.plus(h * k), w), dims, mode::TB);
				}
				Some((turned(&mut s, g, u, w)?, f.from))
			}
		};
		let o = turned(&mut s, g, o, wo)?;
		Self::tap(&mut s, o, r, [n, t[1]], grams, 1);
		let oa = Self::rounded(&mut s, o, r, [n, wo], act[1], fold);
		for t0 in (0..n).step_by(CHUNK) {
			let m = CHUNK.min(n - t0);
			s.then();
			Self::mul(&mut s, oa.plus(t0 * wo), ws[iout], y, [m, w, wo]);
			let add = [Some(y), None, Some(xs.plus(t0 * w)), None];
			s.then().el(El::Add, add, [m, w], [0, 0]);
		}
		if let Some((u, from)) = more {
			let add = [Some(u.plus(from * w)), None, Some(xs.plus(from * w)), None];
			s.then().el(El::Add, add, [n - from, w], [0, 0]);
		}
		g.run(&s)?;
		g.reset(&keep);
		// the feed-forward part
		let most = all.min(CHUNK);
		let (xn, r) = (g.alloc(most * w)?, g.alloc(Self::room(most * ff))?);
		let (gt, up) = (g.alloc(most * ff)?, g.alloc(most * ff)?);
		let [gate, u, d] = [ws[iout + 1], ws[iout + 2], ws[iout + 3]];
		let mut s = Steps::default();
		for t0 in (0..n).step_by(CHUNK) {
			let (m, xs) = (CHUNK.min(n - t0), xs.plus(t0 * w));
			s.then().norm((xs, w), (c.ln2, 1), xn, [m, w]);
			Self::tap(&mut s, xn, r, [m, t[2]], grams, 2);
			let xa = Self::rounded(&mut s, xn, r, [m, w], act[2], fold);
			let act1 = [Some(gt), Some(up), Some(up), None];
			s.then();
			Self::mul(&mut s, xa, gate, gt, [m, ff, w]);
			Self::mul(&mut s, xa, u, up, [m, ff, w]);
			s.then().el(El::Act, act1, [m, ff], [ff, 0]);
			Self::tap(&mut s, up, r, [m, t[3]], grams, 3);
			let da = Self::rounded(&mut s, up, r, [m, ff], act[3], fold);
			s.then();
			Self::mul(&mut s, da, d, y, [m, w, ff]);
			s.then()
				.el(El::Add, [Some(y), None, Some(xs), None], [m, w], [0, 0]);
		}
		g.run(&s)?;
		g.reset(&start);
		Ok(())
	}

	/// [`Net::layer`] over sequences of these lengths, one after the other in `x`.
	fn layers(
		&mut self,
		c: &Consts,
		w: &Weights,
		act: &[Act; 4],
		mut x: &mut [f32],
		pieces: &[usize],
		grams: Option<&[At; 4]>,
	) -> Result<(), String> {
		for &n in pieces {
			let (a, b) = x.split_at_mut(n * self.d.w);
			self.layer(c, w, act, a, grams)?;
			x = b;
		}
		Ok(())
	}

	/// [`products`].
	fn products(
		&mut self,
		x: &[f32],
		k: usize,
		ws: &[((At, u32), usize)],
		gram: Option<At>,
	) -> Result<Vec<Vec<f32>>, String> {
		products(&mut self.g, x, k, ws, gram)
	}

	/// [`scores`] of logits as they are.
	pub(crate) fn kl(
		&mut self,
		bf: &Head,
		head: Option<&[f32]>,
		p: &[f32],
		qs: &[&[f32]],
		rows: &[usize],
	) -> Result<Vec<Scores>, String> {
		scores(&mut self.g, (self.d.w, None), (bf, head), p, qs, rows)
	}
}

/// `x[n][k] w[rows][k]^T` for each of `ws`, weights from [`put_mat`] and their rows; adds the second
/// moments of `x`, transformed, to `gram`.
fn products(
	g: &mut Gpu,
	x: &[f32],
	k: usize,
	ws: &[((At, u32), usize)],
	gram: Option<At>,
) -> Result<Vec<Vec<f32>>, String> {
	let n = x.len() / k;
	let mut out: Vec<_> = ws.iter().map(|w| vec![0f32; n * w.1]).collect();
	for t0 in (0..n).step_by(CHUNK) {
		let m = CHUNK.min(n - t0);
		let (all, mark) = (m.next_multiple_of(64), g.mark());
		let xa = g.alloc(all * k)?;
		g.upload(xa, &x[t0 * k..][..m * k])?;
		let mut s = Steps::default();
		let mut ys = Vec::new();
		for &(w, rows) in ws {
			let y = g.alloc(all * rows)?;
			Net::mul(&mut s, xa, w, y, [m, rows, k]);
			ys.push(y);
		}
		if let Some(to) = gram {
			let r = g.alloc(Net::room(all * k))?;
			Net::moments(&mut s, xa, r, [m, k], to);
		}
		g.run(&s)?;
		for ((y, o), w) in ys.iter().zip(&mut out).zip(ws) {
			g.download_to(*y, &mut o[t0 * w.1..][..m * w.1])?;
		}
		g.reset(&mark);
	}
	Ok(out)
}

/// `w` `[rows][k]` in VRAM, as f16 if a product with such weights takes it.
pub(crate) fn put_mat(g: &mut Gpu, w: &[f32], rows: usize) -> Result<(At, u32), String> {
	match rows.is_multiple_of(256) {
		true => Ok((g.put(&halves(w))?, HALF)),
		false => Ok((g.put(w)?, 0)),
	}
}

/// `w` in f16.
pub(crate) fn halves(w: &[f32]) -> Vec<u16> {
	let mut h = vec![0u16; w.len()];
	let p = h.as_mut_ptr() as usize;
	const PART: usize = 1 << 18;
	quant::par_for(w.len().div_ceil(PART), |i| {
		let w = &w[i * PART..((i + 1) * PART).min(w.len())];
		// SAFETY: a part is one task's
		let h = unsafe { std::slice::from_raw_parts_mut((p as *mut u16).add(i * PART), w.len()) };
		quant::f32_to_f16_slice(w, h);
	});
	h
}

/// Zeros for the second moments of inputs this wide.
pub(crate) fn no_moments(g: &mut Gpu, widths: &[usize]) -> Result<Vec<At>, String> {
	let mut s = Steps::default();
	let mut at = Vec::new();
	for &k in widths {
		let a = g.alloc(k * k)?;
		s.el(El::Zero, [None, None, Some(a), None], [k, k], [0, 0]);
		at.push(a);
	}
	g.run(&s)?;
	Ok(at)
}

/// The moments `[k][k]` at `a`, of which the card has the lower triangle.
pub(crate) fn summed(g: &mut Gpu, a: At, k: usize) -> Result<Vec<f32>, String> {
	let mut h: Vec<f32> = g.download(a, k * k)?;
	let p = h.as_mut_ptr() as usize;
	quant::par_for(k, |i| {
		let h = p as *mut f32;
		// SAFETY: writes above the diagonal, a row a task, and reads below it
		(i + 1..k).for_each(|j| unsafe { *h.add(i * k + j) = *h.add(j * k + i) });
	});
	Ok(h)
}

/// The encoder's feedback from the moments `[k][k]` at `a`.
pub(crate) fn feedback_of(g: &mut Gpu, a: At, k: usize) -> Result<Feedback, String> {
	feedback(&summed(g, a, k)?, k)
}

/// The scores of the logits of the rows `rows` of each of `qs` `[s][w]` through `head` (none: the
/// reference's) against those of `p` through the reference's head `bf`. With `cap` `(c, m)` a logit
/// `x` counts as `c tanh(m x / c)`.
pub(crate) fn scores(
	g: &mut Gpu,
	(w, cap): (usize, Option<(f32, f32)>),
	(bf, head): (&Head, Option<&[f32]>),
	p: &[f32],
	qs: &[&[f32]],
	rows: &[usize],
) -> Result<Vec<Scores>, String> {
	const ROWS: usize = 256;
	let (v, e) = (bf.rows(w), bf.size());
	let start = g.mark();
	// (a half's bytes stay below what one allocation may have)
	let half = v.div_ceil(2);
	let cut = |i: usize| i * half..((i + 1) * half).min(v);
	let (mut want, mut ours) = (Vec::new(), Vec::new());
	for i in 0..2 {
		if let Some(h) = head {
			ours.push((g.put(&h[cut(i).start * w..cut(i).end * w])?, 0));
		}
		want.push((
			g.put(&bf.bytes[cut(i).start * e * w..cut(i).end * e * w])?,
			bf.mode(),
		));
	}
	if head.is_none() {
		ours.clone_from(&want);
	}
	let x = g.alloc(ROWS * w)?;
	let (lp, lq) = (g.alloc(ROWS * v)?, g.alloc(ROWS * v)?);
	let o = g.alloc(ROWS * 2)?;
	let mut out = vec![Vec::with_capacity(rows.len()); qs.len()];
	for rows in rows.chunks(ROWS) {
		let n = rows.len();
		let logits = |g: &mut Gpu, h: &[f32], m: &[(At, u32)], to: At| {
			let part = rows.iter().flat_map(|&r| &h[r * w..][..w]);
			g.upload(x, &part.copied().collect::<Vec<f32>>())?;
			let mut s = Steps::default();
			for (i, m) in m.iter().enumerate() {
				let to = (to.plus(cut(i).start), v);
				s.gemm((x, w), (m.0, w), to, [n, cut(i).len(), w], m.1);
			}
			if let Some((c, m)) = cap {
				let by = [c, m / c].map(|v| v.to_bits() as usize);
				s.then()
					.el(El::Cap, [Some(to), None, Some(to), None], [n, v], by);
			}
			g.run(&s)
		};
		logits(g, p, &want, lp)?;
		for (q, out) in qs.iter().zip(&mut out) {
			logits(g, q, &ours, lq)?;
			g.run(Steps::default().kl(lp, lq, o, [n, v]))?;
			let k: Vec<f32> = g.download(o, 2 * n)?;
			out.extend(k.chunks_exact(2).map(|k| (k[0] as f64, k[1] == 1.0)));
		}
	}
	g.reset(&start);
	Ok(out)
}

/// The output head of a set of reference points: `head.f32` if it has one, else `head.bf16`.
pub struct Head {
	pub bytes: Vec<u8>,
	pub f32: bool,
}

impl Head {
	pub fn read(dir: &Path) -> Result<Head, String> {
		let f = dir.join("head.f32");
		let (p, f32) = match f.exists() {
			true => (f, true),
			false => (dir.join("head.bf16"), false),
		};
		let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
		Ok(Head { bytes, f32 })
	}

	/// Bytes of a value.
	fn size(&self) -> usize {
		if self.f32 {
			4
		} else {
			2
		}
	}

	/// How [`Steps::gemm`] reads it.
	fn mode(&self) -> u32 {
		if self.f32 {
			0
		} else {
			mode::BF
		}
	}

	/// The rows of `w` values.
	pub fn rows(&self, w: usize) -> usize {
		self.bytes.len() / (self.size() * w)
	}

	/// Its values.
	pub fn floats(&self) -> Vec<f32> {
		match self.f32 {
			true => get_bytes(&self.bytes),
			false => {
				let of = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
				self.bytes.chunks_exact(2).map(of).collect()
			}
		}
	}
}

/// A text to check on.
pub struct Text {
	pub name: String,
	pub ids: Vec<u32>,
	/// positions whose next token counts
	pub scored: Vec<usize>,
}

impl Text {
	/// From a file of ids, and one of 0 or 1 per position.
	pub fn read(name: &str, ids: &Path, scored: Option<&Path>) -> Result<Text, String> {
		let get = |p: &Path| {
			let s = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
			refpts::parse_ids(&s)
		};
		let ids = get(ids)?;
		let scored = match scored {
			None => (0..ids.len()).collect(),
			Some(p) => {
				let v = get(p)?;
				if v.len() != ids.len() {
					return Err(format!("{}: does not fit the ids", p.display()));
				}
				(0..v.len()).filter(|&i| v[i] != 0).collect()
			}
		};
		Ok(Text {
			name: name.into(),
			ids,
			scored,
		})
	}

	/// One of the reference points in `dir`.
	pub fn open(dir: &Path, name: &str) -> Result<Text, String> {
		let d = dir.join(name);
		let s = d.join("scored.txt");
		Text::read(name, &d.join("ids.txt"), s.exists().then_some(&s))
	}

	/// Writes `ids.txt` and, if not every position counts, `scored.txt` to the text's directory in
	/// `out`, which it returns.
	pub(crate) fn save(&self, out: &Path) -> Result<PathBuf, String> {
		let d = out.join(&self.name);
		std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
		let list = |f: &str, v: Vec<String>| {
			let p = d.join(f);
			std::fs::write(&p, v.join(" ") + "\n").map_err(|e| format!("{}: {e}", p.display()))
		};
		list("ids.txt", self.ids.iter().map(u32::to_string).collect())?;
		if self.scored.len() < self.ids.len() {
			let on = |i| (self.scored.binary_search(&i).is_ok() as u8).to_string();
			list("scored.txt", (0..self.ids.len()).map(on).collect())?;
		}
		Ok(d)
	}
}

/// The head's inputs `[..][w]` that the reference points `dir` have for `texts`, one after the other, and
/// the rows of them that count.
pub(crate) fn wanted(
	dir: &Path,
	texts: &[Text],
	w: usize,
) -> Result<(Vec<f32>, Vec<usize>), String> {
	let (mut want, mut rows) = (Vec::new(), Vec::new());
	for t in texts {
		let at = want.len() / w;
		rows.extend(t.scored.iter().map(|r| at + r));
		want.extend(get(&dir.join(&t.name).join("H.f32"))?);
	}
	Ok((want, rows))
}

pub(crate) fn put(p: &Path, v: &[f32]) -> Result<(), String> {
	// SAFETY: f32 has no padding and any alignment suits bytes
	let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) };
	crate::qwen4::cal::put(p, b)
}

/// A file of f32 values.
pub(crate) fn get(p: &Path) -> Result<Vec<f32>, String> {
	let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
	Ok(get_bytes(&b))
}

fn get_bytes(b: &[u8]) -> Vec<f32> {
	let f = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
	b.chunks_exact(4).map(f).collect()
}

/// The MTP layer's input `[s - 1][w]` from the head's input `h` of the main model.
fn fuse(ck: &Checkpoint, h: &[f32], ids: &[u32]) -> Result<Vec<f32>, String> {
	let w = Dims::of(ck)?.w;
	let s = ids.len() - 1;
	let norm = |n: &str| refm::norm_w(ck, &format!("mtp.pre_fc_norm_{n}.weight"), w);
	let e = refm::rmsnorm(
		&embeddings(ck, ids[1..].iter().copied())?,
		w,
		&norm("embedding")?,
	);
	let h = refm::rmsnorm(&h[..s * w], w, &norm("hidden")?);
	let rows = e.chunks_exact(w).zip(h.chunks_exact(w));
	let x: Vec<f32> = rows.flat_map(|(e, h)| e.iter().chain(h)).copied().collect();
	let fc = ck.mat("mtp.fc.weight", w, 2 * w)?;
	Ok(la::linear(&x, s, 2 * w, &fc, w))
}

/// The rows `ids` of a checkpoint's embeddings, `[ids][w]`.
pub(crate) fn embeddings(
	ck: &Checkpoint,
	ids: impl Iterator<Item = u32>,
) -> Result<Vec<f32>, String> {
	let name = "model.language_model.embed_tokens.weight";
	let &[v, w] = ck.shape(name)? else {
		return Err(format!("{name}: not a matrix"));
	};
	let b = ck.bytes(name, 0, v)?;
	let mut x = Vec::new();
	for i in ids {
		let row = b[i as usize * 2 * w..][..2 * w].chunks_exact(2);
		x.extend(row.map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)));
	}
	Ok(x)
}

/// The sizes of the model whose reference points or build `dir` has (its `config.json`).
pub fn dims_in(dir: &Path) -> Result<Dims, String> {
	let p = dir.join("config.json");
	let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
	Dims::from_config(&crate::st::parse_json(&b)?)
}

/// Write the reference points of `texts` to `out`.
pub fn write_ref(
	ck: &Checkpoint,
	out: &Path,
	texts: &[Text],
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let short = |t: &Text| t.ids.len() <= SHORT;
	let mut xs = Vec::new();
	for t in texts {
		let d = t.save(out)?;
		let x = embeddings(ck, t.ids.iter().copied())?;
		if short(t) {
			put(&d.join("X.f32"), &x)?;
		}
		xs.push(x);
	}
	let most = texts.iter().map(|t| t.ids.len()).max().ok_or("no text")?;
	let (float, dm) = ([Act::Float; 4], Dims::of(ck)?);
	let mut net = Net::new(dm)?;
	for l in 0..dm.nl {
		let t0 = Instant::now();
		let mark = net.g().mark();
		let (c, w) = (net.consts(&small(ck, l)?, most)?, net.float(ck, l)?);
		for (t, x) in texts.iter().zip(&mut xs) {
			net.layer(&c, &w, &float, x, None)?;
			if short(t) {
				put(&out.join(&t.name).join(format!("L{l}.f32")), x)?;
			}
		}
		net.g().reset(&mark);
		log(&format!("layer {l}: {:.1} s", t0.elapsed().as_secs_f64()));
	}
	let (c, w) = (net.consts(&small(ck, dm.nl)?, most)?, net.float(ck, dm.nl)?);
	for (t, x) in texts.iter().zip(&xs) {
		let d = out.join(&t.name);
		let h = refm::final_norm(ck, x)?;
		put(&d.join("H.f32"), &h)?;
		let mut x = fuse(ck, &h, &t.ids)?;
		if short(t) {
			put(&d.join("MF.f32"), &x)?;
		}
		net.layer(&c, &w, &float, &mut x, None)?;
		if short(t) {
			put(&d.join("ML.f32"), &x)?;
		}
		let h = refm::rmsnorm(&x, dm.w, &refm::norm_w(ck, "mtp.norm.weight", dm.w)?);
		put(&d.join("HM.f32"), &h)?;
	}
	finish_ref(ck, out)
}

/// The output head and, last, the `config.json` of a set of reference points.
pub(crate) fn finish_ref(ck: &Checkpoint, out: &Path) -> Result<(), String> {
	let er = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
	let p = out.join("head.bf16");
	let mut f = std::fs::File::create(&p).map_err(|e| er(&p, e))?;
	ck.copy_raw("lm_head.weight", &mut f)?;
	let p = out.join("config.json");
	std::fs::copy(ck.dir.join("config.json"), &p).map_err(|e| er(&p, e))?;
	Ok(())
}

/// How far `x` is from `y`, relative to `y`.
pub(crate) fn off(x: &[f32], y: &[f32]) -> f64 {
	let d = x.iter().zip(y).map(|(x, y)| ((x - y) as f64).powi(2));
	(d.sum::<f64>() / y.iter().map(|&y| (y as f64).powi(2)).sum::<f64>()).sqrt()
}

/// The reference points of a short text in `dir` against another implementation's in `other`: the
/// hidden states after some layers, the MTP layer's, and the logits.
pub fn compare(
	dir: &Path,
	name: &str,
	other: &Path,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let (t, a) = (Text::open(dir, name)?, dir.join(name));
	let both = |f: &str| -> Result<(Vec<f32>, Vec<f32>), String> {
		let (x, y) = (get(&a.join(f))?, get(&other.join(f))?);
		match x.len() == y.len() {
			true => Ok((x, y)),
			false => Err(format!("{f}: {} values and {}", x.len(), y.len())),
		}
	};
	let d = dims_in(dir)?;
	let layers = (0..d.nl).step_by(9).map(|l| format!("L{l}.f32"));
	for f in layers.chain(["MF.f32".into(), "ML.f32".into()]) {
		let (x, y) = both(&f)?;
		say(&format!("{f}: {:.1e} off", off(&x, &y)));
	}
	let bf = Head::read(dir)?;
	let mut net = Net::new(d)?;
	for (f, n) in [("H.f32", t.ids.len()), ("HM.f32", t.ids.len() - 1)] {
		let (x, y) = both(f)?;
		let rows: Vec<usize> = (0..n).collect();
		let k = net.kl(&bf, None, &y, &[&x], &rows)?;
		say(&format!("{f}: {:.1e} off; {}", off(&x, &y), Kl::of(&k[0])));
	}
	Ok(())
}

/// The formats of [`bank`]: the trellis code with 4 and with 8 bits, int8.
pub const FORMATS: [&str; 3] = ["t4", "t8", "i8"];

/// `w` `[..][k]` in the Hadamard basis as int8 with a scale per row, the errors of a row's earlier
/// weights fed back as the trellis encoder does.
pub fn int8(mut w: Vec<f32>, k: usize, f: &Feedback) -> Mat {
	const B: usize = 128;
	la::fwht_rows(&mut w, k, la::block(k));
	let n = w.len() / k;
	let (_, s) = gptq::quant_i8(&w, n, k);
	let o = trellis::order(k);
	// in the encoder's order: the weights, of which the errors are left over, and what is coded
	let mut e = vec![0f32; n * k];
	let mut q = vec![0i8; n * k];
	let (pe, pq) = (e.as_mut_ptr() as usize, q.as_mut_ptr() as usize);
	quant::par_for(n, |r| {
		// SAFETY: a row is one task's, here and below
		let e = unsafe { std::slice::from_raw_parts_mut((pe as *mut f32).add(r * k), k) };
		e.iter_mut().zip(&o).for_each(|(e, &c)| *e = w[r * k + c]);
	});
	let mut t = e.clone();
	let pt = t.as_mut_ptr() as usize;
	for j0 in (0..k).step_by(B) {
		let j1 = (j0 + B).min(k);
		quant::par_for(n, |r| {
			let row = |p: usize| unsafe {
				std::slice::from_raw_parts_mut((p as *mut f32).add(r * k + j0), j1 - j0)
			};
			let (e, t) = (row(pe), row(pt));
			for j in j0..j1 {
				let m = &f.m[j * k + j0..][..j - j0];
				let fed: f32 = m.iter().zip(&*e).map(|(m, e)| m * e).sum();
				let c = ((t[j - j0] + fed) / s[r]).round_ties_even();
				let c = c.clamp(-127.0, 127.0);
				e[j - j0] -= s[r] * c;
				unsafe { *(pq as *mut i8).add(r * k + o[j]) = c as i8 };
			}
		});
		if j1 < k {
			// SAFETY: t's columns from j1 on are written, e and the feedback read
			unsafe {
				la::gemm_nt_raw(
					(pe as *const f32).add(j0),
					k,
					n,
					f.m.as_ptr().add(j1 * k + j0),
					k,
					k - j1,
					j1 - j0,
					(pt as *mut f32).add(j1),
					k,
					Acc::Add,
				)
			};
		}
	}
	Mat {
		n,
		k,
		group: k,
		rot: true,
		q,
		s,
		o: Vec::new(),
	}
}

/// Appends `w` `[..][k]` as `NAME@FORMAT` in the [`FORMATS`], the slow `t8` only if asked.
pub(crate) fn formats(
	g: &mut Gpu,
	out: &mut Dense,
	n: &str,
	w: Vec<f32>,
	k: usize,
	f: &Feedback,
	t8: bool,
) -> Result<(), String> {
	let i8 = std::thread::scope(|s| {
		let i8 = s.spawn(|| int8(w.clone(), k, f));
		for (fmt, fine) in [("t4", false), ("t8", true)] {
			if fine && !t8 {
				continue;
			}
			let _s = span(|| format!("{n} {fmt}"));
			let c = g.trellis(w.clone(), k, true, f, fine)?;
			out.coded(&format!("{n}@{fmt}"), &c);
		}
		i8.join().map_err(|_| format!("{n}: int8 failed"))
	})?;
	out.mat(&format!("{n}@i8"), &i8);
	Ok(())
}

/// The file of layer `l` in a bank, of the output head for `d.nl`.
fn bank_path(d: &Dims, out: &Path, l: usize) -> PathBuf {
	match l == d.nl {
		true => out.join("head.safetensors"),
		false => crate::qwen4::layer_path(out, l),
	}
}

pub(crate) fn feedback(h: &[f32], k: usize) -> Result<Feedback, String> {
	let _s = span(|| format!("feedback of {k} columns"));
	let mut f = Feedback::new(h, k, RIDGES[0], true);
	for r in &RIDGES[1..] {
		f = f.or_else(|_| Feedback::new(h, k, *r, true));
	}
	f
}

/// Times the mean of the diagonal that is added to the moments: the first that is enough (f32 may not
/// be for moments that a few directions dominate).
pub(crate) const RIDGES: [f32; 3] = [0.02, 0.08, 0.32];

/// Every matrix of every layer, and the output head, in the [`FORMATS`], calibrated on the pieces
/// `calib`: one file a layer. Files that are there stay. `t8`, as slow as all the rest together, is in
/// the head and in every 16th layer, from the first delta-net and the second attention layer on.
pub fn bank(
	ck: &Checkpoint,
	out: &Path,
	calib: &[Vec<u32>],
	layers: usize,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
	let d = Dims::of(ck)?;
	let (mut net, t) = (Net::new(d)?, taps(&d));
	let pieces: Vec<usize> = calib.iter().map(Vec::len).collect();
	let most = *pieces.iter().max().ok_or("no text")?;
	let mut x = embeddings(ck, calib.iter().flatten().copied())?;
	log(&format!("{} calibration tokens", x.len() / d.w));
	for l in 0..layers.min(d.nl) {
		let t0 = Instant::now();
		let start = net.g().mark();
		let p = bank_path(&d, out, l);
		let mut grams = None;
		if !p.exists() {
			let at = no_moments(net.g(), &t)?;
			grams = Some([at[0], at[1], at[2], at[3]]);
		}
		let c = net.consts(&small(ck, l)?, most)?;
		let (mut mats, mut w) = (Vec::new(), Vec::new());
		for m in matrices(&d, is_attn(&d, l)) {
			let v = ck.mat(&format!("{}.{}.weight", prefix(&d, l), m.tensor), m.n, m.k)?;
			w.push(net.put_mat(&v, m.n)?);
			mats.push(v);
		}
		let timed = span(|| format!("forward {l}"));
		let float = [Act::Float; 4];
		net.layers(&c, &w, &float, &mut x, &pieces, grams.as_ref())?;
		timed.end();
		let tf = t0.elapsed().as_secs_f64();
		let Some(grams) = grams else {
			net.g().reset(&start);
			continue;
		};
		let mut fb = Vec::new();
		for (a, k) in grams.into_iter().zip(t) {
			fb.push(feedback_of(net.g(), a, k)?);
		}
		net.g().reset(&start);
		let (mut o, t8) = (Dense(Vec::new()), matches!(l % 16, 0 | 7));
		for (m, w) in matrices(&d, is_attn(&d, l)).iter().zip(mats) {
			formats(net.g(), &mut o, m.name, w, m.k, &fb[m.tap], t8)?;
		}
		drop(fb);
		write(&p, l, &o.0)?;
		log(&format!(
			"layer {l}: forward {tf:.1} s, all {:.1} s",
			t0.elapsed().as_secs_f64()
		));
	}
	let p = bank_path(&d, out, d.nl);
	if !p.exists() && layers >= d.nl {
		bank_head(
			net.g(),
			ck,
			&p,
			d.nl,
			&refm::final_norm(ck, &x)?,
			Duration::ZERO,
		)?;
		log("output head");
	}
	Ok(())
}

/// The output head's file `p` in a bank of `nl` layers, calibrated on its input `h`; the card rests for
/// `pause` after each part.
pub(crate) fn bank_head(
	g: &mut Gpu,
	ck: &Checkpoint,
	p: &Path,
	nl: usize,
	h: &[f32],
	pause: Duration,
) -> Result<(), String> {
	let &[v, w] = ck.shape("lm_head.weight")? else {
		return Err("lm_head.weight: not a matrix".into());
	};
	let h = g.moments(h, w, true)?;
	let (f, mut o) = (feedback(&h, w)?, Dense(Vec::new()));
	// (in parts, for the memory of all formats)
	for (i, r) in (0..v).step_by(HEAD).enumerate() {
		let rows = ck.rows("lm_head.weight", r, (r + HEAD).min(v))?;
		formats(g, &mut o, &format!("head{i}"), rows, w, &f, true)?;
		std::thread::sleep(pause);
	}
	write(p, nl, &o.0)
}

/// The output head of `v` rows from its file `p` in a bank, in the format `fmt`.
pub(crate) fn banked_head(p: &Path, v: usize, fmt: &str) -> Result<Vec<f32>, String> {
	let (f, _) = layer::open(p)?;
	let part = |i| layer::read_float(&f, &format!("head{i}@{fmt}"), true);
	let parts = (0..v.div_ceil(HEAD)).map(part);
	Ok(parts.collect::<Result<Vec<_>, _>>()?.concat())
}

/// Rows of a part of the output head in a bank.
const HEAD: usize = 62080;

pub(crate) fn write(p: &Path, l: usize, ts: &[Tensor]) -> Result<(), String> {
	let _s = span(|| format!("write {l}"));
	let meta = [
		("format", "qwen35-bank".to_string()),
		("layer", l.to_string()),
		("basis", layer::basis(true).into()),
	];
	file::write(p, &meta, ts)
}

/// Which format each matrix has, and how the activations are rounded: a list of `WHAT=FORMAT`, of
/// which the last that fits counts. WHAT is the start of a matrix' name, `all`, `head`, or
/// `act.0` to `act.3` ([`taps`]), with `:FROM-TO` for these layers only; FORMAT one of
/// [`FORMATS`] or `f`, for activations `f`, `row` or `block` ([`Act`]).
pub struct Spec {
	pub text: String,
	rules: Vec<(String, std::ops::RangeInclusive<usize>, String)>,
}

impl Spec {
	pub fn parse(s: &str) -> Result<Spec, String> {
		Spec::parse_of(s, &FORMATS, &["row", "block"])
	}

	/// The same with these formats of matrices and of activations beside `f`.
	pub fn parse_of(s: &str, formats: &[&str], acts: &[&str]) -> Result<Spec, String> {
		let mut rules = Vec::new();
		for r in s.split(',') {
			let (what, f) = r
				.split_once('=')
				.ok_or_else(|| format!("{r}: not WHAT=FORMAT"))?;
			let (what, at) = match what.split_once(':') {
				None => (what, 0..=usize::MAX),
				Some((w, r)) => {
					let (a, b) = r.split_once('-').unwrap_or((r, r));
					let n = |v: &str| v.parse().map_err(|_| format!("{v}: not a layer"));
					(w, n(a)?..=n(b)?)
				}
			};
			let known = match what.starts_with("act.") {
				true => acts,
				false => formats,
			};
			if f != "f" && !known.contains(&f) {
				return Err(format!("{r}: no such format"));
			}
			rules.push((what.to_string(), at, f.to_string()));
		}
		Ok(Spec {
			text: s.into(),
			rules,
		})
	}

	/// The format of `what` in layer `l`.
	pub fn of(&self, what: &str, l: usize) -> &str {
		let fits = |w: &str| what.starts_with(w) || (w == "all" && !what.starts_with("act."));
		let mut r = self.rules.iter().rev();
		r.find(|r| r.1.contains(&l) && fits(&r.0))
			.map_or("f", |r| &r.2)
	}

	fn act(&self, l: usize) -> [Act; 4] {
		std::array::from_fn(|t| match self.of(&format!("act.{t}"), l) {
			"row" => Act::Row,
			"block" => Act::Block,
			_ => Act::Float,
		})
	}

	/// What a trial says of a model of this many bytes and its scores on `texts`, one after the other.
	pub(crate) fn line(&self, bytes: f64, texts: &[Text], mut k: &[(f64, bool)]) -> String {
		let mut line = format!("{:6.2} GiB", bytes / (1u64 << 30) as f64);
		for t in texts {
			let (a, b) = k.split_at(t.scored.len());
			let r = Kl::of(a);
			let top = 100.0 * r.top1 as f64 / r.n as f64;
			line += &format!("  {} {:.4} {top:.2} %", t.name, r.mean);
			k = b;
		}
		line + "  " + &self.text
	}

	/// The bytes of all matrices of a model of the sizes `d`, and of a head of `v` rows.
	pub fn bytes(&self, d: &Dims, v: usize) -> f64 {
		let of = |what: &str, l: usize, n: usize| {
			n as f64
				* match self.of(what, l) {
					"t4" => 0.5,
					"f" => 2.0,
					_ => 1.0,
				}
		};
		let one = |l: usize| -> f64 {
			let ms = matrices(d, is_attn(d, l));
			ms.iter().map(|m| of(m.name, l, m.n * m.k)).sum()
		};
		(0..d.nl).map(one).sum::<f64>() + of("head", d.nl, v * d.w)
	}
}

/// The whole model on `texts` of the reference points `dir`, its matrices from the bank `from` as
/// each of `specs` has them.
pub fn trial(
	ck: &Checkpoint,
	from: &Path,
	dir: &Path,
	texts: &[&str],
	specs: &[Spec],
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let texts = texts
		.iter()
		.map(|t| Text::open(dir, t))
		.collect::<Result<Vec<_>, _>>()?;
	let pieces: Vec<usize> = texts.iter().map(|t| t.ids.len()).collect();
	let most = *pieces.iter().max().ok_or("no text")?;
	let x = embeddings(ck, texts.iter().flat_map(|t| t.ids.iter().copied()))?;
	let mut xs = vec![x; specs.len()];
	let d = Dims::of(ck)?;
	let mut net = Net::new(d)?;
	let t0 = Instant::now();
	for l in 0..d.nl {
		let mark = net.g().mark();
		let c = net.consts(&small(ck, l)?, most)?;
		let ms = matrices(&d, is_attn(&d, l));
		let any = |fmt: &str| {
			specs
				.iter()
				.any(|s| ms.iter().any(|m| s.of(m.name, l) == fmt))
		};
		let file = match FORMATS.iter().any(|f| any(f)) {
			true => Some(layer::open(&bank_path(&d, from, l))?.0),
			false => None,
		};
		let mut have: HashMap<(usize, &str), (At, u32)> = HashMap::new();
		for (s, x) in specs.iter().zip(&mut xs) {
			let mut w = Vec::new();
			for (i, m) in ms.iter().enumerate() {
				let fmt = s.of(m.name, l);
				w.push(match (fmt, have.get(&(i, fmt)), &file) {
					(_, Some(&w), _) => w,
					("f", ..) | (_, None, Some(_)) => {
						let v = match &file {
							Some(f) if fmt != "f" => {
								layer::read_float(f, &format!("{}@{fmt}", m.name), true)?
							}
							_ => {
								let n = format!("{}.{}.weight", prefix(&d, l), m.tensor);
								ck.mat(&n, m.n, m.k)?
							}
						};
						let at = net.put_mat(&v, m.n)?;
						have.insert((i, fmt), at);
						at
					}
					_ => return Err(format!("layer {l}: no file")),
				});
			}
			net.layers(&c, &w, &s.act(l), x, &pieces, None)?;
		}
		net.g().reset(&mark);
		if l % 8 == 7 {
			eprintln!("{:5.0} s  layer {l}", t0.elapsed().as_secs_f64());
		}
	}
	for x in &mut xs {
		*x = refm::final_norm(ck, x)?;
	}
	let bf = Head::read(dir)?;
	let v = bf.rows(d.w);
	let (want, rows) = wanted(dir, &texts, d.w)?;
	let mut got: Vec<Scores> = vec![Vec::new(); specs.len()];
	for fmt in ["f"].iter().chain(&FORMATS) {
		let of = |&i: &usize| specs[i].of("head", d.nl) == *fmt;
		let of: Vec<usize> = (0..specs.len()).filter(of).collect();
		if of.is_empty() {
			continue;
		}
		let head = match *fmt {
			"f" => None,
			_ => Some(banked_head(&bank_path(&d, from, d.nl), v, fmt)?),
		};
		let qs: Vec<&[f32]> = of.iter().map(|&i| &xs[i][..]).collect();
		let k = net.kl(&bf, head.as_deref(), &want, &qs, &rows)?;
		of.into_iter().zip(k).for_each(|(i, k)| got[i] = k);
	}
	for (s, k) in specs.iter().zip(&got) {
		say(&s.line(s.bytes(&d, v), &texts, k));
	}
	Ok(())
}

/// The error of layers `ls` on the reference's input of a short text, relative to what each adds to
/// it, with one matrix from the bank `from` and the others float: a line per matrix with each format
/// the bank has of it, and one with all matrices in a format.
pub fn one_by_one(
	ck: &Checkpoint,
	from: &Path,
	dir: &Path,
	text: &str,
	ls: &[usize],
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let d = Dims::of(ck)?;
	let mut net = Net::new(d)?;
	let float = [Act::Float; 4];
	for &l in ls {
		let mark = net.g().mark();
		let input = match l {
			0 => "X.f32".to_string(),
			_ => format!("L{}.f32", l - 1),
		};
		let x = get(&dir.join(text).join(input))?;
		let c = net.consts(&small(ck, l)?, x.len() / d.w)?;
		let (f, ms) = (
			layer::open(&bank_path(&d, from, l))?.0,
			matrices(&d, is_attn(&d, l)),
		);
		let mut w = Vec::new();
		for m in &ms {
			let v = ck.mat(&format!("{}.{}.weight", prefix(&d, l), m.tensor), m.n, m.k)?;
			w.push(net.put_mat(&v, m.n)?);
		}
		let mut want = x.clone();
		net.layer(&c, &w, &float, &mut want, None)?;
		let add: f64 = want
			.iter()
			.zip(&x)
			.map(|(a, b)| ((a - b) as f64).powi(2))
			.sum();
		let mut all = vec![w.clone(); FORMATS.len()];
		let run = |net: &mut Net, w: &Weights, act: &[Act; 4]| -> Result<String, String> {
			let mut y = x.clone();
			net.layer(&c, w, act, &mut y, None)?;
			let e: f64 = y
				.iter()
				.zip(&want)
				.map(|(a, b)| ((a - b) as f64).powi(2))
				.sum();
			Ok(format!("{:.5}", (e / add).sqrt()))
		};
		for (i, m) in ms.iter().enumerate() {
			let mut line = String::new();
			for (fmt, all) in FORMATS.iter().zip(&mut all) {
				let n = format!("{}@{fmt}", m.name);
				if !f.has(&n) {
					continue;
				}
				let mut one = w.clone();
				one[i] = net.put_mat(&layer::read_float(&f, &n, true)?, m.n)?;
				all[i] = one[i];
				line += &format!("  {fmt} {}", run(&mut net, &one, &float)?);
			}
			say(&format!("layer {l:2} {:10}{line}", m.name));
		}
		let mut line = String::new();
		for (fmt, all) in FORMATS.iter().zip(&all) {
			if f.has(&format!("mlp.up@{fmt}")) {
				line += &format!("  {fmt} {}", run(&mut net, all, &float)?);
			}
		}
		for (n, a) in [("row", Act::Row), ("block", Act::Block)] {
			line += &format!("  activations {n} {}", run(&mut net, &w, &[a; 4])?);
		}
		say(&format!("layer {l:2} {:10}{line}", "all"));
		net.g().reset(&mark);
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_last_rule_that_fits_counts() {
		let s = Spec::parse("all=t4,mlp.down=t8,mlp:3-4=i8,act.1=block").unwrap();
		assert_eq!(s.of("delta.qkv", 0), "t4");
		assert_eq!(s.of("mlp.down", 2), "t8");
		assert_eq!(s.of("mlp.down", 4), "i8");
		assert_eq!(s.of("head", 64), "t4");
		assert_eq!(s.act(0), [Act::Float, Act::Block, Act::Float, Act::Float]);
		assert!(Spec::parse("all=t5").is_err() && Spec::parse("act.0=t4").is_err());
	}

	/// The feedback lowers the error for inputs whose neighbours are alike.
	#[test]
	fn fed_back_int8_beats_the_nearest() {
		let (n, k) = (64, 384);
		let mut r = crate::search::Rng(7);
		let mut rnd = |n: usize| -> Vec<f32> {
			let one = || (r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
			std::iter::repeat_with(one).take(n).collect()
		};
		let w = rnd(n * k);
		let x = rnd(2 * k * k);
		// (not a sum that the transform takes apart, as of i and i ^ 1)
		let at = |i: usize| x[i % x.len()];
		let x: Vec<f32> = (0..x.len())
			.map(|i| at(i) + at(i + 1) + at(i + 2) + at(i + 3))
			.collect();
		let y = la::linear(&x, 2 * k, k, &w, n);
		let err = |m: &Mat| -> f32 {
			let z = la::linear(&x, 2 * k, k, &m.float(), n);
			z.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum()
		};
		let near = err(&int8(
			w.clone(),
			k,
			&Feedback {
				k,
				m: vec![0.0; k * k],
				d: vec![1.0; k],
			},
		));
		let mut t = x.clone();
		la::fwht_rows(&mut t, k, la::block(k));
		let t = la::transpose(&t, 2 * k, k);
		let h = la::linear(&t, k, 2 * k, &t, k);
		let fed = err(&int8(
			w.clone(),
			k,
			&Feedback::new(&h, k, 0.02, true).unwrap(),
		));
		assert!(fed < 0.6 * near, "{fed} {near}");
	}
}
