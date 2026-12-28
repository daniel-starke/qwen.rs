//! The `qwen4` family in f32 from the BF16 checkpoint, one layer at a time:
//! Qwen3.8-Flash-Next and Qwen4-35B-A3B, whose sizes are [`Dims`], read from
//! the checkpoint's `config.json`. The reference the graph sets are
//! calibrated against and checked with (as [`crate::refm`] is for the 27B).
//! A sequence starts from zero state at position 0; text positions only.
//!
//! The model: the residual is `HC`
//! streams of `w`; every sublayer reads a mix of the normed streams
//! (hyper-connection) and adds its output to each stream with a weight of
//! its own. Layer 1 first adds the PLE term (hashed n-gram embeddings). The
//! mixers are the 27B's delta-net (sigmoid output gate) and a sparse
//! attention whose indexer picks 512 blocks of 4 keys per query; every layer
//! ends in a MoE (the top experts + a shared expert).

use std::borrow::Cow;

use crate::flash::ngram;
use crate::flash::{EOS, HC, HC_RANK, NL, PLE_LAYER, VOCAB, W};
use crate::half::{f16_bits, f16_to_f32};
use crate::la::linear;
use crate::refm::{par_map, par_rows, rmsnorm, sigmoid, silu, DeltaCore};
use crate::st::{Checkpoint, Json};
use quant::parallel::par_for;

// Qwen3.8-Flash-Next's sizes, which its graphs and weight files are built
// for; the float model itself takes those that differ between the models
// from [`Dims`].
pub const HCW: usize = HC * W;
/// Delta-net layers (the 27B's shape).
pub const H: usize = 48;
pub const HK: usize = 16;
pub const D: usize = 128;
pub const NQKV: usize = 2 * HK * D + H * D;
/// Attention layers: query heads, key / value heads, head width, rotary dims.
pub const HQ: usize = 24;
pub const HKV: usize = 2;
pub const DA: usize = 256;
pub const RD: usize = 64;
/// Indexer: query heads, head width, keys per block, blocks kept per query.
pub const IH: usize = 4;
pub const ID: usize = 128;
pub const IBLK: usize = 4;
pub const ITOP: usize = 512;
/// MoE: experts, chosen per token, expert / shared-expert width.
pub const NE: usize = 512;
pub const TOPK: usize = 10;
pub const FE: usize = 640;
pub const EPS: f32 = 1e-6;

pub fn is_attn(l: usize) -> bool {
	l % 4 == 3
}

/// The sizes in which the models of the family differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
	/// hidden size
	pub w: usize,
	/// layers
	pub nl: usize,
	/// rank of the hyper-connections' input mix
	pub rank: usize,
	/// delta-net value heads
	pub h: usize,
	/// attention query heads
	pub hq: usize,
	/// routed experts, chosen per token, expert / shared-expert width
	pub ne: usize,
	pub topk: usize,
	pub fe: usize,
	pub vocab: usize,
	/// the n-gram heads' sizes are the primes from here on
	pub ngram_base: usize,
}

impl Dims {
	pub const FLASH_NEXT: Dims = Dims {
		w: W,
		nl: NL,
		rank: HC_RANK,
		h: H,
		hq: HQ,
		ne: NE,
		topk: TOPK,
		fe: FE,
		vocab: VOCAB,
		ngram_base: 20_000_000,
	};

	/// The checkpoint's sizes.
	pub fn of(ck: &Checkpoint) -> Result<Dims, String> {
		Dims::from_config(&ck.config)
	}

	/// The sizes in a `config.json`. Everything this file has as a constant
	/// must have that value there.
	pub fn from_config(config: &Json) -> Result<Dims, String> {
		let c = config
			.get("text_config")
			.ok_or("config.json: no text_config")?;
		let f = |k: &str| {
			c.get(k)
				.and_then(Json::num)
				.ok_or_else(|| format!("config.json: no {k}"))
		};
		let n = |k: &str| f(k).map(|v| v as usize);
		let d = Dims {
			w: n("hidden_size")?,
			nl: n("num_hidden_layers")?,
			rank: n("hc_lowrank")?,
			h: n("linear_num_value_heads")?,
			hq: n("num_attention_heads")?,
			ne: n("num_experts")?,
			topk: n("num_experts_per_tok")?,
			fe: n("moe_intermediate_size")?,
			vocab: n("vocab_size")?,
			ngram_base: n("ngram_vocab_size_base")?,
		};
		for (k, want) in [
			("hc_count", HC),
			("linear_num_key_heads", HK),
			("linear_key_head_dim", D),
			("linear_value_head_dim", D),
			("linear_conv_kernel_dim", 4),
			("num_key_value_heads", HKV),
			("head_dim", DA),
			("indexer_n_heads", IH),
			("indexer_kv_heads", 1),
			("indexer_head_dim", ID),
			("indexer_compress_ratio", IBLK),
			("indexer_budget", ITOP * IBLK),
			("shared_expert_intermediate_size", d.fe),
			("ple_embed_dim", d.w),
			("ple_conv_kernel_size", 4),
			("ngram_size", ngram::N),
			("heads_per_ngram", ngram::HEADS_PER),
			("eos_token_id", EOS as usize),
		] {
			let v = n(k)?;
			if v != want {
				return Err(format!("config.json: {k} is {v}, expected {want}"));
			}
		}
		let rope = c
			.get("rope_parameters")
			.ok_or("config.json: no rope_parameters")?;
		let rf = |k: &str| rope.get(k).and_then(Json::num);
		if f("rms_norm_eps")? as f32 != EPS
			|| c.get("output_gate_type").and_then(Json::str) != Some("sigmoid")
			|| rf("rope_theta") != Some(1e7)
			|| rf("partial_rotary_factor") != Some(RD as f64 / DA as f64)
		{
			return Err(
				"config.json: another norm epsilon, output gate or rotary embedding".into(),
			);
		}
		let types = c.get("layer_types").map_or(&[][..], Json::arr);
		let kinds = types
			.iter()
			.enumerate()
			.all(|(l, t)| (t.str() == Some("full_attention")) == is_attn(l));
		let ple = c.get("ple_layer_ids").map_or(&[][..], Json::arr);
		if types.len() != d.nl
			|| !kinds || ple.len() != 1
			|| ple[0].num() != Some(PLE_LAYER as f64 + 1.0)
		{
			return Err("config.json: another order of layers".into());
		}
		if !d.h.is_multiple_of(HK) || !d.hq.is_multiple_of(HKV) || d.topk > d.ne {
			return Err("config.json: head or expert counts do not divide".into());
		}
		Ok(d)
	}

	/// Width of the residual: all streams.
	pub fn hcw(&self) -> usize {
		HC * self.w
	}

	/// Width of the delta-net's joint q / k / v projection.
	pub fn nqkv(&self) -> usize {
		2 * HK * D + self.h * D
	}

	/// The PLE layer's n-gram hash.
	pub fn hash(&self) -> ngram::Hash {
		ngram::Hash::with_base(self.vocab as u64, self.ngram_base as u64, 0)
	}
}

const P: &str = "model.language_model.";

/// A hyper-connection: the per-stream norm, the low-rank input mix and (not
/// for the final mixer) the four injection weights.
#[derive(Clone)]
pub struct Hc {
	pub d: Dims,
	/// `1 + weight`, `[HC w]`
	pub norm: Vec<f32>,
	/// `[rank][HC w]`
	pub down: Vec<f32>,
	/// `[HC w][rank]`
	pub up: Vec<f32>,
	/// `[HC][HC w]`
	pub inject: Option<Vec<f32>>,
	/// What the mix multiplies the normed streams with, `[HC w]`; empty: nothing. It takes back what
	/// the build multiplies `norm` with for the sake of `down` (`qwen4::weights::matrices`).
	pub gain: Vec<f32>,
}

/// What a hyper-connection hands its sublayer: the mixed input `[s][w]`, the
/// injection weights `[s][HC]` and the normed streams (the input of the
/// mix's first MatMul and the injection's, `[s][HC w]`) with the input of the
/// mix's second, `[s][rank]`.
pub struct HcOut {
	pub mixed: Vec<f32>,
	pub inj: Vec<f32>,
	pub xn: Vec<f32>,
	pub mid: Vec<f32>,
}

impl Hc {
	pub fn load(ck: &Checkpoint, pre: &str, inject: bool) -> Result<Hc, String> {
		let d = Dims::of(ck)?;
		let hcw = d.hcw();
		Ok(Hc {
			d,
			norm: norm_w(ck, &format!("{pre}hc_norm.weight"), hcw)?,
			down: ck.mat(&format!("{pre}input_mix_weight_down.weight"), d.rank, hcw)?,
			up: ck.mat(&format!("{pre}input_mix_weight_up.weight"), hcw, d.rank)?,
			inject: if inject {
				Some(ck.mat(&format!("{pre}block_inject_weight.weight"), HC, hcw)?)
			} else {
				None
			},
			gain: Vec::new(),
		})
	}

	/// The final mixer (`hyper_connection_mixer`, no injection).
	pub fn load_final(ck: &Checkpoint) -> Result<Hc, String> {
		Hc::load(ck, &format!("{P}hyper_connection_mixer."), false)
	}

	pub fn apply(&self, x: &[f32], s: usize) -> HcOut {
		let d = &self.d;
		let (w, hcw) = (d.w, d.hcw());
		let xn = rmsnorm_g(x, &self.norm);
		let mut mid = linear(&xn, s, hcw, &self.down, d.rank);
		par_map(&mut mid, |v| silu(v / HC as f32));
		let mut m = linear(&mid, s, d.rank, &self.up, hcw);
		par_map(&mut m, sigmoid);
		if !self.gain.is_empty() {
			par_rows(&mut m, hcw, |_, r| {
				r.iter_mut().zip(&self.gain).for_each(|(a, g)| *a *= g);
			});
		}
		let mut mixed = vec![0f32; s * w];
		par_rows(&mut mixed, w, |t, o| {
			for c in 0..HC {
				let mr = &m[t * hcw + c * w..][..w];
				let xr = &xn[t * hcw + c * w..][..w];
				for ((a, b), y) in mr.iter().zip(xr).zip(o.iter_mut()) {
					*y += a * b / HC as f32;
				}
			}
		});
		let inj = match &self.inject {
			Some(wj) => {
				let mut j = linear(&xn, s, hcw, wj, HC);
				j.iter_mut()
					.for_each(|v| *v = 2.0 * sigmoid(*v / HC as f32));
				j
			}
			None => Vec::new(),
		};
		HcOut {
			mixed,
			inj,
			xn,
			mid,
		}
	}
}

/// `x[t][c] += y[t] * inj[t][c]` for every stream `c`.
pub fn inject(x: &mut [f32], y: &[f32], inj: &[f32], s: usize) {
	let w = y.len() / s;
	par_rows(x, HC * w, |t, x| {
		for (x, j) in x.chunks_exact_mut(w).zip(&inj[t * HC..]) {
			for (a, b) in x.iter_mut().zip(&y[t * w..][..w]) {
				*a += b * j;
			}
		}
	});
}

/// An RMSNorm of each stream of `[s][HC w]` rows, weight `[HC w]`.
pub fn rmsnorm_g(x: &[f32], w: &[f32]) -> Vec<f32> {
	let mut y = rmsnorm(x, w.len() / HC, &[1.0]);
	par_rows(&mut y, w.len(), |_, r| {
		r.iter_mut().zip(w).for_each(|(a, b)| *a *= b);
	});
	y
}

/// RMSNorm weights are stored less one (`1 + w`), as in the 27B.
pub fn norm_w(ck: &Checkpoint, name: &str, n: usize) -> Result<Vec<f32>, String> {
	crate::refm::norm_w(ck, name, n)
}

pub struct Delta {
	pub d: Dims,
	pub wqkv: Vec<f32>,
	pub wz: Vec<f32>,
	pub wa: Vec<f32>,
	pub wb: Vec<f32>,
	pub conv: Vec<f32>,
	pub dtb: Vec<f32>,
	pub acoef: Vec<f32>,
	pub gnw: Vec<f32>,
	pub wo: Vec<f32>,
}

pub struct Attn {
	pub d: Dims,
	/// `[24][2][256]` rows: per head the query rows, then the gate rows
	pub wq: Vec<f32>,
	pub wk: Vec<f32>,
	pub wv: Vec<f32>,
	pub qnw: Vec<f32>,
	pub knw: Vec<f32>,
	pub wo: Vec<f32>,
	/// Indexer: `[IH * ID + ID][w]` (queries, then the one key head)
	pub wi: Vec<f32>,
	pub iqn: Vec<f32>,
	pub ikn: Vec<f32>,
	/// What the engine takes off the keys, `[HKV][DA]`, before it rounds them to int8: what they have in common, which a
	/// softmax over them does not see. So nothing is taken off here. Empty: nothing.
	pub kmean: Vec<f32>,
	/// where each position stands in the rotary embedding; none: text, where
	/// that is its number
	pub turns: Option<Turns>,
}

/// The rotary coordinates of each position of a sequence with images
/// (`crate::flash::mrope`).
pub type Turns = std::sync::Arc<Vec<[u32; 3]>>;

impl Attn {
	fn turn(&self, p: usize) -> [u32; 3] {
		self.turns.as_ref().map_or([p as u32; 3], |t| t[p])
	}
}

pub enum Mixer {
	Delta(Delta),
	Attn(Attn),
}

/// The MoE block without its routed experts, which are read per use
/// ([`Experts`]): 512 x 4.9M parameters per layer.
pub struct Moe {
	pub d: Dims,
	/// router `[ne][w]`
	pub gate: Vec<f32>,
	pub sg: Vec<f32>,
	pub su: Vec<f32>,
	pub sd: Vec<f32>,
	/// shared-expert gate `[w]`
	pub sgate: Vec<f32>,
	pub pre: String,
}

pub struct Ple {
	pub d: Dims,
	pub hash: ngram::Hash,
	/// `[HC w][w]`
	pub key: Vec<f32>,
	/// `[w][w]`
	pub value: Vec<f32>,
	pub nkey: Vec<f32>,
	pub nquery: Vec<f32>,
	pub nconv: Vec<f32>,
	/// `[HC w][4]`, dilation `ngram::N`
	pub conv: Vec<f32>,
}

/// MatMul inputs rounded to int8 with one scale per row, to measure what that
/// alone costs. The hyper-connections' inputs stay float.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Act8 {
	/// the routed experts' gate / up inputs
	pub gu: bool,
	/// the routed experts' down inputs
	pub down: bool,
	/// the mixers' matrices and the shared expert
	pub dense: bool,
	/// the router
	pub router: bool,
	/// rounded after a Hadamard transform of the row, which spreads outliers
	/// over all elements (an engine would hold the weights transformed)
	pub rot: bool,
	/// rounded to f16 instead of int8
	pub f16: bool,
	/// `dense` and `router` in f16, whatever the experts' are
	pub dense16: bool,
	/// the mixers' output projections alone in f16
	pub out16: bool,
}

impl Act8 {
	/// A list of the fields' names, separated by commas.
	pub fn parse(s: &str) -> Result<Act8, String> {
		let mut a = Act8::default();
		for f in s.split(',').filter(|f| !f.is_empty()) {
			*match f {
				"gu" => &mut a.gu,
				"down" => &mut a.down,
				"dense" => &mut a.dense,
				"router" => &mut a.router,
				"rot" => &mut a.rot,
				"f16" => &mut a.f16,
				"dense16" => &mut a.dense16,
				"out16" => &mut a.out16,
				_ => return Err(format!("no rounding named {f}")),
			} = true;
		}
		Ok(a)
	}

	/// [`Act8::rows`] of a dense matrix' input.
	pub fn dense_rows<'a>(&self, x: &'a [f32], k: usize) -> Cow<'a, [f32]> {
		let f16 = self.f16 || self.dense16;
		Act8 { f16, ..*self }.rows(x, k, self.dense || self.dense16)
	}

	/// `[..][k]` rows on the int8 grid of their largest value, if `on`.
	fn rows<'a>(&self, x: &'a [f32], k: usize, on: bool) -> Cow<'a, [f32]> {
		if !on {
			return x.into();
		}
		let mut y = x.to_vec();
		if self.f16 {
			y.iter_mut()
				.for_each(|v| *v = f16_to_f32(f16_bits(*v as f64)));
			return y.into();
		}
		for r in y.chunks_exact_mut(k) {
			if self.rot {
				hadamard(r);
			}
			let m = r.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
			if m > 0.0 {
				r.iter_mut()
					.for_each(|v| *v = (*v / m).round_ties_even() * m);
			}
			if self.rot {
				hadamard(r);
			}
		}
		y.into()
	}
}

/// The orthonormal Walsh-Hadamard transform in place, its own inverse, over
/// blocks of [`crate::la::block`].
fn hadamard(r: &mut [f32]) {
	let len = crate::la::block(r.len());
	let mut n = 1;
	while n < len {
		for b in r.chunks_exact_mut(2 * n) {
			let (lo, hi) = b.split_at_mut(n);
			for (a, b) in lo.iter_mut().zip(hi) {
				(*a, *b) = (*a + *b, *a - *b);
			}
		}
		n *= 2;
	}
	let f = 1.0 / (len as f32).sqrt();
	r.iter_mut().for_each(|v| *v *= f);
}

pub struct Layer {
	pub act8: Act8,
	pub ple: Option<Ple>,
	pub hc_a: Hc,
	pub mixer: Mixer,
	pub hc_m: Hc,
	pub moe: Moe,
}

impl Layer {
	/// For a sequence with images: [`Attn::turns`].
	pub fn turned(mut self, t: &Option<Turns>) -> Layer {
		if let Mixer::Attn(a) = &mut self.mixer {
			a.turns = t.clone();
		}
		self
	}
}

pub fn load_layer(ck: &Checkpoint, l: usize) -> Result<Layer, String> {
	layer_at(ck, &format!("{P}layers.{l}."), is_attn(l), l == PLE_LAYER)
}

/// The layer whose tensors start with `p`.
fn layer_at(ck: &Checkpoint, p: &str, attn: bool, ple: bool) -> Result<Layer, String> {
	let d = Dims::of(ck)?;
	let (w, hcw) = (d.w, d.hcw());
	let mixer = if attn {
		let a = format!("{p}self_attn.");
		Mixer::Attn(Attn {
			d,
			wq: ck.mat(&format!("{a}q_proj.weight"), 2 * d.hq * DA, w)?,
			wk: ck.mat(&format!("{a}k_proj.weight"), HKV * DA, w)?,
			wv: ck.mat(&format!("{a}v_proj.weight"), HKV * DA, w)?,
			qnw: norm_w(ck, &format!("{a}q_norm.weight"), DA)?,
			knw: norm_w(ck, &format!("{a}k_norm.weight"), DA)?,
			wo: ck.mat(&format!("{a}o_proj.weight"), w, d.hq * DA)?,
			wi: ck.mat(
				&format!("{a}indexer.index_qk_proj.weight"),
				(IH + 1) * ID,
				w,
			)?,
			iqn: norm_w(ck, &format!("{a}indexer.q_layernorm.weight"), ID)?,
			ikn: norm_w(ck, &format!("{a}indexer.k_layernorm.weight"), ID)?,
			kmean: Vec::new(),
			turns: None,
		})
	} else {
		let q = format!("{p}linear_attn.");
		Mixer::Delta(Delta {
			d,
			wqkv: ck.mat(&format!("{q}in_proj_qkv.weight"), d.nqkv(), w)?,
			wz: ck.mat(&format!("{q}in_proj_z.weight"), d.h * D, w)?,
			wa: ck.mat(&format!("{q}in_proj_a.weight"), d.h, w)?,
			wb: ck.mat(&format!("{q}in_proj_b.weight"), d.h, w)?,
			conv: ck.mat(&format!("{q}conv1d.weight"), d.nqkv(), 4)?,
			dtb: ck.vec(&format!("{q}dt_bias"), d.h)?,
			acoef: ck
				.vec(&format!("{q}A_log"), d.h)?
				.iter()
				.map(|a| -a.exp())
				.collect(),
			gnw: ck.vec(&format!("{q}norm.weight"), D)?,
			wo: ck.mat(&format!("{q}out_proj.weight"), w, d.h * D)?,
		})
	};
	let m = format!("{p}mlp.");
	let moe = Moe {
		d,
		gate: ck.mat(&format!("{m}gate.weight"), d.ne, w)?,
		sg: ck.mat(&format!("{m}shared_expert.gate_proj.weight"), d.fe, w)?,
		su: ck.mat(&format!("{m}shared_expert.up_proj.weight"), d.fe, w)?,
		sd: ck.mat(&format!("{m}shared_expert.down_proj.weight"), w, d.fe)?,
		sgate: ck.vec(&format!("{m}shared_expert_gate.weight"), w)?,
		pre: m,
	};
	let ple = if ple {
		let q = format!("{p}ple.");
		Some(Ple {
			d,
			hash: d.hash(),
			key: ck.mat(&format!("{q}key_proj.weight"), hcw, w)?,
			value: ck.mat(&format!("{q}value_proj.weight"), w, w)?,
			nkey: norm_w(ck, &format!("{q}norm_key.weight"), hcw)?,
			nquery: norm_w(ck, &format!("{q}norm_query.weight"), hcw)?,
			nconv: norm_w(ck, &format!("{q}norm_conv.weight"), hcw)?,
			conv: ck.mat(&format!("{q}conv1d.weight"), hcw, 4)?,
		})
	} else {
		None
	};
	Ok(Layer {
		act8: Act8::default(),
		ple,
		hc_a: Hc::load(ck, &format!("{p}attn_hyper_connection."), true)?,
		mixer,
		hc_m: Hc::load(ck, &format!("{p}mlp_hyper_connection."), true)?,
		moe,
	})
}

/// Where the routed experts' weights come from.
pub trait Experts {
	/// Expert `e` of the MoE `m`: (`gate_up` `[2 fe][w]`, `down` `[w][fe]`).
	fn expert(&self, m: &Moe, e: usize) -> Result<(Vec<f32>, Vec<f32>), String>;
}

impl Experts for Checkpoint {
	fn expert(&self, m: &Moe, e: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
		Ok((
			self.rows(&format!("{}experts.gate_up_proj", m.pre), e, e + 1)?,
			self.rows(&format!("{}experts.down_proj", m.pre), e, e + 1)?,
		))
	}
}

/// The checkpoint's own hash buffers of the PLE layer (to check
/// [`ngram::Hash::new`] against).
pub fn ple_hash_of_checkpoint(ck: &Checkpoint) -> Result<ngram::Hash, String> {
	let q = format!("{P}layers.{}.ple.ple_embedding.", crate::flash::PLE_LAYER);
	let m = ck.i64s(&format!("{q}layer_multipliers"))?;
	let sz = ck.i64s(&format!("{q}ngram_heads_vocab_sizes"))?;
	let of = ck.i64s(&format!("{q}ngram_heads_offsets"))?;
	if m.len() != ngram::N || sz.len() != ngram::HEADS || of.len() != ngram::HEADS {
		return Err("PLE hash buffers: unexpected sizes".into());
	}
	Ok(ngram::Hash {
		mult: m.try_into().unwrap(),
		sizes: sz.try_into().unwrap(),
		offs: of.try_into().unwrap(),
	})
}

/// Pair `i` turns by coordinate `i % 3`.
pub(crate) fn rope_cs(p: [u32; 3]) -> [(f32, f32); RD / 2] {
	static W: std::sync::OnceLock<[f64; RD / 2]> = std::sync::OnceLock::new();
	// (`black_box`: the compiler's own `powf` differs from the library's in the last bit, and whether
	// it computes these ahead depends on the code around, so two programs would differ)
	let w = W.get_or_init(|| {
		let base = std::hint::black_box(1e7f64);
		std::array::from_fn(|i| base.powf(-(i as f64) / (RD / 2) as f64))
	});
	std::array::from_fn(|i| {
		let (s, c) = (p[i % 3] as f64 * w[i]).sin_cos();
		(c as f32, s as f32)
	})
}

/// Rotate the first [`RD`] channels of a row (rotate_half pairs `i`, `i + 32`).
fn rope_row(r: &mut [f32], cs: &[(f32, f32); RD / 2]) {
	for i in 0..RD / 2 {
		let (a, b) = (r[i], r[i + RD / 2]);
		r[i] = a * cs[i].0 - b * cs[i].1;
		r[i + RD / 2] = b * cs[i].0 + a * cs[i].1;
	}
}

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
// SAFETY: every use hands disjoint ranges to the tasks.
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

/// For each query `t` the key positions it attends to (sorted): the tokens of
/// its top-[`ITOP`] complete blocks by indexer score, then the incomplete
/// tail. All of `0..=t` while it has no more than `ITOP` complete blocks.
pub fn indexer(a: &Attn, x: &[f32], s: usize) -> Vec<Vec<u32>> {
	let qk = linear(x, s, a.d.w, &a.wi, (IH + 1) * ID);
	let mut q = vec![0f32; s * IH * ID];
	let mut raw = vec![0f32; s * ID];
	for t in 0..s {
		q[t * IH * ID..][..IH * ID].copy_from_slice(&qk[t * (IH + 1) * ID..][..IH * ID]);
		raw[t * ID..][..ID].copy_from_slice(&qk[t * (IH + 1) * ID + IH * ID..][..ID]);
	}
	let mut q = rmsnorm(&q, ID, &a.iqn);
	par_rows(&mut q, IH * ID, |t, r| {
		let cs = rope_cs(a.turn(t));
		r.chunks_exact_mut(ID).for_each(|r| rope_row(r, &cs));
	});
	let nb = s / IBLK;
	let mut bk = vec![0f32; nb * ID];
	for b in 0..nb {
		let o = &mut bk[b * ID..][..ID];
		for j in 0..IBLK {
			for (a, v) in o.iter_mut().zip(&raw[(b * IBLK + j) * ID..][..ID]) {
				*a += v / IBLK as f32;
			}
		}
	}
	let mut bk = rmsnorm(&bk, ID, &a.ikn);
	for b in 0..nb {
		rope_row(&mut bk[b * ID..][..ID], &rope_cs(a.turn(b * IBLK)));
	}
	// the keys of LANES blocks beside each other, so that their products are
	// summed at once, each in the order of its dimensions
	let mut kt = vec![0f32; nb.next_multiple_of(LANES) * ID];
	par_rows(&mut kt, LANES * ID, |g, r| {
		for (l, k) in bk[g * LANES * ID..]
			.chunks_exact(ID)
			.take(LANES)
			.enumerate()
		{
			k.iter()
				.enumerate()
				.for_each(|(d, v)| r[d * LANES + l] = *v);
		}
	});
	let mut out = vec![Vec::new(); s];
	let op = std::sync::Mutex::new(&mut out);
	// queries of a task, and groups of keys it takes at once, which a core's
	// cache holds
	const QUERIES: usize = 32;
	const GROUPS: usize = 32;
	par_for(s.div_ceil(QUERIES), |i| {
		let ts = i * QUERIES..((i + 1) * QUERIES).min(s);
		let blocks = |t: usize| (t + 1) / IBLK;
		let most = match blocks(ts.end - 1) {
			n if n > ITOP => n.div_ceil(LANES),
			_ => 0,
		};
		let mut all = vec![[0f32; LANES]; ts.len() * most];
		for g0 in (0..most).step_by(GROUPS) {
			for (t, sc) in ts.clone().zip(all.chunks_exact_mut(most)) {
				for (g, o) in (g0..most.min(g0 + GROUPS)).zip(&mut sc[g0..]) {
					let k = &kt[g * LANES * ID..][..LANES * ID];
					for qh in q[t * IH * ID..][..IH * ID].chunks_exact(ID) {
						let d = dots(qh, k);
						o.iter_mut().zip(d).for_each(|(o, d)| *o += d.max(0.0));
					}
					o.iter_mut().for_each(|v| *v /= (ID as f32).sqrt());
				}
			}
		}
		for (j, t) in ts.enumerate() {
			let n = blocks(t);
			let mut sel: Vec<u32> = if n <= ITOP {
				(0..(n * IBLK) as u32).collect()
			} else {
				let sc = all[j * most..][..most].as_flattened();
				let mut sc: Vec<(f32, u32)> = sc[..n].iter().copied().zip(0..).collect();
				sc.select_nth_unstable_by(ITOP - 1, |a, b| b.0.total_cmp(&a.0));
				let mut bs: Vec<u32> = sc[..ITOP].iter().map(|p| p.1).collect();
				bs.sort_unstable();
				bs.iter()
					.flat_map(|&b| b * IBLK as u32..(b + 1) * IBLK as u32)
					.collect()
			};
			sel.extend((n * IBLK) as u32..=t as u32);
			op.lock().unwrap()[t] = sel;
		}
	});
	out
}

/// Rows whose products with one vector [`dots`] sums at once.
const LANES: usize = 16;

/// The products of `q` with [`LANES`] rows that stand in the columns of `k`.
#[inline]
fn dots(q: &[f32], k: &[f32]) -> [f32; LANES] {
	let mut a = [0f32; LANES];
	for (q, k) in q.iter().zip(k.chunks_exact(LANES)) {
		for (a, k) in a.iter_mut().zip(k) {
			*a += q * k;
		}
	}
	a
}

/// The attention mixer: the gated output `[s][hq DA]` = the input of
/// o_proj.
pub fn attn_mixer(a: &Attn, x: &[f32], s: usize) -> Vec<f32> {
	attn_over(a, x, s, &indexer(a, x, s))
}

/// [`attn_mixer`] over the given key positions per query.
pub fn attn_over(a: &Attn, x: &[f32], s: usize, keys: &[Vec<u32>]) -> Vec<f32> {
	let d = &a.d;
	let hq = d.hq;
	let qg = linear(x, s, d.w, &a.wq, 2 * hq * DA);
	let k = linear(x, s, d.w, &a.wk, HKV * DA);
	let v = linear(x, s, d.w, &a.wv, HKV * DA);
	let mut q = vec![0f32; s * hq * DA];
	let mut gate = vec![0f32; s * hq * DA];
	for t in 0..s {
		for h in 0..hq {
			q[(t * hq + h) * DA..][..DA].copy_from_slice(&qg[(t * hq + h) * 2 * DA..][..DA]);
			gate[(t * hq + h) * DA..][..DA]
				.copy_from_slice(&qg[(t * hq + h) * 2 * DA + DA..][..DA]);
		}
	}
	let mut q = rmsnorm(&q, DA, &a.qnw);
	let mut k = rmsnorm(&k, DA, &a.knw);
	let turn = |t: usize, r: &mut [f32]| {
		let cs = rope_cs(a.turn(t));
		r.chunks_exact_mut(DA).for_each(|r| rope_row(r, &cs));
	};
	par_rows(&mut q, hq * DA, turn);
	par_rows(&mut k, HKV * DA, turn);
	let scale = 1.0 / (DA as f32).sqrt();
	let mut o = vec![0f32; s * hq * DA];
	par_rows(&mut o, hq * DA, |t, o| {
		let keys = &keys[t];
		let groups = keys.len().div_ceil(LANES);
		// the keys of LANES positions beside each other ([`dots`]), in a buffer
		// that stays: megabytes of fresh pages a query cost more than its sums
		thread_local!(static KT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) });
		let mut kt = KT.take();
		kt.resize(groups * LANES * DA, 0.0);
		for kh in 0..HKV {
			for (us, r) in keys.chunks(LANES).zip(kt.chunks_exact_mut(LANES * DA)) {
				for (l, &u) in us.iter().enumerate() {
					let k = &k[(u as usize * HKV + kh) * DA..][..DA];
					k.iter()
						.enumerate()
						.for_each(|(d, v)| r[d * LANES + l] = *v);
				}
			}
			for h in kh * (hq / HKV)..(kh + 1) * (hq / HKV) {
				let qr = &q[(t * hq + h) * DA..][..DA];
				let mut sc: Vec<f32> = Vec::with_capacity(groups * LANES);
				for r in kt.chunks_exact(LANES * DA) {
					sc.extend(dots(qr, r).map(|v| v * scale));
				}
				sc.truncate(keys.len());
				let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
				// (less than 1e-21 changes no bit of the sums, and `exp` is slow there)
				let p = |v: &f32| match v - mx {
					d if d < -50.0 => 0.0,
					d => d.exp(),
				};
				let p: Vec<f32> = sc.iter().map(p).collect();
				let sum: f32 = p.iter().sum();
				let ot = &mut o[h * DA..][..DA];
				for (&u, pu) in keys.iter().zip(&p) {
					let w = pu / sum;
					if w == 0.0 {
						continue;
					}
					for (a, b) in ot.iter_mut().zip(&v[(u as usize * HKV + kh) * DA..][..DA]) {
						*a += w * b;
					}
				}
			}
		}
		KT.set(kt);
	});
	par_rows(&mut o, DA, |i, r| {
		for (ov, g) in r.iter_mut().zip(&gate[i * DA..]) {
			*ov *= sigmoid(*g);
		}
	});
	o
}

pub fn delta_mixer(d: &Delta, x: &[f32], s: usize) -> Vec<f32> {
	let qkv = linear(x, s, d.d.w, &d.wqkv, d.d.nqkv());
	let z = linear(x, s, d.d.w, &d.wz, d.d.h * D);
	let pa = linear(x, s, d.d.w, &d.wa, d.d.h);
	let pb = linear(x, s, d.d.w, &d.wb, d.d.h);
	DeltaCore {
		h: d.d.h,
		conv: &d.conv,
		dtb: &d.dtb,
		acoef: &d.acoef,
		gnw: &d.gnw,
		sigmoid_gate: true,
	}
	.run(&qkv, &z, &pa, &pb, s)
}

/// Per token the chosen experts and their weights.
pub type Routes = Vec<Vec<(u16, f32)>>;

/// The routing of `[s][w]` inputs: per token the [`Dims::topk`] best experts
/// and their weights (softmax over all experts, renormalized over the chosen).
pub fn route(m: &Moe, x: &[f32], s: usize) -> Routes {
	choose(&linear(x, s, m.d.w, &m.gate, m.d.ne), m.d.ne, m.d.topk)
}

/// [`route`] from the router's products `[..][ne]`.
pub(crate) fn choose(lg: &[f32], ne: usize, topk: usize) -> Routes {
	lg.chunks_exact(ne)
		.map(|r| {
			let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
			let p: Vec<f32> = r.iter().map(|v| (v - mx).exp()).collect();
			let mut idx: Vec<u16> = (0..ne as u16).collect();
			idx.sort_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]).then(a.cmp(&b)));
			let sum: f32 = idx[..topk].iter().map(|&e| p[e as usize]).sum();
			idx[..topk]
				.iter()
				.map(|&e| (e, p[e as usize] / sum))
				.collect()
		})
		.collect()
}

/// What one layer's MatMuls read (calibration taps), `[s][k]` each.
#[derive(Default)]
pub struct Taps {
	/// the normed streams the two hyper-connections' MatMuls read
	pub hc_a: Vec<f32>,
	pub hc_m: Vec<f32>,
	/// their inner values `[s][rank]`
	pub mid_a: Vec<f32>,
	pub mid_m: Vec<f32>,
	/// the mixer's input (its projections') and o_proj / out_proj's input
	pub proj: Vec<f32>,
	pub out: Vec<f32>,
	/// the MoE input (router, shared expert, every routed expert's gate_up)
	pub moe: Vec<f32>,
	/// the shared expert's down_proj input
	pub sdown: Vec<f32>,
	/// per routed expert: the tokens it saw and its down_proj inputs `[n][fe]`
	pub edown: Vec<(Vec<u32>, Vec<f32>)>,
	pub routes: Routes,
	/// attention layers: the key positions each query attends to ([`indexer`])
	pub keys: Vec<Vec<u32>>,
}

/// The MoE over `x` `[s][w]`: (output `[s][w]`, shared down input, routes,
/// per-expert down inputs).
#[allow(clippy::type_complexity)]
fn moe(
	ex: &dyn Experts,
	m: &Moe,
	x: &[f32],
	s: usize,
	act: Act8,
) -> Result<(Vec<f32>, Vec<f32>, Routes, Vec<(Vec<u32>, Vec<f32>)>), String> {
	let routes = route(
		m,
		&Act8 {
			f16: act.f16 || act.dense16,
			..act
		}
		.rows(x, m.d.w, act.router || act.dense16),
		s,
	);
	let (mut y, edown) = routed(ex, m, &act.rows(x, m.d.w, act.gu), s, &routes, act)?;
	let (so, sd) = shared(m, &act.dense_rows(x, m.d.w), s, act);
	y.iter_mut().zip(&so).for_each(|(a, b)| *a += b);
	Ok((y, sd, routes, edown))
}

/// The routed experts' weighted sum `[s][w]` over `x` `[s][w]` for the given
/// routes, and per expert the tokens it saw and its down_proj inputs.
/// `act`: how those inputs are rounded; `x` comes rounded.
#[allow(clippy::type_complexity)]
pub fn routed(
	ex: &dyn Experts,
	m: &Moe,
	x: &[f32],
	s: usize,
	routes: &[Vec<(u16, f32)>],
	act: Act8,
) -> Result<(Vec<f32>, Vec<(Vec<u32>, Vec<f32>)>), String> {
	let (w, ne, fe) = (m.d.w, m.d.ne, m.d.fe);
	let mut tok_of: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
	for (t, r) in routes.iter().enumerate() {
		for &(e, w) in r {
			tok_of[e as usize].push((t as u32, w));
		}
	}
	let mut y = vec![0f32; s * w];
	let mut edown = vec![(Vec::new(), Vec::new()); ne];
	for e in 0..ne {
		if tok_of[e].is_empty() {
			continue;
		}
		let (gu, dn) = ex.expert(m, e)?;
		let n = tok_of[e].len();
		let mut xe = Vec::with_capacity(n * w);
		for &(t, _) in &tok_of[e] {
			xe.extend_from_slice(&x[t as usize * w..][..w]);
		}
		let h = linear(&xe, n, w, &gu, 2 * fe);
		let mut a = vec![0f32; n * fe];
		par_rows(&mut a, fe, |i, r| {
			for (j, a) in r.iter_mut().enumerate() {
				*a = silu(h[i * 2 * fe + j]) * h[i * 2 * fe + fe + j];
			}
		});
		let o = linear(&act.rows(&a, fe, act.down), n, fe, &dn, w);
		for (i, &(t, c)) in tok_of[e].iter().enumerate() {
			for (yv, ov) in y[t as usize * w..][..w].iter_mut().zip(&o[i * w..][..w]) {
				*yv += c * ov;
			}
		}
		edown[e] = (tok_of[e].iter().map(|p| p.0).collect(), a);
	}
	Ok((y, edown))
}

/// The gated shared expert over `x` `[s][w]`: (output `[s][w]`, its
/// down_proj input `[s][fe]`). `act`: how that
/// input is rounded; `x` comes rounded.
pub fn shared(m: &Moe, x: &[f32], s: usize, act: Act8) -> (Vec<f32>, Vec<f32>) {
	let (w, fe) = (m.d.w, m.d.fe);
	let mut y = vec![0f32; s * w];
	let g = linear(x, s, w, &m.sg, fe);
	let mut sd = linear(x, s, w, &m.su, fe);
	sd.iter_mut().zip(&g).for_each(|(u, g)| *u *= silu(*g));
	let so = linear(&act.dense_rows(&sd, fe), s, fe, &m.sd, w);
	for t in 0..s {
		let gt: f32 = x[t * w..][..w]
			.iter()
			.zip(&m.sgate)
			.map(|(a, b)| a * b)
			.sum();
		let gt = sigmoid(gt);
		for (yv, ov) in y[t * w..][..w].iter_mut().zip(&so[t * w..][..w]) {
			*yv = gt * ov;
		}
	}
	(y, sd)
}

/// The PLE term added to the streams `x` `[s][HC w]` before layer 1, from the
/// tokens' n-gram embeddings `e` `[s][w]`.
pub fn ple(p: &Ple, x: &[f32], e: &[f32], s: usize) -> Vec<f32> {
	let (w, hcw) = (p.d.w, p.d.hcw());
	let key = rmsnorm_g(&linear(e, s, w, &p.key, hcw), &p.nkey);
	let val = linear(e, s, w, &p.value, w);
	let q = rmsnorm_g(x, &p.nquery);
	let mut gv = vec![0f32; s * hcw];
	for t in 0..s {
		for c in 0..HC {
			let o = t * hcw + c * w;
			let g: f32 = key[o..][..w]
				.iter()
				.zip(&q[o..][..w])
				.map(|(a, b)| a * b)
				.sum::<f32>()
				/ (w as f32).sqrt();
			let g = g.abs().max(1e-6).sqrt() * g.signum();
			let g = sigmoid(g);
			for (a, b) in gv[o..][..w].iter_mut().zip(&val[t * w..][..w]) {
				*a = g * b;
			}
		}
	}
	let gn = rmsnorm_g(&gv, &p.nconv);
	// causal depthwise conv, kernel 4, dilation N: out[t] = sum_j w[j] in[t - (3 - j) N]
	let mut out = gv;
	for t in 0..s {
		for ch in 0..hcw {
			let mut a = 0f32;
			for j in 0..4 {
				let back = (3 - j) * ngram::N;
				if t >= back {
					a += p.conv[ch * 4 + j] * gn[(t - back) * hcw + ch];
				}
			}
			out[t * hcw + ch] += silu(a);
		}
	}
	out
}

/// The n-gram embeddings `[s][w]` of `ids` from the table file.
pub fn ngram_embed(h: &ngram::Hash, table: &ngram::Table, ids: &[u32]) -> Result<Vec<f32>, String> {
	let b = table.gather(&ngram_ids(h, ids), 16)?;
	Ok(b.iter()
		.map(|&v| f32::from_bits((v as u32) << 16))
		.collect())
}

/// The hash of the checkpoint's PLE layer, checked against the buffers the
/// checkpoint stores.
pub fn ngram_hash(ck: &Checkpoint) -> Result<ngram::Hash, String> {
	let h = Dims::of(ck)?.hash();
	if ple_hash_of_checkpoint(ck)? != h {
		return Err("PLE hash differs from the checkpoint's buffers".into());
	}
	Ok(h)
}

/// The n-gram row ids `[s][16]` of a sequence.
pub fn ngram_ids(h: &ngram::Hash, ids: &[u32]) -> Vec<[u64; ngram::HEADS]> {
	let mut c = ngram::Ctx::new(EOS);
	ids.iter().map(|&t| h.ids(c.push(t, EOS))).collect()
}

/// [`ngram_embed`] with the rows read from the checkpoint's table shards.
pub fn ngram_embed_ck(ck: &Checkpoint, ids: &[u32]) -> Result<Vec<f32>, String> {
	ngram_rows_ck(ck, &ngram_ids(&ngram_hash(ck)?, ids))
}

/// The embeddings of the n-gram rows `[s][16]`, from the checkpoint's shards.
pub fn ngram_rows_ck(ck: &Checkpoint, rows: &[[u64; ngram::HEADS]]) -> Result<Vec<f32>, String> {
	let pre = format!("{P}layers.{PLE_LAYER}.ple.ple_embedding.ngram_embedding.shard_");
	let sh = ck.shape(&format!("{pre}0.weight"))?;
	let (per, dim) = (sh[0], sh[1]);
	// in file order: the checkpoint may be on a disk with slow seeks
	let mut at: Vec<(u64, usize)> = rows.iter().flatten().copied().zip(0..).collect();
	at.sort_unstable();
	let mut out = vec![0f32; at.len() * dim];
	let (mut last, mut v) = (u64::MAX, Vec::new());
	for (r, i) in at {
		if r != last {
			let (s, k) = (r as usize / per, r as usize % per);
			v = ck.rows(&format!("{pre}{s}.weight"), k, k + 1)?;
			last = r;
		}
		out[i * dim..][..dim].copy_from_slice(&v);
	}
	Ok(out)
}

/// [`ngram_rows_ck`] from the copy `table` of the shards (`ngram.bf16`), if it
/// exists: on a fast disk that takes seconds, the shards on a slow one minutes.
pub fn ngram_rows(
	ck: &Checkpoint,
	table: &std::path::Path,
	rows: &[[u64; ngram::HEADS]],
) -> Result<Vec<f32>, String> {
	if !table.exists() {
		return ngram_rows_ck(ck, rows);
	}
	ngram_rows_of(table, rows, Dims::of(ck)?.w)
}

/// The embeddings `[s][w]` of the n-gram rows `[s][16]` from the file `table`.
pub fn ngram_rows_of(
	table: &std::path::Path,
	rows: &[[u64; ngram::HEADS]],
	w: usize,
) -> Result<Vec<f32>, String> {
	use std::io::{Read, Seek, SeekFrom};
	const PART: usize = 256;
	let dim = w / ngram::HEADS;
	let er = |e: std::io::Error| format!("{}: {e}", table.display());
	let mut out = vec![0f32; rows.len() * ngram::HEADS * dim];
	let p = Ptr(out.as_mut_ptr());
	let failed = std::sync::Mutex::new(Ok(()));
	par_for(rows.len().div_ceil(PART), |t| {
		let p = p;
		let part = &rows[t * PART..((t + 1) * PART).min(rows.len())];
		let read = || -> std::io::Result<()> {
			let mut f = std::fs::File::open(table)?;
			let mut b = vec![0u8; dim * 2];
			for (i, &r) in part.iter().flatten().enumerate() {
				f.seek(SeekFrom::Start(r * dim as u64 * 2))?;
				f.read_exact(&mut b)?;
				let at = (t * PART * ngram::HEADS + i) * dim;
				for (j, c) in b.chunks_exact(2).enumerate() {
					let v = (u16::from_le_bytes([c[0], c[1]]) as u32) << 16;
					// SAFETY: part t owns the rows of its tokens
					unsafe { *p.0.add(at + j) = f32::from_bits(v) };
				}
			}
			Ok(())
		};
		if let Err(e) = read() {
			*failed.lock().unwrap() = Err(er(e));
		}
	});
	failed.into_inner().unwrap().map(|_| out)
}

/// One layer over the streams `x` `[s][HC w]` (in place); `e`: the n-gram
/// embeddings (layer 1 only); `ex`: the routed experts' weights.
pub fn forward(
	ex: &dyn Experts,
	layer: &Layer,
	x: &mut [f32],
	e: Option<&[f32]>,
	s: usize,
) -> Result<Taps, String> {
	forward_as(ex, layer, x, e, s, layer.act8)
}

/// [`forward`] with the MatMul inputs rounded by `act`.
pub fn forward_as(
	ex: &dyn Experts,
	layer: &Layer,
	x: &mut [f32],
	e: Option<&[f32]>,
	s: usize,
	act: Act8,
) -> Result<Taps, String> {
	if let (Some(p), Some(e)) = (&layer.ple, e) {
		let add = ple(p, x, e, s);
		x.iter_mut().zip(&add).for_each(|(a, b)| *a += b);
	}
	let w = layer.moe.d.w;
	let h = layer.hc_a.apply(x, s);
	let mixed = act.dense_rows(&h.mixed, w);
	let mut keys = Vec::new();
	let (mix, wo) = match &layer.mixer {
		Mixer::Delta(d) => (delta_mixer(d, &mixed, s), &d.wo),
		Mixer::Attn(a) => {
			keys = indexer(a, &mixed, s);
			(attn_over(a, &mixed, s, &keys), &a.wo)
		}
	};
	let k = mix.len() / s;
	let out = Act8 {
		f16: act.f16 || act.out16,
		..act
	};
	let y = linear(&out.dense_rows(&mix, k), s, k, wo, w);
	drop(mixed);
	inject(x, &y, &h.inj, s);
	let hm = layer.hc_m.apply(x, s);
	let (y, sdown, routes, edown) = moe(ex, &layer.moe, &hm.mixed, s, act)?;
	inject(x, &y, &hm.inj, s);
	Ok(Taps {
		hc_a: h.xn,
		hc_m: hm.xn,
		mid_a: h.mid,
		mid_m: hm.mid,
		proj: h.mixed,
		out: mix,
		moe: hm.mixed,
		sdown,
		edown,
		routes,
		keys,
	})
}

/// The MTP layer (`mtp.*`): an attention layer of its own that drafts the
/// token after the next one.
pub struct Mtp {
	pub d: Dims,
	/// `1 + weight` of the embedding's norm `[w]` and of the one norm over
	/// all streams `[HC w]`
	pub ne: Vec<f32>,
	pub nh: Vec<f32>,
	/// `[w][w]`
	pub fe: Vec<f32>,
	pub fh: Vec<f32>,
	pub layer: Layer,
	pub mixer: Hc,
}

impl Mtp {
	/// [`Layer::turned`]
	pub fn turned(mut self, t: &Option<Turns>) -> Mtp {
		self.layer = self.layer.turned(t);
		self
	}

	pub fn load(ck: &Checkpoint) -> Result<Mtp, String> {
		let d = Dims::of(ck)?;
		Ok(Mtp {
			d,
			ne: norm_w(ck, "mtp.pre_fc_norm_embedding.weight", d.w)?,
			nh: norm_w(ck, "mtp.pre_fc_norm_hidden.weight", d.hcw())?,
			fe: ck.mat("mtp.fc_embedding.weight", d.w, d.w)?,
			fh: ck.mat("mtp.fc_hidden.weight", d.w, d.w)?,
			layer: layer_at(ck, "mtp.layers.0.", true, false)?,
			mixer: Hc::load(ck, "mtp.hyper_connection_mixer.", false)?,
		})
	}

	/// The layer's input `[s][HC w]`: row `t` joins the main model's streams
	/// after its last layer at token `t` (`h`, `[s][HC w]`) with the
	/// embedding of token `t + 1` (`next`, `[s][w]`).
	pub fn fuse(&self, h: &[f32], next: &[f32]) -> Fused {
		let (w, hcw) = (self.d.w, self.d.hcw());
		let (s, act) = (next.len() / w, self.layer.act8);
		let emb = rmsnorm(next, w, &self.ne);
		let hidden = rmsnorm(h, hcw, &self.nh);
		let e = linear(&act.dense_rows(&emb, w), s, w, &self.fe, w);
		let mut x = linear(&act.dense_rows(&hidden, w), s * HC, w, &self.fh, w);
		for (xr, er) in x.chunks_exact_mut(hcw).zip(e.chunks_exact(w)) {
			for c in xr.chunks_exact_mut(w) {
				c.iter_mut().zip(er).for_each(|(a, b)| *a += b);
			}
		}
		Fused { x, emb, hidden }
	}

	/// The layer over the fused input `x` (in place; afterwards the streams a
	/// further draft starts from): (its mixer's result, whose `mixed` is the
	/// lm_head's input `[s][w]`, the taps).
	pub fn forward(
		&self,
		ex: &dyn Experts,
		x: &mut [f32],
		s: usize,
	) -> Result<(HcOut, Taps), String> {
		let taps = forward(ex, &self.layer, x, None, s)?;
		Ok((self.mixer.apply(x, s), taps))
	}
}

/// The MTP layer's input `x` and what its two fusion matrices read: the
/// normed embeddings `[s][w]` and the normed streams `[s HC][w]`.
pub struct Fused {
	pub x: Vec<f32>,
	pub emb: Vec<f32>,
	pub hidden: Vec<f32>,
}

/// The token embeddings `[s][w]` of `ids`.
pub fn embeddings(ck: &Checkpoint, ids: &[u32]) -> Result<Vec<f32>, String> {
	let n = format!("{P}embed_tokens.weight");
	let mut x = Vec::with_capacity(ids.len() * ck.shape(&n)?[1]);
	for &id in ids {
		x.extend(ck.rows(&n, id as usize, id as usize + 1)?);
	}
	Ok(x)
}

/// Rows `[s][w]` repeated into the `HC` streams, `[s][HC w]`.
pub fn streams(x: &[f32], w: usize) -> Vec<f32> {
	x.chunks_exact(w)
		.flat_map(|r| std::iter::repeat_n(r, HC).flatten())
		.copied()
		.collect()
}

/// The token embeddings of `ids` repeated into the `HC` streams, `[s][HC w]`.
pub fn embed(ck: &Checkpoint, ids: &[u32]) -> Result<Vec<f32>, String> {
	Ok(streams(&embeddings(ck, ids)?, Dims::of(ck)?.w))
}

/// The final mixer's output `[s][w]` (the lm_head's input; no final norm).
pub fn final_mix(ck: &Checkpoint, x: &[f32], s: usize) -> Result<Vec<f32>, String> {
	Ok(Hc::load(ck, &format!("{P}hyper_connection_mixer."), false)?
		.apply(x, s)
		.mixed)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn rounding_keeps_the_grid_and_rotation_tames_an_outlier() {
		let mut x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.7).sin()).collect();
		x[17] = 100.0;
		let err = |a: &[f32]| -> f32 { a.iter().zip(&x).map(|(a, b)| (a - b) * (a - b)).sum() };
		let act = |s: &str| Act8::parse(s).unwrap();
		let plain = act("gu").rows(&x, 256, true);
		let step = 100.0 / 127.0;
		assert!(plain
			.iter()
			.all(|v| ((v / step).round() * step - v).abs() < 1e-4));
		let rot = act("gu,rot").rows(&x, 256, true);
		assert!(err(&rot) < 0.05 * err(&plain));
		assert!(err(&act("gu,f16").rows(&x, 256, true)) < 1e-2 * err(&rot));
		assert_eq!(*act("").rows(&x, 256, false), x[..]);
		assert!(Act8::parse("gates").is_err());
	}
}
