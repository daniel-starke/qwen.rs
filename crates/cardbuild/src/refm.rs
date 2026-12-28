//! The `qwen3_5` models (Qwen3.8-27B) in f32 from the BF16 checkpoint, one
//! layer at a time, their sizes [`Dims`] read from the checkpoint's
//! `config.json`: the reference the graph sets are calibrated against
//! (activation ranges, GPTQ Hessians) and checked with. A chunk starts from
//! zero state at position 0.

use crate::la::linear;
use crate::st::{Checkpoint, Json};
use quant::parallel::par_for;

// The sizes every model of the family has: the kernels of the build and of
// the engine are written for them.
/// Delta-net layers: key heads, head width (keys and values), convolution taps.
pub const HK: usize = 16;
pub const D: usize = 128;
pub const CONV: usize = 4;
/// Attention layers: head width, rotary dims, rotary base.
pub const DA: usize = 256;
pub const RD: usize = 64;
pub const THETA: f64 = 1e7;
/// The pairs of rotary dims that turn by the time, height and width coordinates (interleaved).
pub const MROPE: [usize; 3] = [11, 11, 10];
pub const EPS: f32 = 1e-6;

/// The sizes in which the models of the family may differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
	/// hidden size
	pub w: usize,
	/// width of the feed-forward part
	pub ff: usize,
	/// layers (the MTP layer is layer `nl`)
	pub nl: usize,
	/// delta-net value heads
	pub h: usize,
	/// attention query heads, key / value heads
	pub hq: usize,
	pub hkv: usize,
	/// every so many layers the last is an attention layer, the others delta-nets
	pub every: usize,
}

impl Dims {
	/// The checkpoint's sizes.
	pub fn of(ck: &Checkpoint) -> Result<Dims, String> {
		Dims::from_config(&ck.config)
	}

	/// The sizes in a `config.json`; an error for a model of other sizes than the kernels take or
	/// another layer order, norm, gate or rotary embedding.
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
			ff: n("intermediate_size")?,
			nl: n("num_hidden_layers")?,
			h: n("linear_num_value_heads")?,
			hq: n("num_attention_heads")?,
			hkv: n("num_key_value_heads")?,
			every: n("full_attention_interval")?,
		};
		for (k, want) in [
			("linear_num_key_heads", HK),
			("linear_key_head_dim", D),
			("linear_value_head_dim", D),
			("linear_conv_kernel_dim", CONV),
			("head_dim", DA),
			("mtp_num_hidden_layers", 1),
		] {
			let v = n(k)?;
			if v != want {
				return Err(format!("config.json: {k} is {v}, expected {want}"));
			}
		}
		let s = |k: &str| c.get(k).and_then(Json::str);
		let yes = |j: Option<&Json>| matches!(j, Some(Json::Bool(true)));
		let no = |j: Option<&Json>| matches!(j, Some(Json::Bool(false)) | None);
		if f("rms_norm_eps")? as f32 != EPS
			|| s("hidden_act") != Some("silu")
			|| s("output_gate_type") != Some("swish")
			|| !yes(c.get("attn_output_gate"))
			|| !no(c.get("tie_word_embeddings"))
		{
			return Err("config.json: another norm epsilon, activation or gate".into());
		}
		let rope = c
			.get("rope_parameters")
			.ok_or("config.json: no rope_parameters")?;
		let rf = |k: &str| rope.get(k).and_then(Json::num);
		let sections: Vec<Option<f64>> = rope
			.get("mrope_section")
			.map_or(&[][..], Json::arr)
			.iter()
			.map(Json::num)
			.collect();
		if rf("rope_theta") != Some(THETA)
			|| rf("partial_rotary_factor") != Some(RD as f64 / DA as f64)
			|| !yes(rope.get("mrope_interleaved"))
			|| sections != MROPE.map(|v| Some(v as f64))
		{
			return Err("config.json: another rotary embedding".into());
		}
		let types = c.get("layer_types").map_or(&[][..], Json::arr);
		let kinds = types.iter().enumerate().all(|(l, t)| {
			let want = if d.is_attn(l) {
				"full_attention"
			} else {
				"linear_attention"
			};
			t.str() == Some(want)
		});
		if d.every == 0 || types.len() != d.nl || !kinds || !d.nl.is_multiple_of(d.every) {
			return Err("config.json: another order of layers".into());
		}
		// (the widths the kernels take in blocks: the transform's, a workgroup's)
		if !d.h.is_multiple_of(HK)
			|| d.hq == 0
			|| d.hkv == 0
			|| !d.hq.is_multiple_of(d.hkv)
			|| d.hq * DA != d.h * D
			|| !d.w.is_multiple_of(1024)
			|| !d.ff.is_multiple_of(1024)
		{
			return Err("config.json: sizes the kernels do not take".into());
		}
		Ok(d)
	}

	/// A `config.json` of these sizes that [`Dims::from_config`] reads (with an MTP layer, which
	/// it takes for granted).
	pub fn config_json(&self) -> String {
		let kind = |l| match self.is_attn(l) {
			true => "\"full_attention\"",
			false => "\"linear_attention\"",
		};
		let types: Vec<&str> = (0..self.nl).map(kind).collect();
		let rope = format!(
			"{{\"rope_theta\": {THETA:.1}, \"partial_rotary_factor\": {}, \"mrope_interleaved\": true, \"mrope_section\": [{}, {}, {}]}}",
			RD as f64 / DA as f64,
			MROPE[0],
			MROPE[1],
			MROPE[2]
		);
		let n = [
			("hidden_size", self.w),
			("intermediate_size", self.ff),
			("num_hidden_layers", self.nl),
			("linear_num_value_heads", self.h),
			("num_attention_heads", self.hq),
			("num_key_value_heads", self.hkv),
			("full_attention_interval", self.every),
			("linear_num_key_heads", HK),
			("linear_key_head_dim", D),
			("linear_value_head_dim", D),
			("linear_conv_kernel_dim", CONV),
			("head_dim", DA),
			("mtp_num_hidden_layers", 1),
		];
		let n: Vec<String> = n.iter().map(|(k, v)| format!("\"{k}\": {v}")).collect();
		format!(
			"{{\"text_config\": {{{}, \"rms_norm_eps\": {EPS:e}, \"hidden_act\": \"silu\", \"output_gate_type\": \"swish\", \"attn_output_gate\": true, \"tie_word_embeddings\": false, \"rope_parameters\": {rope}, \"layer_types\": [{}]}}}}\n",
			n.join(", "),
			types.join(", ")
		)
	}

	/// Whether layer `l` of the main model is an attention layer.
	pub fn is_attn(&self, l: usize) -> bool {
		l % self.every == self.every - 1
	}

	/// The attention layers of the main model.
	pub fn attn_layers(&self) -> usize {
		self.nl / self.every
	}

	/// Which of them the attention layer `l` is; the MTP layer (`nl`) comes after them.
	pub fn attn_index(&self, l: usize) -> usize {
		l / self.every
	}

	/// Width of the mixers' output: the delta-net's heads, the same as the attention's.
	pub fn wo(&self) -> usize {
		self.h * D
	}

	/// Width of the delta-net's joint q / k / v projection.
	pub fn nqkv(&self) -> usize {
		2 * HK * D + self.h * D
	}

	/// Width of the attention's keys, and of its values.
	pub fn kv(&self) -> usize {
		self.hkv * DA
	}
}

pub struct Mlp {
	pub ln2: Vec<f32>,
	pub wg: Vec<f32>,
	pub wu: Vec<f32>,
	pub wd: Vec<f32>,
}

pub struct Delta {
	pub ln1: Vec<f32>,
	pub wqkv: Vec<f32>,
	pub wz: Vec<f32>,
	pub wa: Vec<f32>,
	pub wb: Vec<f32>,
	/// `[10240][4]`
	pub conv: Vec<f32>,
	pub dtb: Vec<f32>,
	/// `-exp(A_log)`
	pub acoef: Vec<f32>,
	pub gnw: Vec<f32>,
	pub wo: Vec<f32>,
}

pub struct Attn {
	pub ln1: Vec<f32>,
	/// `[24][2][256]` rows: per head the query rows, then the gate rows
	pub wq: Vec<f32>,
	pub wk: Vec<f32>,
	pub wv: Vec<f32>,
	pub qnw: Vec<f32>,
	pub knw: Vec<f32>,
	pub wo: Vec<f32>,
}

pub enum Mixer {
	Delta(Delta),
	Attn(Attn),
}

pub struct Layer {
	pub d: Dims,
	pub mixer: Mixer,
	pub mlp: Mlp,
}

/// The inputs of a layer's four quantized MatMul groups, `[s][k]` each:
/// the projection (qkv / z / a / b, or q / k / v), the output projection,
/// gate / up and down.
pub struct Taps {
	pub proj: Vec<f32>,
	pub out: Vec<f32>,
	pub gu: Vec<f32>,
	pub down: Vec<f32>,
}

/// The weight of one of the model's RMSNorms: the checkpoint stores it less
/// one (`y = x / rms(x) * (1 + weight)`). The delta-net's gated norm
/// (`linear_attn.norm`) stores its weight as it is used.
pub fn norm_w(ck: &Checkpoint, name: &str, n: usize) -> Result<Vec<f32>, String> {
	Ok(ck.vec(name, n)?.iter().map(|w| 1.0 + w).collect())
}

fn mlp_of(ck: &Checkpoint, d: &Dims, p: &str) -> Result<Mlp, String> {
	let (w, ff) = (d.w, d.ff);
	Ok(Mlp {
		ln2: norm_w(ck, &format!("{p}.post_attention_layernorm.weight"), w)?,
		wg: ck.mat(&format!("{p}.mlp.gate_proj.weight"), ff, w)?,
		wu: ck.mat(&format!("{p}.mlp.up_proj.weight"), ff, w)?,
		wd: ck.mat(&format!("{p}.mlp.down_proj.weight"), w, ff)?,
	})
}

fn attn_of(ck: &Checkpoint, d: &Dims, p: &str) -> Result<Attn, String> {
	let w = d.w;
	Ok(Attn {
		ln1: norm_w(ck, &format!("{p}.input_layernorm.weight"), w)?,
		wq: ck.mat(&format!("{p}.self_attn.q_proj.weight"), 2 * d.hq * DA, w)?,
		wk: ck.mat(&format!("{p}.self_attn.k_proj.weight"), d.kv(), w)?,
		wv: ck.mat(&format!("{p}.self_attn.v_proj.weight"), d.kv(), w)?,
		qnw: norm_w(ck, &format!("{p}.self_attn.q_norm.weight"), DA)?,
		knw: norm_w(ck, &format!("{p}.self_attn.k_norm.weight"), DA)?,
		wo: ck.mat(&format!("{p}.self_attn.o_proj.weight"), w, d.hq * DA)?,
	})
}

/// Layer `l` of the language model.
pub fn load_layer(ck: &Checkpoint, l: usize) -> Result<Layer, String> {
	let d = Dims::of(ck)?;
	let (w, h) = (d.w, d.h);
	let p = format!("model.language_model.layers.{l}");
	let mixer = if d.is_attn(l) {
		Mixer::Attn(attn_of(ck, &d, &p)?)
	} else {
		let q = format!("{p}.linear_attn");
		Mixer::Delta(Delta {
			ln1: norm_w(ck, &format!("{p}.input_layernorm.weight"), w)?,
			wqkv: ck.mat(&format!("{q}.in_proj_qkv.weight"), d.nqkv(), w)?,
			wz: ck.mat(&format!("{q}.in_proj_z.weight"), d.wo(), w)?,
			wa: ck.mat(&format!("{q}.in_proj_a.weight"), h, w)?,
			wb: ck.mat(&format!("{q}.in_proj_b.weight"), h, w)?,
			conv: ck.mat(&format!("{q}.conv1d.weight"), d.nqkv(), CONV)?,
			dtb: ck.vec(&format!("{q}.dt_bias"), h)?,
			acoef: ck
				.vec(&format!("{q}.A_log"), h)?
				.iter()
				.map(|a| -a.exp())
				.collect(),
			gnw: ck.vec(&format!("{q}.norm.weight"), D)?,
			wo: ck.mat(&format!("{q}.out_proj.weight"), w, d.wo())?,
		})
	};
	Ok(Layer {
		d,
		mixer,
		mlp: mlp_of(ck, &d, &p)?,
	})
}

/// The MTP block (`mtp.layers.0`, a full-attention layer).
pub fn load_mtp_layer(ck: &Checkpoint) -> Result<Layer, String> {
	let d = Dims::of(ck)?;
	Ok(Layer {
		d,
		mixer: Mixer::Attn(attn_of(ck, &d, "mtp.layers.0")?),
		mlp: mlp_of(ck, &d, "mtp.layers.0")?,
	})
}

/// `x / sqrt(mean(x^2) + eps) * w` per row of `[s][n]`; `w` of `n` values or
/// of a divisor of `n` (repeated).
pub fn rmsnorm(x: &[f32], n: usize, w: &[f32]) -> Vec<f32> {
	rmsnorm_eps(x, n, w, EPS)
}

/// [`rmsnorm`] with another `eps`.
pub fn rmsnorm_eps(x: &[f32], n: usize, w: &[f32], eps: f32) -> Vec<f32> {
	let mut y = vec![0f32; x.len()];
	par_rows(&mut y, n, |t, yr| {
		let xr = &x[t * n..][..n];
		let ms = xr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
		let r = (1.0 / (ms + eps as f64).sqrt()) as f32;
		for (i, (yv, xv)) in yr.iter_mut().zip(xr).enumerate() {
			*yv = xv * r * w[i % w.len()];
		}
	});
	y
}

/// `f(t, row)` for every row of `n` values of `y`, on all threads.
pub fn par_rows(y: &mut [f32], n: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
	let rows = y.len() / n;
	// enough of them that a task is worth its dispatch
	let per = (1usize << 14).div_ceil(n);
	let p = Ptr(y.as_mut_ptr());
	par_for(rows.div_ceil(per), |i| {
		let p = p;
		for t in i * per..((i + 1) * per).min(rows) {
			// SAFETY: every row is one task's
			f(t, unsafe {
				std::slice::from_raw_parts_mut(p.0.add(t * n), n)
			});
		}
	});
}

/// `f` of every value, on all threads.
pub fn par_map(y: &mut [f32], f: impl Fn(f32) -> f32 + Sync + Send) {
	let (n, p) = (y.len(), Ptr(y.as_mut_ptr()));
	const PART: usize = 1 << 14;
	par_for(n.div_ceil(PART), |i| {
		let p = p;
		let at = i * PART;
		// SAFETY: every part is one task's
		let v = unsafe { std::slice::from_raw_parts_mut(p.0.add(at), PART.min(n - at)) };
		v.iter_mut().for_each(|v| *v = f(*v));
	});
}

pub fn silu(x: f32) -> f32 {
	x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
	1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
	if x > 20.0 {
		x
	} else {
		x.exp().ln_1p()
	}
}

/// The rotary angles' frequencies ([`THETA`], [`RD`] / 2 pairs).
pub fn inv_freq() -> [f64; RD / 2] {
	std::array::from_fn(|i| THETA.powf(-(i as f64) / (RD / 2) as f64))
}

/// Rotate the first [`RD`] channels of every `[DA]` row of `t` (`[s][heads][DA]`)
/// by the angles of position `p0 + row`.
fn rope(t: &mut [f32], s: usize, heads: usize, p0: usize) {
	let f = inv_freq();
	for p in 0..s {
		let cs: Vec<(f32, f32)> = f
			.iter()
			.map(|&w| ((p0 + p) as f64 * w).sin_cos())
			.map(|(s, c)| (c as f32, s as f32))
			.collect();
		for h in 0..heads {
			let r = &mut t[(p * heads + h) * DA..][..RD];
			for i in 0..RD / 2 {
				let (a, b) = (r[i], r[i + RD / 2]);
				r[i] = a * cs[i].0 - b * cs[i].1;
				r[i + RD / 2] = b * cs[i].0 + a * cs[i].1;
			}
		}
	}
}

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
// SAFETY: every use hands disjoint ranges to the tasks.
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

/// The delta-net mixer over `s` positions from zero state: (the gated-norm
/// output `[s][wo]` = the input of out_proj, the projection's input).
fn delta_mixer(dm: &Dims, d: &Delta, x: &[f32], s: usize) -> (Vec<f32>, Vec<f32>) {
	let w = dm.w;
	let xn = rmsnorm(x, w, &d.ln1);
	let qkv = linear(&xn, s, w, &d.wqkv, dm.nqkv());
	let z = linear(&xn, s, w, &d.wz, dm.wo());
	let pa = linear(&xn, s, w, &d.wa, dm.h);
	let pb = linear(&xn, s, w, &d.wb, dm.h);
	let core = DeltaCore {
		h: dm.h,
		conv: &d.conv,
		dtb: &d.dtb,
		acoef: &d.acoef,
		gnw: &d.gnw,
		sigmoid_gate: false,
	};
	(core.run(&qkv, &z, &pa, &pb, s), xn)
}

/// The delta-net's per-layer constants, independent of the model width
/// (shared with [`crate::flash`]'s models, whose output gate is a sigmoid).
pub struct DeltaCore<'a> {
	/// Value heads (a multiple of [`HK`]).
	pub h: usize,
	/// `[2 HK D + h D][4]`
	pub conv: &'a [f32],
	pub dtb: &'a [f32],
	/// `-exp(A_log)`
	pub acoef: &'a [f32],
	pub gnw: &'a [f32],
	pub sigmoid_gate: bool,
}

impl DeltaCore<'_> {
	/// From the projections `qkv` `[s][2 HK D + h D]`, `z` `[s][h D]`, `pa` /
	/// `pb` `[s][h]` over `s` positions from zero state to the gated-norm
	/// output `[s][h D]` (the input of out_proj).
	pub fn run(&self, qkv: &[f32], z: &[f32], pa: &[f32], pb: &[f32], s: usize) -> Vec<f32> {
		let d = self;
		let nh = d.h;
		let nq = 2 * HK * D + nh * D;
		// causal depthwise conv over time (kernel 4, three zero positions before), SiLU
		let mut cv = vec![0f32; s * nq];
		par_rows(&mut cv, nq, |t, row| {
			for j in 0..4 {
				if t + j < 3 {
					continue;
				}
				let src = &qkv[(t + j - 3) * nq..][..nq];
				for (c, o) in row.iter_mut().enumerate() {
					*o += d.conv[c * 4 + j] * src[c];
				}
			}
			row.iter_mut().for_each(|v| *v = silu(*v));
		});
		// q / k: l2-normalized per key head; q also / sqrt(D)
		let l2 = |t: &mut [f32], sc: f32| {
			for r in t.chunks_exact_mut(D) {
				let ss: f64 = r.iter().map(|&v| (v as f64) * (v as f64)).sum();
				let f = (1.0 / (ss + EPS as f64).sqrt()) as f32 * sc;
				r.iter_mut().for_each(|v| *v *= f);
			}
		};
		let mut o = vec![0f32; s * nh * D];
		par_rows(&mut cv, nq, |_, row| {
			l2(&mut row[..HK * D], 1.0 / (D as f32).sqrt());
			l2(&mut row[HK * D..2 * HK * D], 1.0);
		});
		let cv = cv;
		let op = Ptr(o.as_mut_ptr());
		par_for(nh, |h| {
			let op = op;
			let hk = h / (nh / HK);
			// S[k][v]
			let mut st = vec![0f32; D * D];
			let mut kv = [0f32; D];
			for t in 0..s {
				let row = &cv[t * nq..][..nq];
				let q = &row[hk * D..][..D];
				let k = &row[HK * D + hk * D..][..D];
				let v = &row[2 * HK * D + h * D..][..D];
				let g = d.acoef[h] * softplus(pa[t * nh + h] + d.dtb[h]);
				let beta = sigmoid(pb[t * nh + h]);
				let eg = g.exp();
				st.iter_mut().for_each(|x| *x *= eg);
				kv.fill(0.0);
				for (ki, srow) in k.iter().zip(st.chunks_exact(D)) {
					for (a, b) in kv.iter_mut().zip(srow) {
						*a += ki * b;
					}
				}
				for (a, b) in kv.iter_mut().zip(v) {
					*a = (b - *a) * beta;
				}
				for (ki, srow) in k.iter().zip(st.chunks_exact_mut(D)) {
					for (a, b) in srow.iter_mut().zip(&kv) {
						*a += ki * b;
					}
				}
				// SAFETY: head h owns o[t][h][..]
				let ot = unsafe { std::slice::from_raw_parts_mut(op.0.add((t * nh + h) * D), D) };
				ot.fill(0.0);
				for (qi, srow) in q.iter().zip(st.chunks_exact(D)) {
					for (a, b) in ot.iter_mut().zip(srow) {
						*a += qi * b;
					}
				}
			}
		});
		// gated RMSNorm per head: o / rms(o) * gw * act(z)
		let mut a = rmsnorm(&o, D, d.gnw);
		par_rows(&mut a, D, |t, row| {
			for (av, zv) in row.iter_mut().zip(&z[t * D..]) {
				*av *= if d.sigmoid_gate {
					sigmoid(*zv)
				} else {
					silu(*zv)
				};
			}
		});
		a
	}
}

/// The attention mixer over `s` positions from an empty cache: (the gated
/// attention output `[s][hq DA]`, the projection's input).
fn attn_mixer(d: &Dims, a: &Attn, x: &[f32], s: usize) -> (Vec<f32>, Vec<f32>) {
	let (w, hq, hkv) = (d.w, d.hq, d.hkv);
	let xn = rmsnorm(x, w, &a.ln1);
	let qg = linear(&xn, s, w, &a.wq, 2 * hq * DA);
	let k = linear(&xn, s, w, &a.wk, d.kv());
	let v = linear(&xn, s, w, &a.wv, d.kv());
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
	rope(&mut q, s, hq, 0);
	rope(&mut k, s, hkv, 0);
	let scale = 1.0 / (DA as f32).sqrt();
	let mut o = vec![0f32; s * hq * DA];
	let op = Ptr(o.as_mut_ptr());
	par_for(s * hq, |i| {
		let op = op;
		let (t, h) = (i / hq, i % hq);
		let kh = h / (hq / hkv);
		let qr = &q[(t * hq + h) * DA..][..DA];
		let sc: Vec<f32> = (0..=t)
			.map(|u| {
				qr.iter()
					.zip(&k[(u * hkv + kh) * DA..][..DA])
					.map(|(a, b)| a * b)
					.sum::<f32>() * scale
			})
			.collect();
		let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
		let p: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
		let sum: f32 = p.iter().sum();
		// SAFETY: task i owns o[t][h][..]
		let ot = unsafe { std::slice::from_raw_parts_mut(op.0.add((t * hq + h) * DA), DA) };
		ot.fill(0.0);
		for (u, pu) in p.iter().enumerate() {
			let w = pu / sum;
			for (a, b) in ot.iter_mut().zip(&v[(u * hkv + kh) * DA..][..DA]) {
				*a += w * b;
			}
		}
	});
	for (ov, g) in o.iter_mut().zip(&gate) {
		*ov *= sigmoid(*g);
	}
	(o, xn)
}

/// One layer over the chunk `x` `[s][w]`: (the residual after it, the taps).
pub fn forward(layer: &Layer, x: &[f32], s: usize) -> (Vec<f32>, Taps) {
	let dm = &layer.d;
	let (w, ff) = (dm.w, dm.ff);
	let ((mix, proj), wo) = match &layer.mixer {
		Mixer::Delta(d) => (delta_mixer(dm, d, x, s), &d.wo),
		Mixer::Attn(a) => (attn_mixer(dm, a, x, s), &a.wo),
	};
	let mut x1 = linear(&mix, s, dm.wo(), wo, w);
	x1.iter_mut().zip(x).for_each(|(a, b)| *a += b);
	let gu = rmsnorm(&x1, w, &layer.mlp.ln2);
	let g = linear(&gu, s, w, &layer.mlp.wg, ff);
	let mut down = linear(&gu, s, w, &layer.mlp.wu, ff);
	down.iter_mut().zip(&g).for_each(|(u, g)| *u *= silu(*g));
	let mut y = linear(&down, s, ff, &layer.mlp.wd, w);
	y.iter_mut().zip(&x1).for_each(|(a, b)| *a += b);
	(
		y,
		Taps {
			proj,
			out: mix,
			gu,
			down,
		},
	)
}

/// The embeddings of `ids`, `[n][w]`.
pub fn embed(ck: &Checkpoint, ids: &[u32]) -> Result<Vec<f32>, String> {
	let mut x = Vec::with_capacity(ids.len() * Dims::of(ck)?.w);
	for &id in ids {
		x.extend(ck.rows(
			"model.language_model.embed_tokens.weight",
			id as usize,
			id as usize + 1,
		)?);
	}
	Ok(x)
}

/// The output-normed hidden states of `x` (`[s][w]` after the last layer).
pub fn final_norm(ck: &Checkpoint, x: &[f32]) -> Result<Vec<f32>, String> {
	let w = Dims::of(ck)?.w;
	Ok(rmsnorm(
		x,
		w,
		&norm_w(ck, "model.language_model.norm.weight", w)?,
	))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_config_of_the_sizes_reads_back() {
		let d = config(|s| s).unwrap();
		let j = crate::st::parse_json(d.config_json().as_bytes()).unwrap();
		assert_eq!(Dims::from_config(&j), Ok(d));
	}

	/// The text part of Qwen3.8-27B's `config.json`, with `edit` applied to its text.
	fn config(edit: impl Fn(String) -> String) -> Result<Dims, String> {
		let attn = |l: usize| match l % 4 {
			3 => "\"full_attention\"",
			_ => "\"linear_attention\"",
		};
		let types: Vec<&str> = (0..64).map(attn).collect();
		let t = format!(
			r#"{{"model_type": "qwen3_5", "text_config": {{
				"attn_output_gate": true, "full_attention_interval": 4, "head_dim": 256,
				"hidden_act": "silu", "hidden_size": 5120, "intermediate_size": 17408,
				"layer_types": [{}], "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
				"linear_num_key_heads": 16, "linear_num_value_heads": 48,
				"linear_value_head_dim": 128, "mtp_num_hidden_layers": 1,
				"num_attention_heads": 24, "num_hidden_layers": 64, "num_key_value_heads": 4,
				"output_gate_type": "swish", "partial_rotary_factor": 0.25, "rms_norm_eps": 1e-06,
				"rope_parameters": {{"mrope_interleaved": true, "mrope_section": [11, 11, 10],
					"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}},
				"tie_word_embeddings": false, "vocab_size": 248320}}}}"#,
			types.join(", ")
		);
		Dims::from_config(&crate::st::parse_json(edit(t).as_bytes())?)
	}

	#[test]
	fn the_sizes_come_from_the_config() {
		let d = config(|t| t).unwrap();
		let want = Dims {
			w: 5120,
			ff: 17408,
			nl: 64,
			h: 48,
			hq: 24,
			hkv: 4,
			every: 4,
		};
		assert_eq!(d, want);
		assert_eq!(
			(d.nqkv(), d.wo(), d.kv(), d.attn_layers()),
			(10240, 6144, 1024, 16)
		);
		assert!(!d.is_attn(0) && d.is_attn(3) && d.is_attn(63));
		assert_eq!((d.attn_index(7), d.attn_index(d.nl)), (1, 16));
	}

	#[test]
	fn sizes_the_kernels_do_not_take_are_refused() {
		for (from, to) in [
			(
				"\"linear_key_head_dim\": 128",
				"\"linear_key_head_dim\": 64",
			),
			("\"head_dim\": 256", "\"head_dim\": 128"),
			("\"num_attention_heads\": 24", "\"num_attention_heads\": 32"),
			("\"num_key_value_heads\": 4", "\"num_key_value_heads\": 5"),
			("\"hidden_size\": 5120", "\"hidden_size\": 5000"),
			(
				"\"full_attention_interval\": 4",
				"\"full_attention_interval\": 3",
			),
			(
				"\"output_gate_type\": \"swish\"",
				"\"output_gate_type\": \"sigmoid\"",
			),
			("\"rope_theta\": 10000000", "\"rope_theta\": 1000000"),
			(
				"\"mrope_section\": [11, 11, 10]",
				"\"mrope_section\": [16, 8, 8]",
			),
			("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 1e-05"),
		] {
			let e = config(|t| t.replace(from, to));
			assert!(e.is_err(), "{to}: {e:?}");
		}
	}
}
