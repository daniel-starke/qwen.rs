//! The transformer (`MiniMaxH3ImageTransformer2DModel`, 33.1B), f32 on the
//! cores, weights converted from BF16 one layer at a time.
//!
//! - Text rows: `context_embedder` (Linear + bias) of the text encoder's
//!   rows, then the token refiner (plain pre-norm blocks, full attention
//!   over the text, no RoPE, no modulation) and its final RMSNorm. None of
//!   it depends on the step, so [`Dit::text_rows`] runs once per job.
//! - Image rows: `proj_in` (Linear + bias) of the packed latents.
//! - 50 blocks over the whole packed sequence with **full** attention:
//!   `x += gate_msa * attn(RMSNorm(x) * (1 + scale_msa) + shift_msa)`, the
//!   same for the SwiGLU MLP. The six modulation rows come per row from a
//!   `(timestep, modality)` table: each block's own `adaln_proj` (Linear
//!   2688 -> 3 x 6 x 5376 + bias) of `SiLU(temb)`; the gates are not
//!   squashed. q / k get a per-head RMSNorm and a rotate-half RoPE over the
//!   first `6 * rope_freq` channels of each head (axes t, h, w, one shared
//!   frequency list), the rest pass through.
//! - Output: RMSNorm * (1 + scale) + shift per timestep (`norm_out`), then
//!   the step's own head (`pdd_proj_out[i]`, Linear + bias) on the image
//!   rows.
//!
//! The timestep embedding is `[cos, sin]` of the **unscaled** `t` in [0, 1]
//! (`t = 1 - sigma`, 1 = clean) through `linear_1 -> SiLU -> linear_2`, with
//! biases.

use super::config::{DitCfg, MODALITIES, REF_T};
use super::layout::Layout;
use crate::ops::{self, Lin};
use cardbuild::st::Checkpoint;
use std::path::Path;

pub struct Dit {
	pub cfg: DitCfg,
	pub ck: Checkpoint,
}

/// `(cos, sin)` per row over the `3 * rope_freq` rotary frequencies
/// (t, h, w); channel `i < 3 * rope_freq` and `i + 3 * rope_freq` share
/// angle `i`.
pub struct Rope {
	pub cos: Vec<f32>,
	pub sin: Vec<f32>,
	pub half: usize,
}

impl Rope {
	pub fn new(cfg: &DitCfg, pos: &[[f32; 3]]) -> Rope {
		let f = cfg.rope_freq;
		let theta = cfg.rope_theta as f32;
		// torch: 1 / theta ** (arange(0, 2f, 2) / 2f), in f32
		let inv: Vec<f32> = (0..f)
			.map(|i| 1.0 / theta.powf((2 * i) as f32 / (2 * f) as f32))
			.collect();
		let half = 3 * f;
		let mut cos = vec![0f32; pos.len() * half];
		let mut sin = vec![0f32; pos.len() * half];
		for (r, p) in pos.iter().enumerate() {
			for ax in 0..3 {
				for (i, &w) in inv.iter().enumerate() {
					let a = p[ax] * w;
					cos[r * half + ax * f + i] = a.cos();
					sin[r * half + ax * f + i] = a.sin();
				}
			}
		}
		Rope { cos, sin, half }
	}

	/// Rotate every head of rows `[n][heads * hd]`.
	pub fn apply(&self, x: &mut [f32], heads: usize, hd: usize) {
		let half = self.half;
		ops::rows_mut_idx(x, heads * hd, |r, row| {
			let (c, s) = (
				&self.cos[r * half..(r + 1) * half],
				&self.sin[r * half..(r + 1) * half],
			);
			for h in 0..heads {
				let v = &mut row[h * hd..h * hd + 2 * half];
				for i in 0..half {
					let (a, b) = (v[i], v[i + half]);
					v[i] = a * c[i] - b * s[i];
					v[i + half] = b * c[i] + a * s[i];
				}
			}
		});
	}
}

/// One block's weights.
pub struct BlockW {
	pub n1: Vec<f32>,
	pub n2: Vec<f32>,
	pub q: Lin,
	pub k: Lin,
	pub v: Lin,
	pub nq: Vec<f32>,
	pub nk: Vec<f32>,
	pub o: Lin,
	pub up: Lin,
	pub gate: Lin,
	pub down: Lin,
}

/// `x[s][k] w^T + b`.
pub fn linear_b(x: &[f32], s: usize, k: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
	let n = b.len();
	let mut y = ops::linear(x, s, k, w, n);
	ops::rows_mut(&mut y, n, |r| {
		r.iter_mut().zip(b).for_each(|(v, &bb)| *v += bb)
	});
	y
}

/// RMSNorm of every row of `x`, then `* (1 + scale) + shift` with the row's
/// modulation: table entry `idx[r]` (`[entries][6][hidden]`), parts `js`
/// (scale) and `js - 1` (shift).
fn rms_mod(x: &[f32], w: &[f32], eps: f32, table: &[f32], idx: &[u16], js: usize) -> Vec<f32> {
	let d = w.len();
	let mut h = x.to_vec();
	ops::rows_mut_idx(&mut h, d, |r, row| {
		ops::rms_row(row, w, eps, false);
		let e = &table[idx[r] as usize * 6 * d..];
		let (sh, sc) = (&e[(js - 1) * d..js * d], &e[js * d..(js + 1) * d]);
		for ((v, &a), &b) in row.iter_mut().zip(sc).zip(sh) {
			*v = *v * (1.0 + a) + b;
		}
	});
	h
}

/// `x += gate * y` with the row's gate (table part `j`).
fn add_gate(x: &mut [f32], y: &[f32], table: &[f32], idx: &[u16], j: usize, d: usize) {
	ops::rows_mut_idx(x, d, |r, row| {
		let g = &table[idx[r] as usize * 6 * d + j * d..][..d];
		for ((a, &b), &gg) in row.iter_mut().zip(&y[r * d..(r + 1) * d]).zip(g) {
			*a += gg * b;
		}
	});
}

impl Dit {
	pub fn open(dir: &Path, cfg: &DitCfg) -> Result<Dit, String> {
		let ck = Checkpoint::open_dir(&dir.join("transformer_diffusers"))?;
		for n in [
			"transformer_blocks.0.adaln_proj.linear.weight",
			"token_refiner.final_norm.weight",
			"pdd_proj_out.0.weight",
		] {
			if !ck.has(n) {
				return Err(format!("transformer: unexpected tensor layout (no {n})"));
			}
		}
		Ok(Dit {
			cfg: cfg.clone(),
			ck,
		})
	}

	fn w(&self, name: &str) -> Result<Vec<f32>, String> {
		self.ck.f32(name)
	}

	/// The weights of block `prefix` (`transformer_blocks.L.` or
	/// `token_refiner.refiner_blocks.L.`).
	pub fn load_block(&self, prefix: &str) -> Result<BlockW, String> {
		let c = &self.cfg;
		let (d, inner, f) = (c.hidden, c.inner(), c.ffn);
		let p = |n: &str| format!("{prefix}{n}");
		let lin = |n: &str, rows: usize, cols: usize| -> Result<Lin, String> {
			Ok(Lin::new(self.ck.mat(&p(n), rows, cols)?, rows, cols))
		};
		let ff0 = p("ff.net.0.proj.weight");
		if self.ck.shape(&ff0)? != [2 * f, d] {
			return Err(format!("{ff0}: expected [{}, {d}]", 2 * f));
		}
		Ok(BlockW {
			n1: self.w(&p("norm1.weight"))?,
			n2: self.w(&p("norm2.weight"))?,
			q: lin("attn.to_q.weight", inner, d)?,
			k: lin("attn.to_k.weight", inner, d)?,
			v: lin("attn.to_v.weight", inner, d)?,
			nq: self.w(&p("attn.norm_q.weight"))?,
			nk: self.w(&p("attn.norm_k.weight"))?,
			o: lin("attn.to_out.0.weight", d, inner)?,
			// SwiGLU: the first half of `net.0.proj` is the value, the second the gate
			up: Lin::new(self.ck.rows(&ff0, 0, f)?, f, d),
			gate: Lin::new(self.ck.rows(&ff0, f, 2 * f)?, f, d),
			down: lin("ff.net.2.weight", d, f)?,
		})
	}

	/// Full attention of rows `h` (`[n][hidden]`, already normalized and
	/// modulated) through `w`: q / k head norms, RoPE (`rope`, `None` in the
	/// refiner), SDPA over all rows, `to_out`.
	fn attention(&self, w: &BlockW, h: &[f32], rope: Option<&Rope>) -> Vec<f32> {
		let c = &self.cfg;
		let (hd, nh) = (c.head_dim, c.heads);
		let n = h.len() / c.hidden;
		let mut qkv = ops::multi(&[&w.q, &w.k, &w.v], h, n).into_iter();
		let (mut q, mut k, v) = (
			qkv.next().unwrap(),
			qkv.next().unwrap(),
			qkv.next().unwrap(),
		);
		ops::rms(&mut q, &w.nq, c.qk_eps, false);
		ops::rms(&mut k, &w.nk, c.qk_eps, false);
		if let Some(r) = rope {
			r.apply(&mut q, nh, hd);
			r.apply(&mut k, nh, hd);
		}
		let mut a = vec![0f32; n * nh * hd];
		quant::attn_block(
			&q,
			&k,
			&v,
			n,
			0,
			nh,
			nh,
			hd,
			1.0 / (hd as f32).sqrt(),
			&mut a,
		);
		drop((q, k, v));
		w.o.apply(&a, n)
	}

	/// The SwiGLU MLP of rows `h` by row chunks, added to `x` through `add`.
	fn mlp(&self, w: &BlockW, h: &[f32], mut add: impl FnMut(usize, &[f32])) {
		let d = self.cfg.hidden;
		let n = h.len() / d;
		for c0 in (0..n).step_by(ops::MLP_CHUNK) {
			let r = ops::MLP_CHUNK.min(n - c0);
			let hc = &h[c0 * d..(c0 + r) * d];
			let mut gu = ops::multi(&[&w.gate, &w.up], hc, r).into_iter();
			let (g, u) = (gu.next().unwrap(), gu.next().unwrap());
			add(c0, &ops::swiglu_down(&w.down, &g, u, r));
		}
	}

	/// The text rows: `context_embedder` of the text encoder's output
	/// (`[n][text_dim]`), the token refiner, its final norm. `tap(j, rows)`
	/// sees each refiner block's output (`j` = refiner block) and the
	/// embedder's (`j = usize::MAX`).
	pub fn text_rows(
		&self,
		te: &[f32],
		mut tap: impl FnMut(usize, &[f32]),
	) -> Result<Vec<f32>, String> {
		let c = &self.cfg;
		let (k, d) = (c.text_dim, c.hidden);
		let n = te.len() / k;
		let mut x = linear_b(
			te,
			n,
			k,
			&self.w("context_embedder.weight")?,
			&self.w("context_embedder.bias")?,
		);
		tap(usize::MAX, &x);
		for j in 0..c.refiner_layers {
			let w = self.load_block(&format!("token_refiner.refiner_blocks.{j}."))?;
			let mut h = x.clone();
			ops::rms(&mut h, &w.n1, c.eps, false);
			let o = self.attention(&w, &h, None);
			x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
			let mut h = x.clone();
			ops::rms(&mut h, &w.n2, c.eps, false);
			self.mlp(&w, &h, |c0, o| {
				x[c0 * d..c0 * d + o.len()]
					.iter_mut()
					.zip(o)
					.for_each(|(a, b)| *a += b);
			});
			tap(j, &x);
		}
		ops::rms(
			&mut x,
			&self.w("token_refiner.final_norm.weight")?,
			c.final_eps,
			false,
		);
		Ok(x)
	}

	/// `proj_in` of packed latent rows `[n][patch_dim]`.
	pub fn image_rows(&self, rows: &[f32]) -> Result<Vec<f32>, String> {
		let k = self.cfg.patch_dim();
		Ok(linear_b(
			rows,
			rows.len() / k,
			k,
			&self.w("proj_in.weight")?,
			&self.w("proj_in.bias")?,
		))
	}

	/// Timestep embedding rows `[ts.len()][temb_dim]`.
	pub fn temb(&self, ts: &[f32]) -> Result<Vec<f32>, String> {
		let c = &self.cfg;
		let fd = c.freq_dim;
		let e = sinusoid(ts, fd);
		let mut h = linear_b(
			&e,
			ts.len(),
			fd,
			&self.w("time_embedder.linear_1.weight")?,
			&self.w("time_embedder.linear_1.bias")?,
		);
		ops::map(&mut h, ops::silu);
		Ok(linear_b(
			&h,
			ts.len(),
			c.temb_hidden,
			&self.w("time_embedder.linear_2.weight")?,
			&self.w("time_embedder.linear_2.bias")?,
		))
	}

	/// Block `l`'s modulation table for timestep embedding rows `temb`:
	/// `[temb rows][MODALITIES][6][hidden]` (`shift_msa, scale_msa,
	/// gate_msa, shift_mlp, scale_mlp, gate_mlp`), addressed by
	/// `t_index * MODALITIES + tag`.
	pub fn adaln(&self, l: usize, temb: &[f32]) -> Result<Vec<f32>, String> {
		let c = &self.cfg;
		let p = format!("transformer_blocks.{l}.adaln_proj.linear.");
		let mut a = temb.to_vec();
		ops::map(&mut a, ops::silu);
		let n = a.len() / c.temb_dim;
		let b = self.w(&format!("{p}bias"))?;
		if b.len() != MODALITIES * 6 * c.hidden {
			return Err(format!("{p}bias: {} values", b.len()));
		}
		Ok(linear_b(
			&a,
			n,
			c.temb_dim,
			&self.w(&format!("{p}weight"))?,
			&b,
		))
	}

	/// A block over the packed rows `x`; `table` from [`Self::adaln`],
	/// `idx[r]` = row `r`'s table entry.
	pub fn block(&self, w: &BlockW, x: &mut [f32], table: &[f32], idx: &[u16], rope: &Rope) {
		let c = &self.cfg;
		let d = c.hidden;
		let h = rms_mod(x, &w.n1, c.eps, table, idx, 1);
		let o = self.attention(w, &h, Some(rope));
		drop(h);
		add_gate(x, &o, table, idx, 2, d);
		drop(o);
		let h = rms_mod(x, &w.n2, c.eps, table, idx, 4);
		let mut ff = vec![0f32; x.len()];
		self.mlp(w, &h, |c0, o| {
			ff[c0 * d..c0 * d + o.len()].copy_from_slice(o)
		});
		add_gate(x, &ff, table, idx, 5, d);
	}

	/// Table entry of every row: `t_index * MODALITIES + tag`.
	pub fn entries(layout: &Layout, tidx: &[u8]) -> Vec<u16> {
		layout
			.tags
			.iter()
			.zip(tidx)
			.map(|(&g, &t)| t as u16 * MODALITIES as u16 + g as u16)
			.collect()
	}

	/// One step's velocity of the image rows (references and target):
	/// `txt` from [`Self::text_rows`], `img` the packed image rows
	/// (`[refs + target][patch_dim]`), `ts` / `tidx` from
	/// [`Layout::row_timesteps`], `step` the head. `tap(l, x)` sees every
	/// block's output (all rows).
	#[allow(clippy::too_many_arguments)]
	pub fn forward(
		&self,
		layout: &Layout,
		rope: &Rope,
		txt: &[f32],
		img: &[f32],
		ts: &[f32],
		tidx: &[u8],
		step: usize,
		mut tap: impl FnMut(usize, &[f32]),
	) -> Result<Vec<f32>, String> {
		let c = &self.cfg;
		let d = c.hidden;
		let mut x = Vec::with_capacity(layout.len() * d);
		x.extend_from_slice(txt);
		x.extend(self.image_rows(img)?);
		if x.len() != layout.len() * d {
			return Err(format!(
				"dit: {} rows for a layout of {}",
				x.len() / d,
				layout.len()
			));
		}
		let temb = self.temb(ts)?;
		let idx = Self::entries(layout, tidx);
		for l in 0..c.layers {
			let w = self.load_block(&format!("transformer_blocks.{l}."))?;
			let table = self.adaln(l, &temb)?;
			self.block(&w, &mut x, &table, &idx, rope);
			tap(l, &x);
		}
		self.out(
			&x[layout.image0() * d..],
			&temb,
			&tidx[layout.image0()..],
			step,
		)
	}

	/// `norm_out`'s `[temb rows][2][hidden]` (shift, scale).
	fn out_table(&self, temb: &[f32]) -> Result<Vec<f32>, String> {
		let c = &self.cfg;
		let mut a = temb.to_vec();
		ops::map(&mut a, ops::silu);
		Ok(linear_b(
			&a,
			a.len() / c.temb_dim,
			c.temb_dim,
			&self.w("norm_out.linear.weight")?,
			&self.w("norm_out.linear.bias")?,
		))
	}

	/// `norm_out` (per row's timestep) and output head `step` of the final
	/// rows `x` (`[n][hidden]`, `tidx` theirs).
	pub fn out(
		&self,
		x: &[f32],
		temb: &[f32],
		tidx: &[u8],
		step: usize,
	) -> Result<Vec<f32>, String> {
		let ss = self.out_table(temb)?;
		let c = &self.cfg;
		let d = c.hidden;
		let nw = self.w("norm_out.norm.weight")?;
		let mut h = x.to_vec();
		ops::rows_mut_idx(&mut h, d, |r, row| {
			ops::rms_row(row, &nw, c.final_eps, false);
			let e = &ss[tidx[r] as usize * 2 * d..];
			let (sh, sc) = (&e[..d], &e[d..2 * d]);
			for ((v, &a), &b) in row.iter_mut().zip(sc).zip(sh) {
				*v = *v * (1.0 + a) + b;
			}
		});
		let n = x.len() / d;
		let p = format!("pdd_proj_out.{step}.");
		Ok(linear_b(
			&h,
			n,
			d,
			&self.w(&format!("{p}weight"))?,
			&self.w(&format!("{p}bias"))?,
		))
	}
}

/// The timesteps' sinusoidal embedding `[ts][fd]` (`[cos, sin]`, the unscaled `t`).
pub fn sinusoid(ts: &[f32], fd: usize) -> Vec<f32> {
	let half = fd / 2;
	let mut e = vec![0f32; ts.len() * fd];
	for (r, &t) in ts.iter().enumerate() {
		for i in 0..half {
			// diffusers get_timestep_embedding: exp(-ln(1e4) i / half), flip to [cos, sin]
			let f = (-(10000f32.ln()) * i as f32 / half as f32).exp();
			let a = t * f;
			e[r * fd + i] = a.cos();
			e[r * fd + half + i] = a.sin();
		}
	}
	e
}

/// `ts` with [`REF_T`], sorted, distinct: the timesteps of the tables.
pub fn with_ref(ts: &[f32]) -> Vec<f32> {
	let mut all: Vec<f32> = ts.to_vec();
	all.push(REF_T);
	all.sort_by(f32::total_cmp);
	all.dedup();
	all
}
