//! The VAE ([`super::vae`]) on the discrete GPU: encoder and decoder, every
//! feature map in VRAM (f32, pixel-major as on the cores) from the input's
//! upload to the result's download. Convolutions run as GEMMs over gathered
//! taps on f16 cooperative matrices with f32 sums (`vae_conv.glsl`, the RMS
//! norm + SiLU, the 2x upsampling, the bias and the residual inside it),
//! the norms' scales per pixel in `vae_norm.glsl`, the shortcuts between
//! resolutions in `vae_shuf.glsl`, the mid block's attention in f32
//! (`vae_att.glsl`). The latents' normalization is folded into
//! `post_quant_conv` / `quant_conv`. Weights are read from the checkpoint by the
//! first image, stay in RAM as f16 and are uploaded per convolution, freed after it.

use super::vae::{Map, Vae};
use offload::card::{Buf, Card, Disp, Mem, Pipe};

macro_rules! spv {
	($p:literal) => {
		include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $p)).as_slice()
	};
}

/// Queries a workgroup of `vae_att.glsl` takes.
const QB: u32 = 4;

/// Pixels of the result that a band of the decoder's last two blocks gives: at 4 MP a whole
/// map there is larger than an allocation may be.
const BAND: usize = 3 << 19;
/// Rows a band has on either side more than it gives, at the first of those blocks: what
/// their convolutions reach (6 there, 7 at twice and 1 at the same size) and some.
const HALO: usize = 16;

/// A feature map in VRAM.
#[derive(Clone, Copy)]
struct G {
	h: usize,
	w: usize,
	c: usize,
	b: Buf,
}

/// A convolution's weights as the checkpoint has them: `[co][ci][k][k]`.
struct Wts {
	co: usize,
	ci: usize,
	k: usize,
	w: Vec<f32>,
	b: Vec<f32>,
}

/// The same as the kernel wants them: f16 rows `[co][kp]` of the taps one after the other.
struct Ready {
	co: usize,
	ci: usize,
	k: usize,
	kp: usize,
	w: Vec<u16>,
	b: Vec<f32>,
}

impl Ready {
	fn new(wt: &Wts) -> Ready {
		let (k, ci, co) = (wt.k, wt.ci, wt.co);
		let kp = (k * k * ci).next_multiple_of(32);
		let mut wr = vec![0f32; co * kp];
		for o in 0..co {
			for i in 0..ci {
				for t in 0..k * k {
					wr[o * kp + t * ci + i] = wt.w[(o * ci + i) * k * k + t];
				}
			}
		}
		let mut w = vec![0u16; co * kp];
		quant::f32_to_f16_slice(&wr, &mut w);
		Ready {
			co,
			ci,
			k,
			kp,
			w,
			b: wt.b.clone(),
		}
	}
}

/// What a convolution does besides its GEMM.
#[derive(Default)]
struct Op<'a> {
	/// RMS norm with these gamma weights (checkpoint name) first, then SiLU
	/// if `.1`.
	norm: Option<(&'a str, bool)>,
	up: bool,
	s2: bool,
	add: Option<&'a G>,
	clamp: bool,
}

pub struct CardVae {
	card: Card,
	/// conv, norm, shuf, att
	p: Vec<Pipe>,
	/// the convolutions met so far
	kept: std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<Ready>>>,
}

const CONV: usize = 0;
const NORM: usize = 1;
const SHUF: usize = 2;
const ATT: usize = 3;

fn push(a: &[u64], n: &[u32]) -> Vec<u32> {
	let mut v: Vec<u32> = a
		.iter()
		.flat_map(|&a| [a as u32, (a >> 32) as u32])
		.collect();
	v.extend(n);
	v
}

impl CardVae {
	pub fn new(card: Card) -> Result<CardVae, String> {
		let mut v = CardVae {
			card,
			p: Vec::with_capacity(4),
			kept: Default::default(),
		};
		for (s, spec) in [
			(spv!("src/shaders/vae_conv.spv"), &[][..]),
			(spv!("src/shaders/vae_norm.spv"), &[]),
			(spv!("src/shaders/vae_shuf.spv"), &[]),
			(spv!("src/shaders/vae_att.spv"), &[QB]),
		] {
			let p = v.card.pipe(s, spec)?;
			v.p.push(p);
		}
		Ok(v)
	}

	/// On a device of its own (the first discrete GPU), for checks.
	pub fn open() -> Result<CardVae, String> {
		Self::new(Card::new(None)?)
	}

	fn run(&self, pipe: usize, a: &[u64], n: &[u32], grid: [u32; 3]) -> Result<(), String> {
		let d = Disp {
			pipe: &self.p[pipe],
			bufs: vec![],
			push: push(a, n),
			grid,
			args: None,
		};
		self.card.record(&[d], 1, true)?.run().map(|_| ())
	}

	fn map(&self, h: usize, w: usize, c: usize) -> Result<G, String> {
		let b = self.card.buf((h * w * c * 4) as u64, Mem::Vram)?;
		Ok(G { h, w, c, b })
	}

	fn free(&self, g: G) {
		self.card.free(g.b);
	}

	fn wts(vae: &Vae, name: &str) -> Result<Wts, String> {
		let sh = vae.ck().shape(&format!("{name}.weight"))?.to_vec();
		if sh.len() != 4 || sh[2] != sh[3] {
			return Err(format!("{name}: conv weight shape {sh:?}"));
		}
		Ok(Wts {
			co: sh[0],
			ci: sh[1],
			k: sh[2],
			w: vae.ck().f32(&format!("{name}.weight"))?,
			b: vae.ck().vec(&format!("{name}.bias"), sh[0])?,
		})
	}

	/// Convolution `wt` of `x` (zero padding 1 for 3x3 at stride 1, none at
	/// stride 2 but the right / bottom edge, none for 1x1).
	fn conv_w(&self, vae: &Vae, wt: &Ready, x: &G, op: Op) -> Result<G, String> {
		if x.c != wt.ci {
			return Err(format!(
				"card vae: conv takes {} channels, not {}",
				wt.ci, x.c
			));
		}
		let (k, ci, co) = (wt.k, wt.ci, wt.co);
		let kp = wt.kp;
		let (lh, lw) = if op.up {
			(2 * x.h, 2 * x.w)
		} else {
			(x.h, x.w)
		};
		let (oh, ow) = if op.s2 { (lh / 2, lw / 2) } else { (lh, lw) };
		let (st, pad) = match (k, op.s2) {
			(_, true) => (2, 0),
			(3, false) => (1, 1),
			_ => (1, 0),
		};
		let y = self.map(oh, ow, co)?;
		let wb = self.card.upload(&wt.w)?;
		let bb = self.card.upload(&wt.b)?;
		let (mut inv, mut gb) = (None, None);
		let mut flags = 0u32;
		if let Some((gn, silu)) = op.norm {
			inv = Some(self.norm(x)?);
			gb = Some(self.card.upload(&vae.ck().f32(&format!("{gn}.gamma"))?)?);
			flags |= if silu { 2 } else { 1 };
		}
		if op.clamp {
			flags |= 4;
		}
		if let Some(a) = op.add {
			assert_eq!((a.h, a.w, a.c), (oh, ow, co));
			flags |= 8;
		}
		let r = self.run(
			CONV,
			&[
				x.b.addr,
				wb.addr,
				bb.addr,
				inv.map_or(0, |b| b.addr),
				gb.map_or(0, |b| b.addr),
				op.add.map_or(0, |a| a.b.addr),
				y.b.addr,
			],
			&[
				ci as u32,
				co as u32,
				kp as u32,
				k as u32,
				st,
				pad,
				op.up as u32,
				x.h as u32,
				x.w as u32,
				oh as u32,
				ow as u32,
				flags,
			],
			[(oh * ow).div_ceil(64) as u32, co.div_ceil(64) as u32, 1],
		);
		for b in [Some(wb), Some(bb), inv, gb].into_iter().flatten() {
			self.card.free(b);
		}
		r.map(|_| y)
	}

	/// The weights `name`, made by `f` the first time.
	fn ready(
		&self,
		name: &str,
		f: impl FnOnce() -> Result<Wts, String>,
	) -> Result<std::sync::Arc<Ready>, String> {
		let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
		if let Some(r) = kept.get(name) {
			return Ok(r.clone());
		}
		let r = std::sync::Arc::new(Ready::new(&f()?));
		kept.insert(name.into(), r.clone());
		Ok(r)
	}

	fn conv(&self, vae: &Vae, name: &str, x: &G, op: Op) -> Result<G, String> {
		let w = self.ready(name, || Self::wts(vae, name))?;
		self.conv_w(vae, &w, x, op)
	}

	/// `sqrt(c) / |x[p]|` per pixel.
	fn norm(&self, x: &G) -> Result<Buf, String> {
		let n = x.h * x.w;
		let inv = self.card.buf((n * 4) as u64, Mem::Vram)?;
		self.run(
			NORM,
			&[x.b.addr, inv.addr],
			&[n as u32, x.c as u32],
			[n.div_ceil(8) as u32, 1, 1],
		)?;
		Ok(inv)
	}

	/// `x += AvgDown3D(i)` (mode 0, factor `fs`) or `DupUp3D(i)` (mode 1).
	fn shuf(&self, x: &G, i: &G, ft: usize, fs: usize, mode: u32) -> Result<(), String> {
		let n = x.h * x.w * x.c;
		self.run(
			SHUF,
			&[x.b.addr, i.b.addr],
			&[
				n as u32, x.c as u32, i.c as u32, x.w as u32, i.w as u32, ft as u32, fs as u32,
				mode,
			],
			[n.div_ceil(256) as u32, 1, 1],
		)
	}

	/// A residual block of `x` (kept).
	fn res(&self, vae: &Vae, p: &str, x: &G) -> Result<G, String> {
		let sc = format!("{p}.conv_shortcut");
		let short = if vae.ck().has(&format!("{sc}.weight")) {
			Some(self.conv(vae, &sc, x, Op::default())?)
		} else {
			None
		};
		let (n1, n2) = (format!("{p}.norm1"), format!("{p}.norm2"));
		let h = self.conv(
			vae,
			&format!("{p}.conv1"),
			x,
			Op {
				norm: Some((&n1, true)),
				..Op::default()
			},
		)?;
		let o = self.conv(
			vae,
			&format!("{p}.conv2"),
			&h,
			Op {
				norm: Some((&n2, true)),
				add: Some(short.as_ref().unwrap_or(x)),
				..Op::default()
			},
		);
		self.free(h);
		if let Some(s) = short {
			self.free(s);
		}
		o
	}

	/// A residual block that consumes `x`.
	fn res_own(&self, vae: &Vae, p: &str, x: G) -> Result<G, String> {
		let o = self.res(vae, p, &x);
		self.free(x);
		o
	}

	/// The mid block's single-head attention, consuming `x`.
	fn attention(&self, vae: &Vae, p: &str, x: G) -> Result<G, String> {
		let (n, c) = (x.h * x.w, x.c);
		if c > 1536 {
			return Err(format!(
				"card vae: attention over {c} channels (at most 1536)"
			));
		}
		let nn = format!("{p}.norm");
		let qkv = self.conv(
			vae,
			&format!("{p}.to_qkv"),
			&x,
			Op {
				norm: Some((&nn, false)),
				..Op::default()
			},
		)?;
		let a = self.map(x.h, x.w, c)?;
		let r = self.run(
			ATT,
			&[qkv.b.addr, a.b.addr],
			&[n as u32, c as u32],
			[n.div_ceil(QB as usize) as u32, 1, 1],
		);
		self.free(qkv);
		let o = r.and_then(|_| {
			self.conv(
				vae,
				&format!("{p}.proj"),
				&a,
				Op {
					add: Some(&x),
					..Op::default()
				},
			)
		});
		self.free(a);
		self.free(x);
		o
	}

	fn upload(&self, m: &Map) -> Result<G, String> {
		Ok(G {
			h: m.h,
			w: m.w,
			c: m.c,
			b: self.card.upload(&m.d)?,
		})
	}

	fn download(&self, g: G) -> Result<Map, String> {
		let d = self.card.download::<f32>(g.b, g.h * g.w * g.c);
		let (h, w, c) = (g.h, g.w, g.c);
		self.free(g);
		Ok(Map { h, w, c, d: d? })
	}

	/// [`Vae::decode`] on the card.
	pub fn decode(&self, vae: &Vae, lat: &[f32], h: usize, w: usize) -> Result<Map, String> {
		let c = &vae.cfg;
		let z = c.z;
		// de-normalization folded into post_quant_conv: W (x std + mean) + b
		let pq = self.ready("post_quant_conv", || {
			let mut pq = Self::wts(vae, "post_quant_conv")?;
			if pq.k != 1 || pq.ci != z {
				return Err("card vae: post_quant_conv is not 1x1 over the latents".into());
			}
			for o in 0..pq.co {
				for i in 0..z {
					pq.b[o] += pq.w[o * z + i] * c.mean[i];
					pq.w[o * z + i] *= c.std[i];
				}
			}
			Ok(pq)
		})?;
		let l = self.upload(&Map {
			h,
			w,
			c: z,
			d: lat.to_vec(),
		})?;
		let x = self.conv_w(vae, &pq, &l, Op::default());
		self.free(l);
		let x0 = x?;
		let x = self.conv(vae, "decoder.conv_in", &x0, Op::default());
		self.free(x0);
		let mut x = self.res_own(vae, "decoder.mid_block.resnets.0", x?)?;
		x = self.attention(vae, "decoder.mid_block.attentions.0", x)?;
		x = self.res_own(vae, "decoder.mid_block.resnets.1", x)?;
		// all from here on is local: the last two blocks go over bands of rows
		let blocks = c.dim_mult.len();
		let from = blocks.saturating_sub(2);
		for i in 0..from {
			x = self.up_block(vae, i, x)?;
		}
		let grow = h * c.scale / x.h;
		let (hi, wi) = (x.h, x.w);
		let rows = (BAND / (wi * grow * grow)).max(2 * HALO);
		let bands = hi.div_ceil(rows);
		let mut all = Map {
			h: hi * grow,
			w: wi * grow,
			c: 0,
			d: Vec::new(),
		};
		for b in 0..bands {
			let (r0, r1) = (b * hi / bands, (b + 1) * hi / bands);
			let (a0, a1) = (r0.saturating_sub(HALO), (r1 + HALO).min(hi));
			let mut y = match bands {
				1 => x,
				_ => self.rows(&x, a0, a1)?,
			};
			for i in from..blocks {
				y = self.up_block(vae, i, y)?;
			}
			let o = self.conv(
				vae,
				"decoder.conv_out",
				&y,
				Op {
					norm: Some(("decoder.norm_out", true)),
					clamp: true,
					..Op::default()
				},
			);
			self.free(y);
			let o = self.download(o?)?;
			let row = o.w * o.c;
			all.c = o.c;
			let d = &o.d[(r0 - a0) * grow * row..(r1 - a0) * grow * row];
			all.d.extend_from_slice(d);
		}
		if bands > 1 {
			self.free(x);
		}
		Ok(all)
	}

	/// Rows `a0 .. a1` of `x`.
	fn rows(&self, x: &G, a0: usize, a1: usize) -> Result<G, String> {
		let y = self.map(a1 - a0, x.w, x.c)?;
		let row = (x.w * x.c * 4) as u64;
		let r = (a0 as u64 * row, 0, (a1 - a0) as u64 * row);
		match self.card.run_copy(&[(x.b, y.b, vec![r])]) {
			Ok(_) => Ok(y),
			Err(e) => {
				self.free(y);
				Err(e)
			}
		}
	}

	/// Block `i` of the decoder, which consumes `x`.
	fn up_block(&self, vae: &Vae, i: usize, x: G) -> Result<G, String> {
		let c = &vae.cfg;
		let p = format!("decoder.up_blocks.{i}");
		let up = vae.ck().has(&format!("{p}.upsampler.resample.1.weight"));
		let input = x;
		let mut y = self.res(vae, &format!("{p}.resnets.0"), &input)?;
		for j in 1..=c.res_blocks {
			y = self.res_own(vae, &format!("{p}.resnets.{j}"), y)?;
		}
		if up {
			let u = self.conv(
				vae,
				&format!("{p}.upsampler.resample.1"),
				&y,
				Op {
					up: true,
					..Op::default()
				},
			);
			self.free(y);
			y = u?;
			let ft = if vae.ck().has(&format!("{p}.upsampler.time_conv.weight")) {
				2
			} else {
				1
			};
			self.shuf(&y, &input, ft, 2, 1)?;
		}
		self.free(input);
		Ok(y)
	}

	/// [`Vae::encode`] on the card.
	pub fn encode(&self, vae: &Vae, px: &Map) -> Result<Vec<f32>, String> {
		let c = &vae.cfg;
		if px.c != c.in_ch || !px.h.is_multiple_of(c.scale) || !px.w.is_multiple_of(c.scale) {
			return Err(format!(
				"vae encoder: {}x{}x{} input (want {} channels, sides x{})",
				px.w, px.h, px.c, c.in_ch, c.scale
			));
		}
		let z = c.z;
		// the mean's channels and their normalization folded into quant_conv:
		// (W x + b - mean) / std
		let qc = self.ready("quant_conv", || {
			let mut qc = Self::wts(vae, "quant_conv")?;
			if qc.k != 1 || qc.co != 2 * z {
				return Err("card vae: quant_conv is not 1x1 to 2 z channels".into());
			}
			qc.co = z;
			qc.w.truncate(z * qc.ci);
			qc.b.truncate(z);
			for o in 0..z {
				for v in &mut qc.w[o * qc.ci..(o + 1) * qc.ci] {
					*v /= c.std[o];
				}
				qc.b[o] = (qc.b[o] - c.mean[o]) / c.std[o];
			}
			Ok(qc)
		})?;
		let p = self.upload(px)?;
		let x = self.conv(vae, "encoder.conv_in", &p, Op::default());
		self.free(p);
		let mut x = x?;
		let nb = c.dim_mult.len();
		for i in 0..nb {
			let p = format!("encoder.down_blocks.{i}");
			let input = x;
			let mut y = self.res(vae, &format!("{p}.resnets.0"), &input)?;
			for j in 1..c.res_blocks {
				y = self.res_own(vae, &format!("{p}.resnets.{j}"), y)?;
			}
			let down = vae.ck().has(&format!("{p}.downsampler.resample.1.weight"));
			if down {
				let d = self.conv(
					vae,
					&format!("{p}.downsampler.resample.1"),
					&y,
					Op {
						s2: true,
						..Op::default()
					},
				);
				self.free(y);
				y = d?;
			}
			let ft = if i + 1 < nb && c.t_down.get(i) == Some(&true) {
				2
			} else {
				1
			};
			self.shuf(&y, &input, ft, if down { 2 } else { 1 }, 0)?;
			self.free(input);
			x = y;
		}
		x = self.res_own(vae, "encoder.mid_block.resnets.0", x)?;
		x = self.attention(vae, "encoder.mid_block.attentions.0", x)?;
		x = self.res_own(vae, "encoder.mid_block.resnets.1", x)?;
		let o = self.conv(
			vae,
			"encoder.conv_out",
			&x,
			Op {
				norm: Some(("encoder.norm_out", true)),
				..Op::default()
			},
		);
		self.free(x);
		let o = o?;
		let l = self.conv_w(vae, &qc, &o, Op::default());
		self.free(o);
		Ok(self.download(l?)?.d)
	}
}

impl Drop for CardVae {
	fn drop(&mut self) {
		for p in self.p.drain(..) {
			self.card.drop_pipe(p);
		}
	}
}
