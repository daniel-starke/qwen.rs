//! MiniMax-H3-Image's VAE ([`super::vae`]) on the discrete GPU, f16 weights and f32
//! sums, both in its overlapping 256-pixel tiles.
//!
//! Decoder: all tiles of an image go through the 24 ViT blocks at once, a tile's rows
//! (its tokens, the registers, the zero token) apart from the next one's, each tile's
//! attention over its own rows. A head of 64 sits in the attention's rows of 128 with
//! the rest 0, so the output projection takes rows of 128 a head. Products are
//! `mul.glsl` on f16 weights; biases, scaled residuals, the SwiGLU and the final
//! LayerNorm `vit.glsl`; norms, queries, keys and values the transformer's kernels.
//!
//! Encoder: every map in VRAM, convolutions `vae_conv.glsl` with reflect padding and
//! the group norm + SiLU of their input inside (`gn.glsl` gives its scale and shift
//! per channel).
//!
//! The cores cut and blend the tiles, arrange pixels and draw the posterior's noise.

use super::config::VaeCfg;
use super::vae::{Map, Vae};
use crate::card::{self, Pool, HP};
use offload::card::{Buf, Card, Disp, Pages, Pipe};

/// Rows of a tile in the decoder's buffers: its tokens, registers and zero token, to
/// a multiple of 16.
fn stride(tokens: usize) -> usize {
	tokens.next_multiple_of(16)
}

/// Positions `mul.glsl` reads and writes: whole tiles of 128.
fn padded(n: usize) -> usize {
	n.next_multiple_of(128)
}

struct Pipes {
	mul: Vec<(usize, Pipe)>,
	rms: Pipe,
	qkv: Pipe,
	att: Pipe,
	/// bias, scaled residual, SwiGLU, LayerNorm; by the rows they take
	vit: Vec<((u32, usize), Pipe)>,
	lin: Pipe,
	conv: Pipe,
	gn: Pipe,
}

/// The decoder's weights in RAM, and where each is.
struct Dec {
	card: Card,
	pages: Pages,
	buf: Buf,
	at: Vec<(String, u64)>,
	f: usize,
}

pub struct CardVae {
	card: Card,
	cfg: VaeCfg,
	p: Pipes,
	dec: std::sync::Mutex<Option<std::sync::Arc<Dec>>>,
	/// the encoder's convolutions as `vae_conv.glsl` takes them, by name, made by the
	/// first tile
	convs: std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<Ready>>>,
}

/// A convolution's f16 rows `[co][kp]` of its taps one after the other, its bias.
struct Ready {
	k: usize,
	ci: usize,
	co: usize,
	kp: usize,
	w: Vec<u16>,
	b: Vec<f32>,
}

impl CardVae {
	pub fn new(card: &Card, cfg: &VaeCfg) -> Result<CardVae, String> {
		let d = cfg.dec_dim();
		let f = d * cfg.dec_ffn_mult;
		let (h, hd) = (cfg.dec_heads as u32, cfg.dec_head_dim as u32);
		if hd > 128 || !d.is_multiple_of(128) {
			return Err(format!("vae: the card's kernels are not for {cfg:?}"));
		}
		let half = ((cfg.dec_head_dim as f64 * cfg.dec_rope_ratio) as u32) / 2;
		let mut mul = Vec::new();
		for k in [d, 128 * cfg.dec_heads, f] {
			if !mul.iter().any(|(kk, _)| *kk == k) {
				mul.push((k, card.pipe(card::spv!("mul"), &[k as u32, 2, 8])?));
			}
		}
		let mut vit = Vec::new();
		for (m, r) in [(0, 3 * d), (0, d), (1, d), (2, f), (3, d), (0, 768)] {
			if !vit.iter().any(|(k, _)| *k == (m, r)) {
				vit.push(((m, r), card.pipe(card::spv!("vit"), &[m, r as u32])?));
			}
		}
		let p = Pipes {
			mul,
			rms: card.pipe(card::spv!("rms"), &[d as u32])?,
			qkv: card.pipe(card::spv!("te_qkv"), &[h, h, half, hd])?,
			att: card.pipe(card::spv!("dit_att"), &[1, 1, 128 * h])?,
			vit,
			lin: card.pipe(card::spv!("lin"), &[0, 1])?,
			conv: card.pipe(card::spv!("vae_conv"), &[])?,
			gn: card.pipe(card::spv!("gn"), &[])?,
		};
		Ok(CardVae {
			card: card.clone(),
			cfg: cfg.clone(),
			p,
			dec: Default::default(),
			convs: Default::default(),
		})
	}

	fn mul(&self, k: usize) -> &Pipe {
		&self.p.mul.iter().find(|m| m.0 == k).expect("a width").1
	}

	fn vit(&self, mode: u32, r: usize) -> &Pipe {
		&self
			.p
			.vit
			.iter()
			.find(|v| v.0 == (mode, r))
			.expect("a step")
			.1
	}

	/// The decoder's weights, read from the checkpoint by the first decode.
	fn dec(&self, vae: &Vae) -> Result<std::sync::Arc<Dec>, String> {
		let mut g = self.dec.lock().unwrap_or_else(|e| e.into_inner());
		if let Some(d) = g.as_ref() {
			return Ok(d.clone());
		}
		let c = &self.cfg;
		let (d, nh, hd) = (c.dec_dim(), c.dec_heads, c.dec_head_dim);
		let mut data: Vec<u8> = Vec::new();
		let mut at = Vec::new();
		let mut put = |name: String, v: &[f32], half: bool| {
			data.resize(data.len().next_multiple_of(256), 0);
			at.push((name, data.len() as u64));
			if half {
				let mut h = vec![0u16; v.len()];
				quant::f32_to_f16_slice(v, &mut h);
				data.extend(card::bytes(&h));
			} else {
				data.extend(card::bytes(v));
			}
		};
		let v = |n: &str| vae.v(n);
		let mut f = 0;
		for l in 0..c.dec_layers {
			let p = |x: &str| format!("decoder.transformer_blocks.{l}.{x}");
			let qkv = [
				v(&p("attn.to_q.weight"))?,
				v(&p("attn.to_k.weight"))?,
				v(&p("attn.to_v.weight"))?,
			]
			.concat();
			put(p("qkv"), &qkv, true);
			let b = [
				v(&p("attn.to_q.bias"))?,
				v(&p("attn.to_k.bias"))?,
				v(&p("attn.to_v.bias"))?,
			]
			.concat();
			put(p("qkv.b"), &b, false);
			// columns of 128 a head, the rest 0
			let o = v(&p("attn.to_out.0.weight"))?;
			let mut wide = vec![0f32; d * 128 * nh];
			for r in 0..d {
				for h in 0..nh {
					for e in 0..hd {
						wide[r * 128 * nh + h * 128 + e] = o[r * d + h * hd + e];
					}
				}
			}
			put(p("o"), &wide, true);
			put(p("o.b"), &v(&p("attn.to_out.0.bias"))?, false);
			for n in [
				"norm1.weight",
				"norm2.weight",
				"scale1",
				"scale2",
				"ff.net.0.proj.bias",
				"ff.net.2.bias",
			] {
				put(p(n), &v(&p(n))?, false);
			}
			let f0 = v(&p("ff.net.0.proj.weight"))?;
			f = f0.len() / d / 2;
			put(p("f0"), &f0, true);
			put(p("f2"), &v(&p("ff.net.2.weight"))?, true);
		}
		let pq = vae.conv("post_quant_conv")?;
		put("post_quant".into(), &pq.w, true);
		put("post_quant.b".into(), &pq.b, false);
		for n in ["decoder.proj_in.weight", "decoder.proj_out.weight"] {
			put(n.into(), &v(n)?, true);
		}
		for n in [
			"decoder.proj_in.bias",
			"decoder.proj_out.bias",
			"decoder.register_tokens",
			"decoder.norm_out.weight",
			"decoder.norm_out.bias",
		] {
			put(n.into(), &v(n)?, false);
		}
		put("ones".into(), &[1f32; 256], false);
		put("zeros".into(), &vec![0f32; d], false);
		let mut pages = Pages::new(data.len())?;
		pages.bytes_mut()[..data.len()].copy_from_slice(&data);
		let buf = self.card.import(pages.ptr(), pages.bytes().len() as u64)?;
		let dec = std::sync::Arc::new(Dec {
			card: self.card.clone(),
			pages,
			buf,
			at,
			f,
		});
		*g = Some(dec.clone());
		Ok(dec)
	}

	/// Bytes of the decoder's weights in RAM.
	pub fn resident_bytes(&self) -> usize {
		let g = self.dec.lock().unwrap_or_else(|e| e.into_inner());
		g.as_ref().map_or(0, |d| d.pages.bytes().len())
	}

	/// Give the decoder's weights back (read again by the next decode).
	pub fn release(&self) {
		*self.dec.lock().unwrap_or_else(|e| e.into_inner()) = None;
		self.convs.lock().unwrap_or_else(|e| e.into_inner()).clear();
	}

	/// The convolution `name`, read from the checkpoint the first time.
	fn ready(&self, vae: &Vae, name: &str) -> Result<std::sync::Arc<Ready>, String> {
		let mut m = self.convs.lock().unwrap_or_else(|e| e.into_inner());
		if let Some(r) = m.get(name) {
			return Ok(r.clone());
		}
		let cv = vae.conv(name)?;
		let (k, ci, co) = (cv.k, cv.cin, cv.cout);
		let kp = (k * k * ci).next_multiple_of(32);
		let mut w = vec![0u16; co * kp];
		for t in 0..k * k {
			for o in 0..co {
				for i in 0..ci {
					w[o * kp + t * ci + i] = quant::fp16::f32_to_fp16(cv.w[(t * co + o) * ci + i]);
				}
			}
		}
		let r = std::sync::Arc::new(Ready {
			k,
			ci,
			co,
			kp,
			w,
			b: cv.b,
		});
		m.insert(name.into(), r.clone());
		Ok(r)
	}

	/// Decode denormalized latents `[latent][h][w]` as [`Vae::decode`] does.
	pub fn decode(
		&self,
		vae: &Vae,
		z: &[f32],
		h: usize,
		w: usize,
	) -> Result<(Vec<f32>, usize, usize), String> {
		let c = &self.cfg;
		let (d, nh, regs, lat) = (c.dec_dim(), c.dec_heads, c.dec_registers, c.latent);
		let dec = self.dec(vae)?;
		let (tiles, per_row, size, ov) = vae.tiles(z, h, w);
		let (th, tw) = (tiles[0].h, tiles[0].w);
		let tok = th * tw;
		let s = stride(tok + regs + 1);
		let nt = tiles.len();
		let rows = nt * s;
		let pr = padded(rows);
		let card = &self.card;
		let mut p = Pool::new(card);
		let wts = p.vram(dec.buf.size as usize)?;
		card.run_copy(&[(dec.buf, wts, vec![(0, 0, wts.size)])])?;
		let at = |n: &str| wts.addr + dec.at.iter().find(|a| a.0 == n).expect("a weight").1;
		// latents, then the tokens
		let mut zl = vec![0f32; rows * lat];
		for (t, m) in tiles.iter().enumerate() {
			zl[t * s * lat..][..tok * lat].copy_from_slice(&m.d);
		}
		let zb = p.put(&zl)?;
		let zq = p.vram(rows * lat * 4)?;
		let x = p.vram(pr * d * 4)?;
		let hn = p.vram(pr * d.max(dec.f) * 2)?;
		let a = p.vram(pr * 128 * nh * 2)?;
		let y = p.vram(pr * (3 * d).max(2 * dec.f) * 4)?;
		let kv = nh * pr * HP * 2;
		let (q, k, v) = (p.vram(kv)?, p.vram(kv)?, p.vram(kv)?);
		let cs = p.put(&self.rope(th, tw, s, nt))?;
		let lin = |w: &str, b: &str, m: [usize; 2], x: u64, y: u64, n: usize| {
			let mut push = card::push(&[at(w), x, y], &[m[0] as u32, m[1] as u32]);
			push.extend(card::push(&[at(b)], &[]));
			Disp {
				pipe: &self.p.lin,
				bufs: vec![],
				push,
				grid: [m[0].div_ceil(256) as u32, n as u32, 1],
				args: None,
			}
		};
		let ds = [
			lin(
				"post_quant",
				"post_quant.b",
				[lat, lat],
				zb.addr,
				zq.addr,
				rows,
			),
			lin(
				"decoder.proj_in.weight",
				"decoder.proj_in.bias",
				[d, lat],
				zq.addr,
				x.addr,
				rows,
			),
		];
		card.record(&ds, 1, true)?.run()?;
		// every tile's registers and zero token
		let mut cp = Vec::new();
		for t in 0..nt {
			let r0 = ((t * s + tok) * d * 4) as u64;
			let (regs_b, zero) = (at("decoder.register_tokens"), at("zeros"));
			let off = |a: u64| a - wts.addr;
			cp.push((r0, off(regs_b), (regs * d * 4) as u64));
			cp.push((r0 + (regs * d * 4) as u64, off(zero), (d * 4) as u64));
		}
		card.run_copy(&[(
			wts,
			x,
			cp.into_iter().map(|(to, from, n)| (from, to, n)).collect(),
		)])?;
		let eps = c.dec_eps.to_bits();
		let mm = |w: u64, [r, kk]: [usize; 2], x: u64, y: u64| Disp {
			pipe: self.mul(kk),
			bufs: vec![],
			push: [
				card::push(&[w, 0, x, y], &[r as u32, 0]),
				card::push(&[0, 0], &[]),
			]
			.concat(),
			grid: [(r / 128) as u32, (rows.div_ceil(128)) as u32, 1],
			args: None,
		};
		let vit =
			|mode: u32, r: usize, a: [u64; 5]| card::rows(self.vit(mode, r), &a, &[eps], rows);
		let f = dec.f;
		let wide = 128 * nh;
		let mut ds = Vec::new();
		for l in 0..c.dec_layers {
			let pn = |x: &str| format!("decoder.transformer_blocks.{l}.{x}");
			ds.push(card::rows(
				&self.p.rms,
				&[x.addr, at(&pn("norm1.weight")), hn.addr],
				&[eps],
				rows,
			));
			ds.push(mm(at(&pn("qkv")), [3 * d, d], hn.addr, y.addr));
			ds.push(vit(0, 3 * d, [y.addr, at(&pn("qkv.b")), 0, 0, 0]));
			let ones = at("ones");
			let push = card::push(
				&[y.addr, ones, cs.addr, q.addr, k.addr, v.addr],
				&[rows as u32, pr as u32, pr as u32, 0, 0, eps],
			);
			ds.push(Disp {
				pipe: &self.p.qkv,
				bufs: vec![],
				push,
				grid: [nh as u32, padded(rows) as u32, 1],
				args: None,
			});
			for t in 0..nt {
				let o = (t * s * HP * 2) as u64;
				let kv = (k.addr + o, v.addr + o, pr, tok + regs + 1);
				let none = (k.addr, v.addr, pr, 0);
				ds.push(card::attention(
					&self.p.att,
					nh,
					(q.addr, pr),
					[t * s, tok + regs + 1],
					kv,
					none,
					a.addr,
					false,
				));
			}
			ds.push(mm(at(&pn("o")), [d, wide], a.addr, y.addr));
			ds.push(vit(
				1,
				d,
				[y.addr, at(&pn("o.b")), x.addr, at(&pn("scale1")), 0],
			));
			ds.push(card::rows(
				&self.p.rms,
				&[x.addr, at(&pn("norm2.weight")), hn.addr],
				&[eps],
				rows,
			));
			ds.push(mm(at(&pn("f0")), [2 * f, d], hn.addr, y.addr));
			ds.push(vit(
				2,
				f,
				[y.addr, at(&pn("ff.net.0.proj.bias")), 0, 0, hn.addr],
			));
			ds.push(mm(at(&pn("f2")), [d, f], hn.addr, y.addr));
			ds.push(vit(
				1,
				d,
				[
					y.addr,
					at(&pn("ff.net.2.bias")),
					x.addr,
					at(&pn("scale2")),
					0,
				],
			));
		}
		let px = 3 * c.ratio() * c.ratio();
		ds.push(vit(
			3,
			d,
			[
				0,
				at("decoder.norm_out.bias"),
				x.addr,
				at("decoder.norm_out.weight"),
				hn.addr,
			],
		));
		ds.push(mm(at("decoder.proj_out.weight"), [px, d], hn.addr, y.addr));
		ds.push(vit(0, px, [y.addr, at("decoder.proj_out.bias"), 0, 0, 0]));
		card.record(&ds, 1, true)?.run()?;
		let o = card::read(card, y, 0, rows * px)?;
		let imgs = (0..nt)
			.map(|t| vae.tile_pixels(&o[t * s * px..][..tok * px], th, tw))
			.collect();
		drop(p);
		Ok(Vae::blend(imgs, per_row, size, &ov))
	}

	/// The decoder's rotary tables `[tiles][s][2][64]`: (h, w) in [-1, 1) at pixel
	/// centers, registers, the zero token and padding at 0.
	fn rope(&self, h: usize, w: usize, s: usize, tiles: usize) -> Vec<f32> {
		let c = &self.cfg;
		let rd = (c.dec_head_dim as f64 * c.dec_rope_ratio) as usize;
		let nf = rd / 4;
		let inv: Vec<f32> = (0..nf)
			.map(|i| 1.0 / (c.dec_rope_theta as f32).powf((i * 4) as f32 / rd as f32))
			.collect();
		let mut one = vec![0f32; s * 128];
		for r in 0..s {
			one[r * 128..r * 128 + 64].fill(1.0);
		}
		for y in 0..h {
			for xx in 0..w {
				let p = [
					2.0 * ((y as f32 + 0.5) / h as f32) - 1.0,
					2.0 * ((xx as f32 + 0.5) / w as f32) - 1.0,
				];
				let r = y * w + xx;
				for ax in 0..2 {
					for (i, &f) in inv.iter().enumerate() {
						let a = 2.0 * std::f32::consts::PI * p[ax] * f;
						one[r * 128 + ax * nf + i] = a.cos();
						one[r * 128 + 64 + ax * nf + i] = a.sin();
					}
				}
			}
		}
		one.repeat(tiles)
	}

	/// A convolution (the checkpoint's `name`, as [`Vae::conv`] gives it) of `x`: 3x3
	/// with reflect padding 1, or at `s2` stride 2 after a reflect pad of one
	/// row / column at the bottom / right, or 1x1. With `gn` the group norm (scale and
	/// shift per channel) and SiLU of the input first, with `add` that map added.
	fn conv(
		&self,
		p: &mut Pool,
		vae: &Vae,
		name: &str,
		x: &G,
		gn: Option<(Buf, Buf)>,
		s2: bool,
		add: Option<&G>,
	) -> Result<G, String> {
		let r = self.ready(vae, name)?;
		let (k, ci, co, kp) = (r.k, r.ci, r.co, r.kp);
		if ci != x.c {
			return Err(format!("{name}: {ci} channels, not {}", x.c));
		}
		let (oh, ow, st, pad) = match (k, s2) {
			(_, true) => ((x.h - 2) / 2 + 1, (x.w - 2) / 2 + 1, 2, 0),
			(3, false) => (x.h, x.w, 1, 1),
			_ => (x.h, x.w, 1, 0),
		};
		let y = G {
			h: oh,
			w: ow,
			c: co,
			b: p.vram(oh * ow * co * 4)?,
		};
		let mut t = Pool::new(&self.card);
		let (wb, bb) = (t.put(&r.w)?, t.put(&r.b)?);
		let mut flags = 16u32;
		if gn.is_some() {
			flags |= 3;
		}
		if let Some(a) = add {
			if (a.h, a.w, a.c) != (oh, ow, co) {
				return Err(format!("{name}: the residual is not the output's shape"));
			}
			flags |= 8;
		}
		let (gs, gb) = gn.map_or((0, 0), |(a, b)| (a.addr, b.addr));
		let d = Disp {
			pipe: &self.p.conv,
			bufs: vec![],
			push: card::push(
				&[
					x.b.addr,
					wb.addr,
					bb.addr,
					gb,
					gs,
					add.map_or(0, |a| a.b.addr),
					y.b.addr,
				],
				&[
					ci as u32, co as u32, kp as u32, k as u32, st, pad, 0, x.h as u32, x.w as u32,
					oh as u32, ow as u32, flags,
				],
			),
			grid: [(oh * ow).div_ceil(64) as u32, co.div_ceil(64) as u32, 1],
			args: None,
		};
		self.card.record(&[d], 1, true)?.run()?;
		Ok(y)
	}

	/// The group norm `name`'s scale and shift per channel for `x`.
	fn gn(&self, p: &mut Pool, vae: &Vae, name: &str, x: &G) -> Result<(Buf, Buf), String> {
		let c = &self.cfg;
		let (g, b) = (
			p.put(&vae.v(&format!("{name}.weight"))?)?,
			p.put(&vae.v(&format!("{name}.bias"))?)?,
		);
		let (sa, sb) = (p.vram(x.c * 4)?, p.vram(x.c * 4)?);
		let d = Disp {
			pipe: &self.p.gn,
			bufs: vec![],
			push: card::push(
				&[x.b.addr, g.addr, b.addr, sa.addr, sb.addr],
				&[
					(x.h * x.w) as u32,
					x.c as u32,
					c.groups as u32,
					c.norm_eps.to_bits(),
				],
			),
			grid: [c.groups as u32, 1, 1],
			args: None,
		};
		self.card.record(&[d], 1, true)?.run()?;
		Ok((sa, sb))
	}

	fn resblock(&self, p: &mut Pool, vae: &Vae, pre: &str, x: &G) -> Result<G, String> {
		let sc = format!("{pre}.conv_shortcut");
		let short = match vae.ck.has(&format!("{sc}.weight")) {
			true => Some(self.conv(p, vae, &sc, x, None, false, None)?),
			false => None,
		};
		let n1 = self.gn(p, vae, &format!("{pre}.norm1"), x)?;
		let h = self.conv(p, vae, &format!("{pre}.conv1"), x, Some(n1), false, None)?;
		let n2 = self.gn(p, vae, &format!("{pre}.norm2"), &h)?;
		self.conv(
			p,
			vae,
			&format!("{pre}.conv2"),
			&h,
			Some(n2),
			false,
			Some(short.as_ref().unwrap_or(x)),
		)
	}

	/// The encoder over one tile, as [`Vae::encode_tile`]: the 48 moments.
	pub fn encode_tile(&self, vae: &Vae, px: &Map) -> Result<Map, String> {
		let c = &self.cfg;
		let mut keep = Pool::new(&self.card);
		let x0 = G {
			h: px.h,
			w: px.w,
			c: 3,
			b: keep.put(&px.d)?,
		};
		let mut x = self.conv(&mut keep, vae, "encoder.conv_in", &x0, None, false, None)?;
		for (j, (&sd, &td)) in c.spatial_down.iter().zip(&c.temporal_down).enumerate() {
			// (a pool a block: its maps go when the next block's input is made)
			let mut p = Pool::new(&self.card);
			for m in 0..c.layers_per_block {
				x = self.resblock(
					&mut p,
					vae,
					&format!("encoder.down_blocks.{j}.resnets.{m}"),
					&x,
				)?;
			}
			if sd * td > 1 {
				if sd != 2 {
					return Err(format!(
						"vae: down block {j}: only spatial stride 2 is implemented"
					));
				}
				x = self.conv(
					&mut p,
					vae,
					&format!("encoder.down_blocks.{j}.downsamplers.0.conv"),
					&x,
					None,
					true,
					None,
				)?;
			}
			let mut q = Pool::new(&self.card);
			let kept = G {
				b: q.vram(x.h * x.w * x.c * 4)?,
				..x
			};
			self.card
				.run_copy(&[(x.b, kept.b, vec![(0, 0, kept.b.size.min(x.b.size))])])?;
			drop(p);
			keep = q;
			x = kept;
		}
		let n = self.gn(&mut keep, vae, "encoder.norm_out", &x)?;
		let x = self.conv(&mut keep, vae, "encoder.conv_out", &x, Some(n), false, None)?;
		let x = self.conv(&mut keep, vae, "quant_conv", &x, None, false, None)?;
		let d = card::read(&self.card, x.b, 0, x.h * x.w * x.c)?;
		Ok(Map {
			h: x.h,
			w: x.w,
			c: x.c,
			d,
		})
	}
}

/// A feature map `[h][w][c]` f32 in VRAM.
#[derive(Clone, Copy)]
struct G {
	h: usize,
	w: usize,
	c: usize,
	b: Buf,
}

impl Drop for CardVae {
	fn drop(&mut self) {
		self.release();
		let p = &self.p;
		let all = p.mul.iter().map(|m| &m.1).chain(p.vit.iter().map(|v| &v.1));
		for q in all.chain([&p.rms, &p.qkv, &p.att, &p.lin, &p.conv, &p.gn]) {
			self.card.drop_pipe(*q);
		}
	}
}

impl Drop for Dec {
	fn drop(&mut self) {
		self.card.free(self.buf);
	}
}
