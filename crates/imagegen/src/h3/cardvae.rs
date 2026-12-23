//! MiniMax-H3-Image's VAE ([`super::vae`]) on the discrete GPU, f16 weights and f32
//! sums, both in its overlapping 256-pixel tiles.
//!
//! Decoder: all tiles of an image go through the 24 ViT blocks at once, a tile's rows
//! (its tokens, the registers, the zero token) apart from the next one's, each tile's
//! attention over its own rows. A head of 64 sits in the attention's rows of 128 with
//! the rest 0, so the output projection takes rows of 128 a head. Products are
//! `mul_f.glsl` on f16 weights; biases, scaled residuals, the SwiGLU and the final
//! LayerNorm `vit.glsl`; norms, queries, keys and values the transformer's kernels.
//!
//! Encoder: [`BATCH`] tiles at once, every map in VRAM. `gn.glsl` gives the group norms'
//! scales and shifts per tile and channel, `vae_act.glsl` a convolution's input with the norm,
//! the SiLU and the mirrored border, `vae_mm.glsl` its product. The few convolutions whose
//! channels do not fit its tiles take `vae_conv.glsl`, which does all of it, a tile at a time.
//!
//! A half's weights are read from the checkpoint by the first image that needs it, stay in RAM
//! as f16, and are in VRAM while the half runs. The cores cut and blend the tiles, arrange
//! pixels and draw the posterior's noise.

use super::config::VaeCfg;
use super::vae::{Conv as Conv3, Map, Vae};
use crate::card::{self, Pool, HP};
use offload::card::{Buf, Card, Disp, Pages, Pipe};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// Tiles the encoder computes at once: their largest maps take 0.5 GB each.
const BATCH: usize = 16;
/// `vae_mm.glsl` for the encoder: output channels of a workgroup, the blocks of 16 of them and
/// of 16 pixels that a subgroup does, tiles of pixels of a run; the invocations.
const WIDE: [usize; 4] = [128, 2, 8, 16];
const LANES: usize = 128;
/// Whether that sums parts of its products in f16.
const HALF: bool = true;

/// Rows of a tile in the decoder's buffers: its tokens, registers and zero token, to
/// a multiple of 16.
fn stride(tokens: usize) -> usize {
	tokens.next_multiple_of(16)
}

/// Positions `mul_f.glsl` reads and writes: whole tiles of 128.
fn padded(n: usize) -> usize {
	n.next_multiple_of(128)
}

struct Pipes {
	mul: Vec<(usize, Pipe)>,
	rms: Pipe,
	qkv: Pipe,
	att: card::Att,
	/// bias, scaled residual, SwiGLU, LayerNorm; by the rows they take
	vit: Vec<((u32, usize), Pipe)>,
	lin: Pipe,
	conv: Pipe,
	act: Pipe,
	mm: Pipe,
	gn: Pipe,
}

/// A half's weights in RAM.
struct Half {
	card: Card,
	pages: Pages,
	buf: Buf,
	/// where each is
	at: HashMap<String, u64>,
	/// the encoder's convolutions
	convs: HashMap<String, Conv>,
	/// width of the decoder's SwiGLU
	f: usize,
}

/// A convolution's sizes. Its weights are f16 rows `[co][kp]` of its taps one after the other.
#[derive(Clone, Copy)]
struct Conv {
	k: usize,
	ci: usize,
	co: usize,
	kp: usize,
}

/// A half's weights as they are read.
#[derive(Default)]
struct Parts {
	data: Vec<u8>,
	at: HashMap<String, u64>,
}

impl Parts {
	fn put(&mut self, name: String, v: &[f32], half: bool) {
		self.data.resize(self.data.len().next_multiple_of(256), 0);
		self.at.insert(name, self.data.len() as u64);
		if half {
			let mut h = vec![0u16; v.len()];
			quant::f32_to_f16_slice(v, &mut h);
			self.data.extend(card::bytes(&h));
		} else {
			self.data.extend(card::bytes(v));
		}
	}

	fn done(self, card: &Card, convs: HashMap<String, Conv>, f: usize) -> Result<Half, String> {
		let mut pages = Pages::new(self.data.len())?;
		pages.bytes_mut()[..self.data.len()].copy_from_slice(&self.data);
		let buf = card.import(pages.ptr(), pages.bytes().len() as u64)?;
		Ok(Half {
			card: card.clone(),
			pages,
			buf,
			at: self.at,
			convs,
			f,
		})
	}
}

pub struct CardVae {
	card: Card,
	cfg: VaeCfg,
	p: Pipes,
	/// the encoder's and the decoder's weights, once they were needed
	halves: [Mutex<Option<Arc<Half>>>; 2],
	/// with `QWEN_CARD_SHARES`: the card's seconds and dispatches of the encoder by kernel and sizes
	shares: Option<Mutex<BTreeMap<String, (f64, usize)>>>,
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
				mul.push((k, card::flat_pipe(card, k, false)?));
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
			att: card::Att::new(card, 1, 128 * h as usize, false)?,
			vit,
			lin: card.pipe(card::spv!("lin"), &[0, 1])?,
			conv: card.pipe(card::spv!("vae_conv"), &[])?,
			act: card.pipe(card::spv!("vae_act"), &[])?,
			mm: card.pipe(
				card::spv!("vae_mm"),
				&[WIDE[1], WIDE[2], WIDE[3], HALF as usize, LANES].map(|v| v as u32),
			)?,
			gn: card.pipe(card::spv!("gn"), &[])?,
		};
		Ok(CardVae {
			card: card.clone(),
			cfg: cfg.clone(),
			p,
			halves: Default::default(),
			shares: std::env::var_os("QWEN_CARD_SHARES")
				.is_some_and(|v| v != "0")
				.then(Default::default),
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

	/// Read the weights of the encoder (0) or the decoder (1), if no image did yet: ahead of their
	/// use, from another thread.
	pub fn ready(&self, vae: &Vae, i: usize) -> Result<(), String> {
		self.half(vae, i).map(|_| ())
	}

	/// The weights of the encoder (0) or the decoder (1).
	fn half(&self, vae: &Vae, i: usize) -> Result<Arc<Half>, String> {
		let mut g = self.halves[i].lock().unwrap_or_else(|e| e.into_inner());
		if let Some(h) = g.as_ref() {
			return Ok(h.clone());
		}
		let h = Arc::new(match i {
			0 => self.read_encoder(vae)?,
			_ => self.read_decoder(vae)?,
		});
		*g = Some(h.clone());
		Ok(h)
	}

	fn read_encoder(&self, vae: &Vae) -> Result<Half, String> {
		let (mut parts, mut convs) = (Parts::default(), HashMap::new());
		let names = vae.ck.names().filter_map(|n| n.strip_suffix(".weight"));
		for n in names.filter(|n| n.starts_with("encoder.")) {
			let (w, b) = (format!("{n}.weight"), format!("{n}.bias"));
			if vae.ck.shape(&w)?.len() == 1 {
				parts.put(w.clone(), &vae.v(&w)?, false);
				parts.put(b.clone(), &vae.v(&b)?, false);
				continue;
			}
			let mut cv = vae.conv(n)?;
			if n == "encoder.conv_out" {
				cv = with_quant(cv, &vae.conv("quant_conv")?)?;
			}
			let (k, ci, co) = (cv.k, cv.cin, cv.cout);
			let kp = (k * k * ci).next_multiple_of(32);
			let mut rows = vec![0f32; co * kp];
			for (o, row) in rows.chunks_exact_mut(kp).enumerate() {
				for (t, to) in row.chunks_exact_mut(ci).take(k * k).enumerate() {
					to.copy_from_slice(&cv.w[(t * co + o) * ci..][..ci]);
				}
			}
			parts.put(w, &rows, true);
			parts.put(b, &cv.b, false);
			convs.insert(n.to_string(), Conv { k, ci, co, kp });
		}
		parts.done(&self.card, convs, 0)
	}

	fn read_decoder(&self, vae: &Vae) -> Result<Half, String> {
		let c = &self.cfg;
		let (d, nh, hd) = (c.dec_dim(), c.dec_heads, c.dec_head_dim);
		let mut parts = Parts::default();
		let mut put = |name: String, v: &[f32], half: bool| parts.put(name, v, half);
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
		parts.done(&self.card, HashMap::new(), f)
	}

	/// Bytes of the weights in RAM.
	pub fn resident_bytes(&self) -> usize {
		let of = |h: &Mutex<Option<Arc<Half>>>| {
			let g = h.lock().unwrap_or_else(|e| e.into_inner());
			g.as_ref().map_or(0, |h| h.pages.bytes().len())
		};
		self.halves.iter().map(of).sum()
	}

	/// Give the weights back (read again by the next job that needs them).
	pub fn release(&self) {
		for h in &self.halves {
			*h.lock().unwrap_or_else(|e| e.into_inner()) = None;
		}
	}

	/// Decode denormalized latents `[latent][h][w]` as [`Vae::decode`] does.
	pub fn decode(
		&self,
		vae: &Vae,
		z: &[f32],
		h: usize,
		w: usize,
	) -> Result<(Vec<f32>, usize, usize), String> {
		let dec = self.half(vae, 1)?;
		let (tiles, per_row, size, ov) = vae.tiles(z, h, w);
		let mut p = Pool::new(&self.card);
		let wts = p.vram(dec.buf.size as usize)?;
		self.card
			.run_copy(&[(dec.buf, wts, vec![(0, 0, wts.size)])])?;
		let s = stride(tiles[0].h * tiles[0].w + self.cfg.dec_registers + 1);
		let mut imgs = Vec::with_capacity(tiles.len());
		for some in tiles.chunks((card::ROWS / s).max(1)) {
			imgs.extend(self.decode_tiles(vae, &dec, wts, some)?);
		}
		drop(p);
		Ok(Vae::blend(imgs, per_row, size, &ov))
	}

	/// The pixels of tiles of one size, at most [`card::ROWS`] rows of them; `wts`: the weights of
	/// `dec` in VRAM.
	fn decode_tiles(
		&self,
		vae: &Vae,
		dec: &Half,
		wts: Buf,
		tiles: &[Map],
	) -> Result<Vec<Vec<f32>>, String> {
		let c = &self.cfg;
		let (d, nh, regs, lat) = (c.dec_dim(), c.dec_heads, c.dec_registers, c.latent);
		let (th, tw) = (tiles[0].h, tiles[0].w);
		let tok = th * tw;
		let s = stride(tok + regs + 1);
		let nt = tiles.len();
		let rows = nt * s;
		let pr = padded(rows);
		let card = &self.card;
		let mut p = Pool::new(card);
		let at = |n: &str| wts.addr + dec.at[n];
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
		let mm = |w: u64, [r, kk]: [usize; 2], x: u64, y: u64| {
			card::flat(self.mul(kk), w, r, x, y, rows)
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
		Ok((0..nt)
			.map(|t| vae.tile_pixels(&o[t * s * px..][..tok * px], th, tw))
			.collect())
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

	/// The moments of an image, as [`Vae::encode_moments`] gives them.
	pub fn encode(
		&self,
		vae: &Vae,
		px: &[f32],
		h: usize,
		w: usize,
	) -> Result<(Vec<f32>, usize, usize), String> {
		let half = self.half(vae, 0)?;
		vae.encode_moments_by(px, h, w, |tiles| {
			let mut pool = Pool::new(&self.card);
			let at = pool.vram(half.buf.size as usize)?;
			self.card
				.run_copy(&[(half.buf, at, vec![(0, 0, at.size)])])?;
			let mut e = Enc {
				v: self,
				half: &half,
				at: at.addr,
				room: tiles.len().min(BATCH),
				n: 0,
				pool,
				spare: Vec::new(),
				steps: Vec::new(),
			};
			let mut all = Vec::with_capacity(tiles.len());
			for t in tiles.chunks(BATCH) {
				all.extend(e.tiles(t)?);
			}
			Ok(all)
		})
	}

	/// With `QWEN_CARD_SHARES`: the card's seconds and dispatches of the encoder by kernel since
	/// the last call, the longest first.
	pub fn shares(&self) -> Vec<(String, f64, usize)> {
		let Some(s) = &self.shares else {
			return Vec::new();
		};
		let s = std::mem::take(&mut *s.lock().unwrap_or_else(|e| e.into_inner()));
		let mut v: Vec<_> = s.into_iter().map(|(k, (t, n))| (k, t, n)).collect();
		v.sort_by(|a, b| b.1.total_cmp(&a.1));
		v
	}
}

/// The convolution `cv` and then the 1x1 one `q` as one, with channels of zeros up to what
/// `vae_mm.glsl` takes.
fn with_quant(cv: Conv3, q: &Conv3) -> Result<Conv3, String> {
	if q.k != 1 || q.cin != cv.cout {
		return Err("vae: quant_conv is not 1x1 over conv_out's channels".into());
	}
	let (ci, co) = (cv.cin, q.cout.next_multiple_of(WIDE[0]));
	let mut w = vec![0f32; cv.k * cv.k * co * ci];
	let mut b = vec![0f32; co];
	for o in 0..q.cout {
		let by = &q.w[o * q.cin..][..q.cin];
		b[o] = q.b[o] + by.iter().zip(&cv.b).map(|(q, b)| q * b).sum::<f32>();
		for t in 0..cv.k * cv.k {
			let to = &mut w[(t * co + o) * ci..][..ci];
			for (q, from) in by.iter().zip(cv.w[t * cv.cout * ci..].chunks_exact(ci)) {
				to.iter_mut().zip(from).for_each(|(t, w)| *t += q * w);
			}
		}
	}
	Ok(Conv3 {
		cout: co,
		w,
		b,
		..cv
	})
}

/// Feature maps `[tiles][h][w][c]` f32 in VRAM.
#[derive(Clone, Copy)]
struct G {
	h: usize,
	w: usize,
	c: usize,
	b: Buf,
}

/// What a convolution does besides its product.
#[derive(Default)]
struct Op<'a> {
	/// the group norm of this name and SiLU first
	norm: Option<&'a str>,
	/// stride 2 after a border of a row / column at the bottom / right only
	s2: bool,
	add: Option<G>,
}

/// The encoder over some tiles: the steps of all its layers, which run as one job. A buffer
/// whose last reader is among the steps so far is free for those after them.
struct Enc<'a> {
	v: &'a CardVae,
	half: &'a Half,
	/// the weights in VRAM
	at: u64,
	/// tiles the buffers have room for, those there are
	room: usize,
	n: usize,
	pool: Pool,
	spare: Vec<Buf>,
	steps: Vec<(String, Disp<'a>)>,
}

impl<'a> Enc<'a> {
	fn take(&mut self, bytes: usize) -> Result<Buf, String> {
		let n = bytes as u64;
		let fit = (0..self.spare.len()).filter(|&i| (n..=2 * n).contains(&self.spare[i].size));
		if let Some(i) = fit.min_by_key(|&i| self.spare[i].size) {
			return Ok(self.spare.swap_remove(i));
		}
		self.pool.vram(bytes)
	}

	fn map(&mut self, h: usize, w: usize, c: usize) -> Result<G, String> {
		// (`vae_mm.glsl` reads and writes 16 pixels at once)
		let b = self.take((self.room * h * w).next_multiple_of(16) * c * 4)?;
		Ok(G { h, w, c, b })
	}

	fn free(&mut self, g: G) {
		self.spare.push(g.b);
	}

	fn push(&mut self, what: String, pipe: &'a Pipe, a: &[u64], n: &[usize], grid: [usize; 3]) {
		let n: Vec<u32> = n.iter().map(|&v| v as u32).collect();
		let d = Disp {
			pipe,
			bufs: vec![],
			push: card::push(a, &n),
			grid: grid.map(|v| v as u32),
			args: None,
		};
		self.steps.push((what, d));
	}

	/// The convolution `name` of `x` (kept).
	fn conv(&mut self, name: &str, x: &G, op: Op) -> Result<G, String> {
		let c = self.half.convs.get(name);
		let Conv { k, ci, co, kp } = *c.ok_or_else(|| format!("vae: no convolution {name}"))?;
		if ci != x.c {
			return Err(format!("{name}: {ci} channels, not {}", x.c));
		}
		let weight = |n: &str, of: &str| self.at + self.half.at[&format!("{n}.{of}")];
		let (w, b) = (weight(name, "weight"), weight(name, "bias"));
		let (oh, ow, st, pad) = match (k, op.s2) {
			(_, true) => ((x.h - 2) / 2 + 1, (x.w - 2) / 2 + 1, 2, 0),
			(3, false) => (x.h, x.w, 1, 1),
			_ => (x.h, x.w, 1, 0),
		};
		let (p, n) = (&self.v.p, self.n);
		let mut own = Vec::new();
		// (mirrored borders)
		let mut flags = 16;
		let (mut scale, mut shift) = (0, 0);
		if let Some(gn) = op.norm {
			let cfg = &self.v.cfg;
			let (g, gb) = (weight(gn, "weight"), weight(gn, "bias"));
			let s = [0; 2].map(|_| self.take(self.room * ci * 4));
			let [sa, sb] = s;
			let (sa, sb) = (sa?, sb?);
			own.extend([sa, sb]);
			(scale, shift) = (sa.addr, sb.addr);
			flags |= 3;
			self.push(
				"group norm".into(),
				&p.gn,
				&[x.b.addr, g, gb, scale, shift],
				&[x.h * x.w, ci, cfg.groups, cfg.norm_eps.to_bits() as usize],
				[cfg.groups, n, 1],
			);
		}
		if let Some(a) = op.add {
			if (a.h, a.w, a.c) != (oh, ow, co) {
				return Err(format!("{name}: the residual is not the output's shape"));
			}
			flags |= 8;
		}
		let add = op.add.map_or(0, |a| a.b.addr);
		let y = self.map(oh, ow, co)?;
		let what = format!("{ow}x{oh} {ci}>{co} k{k}");
		if co.is_multiple_of(WIDE[0]) && ci.is_multiple_of(LANES / 2) {
			let xa = self.take(self.room * (x.h + 2) * (x.w + 2) * ci * 2)?;
			own.push(xa);
			self.push(
				"activations".into(),
				&p.act,
				&[x.b.addr, xa.addr, shift, scale],
				&[ci, x.h, x.w, flags],
				[((x.w + 2) * ci).div_ceil(1024), x.h + 2, n],
			);
			let [channels, _, bt, zp] = WIDE;
			self.push(
				format!("product {what}"),
				&p.mm,
				&[xa.addr, w, b, add, y.b.addr],
				&[ci, co, kp, k, st, pad, 0, x.h, x.w, oh, ow, flags, n],
				[zp, co / channels, (n * oh * ow).div_ceil(16 * bt * zp)],
			);
		} else {
			for t in 0..n as u64 {
				let of = |a: u64, size: usize| if a > 0 { a + t * 4 * size as u64 } else { 0 };
				let a = [
					of(x.b.addr, x.h * x.w * ci),
					w,
					b,
					of(shift, ci),
					of(scale, ci),
					of(add, oh * ow * co),
					of(y.b.addr, oh * ow * co),
				];
				self.push(
					format!("conv {what}"),
					&p.conv,
					&a,
					&[ci, co, kp, k, st, pad, 0, x.h, x.w, oh, ow, flags],
					[(oh * ow).div_ceil(64), co.div_ceil(64), 1],
				);
			}
		}
		self.spare.extend(own);
		Ok(y)
	}

	/// A residual block, which consumes `x`.
	fn resblock(&mut self, pre: &str, x: G) -> Result<G, String> {
		let sc = format!("{pre}.conv_shortcut");
		let mut res = x;
		if self.half.convs.contains_key(&sc) {
			res = self.conv(&sc, &x, Op::default())?;
		}
		let norm = [1, 2].map(|i| format!("{pre}.norm{i}"));
		let first = Op {
			norm: Some(&norm[0]),
			..Op::default()
		};
		let h = self.conv(&format!("{pre}.conv1"), &x, first)?;
		if res.b.addr != x.b.addr {
			self.free(x);
		}
		let second = Op {
			norm: Some(&norm[1]),
			add: Some(res),
			..Op::default()
		};
		let y = self.conv(&format!("{pre}.conv2"), &h, second)?;
		self.free(h);
		self.free(res);
		Ok(y)
	}

	/// The 48 moments of each of `tiles`, which have one size, as [`Vae::encode_tile`].
	fn tiles(&mut self, tiles: &[Map]) -> Result<Vec<Map>, String> {
		let c = &self.v.cfg;
		self.n = tiles.len();
		let one = &tiles[0];
		let x0 = self.map(one.h, one.w, one.c)?;
		let px: Vec<f32> = tiles.iter().flat_map(|t| &t.d).copied().collect();
		card::write(&self.v.card, x0.b, 0, &px)?;
		let mut x = self.conv("encoder.conv_in", &x0, Op::default())?;
		self.free(x0);
		for (j, (&sd, &td)) in c.spatial_down.iter().zip(&c.temporal_down).enumerate() {
			for m in 0..c.layers_per_block {
				x = self.resblock(&format!("encoder.down_blocks.{j}.resnets.{m}"), x)?;
			}
			if sd * td > 1 {
				if sd != 2 {
					return Err(format!(
						"vae: down block {j}: only spatial stride 2 is implemented"
					));
				}
				let name = format!("encoder.down_blocks.{j}.downsamplers.0.conv");
				let half = Op {
					s2: true,
					..Op::default()
				};
				let y = self.conv(&name, &x, half)?;
				self.free(x);
				x = y;
			}
		}
		let norm = Op {
			norm: Some("encoder.norm_out"),
			..Op::default()
		};
		let y = self.conv("encoder.conv_out", &x, norm)?;
		self.free(x);
		x = y;
		self.run()?;
		let size = x.h * x.w * x.c;
		let all = card::read(&self.v.card, x.b, 0, self.n * size)?;
		self.free(x);
		let m = 2 * c.latent;
		let map = |d: &[f32]| Map {
			h: x.h,
			w: x.w,
			c: m,
			d: (d.chunks_exact(x.c).flat_map(|p| &p[..m]))
				.copied()
				.collect(),
		};
		Ok(all.chunks_exact(size).map(map).collect())
	}

	/// Run the steps so far, one after the other.
	fn run(&mut self) -> Result<(), String> {
		let (what, steps): (Vec<String>, Vec<Disp>) = self.steps.drain(..).unzip();
		let one: Vec<&[Disp]> = steps.iter().map(std::slice::from_ref).collect();
		let shares = &self.v.shares;
		let j = self.v.card.record_steps(&one, 1, shares.is_some())?;
		j.run()?;
		if let Some(s) = shares {
			let mut s = s.lock().unwrap_or_else(|e| e.into_inner());
			for (k, t) in what.into_iter().zip(j.marks()?) {
				let e = s.entry(k).or_default();
				*e = (e.0 + t, e.1 + 1);
			}
		}
		Ok(())
	}
}

impl Drop for CardVae {
	fn drop(&mut self) {
		self.release();
		let p = &self.p;
		let all = p.mul.iter().map(|m| &m.1).chain(p.vit.iter().map(|v| &v.1));
		for q in all
			.chain([&p.rms, &p.qkv, &p.lin, &p.conv, &p.act, &p.mm, &p.gn])
			.chain(p.att.pipes())
		{
			self.card.drop_pipe(*q);
		}
	}
}

impl Drop for Half {
	fn drop(&mut self) {
		self.card.free(self.buf);
	}
}
