//! The VAE ([`super::vae`]) on the discrete GPU: encoder and decoder, every
//! feature map in VRAM (f32, pixel-major as on the cores) from the input's
//! upload to the result's download. Convolutions run as products over gathered taps on f16
//! cooperative matrices: `vae_act.glsl` makes a padded f16 map with the RMS norm + SiLU
//! applied, `vae_mm.glsl` multiplies it, with the 2x upsampling, the bias and the residual
//! inside. The few whose channels do not fit its tiles take `vae_conv.glsl`, which does all of it.
//! The norms' scales per pixel come from `vae_norm.glsl`, the shortcuts between
//! resolutions in `vae_shuf.glsl`, the mid block's attention `vae_att.glsl` on the f16 rows of
//! `vae_qkv.glsl`. The latents' normalization is folded into
//! `post_quant_conv` / `quant_conv`. A half's weights are read from the checkpoint by the
//! first image ([`CardVae::ready`] ahead of its use), stay in RAM as f16, in pages the card has
//! imported, and are in VRAM while the half runs.

use super::vae::{Map, Vae};
use offload::card::{Buf, Card, Disp, Mem, Pages, Pipe};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

macro_rules! spv {
	($p:literal) => {
		include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $p)).as_slice()
	};
}

/// Channels of the attention, the encoder's and the decoder's, and the blocks of 16 queries that
/// a workgroup of `vae_att.glsl` takes.
const ATT_C: [usize; 2] = [768, 1152];
const ATT_Q: usize = 1;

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

/// Where a convolution's weights are in a [`Half`], as the kernels take them: f16 rows `[co][kp]`
/// of the taps one after the other, the bias.
#[derive(Clone, Copy)]
struct Conv {
	co: usize,
	ci: usize,
	k: usize,
	kp: usize,
	w: u64,
	b: u64,
}

/// The encoder's or the decoder's weights in RAM.
struct Half {
	card: Card,
	/// (what `buf` is in)
	_pages: Pages,
	buf: Buf,
	convs: HashMap<String, Conv>,
	/// the norms' weights
	gamma: HashMap<String, u64>,
}

impl Half {
	fn new(
		card: &Card,
		convs: Vec<(String, Wts)>,
		norms: Vec<(String, Vec<f32>)>,
	) -> Result<Half, String> {
		let mut size = 0;
		let mut take = |n: usize| {
			let a = size;
			size += n.next_multiple_of(256);
			a as u64
		};
		let mut at = HashMap::new();
		for (n, w) in &convs {
			let kp = (w.k * w.k * w.ci).next_multiple_of(32);
			let c = Conv {
				co: w.co,
				ci: w.ci,
				k: w.k,
				kp,
				w: take(w.co * kp * 2),
				b: take(w.co * 4),
			};
			at.insert(n.clone(), c);
		}
		let gamma: HashMap<_, _> = (norms.iter())
			.map(|(n, v)| (n.clone(), take(v.len() * 4)))
			.collect();
		let mut pages = Pages::new(size)?;
		let to = pages.bytes_mut();
		for (n, wt) in &convs {
			let c = at[n];
			let taps = c.k * c.k;
			let mut row = vec![0f32; c.kp];
			for o in 0..c.co {
				for i in 0..c.ci {
					for t in 0..taps {
						row[t * c.ci + i] = wt.w[(o * c.ci + i) * taps + t];
					}
				}
				let mut h = vec![0u16; c.kp];
				quant::f32_to_f16_slice(&row, &mut h);
				let at = c.w as usize + o * c.kp * 2;
				to[at..][..c.kp * 2].copy_from_slice(crate::card::bytes(&h));
			}
			to[c.b as usize..][..c.co * 4].copy_from_slice(crate::card::bytes(&wt.b));
		}
		for (n, v) in &norms {
			to[gamma[n] as usize..][..v.len() * 4].copy_from_slice(crate::card::bytes(v));
		}
		let buf = card.import(pages.ptr(), pages.bytes().len() as u64)?;
		Ok(Half {
			card: card.clone(),
			_pages: pages,
			buf,
			convs: at,
			gamma,
		})
	}
}

impl Drop for Half {
	fn drop(&mut self) {
		self.card.free(self.buf);
	}
}

/// A half's weights in VRAM at `at`, while it runs.
struct Here<'a> {
	vae: &'a Vae,
	half: &'a Half,
	at: u64,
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
	/// conv, norm, shuf, qkv, act, mm, att
	p: Vec<Pipe>,
	/// the encoder's and the decoder's weights, once they were needed
	halves: [Mutex<Option<Arc<Half>>>; 2],
	/// buffers that a half in work may take again
	spare: Mutex<Vec<Buf>>,
	/// with `QWEN_CARD_SHARES`: the card's seconds and dispatches by kernel and sizes
	shares: Option<Mutex<std::collections::BTreeMap<String, (f64, usize)>>>,
}

const CONV: usize = 0;
const NORM: usize = 1;
const SHUF: usize = 2;
const QKV: usize = 3;
const ACT: usize = 4;
/// `vae_mm.glsl` for output channels that are multiples of [`WIDE`]' first numbers.
const MM: usize = 5;
/// `vae_att.glsl` for [`ATT_C`]' channels.
const ATT: usize = MM + WIDE.len();
/// Output channels a workgroup computes, the blocks of 16 of them and of 16 pixels that a
/// subgroup does, tiles of pixels of a run.
const WIDE: [[usize; 4]; 2] = [[144, 3, 4, 16], [96, 2, 8, 16]];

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
		// (sums in f16, 3 subgroups: the workgroup's size has no default)
		let mm = WIDE.map(|[_, br, bt, zp]| [br, bt, zp, 1, 96].map(|v| v as u32));
		let mut v = CardVae {
			card,
			p: Vec::with_capacity(ATT + ATT_C.len()),
			halves: Default::default(),
			spare: Default::default(),
			shares: std::env::var_os("QWEN_CARD_SHARES")
				.is_some_and(|v| v != "0")
				.then(Default::default),
		};
		for (s, spec) in [
			(spv!("src/shaders/vae_conv.spv"), &[][..]),
			(spv!("src/shaders/vae_norm.spv"), &[]),
			(spv!("src/shaders/vae_shuf.spv"), &[]),
			(spv!("src/shaders/vae_qkv.spv"), &[]),
			(spv!("src/shaders/vae_act.spv"), &[]),
			(spv!("src/shaders/vae_mm.spv"), &mm[0]),
			(spv!("src/shaders/vae_mm.spv"), &mm[1]),
			(
				spv!("src/shaders/vae_att.spv"),
				&[ATT_C[0], ATT_Q].map(|v| v as u32),
			),
			(
				spv!("src/shaders/vae_att.spv"),
				&[ATT_C[1], ATT_Q].map(|v| v as u32),
			),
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

	/// Dispatches one after the other: kernel, addresses, numbers, grid.
	fn run(&self, steps: &[(usize, Vec<u64>, Vec<u32>, [u32; 3])]) -> Result<(), String> {
		let ds: Vec<Disp> = (steps.iter())
			.map(|(pipe, a, n, grid)| Disp {
				pipe: &self.p[*pipe],
				bufs: vec![],
				push: push(a, n),
				grid: *grid,
				args: None,
			})
			.collect();
		let one: Vec<&[Disp]> = ds.iter().map(std::slice::from_ref).collect();
		let j = self.card.record_steps(&one, 1, self.shares.is_some())?;
		j.run()?;
		if let Some(s) = &self.shares {
			let mut s = s.lock().unwrap_or_else(|e| e.into_inner());
			for ((pipe, _, n, _), t) in steps.iter().zip(j.marks()?) {
				let k = match *pipe {
					// (pixels, channels in and out, taps a side)
					CONV => format!("conv {}x{} {}>{} k{}", n[10], n[9], n[0], n[1], n[3]),
					ACT => "activations".into(),
					p if p >= ATT => "attention".into(),
					p if p >= MM => {
						format!("product {}x{} {}>{} k{}", n[10], n[9], n[0], n[1], n[3])
					}
					NORM => "norm".into(),
					SHUF => "shortcut".into(),
					_ => "attention's rows".into(),
				};
				let e = s.entry(k).or_default();
				*e = (e.0 + t, e.1 + 1);
			}
		}
		Ok(())
	}

	/// A buffer in VRAM, one given back if it is not much larger.
	fn take(&self, bytes: usize) -> Result<Buf, String> {
		let mut s = self.spare.lock().unwrap_or_else(|e| e.into_inner());
		let n = bytes as u64;
		let fit = (0..s.len()).filter(|&i| (n..=2 * n).contains(&s[i].size));
		if let Some(i) = fit.min_by_key(|&i| s[i].size) {
			return Ok(s.swap_remove(i));
		}
		// (those left are of another resolution)
		for b in s.drain(..) {
			self.card.free(b);
		}
		self.card.buf(n, Mem::Vram)
	}

	fn give(&self, b: Buf) {
		self.spare.lock().unwrap_or_else(|e| e.into_inner()).push(b);
	}

	/// Run `f` with the weights of the encoder (0) or the decoder (1) in VRAM.
	fn with<T>(
		&self,
		vae: &Vae,
		half: usize,
		f: impl FnOnce(&Here) -> Result<T, String>,
	) -> Result<T, String> {
		let half = self.half(vae, half)?;
		let b = self.card.buf(half.buf.size, Mem::Vram)?;
		let r = (self.card.run_copy(&[(half.buf, b, vec![(0, 0, b.size)])])).and_then(|_| {
			f(&Here {
				vae,
				half: &half,
				at: b.addr,
			})
		});
		self.card.free(b);
		for b in self
			.spare
			.lock()
			.unwrap_or_else(|e| e.into_inner())
			.drain(..)
		{
			self.card.free(b);
		}
		r
	}

	/// Read the decoder's weights, if no image did yet: ahead of [`CardVae::decode`], from
	/// another thread.
	pub fn ready(&self, vae: &Vae) -> Result<(), String> {
		self.half(vae, 1).map(|_| ())
	}

	fn half(&self, vae: &Vae, i: usize) -> Result<Arc<Half>, String> {
		let mut h = self.halves[i].lock().unwrap_or_else(|e| e.into_inner());
		if let Some(h) = &*h {
			return Ok(h.clone());
		}
		let (ck, c) = (vae.ck(), &vae.cfg);
		let of = ["encoder.", "decoder."][i];
		let (mut convs, mut norms) = (Vec::new(), Vec::new());
		for n in ck.names().filter(|n| n.starts_with(of)) {
			// (a single frame does not use the convolutions over time)
			if n.contains("time_conv") {
				continue;
			}
			if let Some(g) = n.strip_suffix(".gamma") {
				norms.push((g.to_string(), ck.f32(n)?));
			}
			if let Some(w) = n.strip_suffix(".weight") {
				convs.push((w.to_string(), Self::wts(vae, w)?));
			}
		}
		let z = c.z;
		if i == 1 {
			// de-normalization folded into post_quant_conv: W (x std + mean) + b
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
			convs.push(("post_quant_conv".into(), pq));
		} else {
			// the mean's channels and their normalization folded into quant_conv:
			// (W x + b - mean) / std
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
			convs.push(("quant_conv".into(), qc));
		}
		let r = Arc::new(Half::new(&self.card, convs, norms)?);
		*h = Some(r.clone());
		Ok(r)
	}

	/// With `QWEN_CARD_SHARES`: the card's seconds and dispatches by kernel since the last call,
	/// the longest first.
	pub fn shares(&self) -> Vec<(String, f64, usize)> {
		let Some(s) = &self.shares else {
			return Vec::new();
		};
		let s = std::mem::take(&mut *s.lock().unwrap_or_else(|e| e.into_inner()));
		let mut v: Vec<_> = s.into_iter().map(|(k, (t, n))| (k, t, n)).collect();
		v.sort_by(|a, b| b.1.total_cmp(&a.1));
		v
	}

	fn map(&self, h: usize, w: usize, c: usize) -> Result<G, String> {
		// (`vae_mm.glsl` reads and writes 16 pixels at once)
		let b = self.take((h * w).next_multiple_of(16) * c * 4)?;
		Ok(G { h, w, c, b })
	}

	fn free(&self, g: G) {
		self.give(g.b);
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

	/// Convolution `name` of `x` (zero padding 1 for 3x3 at stride 1, none at
	/// stride 2 but the right / bottom edge, none for 1x1).
	fn conv(&self, v: &Here, name: &str, x: &G, op: Op) -> Result<G, String> {
		let c = v.half.convs.get(name);
		let c = c.ok_or_else(|| format!("card vae: no convolution {name}"))?;
		if x.c != c.ci {
			return Err(format!(
				"card vae: {name} takes {} channels, not {}",
				c.ci, x.c
			));
		}
		let (k, ci, co, kp) = (c.k, c.ci, c.co, c.kp);
		let (wb, bb) = (v.at + c.w, v.at + c.b);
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
		let mut steps = Vec::new();
		let (mut own, mut inv, mut gamma) = (Vec::new(), 0, 0);
		let mut flags = 0u32;
		if let Some((gn, silu)) = op.norm {
			let g = v.half.gamma.get(gn);
			gamma = v.at + g.ok_or_else(|| format!("card vae: no norm {gn}"))?;
			// `sqrt(c) / |x[p]|` per pixel
			let n = x.h * x.w;
			let b = self.take(n * 4)?;
			own.push(b);
			inv = b.addr;
			steps.push((
				NORM,
				vec![x.b.addr, inv],
				vec![n as u32, ci as u32],
				[n.div_ceil(8) as u32, 1, 1],
			));
			flags |= if silu { 2 } else { 1 };
		}
		if op.clamp {
			flags |= 4;
		}
		if let Some(a) = op.add {
			assert_eq!((a.h, a.w, a.c), (oh, ow, co));
			flags |= 8;
		}
		let add = op.add.map_or(0, |a| a.b.addr);
		let y = self.map(oh, ow, co)?;
		// over padded f16 activations where its sizes fit that kernel
		let wide = (WIDE.iter()).position(|w| co.is_multiple_of(w[0]) && ci.is_multiple_of(48));
		if let Some(i) = wide {
			let [channels, _, bt, zp] = WIDE[i];
			let xa = self.take((x.h + 2) * (x.w + 2) * ci * 2)?;
			own.push(xa);
			steps.push((
				ACT,
				vec![x.b.addr, xa.addr, inv, gamma],
				[ci, x.h, x.w, flags as usize].map(|v| v as u32).to_vec(),
				[((x.w + 2) * ci).div_ceil(1024) as u32, x.h as u32 + 2, 1],
			));
			let n = [ci, co, kp, k, st, pad, op.up as usize, x.h, x.w, oh, ow];
			steps.push((
				MM + i,
				vec![xa.addr, wb, bb, add, y.b.addr],
				n.iter().map(|&v| v as u32).chain([flags, 1]).collect(),
				[zp, co / channels, (oh * ow).div_ceil(16 * bt * zp)].map(|v| v as u32),
			));
		} else {
			let n = [ci, co, kp, k, st, pad, op.up as usize, x.h, x.w, oh, ow];
			steps.push((
				CONV,
				vec![x.b.addr, wb, bb, inv, gamma, add, y.b.addr],
				n.iter().map(|&v| v as u32).chain([flags]).collect(),
				[(oh * ow).div_ceil(64) as u32, co.div_ceil(64) as u32, 1],
			));
		}
		let r = self.run(&steps);
		for b in own {
			self.give(b);
		}
		r.map(|_| y)
	}

	/// `x += AvgDown3D(i)` (mode 0, factor `fs`) or `DupUp3D(i)` (mode 1).
	fn shuf(&self, x: &G, i: &G, ft: usize, fs: usize, mode: u32) -> Result<(), String> {
		let n = x.h * x.w * x.c;
		self.run(&[(
			SHUF,
			vec![x.b.addr, i.b.addr],
			vec![
				n as u32, x.c as u32, i.c as u32, x.w as u32, i.w as u32, ft as u32, fs as u32,
				mode,
			],
			[n.div_ceil(256) as u32, 1, 1],
		)])
	}

	/// A residual block of `x` (kept).
	fn res(&self, v: &Here, p: &str, x: &G) -> Result<G, String> {
		let sc = format!("{p}.conv_shortcut");
		let short = if v.vae.ck().has(&format!("{sc}.weight")) {
			Some(self.conv(v, &sc, x, Op::default())?)
		} else {
			None
		};
		let (n1, n2) = (format!("{p}.norm1"), format!("{p}.norm2"));
		let h = self.conv(
			v,
			&format!("{p}.conv1"),
			x,
			Op {
				norm: Some((&n1, true)),
				..Op::default()
			},
		)?;
		let o = self.conv(
			v,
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
	fn res_own(&self, v: &Here, p: &str, x: G) -> Result<G, String> {
		let o = self.res(v, p, &x);
		self.free(x);
		o
	}

	/// The attention over the pixels of `qkv`, whose channels are the queries', the keys' and the
	/// values', one head.
	fn attend(&self, qkv: &G) -> Result<G, String> {
		let (n, c) = (qkv.h * qkv.w, qkv.c / 3);
		let of = ATT_C.iter().position(|&w| w == c);
		let of =
			of.ok_or_else(|| format!("card vae: attention over {c} channels, not {ATT_C:?}"))?;
		let a = self.map(qkv.h, qkv.w, c)?;
		let rows = n.next_multiple_of(16);
		let f16s = self.take(3 * rows * c * 2)?;
		let [q, k, v] = [0, 1, 2].map(|i| f16s.addr + (i * rows * c * 2) as u64);
		let r = self.run(&[
			(
				QKV,
				vec![qkv.b.addr, q, k, v],
				vec![n as u32, c as u32],
				[c.div_ceil(1024) as u32, rows as u32, 1],
			),
			(
				ATT + of,
				vec![q, k, v, a.b.addr],
				vec![n as u32],
				[n.div_ceil(16 * ATT_Q) as u32, 1, 1],
			),
		]);
		self.give(f16s);
		r.map(|_| a)
	}

	/// [`CardVae::attend`] of the rows `qkv` `[n][3 c]` (checks).
	pub fn attention_rows(&self, qkv: &[f32], c: usize) -> Result<Vec<f32>, String> {
		let x = self.upload(&Map {
			h: 1,
			w: qkv.len() / (3 * c),
			c: 3 * c,
			d: qkv.to_vec(),
		})?;
		let a = self.attend(&x)?;
		self.free(x);
		self.download(a).map(|m| m.d)
	}

	/// The mid block's single-head attention, consuming `x`.
	fn attention(&self, v: &Here, p: &str, x: G) -> Result<G, String> {
		let nn = format!("{p}.norm");
		let qkv = self.conv(
			v,
			&format!("{p}.to_qkv"),
			&x,
			Op {
				norm: Some((&nn, false)),
				..Op::default()
			},
		)?;
		let a = self.attend(&qkv);
		self.free(qkv);
		let a = a?;
		let o = self.conv(
			v,
			&format!("{p}.proj"),
			&a,
			Op {
				add: Some(&x),
				..Op::default()
			},
		);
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
		self.with(vae, 1, |v| self.decode_by(v, lat, h, w))
	}

	fn decode_by(&self, v: &Here, lat: &[f32], h: usize, w: usize) -> Result<Map, String> {
		let c = &v.vae.cfg;
		let l = self.upload(&Map {
			h,
			w,
			c: c.z,
			d: lat.to_vec(),
		})?;
		let x = self.conv(v, "post_quant_conv", &l, Op::default());
		self.free(l);
		let x0 = x?;
		let x = self.conv(v, "decoder.conv_in", &x0, Op::default());
		self.free(x0);
		let mut x = self.res_own(v, "decoder.mid_block.resnets.0", x?)?;
		x = self.attention(v, "decoder.mid_block.attentions.0", x)?;
		x = self.res_own(v, "decoder.mid_block.resnets.1", x)?;
		// all from here on is local: the last two blocks go over bands of rows
		let blocks = c.dim_mult.len();
		let from = blocks.saturating_sub(2);
		for i in 0..from {
			x = self.up_block(v, i, x)?;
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
				y = self.up_block(v, i, y)?;
			}
			let o = self.conv(
				v,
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
	fn up_block(&self, v: &Here, i: usize, x: G) -> Result<G, String> {
		let c = &v.vae.cfg;
		let p = format!("decoder.up_blocks.{i}");
		let up = v.vae.ck().has(&format!("{p}.upsampler.resample.1.weight"));
		let input = x;
		let mut y = self.res(v, &format!("{p}.resnets.0"), &input)?;
		for j in 1..=c.res_blocks {
			y = self.res_own(v, &format!("{p}.resnets.{j}"), y)?;
		}
		if up {
			let u = self.conv(
				v,
				&format!("{p}.upsampler.resample.1"),
				&y,
				Op {
					up: true,
					..Op::default()
				},
			);
			self.free(y);
			y = u?;
			let ft = if v.vae.ck().has(&format!("{p}.upsampler.time_conv.weight")) {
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
		self.with(vae, 0, |v| self.encode_by(v, px))
	}

	fn encode_by(&self, v: &Here, px: &Map) -> Result<Vec<f32>, String> {
		let c = &v.vae.cfg;
		if px.c != c.in_ch || !px.h.is_multiple_of(c.scale) || !px.w.is_multiple_of(c.scale) {
			return Err(format!(
				"vae encoder: {}x{}x{} input (want {} channels, sides x{})",
				px.w, px.h, px.c, c.in_ch, c.scale
			));
		}
		let p = self.upload(px)?;
		let x = self.conv(v, "encoder.conv_in", &p, Op::default());
		self.free(p);
		let mut x = x?;
		let nb = c.dim_mult.len();
		for i in 0..nb {
			let p = format!("encoder.down_blocks.{i}");
			let input = x;
			let mut y = self.res(v, &format!("{p}.resnets.0"), &input)?;
			for j in 1..c.res_blocks {
				y = self.res_own(v, &format!("{p}.resnets.{j}"), y)?;
			}
			let down = v
				.vae
				.ck()
				.has(&format!("{p}.downsampler.resample.1.weight"));
			if down {
				let d = self.conv(
					v,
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
		x = self.res_own(v, "encoder.mid_block.resnets.0", x)?;
		x = self.attention(v, "encoder.mid_block.attentions.0", x)?;
		x = self.res_own(v, "encoder.mid_block.resnets.1", x)?;
		let o = self.conv(
			v,
			"encoder.conv_out",
			&x,
			Op {
				norm: Some(("encoder.norm_out", true)),
				..Op::default()
			},
		);
		self.free(x);
		let o = o?;
		let l = self.conv(v, "quant_conv", &o, Op::default());
		self.free(o);
		Ok(self.download(l?)?.d)
	}
}

impl Drop for CardVae {
	fn drop(&mut self) {
		let spare = std::mem::take(&mut *self.spare.lock().unwrap_or_else(|e| e.into_inner()));
		for b in spare {
			self.card.free(b);
		}
		for p in self.p.drain(..) {
			self.card.drop_pipe(p);
		}
	}
}
