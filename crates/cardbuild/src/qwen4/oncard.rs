//! The build's layers on the discrete GPU ([`crate::gpu`]): the float forward of the calibration
//! texts and the rounding of the routed experts, both as their versions for the cores do it
//! ([`crate::flash::refm::forward`], [`super::rounding`]), which stay the reference.
//!
//! What the matrices read stays in RAM and crosses the bus where it is needed. The experts pass
//! through VRAM a few at a time, for all tokens at once. The cores choose the experts of a token
//! and the keys of a query, and factor the statistics.

use std::path::Path;

use offload::card::{Buf, Card, Pages};
use quant::ltime::span;

use super::cal::{Cal, Inputs};
use super::file::Tensor;
use super::rounding::Rounding;
use super::trellis::{self as tr, Feedback};
use super::weights::{self, Coded, Mat, Routed};
use super::{layer, How};
use crate::flash::refm::{self as fr, Dims, Experts, Hc, Layer, Mixer, Moe};
use crate::gptq;
use crate::gpu::{self, mode, At, El, Gptq, Gpu, Seek, Steps, Upper};
use crate::la;
use crate::search::Rng;
use crate::st::Checkpoint;

const HC: usize = crate::flash::HC;
const DA: usize = fr::DA;
const HKV: usize = fr::HKV;
const D: usize = fr::D;
/// Experts of a batch at most.
const BATCH: usize = 16;

/// The routed experts of a layer as the checkpoint has them, bf16: all gate and up matrices
/// `[ne][2 fe][w]`, then all down matrices `[ne][w][fe]`.
pub struct Raw {
	pages: Pages,
}

impl Raw {
	/// Those of the MoE whose tensors start with `pre`.
	pub fn read(ck: &Checkpoint, d: &Dims, pre: &str) -> Result<Raw, String> {
		let gu = d.ne * 2 * d.fe * d.w * 2;
		let all = gu / 2 * 3;
		let mut pages = Pages::new(all)?;
		let names = ["gate_up_proj", "down_proj"].map(|n| format!("{pre}experts.{n}"));
		for n in &names {
			if ck.dtype(n)? != "BF16" {
				return Err(format!("{n}: {}, expected BF16", ck.dtype(n)?));
			}
		}
		let (a, b) = pages.bytes_mut()[..all].split_at_mut(gu);
		ck.read_into(&names[0], a)?;
		ck.read_into(&names[1], b)?;
		Ok(Raw { pages })
	}
}

impl Experts for Raw {
	fn expert(&self, m: &Moe, e: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
		let (ne, one) = (m.d.ne, m.d.fe * m.d.w * 2);
		let f = |at: usize, n: usize| -> Vec<f32> {
			let b = self.pages.bytes()[at..at + n].chunks_exact(2);
			b.map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
				.collect()
		};
		Ok((f(e * 2 * one, 2 * one), f((2 * ne + e) * one, one)))
	}
}

/// The card and what the layers have in common.
pub struct OnCard {
	pub g: Gpu,
	d: Dims,
	/// keep the down matrices' inputs too, for the quantizer on the cores
	pub taps: bool,
}

/// A hyper-connection's matrices in VRAM.
struct HcAt {
	norm: At,
	down: At,
	up: At,
	inject: At,
}

/// What a hyper-connection makes of a piece: normed streams and the mix's weights `[s][4 w]`, inner
/// values `[s][rank]`, the sublayer's input `[s][w]`, the injection weights `[s][4]`.
struct HcOut {
	xn: At,
	m: At,
	mid: At,
	mixed: At,
	inj: At,
}

enum MixerAt {
	/// the projections q k v, z, a, b, the convolution, bias, coefficients, norm, output
	Delta([At; 9]),
	/// q, k, v, output, the norms of q and k, cosines and sines
	Attn([At; 7]),
}

/// Appends `n` values of `at` to `to`.
fn append(g: &mut Gpu, to: &mut Vec<f32>, at: At, n: usize) -> Result<(), String> {
	let old = to.len();
	to.resize(old + n, 0.0);
	g.download_to(at, &mut to[old..])
}

/// One expert of a batch in VRAM and its tokens.
struct Ex {
	e: usize,
	t: usize,
	/// the numbers of its tokens, what each counts
	toks: At,
	c: At,
	gu: At,
	dn: At,
}

/// What the search needs of one expert.
struct On<'a> {
	x: &'a Ex,
	/// its tokens, rounded up
	ld: usize,
	// scales and codes
	sg: At,
	sd: At,
	qg: At,
	qd: At,
	// [t][w], [t][2 fe], [t][fe]
	xe: At,
	h: At,
	a: At,
	aq: At,
	// [2 fe][w]
	err: At,
	z: At,
	d: At,
	// [2 fe][ld], [w][ld]
	y: At,
	v: At,
	xt: At,
	// [w][fe], [fe][fe]
	b: At,
	p: At,
	cross: At,
	order: [At; 2],
}

impl OnCard {
	/// Whether there is a card.
	pub fn find() -> Result<(), String> {
		Card::new(None).map(|_| ())
	}

	pub fn new(d: Dims) -> Result<OnCard, String> {
		Ok(OnCard {
			g: Gpu::new()?,
			d,
			taps: false,
		})
	}

	fn hc_at(&mut self, h: &Hc) -> Result<HcAt, String> {
		Ok(HcAt {
			norm: self.g.put(&h.norm)?,
			down: self.g.put(&h.down)?,
			up: self.g.put(&h.up)?,
			inject: self
				.g
				.put(h.inject.as_ref().ok_or("no injection weights")?)?,
		})
	}

	fn hc_out(&mut self, n: usize) -> Result<HcOut, String> {
		let (w, g) = (self.d.w, &mut self.g);
		Ok(HcOut {
			xn: g.alloc(n * HC * w)?,
			m: g.alloc(n * HC * w)?,
			mid: g.alloc(n * self.d.rank)?,
			mixed: g.alloc(n * w)?,
			inj: g.alloc(n * HC)?,
		})
	}

	fn hc(&self, s: &mut Steps, h: &HcAt, x: At, o: &HcOut, n: usize) {
		let (w, hcw, rank) = (self.d.w, self.d.hcw(), self.d.rank);
		let (xn, mid, inj) = (Some(o.xn), Some(o.mid), Some(o.inj));
		s.then()
			.norm((x, w), (h.norm, HC), o.xn, [n * HC, w])
			.then()
			.gemm((o.xn, hcw), (h.down, hcw), (o.mid, rank), [n, rank, hcw], 0)
			.gemm((o.xn, hcw), (h.inject, hcw), (o.inj, HC), [n, HC, hcw], 0)
			.then()
			.el(El::Mid, [mid, None, mid, None], [n, rank], [0, 0])
			.el(El::Weight, [inj, None, inj, None], [n, HC], [0, 0])
			.then()
			.gemm((o.mid, rank), (h.up, rank), (o.m, hcw), [n, hcw, rank], 0)
			.then()
			.el(
				El::Mix,
				[xn, Some(o.m), Some(o.mixed), None],
				[n, w],
				[0, 0],
			)
			.then();
	}

	fn mixer_at(&mut self, m: &Mixer, most: usize) -> Result<MixerAt, String> {
		let g = &mut self.g;
		Ok(match m {
			Mixer::Delta(m) => MixerAt::Delta([
				g.put(&m.wqkv)?,
				g.put(&m.wz)?,
				g.put(&m.wa)?,
				g.put(&m.wb)?,
				g.put(&m.conv)?,
				g.put(&m.dtb)?,
				g.put(&m.acoef)?,
				g.put(&m.gnw)?,
				g.put(&m.wo)?,
			]),
			Mixer::Attn(m) => {
				let cs: Vec<(f32, f32)> =
					(0..most as u32).flat_map(|p| fr::rope_cs([p; 3])).collect();
				MixerAt::Attn([
					g.put(&m.wq)?,
					g.put(&m.wk)?,
					g.put(&m.wv)?,
					g.put(&m.wo)?,
					g.put(&m.qnw)?,
					g.put(&m.knw)?,
					g.put(&cs)?,
				])
			}
		})
	}

	/// The delta-net mixer over `x` `[n][w]`, to `out` `[n][h D]`.
	fn delta(&mut self, at: &[At; 9], x: At, out: At, n: usize) -> Result<(), String> {
		let (w, h, nq) = (self.d.w, self.d.h, self.d.nqkv());
		let g = &mut self.g;
		let [wqkv, wz, wa, wb, conv, bias, coef, gnw, _] = *at;
		let (qkv, cv) = (g.alloc(n * nq)?, g.alloc(n * nq)?);
		let (z, o) = (g.alloc(n * h * D)?, g.alloc(n * h * D)?);
		let (pa, pb) = (g.alloc(n * h)?, g.alloc(n * h)?);
		let gate = [Some(out), Some(z), Some(out), None];
		let mut s = Steps::default();
		s.gemm((x, w), (wqkv, w), (qkv, nq), [n, nq, w], 0)
			.gemm((x, w), (wz, w), (z, h * D), [n, h * D, w], 0)
			.gemm((x, w), (wa, w), (pa, h), [n, h, w], 0)
			.gemm((x, w), (wb, w), (pb, h), [n, h, w], 0)
			.then()
			.conv(qkv, conv, cv, [n, nq])
			.then()
			.recur([cv, pa, pb, bias, coef, o], n, h)
			.then()
			.norm((o, D), (gnw, 1), out, [n * h, D])
			.then()
			.el(El::Gate, gate, [n, h * D], [1, 1]);
		g.run(&s)
	}

	/// The attention mixer over the keys of each query, to `out` `[n][hq DA]`.
	fn attention(&mut self, at: &[At; 7], x: At, keys: &[Vec<u32>], out: At) -> Result<(), String> {
		let (w, hq, n) = (self.d.w, self.d.hq, keys.len());
		let g = &mut self.g;
		let [wq, wk, wv, _, qn, kn, cs] = *at;
		let mw = n.div_ceil(32);
		let mut mask = vec![0u32; n * mw];
		for (m, keys) in mask.chunks_exact_mut(mw).zip(keys) {
			keys.iter()
				.for_each(|&k| m[k as usize / 32] |= 1 << (k % 32));
		}
		let mask = g.put(&mask)?;
		let (qg, q) = (g.alloc(n * 2 * hq * DA)?, g.alloc(n * hq * DA)?);
		let (k0, k, v) = (
			g.alloc(n * HKV * DA)?,
			g.alloc(n * HKV * DA)?,
			g.alloc(n * HKV * DA)?,
		);
		let mut s = Steps::default();
		s.gemm((x, w), (wq, w), (qg, 2 * hq * DA), [n, 2 * hq * DA, w], 0)
			.gemm((x, w), (wk, w), (k0, HKV * DA), [n, HKV * DA, w], 0)
			.gemm((x, w), (wv, w), (v, HKV * DA), [n, HKV * DA, w], 0)
			.then()
			.norm_turn((qg, 2 * DA), qn, cs, q, [n, hq, DA])
			.norm_turn((k0, DA), kn, cs, k, [n, HKV, DA]);
		let heads = (g.free().1 as usize / (4 * n * n) / 2).clamp(1, hq);
		let sc = (0..heads)
			.map(|_| g.alloc(n * n))
			.collect::<Result<Vec<_>, _>>()?;
		for h0 in (0..hq).step_by(heads) {
			let hs = h0..(h0 + heads).min(hq);
			s.then();
			for h in hs.clone() {
				let kh = h / (hq / HKV);
				let (q, k) = ((q.plus(h * n * DA), DA), (k.plus(kh * n * DA), DA));
				s.gemm(q, k, (sc[h - h0], n), [n, n, DA], 0);
			}
			s.then();
			for h in hs.clone() {
				s.soft(sc[h - h0], mask, n);
			}
			s.then();
			for h in hs {
				let kh = h / (hq / HKV);
				let v = (v.plus(kh * DA), HKV * DA);
				let o = (out.plus(h * DA), hq * DA);
				s.gemm((sc[h - h0], n), v, o, [n, DA, n], mode::TB);
			}
		}
		let gate = [Some(out), Some(qg.plus(DA)), Some(out), None];
		s.then().el(El::Gate, gate, [n, hq * DA], [DA, 2 * DA]);
		g.run(&s)
	}

	/// [`fr::forward`] of layer `m` with the experts `raw` over several sequences of the given
	/// lengths that stand one after the other in `x` `[..][4 w]` and `e` `[..][w]`.
	pub fn forward(
		&mut self,
		raw: &Raw,
		m: &Layer,
		x: &mut [f32],
		e: &[f32],
		pieces: &[usize],
	) -> Result<Inputs, String> {
		let d = self.d;
		let (w, hcw) = (d.w, d.hcw());
		let start = self.g.mark();
		let most = *pieces.iter().max().ok_or("no text")?;
		let (ha, hm) = (self.hc_at(&m.hc_a)?, self.hc_at(&m.hc_m)?);
		let at = self.mixer_at(&m.mixer, most)?;
		let wide = match &at {
			MixerAt::Delta(_) => d.h * D,
			MixerAt::Attn(_) => d.hq * DA,
		};
		let mut o = Inputs::new(d.ne);
		let mut inj = Vec::new();
		let mark = self.g.mark();
		for &n in pieces {
			let t0 = o.tokens;
			let x = &mut x[t0 * hcw..][..n * hcw];
			if let Some(p) = &m.ple {
				let add = fr::ple(p, x, &e[t0 * w..][..n * w], n);
				x.iter_mut().zip(&add).for_each(|(a, b)| *a += b);
			}
			self.g.reset(&mark);
			let xs = self.g.put(x)?;
			let (a, b) = (self.hc_out(n)?, self.hc_out(n)?);
			let (out, y) = (self.g.alloc(n * wide)?, self.g.alloc(n * w)?);
			let mut s = Steps::default();
			self.hc(&mut s, &ha, xs, &a, n);
			self.g.run(&s)?;
			append(&mut self.g, &mut o.proj, a.mixed, n * w)?;
			let wo = match (&at, &m.mixer) {
				(MixerAt::Attn(at), Mixer::Attn(m)) => {
					let keys = fr::indexer(m, &o.proj[t0 * w..], n);
					self.attention(at, a.mixed, &keys, out)?;
					at[3]
				}
				(MixerAt::Delta(at), _) => {
					self.delta(at, a.mixed, out, n)?;
					at[8]
				}
				_ => return Err("another mixer".into()),
			};
			let mut s = Steps::default();
			let inject = [Some(y), Some(a.inj), Some(xs), None];
			s.gemm((out, wide), (wo, wide), (y, w), [n, w, wide], 0)
				.then()
				.el(El::Inject, inject, [n, hcw], [0, 0]);
			self.hc(&mut s, &hm, xs, &b, n);
			self.g.run(&s)?;
			append(&mut self.g, &mut o.mid_a, a.mid, n * d.rank)?;
			append(&mut self.g, &mut o.out, out, n * wide)?;
			append(&mut self.g, &mut o.mid_m, b.mid, n * d.rank)?;
			append(&mut self.g, &mut o.moe, b.mixed, n * w)?;
			append(&mut self.g, &mut inj, b.inj, n * HC)?;
			self.g.download_to(xs, x)?;
			o.tokens += n;
		}
		self.g.reset(&start);
		let y = self.moe(raw, m, &mut o)?;
		fr::inject(x, &y, &inj, o.tokens);
		self.g.reset(&start);
		Ok(o)
	}

	/// The MoE over all of `o.moe`: its output `[n][w]`, and the rest of `o`.
	fn moe(&mut self, raw: &Raw, l: &Layer, o: &mut Inputs) -> Result<Vec<f32>, String> {
		let d = self.d;
		let (w, fe, ne, n) = (d.w, d.fe, d.ne, o.tokens);
		let m = &l.moe;
		let x = self.g.put(&o.moe)?;
		let y = self.g.alloc(n * w)?;
		// the router and the shared expert
		let keep = self.g.mark();
		let g = &mut self.g;
		let (gate, sw) = (g.put(&m.gate)?, g.put(&m.sgate)?);
		let (sg, su, sd) = (g.put(&m.sg)?, g.put(&m.su)?, g.put(&m.sd)?);
		let (lg, c) = (g.alloc(n * ne)?, g.alloc(n)?);
		let (a, b) = (g.alloc(n * fe)?, g.alloc(n * fe)?);
		let mut s = Steps::default();
		s.gemm((x, w), (gate, w), (lg, ne), [n, ne, w], 0)
			.gemm((x, w), (sg, w), (a, fe), [n, fe, w], 0)
			.gemm((x, w), (su, w), (b, fe), [n, fe, w], 0)
			.gemm((x, w), (sw, w), (c, 1), [n, 1, w], 0)
			.then()
			.el(El::Act, [Some(a), Some(b), Some(b), None], [n, fe], [fe, 0])
			.then()
			.gemm((b, fe), (sd, fe), (y, w), [n, w, fe], 0)
			.then()
			.el(
				El::GateRow,
				[Some(y), Some(c), Some(y), None],
				[n, w],
				[0, 0],
			);
		g.run(&s)?;
		o.sdown = g.download(b, n * fe)?;
		let lg: Vec<f32> = g.download(lg, n * ne)?;
		o.routes = fr::choose(&lg, ne, d.topk);
		self.g.reset(&keep);
		let mut share = vec![Vec::new(); ne];
		for (t, r) in o.routes.iter().enumerate() {
			for &(e, c) in r {
				o.edown[e as usize].0.push(t as u32);
				share[e as usize].push(c);
			}
		}
		// the routed ones, and the second moments of their down inputs
		let grams = self.g.alloc(ne * fe * fe)?;
		let zero = [None, None, Some(grams), None];
		self.g
			.run(Steps::default().el(El::Zero, zero, [ne * fe, fe], [0, 0]))?;
		let keep = self.g.mark();
		let src = self
			.g
			.card()
			.import(raw.pages.ptr(), raw.pages.bytes().len() as u64)?;
		let done = (|| {
			let mut e0 = 0;
			while e0 < ne {
				self.g.reset(&keep);
				let size = |e: usize| 2 * fe * w + o.edown[e].0.len() * (2 * w + 4 * fe + 2);
				let e1 = self.batch(e0, &size)?;
				let ex = self.experts_at(src, e0..e1, o, &share, false)?;
				let a = self.use_experts(&ex, x, y, grams)?;
				if self.taps {
					for (x1, a) in ex.iter().zip(a) {
						o.edown[x1.e].1 = self.g.download(a, x1.t * fe)?;
					}
				}
				e0 = e1;
			}
			Ok::<_, String>(())
		})();
		self.g.release(src);
		done?;
		o.gdown = self.g.download(grams, ne * fe * fe)?;
		self.g.download(y, n * w)
	}

	/// Adds the outputs of the experts `ex` (bf16) for the inputs `x` to `y` and writes the moments of
	/// their down inputs to `grams`; returns where those inputs are.
	fn use_experts(&mut self, ex: &[Ex], x: At, y: At, grams: At) -> Result<Vec<At>, String> {
		let (w, fe) = (self.d.w, self.d.fe);
		let g = &mut self.g;
		let mut to = Vec::new();
		for x1 in ex {
			let t = x1.t;
			to.push([
				g.alloc(t * w)?,
				g.alloc(t * w)?,
				g.alloc(t * 2 * fe)?,
				g.alloc(t * fe)?,
				g.alloc(t * fe)?,
			]);
		}
		let on = || ex.iter().zip(&to);
		let mut s = Steps::default();
		for (x1, &[xe, ..]) in on() {
			let at = [Some(x), Some(x1.toks), Some(xe), None];
			s.el(El::Gather, at, [x1.t, w], [0, 0]);
		}
		s.then();
		for (x1, &[xe, _, h, ..]) in on() {
			let dims = [x1.t, 2 * fe, w];
			s.gemm((xe, w), (x1.gu, w), (h, 2 * fe), dims, mode::BF);
		}
		s.then();
		for (x1, &[_, _, h, a, _]) in on() {
			let at = [Some(h), Some(h.plus(fe)), Some(a), None];
			s.el(El::Act, at, [x1.t, fe], [2 * fe, 0]);
		}
		s.then();
		for (x1, &[_, oe, _, a, r]) in on() {
			s.gemm((a, fe), (x1.dn, fe), (oe, w), [x1.t, w, fe], mode::BF);
			s.hadamard(a, r, x1.t, fe, false);
		}
		let most = ex.iter().map(|x| x.t).max().unwrap_or(0);
		for t in (0..most).step_by(2048) {
			// (in parts, as `Steps::gram`)
			s.then();
			for (x1, &[.., r]) in on().filter(|x| t < x.0.t) {
				let (r, c) = ((r.plus(t * fe), fe), (grams.plus(x1.e * fe * fe), fe));
				let dims = [fe, fe, 2048.min(x1.t - t)];
				s.gemm(r, r, c, dims, mode::TA | mode::TB | mode::ADD);
			}
		}
		for (x1, &[_, oe, ..]) in on() {
			// (two experts may have the same token)
			let at = [Some(oe), Some(x1.toks), Some(y), Some(x1.c)];
			s.then().el(El::Scatter, at, [x1.t, w], [0, 0]);
		}
		self.g.run(&s)?;
		Ok(to.iter().map(|t| t[3]).collect())
	}

	/// The end of the batch of experts from `e0` on that need `size` values each.
	fn batch(&self, e0: usize, size: &dyn Fn(usize) -> usize) -> Result<usize, String> {
		// (pieces of the arena's blocks stay empty)
		let room = self.g.free().1 as usize / 4 / 10 * 8;
		let (mut e, mut sum) = (e0, 0);
		while e < self.d.ne && e - e0 < BATCH {
			sum += size(e);
			if sum > room {
				break;
			}
			e += 1;
		}
		match e > e0 {
			true => Ok(e),
			false => Err(format!("{}: expert {e0} needs more VRAM", self.g.name())),
		}
	}

	/// The experts `of` in VRAM, as they are or, with `rot`, transformed and in f32; all gate and up
	/// matrices one behind the other, then all down matrices.
	fn experts_at(
		&mut self,
		src: Buf,
		of: std::ops::Range<usize>,
		i: &Inputs,
		share: &[Vec<f32>],
		rot: bool,
	) -> Result<Vec<Ex>, String> {
		let (w, fe, ne) = (self.d.w, self.d.fe, self.d.ne);
		let (nb, gu, dn) = (of.len(), 2 * fe * w, fe * w);
		let g = &mut self.g;
		let unit = if rot { 1 } else { 2 };
		let (agu, adn) = (g.alloc(nb * gu / unit)?, g.alloc(nb * dn / unit)?);
		let keep = g.mark();
		let (bgu, bdn) = match rot {
			true => (g.alloc(nb * gu / 2)?, g.alloc(nb * dn / 2)?),
			false => (agu, adn),
		};
		g.fetch(&[
			(src, of.start * gu * 2, bgu, nb * gu * 2),
			(src, (ne * gu + of.start * dn) * 2, bdn, nb * dn * 2),
		])?;
		if rot {
			let mut s = Steps::default();
			s.hadamard(bgu, agu, nb * 2 * fe, w, true);
			s.hadamard(bdn, adn, nb * w, fe, true);
			g.run(&s)?;
			g.reset(&keep);
		}
		let start = of.start;
		of.map(|e| {
			let toks = &i.edown[e].0;
			Ok(Ex {
				e,
				t: toks.len(),
				toks: g.put(toks)?,
				c: g.put(&share[e])?,
				gu: agu.plus((e - start) * gu / unit),
				dn: adn.plus((e - start) * dn / unit),
			})
		})
		.collect()
	}

	/// The routed experts rounded by `c`, as [`super::rounding::routed`] does, but that the
	/// search visits the columns in the same order for all rows of a matrix.
	pub fn experts(&mut self, raw: &Raw, i: &Inputs, c: &Rounding) -> Result<Routed, String> {
		if c.trellis {
			return self.trellis(raw, i, c);
		}
		let st = c.start;
		if !st.rot || !st.gptq || st.group != 0 || st.offset {
			return Err("the card rounds experts with a scale per row only".into());
		}
		let start = self.g.mark();
		let d = self.d;
		let (w, fe, ne) = (d.w, d.fe, d.ne);
		let share = weigh(i, ne);
		// all inputs in the weights' basis, and their second moments
		let x = self.g.put(&i.moe)?;
		let pool = self.g.alloc(w * w)?;
		let mut s = Steps::default();
		s.hadamard(x, x, i.tokens, w, false);
		s.el(El::Zero, [None, None, Some(pool), None], [w, w], [0, 0]);
		s.gram(x, pool, i.tokens, w);
		self.g.run(&s)?;
		let h = self.g.download(pool, w * w)?;
		let timed = span(|| "factors of the experts' statistics".into());
		let fg = self.g.factor(&gptq::factor(h, w)?)?;
		let fd = gpu::factors(&i.gdown, fe, st.damp)?
			.iter()
			.map(|f| f.as_ref().map(|f| self.g.factor(f)).transpose())
			.collect::<Result<Vec<_>, _>>()?;
		timed.end();
		let n = i.tokens as f32;
		self.g
			.run(Steps::default().ridge(pool, w, 1.0 / n, c.ridge / n))?;
		let keep = self.g.mark();
		let src = self
			.g
			.card()
			.import(raw.pages.ptr(), raw.pages.bytes().len() as u64)?;
		let mut out = Vec::with_capacity(ne);
		let done = (|| {
			while out.len() < ne {
				self.g.reset(&keep);
				let e0 = out.len();
				let size = |e: usize| 18 * fe * w + i.edown[e].0.len() * (2 * w + 9 * fe);
				let e1 = self.batch(e0, &size)?;
				let ex = self.experts_at(src, e0..e1, i, &share, true)?;
				out.extend(self.round(&ex, x, pool, fg, &fd, c)?);
			}
			Ok::<_, String>(())
		})();
		self.g.release(src);
		done?;
		self.g.reset(&start);
		Ok(Routed::int4(out))
	}

	/// [`super::rounding::trellis`] of all experts: gate and up of a batch, and the moments of what
	/// they make of the experts' tokens; down's feedback on the cores; then down.
	fn trellis(&mut self, raw: &Raw, i: &Inputs, c: &Rounding) -> Result<Routed, String> {
		use super::layer::{neuron, trellis_expert};
		let start = self.g.mark();
		let d = self.d;
		let (w, fe, ne, ngu) = (d.w, d.fe, d.ne, 2 * d.fe);
		let share = weigh(i, ne);
		let x = self.g.put(&i.moe)?;
		let pool = self.g.alloc(w * w)?;
		let mut s = Steps::default();
		s.hadamard(x, x, i.tokens, w, false);
		s.el(El::Zero, [None, None, Some(pool), None], [w, w], [0, 0]);
		s.gram(x, pool, i.tokens, w);
		self.g.run(&s)?;
		let h = self.g.download(pool, w * w)?;
		let timed = span(|| "feedback of gate and up".into());
		let fg = Feedback::new(&h, w, c.ridge, true)?;
		timed.end();
		let (mg, dg) = (self.g.put(&fg.m)?, self.g.put(&fg.d)?);
		// the rows of one expert's groups, the chain's last first
		let rows = |groups: Vec<Vec<usize>>, map: &dyn Fn(usize) -> usize| -> Vec<u32> {
			let at = |g: &Vec<usize>| g.iter().rev().map(|&r| map(r) as u32).collect::<Vec<_>>();
			groups.iter().flat_map(at).collect()
		};
		let rg = rows(tr::groups(ngu, true, fe), &|r| r / fe * fe + neuron(r % fe));
		let rd = rows(tr::groups(w, false, fe), &|r| r);
		let rows_of = |nb: usize, one: &[u32], per: usize| -> Vec<u32> {
			let at = |b: usize| one.iter().map(move |&r| r + (b * per) as u32);
			(0..nb).flat_map(at).collect()
		};
		let keep = self.g.mark();
		let src = self
			.g
			.card()
			.import(raw.pages.ptr(), raw.pages.bytes().len() as u64)?;
		let fs = tr::scale(1.0);
		// per expert: gate and up's codes and scales, down's moments and cross moments
		let mut gus: Vec<(Vec<u8>, Vec<f32>)> = Vec::with_capacity(ne);
		let mut mom: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(ne);
		let mut dns: Vec<(Vec<u8>, Vec<f32>)> = Vec::with_capacity(ne);
		let done = (|| {
			while gus.len() < ne {
				self.g.reset(&keep);
				let e0 = gus.len();
				let size =
					|e: usize| 9 * fe * w + 2 * fe * fe + i.edown[e].0.len() * (w + 8 * fe + 4);
				let e1 = self.batch(e0, &size)?;
				let ex = self.experts_at(src, e0..e1, i, &share, true)?;
				let nb = ex.len();
				let g = &mut self.g;
				let (sg, q, cb, er) = (
					g.alloc(nb * ngu)?,
					g.alloc(nb * ngu * w)?,
					g.alloc(nb * ngu * w / 4)?,
					g.alloc(nb * ngu * w)?,
				);
				let rws = g.put(&rows_of(nb, &rg, ngu))?;
				let mut s = Steps::default();
				s.rms(ex[0].gu, sg, [nb * ngu, w], fs).then();
				s.trellis(&gpu::Trellis {
					w: ex[0].gu,
					s: sg,
					m: mg,
					d: dg,
					each: false,
					per: ngu,
					k: w,
					q,
					c: cb,
					e: er,
					rows: rws,
					groups: nb * rg.len() / 4,
					cr: 4,
				});
				let at = [None, Some(q), Some(er), Some(sg)];
				s.el(El::Decode, at, [nb * ngu, w], [0, 0]).then();
				let mut per = Vec::new();
				for (b, x1) in ex.iter().enumerate() {
					let t = x1.t;
					let [xe, h1, h2] = [t * w, t * ngu, t * ngu].map(|n| g.alloc(n));
					let [a, aq, r, df] = [0; 4].map(|_| g.alloc(t * fe));
					let [p, cr] = [0; 2].map(|_| g.alloc(fe * fe));
					let at = [xe?, h1?, h2?, a?, aq?, r?, df?, p?, cr?];
					per.push((b, at));
				}
				let on = || per.iter().filter(|(b, _)| ex[*b].t > 0);
				for (b, [xe, .., p, cr]) in on() {
					let x1 = &ex[*b];
					let at = [Some(x), Some(x1.toks), Some(*xe), None];
					s.el(El::Gather, at, [x1.t, w], [0, 0]);
					for z in [p, cr] {
						s.el(El::Zero, [None, None, Some(*z), None], [fe, fe], [0, 0]);
					}
				}
				s.then();
				for (b, [xe, h1, h2, ..]) in on() {
					let (x1, dims) = (&ex[*b], [ex[*b].t, ngu, w]);
					s.gemm((*xe, w), (x1.gu, w), (*h1, ngu), dims, 0);
					s.gemm((*xe, w), (er.plus(b * ngu * w), w), (*h2, ngu), dims, 0);
				}
				s.then();
				for (b, [_, h1, h2, a, aq, ..]) in on() {
					let t = ex[*b].t;
					for (h, a) in [(h1, a), (h2, aq)] {
						let at = [Some(*h), Some(h.plus(fe)), Some(*a), None];
						s.el(El::Act, at, [t, fe], [ngu, 0]);
					}
				}
				s.then();
				for (b, [_, _, _, a, aq, ..]) in on() {
					s.hadamard(*a, *a, ex[*b].t, fe, false);
					s.hadamard(*aq, *aq, ex[*b].t, fe, false);
				}
				s.then();
				for (b, [_, _, _, a, aq, r, df, ..]) in on() {
					let (t, cw) = (ex[*b].t, Some(ex[*b].c));
					s.el(
						El::RootRow,
						[Some(*aq), None, Some(*r), cw],
						[t, fe],
						[0, 0],
					);
					s.el(
						El::Diff,
						[Some(*a), Some(*aq), Some(*df), cw],
						[t, fe],
						[0, 0],
					);
				}
				let most = ex.iter().map(|x| x.t).max().unwrap_or(0);
				let sums = mode::TA | mode::TB | mode::ADD;
				for t0 in (0..most).step_by(2048) {
					s.then();
					for (b, [.., aq, r, df, p, cr]) in on().filter(|(b, _)| t0 < ex[*b].t) {
						let (n, dims) = (t0 * fe, [fe, fe, 2048.min(ex[*b].t - t0)]);
						s.gemm((r.plus(n), fe), (r.plus(n), fe), (*p, fe), dims, sums);
						s.gemm((aq.plus(n), fe), (df.plus(n), fe), (*cr, fe), dims, sums);
					}
				}
				g.run(&s)?;
				let codes: Vec<u8> = g.download(cb, nb * ngu * w)?;
				let sc: Vec<f32> = g.download(sg, nb * ngu)?;
				for (b, at) in &per {
					gus.push((
						codes[b * ngu * w..][..ngu * w].to_vec(),
						sc[b * ngu..][..ngu].to_vec(),
					));
					mom.push(match ex[*b].t > 0 {
						true => (g.download(at[7], fe * fe)?, g.download(at[8], fe * fe)?),
						false => Default::default(),
					});
				}
			}
			// down's feedback, and the inverse of its moments for what makes up for gate and up
			let timed = span(|| "feedback of down".into());
			let fd: Vec<_> = (0..ne).map(|_| std::sync::Mutex::new(None)).collect();
			quant::par_for(ne, |e| {
				let p = match mom[e].0.is_empty() {
					true => &vec![0.0; fe * fe],
					false => &mom[e].0,
				};
				let f = Feedback::new(p, fe, c.ridge_down, false).and_then(|f| {
					let inv = match mom[e].0.is_empty() {
						true => Vec::new(),
						false => super::rounding::inverse(p, fe, c.ridge_down)?,
					};
					Ok((f, inv))
				});
				*fd[e].lock().unwrap() = Some(f);
			});
			let fd = fd
				.into_iter()
				.map(|f| f.into_inner().unwrap().unwrap())
				.collect::<Result<Vec<_>, String>>()?;
			timed.end();
			while dns.len() < ne {
				self.g.reset(&keep);
				let e0 = dns.len();
				let e1 = self.batch(e0, &|_| 7 * fe * w + 3 * fe * fe + fe)?;
				let ex = self.experts_at(src, e0..e1, i, &share, true)?;
				let nb = ex.len();
				let g = &mut self.g;
				let all = |v: Vec<&[f32]>, n: usize| -> Vec<f32> {
					let one = |v: &[f32]| {
						if v.is_empty() {
							vec![0.0; n]
						} else {
							v.to_vec()
						}
					};
					v.into_iter().flat_map(one).collect()
				};
				let of = e0..e0 + nb;
				let md = g.put(&all(of.clone().map(|e| &fd[e].0.m[..]).collect(), fe * fe))?;
				let dd = g.put(&all(of.clone().map(|e| &fd[e].0.d[..]).collect(), fe))?;
				let inv = g.put(&all(of.clone().map(|e| &fd[e].1[..]).collect(), fe * fe))?;
				let cross = g.put(&all(of.map(|e| &mom[e].1[..]).collect(), fe * fe))?;
				let (sd, q, cb, er, bb) = (
					g.alloc(nb * w)?,
					g.alloc(nb * w * fe)?,
					g.alloc(nb * w * fe / 4)?,
					g.alloc(nb * w * fe)?,
					g.alloc(nb * w * fe)?,
				);
				let rws = g.put(&rows_of(nb, &rd, w))?;
				let mut s = Steps::default();
				let on = || ex.iter().enumerate().filter(|x| x.1.t > 0);
				let m1 = |a: At, b: usize| (a.plus(b * fe * fe), fe);
				for (b, x1) in on() {
					let bb = (bb.plus(b * w * fe), fe);
					s.gemm((x1.dn, fe), m1(cross, b), bb, [w, fe, fe], 0);
				}
				s.then();
				for (b, x1) in on() {
					let bb = (bb.plus(b * w * fe), fe);
					s.gemm(bb, m1(inv, b), (x1.dn, fe), [w, fe, fe], mode::ADD);
				}
				s.then().rms(ex[0].dn, sd, [nb * w, fe], fs).then();
				s.trellis(&gpu::Trellis {
					w: ex[0].dn,
					s: sd,
					m: md,
					d: dd,
					each: true,
					per: w,
					k: fe,
					q,
					c: cb,
					e: er,
					rows: rws,
					groups: nb * rd.len() / 16,
					cr: 16,
				});
				g.run(&s)?;
				let codes: Vec<u8> = g.download(cb, nb * w * fe)?;
				let sc: Vec<f32> = g.download(sd, nb * w)?;
				for b in 0..nb {
					dns.push((
						codes[b * w * fe..][..w * fe].to_vec(),
						sc[b * w..][..w].to_vec(),
					));
				}
			}
			Ok::<_, String>(())
		})();
		self.g.release(src);
		self.g.reset(&start);
		done?;
		let mat = |(q, s): (Vec<u8>, Vec<f32>), k: usize| Mat {
			n: s.len(),
			k,
			group: k,
			rot: true,
			q: q.into_iter().map(|q| q as i8).collect(),
			s,
			o: Vec::new(),
		};
		let mut out = Routed::int4(Vec::with_capacity(ne));
		for (g, dn) in gus.into_iter().zip(dns) {
			let (ex, codes) = trellis_expert(&d, mat(g, w), mat(dn, fe))?;
			out.0.push(ex);
			out.1.push(codes);
		}
		Ok(out)
	}

	/// Codes and scales of the batch `ex`.
	fn round(
		&mut self,
		ex: &[Ex],
		x: At,
		pool: At,
		fg: Upper,
		fd: &[Option<Upper>],
		c: &Rounding,
	) -> Result<Vec<(Mat, Mat)>, String> {
		let (w, fe, nb) = (self.d.w, self.d.fe, ex.len());
		let (ngu, ndn) = (2 * fe, w);
		let hi = c.start.hi() as f32;
		let range = (-hi - 1.0, hi);
		// GPTQ: gate and up of the batch as one matrix, down each with its own factor
		let (wg, wd) = (ex[0].gu, ex[0].dn);
		let g = &mut self.g;
		let (sg, sd) = (g.alloc(nb * ngu)?, g.alloc(nb * ndn)?);
		let (qg, qd) = (g.alloc(nb * ngu * w)?, g.alloc(nb * ndn * fe)?);
		let keep = g.mark();
		let mut s = Steps::default();
		s.scales(wg, sg, [nb * ngu, w], hi as usize);
		s.scales(wd, sd, [nb * ndn, fe], hi as usize);
		s.then();
		let mut jobs = vec![Gptq {
			n: nb * ngu,
			w: wg,
			s: sg,
			q: qg,
			f: fg,
			range,
			wp: g.alloc(nb * ngu * w)?,
			qp: g.alloc(nb * ngu * w)?,
			e: g.alloc(nb * ngu * 128)?,
		}];
		for (b, x) in ex.iter().enumerate() {
			let (w1, s1, q1) = (x.dn, sd.plus(b * ndn), qd.plus(b * ndn * fe));
			match fd[x.e] {
				Some(f) => jobs.push(Gptq {
					n: ndn,
					w: w1,
					s: s1,
					q: q1,
					f,
					range,
					wp: g.alloc(ndn * fe)?,
					qp: g.alloc(ndn * fe)?,
					e: g.alloc(ndn * 128)?,
				}),
				// (an expert without a token: no statistics)
				None => {
					let at = [Some(w1), None, Some(q1), Some(s1)];
					s.el(El::Nearest, at, [ndn, fe], [hi as usize, 0]);
				}
			}
		}
		s.gptq(&jobs);
		g.run(&s)?;
		g.reset(&keep);
		if c.sweeps > 0 {
			self.search(ex, x, pool, [sg, sd, qg, qd], range, c)?;
			self.g.reset(&keep);
		}
		let g = &mut self.g;
		let mut s = Steps::default();
		let (cg, cd) = (nb * ngu * w / 4, nb * ndn * fe / 4);
		let (bg, bd) = (g.alloc(cg)?, g.alloc(cd)?);
		s.el(El::Bytes, [Some(qg), None, Some(bg), None], [cg, 1], [0, 0]);
		s.el(El::Bytes, [Some(qd), None, Some(bd), None], [cd, 1], [0, 0]);
		g.run(&s)?;
		let sg: Vec<f32> = g.download(sg, nb * ngu)?;
		let sd: Vec<f32> = g.download(sd, nb * ndn)?;
		let mut mat = |b: usize, at: At, sc: &[f32], n: usize, k: usize| -> Result<Mat, String> {
			Ok(Mat {
				n,
				k,
				group: k,
				rot: true,
				q: g.download(at.plus(b * n * k / 4), n * k)?,
				s: sc[b * n..][..n].to_vec(),
				o: Vec::new(),
			})
		};
		(0..nb)
			.map(|b| Ok((mat(b, bg, &sg, ngu, w)?, mat(b, bd, &sd, ndn, fe)?)))
			.collect()
	}

	fn on<'a>(
		&mut self,
		b: usize,
		x: &'a Ex,
		[sg, sd, qg, qd]: [At; 4],
		c: &Rounding,
	) -> Result<On<'a>, String> {
		let (w, fe, ngu) = (self.d.w, self.d.fe, 2 * self.d.fe);
		let (t, ld) = (x.t, x.t.next_multiple_of(32));
		let g = &mut self.g;
		let mut order = |k: usize, sweeps: usize, salt: u64| {
			let n = 2 * x.e as u64 + salt + 1;
			let mut r = Rng(c.seed ^ n.wrapping_mul(0x9e6c_63d0_876a_3f6b));
			let mut o: Vec<u32> = (0..k as u32).collect();
			let mut all = Vec::with_capacity(sweeps * k);
			for _ in 0..sweeps {
				r.shuffle(&mut o);
				all.extend_from_slice(&o);
			}
			g.put(&all)
		};
		let order = [order(w, c.sweeps_gu, 0)?, order(fe, c.sweeps, 1)?];
		Ok(On {
			x,
			ld,
			sg: sg.plus(b * ngu),
			sd: sd.plus(b * w),
			qg: qg.plus(b * ngu * w),
			qd: qd.plus(b * w * fe),
			xe: g.alloc(t * w)?,
			h: g.alloc(t * ngu)?,
			a: g.alloc(t * fe)?,
			aq: g.alloc(t * fe)?,
			err: g.alloc(ngu * w)?,
			z: g.alloc(ngu * w)?,
			d: g.alloc(ngu * w)?,
			y: g.alloc(ngu * ld)?,
			v: g.alloc(ngu * ld)?,
			xt: g.alloc(w * ld)?,
			b: g.alloc(w * fe)?,
			p: g.alloc(fe * fe)?,
			cross: g.alloc(fe * fe)?,
			order,
		})
	}

	/// The search's changes to the codes of the batch (`rounding::improve`): gate and up, then down for
	/// what they make. An expert without a token keeps its own.
	fn search(
		&mut self,
		ex: &[Ex],
		x: At,
		pool: At,
		at: [At; 4],
		range: (f32, f32),
		c: &Rounding,
	) -> Result<(), String> {
		let (w, fe, ngu) = (self.d.w, self.d.fe, 2 * self.d.fe);
		let mut on = Vec::new();
		for (b, x) in ex.iter().enumerate().filter(|x| x.1.t > 0) {
			on.push(self.on(b, x, at, c)?);
		}
		let gram = mode::TA | mode::TB;
		let mut s = Steps::default();
		for o in &on {
			let from = [Some(x), Some(o.x.toks), Some(o.xe), None];
			s.el(El::Gather, from, [o.x.t, w], [0, 0]);
			let e = [Some(o.x.gu), Some(o.qg), Some(o.err), Some(o.sg)];
			s.el(El::Error, e, [ngu, w], [0, 0]);
		}
		s.then();
		for o in &on {
			let t = o.x.t;
			s.gemm((o.xe, w), (o.x.gu, w), (o.h, ngu), [t, ngu, w], 0);
			s.gemm((o.err, w), (pool, w), (o.z, w), [ngu, w, w], 0);
			let at = [Some(o.xe), None, Some(o.xt), None];
			s.el(El::Transpose, at, [w, o.ld], [t, 0]);
		}
		s.then();
		for o in &on {
			let (t, xt) = (o.x.t, (o.xt, o.ld));
			s.gemm((o.err, w), xt, (o.y, o.ld), [ngu, o.ld, w], mode::TB);
			s.near(o.h, o.x.c, (o.v, o.ld), [t, fe]);
			let at = [Some(o.h), Some(o.h.plus(fe)), Some(o.a), None];
			s.el(El::Act, at, [t, fe], [ngu, 0]);
		}
		s.then();
		for o in &on {
			let at = [Some(o.y), Some(o.v), Some(o.y), None];
			s.el(El::Mul, at, [ngu, o.ld], [0, 0]);
			let dims = [ngu, w, o.ld];
			s.gemm((o.v, o.ld), (o.xt, o.ld), (o.d, w), dims, mode::SQUARE);
		}
		s.then();
		for o in &on {
			let at = [Some(o.d), Some(pool), Some(o.d), None];
			s.el(El::AddDiagonal, at, [ngu, w], [0, 0]);
		}
		s.then();
		for o in &on {
			let j = Seek {
				n: ngu,
				k: w,
				q: o.qg,
				s: o.sg,
				z: o.z,
				p: pool,
				order: o.order[0],
				steps: c.sweeps_gu * w,
				range,
			};
			s.seek_gu(&j, [o.y, o.xt, o.v, o.d], o.ld);
		}
		// down, for the activations of the rounded gate and up, making up for their errors
		s.then();
		for o in &on {
			let at = [None, Some(o.qg), Some(o.err), Some(o.sg)];
			s.el(El::Decode, at, [ngu, w], [0, 0]);
		}
		s.then();
		for o in &on {
			s.gemm((o.xe, w), (o.err, w), (o.h, ngu), [o.x.t, ngu, w], 0);
		}
		s.then();
		for o in &on {
			let at = [Some(o.h), Some(o.h.plus(fe)), Some(o.aq), None];
			s.el(El::Act, at, [o.x.t, fe], [ngu, 0]);
		}
		s.then();
		for o in &on {
			s.hadamard(o.a, o.a, o.x.t, fe, false);
			s.hadamard(o.aq, o.aq, o.x.t, fe, false);
		}
		s.then();
		// (`h` has room for two such matrices)
		let two = |o: &On| (o.h, o.h.plus(o.x.t * fe));
		for o in &on {
			let ((r, df), t) = (two(o), o.x.t);
			let at = [Some(o.aq), None, Some(r), Some(o.x.c)];
			s.el(El::RootRow, at, [t, fe], [0, 0]);
			let at = [Some(o.a), Some(o.aq), Some(df), Some(o.x.c)];
			s.el(El::Diff, at, [t, fe], [0, 0]);
		}
		s.then();
		for o in &on {
			let ((r, df), t) = (two(o), o.x.t);
			s.gemm((r, fe), (r, fe), (o.p, fe), [fe, fe, t], gram);
			s.gemm((o.aq, fe), (df, fe), (o.cross, fe), [fe, fe, t], gram);
			let at = [Some(o.x.dn), Some(o.qd), Some(o.err), Some(o.sd)];
			s.el(El::Error, at, [w, fe], [0, 0]);
		}
		s.then();
		for o in &on {
			s.ridge(o.p, fe, 1.0, c.ridge_down);
			s.gemm((o.x.dn, fe), (o.cross, fe), (o.b, fe), [w, fe, fe], 0);
		}
		s.then();
		for o in &on {
			s.gemm((o.err, fe), (o.p, fe), (o.b, fe), [w, fe, fe], mode::ADD);
		}
		s.then();
		for o in &on {
			s.seek_dn(&Seek {
				n: w,
				k: fe,
				q: o.qd,
				s: o.sd,
				z: o.b,
				p: o.p,
				order: o.order[1],
				steps: c.sweeps * fe,
				range,
			});
		}
		self.g.run(&s)
	}
}

/// Layers between two copies of the streams on disk. The card is faster than most
/// disks, so a build that goes on computes a few layers again instead.
const SAVE: usize = 8;
/// How often a layer is tried on a card that fails or has too little memory left, and the
/// seconds between.
const TRIES: usize = 6;
const PAUSE: u64 = 20;

/// The card of a build, opened again when it is lost or when another application has
/// taken memory of it.
struct Held {
	d: Dims,
	g: Option<OnCard>,
	/// seconds between two tries
	pause: u64,
}

impl Held {
	fn new(d: Dims) -> Held {
		Held {
			d,
			g: None,
			pause: PAUSE,
		}
	}

	/// `f` on the card, tried again if the card is what failed.
	fn run<T>(
		&mut self,
		log: &mut dyn FnMut(&str),
		mut f: impl FnMut(&mut OnCard) -> Result<T, String>,
	) -> Result<T, String> {
		let mut left = TRIES;
		loop {
			left -= 1;
			if self.g.as_ref().is_some_and(|g| g.g.crowded()) {
				log("another application needs the card's memory: taking less");
				self.g = None;
			}
			let r = match &mut self.g {
				Some(g) => f(g),
				g => OnCard::new(self.d).and_then(|n| f(g.insert(n))),
			};
			let may_pass = self.g.as_ref().is_none_or(|g| g.g.may_pass());
			match r {
				Err(e) if may_pass && left > 0 => {
					log(&format!("{e}; trying again in {} s", self.pause));
					self.g = None;
					std::thread::sleep(std::time::Duration::from_secs(self.pause));
				}
				r => return r,
			}
		}
	}
}

type Read = (Layer, Raw);

fn read(ck: &Checkpoint, d: &Dims, l: usize) -> Result<Read, String> {
	let _s = span(|| format!("read layer {l}"));
	let m = fr::load_layer(ck, l)?;
	let raw = Raw::read(ck, d, &m.moe.pre)?;
	Ok((m, raw))
}

fn joined<T>(h: std::thread::ScopedJoinHandle<T>) -> T {
	h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// [`super::layers`] for the layers `todo`, and the streams after layer `last`: the next layer is
/// read and the last one written while the card computes.
pub fn layers(
	ck: &Checkpoint,
	out: &Path,
	todo: &[usize],
	last: usize,
	ids: &[Vec<u32>],
	how: &How,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let d = Dims::of(ck)?;
	let dir = out.join("cal");
	let mut held = Held::new(d);
	let mut c = Cal::open(ck, &dir, ids.to_vec(), todo.first().map_or(last, |&l| l))?;
	std::thread::scope(|all| {
		let mut ahead: Option<Read> = None;
		let mut writing: Option<std::thread::ScopedJoinHandle<Result<(), String>>> = None;
		while c.at <= last {
			let t0 = std::time::Instant::now();
			let at = c.at;
			let (m, raw) = match ahead.take() {
				Some(r) => r,
				None => read(ck, &d, at)?,
			};
			let mut good = true;
			let timed = span(|| format!("forward {at}"));
			let i = held.run(log, |g| {
				// (a forward that failed has changed some of the streams)
				if !std::mem::replace(&mut good, false) {
					c.back(ck, at)?;
					while c.at < at {
						let (m, raw) = read(ck, &d, c.at)?;
						c.step_on(g, &raw, &m)?;
					}
				}
				c.step_on(g, &raw, &m)
			})?;
			timed.end();
			let tf = t0.elapsed().as_secs_f64();
			let save = (c.at.is_multiple_of(SAVE) && at < last) || c.at == d.nl;
			let (done, wrote, next) = std::thread::scope(|s| {
				let c = &c;
				let wrote = s.spawn(move || match save {
					true => {
						let _s = span(|| format!("write streams {at}"));
						c.write()
					}
					false => Ok(false),
				});
				let next = s.spawn(move || (at < last).then(|| read(ck, &d, at + 1)).transpose());
				let done = todo.contains(&at).then(|| {
					held.run(log, |g| {
						let timed = span(|| format!("experts {at}"));
						let ex = g.experts(&raw, &i, &how.experts)?;
						timed.end();
						let _s = span(|| format!("dense matrices {at}"));
						// (read again, since this replaces its weights)
						let mut m = fr::load_layer(ck, at)?;
						let visit = &mut |f: &mut layer::Visit| layer::dense(&mut m, f);
						let dense = weights::matrices(visit, &i, c.ngram(), &how.dense, g)?;
						Ok((ex, dense))
					})
				});
				(done.transpose(), joined(wrote), joined(next))
			});
			if let Some(w) = writing.take() {
				joined(w)?;
			}
			let (done, wrote) = (done?, wrote?);
			ahead = next?;
			if let Some((ex, dense)) = done {
				let p = super::layer_path(out, at);
				writing = Some(all.spawn(move || {
					let _s = span(|| format!("write layer {at}"));
					let mut ts = layer::experts(&d, &ex, &i)?;
					ts.extend(dense.0);
					layer::write(&p, "qwen4-layer", at, true, ex.code(), &ts)
				}));
			}
			if save {
				c.saved(wrote);
			}
			log(&format!(
				"layer {at}: forward {tf:.1} s, the rest {:.1} s",
				t0.elapsed().as_secs_f64() - tf
			));
		}
		writing.map_or(Ok(()), joined)
	})
}

/// The MTP layer's tensors, and the code of its experts.
pub fn mtp(
	ck: &Checkpoint,
	c: &Cal,
	how: &How,
	log: &mut dyn FnMut(&str),
) -> Result<(Vec<Tensor>, layer::Code), String> {
	let d = Dims::of(ck)?;
	Held::new(d).run(log, |g| {
		let mut m = fr::Mtp::load(ck)?;
		let raw = Raw::read(ck, &d, &m.layer.moe.pre)?;
		let i = c.mtp_on(ck, g, &raw, &m)?;
		let ex = g.experts(&raw, &i, &how.experts)?;
		let mut ts = layer::experts(&d, &ex, &i)?;
		let visit = &mut |f: &mut layer::Visit| layer::mtp(&mut m, f);
		ts.extend(weights::matrices(visit, &i, &[], &how.dense, g)?.0);
		Ok((ts, ex.code()))
	})
}

/// What each of an expert's tokens counts: its routing weight squared, 1 in the mean.
fn weigh(i: &Inputs, ne: usize) -> Vec<Vec<f32>> {
	let mut c = vec![Vec::new(); ne];
	for &(e, r) in i.routes.iter().flatten() {
		c[e as usize].push(r * r);
	}
	for c in &mut c {
		let mean = c.iter().sum::<f32>() / c.len().max(1) as f32;
		c.iter_mut().for_each(|c| *c /= mean.max(1e-12));
	}
	c
}

/// `f` on the card `d` was opened for, again if the card is what failed.
pub fn with<T>(
	d: Dims,
	log: &mut dyn FnMut(&str),
	f: impl FnMut(&mut OnCard) -> Result<T, String>,
) -> Result<T, String> {
	Held::new(d).run(log, f)
}

/// The packed codes of the dense weights `w` `[..][k]`, the rows of some groups of
/// [`tr::groups_dense`]; `m`, `d`: the feedback.
fn codes(g: &mut Gpu, w: &[f32], s: &[f32], [m, d]: [At; 2], k: usize) -> Result<Vec<u8>, String> {
	let n = s.len();
	let mark = g.mark();
	let (wa, sa) = (g.put(w)?, g.put(s)?);
	let (q, c, e) = (g.alloc(n * k)?, g.alloc(n * k / 4)?, g.alloc(n * k)?);
	let groups = tr::groups_dense(n, k);
	let mut st = Steps::default();
	for cr in 1..=tr::span(k) {
		let of: Vec<_> = groups.iter().filter(|g| g.len() == cr).collect();
		if of.is_empty() {
			continue;
		}
		let rows: Vec<u32> = of
			.iter()
			.flat_map(|g| g.iter().rev().map(|&r| r as u32))
			.collect();
		st.trellis(&gpu::Trellis {
			w: wa,
			s: sa,
			m,
			d,
			each: false,
			per: n,
			k,
			q,
			c,
			e,
			rows: g.put(&rows)?,
			groups: of.len(),
			cr,
		});
	}
	g.run(&st)?;
	let c: Vec<u8> = g.download(c, n * k)?;
	g.reset(&mark);
	Ok(c.chunks_exact(2).map(|p| p[0] | p[1] << 4).collect())
}

/// The dense matrices' quantizers on the card, which need none of the model's sizes.
impl weights::Solve for Gpu {
	fn moments(&mut self, x: &[f32], k: usize, rot: bool) -> Result<Vec<f32>, String> {
		Gpu::moments(self, x, k, rot)
	}

	fn trellis(
		&mut self,
		w: Vec<f32>,
		k: usize,
		rot: bool,
		f: &Feedback,
		fine: bool,
	) -> Result<Coded, String> {
		let mark = self.mark();
		let m = match f.m.is_empty() {
			false => self.put(&f.m)?,
			true => {
				let m = self.alloc(k * k)?;
				let zero = [None, None, Some(m), None];
				self.run(Steps::default().el(El::Zero, zero, [k, k], [0, 0]))?;
				m
			}
		};
		let at = [m, self.put(&f.d)?];
		if self.chains && crate::chains::takes(k) {
			let c = self.coded(&w, k, rot, at, fine);
			self.reset(&mark);
			return c;
		}
		// whole groups, as many as the card takes at once
		let block = 16 * tr::span(k);
		let rows = ((96 << 20) / (k * block)).max(1) * block;
		let c = weights::coded(w, k, rot, fine, &mut |w, s| {
			let mut q = Vec::with_capacity(w.len() / 2);
			for (w, s) in w.chunks(rows * k).zip(s.chunks(rows)) {
				q.extend(codes(self, w, s, at, k)?);
			}
			Ok(q)
		});
		self.reset(&mark);
		c
	}

	fn factor(&mut self, x: &[f32], k: usize, rot: bool) -> Result<gptq::Factor, String> {
		let h = Gpu::moments(self, x, k, rot)?;
		let _s = span(|| format!("factor of {k} columns"));
		gptq::factor(h, k)
	}

	fn gptq(
		&mut self,
		mut w: Vec<f32>,
		k: usize,
		rot: bool,
		f: &gptq::Factor,
	) -> Result<Mat, String> {
		if rot {
			la::fwht_rows(&mut w, k, la::block(k));
		}
		let (_, s) = gptq::quant_i8(&w, w.len() / k, k);
		Ok(Mat {
			n: s.len(),
			k,
			group: k,
			rot,
			q: Gpu::gptq(self, &w, f, &s, -127.0, 127.0)?,
			s,
			o: Vec::new(),
		})
	}
}

impl weights::Solve for OnCard {
	fn moments(&mut self, x: &[f32], k: usize, rot: bool) -> Result<Vec<f32>, String> {
		weights::Solve::moments(&mut self.g, x, k, rot)
	}

	fn trellis(
		&mut self,
		w: Vec<f32>,
		k: usize,
		rot: bool,
		f: &Feedback,
		fine: bool,
	) -> Result<Coded, String> {
		weights::Solve::trellis(&mut self.g, w, k, rot, f, fine)
	}

	fn factor(&mut self, x: &[f32], k: usize, rot: bool) -> Result<gptq::Factor, String> {
		weights::Solve::factor(&mut self.g, x, k, rot)
	}

	fn gptq(&mut self, w: Vec<f32>, k: usize, rot: bool, f: &gptq::Factor) -> Result<Mat, String> {
		weights::Solve::gptq(&mut self.g, w, k, rot, f)
	}
}

#[cfg(test)]
mod tests {
	use super::super::rounding::{self, SEARCH};
	use super::*;
	use crate::flash::refm::{Act8, Attn, Delta};

	const DIMS: Dims = Dims {
		w: 256,
		nl: 2,
		rank: 16,
		h: 32,
		hq: 4,
		ne: 5,
		topk: 2,
		fe: 128,
		vocab: 10,
		ngram_base: 100,
	};

	/// Widths that are no powers of two, as Flash-Next's, and more value heads
	/// than key heads by another factor.
	const ODD: Dims = Dims {
		w: 768,
		rank: 48,
		h: 48,
		hq: 6,
		fe: 384,
		..DIMS
	};

	fn rnd(n: usize, seed: u64, by: f32) -> Vec<f32> {
		let mut r = Rng(seed);
		let one = || ((r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * by;
		std::iter::repeat_with(one).take(n).collect()
	}

	/// The same, all near 1.
	fn ones(n: usize, seed: u64) -> Vec<f32> {
		rnd(n, seed, 0.2).iter().map(|v| v + 1.0).collect()
	}

	fn hc(d: Dims, seed: u64) -> Hc {
		let hcw = d.hcw();
		Hc {
			d,
			norm: ones(hcw, seed),
			down: rnd(d.rank * hcw, seed + 1, 0.3),
			up: rnd(d.rank * hcw, seed + 2, 1.0),
			inject: Some(rnd(HC * hcw, seed + 3, 0.2)),
			gain: Vec::new(),
		}
	}

	fn layer(d: Dims, attn: bool) -> Layer {
		let w = d.w;
		let mixer = match attn {
			true => Mixer::Attn(Attn {
				d,
				wq: rnd(2 * d.hq * DA * w, 1, 0.2),
				wk: rnd(HKV * DA * w, 2, 0.2),
				wv: rnd(HKV * DA * w, 3, 0.2),
				qnw: ones(DA, 4),
				knw: ones(DA, 5),
				wo: rnd(w * d.hq * DA, 6, 0.1),
				wi: rnd((fr::IH + 1) * fr::ID * w, 7, 0.2),
				iqn: ones(fr::ID, 8),
				ikn: ones(fr::ID, 9),
				kmean: Vec::new(),
				turns: None,
			}),
			false => Mixer::Delta(Delta {
				d,
				wqkv: rnd(d.nqkv() * w, 1, 0.2),
				wz: rnd(d.h * D * w, 2, 0.2),
				wa: rnd(d.h * w, 3, 0.2),
				wb: rnd(d.h * w, 4, 0.2),
				conv: rnd(d.nqkv() * 4, 5, 1.0),
				dtb: rnd(d.h, 6, 1.0),
				acoef: ones(d.h, 7).iter().map(|v| -0.1 * v).collect(),
				gnw: ones(D, 8),
				wo: rnd(w * d.h * D, 9, 0.1),
			}),
		};
		Layer {
			act8: Act8::default(),
			ple: None,
			hc_a: hc(d, 20),
			mixer,
			hc_m: hc(d, 30),
			moe: Moe {
				d,
				gate: rnd(d.ne * w, 40, 0.3),
				sg: rnd(d.fe * w, 41, 0.2),
				su: rnd(d.fe * w, 42, 0.2),
				sd: rnd(d.fe * w, 43, 0.2),
				sgate: rnd(w, 44, 0.2),
				pre: String::new(),
			},
		}
	}

	fn raw(d: Dims) -> Raw {
		let n = d.ne * 3 * d.fe * d.w;
		let mut pages = Pages::new(2 * n).unwrap();
		for (b, v) in pages.bytes_mut().chunks_exact_mut(2).zip(rnd(n, 50, 0.2)) {
			b.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
		}
		Raw { pages }
	}

	fn off(a: &[f32], b: &[f32]) -> f32 {
		assert_eq!(a.len(), b.len());
		let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum();
		(d / b.iter().map(|v| v * v).sum::<f32>().max(1e-30)).sqrt()
	}

	/// A card that is lost is opened again, and what it computes then is the same.
	#[test]
	fn a_lost_card_is_opened_again() {
		if let Err(e) = OnCard::new(DIMS) {
			eprintln!("{e}: skipped");
			return;
		}
		let (raw, m) = (raw(DIMS), layer(DIMS, false));
		let x0 = rnd(300 * DIMS.hcw(), 60, 2.0);
		let mut held = Held::new(DIMS);
		held.pause = 0;
		let mut said = Vec::new();
		let mut tries = 0;
		let mut run = |lose: usize| {
			tries = 0;
			held.run(&mut |m| said.push(m.to_string()), |g| {
				tries += 1;
				let mut x = x0.clone();
				let i = g.forward(&raw, &m, &mut x, &[], &[300])?;
				if tries <= lose {
					g.g.card().give_up();
				}
				let r = g.experts(&raw, &i, &SEARCH)?;
				let t = g.experts(&raw, &i, &rounding::TRELLIS)?;
				Ok((
					x,
					r.0.into_iter().map(|(a, b)| (a.q, b.q)).collect::<Vec<_>>(),
					t.1,
				))
			})
		};
		let whole = run(0).unwrap();
		assert!(run(2).unwrap() == whole);
		assert!(run(TRIES).is_err());
		assert_eq!(said.len(), 2 + TRIES - 1, "{said:?}");
	}

	/// Forward, GPTQ and search of small layers, by the card and by the cores.
	#[test]
	fn the_card_computes_what_the_cores_do() {
		card_and_cores(DIMS);
	}

	#[test]
	fn and_for_widths_that_are_no_powers_of_two() {
		card_and_cores(ODD);
	}

	/// Dense matrices in the trellis code, by the card and by the cores: the same error, and half
	/// the bits cost what they should.
	#[test]
	fn dense_matrices_on_the_card_are_the_cores() {
		use super::weights::{Cores, Solve};
		let Ok(mut g) = OnCard::new(ODD) else {
			eprintln!("no card, or too little of its memory: skipped");
			return;
		};
		// groups that are whole, cut short and single rows; widths of a few blocks
		for (n, k) in [(200, 768), (48, 2560), (320, 320), (20, 10240)] {
			let w = rnd(n * k, 70, 0.2);
			// inputs whose neighbours are alike
			let x = rnd(2 * k * k.min(2560), 71, 1.0);
			let x: Vec<f32> = match k > 2560 {
				true => Vec::new(),
				false => (0..x.len()).map(|i| x[i] + 0.8 * x[i ^ 1]).collect(),
			};
			let rot = !x.is_empty();
			let y = la::linear(&x, x.len() / k, k, &w, n);
			let mut errors = Vec::new();
			for fine in [false, true] {
				let mut e = [0.0; 2];
				let by: [&mut dyn Solve; 2] = [&mut g, &mut Cores];
				for (e, by) in e.iter_mut().zip(by) {
					let f = by.feedback(&x, k, rot, 0.02).unwrap();
					let q = by.trellis(w.clone(), k, rot, &f, fine).unwrap().float();
					*e = match rot {
						true => off(&la::linear(&x, x.len() / k, k, &q, n), &y),
						false => off(&q, &w),
					};
				}
				eprintln!("{n} x {k}, fine {fine}: card {} cores {}", e[0], e[1]);
				assert!((e[0] / e[1] - 1.0).abs() < 0.05, "{e:?}");
				errors.push(e[0]);
			}
			assert!(
				errors[0] < 0.11 && errors[1] < 0.25 * errors[0],
				"{errors:?}"
			);
		}
	}

	fn card_and_cores(d: Dims) {
		let Ok(mut g) = OnCard::new(d) else {
			eprintln!("no card, or too little of its memory: skipped");
			return;
		};
		g.taps = true;
		let raw = raw(d);
		// (past 2051 positions the attention is sparse)
		let pieces = [2300usize, 1, 90];
		let n: usize = pieces.iter().sum();
		let x0 = rnd(n * d.hcw(), 60, 2.0);
		for attn in [false, true] {
			let m = layer(d, attn);
			let mut x = x0.clone();
			let i = g.forward(&raw, &m, &mut x, &[], &pieces).unwrap();
			let (mut y, mut t0) = (x0.clone(), 0);
			for s in pieces {
				let at = t0 * d.hcw()..(t0 + s) * d.hcw();
				let t = fr::forward(&raw, &m, &mut y[at], None, s).unwrap();
				let part = |v: &[f32]| v[v.len() / n * t0..][..v.len() / n * s].to_vec();
				for (a, b) in [
					(&i.proj, &t.proj),
					(&i.out, &t.out),
					(&i.mid_a, &t.mid_a),
					(&i.mid_m, &t.mid_m),
					(&i.moe, &t.moe),
					(&i.sdown, &t.sdown),
				] {
					let e = off(&part(a), b);
					assert!(e < 1e-4, "attention {attn}, {s} positions: {e}");
				}
				t0 += s;
			}
			assert!(off(&x, &y) < 1e-4, "attention {attn}: {}", off(&x, &y));
			if attn {
				continue;
			}
			let mut j = i.first(n);
			j.down_moments(d.fe);
			assert!(off(&i.gdown, &j.gdown) < 1e-4);
			let a = g.experts(&raw, &i, &rounding::GPTQ).unwrap();
			let b = rounding::routed(&raw, &m.moe, &i, &rounding::GPTQ).unwrap();
			let (mut differ, mut all) = (0, 0);
			for ((ag, ad), (bg, bd)) in a.0.iter().zip(&b.0) {
				for (a, b) in [(ag, bg), (ad, bd)] {
					assert!(off(&a.s, &b.s) < 0.01);
					differ += a.q.iter().zip(&b.q).filter(|(a, b)| a != b).count();
					all += a.q.len();
				}
			}
			assert!(differ * 100 < all, "{differ} of {all} codes differ");
			// the search: the same twice, and nearly as good as the cores' in another order
			let a = g.experts(&raw, &i, &SEARCH).unwrap();
			let again = g.experts(&raw, &i, &SEARCH).unwrap();
			let c = rounding::routed(&raw, &m.moe, &i, &SEARCH).unwrap();
			let error = |r: &Routed| {
				let (y, _) = fr::routed(r, &m.moe, &i.moe, n, &i.routes, Act8::default()).unwrap();
				let (z, _) =
					fr::routed(&raw, &m.moe, &i.moe, n, &i.routes, Act8::default()).unwrap();
				off(&y, &z)
			};
			for (a, b) in a.0.iter().zip(&again.0) {
				assert!(a.0.q == b.0.q && a.1.q == b.1.q);
			}
			// the trellis code: the same twice, and as good as the cores'
			let ta = g.experts(&raw, &i, &rounding::TRELLIS).unwrap();
			let tb = rounding::routed(&raw, &m.moe, &i, &rounding::TRELLIS).unwrap();
			assert!(ta.1 == g.experts(&raw, &i, &rounding::TRELLIS).unwrap().1);
			let (mut differ, mut all) = (0, 0);
			for (a, b) in ta.1.iter().zip(&tb.1) {
				differ += a.iter().zip(b).filter(|(a, b)| a != b).count();
				all += a.len();
			}
			let (tc, tk) = (error(&ta), error(&tb));
			eprintln!(
				"trellis: {differ} of {all} bytes differ, error card {tc} cores {tk}, GPTQ {}",
				error(&b)
			);
			assert!((tc / tk - 1.0).abs() < 0.05, "card {tc}, cores {tk}");
			assert!(tc < 0.8 * error(&b), "trellis {tc}, GPTQ {}", error(&b));
			let (first, card, cores) = (error(&b), error(&a), error(&c));
			assert!(card < 0.9 * first, "GPTQ {first}, card {card}");
			assert!(
				(card / cores - 1.0).abs() < 0.1,
				"card {card}, cores {cores}"
			);
		}
	}
}
