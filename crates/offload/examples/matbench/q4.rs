//! Qwen4-35B-A3B's own work on the discrete GPU, with the model's shapes and
//! random weights: the routed experts of a prefill piece and of one token,
//! the delta-net recurrence, the sparse attention with its block indexer, and
//! experts swapped in from host memory.
//!
//! `--ref DIR` (the reference points, `docs/qwen4.md`) supplies the routing
//! and the selected blocks of a real text. Without it they are drawn: experts
//! with a skewed use, blocks near the query and scattered ones.

use super::*;
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;

const D: usize = 2048;
const FE: usize = 512;
const NE: usize = 256;
const TOPK: usize = 8;
const LAYERS: usize = 40;
/// bytes of an expert: gate, up, down at int4
const EXP: usize = 3 * FE * D / 2;
/// the largest relative error of an expert pass: f16 steps and, with int8,
/// values that round to the other side
const ERR: f64 = 4e-3;
/// row scales of an expert
const SCL: usize = 2 * FE + D;

pub struct Opts {
	pub secs: f64,
	pub refs: Option<PathBuf>,
	pub layer: Option<PathBuf>,
	/// the experts' code is `trellis.glsl`'s, not int4
	pub trellis: bool,
}

impl Rng {
	fn unit(&mut self) -> f32 {
		(self.next() >> 40) as f32 / (1u64 << 24) as f32
	}
	fn sym(&mut self, a: f32) -> f32 {
		(2.0 * self.unit() - 1.0) * a
	}
}

/// Where element `i` is stored when every `n` elements are the even ones,
/// then the odd ones.
fn parity(i: usize, n: usize) -> usize {
	i / n * n + i % n / 2 + i % 2 * n / 2
}

fn nib(b: &[u8], i: usize) -> f64 {
	((((b[i / 2] >> (4 * (i % 2))) << 4) as i8) >> 4) as f64
}

/// Weight `i` of row `r` of the matrix `m` with `k` weights a row, an expert's gate
/// and up or its down, in the code of `trellis.glsl`.
fn level(m: &[u8], k: usize, r: usize, i: usize) -> f64 {
	let (p, n) = (r * k / 2 + i / 2, k / 2);
	let follow = quant::trellis::follow(r, k == D, FE);
	let next = match i / 2 + 32 < n {
		true => m[p + 32],
		false => follow.map_or(m[p], |r| m[r * n + i / 2 + 32 - n]),
	};
	let w = (m[p] as u32 | (next as u32) << 8) >> (4 * (i % 2));
	quant::trellis::level(w) as f64
}

/// The orthonormal Hadamard transform, its own inverse.
fn hadamard(v: &mut [f64]) {
	let mut n = 1;
	while n < v.len() {
		for b in v.chunks_exact_mut(2 * n) {
			let (lo, hi) = b.split_at_mut(n);
			for (a, b) in lo.iter_mut().zip(hi) {
				(*a, *b) = (*a + *b, *a - *b);
			}
		}
		n *= 2;
	}
	let f = 1.0 / (v.len() as f64).sqrt();
	v.iter_mut().for_each(|v| *v *= f);
}

/// Error of `got` relative to the norm of `want`; not finite = wrong.
fn rel(got: &[f32], want: &[f64]) -> f64 {
	let (mut e, mut n) = (0f64, 0f64);
	for (g, w) in got.iter().zip(want) {
		e += (*g as f64 - w).powi(2);
		n += w * w;
	}
	if e.is_nan() {
		return f64::INFINITY;
	}
	(e / n.max(1e-300)).sqrt()
}

fn verdict(err: f64, limit: f64) -> &'static str {
	if err <= limit {
		""
	} else {
		"  WRONG"
	}
}

/// `[p][8]` experts per token.
fn routing(o: &Opts, p: usize) -> Res<Vec<u16>> {
	layer_routing(o, p, 20)
}

/// The same of layer `l`.
fn layer_routing(o: &Opts, p: usize, l: usize) -> Res<Vec<u16>> {
	if let Some(d) = &o.refs {
		let f = d.join("deep").join(format!("R{l}.u16"));
		let b = std::fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?;
		let at = 8192 * TOPK * 2;
		let b = b
			.get(at..at + p * TOPK * 2)
			.ok_or("the text is too short")?;
		return Ok(b
			.chunks_exact(2)
			.map(|c| u16::from_le_bytes([c[0], c[1]]))
			.collect());
	}
	let mut r = Rng(0x1234_5678_9ABC_DEF1);
	let mut v = Vec::with_capacity(p * TOPK);
	for _ in 0..p {
		let at = v.len();
		while v.len() < at + TOPK {
			// cubed: the first experts are used most
			let e = ((r.unit().powi(3) * NE as f32) as usize * 67 % NE) as u16;
			if !v[at..].contains(&e) {
				v.push(e);
			}
		}
	}
	Ok(v)
}

/// Weights and scales of [`NE`] experts: random ones, or a layer's of a
/// quantized model.
struct Experts {
	trellis: bool,
	w: Vec<u8>,
	rs: Vec<f32>,
}

impl Experts {
	fn of(o: &Opts) -> Res<Experts> {
		let e = match &o.layer {
			Some(p) => Experts::read(p)?,
			None => Experts::new(),
		};
		// (its levels are 7 times the int4 codes the made-up scales are for)
		let f = if o.trellis && o.layer.is_none() {
			1.0 / 7.0
		} else {
			1.0
		};
		Ok(Experts {
			trellis: o.trellis,
			rs: e.rs.iter().map(|s| s * f).collect(),
			..e
		})
	}

	/// The first two tensors of a layer's safetensors file
	/// (`cardbuild::qwen4::layer`): whole pages of codes, then the scales.
	fn read(p: &std::path::Path) -> Res<Experts> {
		use std::io::Read;
		let er = |e: std::io::Error| format!("{}: {e}", p.display());
		let mut f = std::fs::File::open(p).map_err(er)?;
		let mut n = [0u8; 8];
		f.read_exact(&mut n).map_err(er)?;
		let n = u64::from_le_bytes(n) as usize;
		let mut h = vec![0u8; n.min(1 << 20)];
		f.read_exact(&mut h).map_err(er)?;
		let h = String::from_utf8_lossy(&h);
		let (a, b) = (NE * EXP, NE * (EXP + SCL * 4));
		let has = |t: &str, d: &str, n: usize, from: usize, to: usize| {
			h.contains(&format!(
				"\"{t}\":{{\"dtype\":\"{d}\",\"shape\":[{NE}, {n}],\"data_offsets\":[{from},{to}]}}"
			))
		};
		if !(n + 8).is_multiple_of(4096)
			|| !has("experts", "U8", EXP, 0, a)
			|| !has("experts.scale", "F32", SCL, a, b)
		{
			return Err(format!("{}: not a layer's file", p.display()));
		}
		let mut w = vec![0u8; a];
		let mut s = vec![0u8; b - a];
		f.read_exact(&mut w).map_err(er)?;
		f.read_exact(&mut s).map_err(er)?;
		Ok(Experts {
			trellis: false,
			w,
			rs: s
				.chunks_exact(4)
				.map(|c| f32::from_le_bytes(c.try_into().unwrap()))
				.collect(),
		})
	}

	fn new() -> Experts {
		let mut r = Rng(0x9E37_79B9_7F4A_7C15);
		Experts {
			trellis: false,
			w: r.bytes(NE * EXP),
			rs: (0..NE * SCL)
				.map(|i| {
					let s = if i % SCL < 2 * FE { 0.006 } else { 0.01 };
					s * (1.0 + (i % 97) as f32 / 97.0)
				})
				.collect(),
		}
	}

	/// The weighted sum of the experts `(e, weight)` on one input. `int8`:
	/// as the int8 form computes it, with both activations transformed and
	/// rounded (the random weights are then the transformed ones).
	fn exact(&self, x: &[f32], pick: &[(usize, f64)], int8: bool) -> Vec<f64> {
		let round = |v: &mut [f64]| {
			if int8 {
				hadamard(v);
			}
			let m = v.iter().fold(0f64, |m, v| m.max(v.abs())) / 127.0;
			if int8 && m > 0.0 {
				v.iter_mut()
					.for_each(|v| *v = (*v / m).round_ties_even() * m);
			}
		};
		let mut x: Vec<f64> = x.iter().map(|&v| v as f64).collect();
		round(&mut x);
		let at = |m: &[u8], k: usize, r: usize, i: usize| match self.trellis {
			true => level(m, k, r, i),
			false => nib(&m[r * k / 2..], i),
		};
		let mut y = vec![0f64; D];
		for &(e, c) in pick {
			let (w, rs) = (&self.w[e * EXP..][..EXP], &self.rs[e * SCL..][..SCL]);
			let dot = |row: usize| -> f64 {
				let m = &w[..FE * D];
				(0..D).map(|k| at(m, D, row, k) * x[k]).sum::<f64>() * rs[row] as f64
			};
			let mut h: Vec<f64> = (0..FE)
				.map(|j| {
					let r = parity(j, 64);
					let (g, u) = (dot(r), dot(FE + r));
					g / (1.0 + (-g).exp()) * u
				})
				.collect();
			round(&mut h);
			for (i, y) in y.iter_mut().enumerate() {
				let m = &w[FE * D..];
				let s: f64 = (0..).zip(&h).map(|(j, h)| at(m, FE, i, j) * h).sum();
				*y += c * s * rs[2 * FE + i] as f64;
			}
		}
		y
	}
}

/// Where the kernels find expert `i`: at `at(i)`.
fn table(vk: &Vk, n: usize, at: impl Fn(usize) -> u64) -> Res<Buf> {
	vk.upload(&(0..n).map(at).collect::<Vec<u64>>())
}

/// The address of expert `i` of those in `b`.
fn nth(b: Buf, i: usize) -> u64 {
	b.addr + (i * EXP) as u64
}

/// The expert pass of a prefill piece: its tables, buffers and pipelines.
struct Pass<'a> {
	vk: &'a Vk,
	p: usize,
	rows: usize,
	x: Vec<f32>,
	route: Vec<u16>,
	bufs: Vec<Buf>,
	/// tiles of 64, 32 and 16 tokens: first and number
	tiles: [(u32, u32); 3],
	ntiles: usize,
	f16: bool,
	pipes: Vec<Pipe>,
}

/// The routing weight of entry `i`, exact in f32.
fn weight(i: usize) -> f32 {
	(1.0 + (i % 7) as f32) / 32.0
}

impl<'a> Pass<'a> {
	fn new(vk: &'a Vk, route: Vec<u16>, f16: bool) -> Res<Pass<'a>> {
		Pass::with(vk, route, f16, false)
	}

	fn with(vk: &'a Vk, route: Vec<u16>, f16: bool, trellis: bool) -> Res<Pass<'a>> {
		let p = route.len() / TOPK;
		let mut r = Rng(0xABCD_EF01_2345_6789);
		let x: Vec<f32> = (0..p * D).map(|_| r.sym(1.0)).collect();
		let mut src = Vec::new();
		let mut tiles: [Vec<[u32; 2]>; 3] = Default::default();
		let mut ent = vec![[0u32; 2]; p * TOPK];
		for e in 0..NE {
			let mut t = src.len();
			for (i, _) in route.iter().enumerate().filter(|(_, &v)| v as usize == e) {
				ent[i] = [src.len() as u32, weight(i).to_bits()];
				src.push((i / TOPK) as u32);
			}
			// as the engine pads from 512 positions on
			src.resize(src.len().next_multiple_of(32), u32::MAX);
			for (k, n) in [64, 32, 16].into_iter().enumerate() {
				while src.len() - t >= n {
					tiles[k].push([e as u32, t as u32]);
					t += n;
				}
			}
		}
		let rows = src.len();
		let mut end = 0;
		let at = [0, 1, 2].map(|k| {
			let n = tiles[k].len() as u32;
			end += n;
			(end - n, n)
		});
		let all = tiles.concat();
		let b = if f16 { 2 } else { 1 };
		let v = |n: usize| vk.buf(n as u64, Mem::Vram);
		let bufs = vec![
			vk.upload(&x)?,
			v(p * D * b)?,
			v(p * 4)?,
			vk.upload(&src)?,
			v(rows * D * b)?,
			v(rows * 4)?,
			v(rows * FE * 2)?,
			v(rows * FE)?,
			v(rows * 4)?,
			v(rows * D * 2)?,
			vk.upload(&ent)?,
			v(p * D * 4)?,
			vk.upload(&all)?,
		];
		let (gu, dn, prep) = if f16 {
			(spv!("ex_guf"), spv!("ex_dnf"), spv!("ex_prepf"))
		} else {
			(spv!("ex_gu"), spv!("ex_dn"), spv!("ex_prep"))
		};
		let mut pipes = vec![
			vk.pipe(prep, &[])?,
			vk.pipe(spv!("ex_gather"), &[b as u32])?,
			vk.pipe(spv!("ex_quant"), &[])?,
			vk.pipe(spv!("ex_sum"), &[])?,
		];
		let (gu, dn) = match trellis {
			false => (gu, dn),
			true => (spv!("ex_gut"), spv!("ex_dnt")),
		};
		for s in [gu, dn] {
			for bt in [4, 2, 1] {
				pipes.push(vk.pipe(s, &[bt, 128])?);
			}
		}
		Ok(Pass {
			vk,
			p,
			rows,
			x,
			route,
			bufs,
			tiles: at,
			ntiles: all.len(),
			f16,
			pipes,
		})
	}

	/// The tiles that compute with the experts in `cold`.
	fn tiles_of(&self, cold: &[bool]) -> Res<usize> {
		let t: Vec<[u32; 2]> = self.vk.download(self.bufs[12], self.ntiles)?;
		Ok(t.iter().filter(|t| cold[t[0] as usize]).count())
	}

	/// The steps, on the experts at the addresses in `at` ([`table`]) and
	/// their scales `rs`.
	fn steps(&self, at: Buf, rs: Buf) -> Vec<Vec<Disp<'_>>> {
		let [x, xq, ts, src, xr, tr, h, hq, th, d, ent, y, tiles] = self.bufs[..] else {
			unreachable!()
		};
		// rows in z planes of 4096
		let by_row = |pipe: usize, gx: u32, n: usize, bufs: Vec<Buf>| {
			vec![Disp {
				pipe: &self.pipes[pipe],
				bufs,
				push: vec![n as u32],
				grid: [gx, n.min(4096) as u32, n.div_ceil(4096) as u32],
				args: None,
			}]
		};
		let gemm = |pipe: usize, gx: u32, a: Buf, o: Buf, t: Buf| {
			(0..3)
				.filter(|&k| self.tiles[k].1 > 0)
				.map(|k| Disp {
					pipe: &self.pipes[pipe + k],
					bufs: vec![at, a, o, rs, t, tiles],
					push: vec![self.tiles[k].0],
					grid: [gx, self.tiles[k].1, 1],
					args: None,
				})
				.collect::<Vec<_>>()
		};
		let mut s = vec![
			by_row(0, 1, self.p, vec![x, xq, ts]),
			by_row(
				1,
				if self.f16 { 2 } else { 1 },
				self.rows,
				vec![xq, xr, src, ts, tr],
			),
			gemm(4, 4, xr, h, tr),
		];
		if !self.f16 {
			s.push(by_row(2, 1, self.rows, vec![h, hq, th]));
		}
		s.push(gemm(7, 8, if self.f16 { h } else { hq }, d, th));
		s.push(by_row(3, 2, self.p, vec![d, ent, y]));
		s
	}

	fn names(&self) -> &'static [&'static str] {
		if self.f16 {
			&["convert", "gather", "gate/up", "down", "sum"]
		} else {
			&["convert", "gather", "gate/up", "int8", "down", "sum"]
		}
	}

	/// The largest relative error of a few tokens' outputs.
	fn check(&self, ex: &Experts) -> Res<f64> {
		let y: Vec<f32> = self.vk.download(self.bufs[11], self.p * D)?;
		let mut worst = 0f64;
		for i in 0..6 {
			let t = if i == 0 {
				self.p - 1
			} else {
				i * 7919 % self.p
			};
			let pick: Vec<_> = (t * TOPK..(t + 1) * TOPK)
				.map(|i| (self.route[i] as usize, weight(i) as f64))
				.collect();
			worst = worst.max(rel(
				&y[t * D..][..D],
				&ex.exact(&self.x[t * D..][..D], &pick, !self.f16),
			));
		}
		Ok(worst)
	}

	fn macs(&self) -> f64 {
		(self.p * TOPK * 3 * FE * D) as f64
	}
}

impl Drop for Pass<'_> {
	fn drop(&mut self) {
		for b in self.bufs.drain(..) {
			self.vk.free(b);
		}
		for p in self.pipes.drain(..) {
			self.vk.drop_pipe(p);
		}
	}
}

fn refs<'b, 'a>(s: &'b [Vec<Disp<'a>>]) -> Vec<&'b [Disp<'a>]> {
	s.iter().map(|v| &v[..]).collect()
}

/// The median of each step over `n` runs, in us.
fn parts(job: &Job, steps: usize, n: usize) -> Res<Vec<f64>> {
	let mut m = vec![Vec::new(); steps];
	for _ in 0..n {
		job.run()?;
		for (v, t) in m.iter_mut().zip(job.marks()?) {
			v.push(t * 1e6);
		}
	}
	Ok(m.into_iter().map(median).collect())
}

/// The routed experts of one layer over a prefill piece, all in VRAM.
pub fn expert(vk: &Vk, o: &Opts) -> Res<()> {
	let ex = Experts::of(o)?;
	let (w, rs) = (vk.upload(&ex.w)?, vk.upload(&ex.rs)?);
	let at = table(vk, NE, |e| nth(w, e))?;
	for p in [512, 1024, 2048, 4096, 8192, 16384] {
		let route = routing(o, p)?;
		for f16 in [false, true]
			.into_iter()
			.take(if o.trellis { 1 } else { 2 })
		{
			let a = Pass::with(vk, route.clone(), f16, o.trellis)?;
			let s = a.steps(at, rs);
			let one = vk.record_steps(&refs(&s), 1, true)?;
			one.run()?;
			let err = a.check(&ex)?;
			let split = parts(&one, s.len(), 40)?;
			drop(one);
			let reps = (40960 / p).clamp(1, 40);
			let job = vk.record_steps(&refs(&s), reps, false)?;
			let (t, watts) = sustained(&job, o.secs)?;
			let t = t / reps as f64;
			println!(
				"{p:>6} tokens, {}: {:>6.0} us, {:>5.1} us a token over {LAYERS} layers, {:>5.1} TMAC/s, {watts:>3.0} W, {:>4.0} GMAC/J, {} rows, err {err:.1e}{}",
				if f16 { "f16 " } else { "int8" },
				t * 1e6,
				t * 1e6 * LAYERS as f64 / p as f64,
				a.macs() / t / 1e12,
				a.macs() / t / watts.max(1.0) / 1e9,
				a.rows,
				verdict(err, ERR)
			);
			let split: Vec<_> = a
				.names()
				.iter()
				.zip(split)
				.map(|(n, t)| format!("{n} {t:.0}"))
				.collect();
			println!("               {}", split.join(", "));
		}
	}
	for b in [w, rs, at] {
		vk.free(b);
	}
	Ok(())
}

/// The routed experts of decoded tokens through all layers: routing, gate /
/// up, down with the sum, each waiting for the one before. Some experts in
/// host memory, read in place or copied over after a round trip.
pub fn token(vk: &Vk, o: &Opts) -> Res<()> {
	/// tokens of one submission, so that a host expert is read again only
	/// after more than the card's caches hold
	const TOK: usize = 8;
	const STEPS: usize = TOK * LAYERS;
	/// copies of all experts in host memory, one per token in turn
	const COPIES: usize = 4;
	if o.trellis {
		return Err("token has no kernels for the trellis code, the engine has".into());
	}
	let ex = Experts::of(o)?;
	let (w, rs) = (vk.upload(&ex.w)?, vk.upload(&ex.rs)?);
	let pages = Pages::new(COPIES * NE * EXP)?;
	for c in 0..COPIES {
		// SAFETY: copy `c` of the NE experts
		unsafe {
			let to = pages.ptr().add(c * NE * EXP);
			std::ptr::copy_nonoverlapping(ex.w.as_ptr(), to, NE * EXP);
		}
	}
	let imp = vk.import(pages.ptr(), (COPIES * NE * EXP) as u64)?;
	let mut r = Rng(0x5151_7171_9191_B1B1);
	let x: Vec<f32> = (0..D).map(|_| from_f16(to_f16(r.sym(1.0)))).collect();
	let mut xp = vec![0u16; D];
	(0..D).for_each(|k| xp[parity(k, 32)] = to_f16(x[k]));
	let lg: Vec<f32> = (0..STEPS * NE).map(|_| r.sym(4.0)).collect();
	// per step the 8 best experts and their weights
	let picks: Vec<Vec<(usize, f64)>> = lg
		.chunks_exact(NE)
		.map(|l| {
			let mut i: Vec<usize> = (0..NE).collect();
			i.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
			let s: f64 = i[..TOPK].iter().map(|&e| (l[e] as f64).exp()).sum();
			i[..TOPK]
				.iter()
				.map(|&e| (e, (l[e] as f64).exp() / s))
				.collect()
		})
		.collect();
	let (bx, bl) = (vk.upload(&xp)?, vk.upload(&lg)?);
	let pick = vk.buf((STEPS * TOPK * 16) as u64, Mem::Vram)?;
	let pick_h = vk.buf((STEPS * TOPK * 16) as u64, Mem::HostCached)?;
	let h = vk.buf((TOPK * FE * 2) as u64, Mem::Vram)?;
	let y = vk.buf((D * 4) as u64, Mem::Vram)?;
	let all_vram: Vec<u64> = (0..STEPS * NE).map(|i| nth(w, i % NE)).collect();
	let (pr, pg, pd) = (
		vk.pipe(spv!("on_route"), &[])?,
		vk.pipe(spv!("on_gu"), &[64])?,
		vk.pipe(spv!("on_dn"), &[64])?,
	);
	let layer = |i: usize, loc: Buf, pick: Buf| {
		let d = |pipe, bufs, grid| Disp {
			pipe,
			bufs,
			push: vec![i as u32],
			grid,
			args: None,
		};
		[
			d(&pr, vec![bl, loc, pick], [1, 1, 1]),
			d(&pg, vec![bx, rs, pick, h], [FE as u32 / 4, 1, 8]),
			d(&pd, vec![h, rs, pick, y], [D as u32 / 8, 1, 1]),
		]
	};
	let mut base = 0.0;
	for misses in [0usize, 5, 10, 20, 40, 80, 320] {
		// the misses of a token spread over its layers, from the last one down
		let mut loc = all_vram.clone();
		for t in 0..TOK {
			for m in 0..misses {
				let s = (t + 1) * LAYERS - 1 - m * 7 % LAYERS;
				let e = picks[s][m / LAYERS].0;
				loc[s * NE + e] = nth(imp, t % COPIES * NE + e);
			}
		}
		let loc = vk.upload(&loc)?;
		let ds: Vec<Disp> = (0..STEPS).flat_map(|i| layer(i, loc, pick)).collect();
		let job = vk.record(&ds, 1, true)?;
		job.run()?;
		let got: Vec<f32> = vk.download(y, D)?;
		let err = rel(&got, &ex.exact(&x, &picks[STEPS - 1], false));
		let (t, watts) = sustained(&job, o.secs)?;
		let t = t / TOK as f64;
		if misses == 0 {
			base = t;
		}
		let extra = if misses > 0 {
			let m = (t - base) / misses as f64;
			format!(
				", {:.0} us a miss ({:.0} GB/s)",
				m * 1e6,
				EXP as f64 / m / GB
			)
		} else {
			String::new()
		};
		println!(
			"{misses:>3} of {} experts read from host memory in place: {:>7.0} us a token, {:>5.1} a layer{extra}, {watts:.0} W, err {err:.1e}{}",
			LAYERS * TOPK,
			t * 1e6,
			t * 1e6 / LAYERS as f64,
			verdict(err, ERR)
		);
		if misses == 0 {
			let s: Vec<&[Disp]> = ds.iter().map(std::slice::from_ref).collect();
			let p = parts(&vk.record_steps(&s, 1, true)?, ds.len(), 20)?;
			let m = |k: usize| median(p.iter().skip(k).step_by(3).copied().collect::<Vec<_>>());
			println!(
				"    routing {:.1}, gate/up {:.1}, down and sum {:.1} us",
				m(0),
				m(1),
				m(2)
			);
		}
		drop((job, ds));
		vk.free(loc);
	}
	// the host learns every layer's routing, copies `m` experts and lets the
	// layer go on
	let loc = vk.upload(&all_vram)?;
	let disp: Vec<[Disp; 3]> = (0..LAYERS).map(|i| layer(i, loc, pick_h)).collect();
	let jobs: Vec<Job> = (0..=LAYERS)
		.map(|i| {
			let mut s: Vec<&[Disp]> = Vec::new();
			if i > 0 {
				s.extend(disp[i - 1][1..].chunks(1));
			}
			if i < LAYERS {
				s.push(&disp[i][..1]);
			}
			vk.record_steps(&s, 1, false)
		})
		.collect::<Res<_>>()?;
	let scratch = vk.buf((TOPK * EXP) as u64, Mem::Vram)?;
	let sem = vk.timeline()?;
	let mut at = 0;
	for m in [0usize, 1, 2, 4] {
		let r: Vec<_> = (0..m)
			.map(|i| ((i * 17 * EXP) as u64, (i * EXP) as u64, EXP as u64))
			.collect();
		let up = (m > 0)
			.then(|| vk.record_copy(&[(imp, scratch, r)]))
			.transpose()?;
		let mut v = Vec::new();
		for _ in 0..40 {
			let t = Instant::now();
			for (i, j) in jobs.iter().enumerate() {
				match &up {
					Some(_) if i > 0 => j.submit_on(&[(sem, at)], &[])?,
					_ => j.submit()?,
				}
				j.wait()?;
				if i == LAYERS {
					break;
				}
				std::hint::black_box(pick_h.slice::<u32>(STEPS * TOPK * 4)[i * 32]);
				if let Some(u) = &up {
					if i > 0 {
						u.wait()?;
					}
					at += 1;
					u.submit_on(&[], &[(sem, at)])?;
				}
			}
			if let Some(u) = &up {
				u.wait()?;
			}
			v.push(t.elapsed().as_secs_f64());
		}
		let t = median(v);
		println!(
			"round trip to the host in every layer, {m} experts copied in each: {:>7.0} us a token, {:>5.1} us a layer more",
			t * 1e6,
			(t - base) * 1e6 / LAYERS as f64
		);
	}
	drop(jobs);
	drop(disp);
	vk.drop_timeline(sem);
	for p in [pr, pg, pd] {
		vk.drop_pipe(p);
	}
	for b in [w, rs, imp, bx, bl, pick, pick_h, h, y, scratch, loc] {
		vk.free(b);
	}
	Ok(())
}

/// The delta-net recurrence of one layer (32 heads of 128 x 128).
pub fn recur(vk: &Vk, o: &Opts) -> Res<()> {
	const H: usize = 32;
	const S: usize = 128;
	const N: usize = 4096;
	let mut r = Rng(0x0F0F_1E1E_2D2D_3C3C);
	let mut unit = |s: f32| {
		let mut v: Vec<f32> = (0..N * 16 * S).map(|_| r.sym(1.0)).collect();
		for c in v.chunks_exact_mut(S) {
			let f = s / c.iter().map(|x| x * x).sum::<f32>().sqrt();
			c.iter_mut().for_each(|x| *x *= f);
		}
		v
	};
	let (k, q) = (unit(1.0), unit(1.0 / (S as f32).sqrt()));
	let v: Vec<f32> = (0..N * H * S).map(|_| r.sym(1.0)).collect();
	// beta, decay
	let bg: Vec<[f32; 2]> = (0..N * H)
		.map(|_| [r.unit(), 1.0 - 0.1 * r.unit()])
		.collect();
	let (bk, bq, bv, bb) = (
		vk.upload(&k)?,
		vk.upload(&q)?,
		vk.upload(&v)?,
		vk.upload(&bg)?,
	);
	let bo = vk.buf((N * H * S * 4) as u64, Mem::Vram)?;
	// the first and the last head in f64
	let want = [0usize, H - 1].map(|h| {
		let mut st = vec![0f64; S * S];
		let mut out = vec![0f64; N * S];
		for t in 0..N {
			let kr = &k[(t * 16 + h / 2) * S..][..S];
			let qr = &q[(t * 16 + h / 2) * S..][..S];
			let [b, g] = bg[t * H + h].map(f64::from);
			for j in 0..S {
				let c = &mut st[j * S..][..S];
				let mut a = 0.0;
				for (c, k) in c.iter_mut().zip(kr) {
					*c *= g;
					a += *c * *k as f64;
				}
				let d = (v[(t * H + h) * S + j] as f64 - a) * b;
				let mut s = 0.0;
				for ((c, k), q) in c.iter_mut().zip(kr).zip(qr) {
					*c += *k as f64 * d;
					s += *c * *q as f64;
				}
				out[t * S + j] = s;
			}
		}
		(h, out)
	});
	for (cols, name, code) in [
		(4u32, "", spv!("recur4")),
		(8, "", spv!("recur8")),
		(32, "", spv!("recur32")),
		(4, " loading ahead", spv!("recur4a")),
	] {
		for sg in [1u32, 4] {
			let p = vk.pipe(code, &[32 * sg])?;
			for n in [1usize, 2, 8, 256, N] {
				let st = vk.upload(&vec![0f32; H * S * S])?;
				let d = [Disp {
					pipe: &p,
					bufs: vec![st, bk, bq, bv, bo, bb],
					push: vec![n as u32],
					grid: [(H * S) as u32 / (cols * sg), 1, 1],
					args: None,
				}];
				let one = vk.record(&d, 1, true)?;
				one.run()?;
				let y: Vec<f32> = vk.download(bo, N * H * S)?;
				let mut err = 0f64;
				for (h, w) in &want {
					let g: Vec<f32> = (0..n)
						.flat_map(|t| y[(t * H + h) * S..][..S].to_vec())
						.collect();
					err = err.max(rel(&g, &w[..n * S]));
				}
				drop(one);
				let reps = (20 * N / n).min(300);
				let job = vk.record(&d, reps, true)?;
				let (t, watts) = sustained(&job, o.secs)?;
				let t = t / reps as f64;
				println!(
					"{:>2} columns a subgroup{name}, sg{sg}, {n:>4} positions: {:>7.1} us, {:>6.2} us a token over 30 layers, {watts:.0} W, err {err:.1e}{}",
					cols,
					t * 1e6,
					t * 1e6 * 30.0 / n as f64,
					verdict(err, 1e-4)
				);
				drop(job);
				vk.free(st);
			}
			vk.drop_pipe(p);
		}
	}
	for b in [bk, bq, bv, bb, bo] {
		vk.free(b);
	}
	Ok(())
}

/// The complete blocks `[n][512]` the queries from position `p0` on keep.
fn selection(o: &Opts, p0: usize, n: usize) -> Res<Vec<u32>> {
	if let Some(d) = &o.refs {
		let f = d.join("deep").join("I23.u32");
		let b = std::fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?;
		let b = b
			.get(p0 * 2048..(p0 + n) * 2048)
			.ok_or("the text is too short")?;
		return Ok(b
			.chunks_exact(4)
			.map(|c| u32::from_le_bytes(c.try_into().unwrap()))
			.collect());
	}
	let mut r = Rng(0x7777_1234_8888_4321);
	let mut v = Vec::with_capacity(n * 512);
	let far: Vec<u32> = (0..4096)
		.map(|_| (r.next() % (p0 as u64 / 4 - 600)) as u32)
		.collect();
	for t in p0..p0 + n {
		let nb = (t as u32 + 1) / 4;
		let at = v.len();
		v.extend(nb - 160..nb);
		while v.len() < at + 512 {
			let b = far[(t / 16 * 64 + r.next() as usize % 1500) % 4096];
			if !v[at..].contains(&b) {
				v.push(b);
			}
		}
	}
	Ok(v)
}

/// Attention over the selected blocks: 16 heads, 2 key / value heads x 256.
pub fn attn(vk: &Vk, o: &Opts) -> Res<()> {
	const POS: usize = 32768;
	const QN: usize = 1024;
	let p0 = POS - QN;
	let mut r = Rng(0x2468_1357_9BDF_ACE0);
	let mut half = |n: usize, a: f32| -> Vec<u16> { (0..n).map(|_| to_f16(r.sym(a))).collect() };
	let (k, v) = (half(POS * 512, 1.7), half(POS * 512, 1.0));
	let q = half(QN * 4096, 1.7 / 8.0);
	let sel = selection(o, p0, QN)?;
	let ix: Vec<f32> = (0..256).map(|i| i as f32).collect();
	let (bk, bv, bq, bi) = (
		vk.upload(&k)?,
		vk.upload(&v)?,
		vk.upload(&q)?,
		vk.upload(&ix)?,
	);
	let (hk, hv) = (
		vk.buf((POS * 1024) as u64, Mem::HostWc)?,
		vk.buf((POS * 1024) as u64, Mem::HostWc)?,
	);
	hk.slice::<u16>(k.len()).copy_from_slice(&k);
	hv.slice::<u16>(v.len()).copy_from_slice(&v);
	let bo = vk.buf((QN * 4096 * 4) as u64, Mem::Vram)?;
	let bs4 = vk.buf((QN * 16 * 520 * 16) as u64, Mem::Vram)?;
	let p = vk.pipe(spv!("att"), &[])?;
	let p1 = [spv!("att1_0"), spv!("att1_1"), spv!("att1_2")]
		.map(|s| vk.pipe(s, &[]))
		.into_iter()
		.collect::<Res<Vec<_>>>()?;
	let exact = |y: usize, sel: &[u32]| -> Vec<f64> {
		let t = p0 + y;
		let mut keys: Vec<usize> = sel[y * 512..][..512]
			.iter()
			.filter(|&&b| b != u32::MAX)
			.flat_map(|&b| b as usize * 4..b as usize * 4 + 4)
			.collect();
		keys.extend((t + 1) / 4 * 4..=t);
		let mut out = Vec::new();
		for h in 0..16 {
			let g = h / 8;
			let qr = &q[(y * 16 + h) * 256..][..256];
			let s: Vec<f64> = keys
				.iter()
				.map(|&u| {
					qr.iter()
						.zip(&k[u * 512 + g * 256..][..256])
						.map(|(a, b)| from_f16(*a) as f64 * from_f16(*b) as f64)
						.sum()
				})
				.collect();
			let m = s.iter().copied().fold(f64::MIN, f64::max);
			let l: f64 = s.iter().map(|s| (s - m).exp()).sum();
			for j in 0..256 {
				let w = |u: usize| from_f16(v[u * 512 + g * 256 + j]) as f64;
				let sum: f64 = keys
					.iter()
					.zip(&s)
					.map(|(&u, s)| (s - m).exp() * w(u))
					.sum();
				out.push(sum / l);
			}
		}
		out
	};
	// (queries, blocks kept, keys and values in host memory, 1 = `att`, 3 =
	// `att1`)
	for (n, keep, host, steps) in [
		(1usize, 512usize, false, 1),
		(1, 512, false, 3),
		(4, 512, false, 3),
		(8, 512, false, 1),
		(8, 512, false, 3),
		(64, 512, false, 1),
		(64, 512, false, 3),
		(QN, 512, false, 1),
		(QN, 512, false, 3),
		(1, 16, false, 3),
		(1, 1, true, 3),
		(1, 16, true, 3),
		(1, 64, true, 3),
		(1, 512, true, 3),
	] {
		let mut s = sel.clone();
		for c in s.chunks_exact_mut(512) {
			c[keep..].fill(u32::MAX);
		}
		let bs = vk.upload(&s)?;
		let (kb, vb) = if host { (hk, hv) } else { (bk, bv) };
		// every step takes other queries, as other layers would
		let groups = (QN / n).min(32);
		let ds: Vec<Disp> = (0..groups)
			.flat_map(|i| {
				let y = i * (QN / groups);
				let d = |pipe, last, x| Disp {
					pipe,
					bufs: vec![kb, vb, bq, bs, bo, last],
					push: vec![(p0 + y) as u32, y as u32],
					grid: [x, n as u32, 1],
					args: None,
				};
				if steps == 1 {
					vec![d(&p, bi, 2)]
				} else {
					vec![d(&p1[0], bs4, 130), d(&p1[1], bs4, 16), d(&p1[2], bs4, 4)]
				}
			})
			.collect();
		let one = vk.record(&ds, 1, true)?;
		one.run()?;
		let got: Vec<f32> = vk.download(bo, QN * 4096)?;
		let last = (groups - 1) * (QN / groups) + n - 1;
		let err = [0, last]
			.into_iter()
			.map(|y| rel(&got[y * 4096..][..4096], &exact(y, &s)))
			.fold(0.0, f64::max);
		drop(one);
		let reps = if n == QN { 4 } else { 8 };
		let job = vk.record(&ds, reps, true)?;
		let (t, watts) = sustained(&job, o.secs)?;
		let t = t / (reps * groups) as f64;
		println!(
			"{n:>4} queries x {keep:>3} blocks, {steps} step(s), keys and values in {}: {:>7.1} us, {:>6.2} us a token over 10 layers, {:>4.0} GB/s, {watts:.0} W, err {err:.1e}{}",
			if host { "host memory" } else { "VRAM" },
			t * 1e6,
			t * 1e7 / n as f64,
			(n * keep * 4 * 2048) as f64 / t / GB,
			verdict(err, 5e-3)
		);
		drop((job, ds));
		vk.free(bs);
	}
	for p in p1.into_iter().chain([p]) {
		vk.drop_pipe(p);
	}
	for b in [bk, bv, bq, bi, hk, hv, bo, bs4] {
		vk.free(b);
	}
	Ok(())
}

/// The block indexer: scores of all blocks and the 512 best per query.
pub fn index(vk: &Vk, o: &Opts) -> Res<()> {
	let mut r = Rng(0x1111_2222_3333_4445);
	for (nb, qn) in [
		(8192usize, 8usize),
		(8192, 256),
		(65536, 8),
		(65536, 256),
		(262144, 8),
		(262144, 256),
	] {
		let mut codes =
			|n: usize| -> Vec<i8> { r.bytes(n).iter().map(|&b| (b as i8).max(-127)).collect() };
		let (k, q) = (codes(nb * 128), codes(qn * 512));
		let bs: Vec<f32> = (0..nb).map(|_| 0.5 + r.unit()).collect();
		// as the f16 the kernel reads
		let qs: Vec<f32> = (0..qn * 4)
			.map(|_| from_f16(to_f16(0.5 + r.unit())))
			.collect();
		let mut e = vec![0u16; qn * 4 * 8];
		for (i, s) in qs.iter().enumerate() {
			e[i * 8 + i / 4 % 8] = to_f16(*s);
		}
		let bufs = vec![
			vk.upload(&k)?,
			vk.upload(&bs)?,
			vk.upload(&q)?,
			vk.upload(&e)?,
			vk.buf((qn * nb * 2) as u64, Mem::Vram)?,
		];
		let sel = vk.buf((qn * 2048) as u64, Mem::Vram)?;
		let bt = if qn == 8 { 2 } else { 4 };
		let (ps, pt) = (
			vk.pipe(spv!("idx"), &[bt, 128])?,
			vk.pipe(spv!("topk"), &[])?,
		);
		// scores come for at least 8 queries; a decoded token selects for one
		let want = if qn == 8 { 1 } else { qn };
		let score = [Disp {
			pipe: &ps,
			bufs: bufs.clone(),
			push: vec![nb as u32],
			grid: [(nb / 256) as u32, qn as u32 / (4 * bt), 1],
			args: None,
		}];
		let top = [Disp {
			pipe: &pt,
			bufs: vec![bufs[4], sel],
			push: vec![nb as u32, (nb * 4) as u32, 0],
			grid: [want as u32, 1, 1],
			args: None,
		}];
		let steps: [&[Disp]; 2] = [&score, &top];
		let one = vk.record_steps(&steps, 1, true)?;
		one.run()?;
		let got: Vec<u32> = vk.download(sel, want * 512)?;
		let mut worst = 0f64;
		for y in [0, want - 1] {
			let score = |b: usize| -> f64 {
				let k = &k[b * 128..][..128];
				let sum: f64 = (0..4)
					.map(|h| {
						let q = &q[(y * 4 + h) * 128..][..128];
						let d: i32 = k.iter().zip(q).map(|(a, b)| *a as i32 * *b as i32).sum();
						d.max(0) as f64 * qs[y * 4 + h] as f64
					})
					.sum();
				sum * bs[b] as f64
			};
			let mut mine = vec![false; nb];
			for &b in &got[y * 512..][..512] {
				if b as usize >= nb || std::mem::replace(&mut mine[b as usize], true) {
					return Err(format!("query {y}: block {b} twice or outside"));
				}
			}
			// how far the worst chosen block is below the best one left out
			let (mut lo, mut hi) = (f64::MAX, 0f64);
			for (b, m) in mine.iter().enumerate() {
				if *m {
					lo = lo.min(score(b));
				} else {
					hi = hi.max(score(b));
				}
			}
			worst = worst.max(1.0 - lo / hi);
		}
		let split = parts(&one, 2, 60)?;
		drop(one);
		let reps = ((1e4 / (split[0] + split[1])) as usize).clamp(1, 200);
		let job = vk.record_steps(&steps, reps, false)?;
		let (t, watts) = sustained(&job, o.secs)?;
		let t = t / reps as f64;
		println!(
			"{:>7} positions, {want:>3} queries: {:>7.1} us (scores {:.1}, 512 best {:.1}), {:>6.2} us a token over 10 layers, scores {:.0} TMAC/s, {watts:.0} W, limit missed by {worst:.1e}{}",
			nb * 4,
			t * 1e6,
			split[0],
			split[1],
			t * 1e7 / want as f64,
			(nb * qn * 512) as f64 / split[0] / 1e6,
			verdict(worst, 3e-3)
		);
		drop((job, score, top));
		for b in bufs.into_iter().chain([sel]) {
			vk.free(b);
		}
		vk.drop_pipe(ps);
		vk.drop_pipe(pt);
	}
	Ok(())
}

/// The expert passes of 40 layers while the experts that are not in VRAM
/// pass through two sets of slots: the next layer's upload runs while a layer
/// computes.
pub fn swap(vk: &Vk, o: &Opts) -> Res<()> {
	const RUNS: usize = 12;
	let ex = Experts::new();
	for p in [512usize, 1024, 2048, 4096, 8192, 16384] {
		let route = routing(o, p)?;
		let pass = Pass::new(vk, route.clone(), false)?;
		// the least used experts swap
		let mut order: Vec<(usize, usize)> = (0..NE)
			.map(|e| (route.iter().filter(|&&r| r as usize == e).count(), e))
			.collect();
		order.sort_unstable();
		let mut base = 0.0;
		// about what 15.5 GiB leave out, then every expert
		for n in [0usize, NE * 27 / 100, NE] {
			// slots: the resident experts, then two sets for the others
			let first = NE - n;
			let mut slot = vec![0usize; NE];
			for (i, (_, e)) in order.iter().enumerate() {
				slot[*e] = if i < n { first + i } else { i - n };
			}
			let w = vk.buf(((NE + n) * EXP) as u64, Mem::Vram)?;
			let pages = Pages::new(n.max(1) * EXP)?;
			let mut resident = vec![0u8; first * EXP];
			for (e, &s) in slot.iter().enumerate() {
				let src = &ex.w[e * EXP..][..EXP];
				if s < first {
					resident[s * EXP..][..EXP].copy_from_slice(src);
				} else {
					// SAFETY: the pages hold n experts
					unsafe {
						let to = pages.ptr().add((s - first) * EXP);
						std::ptr::copy_nonoverlapping(src.as_ptr(), to, EXP);
					}
				}
			}
			let rs = vk.upload(&ex.rs)?;
			if first > 0 {
				let r = vk.upload(&resident)?;
				vk.run_copy(&[(r, w, vec![(0, 0, resident.len() as u64)])])?;
				vk.free(r);
			}
			let imp = vk.import(pages.ptr(), (n.max(1) * EXP) as u64)?;
			let set = |set: usize| {
				table(vk, NE, |e| {
					let s = slot[e];
					nth(w, s + if s >= first { set * n } else { 0 })
				})
			};
			let tables = [set(0)?, set(1)?];
			let steps = tables.map(|t| pass.steps(t, rs));
			let comp: Vec<Job> = (0..LAYERS)
				.map(|i| vk.record_steps(&refs(&steps[i % 2]), 1, false))
				.collect::<Res<_>>()?;
			let ups: Vec<Job> = (0..if n == 0 { 0 } else { LAYERS })
				.map(|i| {
					let to = first + i % 2 * n;
					let r = (0..n)
						.map(|e| ((e * EXP) as u64, ((to + e) * EXP) as u64, EXP as u64))
						.collect();
					vk.record_copy(&[(imp, w, r)])
				})
				.collect::<Res<_>>()?;
			let (cs, us) = (vk.timeline()?, vk.timeline()?);
			let (mut v, mut busy, mut up) = (Vec::new(), Vec::new(), Vec::new());
			let (mut e0, mut t0) = (quant::energy::now(), Instant::now());
			for run in 0..RUNS {
				if run == 2 {
					(e0, t0) = (quant::energy::now(), Instant::now());
				}
				let t = Instant::now();
				for i in 0..LAYERS {
					let l = (run * LAYERS + i) as u64;
					if let Some(u) = ups.get(i) {
						// the layer before last was the last to read these slots
						u.submit_on(&[(cs, l.saturating_sub(1))], &[(us, l + 1)])?;
						comp[i].submit_on(&[(us, l + 1)], &[(cs, l + 1)])?;
					} else {
						comp[i].submit()?;
					}
				}
				let sum = |j: &[Job]| j.iter().map(Job::wait).sum::<Res<f64>>();
				busy.push(sum(&comp)?);
				v.push(t.elapsed().as_secs_f64());
				up.push(sum(&ups)?);
			}
			let runs = (RUNS - 2) as f64;
			let joules = quant::energy::now().since(&e0).gpu.unwrap_or(0.0) / runs;
			let watts = joules * runs / t0.elapsed().as_secs_f64();
			let err = pass.check(&ex)?;
			let (t, up) = (median(v), median(up));
			if n == 0 {
				base = t;
			}
			println!(
				"{p:>6} tokens, {n:>3} of {NE} experts swapped a layer: {:>6.1} ms for {LAYERS} layers ({:>+6.1} %), compute {:>6.1}, upload {:>6.1} ms ({:.0} GB/s), {:>5.1} us a token, {joules:.1} J, {watts:.0} W, err {err:.1e}{}",
				t * 1e3,
				100.0 * (t / base - 1.0),
				median(busy) * 1e3,
				up * 1e3,
				(LAYERS * n * EXP) as f64 / up.max(1e-9) / GB,
				t * 1e6 / p as f64,
				verdict(err, ERR)
			);
			drop((comp, ups, steps));
			vk.drop_timeline(cs);
			vk.drop_timeline(us);
			for b in [w, rs, imp, tables[0], tables[1]] {
				vk.free(b);
			}
		}
	}
	Ok(())
}

/// Which experts of each layer are outside the `share` most used ones of the
/// calibration texts.
fn cold(o: &Opts, share: f64) -> Res<Vec<Vec<bool>>> {
	let d = o.refs.as_ref().ok_or("place needs --ref")?;
	let f = d.join("counts.u64");
	let b = std::fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?;
	let c: Vec<u64> = b
		.chunks_exact(8)
		.take(LAYERS * NE)
		.map(|c| u64::from_le_bytes(c.try_into().unwrap()))
		.collect();
	if c.len() < LAYERS * NE {
		return Err(format!("{}: too short", f.display()));
	}
	let mut i: Vec<usize> = (0..c.len()).collect();
	i.sort_by_key(|&i| std::cmp::Reverse(c[i]));
	let mut cold = vec![vec![false; NE]; LAYERS];
	for &i in &i[(share * c.len() as f64) as usize..] {
		cold[i / NE][i % NE] = true;
	}
	Ok(cold)
}

/// The expert passes of every layer on its own routing, with the least used
/// experts of the model read from host memory in place, and what filling the
/// card with the others costs.
pub fn place(vk: &Vk, o: &Opts) -> Res<()> {
	const RUNS: usize = 12;
	let ex = Experts::new();
	let (w, rs) = (vk.upload(&ex.w)?, vk.upload(&ex.rs)?);
	let pages = Pages::new(NE * EXP)?;
	// SAFETY: the pages hold the NE experts
	unsafe { std::ptr::copy_nonoverlapping(ex.w.as_ptr(), pages.ptr(), NE * EXP) };
	let imp = vk.import(pages.ptr(), (NE * EXP) as u64)?;
	let all_vram = table(vk, NE, |e| nth(w, e))?;
	for share in [0.65, 0.73, 0.8] {
		let cold = cold(o, share)?;
		let n: usize = cold.iter().flatten().filter(|&&c| c).count();
		println!(
			"{:.0} % of the experts in VRAM, {n} in host memory:",
			100.0 * share
		);
		for p in [512usize, 1024, 2048, 4096, 8192, 16384] {
			let (mut all, mut part, mut used, mut tiles, mut rows, mut err) =
				(0.0, 0.0, 0, 0, 0, 0f64);
			for (l, cold) in cold.iter().enumerate() {
				let route = layer_routing(o, p, l)?;
				rows += route.iter().filter(|&&e| cold[e as usize]).count();
				used += (0..NE)
					.filter(|&e| cold[e] && route.contains(&(e as u16)))
					.count();
				let pass = Pass::new(vk, route, false)?;
				let time = |s: Vec<Vec<Disp>>| -> Res<f64> {
					let j = vk.record_steps(&refs(&s), 1, false)?;
					Ok(median((0..RUNS).map(|_| j.run()).collect::<Res<Vec<_>>>()?))
				};
				all += time(pass.steps(all_vram, rs))?;
				let at = table(vk, NE, |e| nth(if cold[e] { imp } else { w }, e))?;
				part += time(pass.steps(at, rs))?;
				tiles += pass.tiles_of(cold)?;
				if l % 8 == 0 {
					err = err.max(pass.check(&ex)?);
				}
				vk.free(at);
			}
			println!(
				"{p:>6} tokens: all in VRAM {:>6.1} ms for {LAYERS} layers, in place {:>6.1} ms ({:>+5.1} us a token), {used} host experts used in {tiles} tiles, {:.1} % of the rows, err {err:.1e}{}",
				all * 1e3,
				part * 1e3,
				(part - all) * 1e6 / p as f64,
				100.0 * rows as f64 / (p * TOPK * LAYERS) as f64,
				verdict(err, ERR)
			);
		}
	}
	for b in [w, rs, imp, all_vram] {
		vk.free(b);
	}
	// 73 % of all experts, a submission a layer
	let len = (NE * 73 / 100 * EXP) as u64;
	let pages = Pages::new(LAYERS * len as usize)?;
	let mut bufs = Vec::new();
	for l in 0..LAYERS {
		// SAFETY: layer `l`'s part of the pages
		let from = vk.import(unsafe { pages.ptr().add(l * len as usize) }, len)?;
		bufs.push((from, vk.buf(len, Mem::Vram)?));
	}
	let jobs: Vec<Job> = bufs
		.iter()
		.map(|&(a, b)| vk.record_copy(&[(a, b, vec![(0, 0, len)])]))
		.collect::<Res<_>>()?;
	let mut v = Vec::new();
	for _ in 0..6 {
		let t = Instant::now();
		jobs.iter().try_for_each(Job::submit)?;
		jobs.iter().try_for_each(|j| j.wait().map(|_| ()))?;
		v.push(t.elapsed().as_secs_f64());
	}
	let (t, bytes) = (median(v), LAYERS as f64 * len as f64);
	println!(
		"filling {:.1} GiB of VRAM with experts: {:.0} ms, {:.0} GB/s",
		bytes / (1u64 << 30) as f64,
		t * 1e3,
		bytes / t / GB
	);
	drop(jobs);
	for (a, b) in bufs {
		vk.free(a);
		vk.free(b);
	}
	Ok(())
}

/// Batches of 40 expert passes whose command buffers are recorded again every
/// 12 batches, without and with `SIMULTANEOUS_USE` (`Device::simultaneous`): `S` marks a
/// batch at less than half the speed of the first.
pub fn rerecord(vk: &Vk, o: &Opts) -> Res<()> {
	const JOBS: usize = 40;
	let ex = Experts::new();
	let (w, rs) = (vk.upload(&ex.w)?, vk.upload(&ex.rs)?);
	let at = table(vk, NE, |e| nth(w, e))?;
	let a = Pass::new(vk, routing(o, 4096)?, false)?;
	let s = a.steps(at, rs);
	for (name, on) in [("plain", false), ("SIMULTANEOUS_USE", true)] {
		vk.simultaneous.store(on, Relaxed);
		let mut jobs: Vec<Job> = Vec::new();
		let (mut line, mut first) = (String::new(), 0.0);
		for k in 0..96 {
			if k % 12 == 0 {
				jobs = (0..JOBS)
					.map(|_| vk.record_steps(&refs(&s), 1, false))
					.collect::<Res<_>>()?;
			}
			jobs.iter().try_for_each(Job::submit)?;
			let t = jobs.iter().map(Job::wait).sum::<Res<f64>>()?;
			if k == 0 {
				first = t;
			}
			line.push(if t > 2.0 * first { 'S' } else { '.' });
		}
		println!("{name:>16}: {line}");
	}
	for b in [w, rs, at] {
		vk.free(b);
	}
	Ok(())
}
