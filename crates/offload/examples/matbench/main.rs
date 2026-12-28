//! What the discrete GPU reaches on the work of a mixture of experts whose
//! weights are int4 (routed experts) and int8 (dense matrices): transfers
//! between RAM and VRAM, reads of VRAM, GEMM and GEMV forms, with energy.
//!
//!     cargo run --release -p offload --features vulkan --example matbench -- MODE...
//!
//!   shapes   the cooperative matrix shapes the driver lists
//!   peak     multiply-add ceilings without memory traffic
//!   xfer     transfer rates by block size, memory kind and direction
//!   vread    a shader's read bandwidth of VRAM and of host memory
//!   gemm     cooperative matrices against dp4a, int4 and int8 weights
//!   tune     every tile shape of the GEMM forms on one shape
//!   gemv     one to eight positions, f32 / f16 / int8 activations
//!   chain    the same GEMVs in small steps that wait for each other
//!   steady   one GEMM for `--secs`, second by second: other load on the card
//!   contend  uploads while the card computes, and what they cost it
//!
//! and Qwen4-35B-A3B's own work (`q4.rs`), with `--ref DIR` on the routing and
//! the selected blocks of its reference points:
//!
//!   expert   the routed experts of a prefill piece
//!   token    the routed experts of one decoded token, some in host memory
//!   recur    the delta-net recurrence
//!   attn     attention over the selected blocks
//!   index    the block indexer: scores and the 512 best
//!   swap     expert passes while the next layer's experts are uploaded
//!   place    expert passes whose rarely used experts stay in host memory, and
//!            filling VRAM with the others
//!   rerecord the driver's slow spells after command buffers are recorded again
//!
//! `--layer FILE` gives `expert` and `token` the experts of a quantized layer
//! (`cardbuild::qwen4::layer`) instead of random ones.
//!
//! and with `--gguf FILE` a ternary GGUF's matrices (`tern.rs`):
//!
//!   tern     its first layers' ternary GEMVs in several layouts, 1 to 8 positions
//!
//! and Muse-Glimmer-1.5-30B's (`nv.rs`):
//!
//!   nv       a layer's products and the output head in the trellis code and in NVFP4
//!
//! `--trellis` lets `expert` read the weights as a trellis code of the same size
//! (`trellis.glsl` of the engine).
//!
//! `--secs S` is the time per energy measurement (default 2). Every matrix
//! form is compared with f64 products of the same operands before it is
//! timed. Rates are from GPU timestamps; energy is the whole board's
//! (`quant::energy`), so it includes the idle power. The kernels are the
//! `.glsl` files beside this one (`build.sh`).

use std::time::Instant;

use offload::card::{Buf, Card as Vk, Disp, Job, Mem, Pages, Pipe};

type Res<T> = Result<T, String>;

macro_rules! spv {
	($n:literal) => {
		&include_bytes!(concat!($n, ".spv"))[..]
	};
}

mod nv;
mod q4;
mod tern;

const MB: f64 = 1e6;
const GB: f64 = 1e9;

struct Rng(u64);

impl Rng {
	fn next(&mut self) -> u64 {
		self.0 ^= self.0 << 13;
		self.0 ^= self.0 >> 7;
		self.0 ^= self.0 << 17;
		self.0
	}
	fn bytes(&mut self, n: usize) -> Vec<u8> {
		let mut v = vec![0u8; n];
		for c in v.chunks_mut(8) {
			let r = self.next().to_le_bytes();
			c.copy_from_slice(&r[..c.len()]);
		}
		v
	}
}

fn to_f16(x: f32) -> u16 {
	// normal range only, which is all the test data needs
	let b = x.to_bits();
	let (s, e, m) = (
		b >> 16 & 0x8000,
		(b >> 23 & 0xFF) as i32 - 112,
		b & 0x7F_FFFF,
	);
	if e <= 0 {
		return s as u16;
	}
	(s | (((e as u32) << 10 | m >> 13) + (m >> 12 & 1))) as u16
}

fn from_f16(h: u16) -> f32 {
	let (s, e, m) = (
		(h as u32 & 0x8000) << 16,
		h as u32 >> 10 & 31,
		h as u32 & 0x3FF,
	);
	if e == 0 {
		return f32::from_bits(s);
	}
	f32::from_bits(s | (e + 112) << 23 | m << 13)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Act {
	I8,
	F16,
	F32,
}

/// A grouped product: `experts` matrices [rows][k] on `tokens` rows of the
/// activation each.
#[derive(Clone, Copy)]
struct Shape {
	name: &'static str,
	rows: usize,
	k: usize,
	experts: usize,
	tokens: usize,
}

impl Shape {
	fn macs(&self) -> f64 {
		(self.rows * self.k * self.experts * self.tokens) as f64
	}
}

/// A shape's operands in VRAM and in host memory.
struct Data<'a> {
	vk: &'a Vk,
	sh: Shape,
	bits: usize,
	w: Vec<u8>,
	xi: Vec<i8>,
	xf: Vec<f32>,
	rs: Vec<f32>,
	ts: Vec<f32>,
	bw: Buf,
	brs: Buf,
	bts: Buf,
	bone: Buf,
	by: Buf,
	/// activation buffers by type and by the group of its even / odd split
	bx: Vec<((Act, usize), Buf)>,
	xrows: usize,
}

impl<'a> Data<'a> {
	fn new(vk: &'a Vk, sh: Shape, bits: usize) -> Res<Data<'a>> {
		let mut r = Rng(0x9E37_79B9_7F4A_7C15);
		let w = r.bytes(sh.rows * sh.k * sh.experts * bits / 8);
		let xrows = (sh.tokens * sh.experts).next_power_of_two().min(4096);
		let xi: Vec<i8> = r.bytes(xrows * sh.k).iter().map(|&b| b as i8).collect();
		let xf = xi
			.iter()
			.map(|&v| from_f16(to_f16(v as f32 * 0.0123)))
			.collect();
		let rs: Vec<f32> = (0..sh.rows * sh.experts)
			.map(|i| 1e-3 * (1.0 + (i % 97) as f32 / 97.0))
			.collect();
		let ts: Vec<f32> = (0..xrows)
			.map(|i| 0.01 * (1.0 + (i % 89) as f32 / 89.0))
			.collect();
		Ok(Data {
			bw: vk.upload(&w)?,
			brs: vk.upload(&rs)?,
			bts: vk.upload(&ts)?,
			bone: vk.upload(&vec![1f32; xrows])?,
			by: vk.buf((4 * sh.rows * sh.tokens * sh.experts) as u64, Mem::Vram)?,
			vk,
			sh,
			bits,
			w,
			xi,
			xf,
			rs,
			ts,
			bx: Vec::new(),
			xrows,
		})
	}

	/// The activation as `act`, every `grp` elements stored as the even,
	/// then the odd ones (`grp` 1: in order).
	fn x(&mut self, act: Act, grp: usize) -> Res<Buf> {
		if let Some((_, b)) = self.bx.iter().find(|(k, _)| *k == (act, grp)) {
			return Ok(*b);
		}
		let ix = |i: usize| {
			if grp == 1 {
				return i;
			}
			let (g, o) = (i / grp * grp, i % grp);
			g + if o < grp / 2 {
				2 * o
			} else {
				2 * (o - grp / 2) + 1
			}
		};
		let n = self.xi.len();
		let b = match act {
			Act::I8 => self
				.vk
				.upload(&(0..n).map(|i| self.xi[ix(i)]).collect::<Vec<_>>())?,
			Act::F16 => self
				.vk
				.upload(&(0..n).map(|i| to_f16(self.xf[ix(i)])).collect::<Vec<_>>())?,
			Act::F32 => self
				.vk
				.upload(&(0..n).map(|i| self.xf[ix(i)]).collect::<Vec<_>>())?,
		};
		self.bx.push(((act, grp), b));
		Ok(b)
	}

	fn bufs(&mut self, act: Act, grp: usize) -> Res<Vec<Buf>> {
		let x = self.x(act, grp)?;
		let ts = if act == Act::I8 { self.bts } else { self.bone };
		Ok(vec![self.bw, x, self.by, self.brs, ts])
	}

	/// One pass of `f` over the shape.
	fn disp<'p>(&mut self, p: &'p Pipe, f: &Form) -> Res<Disp<'p>> {
		Ok(Disp {
			pipe: p,
			bufs: self.bufs(f.act, f.grp)?,
			push: vec![self.sh.tokens as u32, self.xrows as u32 - 1],
			grid: [
				(self.sh.rows / f.tile.0) as u32,
				(self.sh.tokens / f.tile.1) as u32,
				self.sh.experts as u32,
			],
			args: None,
		})
	}

	/// The largest error of sampled outputs against f64 products, relative
	/// to the product of the operands' norms.
	fn check(&self, act: Act) -> Res<f64> {
		let s = &self.sh;
		let y: Vec<f32> = self.vk.download(self.by, s.rows * s.tokens * s.experts)?;
		let mut r = Rng(77);
		let mut worst = 0f64;
		for i in 0..400 {
			// the last row of the last expert's last token is always among them
			let o = if i == 0 {
				y.len() - 1
			} else {
				r.next() as usize % y.len()
			};
			let (row, t) = (o % s.rows, o / s.rows);
			let (e, xr) = (t / s.tokens, t % self.xrows);
			let (mut sum, mut nw, mut nx) = (0f64, 0f64, 0f64);
			for k in 0..s.k {
				let j = (e * s.rows + row) * s.k + k;
				let w = if self.bits == 8 {
					self.w[j] as i8 as f64
				} else {
					((((self.w[j / 2] >> (4 * (j % 2))) << 4) as i8) >> 4) as f64
				};
				let x = if act == Act::I8 {
					self.xi[xr * s.k + k] as f64 * self.ts[xr] as f64
				} else {
					self.xf[xr * s.k + k] as f64
				};
				sum += w * x;
				nw += w * w;
				nx += x * x;
			}
			let sc = self.rs[e * s.rows + row] as f64;
			worst = worst.max((y[o] as f64 - sum * sc).abs() / (sc * (nw * nx).sqrt()));
		}
		Ok(worst)
	}
}

impl Drop for Data<'_> {
	fn drop(&mut self) {
		for b in [self.bw, self.brs, self.bts, self.bone, self.by] {
			self.vk.free(b);
		}
		for (_, b) in &self.bx {
			self.vk.free(*b);
		}
	}
}

/// One way to compute a product.
struct Form {
	name: String,
	spv: &'static [u8],
	spec: Vec<u32>,
	act: Act,
	grp: usize,
	/// rows and tokens of a workgroup
	tile: (usize, usize),
}

/// Cooperative matrix form: `br` x `bt` blocks a subgroup, `n` tokens a
/// block, `sg` subgroups a workgroup.
fn cm(bits: usize, act: Act, k: usize, rows: usize, br: u32, bt: u32, n: u32, sg: u32) -> Form {
	let spv: &[u8] = match (bits, act) {
		(8, Act::I8) => spv!("cm_w8"),
		(8, _) => spv!("cm_w8f"),
		(_, Act::I8) => spv!("cm_w4"),
		_ => spv!("cm_w4f"),
	};
	Form {
		name: format!("coopmat {act:?} {br}x{bt}x{n} sg{sg}"),
		spv,
		spec: vec![k as u32, rows as u32, br, bt, n, 32 * sg],
		act,
		grp: if bits == 4 { 64 } else { 1 },
		tile: ((16 * br * sg) as usize, (n * bt) as usize),
	}
}

fn dp(bits: usize, k: usize, rows: usize, rt: u32) -> Form {
	Form {
		name: format!("dp4a I8 {rt}x{}", 32 / rt),
		spv: if bits == 8 {
			spv!("dp_w8")
		} else {
			spv!("dp_w4")
		},
		spec: vec![k as u32, rows as u32, rt, 32 / rt],
		act: Act::I8,
		grp: if bits == 4 { 64 } else { 1 },
		tile: (128, 64),
	}
}

fn mv(bits: usize, act: Act, k: usize, rows: usize, nr: u32, np: u32, sg: u32) -> Form {
	let spv: &[u8] = match (bits, act) {
		(8, Act::I8) => spv!("mv_w8d"),
		(8, Act::F16) => spv!("mv_w8h"),
		(8, Act::F32) => spv!("mv_w8"),
		(_, Act::I8) => spv!("mv_w4d"),
		(_, Act::F16) => spv!("mv_w4h"),
		(_, Act::F32) => spv!("mv_w4"),
	};
	Form {
		name: format!("gemv {act:?} nr{nr} sg{sg}"),
		spv,
		spec: vec![k as u32, rows as u32, nr, np, 32 * sg],
		act,
		grp: if bits == 4 { 32 } else { 1 },
		tile: ((nr * sg) as usize, np as usize),
	}
}

struct Rate {
	/// seconds of one pass over the shape
	secs: f64,
	watts: f64,
	err: f64,
}

/// The median GPU seconds of `job` on a warm card, and the board's mean
/// power over `secs`, taken between two updates of the energy counter. Says
/// so when the runs differ: something else used the card.
fn sustained(job: &Job, secs: f64) -> Res<(f64, f64)> {
	// the clocks rise within the first runs
	for _ in 0..4 {
		job.run()?;
	}
	let joules = || quant::energy::now().gpu.unwrap_or(0.0);
	let tick = |v: &mut Vec<f64>| -> Res<(f64, Instant)> {
		let (a, t) = (joules(), Instant::now());
		loop {
			v.push(job.run()?);
			let b = joules();
			if b != a || t.elapsed().as_secs_f64() > 1.0 {
				return Ok((b, Instant::now()));
			}
		}
	};
	let mut v = Vec::new();
	let (e0, t0) = tick(&mut v)?;
	while t0.elapsed().as_secs_f64() < secs {
		v.push(job.run()?);
	}
	let (e1, t1) = tick(&mut v)?;
	let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
	let t = median(v);
	if t > 1.1 * lo {
		println!("  unsteady: median {:.2} x the fastest run", t / lo);
	}
	Ok((t, (e1 - e0) / (t1 - t0).as_secs_f64()))
}

/// Check a form, then time it: the median pass of a warm card, and the
/// board's mean power over `secs` (0: no energy).
fn time(d: &mut Data, f: &Form, secs: f64) -> Res<Rate> {
	let vk = d.vk;
	if !d.sh.rows.is_multiple_of(f.tile.0) || !d.sh.tokens.is_multiple_of(f.tile.1) {
		return Err("tile does not divide the shape".into());
	}
	let p = vk.pipe(f.spv, &f.spec)?;
	let disp = [d.disp(&p, f)?];
	let one = vk.record(&disp, 1, false)?;
	one.run()?;
	let err = d.check(f.act)?;
	let t1 = one.run()?.max(1e-6);
	let reps = (0.02 / t1).ceil().min(20000.0) as usize;
	let job = vk.record(&disp, reps, false)?;
	let (t, watts) = sustained(&job, secs)?;
	drop((one, job));
	vk.drop_pipe(p);
	Ok(Rate {
		secs: t / reps as f64,
		watts,
		err,
	})
}

fn line(d: &mut Data, f: &Form, secs: f64) -> Option<f64> {
	let macs = d.sh.macs();
	let bytes = d.w.len() as f64;
	match time(d, f, secs) {
		Ok(r) => {
			println!(
				"  {:<26} {:>8.1} us  {:>6.2} TMAC/s  weights {:>5.0} GB/s  {:>4.0} W  {:>6.0} GMAC/J  err {:.1e}{}",
				f.name,
				r.secs * 1e6,
				macs / r.secs / 1e12,
				bytes / r.secs / GB,
				r.watts,
				macs / r.secs / r.watts.max(1.0) / 1e9,
				r.err,
				if r.err > 2e-3 { "  WRONG" } else { "" }
			);
			Some(macs / r.secs / 1e12)
		}
		Err(e) => {
			println!("  {:<26} {e}", f.name);
			None
		}
	}
}

fn head(sh: &Shape, bits: usize) {
	println!(
		"{} int{bits}: {} x [{}][{}], {} tokens each",
		sh.name, sh.experts, sh.rows, sh.k, sh.tokens
	);
}

const GU: Shape = Shape {
	name: "expert gate+up",
	rows: 1024,
	k: 2048,
	experts: 128,
	tokens: 128,
};
const DOWN: Shape = Shape {
	name: "expert down",
	rows: 2048,
	k: 512,
	experts: 256,
	tokens: 128,
};
const DENSE: Shape = Shape {
	name: "dense",
	rows: 2048,
	k: 2048,
	experts: 16,
	tokens: 2048,
};

/// Every tile shape of every form on one expert and one dense shape. 32
/// accumulators a subgroup (4 x 8 blocks) are left out on purpose: they do
/// not fit the registers, and the f16 form hung the card.
fn tune(vk: &Vk) -> Res<()> {
	for (sh, bits) in [(GU, 4), (DENSE, 8)] {
		head(&sh, bits);
		let mut d = Data::new(vk, sh, bits)?;
		let (k, r) = (sh.k, sh.rows);
		for act in [Act::I8, Act::F16] {
			for (br, bt) in [
				(1, 1),
				(2, 1),
				(1, 2),
				(2, 2),
				(4, 2),
				(2, 4),
				(4, 4),
				(8, 4),
				(2, 8),
			] {
				for sg in [1, 4, 8] {
					line(&mut d, &cm(bits, act, k, r, br, bt, 16, sg), 0.3);
				}
			}
		}
		for rt in [2, 4, 8] {
			line(&mut d, &dp(bits, k, r, rt), 0.3);
		}
	}
	Ok(())
}

fn gemm(vk: &Vk, secs: f64) -> Res<()> {
	let t = |s: Shape, tokens: usize| Shape { tokens, ..s };
	for (sh, bits) in [
		(t(GU, 16), 4),
		(t(GU, 64), 4),
		(GU, 4),
		(t(GU, 512), 4),
		(DOWN, 4),
		(DENSE, 8),
		(GU, 8),
	] {
		head(&sh, bits);
		let mut d = Data::new(vk, sh, bits)?;
		let bt = (sh.tokens / 16).min(4) as u32;
		for act in [Act::I8, Act::F16] {
			line(&mut d, &cm(bits, act, sh.k, sh.rows, 4, bt, 16, 4), secs);
		}
		line(&mut d, &dp(bits, sh.k, sh.rows, 2), secs);
	}
	Ok(())
}

fn gemv(vk: &Vk, secs: f64) -> Res<()> {
	for np in [1usize, 2, 4, 8] {
		for (sh, bits) in [(GU, 4), (DOWN, 4), (DENSE, 8)] {
			let sh = Shape {
				tokens: np,
				experts: if bits == 8 { 64 } else { sh.experts * 2 },
				..sh
			};
			head(&sh, bits);
			let mut d = Data::new(vk, sh, bits)?;
			for act in [Act::F32, Act::F16, Act::I8] {
				line(&mut d, &mv(bits, act, sh.k, sh.rows, 4, np as u32, 1), secs);
			}
			if np == 8 {
				for act in [Act::I8, Act::F16] {
					line(&mut d, &cm(bits, act, sh.k, sh.rows, 2, 1, 8, 4), secs);
				}
			}
		}
	}
	Ok(())
}

/// GEMVs as a decoded token runs them: every step reads 8 experts (or one
/// dense matrix) no earlier step read and waits for the one before.
fn chain(vk: &Vk, secs: f64) -> Res<()> {
	for (sh, bits, per) in [(GU, 4, 8), (DOWN, 4, 8), (DENSE, 8, 1)] {
		let sh = Shape {
			tokens: 1,
			experts: 64 * per,
			..sh
		};
		println!(
			"{} int{bits}: 64 dependent steps of {per} x [{}][{}]",
			sh.name, sh.rows, sh.k
		);
		let mut d = Data::new(vk, sh, bits)?;
		for act in [Act::F32, Act::F16, Act::I8] {
			let f = mv(bits, act, sh.k, sh.rows, 4, 1, 1);
			let p = vk.pipe(f.spv, &f.spec)?;
			let mut ds = Vec::new();
			for i in 0..64 {
				let mut x = d.disp(&p, &f)?;
				x.grid[2] = per as u32;
				x.push.push((i * per) as u32);
				ds.push(x);
			}
			let job = vk.record(&ds, 20, true)?;
			let (t, w) = sustained(&job, secs)?;
			let step = t / (64.0 * 20.0);
			println!(
				"  {:<26} {:>6.2} us a step  weights {:>4.0} GB/s  {w:>4.0} W",
				f.name,
				step * 1e6,
				d.w.len() as f64 / 64.0 / step / GB
			);
			drop((job, ds));
			vk.drop_pipe(p);
		}
	}
	Ok(())
}

/// Copies of `block` bytes, `count` a submission, at scattered places of
/// both buffers.
fn regions(block: u64, count: u64, from: u64, to: u64) -> Vec<(u64, u64, u64)> {
	let (a, b) = (from / block, to / block);
	(0..count)
		.map(|i| ((i * 7 % a) * block, (i * 5 % b) * block, block))
		.collect()
}

fn median(mut v: Vec<f64>) -> f64 {
	v.sort_by(f64::total_cmp);
	v[v.len() / 2]
}

/// Seconds of one submission of these copies: by the GPU's clock and by
/// the host's, submission and wait included.
fn copy_time(vk: &Vk, from: Buf, to: Buf, r: Vec<(u64, u64, u64)>) -> Res<(f64, f64)> {
	let bytes: u64 = r.iter().map(|x| x.2).sum();
	let j = vk.record_copy(&[(from, to, r)])?;
	let n = ((4e9 / bytes as f64) as usize).clamp(8, 400);
	for _ in 0..n / 4 + 2 {
		j.run()?;
	}
	let (mut g, mut h) = (Vec::new(), Vec::new());
	for _ in 0..n {
		let t = Instant::now();
		g.push(j.run()?);
		h.push(t.elapsed().as_secs_f64());
	}
	Ok((median(g), median(h)))
}

fn xfer(vk: &Vk, secs: f64) -> Res<()> {
	const SZ: u64 = 1 << 30;
	// one expert at int4: 3 x 512 x 2048 / 2 bytes
	const EXP: u64 = 1_572_864;
	let vram = vk.buf(SZ, Mem::Vram)?;
	let wc = vk.buf(SZ, Mem::HostWc)?;
	let cached = vk.buf(SZ, Mem::HostCached)?;
	let pages = Pages::new(SZ as usize)?;
	let imp = vk.import(pages.ptr(), SZ)?;
	println!("one block per submission, then a layer's worth of blocks; GB/s by the GPU's clock (host clock)");
	for (name, from, to) in [
		("up, write-combined", wc, vram),
		("up, cached", cached, vram),
		("up, own pages", imp, vram),
		("down, cached", vram, cached),
		("down, own pages", vram, imp),
	] {
		println!("{name}");
		for (block, count) in [
			(65536, 1),
			(EXP / 3, 1),
			(EXP, 1),
			(8 * EXP, 1),
			(64 * EXP, 1),
			(256 * EXP, 1),
			(65536, 4096),
			(EXP, 8),
			(EXP, 64),
			(EXP, 256),
		] {
			let r = regions(block, count, SZ, SZ);
			let n = (block * count) as f64;
			let (g, h) = copy_time(vk, from, to, r)?;
			println!(
				"  {count:>4} x {:>8.3} MB  {:>6.1} GB/s ({:>5.1})  {:>8.1} us",
				block as f64 / MB,
				n / g / GB,
				n / h / GB,
				h * 1e6
			);
		}
	}
	// the cores writing VRAM through the mapped window
	let bar = vk.buf(256 << 20, Mem::Bar)?;
	for block in [EXP as usize, 256 << 20] {
		let t = Instant::now();
		let n = ((2usize << 30) / block).max(4);
		for i in 0..n {
			let (a, b) = (
				(i * 7 * block) % (SZ as usize - block + 1),
				(i * block) % ((256 << 20) - block + 1),
			);
			unsafe { std::ptr::copy_nonoverlapping(pages.ptr().add(a), bar.ptr.add(b), block) };
		}
		println!(
			"one core writing mapped VRAM, {:.3} MB blocks: {:.1} GB/s",
			block as f64 / MB,
			(n * block) as f64 / t.elapsed().as_secs_f64() / GB
		);
	}
	let j = vk.record_copy(&[(imp, vram, regions(EXP, 256, SZ, SZ))])?;
	j.run()?;
	let (e0, t0, mut n) = (quant::energy::now(), Instant::now(), 0);
	while t0.elapsed().as_secs_f64() < secs {
		j.run()?;
		n += 1;
	}
	let (dt, e) = (t0.elapsed().as_secs_f64(), quant::energy::now().since(&e0));
	let gb = n as f64 * 256.0 * EXP as f64 / GB;
	println!(
		"sustained upload from own pages: {:.1} GB/s, card {:.0} W, package {:.0} W, {:.2} GB/J (card)",
		gb / dt,
		e.gpu.unwrap_or(0.0) / dt,
		e.pkg.unwrap_or(0.0) / dt,
		gb / e.gpu.unwrap_or(f64::NAN)
	);
	drop(j);
	for b in [vram, wc, cached, imp, bar] {
		vk.free(b);
	}
	Ok(())
}

/// The multiply-add ceilings, without memory traffic.
fn peak(vk: &Vk, secs: f64) -> Res<()> {
	const N: u32 = 1024;
	const GROUPS: u32 = 4096;
	let y = vk.upload(&vec![1u32; 1 << 20])?;
	for (name, spv, per_thread) in [
		// MACs of a loop step per thread
		("coopmat I8", spv!("peak_i8"), 32 * 16 * 16 * 32 / 32),
		("F16, F32 sums", spv!("peak_f16"), 32 * 16 * 16 * 16 / 32),
		("F16, F16 sums", spv!("peak_f16h"), 32 * 16 * 16 * 16 / 32),
		("dp4a", spv!("peak_dp"), 32 * 4),
	] {
		let p = vk.pipe(spv, &[])?;
		let d = [Disp {
			pipe: &p,
			bufs: vec![y],
			push: vec![N],
			grid: [GROUPS, 1, 1],
			args: None,
		}];
		let job = vk.record(&d, 4, false)?;
		let (t, w) = sustained(&job, secs)?;
		let macs = 4.0 * (128 * GROUPS * N) as f64 * per_thread as f64;
		println!("{name:<13} {:>6.1} TMAC/s  {w:.0} W", macs / t / 1e12);
		drop(job);
		vk.drop_pipe(p);
	}
	vk.free(y);
	Ok(())
}

/// One GEMM over and over: each second's fastest, median and slowest run.
fn steady(vk: &Vk, secs: f64) -> Res<()> {
	let mut d = Data::new(vk, DOWN, 4)?;
	let f = cm(4, Act::I8, DOWN.k, DOWN.rows, 2, 2, 16, 4);
	let p = vk.pipe(f.spv, &f.spec)?;
	let disp = [d.disp(&p, &f)?];
	let job = vk.record(&disp, 20, false)?;
	let t0 = Instant::now();
	while t0.elapsed().as_secs_f64() < secs {
		let (t, mut v) = (Instant::now(), Vec::new());
		while t.elapsed().as_secs_f64() < 1.0 {
			v.push(job.run()? * 1e3);
		}
		v.sort_by(f64::total_cmp);
		println!(
			"{:>6.1} s: {:>4} runs, {:>7.2} / {:>7.2} / {:>7.2} ms",
			t0.elapsed().as_secs_f64(),
			v.len(),
			v[0],
			v[v.len() / 2],
			v[v.len() - 1]
		);
	}
	drop(job);
	vk.drop_pipe(p);
	Ok(())
}

/// A dispatch that reads `bytes` of `b` once.
fn reader<'a>(p: &'a Pipe, b: Buf, y: Buf, bytes: u64) -> Disp<'a> {
	// 4096 groups of 4 KB per pass, 16 MB apart
	let n = bytes >> 24;
	Disp {
		pipe: p,
		bufs: vec![b, b, y],
		push: vec![n as u32, 1 << 20, 0],
		grid: [4096, 1, 1],
		args: None,
	}
}

fn vread(vk: &Vk, secs: f64) -> Res<()> {
	let p = vk.pipe(spv!("vread"), &[])?;
	let y = vk.buf(4096 * 32, Mem::Vram)?;
	for (kind, sizes) in [
		(Mem::Vram, &[16u64, 32, 64, 256, 1024, 4000][..]),
		(Mem::HostWc, &[1024][..]),
		(Mem::HostCached, &[1024][..]),
	] {
		for &mb in sizes {
			let bytes = (mb << 20) & !((1 << 24) - 1);
			let b = vk.buf(bytes, kind)?;
			let d = [reader(&p, b, y, bytes)];
			let job = vk.record(&d, (8192 / mb).clamp(1, 200) as usize, false)?;
			let reps = (8192 / mb).clamp(1, 200) as f64;
			let (t, w) = sustained(&job, secs)?;
			println!(
				"{kind:?} {mb:>5} MiB: {:>7.1} GB/s  {w:.0} W",
				bytes as f64 * reps / t / GB
			);
			drop(job);
			vk.free(b);
		}
	}
	// the process's own pages
	for mb in [128u64, 1024] {
		let bytes = mb << 20;
		let pages = Pages::new(bytes as usize)?;
		let b = vk.import(pages.ptr(), bytes)?;
		let d = [reader(&p, b, y, bytes)];
		let job = vk.record(&d, 8, false)?;
		let (t, w) = sustained(&job, secs)?;
		println!(
			"own pages {mb:>5} MiB: {:>7.1} GB/s  {w:.0} W",
			bytes as f64 * 8.0 / t / GB
		);
		drop(job);
		vk.free(b);
	}
	vk.free(y);
	vk.drop_pipe(p);
	Ok(())
}

/// Uploads of a layer's experts on the transfer queue while the compute
/// queue runs a kernel without pause, against each alone.
fn contend(vk: &Vk) -> Res<()> {
	const EXP: u64 = 1_572_864;
	const SZ: u64 = 512 * EXP;
	let pages = Pages::new(SZ as usize)?;
	let imp = vk.import(pages.ptr(), SZ)?;
	let vram = vk.buf(SZ, Mem::Vram)?;
	let big = vk.buf(2 << 30, Mem::Vram)?;
	let y = vk.buf(4096 * 32, Mem::Vram)?;
	let rp = vk.pipe(spv!("vread"), &[])?;
	let mut g = Data::new(vk, GU, 4)?;
	let mut v = Data::new(
		vk,
		Shape {
			tokens: 1,
			experts: 256,
			..GU
		},
		4,
	)?;
	let fg = cm(4, Act::F16, GU.k, GU.rows, 2, 2, 16, 4);
	let fi = cm(4, Act::I8, GU.k, GU.rows, 2, 2, 16, 4);
	let fv = mv(4, Act::F16, GU.k, GU.rows, 4, 1, 8);
	let (pg, pi, pv) = (
		vk.pipe(fg.spv, &fg.spec)?,
		vk.pipe(fi.spv, &fi.spec)?,
		vk.pipe(fv.spv, &fv.spec)?,
	);
	let up = vk.record_copy(&[(imp, vram, regions(EXP, 256, SZ, SZ))])?;
	for _ in 0..8 {
		up.run()?;
	}
	let alone = median((0..20).map(|_| up.run()).collect::<Res<Vec<_>>>()?);
	let gbs = |t: f64| 256.0 * EXP as f64 / t / GB;
	println!("upload alone: {:.1} GB/s", gbs(alone));
	for (name, d) in [
		("VRAM read", reader(&rp, big, y, 2 << 30)),
		("int4 GEMM, coopmat F16", g.disp(&pg, &fg)?),
		("int4 GEMM, coopmat I8", g.disp(&pi, &fi)?),
		("int4 GEMV, F16", v.disp(&pv, &fv)?),
	] {
		let d = [d];
		let t1 = {
			let one = vk.record(&d, 1, false)?;
			one.run()?;
			one.run()?
		};
		let reps = (0.1 / t1).ceil() as usize;
		// two jobs, so the queue never runs dry
		let jobs = [vk.record(&d, reps, false)?, vk.record(&d, reps, false)?];
		for _ in 0..4 {
			jobs[0].run()?;
		}
		let base = median((0..7).map(|_| jobs[0].run()).collect::<Res<Vec<_>>>()?);
		// compute in the foreground, uploads on a second thread until told
		// to stop
		let stop = std::sync::atomic::AtomicBool::new(false);
		let (ups, with) = std::thread::scope(|s| -> Res<(Vec<f64>, Vec<f64>)> {
			let h = s.spawn(|| {
				let mut v = Vec::new();
				while !stop.load(std::sync::atomic::Ordering::Relaxed) {
					match up.run() {
						Ok(t) => v.push(t),
						Err(e) => return Err(e),
					}
				}
				Ok(v)
			});
			let mut w = Vec::new();
			let r = (|| {
				jobs[0].submit()?;
				for i in 0..12 {
					jobs[(i + 1) % 2].submit()?;
					w.push(jobs[i % 2].wait()?);
				}
				jobs[0].wait()
			})();
			stop.store(true, std::sync::atomic::Ordering::Relaxed);
			let v = h.join().map_err(|_| "upload thread")??;
			r?;
			Ok((v, w))
		})?;
		println!(
			"{name:<24} slower by {:>5.1} %  upload {:>5.1} GB/s",
			100.0 * (median(with[2..].to_vec()) / base - 1.0),
			gbs(median(ups))
		);
	}
	drop(up);
	for p in [rp, pg, pi, pv] {
		vk.drop_pipe(p);
	}
	for b in [imp, vram, big, y] {
		vk.free(b);
	}
	Ok(())
}

fn main() -> Res<()> {
	let mut a: Vec<String> = std::env::args().skip(1).collect();
	let mut secs = 2.0;
	if let Some(i) = a.iter().position(|s| s == "--secs") {
		secs = a
			.get(i + 1)
			.and_then(|s| s.parse().ok())
			.ok_or("--secs needs a number")?;
		a.drain(i..i + 2);
	}
	let mut refs = None;
	if let Some(i) = a.iter().position(|s| s == "--ref") {
		refs = Some(a.get(i + 1).ok_or("--ref needs a directory")?.into());
		a.drain(i..i + 2);
	}
	let mut layer = None;
	if let Some(i) = a.iter().position(|s| s == "--layer") {
		layer = Some(a.get(i + 1).ok_or("--layer needs a file")?.into());
		a.drain(i..i + 2);
	}
	let mut gguf = None;
	if let Some(i) = a.iter().position(|s| s == "--gguf") {
		gguf = Some(std::path::PathBuf::from(
			a.get(i + 1).ok_or("--gguf needs a file")?,
		));
		a.drain(i..i + 2);
	}
	let trellis = a.iter().any(|s| s == "--trellis");
	a.retain(|s| s != "--trellis");
	let o = q4::Opts {
		secs,
		refs,
		layer,
		trellis,
	};
	if a.is_empty() {
		return Err("modes: shapes peak xfer vread gemm tune gemv chain steady contend expert token recur attn index swap place rerecord tern nv".into());
	}
	let vk = Vk::new(None)?;
	for m in a {
		println!("== {m}");
		match m.as_str() {
			"shapes" => {
				for (s, t, scope) in vk.cm_props() {
					println!("{s:?} {t:?} {scope:?}");
				}
				let x = vk.upload(&(0..256).map(|i| i as f32).collect::<Vec<_>>())?;
				let y = vk.buf(1024, Mem::Vram)?;
				let p = vk.pipe(spv!("cmmap"), &[])?;
				let d = [Disp {
					pipe: &p,
					bufs: vec![x, y],
					push: Vec::new(),
					grid: [1, 1, 1],
					args: None,
				}];
				vk.record(&d, 1, false)?.run()?;
				println!("f16 16 x 16, the elements of each lane (16 row + column):");
				for (l, e) in vk.download::<u32>(y, 256)?.chunks_exact(8).enumerate() {
					println!("  {l:>2}: {e:?}");
				}
				vk.drop_pipe(p);
				vk.free(x);
				vk.free(y);
				let lo = vk.upload(&(0..512).map(|i| i as u8).collect::<Vec<_>>())?;
				let hi = vk.upload(&(0..512).map(|i| (i >> 8) as u8).collect::<Vec<_>>())?;
				let y = vk.buf(32 * 24 * 4, Mem::Vram)?;
				let p = vk.pipe(spv!("cmmap8"), &[])?;
				let d = [Disp {
					pipe: &p,
					bufs: vec![lo, hi, y],
					push: Vec::new(),
					grid: [1, 1, 1],
					args: None,
				}];
				vk.record(&d, 1, false)?.run()?;
				println!("int8 A 16 x 32 (32 row + column), then B 32 x 8 (32 column + row), the elements of each lane:");
				for (l, e) in vk.download::<u32>(y, 32 * 24)?.chunks_exact(24).enumerate() {
					println!("  {l:>2}: {:?} {:?}", &e[..16], &e[16..]);
				}
				vk.drop_pipe(p);
				vk.free(lo);
				vk.free(hi);
				vk.free(y);
			}
			"peak" => peak(&vk, secs)?,
			"steady" => steady(&vk, secs)?,
			"xfer" => xfer(&vk, secs)?,
			"vread" => vread(&vk, secs)?,
			"gemm" => gemm(&vk, secs)?,
			"tune" => tune(&vk)?,
			"gemv" => gemv(&vk, secs)?,
			"chain" => chain(&vk, secs)?,
			"contend" => contend(&vk)?,
			"expert" => q4::expert(&vk, &o)?,
			"token" => q4::token(&vk, &o)?,
			"recur" => q4::recur(&vk, &o)?,
			"attn" => q4::attn(&vk, &o)?,
			"index" => q4::index(&vk, &o)?,
			"swap" => q4::swap(&vk, &o)?,
			"place" => q4::place(&vk, &o)?,
			"rerecord" => q4::rerecord(&vk, &o)?,
			"nv" => nv::nv(&vk, secs)?,
			"tern" => tern::tern(&vk, gguf.as_deref().ok_or("tern needs --gguf FILE")?, secs)?,
			_ => return Err(format!("unknown mode {m}")),
		}
	}
	Ok(())
}
