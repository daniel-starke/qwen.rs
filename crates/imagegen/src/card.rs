//! Transformer layers on the discrete GPU, shared by the text encoders
//! ([`crate::cardte`]) and the transformers ([`crate::qimage::carddit`],
//! [`crate::h3::carddit`]): heads of 128 and a SwiGLU, the widths a [`Shape`].
//!
//! [`Layers`] holds the layers' weights in RAM, in pages the card has imported.
//! They pass through two slots in VRAM, a layer's uploaded while the layer before
//! computes, so a model keeps no VRAM between jobs and little during one. The
//! matrices are in the trellis code (`cardbuild::qwen4::trellis`, a row a
//! group, for activations transformed by Hadamard matrices, [`had`]) with 4 bits
//! a weight, or 8: a second code of what the first one leaves over. Or they are
//! f16 as the checkpoint has them: the reference, and what the build calibrates on.
//! For many positions a layer's codes are first decoded to f16 as a whole, in a buffer
//! that all layers share; for few the product decodes what it multiplies.
//!
//! Activations are f16 where a matrix multiplies them, the sums, the residual
//! and the norms f32.

use cardbuild::st::Checkpoint;
use offload::card::{Buf, Card, Disp, Job, Mem, Pages, Pipe, Timeline};
use std::path::Path;

/// Qwen-Image's widths of the residual and of the SwiGLU, and its heads.
pub const D: usize = 4096;
pub const F: usize = 12288;
pub const HEADS: usize = 32;
/// A head's row in the attention's buffers: 128 channels, the values' 1, padding.
pub const HP: usize = 144;
/// Positions a matrix kernel takes at once (or half as many).
pub const TILE: usize = 128;
/// From so many positions on a layer is decoded as a whole.
const MANY: usize = 512;
/// Blocks of 16 rows and of 16 positions of f16 weights and of codes that a subgroup
/// computes at once.
const FLAT: [usize; 2] = [2, 8];
const CODED: [usize; 2] = [4, 4];
/// Rows the attention writes past a segment's end.
pub const SLACK: usize = 16;
/// Positions whose matrix products are in VRAM at the same time (half as many for
/// a wide SwiGLU, [`Shape::chunk`]).
pub const CHUNK: usize = 4096;
/// Slots the weights pass through.
pub const SLOTS: usize = 2;
/// A layer's matrices: queries, keys and values fused, the attention's output,
/// gate and up fused, down.
pub const MATS: usize = 4;
pub const NAMES: [&str; MATS] = ["qkv", "o", "gu", "down"];

macro_rules! spv {
	($p:literal) => {
		include_bytes!(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/src/shaders/",
			$p,
			".spv"
		))
		.as_slice()
	};
}
pub(crate) use spv;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fmt {
	F16,
	Trellis,
}

pub fn push(a: &[u64], n: &[u32]) -> Vec<u32> {
	let mut v: Vec<u32> = a
		.iter()
		.flat_map(|&a| [a as u32, (a >> 32) as u32])
		.collect();
	v.extend(n);
	v
}

pub fn up(n: usize, m: usize) -> usize {
	n.div_ceil(m) * m
}

pub(crate) fn bytes<T: Copy>(v: &[T]) -> &[u8] {
	// SAFETY: plain values
	unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Buffers that are freed together.
pub struct Pool {
	pub card: Card,
	bufs: Vec<Buf>,
}

impl Pool {
	pub fn new(card: &Card) -> Pool {
		Pool {
			card: card.clone(),
			bufs: Vec::new(),
		}
	}

	pub fn get(&mut self, bytes: usize, m: Mem) -> Result<Buf, String> {
		let b = self.card.buf(bytes.max(16) as u64, m)?;
		self.bufs.push(b);
		Ok(b)
	}

	pub fn vram(&mut self, bytes: usize) -> Result<Buf, String> {
		self.get(bytes, Mem::Vram)
	}

	pub fn put<T: Copy>(&mut self, v: &[T]) -> Result<Buf, String> {
		let b = self.card.upload(v)?;
		self.bufs.push(b);
		Ok(b)
	}
}

impl Drop for Pool {
	fn drop(&mut self) {
		for b in self.bufs.drain(..) {
			self.card.free(b);
		}
	}
}

/// Write `v` to `to` from byte `at` on.
pub fn write(card: &Card, to: Buf, at: usize, v: &[f32]) -> Result<(), String> {
	if v.is_empty() {
		return Ok(());
	}
	let n = std::mem::size_of_val(v) as u64;
	let s = card.buf(n, Mem::HostWc)?;
	s.slice::<f32>(v.len()).copy_from_slice(v);
	let r = card.run_copy(&[(s, to, vec![(0, at as u64, n)])]);
	card.free(s);
	r.map(|_| ())
}

/// Read `n` values from `from`, byte `at` on.
pub fn read(card: &Card, from: Buf, at: usize, n: usize) -> Result<Vec<f32>, String> {
	let bytes = (n * 4) as u64;
	let s = card.buf(bytes.max(16), Mem::HostCached)?;
	let r = card.run_copy(&[(from, s, vec![(at as u64, 0, bytes)])]);
	let v = s.slice::<f32>(n).to_vec();
	card.free(s);
	r.map(|_| v)
}

/// What the layers of a model look like.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
	pub layers: usize,
	/// widths of the residual and of the SwiGLU
	pub d: usize,
	pub f: usize,
	/// heads of the queries and of the keys and values, 128 wide
	pub heads: usize,
	pub kv: usize,
	/// f32 values of its norms
	pub norms: usize,
	/// what the SwiGLU's hidden state is multiplied by before its product (and divided by
	/// after it), to stay within f16
	pub glu: f32,
}

/// The block of the Hadamard transform of `k` inputs: the largest power of 4 up to 4096
/// that divides it.
pub fn had(k: usize) -> usize {
	[4096, 1024, 256]
		.into_iter()
		.find(|b| k.is_multiple_of(*b))
		.expect("a width of a multiple of 256")
}

impl Shape {
	/// Width of the attention.
	pub fn inner(&self) -> usize {
		self.heads * 128
	}

	/// Rows of the fused queries, keys and values.
	pub fn qkv(&self) -> usize {
		(self.heads + 2 * self.kv) * 128
	}

	/// Rows and columns of the matrices.
	pub fn mats(&self) -> [(usize, usize); MATS] {
		let (d, f) = (self.d, self.f);
		[(self.qkv(), d), (d, self.inner()), (2 * f, d), (d, f)]
	}

	/// Positions whose products are in VRAM at the same time.
	pub fn chunk(&self) -> usize {
		// (the SwiGLU's f32 products of a chunk stay within 512 MiB)
		if 2 * self.f * 4 * CHUNK > 512 << 20 {
			CHUNK / 2
		} else {
			CHUNK
		}
	}

	/// The widths the products take.
	fn widths(&self) -> Vec<usize> {
		let mut k: Vec<usize> = self.mats().iter().map(|m| m.1).collect();
		k.sort();
		k.dedup();
		k
	}

	/// Where a layer's parts start: the matrices, their second codes if they have
	/// one (`two`), their scales, the norms, and its bytes.
	fn places(&self, f: Fmt, two: [bool; MATS]) -> Places {
		let mut at = 0;
		let mut take = |n: usize| {
			let a = at;
			at += n.next_multiple_of(256);
			a as u64
		};
		let w = self.mats().map(|(r, k)| {
			take(match f {
				Fmt::F16 => r * k * 2,
				Fmt::Trellis => r * k / 2,
			})
		});
		let m = self.mats();
		let w2 = std::array::from_fn(|i| if two[i] { take(m[i].0 * m[i].1 / 2) } else { 0 });
		let r2 = std::array::from_fn(|i| if two[i] { take(m[i].0 * 4) } else { 0 });
		let s = self.mats().map(|(r, _)| take(r * 4));
		let n = take(self.norms * 4);
		Places {
			w,
			w2,
			r2,
			s,
			n,
			size: at,
		}
	}
}

#[derive(Clone, Copy)]
struct Places {
	w: [u64; MATS],
	/// 0: none
	w2: [u64; MATS],
	/// the second code's scales, of the first one's
	r2: [u64; MATS],
	s: [u64; MATS],
	n: u64,
	size: usize,
}

/// A layer's weights to fill: each matrix' bytes and scales, the norms.
pub struct Host<'a> {
	pub w: [&'a mut [u8]; MATS],
	pub w2: [Option<&'a mut [u8]>; MATS],
	pub r2: [Option<&'a mut [f32]>; MATS],
	pub s: [&'a mut [f32]; MATS],
	pub n: &'a mut [f32],
}

/// The kernels for products of `k` inputs.
struct Wide {
	k: usize,
	/// f16 weights, one code, two codes
	mul: [Pipe; 3],
	dec: [Pipe; 2],
	had: Pipe,
	gram: Pipe,
	unit: Pipe,
}

pub struct Pipes {
	wide: Vec<Wide>,
	pub gate: Pipe,
	/// the residual of the MLP (by 1 / [`Shape::glu`])
	gate_mlp: Pipe,
	pub glu: Pipe,
	/// f32, f16 values
	bf: [Pipe; 2],
	/// SiLU, GELU, gates, as it is
	pub lin: [Pipe; 4],
}

/// Where the build collects the second moments of a layer's inputs.
#[derive(Clone, Copy)]
pub struct Tap {
	pub h: [Buf; MATS],
}

pub struct Layers {
	pub card: Card,
	pub shape: Shape,
	pub fmt: Fmt,
	pub p: Pipes,
	/// Round every matrix' input and result and the residual to bf16 (the gate's
	/// float noise; f16 weights only).
	pub bf16: bool,
	parts: Vec<(Pages, Buf, Places)>,
	/// layers computed, uploaded, and copied back, over all runs
	lines: [Timeline; 3],
	sent: u64,
}

/// Copies between buffers: `(from, to, [(from offset, to offset, bytes)])`.
pub type Copies = Vec<(Buf, Buf, Vec<(u64, u64, u64)>)>;

/// A layer in its slot.
#[derive(Clone, Copy)]
pub struct Here {
	pub l: usize,
	pub slot: usize,
	base: u64,
	/// the layer's f16 weights, if it is decoded
	flat: Option<u64>,
}

/// VRAM of a job for the weights.
#[derive(Clone, Copy)]
pub struct Slots {
	b: [Buf; SLOTS],
	flat: Option<Buf>,
}

impl Layers {
	/// `two(l)` says which matrices of layer `l` have a second code, then
	/// `fill(l, host)` writes its weights.
	pub fn new(
		card: &Card,
		shape: Shape,
		fmt: Fmt,
		two: impl Fn(usize) -> Result<[bool; MATS], String>,
		mut fill: impl FnMut(usize, Host) -> Result<(), String>,
	) -> Result<Layers, String> {
		let wide = |k: usize| {
			let kk = k as u32;
			let mul = |s: &[u8], t: [usize; 2]| card.pipe(s, &[kk, t[0] as u32, t[1] as u32]);
			Ok::<_, String>(Wide {
				k,
				mul: [
					mul(spv!("mul"), FLAT)?,
					mul(spv!("mul_tc"), CODED)?,
					mul(spv!("mul_tc2"), CODED)?,
				],
				dec: [
					card.pipe(spv!("dec"), &[kk])?,
					card.pipe(spv!("dec2"), &[kk])?,
				],
				had: card.pipe(spv!("had"), &[kk, had(k) as u32])?,
				gram: card.pipe(spv!("gram"), &[kk])?,
				unit: card.pipe(spv!("unit"), &[kk, shape.d as u32])?,
			})
		};
		let lin = |a: u32| card.pipe(spv!("lin"), &[a]);
		let p = Pipes {
			wide: shape
				.widths()
				.into_iter()
				.map(wide)
				.collect::<Result<_, _>>()?,
			gate: card.pipe(spv!("dit_gate"), &[shape.d as u32])?,
			gate_mlp: card.pipe(
				spv!("dit_gate"),
				&[shape.d as u32, (1.0 / shape.glu).to_bits()],
			)?,
			glu: card.pipe(spv!("dit_glu"), &[shape.f as u32, shape.glu.to_bits()])?,
			bf: [card.pipe(spv!("bf"), &[])?, card.pipe(spv!("bf_h"), &[])?],
			lin: [lin(1)?, lin(2)?, lin(3)?, lin(0)?],
		};
		let mut t = Layers {
			card: card.clone(),
			shape,
			fmt,
			p,
			bf16: false,
			parts: Vec::new(),
			lines: [card.timeline()?, card.timeline()?, card.timeline()?],
			sent: 0,
		};
		for l in 0..shape.layers {
			let at = shape.places(fmt, two(l)?);
			let mut pg = Pages::new(at.size)?;
			fill(l, t.host(&mut pg, at))?;
			let b = card.import(pg.ptr(), pg.bytes().len() as u64)?;
			t.parts.push((pg, b, at));
		}
		Ok(t)
	}

	/// The layers in the trellis code from a build's files `DIR/layer-NN`.
	/// `QWEN_IMAGE_ONE=NAME[:FROM-TO],..` leaves the second code of these matrices
	/// ([`NAMES`], `te.` or `dit.` before them) out, in all or some layers: to
	/// find what needs it.
	pub fn open(card: &Card, shape: Shape, dir: &Path) -> Result<Layers, String> {
		let one = std::env::var("QWEN_IMAGE_ONE").unwrap_or_default();
		let model = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
		let left_out = |l: usize, n: &str| {
			one.split(',').any(|o| {
				let (m, r) = o.split_once(':').unwrap_or((o, "0-999"));
				let (a, b) = r.split_once('-').unwrap_or((r, r));
				let (a, b) = (a.parse().unwrap_or(0), b.parse().unwrap_or(999));
				m == format!("{model}.{n}") && (a..=b).contains(&l)
			})
		};
		let two = |l| {
			let f = Checkpoint::open_file(&file(dir, l))?;
			Ok(NAMES.map(|n| f.has(&format!("{n}.2")) && !left_out(l, n)))
		};
		Self::new(card, shape, Fmt::Trellis, two, |l, h| {
			let f = Checkpoint::open_file(&file(dir, l))?;
			let get = |n: &str, to: &mut [u8]| {
				let have = f.shape(n)?.iter().product::<usize>();
				let size = if f.dtype(n)? == "U8" { 1 } else { 4 };
				if have * size != to.len() {
					return Err(format!(
						"{}: {n} is another model's",
						file(dir, l).display()
					));
				}
				f.read_into(n, to)
			};
			for (i, (w, s)) in h.w.into_iter().zip(h.s).enumerate() {
				get(NAMES[i], w)?;
				get(&format!("{}.scale", NAMES[i]), as_bytes(s))?;
			}
			for (n, (w, r)) in NAMES.iter().zip(h.w2.into_iter().zip(h.r2)) {
				if let (Some(w), Some(r)) = (w, r) {
					get(&format!("{n}.2"), w)?;
					get(&format!("{n}.scale2"), as_bytes(r))?;
				}
			}
			get("norms", as_bytes(h.n))
		})
	}

	fn host<'a>(&self, pg: &'a mut Pages, at: Places) -> Host<'a> {
		let p = pg.bytes_mut().as_mut_ptr();
		let m = self.shape.mats();
		// SAFETY: `places` gives every part bytes of its own, aligned to 256
		unsafe {
			let f =
				|o: u64, n: usize| std::slice::from_raw_parts_mut(p.add(o as usize) as *mut f32, n);
			Host {
				w: std::array::from_fn(|i| {
					let (r, k) = m[i];
					let n = match self.fmt {
						Fmt::F16 => r * k * 2,
						Fmt::Trellis => r * k / 2,
					};
					std::slice::from_raw_parts_mut(p.add(at.w[i] as usize), n)
				}),
				w2: std::array::from_fn(|i| {
					let n = m[i].0 * m[i].1 / 2;
					(at.w2[i] > 0)
						.then(|| std::slice::from_raw_parts_mut(p.add(at.w2[i] as usize), n))
				}),
				r2: std::array::from_fn(|i| (at.r2[i] > 0).then(|| f(at.r2[i], m[i].0))),
				s: std::array::from_fn(|i| f(at.s[i], m[i].0)),
				n: f(at.n, self.shape.norms),
			}
		}
	}

	/// Bytes of the weights in RAM.
	pub fn resident(&self) -> usize {
		self.parts.iter().map(|p| p.0.bytes().len()).sum()
	}

	/// The slots for a job over up to `rows` positions.
	pub fn slots(&self, p: &mut Pool, rows: usize) -> Result<Slots, String> {
		let n = self.parts.iter().map(|p| p.0.bytes().len()).max();
		let n = n.unwrap_or(0);
		let flat = match self.fmt == Fmt::Trellis && rows >= MANY {
			true => Some(p.vram(self.shape.places(Fmt::F16, [false; MATS]).size)?),
			false => None,
		};
		Ok(Slots {
			b: [p.vram(n)?, p.vram(n)?],
			flat,
		})
	}

	/// Run `layers`: each one's upload with the copies `bring`, its `steps`, then
	/// the copies `keep` back. `bring` and `keep` may use buffers of the layer's slot.
	pub fn run<'a>(
		&'a mut self,
		slots: &Slots,
		layers: std::ops::Range<usize>,
		bring: &dyn Fn(Here) -> Copies,
		steps: &dyn Fn(&'a Layers, Here) -> Vec<Disp<'a>>,
		keep: &dyn Fn(Here) -> Copies,
	) -> Result<(), String> {
		let n = layers.len() as u64;
		let base = self.sent;
		self.sent += n;
		let this: &'a Layers = self;
		let [comp, upl, back] = this.lines;
		let mut jobs: Vec<Job> = Vec::new();
		let mut kept = false;
		let send = || -> Result<(), String> {
			for (i, l) in layers.enumerate() {
				let (slot, i) = (i % SLOTS, i as u64);
				let here = Here {
					l,
					slot,
					base: slots.b[slot].addr,
					flat: slots.flat.map(|b| b.addr),
				};
				let part = this.parts[l].1;
				let mut c = vec![(part, slots.b[slot], vec![(0, 0, part.size)])];
				c.extend(bring(here));
				let k = keep(here);
				let mut s = Vec::new();
				this.decode(&mut s, here);
				s.extend(steps(this, here));
				let (c, j) = (this.card.record_copy(&c)?, this.card.record(&s, 1, true)?);
				let k = match k.is_empty() {
					true => None,
					false => Some(this.card.record_copy(&k)?),
				};
				// (a wait for a value no sent job signals would never end: what a
				// job waits for is sent before it)
				let mut w = Vec::new();
				if i >= SLOTS as u64 {
					// the last reader of this slot
					w.push((comp, base + i + 1 - SLOTS as u64));
					if kept {
						w.push((back, base + i + 1 - SLOTS as u64));
					}
				}
				c.submit_on(&w, &[(upl, base + i + 1)])?;
				jobs.push(c);
				j.submit_on(&[(upl, base + i + 1)], &[(comp, base + i + 1)])?;
				jobs.push(j);
				if let Some(k) = k {
					k.submit_on(&[(comp, base + i + 1)], &[(back, base + i + 1)])?;
					jobs.push(k);
					kept = true;
				}
			}
			Ok(())
		};
		let sent = send();
		// whatever was sent must end before anything it uses goes away
		let mut ended = Ok(());
		for j in &jobs {
			if let Err(e) = j.wait() {
				ended = Err(e);
			}
		}
		sent.and(ended)
	}

	/// The norms of the layer at `h`.
	pub fn norms(&self, h: Here) -> u64 {
		h.base + self.parts[h.l].2.n
	}

	/// The layer's codes to f16, if it is to be decoded.
	fn decode<'a>(&'a self, ds: &mut Vec<Disp<'a>>, h: Here) {
		let Some(to) = h.flat else { return };
		let (at, flat) = (
			&self.parts[h.l].2,
			self.shape.places(Fmt::F16, [false; MATS]),
		);
		for (m, (rows, k)) in self.shape.mats().into_iter().enumerate() {
			let two = at.w2[m] > 0;
			let a = [at.w[m], at.s[m]].map(|a| h.base + a);
			let b = [at.w2[m], at.r2[m]].map(|a| h.base + a);
			ds.push(Disp {
				pipe: &self.p.wide(k).dec[two as usize],
				bufs: vec![],
				push: push(&[a[0], a[1], to + flat.w[m], b[0], b[1]], &[]),
				grid: [k.div_ceil(2048) as u32, rows as u32, 1],
				args: None,
			});
		}
	}

	/// Matrix `m` of the layer at `h` times `n` activations at `x`, which are lost,
	/// to `y`. With `tap` the positions count by the residual's rows at its second
	/// part, or all the same.
	pub fn mul<'a>(
		&'a self,
		ds: &mut Vec<Disp<'a>>,
		h: Here,
		m: usize,
		x: u64,
		y: u64,
		n: usize,
		tap: Option<(&Tap, Option<u64>)>,
	) {
		let (rows, k) = self.shape.mats()[m];
		let wide = self.p.wide(k);
		let at = &self.parts[h.l].2;
		let two = at.w2[m] > 0;
		let had = Disp {
			pipe: &wide.had,
			bufs: vec![],
			push: push(&[x], &[]),
			grid: [(k / self::had(k)) as u32, n as u32, 1],
			args: None,
		};
		let flat = h.flat.map(|b| {
			let p = self.shape.places(Fmt::F16, [false; MATS]);
			b + p.w[m]
		});
		let coded = self.fmt == Fmt::Trellis && flat.is_none();
		let tile = if coded { CODED } else { FLAT };
		let mul = Disp {
			pipe: &wide.mul[if coded { 1 + two as usize } else { 0 }],
			bufs: vec![],
			push: [
				push(
					&[flat.unwrap_or(h.base + at.w[m]), h.base + at.s[m], x, y],
					&[rows as u32, 0],
				),
				push(&[h.base + at.w2[m], h.base + at.r2[m]], &[]),
			]
			.concat(),
			grid: [
				(rows / (64 * tile[0])) as u32,
				n.div_ceil(16 * tile[1]) as u32,
				1,
			],
			args: None,
		};
		if self.fmt == Fmt::Trellis {
			ds.extend([had, mul]);
			return;
		}
		if self.bf16 {
			ds.push(self.round(1, x, n, k));
			ds.push(mul);
			ds.push(self.round(0, y, n, rows));
			return;
		}
		ds.push(mul);
		if let Some((t, by)) = tap.filter(|_| n >= 16) {
			if let Some(r) = by {
				ds.push(self::rows(&wide.unit, &[x, r], &[], n));
			}
			ds.push(had);
			ds.push(Disp {
				pipe: &wide.gram,
				bufs: vec![],
				push: push(&[x, t.h[m].addr], &[(n / 16 * 16) as u32]),
				grid: [(k / 64) as u32, (k / 64) as u32, 1],
				args: None,
			});
		}
	}

	/// [`Layers::bf16`] for `[n][k]` f32 (0) or f16 (1) values at `x`.
	fn round(&self, half: usize, x: u64, n: usize, k: usize) -> Disp<'_> {
		rows(&self.p.bf[half], &[x], &[k as u32], n)
	}

	/// The residual `x` of rows `c .. c + n` plus `y` times the gates of their rows.
	#[allow(clippy::too_many_arguments)]
	fn add<'a>(
		&'a self,
		ds: &mut Vec<Disp<'a>>,
		x: u64,
		y: u64,
		gates: Gates,
		c: usize,
		n: usize,
		mlp: bool,
	) {
		let pipe = if mlp { &self.p.gate_mlp } else { &self.p.gate };
		let d = self.shape.d;
		for &(a, b, g) in gates {
			let (a, b) = (a.max(c), b.min(c + n));
			if a < b {
				let o = ((a - c) * d * 4) as u64;
				ds.push(rows(pipe, &[x + o, y + o, g], &[], b - a));
			}
		}
		if self.bf16 {
			ds.push(self.round(0, x, n, d));
		}
	}

	/// The SwiGLU with its residual: `n` rows normed by `norm` (`(dispatches, first row,
	/// rows, from, to)`, from rows of the residual to `hn`) and added to `x` times
	/// `gates`.
	#[allow(clippy::too_many_arguments)]
	pub fn mlp<'a>(
		&'a self,
		ds: &mut Vec<Disp<'a>>,
		h: Here,
		n: usize,
		w: &Work,
		gates: Gates,
		tap: Option<&Tap>,
		norm: &dyn Fn(&mut Vec<Disp<'a>>, usize, usize, u64, u64),
	) {
		let d = self.shape.d;
		for c in (0..n).step_by(w.chunk) {
			let r = w.chunk.min(n - c);
			let x = w.x.addr + (c * d * 4) as u64;
			norm(ds, c, r, x, w.hn.addr);
			self.mul(ds, h, 2, w.hn.addr, w.y.addr, r, tap.map(|t| (t, None)));
			ds.push(rows(&self.p.glu, &[w.y.addr, w.hh.addr], &[], up(r, TILE)));
			self.mul(ds, h, 3, w.hh.addr, w.y.addr, r, tap.map(|t| (t, Some(x))));
			self.add(ds, x, w.y.addr, gates, c, r, true);
		}
	}

	/// The attention's output matrix with its residual, over the rows `w.a`.
	#[allow(clippy::too_many_arguments)]
	pub fn out<'a>(
		&'a self,
		ds: &mut Vec<Disp<'a>>,
		h: Here,
		n: usize,
		w: &Work,
		gates: Gates,
		tap: Option<&Tap>,
	) {
		let (d, inner) = (self.shape.d, self.shape.inner());
		for c in (0..n).step_by(w.chunk) {
			let r = w.chunk.min(n - c);
			let a = w.a.addr + (c * inner * 2) as u64;
			let x = w.x.addr + (c * d * 4) as u64;
			self.mul(ds, h, 1, a, w.y.addr, r, tap.map(|t| (t, Some(x))));
			self.add(ds, x, w.y.addr, gates, c, r, false);
		}
	}
}

/// Rows `a .. b` and the address of their gate.
pub type Gates<'g> = &'g [(usize, usize, u64)];

impl Pipes {
	fn wide(&self, k: usize) -> &Wide {
		self.wide
			.iter()
			.find(|w| w.k == k)
			.expect("a width of the shape")
	}
}

impl Drop for Layers {
	fn drop(&mut self) {
		for (_, b, _) in &self.parts {
			self.card.free(*b);
		}
		for t in self.lines {
			self.card.drop_timeline(t);
		}
		let p = &self.p;
		for w in &p.wide {
			for p in w.mul.iter().chain(&w.dec).chain([&w.had, &w.gram, &w.unit]) {
				self.card.drop_pipe(*p);
			}
		}
		for p in (p.lin.iter())
			.chain(&p.bf)
			.chain([&p.gate, &p.gate_mlp, &p.glu])
		{
			self.card.drop_pipe(*p);
		}
	}
}

/// A layer's file in a build's directory.
pub fn file(dir: &Path, l: usize) -> std::path::PathBuf {
	dir.join(format!("layer-{l:02}.safetensors"))
}

fn as_bytes(v: &mut [f32]) -> &mut [u8] {
	// SAFETY: plain values
	unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, 4 * v.len()) }
}

/// A kernel that takes a row a workgroup.
pub fn rows<'a>(pipe: &'a Pipe, a: &[u64], n: &[u32], rows: usize) -> Disp<'a> {
	Disp {
		pipe,
		bufs: vec![],
		push: push(a, n),
		grid: [1, rows as u32, 1],
		args: None,
	}
}

/// `lin.glsl`: the matrix `[r][k]` at `w` times `n` rows at `x`, to `y`.
pub fn lin<'a>(pipe: &'a Pipe, w: u64, [r, k]: [usize; 2], x: u64, y: u64, n: usize) -> Disp<'a> {
	Disp {
		pipe,
		bufs: vec![],
		push: push(&[w, x, y], &[r as u32, k as u32]),
		grid: [r.div_ceil(256) as u32, n as u32, 1],
		args: None,
	}
}

/// The attention of rows `qoff .. qoff + nq` of the queries `q` (stride `qs`, `heads`)
/// over two ranges of keys and values: buffers' addresses, stride, rows.
#[allow(clippy::too_many_arguments)]
pub fn attention<'a>(
	pipe: &'a Pipe,
	heads: usize,
	(q, qs): (u64, usize),
	[qoff, nq]: [usize; 2],
	k0: (u64, u64, usize, usize),
	k1: (u64, u64, usize, usize),
	out: u64,
	causal: bool,
) -> Disp<'a> {
	Disp {
		pipe,
		bufs: vec![],
		push: push(
			&[q, k0.0, k0.1, k1.0, k1.1, out],
			&[
				qs as u32,
				qoff as u32,
				k0.2 as u32,
				k0.3 as u32,
				k1.2 as u32,
				k1.3 as u32,
				causal as u32,
			],
		),
		grid: [nq.div_ceil(16) as u32, heads as u32, 1],
		args: None,
	}
}

/// Work buffers for `rows` rows.
#[derive(Clone, Copy)]
pub struct Work {
	/// the rows' stride in `q`
	pub rows: usize,
	/// rows whose products are in VRAM at the same time
	pub chunk: usize,
	/// the residual, f32
	pub x: Buf,
	/// the attention's result, f16
	pub a: Buf,
	/// a chunk's normed rows f16, products f32, SwiGLU f16
	pub hn: Buf,
	pub y: Buf,
	pub hh: Buf,
	/// the queries, f16
	pub q: Buf,
}

impl Work {
	pub fn new(p: &mut Pool, s: &Shape, n: usize) -> Result<Work, String> {
		let rows = up(n, TILE) + SLACK;
		let chunk = s.chunk();
		let c = up(n, TILE).min(chunk);
		Ok(Work {
			rows,
			chunk,
			x: p.vram(rows * s.d * 4)?,
			a: p.vram(rows * s.inner() * 2)?,
			hn: p.vram(c * s.d * 2)?,
			y: p.vram(c * (2 * s.f).max(s.qkv()) * 4)?,
			hh: p.vram(c * s.f * 2)?,
			q: p.vram(s.heads * rows * HP * 2)?,
		})
	}
}

/// A part of a fused matrix: a tensor, or some of its rows.
#[derive(Clone, Debug)]
pub struct Part {
	pub name: String,
	pub rows: Option<(usize, usize)>,
}

impl From<String> for Part {
	fn from(name: String) -> Part {
		Part { name, rows: None }
	}
}

impl Part {
	pub fn read(&self, ck: &Checkpoint) -> Result<Vec<f32>, String> {
		match self.rows {
			Some((a, b)) => ck.rows(&self.name, a, b),
			None => ck.f32(&self.name),
		}
	}
}

/// The matrices of a layer from the checkpoint's tensors `names` (those of a
/// fused matrix one after the other) as f16.
pub fn fill_f16(ck: &Checkpoint, names: &[Vec<Part>; MATS], h: &mut Host) -> Result<(), String> {
	for (names, to) in names.iter().zip(&mut h.w) {
		let mut to = &mut to[..];
		for n in names {
			let v = n.read(ck)?;
			if to.len() < 2 * v.len() {
				return Err(format!("{n:?}: {} values are too many", v.len()));
			}
			let (a, rest) = to.split_at_mut(2 * v.len());
			// SAFETY: `host` aligns the matrices
			let a = unsafe { std::slice::from_raw_parts_mut(a.as_mut_ptr() as *mut u16, v.len()) };
			const PART: usize = 1 << 18;
			let p = a.as_mut_ptr() as usize;
			quant::par_for(v.len().div_ceil(PART), |i| {
				let r = i * PART..((i + 1) * PART).min(v.len());
				// SAFETY: every part is one task's
				let a = unsafe {
					std::slice::from_raw_parts_mut((p as *mut u16).add(r.start), r.len())
				};
				quant::f32_to_f16_slice(&v[r], a);
			});
			to = rest;
		}
		if !to.is_empty() {
			return Err(format!("{names:?}: {} bytes are missing", to.len()));
		}
	}
	Ok(())
}
