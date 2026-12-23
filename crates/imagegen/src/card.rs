//! Transformer layers on the discrete GPU, shared by the text encoders
//! ([`crate::cardte`]) and the transformers ([`crate::qimage::carddit`],
//! [`crate::h3::carddit`]): heads of 128 and a SwiGLU, the widths a [`Shape`].
//!
//! [`Layers`] holds the layers' weights in RAM, in pages the card has imported.
//! They pass through two slots in VRAM, a layer's uploaded while the layer before
//! computes, so a model keeps no VRAM between jobs and needs little during one; a job of many
//! passes keeps as many decoded layers there as fit ([`Layers::stay`]). The
//! matrices are in the trellis code (`cardbuild::qwen4::trellis`, a row a
//! group, for activations transformed by Hadamard matrices, [`had`]) with 4 bits
//! a weight, or 8: a second code of what the first one leaves over. Or they are
//! f16 as the checkpoint has them: the reference, and what the build calibrates on.
//! For many positions a layer's codes are first decoded as a whole, in a buffer that all
//! layers share; for few the product decodes what it multiplies.
//!
//! Activations are f16 where a matrix multiplies them, the sums, the residual
//! and the norms f32. A model that allows it ([`Shape::act8`]) has int8 activations and
//! decoded weights for many positions ([`Layers::mul8`]), and the results in f16.

use cardbuild::st::Checkpoint;
use offload::card::{Buf, Card, Disp, Job, Mem, Pages, Pipe, Timeline};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

/// Qwen-Image's widths of the residual and of the SwiGLU, and its heads.
pub const D: usize = 4096;
pub const F: usize = 12288;
pub const HEADS: usize = 32;
/// A head's row in the attention's buffers.
pub const HP: usize = 128;
/// Positions a matrix kernel takes at once (or half as many).
pub const TILE: usize = 128;
/// From so many positions on a layer is decoded as a whole.
const MANY: usize = 512;
/// Blocks of 16 rows and of 16 positions of f16 weights and of codes that a subgroup
/// computes at once.
const FLAT: [usize; 2] = [2, 8];
const CODED: [usize; 2] = [4, 4];
/// Tiles of positions that a run of workgroups takes of the same rows of decoded weights
/// (`mul_f.glsl`, `mul_i.glsl`): 2048 positions, whose activations and the rows fit the L2 cache.
const RUN: usize = 16;

/// The same for int8 rows of `k` elements: a whole chunk of [`CHUNK`] positions where its
/// activations fit there.
fn run8(k: usize) -> usize {
	if 2 * RUN * TILE * k <= 24 << 20 {
		2 * RUN
	} else {
		RUN
	}
}
/// Rows the attention writes past a segment's end.
pub const SLACK: usize = 16;
/// Positions whose matrix products are in VRAM at the same time (half as many for
/// a wide SwiGLU, [`Shape::chunk`]).
pub const CHUNK: usize = 4096;
/// Rows a kernel that takes a row a workgroup may have at once: whole tiles of [`TILE`] below the
/// 65535 workgroups the card allows in y.
pub const ROWS: usize = 65535 / TILE * TILE;
/// Layers read from their files at the same time.
const READERS: usize = 4;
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
	/// after it), to stay within f16; with [`Shape::act8`] also the attention's result
	pub glu: f32,
	/// the products of many positions take int8 activations and weights
	pub act8: bool,
}

/// The block of the Hadamard transform of `k` inputs: the largest power of 4 up to 4096
/// that divides it.
pub fn had(k: usize) -> usize {
	[4096, 1024, 256]
		.into_iter()
		.find(|b| k.is_multiple_of(*b))
		.expect("a width of a multiple of 256")
}

/// `pre.glsl`'s constants for rows of `k` elements: their scales times `f`, the residual's product
/// times `b`.
pub fn pre_spec(k: usize, f: f32, b: f32) -> [u32; 6] {
	let block = had(k);
	// (what fits into shared memory at once)
	let parts = (1..).find(|n| k.is_multiple_of(n * block) && k / n <= 7168);
	let part = k / parts.expect("a part of a block");
	let lanes = (part / 16).next_multiple_of(32);
	let [k, lb, nl, p] = [k, block.ilog2() as usize, lanes, part].map(|v| v as u32);
	[k, lb, nl, p, f.to_bits(), b.to_bits()]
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

	fn flat8(&self) -> Flat8 {
		let mut size = 0;
		let mut take = |n: usize| {
			let a = size;
			size += n.next_multiple_of(256);
			a as u64
		};
		let w = self.mats().map(|(r, k)| take(r * k));
		let s = self.mats().map(|(r, _)| take(r * 4));
		Flat8 { w, s, size }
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

	/// The parts of a layer in `pg`.
	fn host<'a>(&self, fmt: Fmt, pg: &'a mut Pages, at: Places) -> Host<'a> {
		let p = pg.bytes_mut().as_mut_ptr();
		let m = self.mats();
		// SAFETY: `places` gives every part bytes of its own, aligned to 256
		unsafe {
			let f =
				|o: u64, n: usize| std::slice::from_raw_parts_mut(p.add(o as usize) as *mut f32, n);
			Host {
				w: std::array::from_fn(|i| {
					let (r, k) = m[i];
					let n = match fmt {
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
				n: f(at.n, self.norms),
			}
		}
	}
}

/// Where the matrices decoded to int8 and their scales start, and the bytes of all.
struct Flat8 {
	w: [u64; MATS],
	s: [u64; MATS],
	size: usize,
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

/// The kernels of int8 products.
struct Int8 {
	/// one code, two codes; by the inputs' number
	dec: Vec<(usize, [Pipe; 2])>,
	/// the products of each matrix
	mul: [Pipe; MATS],
	/// the attention's result, the SwiGLU to int8
	pre: Pipe,
	glu: Pipe,
	gate: Pipe,
}

pub struct Pipes {
	wide: Vec<Wide>,
	int8: Option<Int8>,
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
	/// with `QWEN_CARD_SHARES`: the card's seconds and steps by what a step does; every step
	/// is timed by itself
	shares: Option<RefCell<BTreeMap<String, (f64, usize)>>>,
	/// the names there of a model's own kernels
	names: Vec<(Pipe, &'static str)>,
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
	/// the layer's decoded weights, f16 or int8, if it is decoded
	flat: Option<u64>,
	norms: u64,
}

/// VRAM of a job for the weights.
#[derive(Clone)]
pub struct Slots {
	b: [Buf; SLOTS],
	flat: Option<Buf>,
	/// the first layers' own buffers for the decoded weights and the norms, and whether they
	/// are there
	own: Arc<Vec<(Buf, AtomicBool)>>,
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
		let mut t = Self::kernels(card, shape, fmt)?;
		for l in 0..shape.layers {
			let at = shape.places(fmt, two(l)?);
			let mut pg = Pages::new(at.size)?;
			fill(l, shape.host(fmt, &mut pg, at))?;
			t.push(pg, at)?;
		}
		Ok(t)
	}

	/// The next layer's weights.
	fn push(&mut self, pg: Pages, at: Places) -> Result<(), String> {
		let b = self.card.import(pg.ptr(), pg.bytes().len() as u64)?;
		self.parts.push((pg, b, at));
		Ok(())
	}

	/// The kernels, without a layer yet.
	fn kernels(card: &Card, shape: Shape, fmt: Fmt) -> Result<Layers, String> {
		let wide = |k: usize| {
			let kk = k as u32;
			let mul = |s: &[u8], t: [usize; 2]| card.pipe(s, &[kk, t[0] as u32, t[1] as u32]);
			Ok::<_, String>(Wide {
				k,
				mul: [
					flat_pipe(card, k, fmt == Fmt::Trellis)?,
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
		let int8 = || {
			let dec = |k: usize| {
				let one = card.pipe(spv!("dec_i"), &[k as u32])?;
				Ok::<_, String>((k, [one, card.pipe(spv!("dec2_i"), &[k as u32])?]))
			};
			let mats = shape.mats();
			let mul = |m: usize| {
				let k = mats[m].1;
				let spec = [k, FLAT[0], FLAT[1], run8(k)].map(|v| v as u32);
				card.pipe(spv!("mul_i"), &spec)
			};
			let pre = |m: usize| pre_spec(mats[m].1, shape.glu, 1.0);
			let back = (1.0 / shape.glu).to_bits();
			Ok::<_, String>(Int8 {
				dec: shape
					.widths()
					.into_iter()
					.map(dec)
					.collect::<Result<_, _>>()?,
				mul: [mul(0)?, mul(1)?, mul(2)?, mul(3)?],
				pre: card.pipe(spv!("pre"), &pre(1)[..5])?,
				glu: card.pipe(spv!("pre_glu"), &pre(3)[..5])?,
				gate: card.pipe(spv!("dit_gate_h"), &[shape.d as u32, back])?,
			})
		};
		let lin = |a: u32| card.pipe(spv!("lin"), &[a]);
		let p = Pipes {
			int8: match fmt == Fmt::Trellis && shape.act8 {
				true => Some(int8()?),
				false => None,
			},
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
		Ok(Layers {
			card: card.clone(),
			shape,
			fmt,
			p,
			bf16: false,
			parts: Vec::new(),
			shares: std::env::var_os("QWEN_CARD_SHARES")
				.is_some_and(|v| v != "0")
				.then(Default::default),
			names: Vec::new(),
			lines: [card.timeline()?, card.timeline()?, card.timeline()?],
			sent: 0,
		})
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
		let read = |l: usize| -> Result<(Pages, Places), String> {
			let f = Checkpoint::open_file(&file(dir, l))?;
			let two = NAMES.map(|n| f.has(&format!("{n}.2")) && !left_out(l, n));
			let at = shape.places(Fmt::Trellis, two);
			let mut pg = Pages::new(at.size)?;
			let h = shape.host(Fmt::Trellis, &mut pg, at);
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
			get("norms", as_bytes(h.n))?;
			Ok((pg, at))
		};
		let mut t = Self::kernels(card, shape, Fmt::Trellis)?;
		// (one file at a time leaves a fast drive, or the system's cache, half idle)
		let next = AtomicUsize::new(0);
		let done: Vec<OnceLock<_>> = (0..shape.layers).map(|_| OnceLock::new()).collect();
		std::thread::scope(|s| {
			for _ in 0..READERS {
				s.spawn(|| loop {
					let l = next.fetch_add(1, Relaxed);
					let Some(to) = done.get(l) else { return };
					let r = read(l);
					if r.is_err() {
						next.store(shape.layers, Relaxed);
					}
					// (set once: `next` gives a layer to one reader)
					let _ = to.set(r);
				});
			}
		});
		let mut read: Vec<_> = done.into_iter().map(OnceLock::into_inner).collect();
		if let Some(Err(e)) = read.iter_mut().find_map(|r| r.take_if(|r| r.is_err())) {
			return Err(e);
		}
		for r in read {
			let (pg, at) = r.ok_or("a layer was not read")??;
			t.push(pg, at)?;
		}
		Ok(t)
	}

	/// Name the kernel `p` of the model for [`Layers::shares`].
	pub fn call(&mut self, p: &Pipe, name: &'static str) {
		self.names.push((*p, name));
	}

	/// What the dispatch `d` does.
	fn what(&self, d: &Disp) -> String {
		let mats = self.shape.mats();
		for w in &self.p.wide {
			if w.mul.contains(d.pipe) {
				let m = mats.iter().position(|m| *m == (d.push[8] as usize, w.k));
				return format!("product {}", m.map_or("?", |m| NAMES[m]));
			}
			if w.dec.contains(d.pipe) {
				return "decode".into();
			}
			if w.had == *d.pipe {
				return format!("hadamard {}", w.k);
			}
		}
		let p = &self.p;
		if let Some(p) = &p.int8 {
			if let Some(m) = p.mul.iter().position(|m| m == d.pipe) {
				return format!("product {}", NAMES[m]);
			}
			if p.dec.iter().any(|w| w.1.contains(d.pipe)) {
				return "decode".into();
			}
			let own = [(p.pre, "to int8"), (p.glu, "glu to int8"), (p.gate, "gate")];
			if let Some(n) = own.iter().find(|n| n.0 == *d.pipe) {
				return n.1.into();
			}
		}
		let own = [(p.gate, "gate"), (p.gate_mlp, "gate mlp"), (p.glu, "glu")];
		let mut all = own.iter().chain(&self.names);
		let n = all.find(|n| n.0 == *d.pipe).map_or("other", |n| n.1);
		n.into()
	}

	/// With `QWEN_CARD_SHARES`: the card's seconds and steps by what they do since the last
	/// call, the longest first.
	pub fn shares(&self) -> Vec<(String, f64, usize)> {
		let Some(s) = &self.shares else {
			return Vec::new();
		};
		let mut v: Vec<_> = s.take().into_iter().map(|(k, (t, n))| (k, t, n)).collect();
		v.sort_by(|a, b| b.1.total_cmp(&a.1));
		v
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
			true => Some(p.vram(self.decoded())?),
			false => None,
		};
		Ok(Slots {
			b: [p.vram(n)?, p.vram(n)?],
			flat,
			own: Arc::default(),
		})
	}

	/// Bytes of a layer's decoded weights.
	fn decoded(&self) -> usize {
		match self.p.int8 {
			Some(_) => self.shape.flat8().size,
			None => self.shape.places(Fmt::F16, [false; MATS]).size,
		}
	}

	/// Let the first layers' decoded weights stay in VRAM from their first pass on, as many as
	/// fit into what the process may take less `reserve` bytes: for a job of several passes, when
	/// all it needs otherwise is there.
	pub fn stay(&self, p: &mut Pool, s: &mut Slots, reserve: u64) -> Result<(), String> {
		if s.flat.is_none() {
			return Ok(());
		}
		let one = self.decoded() + self.shape.norms * 4;
		let fit = self.card.vram().left(reserve) / one as u64;
		let own = (0..self.shape.layers.min(fit as usize))
			.map(|_| Ok((p.vram(one)?, AtomicBool::new(false))))
			.collect::<Result<_, String>>()?;
		s.own = Arc::new(own);
		Ok(())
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
		// (a job of steps to time, what they do)
		let mut timed: Vec<(usize, Vec<String>)> = Vec::new();
		let mut kept = false;
		let send = || -> Result<(), String> {
			for (i, l) in layers.enumerate() {
				let (slot, i) = (i % SLOTS, i as u64);
				let own = slots.own.get(l);
				let there = own.is_some_and(|o| o.1.load(Relaxed));
				let (at, norms) = (slots.b[slot].addr, this.parts[l].2.n);
				let to_norms = this.decoded() as u64;
				let here = Here {
					l,
					slot,
					base: at,
					flat: own.map(|o| o.0).or(slots.flat).map(|b| b.addr),
					norms: own.map_or(at + norms, |o| o.0.addr + to_norms),
				};
				let part = this.parts[l].1;
				let mut c = bring(here);
				if !there {
					c.push((part, slots.b[slot], vec![(0, 0, part.size)]));
				}
				if let (Some(o), false) = (own, there) {
					let n = (this.shape.norms * 4) as u64;
					c.push((part, o.0, vec![(norms, to_norms, n)]));
				}
				let k = keep(here);
				let mut s = Vec::new();
				if !there {
					this.decode(&mut s, here);
				}
				s.extend(steps(this, here));
				if std::env::var_os("QWEN_LIST_STEPS").is_some() {
					for (i, d) in s.iter().enumerate() {
						let [x, y, z] = d.grid;
						eprintln!("STEP {i} {}@{x},{y},{z}", this.what(d));
					}
					eprintln!("STEP END");
				}
				let c = match c.is_empty() {
					true => None,
					false => Some(this.card.record_copy(&c)?),
				};
				let one: Vec<&[Disp]> = s.iter().map(std::slice::from_ref).collect();
				let j = this.card.record_steps(&one, 1, this.shares.is_some())?;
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
				let mut up = Vec::new();
				if let Some(c) = c {
					c.submit_on(&w, &[(upl, base + i + 1)])?;
					jobs.push(c);
					up.push((upl, base + i + 1));
				}
				j.submit_on(&up, &[(comp, base + i + 1)])?;
				if let Some(o) = own {
					o.1.store(true, Relaxed);
				}
				if this.shares.is_some() {
					timed.push((jobs.len(), s.iter().map(|d| this.what(d)).collect()));
				}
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
		if let (Some(sh), Ok(())) = (&this.shares, &ended) {
			let mut sh = sh.borrow_mut();
			for (j, what) in timed {
				for (k, t) in what.into_iter().zip(jobs[j].marks()?) {
					let e = sh.entry(k).or_default();
					*e = (e.0 + t, e.1 + 1);
				}
			}
		}
		sent.and(ended)
	}

	/// The norms of the layer at `h`.
	pub fn norms(&self, h: Here) -> u64 {
		h.norms
	}

	/// Whether the products of the layer at `h` are int8 ones, [`Layers::mul8`].
	pub fn int8(&self, h: Here) -> bool {
		self.p.int8.is_some() && h.flat.is_some()
	}

	/// Matrix `m` of the layer at `h` times `n` int8 activations at `x` with their scales `ts`
	/// (`pre.glsl`), to f16 results at `y`.
	#[allow(clippy::too_many_arguments)]
	pub fn mul8<'a>(
		&'a self,
		ds: &mut Vec<Disp<'a>>,
		h: Here,
		m: usize,
		(x, ts): (u64, u64),
		y: u64,
		n: usize,
	) {
		let (rows, k) = self.shape.mats()[m];
		let i8s = self.p.int8.as_ref().expect("int8 kernels");
		let at = self.shape.flat8();
		let flat = h.flat.expect("a decoded layer");
		ds.push(Disp {
			pipe: &i8s.mul[m],
			bufs: vec![],
			push: push(
				&[flat + at.w[m], flat + at.s[m], x, ts, y],
				&[rows as u32, n as u32],
			),
			grid: run_grid(rows, n, run8(k)),
			args: None,
		});
	}

	/// The rest of a layer with int8 products after its attention: the output matrix over the
	/// rows `w.a`, and the SwiGLU, each with its residual. `norm(dispatches, first row, rows,
	/// [x, y, o, ts])` adds the first one's result `y`, times its gates and 1 / [`Shape::glu`],
	/// to the residual `x` and gives the second one's int8 activations `o` and their scales `ts`; `gates` are the SwiGLU's.
	pub fn rest8<'a>(
		&'a self,
		ds: &mut Vec<Disp<'a>>,
		h: Here,
		n: usize,
		w: &Work,
		gates: Gates,
		norm: &dyn Fn(&mut Vec<Disp<'a>>, usize, usize, [u64; 4]),
	) {
		let i8s = self.p.int8.as_ref().expect("int8 kernels");
		let (d, inner) = (self.shape.d, self.shape.inner());
		for c in (0..n).step_by(w.chunk) {
			let r = w.chunk.min(n - c);
			let x = w.x.addr + (c * d * 4) as u64;
			let a = w.a.addr + (c * inner * 2) as u64;
			let (hn, y) = (w.int8(w.hn, inner.max(d)), w.y.addr);
			ds.push(rows(&i8s.pre, &[a, hn.0, hn.1], &[], r));
			self.mul8(ds, h, 1, hn, y, r);
			norm(ds, c, r, [x, y, hn.0, hn.1]);
			self.mul8(ds, h, 2, hn, y, r);
			let hh = w.int8(w.hh, self.shape.f);
			ds.push(rows(&i8s.glu, &[y, hh.0, hh.1], &[], r));
			self.mul8(ds, h, 3, hh, y, r);
			self.gated(ds, &i8s.gate, [x, y], 2, gates, c, r);
		}
	}

	/// The layer's codes to f16 or int8, if it is to be decoded.
	fn decode<'a>(&'a self, ds: &mut Vec<Disp<'a>>, h: Here) {
		let Some(to) = h.flat else { return };
		let (at, flat) = (
			&self.parts[h.l].2,
			self.shape.places(Fmt::F16, [false; MATS]),
		);
		let to8 = self.shape.flat8();
		for (m, (rows, k)) in self.shape.mats().into_iter().enumerate() {
			let two = at.w2[m] > 0;
			let a = [at.w[m], at.s[m]].map(|a| h.base + a);
			let b = [at.w2[m], at.r2[m]].map(|a| h.base + a);
			let wide8 = (self.p.int8.iter()).find_map(|p| p.dec.iter().find(|w| w.0 == k));
			let (pipe, to) = match wide8 {
				Some(w) => (&w.1[two as usize], [to + to8.w[m], to + to8.s[m]]),
				None => (&self.p.wide(k).dec[two as usize], [to + flat.w[m], 0]),
			};
			ds.push(Disp {
				pipe,
				bufs: vec![],
				push: push(&[a[0], a[1], to[0], b[0], b[1], to[1]], &[]),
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
		let mul = match coded {
			true => Disp {
				pipe: &wide.mul[1 + two as usize],
				bufs: vec![],
				push: [
					push(
						&[h.base + at.w[m], h.base + at.s[m], x, y],
						&[rows as u32, 0],
					),
					push(&[h.base + at.w2[m], h.base + at.r2[m]], &[]),
				]
				.concat(),
				grid: [
					(rows / (64 * CODED[0])) as u32,
					n.div_ceil(16 * CODED[1]) as u32,
					1,
				],
				args: None,
			},
			false => self::flat(
				&wide.mul[0],
				flat.unwrap_or(h.base + at.w[m]),
				rows,
				x,
				y,
				n,
			),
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
		self.gated(ds, pipe, [x, y], 4, gates, c, n);
		if self.bf16 {
			ds.push(self.round(0, x, n, self.shape.d));
		}
	}

	/// The gated residuals by `pipe` of rows `c .. c + n`, at `x` f32, `y` of `size` bytes a value.
	#[allow(clippy::too_many_arguments)]
	fn gated<'a>(
		&self,
		ds: &mut Vec<Disp<'a>>,
		pipe: &'a Pipe,
		[x, y]: [u64; 2],
		size: usize,
		gates: Gates,
		c: usize,
		n: usize,
	) {
		for &(a, b, g) in gates {
			let (a, b) = (a.max(c), b.min(c + n));
			if a < b {
				let o = (a - c) * self.shape.d;
				let at = [x + (o * 4) as u64, y + (o * size) as u64, g];
				ds.push(rows(pipe, &at, &[], b - a));
			}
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
		if let Some(p) = &p.int8 {
			let dec = p.dec.iter().flat_map(|w| w.1);
			for p in dec.chain(p.mul).chain([p.pre, p.glu, p.gate]) {
				self.card.drop_pipe(p);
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

/// The grid of `mul_f.glsl` and `mul_i.glsl` for runs of `run` tiles.
fn run_grid(rows: usize, n: usize, run: usize) -> [u32; 3] {
	let tiles = n.div_ceil(16 * FLAT[1]);
	[run.min(tiles), rows / (64 * FLAT[0]), tiles.div_ceil(run)].map(|v| v as u32)
}

/// `mul_f.glsl` for products of `k` inputs, `half`: partly summed in f16 (transformed
/// activations only).
pub fn flat_pipe(card: &Card, k: usize, half: bool) -> Result<Pipe, String> {
	let spec = [k, FLAT[0], FLAT[1], RUN, half as usize];
	card.pipe(spv!("mul_f"), &spec.map(|v| v as u32))
}

/// The f16 matrix at `w` of `rows` rows times `n` rows of activations at `x`, to `y`.
pub fn flat(pipe: &Pipe, w: u64, rows: usize, x: u64, y: u64, n: usize) -> Disp<'_> {
	Disp {
		pipe,
		bufs: vec![],
		push: push(&[w, 0, x, y], &[rows as u32, n as u32]),
		grid: run_grid(rows, n, RUN),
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

/// `dit_att.glsl` for many queries and for few.
pub struct Att([Pipe; 2]);

/// Blocks of 16 queries that a subgroup of its two forms takes, of 4 a workgroup.
const ATT: [usize; 2] = [2, 1];
/// Queries from which on the first one is faster.
const ATT_MANY: usize = 512;

impl Att {
	/// `g` heads of the queries share one of the keys; the results' rows are `a` wide; `int8`:
	/// queries and keys are.
	pub fn new(card: &Card, g: usize, a: usize, int8: bool) -> Result<Att, String> {
		let spv = if int8 {
			spv!("dit_att_i")
		} else {
			spv!("dit_att")
		};
		let form = |bq: usize| {
			// (32 keys a step for int8 ones, whose rows leave registers for that)
			let gk = if int8 && bq == ATT[0] { 2 } else { 1 };
			let spec = [bq, g, a, 128, gk].map(|v| v as u32);
			card.pipe(spv, &spec)
		};
		Ok(Att([form(ATT[0])?, form(ATT[1])?]))
	}

	pub fn pipes(&self) -> &[Pipe; 2] {
		&self.0
	}
}

/// The attention of rows `qoff .. qoff + nq` of the queries `q` (stride `qs`, `heads`)
/// over two ranges of keys and values: buffers' addresses, stride, rows.
#[allow(clippy::too_many_arguments)]
pub fn attention<'a>(
	att: &'a Att,
	heads: usize,
	(q, qs): (u64, usize),
	[qoff, nq]: [usize; 2],
	k0: (u64, u64, usize, usize),
	k1: (u64, u64, usize, usize),
	out: u64,
	causal: bool,
) -> Disp<'a> {
	let few = (nq < ATT_MANY) as usize;
	Disp {
		pipe: &att.0[few],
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
				nq as u32,
			],
		),
		grid: [nq.div_ceil(64 * ATT[few]) as u32, heads as u32, 1],
		args: None,
	}
}

/// Bytes of `rows` int8 rows of keys of `heads` heads and their scales.
pub fn keys8(heads: usize, rows: usize) -> usize {
	heads * rows * (HP + 4)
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
	/// Where a chunk's int8 rows of `k` elements and their scales go in `b`, a buffer for its
	/// f16 rows.
	pub fn int8(&self, b: Buf, k: usize) -> (u64, u64) {
		let c = up(self.rows - SLACK, TILE).min(self.chunk);
		(b.addr, b.addr + (c * k) as u64)
	}

	pub fn new(p: &mut Pool, s: &Shape, n: usize) -> Result<Work, String> {
		let rows = up(n, TILE) + SLACK;
		let chunk = s.chunk();
		let c = up(n, TILE).min(chunk);
		Ok(Work {
			rows,
			chunk,
			x: p.vram(rows * s.d * 4)?,
			a: p.vram(rows * s.inner() * 2)?,
			hn: p.vram(c * s.d.max(s.inner()) * 2)?,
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
