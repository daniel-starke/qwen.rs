//! The checkpoint in RAM, in 16 bits as the card's kernels take it, and in VRAM while a job runs.
//!
//! The matrices are BF16 in the checkpoint and f16 here, which keeps all of their digits; values below
//! 6e-5 lose some of theirs. Vectors are f32. A model may take some of its matrices in int8 ([`Item::eight`]).
//! All of it lies in one piece of memory, which goes to VRAM as it is.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Condvar, Mutex, PoisonError};

use cardbuild::st::Checkpoint;
use offload::card::{Buf, Card, Job, Mem, Pages};
use quant::ltime::span;

use crate::card::Pool;
use crate::config::*;

/// Where a tensor starts.
const ALIGN: usize = 256;
/// Values of a patch, filled up to what the products take ([`crate::card::Mul`]).
pub const PLEN_UP: usize = PLEN.next_multiple_of(64);
/// Rows and columns of a tile of a matrix, and columns of one in int8.
const TILE: usize = 16;
const TILE8: usize = 32;

/// A row of a tensor from the BF16 values of the checkpoint's ones, which lie one after the other.
pub type RowOf = fn(&[u8], usize, &mut [f32]);

/// How a tensor is made of the checkpoint's.
#[derive(Clone, Copy)]
pub enum Make {
	/// the rows of all of them, one after the other
	Rows,
	/// the patches' embedding: the two frames added up, the rows filled up to [`PLEN_UP`]
	Patch,
	/// the convolution over a token's patches, `[out][in][2][2]`, as a matrix `[out][2 2 in]`
	Shrink,
	/// the sums of each 4 elements of a row
	Sums,
	/// [`Make::Rows`], but each row in one piece
	Table,
	/// by a function, from so many values
	By(usize, RowOf),
	/// zeros
	Nothing,
}

/// A tensor of the engine's. One of two dimensions and more than a few rows is a matrix for the products.
pub struct Item {
	name: String,
	shape: Vec<usize>,
	from: Vec<String>,
	make: Make,
	/// in int8
	eight: bool,
	at: usize,
}

impl Item {
	/// `from`: the checkpoint's tensors that it is made of.
	pub fn new(name: String, shape: &[usize], make: Make, from: Vec<String>) -> Item {
		Item {
			name,
			shape: shape.to_vec(),
			from,
			make,
			eight: false,
			at: 0,
		}
	}

	/// A matrix in int8, each row with the scale that brings its largest element to 127: tiles of [`TILE`] rows and
	/// [`TILE8`] columns, each in one piece, those of [`TILE`] rows one after the other, then the scales f32.
	pub fn eight(name: String, shape: [usize; 2], make: Make, from: Vec<String>) -> Item {
		let mut i = Item::new(name, &shape, make, from);
		i.eight = true;
		i
	}

	fn len(&self) -> usize {
		self.shape.iter().product()
	}

	/// Whether it is a matrix for the products, in f16.
	fn half(&self) -> bool {
		self.shape.len() == 2 && self.shape[0] > 2 * HQ
	}

	fn bytes(&self) -> usize {
		match self.eight {
			true => self.len() + self.shape[0] * 4,
			false => self.len() * if self.half() { 2 } else { 4 },
		}
	}
}

/// All tensors, by the names that the engine has for them.
fn plan(c: &Config) -> Vec<Item> {
	let mut v: Vec<Item> = Vec::new();
	let mut add = |name: String, shape: &[usize], make: Make, from: Vec<String>| {
		v.push(Item::new(name, shape, make, from))
	};
	let vis = |s: &str| format!("model.visual.{s}");
	add(
		"patch".into(),
		&[E, PLEN_UP],
		Make::Patch,
		vec![vis("patch_embed.proj.weight")],
	);
	add(
		"patch.bias".into(),
		&[E],
		Make::Rows,
		vec![vis("patch_embed.proj.bias")],
	);
	for l in 0..c.blocks {
		let to = |s: &str| format!("blocks.{l}.{s}");
		let from = |s: &str| vis(&format!("blocks.{l}.{s}"));
		add(to("norm1"), &[E], Make::Rows, vec![from("norm1.weight")]);
		add(to("norm2"), &[E], Make::Rows, vec![from("norm2.weight")]);
		add(
			to("turned"),
			&[2, ED],
			Make::Rows,
			vec![from("attn.q_norm.weight"), from("attn.k_norm.weight")],
		);
		for (name, rows, k, parts) in [
			("qkv", 3 * EH * ED, E, &["attn.qkv"][..]),
			("out", E, EH * ED, &["attn.proj"]),
			("gu", 2 * EF, E, &["mlp.gate_proj", "mlp.up_proj"]),
			("down", E, EF, &["mlp.down_proj"]),
		] {
			let all = |s: &str| parts.iter().map(|p| from(&format!("{p}.{s}"))).collect();
			add(to(name), &[rows, k], Make::Rows, all("weight"));
			add(
				to(&format!("{name}.bias")),
				&[rows],
				Make::Rows,
				all("bias"),
			);
		}
	}
	let one = |s: &str| vec![vis(s)];
	add(
		"post".into(),
		&[E],
		Make::Rows,
		one("post_layernorm.weight"),
	);
	add(
		"shrink".into(),
		&[W, MERGE * MERGE * E],
		Make::Shrink,
		one("downsample.weight"),
	);
	add(
		"shrink.bias".into(),
		&[W],
		Make::Rows,
		one("downsample.bias"),
	);
	add(
		"merger".into(),
		&[W, W],
		Make::Rows,
		one("merger.proj.weight"),
	);
	add(
		"merger.norm".into(),
		&[2, W],
		Make::Rows,
		vec![
			vis("merger.post_projection_norm.weight"),
			vis("merger.post_projection_norm.bias"),
		],
	);
	add(
		"merger.gu".into(),
		&[2 * FF, W],
		Make::Rows,
		vec![vis("merger.gate_proj.weight"), vis("merger.up_proj.weight")],
	);
	add(
		"merger.down".into(),
		&[W, FF],
		Make::Rows,
		one("merger.down_proj.weight"),
	);
	let text = |s: &str| format!("model.language_model.{s}");
	for l in 0..c.layers + c.mtp as usize {
		let to = |s: &str| format!("layers.{l}.{s}");
		let from = |s: &str| text(&format!("layers.{l}.{s}.weight"));
		// before and behind the attention, before and behind the MLP
		for (name, s) in [
			("norm1", "input_layernorm"),
			("norm2", "post_self_attn_layernorm"),
			("norm3", "post_attention_layernorm"),
			("norm4", "post_mlp_layernorm"),
		] {
			add(to(name), &[W], Make::Rows, vec![from(s)]);
		}
		let qkv = ["q_proj", "k_proj", "v_proj"].map(|p| from(&format!("self_attn.{p}")));
		let rows = (HQ + 2 * HKV) * DA;
		add(to("qkv"), &[rows, W], Make::Rows, qkv.to_vec());
		let one = |s: &str| vec![from(s)];
		add(
			to("out"),
			&[W, HQ * DA],
			Make::Rows,
			one("self_attn.o_proj"),
		);
		add(to("gu"), &[2 * FF, W], Make::Rows, one("mlp.gate_up_proj"));
		add(to("down"), &[W, FF], Make::Rows, one("mlp.down_proj"));
	}
	add("norm".into(), &[W], Make::Rows, vec![text("norm.weight")]);
	add(
		"head".into(),
		&[VOCAB, W],
		Make::Rows,
		vec!["lm_head.weight".into()],
	);
	if c.mtp {
		// (its embeddings and its head are the model's own)
		let from = |s: &str| vec![text(&format!("layers.{}.{s}.weight", c.layers))];
		add("mtp.token".into(), &[W], Make::Rows, from("enorm"));
		add("mtp.state".into(), &[W], Make::Rows, from("hnorm"));
		let head = vec!["lm_head.weight".into()];
		add("mtp.guess".into(), &[VOCAB, W / 4], Make::Sums, head);
		add("mtp.join".into(), &[W, 2 * W], Make::Rows, from("eh_proj"));
		add(
			"mtp.norm".into(),
			&[W],
			Make::Rows,
			from("shared_head.norm"),
		);
	}
	let table = text("embed_tokens.weight");
	add("table".into(), &[VOCAB, W], Make::Table, vec![table]);
	// the bias of matrices without one
	add("zeros".into(), &[VOCAB], Make::Nothing, Vec::new());
	v
}

/// Give each its place; the bytes of all.
fn place(all: &mut [Item]) -> usize {
	let mut at = 0;
	for i in all {
		i.at = at;
		at += i.bytes().next_multiple_of(ALIGN);
	}
	at
}

/// A tensor's bytes and shape.
type Places = HashMap<String, (Range<u64>, Vec<usize>)>;

/// Tensors in RAM, as they go to VRAM.
pub struct Stored {
	places: Places,
	pages: Pages,
	bytes: u64,
}

/// The checkpoint in RAM.
pub struct Weights {
	pub cfg: Config,
	pub all: Stored,
}

/// Threads that read the checkpoint. (A drive that turns is as fast with several as with one.)
const READERS: usize = 8;

/// What a thread writes: a part of its own.
struct To(*mut u8);
// SAFETY: as `fill` uses it
unsafe impl Sync for To {}

/// Value `i` of BF16 bytes.
pub fn value(raw: &[u8], i: usize) -> f32 {
	f32::from_bits((u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as u32) << 16)
}

impl Item {
	/// Row `r` of a matrix, from the values of the checkpoint's tensors.
	fn row(&self, raw: &[u8], r: usize, to: &mut [f32]) {
		let k = to.len();
		match self.make {
			Make::Rows | Make::Table | Make::Nothing => {
				quant::bf16_to_f32_slice(&raw[2 * r * k..][..2 * k], to);
			}
			Make::Patch => {
				// `[out][3][2][PATCH][PATCH]`
				let n = PATCH * PATCH;
				to.fill(0.0);
				for (i, v) in to[..PLEN].iter_mut().enumerate() {
					let at = (r * 6 + i / n * 2) * n + i % n;
					*v = value(raw, at) + value(raw, at + n);
				}
			}
			Make::Sums => {
				let of = |i: usize| (0..4).map(|c| value(raw, (r * k + i) * 4 + c)).sum();
				(0..k).for_each(|i| to[i] = of(i));
			}
			Make::By(_, f) => f(raw, r, to),
			Make::Shrink => {
				let n = MERGE * MERGE;
				for (i, v) in to.iter_mut().enumerate() {
					*v = value(raw, (r * E + i % E) * n + i / E);
				}
			}
		}
	}

	/// The bytes of the checkpoint's tensors that it is made of, to `raw`.
	fn raw(&self, ck: &Checkpoint, raw: &mut Vec<u8>) -> Result<(), String> {
		raw.clear();
		for n in &self.from {
			if ck.dtype(n)? != "BF16" {
				return Err(format!("{n}: {} is not BF16", ck.dtype(n)?));
			}
			ck.append(n, raw)?;
		}
		let want = match self.make {
			Make::Patch => 2 * E * PLEN,
			Make::Sums => 4 * self.len(),
			Make::By(n, _) => n,
			_ => self.len(),
		};
		if raw.len() != 2 * want {
			let have = raw.len() / 2;
			return Err(format!("{:?}: {have} values, not {want}", self.from));
		}
		Ok(())
	}

	/// The checkpoint's values as the kernels read them: a vector as f32, a matrix as f16 in tiles of
	/// [`TILE`] x [`TILE`], each in one piece, those of [`TILE`] rows one after the other.
	fn convert(&self, raw: &[u8], to: &mut [u8]) {
		assert_eq!(to.len(), self.bytes());
		let k = self.shape.last().copied().unwrap_or(1);
		let mut row = vec![0f32; k];
		if self.eight {
			let (tiles, scales) = to.split_at_mut(self.len());
			let mut one = vec![0i8; k];
			for (r, scale) in scales.chunks_exact_mut(4).enumerate() {
				self.row(raw, r, &mut row);
				scale.copy_from_slice(&quant::f32_to_i8_row(&row, &mut one).to_le_bytes());
				let block = &mut tiles[r / TILE * TILE * k..][..TILE * k];
				let to = block.chunks_exact_mut(TILE * TILE8);
				for (from, to) in one.chunks_exact(TILE8).zip(to) {
					for (v, to) in from.iter().zip(&mut to[r % TILE * TILE8..]) {
						*to = *v as u8;
					}
				}
			}
			return;
		}
		if !self.half() {
			for (r, to) in to.chunks_exact_mut(4 * k).enumerate() {
				self.row(raw, r, &mut row);
				for (v, to) in row.iter().zip(to.chunks_exact_mut(4)) {
					to.copy_from_slice(&v.to_le_bytes());
				}
			}
			return;
		}
		// SAFETY: any two bytes are a value, and a tensor starts at a multiple of `ALIGN`
		let (_, to, _) = unsafe { to.align_to_mut::<u16>() };
		for (b, to) in to.chunks_exact_mut(TILE * k).enumerate() {
			for r in 0..TILE {
				self.row(raw, b * TILE + r, &mut row);
				if matches!(self.make, Make::Table) {
					quant::f32_to_f16_slice(&row, &mut to[r * k..][..k]);
					continue;
				}
				let tiles = to.chunks_exact_mut(TILE * TILE);
				for (from, to) in row.chunks_exact(TILE).zip(tiles) {
					quant::f32_to_f16_slice(from, &mut to[r * TILE..][..TILE]);
				}
			}
		}
	}
}

impl Weights {
	/// Read the checkpoint of the directory `dir`; `step(i, n)` comes before part `i` of `n`.
	pub fn read(dir: &Path, step: &mut dyn FnMut(usize, usize)) -> Result<Weights, String> {
		let _s = span(|| "ocr: checkpoint".into());
		let cfg = Config::read(dir)?;
		let all = Stored::read(&Checkpoint::open_dir(dir)?, plan(&cfg), step)?;
		Ok(Weights { cfg, all })
	}

	/// The embedding of token `id`.
	pub fn embedding(&self, id: u32, to: &mut [f32]) {
		let at = self.all.places["table"].0.start as usize + id as usize * W * 2;
		let row = &self.all.pages.bytes()[at..at + W * 2];
		for (to, b) in to.iter_mut().zip(row.chunks_exact(2)) {
			*to = quant::fp16_to_f32(u16::from_le_bytes([b[0], b[1]]));
		}
	}
}

impl Stored {
	/// The tensors `plan` from the checkpoint `ck`; `step(i, n)` comes when `i` of `n` are there.
	pub fn read(
		ck: &Checkpoint,
		mut plan: Vec<Item>,
		step: &mut dyn FnMut(usize, usize),
	) -> Result<Stored, String> {
		let bytes = place(&mut plan);
		let mut pages = Pages::new(bytes)?;
		// (in the order of the file, which may be on a slow drive)
		plan.sort_by_key(|i| i.from.first().and_then(|n| ck.offset(n)));
		let n = plan.len();
		let to = To(pages.bytes_mut().as_mut_ptr());
		let next = AtomicUsize::new(0);
		let work = |done: Sender<Result<(), String>>| {
			let to = &to;
			// (one buffer for all: new memory for each takes as long as to read it)
			let mut raw = Vec::new();
			while let Some(i) = plan.get(next.fetch_add(1, Ordering::Relaxed)) {
				// SAFETY: a tensor is one thread's
				let to = unsafe { std::slice::from_raw_parts_mut(to.0.add(i.at), i.bytes()) };
				let made = match i.make {
					Make::Nothing => Ok(()),
					_ => i.raw(ck, &mut raw).map(|_| i.convert(&raw, to)),
				};
				// (nobody waits for more behind an error)
				if done.send(made).is_err() {
					return;
				}
			}
		};
		std::thread::scope(|s| {
			let (done, made) = channel();
			for _ in 0..READERS {
				let done = done.clone();
				s.spawn(|| work(done));
			}
			drop(done);
			made.iter().enumerate().try_for_each(|(i, m)| {
				step(i, n);
				m
			})
		})?;
		let of = |i: &Item| i.at as u64..(i.at + i.bytes()) as u64;
		let places = plan
			.into_iter()
			.map(|i| (i.name.clone(), (of(&i), i.shape)));
		Ok(Stored {
			places: places.collect(),
			pages,
			bytes: bytes as u64,
		})
	}

	/// Matrices and vectors given as f32: a matrix for the products `[rows][k]`, both of them multiples of
	/// [`TILE`], goes to f16 in tiles, all others stay as they are.
	pub fn new(all: Vec<(String, Vec<usize>, Vec<f32>, bool)>) -> Result<Stored, String> {
		let size = |v: &[f32], half: bool| std::mem::size_of_val(v) / if half { 2 } else { 1 };
		let (mut places, mut at) = (Places::new(), 0);
		for (n, shape, v, half) in &all {
			debug_assert_eq!(shape.iter().product::<usize>(), v.len(), "{n}");
			let bytes = size(v, *half);
			places.insert(n.clone(), (at as u64..(at + bytes) as u64, shape.clone()));
			at += bytes.next_multiple_of(ALIGN);
		}
		let mut pages = Pages::new(at)?;
		for (n, shape, v, half) in &all {
			let to = &mut pages.bytes_mut()[places[n].0.start as usize..][..size(v, *half)];
			// SAFETY: a tensor starts at a multiple of `ALIGN`
			let (halves, floats) = unsafe {
				let (p, n) = (to.as_mut_ptr(), v.len());
				match half {
					true => (
						std::slice::from_raw_parts_mut(p as *mut u16, n),
						&mut [][..],
					),
					false => (
						&mut [][..],
						std::slice::from_raw_parts_mut(p as *mut f32, n),
					),
				}
			};
			if *half {
				tiled(v, shape[1], halves);
			} else {
				floats.copy_from_slice(v);
			}
		}
		Ok(Stored {
			places,
			pages,
			bytes: at as u64,
		})
	}

	/// The bytes that they take in VRAM.
	pub fn size(&self) -> u64 {
		self.bytes
	}
}

/// The rows of `k` values `v` in tiles.
fn tiled(v: &[f32], k: usize, to: &mut [u16]) {
	for (rows, to) in v.chunks_exact(TILE * k).zip(to.chunks_exact_mut(TILE * k)) {
		for (r, row) in rows.chunks_exact(k).enumerate() {
			let tiles = to.chunks_exact_mut(TILE * TILE);
			for (from, to) in row.chunks_exact(TILE).zip(tiles) {
				quant::f32_to_f16_slice(from, &mut to[r * TILE..][..TILE]);
			}
		}
	}
}

/// Bytes of a piece on its way to VRAM, those that are under way together, and the threads that copy one.
const PIECE: usize = 16 << 20;
const RING: usize = 4;
const COPIERS: usize = 8;

/// The weights in VRAM.
pub struct InVram {
	card: Card,
	buf: Buf,
	places: Places,
	bytes: u64,
	/// how many of them, from the first one on, have arrived, or why no more will
	there: Mutex<Result<u64, String>>,
	more: Condvar,
}

impl InVram {
	pub fn new(card: &Card, w: &Stored) -> Result<InVram, String> {
		let v = InVram::room(card, w)?;
		v.fill(card, w).map(|_| v)
	}

	/// The room for `w`, which [`InVram::fill`] brings.
	pub fn room(card: &Card, w: &Stored) -> Result<InVram, String> {
		Ok(InVram {
			card: card.clone(),
			buf: card.buf(w.bytes, Mem::Vram)?,
			places: w.places.clone(),
			bytes: w.bytes,
			there: Mutex::new(Ok(0)),
			more: Condvar::new(),
		})
	}

	/// Whether [`InVram::fill`] has brought all.
	pub fn is_full(&self) -> bool {
		let there = self.there.lock().unwrap_or_else(PoisonError::into_inner);
		*there == Ok(self.bytes)
	}

	/// Wait until the tensor `name`, and all that stand before it, have arrived: for one that works with the first
	/// weights while another thread fills in the others.
	pub fn wait_for(&self, name: &str) -> Result<(), String> {
		let end = match self.places.get(name) {
			Some((at, _)) => at.end,
			None => return Err(format!("no tensor {name}")),
		};
		let mut there = self.there.lock().unwrap_or_else(PoisonError::into_inner);
		loop {
			match &*there {
				Ok(n) if *n >= end => return Ok(()),
				Ok(_) => {}
				Err(e) => return Err(e.clone()),
			}
			there = (self.more.wait(there)).unwrap_or_else(PoisonError::into_inner);
		}
	}

	fn tell(&self, there: Result<u64, String>) {
		*self.there.lock().unwrap_or_else(PoisonError::into_inner) = there;
		self.more.notify_all();
	}

	/// `card`: this one, or [`Card::aside`]. The bytes go through buffers of the card's: it could read the pages
	/// themselves, but to pin and to map them takes several times as long as the copy. The buffers are in VRAM, which the
	/// host writes a little faster than its own memory and the card reads in no time; all of the weights' room mapped like
	/// that would take longer to make than it saves.
	pub fn fill(&self, card: &Card, w: &Stored) -> Result<(), String> {
		let done = self.copy(card, w);
		self.tell(done.clone().map(|_| self.bytes));
		done
	}

	fn copy(&self, card: &Card, w: &Stored) -> Result<(), String> {
		let _s = span(|| "ocr: weights to VRAM".into());
		let mut pool = Pool::new(card);
		let ring: Vec<Buf> = (0..RING)
			.map(|_| pool.get(PIECE.min(w.bytes as usize), Mem::Bar))
			.collect::<Result<_, _>>()?;
		let mut sent: [Option<Job>; RING] = Default::default();
		let mut send = || -> Result<(), String> {
			let all = &w.pages.bytes()[..w.bytes as usize];
			for (i, from) in all.chunks(PIECE).enumerate() {
				if let Some(j) = sent[i % RING].take() {
					j.wait()?;
					self.tell(Ok(((i + 1 - RING) * PIECE) as u64));
				}
				let to = &mut ring[i % RING].slice::<u8>(PIECE.min(all.len()))[..from.len()];
				let part = from.len().div_ceil(COPIERS);
				std::thread::scope(|s| {
					for (from, to) in from.chunks(part).zip(to.chunks_mut(part)) {
						s.spawn(|| to.copy_from_slice(from));
					}
				});
				let place = (0, (i * PIECE) as u64, from.len() as u64);
				let j = card.record_copy(&[(ring[i % RING], self.buf, vec![place])])?;
				j.submit()?;
				sent[i % RING] = Some(j);
			}
			Ok(())
		};
		// (whatever was sent must end before the buffers go away)
		let mut done = send();
		for j in sent.iter().flatten() {
			done = j.wait().map(|_| ()).and(done);
		}
		done
	}

	/// The address of the tensor `name`, which has this shape.
	pub fn at(&self, name: &str, shape: &[usize]) -> Result<u64, String> {
		match self.places.get(name) {
			Some((at, s)) if s == shape => Ok(self.buf.addr + at.start),
			Some((_, s)) => Err(format!("{name} is {s:?}, not {shape:?}")),
			None => Err(format!("no tensor {name}")),
		}
	}

	/// That of a matrix's bias, zeros if it has none.
	pub fn bias(&self, name: &str, rows: usize) -> Result<u64, String> {
		let own = format!("{name}.bias");
		match self.places.contains_key(&own) {
			true => self.at(&own, &[rows]),
			false => Ok(self.buf.addr + self.places["zeros"].0.start),
		}
	}
}

impl Drop for InVram {
	fn drop(&mut self) {
		self.card.free(self.buf);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_matrix_lies_in_tiles() {
		// (values that both formats have)
		let of = |r: usize, c: usize| (r * 4 + c / 16) as f32 - (c % 16) as f32 / 4.0;
		let one = |make, [rows, k]: [usize; 2]| Item {
			name: String::new(),
			shape: vec![rows, k],
			from: Vec::new(),
			make,
			eight: false,
			at: 0,
		};
		let raw = |v: Vec<f32>| -> Vec<u8> {
			let two = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
			v.iter().flat_map(two).collect()
		};
		let i = one(Make::Rows, [48, 64]);
		let all = (0..48).flat_map(|r| (0..64).map(move |c| of(r % 8, c)));
		let mut to = vec![0u8; i.bytes()];
		i.convert(&raw(all.collect()), &mut to);
		let half = |i: usize| quant::fp16_to_f32(u16::from_le_bytes([to[2 * i], to[2 * i + 1]]));
		for (r, c) in [(0, 0), (1, 0), (17, 33), (47, 63)] {
			let at = r / 16 * 16 * 64 + c / 16 * 256 + r % 16 * 16 + c % 16;
			assert_eq!(half(at), of(r % 8, c), "{r}, {c}");
		}
		// a patch's two frames are added up, and a token's patches come one after the other
		let i = one(Make::Patch, [16, PLEN_UP]);
		let n = PATCH * PATCH;
		let mut row = vec![0f32; PLEN_UP];
		let from: Vec<f32> = (0..6 * n).map(|i| (i / n) as f32).collect();
		i.row(&raw(from), 0, &mut row);
		assert_eq!(
			(row[0], row[n], row[2 * n], row[PLEN]),
			(1.0, 5.0, 9.0, 0.0)
		);
		let i = one(Make::Shrink, [W, 4 * E]);
		let mut row = vec![0f32; 4 * E];
		let from: Vec<f32> = (0..4 * E).map(|i| (i % 4 * 8 + i / 4 % 8) as f32).collect();
		i.row(&raw(from), 0, &mut row);
		assert_eq!((row[1], row[E + 2], row[3 * E + 7]), (1.0, 10.0, 31.0));
	}

	#[test]
	fn a_matrix_in_int8_has_a_scale_a_row() {
		// (row r: up to 2^(r % 4), whose element c is c % 64 / 63 of that)
		let of = |r: usize, c: usize| (1 << (r % 4)) as f32 * ((c % 64) as f32 / 64.0 - 0.5);
		let i = Item::eight(String::new(), [32, 128], Make::Rows, Vec::new());
		let all = (0..32).flat_map(|r| (0..128).map(move |c| of(r, c)));
		let raw: Vec<u8> = all
			.flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
			.collect();
		let mut to = vec![0u8; i.bytes()];
		i.convert(&raw, &mut to);
		let (tiles, scales) = to.split_at(32 * 128);
		for (r, c) in [(0, 0), (1, 63), (17, 33), (31, 127)] {
			let s = f32::from_le_bytes(scales[4 * r..][..4].try_into().unwrap());
			let v = tiles[r / 16 * 16 * 128 + c / 32 * 512 + r % 16 * 32 + c % 32] as i8;
			assert!(
				(v as f32 * s - of(r, c)).abs() <= 0.501 * s,
				"{r}, {c}: {v} {s}"
			);
			assert!(
				(s * 127.0 - 0.5 * (1 << (r % 4)) as f32).abs() < 1e-5,
				"{s}"
			);
		}
	}

	#[test]
	fn no_two_tensors_share_a_name_or_a_place() {
		let c = Config {
			layers: 16,
			mtp: true,
			context: 131072,
			stops: vec![1],
			image: 2,
			blocks: 24,
		};
		let mut p = plan(&c);
		place(&mut p);
		let names: std::collections::HashSet<_> = p.iter().map(|i| &i.name).collect();
		assert_eq!(names.len(), p.len());
		for (a, b) in p.iter().zip(&p[1..]) {
			assert!(a.at + a.bytes() <= b.at && b.at.is_multiple_of(ALIGN));
		}
		// (a norm's weights are vectors though they have two rows)
		let of = |n: &str| p.iter().find(|i| i.name == n).unwrap();
		assert!(!of("merger.norm").half() && of("merger").half() && !of("blocks.0.turned").half());
	}
}
