//! The encoder on the card: the features of some pieces to what the decoder hears of them, the keys and values of
//! each of its layers in the pieces' slots.
//!
//! Three convolutions make a row of eight frames; then 48 blocks, each of a SwiGLU, attention over the whole
//! piece, a convolution over time and another SwiGLU. The blocks' products and the attention's scores are of int8 rows, a
//! scale a row, and exact; all else is f16, the sums in between f32. The pieces go through together, one after the
//! other in the rows of all buffers; attention and convolution tell them apart.

use std::ops::Range;

use ocr::card::{push, Pool, Then, RUN};
use ocr::steps::{self, Steps};
use ocr::weights::InVram;
use offload::card::{Buf, Card, Mem};
use quant::ltime::span;

use crate::card::{mul8, turns, Kernel, Kernels, Rows8};
use crate::config::*;
use crate::mel::{Mel, BANDS, HOP, PIECE};
use crate::weights::FLAT;

/// Rows of the longest piece, and what one starts at a multiple of: the attention writes so many at once.
pub const HEARD: usize = (PIECE / HOP).div_ceil(SHRINK).next_multiple_of(64);
const START: usize = 16;
/// The longest pieces that go through together, and how many there may be of shorter ones.
const LONG: usize = 16;
pub const TOGETHER: usize = 64;
const ROWS: usize = (LONG * HEARD).next_multiple_of(RUN);
const FRAMES: usize = LONG * HEARD * SHRINK;
/// Multiply-adds of a job at most, so that the desktop gets its turn, and parts of one while weights are still coming.
const JOB: f64 = 4e12;
const COMING: usize = 4;

/// Rows of a piece of `frames` frames: three times every second one.
pub fn rows(frames: usize) -> usize {
	(0..3).fold(frames, |n, _| n.div_ceil(2))
}

/// How many of the pieces of so many frames go through together, from the first one on; and whether there is no room for
/// more.
pub fn group(frames: impl Iterator<Item = usize>) -> (usize, bool) {
	let (mut n, mut all) = (0, 0);
	for f in frames {
		all += rows(f).next_multiple_of(START);
		if n == TOGETHER || all > LONG * HEARD {
			return (n, true);
		}
		n += 1;
	}
	(n, n == TOGETHER)
}

/// The room that the encoder works in.
pub struct Encoder {
	card: Card,
	/// the features `[BANDS]` f32 of all pieces' frames
	mel: Buf,
	/// `[ROWS]`: the first row of a row's piece, and how many there are
	places: Buf,
	turns: Buf,
	/// the maps of one piece between the first convolutions, f16
	maps: [u64; 4],
	/// `[ROWS][FLAT]` f16, and the residual `[ROWS][E]` f16
	flat: u64,
	x: u64,
	/// the attention's result `[ROWS][E]` f16, and the last norm's
	h: u64,
	/// a product's activations `[ROWS][E]` int8, or `[ROWS][EF]`
	h8: Rows8,
	glu8: Rows8,
	/// results of wide matrices, f16
	big: u64,
	glu: u64,
	/// `[EH][ROWS][ED]`: queries and keys in int8, the values f16
	heads: [Rows8; 2],
	values: u64,
	/// the residual behind two of the blocks `[ROWS][E]` f16, for the timing heads
	early: [Buf; 2],
	_pool: Pool,
}

/// What the timing heads look at of a piece: the residual behind two of the blocks, `[rows][E]` f16.
pub struct Early {
	pub labels: Vec<u16>,
	pub edges: Vec<u16>,
}

/// The areas' bytes.
fn sizes() -> [usize; 17] {
	let map = |of: usize| (PIECE / HOP).div_ceil(of).next_multiple_of(4) * (BANDS / of) * C * 2;
	// (a product writes up to a multiple of its positions)
	let more = RUN * C * 2;
	[
		map(4),
		map(4) + more,
		map(8),
		map(8) + more,
		(ROWS + HEARD) * FLAT * 2,
		ROWS * E * 2,
		ROWS * E * 2,
		ROWS * 3 * E * 2,
		ROWS * EF * 2,
		ROWS * E * 2,
		ROWS * E,
		ROWS * E,
		ROWS * EH * 4,
		ROWS * EH * 4,
		ROWS * E,
		ROWS * EF,
		ROWS * 4,
	]
}

impl Encoder {
	/// Bytes of VRAM that it takes besides the weights, rounded up.
	pub fn bytes() -> u64 {
		let all: usize = sizes().iter().sum::<usize>() + 2 * ROWS * E * 2 + FRAMES * BANDS * 4;
		(all + (4 << 20)) as u64
	}

	pub fn new(card: &Card) -> Result<Encoder, String> {
		let mut pool = Pool::new(card);
		let [m1, m2, m3, m4, flat, x, h, big, glu, values, q, key, qs, ks, h8, glu8, scales] =
			pool.areas(sizes())?;
		let t = pool.get(HEARD * ED * 4, Mem::Bar)?;
		turns(ED / 2, t.slice(HEARD * ED));
		Ok(Encoder {
			mel: pool.get(FRAMES * BANDS * 4, Mem::Bar)?,
			places: pool.get(ROWS * 8, Mem::Bar)?,
			turns: t,
			maps: [m1, m2, m3, m4],
			flat,
			x,
			h,
			h8: [h8, scales],
			glu8: [glu8, scales],
			big,
			glu,
			heads: [[q, qs], [key, ks]],
			values,
			early: [
				pool.get(ROWS * E * 2, Mem::HostCached)?,
				pool.get(ROWS * E * 2, Mem::HostCached)?,
			],
			_pool: pool,
			card: card.clone(),
		})
	}

	/// The convolutions of a piece of `frames` frames, whose features are at `mel`, to row `row`.
	fn shrink<'a>(
		&self,
		k: &'a Kernels,
		v: &InVram,
		mel: u64,
		frames: usize,
		row: usize,
	) -> Result<Steps<'a>, String> {
		let [m1, m2, m3, m4] = self.maps;
		let grid = |n: usize| [n.min(32768), n.div_ceil(32768), 1];
		let bias = |name: &str| v.at(&format!("{name}.bias"), &[C]);
		let taps = |name: &str| v.at(name, &[9, C]);
		// (the first two at once)
		let half = frames.div_ceil(2);
		let (h, w) = (half.div_ceil(2), BANDS / 4);
		let a = [
			mel,
			taps("mel")?,
			bias("mel")?,
			taps("thin1")?,
			bias("thin1")?,
			m1,
		];
		let first = k.disp(Kernel::Mel, push(&a, &[frames, half, h]), grid(h * w));
		let mix = k.mul(v, "wide1", [C, C], Then::F16, [m1, m2], h * w)?;
		let (ho, wo) = (h.div_ceil(2), w / 2);
		let a = [m2, taps("thin2")?, bias("thin2")?, m3];
		let thin = k.disp(Kernel::Thin, push(&a, &[ho, wo, h, w, C, 2]), grid(ho * wo));
		let n = ho * wo;
		let mix2 = k.mul(v, "wide2", [C, C], Then::F16, [m3, m4], n)?;
		let to = self.flat + (row * FLAT * 2) as u64;
		let silu = k.disp(Kernel::Silu, push(&[m4, to], &[n]), grid(n));
		let steps = [first, mix, thin, mix2, silu];
		Ok(steps.map(|d| ("first", vec![d])).into())
	}

	/// The steps of block `l` for `n` rows.
	fn block<'a>(
		&self,
		k: &'a Kernels,
		v: &InVram,
		l: usize,
		pieces: &[Range<usize>],
		n: usize,
	) -> Result<Steps<'a>, String> {
		let name = |s: &str| format!("blocks.{l}.{s}");
		let (x, h, big, glu) = (self.x, self.h, self.big, self.glu);
		let (h8, glu8) = (self.h8, self.glu8);
		let mul = |s: &str, shape: [usize; 2], then: Then, xy: (Rows8, u64)| {
			Ok::<_, String>(vec![mul8(k, v, &name(s), shape, then, xy, n)?])
		};
		let rows = [1, n, 1];
		let norm = |s: &str| {
			let a = [x, v.at(&name(s), &[E])?, h8[0], h8[1]];
			let d = k.disp(Kernel::Norm8, push(&a, &[]), rows);
			Ok::<_, String>(("norm", vec![d]))
		};
		let round = |wide: usize, from: u64, to: Rows8| {
			let a = push(&[from, to[0], to[1]], &[]);
			("round", vec![k.disp(Kernel::Round8(wide), a, rows)])
		};
		let ([q, key], values) = (self.heads, self.values);
		let turned = v.at(&name("turned"), &[2, ED])?;
		let (places, turns) = (self.places.addr, self.turns.addr);
		let a = [
			big, turned, places, turns, q[0], q[1], key[0], key[1], values,
		];
		let split = k.disp(Kernel::Split, push(&a, &[ROWS]), rows);
		let attention = pieces.iter().map(|r| {
			let row = |a: u64, bytes: usize| a + (r.start * bytes) as u64;
			let two = |a: Rows8| [row(a[0], ED), row(a[1], 4)];
			let ([q, qs], [key, ks]) = (two(q), two(key));
			let a = [q, qs, key, ks, row(values, ED * 2), row(h, E * 2)];
			k.disp(
				Kernel::Att,
				push(&a, &[ROWS, r.len()]),
				[r.len().div_ceil(64), EH, 1],
			)
		});
		let time = [
			big,
			v.at(&name("time"), &[TAPS + 1, E])?,
			places,
			h8[0],
			h8[1],
		];
		// (16 rows a workgroup)
		let time = k.disp(Kernel::Time, push(&time, &[n]), [1, n.div_ceil(START), 1]);
		Ok(vec![
			norm("norm1")?,
			("gate, up", mul("gu1", [2 * EF, E], Then::Glu, (h8, glu))?),
			round(EF, glu, glu8),
			("down", mul("down1", [E, EF], Then::Add, (glu8, x))?),
			norm("norm2")?,
			("qkv", mul("qkv", [3 * E, E], Then::F16, (h8, big))?),
			("heads", vec![split]),
			("attention", attention.collect()),
			round(E, h, h8),
			("out", mul("out", [E, E], Then::Add, (h8, x))?),
			norm("norm3")?,
			("conv 1", mul("conv1", [2 * E, E], Then::Gated, (h8, big))?),
			("time", vec![time]),
			("conv 2", mul("conv2", [E, E], Then::Add, (h8, x))?),
			norm("norm4")?,
			("gate, up", mul("gu2", [2 * EF, E], Then::Glu, (h8, glu))?),
			round(EF, glu, glu8),
			("down", mul("down2", [E, EF], Then::Add, (glu8, x))?),
		])
	}

	/// Hear the pieces `all`, each for its slot of `sound` (`slots.glsl`); with `early` what the timing heads look at
	/// comes back. As many as [`group`] says at most.
	pub fn hear(
		&self,
		k: &Kernels,
		v: &InVram,
		all: &[(&Mel, usize)],
		sound: u64,
		early: bool,
	) -> Result<Vec<Early>, String> {
		if all.is_empty() || group(all.iter().map(|m| m.0.frames)).0 < all.len() {
			return Err(format!("{} pieces at once", all.len()));
		}
		let _s = span(|| format!("asr: encoder, {} pieces", all.len()));
		let mel = self.mel.slice::<f32>(FRAMES * BANDS);
		let places = self.places.slice::<[u32; 2]>(ROWS);
		let (mut at, mut n, mut frames) = (Vec::new(), 0, 0);
		let mut parts: Vec<Steps> = Vec::new();
		// the last tensor that a part wants
		let mut wants: Vec<String> = Vec::new();
		for (m, _) in all {
			if m.frames == 0 || m.frames > PIECE / HOP {
				return Err(format!("a piece of {} frames", m.frames));
			}
			mel[frames * BANDS..][..m.v.len()].copy_from_slice(&m.v);
			let from = self.mel.addr + (frames * BANDS * 4) as u64;
			let r = n..n + rows(m.frames);
			parts.push(self.shrink(k, v, from, m.frames, n)?);
			n = r.end.next_multiple_of(START);
			for (i, p) in places[r.start..n].iter_mut().enumerate() {
				// (rows between two pieces are by themselves)
				*p = match r.start + i < r.end {
					true => [r.start as u32, r.len() as u32],
					false => [(r.start + i) as u32, 0],
				};
			}
			at.push(r);
			frames += m.frames;
		}
		let pre = k.mul(v, "pre", [E, FLAT], Then::F16, [self.flat, self.x], n)?;
		parts.push(vec![("first", vec![pre])]);
		wants.resize(parts.len(), "pre.bias".into());
		// (words of 16 bytes)
		let words = n * E * 2 / 16;
		for l in 0..BLOCKS {
			let mut s = self.block(k, v, l, &at, n)?;
			let to = [LABELS_AT, EDGES_AT].iter().position(|&b| b == l);
			if let Some(to) = to.filter(|_| early) {
				let p = push(&[self.x, self.early[to].addr], &[words]);
				let copy = k.disp(Kernel::Copy, p, [words.div_ceil(256), 1, 1]);
				s.push(("early", vec![copy]));
			}
			parts.push(s);
			wants.push(format!("blocks.{l}.time"));
		}
		let a = [self.x, v.at("heard", &[E])?, self.h];
		parts.push(vec![
			("norm", vec![k.disp(Kernel::Norm, push(&a, &[]), [1, n, 1])]),
			(
				"bridge",
				vec![k.mul(v, "bridge", [W, E], Then::F16, [self.h, self.glu], n)?],
			),
		]);
		wants.push("bridge".into());
		for l in 0..LAYERS {
			let name = |s: &str| format!("layers.{l}.sound.{s}");
			let xy = [self.glu, self.big];
			let kv = k.mul(v, &name("kv"), [2 * HQ * DA, W], Then::F16, xy, n)?;
			let turned = v.at(&name("turned"), &[2, DA])? + (DA * 4) as u64;
			let keep = at.iter().zip(all).map(|(r, (_, slot))| {
				let from = self.big + (r.start * 2 * HQ * DA * 2) as u64;
				let p = push(&[from, turned, sound], &[*slot, l]);
				k.disp(Kernel::Keep, p, [2, r.len(), 1])
			});
			parts.push(vec![("kv", vec![kv]), ("kv", keep.collect())]);
			wants.push(name("turned"));
		}
		let pairs: f64 = at.iter().map(|r| (r.len() as f64).powi(2)).sum();
		let cost = pairs * 2.0 * E as f64 + (n * (4 * 3 * EF + 7 * E) * E / 2) as f64;
		let group = match v.is_full() {
			true => ((JOB / cost) as usize).clamp(1, parts.len()),
			// (short jobs, each as soon as its weights are there)
			false => COMING,
		};
		let ready = |i: usize| v.wait_for(&wants[i]);
		steps::run_when(&self.card, "asr", parts, group, &ready)?;
		if !early {
			return Ok(Vec::new());
		}
		let of = |i: usize, r: &Range<usize>| {
			self.early[i].slice::<u16>(ROWS * E)[r.start * E..r.end * E].to_vec()
		};
		let one = |r: &Range<usize>| Early {
			labels: of(0, r),
			edges: of(1, r),
		};
		Ok(at.iter().map(one).collect())
	}

	/// For checks: the first `n` values of the residual.
	pub fn residual(&self, n: usize) -> Result<Vec<f32>, String> {
		let from = self._pool.at(self.maps[0]).ok_or("no areas")?;
		let mut p = Pool::new(&self.card);
		let to = p.get(n * 2, Mem::HostCached)?;
		let copy = (self.x - from.addr, 0, (n * 2) as u64);
		self.card.run_copy(&[(from, to, vec![copy])])?;
		let half = to.slice::<u16>(n).iter();
		Ok(half.map(|&v| quant::fp16_to_f32(v)).collect())
	}
}
