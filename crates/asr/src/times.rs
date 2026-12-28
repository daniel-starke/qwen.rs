//! The heads on the card that tell when words are said: how likely each label is at each row of the encoder, and at
//! each frame of the features whether a word begins or ends there.

use ocr::card::{push, Pool, Then, RUN};
use ocr::steps::{self, Steps};
use ocr::weights::InVram;
use offload::card::{Buf, Card, Mem};

use crate::card::{Kernel, Kernels};
use crate::config::*;
use crate::encoder::{rows, HEARD};
use crate::mel::{Mel, BANDS, HOP, PIECE};
use crate::weights::LABELS_UP;

/// Rows and frames that there is room for: a product writes up to a multiple of its positions.
const ROWS: usize = (HEARD + 64).next_multiple_of(RUN);
const FRAMES: usize = (PIECE / HOP).next_multiple_of(RUN);
/// Labels that are looked up at once.
const MOST: usize = 4096;

/// The room that the heads work in, for one piece at a time.
pub struct Times {
	card: Card,
	/// the residual behind one of the encoder's blocks `[ROWS][E]` f16, and the features `[FRAMES][BANDS]` f32
	state: Buf,
	mel: Buf,
	which: Buf,
	/// `[ROWS][MOST]` f32, or the edges' logits `[FRAMES][2]`
	out: Buf,
	/// `[ROWS][LABELS_UP]` f32
	logits: u64,
	/// `[FRAMES][EDGE]` f32
	x: u64,
	y: u64,
	/// `[FRAMES][EDGE_TAPS EDGE]` f16
	taps: u64,
	/// figures of the rows, and of all of them
	means: u64,
	all: u64,
	_pool: Pool,
}

fn sizes() -> [usize; 6] {
	[
		ROWS * LABELS_UP * 4,
		FRAMES * EDGE * 4,
		FRAMES * EDGE * 4,
		FRAMES * EDGE_TAPS * EDGE * 2,
		FRAMES * 8,
		16,
	]
}

impl Times {
	/// Bytes of VRAM that it takes, rounded up.
	pub fn bytes() -> u64 {
		let bar = ROWS * E * 2 + FRAMES * BANDS * 4 + MOST * 4;
		(sizes().iter().sum::<usize>() + bar + (1 << 20)) as u64
	}

	pub fn new(card: &Card) -> Result<Times, String> {
		let mut pool = Pool::new(card);
		let [logits, x, y, taps, means, all] = pool.areas(sizes())?;
		Ok(Times {
			state: pool.get(ROWS * E * 2, Mem::Bar)?,
			mel: pool.get(FRAMES * BANDS * 4, Mem::Bar)?,
			which: pool.get(MOST * 4, Mem::Bar)?,
			out: pool.get((ROWS * MOST * 4).max(FRAMES * 8), Mem::HostCached)?,
			logits,
			x,
			y,
			taps,
			means,
			all,
			_pool: pool,
			card: card.clone(),
		})
	}

	/// The logarithms of the probabilities of the labels `which` at each row, `[rows][labels]`, from the residual
	/// behind block [`LABELS_AT`], `[rows][E]` f16.
	pub fn labels(
		&self,
		k: &Kernels,
		v: &InVram,
		state: &[u16],
		which: &[u32],
	) -> Result<Vec<f32>, String> {
		let n = state.len() / E;
		if n == 0 || n > HEARD || which.is_empty() || which.len() > MOST {
			return Err(format!("{} labels at {n} rows", which.len()));
		}
		self.state.slice::<u16>(ROWS * E)[..state.len()].copy_from_slice(state);
		self.which.slice::<u32>(MOST)[..which.len()].copy_from_slice(which);
		let xy = [self.state.addr, self.logits];
		let mul = k.mul(v, "labels", [LABELS_UP, E], Then::F32, xy, n)?;
		let a = [self.logits, self.which.addr, self.out.addr];
		let gather = k.disp(Kernel::Gather, push(&a, &[which.len()]), [1, n, 1]);
		let s: Steps = vec![("labels", vec![mul]), ("labels", vec![gather])];
		steps::run(&self.card, "asr", vec![s], 1)?;
		Ok(self.out.slice::<f32>(n * which.len()).to_vec())
	}

	/// The logits of a word that begins and of one that ends at each frame, from the features and the residual behind
	/// block [`EDGES_AT`].
	pub fn edges(
		&self,
		k: &Kernels,
		v: &InVram,
		mel: &Mel,
		state: &[u16],
	) -> Result<Vec<[f32; 2]>, String> {
		let (n, r) = (mel.frames, state.len() / E);
		if n == 0 || n > PIECE / HOP || r != rows(n) {
			return Err(format!("{r} rows of {n} frames"));
		}
		self.state.slice::<u16>(ROWS * E)[..state.len()].copy_from_slice(state);
		self.mel.slice::<f32>(FRAMES * BANDS)[..mel.v.len()].copy_from_slice(&mel.v);
		let (x, y, taps) = (self.x, self.y, self.taps);
		let mul = |name: &str, width: usize, then: Then, xy: [u64; 2], n: usize| {
			k.mul(v, name, [EDGE, width], then, xy, n)
		};
		let grid = [1, n, 1];
		let frames = |width: usize, norm: bool, a: [u64; 4], d: usize| {
			k.disp(Kernel::EdgeTaps(width, norm), push(&a, &[n, d]), grid)
		};
		let width = EDGE_TAPS * BANDS;
		let places = v.at("edge.places", &[SHRINK, EDGE])?;
		let mut s: Steps = vec![
			(
				"edges",
				vec![
					mul("edge.heard", E, Then::F32, [self.state.addr, y], r)?,
					frames(BANDS, false, [self.mel.addr, 0, 0, taps], 1),
				],
			),
			(
				"edges",
				vec![mul("edge.mel", width, Then::F32, [taps, x], n)?],
			),
			(
				"edges",
				vec![k.disp(Kernel::EdgeAdd, push(&[x, y, places], &[]), grid)],
			),
		];
		for (l, d) in STEPS.into_iter().enumerate() {
			let name = |s: &str| format!("edge.{l}.{s}");
			let norm = v.at(&name("norm"), &[2, EDGE])?;
			let means = k.disp(Kernel::EdgeMean, push(&[x, self.means], &[]), grid);
			let all = push(&[self.means, self.all], &[n]);
			let conv = mul(&name("conv"), EDGE_TAPS * EDGE, Then::F32, [taps, y], n)?;
			s.extend([
				("edges", vec![means]),
				("edges", vec![k.disp(Kernel::EdgeAll, all, [1, 1, 1])]),
				(
					"edges",
					vec![frames(EDGE, true, [x, self.all, norm, taps], d)],
				),
				("edges", vec![conv]),
				(
					"edges",
					vec![k.disp(Kernel::Gelu, push(&[y, taps], &[]), grid)],
				),
				(
					"edges",
					vec![mul(&name("mix"), EDGE, Then::Add, [taps, x], n)?],
				),
			]);
		}
		let a = [
			x,
			v.at("edge.out", &[2, EDGE])?,
			v.at("edge.out.bias", &[2])?,
			self.out.addr,
		];
		s.push(("edges", vec![k.disp(Kernel::EdgeOut, push(&a, &[]), grid)]));
		steps::run(&self.card, "asr", vec![s], 1)?;
		Ok(self.out.slice::<[f32; 2]>(n).to_vec())
	}
}
