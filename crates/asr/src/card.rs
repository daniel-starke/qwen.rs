//! The model's kernels (`src/shaders`), with the f16 products of `ocr`.

use ocr::card::{many, mul_spec, push, Blocks, Make, Then};
use ocr::weights::InVram;
use offload::card::{Card, Disp, Pipe};

use crate::config::*;
use crate::mel::BANDS;
use crate::weights::{FLAT, LABELS_UP};

macro_rules! spv {
	($p:literal) => {
		include_bytes!(concat!("shaders/", $p, ".spv")).as_slice()
	};
}

pub type Kernels = ocr::card::Kernels<Kernel>;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kernel {
	/// the f16 products of what is before and behind the encoder's blocks, and of the timing heads: width of the input
	Mul(usize, Then, Blocks),
	/// the int8 products of the encoder's blocks: width of the input
	Mul8(usize, Then),
	/// the decoder's, for a few rows: width of the input, blocks of 16 positions of a workgroup
	Few8(usize, Then, usize),
	/// the RMS norm of the encoder's residual, to f16 rows or to int8 ones
	Norm,
	Norm8,
	/// rows of so many f16 as int8
	Round8(usize),
	/// the decoder's, to int8 rows; whether a part's result is added to the residual first
	NormW8(bool),
	/// the convolutions before the encoder, the first two at once
	Mel,
	Thin,
	Silu,
	/// the encoder's queries, keys and values, and its attention
	Split,
	Att,
	Time,
	/// words of 16 bytes to the host
	Copy,
	/// what a decoder's layer hears, to a slot
	Keep,
	Embed,
	/// queries, keys and values of the decoder's own tokens, and the attention over these
	Heads,
	Look,
	/// the attention over what is heard; whether one head's weights are told (`SEEN_BY`)
	Hear(bool),
	Pick,
	/// the timing heads'
	Gather,
	EdgeAdd,
	EdgeMean,
	EdgeAll,
	/// width of the rows, whether they go through the norm
	EdgeTaps(usize, bool),
	Gelu,
	EdgeOut,
}

/// All that the encoder and the decoder take.
pub fn kernels() -> Vec<Kernel> {
	use Kernel::*;
	let mut v = vec![
		Norm,
		Norm8,
		Round8(E),
		Round8(EF),
		Mul8(E, Then::F16),
		Mul8(E, Then::Glu),
		Mul8(E, Then::Gated),
		Mul8(E, Then::Add),
		Mul8(EF, Then::Add),
		NormW8(false),
		NormW8(true),
		Mel,
		Thin,
		Silu,
		Split,
		Att,
		Time,
		Copy,
		Keep,
		Embed,
		Heads,
		Look,
		Hear(false),
		Hear(true),
		Pick,
	];
	for (k, then) in [
		(C, Then::F16),
		(FLAT, Then::F16),
		(E, Then::F16),
		(W, Then::F16),
	] {
		v.extend(many::<Kernel>(k, then));
	}
	for (k, then) in [
		(W, Then::F16),
		(W, Then::F32),
		(W, Then::Glu),
		(FF, Then::F32),
	] {
		v.extend(FEW.map(|n| Few8(k, then, few(then, n))));
	}
	v
}

/// What the timing heads take besides.
pub fn timing() -> Vec<Kernel> {
	use Kernel::*;
	let mut v = vec![
		Gather,
		EdgeAdd,
		EdgeMean,
		EdgeAll,
		EdgeTaps(BANDS, false),
		EdgeTaps(EDGE, true),
		Gelu,
		EdgeOut,
	];
	for (k, then) in [
		(E, Then::F32),
		(EDGE_TAPS * BANDS, Then::F32),
		(EDGE_TAPS * EDGE, Then::F32),
		(EDGE, Then::Add),
	] {
		v.extend(many::<Kernel>(k, then));
	}
	v
}

impl Make for Kernel {
	fn mul(k: usize, then: Then, blocks: Blocks) -> Kernel {
		Kernel::Mul(k, then, blocks)
	}

	fn few(_: usize, _: Then, _: [usize; 2]) -> Kernel {
		unreachable!("the decoder's products are int8")
	}

	fn make(self, card: &Card) -> Result<Pipe, String> {
		let (code, spec): (&[u8], Vec<usize>) = match self {
			// (the timing heads read the residual as it is: a row in which one channel is a hundred times as large as
			// the others passes what 64 products can add up to in f16)
			Kernel::Mul(k, then, blocks) => {
				let half = (k, then) != (E, Then::F32);
				(spv!("mul"), mul_spec(k, then, blocks, half))
			}
			Kernel::Mul8(k, then) => (spv!("mul8"), vec![k, BR8, BT8, ZP8, then as usize]),
			Kernel::Few8(k, then, blocks) => (spv!("few8"), few8_spec(k, then, blocks)),
			Kernel::Norm8 => (spv!("norm8"), vec![]),
			Kernel::Round8(k) => (spv!("round8"), vec![k]),
			Kernel::Norm => (spv!("norm16"), vec![]),
			Kernel::NormW8(add) => (spv!("normw8"), vec![add as usize]),
			Kernel::Mel => (spv!("mel"), vec![]),
			// (3 x 3 pixels, silu before)
			Kernel::Thin => (spv!("thin"), vec![3, ocr::card::Act::Silu as usize]),
			Kernel::Silu => (spv!("silu"), vec![]),
			Kernel::Split => (spv!("split"), vec![]),
			Kernel::Att => (spv!("att8"), vec![]),
			Kernel::Time => (spv!("time"), vec![]),
			Kernel::Copy => (spv!("copy"), vec![]),
			Kernel::Keep => (spv!("keep"), vec![]),
			Kernel::Embed => (spv!("embed"), vec![]),
			Kernel::Heads => (spv!("heads"), vec![]),
			Kernel::Look => (spv!("look"), vec![]),
			Kernel::Hear(told) => (spv!("hear"), vec![if told { SEEN_BY[1] } else { HQ }]),
			Kernel::Pick => (spv!("pick"), vec![VOCAB]),
			Kernel::Gather => (spv!("gather"), vec![LABELS_UP]),
			Kernel::EdgeAdd => (spv!("edge_add"), vec![]),
			Kernel::EdgeMean => (spv!("edge_mean"), vec![]),
			Kernel::EdgeAll => (spv!("edge_all"), vec![]),
			Kernel::EdgeTaps(n, norm) => (spv!("edge_taps"), vec![n, norm as usize]),
			Kernel::Gelu => (spv!("gelu"), vec![]),
			Kernel::EdgeOut => (spv!("edge_out"), vec![]),
		};
		let spec: Vec<u32> = spec.into_iter().map(|s| s as u32).collect();
		card.pipe(code, &spec)
	}
}

/// Blocks of 16 rows and of 16 positions that a subgroup of `mul8.glsl` takes, and the workgroups over positions that
/// follow each other for the same rows.
const BR8: usize = 2;
const BT8: usize = 8;
const ZP8: usize = 16;

/// Rows of activations in int8, and their scales.
pub type Rows8 = [u64; 2];

/// `y = x w + b` for `n` positions in int8, by the matrix `name` `[rows][k]` ([`ocr::weights::Item::eight`]).
pub fn mul8<'a>(
	k: &'a Kernels,
	v: &InVram,
	name: &str,
	[rows, wide]: [usize; 2],
	then: Then,
	(x, y): (Rows8, u64),
	n: usize,
) -> Result<Disp<'a>, String> {
	let w = v.at(name, &[rows, wide])?;
	let scales = w + (rows * wide) as u64;
	let a = [w, scales, v.bias(name, rows)?, x[0], x[1], y];
	let halves = 1 + matches!(then, Then::Glu | Then::Gated) as usize;
	let grid = [ZP8, rows.div_ceil(64 * BR8), n.div_ceil(16 * BT8 * ZP8)];
	let p = push(&a, &[rows / halves, n]);
	Ok(k.disp(Kernel::Mul8(wide, then), p, grid))
}

/// Rows of a call for which there are other blocks.
const FEW: [usize; 3] = [16, 32, 256];

/// The blocks of 16 positions of a workgroup of `few8.glsl` for `n` positions.
fn few(then: Then, n: usize) -> usize {
	match n {
		0..=16 => 1,
		17..=32 => 2,
		_ if then == Then::Glu => 2,
		_ => 4,
	}
}

/// The constants of `few8.glsl`: the subgroups that share a row, the blocks of rows, the elements that have a scale, and
/// the tiles of weights that a subgroup has under way.
fn few8_spec(k: usize, then: Then, blocks: usize) -> Vec<usize> {
	let (parts, scaled) = if k == FF { (8, 32) } else { (4, 128) };
	let (rows, ahead) = if then == Then::Glu {
		(2, 4)
	} else {
		(1, k / parts / 32)
	};
	vec![
		k,
		parts,
		rows,
		blocks,
		then as usize,
		scaled,
		ahead,
		32 * parts,
	]
}

/// `y = x w` for the `n` rows of a call of the decoder, by the matrix `name` `[rows][k]`; [`Then::Glu`]: `y` is int8 with
/// the scales `ys`.
pub fn few8<'a>(
	k: &'a Kernels,
	v: &InVram,
	name: &str,
	[rows, wide]: [usize; 2],
	then: Then,
	(x, [y, ys]): (Rows8, Rows8),
	n: usize,
) -> Result<Disp<'a>, String> {
	let w = v.at(name, &[rows, wide])?;
	let a = [w, w + (rows * wide) as u64, x[0], x[1], y, ys];
	let (blocks, glu) = (few(then, n), then == Then::Glu);
	let (rows, each) = if glu { (rows / 2, 32) } else { (rows, 16) };
	let grid = [n.div_ceil(16 * blocks), rows / each, 1];
	Ok(k.disp(Kernel::Few8(wide, then, blocks), push(&a, &[rows]), grid))
}

/// The cosines and sines of `pairs` pairs of channels at the places 0, 1, ...: `[place][2][pairs]`.
pub fn turns(pairs: usize, to: &mut [f32]) {
	for (p, to) in to.chunks_exact_mut(2 * pairs).enumerate() {
		let (cos, sin) = to.split_at_mut(pairs);
		for (i, (c, s)) in cos.iter_mut().zip(sin).enumerate() {
			let a = p as f64 / THETA.powf(i as f64 / pairs as f64);
			(*c, *s) = (a.cos() as f32, a.sin() as f32);
		}
	}
}
