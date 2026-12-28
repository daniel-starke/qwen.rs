//! The checkpoint's tensors as the kernels take them (`ocr::weights`): the matrices of the encoder's blocks and of
//! the decoder in int8 with a scale a row, the others as f16, all in tiles, the rest as f32.
//!
//! What a block adds to the residual by halves has its last matrix halved here, and a batch norm, whose
//! statistics are fixed, is part of the convolution before it.

use std::path::Path;

use cardbuild::st::Checkpoint;
use ocr::weights::{value, Item, Make, Stored};
use quant::ltime::span;

use crate::config::*;
use crate::mel::BANDS;

/// Rows of the labels' matrix, filled up to what a product takes.
pub const LABELS_UP: usize = LABELS.next_multiple_of(128);
/// Values of a frame behind the first convolutions.
pub const FLAT: usize = C * BANDS / SHRINK;
/// The epsilon of the batch norms.
const EPS_BATCH: f32 = 1e-5;

/// Values of row `r`, by half.
fn halved(raw: &[u8], r: usize, to: &mut [f32]) {
	let k = to.len();
	(0..k).for_each(|i| to[i] = 0.5 * value(raw, r * k + i));
}

/// The taps of a convolution of each channel by itself, `[channels][1][taps]`, as `[taps][channels]`.
fn taps(raw: &[u8], r: usize, to: &mut [f32]) {
	let n = raw.len() / 2 / to.len();
	(0..to.len()).for_each(|c| to[c] = value(raw, c * n + r));
}

/// The convolution over time with its batch norm: rows of the taps, then the bias; from the taps, the bias, and
/// the norm's weight, bias, mean and variance.
fn over_time(raw: &[u8], r: usize, to: &mut [f32]) {
	let of = |i: usize, c: usize| value(raw, E * TAPS + i * E + c);
	for (c, to) in to.iter_mut().enumerate() {
		let scale = of(1, c) / (of(4, c) + EPS_BATCH).sqrt();
		*to = match r < TAPS {
			true => value(raw, c * TAPS + r) * scale,
			false => (of(0, c) - of(3, c)) * scale + of(2, c),
		};
	}
}

/// A frame's values lie by band and then by channel, those of the checkpoint the other way round.
fn flat(raw: &[u8], r: usize, to: &mut [f32]) {
	let bands = BANDS / SHRINK;
	(0..FLAT).for_each(|i| to[i] = value(raw, r * FLAT + i % C * bands + i / C));
}

/// The labels' rows, zeros behind them.
fn labels(raw: &[u8], r: usize, to: &mut [f32]) {
	match r < LABELS {
		true => (0..E).for_each(|i| to[i] = value(raw, r * E + i)),
		false => to.fill(0.0),
	}
}

/// Their bias; what is behind them is never the best.
fn labels_bias(raw: &[u8], _: usize, to: &mut [f32]) {
	for (i, to) in to.iter_mut().enumerate() {
		*to = if i < LABELS { value(raw, i) } else { -1e30 };
	}
}

/// A convolution over [`EDGE_TAPS`] frames, `[out][in][taps]`, as a matrix `[out][taps in]`.
fn over_frames(raw: &[u8], r: usize, to: &mut [f32]) {
	let (k, n) = (to.len(), to.len() / EDGE_TAPS);
	(0..k).for_each(|i| to[i] = value(raw, (r * n + i % n) * EDGE_TAPS + i / n));
}

/// The last of all tensors.
pub const LAST: &str = "edge.out.bias";

/// All tensors, by the names that the engine has for them.
fn plan() -> Vec<Item> {
	let mut v = Vec::new();
	let mut add = |name: String, shape: &[usize], make: Make, from: Vec<String>| {
		// (the products of the encoder's blocks, and of the decoder but for what it hears)
		let part = ["blocks.", "layers.", "head"]
			.iter()
			.any(|p| name.starts_with(p));
		let eight = part && shape.len() == 2 && shape[0] >= W && !name.ends_with(".kv");
		v.push(match eight {
			true => Item::eight(name, [shape[0], shape[1]], make, from),
			false => Item::new(name, shape, make, from),
		});
	};
	let rows = || Make::Rows;
	// (in the order in which they are wanted: a job starts before the last ones are in VRAM)
	// the bias of matrices without one
	add("zeros".into(), &[VOCAB], Make::Nothing, Vec::new());
	// the convolutions before the blocks
	let pre = |s: &str| vec![format!("encoder.pre_encode.{s}")];
	for (name, i) in [("mel", 0), ("thin1", 2), ("thin2", 5)] {
		let make = Make::By(9 * C, taps);
		add(name.into(), &[9, C], make, pre(&format!("conv.{i}.weight")));
	}
	for (name, i) in [("wide1", 3), ("wide2", 6)] {
		add(
			name.into(),
			&[C, C],
			rows(),
			pre(&format!("conv.{i}.weight")),
		);
	}
	for (name, i) in [
		("mel", 0),
		("thin1", 2),
		("wide1", 3),
		("thin2", 5),
		("wide2", 6),
	] {
		let from = pre(&format!("conv.{i}.bias"));
		add(format!("{name}.bias"), &[C], rows(), from);
	}
	add(
		"pre".into(),
		&[E, FLAT],
		Make::By(E * FLAT, flat),
		pre("out.weight"),
	);
	add("pre.bias".into(), &[E], rows(), pre("out.bias"));
	for l in 0..BLOCKS {
		let to = |s: &str| format!("blocks.{l}.{s}");
		let from = |s: &str| format!("encoder.layers.{l}.{s}");
		for (name, s) in [
			("norm1", "norm_feed_forward1"),
			("norm2", "norm_self_att"),
			("norm3", "norm_conv"),
			("norm4", "norm_feed_forward2"),
		] {
			add(to(name), &[E], rows(), vec![from(&format!("{s}.weight"))]);
		}
		for (i, part) in [(1, "feed_forward1"), (2, "feed_forward2")] {
			for (s, shape) in [("weight", &[2 * EF, E][..]), ("bias", &[2 * EF])] {
				let gu = ["gate_proj", "up_proj"].map(|p| from(&format!("{part}.{p}.{s}")));
				let end = if s == "bias" { ".bias" } else { "" };
				add(to(&format!("gu{i}{end}")), shape, rows(), gu.to_vec());
			}
			let down = |s: &str| vec![from(&format!("{part}.down_proj.{s}"))];
			let half = |n: usize| Make::By(n, halved);
			add(
				to(&format!("down{i}")),
				&[E, EF],
				half(E * EF),
				down("weight"),
			);
			add(to(&format!("down{i}.bias")), &[E], half(E), down("bias"));
		}
		let qkv = ["q", "k", "v"].map(|p| from(&format!("self_attn.linear_{p}.weight")));
		add(to("qkv"), &[3 * E, E], rows(), qkv.to_vec());
		let turned = ["q", "k"].map(|p| from(&format!("self_attn.{p}_norm.weight")));
		add(to("turned"), &[2, ED], rows(), turned.to_vec());
		for (name, s, out) in [
			("out", "self_attn.linear_out", E),
			("conv1", "conv.pointwise_conv1", 2 * E),
			("conv2", "conv.pointwise_conv2", E),
		] {
			add(
				to(name),
				&[out, E],
				rows(),
				vec![from(&format!("{s}.weight"))],
			);
			let bias = vec![from(&format!("{s}.bias"))];
			add(to(&format!("{name}.bias")), &[out], rows(), bias);
		}
		let time = [
			"depthwise_conv.weight",
			"depthwise_conv.bias",
			"batch_norm.weight",
			"batch_norm.bias",
			"batch_norm.running_mean",
			"batch_norm.running_var",
		];
		let time = time.map(|s| from(&format!("conv.{s}"))).to_vec();
		let make = Make::By((TAPS + 5) * E, over_time);
		add(to("time"), &[TAPS + 1, E], make, time);
	}
	add(
		"heard".into(),
		&[E],
		rows(),
		vec!["encoder.final_norm.weight".into()],
	);
	// the decoder
	let dec = |s: &str| vec![format!("transf_decoder._decoder.{s}.weight")];
	add("bridge".into(), &[W, E], rows(), dec("encoder_bridge"));
	add(
		"head".into(),
		&[VOCAB, W],
		rows(),
		dec("embedding.token_embedding"),
	);
	add(
		"table".into(),
		&[VOCAB, W],
		Make::Table,
		dec("embedding.token_embedding"),
	);
	add("norm".into(), &[W], rows(), dec("final_norm"));
	for l in 0..LAYERS {
		let to = |s: &str| format!("layers.{l}.{s}");
		let from = |s: &str| dec(&format!("layers.{l}.{s}"));
		let some = |part: &str, all: &[&str]| {
			let one = |s: &&str| from(&format!("{part}.{s}"));
			all.iter().flat_map(one).collect::<Vec<_>>()
		};
		for (name, s) in [
			("norm1", "self_norm"),
			("norm2", "cross_norm"),
			("norm3", "ffn_norm"),
		] {
			add(to(name), &[W], rows(), from(s));
		}
		let own = "self_attention";
		let qkv = some(own, &["q_proj", "k_proj", "v_proj"]);
		add(to("qkv"), &[(HQ + 2 * HKV) * DA, W], rows(), qkv);
		add(
			to("turned"),
			&[2, DA],
			rows(),
			some(own, &["q_norm", "k_norm"]),
		);
		add(to("out"), &[W, HQ * DA], rows(), some(own, &["o_proj"]));
		let sound = "cross_attention";
		add(
			to("sound.q"),
			&[HQ * DA, W],
			rows(),
			some(sound, &["q_proj"]),
		);
		let kv = some(sound, &["k_proj", "v_proj"]);
		add(to("sound.kv"), &[2 * HQ * DA, W], rows(), kv);
		let turned = some(sound, &["q_norm", "k_norm"]);
		add(to("sound.turned"), &[2, DA], rows(), turned);
		add(
			to("sound.out"),
			&[W, HQ * DA],
			rows(),
			some(sound, &["o_proj"]),
		);
		add(
			to("gu"),
			&[2 * FF, W],
			rows(),
			some("ffn", &["gate_proj", "up_proj"]),
		);
		add(to("down"), &[W, FF], rows(), some("ffn", &["down_proj"]));
	}
	// the heads that time the words
	let aux = |s: &str| vec![format!("aux_ctc.{s}")];
	let net = format!("heads.{LABELS_AT}.net.1");
	let make = Make::By(LABELS * E, labels);
	add(
		"labels".into(),
		&[LABELS_UP, E],
		make,
		aux(&format!("{net}.weight")),
	);
	let make = Make::By(LABELS, labels_bias);
	add(
		"labels.bias".into(),
		&[LABELS_UP],
		make,
		aux(&format!("{net}.bias")),
	);
	let edge = |s: &str| aux(&format!("boundary_head.{s}"));
	add(
		"edge.heard".into(),
		&[EDGE, E],
		rows(),
		edge("enc_proj.weight"),
	);
	add(
		"edge.heard.bias".into(),
		&[EDGE],
		rows(),
		edge("enc_proj.bias"),
	);
	add("edge.places".into(), &[SHRINK, EDGE], rows(), edge("sub"));
	let make = |n: usize| Make::By(EDGE * n, over_frames);
	let n = EDGE_TAPS * BANDS;
	add(
		"edge.mel".into(),
		&[EDGE, n],
		make(n),
		edge("mel_proj.weight"),
	);
	add(
		"edge.mel.bias".into(),
		&[EDGE],
		rows(),
		edge("mel_proj.bias"),
	);
	for l in 0..STEPS.len() {
		let to = |s: &str| format!("edge.{l}.{s}");
		let from = |s: &str| format!("aux_ctc.boundary_head.blocks.{l}.{s}");
		let norm = vec![from("norm.weight"), from("norm.bias")];
		add(to("norm"), &[2, EDGE], rows(), norm);
		let n = EDGE_TAPS * EDGE;
		add(to("conv"), &[EDGE, n], make(n), vec![from("conv.weight")]);
		add(to("conv.bias"), &[EDGE], rows(), vec![from("conv.bias")]);
		add(to("mix"), &[EDGE, EDGE], rows(), vec![from("pw.weight")]);
		add(to("mix.bias"), &[EDGE], rows(), vec![from("pw.bias")]);
	}
	add("edge.out".into(), &[2, EDGE], rows(), edge("out.weight"));
	add("edge.out.bias".into(), &[2], rows(), edge("out.bias"));
	v
}

/// Read the checkpoint of the directory `dir`; `step(i, n)` comes when `i` of `n` parts are there.
pub fn read(dir: &Path, step: &mut dyn FnMut(usize, usize)) -> Result<Stored, String> {
	let _s = span(|| "asr: checkpoint".into());
	check(dir)?;
	// (the folder has another file of that kind, scales for products of 8 bits)
	let ck = Checkpoint::open_file(&dir.join("model.safetensors"))?;
	Stored::read(&ck, plan(), step)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// BF16 bytes of values that it has.
	fn raw(v: impl IntoIterator<Item = f32>) -> Vec<u8> {
		let two = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
		v.into_iter().flat_map(two).collect()
	}

	#[test]
	fn a_batch_norm_is_part_of_its_convolution() {
		// taps c + 1, bias 3, weight 2, bias 5, mean 1, variance 4
		let taps = (0..E * TAPS).map(|i| (i / TAPS % 4 + 1) as f32);
		let rest = [3.0f32, 2.0, 5.0, 1.0, 4.0];
		let rest = rest.into_iter().flat_map(|v| std::iter::repeat_n(v, E));
		let raw = raw(taps.chain(rest));
		let mut row = vec![0f32; E];
		over_time(&raw, 4, &mut row);
		assert!((row[6] - 3.0).abs() < 1e-4, "{}", row[6]);
		over_time(&raw, TAPS, &mut row);
		assert!((row[6] - 7.0).abs() < 1e-4, "{}", row[6]);
	}

	#[test]
	fn values_find_their_places() {
		let all = raw((0..64 * EDGE_TAPS).map(|i| (i % 128) as f32));
		// (channel 9, tap 2 of the first row of 64 channels)
		let mut row = vec![0f32; 64 * EDGE_TAPS];
		over_frames(&all, 0, &mut row);
		assert_eq!(row[2 * 64 + 9], (9 * EDGE_TAPS + 2) as f32);
		let all = raw((0..FLAT).map(|i| (i % 128) as f32));
		let mut row = vec![0f32; FLAT];
		flat(&all, 0, &mut row);
		// (band 3 of channel 5)
		assert_eq!(row[3 * C + 5], (5 * 16 + 3) as f32);
	}
}
