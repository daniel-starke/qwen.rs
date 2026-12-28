//! The checkpoint's `config.json`. The kernels are written for the sizes of the one model there is, so
//! that a checkpoint of others is refused, the smaller sibling's too.

use std::path::Path;

use cardbuild::st::{parse_json, Json};

/// The encoder: hidden size, feed-forward width, heads, a head's width, blocks.
pub const E: usize = 1280;
pub const EF: usize = 3840;
pub const EH: usize = 8;
pub const ED: usize = E / EH;
pub const BLOCKS: usize = 48;
/// Taps of its convolutions over time.
pub const TAPS: usize = 9;
/// Channels of the convolutions before it, and frames of the features for one of its own.
pub const C: usize = 256;
pub const SHRINK: usize = 8;

/// The decoder: hidden size, feed-forward width, heads of the queries, those of the keys and values of the
/// tokens (the sound's have as many as the queries), a head's width, layers.
pub const W: usize = 1024;
pub const FF: usize = 3072;
pub const HQ: usize = 8;
pub const HKV: usize = 4;
pub const DA: usize = 128;
pub const LAYERS: usize = 8;
/// The layer and the head whose attention tells best which part of the sound a token is written from.
pub const SEEN_BY: [usize; 2] = [5, 7];
/// Tokens, and those of a text at most, its prompt included.
pub const VOCAB: usize = 16384;
pub const LONGEST: usize = 512;

/// The labels that the words are timed by, and the last of them, which stands for none.
pub const LABELS: usize = 14965;
pub const BLANK: usize = LABELS - 1;
/// The blocks behind which the labels are read, and the words' starts and ends.
pub const LABELS_AT: usize = 8;
pub const EDGES_AT: usize = 24;
/// The width of the head that finds the starts and ends, its taps, and the frames between two of them by layer.
pub const EDGE: usize = 256;
pub const EDGE_TAPS: usize = 5;
pub const STEPS: [usize; 4] = [1, 2, 4, 8];

/// The RMS norms' epsilon: 1e-6 in a residual that is a 64th.
pub const EPS: f64 = 2.44140625e-10;
/// The base of the rotations, of both parts.
pub const THETA: f64 = 10000.0;
/// The token that ends a text.
pub const END: u32 = 3;

const TYPE: &str = "cohere_asr_v2";

/// Whether `dir` is a checkpoint of Cohere Transcribe 2.
pub fn is_checkpoint(dir: &Path) -> bool {
	let text = std::fs::read(dir.join("config.json"));
	let json = text.ok().and_then(|t| parse_json(&t).ok());
	json.is_some_and(|j| j.get("model_type").and_then(Json::str) == Some(TYPE))
}

/// Whether the checkpoint of `dir` is the one that the kernels are for.
pub fn check(dir: &Path) -> Result<(), String> {
	let p = dir.join("config.json");
	let er = |e: String| format!("{}: {e}", p.display());
	let text = std::fs::read(&p).map_err(|e| er(e.to_string()))?;
	check_json(&parse_json(&text)?).map_err(er)
}

fn check_json(j: &Json) -> Result<(), String> {
	if j.get("model_type").and_then(Json::str) != Some(TYPE) {
		return Err(format!(
			"not a checkpoint of Cohere Transcribe 2 (model_type = {TYPE})"
		));
	}
	let fixed = |part: &str, all: &[(&str, f64)]| {
		let p = match part {
			"" => j,
			_ => j.get(part).ok_or_else(|| format!("no {part}"))?,
		};
		for &(k, want) in all {
			// (the base of the rotations has an object of its own)
			let r = p.get("rope_parameters").and_then(|r| r.get(k));
			let is = p.get(k).or(r).and_then(Json::num);
			let is = is.ok_or_else(|| format!("{part}: no {k}"))?;
			if is != want {
				return Err(format!("{k} is {is}, the kernels are for {want}"));
			}
		}
		Ok(())
	};
	fixed(
		"encoder_config",
		&[
			("hidden_size", E as f64),
			("num_hidden_layers", BLOCKS as f64),
			("num_attention_heads", EH as f64),
			("intermediate_size", EF as f64),
			("rms_norm_eps", EPS),
			("rope_theta", THETA),
			("conv_kernel_size", TAPS as f64),
			("subsampling_factor", SHRINK as f64),
			("subsampling_conv_channels", C as f64),
			("num_mel_bins", crate::mel::BANDS as f64),
		],
	)?;
	fixed(
		"decoder_config",
		&[
			("vocab_size", VOCAB as f64),
			("hidden_size", W as f64),
			("num_hidden_layers", LAYERS as f64),
			("num_attention_heads", HQ as f64),
			("num_key_value_heads", HKV as f64),
			("head_dim", DA as f64),
			("intermediate_size", FF as f64),
			("rms_norm_eps", EPS),
			("rope_theta", THETA),
		],
	)?;
	fixed(
		"alignment_head_config",
		&[
			("word_timestamp_layer", LABELS_AT as f64),
			("vocab_size", LABELS as f64),
			("word_boundary_layer", EDGES_AT as f64),
			("hidden_size", EDGE as f64),
			("kernel_size", EDGE_TAPS as f64),
		],
	)?;
	fixed("", &[("eos_token_id", END as f64)])
}

#[cfg(test)]
mod tests {
	use super::*;

	const GOOD: &str = r#"{"model_type": "cohere_asr_v2", "eos_token_id": 3, "encoder_config": {
		"hidden_size": 1280, "num_hidden_layers": 48, "num_attention_heads": 8, "intermediate_size": 3840,
		"rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_theta": 10000.0}, "conv_kernel_size": 9,
		"subsampling_factor": 8, "subsampling_conv_channels": 256, "num_mel_bins": 128}, "decoder_config": {
		"vocab_size": 16384, "hidden_size": 1024, "num_hidden_layers": 8, "num_attention_heads": 8,
		"num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 3072, "rms_norm_eps": 2.44140625e-10,
		"rope_parameters": {"rope_theta": 10000.0}}, "alignment_head_config": {"word_timestamp_layer": 8,
		"vocab_size": 14965, "word_boundary_layer": 24, "hidden_size": 256, "kernel_size": 5}}"#;

	#[test]
	fn other_sizes_are_refused() {
		let of = |t: &str| check_json(&parse_json(t.as_bytes()).unwrap());
		of(GOOD).unwrap();
		for (from, to, e) in [
			("cohere_asr_v2", "cohere_asr", "not a checkpoint"),
			(
				"\"num_hidden_layers\": 48",
				"\"num_hidden_layers\": 24",
				"num_hidden_layers is 24",
			),
			("\"head_dim\": 128, ", "", "decoder_config: no head_dim"),
			(
				"\"eos_token_id\": 3",
				"\"eos_token_id\": 1",
				"eos_token_id is 1",
			),
		] {
			let got = of(&GOOD.replace(from, to)).unwrap_err();
			assert!(got.contains(e), "{got}");
		}
	}
}
