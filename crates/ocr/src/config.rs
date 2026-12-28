//! The checkpoint's `config.json`. The kernels are written for the sizes of the one model there is, so
//! that a checkpoint of others is refused.

use std::path::Path;

use cardbuild::st::{parse_json, Json};

/// The language model: hidden size, feed-forward width, query heads, key / value heads, a head's width.
pub const W: usize = 1536;
pub const FF: usize = 4608;
pub const HQ: usize = 16;
pub const HKV: usize = 8;
pub const DA: usize = 128;
/// Tokens.
pub const VOCAB: usize = 59392;
/// Pairs of a head's channels that turn by the frame, the row and the column of an image's token.
pub const SECTIONS: [usize; 3] = [16, 24, 24];

/// The vision tower: hidden size, feed-forward width, heads, a head's width.
pub const E: usize = 1024;
pub const EF: usize = 4096;
pub const EH: usize = 16;
pub const ED: usize = 64;
/// Pixels of a patch's side, and patches of a token's side.
pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
/// Values of a patch. The kernel that embeds a patch takes the two frames of a still image as one, their
/// weights added up.
pub const PLEN: usize = 3 * PATCH * PATCH;

/// The norms' epsilon, of both parts.
pub const EPS: f64 = 1e-5;
/// The base of the rotations, of both parts.
pub const THETA: f64 = 10000.0;

/// What may differ from one checkpoint to another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
	/// layers of the language model; the MTP layer is the one behind them
	pub layers: usize,
	pub mtp: bool,
	/// positions of a sequence at most
	pub context: usize,
	/// tokens that end a reply
	pub stops: Vec<u32>,
	/// the token that stands for each of an image's
	pub image: u32,
	/// blocks of the tower
	pub blocks: usize,
}

/// Whether `dir` is a checkpoint of GLM-OCR.
pub fn is_checkpoint(dir: &Path) -> bool {
	let text = std::fs::read(dir.join("config.json"));
	let json = text.ok().and_then(|t| parse_json(&t).ok());
	json.is_some_and(|j| j.get("model_type").and_then(Json::str) == Some("glm_ocr"))
}

impl Config {
	pub fn read(dir: &Path) -> Result<Config, String> {
		let p = dir.join("config.json");
		let er = |e: String| format!("{}: {e}", p.display());
		let text = std::fs::read(&p).map_err(|e| er(e.to_string()))?;
		Config::parse(&parse_json(&text)?).map_err(er)
	}

	fn parse(j: &Json) -> Result<Config, String> {
		if j.get("model_type").and_then(Json::str) != Some("glm_ocr") {
			return Err("not a GLM-OCR checkpoint (model_type = glm_ocr)".into());
		}
		let part = |k: &str| j.get(k).ok_or_else(|| format!("no {k}"));
		let (t, v) = (part("text_config")?, part("vision_config")?);
		let num = |j: &Json, k: &str| {
			let n = j.get(k).and_then(Json::num);
			n.ok_or_else(|| format!("no {k}"))
		};
		let fixed = |j: &Json, all: &[(&str, f64)]| {
			for &(k, want) in all {
				let is = num(j, k)?;
				if is != want {
					return Err(format!("{k} is {is}, the kernels are for {want}"));
				}
			}
			Ok(())
		};
		fixed(
			t,
			&[
				("hidden_size", W as f64),
				("intermediate_size", FF as f64),
				("num_attention_heads", HQ as f64),
				("num_key_value_heads", HKV as f64),
				("head_dim", DA as f64),
				("rms_norm_eps", EPS),
				("vocab_size", VOCAB as f64),
			],
		)?;
		fixed(
			v,
			&[
				("hidden_size", E as f64),
				("intermediate_size", EF as f64),
				("num_heads", EH as f64),
				("out_hidden_size", W as f64),
				("patch_size", PATCH as f64),
				("spatial_merge_size", MERGE as f64),
				("temporal_patch_size", 2.0),
				("rms_norm_eps", EPS),
			],
		)?;
		for (part, name) in [(t, "text_config"), (v, "vision_config")] {
			let r = part.get("rope_parameters");
			let r = r.ok_or_else(|| format!("{name}: no rope_parameters"))?;
			fixed(r, &[("rope_theta", THETA)])?;
		}
		let turns = t
			.get("rope_parameters")
			.and_then(|r| r.get("mrope_section"));
		let turns: Vec<f64> = turns
			.map_or(&[][..], Json::arr)
			.iter()
			.filter_map(Json::num)
			.collect();
		if turns != SECTIONS.map(|s| s as f64) {
			return Err(format!(
				"mrope_section is {turns:?}, the kernels are for {SECTIONS:?}"
			));
		}
		let stops = match t.get("eos_token_id") {
			Some(Json::Num(n)) => vec![*n as u32],
			Some(a) => a
				.arr()
				.iter()
				.filter_map(Json::num)
				.map(|n| n as u32)
				.collect(),
			None => Vec::new(),
		};
		if stops.is_empty() {
			return Err("no eos_token_id".into());
		}
		Ok(Config {
			layers: num(t, "num_hidden_layers")? as usize,
			mtp: num(t, "num_nextn_predict_layers").unwrap_or(0.0) == 1.0,
			context: num(t, "max_position_embeddings")? as usize,
			stops,
			image: num(j, "image_token_id")? as u32,
			blocks: num(v, "depth")? as usize,
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	const GOOD: &str = r#"{"model_type": "glm_ocr", "image_token_id": 59280, "text_config": {
		"eos_token_id": [59246, 59253], "head_dim": 128, "hidden_size": 1536, "intermediate_size": 4608,
		"max_position_embeddings": 131072, "num_attention_heads": 16, "num_hidden_layers": 16,
		"num_key_value_heads": 8, "num_nextn_predict_layers": 1, "rms_norm_eps": 1e-05,
		"rope_parameters": {"mrope_section": [16, 24, 24], "rope_theta": 10000}, "vocab_size": 59392},
		"vision_config": {"depth": 24, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16,
		"out_hidden_size": 1536, "patch_size": 14, "rms_norm_eps": 1e-05, "spatial_merge_size": 2,
		"temporal_patch_size": 2, "rope_parameters": {"rope_theta": 10000.0}}}"#;

	#[test]
	fn other_sizes_are_refused() {
		let of = |t: &str| Config::parse(&parse_json(t.as_bytes()).unwrap());
		let c = of(GOOD).unwrap();
		assert_eq!((c.layers, c.mtp, c.blocks), (16, true, 24));
		assert_eq!((c.stops, c.image), (vec![59246, 59253], 59280));
		for (from, to, e) in [
			("\"glm_ocr\"", "\"glm4v\"", "not a GLM-OCR"),
			("4608", "4096", "intermediate_size is 4096"),
			("[16, 24, 24]", "[8, 12, 12]", "mrope_section"),
			("\"depth\": 24, ", "", "no depth"),
			(
				"\"rope_theta\": 10000.0",
				"\"rope_theta\": 1.0",
				"rope_theta is 1",
			),
		] {
			let got = of(&GOOD.replace(from, to)).unwrap_err();
			assert!(got.contains(e), "{got}");
		}
	}
}
