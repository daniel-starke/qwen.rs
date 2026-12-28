//! Muse-Glimmer-1.5-30B's language model (`muse_glimmer`): its sizes, read from the checkpoint's
//! `config.json` ([`Dims`]), its float model on the card (`float`), its build (`build`) and the check of
//! that (`check`), its matrices in several formats (`formats`), the weights of its NVFP4 checkpoint
//! ([`nvfp4`]), and its vision tower's file ([`tower`]).
//!
//! A layer is `x += post(attention(pre(x)))`, `x += post(mlp(pre(x)))`. Every [`Dims::every`]th layer
//! sees all positions before a position and does not know how far they are; the others turn queries
//! and keys by their positions and see the last [`Dims::window`].

#[cfg(feature = "vulkan")]
pub mod build;
#[cfg(feature = "vulkan")]
pub mod check;
#[cfg(feature = "vulkan")]
pub mod float;
#[cfg(feature = "vulkan")]
pub mod formats;
pub mod nvfp4;
pub mod tower;

use crate::st::{Checkpoint, Json};

/// Width of an attention head.
pub const DA: usize = 128;
/// Base of the rotary embedding, which turns the first half of a head with the second.
pub const THETA: f64 = 5e5;
/// What the norms add to the mean square: those of the inputs, of a head's queries and keys, of the
/// embeddings and of the output; and those behind the two parts of a layer.
pub const EPS: f32 = 1e-5;
pub const POST_EPS: f32 = 1e-8;
/// Times the normed queries.
pub const QUERY: f32 = 3.87;
/// A logit is `CAP tanh(OUT x / CAP)` of the output head's result `x`.
pub const CAP: f32 = 20.0;
pub const OUT: f64 = 0.19611613513818404;
/// The kernels take the widths in blocks of so many values.
const BLOCK: usize = 512;

/// The sizes of the language model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
	/// hidden size
	pub w: usize,
	/// width of the feed-forward part
	pub ff: usize,
	/// layers
	pub nl: usize,
	/// query heads, key / value heads
	pub hq: usize,
	pub hkv: usize,
	/// the last of so many layers sees all positions
	pub every: usize,
	/// positions that the others see, a position's own among them
	pub window: usize,
	pub vocab: usize,
}

/// Whether `ck` is a checkpoint of the family; [`Dims::of`] tells whether its sizes are taken.
pub fn is_model(ck: &Checkpoint) -> bool {
	ck.config.get("model_type").and_then(Json::str) == Some("muse_glimmer")
}

impl Dims {
	/// The checkpoint's sizes.
	pub fn of(ck: &Checkpoint) -> Result<Dims, String> {
		Dims::from_config(&ck.config)
	}

	/// The sizes in a `config.json`; an error that names the entry for a model that is built
	/// otherwise or has sizes the kernels do not take.
	pub fn from_config(config: &Json) -> Result<Dims, String> {
		let c = config
			.get("text_config")
			.ok_or("config.json: no text_config")?;
		let f = |j: &Json, k: &str| {
			let v = j.get(k).and_then(Json::num);
			v.ok_or_else(|| format!("config.json: no {k}"))
		};
		let n = |k: &str| f(c, k).map(|v| v as usize);
		let rope = c.get("rope_parameters").unwrap_or(&Json::Null);
		for (j, k, want) in [
			(c, "head_dim", DA as f64),
			(c, "rms_norm_eps", 1e-5),
			(c, "post_norm_eps", 1e-8),
			(c, "qk_scale_factor", 3.87),
			(c, "final_logit_softcapping", CAP as f64),
			(c, "output_multiplier", OUT),
			(rope, "rope_theta", THETA),
		] {
			let v = f(j, k)?;
			if v != want {
				return Err(format!("config.json: {k} is {v}, expected {want}"));
			}
		}
		for (j, k, want) in [
			(c, "model_type", "muse_glimmer_text"),
			(c, "hidden_activation", "silu"),
			(rope, "rope_type", "default"),
		] {
			let v = j.get(k).and_then(Json::str).unwrap_or("not there");
			if v != want {
				return Err(format!("config.json: {k} is {v}, expected {want}"));
			}
		}
		for k in ["attention_bias", "tie_word_embeddings"] {
			if !matches!(c.get(k), Some(Json::Bool(false)) | None) {
				return Err(format!("config.json: {k} is not false"));
			}
		}
		let types = c.get("layer_types").map_or(&[][..], Json::arr);
		let all = |t: &Json| t.str() == Some("full_attention");
		let every = types.iter().position(all).map_or(0, |l| l + 1);
		let d = Dims {
			w: n("hidden_size")?,
			ff: n("intermediate_size")?,
			nl: n("num_hidden_layers")?,
			hq: n("num_attention_heads")?,
			hkv: n("num_key_value_heads")?,
			every,
			window: n("sliding_window")?,
			vocab: n("vocab_size")?,
		};
		let turns = c.get("layer_rope_theta").map_or(&[][..], Json::arr);
		if every == 0 || types.len() != d.nl || turns.len() != d.nl {
			return Err(format!(
				"config.json: {} layers with {} layer_types and {} layer_rope_theta, or none that sees all positions",
				d.nl,
				types.len(),
				turns.len()
			));
		}
		for (l, (t, r)) in types.iter().zip(turns).enumerate() {
			let want = match d.global(l) {
				true => ("full_attention", 0.0),
				false => ("sliding_attention", THETA),
			};
			if (t.str(), r.num()) != (Some(want.0), Some(want.1)) {
				return Err(format!(
					"config.json: layer {l} is not {} with a layer_rope_theta of {}, though one layer in {every} sees all positions",
					want.0, want.1
				));
			}
		}
		for (k, v) in [("hidden_size", d.w), ("intermediate_size", d.ff)] {
			if v == 0 || !v.is_multiple_of(BLOCK) {
				return Err(format!(
					"config.json: {k} is {v}, not a multiple of {BLOCK}"
				));
			}
		}
		// (products with f16 weights have results in blocks of 256)
		if d.hkv == 0 || !d.hq.is_multiple_of(d.hkv) || !d.kv().is_multiple_of(256) {
			return Err(format!(
				"config.json: {} query heads and {} key / value heads, which the kernels do not take",
				d.hq, d.hkv
			));
		}
		if d.window == 0 {
			return Err("config.json: sliding_window is 0".into());
		}
		Ok(d)
	}

	/// Whether layer `l` sees all positions.
	pub fn global(&self, l: usize) -> bool {
		l % self.every == self.every - 1
	}

	/// Width of the queries, of the gate and of the attention's result.
	pub fn wo(&self) -> usize {
		self.hq * DA
	}

	/// Width of the keys, and of the values.
	pub fn kv(&self) -> usize {
		self.hkv * DA
	}
}

/// The frequencies of the rotary angles.
pub fn inv_freq() -> [f64; DA / 2] {
	std::array::from_fn(|i| THETA.powf(-(i as f64) / (DA / 2) as f64))
}

#[cfg(test)]
mod tests {
	use super::*;

	/// What counts of the checkpoint's `config.json`, with `edit` applied to its text.
	fn config(edit: impl Fn(String) -> String) -> Result<Dims, String> {
		let list = |all: &str, not: &str| {
			let one = |l: usize| if l % 4 == 3 { all } else { not }.to_string();
			(0..52).map(one).collect::<Vec<_>>().join(", ")
		};
		let t = format!(
			r#"{{"model_type": "muse_glimmer", "text_config": {{
				"attention_bias": false, "final_logit_softcapping": 20.0, "head_dim": 128,
				"hidden_activation": "silu", "hidden_size": 6656, "intermediate_size": 19968,
				"layer_rope_theta": [{}], "layer_types": [{}],
				"model_type": "muse_glimmer_text", "num_attention_heads": 32,
				"num_hidden_layers": 52, "num_key_value_heads": 2,
				"output_multiplier": 0.19611613513818404, "post_norm_eps": 1e-08,
				"qk_scale_factor": 3.87, "rms_norm_eps": 1e-05,
				"rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
				"sliding_window": 2048, "tie_word_embeddings": false, "vocab_size": 202048}}}}"#,
			list("0", "500000.0"),
			list("\"full_attention\"", "\"sliding_attention\"")
		);
		Dims::from_config(&crate::st::parse_json(edit(t).as_bytes())?)
	}

	#[test]
	fn the_sizes_come_from_the_config() {
		let d = config(|t| t).unwrap();
		let want = Dims {
			w: 6656,
			ff: 19968,
			nl: 52,
			hq: 32,
			hkv: 2,
			every: 4,
			window: 2048,
			vocab: 202048,
		};
		assert_eq!(d, want);
		assert_eq!((d.wo(), d.kv()), (4096, 256));
		assert!(!d.global(0) && d.global(3) && d.global(51));
		// (sizes the kernels take are not refused)
		let d = config(|t| t.replace("6656", "5120").replace("2048,", "4096,")).unwrap();
		assert_eq!((d.w, d.window), (5120, 4096));
	}

	/// Each refusal names what it is about.
	#[test]
	fn other_models_are_refused_with_the_reason() {
		for (from, to, why) in [
			("\"head_dim\": 128", "\"head_dim\": 256", "head_dim is 256"),
			(": 6656", ": 6600", "hidden_size is 6600"),
			(": 19968", ": 20000", "intermediate_size is 20000"),
			("_heads\": 2,", "_heads\": 3,", "3 key / value heads"),
			("_heads\": 2,", "_heads\": 1,", "1 key / value heads"),
			("_layers\": 52", "_layers\": 48", "48 layers with 52"),
			("3.87", "4", "qk_scale_factor is 4"),
			("1e-08", "1e-05", "post_norm_eps is 0.00001"),
			(": 20.0", ": 30.0", "final_logit_softcapping is 30"),
			("0.196", "0.25", "output_multiplier is 0.25"),
			("a\": 500000.0", "a\": 10000", "rope_theta is 10000"),
			("\"default\"", "\"yarn\"", "rope_type is yarn"),
			("\"silu\"", "\"gelu\"", "hidden_activation is gelu"),
			("s\": false", "s\": true", "attention_bias is not false"),
			("s\": false, \"v", "s\": true, \"v", "tie_word_embeddings"),
			("window\": 2048", "window\": 0", "sliding_window is 0"),
			("window\": 2048", "windows\": 1", "no sliding_window"),
			("[500000.0,", "[0,", "layer 0 is not sliding"),
			("[\"sliding", "[\"full", "layer 0 is not full"),
			("\"text_config\"", "\"text\"", "no text_config"),
		] {
			let e = config(|t| t.replacen(from, to, 1)).unwrap_err();
			assert!(e.contains(why), "{to}: {e}");
		}
	}
}
