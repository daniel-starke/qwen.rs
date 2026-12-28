//! What the model of a card file is, read once: its layers, chat format, name, the
//! positions it was made for, about how fast its prefill is, and what it may draft
//! with and see.

use std::path::Path;

use cardbuild::qwen4::{CONFIG, MODELS};
use cardbuild::st::parse_json;

use tokenizer::chat::Family;

use crate::config::{Arch, Config};

/// Qwen3.8-27B's prefill, about, tokens a second.
const QWEN35_RATE: f64 = 1500.0;
/// Loyal-6GB's.
const LOYAL_RATE: f64 = 2000.0;
/// Muse-Glimmer-1.5-30B's.
const MUSE_RATE: f64 = 2500.0;

/// The model of a card file.
#[derive(Debug, Clone)]
pub struct Model {
	/// The card file.
	pub path: String,
	pub config: Config,
	/// The name the APIs and the CLI show.
	pub name: &'static str,
	/// How a chat becomes its prompt.
	pub chat: Family,
	/// The positions it was made for (`max_position_embeddings`).
	pub trained: usize,
	/// About what the prefill reaches, tokens a second: what recomputing a
	/// prefix costs the prefix cache.
	pub rate: f64,
}

impl Model {
	/// The model of the card file at `path`, and its weights' `config.json`.
	pub fn open(path: &str) -> Result<Model, String> {
		let config = Config::parse(path)?;
		if let Some(p) = config.gguf() {
			let er = |e: String| format!("{path}: {e}");
			let g = gguf::parse_file(p).map_err(|e| er(e.to_string()))?;
			cardbuild::loyal::Map::of(&g).map_err(er)?;
			let trained = cardbuild::loyal::trained(&g).map_err(er)?;
			return Ok(Model {
				path: path.to_string(),
				config,
				name: cardbuild::LOYAL_NAME,
				chat: Family::Qwen38,
				trained,
				rate: LOYAL_RATE,
			});
		}
		let p = config.weights.join(CONFIG);
		let er = |e: String| format!("{}: {e}", p.display());
		let text = std::fs::read_to_string(&p).map_err(|e| er(e.to_string()))?;
		let c = parse_json(text.as_bytes()).map_err(er)?;
		let n = c
			.get("text_config")
			.and_then(|t| t.get("max_position_embeddings"))
			.and_then(|v| v.num());
		let trained = n.ok_or_else(|| er("no max_position_embeddings".into()))? as usize;
		let (name, chat, rate) = match config.arch {
			Arch::Qwen35 => (cardbuild::QWEN35_NAME, Family::Qwen38, QWEN35_RATE),
			Arch::Muse => (cardbuild::MUSE_NAME, Family::Muse, MUSE_RATE),
			Arch::Qwen4 => {
				let kind = c.get("model_type").and_then(|v| v.str());
				let m = MODELS.iter().find(|m| Some(m.kind) == kind);
				let m = m.ok_or_else(|| er(format!("{kind:?} is no model of the family")))?;
				(m.name, m.chat, m.rate)
			}
		};
		Ok(Model {
			path: path.to_string(),
			config,
			name,
			chat,
			trained,
			rate,
		})
	}

	/// The vision tower's file, if the model takes images.
	pub fn vision(&self) -> Option<&Path> {
		self.config.vision.as_deref()
	}

	/// Whether the card file names the MTP layer and the DFlash2 drafter.
	pub fn drafters(&self) -> (bool, bool) {
		(self.config.mtp.is_some(), self.config.dflash.is_some())
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_build_says_what_it_is() {
		let d = std::env::temp_dir().join(format!("chatmodel-{}", std::process::id()));
		std::fs::create_dir_all(&d).unwrap();
		std::fs::write(d.join("mtp.safetensors"), "").unwrap();
		cardbuild::qwen4::describe(&d, "a model").unwrap();
		let p = d.join("model.card");
		let s = p.to_str().unwrap();
		for (kind, ctx, name, chat) in [
			("qwen4_moe", 1048576, "Qwen4-35B-A3B", Family::Qwen4),
			("qwen4_exp", 262144, "Qwen3.8-Flash-Next", Family::Qwen38),
		] {
			let json = format!(
				r#"{{"model_type": "{kind}", "text_config": {{"max_position_embeddings": {ctx}}}}}"#
			);
			std::fs::write(d.join(CONFIG), json).unwrap();
			let m = Model::open(s).unwrap();
			assert_eq!((m.name, m.chat, m.trained), (name, chat, ctx));
			assert_eq!(m.drafters(), (true, false));
			assert_eq!(m.vision(), None);
		}
		std::fs::write(&p, "arch = qwen35\nweights = .\nemb = e\ntokenizer = t\n").unwrap();
		std::fs::write(
			d.join(CONFIG),
			r#"{"text_config": {"max_position_embeddings": 262144}}"#,
		)
		.unwrap();
		let m = Model::open(s).unwrap();
		assert_eq!(
			(m.name, m.chat, m.trained),
			("Qwen3.8-27B", Family::Qwen38, 262144)
		);
		std::fs::write(d.join(CONFIG), r#"{"model_type": "llama"}"#).unwrap();
		std::fs::write(
			&p,
			"arch = qwen4\nweights = .\nngram = n\nemb = e\ntokenizer = t\n",
		)
		.unwrap();
		assert!(Model::open(s).is_err());
		std::fs::remove_dir_all(&d).unwrap();
	}
}
