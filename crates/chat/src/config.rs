//! The card file of a build (`model.card`): `arch = qwen4`, or `qwen35` for Qwen3.8-27B, then
//!
//! | key | value |
//! |---|---|
//! | `weights` | directory of `config.json`, the layers, `mixer` and `head` |
//! | `ngram` | the n-gram table (`qwen4` only) |
//! | `emb` | the token embeddings |
//! | `tokenizer` | directory of `tokenizer.json` |
//! | `mtp` | the MTP layer, for drafts (optional) |
//! | `dflash` | the DFlash2 drafter (optional, `qwen35` only) |
//! | `vision` | the vision tower, for images (optional) |
//! | `gpu` | part of the adapter's name (default: the first discrete GPU) |

use std::path::PathBuf;

/// Which layers a model has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Arch {
	/// hyper-connections and routed experts ([`crate::layers`])
	#[default]
	Qwen4,
	/// a plain residual with dense feed-forward parts ([`crate::qwen35`])
	Qwen35,
}

impl Arch {
	/// That of the card file at `path` ([`cardbuild::cardfile::kind`]), if it describes a chat
	/// model.
	pub fn of(path: &str) -> Option<Arch> {
		match cardbuild::cardfile::kind(path) {
			Ok(cardbuild::cardfile::Kind::Qwen4) => Some(Arch::Qwen4),
			Ok(cardbuild::cardfile::Kind::Qwen35) => Some(Arch::Qwen35),
			_ => None,
		}
	}

	/// The keys a card file of this arch has besides `arch`: those it needs, and
	/// those it may have.
	pub fn keys(self) -> (&'static [&'static str], &'static [&'static str]) {
		match self {
			Arch::Qwen4 => (
				&["weights", "ngram", "emb", "tokenizer"],
				&["mtp", "vision", "gpu"],
			),
			Arch::Qwen35 => (
				&["weights", "emb", "tokenizer"],
				&["mtp", "dflash", "vision", "gpu"],
			),
		}
	}
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
	pub arch: Arch,
	pub weights: PathBuf,
	pub ngram: PathBuf,
	pub emb: PathBuf,
	pub tokenizer: PathBuf,
	pub mtp: Option<PathBuf>,
	pub dflash: Option<PathBuf>,
	pub vision: Option<PathBuf>,
	pub gpu: Option<String>,
}

/// True when the card file at `path` describes a model for the discrete GPU alone.
pub fn is_card(path: &str) -> bool {
	Arch::of(path).is_some()
}

impl Config {
	pub fn parse(path: &str) -> Result<Config, String> {
		let arch = match cardbuild::cardfile::kind(path)? {
			cardbuild::cardfile::Kind::Qwen4 => Arch::Qwen4,
			cardbuild::cardfile::Kind::Qwen35 => Arch::Qwen35,
			cardbuild::cardfile::Kind::Image => return Err(format!("{path}: an image model")),
		};
		let mut c = Config {
			arch,
			..Config::default()
		};
		let (needs, may) = arch.keys();
		let mut seen = Vec::new();
		for (k, v, p) in entries(path)? {
			if k == "arch" {
				continue;
			}
			if !needs.contains(&k.as_str()) && !may.contains(&k.as_str()) {
				return Err(format!("{path}: unknown key {k}"));
			}
			match k.as_str() {
				"weights" => c.weights = p,
				"ngram" => c.ngram = p,
				"dflash" => c.dflash = Some(p),
				"emb" => c.emb = p,
				"tokenizer" => c.tokenizer = p,
				"mtp" => c.mtp = Some(p),
				"vision" => c.vision = Some(p),
				"gpu" => c.gpu = Some(v),
				_ => unreachable!("a declared key without a field: {k}"),
			}
			seen.push(k);
		}
		if let Some(k) = needs.iter().find(|k| !seen.iter().any(|s| s == *k)) {
			return Err(format!("{path}: no {k}"));
		}
		Ok(c)
	}
}

pub use cardbuild::cardfile::entries;

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_builders_file_parses() {
		let d = std::env::temp_dir().join(format!("q4cfg-{}", std::process::id()));
		std::fs::create_dir_all(&d).unwrap();
		std::fs::write(d.join("mtp.safetensors"), "").unwrap();
		cardbuild::qwen4::describe(&d, "a model").unwrap();
		let p = d.join("model.card");
		let s = p.to_str().unwrap();
		let c = Config::parse(s).unwrap();
		assert!(is_card(s) && c.arch == Arch::Qwen4);
		assert_eq!(c.ngram, d.join("ngram.bf16"));
		assert_eq!(c.mtp, Some(d.join("mtp.safetensors")));
		assert_eq!((c.vision, c.gpu), (None, None));
		for (t, e) in [
			("arch = qwen4\nfoo = 1", "unknown key foo"),
			("arch = qwen4\nweights = .", "no ngram"),
			("arch = qwen35\nngram = x", "unknown key ngram"),
			("arch = qwen35\nweights = .", "no emb"),
			(
				"arch = qwen4\nweights=.\nngram=n\nemb=e\ntokenizer=t\ndflash=d",
				"unknown key dflash",
			),
		] {
			std::fs::write(&p, t).unwrap();
			assert!(Config::parse(s).unwrap_err().contains(e), "{t}");
		}
		// every key an arch declares is read
		for arch in [Arch::Qwen4, Arch::Qwen35] {
			let (needs, may) = arch.keys();
			let name = ["qwen4", "qwen35"][(arch == Arch::Qwen35) as usize];
			let mut t = format!("arch = {name}\n");
			for k in needs.iter().chain(may) {
				t += &format!("{k} = {k}\n");
			}
			std::fs::write(&p, t).unwrap();
			let c = Config::parse(s).unwrap();
			assert_eq!(
				(c.arch, c.emb, c.gpu.as_deref()),
				(arch, d.join("emb"), Some("gpu"))
			);
		}
		std::fs::remove_dir_all(&d).unwrap();
	}
}
