//! The card file of a build (`model.card`): `arch = qwen4`, `qwen35` for Qwen3.8-27B, or `muse` for
//! Muse-Glimmer-1.5-30B, then
//!
//! | key | value |
//! |---|---|
//! | `weights` | directory of `config.json`, the layers, `mixer` and `head` |
//! | `ngram` | the n-gram table (`qwen4` only) |
//! | `emb` | the token embeddings |
//! | `tokenizer` | directory of `tokenizer.json` |
//! | `mtp` | the MTP layer, for drafts (optional) |
//! | `dflash` | the DFlash2 drafter (optional, not `qwen4`) |
//! | `vision` | the vision tower, for images (optional) |
//! | `loop` | how the middle layers are entered, for a model that runs them more than once (optional, `qwen35` only) |
//! | `gpu` | part of the adapter's name (default: the first discrete GPU) |
//!
//! Or, in place of a card file, the GGUF of Loyal-6GB (`cardbuild::loyal`), which has everything
//! itself but a drafter: `weights` is that file then ([`Config::gguf`]), and `dflash` is
//! [`DFLASH`] beside it, if there is one, or what [`Config::draft_with`] names.

use std::path::{Path, PathBuf};

use tokenizer::Tokenizer;

pub use cardbuild::cardfile::DFLASH;

/// Which layers a model has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Arch {
	/// hyper-connections and routed experts ([`crate::layers`])
	#[default]
	Qwen4,
	/// a plain residual with dense feed-forward parts ([`crate::qwen35`])
	Qwen35,
	/// the same engine, for Muse-Glimmer-1.5-30B
	Muse,
}

impl Arch {
	/// That of the card file at `path` ([`cardbuild::cardfile::kind`]), if it describes a chat
	/// model.
	pub fn of(path: &str) -> Option<Arch> {
		match cardbuild::cardfile::kind(path) {
			Ok(cardbuild::cardfile::Kind::Qwen4) => Some(Arch::Qwen4),
			Ok(cardbuild::cardfile::Kind::Qwen35 | cardbuild::cardfile::Kind::Gguf) => {
				Some(Arch::Qwen35)
			}
			Ok(cardbuild::cardfile::Kind::Muse) => Some(Arch::Muse),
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
				&["mtp", "dflash", "vision", "loop", "gpu"],
			),
			Arch::Muse => (
				&["weights", "emb", "tokenizer"],
				&["dflash", "vision", "gpu"],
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
	pub looped: Option<PathBuf>,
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
			cardbuild::cardfile::Kind::Muse => Arch::Muse,
			cardbuild::cardfile::Kind::Image => return Err(format!("{path}: an image model")),
			cardbuild::cardfile::Kind::Music => return Err(format!("{path}: a music model")),
			cardbuild::cardfile::Kind::Gguf => {
				let beside = Path::new(path).with_file_name(DFLASH);
				return Ok(Config {
					arch: Arch::Qwen35,
					weights: path.into(),
					dflash: beside.is_file().then_some(beside),
					..Config::default()
				});
			}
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
				"loop" => c.looped = Some(p),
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

	/// The GGUF that is the whole model, if it is one.
	pub fn gguf(&self) -> Option<&Path> {
		// (a build's weights are a directory)
		(self.arch == Arch::Qwen35 && self.weights.is_file()).then_some(&self.weights)
	}

	/// Draft with the DFlash2 drafter in the file `p`; for a GGUF, which names none itself.
	pub fn draft_with(&mut self, p: &str) -> Result<(), String> {
		if self.gguf().is_none() {
			return Err(
				"--dflash is for a GGUF; a card file names its drafter (dflash = FILE)".into(),
			);
		}
		if !Path::new(p).is_file() {
			return Err(format!("--dflash {p}: no such file"));
		}
		self.dflash = Some(p.into());
		Ok(())
	}

	/// The model's tokenizer.
	pub fn tokenizer(&self) -> Result<Tokenizer, String> {
		let t = match self.gguf() {
			Some(p) => gguf::parse_file(p)
				.map_err(|e| format!("{}: {e}", p.display()))
				.and_then(|g| cardbuild::loyal::tokenizer(&g)),
			None => Tokenizer::from_hf_json(&self.tokenizer.join("tokenizer.json")),
		};
		t.map_err(|e| format!("tokenizer: {e}"))
	}
}

pub use cardbuild::cardfile::entries;

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_ggufs_drafter_is_beside_it_or_named() {
		let d = std::env::temp_dir().join(format!("ggufcfg-{}", std::process::id()));
		std::fs::create_dir_all(&d).unwrap();
		let p = d.join("m.gguf");
		std::fs::write(&p, b"GGUF").unwrap();
		let s = p.to_str().unwrap();
		let mut c = Config::parse(s).unwrap();
		assert_eq!((c.gguf(), &c.dflash), (Some(p.as_path()), &None));
		assert!(c.draft_with("no such file").is_err());
		let other = d.join("other");
		std::fs::write(&other, "").unwrap();
		c.draft_with(other.to_str().unwrap()).unwrap();
		assert_eq!(c.dflash, Some(other));
		std::fs::write(d.join(DFLASH), "").unwrap();
		assert_eq!(Config::parse(s).unwrap().dflash, Some(d.join(DFLASH)));
		// a card file names its own
		let card = d.join("model.card");
		std::fs::write(
			&card,
			"arch = qwen35\nweights = .\nemb = e\ntokenizer = t\n",
		)
		.unwrap();
		let mut c = Config::parse(card.to_str().unwrap()).unwrap();
		assert!(c.draft_with(s).is_err());
		std::fs::remove_dir_all(&d).unwrap();
	}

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
		for (arch, name) in [
			(Arch::Qwen4, "qwen4"),
			(Arch::Qwen35, "qwen35"),
			(Arch::Muse, "muse"),
		] {
			let (needs, may) = arch.keys();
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
