//! Everything a model for the discrete GPU loads, built from its BF16
//! checkpoint (`qcli BF16_DIR --card-build OUT`): see [`build`]. Qwen4-35B-A3B
//! and Qwen3.8-Flash-Next: [`qwen4`]; Qwen3.8-27B: `qwen35`. Besides the
//! builds the crate holds the models' float references ([`refm`],
//! [`flash::refm`]), their reference points ([`flash::refpts`]) and the map
//! of the ternary 27B's GGUF (Loyal-6GB, [`loyal`]). Muse-Glimmer-1.5-30B: [`muse`].

pub mod cardfile;
#[cfg(feature = "vulkan")]
pub mod chains;
pub mod filemap;
pub mod flash;
pub mod gptq;
#[cfg(feature = "vulkan")]
pub mod gpu;
pub mod half;
pub mod la;
pub mod loyal;
pub mod muse;
#[cfg(feature = "vulkan")]
pub mod qwen35;
pub mod qwen4;
pub mod refm;
pub mod search;
pub mod st;
pub mod vis;

use std::path::{Path, PathBuf};

/// Qwen3.8-27B's name, as its build (`qwen35`) and the engine call it.
pub const QWEN35_NAME: &str = "Qwen3.8-27B";
pub const LOYAL_NAME: &str = "Loyal-6GB";
pub const MUSE_NAME: &str = "Muse-Glimmer-1.5-30B";

/// The calibration texts of every model's build: a stretch of source code and
/// one of prose, agentic server code, public-domain poetry (English, German,
/// French), documentation with Python and GLSL, and chats in Qwen4-35B-A3B's
/// own format: with tools and thinking, in English, in 16 other languages.
/// The texts under `calib/` are frozen copies, never edited with the code
/// (see `calib/README.md`): a changed byte changes the calibration, and with
/// it every weight the build derives from it.
pub fn qwen4_calib() -> [&'static str; 7] {
	[
		quant::packed_str!("base.txt"),
		quant::packed_str!("code.txt"),
		quant::packed_str!("poetry.txt"),
		quant::packed_str!("mixed.txt"),
		quant::packed_str!("chat.txt"),
		quant::packed_str!("assist.txt"),
		quant::packed_str!("multi.txt"),
	]
}

/// Muse-Glimmer-1.5-30B's: the same texts, the chats in its own format.
pub fn muse_calib() -> [&'static str; 7] {
	let [base, code, poetry, mixed, ..] = qwen4_calib();
	[
		base,
		code,
		poetry,
		mixed,
		quant::packed_str!("muse_chat.txt"),
		quant::packed_str!("muse_assist.txt"),
		quant::packed_str!("muse_multi.txt"),
	]
}

pub struct Options {
	/// The BF16 checkpoint directory.
	pub src: PathBuf,
	pub out: PathBuf,
	/// Steps to run (empty: all).
	pub steps: Vec<String>,
	/// Use the discrete GPU (a `vulkan` build; else the cores do everything,
	/// the reference).
	pub gpu: bool,
	/// The checkpoint of the model's drafter (`qwen35`, `muse`).
	pub drafter: Option<PathBuf>,
	/// The card rests this long after each matrix of a layer and each layer (`qwen35`, `muse`).
	pub pause: std::time::Duration,
}

impl Options {
	pub fn new(src: &str, out: &str) -> Options {
		Options {
			src: src.into(),
			out: out.into(),
			steps: Vec::new(),
			gpu: true,
			drafter: None,
			pause: std::time::Duration::ZERO,
		}
	}

	pub(crate) fn wants(&self, step: &str) -> bool {
		self.steps.is_empty() || self.steps.iter().any(|s| s == step)
	}
}

/// A family of chat models the build knows: the `arch` its card file names, the
/// steps of its build in order, whether it takes a DFlash2 drafter, which
/// checkpoints are its, whether their sizes are ones the kernels take (else
/// why not), and its build.
pub struct Family {
	pub arch: &'static str,
	pub steps: &'static [&'static str],
	pub drafter: bool,
	pub matches: fn(&st::Checkpoint) -> bool,
	pub sizes: fn(&st::Checkpoint) -> Result<(), String>,
	pub build: fn(&Options, &st::Checkpoint) -> Result<(), String>,
}

/// The families [`build`] builds, in the order it asks them.
pub const FAMILIES: [Family; 3] = [
	Family {
		arch: "qwen4",
		steps: &["emb", "ngram", "weights", "vis", "sets"],
		drafter: false,
		matches: |ck| qwen4::Model::of(ck).is_ok(),
		sizes: |ck| flash::refm::Dims::of(ck).map(|_| ()),
		build: qwen4::build,
	},
	Family {
		arch: "qwen35",
		steps: &["emb", "weights", "vis", "sets"],
		drafter: true,
		matches: qwen35_matches,
		sizes: |ck| refm::Dims::of(ck).map(|_| ()),
		build: qwen35_build,
	},
	Family {
		arch: "muse",
		steps: &["emb", "weights", "vis", "sets"],
		drafter: true,
		matches: muse::is_model,
		sizes: |ck| muse::Dims::of(ck).map(|_| ()),
		build: muse_build,
	},
];

/// Qwen3.8-27B's build runs on the card only.
fn qwen35_matches(ck: &st::Checkpoint) -> bool {
	#[cfg(feature = "vulkan")]
	return qwen35::is_model(ck);
	#[cfg(not(feature = "vulkan"))]
	return {
		let _ = ck;
		false
	};
}

fn qwen35_build(o: &Options, ck: &st::Checkpoint) -> Result<(), String> {
	#[cfg(feature = "vulkan")]
	return qwen35::build::build(o, ck);
	#[cfg(not(feature = "vulkan"))]
	return {
		let _ = (o, ck);
		Err("this build has no feature `vulkan`".into())
	};
}

/// Muse-Glimmer-1.5-30B's, on the card only too.
fn muse_build(o: &Options, ck: &st::Checkpoint) -> Result<(), String> {
	#[cfg(feature = "vulkan")]
	return muse::build::build(o, ck);
	#[cfg(not(feature = "vulkan"))]
	return {
		let _ = (o, ck);
		Err("this build has no feature `vulkan`".into())
	};
}

impl Family {
	/// Whether `o` asks only for what the family has; else the error, with the list.
	pub fn check(&self, o: &Options) -> Result<(), String> {
		if let Some(s) = o.steps.iter().find(|s| !self.steps.contains(&s.as_str())) {
			return Err(format!(
				"--card-steps: {s:?} is not a step of the {} build ({})",
				self.arch,
				self.steps.join(",")
			));
		}
		if o.drafter.is_some() && !self.drafter {
			return Err(format!(
				"--card-drafter: a model of arch {} takes no DFlash2 drafter",
				self.arch
			));
		}
		Ok(())
	}
}

/// True when `path` is the BF16 checkpoint directory.
pub fn is_checkpoint(path: &str) -> bool {
	st::Checkpoint::is_checkpoint(Path::new(path))
}

pub(crate) fn say(m: &str) {
	eprintln!("card-build: {m}");
}

pub(crate) fn mkdir(d: &Path) -> Result<(), String> {
	std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))
}

/// `OUT/tokenizer`: `tokenizer.json` and `tokenizer_config.json` of `src`
/// (what `tokenizer = DIR` of a `model.card` file reads).
/// `OUT/tokenizer` from the checkpoint's directory `src`.
pub fn step_tokenizer(src: &Path, out: &Path) -> Result<tokenizer::Tokenizer, String> {
	let d = out.join("tokenizer");
	mkdir(&d)?;
	for f in ["tokenizer.json", "tokenizer_config.json"] {
		let (a, b) = (src.join(f), d.join(f));
		if !b.exists() {
			std::fs::copy(&a, &b)
				.map_err(|e| format!("{} -> {}: {e}", a.display(), b.display()))?;
		}
	}
	tokenizer::Tokenizer::from_hf_json(&d.join("tokenizer.json"))
		.map_err(|e| format!("tokenizer: {e}"))
}

/// `OUT/emb_table.f16`: `[vocab][width]` f16, row `i` the embedding of token `i`.
pub(crate) fn step_emb(o: &Options, ck: &st::Checkpoint) -> Result<(), String> {
	let p = o.out.join("emb_table.f16");
	let name = "model.language_model.embed_tokens.weight";
	let sh = ck.shape(name)?;
	let (v, w) = (sh[0], sh[1]);
	if p.metadata()
		.map(|m| m.len() == (v * w * 2) as u64)
		.unwrap_or(false)
	{
		return Ok(());
	}
	say("embedding table");
	use std::io::Write;
	let tmp = p.with_extension("tmp");
	let mut f = std::io::BufWriter::new(
		std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?,
	);
	for r0 in (0..v).step_by(4096) {
		let rows = ck.rows(name, r0, (r0 + 4096).min(v))?;
		let b: Vec<u8> = rows
			.iter()
			.flat_map(|&x| half::f16_bits(x as f64).to_le_bytes())
			.collect();
		f.write_all(&b).map_err(|e| e.to_string())?;
	}
	f.flush().map_err(|e| e.to_string())?;
	drop(f);
	std::fs::rename(&tmp, &p).map_err(|e| format!("{}: {e}", p.display()))
}

/// The 27B's calibration texts for the card: [`qwen4_calib`]'s in pieces of
/// [`qwen4::cal::PIECE`] tokens.
pub fn qwen35_calibration(ck: &st::Checkpoint) -> Result<Vec<Vec<u32>>, String> {
	let tok = tokenizer::Tokenizer::from_hf_json(&ck.dir.join("tokenizer.json"))?;
	Ok(qwen4::cal::pieces(&tok, &qwen4_calib()))
}

/// Muse-Glimmer-1.5-30B's: [`muse_calib`]'s in the same pieces, each text behind the token that a text
/// begins with.
pub fn muse_calibration(ck: &st::Checkpoint) -> Result<Vec<Vec<u32>>, String> {
	let tok = tokenizer::Tokenizer::from_hf_json(&ck.dir.join("tokenizer.json"))?;
	Ok(qwen4::cal::pieces(&tok, &muse_calib()))
}

/// Build what `o` asks for. Progress goes to stderr.
pub fn build(o: &Options) -> Result<(), String> {
	let ck = st::Checkpoint::open(&o.src)?;
	let f = FAMILIES.iter().find(|f| (f.matches)(&ck));
	let f = f.ok_or_else(|| format!("{}: no build for the card", o.src.display()))?;
	f.check(o)?;
	(f.sizes)(&ck).map_err(|e| format!("{}: {e}", o.src.display()))?;
	mkdir(&o.out)?;
	(f.build)(o, &ck)
}

/// KL(p || q) and whether the arg max agrees, of two logit rows.
pub fn kl_row(p: &[f32], q: &[f32]) -> (f64, bool) {
	let lsm = |v: &[f32]| -> Vec<f64> {
		let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
		let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
		v.iter().map(|&x| x as f64 - z).collect()
	};
	let (a, b) = (lsm(p), lsm(q));
	let kl = a.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum();
	let am = |v: &[f32]| {
		v.iter()
			.enumerate()
			.max_by(|x, y| x.1.total_cmp(y.1))
			.map(|x| x.0)
	};
	(kl, am(p) == am(q))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod spv_tests {
	/// The committed SPIR-V is built from the committed GLSL (`src/shaders/build.sh`).
	#[test]
	fn spv_current() {
		offload::spvcheck::check(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")).unwrap();
	}
}
