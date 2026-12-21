//! The `qwen4` family (Qwen3.8-Flash-Next, Qwen4-35B-A3B): its float
//! reference ([`refm`], the counterpart of the 27B's [`crate::refm`]), its
//! reference points ([`refpts`]), the PLE layer's n-gram table ([`ngram`]),
//! the rotary positions of a sequence with images ([`mrope`]) and a simulation
//! of the experts kept in VRAM ([`expuse`]).

pub mod expuse;
pub mod mrope;
pub mod ngram;
pub mod refm;
pub mod refpts;

use crate::say;
use crate::st::Checkpoint;

/// Flash-Next's sizes (`config.json` of `Qwen/Qwen3.8-Flash-Next`), which
/// its float reference has as constants; the card takes every model's from
/// its config ([`refm::Dims`]).
pub const W: usize = 2560;
/// Hyper-connection streams; the residual is `[HC][W]`.
pub const HC: usize = 4;
pub const HC_RANK: usize = 320;
pub const NL: usize = 48;
pub const VOCAB: usize = 248320;
pub const EOS: u32 = 248044;
/// Layer index (0-based) of the PLE layer.
pub const PLE_LAYER: usize = 1;

/// True when the checkpoint is Qwen3.8-Flash-Next (`model_type` `qwen4_exp`).
pub fn is_flash(ck: &Checkpoint) -> bool {
	ck.config.get("model_type").and_then(|v| v.str()) == Some("qwen4_exp")
}

/// `OUT/ngram.bf16`: the PLE layer's n-gram table, its checkpoint shards
/// concatenated (rows of `dim` BF16; ~102 GB for Flash-Next, 41 GB for Qwen4).
pub(crate) fn step_ngram(
	out: &std::path::Path,
	ck: &Checkpoint,
	dim: usize,
) -> Result<std::path::PathBuf, String> {
	use std::io::Write;
	let p = out.join("ngram.bf16");
	let pre = format!(
		"model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_",
		PLE_LAYER
	);
	let mut names = Vec::new();
	while ck.has(&format!("{pre}{}.weight", names.len())) {
		names.push(format!("{pre}{}.weight", names.len()));
	}
	let mut total = 0u64;
	for n in &names {
		if ck.dtype(n)? != "BF16" || ck.shape(n)?[1] != dim {
			return Err(format!("{n}: not BF16 rows of {dim}"));
		}
		total += (ck.shape(n)?[0] * dim * 2) as u64;
	}
	if p.metadata().map(|m| m.len() == total).unwrap_or(false) {
		return Ok(p);
	}
	say(&format!(
		"n-gram table: {} shards, {:.1} GB",
		names.len(),
		total as f64 / 1e9
	));
	let tmp = p.with_extension("tmp");
	let mut f = std::io::BufWriter::with_capacity(
		1 << 20,
		std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?,
	);
	for n in &names {
		ck.copy_raw(n, &mut f)?;
	}
	f.flush().map_err(|e| e.to_string())?;
	drop(f);
	std::fs::rename(&tmp, &p).map_err(|e| format!("{}: {e}", p.display()))?;
	Ok(p)
}
