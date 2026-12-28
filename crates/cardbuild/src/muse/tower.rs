//! The file of Muse-Glimmer's vision tower and projection, for the discrete GPU's kernels
//! (`chat::vision`), in the form of [`crate::qwen4::tower`]:
//!
//! | tensor | content |
//! |---|---|
//! | `pos` `F32` `[1024][1536]` | the learned position grid |
//! | `patch`, `patch.norm` | the patch embedding, a still image's two frames added up, and the norm behind it |
//! | `blocks.L.norm1`, `.q`, `.k`, `.v`, `.out`, `.norm2`, `.up`, `.down` | block `L` |
//! | `merger.norm`, `merger.1`, `merger.2`, `merger.3` | the last norm, the projection's matrices |
//!
//! `merger.1` takes the four patches of a token one after the other, while the checkpoint has the four
//! values of a channel side by side: its columns are in another order here. The model normalizes what
//! `merger.3` gives as it does its token embeddings.

use std::path::Path;

use vision::{Rules, VisionConfig};

use crate::qwen4::file::{self, Tensor};
use crate::qwen4::tower::{mat, norm, DENSE, FORMAT};
use crate::st::{parse_json, Checkpoint, Json};
use crate::vis::cfg_text;

/// Values of a patch with zeros behind them: the kernels take 16 at once.
pub const PATCH: usize = 592;
/// Patches of a window's side: as many as the position grid has.
pub const WINDOW: usize = 32;
/// Every so many blocks, and in the last one, all patches see each other.
pub const EVERY: usize = 4;
/// Width between the projection's matrices.
pub const INNER: usize = 4096;

/// The tower's sizes and the tokens an image may have, from `config.json` and `processor_config.json`;
/// an error that names the entry for a tower that is built otherwise.
pub fn config(ck: &Checkpoint) -> Result<(VisionConfig, usize), String> {
	let c = ck
		.config
		.get("vision_config")
		.ok_or("config.json: no vision_config")?;
	let n = |j: &Json, k: &str| {
		let v = j.get(k).and_then(Json::num);
		v.ok_or_else(|| format!("no {k}"))
	};
	let p = ck.dir.join("processor_config.json");
	let er = |e: String| format!("{}: {e}", p.display());
	let all = std::fs::read(&p).map_err(|e| er(e.to_string()))?;
	let all = parse_json(&all)?;
	let images = all
		.get("image_processor")
		.ok_or_else(|| er("no image_processor".into()))?;
	let wide = ck.config.get("text_config").unwrap_or(&Json::Null);
	for (j, k, want) in [
		(c, "patch_temporal", 2.0),
		(c, "pos_emb_height", WINDOW as f64),
		(c, "pos_emb_width", WINDOW as f64),
		(c, "layer_norm_eps", 1e-5),
		(&ck.config, "projector_hidden_size", INNER as f64),
		(
			c.get("rope_parameters").unwrap_or(&Json::Null),
			"rope_theta",
			1e4,
		),
		(images, "patch_size", n(c, "patch_size")?),
		(images, "merge_size", n(c, "merge_size")?),
		// (Lanczos)
		(images, "resample", 1.0),
	] {
		let v = n(j, k)?;
		if v != want {
			return Err(format!("vision tower: {k} is {v}, expected {want}"));
		}
	}
	// (rows before columns; version 1.0 has them exchanged)
	if !matches!(c.get("use_ij_pos_encoding"), Some(Json::Bool(true))) {
		return Err("config.json: use_ij_pos_encoding is not true".into());
	}
	let layers = n(c, "num_hidden_layers")? as usize;
	let types = c.get("layer_types").map_or(&[][..], Json::arr);
	let whole = |l: usize| l % EVERY == EVERY - 1 || l + 1 == layers;
	let right = |(l, t): (usize, &Json)| (t.str() == Some("full_attention")) == whole(l);
	if types.len() != layers || !types.iter().enumerate().all(right) {
		return Err("config.json: other blocks of the vision tower see all patches".into());
	}
	let three = |k: &str| -> Result<[f32; 3], String> {
		let v = images.get(k).map_or(&[][..], Json::arr).iter();
		let v: Vec<f32> = v.filter_map(Json::num).map(|v| v as f32).collect();
		v.try_into().map_err(|_| er(format!("no {k}")))
	};
	let u = |k: &str| n(c, k).map(|v| v as usize);
	let c = VisionConfig {
		rules: Rules::Muse,
		image_size: 0,
		patch_size: u("patch_size")?,
		n_embd: u("hidden_size")?,
		n_ff: u("intermediate_size")?,
		n_layer: layers,
		n_head: u("num_attention_heads")?,
		proj_dim: n(wide, "hidden_size")? as usize,
		merge_size: u("merge_size")?,
		eps: 1e-5,
		mean: three("image_mean")?,
		std: three("image_std")?,
		n_pos: WINDOW * WINDOW,
	};
	Ok((c, n(images, "max_image_tokens")? as usize))
}

/// `w` `[rows][4 e]` with the columns of a token's patches one after the other instead of side by side.
fn by_patch(w: &[f32], e: usize) -> Vec<f32> {
	let mut o = Vec::with_capacity(w.len());
	for row in w.chunks_exact(4 * e) {
		for p in 0..4 {
			o.extend(row[p..].iter().step_by(4));
		}
	}
	o
}

/// Write the tower of `ck` to `p`.
pub fn write(ck: &Checkpoint, p: &Path) -> Result<(), String> {
	let (c, most) = config(ck)?;
	let (e, ff) = (c.n_embd, c.n_ff);
	let t = "model.vision_tower";
	// a matrix without a bias has one of zeros
	let put = |name: &str, w: &[f32], b: Option<Vec<f32>>, k: usize, room: usize| {
		let b = b.unwrap_or_else(|| vec![0.0; w.len() / k]);
		mat(name, (w, &b), k, DENSE, (k, room))
	};
	let both = |name: &str, from: &str| -> Result<Tensor, String> {
		let v = |s: &str| ck.vec(&format!("{t}.{from}.{s}"), e);
		Ok(norm(name, &v("weight")?, &v("bias")?))
	};
	let embedder = format!("{t}.patch_embedder");
	let table = format!("{embedder}.position_embedding_table.weight");
	let mut ts = vec![Tensor::f32(
		"pos",
		&[c.n_pos, e],
		&ck.mat(&table, c.n_pos, e)?,
	)];
	// (frame by frame, both the same for a still image)
	let plen = 3 * c.patch_size * c.patch_size;
	let w = ck.mat(&format!("{embedder}.patch_embedding.weight"), e, 2 * plen)?;
	let w = w.chunks_exact(2 * plen).flat_map(|r| {
		let (a, b) = r.split_at(plen);
		a.iter().zip(b).map(|(a, b)| a + b)
	});
	ts.extend(put("patch", &w.collect::<Vec<_>>(), None, plen, PATCH));
	ts.push(both("patch.norm", "ln_pre")?);
	for l in 0..c.n_layer {
		for i in ["norm1", "norm2"] {
			ts.push(both(
				&format!("blocks.{l}.{i}"),
				&format!("layers.{l}.{i}"),
			)?);
		}
		for (to, from, rows, k) in [
			("q", "attn.q_proj", e, e),
			("k", "attn.k_proj", e, e),
			("v", "attn.v_proj", e, e),
			("out", "attn.proj", e, e),
			("up", "mlp.fc1", ff, e),
			("down", "mlp.fc2", e, ff),
		] {
			let from = format!("{t}.layers.{l}.{from}");
			let w = ck.mat(&format!("{from}.weight"), rows, k)?;
			let b = ck.vec(&format!("{from}.bias"), rows)?;
			ts.extend(put(&format!("blocks.{l}.{to}"), &w, Some(b), k, k));
		}
	}
	ts.push(both("merger.norm", "ln_post")?);
	let m = |n: &str, rows: usize, k: usize| ck.mat(&format!("model.{n}.weight"), rows, k);
	let w = by_patch(&m("vision_adapter.fc1", INNER, 4 * e)?, e);
	ts.extend(put("merger.1", &w, None, 4 * e, 4 * e));
	let w = m("vision_adapter.fc2", INNER, INNER)?;
	ts.extend(put("merger.2", &w, None, INNER, INNER));
	let w = m("vision_projection", c.proj_dim, INNER)?;
	ts.extend(put("merger.3", &w, None, INNER, INNER));
	let config = cfg_text(&c, crate::vis::S) + &format!("least = 1\nmost = {most}\n");
	let config = config.replace('\n', "\\n");
	file::write(p, &[("format", FORMAT.into()), ("config", config)], &ts)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_tokens_patches_come_one_after_the_other() {
		// channel c of patch p is 10 c + p
		let row: Vec<f32> = (0..3)
			.flat_map(|c| (0..4).map(move |p| (10 * c + p) as f32))
			.collect();
		let want = [0, 10, 20, 1, 11, 21, 2, 12, 22, 3, 13, 23].map(|v| v as f32);
		assert_eq!(
			by_patch(&[&row[..], &row].concat(), 3),
			[want, want].concat()
		);
	}
}
