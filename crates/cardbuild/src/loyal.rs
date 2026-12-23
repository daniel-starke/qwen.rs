//! Loyal-6GB: a Qwen3.8-27B trained to ternary weights, in a GGUF that
//! llama.cpp's `qwen35` reads (with its `prism.hadamard` extension), mapped
//! onto the 27B's sizes ([`Dims`]) and tensors. [`Map::of`] checks every
//! tensor's name, shape and type against those sizes, and the extension's
//! keys: the 400 ternary matrices (TQ1_0) are stored folded, `W H D` for the
//! checkpoint's `W`, `H` the normalized Sylvester-Hadamard transform in
//! blocks of 1024 and `D` a sign vector per input width, so a product takes
//! `D (H x)` in place of `x`; the value heads of a delta-net's rows are in
//! llama.cpp's tiled order (`gdn_v_grouped`). Norms hold 1 + w as llama.cpp
//! stores them, except the delta-nets' gated norm. There is no MTP layer
//! although `block_count` counts one.

#[cfg(feature = "vulkan")]
pub mod reference;

use gguf::{GgmlType, GgufFile, MetadataValue};

use crate::refm::{Dims, CONV, D, DA, EPS, HK, MROPE, RD, THETA};

/// The transform's block.
pub const HAD: usize = 1024;

/// A delta-net layer's tensors (indices into [`GgufFile::tensors`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delta {
	pub norm: usize,
	/// queries, keys, values (`[2 HK D + h D][w]`)
	pub qkv: usize,
	/// the output gate (`[h D][w]`)
	pub z: usize,
	/// the decay and write-strength projections (`[h][w]`, f16)
	pub a: usize,
	pub b: usize,
	/// `-exp(A_log)` and the time-step bias (`[h]`)
	pub a_neg: usize,
	pub dt_bias: usize,
	/// `[2 HK D + h D][CONV]`
	pub conv: usize,
	/// the gated norm's weight (`[D]`, as is: not 1 + w)
	pub ssm_norm: usize,
	/// `[w][h D]`
	pub out: usize,
}

/// An attention layer's tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attn {
	pub norm: usize,
	/// queries and their gates, head by head (`[2 hq DA][w]`)
	pub q: usize,
	pub k: usize,
	pub v: usize,
	pub q_norm: usize,
	pub k_norm: usize,
	/// `[w][hq DA]`
	pub o: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mixer {
	Delta(Delta),
	Attn(Attn),
}

/// A layer: its mixer, then the feed-forward part behind its own norm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
	pub mixer: Mixer,
	pub ff_norm: usize,
	pub gate: usize,
	pub up: usize,
	pub down: usize,
}

/// The file's tensors in the 27B's terms.
#[derive(Debug, Clone, PartialEq)]
pub struct Map {
	pub dims: Dims,
	pub vocab: usize,
	/// the embedding table (Q2_K), the output head (Q3_K), the final norm
	pub embed: usize,
	pub head: usize,
	pub norm: usize,
	pub layers: Vec<Layer>,
	/// the sign vector of each input width of the ternary matrices, +1 / -1
	pub signs: Vec<(usize, Vec<i8>)>,
}

/// The tokenizer in the file `g`.
pub fn tokenizer(g: &GgufFile) -> Result<tokenizer::Tokenizer, String> {
	let strings = |k: &str| -> Result<Vec<String>, String> {
		let s = |v: &MetadataValue| v.as_str().map(str::to_string);
		let v = arr(g, k)?.iter().map(s).collect::<Option<_>>();
		v.ok_or_else(|| format!("{k}: not strings"))
	};
	let types = arr(g, "tokenizer.ggml.token_type")?.iter();
	let types = types.map(|v| v.as_f64().unwrap_or(0.0) as i32).collect();
	tokenizer::Tokenizer::from_lists(
		strings("tokenizer.ggml.tokens")?,
		strings("tokenizer.ggml.merges")?,
		types,
		num(g, "tokenizer.ggml.eos_token_id")? as u32,
	)
}

/// The positions the model of the file `g` was made for.
pub fn trained(g: &GgufFile) -> Result<usize, String> {
	num(g, "qwen35.context_length")
}

fn meta<'a>(g: &'a GgufFile, key: &str) -> Result<&'a MetadataValue, String> {
	g.metadata
		.iter()
		.find(|e| e.key == key)
		.map(|e| &e.value)
		.ok_or_else(|| format!("no {key}"))
}

fn num(g: &GgufFile, key: &str) -> Result<usize, String> {
	meta(g, key)?
		.as_u64()
		.map(|v| v as usize)
		.ok_or_else(|| format!("{key}: not a count"))
}

fn arr<'a>(g: &'a GgufFile, key: &str) -> Result<&'a [MetadataValue], String> {
	match meta(g, key)? {
		MetadataValue::Array { values, .. } => Ok(values),
		_ => Err(format!("{key}: not an array")),
	}
}

impl Map {
	/// The map of `g`; an error names the first key or tensor that differs from what the 27B's
	/// kernels take.
	pub fn of(g: &GgufFile) -> Result<Map, String> {
		let dims = dims_of(g)?;
		let vocab = arr(g, "tokenizer.ggml.tokens")?.len();
		let mut t = Tensors {
			g,
			used: vec![false; g.tensors.len()],
		};
		let (w, ff, h) = (dims.w, dims.ff, dims.h);
		let nqkv = 2 * HK * D + h * D;
		let (embed, head, norm) = (
			t.take("token_embd.weight", &[w, vocab], GgmlType::Q2_K)?,
			t.take("output.weight", &[w, vocab], GgmlType::Q3_K)?,
			t.take("output_norm.weight", &[w], GgmlType::F32)?,
		);
		let mut layers = Vec::with_capacity(dims.nl);
		for l in 0..dims.nl {
			let p = |n: &str| format!("blk.{l}.{n}");
			let mut f = |n: &str, d: &[usize], ty| t.take(&p(n), d, ty);
			let tern = GgmlType::TQ1_0;
			let mixer = if dims.is_attn(l) {
				Mixer::Attn(Attn {
					norm: f("attn_norm.weight", &[w], GgmlType::F32)?,
					q: f("attn_q.weight", &[w, 2 * dims.hq * DA], tern)?,
					k: f("attn_k.weight", &[w, dims.hkv * DA], tern)?,
					v: f("attn_v.weight", &[w, dims.hkv * DA], tern)?,
					q_norm: f("attn_q_norm.weight", &[DA], GgmlType::F32)?,
					k_norm: f("attn_k_norm.weight", &[DA], GgmlType::F32)?,
					o: f("attn_output.weight", &[dims.hq * DA, w], tern)?,
				})
			} else {
				Mixer::Delta(Delta {
					norm: f("attn_norm.weight", &[w], GgmlType::F32)?,
					qkv: f("attn_qkv.weight", &[w, nqkv], tern)?,
					z: f("attn_gate.weight", &[w, h * D], tern)?,
					a: f("ssm_alpha.weight", &[w, h], GgmlType::F16)?,
					b: f("ssm_beta.weight", &[w, h], GgmlType::F16)?,
					a_neg: f("ssm_a", &[h], GgmlType::F32)?,
					dt_bias: f("ssm_dt.bias", &[h], GgmlType::F32)?,
					conv: f("ssm_conv1d.weight", &[CONV, nqkv], GgmlType::F32)?,
					ssm_norm: f("ssm_norm.weight", &[D], GgmlType::F32)?,
					out: f("ssm_out.weight", &[h * D, w], tern)?,
				})
			};
			layers.push(Layer {
				mixer,
				ff_norm: f("post_attention_norm.weight", &[w], GgmlType::F32)?,
				gate: f("ffn_gate.weight", &[w, ff], tern)?,
				up: f("ffn_up.weight", &[w, ff], tern)?,
				down: f("ffn_down.weight", &[ff, w], tern)?,
			});
		}
		if let Some(i) = t.used.iter().position(|u| !u) {
			return Err(format!(
				"{}: a tensor the 27B does not have",
				g.tensors[i].name
			));
		}
		let signs = hadamard(g, &dims)?;
		Ok(Map {
			dims,
			vocab,
			embed,
			head,
			norm,
			layers,
			signs,
		})
	}

	/// The sign vector of input width `k`.
	pub fn signs_of(&self, k: usize) -> &[i8] {
		&self
			.signs
			.iter()
			.find(|s| s.0 == k)
			.expect("a sign vector of every width")
			.1
	}
}

/// The tensors of a file, each taken at most once.
struct Tensors<'a> {
	g: &'a GgufFile,
	used: Vec<bool>,
}

impl Tensors<'_> {
	/// Tensor `name`, of dimensions `dims` (GGUF's order: the row's width first) and type `ty`.
	fn take(&mut self, name: &str, dims: &[usize], ty: GgmlType) -> Result<usize, String> {
		let i = self
			.g
			.tensors
			.iter()
			.position(|t| t.name == name)
			.ok_or_else(|| format!("no {name}"))?;
		let t = &self.g.tensors[i];
		let got: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
		if got != dims || t.ggml_type != ty {
			return Err(format!(
				"{name}: {got:?} {}, expected {dims:?} {}",
				t.ggml_type.name(),
				ty.name()
			));
		}
		if std::mem::replace(&mut self.used[i], true) {
			return Err(format!("{name} twice"));
		}
		Ok(i)
	}
}

/// The 27B's sizes from the `qwen35.*` keys; an error for other sizes than the kernels take, as
/// [`Dims::from_config`] has it.
pub fn dims_of(g: &GgufFile) -> Result<Dims, String> {
	if meta(g, "general.architecture")?.as_str() != Some("qwen35") {
		return Err("general.architecture is not qwen35".into());
	}
	let n = |k: &str| num(g, &format!("qwen35.{k}"));
	let f = |k: &str| {
		meta(g, &format!("qwen35.{k}"))?
			.as_f64()
			.ok_or_else(|| format!("qwen35.{k}: not a number"))
	};
	// (the MTP layer is counted, but its tensors are not in the file)
	let nl = n("block_count")? - n("nextn_predict_layers")?;
	let d = Dims {
		w: n("embedding_length")?,
		ff: n("feed_forward_length")?,
		nl,
		h: n("ssm.time_step_rank")?,
		hq: n("attention.head_count")?,
		hkv: n("attention.head_count_kv")?,
		every: n("full_attention_interval")?,
	};
	for (k, want) in [
		("ssm.group_count", HK),
		("ssm.state_size", D),
		("ssm.conv_kernel", CONV),
		("attention.key_length", DA),
		("attention.value_length", DA),
		("rope.dimension_count", RD),
		("ssm.inner_size", d.h * D),
	] {
		let v = n(k)?;
		if v != want {
			return Err(format!("qwen35.{k} is {v}, expected {want}"));
		}
	}
	let sections: Vec<usize> = arr(g, "qwen35.rope.dimension_sections")?
		.iter()
		.filter_map(|v| v.as_u64())
		.map(|v| v as usize)
		.collect();
	if f("rope.freq_base")? != THETA || sections[..] != [MROPE[0], MROPE[1], MROPE[2], 0] {
		return Err("another rotary embedding".into());
	}
	if f("attention.layer_norm_rms_epsilon")? as f32 != EPS {
		return Err("another norm epsilon".into());
	}
	let rec = arr(g, "qwen35.attention.recurrent_layers")?;
	let kinds =
		(0..d.nl).all(|l| rec.get(l).and_then(MetadataValue::as_bool) == Some(!d.is_attn(l)));
	if d.every == 0 || !d.nl.is_multiple_of(d.every) || !kinds {
		return Err("another order of layers".into());
	}
	if !d.h.is_multiple_of(HK)
		|| d.hq == 0
		|| d.hkv == 0
		|| !d.hq.is_multiple_of(d.hkv)
		|| d.hq * DA != d.h * D
		|| !d.w.is_multiple_of(HAD)
		|| !d.ff.is_multiple_of(HAD)
	{
		return Err("sizes the kernels do not take".into());
	}
	Ok(d)
}

/// The `prism.hadamard` keys: version 1, blocks of [`HAD`] on the input's last dimension, signs
/// after the transform, the value heads grouped as llama.cpp tiles them, every ternary matrix
/// folded and no other tensor, a sign vector of each input width.
fn hadamard(g: &GgufFile, d: &Dims) -> Result<Vec<(usize, Vec<i8>)>, String> {
	let s = |k: &str| meta(g, k).map(|v| v.as_str().unwrap_or(""));
	if num(g, "prism.hadamard.version")? != 1
		|| num(g, "prism.hadamard.block_size")? != HAD
		|| s("prism.hadamard.transform")? != "normalized-sylvester-walsh-hadamard"
		|| s("prism.hadamard.axis")? != "input-last-dimension"
		|| s("prism.hadamard.sign_mode")? != "explicit-post"
		|| meta(g, "prism.hadamard.gdn_v_grouped")?.as_bool() != Some(true)
	{
		return Err("prism.hadamard: another transform".into());
	}
	let mut names: Vec<&str> = arr(g, "prism.hadamard.weight_names")?
		.iter()
		.filter_map(MetadataValue::as_str)
		.collect();
	let mut tern: Vec<&str> = g
		.tensors
		.iter()
		.filter(|t| t.ggml_type == GgmlType::TQ1_0)
		.map(|t| t.name.as_str())
		.collect();
	names.sort_unstable();
	tern.sort_unstable();
	if names != tern {
		return Err("prism.hadamard.weight_names: not the ternary matrices".into());
	}
	let widths: Vec<usize> = arr(g, "prism.hadamard.sign_widths")?
		.iter()
		.filter_map(|v| v.as_u64())
		.map(|v| v as usize)
		.collect();
	let mut want: Vec<usize> = g
		.tensors
		.iter()
		.filter(|t| t.ggml_type == GgmlType::TQ1_0)
		.map(|t| t.dims[0] as usize)
		.collect();
	want.sort_unstable();
	want.dedup();
	let mut sorted = widths.clone();
	sorted.sort_unstable();
	if sorted != want || want.iter().any(|&k| ![d.w, d.h * D, d.ff].contains(&k)) {
		return Err(format!(
			"prism.hadamard.sign_widths {widths:?}, expected {want:?}"
		));
	}
	let values = arr(g, "prism.hadamard.sign_values")?;
	let signs: Vec<i8> = values
		.iter()
		.map(|v| match v.as_f64() {
			Some(1.0) => Ok(1),
			Some(-1.0) => Ok(-1),
			_ => Err(format!("prism.hadamard.sign_values: {}", v.display())),
		})
		.collect::<Result<_, _>>()?;
	if signs.len() != widths.iter().sum::<usize>() {
		return Err(format!(
			"prism.hadamard.sign_values: {} values for widths {widths:?}",
			signs.len()
		));
	}
	let mut at = 0;
	Ok(widths
		.iter()
		.map(|&k| {
			at += k;
			(k, signs[at - k..at].to_vec())
		})
		.collect())
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The file's map, with `QWEN_TEST_LOYAL` = the GGUF:
	/// `cargo test --release -p cardbuild loyal -- --ignored`.
	#[test]
	#[ignore]
	fn the_file_maps_onto_the_27b() {
		let path = std::env::var("QWEN_TEST_LOYAL").expect("set QWEN_TEST_LOYAL");
		let g = gguf::parse_file(&path).unwrap();
		let m = Map::of(&g).unwrap();
		let d = m.dims;
		assert_eq!(
			(d.w, d.ff, d.nl, d.h, d.hq, d.hkv, d.every),
			(5120, 17408, 64, 48, 24, 4, 4)
		);
		assert_eq!(m.vocab, 248320);
		let delta = m
			.layers
			.iter()
			.filter(|l| matches!(l.mixer, Mixer::Delta(_)))
			.count();
		assert_eq!((delta, m.layers.len() - delta), (48, 16));
		assert_eq!(
			m.signs.iter().map(|s| s.0).collect::<Vec<_>>(),
			[5120, 6144, 17408]
		);
		// about half of each +1: no constant vector
		for (k, s) in &m.signs {
			let plus = s.iter().filter(|&&v| v == 1).count();
			assert!(plus > k / 3 && plus < 2 * k / 3, "{k}: {plus} of +1");
		}
		// what the checks catch
		let at = |n: &str| g.tensors.iter().position(|t| t.name == n).unwrap();
		let mut bad = g.clone();
		bad.tensors[at("blk.5.ssm_out.weight")].dims[0] = 5120;
		assert!(Map::of(&bad)
			.unwrap_err()
			.starts_with("blk.5.ssm_out.weight: [5120, 5120]"));
		let mut bad = g.clone();
		bad.tensors[at("blk.3.attn_q.weight")].ggml_type = GgmlType::TQ2_0;
		assert!(Map::of(&bad).is_err());
		let mut bad = g.clone();
		bad.tensors[at("blk.0.ssm_a")].name = "blk.0.extra".into();
		assert_eq!(Map::of(&bad).unwrap_err(), "no blk.0.ssm_a");
		let mut bad = g.clone();
		let mut extra = bad.tensors[at("blk.0.ssm_a")].clone();
		extra.name = "blk.64.ssm_a".into();
		bad.tensors.push(extra);
		assert!(Map::of(&bad)
			.unwrap_err()
			.starts_with("blk.64.ssm_a: a tensor"));
		let mut bad = g.clone();
		let e = bad
			.metadata
			.iter_mut()
			.find(|e| e.key == "prism.hadamard.weight_names")
			.unwrap();
		if let MetadataValue::Array { values, .. } = &mut e.value {
			values.pop();
		}
		assert!(Map::of(&bad).unwrap_err().contains("weight_names"));
	}
}
