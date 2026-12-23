//! The sizes of the model's transformers, all of the `qwen3_5` family.

use cardbuild::refm::{Dims, CONV, D, DA, EPS, HK, RD, THETA};
use cardbuild::st::Json;

/// Those of the transformer that `c` describes; an error for one of other sizes than the kernels
/// take.
pub fn dims(c: &Json) -> Result<Dims, String> {
	let num = |k: &str| c.get(k).and_then(Json::num);
	let n = |k: &str| {
		num(k)
			.map(|v| v as usize)
			.ok_or_else(|| format!("config.json: no {k}"))
	};
	for (k, want) in [
		("linear_num_key_heads", HK),
		("linear_key_head_dim", D),
		("linear_value_head_dim", D),
		("linear_conv_kernel_dim", CONV),
		("head_dim", DA),
	] {
		if n(k)? != want {
			return Err(format!("config.json: {k} is {}, expected {want}", n(k)?));
		}
	}
	let rope = c
		.get("rope_parameters")
		.ok_or("config.json: no rope_parameters")?;
	let rf = |k: &str| rope.get(k).and_then(Json::num);
	if num("rms_norm_eps").map(|v| v as f32) != Some(EPS)
		|| rf("rope_theta") != Some(THETA)
		|| rf("partial_rotary_factor") != Some(RD as f64 / DA as f64)
	{
		return Err("config.json: another norm epsilon or rotary embedding".into());
	}
	let d = Dims {
		w: n("hidden_size")?,
		ff: n("intermediate_size")?,
		nl: n("num_hidden_layers")?,
		h: n("linear_num_value_heads")?,
		hq: n("num_attention_heads")?,
		hkv: n("num_key_value_heads")?,
		every: num("full_attention_interval").map_or(4, |v| v as usize),
	};
	let fits = d.every > 0
		&& d.nl.is_multiple_of(d.every)
		&& d.h.is_multiple_of(HK)
		&& d.hkv > 0
		&& d.hq.is_multiple_of(d.hkv)
		&& d.hq * DA == d.h * D
		&& d.w.is_multiple_of(1024)
		&& d.ff.is_multiple_of(256);
	let types = c.get("layer_types").map_or(&[][..], Json::arr);
	let kinds = types
		.iter()
		.enumerate()
		.all(|(l, t)| (t.str() == Some("full_attention")) == d.is_attn(l));
	match fits && kinds {
		true => Ok(d),
		false => Err("config.json: sizes the kernels do not take".into()),
	}
}
