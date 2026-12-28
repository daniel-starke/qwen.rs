//! The model family's sizes from `config.json`.

/// A `config.json` of the `qwen4` family with the sizes of `d`.
fn qwen4_config(d: &crate::flash::refm::Dims, heads: usize) -> crate::st::Json {
	let types: Vec<&str> = (0..d.nl)
		.map(|l| ["\"linear_attention\"", "\"full_attention\""][(l % 4 == 3) as usize])
		.collect();
	let s = format!(
		r#"{{"text_config": {{"hidden_size": {}, "num_hidden_layers": {}, "hc_lowrank": {},
		"linear_num_value_heads": {}, "num_attention_heads": {}, "num_experts": {},
		"num_experts_per_tok": {}, "moe_intermediate_size": {fe}, "vocab_size": {},
		"ngram_vocab_size_base": {}, "hc_count": 4, "linear_num_key_heads": 16,
		"linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
		"num_key_value_heads": {heads}, "head_dim": 256, "indexer_n_heads": 4,
		"indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
		"indexer_budget": 2048, "shared_expert_intermediate_size": {fe}, "ple_embed_dim": {w},
		"ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
		"eos_token_id": 248044, "rms_norm_eps": 1e-06, "output_gate_type": "sigmoid",
		"rope_parameters": {{"rope_theta": 10000000, "partial_rotary_factor": 0.25}},
		"ple_layer_ids": [2], "layer_types": [{}]}}}}"#,
		d.w,
		d.nl,
		d.rank,
		d.h,
		d.hq,
		d.ne,
		d.topk,
		d.vocab,
		d.ngram_base,
		types.join(","),
		fe = d.fe,
		w = d.w,
	);
	crate::st::parse_json(s.as_bytes()).unwrap()
}

#[test]
fn qwen4_dims_come_from_the_config() {
	use crate::flash::refm::{Dims, HCW, NQKV};
	let flash = Dims::FLASH_NEXT;
	let qwen4 = Dims {
		w: 2048,
		nl: 40,
		rank: 256,
		h: 32,
		hq: 16,
		ne: 256,
		topk: 8,
		fe: 512,
		vocab: 248320,
		ngram_base: 10_000_000,
	};
	for d in [flash, qwen4] {
		assert_eq!(Dims::from_config(&qwen4_config(&d, 2)), Ok(d));
	}
	assert_eq!((flash.hcw(), flash.nqkv()), (HCW, NQKV));
	assert_eq!((qwen4.hcw(), qwen4.nqkv()), (8192, 8192));
	// a size the code has as a constant
	assert!(Dims::from_config(&qwen4_config(&qwen4, 4))
		.unwrap_err()
		.contains("num_key_value_heads"));
}

/// Unknown steps and a drafter a family cannot take fail before any work, with the list.
#[test]
fn a_family_checks_its_steps() {
	let mut o = crate::Options::new("ck", "out");
	let [q4, q35, muse] = &crate::FAMILIES;
	assert!(q4.check(&o).is_ok() && q35.check(&o).is_ok());
	o.steps = vec!["emb".into(), "ngram".into()];
	assert!(q4.check(&o).is_ok());
	let e = q35.check(&o).unwrap_err();
	assert!(
		e.contains("\"ngram\"") && e.contains("emb,weights,vis,sets"),
		"{e}"
	);
	o.steps = vec!["weight".into()];
	assert!(q4
		.check(&o)
		.unwrap_err()
		.contains("emb,ngram,weights,vis,sets"));
	o.steps.clear();
	o.drafter = Some("dflash".into());
	assert!(q35.check(&o).is_ok() && muse.check(&o).is_ok());
	assert!(q4.check(&o).unwrap_err().contains("--card-drafter"));
	o.drafter = None;
	o.steps = vec!["emb".into(), "weights".into(), "sets".into()];
	assert!(muse.check(&o).is_ok());
}
