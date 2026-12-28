//! The layers on the card against the host's for models of other sizes: random
//! weights, written and read as a build is.
#![cfg(feature = "vulkan")]

use std::path::{Path, PathBuf};

use cardbuild::flash::refm::{
	Act8, Attn, Delta, Dims, Hc, Layer, Mixer, Moe, Ple, D, DA, HKV, ID, IH,
};
use cardbuild::flash::refpts::Candidate;
use cardbuild::gptq;
use cardbuild::qwen4::cal::Inputs;
use cardbuild::qwen4::layer::{self, Code};
use cardbuild::qwen4::weights::{self, Coded, Cores, DenseScheme, Mat, Routed, Solve};
use cardbuild::qwen4::{layer_path, trellis, Quantized, CONFIG, HEAD, MIXER};
use chat::config::Config;
use chat::layers::{Call, Layers, CHUNK, FEW};
use chat::weights::{Files, Weights};
use offload::card::{Buf, Card, Mem};

type Res<T> = Result<T, String>;

/// Flash-Next's widths and heads, with fewer experts, layers and tokens.
const FLASH: Dims = Dims {
	nl: 4,
	ne: 32,
	vocab: 4096,
	ngram_base: 100,
	..Dims::FLASH_NEXT
};
const QWEN4: Dims = Dims {
	w: 2048,
	rank: 256,
	h: 32,
	hq: 16,
	topk: 8,
	fe: 512,
	..FLASH
};

/// Values around `mid`, `by` apart at most.
fn rnd(n: usize, seed: u64, mid: f32, by: f32) -> Vec<f32> {
	let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
	let mut one = || {
		s ^= s << 13;
		s ^= s >> 7;
		s ^= s << 17;
		mid + ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * by
	};
	(0..n).map(|_| one()).collect()
}

/// Some columns of the first matrix have weights many times the others', as those of real models.
fn hc(d: Dims, seed: u64, inject: bool) -> Hc {
	let w = d.hcw();
	let mut down = rnd(d.rank * w, seed + 1, 0.0, 0.1);
	for r in down.chunks_exact_mut(w) {
		r.iter_mut().step_by(301).for_each(|v| *v *= 15.0);
	}
	Hc {
		d,
		norm: rnd(w, seed, 1.0, 0.2),
		down,
		up: rnd(d.rank * w, seed + 2, 0.0, 0.5),
		inject: inject.then(|| rnd(4 * w, seed + 3, 0.0, 0.1)),
		gain: Vec::new(),
	}
}

fn model_layer(d: Dims, l: usize) -> Layer {
	let (w, s) = (d.w, 100 * l as u64);
	let m = |rows: usize, k: usize, n: u64| rnd(rows * k, s + n, 0.0, 0.07);
	let near1 = |k: usize, n: u64| rnd(k, s + n, 1.0, 0.2);
	let mixer = match l == 3 {
		true => Mixer::Attn(Attn {
			d,
			wq: m(2 * d.hq * DA, w, 1),
			wk: m(HKV * DA, w, 2),
			wv: m(HKV * DA, w, 3),
			qnw: near1(DA, 4),
			knw: near1(DA, 5),
			wo: m(w, d.hq * DA, 6),
			wi: m((IH + 1) * ID, w, 7),
			iqn: near1(ID, 8),
			ikn: near1(ID, 9),
			// (large: the attention must not see it)
			kmean: rnd(HKV * DA, s + 16, 0.0, 8.0),
			turns: None,
		}),
		false => Mixer::Delta(Delta {
			d,
			wqkv: m(d.nqkv(), w, 1),
			wz: m(d.h * D, w, 2),
			wa: m(d.h, w, 3),
			wb: m(d.h, w, 4),
			conv: rnd(d.nqkv() * 4, s + 5, 0.0, 1.0),
			dtb: rnd(d.h, s + 6, 0.0, 1.0),
			acoef: rnd(d.h, s + 7, -0.1, 0.02),
			gnw: near1(D, 8),
			wo: m(w, d.h * D, 9),
		}),
	};
	Layer {
		act8: Act8::default(),
		ple: (l == 1).then(|| Ple {
			d,
			hash: d.hash(),
			key: m(d.hcw(), w, 10),
			value: m(w, w, 11),
			nkey: near1(d.hcw(), 12),
			nquery: near1(d.hcw(), 13),
			nconv: near1(d.hcw(), 14),
			conv: rnd(d.hcw() * 4, s + 15, 0.0, 0.5),
		}),
		hc_a: hc(d, s + 20, true),
		mixer,
		hc_m: hc(d, s + 30, true),
		moe: Moe {
			d,
			gate: m(d.ne, w, 40),
			sg: m(d.fe, w, 41),
			su: m(d.fe, w, 42),
			sd: m(w, d.fe, 43),
			sgate: m(1, w, 44),
			pre: String::new(),
		},
	}
}

/// An expert of random codes.
fn expert(d: &Dims, seed: u64) -> Res<((Mat, Mat), Vec<u8>)> {
	let m = |n: usize, k: usize, seed: u64| Mat {
		n,
		k,
		group: k,
		rot: true,
		q: rnd(n * k, seed, 8.0, 15.9)
			.iter()
			.map(|&v| v as i8)
			.collect(),
		s: rnd(n, seed + 1, trellis::scale(0.02), 1e-4),
		o: Vec::new(),
	};
	layer::trellis_expert(d, m(2 * d.fe, d.w, seed), m(d.w, d.fe, seed + 2))
}

/// Codes in place of the matrices, random ones as large: the encoder takes long.
struct Random(u64);

impl Solve for Random {
	fn factor(&mut self, _: &[f32], _: usize, _: bool) -> Res<gptq::Factor> {
		unreachable!("no int8 matrices")
	}

	fn gptq(&mut self, _: Vec<f32>, _: usize, _: bool, _: &gptq::Factor) -> Res<Mat> {
		unreachable!("no int8 matrices")
	}

	fn moments(&mut self, _: &[f32], k: usize, _: bool) -> Res<Vec<f32>> {
		Ok(vec![0.0; k * k])
	}

	fn trellis(
		&mut self,
		w: Vec<f32>,
		k: usize,
		rot: bool,
		_: &trellis::Feedback,
		fine: bool,
	) -> Res<Coded> {
		let n = w.len() / k;
		self.0 += 10;
		let codes = |seed: u64| -> Vec<u8> {
			let v = rnd(w.len() / 2, seed, 128.0, 255.9);
			v.iter().map(|&v| v as u8).collect()
		};
		let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
		let s = trellis::scale(rms) / 1.28;
		Ok(Coded {
			n,
			k,
			rot,
			q: codes(self.0),
			s: rnd(n, self.0 + 1, s, 0.2 * s),
			q2: if fine { codes(self.0 + 2) } else { Vec::new() },
			s2: if fine {
				rnd(n, self.0 + 3, 0.06, 0.02)
			} else {
				Vec::new()
			},
		})
	}
}

/// int8 to nearest, since there are no calibration inputs.
const INT8: DenseScheme = DenseScheme {
	gptq: false,
	..weights::DENSE
};

fn config(d: &Dims) -> String {
	let types: Vec<&str> = (0..d.nl)
		.map(|l| match l % 4 {
			3 => "\"full_attention\"",
			_ => "\"linear_attention\"",
		})
		.collect();
	let kind = match *d == FLASH {
		true => "qwen4_exp",
		false => "qwen4_moe",
	};
	format!(
		r#"{{"model_type":"{kind}","text_config":{{"hidden_size":{},"num_hidden_layers":{},"hc_lowrank":{},
"linear_num_value_heads":{},"num_attention_heads":{},"num_experts":{},"num_experts_per_tok":{},
"moe_intermediate_size":{fe},"shared_expert_intermediate_size":{fe},"vocab_size":{},
"ngram_vocab_size_base":{},"ple_embed_dim":{},"hc_count":4,"linear_num_key_heads":16,
"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
"num_key_value_heads":2,"head_dim":256,"indexer_n_heads":4,"indexer_kv_heads":1,
"indexer_head_dim":128,"indexer_compress_ratio":4,"indexer_budget":2048,
"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"eos_token_id":248044,
"rms_norm_eps":1e-6,"output_gate_type":"sigmoid","ple_layer_ids":[2],"layer_types":[{}],
"rope_parameters":{{"rope_theta":10000000,"partial_rotary_factor":0.25}}}}}}"#,
		d.w,
		d.nl,
		d.rank,
		d.h,
		d.hq,
		d.ne,
		d.topk,
		d.vocab,
		d.ngram_base,
		d.w,
		types.join(","),
		fe = d.fe,
	)
}

/// A build of random weights in `dir`.
fn write(dir: &Path, d: Dims, scheme: &DenseScheme) -> Res<()> {
	std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
	std::fs::write(dir.join(CONFIG), config(&d)).map_err(|e| e.to_string())?;
	// (what a matrix reads only has to be there: it is rounded to nearest)
	let some = || vec![0f32; 1];
	let i = Inputs {
		tokens: 1,
		proj: some(),
		out: some(),
		mid_a: some(),
		mid_m: some(),
		moe: some(),
		sdown: some(),
		mid: some(),
		edown: vec![Default::default(); d.ne],
		..Default::default()
	};
	let coded = scheme.trellis.is_some();
	let solver = move |l: u64| -> Box<dyn Solve> {
		match coded {
			true => Box::new(Random(1000 * l + 500)),
			false => Box::new(Cores),
		}
	};
	let one = &|l: usize| -> Res<()> {
		let mut m = model_layer(d, l);
		let (ex, codes) = (0..d.ne)
			.map(|e| expert(&d, (1000 * l + 4 * e) as u64 + 7))
			.collect::<Res<Vec<_>>>()?
			.into_iter()
			.unzip();
		let mut ts = layer::experts(&d, &Routed(ex, codes), &i)?;
		let visit = &mut |f: &mut layer::Visit| layer::dense(&mut m, f);
		let by = &mut solver(l as u64);
		ts.extend(weights::matrices(visit, &i, &some(), scheme, &mut **by)?.0);
		layer::write(
			&layer_path(dir, l),
			"qwen4-layer",
			l,
			true,
			Code::Trellis,
			&ts,
		)
	};
	std::thread::scope(|s| {
		let all: Vec<_> = (0..d.nl).map(|l| s.spawn(move || one(l))).collect();
		all.into_iter().try_for_each(|j| j.join().unwrap())
	})?;
	let mut m = hc(d, 900, false);
	let visit = &mut |f: &mut layer::Visit| layer::hc("mixer", layer::Input::Mid, &mut m, f);
	let ts = weights::matrices(visit, &i, &[], scheme, &mut *solver(9))?;
	let write = |f: &str, format: &str, ts: &layer::Dense| {
		layer::write(&dir.join(f), format, d.nl, true, Code::Int4, &ts.0)
	};
	write(MIXER, "qwen4-mixer", &ts)?;
	let mut head = layer::Dense(Vec::new());
	let w = rnd(d.vocab * d.w, 950, 0.0, 0.07);
	match coded {
		true => {
			let none = trellis::Feedback::none(d.w);
			head.coded("lm_head", &solver(10).trellis(w, d.w, true, &none, true)?);
		}
		false => head.mat("lm_head", &weights::int8(w, d.w, true, None)),
	}
	write(HEAD, "qwen4-head", &head)
}

struct OnCard {
	card: Card,
	layers: Layers,
	w: Weights,
	d: Dims,
}

impl OnCard {
	fn put(&self, b: Buf, v: &[f32]) -> Res<()> {
		let n = size_of_val(v) as u64;
		let s = self.card.buf(n, Mem::HostWc)?;
		s.slice::<f32>(v.len()).copy_from_slice(v);
		let r = self.card.run_copy(&[(s, b, vec![(0, 0, n)])]);
		self.card.free(s);
		r.map(|_| ())
	}

	/// Layer `l` over the streams `x` in calls of `per`; the experts chosen.
	fn layer(&self, l: usize, x: &mut [f32], e: &[f32], per: usize) -> Res<Vec<u32>> {
		let (d, ls) = (&self.d, &self.layers);
		let (s, few, table) = (x.len() / d.hcw(), per <= FEW, self.w.experts.table().addr);
		let reach = self.w.experts.reach();
		ls.reset()?;
		self.put(ls.io.x, x)?;
		for (a, v) in ls.io.ngram.slice::<u16>(e.len()).iter_mut().zip(e) {
			*a = (v.to_bits() >> 16) as u16;
		}
		if !few {
			let steps = ls.unpack(l);
			if !steps.is_empty() {
				ls.record(&steps)?.run()?;
			}
		}
		for at in (0..s).step_by(per) {
			let n = per.min(s - at);
			ls.set_pos(0, at, n)?;
			let c = Call {
				at,
				n,
				slot: 0,
				sparse: Layers::sparse(at + n),
				undo: false,
			};
			let steps = match few {
				true => ls.whole(l, c, reach),
				false => ls.first(l, c),
			};
			ls.record(&steps)?.run()?;
		}
		if !few {
			let mut steps = ls.pass(l, s, table, None);
			for at in (0..s).step_by(CHUNK) {
				steps.extend(ls.last(at, CHUNK.min(s - at), true));
			}
			ls.record(&steps)?.run()?;
		}
		x.copy_from_slice(&self.card.download::<f32>(ls.io.x, x.len())?);
		let picks: Vec<[u32; 2]> = self.card.download(ls.io.picks, s * d.topk)?;
		Ok(picks.iter().map(|p| p[0]).collect())
	}
}

fn off(a: &[f32], b: &[f32], from: &[f32]) -> f64 {
	let (mut e, mut u) = (0f64, 0f64);
	for ((a, b), f) in a.iter().zip(b).zip(from) {
		e += ((a - b) as f64).powi(2);
		u += ((b - f) as f64).powi(2);
	}
	(e / u).sqrt()
}

fn check(name: &str, d: Dims, scheme: &DenseScheme) -> Res<()> {
	if let Err(e) = Card::new(None) {
		eprintln!("{e}: skipped");
		return Ok(());
	}
	let dir: PathBuf = std::env::temp_dir().join(format!("q4sizes-{name}-{}", std::process::id()));
	write(&dir, d, scheme)?;
	let r = compare(name, d, scheme, &dir);
	std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
	r
}

fn compare(name: &str, d: Dims, scheme: &DenseScheme, dir: &Path) -> Res<()> {
	// (past 2051 positions the attention is sparse)
	let s = 2100;
	let c = Config {
		weights: dir.to_path_buf(),
		..Default::default()
	};
	let files = Files::open(&c)?;
	assert_eq!(files.dims, d);
	let layers = Layers::new(&files, s, s)?;
	let w = files.load()?;
	let on = OnCard {
		card: w.card.clone(),
		layers,
		w,
		d,
	};
	let mut host = Quantized::open(dir)?;
	// (bf16 values, as the n-gram table has them)
	let e: Vec<f32> = rnd(s * d.w, 70, 0.0, 1.0)
		.iter()
		.map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
		.collect();
	let x0 = rnd(s * d.hcw(), 71, 0.0, 2.0);
	for (per, act8) in [
		(
			CHUNK,
			match scheme.trellis {
				Some(_) => weights::ACT_DENSE16,
				None if d == FLASH => weights::ACT_OUT16,
				None => weights::ACT,
			},
		),
		(FEW, weights::ACT_DECODE),
		(3, weights::ACT_DECODE),
	] {
		host.act8 = act8;
		for l in [0, 1, 3] {
			// (the whole length is for the attention only)
			let n = if per == 3 || l != 3 { 80 } else { s };
			let (x0, e) = (&x0[..n * d.hcw()], &e[..n * d.w]);
			let (mut x, mut y) = (x0.to_vec(), x0.to_vec());
			let picks = on.layer(l, &mut x, e, per)?;
			let want = host.layer(l, &mut y, e, n)?.routes;
			let other = picks
				.chunks_exact(d.topk)
				.zip(&want)
				.map(|(a, b)| {
					a.iter()
						.filter(|p| b.iter().all(|q| q.0 as u32 != **p))
						.count()
				})
				.sum::<usize>();
			let (off, other) = (off(&x, &y, x0), other as f64 / picks.len() as f64);
			println!("{name}, layer {l}, calls of {per}: {off:.1e} off, {other:.1e} of the experts differ");
			// (random experts are often nearly as good as each other)
			assert!(
				off < 0.05 && other < 0.03,
				"{name}, layer {l}, calls of {per}"
			);
		}
	}
	Ok(())
}

#[test]
fn layers_of_qwen4s_sizes() {
	check("qwen4", QWEN4, &INT8).unwrap();
}

#[test]
fn layers_of_flash_nexts_sizes() {
	check("flash", FLASH, &weights::DENSE_TRELLIS).unwrap();
}

#[test]
fn layers_of_flash_nexts_sizes_in_int8() {
	check("flash-int8", FLASH, &INT8).unwrap();
}
