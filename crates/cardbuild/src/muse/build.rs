//! Muse-Glimmer-1.5-30B's build for the discrete GPU (`qcli BF16_DIR --card-build OUT`), made as the
//! 27B's ([`crate::qwen35::build`]). `OUT` then holds:
//!
//! | file | content |
//! |---|---|
//! | `config.json`, `tokenizer/` | the checkpoint's |
//! | `emb_table.f16` | token embeddings `[vocab][w]`, without their norm |
//! | `layer-NN.safetensors` | a layer: its [`matrices`] and the factors of its norms ([`NORMS`]) |
//! | `head.safetensors` | `norm`, the factors of the final norm, and `lm_head` |
//! | `dflash.safetensors` | the DFlash2 drafter ([`crate::qwen35::drafter`]) |
//! | `vision.safetensors` | the vision tower ([`super::tower`]) |
//! | `model.card` | names all of these for the engine |
//!
//! `OUT/cal` is the build's own state, as the 27B's.

use std::path::Path;
use std::time::Duration;

use quant::ltime::span;

use super::float::{self, matrices, prefix, taps, Net, FLOAT, NORMS};
use super::{tower, Dims, EPS};
use crate::gpu::{At, Gpu};
use crate::qwen35::build::{
	self as shared, Cal, Format, Layered, Moments, Todo, CONFIG, HEAD, VISION,
};
use crate::qwen35::{self as q, drafter};
use crate::refm;
use crate::st::Checkpoint;
use crate::{mkdir, say, step_emb, step_tokenizer, Options};

/// The layers before which the calibration's hidden states are kept beside the ones after the last:
/// after the ones whose output the drafter reads.
const KEPT: [usize; 5] = [2, 14, 26, 38, 50];

/// The format of a matrix: 4 bits a weight, but 8 for the attention's keys and values.
fn format(name: &str) -> Format {
	match name {
		"attn.k" | "attn.v" => Format::T8,
		_ => Format::T4,
	}
}

/// What a layer is made of: its matrices as they are read and in f16, and the factors of its norms.
pub struct Read {
	pub(super) mats: Vec<Vec<f32>>,
	halves: Vec<Vec<u16>>,
	norms: Vec<Vec<f32>>,
}

/// Layer `l` of `ck`.
pub(super) fn read(ck: &Checkpoint, l: usize) -> Result<Read, String> {
	let _s = span(|| format!("read layer {l}"));
	let mats = matrices(&Dims::of(ck)?);
	let mats = mats.iter().map(|m| {
		let name = format!("{}.{}.weight", prefix(l), m.tensor);
		ck.mat(&name, m.n, m.k)
	});
	let mats = mats.collect::<Result<Vec<_>, _>>()?;
	Ok(Read {
		halves: mats.iter().map(|w| q::halves(w)).collect(),
		mats,
		norms: float::norms(ck, l)?,
	})
}

/// Layer `l`, which is `r`, over the pieces of these lengths in `x`; with `todo` the second moments of
/// its [`taps`], where the card has them, and their widths. They are all it leaves in the card's memory.
pub(super) fn part(
	net: &mut Net,
	(l, r): (usize, &Read),
	x: &mut [f32],
	pieces: &[usize],
	todo: bool,
) -> Result<Vec<(At, usize)>, String> {
	let (d, t) = (net.d, taps(&net.d));
	let grams = todo.then(|| q::no_moments(net.g(), &t)).transpose()?;
	let start = net.g().mark();
	let most = *pieces.iter().max().ok_or("no text")?;
	let c = net.put_consts(&r.norms, d.global(l), most)?;
	let w = r.halves.iter().map(|h| Ok((net.g().put(h)?, q::HALF)));
	let w = w.collect::<Result<Vec<_>, String>>()?;
	let _s = span(|| format!("forward {l}"));
	let mut rest = x;
	for n in pieces {
		let (a, b) = rest.split_at_mut(n * d.w);
		net.layer(&c, &w, &FLOAT, a, grams.as_deref())?;
		rest = b;
	}
	net.g().reset(&start);
	Ok(grams.into_iter().flatten().zip(t).collect())
}

impl Layered for Net {
	const FORMAT: &'static str = "muse-layer";
	type Read = Read;

	fn g(&mut self) -> &mut Gpu {
		Net::g(self)
	}

	fn first(&self, c: &Cal) -> Result<Vec<f32>, String> {
		float::embeddings(c.ck, c.ids.iter().flatten().copied())
	}

	fn read(ck: &Checkpoint, l: usize) -> Result<Read, String> {
		read(ck, l)
	}

	fn part(
		&mut self,
		c: &Cal,
		(l, r): (usize, Read),
		x: &mut [f32],
		todo: bool,
	) -> Result<Option<Todo>, String> {
		let d = self.d;
		let hs = part(self, (l, &r), x, &c.pieces(), todo)?;
		if !todo {
			return Ok(None);
		}
		let hs = hs.into_iter().map(|(a, k)| Moments::at(self.g(), a, k));
		let hs = hs.collect::<Result<_, String>>()?;
		let jobs = matrices(&d).into_iter().zip(r.mats);
		let jobs = jobs.map(|(m, w)| (m.name.to_string(), m.tap, format(m.name), w));
		let norms = NORMS.iter().zip(r.norms);
		let norms = norms.map(|(n, w)| (n.0, d.w, w));
		Ok(Some((jobs.collect(), hs, norms.collect())))
	}
}

/// Everything that is quantized and not there yet; `from`: the drafter's checkpoint.
fn weights(
	net: &mut Net,
	c: &Cal,
	out: &Path,
	from: Option<&Path>,
	pause: Duration,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let (d, p) = (net.d, out.join(HEAD));
	shared::layers(net, c, out, pause, log)?;
	if !p.exists() {
		let norm = float::out_norm(c.ck, &d)?;
		let h = refm::rmsnorm_eps(&c.after()?, d.w, &norm, EPS);
		let (of, fmt) = (("muse-head", d.nl), format("lm_head"));
		shared::head_of(net.g(), c.ck, &p, of, (&norm, &h), fmt)?;
		log("output head");
	}
	let p = out.join(drafter::FILE);
	if let (Some(from), false) = (from, p.exists()) {
		drafter::build(net.g(), from, c, &p, (Format::T4, pause))?;
		log("drafter");
	}
	Ok(())
}

/// [`weights`], gone on with after a failure that may pass.
fn all(
	ck: &Checkpoint,
	out: &Path,
	from: Option<&Path>,
	pause: Duration,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let d = Dims::of(ck)?;
	let layer = |l| crate::qwen4::layer_path(out, l).exists();
	let drafts = from.is_none() || out.join(drafter::FILE).exists();
	if (0..d.nl).all(layer) && out.join(HEAD).exists() && drafts {
		return Ok(());
	}
	let c = Cal::open(ck, out, crate::muse_calibration(ck)?, [d.nl, d.w], &KEPT)?;
	shared::tries(log, |log| match Net::new(d) {
		Err(e) => (Err(e), true),
		Ok(mut net) => {
			let r = weights(&mut net, &c, out, from, pause, log);
			(r, net.g().may_pass())
		}
	})
}

/// Build what `o` asks for (steps `emb`, `weights`, `vis`, `sets`).
pub fn build(o: &Options, ck: &Checkpoint) -> Result<(), String> {
	mkdir(&o.out)?;
	if o.wants("emb") {
		let p = o.out.join(CONFIG);
		if !p.exists() {
			std::fs::copy(ck.dir.join(CONFIG), &p).map_err(|e| format!("{}: {e}", p.display()))?;
		}
		step_tokenizer(&ck.dir, &o.out)?;
		step_emb(o, ck)?;
	}
	if o.wants("weights") {
		all(ck, &o.out, o.drafter.as_deref(), o.pause, &mut |m| say(m))?;
	}
	if o.wants("vis") && !o.out.join(VISION).exists() {
		tower::write(ck, &o.out.join(VISION))?;
		say("vision tower");
	}
	if o.wants("sets") {
		let parts = [
			("drafts of DFlash2", "dflash", drafter::FILE),
			("images", "vision", VISION),
		];
		shared::describe(&o.out, (crate::MUSE_NAME, "muse"), &parts)?;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::qwen35::Text;
	use crate::qwen4::file::{self, Tensor};
	use crate::search::Rng;

	/// A checkpoint of a small model with random weights in `dir`.
	fn small(dir: &Path) -> Checkpoint {
		let types = ["\"sliding_attention\"", "\"full_attention\""];
		let of = |a: [&str; 2]| [a[0], a[1], a[0], a[1]].join(", ");
		let config = format!(
			r#"{{"model_type": "muse_glimmer", "text_config": {{"attention_bias": false,
				"final_logit_softcapping": 20.0, "head_dim": 128, "hidden_activation": "silu",
				"hidden_size": 512, "intermediate_size": 1024, "layer_rope_theta": [{}],
				"layer_types": [{}], "model_type": "muse_glimmer_text", "num_attention_heads": 4,
				"num_hidden_layers": 4, "num_key_value_heads": 2,
				"output_multiplier": 0.19611613513818404, "post_norm_eps": 1e-08,
				"qk_scale_factor": 3.87, "rms_norm_eps": 1e-05,
				"rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
				"sliding_window": 70, "tie_word_embeddings": false, "vocab_size": 256}}}}"#,
			of(["500000.0", "0"]),
			of(types)
		);
		let d = Dims::from_config(&crate::st::parse_json(config.as_bytes()).unwrap()).unwrap();
		let mut r = Rng(3);
		let mut tensor = |name: String, shape: &[usize], by: f32| {
			let one = |_| {
				let v = ((r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * by;
				((v.to_bits() >> 16) as u16).to_le_bytes()
			};
			Tensor {
				name,
				dtype: "BF16",
				shape: shape.to_vec(),
				data: (0..shape.iter().product()).flat_map(one).collect(),
			}
		};
		let model = "model.language_model";
		let mut ts = vec![
			tensor(format!("{model}.embed_tokens.weight"), &[d.vocab, d.w], 1.0),
			tensor("lm_head.weight".into(), &[d.vocab, d.w], 1.0),
			tensor(format!("{model}.norm.weight"), &[d.w], 2.0),
		];
		for l in 0..d.nl {
			for m in matrices(&d) {
				let name = format!("{}.{}.weight", prefix(l), m.tensor);
				ts.push(tensor(name, &[m.n, m.k], 0.2));
			}
			for (_, n) in NORMS {
				ts.push(tensor(format!("{}.{n}.weight", prefix(l)), &[d.w], 0.5));
			}
		}
		mkdir(dir).unwrap();
		file::write(&dir.join("a.safetensors"), &[], &ts).unwrap();
		let map = ts
			.iter()
			.map(|t| format!("\"{}\": \"a.safetensors\"", t.name));
		let map = map.collect::<Vec<_>>().join(", ");
		let index = format!("{{\"weight_map\": {{{map}}}}}");
		std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
		std::fs::write(dir.join(CONFIG), config).unwrap();
		Checkpoint::open(dir).unwrap()
	}

	/// The files of a build beside its own state.
	fn files(out: &Path) -> Vec<(String, Vec<u8>)> {
		let all = std::fs::read_dir(out).unwrap().map(|f| f.unwrap().path());
		let mut all: Vec<_> = all.filter(|p| p.is_file()).collect();
		all.sort();
		let name = |p: &Path| p.file_name().unwrap().to_str().unwrap().to_string();
		all.iter()
			.map(|p| (name(p), std::fs::read(p).unwrap()))
			.collect()
	}

	/// A build that was stopped goes on to the same bytes, wherever that was, and its files give the
	/// model.
	#[test]
	fn a_stopped_build_goes_on_and_is_the_model() {
		let dir = std::env::temp_dir().join(format!("musebuild-{}", std::process::id()));
		let ck = small(&dir.join("ck"));
		let d = Dims::of(&ck).unwrap();
		if Net::new(d).is_err() {
			std::fs::remove_dir_all(&dir).unwrap();
			eprintln!("no card: skipped");
			return;
		}
		let mut r = Rng(9);
		let mut text = |n: usize| -> Vec<u32> {
			(0..n)
				.map(|_| (r.draw() >> 32) as u32 % d.vocab as u32)
				.collect()
		};
		let calib: Vec<Vec<u32>> = [700, 650, 90].map(&mut text).into();
		let made = |to: &str| {
			let out = dir.join(to);
			mkdir(&out).unwrap();
			let c = Cal::open(&ck, &out, calib.clone(), [d.nl, d.w], &KEPT).unwrap();
			let (mut net, mut log) = (Net::new(d).unwrap(), Vec::new());
			let say = &mut |m: &str| log.push(m.split(':').next().unwrap().to_string());
			weights(&mut net, &c, &out, None, Duration::ZERO, say).unwrap();
			(files(&out), log)
		};
		let (whole, log) = made("a");
		let all = ["layer 0", "layer 1", "layer 2", "layer 3", "output head"];
		assert_eq!(log, all);
		assert_eq!(whole.len(), d.nl + 1);
		// stopped within layer 1, within layer 3, and before the head
		for (i, (have, kept, does)) in [
			(1, vec![], &all[..]),
			(3, vec!["X02.f32"], &all[2..]),
			(4, vec!["X02.f32", "X04.f32"], &all[4..]),
		]
		.into_iter()
		.enumerate()
		{
			let to = format!("b{i}");
			mkdir(&dir.join(&to).join("cal")).unwrap();
			let layers = whole.iter().map(|f| f.0.as_str());
			let layers = layers.filter(|n| n.starts_with("layer")).take(have);
			let state = kept.iter().map(|n| format!("cal/{n}"));
			for f in layers.map(str::to_string).chain(state) {
				std::fs::copy(dir.join("a").join(&f), dir.join(&to).join(&f)).unwrap();
			}
			let (again, log) = made(&to);
			assert_eq!(log, does);
			assert!(again == whole, "{to}: other bytes");
		}

		// the float model's reference points, and the build against them
		let (out, points) = (dir.join("a"), dir.join("ref"));
		let ids = text(300);
		let long = Text {
			name: "long".into(),
			scored: (0..ids.len()).collect(),
			ids,
		};
		float::write_ref(&ck, &points, &[long], &mut |_| {}).unwrap();
		std::fs::copy(ck.dir.join(CONFIG), out.join(CONFIG)).unwrap();
		let o = Options::new("", out.to_str().unwrap());
		step_emb(&o, &ck).unwrap();
		let say = &mut |m: &str| eprintln!("{m}");
		let worst = crate::muse::check::check(&out, &points, &["long"], Duration::ZERO, say);
		std::fs::remove_dir_all(&dir).unwrap();
		// (random weights fill their range evenly and lose more than trained ones; a part that is
		// missing or in another's place gives about 1)
		assert!(worst.unwrap() < 0.25);
	}
}
