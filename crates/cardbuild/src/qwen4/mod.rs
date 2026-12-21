//! The quantization of the `qwen4` family for the discrete GPU, calibrated on the
//! float model ([`crate::flash::refm`]). What differs between its models is a
//! [`Model`] and the sizes in `config.json` ([`Dims`]). `OUT` then holds the
//! whole model:
//!
//! | file | content |
//! |---|---|
//! | `config.json`, `tokenizer/` | the checkpoint's |
//! | `emb_table.f16` | token embeddings `[vocab][w]` |
//! | `ngram.bf16` | the n-gram table |
//! | `layer-NN.safetensors` | the layers ([`layer`]) |
//! | `mixer.safetensors`, `head.safetensors` | final mixer, output head |
//! | `mtp.safetensors` | the MTP layer |
//! | `vision.safetensors` | the vision tower ([`tower`]) |
//! | `model.card` | names all of these for the engine |
//!
//! `OUT/cal` ([`cal`]) is the build's own state.

pub mod cal;
pub mod file;
pub mod layer;
#[cfg(feature = "vulkan")]
pub mod oncard;
pub mod rounding;
pub mod tower;
pub mod trellis;
pub mod weights;

use std::path::{Path, PathBuf};

use tokenizer::chat::Family;

use self::layer::Code;
use crate::flash::refm::{self as fr, Dims};
use crate::flash::refpts::{Candidate, Choice, Text};
use crate::half::f16_to_f32;
use crate::la::linear;
use crate::st::{parse_json, Checkpoint, Json};
use crate::{mkdir, qwen4_calib, say, step_emb, step_tokenizer, Options};

pub const CONFIG: &str = "config.json";
pub const HEAD: &str = "head.safetensors";
pub const MIXER: &str = "mixer.safetensors";
pub const MTP: &str = "mtp.safetensors";
pub const VISION: &str = "vision.safetensors";

/// How one model of the family is built, beyond its sizes.
pub struct Model {
	pub name: &'static str,
	/// `model_type` in `config.json`
	pub kind: &'static str,
	/// where in the checkpoint `tokenizer.json` is
	pub tokenizer: &'static str,
	/// the calibration texts
	pub texts: fn() -> Vec<&'static str>,
	/// how the routed experts and the dense matrices are quantized
	pub experts: rounding::Rounding,
	pub dense: weights::DenseScheme,
	/// how prefill rounds the activations
	pub act: fr::Act8,
	/// how a chat becomes its prompt
	pub chat: Family,
	/// about what the engine's prefill reaches, tokens a second (what the prefix
	/// cache weighs a recompute by)
	pub rate: f64,
}

pub const MODELS: [Model; 2] = [
	Model {
		name: "Qwen4-35B-A3B",
		kind: "qwen4_moe",
		tokenizer: "tokenizer-compat",
		texts: || qwen4_calib().to_vec(),
		experts: rounding::TRELLIS,
		dense: weights::DENSE,
		act: weights::ACT,
		chat: Family::Qwen4,
		rate: 6000.0,
	},
	Model {
		name: "Qwen3.8-Flash-Next",
		kind: "qwen4_exp",
		tokenizer: ".",
		texts: || qwen4_calib().to_vec(),
		experts: rounding::TRELLIS,
		dense: weights::DENSE,
		act: weights::ACT_OUT16,
		chat: Family::Qwen38,
		rate: 2500.0,
	},
];

impl Model {
	/// The checkpoint's, if it is one of the family.
	pub fn of(ck: &Checkpoint) -> Result<&'static Model, String> {
		Model::named(&ck.config).map_err(|e| format!("{}: {e}", ck.dir.display()))
	}

	/// The one whose `config.json` this is.
	fn named(config: &Json) -> Result<&'static Model, String> {
		let kind = config.get("model_type").and_then(|v| v.str());
		let m = MODELS.iter().find(|m| Some(m.kind) == kind);
		m.ok_or_else(|| format!("{} is no model of the family", kind.unwrap_or("nothing")))
	}
}

/// The calibration texts in pieces, as the checkpoint's tokenizer has them.
pub fn calibration(ck: &Checkpoint) -> Result<Vec<Vec<u32>>, String> {
	let m = Model::of(ck)?;
	let p = ck.dir.join(m.tokenizer).join("tokenizer.json");
	let tok = tokenizer::Tokenizer::from_hf_json(&p)?;
	Ok(cal::pieces(&tok, &(m.texts)()))
}

/// The file of layer `l`.
pub fn layer_path(out: &Path, l: usize) -> PathBuf {
	out.join(format!("layer-{l:02}.safetensors"))
}

/// How a build computes.
#[derive(Clone, Copy)]
pub struct How {
	/// on the discrete GPU, if there is one ([`oncard`]), else on the cores
	pub card: bool,
	/// how the routed experts are rounded
	pub experts: rounding::Rounding,
	/// how the dense matrices are
	pub dense: weights::DenseScheme,
}

impl How {
	/// The way of the model `m`.
	pub fn of(m: &Model, card: bool) -> How {
		How {
			card,
			experts: m.experts,
			dense: m.dense,
		}
	}
}

/// Quantize the layers `want` asks for into `out`. A layer whose file exists
/// is skipped, so a build that was stopped goes on where it was.
pub fn layers(
	ck: &Checkpoint,
	out: &Path,
	want: &dyn Fn(usize) -> bool,
	how: &How,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	mkdir(out)?;
	let d = Dims::of(ck)?;
	let todo: Vec<usize> = (0..d.nl)
		.filter(|&l| want(l) && !layer_path(out, l).exists())
		.collect();
	let Some(&last) = todo.last() else {
		return Ok(());
	};
	let ids = calibration(ck)?;
	#[cfg(feature = "vulkan")]
	if how.card {
		match oncard::OnCard::find() {
			Ok(()) => return oncard::layers(ck, out, &todo, last, &ids, how, log),
			Err(e) => log(&format!("on the cores ({e})")),
		}
	}
	let open = |l| cal::Cal::open(ck, &out.join("cal"), ids.clone(), l);
	let mut c = open(todo[0])?;
	for &l in &todo {
		if c.at < l {
			// another run may have kept streams closer to it
			c = open(l)?;
		}
		while c.at <= l {
			let (at, t0) = (c.at, std::time::Instant::now());
			let mut m = fr::load_layer(ck, at)?;
			let i = c.step(ck, &m)?;
			let tf = t0.elapsed().as_secs_f64();
			if at == l {
				let ex = rounding::routed(ck, &m.moe, &i, &how.experts)?;
				let mut ts = layer::experts(&d, &ex, &i)?;
				ts.extend(weights::dense(&mut m, &i, c.ngram(), &how.dense)?.0);
				let rot = how.experts.start.rot;
				layer::write(&layer_path(out, l), "qwen4-layer", l, rot, ex.code(), &ts)?;
			}
			// (the last layer's streams are what `tail` starts from)
			if at < last || c.at == d.nl {
				c.save(false)?;
			}
			log(&format!(
				"layer {at}: forward {tf:.0} s, the rest {:.0} s",
				t0.elapsed().as_secs_f64() - tf
			));
		}
	}
	Ok(())
}

/// `f` with who computes the trellis code: the card, if `how` says so and there is one, else
/// the cores, which also do all int8 matrices that come here.
fn solve<T>(
	d: Dims,
	how: &How,
	log: &mut dyn FnMut(&str),
	mut f: impl FnMut(&mut dyn weights::Solve) -> Result<T, String>,
) -> Result<T, String> {
	#[cfg(feature = "vulkan")]
	if how.card && how.dense.trellis.is_some() && oncard::OnCard::find().is_ok() {
		return oncard::with(d, log, |g| f(g));
	}
	let _ = (d, how, log);
	f(&mut weights::Cores)
}

/// `OUT/head.safetensors`: the output head `lm_head` per row of the vocabulary, in the basis of
/// the layers' matrices: int8, or in the trellis code for what the head reads of the calibration
/// texts, `[..][w]` from `x`.
fn head(
	ck: &Checkpoint,
	out: &Path,
	how: &How,
	x: &mut dyn FnMut() -> Result<Vec<f32>, String>,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	mkdir(out)?;
	let p = out.join(HEAD);
	if p.exists() {
		return Ok(());
	}
	let d = Dims::of(ck)?;
	let w = || ck.mat("lm_head.weight", d.vocab, d.w);
	let rot = how.dense.rot;
	let mut t = layer::Dense(Vec::new());
	match &how.dense.trellis {
		None => t.mat("lm_head", &weights::int8(w()?, d.w, rot, None)),
		Some(c) => {
			let x = x()?;
			let m = solve(d, how, log, |by| {
				let f = by.feedback(&x, d.w, rot, c.ridge)?;
				by.trellis(w()?, d.w, rot, &f, c.is_fine("lm_head"))
			})?;
			t.coded("lm_head", &m);
		}
	}
	file::write(
		&p,
		&[
			("format", "qwen4-head".into()),
			("basis", layer::basis(rot).into()),
		],
		&t.0,
	)
}

/// `OUT/ngram.bf16`, the n-gram table in one file.
pub fn ngram(ck: &Checkpoint, out: &Path) -> Result<PathBuf, String> {
	mkdir(out)?;
	let dim = Dims::of(ck)?.w / crate::flash::ngram::HEADS;
	crate::flash::step_ngram(out, ck, dim)
}

/// The output head's neighbours: `OUT/mixer.safetensors`, the final mixer, and
/// `OUT/mtp.safetensors`, the MTP layer ([`layer`]), both calibrated on the
/// streams after the last layer, and the head if it is too.
fn tail(ck: &Checkpoint, out: &Path, how: &How, log: &mut dyn FnMut(&str)) -> Result<(), String> {
	let (pm, pt) = (out.join(MIXER), out.join(MTP));
	if pm.exists() && pt.exists() && (how.dense.trellis.is_none() || out.join(HEAD).exists()) {
		return Ok(());
	}
	let d = Dims::of(ck)?;
	let ids = calibration(ck)?;
	#[cfg(feature = "vulkan")]
	if how.card && !cal::Cal::has(&out.join("cal"), d.nl) && oncard::OnCard::find().is_ok() {
		oncard::layers(ck, out, &[], d.nl - 1, &ids, how, log)?;
	}
	let mut c = cal::Cal::open(ck, &out.join("cal"), ids, d.nl)?;
	while c.at < d.nl {
		log(&format!("layer {}: forward only", c.at));
		c.step(ck, &fr::load_layer(ck, c.at)?)?;
		c.save(false)?;
	}
	let (scheme, rot) = (&how.dense, how.dense.rot);
	if !pm.exists() {
		let i = c.mixer(&fr::Hc::load_final(ck)?).0;
		let ts = solve(d, how, log, |by| {
			let mut m = fr::Hc::load_final(ck)?;
			let visit =
				&mut |f: &mut layer::Visit| layer::hc("mixer", layer::Input::Mid, &mut m, f);
			weights::matrices(visit, &i, &[], scheme, by)
		})?;
		layer::write(&pm, "qwen4-mixer", d.nl, rot, Code::Int4, &ts.0)?;
		log("final mixer");
	}
	if scheme.trellis.is_some() && !out.join(HEAD).exists() {
		head(
			ck,
			out,
			how,
			&mut || Ok(c.mixer(&fr::Hc::load_final(ck)?).1),
			log,
		)?;
		log("output head");
	}
	if !pt.exists() {
		#[cfg(feature = "vulkan")]
		if how.card && oncard::OnCard::find().is_ok() {
			let (ts, code) = oncard::mtp(ck, &c, how, log)?;
			layer::write(&pt, "qwen4-mtp", d.nl, rot, code, &ts)?;
			log("MTP layer");
			return Ok(());
		}
		let mut m = fr::Mtp::load(ck)?;
		let i = c.mtp(ck, &m)?;
		let ex = rounding::routed(ck, &m.layer.moe, &i, &how.experts)?;
		let mut ts = layer::experts(&d, &ex, &i)?;
		ts.extend(
			weights::matrices(
				&mut |f| layer::mtp(&mut m, f),
				&i,
				&[],
				scheme,
				&mut weights::Cores,
			)?
			.0,
		);
		layer::write(&pt, "qwen4-mtp", d.nl, rot, ex.code(), &ts)?;
		log("MTP layer");
	}
	Ok(())
}

/// `OUT/config.json`, the model's sizes, `OUT/tokenizer` and
/// `OUT/emb_table.f16`, the token embeddings.
fn tables(o: &Options, ck: &Checkpoint) -> Result<(), String> {
	mkdir(&o.out)?;
	let p = o.out.join(CONFIG);
	if !p.exists() {
		std::fs::copy(ck.dir.join(CONFIG), &p).map_err(|e| format!("{}: {e}", p.display()))?;
	}
	step_tokenizer(&ck.dir.join(Model::of(ck)?.tokenizer), &o.out)?;
	step_emb(o, ck)
}

/// `OUT/model.card`, which names the parts of the build for the engine
/// (`qwen4::config`).
pub fn describe(out: &Path, name: &str) -> Result<(), String> {
	let mut t = format!(
		"# {name} on the discrete GPU
arch      = qwen4
weights   = .
ngram     = ngram.bf16
emb       = emb_table.f16
tokenizer = tokenizer
"
	);
	if out.join(MTP).exists() {
		t += &format!("# drafts\nmtp       = {MTP}\n");
	}
	if out.join(VISION).exists() {
		t += &format!("# images\nvision    = {VISION}\n");
	}
	let p = out.join("model.card");
	std::fs::write(&p, t).map_err(|e| format!("{}: {e}", p.display()))
}

/// The layers, the final mixer and the MTP layer.
pub fn all(
	ck: &Checkpoint,
	out: &Path,
	how: &How,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	layers(ck, out, &|_| true, how, log)?;
	tail(ck, out, how, log)
}

/// Build what `o` asks for (steps `emb`, `ngram`, `weights`, `vis`, `sets`).
pub fn build(o: &Options, ck: &Checkpoint) -> Result<(), String> {
	if o.wants("emb") {
		tables(o, ck)?;
	}
	if o.wants("ngram") {
		ngram(ck, &o.out)?;
	}
	if o.wants("weights") {
		let how = How::of(Model::of(ck)?, o.gpu);
		if how.dense.trellis.is_none() {
			head(ck, &o.out, &how, &mut || Ok(Vec::new()), &mut |m| say(m))?;
		}
		all(ck, &o.out, &how, &mut |m| say(m))?;
	}
	if o.wants("vis") && crate::vis::has_tower(ck) {
		let p = o.out.join(VISION);
		if !p.exists() {
			mkdir(&o.out)?;
			tower::write(ck, &p)?;
			say(&format!("vision tower: {}", p.display()));
		}
	}
	if o.wants("sets") {
		describe(&o.out, Model::of(ck)?.name)?;
	}
	Ok(())
}

/// A build computed in f32, to check it against the reference points. It reads
/// nothing but the build.
pub struct Quantized {
	dir: PathBuf,
	d: Dims,
	/// how the activations are rounded: [`Model::act`] or
	/// [`weights::ACT_DECODE`]
	pub act8: fr::Act8,
	/// [`Text::turns`]
	pub turns: Option<fr::Turns>,
	head: Vec<f32>,
}

impl Quantized {
	pub fn open(dir: &Path) -> Result<Quantized, String> {
		let p = dir.join(CONFIG);
		let c = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
		let c = parse_json(&c)?;
		Ok(Quantized {
			dir: dir.to_path_buf(),
			d: Dims::from_config(&c)?,
			act8: Model::named(&c)?.act,
			turns: None,
			head: Vec::new(),
		})
	}

	/// The token embeddings `[s][w]` of `ids`.
	fn embeddings(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
		use std::io::{Read, Seek, SeekFrom};
		let p = self.dir.join("emb_table.f16");
		let er = |e: std::io::Error| format!("{}: {e}", p.display());
		let mut f = std::fs::File::open(&p).map_err(er)?;
		let mut b = vec![0u8; self.d.w * 2];
		let mut x = Vec::with_capacity(ids.len() * self.d.w);
		for &id in ids {
			f.seek(SeekFrom::Start(id as u64 * b.len() as u64))
				.map_err(er)?;
			f.read_exact(&mut b).map_err(er)?;
			let v = |c: &[u8]| f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
			x.extend(b.chunks_exact(2).map(v));
		}
		Ok(x)
	}
}

impl Candidate for Quantized {
	fn inputs(&mut self, t: &Text) -> Result<(Vec<f32>, Vec<f32>), String> {
		let rows = fr::ngram_ids(&self.d.hash(), &t.ids);
		let x = match t.images.is_empty() {
			true => self.embeddings(&t.ids)?,
			false => t.embeddings()?,
		};
		Ok((
			fr::streams(&x, self.d.w),
			fr::ngram_rows_of(&self.dir.join("ngram.bf16"), &rows, self.d.w)?,
		))
	}

	fn layer(&mut self, l: usize, x: &mut [f32], e: &[f32], s: usize) -> Result<Choice, String> {
		let (mut m, ex) = if l == self.d.nl {
			let (m, ex) = layer::read_mtp(&self.dir.join(MTP), &self.d)?;
			(m.layer.turned(&self.turns), ex)
		} else {
			let p = layer_path(&self.dir, l);
			let (m, ex) = layer::read(&p, &self.d, fr::is_attn(l), l == crate::flash::PLE_LAYER)?;
			(m.turned(&self.turns), ex)
		};
		m.act8 = self.act8;
		let t = fr::forward(&ex, &m, x, Some(e), s)?;
		Ok(Choice {
			routes: t.routes,
			keys: t.keys,
		})
	}

	fn mix(&mut self, x: &[f32], s: usize) -> Result<Vec<f32>, String> {
		let m = layer::read_mixer(&self.dir.join(MIXER), &self.d)?;
		Ok(m.apply(x, s).mixed)
	}

	fn mtp(&mut self, h: &[f32], next: &[u32]) -> Result<Vec<f32>, String> {
		let (mut m, ex) = layer::read_mtp(&self.dir.join(MTP), &self.d)?;
		m.layer.act8 = self.act8;
		let mut x = m.fuse(h, &self.embeddings(next)?).x;
		Ok(m.forward(&ex, &mut x, next.len())?.0.mixed)
	}

	fn logits(&mut self, h: &[f32], n: usize, _: &[f32]) -> Result<Vec<f32>, String> {
		let w = self.d.w;
		if self.head.is_empty() {
			let (f, rot) = layer::open(&self.dir.join(HEAD))?;
			self.head = layer::read_float(&f, "lm_head", rot)?;
		}
		let h = self.act8.dense_rows(h, w);
		Ok(linear(&h, n, w, &self.head, self.d.vocab))
	}
}
