//! Reference points of a model of the `qwen4` family: what the float model ([`super::refm`])
//! computes on frozen texts, written once ([`write`]), and the checks of a
//! quantized layer, a quantized model or an engine's logits against it, which
//! read nothing of the checkpoint ([`Ref`], [`check_layer`], [`check_run`],
//! [`check_logits`]).
//!
//! The directory (values little-endian, `s` positions of a text, `w` the
//! hidden size, the MTP layer counted as layer `nl` with `s - 1` positions):
//!
//! | file | content |
//! |---|---|
//! | `config.json` | the checkpoint's; written last, marks the set complete |
//! | `head.bf16` | output head `[vocab][w]` |
//! | `counts.u64` | `[nl + 1][experts]`: tokens of the calibration texts each expert saw |
//! | `TEXT/ids.txt` | the text's token ids |
//! | `TEXT/scored.txt` | optional, `[s]`: 1 where the next token counts in a check of the logits; without it all do but an image's |
//! | `TEXT/images.txt` | optional: an image's first position, columns and rows per line |
//! | `TEXT/ngram_ids.i64`, `ngram_emb.f32` | n-gram rows `[s][16]`, their embeddings `[s][w]` |
//! | `TEXT/X.f32` | token embeddings `[s][w]`, the vision tower's where an image is |
//! | `TEXT/L{l}.f32` | streams after layer `l`, `[s][4 w]` |
//! | `TEXT/LM.f32` | the MTP layer's input streams |
//! | `TEXT/R{l}.u16`, `W{l}.f32` | routed experts and their weights `[s][top k]` |
//! | `TEXT/I{l}.u32` | attention layers: the complete blocks each query keeps, `[s][512]`, ascending, `u32::MAX` = none |
//! | `TEXT/H.f32`, `HM.f32` | the head's input `[s][w]`, of the main model and of the MTP layer |
//!
//! The logits are not stored: they are `H` times the head, at any position.
//! A text of [`NewText::logits`] has `ids.txt`, `scored.txt` and `H.f32` only.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::refm::{self as fr, Dims, Routes, IBLK, ITOP};
use crate::flash::mrope::{mrope, Img};
use crate::flash::ngram;
use crate::la::linear;
use crate::qwen4::weights::{Round, Rounded};
use crate::st::{parse_json, Checkpoint};
use quant::parallel::par_for;

/// The accuracy gate on the long text, for prefill and decode each: mean KL
/// divergence from BF16 at most, top-1 agreement at least.
pub const GATE_KL: f64 = 0.03;
pub const GATE_TOP1: f64 = 0.94;

/// The limits of one quantized layer on the long text: the error of
/// its update, and the share of routed experts that differ. Layers within them
/// passed the gate above together.
pub const LAYER_UPDATE: f64 = 0.15;
pub const LAYER_EXPERTS: f64 = 0.025;

/// Positions whose logits are held at once.
const ROWS: usize = 128;
const NONE: u32 = u32::MAX;

/// Plain numbers whose memory is their little-endian file form.
trait Num: Copy + Default {}
impl Num for f32 {}
impl Num for u16 {}
impl Num for u32 {}
impl Num for u64 {}

fn put<T: Num>(p: &Path, v: &[T]) -> Result<(), String> {
	// SAFETY: T is a primitive number without padding
	let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) };
	std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()))
}

/// `n` values at value offset `at` of a file.
fn get_at<T: Num>(p: &Path, at: usize, n: usize) -> Result<Vec<T>, String> {
	use std::io::{Read, Seek, SeekFrom};
	let er = |e: std::io::Error| format!("{}: {e}", p.display());
	let mut f = std::fs::File::open(p).map_err(er)?;
	f.seek(SeekFrom::Start((at * size_of::<T>()) as u64))
		.map_err(er)?;
	let mut v = vec![T::default(); n];
	// SAFETY: as in `put`; every bit pattern is a T
	let b =
		unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, size_of_val(&v[..])) };
	f.read_exact(b).map_err(er)?;
	Ok(v)
}

/// A whole file of exactly `n` values.
fn get<T: Num>(p: &Path, n: usize) -> Result<Vec<T>, String> {
	get_first(p, n, n)
}

/// The first `n` values of a file of exactly `all`.
fn get_first<T: Num>(p: &Path, n: usize, all: usize) -> Result<Vec<T>, String> {
	let len = p
		.metadata()
		.map_err(|e| format!("{}: {e}", p.display()))?
		.len();
	if len != (all * size_of::<T>()) as u64 {
		return Err(format!(
			"{}: {len} bytes, expected {all} values of {}",
			p.display(),
			size_of::<T>()
		));
	}
	get_at(p, 0, n)
}

pub fn parse_ids(s: &str) -> Result<Vec<u32>, String> {
	s.split_whitespace()
		.map(|v| v.parse().map_err(|_| format!("not a token id: {v}")))
		.collect()
}

/// Per query the complete blocks among its key positions
/// ([`fr::indexer`]'s choice without the incomplete tail).
fn blocks(keys: &[Vec<u32>]) -> Vec<Vec<u32>> {
	keys.iter()
		.enumerate()
		.map(|(t, k)| {
			let n = ((t + 1) / IBLK) as u32;
			k.iter()
				.filter(|&&p| (p as usize).is_multiple_of(IBLK) && p / (IBLK as u32) < n)
				.map(|p| p / IBLK as u32)
				.collect()
		})
		.collect()
}

/// [`fr::Attn::turns`] of `s` positions with these images.
fn turns(images: &[Img], s: usize) -> Option<fr::Turns> {
	(!images.is_empty()).then(|| Arc::new((0..s).map(|p| mrope(images, p)).collect()))
}

fn put_choice(dir: &Path, l: usize, taps: &fr::Taps) -> Result<(), String> {
	let r: Vec<u16> = taps.routes.iter().flatten().map(|p| p.0).collect();
	let w: Vec<f32> = taps.routes.iter().flatten().map(|p| p.1).collect();
	put(&dir.join(format!("R{l}.u16")), &r)?;
	put(&dir.join(format!("W{l}.f32")), &w)?;
	if !taps.keys.is_empty() {
		let mut b = vec![NONE; taps.keys.len() * ITOP];
		for (o, k) in b.chunks_exact_mut(ITOP).zip(blocks(&taps.keys)) {
			o[..k.len()].copy_from_slice(&k);
		}
		put(&dir.join(format!("I{l}.u32")), &b)?;
	}
	Ok(())
}

/// One sequence on its way through the float model.
struct Seq<'a> {
	ids: &'a [u32],
	/// a check text's directory; a calibration piece only counts experts
	dir: Option<PathBuf>,
	/// [`NewText::logits`]
	logits: bool,
	turns: Option<fr::Turns>,
	e: Vec<f32>,
	/// the input embeddings `[s][w]`
	emb: Vec<f32>,
	x: Vec<f32>,
}

/// A text to write reference points of.
pub struct NewText {
	pub name: String,
	pub ids: Vec<u32>,
	/// where the next token counts (`scored.txt`)
	pub scored: Option<Vec<u32>>,
	/// its images (`images.txt`: start, columns and rows of each), and the
	/// embeddings `[tokens][w]` that replace their placeholders'
	pub images: Vec<(Img, Vec<f32>)>,
	/// write the main model's `H.f32` only: for a check of the logits of a text
	/// whose streams would fill the disk
	pub logits: bool,
}

/// Write the reference points of `texts` and the expert counts
/// over the pieces `calib` to `out`; to a complete set only new texts are
/// added, without `calib`. Needs the memory of one layer, all
/// sequences' streams and ~8 times the longest one's. `table`: a copy of the
/// n-gram table, used if it exists ([`fr::ngram_rows`]).
pub fn write(
	ck: &Checkpoint,
	table: &Path,
	out: &Path,
	texts: &[NewText],
	calib: &[Vec<u32>],
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let d = Dims::of(ck)?;
	let (w, hcw) = (d.w, d.hcw());
	let er = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
	let done = out.join("config.json");
	let add = done.exists();
	if add && (!calib.is_empty() || texts.iter().any(|t| out.join(&t.name).exists())) {
		return Err(format!(
			"{}: the set is complete, only new texts can be added",
			out.display()
		));
	}
	let hash = fr::ngram_hash(ck)?;
	let mut seqs = Vec::new();
	for t in texts {
		let dir = out.join(&t.name);
		std::fs::create_dir_all(&dir).map_err(|e| er(&dir, e))?;
		let list = |f: &str, v: &[u32]| {
			let s: Vec<String> = v.iter().map(u32::to_string).collect();
			let p = dir.join(f);
			std::fs::write(&p, s.join(" ") + "\n").map_err(|e| er(&p, e))
		};
		list("ids.txt", &t.ids)?;
		if let Some(v) = &t.scored {
			if v.len() != t.ids.len() {
				return Err(format!(
					"{}: {} of {} tokens scored or not",
					t.name,
					v.len(),
					t.ids.len()
				));
			}
			list("scored.txt", v)?;
		}
		if !t.images.is_empty() {
			let s: Vec<String> = t
				.images
				.iter()
				.map(|(i, _)| format!("{} {} {}\n", i.start, i.gw, i.gh))
				.collect();
			let p = dir.join("images.txt");
			std::fs::write(&p, s.concat()).map_err(|e| er(&p, e))?;
		}
		seqs.push((&t.ids, Some(dir), t.logits, &t.images[..]));
	}
	seqs.extend(calib.iter().map(|c| (c, None, false, &[][..])));
	// the rows of all sequences in one pass over the table
	let rows: Vec<Vec<[u64; ngram::HEADS]>> =
		seqs.iter().map(|s| fr::ngram_ids(&hash, s.0)).collect();
	let all = fr::ngram_rows(ck, table, &rows.concat())?;
	log(&format!("n-gram rows of {} tokens read", all.len() / w));
	let mut at = 0;
	let mut seqs = seqs
		.into_iter()
		.zip(&rows)
		.map(|((ids, dir, logits, images), rows)| {
			let e = all[at * w..][..ids.len() * w].to_vec();
			at += ids.len();
			let mut emb = fr::embeddings(ck, ids)?;
			for (i, v) in images {
				let at = i.start * w..(i.start + i.tokens()) * w;
				let room = emb.get_mut(at).filter(|r| r.len() == v.len());
				room.ok_or_else(|| format!("{i:?} with {} values", v.len()))?
					.copy_from_slice(v);
			}
			if let Some(dir) = dir.as_ref().filter(|_| !logits) {
				put(&dir.join("ngram_ids.i64"), rows.as_flattened())?;
				put(&dir.join("ngram_emb.f32"), &e)?;
				put(&dir.join("X.f32"), &emb)?;
			}
			Ok(Seq {
				ids,
				dir,
				logits,
				turns: turns(&images.iter().map(|i| i.0).collect::<Vec<_>>(), ids.len()),
				e,
				x: fr::streams(&emb, w),
				emb,
			})
		})
		.collect::<Result<Vec<_>, String>>()?;
	drop(all);
	let mut counts = vec![0u64; (d.nl + 1) * d.ne];
	let mut count = |l: usize, r: &Routes| {
		for p in r.iter().flatten() {
			counts[l * d.ne + p.0 as usize] += 1;
		}
	};
	for l in 0..d.nl {
		let t0 = std::time::Instant::now();
		let mut layer = fr::load_layer(ck, l)?;
		for q in &mut seqs {
			layer = layer.turned(&q.turns);
			let taps = fr::forward(ck, &layer, &mut q.x, Some(&q.e), q.ids.len())?;
			match &q.dir {
				Some(_) if q.logits => {}
				Some(dir) => {
					put(&dir.join(format!("L{l}.f32")), &q.x)?;
					put_choice(dir, l, &taps)?;
				}
				None => count(l, &taps.routes),
			}
		}
		log(&format!("layer {l}: {:.0} s", t0.elapsed().as_secs_f64()));
	}
	let (mix, mut mtp) = (fr::Hc::load_final(ck)?, fr::Mtp::load(ck)?);
	for q in &mut seqs {
		mtp = mtp.turned(&q.turns);
		let s = q.ids.len();
		if let Some(dir) = &q.dir {
			put(&dir.join("H.f32"), &mix.apply(&q.x, s).mixed)?;
		}
		if q.logits {
			continue;
		}
		let s = s - 1;
		let mut x = mtp.fuse(&q.x[..s * hcw], &q.emb[w..]).x;
		if let Some(dir) = &q.dir {
			put(&dir.join("LM.f32"), &x)?;
		}
		let (h, taps) = mtp.forward(ck, &mut x, s)?;
		match &q.dir {
			Some(dir) => {
				put(&dir.join(format!("L{}.f32", d.nl)), &x)?;
				put(&dir.join("HM.f32"), &h.mixed)?;
				put_choice(dir, d.nl, &taps)?;
			}
			None => count(d.nl, &taps.routes),
		}
	}
	log("MTP layer done");
	if add {
		return Ok(());
	}
	put(&out.join("counts.u64"), &counts)?;
	let p = out.join("head.bf16");
	if ck.dtype("lm_head.weight")? != "BF16" || ck.shape("lm_head.weight")? != [d.vocab, w] {
		return Err("lm_head.weight: not BF16 [vocab][w]".into());
	}
	let mut f = std::fs::File::create(&p).map_err(|e| er(&p, e))?;
	ck.copy_raw("lm_head.weight", &mut f)?;
	std::fs::copy(ck.dir.join("config.json"), &done).map_err(|e| er(&done, e))?;
	Ok(())
}

/// A complete set of reference points.
pub struct Ref {
	dir: PathBuf,
	pub d: Dims,
}

impl Ref {
	pub fn open(dir: &Path) -> Result<Ref, String> {
		let p = dir.join("config.json");
		let c = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
		Ok(Ref {
			dir: dir.to_path_buf(),
			d: Dims::from_config(&parse_json(&c)?)?,
		})
	}

	/// The output head `[vocab][w]`.
	pub fn head(&self) -> Result<Vec<f32>, String> {
		let b: Vec<u16> = get(&self.dir.join("head.bf16"), self.d.vocab * self.d.w)?;
		Ok(b.iter()
			.map(|&v| f32::from_bits((v as u32) << 16))
			.collect())
	}

	/// Per layer (the MTP layer last) and expert, the tokens of the
	/// calibration texts routed to it.
	pub fn counts(&self) -> Result<Vec<u64>, String> {
		get(&self.dir.join("counts.u64"), (self.d.nl + 1) * self.d.ne)
	}

	pub fn text(&self, name: &str) -> Result<Text, String> {
		let dir = self.dir.join(name);
		let p = dir.join("ids.txt");
		let ids = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
		let ids = parse_ids(&ids)?;
		let images: Vec<Img> = match std::fs::read_to_string(dir.join("images.txt")) {
			Ok(s) => parse_ids(&s)?
				.chunks(3)
				.map(
					|c| match c.iter().map(|&v| v as usize).collect::<Vec<_>>()[..] {
						[start, gw, gh] if start + gw * gh <= ids.len() => {
							Ok(Img { start, gw, gh })
						}
						_ => Err(format!("{name}: images.txt does not fit ids.txt")),
					},
				)
				.collect::<Result<_, _>>()?,
			Err(_) => Vec::new(),
		};
		let scored: Vec<bool> = match std::fs::read_to_string(dir.join("scored.txt")) {
			Ok(s) => parse_ids(&s)?.iter().map(|&v| v != 0).collect(),
			// (a placeholder is nothing to predict, or to predict from)
			Err(_) => (0..ids.len())
				.map(|p| {
					images
						.iter()
						.all(|i| p + 1 < i.start || p >= i.start + i.tokens())
				})
				.collect(),
		};
		if scored.len() != ids.len() {
			return Err(format!("{name}: scored.txt does not fit ids.txt"));
		}
		Ok(Text {
			dir,
			d: self.d,
			all: ids.len(),
			ids,
			scored,
			images,
		})
	}
}

/// The reference points of one text. Layer `nl` is the MTP layer.
pub struct Text {
	dir: PathBuf,
	pub d: Dims,
	/// the positions the files hold
	all: usize,
	pub ids: Vec<u32>,
	/// per position whether the next token counts in a check of the logits
	scored: Vec<bool>,
	pub images: Vec<Img>,
}

impl Text {
	/// Only its first `n` positions: nothing looks ahead, so they are
	/// reference points of their own.
	pub fn truncate(&mut self, n: usize) {
		self.ids.truncate(n);
		self.scored.truncate(n);
	}

	/// Where its positions stand in the rotary embedding, if it has images.
	pub fn turns(&self) -> Option<fr::Turns> {
		turns(&self.images, self.ids.len())
	}

	/// The input embeddings `[s][w]`, with the images' in place.
	pub fn embeddings(&self) -> Result<Vec<f32>, String> {
		self.get("X.f32", 0, self.d.w)
	}

	/// The positions layer `l` runs over.
	pub fn len(&self, l: usize) -> usize {
		self.ids.len() - (l == self.d.nl) as usize
	}

	/// The values of the positions of layer `l` in a file with `k` each.
	fn get<T: Num>(&self, f: &str, l: usize, k: usize) -> Result<Vec<T>, String> {
		let all = self.all - (l == self.d.nl) as usize;
		get_first(&self.dir.join(f), self.len(l) * k, all * k)
	}

	fn streams(&self, f: &str, l: usize) -> Result<Vec<f32>, String> {
		self.get(f, l, self.d.hcw())
	}

	/// The streams layer `l` reads, `[s][4 w]`.
	pub fn input(&self, l: usize) -> Result<Vec<f32>, String> {
		if l == self.d.nl {
			return self.streams("LM.f32", l);
		}
		if l > 0 {
			return self.streams(&format!("L{}.f32", l - 1), l);
		}
		Ok(fr::streams(&self.embeddings()?, self.d.w))
	}

	/// The streams after layer `l`.
	pub fn output(&self, l: usize) -> Result<Vec<f32>, String> {
		self.streams(&format!("L{l}.f32"), l)
	}

	/// The n-gram embeddings `[s][w]`.
	pub fn ngram(&self) -> Result<Vec<f32>, String> {
		self.get("ngram_emb.f32", 0, self.d.w)
	}

	/// The n-gram table's rows `[s][16]`.
	pub fn ngram_ids(&self) -> Result<Vec<u64>, String> {
		self.get("ngram_ids.i64", 0, ngram::HEADS)
	}

	/// The experts layer `l` routes each position to, and their weights.
	pub fn routes(&self, l: usize) -> Result<Routes, String> {
		let k = self.d.topk;
		let r: Vec<u16> = self.get(&format!("R{l}.u16"), l, k)?;
		let w: Vec<f32> = self.get(&format!("W{l}.f32"), l, k)?;
		Ok(r.chunks_exact(k)
			.zip(w.chunks_exact(k))
			.map(|(r, w)| r.iter().copied().zip(w.iter().copied()).collect())
			.collect())
	}

	/// The complete blocks each query of attention layer `l` keeps.
	pub fn blocks(&self, l: usize) -> Result<Vec<Vec<u32>>, String> {
		let b: Vec<u32> = self.get(&format!("I{l}.u32"), l, ITOP)?;
		Ok(b.chunks_exact(ITOP)
			.map(|r| r.iter().copied().take_while(|&v| v != NONE).collect())
			.collect())
	}

	/// The head's input at positions `[p0, p0 + n)`, of the main model.
	pub fn hidden(&self, p0: usize, n: usize) -> Result<Vec<f32>, String> {
		self.head_input(MAIN, p0, n)
	}

	fn head_input(&self, of: &str, p0: usize, n: usize) -> Result<Vec<f32>, String> {
		get_at(&self.dir.join(of), p0 * self.d.w, n * self.d.w)
	}
}

/// The head's input of the main model and of the MTP layer.
const MAIN: &str = "H.f32";
const MTP: &str = "HM.f32";

/// What a layer chose: its routes and, of an attention layer, each query's
/// key positions (as [`fr::Taps`]).
pub struct Choice {
	pub routes: Routes,
	pub keys: Vec<Vec<u32>>,
}

/// A model to check: the float model, or a quantized one simulated. One that has
/// to know of a text's images is told before ([`Text::turns`]).
pub trait Candidate {
	/// The streams that enter layer 0 `[s][4 w]` and the n-gram embeddings
	/// `[s][w]` of a text: the reference's, for a candidate without tables.
	fn inputs(&mut self, t: &Text) -> Result<(Vec<f32>, Vec<f32>), String> {
		Ok((t.input(0)?, t.ngram()?))
	}
	/// Layer `l` (`nl` = the MTP layer) over the streams `x` `[s][4 w]`, in
	/// place, from zero state; `e`: the n-gram embeddings `[s][w]`.
	fn layer(&mut self, l: usize, x: &mut [f32], e: &[f32], s: usize) -> Result<Choice, String>;
	/// The head's input `[s][w]` from the streams after the last main layer.
	fn mix(&mut self, x: &[f32], s: usize) -> Result<Vec<f32>, String>;
	/// The head's input `[s][w]` of the MTP layer, from the streams after the
	/// last main layer `h` `[s][4 w]` and the token after each, `next`.
	fn mtp(&mut self, h: &[f32], next: &[u32]) -> Result<Vec<f32>, String>;
	/// The logits `[n][vocab]` of head inputs `h` `[n][w]`; `head` is the
	/// reference's head, for a candidate without one of its own.
	fn logits(&mut self, h: &[f32], n: usize, head: &[f32]) -> Result<Vec<f32>, String> {
		Ok(linear(h, n, h.len() / n, head, head.len() * n / h.len()))
	}
}

/// The float model from the checkpoint, with rounded MatMul inputs and experts if asked.
pub struct Float {
	pub ck: Checkpoint,
	pub act8: fr::Act8,
	/// how the routed experts' weights are
	pub round: Option<Round>,
	/// [`Text::turns`]
	pub turns: Option<fr::Turns>,
}

impl Candidate for Float {
	fn layer(&mut self, l: usize, x: &mut [f32], e: &[f32], s: usize) -> Result<Choice, String> {
		let rounded = self.round.map(|r| Rounded(&self.ck, r));
		let ex: &dyn fr::Experts = match &rounded {
			Some(r) => r,
			None => &self.ck,
		};
		let taps = if l == Dims::of(&self.ck)?.nl {
			let mut m = fr::Mtp::load(&self.ck)?.turned(&self.turns);
			m.layer.act8 = self.act8;
			m.forward(ex, x, s)?.1
		} else {
			let mut m = fr::load_layer(&self.ck, l)?.turned(&self.turns);
			m.act8 = self.act8;
			fr::forward(ex, &m, x, Some(e), s)?
		};
		Ok(Choice {
			routes: taps.routes,
			keys: taps.keys,
		})
	}

	fn mix(&mut self, x: &[f32], s: usize) -> Result<Vec<f32>, String> {
		fr::final_mix(&self.ck, x, s)
	}

	fn mtp(&mut self, h: &[f32], next: &[u32]) -> Result<Vec<f32>, String> {
		let mut m = fr::Mtp::load(&self.ck)?;
		m.layer.act8 = self.act8;
		let mut x = m.fuse(h, &fr::embeddings(&self.ck, next)?).x;
		Ok(m.forward(&self.ck, &mut x, next.len())?.0.mixed)
	}
}

/// One layer against the reference.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerReport {
	/// error of the streams after the layer, relative to the streams
	pub streams: f64,
	/// the same error relative to what the layer adds to its input
	pub update: f64,
	/// the 99th percentile of `update` over the positions
	pub update_p99: f64,
	/// routed experts that differ, of how many, and the mean routing weight
	/// per position of the reference's experts that were not chosen
	pub experts: (usize, usize),
	pub lost: f64,
	/// selected blocks that differ, of how many (attention layers)
	pub blocks: (usize, usize),
}

impl LayerReport {
	/// Within a quantized layer's limits.
	pub fn pass(&self) -> bool {
		self.update <= LAYER_UPDATE
			&& self.experts.0 as f64 <= LAYER_EXPERTS * self.experts.1 as f64
	}
}

impl std::fmt::Display for LayerReport {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		write!(
			f,
			"update error {:.2e} (p99 {:.2e}), streams {:.2e}; {} of {} experts differ (weight {:.2e})",
			self.update, self.update_p99, self.streams, self.experts.0, self.experts.1, self.lost
		)?;
		if self.blocks.1 > 0 {
			write!(f, "; {} of {} blocks differ", self.blocks.0, self.blocks.1)?;
		}
		Ok(())
	}
}

/// The value at quantile `q` of `v` (nearest rank); NaN sorts last.
fn percentile(v: &[f64], q: f64) -> f64 {
	let mut v = v.to_vec();
	v.sort_unstable_by(f64::total_cmp);
	v[((q * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1]
}

/// `x` and `choice` against the reference `want` and its choices, for a layer
/// that read `input`.
fn report(
	x: &[f32],
	choice: &Choice,
	input: &[f32],
	want: &[f32],
	routes: &Routes,
	want_blocks: &[Vec<u32>],
) -> Result<LayerReport, String> {
	let s = routes.len();
	if x.len() != want.len() || choice.routes.len() != s || choice.keys.len() != want_blocks.len() {
		return Err("the candidate returned other sizes than the reference".into());
	}
	let n = want.len() / s;
	let (mut e2, mut u2, mut r2) = (0f64, 0f64, 0f64);
	let mut at = Vec::with_capacity(s);
	for ((x, i), w) in x
		.chunks_exact(n)
		.zip(input.chunks_exact(n))
		.zip(want.chunks_exact(n))
	{
		let (mut e, mut u) = (0f64, 0f64);
		for ((x, i), w) in x.iter().zip(i).zip(w) {
			e += ((x - w) as f64).powi(2);
			u += ((w - i) as f64).powi(2);
			r2 += (*w as f64).powi(2);
		}
		at.push((e / u.max(f64::MIN_POSITIVE)).sqrt());
		e2 += e;
		u2 += u;
	}
	let (mut differ, mut lost) = (0, 0f64);
	for (r, o) in routes.iter().zip(&choice.routes) {
		for p in r {
			if !o.iter().any(|q| q.0 == p.0) {
				differ += 1;
				lost += p.1 as f64;
			}
		}
	}
	let (mut miss, mut all) = (0, 0);
	for (r, o) in want_blocks.iter().zip(blocks(&choice.keys)) {
		miss += r.iter().filter(|b| o.binary_search(b).is_err()).count();
		all += r.len();
	}
	Ok(LayerReport {
		streams: (e2 / r2).sqrt(),
		update: (e2 / u2).sqrt(),
		update_p99: percentile(&at, 0.99),
		experts: (differ, s * routes[0].len()),
		lost: lost / s as f64,
		blocks: (miss, all),
	})
}

/// Layer `l` of `c`, fed the reference's input.
pub fn check_layer(t: &Text, c: &mut dyn Candidate, l: usize) -> Result<LayerReport, String> {
	let input = t.input(l)?;
	let mut x = input.clone();
	let choice = c.layer(l, &mut x, &t.ngram()?, t.len(l))?;
	let blocks = if l == t.d.nl || fr::is_attn(l) {
		t.blocks(l)?
	} else {
		Vec::new()
	};
	report(&x, &choice, &input, &t.output(l)?, &t.routes(l)?, &blocks)
}

/// Logits against the reference's.
#[derive(Debug, Clone, PartialEq)]
pub struct Kl {
	/// positions
	pub n: usize,
	pub mean: f64,
	pub p999: f64,
	pub max: f64,
	/// positions whose arg max agrees
	pub top1: usize,
}

impl Kl {
	pub(crate) fn of(v: &[(f64, bool)]) -> Kl {
		let k: Vec<f64> = v.iter().map(|p| p.0).collect();
		Kl {
			n: v.len(),
			mean: k.iter().sum::<f64>() / v.len() as f64,
			p999: percentile(&k, 0.999),
			max: percentile(&k, 1.0),
			top1: v.iter().filter(|p| p.1).count(),
		}
	}

	/// Within the accuracy gate.
	pub fn pass(&self) -> bool {
		self.mean <= GATE_KL && self.top1 as f64 >= GATE_TOP1 * self.n as f64
	}
}

impl std::fmt::Display for Kl {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		write!(
			f,
			"KL mean {:.6}, 99.9th percentile {:.6}, max {:.6}; top-1 {} of {} ({:.2} %): gate {}",
			self.mean,
			self.p999,
			self.max,
			self.top1,
			self.n,
			100.0 * self.top1 as f64 / self.n as f64,
			if self.pass() { "passed" } else { "FAILED" }
		)
	}
}

/// The logits `f(position, count, head)` of positions `range` against the
/// reference's of `of` ([`MAIN`] or [`MTP`]), over the text's scored ones.
fn kl_over(
	r: &Ref,
	t: &Text,
	of: &str,
	range: std::ops::Range<usize>,
	f: impl FnMut(usize, usize, &[f32]) -> Result<Vec<f32>, String>,
) -> Result<Kl, String> {
	let at: Vec<_> = kl_at(r, t, of, range, f)?.into_iter().flatten().collect();
	if at.is_empty() {
		return Err("no scored position among the checked ones".into());
	}
	Ok(Kl::of(&at))
}

/// [`kl_over`] position by position, nothing for those that are not scored.
fn kl_at(
	r: &Ref,
	t: &Text,
	of: &str,
	range: std::ops::Range<usize>,
	mut f: impl FnMut(usize, usize, &[f32]) -> Result<Vec<f32>, String>,
) -> Result<Vec<Option<(f64, bool)>>, String> {
	let (head, v) = (r.head()?, r.d.vocab);
	let mut at = Vec::with_capacity(range.len());
	for p in range.clone().step_by(ROWS) {
		let m = ROWS.min(range.end - p);
		let want = linear(&t.head_input(of, p, m)?, m, r.d.w, &head, v);
		let ours = f(p, m, &head)?;
		if ours.len() != want.len() {
			return Err("the candidate returned other sizes than the reference".into());
		}
		let out = std::sync::Mutex::new(vec![(0f64, false); m]);
		par_for(m, |i| {
			let k = crate::kl_row(&want[i * v..][..v], &ours[i * v..][..v]);
			out.lock().unwrap()[i] = k;
		});
		at.extend(out.into_inner().unwrap());
	}
	// the MTP layer predicts the token after the next
	let first = range.start + (of == MTP) as usize;
	let scored = at.into_iter().zip(&t.scored[first..]);
	Ok(scored.map(|(k, s)| s.then_some(k)).collect())
}

/// The logits `[n][vocab]` that `f(position, n)` gives for the consecutive
/// positions of a text, asked for in their order: over the whole text, then
/// over each of `parts` equal stretches of it that has scored positions, with
/// its first position.
pub fn check_engine(
	r: &Ref,
	t: &Text,
	parts: usize,
	mut f: impl FnMut(usize, usize) -> Result<Vec<f32>, String>,
) -> Result<(Kl, Vec<(usize, Kl)>), String> {
	let at = kl_at(r, t, MAIN, 0..t.ids.len(), |p, n, _| f(p, n))?;
	if let Ok(p) = std::env::var("Q4_KL") {
		let l = |v: &Option<(f64, bool)>| match v {
			Some((k, top)) => format!("{k:.6} {}\n", *top as u8),
			None => "-\n".into(),
		};
		std::fs::write(&p, at.iter().map(l).collect::<String>())
			.map_err(|e| format!("{p}: {e}"))?;
	}
	let of = |v: &[Option<(f64, bool)>]| {
		let v: Vec<_> = v.iter().copied().flatten().collect();
		(!v.is_empty()).then(|| Kl::of(&v))
	};
	let all = of(&at).ok_or("no scored position among the checked ones")?;
	let len = at.len().div_ceil(parts);
	let each = at.chunks(len).enumerate();
	Ok((
		all,
		each.filter_map(|(i, v)| Some((i * len, of(v)?))).collect(),
	))
}

/// All main layers of `c` in sequence from the token embeddings: its logits at
/// every position and the streams after the last layer. `each` gets every
/// layer's report (its errors include those of the layers before).
pub fn check_run(
	r: &Ref,
	t: &Text,
	c: &mut dyn Candidate,
	each: &mut dyn FnMut(usize, &LayerReport),
) -> Result<(Kl, Vec<f32>), String> {
	let s = t.ids.len();
	let (mut x, e) = c.inputs(t)?;
	for l in 0..t.d.nl {
		let choice = c.layer(l, &mut x, &e, s)?;
		let blocks = if fr::is_attn(l) {
			t.blocks(l)?
		} else {
			Vec::new()
		};
		each(
			l,
			&report(
				&x,
				&choice,
				&t.input(l)?,
				&t.output(l)?,
				&t.routes(l)?,
				&blocks,
			)?,
		);
	}
	let h = c.mix(&x, s)?;
	let w = t.d.w;
	let kl = kl_over(r, t, MAIN, 0..s, |p, n, head| {
		c.logits(&h[p * w..][..n * w], n, head)
	})?;
	Ok((kl, x))
}

/// The MTP layer of `c` on the streams `x` after the last main layer (default:
/// the reference's), its logits against those of the reference's MTP layer.
pub fn check_mtp(
	r: &Ref,
	t: &Text,
	c: &mut dyn Candidate,
	x: Option<&[f32]>,
) -> Result<Kl, String> {
	let (s, w) = (t.ids.len() - 1, t.d.w);
	let own;
	let x = match x {
		Some(x) => x,
		None => {
			own = t.output(t.d.nl - 1)?;
			&own
		}
	};
	if !t.images.is_empty() {
		return Err("the MTP layer is checked on texts without images only".into());
	}
	let h = c.mtp(&x[..s * t.d.hcw()], &t.ids[1..])?;
	kl_over(r, t, MTP, 0..s, |p, n, head| {
		c.logits(&h[p * w..][..n * w], n, head)
	})
}

/// The head's inputs `h` `[s][w]` through another head `[vocab][w]`.
pub fn check_head(r: &Ref, t: &Text, h: &[f32], head: &[f32]) -> Result<Kl, String> {
	let w = t.d.w;
	kl_over(r, t, MAIN, 0..t.ids.len(), |p, n, _| {
		Ok(linear(&h[p * w..][..n * w], n, w, head, r.d.vocab))
	})
}

/// The head's inputs `h` `[s][w]` through the reference's head.
pub fn check_hidden(r: &Ref, t: &Text, h: &[f32]) -> Result<Kl, String> {
	let w = t.d.w;
	kl_over(r, t, MAIN, 0..t.ids.len(), |p, n, head| {
		Ok(linear(&h[p * w..][..n * w], n, w, head, r.d.vocab))
	})
}

/// A file of logits `[n][vocab]` f32 of the consecutive positions from `p0`
/// on; without `p0` the text's last ones.
pub fn check_logits(r: &Ref, t: &Text, file: &Path, p0: Option<usize>) -> Result<Kl, String> {
	let len = file
		.metadata()
		.map_err(|e| format!("{}: {e}", file.display()))?
		.len() as usize;
	let (v, s) = (r.d.vocab, t.ids.len());
	let n = len / (4 * v);
	let p0 = p0.unwrap_or(s.saturating_sub(n));
	if n == 0 || len != n * 4 * v || p0 + n > s {
		return Err(format!(
			"{}: {len} bytes are no logits of {v} values at positions {p0}.. of {s}",
			file.display()
		));
	}
	kl_over(r, t, MAIN, p0..p0 + n, |p, n, _| {
		get_at(file, (p - p0) * v, n * v)
	})
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn percentiles_are_nearest_rank() {
		let v: Vec<f64> = (1..=2000).rev().map(f64::from).collect();
		assert_eq!(percentile(&v, 0.999), 1998.0);
		assert_eq!(percentile(&v, 1.0), 2000.0);
		assert_eq!(percentile(&[7.0], 0.999), 7.0);
	}

	#[test]
	fn the_gate_fails_on_each_limit_and_on_nan() {
		let kl =
			|k: f64, ok: usize| Kl::of(&(0..100).map(|i| (k, i < ok)).collect::<Vec<_>>()).pass();
		assert!(kl(0.03, 94));
		assert!(!kl(0.031, 94));
		assert!(!kl(0.03, 93));
		assert!(!kl(f64::NAN, 100));
	}

	#[test]
	fn blocks_leave_out_the_incomplete_tail() {
		// query 5 sees block 0 and the tail 4, 5; query 7 blocks 0 and 1
		let k = vec![
			vec![],
			vec![],
			vec![],
			vec![],
			vec![],
			(0..6).collect(),
			vec![],
			(0..8).collect(),
		];
		let b = blocks(&k);
		assert_eq!(b[5], [0]);
		assert_eq!(b[7], [0, 1]);
	}

	#[test]
	fn a_layer_report_measures_the_difference() {
		let (input, want) = ([0f32, 0.0, 1.0, 1.0], [3f32, 4.0, 1.0, 2.0]);
		let routes: Routes = vec![vec![(1, 0.75), (2, 0.25)], vec![(3, 0.5), (4, 0.5)]];
		let choice = |r: Routes| Choice {
			routes: r,
			keys: vec![(0..4).collect(); 2],
		};
		let wb = vec![vec![]; 2];
		let same = report(&want, &choice(routes.clone()), &input, &want, &routes, &wb).unwrap();
		assert_eq!((same.update, same.streams, same.lost), (0.0, 0.0, 0.0));
		assert_eq!(same.experts, (0, 4));
		// the second position off by its whole update, expert 2 replaced
		let other = vec![vec![(1, 0.75), (9, 0.25)], routes[1].clone()];
		let r = report(
			&[3.0, 4.0, 1.0, 1.0],
			&choice(other),
			&input,
			&want,
			&routes,
			&wb,
		)
		.unwrap();
		assert_eq!((r.experts, r.lost, r.update_p99), ((1, 4), 0.125, 1.0));
		assert!(same.pass() && !r.pass());
		let nan = LayerReport {
			update: f64::NAN,
			..same.clone()
		};
		assert!(!nan.pass());
		assert!((r.update - (1f64 / 26.0).sqrt()).abs() < 1e-12);
		assert!((r.streams - (1f64 / 30.0).sqrt()).abs() < 1e-12);
		assert!(report(
			&want[..2],
			&choice(routes.clone()),
			&input,
			&want,
			&routes,
			&wb
		)
		.is_err());
	}

	#[test]
	fn files_round_trip_and_refuse_another_size() {
		let p = std::env::temp_dir().join(format!("refpts-{}.bin", std::process::id()));
		put(&p, &[1u32, 2, NONE]).unwrap();
		assert_eq!(get::<u32>(&p, 3).unwrap(), [1, 2, NONE]);
		assert_eq!(get_at::<u32>(&p, 1, 1).unwrap(), [2]);
		assert!(get::<u32>(&p, 2).is_err());
		assert!(get_at::<u32>(&p, 2, 2).is_err());
		std::fs::remove_file(&p).unwrap();
	}
}
