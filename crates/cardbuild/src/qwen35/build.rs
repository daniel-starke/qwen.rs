//! The 27B's build for the discrete GPU (`qcli BF16_DIR --card-build OUT`), calibrated on the float
//! model and encoded on the card. `OUT` then holds the whole model:
//!
//! | file | content |
//! |---|---|
//! | `config.json`, `tokenizer/` | the checkpoint's |
//! | `emb_table.f16` | token embeddings `[vocab][w]` |
//! | `layer-NN.safetensors` | a layer: its [`matrices`] and its vectors ([`small_names`]) |
//! | `head.safetensors` | `norm`, the final norm, and `lm_head` |
//! | `mtp.safetensors` | the MTP layer, an attention layer with `embedding_norm`, `embedding`, `hidden_norm`, `hidden` `[w][w]` before it and `norm` after it |
//! | `dflash.safetensors` | the DFlash2 drafter ([`drafter`]) |
//! | `vision.safetensors` | the vision tower ([`crate::qwen4::tower`]) |
//! | `model.card` | names all of these for the engine |
//!
//! Matrices are stored as in [`crate::qwen4::layer`], all for the Hadamard transform of their input.
//! `OUT/cal` is the build's own state: the calibration texts' tokens and their hidden states before
//! some layers, from which a stopped build goes on.

use super::*;
use crate::{mkdir, say, step_emb, step_tokenizer, Options};

pub const CONFIG: &str = "config.json";
pub const HEAD: &str = "head.safetensors";
pub const MTP: &str = "mtp.safetensors";
pub const VISION: &str = "vision.safetensors";

/// A matrix' format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
	/// the trellis code with 4 and with 8 bits
	T4,
	T8,
	I8,
}

impl Format {
	pub fn parse(s: &str) -> Result<Format, String> {
		match s {
			"t4" => Ok(Format::T4),
			"t8" => Ok(Format::T8),
			"i8" => Ok(Format::I8),
			_ => Err(format!("{s}: no format (t4, t8, i8)")),
		}
	}
}

/// The formats of the model's parts; the delta-nets' small projections a and b are int8.
#[derive(Clone, Copy, Debug)]
pub struct Formats {
	pub layers: Format,
	pub head: Format,
	pub mtp: Format,
	pub drafter: Format,
}

pub const DECIDED: Formats = Formats {
	layers: Format::T4,
	head: Format::T4,
	mtp: Format::T4,
	drafter: Format::T4,
};

/// The layers before which the calibration's hidden states are kept beside the one after the last:
/// after the ones whose output the drafter reads.
const KEPT: [usize; 5] = [6, 20, 34, 48, 62];

/// Tries of a build whose card was lost or lent to another application, and the seconds between.
const TRIES: usize = 6;
const PAUSE: u64 = 20;

/// Appends `w` `[..][k]` as `n`.
pub(super) fn quantize(
	net: &mut Net,
	out: &mut Dense,
	n: &str,
	w: Vec<f32>,
	f: &Feedback,
	fmt: Format,
) -> Result<(), String> {
	let _s = span(|| format!("encode {n}"));
	match fmt {
		Format::I8 => out.mat(n, &int8(w, f.k, f)),
		_ => out.coded(n, &net.g.trellis(w, f.k, true, f, fmt == Format::T8)?),
	}
	Ok(())
}

/// The calibration: its texts in pieces, and their hidden states.
pub(super) struct Cal<'a> {
	ck: &'a Checkpoint,
	d: Dims,
	dir: PathBuf,
	pub ids: Vec<Vec<u32>>,
}

impl<'a> Cal<'a> {
	pub fn open(ck: &'a Checkpoint, out: &Path) -> Result<Cal<'a>, String> {
		let (dir, ids) = (out.join("cal"), crate::qwen35_calibration(ck)?);
		mkdir(&dir)?;
		let p = dir.join("ids.txt");
		let list = |v: &Vec<u32>| v.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
		let text = ids.iter().map(list).collect::<Vec<_>>().join("\n");
		match std::fs::read_to_string(&p) {
			Ok(t) if t != text => {
				return Err(format!("{}: of other texts, delete it", dir.display()))
			}
			Ok(_) => {}
			Err(_) => crate::qwen4::cal::put(&p, text.as_bytes())?,
		}
		let d = Dims::of(ck)?;
		Ok(Cal { ck, d, dir, ids })
	}

	fn path(&self, l: usize) -> PathBuf {
		self.dir.join(format!("X{l:02}.f32"))
	}

	pub fn pieces(&self) -> Vec<usize> {
		self.ids.iter().map(Vec::len).collect()
	}

	/// The layers before which the hidden states are kept: [`KEPT`] and after the last.
	fn kept(&self) -> impl Iterator<Item = usize> + '_ {
		let nl = self.d.nl;
		KEPT.into_iter().filter(move |&l| l < nl).chain([nl])
	}

	/// The hidden states before layer `l`, one of [`Cal::kept`].
	pub fn before(&self, l: usize) -> Result<Vec<f32>, String> {
		let x = get(&self.path(l))?;
		match x.len() == self.pieces().iter().sum::<usize>() * self.d.w {
			true => Ok(x),
			false => Err(format!("{}: not whole", self.path(l).display())),
		}
	}

	/// The last layer up to which all layers' files and all kept states are there.
	fn reached(&self, out: &Path) -> usize {
		let built = (0..self.d.nl).take_while(|&l| crate::qwen4::layer_path(out, l).exists());
		let built = built.count();
		self.kept()
			.take_while(|&l| l <= built && self.path(l).exists())
			.last()
			.unwrap_or(0)
	}
}

/// The layers that are missing in `out`, and the hidden states the other parts are calibrated on.
fn layers(
	net: &mut Net,
	c: &Cal,
	out: &Path,
	f: &Formats,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let (from, d) = (c.reached(out), c.d);
	if from == d.nl {
		return Ok(());
	}
	let (ck, pieces) = (c.ck, c.pieces());
	let most = *pieces.iter().max().ok_or("no text")?;
	let mut x = match from {
		0 => embeddings(ck, c.ids.iter().flatten().copied())?,
		l => c.before(l)?,
	};
	for l in from..d.nl {
		let (t0, start) = (Instant::now(), net.g().mark());
		if net.g().crowded() {
			return Err("another application needs the card's memory".into());
		}
		let p = crate::qwen4::layer_path(out, l);
		let todo = !p.exists();
		let grams = match todo {
			true => {
				let at = net.no_moments(&taps(&d))?;
				Some([at[0], at[1], at[2], at[3]])
			}
			false => None,
		};
		let s = small(ck, l)?;
		let mats = part(net, ck, l, &s, &mut x, (&pieces, most), grams)?;
		let tf = t0.elapsed().as_secs_f64();
		if let Some((mats, hs)) = mats {
			net.g().reset(&start);
			let mut o = Dense(Vec::new());
			encode(net, &mut o, named(&d, l, mats, f.layers), hs)?;
			vectors(&mut o, &s);
			write(&p, "qwen35-layer", l, &o)?;
		}
		net.g().reset(&start);
		if c.kept().any(|k| k == l + 1) {
			put(&c.path(l + 1), &x)?;
		}
		log(&format!(
			"layer {l}: forward {tf:.1} s, all {:.1} s",
			t0.elapsed().as_secs_f64()
		));
	}
	Ok(())
}

/// A layer's matrices as they are read, and the second moments of its [`taps`].
type Todo = (Vec<Vec<f32>>, Vec<Moments>);

/// Second moments `[k][k]`, and `k`.
pub(super) type Moments = (Vec<f32>, usize);

/// A matrix to encode: its name, which moments are its input's, its format and its values.
pub(super) type Job = (String, usize, Format, Vec<f32>);

/// Layer `l` over the pieces in `x`; with `grams` what its quantization needs.
fn part(
	net: &mut Net,
	ck: &Checkpoint,
	l: usize,
	s: &Small,
	x: &mut [f32],
	(pieces, most): (&[usize], usize),
	grams: Option<[At; 4]>,
) -> Result<Option<Todo>, String> {
	let (c, d) = (net.consts(s, most)?, net.d);
	let (mut mats, mut w) = (Vec::new(), Vec::new());
	for m in matrices(&d, is_attn(&d, l)) {
		let v = ck.mat(&format!("{}.{}.weight", prefix(&d, l), m.tensor), m.n, m.k)?;
		w.push(net.put_mat(&v, m.n)?);
		mats.push(v);
	}
	net.layers(&c, &w, &[Act::Float; 4], x, pieces, grams.as_ref())?;
	let Some(grams) = grams else {
		return Ok(None);
	};
	let hs = grams.into_iter().zip(taps(&d));
	let hs = hs.map(|(a, k)| Ok((net.summed(a, k)?, k)));
	Ok(Some((mats, hs.collect::<Result<_, String>>()?)))
}

/// The matrices `mats` of layer `l` in `fmt`, a delta-net's two small ones in int8.
pub(super) fn named(d: &Dims, l: usize, mats: Vec<Vec<f32>>, fmt: Format) -> Vec<Job> {
	let job = |(m, w): (&Matrix, _)| {
		let fmt = match m.name == "delta.a" || m.name == "delta.b" {
			true => Format::I8,
			false => fmt,
		};
		(m.name.to_string(), m.tap, fmt, w)
	};
	matrices(d, is_attn(d, l))
		.iter()
		.zip(mats)
		.map(job)
		.collect()
}

/// Appends `jobs`, which go through the moments `hs` in order: the cores make the next ones' feedback
/// while the card encodes.
pub(super) fn encode(
	net: &mut Net,
	d: &mut Dense,
	jobs: Vec<Job>,
	hs: Vec<Moments>,
) -> Result<(), String> {
	std::thread::scope(|s| {
		let (tx, rx) = std::sync::mpsc::channel();
		s.spawn(move || {
			for (h, k) in hs {
				if tx.send(feedback(&h, k)).is_err() {
					break;
				}
			}
		});
		let mut fb: Vec<Feedback> = Vec::new();
		for (n, of, fmt, w) in jobs {
			while fb.len() <= of {
				fb.push(rx.recv().map_err(|_| format!("{n}: no feedback"))??);
			}
			quantize(net, d, &n, w, &fb[of], fmt)?;
		}
		Ok(())
	})
}

fn vectors(d: &mut Dense, s: &Small) {
	s.iter().for_each(|(n, k, v)| d.vector(n, *k, v));
}

pub(super) fn write(p: &Path, format: &str, l: usize, d: &Dense) -> Result<(), String> {
	layer::write(p, format, l, true, layer::Code::Int4, &d.0)
}

/// [`HEAD`], calibrated on the head's input `h`.
fn head(net: &mut Net, ck: &Checkpoint, out: &Path, h: &[f32], fmt: Format) -> Result<(), String> {
	let w = net.d.w;
	let f = moments_of(net, h, w)?;
	let mut d = Dense(Vec::new());
	let v = ck.shape("lm_head.weight")?[0];
	d.vector("norm", w, &refm::norm_w(ck, FINAL, w)?);
	quantize(
		net,
		&mut d,
		"lm_head",
		ck.mat("lm_head.weight", v, w)?,
		&f,
		fmt,
	)?;
	write(&out.join(HEAD), "qwen35-head", net.d.nl, &d)
}

const FINAL: &str = "model.language_model.norm.weight";

/// The feedback for the inputs `x` `[..][k]`.
pub(super) fn moments_of(net: &mut Net, x: &[f32], k: usize) -> Result<Feedback, String> {
	let mark = net.g().mark();
	let a = net.no_moments(&[k])?[0];
	net.products(x, k, &[], Some(a))?;
	let f = net.feedback(a, k);
	net.g().reset(&mark);
	f
}

/// The MTP layer's file `p`, calibrated on the head's input `h` of the main model.
pub fn mtp(
	net: &mut Net,
	ck: &Checkpoint,
	p: &Path,
	(ids, h): (&[Vec<u32>], &[f32]),
	fmt: Format,
) -> Result<(), String> {
	// (a piece's last position has no next token)
	let pieces: Vec<usize> = ids.iter().map(|p| p.len() - 1).collect();
	let most = *pieces.iter().max().ok_or("no text")?;
	let (dm, w) = (net.d, net.d.w);
	let norm = |n: &str| refm::norm_w(ck, &format!("mtp.{n}.weight"), w);
	let next = ids.iter().flat_map(|p| p[1..].iter().copied());
	let e = embeddings(ck, next)?;
	let now = all_but_last(h, w, &ids.iter().map(Vec::len).collect::<Vec<_>>());
	let mut d = Dense(Vec::new());
	let fc = ck.mat("mtp.fc.weight", w, 2 * w)?;
	let mut x = vec![0f32; e.len()];
	for (i, (n, v)) in [("embedding", e), ("hidden", now)].into_iter().enumerate() {
		let nw = norm(&format!("pre_fc_norm_{n}"))?;
		let v = refm::rmsnorm(&v, w, &nw);
		let m = columns(&fc, 2 * w, i * w, w);
		let mark = net.g().mark();
		let at = net.put_mat(&m, w)?;
		let y = net.products(&v, w, &[(at, w)], None)?;
		net.g().reset(&mark);
		x.iter_mut().zip(&y[0]).for_each(|(x, y)| *x += y);
		let f = moments_of(net, &v, w)?;
		d.vector(&format!("{n}_norm"), w, &nw);
		quantize(net, &mut d, n, m, &f, fmt)?;
	}
	let (s, start) = (small(ck, dm.nl)?, net.g().mark());
	let g = net.no_moments(&taps(&dm))?;
	let g = Some([g[0], g[1], g[2], g[3]]);
	let (mats, hs) = part(net, ck, dm.nl, &s, &mut x, (&pieces, most), g)?.ok_or("no moments")?;
	net.g().reset(&start);
	encode(net, &mut d, named(&dm, dm.nl, mats, fmt), hs)?;
	vectors(&mut d, &s);
	d.vector("norm", w, &norm("norm")?);
	write(p, "qwen35-mtp", dm.nl, &d)
}

/// The rows `x` `[..][w]` of sequences of these lengths without each one's last.
pub(super) fn all_but_last(x: &[f32], w: usize, lens: &[usize]) -> Vec<f32> {
	let (mut o, mut at) = (Vec::with_capacity(x.len()), 0);
	for n in lens {
		o.extend_from_slice(&x[at * w..][..(n - 1) * w]);
		at += n;
	}
	o
}

/// Columns `from` to `from + n` of `w` `[..][k]`.
pub(super) fn columns(w: &[f32], k: usize, from: usize, n: usize) -> Vec<f32> {
	let rows = w.chunks_exact(k);
	rows.flat_map(|r| &r[from..][..n]).copied().collect()
}

/// Everything that is quantized; `drafter`: its checkpoint.
fn weights(
	net: &mut Net,
	ck: &Checkpoint,
	out: &Path,
	from: Option<&Path>,
	f: &Formats,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let c = Cal::open(ck, out)?;
	layers(net, &c, out, f, log)?;
	let (ph, pm) = (out.join(HEAD), out.join(MTP));
	if !(ph.exists() && pm.exists()) {
		let h = refm::final_norm(ck, &c.before(c.d.nl)?)?;
		if !ph.exists() {
			head(net, ck, out, &h, f.head)?;
			log("output head");
		}
		if !pm.exists() {
			mtp(net, ck, &pm, (&c.ids, &h), f.mtp)?;
			log("MTP layer");
		}
	}
	let pd = out.join(drafter::FILE);
	if let (Some(from), false) = (from, pd.exists()) {
		drafter::build(net, ck, from, &c, &pd, f.drafter)?;
		log("drafter");
	}
	Ok(())
}

/// Whether `out` has all that [`weights`] makes of a model of the sizes `d`.
fn whole(d: &Dims, out: &Path, drafter: bool) -> bool {
	let has = |f: &str| out.join(f).exists();
	let layer = |l| crate::qwen4::layer_path(out, l).exists();
	(0..d.nl).all(layer) && has(HEAD) && has(MTP) && (!drafter || has(drafter::FILE))
}

/// [`weights`], gone on with after a failure that may pass.
pub fn all(
	ck: &Checkpoint,
	out: &Path,
	drafter: Option<&Path>,
	f: &Formats,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	mkdir(out)?;
	let d = Dims::of(ck)?;
	if whole(&d, out, drafter.is_some()) {
		return Ok(());
	}
	let mut left = TRIES;
	loop {
		left -= 1;
		let (r, may_pass) = match Net::new(d) {
			Err(e) => (Err(e), true),
			Ok(mut net) => {
				let r = weights(&mut net, ck, out, drafter, f, log);
				(r, net.g().may_pass())
			}
		};
		match r {
			Err(e) if may_pass && left > 0 => {
				log(&format!("{e}; trying again in {PAUSE} s"));
				std::thread::sleep(std::time::Duration::from_secs(PAUSE));
			}
			r => return r,
		}
	}
}

/// `OUT/model.card`.
fn describe(out: &Path) -> Result<(), String> {
	let mut t = format!(
		"# {} on the discrete GPU
arch      = qwen35
weights   = .
emb       = emb_table.f16
tokenizer = tokenizer
",
		crate::QWEN35_NAME
	);
	for (what, key, f) in [
		("drafts of the MTP layer", "mtp       ", MTP),
		("drafts of DFlash2", "dflash    ", drafter::FILE),
		("images", "vision    ", VISION),
	] {
		if out.join(f).exists() {
			t += &format!("# {what}\n{key}= {f}\n");
		}
	}
	let p = out.join("model.card");
	std::fs::write(&p, t).map_err(|e| format!("{}: {e}", p.display()))
}

/// Build what `o` asks for (steps `emb`, `weights`, `vis`, `sets`).
pub fn build(o: &Options, ck: &Checkpoint) -> Result<(), String> {
	if o.wants("emb") {
		let p = o.out.join(CONFIG);
		if !p.exists() {
			std::fs::copy(ck.dir.join(CONFIG), &p).map_err(|e| format!("{}: {e}", p.display()))?;
		}
		step_tokenizer(&ck.dir, &o.out)?;
		step_emb(o, ck)?;
	}
	if o.wants("weights") {
		all(ck, &o.out, o.drafter.as_deref(), &DECIDED, &mut |m| say(m))?;
	}
	if o.wants("vis") && !o.out.join(VISION).exists() {
		crate::qwen4::tower::write(ck, &o.out.join(VISION))?;
		say("vision tower");
	}
	if o.wants("sets") {
		describe(&o.out)?;
	}
	Ok(())
}
