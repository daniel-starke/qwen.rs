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

use std::thread::ScopedJoinHandle;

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

/// The encoder's feedback: in RAM, or for [`Gpu::chains`] where the card has it, `[k][k]` and `[k]`,
/// and `k`.
pub(crate) enum Fed {
	Ram(Feedback),
	Card([At; 2], usize),
}

/// Appends `w` `[..][k]` as `n`.
pub(crate) fn quantize(
	g: &mut Gpu,
	out: &mut Dense,
	n: &str,
	w: Vec<f32>,
	f: &Fed,
	fmt: Format,
) -> Result<(), String> {
	let _s = span(|| format!("encode {n}"));
	let fine = fmt == Format::T8;
	match (f, fmt) {
		(Fed::Ram(f), Format::I8) => out.mat(n, &int8(w, f.k, f)),
		(Fed::Ram(f), _) => out.coded(n, &g.trellis(w, f.k, true, f, fine)?),
		(Fed::Card(..), Format::I8) => return Err(format!("{n}: int8 is made on the cores")),
		(Fed::Card(at, k), _) => out.coded(n, &g.coded(&w, *k, true, *at, fine)?),
	}
	Ok(())
}

/// The calibration: its texts in pieces, and their hidden states.
pub(crate) struct Cal<'a> {
	pub ck: &'a Checkpoint,
	dir: PathBuf,
	pub ids: Vec<Vec<u32>>,
	/// the model's layers and its width
	pub nl: usize,
	pub w: usize,
	/// the layers before which the hidden states are kept beside the ones after the last
	kept: &'static [usize],
}

/// The 27B's.
pub(super) fn calibration<'a>(ck: &'a Checkpoint, out: &Path) -> Result<Cal<'a>, String> {
	let d = Dims::of(ck)?;
	Cal::open(ck, out, crate::qwen35_calibration(ck)?, [d.nl, d.w], &KEPT)
}

impl<'a> Cal<'a> {
	pub fn open(
		ck: &'a Checkpoint,
		out: &Path,
		ids: Vec<Vec<u32>>,
		[nl, w]: [usize; 2],
		kept: &'static [usize],
	) -> Result<Cal<'a>, String> {
		let dir = out.join("cal");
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
		Ok(Cal {
			ck,
			dir,
			ids,
			nl,
			w,
			kept,
		})
	}

	fn path(&self, l: usize) -> PathBuf {
		self.dir.join(format!("X{l:02}.f32"))
	}

	pub fn pieces(&self) -> Vec<usize> {
		self.ids.iter().map(Vec::len).collect()
	}

	/// The layers before which the hidden states are kept, the number of layers for after the last.
	fn kept(&self) -> impl Iterator<Item = usize> + '_ {
		let nl = self.nl;
		let kept = self.kept.iter().copied();
		kept.filter(move |&l| l < nl).chain([nl])
	}

	/// The hidden states after the last layer.
	pub fn after(&self) -> Result<Vec<f32>, String> {
		self.before(self.nl)
	}

	/// The hidden states before layer `l`, one of [`Cal::kept`].
	pub fn before(&self, l: usize) -> Result<Vec<f32>, String> {
		let x = get(&self.path(l))?;
		match x.len() == self.pieces().iter().sum::<usize>() * self.w {
			true => Ok(x),
			false => Err(format!("{}: not whole", self.path(l).display())),
		}
	}

	/// The last layer up to which all layers' files and all kept states are there.
	fn reached(&self, out: &Path) -> usize {
		let built = (0..self.nl).take_while(|&l| crate::qwen4::layer_path(out, l).exists());
		let built = built.count();
		self.kept()
			.take_while(|&l| l <= built && self.path(l).exists())
			.last()
			.unwrap_or(0)
	}
}

/// What a layer's file is made of: the matrices to encode, the second moments they go through, and the
/// vectors.
pub(crate) type Todo = (Vec<Job>, Vec<Moments>, Small);

/// A model whose layers [`layers`] builds.
pub(crate) trait Layered {
	/// What the metadata of a layer's file call it.
	const FORMAT: &'static str;
	/// What [`Layered::part`] needs of the checkpoint; the next layer's is read while the card
	/// computes.
	type Read: Send;
	fn g(&mut self) -> &mut Gpu;
	/// The first layer's input for all pieces of `c`.
	fn first(&self, c: &Cal) -> Result<Vec<f32>, String>;
	fn read(ck: &Checkpoint, l: usize) -> Result<Self::Read, String>;
	/// Layer `l`, with what was read of it, over the pieces of `c` in `x`; with `todo` what its file is
	/// made of. Of what it takes of the card's memory only moments in it are needed afterwards.
	fn part(
		&mut self,
		c: &Cal,
		l: (usize, Self::Read),
		x: &mut [f32],
		todo: bool,
	) -> Result<Option<Todo>, String>;
}

/// The 27B with the formats of its parts.
struct Main<'a>(&'a mut Net, &'a Formats);

impl Layered for Main<'_> {
	const FORMAT: &'static str = "qwen35-layer";
	type Read = ();

	fn g(&mut self) -> &mut Gpu {
		self.0.g()
	}

	fn first(&self, c: &Cal) -> Result<Vec<f32>, String> {
		embeddings(c.ck, c.ids.iter().flatten().copied())
	}

	fn read(_: &Checkpoint, _: usize) -> Result<(), String> {
		Ok(())
	}

	fn part(
		&mut self,
		c: &Cal,
		(l, ()): (usize, ()),
		x: &mut [f32],
		todo: bool,
	) -> Result<Option<Todo>, String> {
		let (pieces, d, s) = (c.pieces(), self.0.d, small(c.ck, l)?);
		let made = part(self.0, c.ck, l, &s, x, &pieces, todo)?;
		Ok(made.map(|(mats, hs)| (named(&d, l, mats, self.1.layers), hs, s)))
	}
}

/// The layers that are missing in `out`, and the hidden states the other parts are calibrated on: the
/// next layer is read and the last one written while the card computes. It rests for `pause` after each
/// matrix and each layer.
pub(crate) fn layers<M: Layered>(
	net: &mut M,
	c: &Cal,
	out: &Path,
	pause: Duration,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let from = c.reached(out);
	if from == c.nl {
		return Ok(());
	}
	let mut x = match from {
		0 => net.first(c)?,
		l => c.before(l)?,
	};
	std::thread::scope(|all| {
		let read = |l: usize| {
			let ck = c.ck;
			(l < c.nl).then(|| all.spawn(move || M::read(ck, l)))
		};
		let mut ahead = read(from);
		// (the files of one layer at a time)
		let mut writing: Option<ScopedJoinHandle<Result<(), String>>> = None;
		for l in from..c.nl {
			let (t0, start) = (Instant::now(), net.g().mark());
			if net.g().crowded() {
				return Err("another application needs the card's memory".into());
			}
			let p = crate::qwen4::layer_path(out, l);
			let r = joined(ahead.take().ok_or("no layer was read")?)?;
			ahead = read(l + 1);
			let made = net.part(c, (l, r), &mut x, !p.exists())?;
			let tf = t0.elapsed().as_secs_f64();
			let mut file = None;
			if let Some((jobs, hs, s)) = made {
				if !hs.iter().any(Moments::on_card) {
					net.g().reset(&start);
				}
				let mut o = Dense(Vec::new());
				encode(net.g(), &mut o, jobs, hs, pause)?;
				vectors(&mut o, &s);
				file = Some((p, o));
			}
			net.g().reset(&start);
			let keep = c.kept().any(|k| k == l + 1);
			let keep = keep.then(|| (c.path(l + 1), x.clone()));
			if let Some(w) = writing.take() {
				joined(w)?;
			}
			writing = Some(all.spawn(move || {
				let _s = span(|| format!("write layer {l}"));
				if let Some((p, o)) = file {
					write(&p, M::FORMAT, l, &o)?;
				}
				keep.map_or(Ok(()), |(p, x)| put(&p, &x))
			}));
			std::thread::sleep(pause);
			log(&format!(
				"layer {l}: forward {tf:.1} s, all {:.1} s",
				t0.elapsed().as_secs_f64()
			));
		}
		writing.map_or(Ok(()), joined)
	})
}

fn joined<T>(h: ScopedJoinHandle<T>) -> T {
	h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// Second moments `[k][k]` and `k`: in RAM, or for [`Gpu::chains`] where the card has them.
pub(crate) enum Moments {
	Ram(Vec<f32>, usize),
	Card(At, usize),
}

impl Moments {
	/// Those at `a`, of which the card has the lower triangle.
	pub fn at(g: &mut Gpu, a: At, k: usize) -> Result<Moments, String> {
		match g.chains && crate::chains::takes(k) {
			true => Ok(Moments::Card(a, k)),
			false => Ok(Moments::Ram(summed(g, a, k)?, k)),
		}
	}

	pub fn on_card(&self) -> bool {
		matches!(self, Moments::Card(..))
	}

	fn feedback(&self, g: &mut Gpu) -> Result<Fed, String> {
		match self {
			Moments::Ram(h, k) => Ok(Fed::Ram(feedback(h, *k)?)),
			Moments::Card(a, k) => {
				let _s = span(|| format!("feedback of {k} columns"));
				Ok(Fed::Card(g.feedback(*a, *k, &RIDGES)?, *k))
			}
		}
	}
}

/// A matrix to encode: its name, which moments are its input's, its format and its values.
pub(crate) type Job = (String, usize, Format, Vec<f32>);

/// Layer `l` over the pieces of these lengths in `x`; with `todo` its matrices as they are read, and the
/// second moments of its [`taps`].
fn part(
	net: &mut Net,
	ck: &Checkpoint,
	l: usize,
	s: &Small,
	x: &mut [f32],
	pieces: &[usize],
	todo: bool,
) -> Result<Option<(Vec<Vec<f32>>, Vec<Moments>)>, String> {
	let d = net.d;
	let grams = match todo {
		true => {
			let at = no_moments(net.g(), &taps(&d))?;
			Some([at[0], at[1], at[2], at[3]])
		}
		false => None,
	};
	let c = net.consts(s, *pieces.iter().max().ok_or("no text")?)?;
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
	let hs = hs.map(|(a, k)| Moments::at(net.g(), a, k));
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
/// while the card encodes, unless the card has the moments. It rests for `pause` after each.
pub(crate) fn encode(
	g: &mut Gpu,
	d: &mut Dense,
	jobs: Vec<Job>,
	hs: Vec<Moments>,
	pause: Duration,
) -> Result<(), String> {
	if hs.iter().any(Moments::on_card) {
		let start = g.mark();
		let mut fed = None;
		for (n, of, fmt, w) in jobs {
			let f = match fed.take() {
				Some((at, f)) if at == of => f,
				_ => {
					g.reset(&start);
					hs[of].feedback(g)?
				}
			};
			quantize(g, d, &n, w, &f, fmt)?;
			fed = Some((of, f));
			std::thread::sleep(pause);
		}
		g.reset(&start);
		return Ok(());
	}
	std::thread::scope(|s| {
		let (tx, rx) = std::sync::mpsc::channel();
		s.spawn(move || {
			for h in hs {
				let f = match h {
					Moments::Ram(h, k) => feedback(&h, k).map(Fed::Ram),
					Moments::Card(..) => unreachable!(),
				};
				if tx.send(f).is_err() {
					break;
				}
			}
		});
		let mut fb: Vec<Fed> = Vec::new();
		for (n, of, fmt, w) in jobs {
			while fb.len() <= of {
				fb.push(rx.recv().map_err(|_| format!("{n}: no feedback"))??);
			}
			quantize(g, d, &n, w, &fb[of], fmt)?;
			std::thread::sleep(pause);
		}
		Ok(())
	})
}

fn vectors(d: &mut Dense, s: &Small) {
	s.iter().for_each(|(n, k, v)| d.vector(n, *k, v));
}

pub(crate) fn write(p: &Path, format: &str, l: usize, d: &Dense) -> Result<(), String> {
	layer::write(p, format, l, true, layer::Code::Int4, &d.0)
}

/// [`HEAD`], calibrated on the head's input `h`.
fn head(net: &mut Net, ck: &Checkpoint, out: &Path, h: &[f32], fmt: Format) -> Result<(), String> {
	let (w, nl) = (net.d.w, net.d.nl);
	let norm = refm::norm_w(ck, FINAL, w)?;
	head_of(
		net.g(),
		ck,
		&out.join(HEAD),
		("qwen35-head", nl),
		(&norm, h),
		fmt,
	)
}

/// The output head's file `p`, of this format and a model of `nl` layers: the factors `norm` of the
/// final norm and the head, calibrated on its input `h`.
pub(crate) fn head_of(
	g: &mut Gpu,
	ck: &Checkpoint,
	p: &Path,
	(format, nl): (&str, usize),
	(norm, h): (&[f32], &[f32]),
	fmt: Format,
) -> Result<(), String> {
	let (w, name, start) = (norm.len(), "lm_head.weight", g.mark());
	let f = moments_of(g, h, w)?;
	let mut d = Dense(Vec::new());
	d.vector("norm", w, norm);
	let v = ck.shape(name)?[0];
	quantize(g, &mut d, "lm_head", ck.mat(name, v, w)?, &f, fmt)?;
	g.reset(&start);
	write(p, format, nl, &d)
}

const FINAL: &str = "model.language_model.norm.weight";

/// The feedback for the inputs `x` `[..][k]`; the card's memory it is in, if it is, is the caller's to
/// give back.
pub(super) fn moments_of(g: &mut Gpu, x: &[f32], k: usize) -> Result<Fed, String> {
	let mark = g.mark();
	let a = no_moments(g, &[k])?[0];
	products(g, x, k, &[], Some(a))?;
	let f = Moments::at(g, a, k)?.feedback(g);
	if let Ok(Fed::Ram(_)) = f {
		g.reset(&mark);
	}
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
		let f = moments_of(net.g(), &v, w)?;
		d.vector(&format!("{n}_norm"), w, &nw);
		quantize(net.g(), &mut d, n, m, &f, fmt)?;
	}
	let (s, start) = (small(ck, dm.nl)?, net.g().mark());
	let (mats, hs) = part(net, ck, dm.nl, &s, &mut x, &pieces, true)?.ok_or("no moments")?;
	net.g().reset(&start);
	let jobs = named(&dm, dm.nl, mats, fmt);
	encode(net.g(), &mut d, jobs, hs, Duration::ZERO)?;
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
	(f, pause): (&Formats, Duration),
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let c = calibration(ck, out)?;
	layers(&mut Main(net, f), &c, out, pause, log)?;
	let (ph, pm) = (out.join(HEAD), out.join(MTP));
	if !(ph.exists() && pm.exists()) {
		let h = refm::final_norm(ck, &c.after()?)?;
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
		drafter::build(net.g(), from, &c, &pd, (f.drafter, pause))?;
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

/// [`weights`], gone on with after a failure that may pass; the card rests for `pause` after each
/// matrix of a layer.
pub fn all(
	ck: &Checkpoint,
	out: &Path,
	drafter: Option<&Path>,
	f: &Formats,
	pause: Duration,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	mkdir(out)?;
	let d = Dims::of(ck)?;
	if whole(&d, out, drafter.is_some()) {
		return Ok(());
	}
	tries(log, |log| match Net::new(d) {
		Err(e) => (Err(e), true),
		Ok(mut net) => {
			let r = weights(&mut net, ck, out, drafter, (f, pause), log);
			(r, net.g().may_pass())
		}
	})
}

/// `f` until it succeeds, or fails in a way that does not pass, which it says beside its result, or for
/// the last time.
pub(crate) fn tries(
	log: &mut dyn FnMut(&str),
	mut f: impl FnMut(&mut dyn FnMut(&str)) -> (Result<(), String>, bool),
) -> Result<(), String> {
	let mut left = TRIES;
	loop {
		left -= 1;
		let (r, may_pass) = f(log);
		match r {
			Err(e) if may_pass && left > 0 => {
				log(&format!("{e}; trying again in {PAUSE} s"));
				std::thread::sleep(std::time::Duration::from_secs(PAUSE));
			}
			r => return r,
		}
	}
}

/// `OUT/model.card` of the model `name`; of the `parts`, what they are for, their key and their file, it
/// has the ones that are there.
pub(crate) fn describe(
	out: &Path,
	(name, arch): (&str, &str),
	parts: &[(&str, &str, &str)],
) -> Result<(), String> {
	let mut t = format!(
		"# {name} on the discrete GPU
arch      = {arch}
weights   = .
emb       = emb_table.f16
tokenizer = tokenizer
"
	);
	for (what, key, f) in parts {
		if out.join(f).exists() {
			t += &format!("# {what}\n{key:10}= {f}\n");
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
		let drafter = o.drafter.as_deref();
		all(ck, &o.out, drafter, &DECIDED, o.pause, &mut |m| say(m))?;
	}
	if o.wants("vis") && !o.out.join(VISION).exists() {
		crate::qwen4::tower::write(ck, &o.out.join(VISION))?;
		say("vision tower");
	}
	if o.wants("sets") {
		let parts = [
			("drafts of the MTP layer", "mtp", MTP),
			("drafts of DFlash2", "dflash", drafter::FILE),
			("images", "vision", VISION),
		];
		describe(&o.out, (crate::QWEN35_NAME, "qwen35"), &parts)?;
	}
	Ok(())
}
