//! Every matrix in several formats ([`bank`], the 27B's of [`crate::qwen35::bank`]), and the float
//! model with a format per matrix and rounded inputs against the reference points ([`trial`],
//! [`one_by_one`]). The NVFP4 checkpoint's matrices are used as it has them ([`super::nvfp4`]).

use std::collections::{hash_map::Entry, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::build::{part, read};
use super::float::{self, final_norm, matrices, prefix, Act, Consts, Net, FLOAT};
use super::{nvfp4, Dims};
use crate::gpu::At;
use crate::qwen35::{self as q, Head, Scores, Spec, Text, FORMATS};
use crate::qwen4::layer::{self, Dense};
use crate::st::Checkpoint;

/// Parses a [`Spec`]: the formats are the [`FORMATS`] and `nv`; `act.0` to `act.3` are the inputs
/// of [`float::taps`] and `act.4` is the head's, in int8 with a scale per row (`row`) or per block of the
/// transform (`block`), int8 without the transform (`plain`), or NVFP4 (`nv`). `norm` and `emb`, the
/// norms and the embeddings, are the BF16 checkpoint's but with `nv`.
pub fn parse(s: &str) -> Result<Spec, String> {
	Spec::parse_of(
		s,
		&["t4", "t8", "i8", "nv"],
		&["row", "block", "plain", "nv"],
	)
}

fn act(s: &Spec, t: usize, l: usize) -> Act {
	match s.of(&format!("act.{t}"), l) {
		"row" => Act::Of(q::Act::Row),
		"block" => Act::Of(q::Act::Block),
		"plain" => Act::Plain,
		"nv" => Act::Nv,
		_ => FLOAT[0],
	}
}

/// The bytes of the layers' matrices and the head.
fn bytes(s: &Spec, d: &Dims) -> f64 {
	let of = |what: &str, l: usize, n: usize| {
		n as f64
			* match s.of(what, l) {
				"t4" => 0.5,
				// (a scale of 8 bits for 16 weights)
				"nv" => 0.5625,
				"f" => 2.0,
				_ => 1.0,
			}
	};
	let one = |l: usize| -> f64 { matrices(d).iter().map(|m| of(m.name, l, m.n * m.k)).sum() };
	(0..d.nl).map(one).sum::<f64>() + of("head", d.nl, d.vocab * d.w)
}

/// The file of layer `l` in a bank, of the output head for `d.nl`.
fn bank_path(d: &Dims, out: &Path, l: usize) -> PathBuf {
	match l == d.nl {
		true => out.join("head.safetensors"),
		false => crate::qwen4::layer_path(out, l),
	}
}

/// Every matrix of every layer, and the output head, in the [`FORMATS`], calibrated on the pieces
/// `calib`: one file a layer. Files that are there stay. `t8` is there for the small matrices, the
/// head and, of every 16 layers, the first one with a window and the first one without. The card rests
/// for `pause` after each matrix and each layer. `OUT/cal-NN.f32` has the calibration's hidden states
/// before layer NN, the first one without a file, from which a stopped run goes on.
pub fn bank(
	ck: &Checkpoint,
	out: &Path,
	calib: &[Vec<u32>],
	layers: usize,
	pause: Duration,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
	let d = Dims::of(ck)?;
	let mut net = Net::new(d)?;
	let pieces: Vec<usize> = calib.iter().map(Vec::len).collect();
	let tokens: usize = pieces.iter().sum();
	let state = |l: usize| out.join(format!("cal-{l:02}.f32"));
	let from = (1..=d.nl).rev().find(|&l| state(l).exists()).unwrap_or(0);
	let mut x = match from {
		0 => float::embeddings(ck, calib.iter().flatten().copied())?,
		l => q::get(&state(l))?,
	};
	if x.len() != tokens * d.w {
		return Err(format!("{}: of another calibration", state(from).display()));
	}
	log(&format!(
		"{tokens} calibration tokens, from layer {from} on"
	));
	for l in from..layers.min(d.nl) {
		let (t0, start) = (Instant::now(), net.g().mark());
		let p = bank_path(&d, out, l);
		let todo = !p.exists();
		let r = read(ck, l)?;
		let hs = part(&mut net, (l, &r), &mut x, &pieces, todo)?;
		let tf = t0.elapsed().as_secs_f64();
		if todo {
			let fb = hs.iter().map(|&(a, k)| q::feedback_of(net.g(), a, k));
			let fb = fb.collect::<Result<Vec<_>, _>>()?;
			net.g().reset(&start);
			let mut o = Dense(Vec::new());
			for (m, v) in matrices(&d).iter().zip(r.mats) {
				let t8 = m.n == d.kv() || matches!(l % 16, 0 | 3);
				q::formats(net.g(), &mut o, m.name, v, m.k, &fb[m.tap], t8)?;
				std::thread::sleep(pause);
			}
			drop(fb);
			q::write(&p, l, &o.0)?;
			q::put(&state(l + 1), &x)?;
			if state(l).exists() {
				std::fs::remove_file(state(l))
					.map_err(|e| format!("{}: {e}", state(l).display()))?;
			}
			log(&format!(
				"layer {l}: forward {tf:.1} s, all {:.1} s",
				t0.elapsed().as_secs_f64()
			));
		}
		net.g().reset(&start);
		std::thread::sleep(pause);
	}
	let p = bank_path(&d, out, d.nl);
	if !p.exists() && layers >= d.nl {
		q::bank_head(net.g(), ck, &p, d.nl, &final_norm(ck, &x)?, pause)?;
		log("output head");
	}
	Ok(())
}

/// Where matrices come from: the BF16 checkpoint, a bank of its matrices, the NVFP4 checkpoint.
pub struct From<'a> {
	pub ck: &'a Checkpoint,
	pub bank: Option<&'a Path>,
	pub nv: Option<&'a Checkpoint>,
}

impl From<'_> {
	fn nv(&self) -> Result<&Checkpoint, String> {
		self.nv.ok_or_else(|| "no NVFP4 checkpoint".into())
	}

	/// The checkpoint that what has the format `fmt`, `nv` or another, is read from.
	fn plain(&self, fmt: &str) -> Result<&Checkpoint, String> {
		match fmt {
			"nv" => self.nv(),
			_ => Ok(self.ck),
		}
	}

	/// The file of layer `l` in the bank, or none if there is none.
	fn layer(&self, d: &Dims, l: usize) -> Result<Option<Checkpoint>, String> {
		let p = self.bank.map(|b| bank_path(d, b, l)).filter(|p| p.exists());
		p.map(|p| Ok(layer::open(&p)?.0)).transpose()
	}

	/// The matrix `m` of layer `l` in the format `fmt`; `file`: that of the layer in the bank.
	fn mat(
		&self,
		m: &q::Matrix,
		l: usize,
		fmt: &str,
		file: Option<&Checkpoint>,
	) -> Result<Vec<f32>, String> {
		let name = format!("{}.{}", prefix(l), m.tensor);
		match (fmt, file) {
			("f", _) => self.ck.mat(&format!("{name}.weight"), m.n, m.k),
			("nv", _) => Ok(nvfp4::Mat::read(self.nv()?, &name, m.n, m.k)?.float()),
			(_, Some(f)) => layer::read_float(f, &format!("{}@{fmt}", m.name), true),
			_ => Err(format!("layer {l}: no file in the bank")),
		}
	}

	/// The output head in the format `fmt`, none for the reference's.
	fn head(&self, d: &Dims, fmt: &str) -> Result<Option<Vec<f32>>, String> {
		Ok(match (fmt, self.bank) {
			("f", _) => None,
			("nv", _) => Some(nvfp4::Mat::read(self.nv()?, "lm_head", d.vocab, d.w)?.float()),
			(_, Some(b)) => Some(q::banked_head(&bank_path(d, b, d.nl), d.vocab, fmt)?),
			_ => return Err("no bank".into()),
		})
	}

	/// The first layer's input for the tokens `ids`.
	fn embeddings(&self, d: &Dims, ids: &[u32], fmt: &str) -> Result<Vec<f32>, String> {
		if fmt != "nv" {
			return float::embeddings(self.ck, ids.iter().copied());
		}
		let name = "model.language_model.embed_tokens";
		let e = nvfp4::Mat::read(self.nv()?, name, d.vocab, d.w)?.float();
		let rows = ids.iter().flat_map(|&i| &e[i as usize * d.w..][..d.w]);
		Ok(float::norm_embeddings(
			d,
			&rows.copied().collect::<Vec<_>>(),
		))
	}
}

/// Every matrix of the NVFP4 checkpoint `nv` against the BF16 one's: a line per kind with the least and
/// the most of its distance from it, of the codes that are the nearest ones for its factor, and of the
/// blocks that use their largest code, as all do by the specification.
pub fn against(ck: &Checkpoint, nv: &Checkpoint, say: &mut dyn FnMut(&str)) -> Result<(), String> {
	use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
	let d = Dims::of(ck)?;
	let mut kinds: Vec<(String, Vec<String>, usize, usize)> = Vec::new();
	for m in matrices(&d) {
		let names = (0..d.nl).map(|l| format!("{}.{}", prefix(l), m.tensor));
		kinds.push((m.name.into(), names.collect(), m.n, m.k));
	}
	for n in ["lm_head", "model.language_model.embed_tokens"] {
		kinds.push((n.into(), vec![n.into()], d.vocab, d.w));
	}
	for (kind, names, n, k) in kinds {
		let mut range = [(f64::MAX, 0f64); 3];
		for name in &names {
			let w = ck.mat(&format!("{name}.weight"), n, k)?;
			let m = nvfp4::Mat::read(nv, name, n, k)?;
			let (same, full) = (AtomicUsize::new(0), AtomicUsize::new(0));
			quant::par_for(n, |r| {
				let (q, _) = nvfp4::nearest(&w[r * k..][..k], m.g);
				let ours = &m.q[r * k / 2..][..k / 2];
				let half = |b: u8, i: u32| b >> (4 * i) & 15;
				let eq = q.iter().zip(ours);
				let eq = eq.map(|(a, b)| (0..2).filter(|&i| half(*a, i) == half(*b, i)).count());
				same.fetch_add(eq.sum(), Relaxed);
				let top = |b: &&[u8]| b.iter().any(|&b| b & 7 == 7 || b >> 4 & 7 == 7);
				let blocks = ours.chunks_exact(nvfp4::BLOCK / 2);
				full.fetch_add(blocks.filter(top).count(), Relaxed);
			});
			let share = |a: AtomicUsize, of: usize| a.into_inner() as f64 / of as f64;
			let v = [
				q::off(&m.float(), &w),
				share(same, n * k),
				share(full, n * k / nvfp4::BLOCK),
			];
			for (r, v) in range.iter_mut().zip(v) {
				*r = (r.0.min(v), r.1.max(v));
			}
		}
		let [off, same, full] = range.map(|r| format!("{:.6} to {:.6}", r.0, r.1));
		say(&format!(
			"{kind}, {} of them: {off} off, nearest codes {same}, full blocks {full}",
			names.len()
		));
	}
	Ok(())
}

/// The whole model on `texts` of the reference points `dir`, its matrices as each of `specs` has them;
/// the card rests for `pause` after each of these and each layer. Returns the KL divergence of every
/// scored position, and whether its top choice is the reference's, for each of `specs`.
pub fn trial(
	from: &From,
	dir: &Path,
	texts: &[&str],
	specs: &[Spec],
	pause: Duration,
	say: &mut dyn FnMut(&str),
) -> Result<Vec<Scores>, String> {
	let texts = texts.iter().map(|t| Text::open(dir, t));
	let texts = texts.collect::<Result<Vec<_>, _>>()?;
	let most = texts.iter().map(|t| t.ids.len()).max().ok_or("no text")?;
	let ids: Vec<u32> = texts.iter().flat_map(|t| t.ids.iter().copied()).collect();
	let d = Dims::of(from.ck)?;
	let mut xs = Vec::new();
	for s in specs {
		xs.push(from.embeddings(&d, &ids, s.of("emb", 0))?);
	}
	let (mut net, t0) = (Net::new(d)?, Instant::now());
	for l in 0..d.nl {
		let mark = net.g().mark();
		let file = from.layer(&d, l)?;
		let mut have: HashMap<(usize, &str), (At, u32)> = HashMap::new();
		let mut norms: HashMap<&str, Consts> = HashMap::new();
		for (s, x) in specs.iter().zip(&mut xs) {
			let by = s.of("norm", l);
			if let Entry::Vacant(e) = norms.entry(by) {
				e.insert(net.consts(from.plain(by)?, l, most)?);
			}
			let mut w = Vec::new();
			for (i, m) in matrices(&d).iter().enumerate() {
				let fmt = s.of(m.name, l);
				w.push(match have.entry((i, fmt)) {
					Entry::Occupied(e) => *e.get(),
					Entry::Vacant(e) => {
						let v = from.mat(m, l, fmt, file.as_ref())?;
						*e.insert(net.put_mat(&v, m.n)?)
					}
				});
			}
			let act = std::array::from_fn(|t| act(s, t, l));
			let mut rest = &mut x[..];
			for t in &texts {
				let (a, b) = rest.split_at_mut(t.ids.len() * d.w);
				net.layer(&norms[by], &w, &act, a, None)?;
				rest = b;
			}
			std::thread::sleep(pause);
		}
		net.g().reset(&mark);
		if l % 8 == 7 {
			eprintln!("{:5.0} s  layer {l}", t0.elapsed().as_secs_f64());
		}
	}
	for (s, x) in specs.iter().zip(&mut xs) {
		let h = final_norm(from.plain(s.of("norm", d.nl))?, x)?;
		*x = net.round(&h, d.w, act(s, 4, d.nl))?;
	}
	let bf = Head::read(dir)?;
	let (want, rows) = q::wanted(dir, &texts, d.w)?;
	let mut got: Vec<Scores> = vec![Vec::new(); specs.len()];
	for fmt in ["f", "nv"].iter().chain(&FORMATS) {
		let of = |&i: &usize| specs[i].of("head", d.nl) == *fmt;
		let of: Vec<usize> = (0..specs.len()).filter(of).collect();
		if of.is_empty() {
			continue;
		}
		let head = from.head(&d, fmt)?;
		let qs: Vec<&[f32]> = of.iter().map(|&i| &xs[i][..]).collect();
		let k = net.kl(&bf, head.as_deref(), &want, &qs, &rows)?;
		of.into_iter().zip(k).for_each(|(i, k)| got[i] = k);
	}
	for (s, k) in specs.iter().zip(&got) {
		say(&s.line(bytes(s, &d), &texts, k));
	}
	Ok(got)
}

/// The error of layers `ls` on the reference's input of a short text, relative to what each adds to
/// it: a line per matrix with each format there is of it, the others float, and one with all in a
/// format, and with float matrices and rounded inputs.
pub fn one_by_one(
	from: &From,
	dir: &Path,
	text: &str,
	ls: &[usize],
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let d = Dims::of(from.ck)?;
	let mut net = Net::new(d)?;
	for &l in ls {
		let mark = net.g().mark();
		let input = match l {
			0 => "X.f32".to_string(),
			_ => format!("L{}.f32", l - 1),
		};
		let x = q::get(&dir.join(text).join(input))?;
		let c = net.consts(from.ck, l, x.len() / d.w)?;
		let file = from.layer(&d, l)?;
		let ms = matrices(&d);
		let mut w = Vec::new();
		for m in &ms {
			let v = from.mat(m, l, "f", None)?;
			w.push(net.put_mat(&v, m.n)?);
		}
		let mut want = x.clone();
		net.layer(&c, &w, &FLOAT, &mut want, None)?;
		let far = |a: &[f32], b: &[f32]| -> f64 {
			let d = a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2));
			d.sum()
		};
		let add = far(&want, &x);
		let run = |net: &mut Net, w: &q::Weights, act: &[Act; 4]| -> Result<String, String> {
			let mut y = x.clone();
			net.layer(&c, w, act, &mut y, None)?;
			Ok(format!("{:.4}", (far(&y, &want) / add).sqrt()))
		};
		let kinds = ["t4", "t8", "i8", "nv"];
		let mut all = vec![(w.clone(), true); kinds.len()];
		for (i, m) in ms.iter().enumerate() {
			let mut line = String::new();
			for (fmt, (all, whole)) in kinds.iter().zip(&mut all) {
				let there = match *fmt {
					"nv" => from.nv.is_some(),
					_ => (file.as_ref()).is_some_and(|f| f.has(&format!("{}@{fmt}", m.name))),
				};
				if !there {
					*whole = false;
					continue;
				}
				let mut one = w.clone();
				one[i] = net.put_mat(&from.mat(m, l, fmt, file.as_ref())?, m.n)?;
				all[i] = one[i];
				line += &format!("  {fmt} {}", run(&mut net, &one, &FLOAT)?);
			}
			say(&format!("layer {l:2} {:9}{line}", m.name));
		}
		let mut line = String::new();
		for (fmt, (all, whole)) in kinds.iter().zip(&all) {
			if *whole {
				line += &format!("  {fmt} {}", run(&mut net, all, &FLOAT)?);
			}
		}
		say(&format!("layer {l:2} all      {line}"));
		let mut line = String::new();
		for (n, a) in [
			("row", Act::Of(q::Act::Row)),
			("block", Act::Of(q::Act::Block)),
			("plain", Act::Plain),
			("nv", Act::Nv),
		] {
			let mut each = Vec::new();
			for t in 0..4 {
				let mut act = FLOAT;
				act[t] = a;
				each.push(run(&mut net, &w, &act)?);
			}
			line += &format!("  {n} {} ({})", run(&mut net, &w, &[a; 4])?, each.join(" "));
		}
		say(&format!("layer {l:2} inputs   {line}"));
		net.g().reset(&mark);
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn nvfp4_takes_what_our_formats_leave_alone() {
		assert!(parse("act.0=t4").is_err() && parse("all=row").is_err());
		let s = parse("all=nv,act.2=nv,act.3=nv,act.0=plain").unwrap();
		assert_eq!(
			(s.of("norm", 3), s.of("emb", 0), s.of("head", 52)),
			("nv", "nv", "nv")
		);
		assert_eq!(
			[0, 1, 2, 3].map(|t| act(&s, t, 9)),
			[Act::Plain, FLOAT[0], Act::Nv, Act::Nv]
		);
	}

	/// The card rounds activations as the host does, whole rows and rows that end within one of the
	/// kernel's steps.
	#[test]
	fn the_card_rounds_as_the_host() {
		let d = Dims {
			w: 512,
			ff: 1024,
			nl: 2,
			hq: 4,
			hkv: 2,
			every: 2,
			window: 70,
			vocab: 1,
		};
		let Ok(mut net) = Net::new(d) else {
			eprintln!("no card: skipped");
			return;
		};
		let mut r = crate::search::Rng(11);
		for k in [128, 512, 4096, 6656, 19968] {
			// (rows of very different sizes, one of zeros, and values far apart within a row)
			let mut x: Vec<f32> = (0..7 * k)
				.map(|i| {
					let u = (r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
					u * u * u * 10f32.powi((i / k) as i32 * 2 - 6)
				})
				.collect();
			x[3 * k..4 * k].fill(0.0);
			x[k + 5] = 3.0;
			let got = net.round(&x, k, Act::Nv).unwrap();
			for (t, (x, y)) in x.chunks(k).zip(got.chunks(k)).enumerate() {
				let want = nvfp4::rounded(x);
				let most = x.iter().fold(0f32, |m, v| m.max(v.abs()));
				// (a value just at the border of two codes may go either way in f32)
				let off = y
					.iter()
					.zip(&want)
					.filter(|(a, b)| (*a - *b).abs() > 1e-6 * most);
				let off = off.count();
				assert!(off * 2000 <= k, "row {t} of {k}: {off} values differ");
			}
		}
	}
}
