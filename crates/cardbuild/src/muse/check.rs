//! A build ([`super::build`]) against the reference points, computed on the card from the build's files
//! alone.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::float::{matrices, norm_embeddings, Act, Consts, Net, FLOAT, NORMS};
use super::{Dims, EPS};
use crate::flash::refpts::{Kl, LAYER_UPDATE};
use crate::qwen35::build::{CONFIG, HEAD};
use crate::qwen35::drafter::Drafter;
use crate::qwen35::{self as q, Head, Text, Weights};
use crate::qwen4::layer;
use crate::refm;
use crate::st::Checkpoint;

/// The matrices' inputs: float, and int8 with a scale per row as an engine has them in prefill and
/// decode.
const ACTS: [(&str, Act); 2] = [("float", FLOAT[0]), ("int8", Act::Of(q::Act::Row))];

/// The sizes of the model that the build or the reference points `dir` are of.
pub fn dims_in(dir: &Path) -> Result<Dims, String> {
	let p = dir.join(CONFIG);
	let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
	Dims::from_config(&crate::st::parse_json(&b)?)
}

/// The layer `l` in the file `f` in VRAM, for texts of up to `most` positions.
fn built(
	net: &mut Net,
	f: &Checkpoint,
	l: usize,
	most: usize,
) -> Result<(Consts, Weights), String> {
	let d = net.d;
	let norms = NORMS.iter().map(|n| f.vec(n.0, d.w));
	let c = net.put_consts(&norms.collect::<Result<Vec<_>, _>>()?, d.global(l), most)?;
	let w = matrices(&d)
		.into_iter()
		.map(|m| net.put_mat(&layer::read_float(f, m.name, true)?, m.n));
	Ok((c, w.collect::<Result<_, _>>()?))
}

/// Layers of the build `out`, each alone on its hidden states, as an engine with int8 inputs should
/// compute them.
pub fn alone(out: &Path, inputs: &[(usize, Vec<f32>)]) -> Result<Vec<Vec<f32>>, String> {
	let mut net = Net::new(dims_in(out)?)?;
	let one = |(l, x): &(usize, Vec<f32>)| {
		let mark = net.g().mark();
		let (f, _) = layer::open(&crate::qwen4::layer_path(out, *l))?;
		let n = x.len() / net.d.w;
		let (c, w) = built(&mut net, &f, *l, n)?;
		let mut y = x.clone();
		net.layer(&c, &w, &[ACTS[1].1; 4], &mut y, None)?;
		net.g().reset(&mark);
		Ok(y)
	};
	inputs.iter().map(one).collect()
}

/// The embeddings of the tokens `ids` from the build's table.
fn table(d: &Dims, out: &Path, ids: &[u32]) -> Result<Vec<f32>, String> {
	let p = out.join("emb_table.f16");
	let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
	if b.len() != d.vocab * d.w * 2 {
		return Err(format!("{}: not of this model", p.display()));
	}
	let rows = ids
		.iter()
		.flat_map(|&i| &b[i as usize * 2 * d.w..][..2 * d.w]);
	let half: Vec<u8> = rows.copied().collect();
	let value = |b: &[u8]| crate::half::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
	Ok(half.chunks_exact(2).map(value).collect())
}

/// The first layer's input for the tokens `ids`.
fn embeddings(d: &Dims, out: &Path, ids: &[u32]) -> Result<Vec<f32>, String> {
	Ok(norm_embeddings(d, &table(d, out, ids)?))
}

/// The build `out` on `texts` of the reference points `dir`: each layer alone on the reference's input
/// of the text `long`, and the whole model, in both of [`ACTS`]. The card rests for `pause` after each
/// layer. Returns the error of the worst layer.
pub fn check(
	out: &Path,
	dir: &Path,
	texts: &[&str],
	pause: Duration,
	say: &mut dyn FnMut(&str),
) -> Result<f64, String> {
	let d = dims_in(out)?;
	if dims_in(dir)? != d {
		return Err(format!("{}: of another model", dir.display()));
	}
	let long = Text::open(dir, "long")?;
	let texts = texts.iter().map(|t| Text::open(dir, t));
	let texts = texts.collect::<Result<Vec<_>, _>>()?;
	let lens = texts.iter().chain([&long]).map(|t| t.ids.len());
	let most = lens.max().ok_or("no text")?;
	let mut want = q::get(&dir.join("long/X.f32"))?;
	let first = embeddings(&d, out, &long.ids)?;
	say(&format!("embeddings: {:.1e} off", q::off(&first, &want)));
	let ids: Vec<u32> = texts.iter().flat_map(|t| t.ids.iter().copied()).collect();
	let x = embeddings(&d, out, &ids)?;
	let mut xs = [x.clone(), x];
	let (mut net, mut worst) = (Net::new(d)?, (0.0, 0));
	for l in 0..d.nl {
		let mark = net.g().mark();
		let (f, _) = layer::open(&crate::qwen4::layer_path(out, l))?;
		let (c, ws) = built(&mut net, &f, l, most)?;
		let x = std::mem::replace(&mut want, q::get(&dir.join(format!("long/L{l}.f32")))?);
		let far = |a: &[f32], b: &[f32]| -> f64 {
			let d = a.iter().zip(b);
			d.map(|(a, b)| ((a - b) as f64).powi(2)).sum()
		};
		let mut line = format!("layer {l:2}");
		for (n, a) in ACTS {
			let mut y = x.clone();
			net.layer(&c, &ws, &[a; 4], &mut y, None)?;
			let e = (far(&y, &want) / far(&x, &want)).sqrt();
			line += &format!("  {n} {e:.4}");
			worst = if e > worst.0 { (e, l) } else { worst };
		}
		say(&line);
		for (x, (_, a)) in xs.iter_mut().zip(ACTS) {
			let mut rest = &mut x[..];
			for t in &texts {
				let (one, b) = rest.split_at_mut(t.ids.len() * d.w);
				net.layer(&c, &ws, &[a; 4], one, None)?;
				rest = b;
			}
		}
		net.g().reset(&mark);
		std::thread::sleep(pause);
	}
	let gate = if worst.0 <= LAYER_UPDATE {
		"passed"
	} else {
		"FAILED"
	};
	say(&format!(
		"the worst layer: {}, {:.4} off: gate {gate}",
		worst.1, worst.0
	));
	let (f, _) = layer::open(&out.join(HEAD))?;
	let (norm, head) = (f.vec("norm", d.w)?, layer::read_float(&f, "lm_head", true)?);
	for (x, (_, a)) in xs.iter_mut().zip(ACTS) {
		let h = refm::rmsnorm_eps(x, d.w, &norm, EPS);
		*x = net.round(&h, d.w, a)?;
	}
	let (want, rows) = q::wanted(dir, &texts, d.w)?;
	let inputs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
	let k = net.kl(&Head::read(dir)?, Some(&head), &want, &inputs, &rows)?;
	for ((n, _), k) in ACTS.iter().zip(&k) {
		let mut k = &k[..];
		for t in &texts {
			let (a, b) = k.split_at(t.scored.len());
			say(&format!("{n:5}  {:6} {}", t.name, Kl::of(a)));
			k = b;
		}
	}
	Ok(worst.0)
}

/// How many drafts of `drafters`, built ones or checkpoints, `texts` of the reference points `dir` take.
/// They read the hidden states of the build `out` with int8 inputs, which stay in `keep`
/// (`TEXT-LL.f32`, after layer `LL`) for the next time. The card rests for `pause` after each layer.
pub fn drafts(
	(out, dir, keep): (&Path, &Path, &Path),
	texts: &[&str],
	drafters: &[PathBuf],
	pause: Duration,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let d = dims_in(out)?;
	let texts = texts.iter().map(|t| Text::open(dir, t));
	let texts = texts.collect::<Result<Vec<_>, _>>()?;
	let opened = drafters.iter().map(|p| match p.is_dir() {
		true => Drafter::open(p),
		false => Drafter::built(p),
	});
	let opened = opened.collect::<Result<Vec<_>, _>>()?;
	let reads = &opened.first().ok_or("no drafter")?.c.reads;
	let path = |t: &Text, l: usize| keep.join(format!("{}-{l:02}.f32", t.name));
	let missing = |t: &&Text| !reads.iter().all(|&l| path(t, l).exists());
	let new: Vec<&Text> = texts.iter().filter(missing).collect();
	let mut net = Net::new(d)?;
	if let Some(most) = new.iter().map(|t| t.ids.len()).max() {
		crate::mkdir(keep)?;
		let xs = new.iter().map(|t| embeddings(&d, out, &t.ids));
		let mut xs = xs.collect::<Result<Vec<_>, _>>()?;
		for l in 0..=*reads.iter().max().ok_or("it reads nothing")? {
			let mark = net.g().mark();
			let (f, _) = layer::open(&crate::qwen4::layer_path(out, l))?;
			let (c, ws) = built(&mut net, &f, l, most)?;
			for (x, t) in xs.iter_mut().zip(&new) {
				net.layer(&c, &ws, &[ACTS[1].1; 4], x, None)?;
				if reads.contains(&l) {
					q::put(&path(t, l), x)?;
				}
			}
			net.g().reset(&mark);
			std::thread::sleep(pause);
		}
	}
	let with = texts.iter().map(|t| {
		let kept = reads.iter().map(|&l| q::get(&path(t, l)));
		Ok((t, kept.collect::<Result<Vec<_>, String>>()?))
	});
	let with = with.collect::<Result<Vec<_>, String>>()?;
	let head = layer::read_float(&layer::open(&out.join(HEAD))?.0, "lm_head", true)?;
	for (f, p) in opened.iter().zip(drafters) {
		let n = f.taken(net.g(), &|ids| table(&d, out, ids), &head, &with)?;
		let n = texts.iter().zip(n);
		let n: Vec<String> = n.map(|(t, n)| format!("{} {n:.3}", t.name)).collect();
		say(&format!(
			"drafts taken a block: {}  {}",
			n.join("  "),
			p.display()
		));
	}
	Ok(())
}
