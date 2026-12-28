//! A build of the 27B ([`super::build`]) against the reference points, computed on the card from the
//! build's files; the embeddings are the checkpoint's.

use super::build::{self, HEAD, MTP};
use super::drafter::{self, Drafter};
use super::*;

/// The error of a layer's update on the reference's input that is too much.
const LAYER: f64 = 0.15;

/// The matrices' inputs as a step of few positions has them, and as prefill does.
const ACTS: [(&str, Act); 2] = [("decode", Act::Float), ("prefill", Act::Row)];

impl Net {
	/// The layer in the file `f` in VRAM.
	fn built(
		&mut self,
		f: &Checkpoint,
		attn: bool,
		most: usize,
	) -> Result<(Consts, Weights), String> {
		let d = self.d;
		let small = small_names(&d, attn).into_iter();
		let small = small.map(|(n, k)| Ok((n, k, f.f32(n)?)));
		let c = self.consts(&small.collect::<Result<_, String>>()?, most)?;
		let w = matrices(&d, attn)
			.into_iter()
			.map(|m| self.put_mat(&layer::read_float(f, m.name, true)?, m.n));
		Ok((c, w.collect::<Result<_, _>>()?))
	}
}

/// The MTP layer `p` on the head's input `h` of the texts: the head's input for its drafts.
fn mtp(
	net: &mut Net,
	ck: &Checkpoint,
	p: &Path,
	texts: &[Text],
	h: &[f32],
) -> Result<Vec<f32>, String> {
	let f = layer::open(p)?.0;
	let mark = net.g().mark();
	let next = texts.iter().flat_map(|t| t.ids[1..].iter().copied());
	let e = embeddings(ck, next)?;
	let lens: Vec<usize> = texts.iter().map(|t| t.ids.len()).collect();
	let (mut x, w) = (vec![0f32; e.len()], net.d.w);
	for (n, v) in [
		("embedding", e),
		("hidden", build::all_but_last(h, w, &lens)),
	] {
		let v = refm::rmsnorm(&v, w, &f.f32(&format!("{n}_norm"))?);
		let m = net.put_mat(&layer::read_float(&f, n, true)?, w)?;
		let y = net.products(&v, w, &[(m, w)], None)?;
		x.iter_mut().zip(&y[0]).for_each(|(x, y)| *x += y);
	}
	net.g().reset(&mark);
	let pieces: Vec<usize> = lens.iter().map(|n| n - 1).collect();
	let (c, ws) = net.built(&f, true, *pieces.iter().max().unwrap())?;
	net.layers(&c, &ws, &[Act::Float; 4], &mut x, &pieces, None)?;
	net.g().reset(&mark);
	Ok(refm::rmsnorm(&x, w, &f.f32("norm")?))
}

/// The build `out` on `texts` of the reference points `dir`: each layer alone on the reference's input
/// of the text `long`, the whole model in both of [`ACTS`], its MTP layer and the others in `mtps`, and
/// the drafters `drafters`, built ones or checkpoints.
pub fn check(
	ck: &Checkpoint,
	out: &Path,
	dir: &Path,
	texts: &[&str],
	(mtps, drafters): (&[PathBuf], &[PathBuf]),
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let texts = texts.iter().map(|t| Text::open(dir, t));
	let texts = texts.collect::<Result<Vec<_>, _>>()?;
	let pieces: Vec<usize> = texts.iter().map(|t| t.ids.len()).collect();
	let most = *pieces.iter().max().ok_or("no text")?;
	let x = embeddings(ck, texts.iter().flat_map(|t| t.ids.iter().copied()))?;
	let mut xs = [x.clone(), x];
	let opened = drafters.iter().map(|p| match p.is_dir() {
		true => Drafter::open(p),
		false => Drafter::built(p),
	});
	let opened = opened.collect::<Result<Vec<_>, _>>()?;
	let reads = opened.first().map_or(Vec::new(), |d| d.c.reads.clone());
	let mut kept: Vec<Vec<Vec<f32>>> = vec![Vec::new(); texts.len()];
	let d = Dims::of(ck)?;
	let (mut net, w) = (Net::new(d)?, d.w);
	let mut worst = (0.0, 0);
	let mut want = get(&dir.join("long/X.f32"))?;
	for l in 0..d.nl {
		let mark = net.g().mark();
		let f = layer::open(&crate::qwen4::layer_path(out, l))?.0;
		let (c, ws) = net.built(&f, is_attn(&d, l), most.max(want.len() / w))?;
		let x = std::mem::replace(&mut want, get(&dir.join(format!("long/L{l}.f32")))?);
		let off = |a: &[f32], b: &[f32]| -> f64 {
			let d = a.iter().zip(b);
			d.map(|(a, b)| ((a - b) as f64).powi(2)).sum()
		};
		let mut line = format!("layer {l:2}");
		for (n, a) in ACTS {
			let mut y = x.clone();
			net.layer(&c, &ws, &[a; 4], &mut y, None)?;
			let e = (off(&y, &want) / off(&x, &want)).sqrt();
			line += &format!("  {n} {e:.4}");
			worst = if e > worst.0 { (e, l) } else { worst };
		}
		say(&line);
		for (x, (_, a)) in xs.iter_mut().zip(ACTS) {
			net.layers(&c, &ws, &[a; 4], x, &pieces, None)?;
		}
		if reads.contains(&l) {
			let mut x = &xs[0][..];
			for (k, n) in kept.iter_mut().zip(&pieces) {
				let (a, b) = x.split_at(n * w);
				k.push(a.to_vec());
				x = b;
			}
		}
		net.g().reset(&mark);
	}
	say(&format!(
		"the worst layer: {}, {:.4} off: gate {}",
		worst.1,
		worst.0,
		if worst.0 <= LAYER { "passed" } else { "FAILED" }
	));
	let f = layer::open(&out.join(HEAD))?.0;
	let (norm, head) = (f.f32("norm")?, layer::read_float(&f, "lm_head", true)?);
	let hs = xs.map(|x| refm::rmsnorm(&x, w, &norm));
	let bf = Head::read(dir)?;
	// the head's inputs `hs`, each text without its last `less` positions, against the file's
	let mut score = |net: &mut Net, file: &str, hs: &[(String, &[f32])], less: usize| {
		let (mut want, mut rows, mut counts) = (Vec::new(), Vec::new(), Vec::new());
		for t in &texts {
			let (at, n) = (want.len() / w, t.ids.len() - less);
			let of = t.scored.iter().filter(|&&r| r < n).map(|r| at + r);
			let had = rows.len();
			rows.extend(of);
			counts.push(rows.len() - had);
			want.extend(get(&dir.join(&t.name).join(file))?);
		}
		let q: Vec<&[f32]> = hs.iter().map(|h| h.1).collect();
		let k = net.kl(&bf, Some(&head), &want, &q, &rows)?;
		for ((what, _), k) in hs.iter().zip(&k) {
			let mut k = &k[..];
			for (t, &n) in texts.iter().zip(&counts) {
				let (a, b) = k.split_at(n);
				say(&format!("{what}  {:6} {}", t.name, Kl::of(a)));
				k = b;
			}
		}
		Ok::<(), String>(())
	};
	let main = ACTS.iter().zip(&hs).map(|(a, h)| (a.0.to_string(), &h[..]));
	score(&mut net, "H.f32", &main.collect::<Vec<_>>(), 0)?;
	for p in std::iter::once(&out.join(MTP)).chain(mtps) {
		let h = mtp(&mut net, ck, p, &texts, &hs[0])?;
		score(&mut net, "HM.f32", &[(p.display().to_string(), &h)], 1)?;
	}
	let texts: Vec<_> = texts.iter().zip(kept).collect();
	for (d, p) in opened.iter().zip(drafters) {
		let embed = |ids: &[u32]| embeddings(ck, ids.iter().copied());
		let n = d.taken(net.g(), &embed, &head, &texts)?;
		let n = texts.iter().zip(n);
		let n: Vec<String> = n.map(|(t, n)| format!("{} {n:.3}", t.0.name)).collect();
		say(&format!(
			"drafts taken a block: {}  {}",
			n.join("  "),
			p.display()
		));
	}
	Ok(())
}

/// The MTP layer, or the drafter whose checkpoint is `from`, alone in the format `fmt` to `p`, with the
/// calibration that the build `out` keeps.
pub fn variant(
	ck: &Checkpoint,
	out: &Path,
	from: Option<&Path>,
	p: &Path,
	fmt: build::Format,
) -> Result<(), String> {
	let c = build::calibration(ck, out)?;
	let mut net = Net::new(Dims::of(ck)?)?;
	match from {
		Some(f) => drafter::build(net.g(), f, &c, p, (fmt, Duration::ZERO)),
		None => {
			let h = refm::final_norm(ck, &c.after()?)?;
			build::mtp(&mut net, ck, p, (&c.ids, &h), fmt)
		}
	}
}

/// The hidden states of a short text of the reference points `dir` before layer `l` (the number of
/// layers: after the last one).
pub fn before(dir: &Path, text: &str, l: usize) -> Result<Vec<f32>, String> {
	let f = match l {
		0 => "X.f32".to_string(),
		_ => format!("L{}.f32", l - 1),
	};
	get(&dir.join(text).join(f))
}

/// Layers of the build `out`, each alone on its hidden states, as an engine with int8 inputs should
/// compute them.
pub fn alone(out: &Path, inputs: &[(usize, Vec<f32>)]) -> Result<Vec<Vec<f32>>, String> {
	let d = dims_in(out)?;
	let mut net = Net::new(d)?;
	let one = |(l, x): &(usize, Vec<f32>)| {
		let mark = net.g().mark();
		let f = layer::open(&crate::qwen4::layer_path(out, *l))?.0;
		let (c, w) = net.built(&f, is_attn(&d, *l), x.len() / d.w)?;
		let mut y = x.clone();
		net.layer(&c, &w, &[Act::Row; 4], &mut y, None)?;
		net.g().reset(&mark);
		Ok(y)
	};
	inputs.iter().map(one).collect()
}

/// The logits `[n][vocab]` that `f(position, n)` gives for the consecutive positions of `t`, asked for
/// in their order, against those of the reference points `dir`, of a model of the hidden size `w`: the
/// main model's, or with `mtp` the MTP layer's, of the first `n` positions. `cap`: a logit is
/// `cap.0 tanh(cap.1 x / cap.0)` of the output head's result `x`.
pub fn score(
	dir: &Path,
	t: &Text,
	(w, cap): (usize, Option<(f32, f32)>),
	(mtp, n): (bool, usize),
	mut f: impl FnMut(usize, usize) -> Result<Vec<f32>, String>,
) -> Result<Kl, String> {
	const ROWS: usize = 256;
	let head = Head::read(dir)?.floats();
	let (v, h) = (
		head.len() / w,
		get(&dir.join(&t.name).join(if mtp { "HM.f32" } else { "H.f32" }))?,
	);
	let all_n = n.min(h.len() / w);
	let mut all = Vec::with_capacity(all_n);
	for p in (0..all_n).step_by(ROWS) {
		let n = ROWS.min(all_n - p);
		let mut want = la::linear(&h[p * w..][..n * w], n, w, &head, v);
		if let Some((most, by)) = cap {
			want.iter_mut()
				.for_each(|x| *x = most * (*x * by / most).tanh());
		}
		let ours = f(p, n)?;
		let out = std::sync::Mutex::new(vec![(0f64, false); n]);
		quant::par_for(n, |i| {
			let k = crate::kl_row(&want[i * v..][..v], &ours[i * v..][..v]);
			out.lock().unwrap()[i] = k;
		});
		all.extend(out.into_inner().unwrap());
	}
	let scored = t.scored.iter().filter_map(|&i| all.get(i).copied());
	let scored: Vec<_> = scored.collect();
	Ok(Kl::of(&scored))
}
