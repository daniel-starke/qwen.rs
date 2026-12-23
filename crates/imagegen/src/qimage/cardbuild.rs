//! The card backend's files (`qcli QWEN_IMAGE_DIR --card-build OUT`): the text
//! encoder's and the transformer's layers in the trellis code
//! (`cardbuild::qwen4::trellis`, 4 bits a weight and a scale per row), the vision
//! tower as f16, and `image.card`, which names them and the checkpoint.
//!
//! The checkpoint's own weights (f16, on the card) first draw the calibration
//! jobs: text to image, then edits of those images. Their inputs then go through
//! one layer after the other, whose matrices' inputs give the second moments for the
//! encoder's feedback. Rows of weights and of activations are transformed by
//! Hadamard matrices of 4096 ([`crate::card`]).
//!
//! A layer's file appears once it is whole, and a build goes on after the last one.

use super::carddit::{self, Mods};
use super::dit::{layout, Layout, Rope};
use super::pipeline::{noise, OnCard};
use super::sched::Schedule;
use super::vae::{to_rgba8, Vae};
use super::Config;
use crate::card::{self, Layers, Pool, Tap, MATS, NAMES};
use crate::cardte::{self, Rows};
use crate::cond::Cond;
use crate::config::CardCfg;
use crate::te::TextEncoder;
use cardbuild::gpu::{Gpu, Steps, Trellis};
use cardbuild::la;
use cardbuild::qwen4::file::{self, Tensor};
use cardbuild::qwen4::trellis::{self, Feedback};
use cardbuild::st::Checkpoint;
use offload::card::{Buf, Mem};
use std::path::Path;
use std::time::Instant;

/// What the second moments' diagonal is raised by, of its mean.
const RIDGE: f32 = 0.02;
/// Side of the calibration's images.
const SIDE: usize = 512;
const STEPS: usize = 9;
/// Tokens of the calibration texts' pieces that go through the text encoder as
/// prompts, and how many of each length.
const PIECES: [(usize, usize); 3] = [(60, 96), (250, 32), (1500, 8)];

/// The calibration's prompts.
const DRAW: [&str; 10] = [
	"A lighthouse on a basalt cliff during a storm, waves breaking, dramatic clouds, photograph",
	"Portrait of an elderly fisherman with a knitted cap, window light, 85mm, shallow depth of field",
	"A poster with the large title \"SUMMER JAZZ NIGHT\" and below it \"July 14, 8 pm, City Park\", flat design, orange and teal",
	"Watercolor painting of a market street in Lisbon with trams and laundry lines",
	"\u{4e00}\u{5f20}\u{4e2d}\u{56fd}\u{98ce}\u{6d77}\u{62a5}\u{ff0c}\u{4e0a}\u{9762}\u{5199}\u{7740}\u{201c}\u{6625}\u{6696}\u{82b1}\u{5f00}\u{201d}\u{ff0c}\u{6c34}\u{58a8}\u{5c71}\u{6c34}\u{80cc}\u{666f}",
	"Isometric 3D render of a tiny greenhouse with succulents, pastel colors, soft shadows",
	"Ein gem\u{fc}tliches Caf\u{e9} mit einer Tafel, auf der \"Heute: Apfelkuchen 3,50 \u{20ac}\" steht, Fotografie",
	"A line chart on a white slide titled \"Quarterly Revenue\", four labelled quarters, clean business style",
	"Two children flying a red kite on a beach at sunset, seen from behind, anime style",
	"Macro photograph of a dragonfly on a blade of grass, morning dew, bokeh",
];
/// Edits of the images above: which ones, what to do.
const EDIT: [(&[usize], &str); 4] = [
	(&[0], "Make it a calm summer day with a clear blue sky"),
	(
		&[2],
		"Change the title to \"WINTER BLUES\" and the colors to dark blue and silver",
	),
	(
		&[1, 6],
		"Put the man from image 1 into the caf\u{e9} of image 2, sitting at a table",
	),
	(&[8], "Turn this into an oil painting"),
];

/// One calibration job: what went into the text encoder and into the transformer.
struct Job {
	text: Rows,
	lay: Layout,
	ts: Vec<f32>,
	/// the prefix' rows, the target's of each step
	pre: Vec<f32>,
	xs: Vec<Vec<f32>>,
}

/// Build `parts` (`te`, `dit`, comma-separated) in `out`; two processes may build one each.
/// `say` gets a line per layer.
pub fn build(dir: &Path, out: &Path, parts: &str, say: &mut dyn FnMut(&str)) -> Result<(), String> {
	crate::check_parts(parts)?;
	let cfg = Config::load(dir)?;
	let er = |e: std::io::Error| format!("{}: {e}", out.display());
	let (td, dd) = (out.join("te"), out.join("dit"));
	std::fs::create_dir_all(&td).map_err(er)?;
	std::fs::create_dir_all(&dd).map_err(er)?;
	let te = TextEncoder::open(dir, &cfg.te)?;
	let vision = out.join("vision.safetensors");
	if !vision.exists() {
		cardbuild::qwen4::tower::write_deep(&te.ck, &vision)?;
		say("vision tower written");
	}
	let left = |d: &Path, n: usize| (0..n).find(|&l| !card::file(d, l).exists());
	let has = |p: &str| parts.split(',').any(|q| q == p);
	let todo = (
		left(&td, cfg.te.layers).filter(|_| has("te")),
		left(&dd, cfg.dit.layers).filter(|_| has("dit")),
	);
	if todo != (None, None) {
		let t = Instant::now();
		let c = CardCfg {
			checkpoint: dir.to_path_buf(),
			te: None,
			dit: None,
			vision: Some(vision),
		};
		let mut m = OnCard::load(&c, &cfg, &te, |_, _, _| {})?;
		say(&format!(
			"checkpoint loaded in {:.0} s",
			t.elapsed().as_secs_f64()
		));
		let t = Instant::now();
		let mut jobs = draw(dir, &cfg, &te, &mut m, out)?;
		say(&format!(
			"{} calibration images in {:.0} s",
			jobs.len(),
			t.elapsed().as_secs_f64()
		));
		if let Some(from) = todo.0 {
			encoder(&te, &mut m, &mut jobs, &td, from, say)?;
		}
		jobs.iter_mut().for_each(|j| j.text.x = Vec::new());
		if let Some(from) = todo.1 {
			let ck = Checkpoint::open_dir(&dir.join("transformer"))?;
			transformer(&ck, &cfg, &mut m, &mut jobs, &dd, from, say)?;
		}
	}
	let abs = std::path::absolute(dir).map_err(er)?;
	let t = format!(
		"checkpoint = {}\nte = te\ndit = dit\nvision = vision.safetensors\n",
		abs.display()
	);
	std::fs::write(out.join("image.card"), t).map_err(er)
}

/// The calibration's jobs, and their images in `out/cal`.
fn draw(
	dir: &Path,
	cfg: &Config,
	te: &TextEncoder,
	m: &mut OnCard,
	out: &Path,
) -> Result<Vec<Job>, String> {
	let vae = Vae::open(dir, &cfg.vae)?;
	let cv = super::cardvae::CardVae::new(m.card.clone())?;
	let cal = out.join("cal");
	std::fs::create_dir_all(&cal).map_err(|e| format!("{}: {e}", cal.display()))?;
	let mut images: Vec<(usize, usize, Vec<u8>)> = Vec::new();
	let mut jobs = Vec::new();
	let all = DRAW
		.iter()
		.map(|&p| (&[][..], p))
		.chain(EDIT.iter().copied());
	for (i, (of, prompt)) in all.enumerate() {
		let conds: Vec<Cond> = of
			.iter()
			.map(|&j| Cond::new(images[j].0, images[j].1, &images[j].2, SIDE))
			.collect::<Result<_, _>>()?;
		let vis = match conds.is_empty() {
			true => None,
			false => Some(m.vision_rows(dir, te, &conds)?),
		};
		let mut text = None;
		let enc = te.encode_by(prompt, vis.as_ref(), |ids| {
			let r = Rows::new(te, ids, vis.as_ref())?;
			let x = m.te.pass(&r, 0..cfg.te.layers, None);
			text = Some(r);
			x
		})?;
		let refs: Vec<Vec<f32>> = conds
			.iter()
			.map(|c| cv.encode(&vae, &c.vae_pixels()))
			.collect::<Result<_, _>>()?;
		let shapes: Vec<_> = conds.iter().map(|c| (c.h / 16, c.w / 16)).collect();
		let (h, w) = (SIDE / 16, SIDE / 16);
		let lay = layout(&enc.image_pad, &shapes, (h, w))?;
		let rope = Rope::new(&cfg.dit, &lay.ids);
		let sched = Schedule::for_steps(&cfg.sched, cfg.sample_sigmas.as_deref(), STEPS, h * w);
		let ts: Vec<f32> = (0..sched.steps())
			.map(|i| sched.t(i, cfg.sched.train_steps))
			.collect();
		let mut x = noise(1000 + i as u64, cfg.dit.in_ch, h, w);
		let d = &mut m.dit;
		d.begin(&lay, &rope, Mods::Times(&ts))?;
		d.embed(&enc.hidden, &lay, &refs)?;
		let pre = d.rows(lay.prefix)?;
		d.prefix_blocks(0..cfg.dit.layers, None)?;
		let mut xs = Vec::new();
		for s in 0..sched.steps() {
			d.embed_target(&x)?;
			xs.push(d.rows(h * w)?);
			let v = d.velocity(s, &x)?;
			sched.step(s, &mut x, &v, &[]);
		}
		d.end();
		let img = cv.decode(&vae, &x, h, w)?;
		let px = to_rgba8(&img);
		let p = cal.join(format!("{i:02}.png"));
		imgio::save_png_rgba(&p.to_string_lossy(), img.w, img.h, &px)?;
		images.push((img.w, img.h, px));
		jobs.push(Job {
			text: text.ok_or("no prompt")?,
			lay,
			ts,
			pre,
			xs,
		});
	}
	Ok(jobs)
}

/// Pieces of the calibration texts as prompts.
fn pieces(te: &TextEncoder) -> Result<Vec<Rows>, String> {
	let all: Vec<Vec<u32>> = cardbuild::qwen4_calib()
		.iter()
		.map(|t| te.tok.encode(t))
		.collect();
	let mut v = Vec::new();
	for (len, n) in PIECES {
		for i in 0..n {
			let t = &all[i % all.len()];
			let round = i / all.len();
			// (spread over the text)
			let at = (t.len().saturating_sub(len)) * (2 * round + 1) / (2 * n.div_ceil(all.len()));
			let text = te.tok.decode(&t[at..(at + len).min(t.len())], true);
			let ids = te.tokenize(&text)?.0;
			v.push(Rows::new(te, &ids, None)?);
		}
	}
	Ok(v)
}

/// A layer's second moments in VRAM.
pub(crate) fn moments(p: &mut Pool, l: &Layers) -> Result<Tap, String> {
	let mut h = Vec::new();
	for (_, k) in l.shape.mats() {
		h.push(p.vram(k * k * 4)?);
	}
	let h: [Buf; MATS] = h.try_into().map_err(|_| "four matrices")?;
	Ok(Tap { h })
}

fn fetch(p: &Pool, b: Buf, k: usize) -> Result<Vec<f32>, String> {
	let s = p.card.buf(b.size, Mem::HostCached)?;
	let r = p.card.run_copy(&[(b, s, vec![(0, 0, b.size)])]);
	let mut h = s.slice::<f32>(k * k).to_vec();
	p.card.free(s);
	r?;
	// (the kernel adds up the lower blocks)
	const T: usize = 64;
	let a = h.as_mut_ptr() as usize;
	quant::par_for(k.div_ceil(T), |bi| {
		// SAFETY: a task writes the columns of its own block above the diagonal
		// and reads below it
		let a = a as *mut f32;
		for i in bi * T..((bi + 1) * T).min(k) {
			for j in i + 1..k {
				unsafe { *a.add(i * k + j) = *a.add(j * k + i) };
			}
		}
	});
	Ok(h)
}

fn encoder(
	te: &TextEncoder,
	m: &mut OnCard,
	jobs: &mut [Job],
	out: &Path,
	from: usize,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let mut more = pieces(te)?;
	let mut gpu = Gpu::new()?;
	for l in 0..te.cfg.layers {
		let t = Instant::now();
		let mut p = Pool::new(&m.card);
		let tap = match l >= from {
			true => Some(moments(&mut p, &m.te.layers)?),
			false => None,
		};
		if let Some(t) = &tap {
			m.card.record_zero(&t.h)?.run()?;
		}
		for r in jobs.iter_mut().map(|j| &mut j.text).chain(&mut more) {
			r.x = m.te.pass(r, l..l + 1, tap.as_ref())?;
		}
		let Some(tap) = tap else { continue };
		let run = t.elapsed().as_secs_f64();
		let mut n = vec![0f32; m.te.layers.shape.norms];
		cardte::norms(te, l, &mut n)?;
		let w = cardte::names(te, l);
		let e = layer(
			&mut gpu,
			&te.ck,
			&w,
			&n,
			(&p, &tap),
			&m.te.layers,
			&card::file(out, l),
		)?;
		say(&format!(
			"text encoder layer {l}: {e}, {run:.1} + {:.1} s",
			t.elapsed().as_secs_f64() - run
		));
	}
	Ok(())
}

fn transformer(
	ck: &Checkpoint,
	cfg: &Config,
	m: &mut OnCard,
	jobs: &mut [Job],
	out: &Path,
	from: usize,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let mut gpu = Gpu::new()?;
	for l in 0..cfg.dit.layers {
		let t = Instant::now();
		let mut p = Pool::new(&m.card);
		let tap = match l >= from {
			true => Some(moments(&mut p, &m.dit.layers)?),
			false => None,
		};
		if let Some(t) = &tap {
			m.card.record_zero(&t.h)?.run()?;
		}
		let d = &mut m.dit;
		for j in jobs.iter_mut() {
			let rope = Rope::new(&cfg.dit, &j.lay.ids);
			d.begin(&j.lay, &rope, Mods::Times(&j.ts))?;
			d.set_rows(&j.pre)?;
			d.prefix_blocks(l..l + 1, tap.as_ref())?;
			j.pre = d.rows(j.lay.prefix)?;
			for (i, x) in j.xs.iter_mut().enumerate() {
				let n = x.len() / d.layers.shape.d;
				d.set_rows(x)?;
				d.target_blocks(i, n, l..l + 1, tap.as_ref())?;
				*x = d.rows(n)?;
			}
			d.end();
		}
		let Some(tap) = tap else { continue };
		let run = t.elapsed().as_secs_f64();
		let mut n = vec![0f32; d.layers.shape.norms];
		carddit::norms(ck, l, &mut n)?;
		let w = carddit::names(l);
		let e = layer(
			&mut gpu,
			ck,
			&w,
			&n,
			(&p, &tap),
			&d.layers,
			&card::file(out, l),
		)?;
		say(&format!(
			"transformer block {l}: {e}, {run:.1} + {:.1} s",
			t.elapsed().as_secs_f64() - run
		));
	}
	Ok(())
}

/// Encode a layer's matrices and write its file; what to say about it.
pub(crate) fn layer(
	gpu: &mut Gpu,
	ck: &Checkpoint,
	names: &[Vec<card::Part>; MATS],
	norms: &[f32],
	(p, tap): (&Pool, &Tap),
	ls: &Layers,
	to: &Path,
) -> Result<String, String> {
	let mut ts = Vec::new();
	let mut s = String::from("error");
	let mats = ls.shape.mats();
	// the cores prepare a matrix while the card encodes the one before
	let (send, next) = std::sync::mpsc::sync_channel(1);
	let codes: Vec<Code> = std::thread::scope(|sc| {
		sc.spawn(move || {
			for (i, (n, k)) in mats.into_iter().enumerate() {
				let r = (|| {
					let mut w = Vec::with_capacity(n * k);
					for t in &names[i] {
						w.extend(t.read(ck)?);
					}
					if w.len() != n * k {
						return Err(format!("{:?}: not {n} rows of {k}", names[i]));
					}
					Ready::new(w, fetch(p, tap.h[i], k)?, k)
				})();
				if send.send(r).is_err() {
					return;
				}
			}
		});
		next.iter()
			.map(|r| r?.encode(gpu))
			.collect::<Result<_, _>>()
	})?;
	for (i, ((n, k), c)) in mats.into_iter().zip(codes).enumerate() {
		s += &format!(" {} {:.1e} {:.1e}", NAMES[i], c.error[0], c.error[1]);
		ts.push(Tensor {
			name: NAMES[i].into(),
			dtype: "U8",
			shape: vec![n, k / 2],
			data: c.codes,
		});
		ts.push(Tensor {
			name: format!("{}.2", NAMES[i]),
			dtype: "U8",
			shape: vec![n, k / 2],
			data: c.more,
		});
		ts.push(Tensor::f32(
			&format!("{}.scale2", NAMES[i]),
			&[n],
			&c.ratios,
		));
		ts.push(Tensor::f32(&format!("{}.scale", NAMES[i]), &[n], &c.scales));
	}
	ts.push(Tensor::f32("norms", &[norms.len()], norms));
	file::write(to, &[("format", "trellis-layer".into())], &ts)?;
	Ok(s)
}

/// Where the kernels want element `j` of a row (`mul.glsl`): byte `b` of 32 has
/// elements `e` and `e + 16` of its half.
pub fn stored(j: usize) -> usize {
	let (g, u, h, e) = (j / 64, j / 32 % 2, j / 16 % 2, j % 16);
	64 * g + 2 * (16 * u + e) + h
}

pub struct Code {
	/// `[rows][k / 2]`
	pub codes: Vec<u8>,
	pub scales: Vec<f32>,
	/// the code of what that leaves over, and its scales, of those above
	pub more: Vec<u8>,
	pub ratios: Vec<f32>,
	/// `sum e^T H e / sum w^T H w` over some rows, after the first and the second
	pub error: [f64; 2],
}

/// A matrix ready for the encoder: rows as the kernels want them, the second moments in
/// that order and their factor.
struct Ready {
	w: Vec<f32>,
	h: Vec<f32>,
	k: usize,
	scales: Vec<f32>,
	f: Feedback,
}

impl Ready {
	/// Of `w` `[..][k]` for inputs with the second moments `h` `[k][k]` after their
	/// transform.
	fn new(mut w: Vec<f32>, h: Vec<f32>, k: usize) -> Result<Ready, String> {
		let n = w.len() / k;
		la::fwht_rows(&mut w, k, card::had(k));
		let at: Vec<usize> = (0..k).map(stored).collect();
		let w = {
			let mut s = vec![0f32; w.len()];
			let p = s.as_mut_ptr() as usize;
			quant::par_for(n, |r| {
				// SAFETY: a row is one task's
				let s = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r * k), k) };
				for (v, &a) in w[r * k..][..k].iter().zip(&at) {
					s[a] = *v;
				}
			});
			s
		};
		let h = {
			let mut s = vec![0f32; k * k];
			let p = s.as_mut_ptr() as usize;
			quant::par_for(k, |r| {
				// SAFETY: a row is one task's
				let s =
					unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(at[r] * k), k) };
				for (v, &a) in h[r * k..][..k].iter().zip(&at) {
					s[a] = *v;
				}
			});
			s
		};
		let scales = trellis::scales(&w, k);
		// (f32 may not be enough for moments that a few directions dominate)
		let mut f = Feedback::new(&h, k, RIDGE, true);
		for more in [4.0, 16.0, 64.0] {
			f = f.or_else(|_| Feedback::new(&h, k, more * RIDGE, true));
		}
		let f = f?;
		Ok(Ready { w, h, k, scales, f })
	}

	/// The trellis codes.
	fn encode(self, gpu: &mut Gpu) -> Result<Code, String> {
		let Ready { w, h, k, scales, f } = self;
		let n = w.len() / k;
		let m = gpu.mark();
		let rows: Vec<u32> = (0..n as u32).collect();
		let j = Trellis {
			w: gpu.alloc(n * k)?,
			s: gpu.alloc(n)?,
			m: gpu.put(&f.m)?,
			d: gpu.put(&f.d)?,
			each: false,
			per: n,
			k,
			q: gpu.alloc(n * k)?,
			c: gpu.alloc(n * k / 4)?,
			e: gpu.alloc(n * k)?,
			rows: gpu.put(&rows)?,
			groups: n,
			cr: 1,
		};
		// the codes of `w`, and what they leave over in its place
		let mut left = w.clone();
		let mut pass = |w: &mut [f32], scales: &[f32]| -> Result<Vec<u8>, String> {
			gpu.upload(j.w, w)?;
			gpu.upload(j.s, scales)?;
			let mut s = Steps::default();
			s.trellis(&j);
			gpu.run(&s)?;
			let c: Vec<u8> = gpu.download(j.c, n * k)?;
			let q: Vec<f32> = gpu.download(j.q, n * k)?;
			let mut codes = vec![0u8; n * k / 2];
			let (p, o) = (w.as_mut_ptr() as usize, codes.as_mut_ptr() as usize);
			quant::par_for(n, |r| {
				// SAFETY: a row is one task's
				let (w, o) = unsafe {
					(
						std::slice::from_raw_parts_mut((p as *mut f32).add(r * k), k),
						std::slice::from_raw_parts_mut((o as *mut u8).add(r * k / 2), k / 2),
					)
				};
				for (w, q) in w.iter_mut().zip(&q[r * k..]) {
					*w -= q * scales[r];
				}
				for (o, c) in o.iter_mut().zip(c[r * k..][..k].chunks_exact(2)) {
					*o = c[0] | c[1] << 4;
				}
			});
			Ok(codes)
		};
		const SOME: usize = 64;
		let cost = |v: &[f32]| -> f64 {
			let v: Vec<f32> = (0..SOME)
				.flat_map(|i| v[i * n / SOME * k..][..k].iter().copied())
				.collect();
			let y = la::linear(&v, SOME, k, &h, k);
			y.iter().zip(&v).map(|(a, b)| (a * b) as f64).sum()
		};
		let all = cost(&w);
		let codes = pass(&mut left, &scales)?;
		let first = cost(&left) / all;
		let finer = trellis::scales(&left, k);
		let ratios = finer.iter().zip(&scales).map(|(f, s)| f / s).collect();
		let more = pass(&mut left, &finer)?;
		let error = [first, cost(&left) / all];
		gpu.reset(&m);
		Ok(Code {
			codes,
			scales,
			more,
			ratios,
			error,
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn every_element_has_a_place() {
		let mut seen = [false; 128];
		(0..128).for_each(|j| seen[stored(j)] = true);
		assert!(seen.iter().all(|&s| s));
		// a byte's halves are 16 elements apart
		assert_eq!(
			(stored(0), stored(16), stored(32), stored(17)),
			(0, 1, 32, 3)
		);
	}
}
