//! MiniMax-H3-Image's card files (`qcli H3_DIR --card-build OUT`): the text encoder's
//! and the transformer's layers in the trellis code (two codes a matrix, as
//! Qwen-Image's, [`crate::qimage::cardbuild`]), the transformer's AdaLN tables, the
//! vision tower as f16, and `image.card`, which names them and the checkpoint. The
//! token refiner, the small parts and the VAE stay the checkpoint's, as f16.
//!
//! The checkpoint's own weights (f16, on the card) first draw the calibration jobs:
//! text to image at 1 MP, then edits of those images. Their inputs, and pieces of the
//! frozen calibration texts as prompts, then go through one layer after the other,
//! whose matrices' inputs give the second moments for the encoder's feedback.
//!
//! A layer's file appears once it is whole, and a build goes on after the last one.

use super::carddit::{self, TABLES};
use super::config::{Config, REF_T};
use super::dit::Rope;
use super::layout::{self, Layout};
use super::pipeline::{OnCard, Reference};
use super::vae::{to_rgb8, Vae};
use crate::card::{self, Pool};
use crate::cardte::{self, CardTe, Rows};
use crate::cond::Cond;
use crate::config::CardCfg;
use crate::job::ImageSrc;
use crate::qimage::cardbuild::{layer, moments};
use crate::rng::TorchGen;
use crate::te::TextEncoder;
use cardbuild::gpu::Gpu;
use cardbuild::st::Checkpoint;
use std::path::Path;
use std::time::Instant;

/// Side of the calibration's images.
const SIDE: usize = 1024;
/// Tokens of the calibration texts' pieces that go through the text encoder as
/// prompts, and how many of each length.
const PIECES: [(usize, usize); 3] = [(60, 96), (250, 32), (1500, 8)];

/// The calibration's prompts.
const DRAW: [&str; 10] = [
	"A lighthouse on a basalt cliff during a storm, waves breaking against the rocks, dramatic clouds lit by the last sun, photograph",
	"Portrait of an elderly fisherman with a knitted cap and a grey beard, soft window light, 85mm lens, shallow depth of field",
	"A poster with the large title \"SUMMER JAZZ NIGHT\" and below it \"July 14, 8 pm, City Park\", flat design in orange and teal",
	"Watercolor painting of a market street in Lisbon with yellow trams, laundry lines between the houses and people shopping",
	"\u{4e00}\u{5f20}\u{4e2d}\u{56fd}\u{98ce}\u{6d77}\u{62a5}\u{ff0c}\u{4e0a}\u{9762}\u{5199}\u{7740}\u{201c}\u{6625}\u{6696}\u{82b1}\u{5f00}\u{201d}\u{ff0c}\u{6c34}\u{58a8}\u{5c71}\u{6c34}\u{80cc}\u{666f}",
	"Isometric 3D render of a tiny greenhouse full of succulents and a watering can, pastel colors, soft shadows",
	"Ein gem\u{fc}tliches Caf\u{e9} mit einer Tafel, auf der \"Heute: Apfelkuchen 3,50 \u{20ac}\" steht, warmes Licht, Fotografie",
	"A line chart on a white presentation slide titled \"Quarterly Revenue\", four labelled quarters, clean business style",
	"Two children flying a red kite on a wide beach at sunset, seen from behind, anime style",
	"Macro photograph of a dragonfly on a blade of grass, morning dew drops, creamy bokeh",
];
/// Edits of the images above: which ones, what to do.
const EDIT: [(&[usize], &str); 4] = [
	(&[0], "Make <Picture 1> a calm summer day with a clear blue sky"),
	(
		&[2],
		"In <Picture 1>, change the title to \"WINTER BLUES\" and the colors to dark blue and silver",
	),
	(
		&[1, 6],
		"Put the man from <Picture 1> into the caf\u{e9} of <Picture 2>, sitting at a table",
	),
	(&[8], "Turn <Picture 1> into an oil painting"),
];

/// One calibration job: what went into the text encoder and into the transformer.
struct Job {
	text: Rows,
	lay: Layout,
	/// every row's input of the blocks at each step
	xs: Vec<Vec<f32>>,
}

/// Build `parts` (`te`, `dit`, comma-separated) in `out`. `say` gets a line per layer.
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
	let tables = !dd.join(TABLES).exists();
	if todo != (None, None) || tables {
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
		if tables {
			m.dit.write_tables(&dd)?;
			say("tables written");
		}
		if todo != (None, None) {
			let t = Instant::now();
			let mut jobs = draw(dir, &cfg, &te, &mut m, out)?;
			say(&format!(
				"{} calibration images in {:.0} s",
				jobs.len(),
				t.elapsed().as_secs_f64()
			));
			// (the encoder's work needs the RAM: one model's weights at a time)
			let card = m.card.clone();
			drop(m);
			if let Some(from) = todo.0 {
				let mut cte = CardTe::float(&card, &te, |_| {})?;
				encoder(&te, &card, &mut cte, &mut jobs, &td, from, say)?;
			}
			jobs.iter_mut().for_each(|j| j.text.x = Vec::new());
			if let Some(from) = todo.1 {
				let (ts, _) = cfg.schedule();
				let mut d = carddit::CardDit::load(&card, dir, None, &cfg.dit, &ts, |_| {})?;
				let ck = Checkpoint::open_dir(&dir.join("transformer_diffusers"))?;
				transformer(&ck, &cfg, &card, &mut d, &mut jobs, &dd, from, say)?;
			}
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
	let cal = out.join("cal");
	std::fs::create_dir_all(&cal).map_err(|e| format!("{}: {e}", cal.display()))?;
	let c = &cfg.dit;
	let mut images: Vec<(usize, usize, Vec<u8>)> = Vec::new();
	let mut jobs = Vec::new();
	let all = DRAW
		.iter()
		.map(|&p| (&[][..], p))
		.chain(EDIT.iter().copied());
	let (ts, sg) = cfg.schedule();
	for (i, (of, prompt)) in all.enumerate() {
		let mut gen = TorchGen::new(1000 + i as u64);
		let refs: Vec<Reference> = of
			.iter()
			.map(|&j| {
				let (w, h, px) = &images[j];
				let rgba = px
					.chunks_exact(3)
					.flat_map(|p| [p[0], p[1], p[2], 255])
					.collect();
				Reference::new(&ImageSrc::Rgba(*w, *h, rgba))
			})
			.collect::<Result<_, _>>()?;
		let vis = match refs.is_empty() {
			true => None,
			false => {
				let conds: Vec<Cond> = refs
					.iter()
					.map(|r| Cond {
						orig: r.vision.orig,
						w: r.vision.w,
						h: r.vision.h,
						rgba: r.vision.rgba.clone(),
					})
					.collect();
				Some(m.vision_rows(dir, te, &conds)?)
			}
		};
		let pads: Vec<usize> = vis
			.as_ref()
			.map_or_else(Vec::new, |v| v.grids.iter().map(|&(r, c)| r * c).collect());
		let (ids, tags) = super::te::presentation(&te.tok, prompt, &pads)?;
		let text = Rows::new(te, &ids, vis.as_ref())?;
		let hidden = m.te.pass(&text, 0..cfg.te.layers, None)?;
		let mut ref_lat = Vec::new();
		for r in &refs {
			ref_lat.push(m.reference(&vae, cfg, r, &mut gen)?);
		}
		let (lh, lw) = (SIDE / 16, SIDE / 16);
		let shapes: Vec<_> = ref_lat.iter().map(|&(_, h, w)| (h, w)).collect();
		let lay = layout::build(c, &tags, &shapes, (lh, lw));
		let rope = Rope::new(c, &lay.pos);
		let noise = gen.randn(c.in_ch * lh * lw);
		let mut rows = Vec::new();
		for (lat, h, w) in &ref_lat {
			let n = gen.randn(lat.len());
			let noised: Vec<f32> = lat
				.iter()
				.zip(&n)
				.map(|(&x, &e)| REF_T * x + (1.0 - REF_T) * e)
				.collect();
			rows.extend(layout::patchify(&noised, c.in_ch, *h, *w, c.patch));
		}
		let r0 = rows.len();
		rows.extend(layout::patchify(&noise, c.in_ch, lh, lw, c.patch));
		let d = &mut m.dit;
		d.begin(&lay, &rope)?;
		d.text(&hidden)?;
		let mut xs = Vec::new();
		for (s, &t) in ts.iter().enumerate() {
			d.embed(&rows)?;
			xs.push(d.rows()?);
			d.blocks(t, 0..c.layers, None)?;
			let v = d.out(s, t)?;
			let dt = sg[s] - sg[s + 1];
			rows[r0..]
				.iter_mut()
				.zip(&v)
				.for_each(|(x, &vv)| *x += dt * vv);
		}
		d.end();
		let mut z = layout::unpatchify(&rows[r0..], c.in_ch, lh, lw, c.patch);
		let p = lh * lw;
		for (chn, (&s, &mu)) in cfg.vae.std.iter().zip(&cfg.vae.mean).enumerate() {
			z[chn * p..(chn + 1) * p]
				.iter_mut()
				.for_each(|v| *v = *v * s + mu);
		}
		let (img, oh, ow) = m.vae.decode(&vae, &z, lh, lw)?;
		let rgb = to_rgb8(&img, oh, ow);
		let rgba: Vec<u8> = rgb
			.chunks_exact(3)
			.flat_map(|p| [p[0], p[1], p[2], 255])
			.collect();
		let f = cal.join(format!("{i:02}.png"));
		imgio::save_png_rgba(&f.to_string_lossy(), ow, oh, &rgba)?;
		images.push((ow, oh, rgb));
		jobs.push(Job { text, lay, xs });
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
			let (ids, _) = super::te::presentation(&te.tok, &text, &[])?;
			v.push(Rows::new(te, &ids, None)?);
		}
	}
	Ok(v)
}

fn encoder(
	te: &TextEncoder,
	card: &offload::card::Card,
	cte: &mut CardTe,
	jobs: &mut [Job],
	out: &Path,
	from: usize,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let mut more = pieces(te)?;
	let mut gpu = Gpu::new()?;
	for l in 0..te.cfg.layers {
		let t = Instant::now();
		let mut p = Pool::new(card);
		let tap = match l >= from {
			true => Some(moments(&mut p, &cte.layers)?),
			false => None,
		};
		if let Some(t) = &tap {
			card.record_zero(&t.h)?.run()?;
		}
		for r in jobs.iter_mut().map(|j| &mut j.text).chain(&mut more) {
			r.x = cte.pass(r, l..l + 1, tap.as_ref())?;
		}
		let Some(tap) = tap else { continue };
		let run = t.elapsed().as_secs_f64();
		let mut n = vec![0f32; cte.layers.shape.norms];
		cardte::norms(te, l, &mut n)?;
		let w = cardte::names(te, l);
		let e = layer(
			&mut gpu,
			&te.ck,
			&w,
			&n,
			(&p, &tap),
			&cte.layers,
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
	card: &offload::card::Card,
	d: &mut carddit::CardDit,
	jobs: &mut [Job],
	out: &Path,
	from: usize,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let mut gpu = Gpu::new()?;
	let (ts, _) = cfg.schedule();
	for l in 0..cfg.dit.layers {
		let t = Instant::now();
		let mut p = Pool::new(card);
		let tap = match l >= from {
			true => Some(moments(&mut p, &d.layers)?),
			false => None,
		};
		if let Some(t) = &tap {
			card.record_zero(&t.h)?.run()?;
		}
		for j in jobs.iter_mut() {
			let rope = Rope::new(&cfg.dit, &j.lay.pos);
			d.begin(&j.lay, &rope)?;
			for (i, x) in j.xs.iter_mut().enumerate() {
				d.set_rows(x)?;
				d.blocks(ts[i], l..l + 1, tap.as_ref())?;
				*x = d.rows()?;
			}
			d.end();
		}
		let Some(tap) = tap else { continue };
		let run = t.elapsed().as_secs_f64();
		let pre = format!("transformer_blocks.{l}.");
		let mut n = vec![0f32; d.layers.shape.norms];
		carddit::norms(ck, &pre, &mut n)?;
		let w = carddit::names(&pre, cfg.dit.ffn);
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
