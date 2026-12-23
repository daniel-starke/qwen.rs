//! Reference data points at every stage of text to image, for checking a
//! backend (or an optimization of one) stage by stage.
//!
//! ```text
//! qimage_stageref record REF QWEN_IMAGE_DIR [--size N] [--seed N] [--prompt P]
//! qimage_stageref check  REF MODEL [--free]
//! ```
//!
//! `record` runs the f32 reference on the cores (weights widened from BF16
//! per use) and writes into `REF` (raw little-endian f32 unless noted):
//! `meta.txt` (prompt, size, seed, token counts), `te.f32` (text encoder
//! output, kept rows), `prefix.f32` (`txt_in` rows), per step `i`
//! `mod{i}.f32` (target modulation, prefix modulation, out scale), `x{i}.f32`
//! (the latents the step starts from), `v{i}.f32` (velocity); the target
//! rows after every block of the first and the last step
//! (`blk{step}_{l}.f16`, f16 bits), `latents.f32` (after the last step) and
//! `image.png` (the VAE's output). Size 256 by default (256 target rows:
//! ~2 min, 0.3 GB).
//!
//! `check` runs `MODEL` (an `image.card`; feature `vulkan`) on the recorded
//! inputs and prints the relative error of each stage: text encoder,
//! modulation, prefix rows, every block of the first and the last step (each
//! forward fed the recorded latents), every step's velocity, the VAE decoder
//! on the recorded final latents against `image.png` (PSNR), the VAE encoder
//! against the cores' f32 one on `image.png`, and with `--free` the
//! free-running image (its own latents from the recorded noise) against
//! `image.png` (PSNR). Times per stage.

use imagegen::qimage::dit::{layout, Dit, Modulation, Prefix, Rope};
use imagegen::qimage::sched::Schedule;
use imagegen::qimage::vae::{to_rgba8, Vae};
use imagegen::qimage::Config;
use imagegen::te::TextEncoder;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PROMPT: &str = "A red fox sitting in a snowy forest at dawn, soft golden light, photograph";

fn wf32(p: &Path, v: &[f32]) -> Result<(), String> {
	let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
	std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()))
}

#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn rf32(p: &Path) -> Result<Vec<f32>, String> {
	Ok(std::fs::read(p)
		.map_err(|e| format!("{}: {e}", p.display()))?
		.chunks_exact(4)
		.map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
		.collect())
}

/// PSNR of two 8-bit images.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn psnr(got: &[u8], want: &[u8]) -> f64 {
	let mse = got
		.iter()
		.zip(want)
		.map(|(&p, &q)| (p as f64 - q as f64).powi(2))
		.sum::<f64>()
		/ got.len() as f64;
	10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10()
}

fn wf16(p: &Path, v: &[f32]) -> Result<(), String> {
	let b: Vec<u8> = v
		.iter()
		.flat_map(|&x| quant::f32_to_fp16(x).to_le_bytes())
		.collect();
	std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()))
}

#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn rf16(p: &Path) -> Result<Vec<f32>, String> {
	Ok(std::fs::read(p)
		.map_err(|e| format!("{}: {e}", p.display()))?
		.chunks_exact(2)
		.map(|c| quant::fp16_to_f32(u16::from_le_bytes([c[0], c[1]])))
		.collect())
}

#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn rel(a: &[f32], b: &[f32]) -> f64 {
	if a.len() != b.len() {
		return f64::NAN;
	}
	let (mut d, mut n) = (0f64, 0f64);
	for (x, y) in a.iter().zip(b) {
		d += (*x as f64 - *y as f64).powi(2);
		n += (*y as f64).powi(2);
	}
	(d / n.max(1e-30)).sqrt()
}

fn flag(a: &[String], k: &str) -> Option<String> {
	a.iter()
		.position(|x| x == k)
		.and_then(|i| a.get(i + 1))
		.cloned()
}

fn mod_rows(m: &Modulation) -> Vec<f32> {
	[&m.target[..], &m.prefix, &m.out_scale].concat()
}

#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn mod_from(v: &[f32], d: usize) -> Modulation {
	Modulation {
		target: v[..4 * d].to_vec(),
		prefix: v[4 * d..8 * d].to_vec(),
		out_scale: v[8 * d..9 * d].to_vec(),
	}
}

#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
struct Meta {
	prompt: String,
	size: usize,
	steps: usize,
}

#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn read_meta(r: &Path) -> Result<Meta, String> {
	let p = r.join("meta.txt");
	let t = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
	let get = |k: &str| {
		t.lines()
			.find_map(|l| l.strip_prefix(&format!("{k} = ")))
			.map(str::to_string)
			.ok_or(format!("{}: no {k}", p.display()))
	};
	let num = |k: &str| -> Result<u64, String> {
		get(k)?
			.parse()
			.map_err(|_| format!("{}: bad {k}", p.display()))
	};
	Ok(Meta {
		prompt: get("prompt")?,
		size: num("size")? as usize,
		steps: num("steps")? as usize,
	})
}

fn record(a: &[String]) -> Result<(), String> {
	let r = PathBuf::from(a.get(1).ok_or("record REF QWEN_IMAGE_DIR")?);
	let dir = PathBuf::from(a.get(2).ok_or("record REF QWEN_IMAGE_DIR")?);
	let size: usize = flag(a, "--size")
		.and_then(|s| s.parse().ok())
		.unwrap_or(256);
	let seed: u64 = flag(a, "--seed").and_then(|s| s.parse().ok()).unwrap_or(42);
	let prompt = flag(a, "--prompt").unwrap_or(PROMPT.to_string());
	std::fs::create_dir_all(&r).map_err(|e| e.to_string())?;
	let cfg = Config::load(&dir)?;
	let d = cfg.dit.dim();
	let t = Instant::now();
	let te = TextEncoder::open(&dir, &cfg.te)?;
	let enc = te.encode(&prompt, |_, _| {})?;
	eprintln!(
		"text encoder {:.1} s ({} tokens, {} kept)",
		t.elapsed().as_secs_f64(),
		enc.ids.len(),
		enc.ids.len() - enc.drop
	);
	wf32(&r.join("te.f32"), &enc.hidden)?;
	let dit = Dit::open(&dir, &cfg.dit)?;
	let (h, w) = (size / 16, size / 16);
	let lay = layout(&enc.image_pad, &[], (h, w))?;
	let txt = dit.prefix_rows(&enc.hidden, &lay, &[])?;
	wf32(&r.join("prefix.f32"), &txt)?;
	let rope = Rope::new(&cfg.dit, &lay.ids);
	let sched = Schedule::new(&cfg.sched, cfg.sample_sigmas.as_deref(), 8, h * w);
	let mut x = imagegen::qimage::pipeline::noise(seed, cfg.dit.in_ch, h, w);
	let mut pre = Prefix::new(&lay);
	let mut t_opt = Some(txt);
	let n = sched.steps();
	for i in 0..n {
		let t = Instant::now();
		let (m, _, _) = dit.modulation(sched.t(i, cfg.sched.train_steps))?;
		wf32(&r.join(format!("mod{i}.f32")), &mod_rows(&m))?;
		wf32(&r.join(format!("x{i}.f32")), &x)?;
		let mut err = Ok(());
		let v = dit.forward(&x, &mut t_opt, &mut pre, &rope, &m, |l, _, xs| {
			if (i == 0 || i == n - 1) && err.is_ok() {
				err = wf16(&r.join(format!("blk{i}_{l}.f16")), xs);
			}
		})?;
		err?;
		wf32(&r.join(format!("v{i}.f32")), &v)?;
		sched.step(i, &mut x, &v, &[]);
		eprintln!("step {i}: {:.1} s", t.elapsed().as_secs_f64());
	}
	wf32(&r.join("latents.f32"), &x)?;
	let img = Vae::open(&dir, &cfg.vae)?.decode(&x, h, w, |_, _| {})?;
	imgio::save_png_rgba(
		&r.join("image.png").to_string_lossy(),
		img.w,
		img.h,
		&to_rgba8(&img),
	)?;
	std::fs::write(
		r.join("meta.txt"),
		format!(
			"checkpoint = {}\nprompt = {prompt}\nsize = {size}\nseed = {seed}\nsteps = {n}\ntokens = {}\nkept = {}\nprefix = {}\ndim = {d}\n",
			dir.display(),
			enc.ids.len(),
			enc.ids.len() - enc.drop,
			lay.prefix
		),
	)
	.map_err(|e| e.to_string())?;
	eprintln!(
		"recorded {} in {:.0} s",
		r.display(),
		t.elapsed().as_secs_f64()
	);
	Ok(())
}

#[cfg(not(feature = "vulkan"))]
fn check(_: &[String]) -> Result<(), String> {
	Err("check needs the feature vulkan".into())
}

#[cfg(feature = "vulkan")]
fn check(a: &[String]) -> Result<(), String> {
	let r = PathBuf::from(a.get(1).ok_or("check REF MODEL")?);
	let model = PathBuf::from(a.get(2).ok_or("check REF MODEL")?);
	let free = a.iter().any(|x| x == "--free");
	let meta = read_meta(&r)?;
	card(&r, &model, &meta, free)
}

/// [`check`] of an `image.card`.
#[cfg(feature = "vulkan")]
fn card(r: &Path, model: &Path, meta: &Meta, free: bool) -> Result<(), String> {
	use imagegen::config::CardCfg;
	use imagegen::qimage::carddit::Mods;
	use imagegen::qimage::cardvae::CardVae;
	use imagegen::qimage::pipeline::OnCard;
	let rd = |n: &str| rf32(&r.join(n));
	let c = CardCfg::parse(model)?;
	let dir = c.checkpoint.clone();
	let cfg = Config::load(&dir)?;
	let te = TextEncoder::open(&dir, &cfg.te)?;
	let t = Instant::now();
	let mut m = OnCard::load(&c, &cfg, &te, |_, _, _| {})?;
	println!(
		"load: {:.1} s, {:?} text encoder, {:?} transformer",
		t.elapsed().as_secs_f64(),
		m.te.layers.fmt,
		m.dit.layers.fmt
	);
	for again in ["", ", again"] {
		let t = Instant::now();
		let e = te.encode_by(&meta.prompt, None, |ids| m.te.encode_ids(&te, ids, None))?;
		println!(
			"text encoder: rel. error {:.3e} ({:.2} s{again})",
			rel(&e.hidden, &rd("te.f32")?),
			t.elapsed().as_secs_f64()
		);
	}
	let hidden = rd("te.f32")?;
	let (h, w) = (meta.size / 16, meta.size / 16);
	let lay = layout(&vec![false; hidden.len() / cfg.dit.ctx_dim], &[], (h, w))?;
	let rope = Rope::new(&cfg.dit, &lay.ids);
	let sched = Schedule::new(&cfg.sched, cfg.sample_sigmas.as_deref(), 8, h * w);
	let n = meta.steps;
	let ts: Vec<f32> = (0..n).map(|i| sched.t(i, cfg.sched.train_steps)).collect();
	let d = &mut m.dit;
	let mods: Vec<Modulation> = (0..n)
		.map(|i| Ok(mod_from(&rd(&format!("mod{i}.f32"))?, cfg.dit.dim())))
		.collect::<Result<_, String>>()?;
	d.begin(&lay, &rope, Mods::Times(&ts))?;
	let mut worst = 0f64;
	for (i, m) in mods.iter().enumerate() {
		worst = worst.max(rel(&mod_rows(&d.modulation(i)?), &mod_rows(m)));
	}
	println!("modulation: rel. error {worst:.3e}");
	d.embed(&hidden, &lay, &[])?;
	let want = rd("prefix.f32")?;
	println!(
		"prefix rows: rel. error {:.3e}",
		rel(&d.rows(lay.prefix)?, &want)
	);
	d.begin(&lay, &rope, Mods::Given(&mods))?;
	d.set_rows(&want)?;
	let layers = cfg.dit.layers;
	let t = Instant::now();
	d.prefix_blocks(0..layers, None)?;
	let t_pre = t.elapsed().as_secs_f64();
	for i in [0, n - 1] {
		let x = rd(&format!("x{i}.f32"))?;
		let mut s = String::new();
		for l in 0..layers {
			d.limit = Some(l + 1);
			let want = rf16(&r.join(format!("blk{i}_{l}.f16")))?;
			s += &format!(" {:.1e}", rel(&d.residual(i, &x)?, &want));
		}
		d.limit = None;
		println!("step {i} blocks:{s}");
	}
	let t = Instant::now();
	for i in 0..n {
		let v = d.velocity(i, &rd(&format!("x{i}.f32"))?)?;
		let e = rel(&v, &rd(&format!("v{i}.f32"))?);
		println!("step {i} velocity: rel. error {e:.3e}");
	}
	println!(
		"transformer: prefix {t_pre:.2} s, {:.3} s per step",
		t.elapsed().as_secs_f64() / n as f64
	);
	let want_img = imgio::load_rgba(&r.join("image.png").to_string_lossy())?.2;
	let vae = Vae::open(&dir, &cfg.vae)?;
	let cv = CardVae::new(m.card.clone())?;
	let t = Instant::now();
	let img = cv.decode(&vae, &rd("latents.f32")?, h, w)?;
	println!(
		"vae decoder: PSNR {:.1} dB vs the reference on its latents ({:.2} s)",
		psnr(&to_rgba8(&img), &want_img),
		t.elapsed().as_secs_f64()
	);
	let px = imagegen::qimage::vae::Map {
		h: meta.size,
		w: meta.size,
		c: 4,
		d: want_img.iter().map(|&b| b as f32 / 127.5 - 1.0).collect(),
	};
	let want = vae.encode(&px, |_, _| {})?;
	println!(
		"vae encoder: rel. error {:.3e} vs the cores'",
		rel(&cv.encode(&vae, &px)?, &want)
	);
	if free {
		let d = &mut m.dit;
		let e = te.encode_by(&meta.prompt, None, |ids| m.te.encode_ids(&te, ids, None))?;
		let mut x = rd("x0.f32")?;
		d.begin(&lay, &rope, Mods::Times(&ts))?;
		d.prefix(&e.hidden, &lay, &[])?;
		for i in 0..n {
			let v = d.velocity(i, &x)?;
			sched.step(i, &mut x, &v, &[]);
		}
		d.end();
		let img = cv.decode(&vae, &x, h, w)?;
		println!(
			"free-running: latents rel. error {:.3e}, image PSNR {:.1} dB vs the reference",
			rel(&x, &rd("latents.f32")?),
			psnr(&to_rgba8(&img), &want_img)
		);
	}
	Ok(())
}

fn main() {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let r = match a.first().map(String::as_str) {
		Some("record") => record(&a),
		Some("check") => check(&a),
		_ => Err("usage: qimage_stageref record REF QWEN_IMAGE_DIR [--size N] [--seed N] [--prompt P] | check REF MODEL [--free]".into()),
	};
	if let Err(e) = r {
		eprintln!("qimage_stageref: {e}");
		std::process::exit(1);
	}
}
