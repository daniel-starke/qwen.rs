//! `h3bench`: MiniMax-H3-Image's transformer on the card against another set's.
//!
//! ```text
//! h3bench IMAGE.card record DIR=SIDE[,IMAGE.png] ...   a job's text rows and image rows, and the
//!                                                      velocities, of every step (of the f16 weights)
//! h3bench IMAGE.card check DIR ...                     the velocities' errors, fed the same rows
//! h3bench IMAGE.card vae IMAGE.png [REF]               the VAE encoder's and decoder's times; REF: a file
//!                                                      for the results if it is not there, else theirs
//! ```
//!
//! With `QWEN_CARD_SHARES=1` the time by kernel.

#[cfg(feature = "vulkan")]
mod run {
	use imagegen::config::CardCfg;
	use imagegen::h3::carddit::CardDit;
	use imagegen::h3::config::{Config, REF_T};
	use imagegen::h3::dit::Rope;
	use imagegen::h3::layout::{self, Layout};
	use imagegen::h3::pipeline::{reference_pixels, OnCard, Reference};
	use imagegen::h3::vae::Vae;
	use imagegen::rng::TorchGen;
	use std::path::{Path, PathBuf};
	use std::time::Instant;

	const PROMPT: &str = "A baker in a flour-dusted apron holds a round loaf in front of a brick \
		oven; behind him a slate board reads \"Fresh bread, 7 to 12\". Warm light, shallow focus.";
	const EDIT: &str = "Turn <Picture 1> into a rainy evening scene with wet reflections, the \
		shop's sign lit in red.";

	fn save(p: &Path, v: &[f32]) -> Result<(), String> {
		let b: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
		std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()))
	}

	fn load(p: &Path) -> Result<Vec<f32>, String> {
		let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
		Ok(b.chunks_exact(4)
			.map(|b| f32::from_le_bytes(b.try_into().unwrap()))
			.collect())
	}

	fn off(got: &[f32], want: &[f32]) -> f64 {
		assert_eq!(got.len(), want.len(), "sizes");
		let (mut d, mut s) = (0f64, 0f64);
		for (a, b) in got.iter().zip(want) {
			d += (*a as f64 - *b as f64).powi(2);
			s += (*b as f64).powi(2);
		}
		(d / s).sqrt()
	}

	fn record(m: &mut OnCard, cfg: &Config, dir: &Path, job: &str) -> Result<(), String> {
		let te = imagegen::te::TextEncoder::open(dir, &cfg.te)?;
		let (to, rest) = job.split_once('=').ok_or("DIR=SIDE[,IMAGE]")?;
		let (side, image) = rest.split_once(',').unwrap_or((rest, ""));
		let l = side.parse::<usize>().map_err(|e| e.to_string())? / 16;
		let to = PathBuf::from(to);
		std::fs::create_dir_all(&to).map_err(|e| e.to_string())?;
		let mut gen = TorchGen::new(7);
		let (mut vis, mut lats) = (None, Vec::new());
		if !image.is_empty() {
			let r = Reference::new(&imagegen::ImageSrc::Path(image.into()))?;
			let vae = Vae::open(dir, &cfg.vae)?;
			lats.push(m.reference(&vae, cfg, &r, &mut gen)?);
			vis = Some(m.vision_rows(dir, &te, &[r.vision])?);
		}
		let pads: Vec<usize> = (vis.iter())
			.flat_map(|v| v.grids.iter().map(|&(r, c)| r * c))
			.collect();
		let prompt = if image.is_empty() { PROMPT } else { EDIT };
		let (ids, tags) = imagegen::h3::te::presentation(&te.tok, prompt, &pads)?;
		let hidden = m.encode(&te, &ids, vis.as_ref())?;
		let c = &cfg.dit;
		let shapes: Vec<_> = lats.iter().map(|r| (r.1, r.2)).collect();
		let lay = layout::build(c, &tags, &shapes, (l, l));
		let target = layout::patchify(&gen.randn(c.in_ch * l * l), c.in_ch, l, l, c.patch);
		let mut rows = Vec::new();
		for (lat, h, w) in &lats {
			let n = gen.randn(lat.len());
			let x: Vec<f32> = (lat.iter().zip(&n))
				.map(|(x, e)| REF_T * x + (1.0 - REF_T) * e)
				.collect();
			rows.extend(layout::patchify(&x, c.in_ch, *h, *w, c.patch));
		}
		let r0 = rows.len();
		rows.extend(target);
		let mut meta = format!("{l}\n");
		for (h, w) in &shapes {
			meta += &format!("{h} {w}\n");
		}
		std::fs::write(to.join("job.txt"), meta).map_err(|e| e.to_string())?;
		std::fs::write(to.join("tags"), &tags).map_err(|e| e.to_string())?;
		save(&to.join("te"), &hidden)?;
		let (ts, sg) = cfg.schedule();
		m.dit.begin(&lay, &Rope::new(c, &lay.pos))?;
		m.dit.text(&hidden)?;
		for (i, &t) in ts.iter().enumerate() {
			let at = Instant::now();
			let v = m.dit.velocity(i, t, &rows)?;
			println!("{job} step {i}: {:.2} s", at.elapsed().as_secs_f64());
			save(&to.join(format!("x{i}")), &rows)?;
			save(&to.join(format!("v{i}")), &v)?;
			let dt = sg[i] - sg[i + 1];
			rows[r0..]
				.iter_mut()
				.zip(&v)
				.for_each(|(x, v)| *x += dt * v);
		}
		m.dit.end();
		Ok(())
	}

	fn job(dir: &Path, cfg: &Config) -> Result<Layout, String> {
		let meta = std::fs::read_to_string(dir.join("job.txt")).map_err(|e| e.to_string())?;
		let n: Vec<Vec<usize>> = meta
			.lines()
			.map(|l| l.split(' ').filter_map(|v| v.parse().ok()).collect())
			.collect();
		let refs: Vec<_> = n[1..].iter().map(|v| (v[0], v[1])).collect();
		let tags = std::fs::read(dir.join("tags")).map_err(|e| e.to_string())?;
		Ok(layout::build(&cfg.dit, &tags, &refs, (n[0][0], n[0][0])))
	}

	fn check(d: &mut CardDit, cfg: &Config, dir: &Path) -> Result<(), String> {
		let lay = job(dir, cfg)?;
		let (ts, _) = cfg.schedule();
		d.begin(&lay, &Rope::new(&cfg.dit, &lay.pos))?;
		d.text(&load(&dir.join("te"))?)?;
		d.layers.shares();
		let (mut e, mut s, mut j) = (Vec::new(), Vec::new(), 0.0);
		for (i, &t) in ts.iter().enumerate() {
			let x = load(&dir.join(format!("x{i}")))?;
			let want = load(&dir.join(format!("v{i}")))?;
			let (e0, at) = (quant::energy::now(), Instant::now());
			let v = d.velocity(i, t, &x)?;
			s.push(at.elapsed().as_secs_f64());
			j += quant::energy::now().since(&e0).gpu.unwrap_or(0.0);
			e.push(off(&v, &want));
		}
		let list = |v: &[f64], f: fn(f64) -> String| -> String {
			v.iter().map(|v| f(*v)).collect::<Vec<_>>().join(" ")
		};
		println!("{} ({} rows)", dir.display(), lay.len());
		println!("  off     {}", list(&e, |v| format!("{v:.2e}")));
		println!("  seconds {}, {j:.0} J", list(&s, |v| format!("{v:.3}")));
		let shares = d.layers.shares();
		let all: f64 = shares.iter().map(|s| s.1).sum();
		for (k, t, n) in shares {
			println!(
				"  {k:18} {:7.1} ms {:5.1} %, {:.3} ms each",
				1e3 * t / ts.len() as f64,
				100.0 * t / all,
				1e3 * t / n as f64
			);
		}
		d.end();
		Ok(())
	}

	fn vae(cfg: &Config, dir: &Path, image: &str, to: Option<&String>) -> Result<(), String> {
		let card = offload::card::Card::new(None)?;
		let v = imagegen::h3::cardvae::CardVae::new(&card, &cfg.vae)?;
		let vae = Vae::open(dir, &cfg.vae)?;
		let r = Reference::new(&imagegen::ImageSrc::Path(image.into()))?;
		let (px, h, w) = reference_pixels(cfg, &r);
		let mut out = Vec::new();
		for _ in 0..3 {
			let (e, t) = (quant::energy::now(), Instant::now());
			let (m, lh, lw) = v.encode(&vae, &px, h, w)?;
			let s = t.elapsed().as_secs_f64();
			let e = quant::energy::now().since(&e).gpu.unwrap_or(0.0);
			println!("encoder {w}x{h}: {s:.3} s, {:.0} W", e / s);
			let z = &m[..m.len() / 2];
			let t = Instant::now();
			let (img, _, _) = v.decode(&vae, z, lh, lw)?;
			println!("decoder: {:.3} s", t.elapsed().as_secs_f64());
			out = [m, img].concat();
			let n = out.len();
			if let Some(f) = to.map(PathBuf::from) {
				if !f.exists() {
					save(&f, &out)?;
				}
				let want = load(&f)?;
				let k = 2 * cfg.vae.latent * lh * lw;
				println!(
					"off: moments {:.2e}, image {:.2e}",
					off(&out[..k], &want[..k]),
					off(&out[k..n], &want[k..])
				);
			}
		}
		for (k, t, n) in v.shares() {
			println!("{k:28} {:8.1} ms, {n} times", 1e3 * t / 3.0);
		}
		println!("sum {:.6}", out.iter().map(|v| *v as f64).sum::<f64>());
		Ok(())
	}

	pub fn main() -> Result<(), String> {
		let a: Vec<String> = std::env::args().skip(1).collect();
		let usage = "see the first lines of h3bench.rs";
		let c = CardCfg::parse(a.first().ok_or(usage)?.as_ref())?;
		let cfg = Config::load(&c.checkpoint)?;
		match a.get(1).map(String::as_str) {
			Some("record") => {
				let te = imagegen::te::TextEncoder::open(&c.checkpoint, &cfg.te)?;
				let t = Instant::now();
				let mut m = OnCard::load(&c, &cfg, &te, |s, i, n| {
					if i % 10 == 0 {
						println!("{s} {i}/{n} ({:.0} s)", t.elapsed().as_secs_f64());
					}
				})?;
				for j in &a[2..] {
					record(&mut m, &cfg, &c.checkpoint, j)?;
				}
				Ok(())
			}
			Some("check") => {
				let card = offload::card::Card::new(None)?;
				let (ts, _) = cfg.schedule();
				let dit = c.dit.as_deref();
				let mut d = CardDit::load(&card, &c.checkpoint, dit, &cfg.dit, &ts, |_| {})?;
				for j in &a[2..] {
					check(&mut d, &cfg, j.as_ref())?;
				}
				Ok(())
			}
			Some("vae") => vae(&cfg, &c.checkpoint, a.get(2).ok_or(usage)?, a.get(3)),
			_ => Err(usage.into()),
		}
	}
}

fn main() {
	#[cfg(feature = "vulkan")]
	if let Err(e) = run::main() {
		eprintln!("h3bench: {e}");
		std::process::exit(1);
	}
}
