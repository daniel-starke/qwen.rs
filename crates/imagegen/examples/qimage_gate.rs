//! The image gate: draws the frozen jobs of `crates/imagegen/gate/jobs.txt`.
//!
//! ```text
//! qimage_gate MODEL OUT [--refs DIR] [--only NAME,..] [--steps N] [--seeds N] [--jobs FILE] [--bf16]
//! ```
//!
//! Writes `OUT/NAME.png` per job and `OUT/times.txt`; with `--seeds N` `OUT/NAME-I.png` for N
//! other seeds instead, to judge what one image does not show. `--jobs` draws the jobs of
//! another file of that form. The edits' condition images
//! are those of `DIR`, the reference's images, so that every model edits the same
//! ones; without it those of `OUT`. `--bf16` rounds every matrix' input and result and
//! the residual to bf16, as a program that computes in bf16 does: the float noise that
//! the gate's limit is measured by (an `image.card` without `te` and `dit`).
//! `scripts/gate.py` compares two such directories.

use imagegen::{ImageSrc, Options};
use std::path::PathBuf;

const JOBS: &str = include_str!("../gate/jobs.txt");

fn run() -> Result<(), String> {
	let a: Vec<String> = std::env::args().skip(1).collect();
	let of = |k: &str| {
		let i = a.iter().position(|x| x == k);
		i.and_then(|i| a.get(i + 1))
	};
	let usage = "qimage_gate MODEL OUT [--refs DIR] [--only NAME,..] [--steps N] [--seeds N] \
		[--jobs FILE] [--bf16]";
	let (model, out) = (a.first().ok_or(usage)?, a.get(1).ok_or(usage)?);
	let out = PathBuf::from(out);
	let refs = of("--refs").map_or(out.clone(), PathBuf::from);
	let only: Option<Vec<&str>> = of("--only").map(|v| v.split(',').collect());
	let steps = of("--steps").map_or(Ok(0), |v| v.parse().map_err(|_| usage))?;
	let seeds = of("--seeds").map_or(Ok(0u64), |v| v.parse().map_err(|_| usage))?;
	let jobs = match of("--jobs") {
		Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?,
		None => JOBS.into(),
	};
	std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
	let m = imagegen::ImageModel::load(model.as_ref(), |_, _, _| {})?;
	let h3 = m.kind() == imagegen::Kind::H3;
	if h3 {
		// the jobs' own sizes, not MiniMax-H3-Image's 4 MP floor
		imagegen::h3::pipeline::MIN_AREA_OVERRIDE.store(1024, std::sync::atomic::Ordering::Relaxed);
	}
	#[cfg(feature = "vulkan")]
	if a.iter().any(|x| x == "--bf16") {
		m.round_to_bf16()?;
	}
	let mut times = String::new();
	let lines = jobs
		.lines()
		.filter(|l| !l.starts_with('#') && !l.is_empty());
	for (i, l) in lines.enumerate() {
		let f: Vec<&str> = l.splitn(5, '|').map(str::trim).collect();
		let [name, size, images, _, prompt] = f[..] else {
			return Err(format!("jobs.txt: {l}"));
		};
		if only.as_ref().is_some_and(|o| !o.contains(&name)) {
			continue;
		}
		let (w, h) = size.split_once('x').ok_or("size")?;
		let side = |v: &str| v.parse::<usize>().map_err(|e| e.to_string());
		let names: Vec<&str> = images
			.split(',')
			.map(str::trim)
			.filter(|n| !n.is_empty())
			.collect();
		let (mut w, mut h) = (side(w)?, side(h)?);
		if h3 && w == 0 {
			// an edit at the size of its last condition image
			let last = names.last().ok_or("an edit without images")?;
			let (lw, lh, _) =
				imgio::load_rgba(&refs.join(format!("{last}.png")).to_string_lossy())?;
			(w, h) = (lw, lh);
		}
		for k in 0..seeds.max(1) {
			let (seed, file) = match seeds {
				0 => (5000 + i as u64, name.to_string()),
				_ => (6000 + 100 * i as u64 + k, format!("{name}-{k}")),
			};
			let o = Options {
				prompt: prompt.into(),
				width: w,
				height: h,
				seed,
				steps,
				images: names
					.iter()
					.map(|n| ImageSrc::Path(refs.join(format!("{n}.png"))))
					.collect(),
				..Options::default()
			};
			let r = m.generate(&o, |_, _, _| {})?;
			let p = out.join(format!("{file}.png"));
			imgio::save_png_rgba(&p.to_string_lossy(), r.width, r.height, &r.rgba)?;
			let s = r.secs;
			let t = format!(
				"{file} {}x{} text {:.2} vae-encoder {:.2} transformer {:.2} vae {:.2}",
				r.width, r.height, s[0], s[1], s[2], s[3]
			);
			println!("{t}");
			times += &(t + "\n");
		}
	}
	std::fs::write(out.join("times.txt"), times).map_err(|e| e.to_string())
}

fn main() {
	if let Err(e) = run() {
		eprintln!("qimage_gate: {e}");
		std::process::exit(1);
	}
}
