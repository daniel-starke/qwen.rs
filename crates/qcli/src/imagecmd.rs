//! `qcli IMAGE.card --txt2img PROMPT -o FILE.png [--image FILE]...`: one
//! image (an edit with condition images) without a server, Qwen-Image or
//! MiniMax-H3-Image by the path, on the discrete GPU.

/// Run it; the process exit code.
pub fn main(dir: &str, args: &[String]) -> i32 {
	let mut prompt = None;
	let mut out = None;
	let (mut w, mut h) = (0usize, 0usize);
	let mut images = Vec::new();
	let mut resolution = 1024usize;
	let mut seed = None;
	let mut steps = 0usize;
	let mut noise = None;
	let mut it = args.iter();
	while let Some(a) = it.next() {
		let mut val = |what: &str| -> String {
			it.next().cloned().unwrap_or_else(|| {
				eprintln!("error: {what} needs a value");
				std::process::exit(2)
			})
		};
		match a.as_str() {
			"--txt2img" => prompt = Some(val("--txt2img")),
			"-o" | "--out" => out = Some(val("-o")),
			"--size" => {
				let v = val("--size");
				let p: Vec<usize> = v.split(['x', 'X']).filter_map(|s| s.parse().ok()).collect();
				match p[..] {
					[s] => (w, h) = (s, s),
					[a, b] => (w, h) = (a, b),
					_ => {
						eprintln!("error: --size {v}: want WxH");
						return 2;
					}
				}
			}
			"--seed" => seed = val("--seed").parse().ok(),
			"--steps" => match val("--steps").parse() {
				Ok(n) if n <= imagegen::MAX_STEPS => steps = n,
				_ => {
					eprintln!("error: --steps wants 0..={}", imagegen::MAX_STEPS);
					return 2;
				}
			},
			"--noise" => noise = Some(val("--noise")),
			"--progress" => quant::progress::set_enabled(true),
			"--image" => images.push(std::path::PathBuf::from(val("--image")).into()),
			"--resolution" => match val("--resolution").parse() {
				Ok(r) if r >= 32 => resolution = r,
				_ => {
					eprintln!("error: --resolution wants a pixel count >= 32");
					return 2;
				}
			},
			a => {
				eprintln!("error: unknown option {a} (with --txt2img)");
				return 2;
			}
		}
	}
	let Some(kind) = imagegen::Kind::of(std::path::Path::new(dir)) else {
		eprintln!("error: {dir}: not an image model");
		return 2;
	};
	let info = kind.info();
	if images.len() > info.max_images {
		eprintln!(
			"error: {} takes at most {} --image (got {})",
			info.name,
			info.max_images,
			images.len()
		);
		return 2;
	}
	if steps != 0 && !info.steps {
		eprintln!("error: {} has a fixed step count (no --steps)", info.name);
		return 2;
	}
	let (Some(prompt), Some(out)) = (prompt, out) else {
		eprintln!("error: --txt2img needs a prompt and -o FILE.png");
		return 2;
	};
	let seed = seed.unwrap_or_else(|| {
		std::time::SystemTime::now()
			.duration_since(std::time::UNIX_EPOCH)
			.map_or(0, |d| d.as_nanos() as u64)
			% 1_000_000_007
	});
	let noise = match noise {
		Some(p) => match std::fs::read(&p) {
			Ok(b) => Some(
				b.chunks_exact(4)
					.map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
					.collect(),
			),
			Err(e) => {
				eprintln!("error: {p}: {e}");
				return 1;
			}
		},
		None => None,
	};
	let o = imagegen::Options {
		prompt,
		width: w,
		height: h,
		seed,
		steps,
		noise,
		images,
		resolution,
		cancel: None,
	};
	let t0 = std::time::Instant::now();
	// `--progress`: one bar line instead of a line per stage
	let bar = quant::progress::Stages::start("image");
	let quiet = quant::progress::enabled();
	// from the end of the load on
	let mut began = None;
	let r = imagegen::generate(std::path::Path::new(dir), &o, |stage, i, n| {
		if !stage.starts_with("load") && began.is_none() {
			began = Some((std::time::Instant::now(), quant::energy::now()));
		}
		bar.update(stage, imagegen::steps_done(stage, i), n);
		if quiet || (stage.starts_with("load") && i != n) {
			return;
		}
		let t = quant::progress::fmt_secs(t0.elapsed().as_secs_f64(), 1);
		if n > 0 {
			eprintln!("[image] {stage} {i}/{n} ({t})");
		} else {
			eprintln!("[image] {stage} ({t})");
		}
	});
	drop(bar);
	if let (Ok(_), Some((t, e))) = (&r, &began) {
		let (s, e) = (t.elapsed().as_secs_f64(), quant::energy::now().since(e));
		if let Some(j) = e.total() {
			eprintln!(
				"[eff] {s:.1} s after the load, {:.2} kJ (discrete GPU {:.2}), {:.0} W",
				j / 1e3,
				e.gpu.unwrap_or(0.0) / 1e3,
				j / s
			);
		}
	}
	match r {
		Ok(img) => {
			if let Err(e) = imgio::save_png_rgba(&out, img.width, img.height, &img.rgba) {
				eprintln!("error: {e}");
				return 1;
			}
			eprintln!(
				"[image] {out}: {}x{}, seed {}, text encoder {:.1} s, vae encoder {:.1} s, transformer {:.1} s, vae {:.1} s",
				img.width, img.height, img.seed, img.secs[0], img.secs[1], img.secs[2], img.secs[3]
			);
			0
		}
		Err(e) => {
			eprintln!("error: {e}");
			1
		}
	}
}

/// `qcli QWEN_IMAGE_DIR|H3_DIR --card-build OUT [--card-parts te,dit]`.
pub fn card_build(dir: &str, out: Option<&String>, parts: &str) -> i32 {
	#[cfg(feature = "vulkan")]
	{
		let Some(out) = out else {
			eprintln!("usage: <bf16-checkpoint-dir> --card-build OUT [--card-parts te,dit]");
			return 2;
		};
		if let Err(e) = imagegen::check_parts(parts) {
			eprintln!("error: {e}");
			return 2;
		}
		let t = std::time::Instant::now();
		let say = &mut |s: &str| eprintln!("[{:6.1}] {s}", t.elapsed().as_secs_f64());
		let r = imagegen::build(std::path::Path::new(dir), out.as_ref(), parts, say);
		match r {
			Ok(()) => 0,
			Err(e) => {
				eprintln!("card build: {e}");
				1
			}
		}
	}
	#[cfg(not(feature = "vulkan"))]
	{
		let _ = (dir, out, parts);
		eprintln!("card build: this program was built without the feature `vulkan`");
		1
	}
}
