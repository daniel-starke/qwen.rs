//! MiniMax-H3-Image per-layer gates: every layer against
//! `scripts/h3refdump.py`'s f32 dumps, each layer fed the reference's own
//! input so an error is that layer's. Needs `QWEN_TEST_H3_MODEL` (the
//! checkpoint directory) and `QWEN_TEST_H3_REF` (a dump directory); skipped
//! without them. `QWEN_TEST_H3_BLOCKS=0,24,49` limits the transformer blocks
//! checked (default: every block of step 0 the dump holds),
//! `QWEN_TEST_H3_TILE_BLOCKS` the VAE decoder's. An edit dump (`--image`)
//! adds the references' gates: resize, vision tower, VAE encoder, posterior
//! sample and noise. Run with `--release --test-threads 1 --nocapture`.

use imagegen::h3::config::Config;
use imagegen::h3::dit::{Dit, Rope};
use imagegen::h3::layout;
use imagegen::h3::pipeline::{reference_pixels, sample_latents, Reference};
use imagegen::h3::vae::{to_chw, Map, Vae};
use imagegen::refdump::{rel_err, Dumps};
use imagegen::rng::TorchGen;
use imagegen::te::TextEncoder;
use std::path::PathBuf;

const TOL: f64 = 1e-3;

fn env() -> Option<(PathBuf, Dumps, Config)> {
	let m = PathBuf::from(std::env::var_os("QWEN_TEST_H3_MODEL")?);
	let d = Dumps::open(&PathBuf::from(std::env::var_os("QWEN_TEST_H3_REF")?)).unwrap();
	let c = Config::load(&m).unwrap();
	Some((m, d, c))
}

fn check(what: &str, got: &[f32], want: &[f32]) -> f64 {
	let (r, mx) = rel_err(got, want);
	println!("{what:<28} rel {r:.2e}  max abs {mx:.2e}");
	r
}

fn list(var: &str) -> Option<Vec<usize>> {
	std::env::var(var)
		.ok()
		.map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
}

fn ids(d: &Dumps, name: &str) -> Vec<u32> {
	d.get(name).unwrap().iter().map(|&v| v as u32).collect()
}

fn tags(d: &Dumps, name: &str) -> Vec<u8> {
	d.get(name).unwrap().iter().map(|&v| v as u8).collect()
}

/// The references of an edit dump, prepared as the pipeline prepares them.
fn references(d: &Dumps) -> Vec<Reference> {
	let Some(list) = d.manifest.get("images") else {
		return Vec::new();
	};
	list.arr()
		.iter()
		.map(|i| {
			let f = i.get("file").and_then(|f| f.str()).unwrap();
			Reference::new(&imagegen::ImageSrc::Path(PathBuf::from(f))).unwrap()
		})
		.collect()
}

/// The vision tower's rows of the dump's references (`None` without).
fn vision(m: &std::path::Path, d: &Dumps, te: &TextEncoder) -> Option<imagegen::te::VisionRows> {
	let refs = references(d);
	if refs.is_empty() {
		return None;
	}
	let conds: Vec<_> = refs.into_iter().map(|r| r.vision).collect();
	Some(imagegen::cond::vision_rows(m, &te.ck, &conds).unwrap())
}

/// The dump's layout, as the Rust side builds it.
fn layout_of(d: &Dumps, c: &Config) -> layout::Layout {
	let h = d.num("height").unwrap() as usize / 16;
	let w = d.num("width").unwrap() as usize / 16;
	let mut refs = Vec::new();
	let mut i = 0;
	while let Some(s) = d.shape(&format!("ref{i}_latents")) {
		refs.push((s[1], s[2]));
		i += 1;
	}
	layout::build(&c.dit, &tags(d, "te_token_tags"), &refs, (h, w))
}

#[test]
fn text_encoder_layers() {
	let Some((m, d, c)) = env() else { return };
	let te = TextEncoder::open(&m, &c.te).unwrap();
	let prompt = d.str("prompt").unwrap().to_string();
	let mut worst = 0f64;
	let vis = vision(&m, &d, &te);
	if let Some(v) = &vis {
		worst = worst.max(check(
			"vision embeds",
			&v.embeds,
			&d.get("vis_embeds").unwrap(),
		));
		for (j, f) in v.deep.iter().enumerate() {
			worst = worst.max(check(
				&format!("vision deepstack {j}"),
				f,
				&d.get(&format!("vis_deep{j}")).unwrap(),
			));
		}
	}
	let pads: Vec<usize> = vis
		.as_ref()
		.map_or_else(Vec::new, |v| v.grids.iter().map(|&(r, c)| r * c).collect());
	let (got, tg) = imagegen::h3::te::presentation(&te.tok, &prompt, &pads).unwrap();
	assert_eq!(got, ids(&d, "te_input_ids"), "token ids");
	assert_eq!(tg, tags(&d, "te_token_tags"), "token tags");
	let out = te
		.encode_ids(&got, vis.as_ref(), &mut |l, x| {
			if d.shape(&format!("te_layer{l}")).is_some() {
				worst = worst.max(check(
					&format!("te layer {l}"),
					x,
					&d.get(&format!("te_layer{l}")).unwrap(),
				));
			}
		})
		.unwrap();
	worst = worst.max(check("te out", &out, &d.get("te_out").unwrap()));
	assert!(worst < TOL, "text encoder rel. error {worst:.2e}");
}

#[test]
fn layout_and_schedule() {
	let Some((_, d, c)) = env() else { return };
	let l = layout_of(&d, &c);
	let pos: Vec<f32> = l.pos.iter().flatten().copied().collect();
	assert!(check("position ids", &pos, &d.get("dit_position_ids").unwrap()) == 0.0);
	let tg: Vec<f32> = l.tags.iter().map(|&t| t as f32).collect();
	assert_eq!(tg, d.get("dit_token_tags").unwrap(), "row tags");
	let (ts, sg) = c.schedule();
	assert_eq!(ts, d.get("sched_timesteps").unwrap(), "timesteps");
	assert_eq!(sg, d.get("sched_sigmas").unwrap(), "sigmas");
	// the generator's draws in the pipeline's order: the references'
	// posterior samples, the target's noise (randn((1, 24, 1, h, w)),
	// channel-major), the references' noise
	let (h, w) = (
		d.num("height").unwrap() as usize / 16,
		d.num("width").unwrap() as usize / 16,
	);
	let mut g = TorchGen::new(d.num("seed").unwrap() as u64);
	let mut lat = Vec::new();
	let mut i = 0;
	while let Some(s) = d.shape(&format!("ref{i}_moments")) {
		let m = d.get(&format!("ref{i}_moments")).unwrap();
		let (l, lh, lw) = sample_latents(&c, &m, s[1], s[2], &mut g);
		assert!(
			check(
				&format!("ref{i} latents"),
				&l,
				&d.get(&format!("ref{i}_latents")).unwrap()
			) < 1e-6
		);
		lat.push((l, lh, lw));
		i += 1;
	}
	let n = g.randn(c.dit.in_ch * h * w);
	let rows = layout::patchify(&n, c.dit.in_ch, h, w, c.dit.patch);
	assert!(check("noise", &rows, &d.get("noise").unwrap()) < 1e-6);
	if !lat.is_empty() {
		let mut r = Vec::new();
		for (l, lh, lw) in &lat {
			let e = g.randn(l.len());
			let t = imagegen::h3::config::REF_T;
			let x: Vec<f32> = l
				.iter()
				.zip(&e)
				.map(|(&a, &b)| t * a + (1.0 - t) * b)
				.collect();
			r.extend(layout::patchify(&x, c.dit.in_ch, *lh, *lw, c.dit.patch));
		}
		assert!(check("reference rows", &r, &d.get("dit_ref_rows").unwrap()) < 1e-6);
	}
}

#[test]
fn vae_encoder() {
	let Some((m, d, c)) = env() else { return };
	let refs = references(&d);
	if refs.is_empty() {
		return;
	}
	let vae = Vae::open(&m, &c.vae).unwrap();
	let mut worst = 0f64;
	for (i, r) in refs.iter().enumerate() {
		// the resized pixels, bytes [3][h][w]
		let (w, h, px) = (r.vae.0, r.vae.1, &r.vae.2);
		let want = d.get(&format!("ref{i}_rgb")).unwrap();
		let s = d.shape(&format!("ref{i}_rgb")).unwrap();
		let mut got = vec![0f32; want.len()];
		for ch in 0..3 {
			for y in 0..s[1] {
				for x in 0..s[2] {
					got[(ch * s[1] + y) * s[2] + x] = px[(y * w + x) * 3 + ch] as f32;
				}
			}
		}
		assert_eq!((h / 16 * 16, w / 16 * 16), (s[1], s[2]), "reference size");
		worst = worst.max(check(&format!("ref{i} pixels"), &got, &want));
		let (chw, ph, pw) = reference_pixels(&c, r);
		let (mo, _, _) = vae
			.encode_moments(&chw, ph, pw, |name, map| {
				if let Ok(want) = d.get(&format!("ref{i}_venc_{name}")) {
					worst = worst.max(check(&format!("ref{i} venc {name}"), &to_chw(map), &want));
				}
			})
			.unwrap();
		worst = worst.max(check(
			&format!("ref{i} moments"),
			&mo,
			&d.get(&format!("ref{i}_moments")).unwrap(),
		));
	}
	assert!(worst < TOL, "rel. error {worst:.2e}");
}

#[test]
fn transformer_text_and_embeddings() {
	let Some((m, d, c)) = env() else { return };
	let dit = Dit::open(&m, &c.dit).unwrap();
	let te = d.get("te_out").unwrap();
	let mut worst = 0f64;
	let txt = dit
		.text_rows(&te, |j, x| {
			let n = if j == usize::MAX {
				"dit_ctx".to_string()
			} else {
				format!("dit_refiner{j}")
			};
			worst = worst.max(check(&n, x, &d.get(&n).unwrap()));
		})
		.unwrap();
	worst = worst.max(check("dit_txt", &txt, &d.get("dit_txt").unwrap()));

	let l = layout_of(&d, &c);
	let (ts, _) = c.schedule();
	for (i, &t) in ts.iter().enumerate() {
		let (u, _) = l.row_timesteps(t);
		let e = dit.temb(&u).unwrap();
		worst = worst.max(check(
			&format!("temb step {i}"),
			&e,
			&d.get(&format!("dit_temb{i}")).unwrap(),
		));
	}
	let rope = Rope::new(&c.dit, &l.pos);
	let (cos, sin) = (
		d.get("dit_rope_cos").unwrap(),
		d.get("dit_rope_sin").unwrap(),
	);
	// the reference holds both halves of every head's rotary channels
	let full = |v: &[f32]| -> Vec<f32> {
		v.chunks(rope.half)
			.flat_map(|r| r.iter().chain(r.iter()).copied())
			.collect()
	};
	worst = worst.max(check("rope cos", &full(&rope.cos), &cos));
	worst = worst.max(check("rope sin", &full(&rope.sin), &sin));
	assert!(worst < TOL, "rel. error {worst:.2e}");
}

#[test]
fn transformer_blocks() {
	let Some((m, d, c)) = env() else { return };
	let dit = Dit::open(&m, &c.dit).unwrap();
	let l = layout_of(&d, &c);
	let rope = Rope::new(&c.dit, &l.pos);
	let (ts, _) = c.schedule();
	let mut worst = 0f64;
	for step in [0, ts.len() - 1] {
		let (u, tidx) = l.row_timesteps(ts[step]);
		let temb = dit.temb(&u).unwrap();
		let idx = Dit::entries(&l, &tidx);
		let blocks = list("QWEN_TEST_H3_BLOCKS").unwrap_or_else(|| (0..c.dit.layers).collect());
		for &b in &blocks {
			let want = format!("dit_s{step}_block{b}");
			let input = if b == 0 {
				if step != 0 {
					continue; // block 0's input is dumped for step 0 only
				}
				"dit_x_in".to_string()
			} else {
				format!("dit_s{step}_block{}", b - 1)
			};
			if d.shape(&want).is_none() || d.shape(&input).is_none() {
				continue;
			}
			let table = dit.adaln(b, &temb).unwrap();
			if let Some(s) = d.shape(&format!("dit_s{step}_adaln{b}")) {
				// [entries][6][hidden], the reference's own row order
				assert_eq!(s.iter().product::<usize>(), table.len());
				worst = worst.max(check(
					&format!("adaln s{step} b{b}"),
					&table,
					&d.get(&format!("dit_s{step}_adaln{b}")).unwrap(),
				));
			}
			let w = dit.load_block(&format!("transformer_blocks.{b}.")).unwrap();
			let mut x = d.get(&input).unwrap();
			let t0 = std::time::Instant::now();
			dit.block(&w, &mut x, &table, &idx, &rope);
			let r = check(
				&format!("block s{step} b{b} ({:.1} s)", t0.elapsed().as_secs_f64()),
				&x,
				&d.get(&want).unwrap(),
			);
			worst = worst.max(r);
		}
	}
	assert!(worst < TOL, "rel. error {worst:.2e}");
}

#[test]
fn transformer_output_heads() {
	let Some((m, d, c)) = env() else { return };
	let dit = Dit::open(&m, &c.dit).unwrap();
	let l = layout_of(&d, &c);
	let (ts, _) = c.schedule();
	let last = c.dit.layers - 1;
	let dd = c.dit.hidden;
	let mut worst = 0f64;
	for step in [0, ts.len() - 1] {
		let Ok(x) = d.get(&format!("dit_s{step}_block{last}")) else {
			continue;
		};
		let (u, tidx) = l.row_timesteps(ts[step]);
		let temb = dit.temb(&u).unwrap();
		let v = dit
			.out(&x[l.image0() * dd..], &temb, &tidx[l.image0()..], step)
			.unwrap();
		let n = l.target * c.dit.patch_dim();
		worst = worst.max(check(
			&format!("velocity step {step}"),
			&v[v.len() - n..],
			&d.get(&format!("dit_v{step}")).unwrap(),
		));
	}
	assert!(worst < TOL, "rel. error {worst:.2e}");
}

#[test]
fn vae_decoder_tile0() {
	let Some((m, d, c)) = env() else { return };
	let vae = Vae::open(&m, &c.vae).unwrap();
	let z = d.get("vae_z").unwrap();
	let (lh, lw) = (
		d.num("height").unwrap() as usize / 16,
		d.num("width").unwrap() as usize / 16,
	);
	let (_, th, _) = imagegen::h3::vae::split_tiles(lh * 16, 256, 64, 16);
	let (_, tw, _) = imagegen::h3::vae::split_tiles(lw * 16, 256, 64, 16);
	let (th, tw) = (th / 16, tw / 16);
	let mut t = Map {
		h: th,
		w: tw,
		c: c.vae.latent,
		d: vec![0f32; th * tw * c.vae.latent],
	};
	for y in 0..th {
		for x in 0..tw {
			for ch in 0..c.vae.latent {
				t.d[(y * tw + x) * c.vae.latent + ch] = z[(ch * lh + y) * lw + x];
			}
		}
	}
	let mut worst = 0f64;
	let only = list("QWEN_TEST_H3_TILE_BLOCKS");
	vae.decode_tile(&t, &mut |name, x| {
		let want = format!("vae_tile0_{name}");
		let keep = match (&only, name.strip_prefix("block")) {
			(Some(o), Some(b)) => o.contains(&b.parse().unwrap()),
			_ => true,
		};
		if keep {
			if let Ok(w) = d.get(&want) {
				if w.len() >= x.len() {
					worst = worst.max(check(&want, x, &w[..x.len()]));
				}
			}
		}
	})
	.unwrap();
	assert!(worst < TOL, "rel. error {worst:.2e}");
}

/// PSNR of two 8-bit images.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn psnr(a: &[u8], b: &[u8]) -> f64 {
	let mse = a
		.iter()
		.zip(b)
		.map(|(&x, &y)| (x as f64 - y as f64).powi(2))
		.sum::<f64>()
		/ a.len() as f64;
	10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10()
}

/// The card backend (`QWEN_TEST_H3_CARD` = its `image.card`; without `te` / `dit` the
/// checkpoint's weights as f16) against the f32 dumps: the text encoder, the text rows,
/// the blocks `QWEN_TEST_H3_BLOCKS` (default 0, 24, 49) of step 0 each fed the
/// reference's input, every step's velocity fed the reference's latents, the
/// free-running latents, and the VAE decoder on the reference's latents and on the
/// free-running ones.
#[cfg(feature = "vulkan")]
#[test]
fn card() {
	use imagegen::h3::pipeline::OnCard;
	let Some((m, d, c)) = env() else { return };
	let Some(cp) = std::env::var_os("QWEN_TEST_H3_CARD") else {
		return;
	};
	let cc = imagegen::config::CardCfg::parse(std::path::Path::new(&cp)).unwrap();
	let te = TextEncoder::open(&m, &c.te).unwrap();
	let t = std::time::Instant::now();
	let mut oc = OnCard::load(&cc, &c, &te, |_, _, _| {}).unwrap();
	println!("card loaded in {:.1} s", t.elapsed().as_secs_f64());
	let vis = match references(&d).is_empty() {
		true => None,
		false => {
			let conds: Vec<_> = references(&d).into_iter().map(|r| r.vision).collect();
			Some(oc.vision_rows(&m, &te, &conds).unwrap())
		}
	};
	if let Some(v) = &vis {
		check(
			"card vision embeds",
			&v.embeds,
			&d.get("vis_embeds").unwrap(),
		);
	}
	let t = std::time::Instant::now();
	let out = oc
		.encode(&te, &ids(&d, "te_input_ids"), vis.as_ref())
		.unwrap();
	let r_te = check(
		&format!("card te out ({:.1} s)", t.elapsed().as_secs_f64()),
		&out,
		&d.get("te_out").unwrap(),
	);
	let l = layout_of(&d, &c);
	let rope = Rope::new(&c.dit, &l.pos);
	let (ts, sg) = c.schedule();
	let dit = &mut oc.dit;
	dit.begin(&l, &rope).unwrap();
	dit.text(&d.get("te_out").unwrap()).unwrap();
	let r_txt = check(
		"card dit_txt",
		&dit.text_rows().unwrap(),
		&d.get("dit_txt").unwrap(),
	);
	let refs = d.get("dit_ref_rows").unwrap_or_default();
	let rows = |img: &[f32]| [&refs[..], img].concat();
	let noise = d.get("noise").unwrap();
	let mut worst_block = 0f64;
	for &b in &list("QWEN_TEST_H3_BLOCKS").unwrap_or(vec![0, 24, 49]) {
		let input = match b {
			0 => "dit_x_in".to_string(),
			_ => format!("dit_s0_block{}", b - 1),
		};
		let (Ok(x), Ok(want)) = (d.get(&input), d.get(&format!("dit_s0_block{b}"))) else {
			continue;
		};
		dit.set_rows(&x).unwrap();
		let t = std::time::Instant::now();
		dit.blocks(ts[0], b..b + 1, None).unwrap();
		worst_block = worst_block.max(check(
			&format!("card block s0 b{b} ({:.2} s)", t.elapsed().as_secs_f64()),
			&dit.rows().unwrap(),
			&want,
		));
	}
	let mut worst_v = 0f64;
	for (i, &t) in ts.iter().enumerate() {
		let lat = match i {
			0 => noise.clone(),
			_ => d.get(&format!("latents{i}")).unwrap(),
		};
		let t0 = std::time::Instant::now();
		let v = dit.velocity(i, t, &rows(&lat)).unwrap();
		let r = check(
			&format!(
				"card velocity step {i} ({:.2} s)",
				t0.elapsed().as_secs_f64()
			),
			&v,
			&d.get(&format!("dit_v{i}")).unwrap(),
		);
		worst_v = if r.is_nan() { r } else { worst_v.max(r) };
	}
	let mut lat = noise.clone();
	for (i, &t) in ts.iter().enumerate() {
		let v = dit.velocity(i, t, &rows(&lat)).unwrap();
		let dt = sg[i] - sg[i + 1];
		lat.iter_mut().zip(&v).for_each(|(x, &vv)| *x += dt * vv);
	}
	dit.end();
	let (lh, lw) = (
		d.num("height").unwrap() as usize / 16,
		d.num("width").unwrap() as usize / 16,
	);
	let fin = layout::unpatchify(&lat, c.dit.in_ch, lh, lw, c.dit.patch);
	let r_lat = check(
		"card free-running latents",
		&fin,
		&d.get("latents_final").unwrap(),
	);
	let vae = Vae::open(&m, &c.vae).unwrap();
	let t = std::time::Instant::now();
	let (img, oh, ow) = oc
		.vae
		.decode(&vae, &d.get("vae_z").unwrap(), lh, lw)
		.unwrap();
	let want = d.get("vae_out").unwrap();
	let r_vae = check(
		&format!("card vae decoder ({:.2} s)", t.elapsed().as_secs_f64()),
		&img,
		&want,
	);
	let ref8 = imagegen::h3::vae::to_rgb8(&want, oh, ow);
	let p_vae = psnr(&imagegen::h3::vae::to_rgb8(&img, oh, ow), &ref8);
	let p = lh * lw;
	let mut z = fin.clone();
	for (ch, (&s, &mn)) in c.vae.std.iter().zip(&c.vae.mean).enumerate() {
		z[ch * p..(ch + 1) * p]
			.iter_mut()
			.for_each(|v| *v = *v * s + mn);
	}
	let (img, _, _) = oc.vae.decode(&vae, &z, lh, lw).unwrap();
	let p_free = psnr(&imagegen::h3::vae::to_rgb8(&img, oh, ow), &ref8);
	let mut r_enc = 0.0;
	let refs = references(&d);
	if let Some(r) = refs.first() {
		let (chw, ph, pw) = reference_pixels(&c, r);
		let (mo, _, _) = vae
			.encode_moments_by(&chw, ph, pw, &mut |t| oc.vae.encode_tile(&vae, t))
			.unwrap();
		if let Ok(w) = d.get("ref0_moments") {
			r_enc = check("card vae encoder moments", &mo, &w);
		}
	}
	println!("card vae decoder PSNR {p_vae:.1} dB; free-running image PSNR {p_free:.1} dB");
	println!(
		"card worst: te {r_te:.2e}, text rows {r_txt:.2e}, block {worst_block:.2e}, velocity {worst_v:.2e}, latents {r_lat:.2e}, vae {r_vae:.2e}, encoder {r_enc:.2e}"
	);
	let all = [r_te, r_txt, worst_block, worst_v, r_lat, r_vae, r_enc];
	assert!(all.iter().all(|e| e.is_finite()), "card: not finite");
	assert!(worst_v < 1.1e-1 && p_vae > 40.0, "card errors too large");
}
