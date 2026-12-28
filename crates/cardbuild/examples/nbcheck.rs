//! Development checks of `cardbuild` against reference data.
use cardbuild::{la, refm, st};

/// The float head on the final residuals `x` `[s][w]`, against truth logits.
fn kl_vs_truth(ck: &st::Checkpoint, x: &[f32], s: usize, truth: &str) -> Result<(), String> {
	let hn = refm::final_norm(ck, x)?;
	let truth = std::fs::read(truth).map_err(|e| e.to_string())?;
	let v = ck.shape("lm_head.weight")?[0];
	let (mut kl, mut top, mut kmax) = (0f64, 0usize, 0f64);
	let mut logits = vec![0f32; s * v];
	const R: usize = 8192;
	for r0 in (0..v).step_by(R) {
		let r1 = (r0 + R).min(v);
		let w = ck.rows("lm_head.weight", r0, r1)?;
		let y = la::linear(&hn, s, refm::Dims::of(ck)?.w, &w, r1 - r0);
		for t in 0..s {
			logits[t * v + r0..t * v + r1].copy_from_slice(&y[t * (r1 - r0)..(t + 1) * (r1 - r0)]);
		}
	}
	for t in 0..s {
		let tr: Vec<f32> = truth[t * v * 4..(t + 1) * v * 4]
			.chunks_exact(4)
			.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
			.collect();
		let (k, same) = cardbuild::kl_row(&tr, &logits[t * v..(t + 1) * v]);
		kl += k;
		kmax = kmax.max(k);
		top += same as usize;
	}
	println!(
		"KL(truth || ours) mean {:.6} (max {kmax:.4}), top-1 {top}/{s}",
		kl / s as f64
	);
	Ok(())
}

/// Logits of a `qwen4` checkpoint's head on `h` `[s][w]` against truth logits.
fn flash_kl(ck: &st::Checkpoint, h: &[f32], s: usize, truth: &str) -> Result<(), String> {
	let w = h.len() / s;
	let truth = std::fs::read(truth).map_err(|e| e.to_string())?;
	let v = ck.shape("lm_head.weight")?[0];
	let mut logits = vec![0f32; s * v];
	const R: usize = 8192;
	for r0 in (0..v).step_by(R) {
		let r1 = (r0 + R).min(v);
		let wr = ck.rows("lm_head.weight", r0, r1)?;
		let y = la::linear(h, s, w, &wr, r1 - r0);
		for t in 0..s {
			logits[t * v + r0..t * v + r1].copy_from_slice(&y[t * (r1 - r0)..(t + 1) * (r1 - r0)]);
		}
	}
	let (mut kl, mut top, mut kmax) = (0f64, 0usize, 0f64);
	for t in 0..s {
		let tr: Vec<f32> = truth[t * v * 4..(t + 1) * v * 4]
			.chunks_exact(4)
			.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
			.collect();
		let (k, same) = cardbuild::kl_row(&tr, &logits[t * v..(t + 1) * v]);
		kl += k;
		kmax = kmax.max(k);
		top += same as usize;
	}
	println!(
		"KL(truth || ours) mean {:.6} (max {kmax:.4}), top-1 {top}/{s}",
		kl / s as f64
	);
	Ok(())
}

/// Relative error of `x` against a file's f32 values.
fn rel_err(x: &[f32], want: &[u8]) -> Result<f64, String> {
	if want.len() != x.len() * 4 {
		return Err("the reference has other sizes".into());
	}
	let (mut e2, mut r2) = (0f64, 0f64);
	for (a, b) in x.iter().zip(want.chunks_exact(4)) {
		let b = f32::from_le_bytes(b.try_into().unwrap());
		e2 += ((a - b) as f64).powi(2);
		r2 += (b as f64).powi(2);
	}
	Ok((e2 / r2).sqrt())
}

/// Routed experts that the reference (`[s][top k]` i64) did not choose.
fn routes_differ(ours: &cardbuild::flash::refm::Routes, want: &[u8]) -> Result<usize, String> {
	let k = ours[0].len();
	if want.len() != ours.len() * k * 8 {
		return Err("the reference has other sizes".into());
	}
	Ok(ours
		.iter()
		.zip(want.chunks_exact(k * 8))
		.map(|(o, r)| {
			let r: Vec<i64> = r
				.chunks_exact(8)
				.map(|b| i64::from_le_bytes(b.try_into().unwrap()))
				.collect();
			o.iter().filter(|p| !r.contains(&(p.0 as i64))).count()
		})
		.sum())
}

/// The indexer's choices against the reference's (`[s][n]` i32, unordered,
/// -1 = none): a line with the queries that chose among their blocks and the
/// key positions that differ.
fn keys_differ(ours: &[Vec<u32>], want: &[u8]) -> Result<String, String> {
	use cardbuild::flash::refm::{IBLK, ITOP};
	let n = ITOP * IBLK + IBLK - 1;
	if want.len() != ours.len() * n * 4 {
		return Err("the reference has other sizes".into());
	}
	let (mut sparse, mut queries, mut miss, mut all) = (0, 0, 0, 0);
	for (t, (o, r)) in ours.iter().zip(want.chunks_exact(n * 4)).enumerate() {
		let mut r: Vec<u32> = r
			.chunks_exact(4)
			.map(|b| i32::from_le_bytes(b.try_into().unwrap()))
			.filter(|&v| v >= 0)
			.map(|v| v as u32)
			.collect();
		r.sort_unstable();
		let m = o.iter().filter(|v| r.binary_search(v).is_err()).count();
		let m = m.max(r.iter().filter(|v| o.binary_search(v).is_err()).count());
		sparse += (o.len() <= t) as usize;
		queries += (m > 0) as usize;
		miss += m;
		all += o.len();
	}
	Ok(format!(
		"{miss} of {all} keys differ, in {queries} queries ({sparse} of {} are sparse)",
		ours.len()
	))
}

/// A way to quantize Qwen4, from a list of `name=value`: the fields of
/// `qwen4::weights::Scheme`, or `q4k` or `float`, for the routed experts;
/// `dense` for the other matrices too (`drot`, `dgptq`, `keep`:
/// `DenseScheme`); `act=LIST` to round the activations (`refm::Act8`); `calib=N` to
/// calibrate on the first N tokens only (`q4-trial`); `search` or `search=NAME:VALUE/...`: the routed
/// experts by `qwen4::rounding::Rounding`.
#[derive(Clone, PartialEq)]
struct Trial {
	experts: Option<cardbuild::qwen4::weights::Scheme>,
	q4k: bool,
	dense: Option<cardbuild::qwen4::weights::DenseScheme>,
	act: cardbuild::flash::refm::Act8,
	calib: Option<usize>,
	search: Option<cardbuild::qwen4::rounding::Rounding>,
}

impl Trial {
	fn parse(spec: &str) -> Result<Trial, String> {
		use cardbuild::qwen4::weights::{DENSE, EXPERTS};
		let (mut c, mut d) = (EXPERTS, DENSE);
		let mut t = Trial {
			experts: None,
			q4k: false,
			dense: None,
			act: Default::default(),
			calib: None,
			search: None,
		};
		let (mut float, mut dense) = (false, false);
		for f in spec.split(';') {
			let (n, v) = f.split_once('=').unwrap_or((f, "1"));
			let num = || v.parse::<f32>().map_err(|_| format!("{f}: not a number"));
			match n {
				"build" => {}
				"q4k" => t.q4k = true,
				"float" => float = true,
				"group" => c.group = num()? as usize,
				"rot" => c.rot = num()? != 0.0,
				"gptq" => c.gptq = num()? != 0.0,
				"bits" => c.bits = num()? as u32,
				"damp" => c.damp = num()?,
				"offset" => c.offset = num()? != 0.0,
				"dense" => dense = num()? != 0.0,
				"drot" => d.rot = num()? != 0.0,
				"dgptq" => d.gptq = num()? != 0.0,
				"keep" => d.float = v.to_string().leak().split(',').collect::<Vec<_>>().leak(),
				"search" => {
					let v = if v == "1" { "" } else { v };
					let v = v.replace('/', ";").replace(':', "=");
					t.search = Some(cardbuild::qwen4::rounding::Rounding::parse(&v)?);
				}
				"calib" => t.calib = Some(num()? as usize),
				"act" => t.act = cardbuild::flash::refm::Act8::parse(v)?,
				_ => return Err(format!("no scheme option {n}")),
			}
		}
		t.experts = (!float && !t.q4k).then_some(c);
		t.dense = dense.then_some(d);
		Ok(t)
	}
}

/// One layer's quantized forms, each made once.
#[derive(Default)]
struct Sets {
	dense: Vec<(Trial, cardbuild::flash::refm::Layer)>,
	experts: Vec<(Trial, Box<dyn cardbuild::flash::refm::Experts>)>,
}

impl Sets {
	fn get<'a>(
		&'a mut self,
		ck: &st::Checkpoint,
		l: usize,
		i: &cardbuild::qwen4::cal::Inputs,
		ngram: &[f32],
		t: &Trial,
	) -> Result<
		(
			&'a cardbuild::flash::refm::Layer,
			&'a dyn cardbuild::flash::refm::Experts,
		),
		String,
	> {
		use cardbuild::{flash::refm as fr, qwen4::weights as qw};
		let same = |o: &Trial| o.dense == t.dense && (o.calib == t.calib || t.dense.is_none());
		let d = match self.dense.iter().position(|d| same(&d.0)) {
			Some(d) => d,
			None => {
				let mut m = fr::load_layer(ck, l)?;
				if let Some(c) = &t.dense {
					qw::dense(&mut m, i, ngram, c)?;
				}
				self.dense.push((t.clone(), m));
				self.dense.len() - 1
			}
		};
		let same = |o: &Trial| {
			o.experts == t.experts
				&& o.search == t.search
				&& o.q4k == t.q4k
				&& (o.calib == t.calib || t.experts.is_none())
		};
		let e = match self.experts.iter().position(|e| same(&e.0)) {
			Some(e) => e,
			None => {
				let moe = &self.dense[d].1.moe;
				let own = st::Checkpoint::open(&ck.dir)?;
				let ex: Box<dyn fr::Experts> = match &t.experts {
					Some(_) if t.search.is_some() => {
						let c = t.search.as_ref().unwrap();
						Box::new(cardbuild::qwen4::rounding::routed(ck, moe, i, c)?)
					}
					Some(c) => Box::new(qw::routed(ck, moe, i, c)?),
					None if t.q4k => Box::new(Q4k(own)),
					None => Box::new(own),
				};
				self.experts.push((t.clone(), ex));
				self.experts.len() - 1
			}
		};
		Ok((&self.dense[d].1, &*self.experts[e].1))
	}
}

struct Q4k(st::Checkpoint);

impl cardbuild::flash::refm::Experts for Q4k {
	fn expert(
		&self,
		m: &cardbuild::flash::refm::Moe,
		e: usize,
	) -> Result<(Vec<f32>, Vec<f32>), String> {
		use cardbuild::qwen4::weights::{Round, Rounded};
		Rounded(&self.0, Round::Q4k).expert(m, e)
	}
}

/// One quantized layer, its activations rounded.
struct One<'a>(
	&'a cardbuild::flash::refm::Layer,
	&'a dyn cardbuild::flash::refm::Experts,
	cardbuild::flash::refm::Act8,
);

impl cardbuild::flash::refpts::Candidate for One<'_> {
	fn layer(
		&mut self,
		_: usize,
		x: &mut [f32],
		e: &[f32],
		s: usize,
	) -> Result<cardbuild::flash::refpts::Choice, String> {
		let t = cardbuild::flash::refm::forward_as(self.1, self.0, x, Some(e), s, self.2)?;
		Ok(cardbuild::flash::refpts::Choice {
			routes: t.routes,
			keys: t.keys,
		})
	}

	fn mix(&mut self, _: &[f32], _: usize) -> Result<Vec<f32>, String> {
		Err("one layer only".into())
	}

	fn mtp(&mut self, _: &[f32], _: &[u32]) -> Result<Vec<f32>, String> {
		Err("one layer only".into())
	}
}

/// Each image's run in `ids` and what the checkpoint's float tower makes of it,
/// scaled to at most NB_IMAGE_TOKENS (1024) tokens.
fn float_images(
	ck: &st::Checkpoint,
	files: &[&str],
	ids: &[u32],
) -> Result<Vec<(cardbuild::flash::mrope::Img, Vec<f32>)>, String> {
	/// `<|image_pad|>`
	const PAD: u32 = 248056;
	let mut out = Vec::new();
	if files.is_empty() {
		return Ok(out);
	}
	let most = std::env::var("NB_IMAGE_TOKENS").map_or(1024, |v| v.parse().unwrap());
	let m = cardbuild::vis::model(ck)?;
	let c = &m.cfg;
	let mut at = 0;
	for f in files {
		let img = imgio::load(f)?;
		let least = cardbuild::vis::least_tokens(ck)?;
		let g = vision::smart_resize(
			img.width,
			img.height,
			c.patch_size,
			c.merge_size,
			least,
			most,
		)?;
		let start = at + ids[at..].iter().take_while(|&&t| t != PAD).count();
		let run = ids[start..].iter().take_while(|&&t| t == PAD).count();
		if run != g.tokens() {
			return Err(format!("{f}: {} tokens, the text has {run}", g.tokens()));
		}
		at = start + run;
		let patches = vision::patchify(&img, &g, c.patch_size, c.merge_size, c.mean, c.std);
		let (gw, gh) = (g.mw, g.mh);
		out.push((
			cardbuild::flash::mrope::Img { start, gw, gh },
			vision::tower::forward(&m, &patches, &g),
		));
	}
	if ids[at..].contains(&PAD) {
		return Err("the text has more images".into());
	}
	Ok(out)
}

/// The texts `NAME=IDS.txt[,SCORED.txt]` of a command line.
#[cfg(feature = "vulkan")]
fn texts(a: &[String]) -> Result<Vec<cardbuild::qwen35::Text>, String> {
	a.iter()
		.map(|t| {
			let (n, f) = t.split_once('=').ok_or("NAME=IDS.txt[,SCORED.txt]")?;
			let (i, s) = f.split_once(',').map_or((f, None), |p| (p.0, Some(p.1)));
			cardbuild::qwen35::Text::read(n, i.as_ref(), s.map(|s| s.as_ref()))
		})
		.collect()
}

/// NB_PAUSE's seconds.
#[cfg(feature = "vulkan")]
fn pause() -> std::time::Duration {
	let s = std::env::var("NB_PAUSE").ok().and_then(|s| s.parse().ok());
	std::time::Duration::from_secs_f64(s.unwrap_or(0.0))
}

fn main() -> Result<(), String> {
	quant::ltime::start();
	let a: Vec<String> = std::env::args().skip(1).collect();
	// NB_GUARD=HEX: zones of this value behind every piece of VRAM, looked at after each run
	#[cfg(feature = "vulkan")]
	if let Ok(v) = std::env::var("NB_GUARD") {
		let v = u32::from_str_radix(&v, 16).map_err(|e| format!("NB_GUARD: {e}"))?;
		cardbuild::gpu::GUARD.get_or_init(|| v);
	}
	match a[0].as_str() {
		// flash-ref BF16_DIR IDS TRUTH.f32 [NGRAM.bf16]: the float forward of
		// Qwen3.8-Flash-Next or Qwen4-35B-A3B vs truth logits (`flash_ref.py`,
		// `qwen4_ref.py`); the n-gram rows from the checkpoint without a table
		// file. NB_REF=DIR: every stage against the files of `qwen4_ref.py
		// --dump DIR`, with its `--mtp` the MTP layer too; NB_FORCE=1:
		// each layer from the reference's streams, so that a near-tie in one
		// layer's routing does not reach the next; NB_DUMP=DIR: write the streams after each layer;
		// NB_LAYERS=N: the first N layers only. After `--images` the reference's
		// image embeddings are used; NB_IMAGES=FILE+FILE...: compared with our float tower's
		"flash-ref" => {
			use cardbuild::flash::mrope::{mrope, Img};
			use cardbuild::flash::{refm as fr, refpts};
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let d = fr::Dims::of(&ck)?;
			eprintln!("{d:?}");
			let ids: Vec<u32> = std::fs::read_to_string(&a[2])
				.map_err(|e| e.to_string())?
				.split_whitespace()
				.map(|v| v.parse().unwrap())
				.collect();
			let s = ids.len();
			let dir = std::env::var("NB_REF").ok();
			let reff = |f: &str| -> Result<Option<Vec<u8>>, String> {
				let Some(d) = &dir else { return Ok(None) };
				std::fs::read(format!("{d}/{f}"))
					.map(Some)
					.map_err(|e| format!("{d}/{f}: {e}"))
			};
			let has = |f: &str| {
				dir.as_ref()
					.is_some_and(|d| std::path::Path::new(d).join(f).exists())
			};
			let hash = fr::ngram_hash(&ck)?;
			if let Some(b) = reff("ngram_ids.i64")? {
				let ours: Vec<u8> = fr::ngram_ids(&hash, &ids)
					.iter()
					.flatten()
					.flat_map(|v| v.to_le_bytes())
					.collect();
				if ours != b {
					return Err("n-gram ids differ from the reference's".into());
				}
				println!("n-gram ids: {} equal", b.len() / 8);
			}
			let e = match a.get(4) {
				Some(t) => {
					fr::ngram_rows(&ck, std::path::Path::new(t), &fr::ngram_ids(&hash, &ids))?
				}
				None => fr::ngram_embed_ck(&ck, &ids)?,
			};
			if let Some(b) = reff("ngram_emb.f32")? {
				let ours: Vec<u8> = e.iter().flat_map(|v| v.to_le_bytes()).collect();
				if ours != b {
					return Err("n-gram rows differ from the reference's".into());
				}
				println!("n-gram rows: {} values equal", e.len());
			}
			let mut emb = fr::embeddings(&ck, &ids)?;
			let mut turns = None;
			if has("images.txt") {
				let t =
					String::from_utf8(reff("images.txt")?.unwrap()).map_err(|e| e.to_string())?;
				let v = refpts::parse_ids(&t)?;
				let imgs: Vec<Img> = v
					.chunks_exact(3)
					.map(|c| Img {
						start: c[0] as usize,
						gw: c[1] as usize,
						gh: c[2] as usize,
					})
					.collect();
				let b = reff("image_emb.f32")?.unwrap();
				if let Ok(f) = std::env::var("NB_IMAGES") {
					let ours = float_images(&ck, &f.split('+').collect::<Vec<_>>(), &ids)?;
					if ours.iter().map(|i| i.0).ne(imgs.iter().copied()) {
						return Err("the images' grids differ from the reference's".into());
					}
					let ours: Vec<f32> = ours.into_iter().flat_map(|i| i.1).collect();
					println!("vision tower: relative error {:.2e}", rel_err(&ours, &b)?);
				}
				let mut b = b.chunks_exact(4 * d.w);
				for i in &imgs {
					for p in i.start..i.start + i.tokens() {
						let r = b.next().ok_or("image_emb.f32 is too short")?;
						for (a, c) in emb[p * d.w..][..d.w].iter_mut().zip(r.chunks_exact(4)) {
							*a = f32::from_le_bytes(c.try_into().unwrap());
						}
					}
				}
				let t: Vec<[u32; 3]> = (0..s).map(|p| mrope(&imgs, p)).collect();
				let ours: Vec<u8> = t.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
				if ours != reff("turns.u32")?.unwrap() {
					return Err("the rotary positions differ from the reference's".into());
				}
				println!("rotary positions: {s} equal");
				turns = Some(std::sync::Arc::new(t));
			}
			let mut x = fr::streams(&emb, d.w);
			let nl = std::env::var("NB_LAYERS").map_or(d.nl, |v| v.parse().unwrap());
			let t0 = std::time::Instant::now();
			for l in 0..nl {
				let t = std::time::Instant::now();
				let layer = fr::load_layer(&ck, l)?.turned(&turns);
				let tl = t.elapsed().as_secs_f64();
				let t = std::time::Instant::now();
				let taps = fr::forward(&ck, &layer, &mut x, Some(&e), s)?;
				if let Ok(d) = std::env::var("NB_DUMP") {
					let b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
					std::fs::write(format!("{d}/L{l}.f32"), b).map_err(|e| e.to_string())?;
				}
				let used = taps.edown.iter().filter(|e| !e.0.is_empty()).count();
				let rms =
					(x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
				eprintln!(
					"layer {l}: load {tl:.1} s, forward {:.1} s, {used} experts, rms {rms:.4}",
					t.elapsed().as_secs_f64()
				);
				if let (Some(xr), Some(rr)) =
					(reff(&format!("L{l}.f32"))?, reff(&format!("R{l}.i64"))?)
				{
					println!(
						"layer {l}: streams relative error {:.2e}, {} of {} experts differ",
						rel_err(&x, &xr)?,
						routes_differ(&taps.routes, &rr)?,
						s * d.topk
					);
					let f = format!("I{l}.i32");
					if !taps.keys.is_empty() && has(&f) {
						println!(
							"layer {l}: {}",
							keys_differ(&taps.keys, &reff(&f)?.unwrap())?
						);
					}
					if std::env::var_os("NB_FORCE").is_some() {
						for (a, b) in x.iter_mut().zip(xr.chunks_exact(4)) {
							*a = f32::from_le_bytes(b.try_into().unwrap());
						}
					}
				}
			}
			eprintln!("{nl} layers in {:.0} s", t0.elapsed().as_secs_f64());
			if nl < d.nl {
				return Ok(());
			}
			let h = fr::final_mix(&ck, &x, s)?;
			flash_kl(&ck, &h, s, &a[3])?;
			if has("mtp.f32") {
				let (m, s) = (fr::Mtp::load(&ck)?.turned(&turns), s - 1);
				let mut x = m.fuse(&x[..s * d.hcw()], &emb[d.w..]).x;
				let fused = rel_err(&x, &reff("MF.f32")?.unwrap())?;
				let (h, taps) = m.forward(&ck, &mut x, s)?;
				println!(
					"mtp: relative error of the input {fused:.2e}, of the streams {:.2e}, {} of {} experts differ",
					rel_err(&x, &reff("ML.f32")?.unwrap())?,
					routes_differ(&taps.routes, &reff("MR.i64")?.unwrap())?,
					s * d.topk
				);
				println!(
					"mtp: {}",
					keys_differ(&taps.keys, &reff("MI.i32")?.unwrap())?
				);
				flash_kl(
					&ck,
					&h.mixed,
					s,
					&format!("{}/mtp.f32", dir.as_ref().unwrap()),
				)?;
			}
		}
		// 27-ref BF16_DIR REF NAME=IDS.txt[,SCORED.txt]...: the 27B's reference points (`qwen35`)
		#[cfg(feature = "vulkan")]
		"27-ref" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let texts = texts(&a[3..])?;
			cardbuild::qwen35::write_ref(&ck, a[2].as_ref(), &texts, &mut |m| eprintln!("{m}"))?;
		}
		// loyal-ref GGUF REF NAME=IDS.txt[,SCORED.txt]...: Loyal-6GB's reference points
		#[cfg(feature = "vulkan")]
		"loyal-ref" => {
			let lo = cardbuild::loyal::reference::Loyal::open(a[1].as_ref())?;
			let texts = texts(&a[3..])?;
			let t0 = std::time::Instant::now();
			cardbuild::loyal::reference::write_ref(&lo, a[2].as_ref(), &texts, &mut |m| {
				eprintln!("{:6.0} s  {m}", t0.elapsed().as_secs_f64())
			})?;
		}
		// muse-ref BF16_DIR REF NAME=IDS.txt[,SCORED.txt]...: Muse-Glimmer-1.5-30B's reference points
		// (`muse::float`)
		#[cfg(feature = "vulkan")]
		"muse-ref" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let texts = texts(&a[3..])?;
			let t0 = std::time::Instant::now();
			cardbuild::muse::float::write_ref(&ck, a[2].as_ref(), &texts, &mut |m| {
				eprintln!("{:6.0} s  {m}", t0.elapsed().as_secs_f64())
			})?;
		}
		// muse-tf REF TEXT DIR: them against `muse_ref.py`'s DIR
		#[cfg(feature = "vulkan")]
		"muse-tf" => {
			let say = &mut |m: &str| println!("{m}");
			cardbuild::muse::float::compare(a[1].as_ref(), &a[2], a[3].as_ref(), say)?;
		}
		// muse-bank BF16_DIR BANK [LAYERS]: every matrix of the model in every format, of the first LAYERS
		// only if given (NB_PAUSE=S: the card rests S seconds after each matrix; for muse-trial, after
		// each SPEC of a layer)
		#[cfg(feature = "vulkan")]
		"muse-bank" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let c = cardbuild::muse_calibration(&ck)?;
			let n = a.get(3).map_or(usize::MAX, |n| n.parse().unwrap());
			let t0 = std::time::Instant::now();
			cardbuild::muse::formats::bank(&ck, a[2].as_ref(), &c, n, pause(), &mut |m| {
				println!("{:6.0} s  {m}", t0.elapsed().as_secs_f64())
			})?;
		}
		// muse-check OUT REF TEXT[,TEXT...]: a build against the reference points, from its files alone
		// muse-drafts OUT REF KEEP TEXT[,TEXT...] FILE_OR_DIR...: the drafts of drafters that the texts
		// take; KEEP: where the hidden states stay that they read
		// (NB_PAUSE=S: the card rests S seconds after each layer)
		#[cfg(feature = "vulkan")]
		"muse-check" => {
			let texts: Vec<&str> = a[3].split(',').collect();
			let say = &mut |m: &str| println!("{m}");
			cardbuild::muse::check::check(a[1].as_ref(), a[2].as_ref(), &texts, pause(), say)?;
		}
		#[cfg(feature = "vulkan")]
		"muse-drafts" => {
			let texts: Vec<&str> = a[4].split(',').collect();
			let d: Vec<std::path::PathBuf> = a[5..].iter().map(|v| v.into()).collect();
			let of = (a[1].as_ref(), a[2].as_ref(), a[3].as_ref());
			let say = &mut |m: &str| println!("{m}");
			cardbuild::muse::check::drafts(of, &texts, &d, pause(), say)?;
		}
		// muse-nv BF16_DIR NVFP4_DIR: every NVFP4 matrix against the BF16 one
		#[cfg(feature = "vulkan")]
		"muse-nv" => {
			use cardbuild::muse;
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let nv = muse::nvfp4::open(a[2].as_ref(), &muse::Dims::of(&ck)?)?;
			muse::formats::against(&ck, &nv, &mut |m| println!("{m}"))?;
		}
		// muse-trial BF16_DIR BANK|- NVFP4_DIR|- REF TEXT[,TEXT...] SPEC...: the whole model with the
		// formats of each SPEC (`muse::formats::parse`); NB_POS=FILE: a line for each scored position
		// with its KL divergence for each SPEC
		// muse-mats BF16_DIR BANK|- NVFP4_DIR|- REF TEXT L...: the error of layers L with one matrix at
		// a time in each format
		#[cfg(feature = "vulkan")]
		"muse-trial" | "muse-mats" => {
			use cardbuild::muse::{self, formats as f};
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let given = |i: usize| (a[i] != "-").then(|| std::path::Path::new(&a[i]));
			let nv = given(3)
				.map(|p| muse::nvfp4::open(p, &muse::Dims::of(&ck)?))
				.transpose()?;
			let from = f::From {
				ck: &ck,
				bank: given(2),
				nv: nv.as_ref(),
			};
			let say = &mut |m: &str| println!("{m}");
			let dir = a[4].as_ref();
			if a[0] == "muse-mats" {
				let ls: Vec<usize> = a[6..].iter().map(|v| v.parse().unwrap()).collect();
				f::one_by_one(&from, dir, &a[5], &ls, say)?;
			} else {
				let specs = a[6..].iter().map(|s| f::parse(s));
				let specs = specs.collect::<Result<Vec<_>, _>>()?;
				let texts: Vec<&str> = a[5].split(',').collect();
				let k = f::trial(&from, dir, &texts, &specs, pause(), say)?;
				if let Ok(p) = std::env::var("NB_POS") {
					let row = |i: usize| {
						k.iter()
							.map(|k| format!("{:.6}", k[i].0))
							.collect::<Vec<_>>()
					};
					let rows: Vec<String> = (0..k[0].len()).map(|i| row(i).join(" ")).collect();
					std::fs::write(&p, rows.join("\n")).map_err(|e| format!("{p}: {e}"))?;
				}
			}
		}
		// ref-nll REF TEXT: the mean loss of a set of reference points' next tokens, and how often its
		// top choice is the text's
		#[cfg(feature = "vulkan")]
		"ref-nll" => {
			use cardbuild::qwen35 as q;
			let dir: &std::path::Path = a[1].as_ref();
			let t = q::Text::open(dir, &a[2])?;
			let head = q::Head::read(dir)?.floats();
			let h = std::fs::read(dir.join(&a[2]).join("H.f32")).map_err(|e| e.to_string())?;
			let h: Vec<f32> = h
				.chunks_exact(4)
				.map(|b| f32::from_le_bytes(b.try_into().unwrap()))
				.collect();
			let c = std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?;
			let c = st::parse_json(&c)?;
			// (Muse-Glimmer's logits are capped)
			use cardbuild::muse;
			let cap = muse::Dims::from_config(&c).is_ok();
			let w = h.len() / t.ids.len();
			let v = head.len() / w;
			let (mut nll, mut hit, mut n) = (0f64, 0usize, 0usize);
			for p0 in (0..t.ids.len() - 1).step_by(256) {
				let m = 256.min(t.ids.len() - 1 - p0);
				let mut l = la::linear(&h[p0 * w..][..m * w], m, w, &head, v);
				if cap {
					let by = muse::OUT as f32 / muse::CAP;
					refm::par_map(&mut l, |x| muse::CAP * (x * by).tanh());
				}
				for i in 0..m {
					let r = &l[i * v..][..v];
					let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
					let z = r.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln() + mx;
					let next = t.ids[p0 + i + 1] as usize;
					nll += z - r[next] as f64;
					hit += (r[next] as f64 == mx) as usize;
					n += 1;
				}
			}
			println!(
				"{}: loss {:.4} a token, top-1 {:.2} % over {n}",
				a[2],
				nll / n as f64,
				100.0 * hit as f64 / n as f64
			);
		}
		// loyal-check GGUF REF TEXT[,TEXT...] ALONE [base=REF27]: int8 inputs (a scale per row, per
		// block) against Loyal-6GB's reference points; with base, those against the 27B's
		#[cfg(feature = "vulkan")]
		"loyal-check" => {
			use cardbuild::qwen35::Act;
			let lo = cardbuild::loyal::reference::Loyal::open(a[1].as_ref())?;
			let texts: Vec<&str> = a[3].split(',').collect();
			let base = a[5..].iter().find_map(|s| s.strip_prefix("base="));
			let say = &mut |m: &str| println!("{m}");
			cardbuild::loyal::reference::check(
				&lo,
				a[2].as_ref(),
				(&texts, &a[4]),
				&[Act::Row, Act::Block],
				base.map(std::path::Path::new),
				say,
			)?;
		}
		// 27-tf REF TEXT DIR: them against `qwen35_ref.py`'s DIR
		#[cfg(feature = "vulkan")]
		"27-tf" => {
			let say = &mut |m: &str| println!("{m}");
			cardbuild::qwen35::compare(a[1].as_ref(), &a[2], a[3].as_ref(), say)?;
		}
		// 27-bank BF16_DIR BANK [LAYERS]: every matrix of the 27B in every format, of the first LAYERS
		// only if given
		#[cfg(feature = "vulkan")]
		"27-bank" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let c = cardbuild::qwen35_calibration(&ck)?;
			let n = a.get(3).map_or(usize::MAX, |n| n.parse().unwrap());
			let t0 = std::time::Instant::now();
			cardbuild::qwen35::bank(&ck, a[2].as_ref(), &c, n, &mut |m| {
				println!("{:6.0} s  {m}", t0.elapsed().as_secs_f64())
			})?;
		}
		// build BF16_DIR OUT [STEP,...] [drafter=DIR]: what `qcli BF16_DIR --card-build OUT` does
		// (NB_PAUSE=S: the card rests S seconds after each matrix of a layer, for the 27B and Muse-Glimmer)
		#[cfg(feature = "vulkan")]
		"build" => {
			let mut o = cardbuild::Options::new(&a[1], &a[2]);
			o.pause = pause();
			let d = a.iter().find_map(|s| s.strip_prefix("drafter="));
			o.drafter = d.map(|d| d.into());
			if let Some(s) = a[3..].iter().find(|s| !s.contains('=')) {
				o.steps = s.split(',').map(str::to_string).collect();
			}
			cardbuild::build(&o)?;
		}
		// 27-build BF16_DIR OUT [DRAFTER_DIR]: what is quantized of the 27B's build for the card
		#[cfg(feature = "vulkan")]
		"27-build" => {
			use cardbuild::qwen35::build as b;
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let t0 = std::time::Instant::now();
			let d = a.get(3).map(std::path::Path::new);
			b::all(&ck, a[2].as_ref(), d, &b::DECIDED, pause(), &mut |m| {
				println!("{:6.0} s  {m}", t0.elapsed().as_secs_f64())
			})?;
		}
		// 27-part BF16_DIR OUT t4|t8|i8 FILE [DRAFTER_DIR]: the MTP layer, or the drafter, in a format,
		// calibrated as the build OUT is
		#[cfg(feature = "vulkan")]
		"27-part" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let f = cardbuild::qwen35::build::Format::parse(&a[3])?;
			let d = a.get(5).map(std::path::Path::new);
			cardbuild::qwen35::check::variant(&ck, a[2].as_ref(), d, a[4].as_ref(), f)?;
		}
		// 27-check BF16_DIR OUT REF TEXT[,TEXT...] [mtp=FILE | dflash=FILE_OR_DIR]...: a build against
		// the reference points, with other MTP layers, and drafters
		#[cfg(feature = "vulkan")]
		"27-check" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let texts: Vec<&str> = a[4].split(',').collect();
			let of = |k: &str| -> Vec<std::path::PathBuf> {
				let v = a[5..].iter().filter_map(|s| s.strip_prefix(k));
				v.map(|v| v.into()).collect()
			};
			let (m, d) = (of("mtp="), of("dflash="));
			let say = &mut |m: &str| println!("{m}");
			let (out, dir) = (a[2].as_ref(), a[3].as_ref());
			cardbuild::qwen35::check::check(&ck, out, dir, &texts, (&m, &d), say)?;
		}
		// 27-mats BF16_DIR BANK REF TEXT L...: the error of layers L with one matrix at a time from the
		// bank
		#[cfg(feature = "vulkan")]
		"27-mats" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let ls: Vec<usize> = a[5..].iter().map(|v| v.parse().unwrap()).collect();
			let say = &mut |m: &str| println!("{m}");
			cardbuild::qwen35::one_by_one(&ck, a[2].as_ref(), a[3].as_ref(), &a[4], &ls, say)?;
		}
		// 27-trial BF16_DIR BANK REF TEXT[,TEXT...] SPEC...: the whole 27B with the formats of each
		// SPEC (`qwen35::Spec`)
		#[cfg(feature = "vulkan")]
		"27-trial" => {
			use cardbuild::qwen35 as q;
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let specs = a[5..]
				.iter()
				.map(|s| q::Spec::parse(s))
				.collect::<Result<Vec<_>, _>>()?;
			let texts: Vec<&str> = a[4].split(',').collect();
			let say = &mut |m: &str| println!("{m}");
			q::trial(&ck, a[2].as_ref(), a[3].as_ref(), &texts, &specs, say)?;
		}
		// q4-ref BF16_DIR REF NAME[:logits]=IDS.txt[,SCORED.txt][+IMAGE...]...: Qwen4-35B-A3B's
		// reference points (`flash::refpts`) of the named texts, and the expert
		// counts over the calibration texts in pieces of 4096 tokens, if REF does
		// not have them yet (NB_NGRAM=FILE: the table's
		// copy, `q4-ngram`; NB_CALIB=N: the first N
		// pieces only, for a trial). `:logits`: the head's inputs only. The IDS of a
		// text with images have each one's run of placeholders (`float_images`)
		"q4-ref" => {
			use cardbuild::flash::refpts;
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let texts = a[3..]
				.iter()
				.map(|t| {
					let usage = "NAME[:logits]=IDS.txt[,SCORED.txt][+IMAGE...]";
					let (n, f) = t.split_once('=').ok_or(usage)?;
					let (n, logits) = match n.split_once(':') {
						None => (n, false),
						Some((n, "logits")) => (n, true),
						Some(_) => return Err(usage.into()),
					};
					let read = |f: &str| {
						let s = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
						refpts::parse_ids(&s)
					};
					let mut files = f.split('+');
					let f = files.next().ok_or(usage)?;
					let (ids, scored) = f.split_once(',').map_or((f, None), |p| (p.0, Some(p.1)));
					let ids = read(ids)?;
					Ok(refpts::NewText {
						name: n.to_string(),
						images: float_images(&ck, &files.collect::<Vec<_>>(), &ids)?,
						ids,
						scored: scored.map(read).transpose()?,
						logits,
					})
				})
				.collect::<Result<Vec<_>, String>>()?;
			let mut calib = cardbuild::qwen4::calibration(&ck)?;
			if std::path::Path::new(&a[2]).join("config.json").exists() {
				calib.clear();
			}
			if let Ok(n) = std::env::var("NB_CALIB") {
				calib.truncate(n.parse().unwrap());
			}
			let t0 = std::time::Instant::now();
			let table = std::env::var("NB_NGRAM").unwrap_or_default();
			refpts::write(
				&ck,
				std::path::Path::new(&table),
				std::path::Path::new(&a[2]),
				&texts,
				&calib,
				&mut |m| eprintln!("{:6.0} s  {m}", t0.elapsed().as_secs_f64()),
			)?;
		}
		// q4-cal BF16_DIR CAL L...: the float model over the calibration texts,
		// keeping the streams that enter layers L
		"q4-cal" => {
			use cardbuild::{flash::refm as fr, qwen4::cal};
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let keep: Vec<usize> = a[3..].iter().map(|v| v.parse().unwrap()).collect();
			let last = *keep.iter().max().ok_or("q4-cal: no layer")?;
			let mut c = cal::Cal::open(
				&ck,
				std::path::Path::new(&a[2]),
				cardbuild::qwen4::calibration(&ck)?,
				last,
			)?;
			while c.at < last {
				let (l, t0) = (c.at, std::time::Instant::now());
				c.step(&ck, &fr::load_layer(&ck, l)?)?;
				c.save(keep.contains(&c.at))?;
				eprintln!("layer {l}: {:.0} s", t0.elapsed().as_secs_f64());
			}
		}
		// q4-scheme BF16_DIR CAL REF L TEXT[,TEXT...] SCHEME...: layer L on the
		// reference's input, quantized by each [`Trial`]
		"q4-scheme" => {
			use cardbuild::flash::{refm as fr, refpts};
			use cardbuild::qwen4;
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let l: usize = a[4].parse().map_err(|_| "q4-scheme: L is a number")?;
			let r = refpts::Ref::open(std::path::Path::new(&a[3]))?;
			let texts = a[5]
				.split(',')
				.map(|n| Ok((n, r.text(n)?)))
				.collect::<Result<Vec<_>, String>>()?;
			let ts = a[6..]
				.iter()
				.map(|s| Trial::parse(s))
				.collect::<Result<Vec<_>, _>>()?;
			let ids = qwen4::calibration(&ck)?;
			let mut c = qwen4::cal::Cal::open(&ck, std::path::Path::new(&a[2]), ids, l)?;
			if c.at != l {
				return Err(format!("no calibration streams of layer {l}"));
			}
			let i = c.step(&ck, &fr::load_layer(&ck, l)?)?;
			let mut sets = Sets::default();
			for (spec, t1) in a[6..].iter().zip(&ts) {
				let (m, ex) = sets.get(&ck, l, &i, c.ngram(), t1)?;
				for (n, t) in &texts {
					let p = refpts::check_layer(t, &mut One(m, ex, t1.act), l)?;
					println!("layer {l}, {n}, {spec}: {p}");
				}
			}
		}
		// q4-dense BF16_DIR OUT REF L TEXT[,TEXT...] SCHEME...: layer L on the reference's input, its
		// dense matrices quantized on the card, the routed experts and activations float. A
		// SCHEME: `int8`, or `4=NAME,NAME...`, the matrices with 4 bits ("": none; the others 8),
		// and `;ridge=R`. NB_MATS=1: each matrix' own error too, relative to its weights
		"q4-dense" => {
			use cardbuild::flash::{refm as fr, refpts};
			use cardbuild::qwen4::{self, cal::Cal, oncard, weights as qw};
			let path = |i: usize| std::path::Path::new(&a[i]);
			let ck = st::Checkpoint::open(path(1))?;
			let l: usize = a[4].parse().map_err(|_| "q4-dense: L is a number")?;
			let r = refpts::Ref::open(path(3))?;
			let ids = qwen4::calibration(&ck)?;
			let mut g = oncard::OnCard::new(r.d)?;
			let mut c = Cal::open(&ck, &path(2).join("cal"), ids, l)?;
			let t0 = std::time::Instant::now();
			let i = loop {
				let m = fr::load_layer(&ck, c.at)?;
				let raw = oncard::Raw::read(&ck, &r.d, &m.moe.pre)?;
				let i = c.step_on(&mut g, &raw, &m)?;
				eprintln!("{:.0} s: layer {}", t0.elapsed().as_secs_f64(), c.at - 1);
				if c.at > l {
					break i;
				}
				if c.at == l {
					c.save(true)?;
				}
			};
			for spec in &a[6..] {
				let mut s = qw::DENSE_TRELLIS;
				for f in spec.split(';') {
					let t = s.trellis.as_mut().ok_or("int8 stands alone")?;
					match f.split_once('=') {
						None if f == "int8" => s = qw::DENSE,
						Some(("4", v)) => {
							let v = v.to_string().leak().split(',').filter(|v| !v.is_empty());
							t.coarse = v.collect::<Vec<_>>().leak();
						}
						Some(("ridge", v)) => t.ridge = v.parse().map_err(|_| "ridge")?,
						_ => return Err(format!("q4-dense: {f}?")),
					}
				}
				let mut m = fr::load_layer(&ck, l)?;
				let t0 = std::time::Instant::now();
				let visit = &mut |f: &mut qwen4::layer::Visit| qwen4::layer::dense(&mut m, f);
				let ts = qw::matrices(visit, &i, c.ngram(), &s, &mut g)?.0;
				if std::env::var_os("NB_MATS").is_some() {
					let (mut was, mut line) = (Vec::new(), String::new());
					qwen4::layer::dense(&mut fr::load_layer(&ck, l)?, &mut |_, _, _, v| {
						was.push(std::mem::take(v));
						Ok(())
					})?;
					let mut was = was.iter();
					qwen4::layer::dense(&mut m, &mut |n, input, _, v| {
						let (w, sum) = (was.next().unwrap(), |v: &mut dyn Iterator<Item = f32>| {
							v.map(|v| (v * v) as f64).sum::<f64>()
						});
						let e = sum(&mut v.iter().zip(w).map(|(a, b)| a - b));
						let e = (e / sum(&mut w.iter().copied())).sqrt();
						if input != qwen4::layer::Input::None {
							line += &format!(" {n} {e:.1e}");
						}
						Ok(())
					})?;
					println!("{spec}:{line}");
				}
				let (dt, mb) = (
					t0.elapsed().as_secs_f64(),
					ts.iter().map(|t| t.data.len()).sum::<usize>() >> 20,
				);
				for n in a[5].split(',') {
					let p =
						refpts::check_layer(&r.text(n)?, &mut One(&m, &ck, Default::default()), l)?;
					println!("layer {l}, {n}, {spec} ({mb} MiB, {dt:.1} s): {p}");
				}
			}
		}
		// q4-mats BF16_DIR OUT int8|NAMES [OLD]: the dense matrices alone of all layers, made on the card into
		// OUT/layer-NN.safetensors, in int8 or in the trellis code, those of NAMES (comma separated, "": none)
		// with 4 bits, the others 8. With OLD the routed experts of that build are put before them, as they
		// depend on none of these matrices: the layers of a whole build in a third less time
		"q4-mats" => {
			use cardbuild::flash::refm as fr;
			use cardbuild::qwen4::{self, cal::Cal, oncard, weights as qw};
			let (ck, out) = (
				st::Checkpoint::open(std::path::Path::new(&a[1]))?,
				std::path::Path::new(&a[2]),
			);
			let d = fr::Dims::of(&ck)?;
			let mut s = qw::DENSE_TRELLIS;
			let v = a[3].clone().leak().split(',').filter(|v| !v.is_empty());
			match a[3] == "int8" {
				true => s = qw::DENSE,
				false => s.trellis.as_mut().unwrap().coarse = v.collect::<Vec<_>>().leak(),
			}
			let mut g = oncard::OnCard::new(d)?;
			let mut c = Cal::open(&ck, &out.join("cal"), qwen4::calibration(&ck)?, 0)?;
			let t0 = std::time::Instant::now();
			while c.at < d.nl {
				let l = c.at;
				let mut m = fr::load_layer(&ck, l)?;
				let raw = oncard::Raw::read(&ck, &d, &m.moe.pre)?;
				let i = c.step_on(&mut g, &raw, &m)?;
				let visit = &mut |f: &mut qwen4::layer::Visit| qwen4::layer::dense(&mut m, f);
				let dense = qw::matrices(visit, &i, c.ngram(), &s, &mut g)?.0;
				let (mut ts, mut code) = (Vec::new(), qwen4::layer::Code::Trellis);
				if let Some(old) = a.get(4) {
					let p = qwen4::layer_path(std::path::Path::new(old), l);
					let (f, _) = qwen4::layer::open(&p)?;
					code = qwen4::layer::code(&f)?;
					for (n, dtype) in [
						("experts", "U8"),
						("experts.scale", "F32"),
						("experts.count", "F32"),
					] {
						let shape = f.shape(n)?.to_vec();
						ts.push(qwen4::file::Tensor {
							name: n.into(),
							dtype,
							data: f.bytes(n, 0, shape[0])?,
							shape,
						});
					}
				}
				ts.extend(dense);
				qwen4::layer::write(
					&qwen4::layer_path(out, l),
					"qwen4-layer",
					l,
					true,
					code,
					&ts,
				)?;
				println!("{:.0} s: layer {l}", t0.elapsed().as_secs_f64());
			}
		}
		// q4-round BF16_DIR CAL L E[,E...]|COUNT SPEC...: experts of layer L (or COUNT of them,
		// from the most to the least used) rounded by each SPEC (`qwen4::rounding::Rounding`) on four
		// fifths of the calibration tokens: their error there and on the rest, next to GPTQ's
		"q4-round" => {
			use cardbuild::{flash::refm as fr, qwen4, qwen4::rounding};
			#[cfg(feature = "vulkan")]
			use qwen4::oncard::{OnCard, Raw};
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let l: usize = a[3].parse().map_err(|_| "q4-round: L is a number")?;
			let ids = qwen4::calibration(&ck)?;
			let mut c = qwen4::cal::Cal::open(&ck, std::path::Path::new(&a[2]), ids, l)?;
			if c.at != l {
				return Err(format!("no calibration streams of layer {l}"));
			}
			let m = fr::load_layer(&ck, l)?;
			let i = c.step(&ck, &m)?;
			let specs = a[5..]
				.iter()
				.map(|s| Ok((&s[..], rounding::Rounding::parse(s)?)))
				.collect::<Result<Vec<_>, String>>()?;
			let of = match a[4].parse::<usize>() {
				Ok(n) => {
					let mut v: Vec<usize> = (0..m.moe.d.ne).collect();
					v.sort_by_key(|&e| std::cmp::Reverse(i.edown[e].0.len()));
					(0..n).map(|j| v[(2 * j + 1) * v.len() / (2 * n)]).collect()
				}
				Err(_) => a[4]
					.split(',')
					.map(|e| e.parse().map_err(|_| format!("{e}: no expert")))
					.collect::<Result<Vec<usize>, _>>()?,
			};
			#[cfg(feature = "vulkan")]
			let (raw, mut g) = (Raw::read(&ck, &m.moe.d, &m.moe.pre)?, OnCard::new(m.moe.d)?);
			#[cfg(feature = "vulkan")]
			let mut with = |mut i: qwen4::cal::Inputs, c: &rounding::Rounding| {
				i.down_moments(m.moe.d.fe);
				g.experts(&raw, &i, c)
			};
			#[cfg(not(feature = "vulkan"))]
			let mut with = |i: qwen4::cal::Inputs, c: &rounding::Rounding| {
				rounding::routed(&ck, &m.moe, &i, c)
			};
			rounding::compare(&ck, &m.moe, &i, &of, &specs, &mut with, &mut |s| {
				println!("{s}")
			})?;
		}
		// q4-card BF16_DIR CAL L [card [TIMES]]: layer L by the card and by the cores: what the float forward
		// makes of the calibration texts, the codes of the dense matrices and of GPTQ's experts. `card`:
		// the card alone, with the texts repeated TIMES times; NB_SHARES=1: its time by kernel
		#[cfg(feature = "vulkan")]
		"q4-card" => {
			use cardbuild::flash::refm as fr;
			use cardbuild::qwen4::oncard::{OnCard, Raw};
			use cardbuild::qwen4::{self, cal::Cal, rounding, weights};
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let l: usize = a[3].parse().map_err(|_| "q4-card: L is a number")?;
			let ids = qwen4::calibration(&ck)?;
			let open = || Cal::open(&ck, std::path::Path::new(&a[2]), ids.clone(), l);
			let mut c = open()?;
			if c.at != l {
				return Err(format!("no calibration streams of layer {l}"));
			}
			let cores = a.get(4).is_none_or(|s| s != "card");
			if let Some(k) = a.get(5) {
				c.repeat(k.parse().map_err(|_| "q4-card: TIMES is a number")?);
			}
			let clock = |n: &str, t0: std::time::Instant| {
				println!("  {n}: {:.2} s", t0.elapsed().as_secs_f64())
			};
			let t = std::time::Instant::now();
			let mut g = OnCard::new(fr::Dims::of(&ck)?)?;
			clock("open the card", t);
			let t = std::time::Instant::now();
			let mut m = fr::load_layer(&ck, l)?;
			let raw = Raw::read(&ck, &m.moe.d, &m.moe.pre)?;
			clock("read the layer", t);
			g.taps = cores;
			let profile = std::env::var_os("NB_SHARES").is_some();
			let shares = |g: &mut OnCard| {
				if let Some(s) = g.g.shares.replace(Default::default()).filter(|_| profile) {
					let mut s: Vec<_> = s.into_iter().collect();
					s.sort_by(|a, b| b.1.total_cmp(&a.1));
					let s = s.iter().take(12);
					let s: Vec<String> = s.map(|(k, t)| format!("{k:?} {t:.2}")).collect();
					println!("    {}", s.join(", "));
				}
				if !profile {
					g.g.shares = None;
				}
			};
			shares(&mut g);
			let t = std::time::Instant::now();
			let i = c.step_on(&mut g, &raw, &m)?;
			clock(
				if cores {
					"forward, with the down inputs"
				} else {
					"forward"
				},
				t,
			);
			shares(&mut g);
			let rel = |a: &[f32], b: &[f32]| {
				assert_eq!(a.len(), b.len());
				let (mut d, mut n) = (0f64, 0f64);
				for (a, b) in a.iter().zip(b) {
					d += ((a - b) as f64).powi(2);
					n += (*b as f64).powi(2);
				}
				(d / n.max(1e-300)).sqrt()
			};
			if cores {
				let mut c2 = open()?;
				let t = std::time::Instant::now();
				let j = c2.step(&ck, &m)?;
				clock("the same on the cores", t);
				println!("streams: {:.1e} off", rel(c.streams(), c2.streams()));
				for (n, x, y) in [
					("mixer in", &i.proj, &j.proj),
					("mixer out", &i.out, &j.out),
					("inner values", &i.mid_a, &j.mid_a),
					("inner values, MoE", &i.mid_m, &j.mid_m),
					("MoE in", &i.moe, &j.moe),
					("shared down in", &i.sdown, &j.sdown),
				] {
					println!("{n}: {:.1e} off", rel(x, y));
				}
				let set = |r: &Vec<(u16, f32)>| {
					let mut s: Vec<u16> = r.iter().map(|r| r.0).collect();
					s.sort_unstable();
					s
				};
				let d = i
					.routes
					.iter()
					.zip(&j.routes)
					.filter(|(a, b)| set(a) != set(b));
				println!("routes: {} of {} tokens differ", d.count(), i.tokens);
				let same = i.edown.iter().zip(&j.edown).filter(|(a, b)| a.0 == b.0);
				let e = same.map(|(a, b)| rel(&a.1, &b.1)).fold(0f64, f64::max);
				println!("experts' down in: at most {e:.1e} off where the tokens are the same");
			}
			let t = std::time::Instant::now();
			let q = g.experts(&raw, &i, &rounding::GPTQ)?;
			clock("experts by GPTQ", t);
			shares(&mut g);
			let t = std::time::Instant::now();
			let q2 = match cores {
				true => weights::routed(&ck, &m.moe, &i, &weights::EXPERTS)?,
				false => weights::Routed::int4(Vec::new()),
			};
			clock("the same on the cores", t);
			let (mut d, mut n) = ([0usize; 2], [0usize; 2]);
			let mut off = 0f64;
			for (a, b) in q.0.iter().zip(&q2.0) {
				for (j, (a, b)) in [(&a.0, &b.0), (&a.1, &b.1)].into_iter().enumerate() {
					d[j] += a.q.iter().zip(&b.q).filter(|(a, b)| a != b).count();
					n[j] += a.q.len();
					off = off.max(rel(&a.s, &b.s));
				}
			}
			let pc = |j: usize| 100.0 * d[j] as f64 / n[j] as f64;
			println!(
				"codes that differ: gate and up {:.3} %, down {:.3} %; scales at most {off:.1e} off",
				pc(0),
				pc(1)
			);
			for by in 0..3 {
				let t = std::time::Instant::now();
				let q = g.experts(&raw, &i, &rounding::SEARCH)?;
				clock("experts by GPTQ and search", t);
				shares(&mut g);
				let sum = q.0.iter().flat_map(|q| q.0.q.iter().chain(&q.1.q));
				let sum = sum.fold(0u64, |h, &v| {
					h.wrapping_mul(0x100_0000_01b3) ^ v as u8 as u64
				});
				println!("round {by}: checksum {sum:016x}");
			}
			let mut tc = weights::Routed::int4(Vec::new());
			for by in 0..2 {
				let t = std::time::Instant::now();
				tc = g.experts(&raw, &i, &rounding::TRELLIS)?;
				clock("experts in the trellis code", t);
				shares(&mut g);
				let sum =
					tc.1.iter()
						.flatten()
						.fold(0u64, |h, &v| h.wrapping_mul(0x100_0000_01b3) ^ v as u64);
				println!("round {by}: checksum {sum:016x}");
			}
			if cores {
				// the most used expert, the median one and the least used one with tokens
				let mut by: Vec<usize> = (0..m.moe.d.ne).collect();
				by.sort_by_key(|&e| std::cmp::Reverse(i.edown[e].0.len()));
				let used = by.iter().filter(|&&e| !i.edown[e].0.is_empty()).count();
				let of = [by[0], by[used / 2], by[used - 1]];
				let t = std::time::Instant::now();
				let r = rounding::trellis(&raw, &m.moe, &i, &rounding::TRELLIS, &of)?;
				clock("three of them on the cores", t);
				for (k, &e) in of.iter().enumerate() {
					let (a, b) = (&tc.1[e], &r.1[k]);
					let d = a.iter().zip(b).filter(|(a, b)| a != b).count();
					use cardbuild::flash::refm::Experts;
					let (fg, fd) = raw.expert(&m.moe, e)?;
					let er = |x: &(weights::Mat, weights::Mat)| {
						[rel(&x.0.float(), &fg), rel(&x.1.float(), &fd)]
					};
					let (a1, b1) = (er(&tc.0[e]), er(&r.0[k]));
					println!(
						"expert {e} ({} tokens): {:.3} % of the bytes differ; off the float weights: card {:.2e} / {:.2e}, cores {:.2e} / {:.2e}",
						i.edown[e].0.len(),
						100.0 * d as f64 / a.len() as f64,
						a1[0], a1[1], b1[0], b1[1]
					);
				}
			}
			let t = std::time::Instant::now();
			let x = weights::matrices(
				&mut |f| qwen4::layer::dense(&mut m, f),
				&i,
				c.ngram(),
				&weights::DENSE,
				&mut g,
			)?;
			clock("dense matrices", t);
			shares(&mut g);
			println!("the card computed for {:.1} s", g.g.busy);
			if !cores {
				return Ok(());
			}
			let mut m = fr::load_layer(&ck, l)?;
			let t = std::time::Instant::now();
			let y = weights::dense(&mut m, &i, c.ngram(), &weights::DENSE)?;
			clock("the same on the cores", t);
			for (x, y) in x.0.iter().zip(&y.0).filter(|t| t.0.dtype == "I8") {
				let d = x.data.iter().zip(&y.data).filter(|(a, b)| a != b).count();
				println!(
					"{}: {:.3} % of the codes differ",
					x.name,
					100.0 * d as f64 / x.data.len() as f64
				);
			}
		}
		// q4-same BF16_DIR CAL L ROUNDS: the card's float forward up to layer L, then L again and again,
		// what it makes compared with the first round bit by bit
		#[cfg(feature = "vulkan")]
		"q4-same" => {
			use cardbuild::flash::refm as fr;
			use cardbuild::qwen4::oncard::{OnCard, Raw};
			use cardbuild::qwen4::{self, cal::Cal};
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let num = |i: usize| a[i].parse::<usize>().map_err(|e| format!("q4-same: {e}"));
			let (l, rounds) = (num(3)?, num(4)?);
			let ids = qwen4::calibration(&ck)?;
			let mut c = Cal::open(&ck, std::path::Path::new(&a[2]), ids, l)?;
			let d = fr::Dims::of(&ck)?;
			let mut g = OnCard::new(d)?;
			let sum = |v: &[f32]| {
				v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
					(h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
				})
			};
			while c.at < l {
				let m = fr::load_layer(&ck, c.at)?;
				let raw = Raw::read(&ck, &d, &m.moe.pre)?;
				c.step_on(&mut g, &raw, &m)?;
				println!("into layer {}: {:016x}", c.at, sum(c.streams()));
			}
			let m = fr::load_layer(&ck, l)?;
			let raw = Raw::read(&ck, &d, &m.moe.pre)?;
			let mut first: Option<Vec<(&str, usize, Vec<f32>)>> = None;
			for r in 0..rounds {
				let mut c = c.clone();
				let i = c.step_on(&mut g, &raw, &m)?;
				let n = i.tokens;
				let x = c.streams().to_vec();
				let all = vec![
					("mixer in", n, i.proj),
					("inner values", n, i.mid_a),
					("mixer out", n, i.out),
					("inner values, MoE", n, i.mid_m),
					("MoE in", n, i.moe),
					("shared down in", n, i.sdown),
					("down moments", d.ne, i.gdown),
					("streams", n, x),
				];
				println!("round {r}: {:016x}", sum(&all[7].2));
				let Some(f) = &first else {
					first = Some(all);
					continue;
				};
				for ((w, n, x), (.., y)) in all.iter().zip(f) {
					let k = x.len() / n;
					let rows = x.chunks_exact(k).zip(y.chunks_exact(k)).enumerate();
					let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
					let d: Vec<usize> = rows
						.filter(|(_, (a, b))| bits(a) != bits(b))
						.map(|r| r.0)
						.collect();
					if let Some(t) = d.first() {
						println!("  {w}: {} of {n} rows differ, from {t} on", d.len());
					}
				}
			}
		}
		// q4-trial BF16_DIR CAL REF TEXT[,TEXT...] SCHEME...: the whole model on each TEXT,
		// quantized by each [`Trial`] layer by layer, and its logits
		"q4-trial" => {
			use cardbuild::flash::{refm as fr, refpts, refpts::Candidate as _};
			use cardbuild::qwen4;
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let r = refpts::Ref::open(std::path::Path::new(&a[3]))?;
			let ts = a[5..]
				.iter()
				.map(|s| Trial::parse(s))
				.collect::<Result<Vec<_>, _>>()?;
			let mut texts = a[4]
				.split(',')
				.map(|n| {
					let t = r.text(n)?;
					let (e, x) = (t.ngram()?, t.input(0)?);
					Ok((n, t, e, vec![x; ts.len()]))
				})
				.collect::<Result<Vec<_>, String>>()?;
			let ids = qwen4::calibration(&ck)?;
			let mut c = qwen4::cal::Cal::open(&ck, std::path::Path::new(&a[2]), ids, 0)?;
			for l in 0..r.d.nl {
				let t0 = std::time::Instant::now();
				let i = c.step(&ck, &fr::load_layer(&ck, l)?)?;
				let mut sets = Sets::default();
				for (j, t1) in ts.iter().enumerate() {
					let part = t1.calib.map(|n| i.first(n));
					let i = part.as_ref().unwrap_or(&i);
					let e = &c.ngram()[..i.tokens * r.d.w];
					let (m, ex) = sets.get(&ck, l, i, e, t1)?;
					for (_, t, e, xs) in &mut texts {
						One(m, ex, t1.act).layer(l, &mut xs[j], e, t.ids.len())?;
					}
				}
				eprintln!("layer {l}: {:.0} s", t0.elapsed().as_secs_f64());
			}
			for (n, t, _, xs) in &texts {
				for (x, spec) in xs.iter().zip(&a[5..]) {
					let h = fr::final_mix(&ck, x, t.ids.len())?;
					println!("{n}, {spec}: {}", refpts::check_hidden(&r, t, &h)?);
				}
			}
		}
		// q4-head REF TEXT [HEAD.safetensors]: what an int8 output head costs by itself, on the
		// reference's inputs
		"q4-head" => {
			use cardbuild::{flash::refpts, qwen4::weights};
			let r = refpts::Ref::open(std::path::Path::new(&a[1]))?;
			let t = r.text(&a[2])?;
			let (h, w) = (t.hidden(0, t.ids.len())?, r.d.w);
			for rot in [false, true] {
				let q = weights::int8(r.head()?, w, rot, None).float();
				let kl = refpts::check_head(&r, &t, &h, &q)?;
				println!("int8, {}: {kl}", cardbuild::qwen4::layer::basis(rot));
			}
			if let Some(f) = a.get(3) {
				let f = st::Checkpoint::open_file(std::path::Path::new(f))?;
				let rot = f.meta("basis") == Some("hadamard");
				let q = cardbuild::qwen4::layer::read_float(&f, "lm_head", rot)?;
				println!("the file: {}", refpts::check_head(&r, &t, &h, &q)?);
			}
		}
		// q4-ngram BF16_DIR OUT [REF]: OUT/ngram.bf16, the n-gram table on a fast
		// disk; its rows against those of REF's texts
		"q4-ngram" => {
			use cardbuild::flash::{refm as fr, refpts};
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let table = cardbuild::qwen4::ngram(&ck, std::path::Path::new(&a[2]))?;
			if let Some(r) = a.get(3) {
				let r = refpts::Ref::open(std::path::Path::new(r))?;
				for n in ["short", "long", "deep"] {
					let (t, t0) = (r.text(n)?, std::time::Instant::now());
					let ids = fr::ngram_ids(&fr::ngram_hash(&ck)?, &t.ids);
					let e = fr::ngram_rows(&ck, &table, &ids)?;
					let dt = t0.elapsed().as_secs_f64();
					if e != t.ngram()? {
						return Err(format!("{n}: other rows than the reference's"));
					}
					println!("{n}: {} rows equal, read in {dt:.1} s", ids.len() * 16);
				}
			}
		}
		// q4-build BF16_DIR OUT card|cores SPEC [L...]: layers L (default: all, the final mixer and
		// the MTP layer too) quantized (`qwen4::layers`), the routed experts by `gptq` or as a SPEC of
		// `q4-round` says
		"q4-build" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			use cardbuild::qwen4::{self, rounding};
			let ls: Vec<usize> = a[5..].iter().map(|v| v.parse().unwrap()).collect();
			let (out, t0) = (std::path::Path::new(&a[2]), std::time::Instant::now());
			let mut how = qwen4::How::of(qwen4::Model::of(&ck)?, a[3] == "card");
			how.experts = rounding::Rounding::parse(&a[4])?;
			let log = &mut |m: &str| println!("{:6.0} s  {m}", t0.elapsed().as_secs_f64());
			match ls.is_empty() {
				true => qwen4::all(&ck, out, &how, log)?,
				false => qwen4::layers(&ck, out, &|l| ls.contains(&l), &how, log)?,
			}
			log("done");
		}
		// q4-counts REF OUT: REF's expert counts taken from a build, after one on
		// other calibration texts
		"q4-counts" => {
			let (dir, out) = (std::path::Path::new(&a[1]), std::path::Path::new(&a[2]));
			let r = cardbuild::flash::refpts::Ref::open(dir)?;
			let mut b = Vec::new();
			for l in 0..=r.d.nl {
				let p = match l == r.d.nl {
					true => out.join("mtp.safetensors"),
					false => cardbuild::qwen4::layer_path(out, l),
				};
				let c = st::Checkpoint::open_file(&p)?.vec("experts.count", r.d.ne)?;
				b.extend(c.iter().flat_map(|&c| (c as u64).to_le_bytes()));
			}
			cardbuild::qwen4::cal::put(&dir.join("counts.u64"), &b)?;
		}
		// q4-experts REF TEXT FROM [SHARE...]: decode TEXT from token FROM on
		// with that share of the experts in VRAM, by how the set is chosen
		"q4-experts" => {
			use cardbuild::flash::expuse::{simulate, Policy};
			let r = cardbuild::flash::refpts::Ref::open(std::path::Path::new(&a[1]))?;
			let t = r.text(&a[2])?;
			let from: usize = a[3].parse().map_err(|_| "q4-experts: FROM is a number")?;
			let mut shares = a[4..]
				.iter()
				.map(|v| v.parse::<f64>().map_err(|_| format!("not a share: {v}")))
				.collect::<Result<Vec<_>, _>>()?;
			if shares.is_empty() {
				shares = vec![0.65, 0.73, 0.8];
			}
			let n = r.d.nl * r.d.ne;
			let counts = &r.counts()?[..n];
			// every calibration token reads `topk` experts a layer
			let tokens = counts[..r.d.ne].iter().sum::<u64>() as f64 / r.d.topk as f64;
			let prior: Vec<f64> = counts.iter().map(|&c| c as f64 / tokens).collect();
			let mut reads = vec![Vec::new(); t.ids.len()];
			for l in 0..r.d.nl {
				for (v, p) in reads.iter_mut().zip(t.routes(l)?) {
					v.extend(p.iter().map(|p| (l * r.d.ne) as u32 + p.0 as u32));
				}
			}
			if from >= reads.len() {
				return Err(format!("q4-experts: {} has {} tokens", a[2], reads.len()));
			}
			let each = (r.d.nl * r.d.topk) as f64;
			for s in shares {
				let room = (s * n as f64) as usize;
				println!("{}, tokens {from}.., {room} of {n} experts in VRAM:", a[2]);
				for p in [
					Policy::Fixed,
					Policy::Prompt,
					Policy::Hindsight,
					Policy::Recent,
					Policy::Decayed(64.0),
					Policy::Decayed(512.0),
					Policy::Decayed(4096.0),
				] {
					let u = simulate(&reads, &prior, room, from, p);
					println!(
						"  {:<16} {:>5.2} misses a token ({:>5.2} % of the reads), {:>5.2} swaps a token, {:>4} before the first",
						format!("{p:?}"),
						u.misses,
						100.0 * u.misses / each,
						u.swaps,
						u.refill
					);
				}
			}
		}
		// q4-check REF TEXT layers BF16_DIR [L...]: the float model's layers
		// (the MTP layer is the last number + 1), each on the reference's input
		// q4-check REF TEXT run BF16_DIR: the float model's layers in sequence
		// and its logits, then the MTP layer's
		// (both with NB_ACT8=gu,down,dense,rot: MatMul inputs rounded to int8
		// per token, `flash::refm::Act8`; NB_EXPERTS=q4k or
		// GROUP: the routed experts' weights rounded, `qwen4::weights::Round`)
		// q4-check REF TEXT quant OUT L...: the quantized layers of a build,
		// activations rounded as the prefill does (or by NB_ACT8, "" = float)
		// q4-check REF TEXT model OUT: the whole build, from the token ids to the
		// logits, then its MTP layer; activations as for `quant`
		// q4-check REF TEXT logits FILE.f32 [P0]: logits `[n][vocab]` of the
		// text's positions from P0 on (default: the last n)
		"q4-check" => {
			use cardbuild::{flash::refpts, qwen4::weights::Round};
			let r = refpts::Ref::open(std::path::Path::new(&a[1]))?;
			let t = r.text(&a[2])?;
			let num = |v: &String| v.parse::<usize>().map_err(|_| format!("not a number: {v}"));
			let path = std::path::Path::new(&a[4]);
			let float = || {
				let act = std::env::var("NB_ACT8").unwrap_or_default();
				Ok::<_, String>(refpts::Float {
					ck: st::Checkpoint::open(path)?,
					act8: cardbuild::flash::refm::Act8::parse(&act)?,
					round: match std::env::var("NB_EXPERTS").as_deref() {
						Ok("q4k") => Some(Round::Q4k),
						Ok(g) => Some(Round::Int4(g.parse().map_err(|_| "NB_EXPERTS=q4k|GROUP")?)),
						Err(_) => None,
					},
					turns: t.turns(),
				})
			};
			let build = || {
				let mut c = cardbuild::qwen4::Quantized::open(path)?;
				c.turns = t.turns();
				if let Ok(v) = std::env::var("NB_ACT8") {
					c.act8 = cardbuild::flash::refm::Act8::parse(&v)?;
				}
				Ok::<_, String>(c)
			};
			let run = |c: &mut dyn refpts::Candidate| {
				let (kl, x) = refpts::check_run(&r, &t, c, &mut |l, p| println!("layer {l}: {p}"))?;
				println!("{kl}");
				let own = refpts::check_mtp(&r, &t, c, None)?;
				println!("MTP layer on the reference's streams: {own}");
				let own = refpts::check_mtp(&r, &t, c, Some(&x))?;
				println!("MTP layer on its own model's streams: {own}");
				Ok::<_, String>(())
			};
			match a[3].as_str() {
				"layers" => {
					let mut c = float()?;
					let mut ls = a[5..].iter().map(num).collect::<Result<Vec<_>, _>>()?;
					if ls.is_empty() {
						ls = (0..=r.d.nl).collect();
					}
					for l in ls {
						println!("layer {l}: {}", refpts::check_layer(&t, &mut c, l)?);
					}
				}
				"quant" => {
					let mut c = build()?;
					for l in a[5..].iter().map(num) {
						let l = l?;
						let p = refpts::check_layer(&t, &mut c, l)?;
						let gate = if p.pass() { "passed" } else { "FAILED" };
						println!("layer {l}: {p}: layer gate {gate}");
					}
				}
				"run" => run(&mut float()?)?,
				"model" => run(&mut build()?)?,
				"logits" => {
					let p0 = a.get(5).map(num).transpose()?;
					println!("{}", refpts::check_logits(&r, &t, path, p0)?);
				}
				m => return Err(format!("q4-check: no mode {m}")),
			}
		}
		// ref BF16_DIR IDS TRUTH.f32 [layers]: float forward vs truth logits
		"ref" => {
			let ck = st::Checkpoint::open(std::path::Path::new(&a[1]))?;
			let ids: Vec<u32> = std::fs::read_to_string(&a[2])
				.map_err(|e| e.to_string())?
				.split_whitespace()
				.map(|v| v.parse().unwrap())
				.collect();
			let s = ids.len();
			let all = refm::Dims::of(&ck)?.nl;
			let nl: usize = a.get(4).map(|v| v.parse().unwrap()).unwrap_or(all);
			let mut x = refm::embed(&ck, &ids)?;
			let dump = |l: usize, x: &[f32]| {
				if let Ok(d) = std::env::var("NB_DUMP") {
					std::fs::write(
						format!("{d}/x{l}.f32"),
						x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
					)
					.unwrap();
				}
			};
			dump(0, &x);
			let t0 = std::time::Instant::now();
			for l in 0..nl {
				let t = std::time::Instant::now();
				let layer = refm::load_layer(&ck, l)?;
				let tl = t.elapsed().as_secs_f64();
				let t = std::time::Instant::now();
				x = refm::forward(&layer, &x, s).0;
				dump(l + 1, &x);
				let rms =
					(x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
				eprintln!(
					"layer {l}: load {tl:.1} s, forward {:.1} s, rms {rms:.4}",
					t.elapsed().as_secs_f64()
				);
			}
			eprintln!("{nl} layers in {:.0} s", t0.elapsed().as_secs_f64());
			kl_vs_truth(&ck, &x, s, &a[3])?;
		}
		// gptq DIR n k: DIR/{w,h,s}.f32 (rotated weight, rotated Hessian, scales), q.i8 (reference codes)
		"gptq" => {
			let (n, k): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
			let rd = |f: &str| -> Vec<f32> {
				std::fs::read(format!("{}/{f}", a[1]))
					.unwrap()
					.chunks_exact(4)
					.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
					.collect()
			};
			let (w, h, sref) = (rd("w.f32"), rd("h.f32"), rd("s.f32"));
			let qref: Vec<i8> = std::fs::read(format!("{}/q.i8", a[1]))
				.unwrap()
				.iter()
				.map(|&b| b as i8)
				.collect();
			let t = std::time::Instant::now();
			let sc = cardbuild::gptq::row_scales(&w, n, k);
			let ds = sc
				.iter()
				.zip(&sref)
				.filter(|(a, b)| (**a - **b).abs() > 1e-6 * b.abs())
				.count();
			eprintln!(
				"scales {:.2} s, {ds} of {n} differ",
				t.elapsed().as_secs_f64()
			);
			let t = std::time::Instant::now();
			let f = cardbuild::gptq::factor(h.clone(), k)?;
			eprintln!("factor {:.2} s", t.elapsed().as_secs_f64());
			let t = std::time::Instant::now();
			let q = cardbuild::gptq::gptq(w.clone(), n, &f, &sref);
			eprintln!("gptq {:.2} s", t.elapsed().as_secs_f64());
			let same = q.iter().zip(&qref).filter(|(a, b)| a == b).count();
			// Hessian-weighted error tr(D H D^T) of both
			let err = |q: &[i8]| -> f64 {
				let d: Vec<f32> = (0..n * k)
					.map(|i| q[i] as f32 * sref[i / k] - w[i])
					.collect();
				let dh = la::linear(&d, n, k, &h, k);
				d.iter().zip(&dh).map(|(a, b)| *a as f64 * *b as f64).sum()
			};
			let rt = cardbuild::gptq::rtn(&w, n, k, &sref);
			println!(
				"codes equal {:.2} %; error ours {:.5e} ref {:.5e} rtn {:.5e}",
				100.0 * same as f64 / q.len() as f64,
				err(&q),
				err(&qref),
				err(&rt)
			);
		}
		_ => {
			return Err("nbcheck ref | gptq | flash-ref | build | 27-* | muse-* | q4-* ...".into())
		}
	}
	Ok(())
}
