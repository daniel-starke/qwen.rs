//! Text to image and edits with MiniMax-H3-Image on the discrete GPU (an
//! `image.card`): references through the VAE encoder (a posterior sample
//! each) and the text encoder's vision tower, the text encoder, the token
//! refiner once, 6 transformer passes over the whole packed sequence (one
//! output head per step), the tiled VAE decoder, and the Lanczos resize back
//! to the requested size when the canvas is larger.

use super::config::{bound_short_edge, Config, PIXEL_MEAN, PIXEL_STD};
#[cfg(feature = "vulkan")]
use super::config::{canvas, REF_T};
#[cfg(feature = "vulkan")]
use super::dit::Rope;
#[cfg(feature = "vulkan")]
use super::layout;
#[cfg(feature = "vulkan")]
use super::vae::{to_rgb8, Vae};
use crate::cond::Cond;
use crate::job::ImageSrc;
#[cfg(feature = "vulkan")]
use crate::job::{Options, Output};
use crate::rng::TorchGen;
#[cfg(feature = "vulkan")]
use crate::te::TextEncoder;
#[cfg(feature = "vulkan")]
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicUsize;
#[cfg(feature = "vulkan")]
use std::sync::atomic::Ordering;
#[cfg(feature = "vulkan")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "vulkan")]
use std::time::Instant;

/// The pipeline's default `min_generation_area` (4 MP): a smaller request
/// is generated on a canvas of this area and resized back.
pub const MIN_AREA: usize = 2048 * 2048;

/// The largest canvas a job may ask for (the model is trained up to ~20 MP).
pub const MAX_AREA: usize = 4096 * 4096;

/// The canvas floor in pixels when not 0 (the image gate's small canvases;
/// `QWEN_IMAGE_MIN_AREA` likewise).
pub static MIN_AREA_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Most references an edit takes.
pub const MAX_IMAGES: usize = 16;

/// The default canvas side (2048 x 2048 = [`MIN_AREA`]).
pub const DEFAULT_SIDE: usize = 2048;

/// Short-edge bounds of a reference for the VAE and for the vision tower.
const VAE_EDGE: (usize, usize) = (1024, 2048);
const VISION_EDGE: (usize, usize) = (1024, 1024);

#[cfg(feature = "vulkan")]
pub struct Model {
	pub cfg: Config,
	pub dir: PathBuf,
	/// The tokenizer and the embeddings.
	te: TextEncoder,
	card: Mutex<OnCard>,
	pub load_secs: f64,
}

/// The parts on the discrete GPU. They keep their weights in RAM and no VRAM between
/// jobs.
#[cfg(feature = "vulkan")]
pub struct OnCard {
	pub card: offload::card::Card,
	pub te: crate::cardte::CardTe,
	pub dit: super::carddit::CardDit,
	pub vae: Arc<super::cardvae::CardVae>,
	/// the tower's file; its deepstack mergers, its position grid and itself, read by
	/// the first edit
	vision: Option<PathBuf>,
	tower: Option<(usize, Vec<f32>, chat::vision::Tower)>,
}

#[cfg(feature = "vulkan")]
impl OnCard {
	/// The parts of `image.card` `c` (without `te` / `dit` the checkpoint's as f16).
	pub fn load(
		c: &crate::config::CardCfg,
		cfg: &Config,
		te: &TextEncoder,
		mut progress: impl FnMut(&str, usize, usize),
	) -> Result<OnCard, String> {
		use crate::cardte::CardTe;
		let card = offload::card::Card::new(None)?;
		let (ts, _) = cfg.schedule();
		let dit = super::carddit::CardDit::load(
			&card,
			&c.checkpoint,
			c.dit.as_deref(),
			&cfg.dit,
			&ts,
			|l| progress("load transformer", l + 1, cfg.dit.layers),
		)?;
		let te = match &c.te {
			Some(d) => CardTe::open(&card, &cfg.te, d)?,
			None => CardTe::float(&card, te, |l| {
				progress("load text encoder", l + 1, cfg.te.layers)
			})?,
		};
		Ok(OnCard {
			vae: Arc::new(super::cardvae::CardVae::new(&card, &cfg.vae)?),
			card,
			te,
			dit,
			vision: c.vision.clone(),
			tower: None,
		})
	}

	/// The references through the vision tower.
	pub fn vision_rows(
		&mut self,
		dir: &Path,
		te: &TextEncoder,
		conds: &[Cond],
	) -> Result<crate::te::VisionRows, String> {
		if self.tower.is_none() {
			let p = self.vision.as_ref();
			let p = p.ok_or("an edit needs the vision tower: image.card names none")?;
			let (c, pos) = chat::vision::describe(p)?;
			let t = chat::vision::Tower::load(&self.card, p)?;
			self.tower = Some((c.deep.len(), pos, t));
		}
		let (deep, pos, t) = self.tower.as_mut().ok_or("no tower")?;
		crate::cond::vision_rows_card(dir, &te.ck, conds, (t, *deep, pos))
	}

	/// The text encoder's rows of `ids`.
	pub fn encode(
		&mut self,
		te: &TextEncoder,
		ids: &[u32],
		vis: Option<&crate::te::VisionRows>,
	) -> Result<Vec<f32>, String> {
		let r = crate::cardte::Rows::new(te, ids, vis)?;
		self.te.pass(&r, 0..te.cfg.layers, None)
	}

	/// A reference's latents: the VAE encoder's posterior sample off `gen`, rounded to f16.
	pub fn reference(
		&self,
		vae: &Vae,
		cfg: &Config,
		r: &Reference,
		gen: &mut TorchGen,
	) -> Result<(Vec<f32>, usize, usize), String> {
		let (chw, ph, pw) = reference_pixels(cfg, r);
		let (m, mh, mw) = self.vae.encode(vae, &chw, ph, pw)?;
		Ok(sample_latents(cfg, &m, mh, mw, gen))
	}
}

/// One reference after the pipeline's preparation.
pub struct Reference {
	/// RGB `(w, h, bytes)` resized for the VAE (cropped to whole VAE cells
	/// by [`encode_reference`]).
	pub vae: (usize, usize, Vec<u8>),
	/// The vision tower's copy.
	pub vision: Cond,
}

impl Reference {
	pub fn new(src: &ImageSrc) -> Result<Reference, String> {
		let (w, h, rgba) = match src {
			ImageSrc::Path(p) => imgio::load_rgba(&p.to_string_lossy())
				.map_err(|e| format!("{}: {e}", p.display()))?,
			ImageSrc::Rgba(w, h, px) => (*w, *h, px.clone()),
		};
		if w == 0 || h == 0 || rgba.len() != w * h * 4 {
			return Err(format!(
				"reference image: {w}x{h} with {} bytes",
				rgba.len()
			));
		}
		// PIL's convert("RGB") drops the alpha channel
		let rgb: Vec<u8> = rgba
			.chunks_exact(4)
			.flat_map(|p| [p[0], p[1], p[2]])
			.collect();
		let resize = |(lo, hi): (usize, usize)| {
			let (nw, nh) = bound_short_edge(w, h, lo, hi);
			let px = if (nw, nh) == (w, h) {
				rgb.clone()
			} else {
				imgio::pil::resample(&rgb, 3, w, h, nw, nh, imgio::pil::Filter::Lanczos)
			};
			(nw, nh, px)
		};
		let vae = resize(VAE_EDGE);
		let (vw, vh, vpx) = resize(VISION_EDGE);
		let rgba: Vec<u8> = vpx
			.chunks_exact(3)
			.flat_map(|p| [p[0], p[1], p[2], 255])
			.collect();
		Ok(Reference {
			vae,
			vision: Cond {
				orig: (w, h),
				w: vw,
				h: vh,
				rgba,
			},
		})
	}
}

#[cfg(feature = "vulkan")]
fn timing() -> bool {
	std::env::var("QWEN_IMAGE_TIMING").is_ok_and(|v| v == "1")
}

#[cfg(feature = "vulkan")]
impl Model {
	/// True when `path` is a MiniMax-H3-Image `image.card`.
	pub fn is_model(path: &Path) -> bool {
		super::config::card_checkpoint(path).is_some()
	}

	/// [`crate::card::Layers::bf16`] everywhere: the image gate's float noise.
	pub fn round_to_bf16(&self) -> Result<(), String> {
		let mut c = self.card.lock().unwrap_or_else(|e| e.into_inner());
		if c.te.layers.fmt != crate::card::Fmt::F16 {
			return Err("only the checkpoint's own weights can".into());
		}
		c.te.layers.bf16 = true;
		c.dit.round_to_bf16()
	}

	/// Load an `image.card` (without `te` / `dit` the checkpoint's weights as
	/// f16); `progress(stage, step, steps)` per layer.
	pub fn load(
		path: &Path,
		mut progress: impl FnMut(&str, usize, usize),
	) -> Result<Model, String> {
		let t = Instant::now();
		let cc = crate::config::CardCfg::parse(path)?;
		let dir = cc.checkpoint.as_path();
		let cfg = Config::load(dir)?;
		let te = TextEncoder::open(dir, &cfg.te)?;
		let m = OnCard::load(&cc, &cfg, &te, &mut progress)?;
		Ok(Model {
			dir: dir.to_path_buf(),
			te,
			card: Mutex::new(m),
			load_secs: t.elapsed().as_secs_f64(),
			cfg,
		})
	}

	/// Bytes of the resident weights (text encoder, transformer).
	pub fn resident_bytes(&self) -> (usize, usize) {
		let c = self.card.lock().unwrap_or_else(|e| e.into_inner());
		(
			c.te.layers.resident(),
			c.dit.resident_bytes() + c.vae.resident_bytes(),
		)
	}

	pub fn backend(&self) -> &'static str {
		"discrete GPU (trellis code)"
	}

	/// The default size of a job: [`DEFAULT_SIDE`] square, or the last
	/// reference's aspect at [`MIN_AREA`] for an edit.
	pub fn default_size(&self, images: &[ImageSrc]) -> Result<(usize, usize), String> {
		let Some(last) = images.last() else {
			return Ok((DEFAULT_SIDE, DEFAULT_SIDE));
		};
		let (w, h) = match last {
			ImageSrc::Path(p) => {
				let (w, h, _) = imgio::load_rgba(&p.to_string_lossy())
					.map_err(|e| format!("{}: {e}", p.display()))?;
				(w, h)
			}
			ImageSrc::Rgba(w, h, _) => (*w, *h),
		};
		Ok(crate::cond::dims(MIN_AREA as f64, w as f64 / h as f64))
	}

	/// Generate one image. `progress(stage, step, steps)` before each
	/// denoising step and stage.
	pub fn generate(
		&self,
		o: &Options,
		mut progress: impl FnMut(&str, usize, usize),
	) -> Result<Output, String> {
		let (cfg, dir) = (&self.cfg, self.dir.as_path());
		let c = &cfg.dit;
		let canceled = || {
			if o.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
				Err("canceled".to_string())
			} else {
				Ok(())
			}
		};
		if o.images.len() > MAX_IMAGES {
			return Err(format!(
				"{} reference images: an edit takes at most {MAX_IMAGES}",
				o.images.len()
			));
		}
		if o.steps != 0 && o.steps != c.pdd_heads {
			return Err(format!(
				"steps {}: MiniMax-H3-Image runs a fixed {} steps (one output head each)",
				o.steps, c.pdd_heads
			));
		}
		if o.noise.is_some() {
			return Err("MiniMax-H3-Image: explicit initial noise is not supported".into());
		}
		let refs: Vec<Reference> = o
			.images
			.iter()
			.map(Reference::new)
			.collect::<Result<_, _>>()?;
		let (width, height) = match (o.width, o.height) {
			(0, 0) => self.default_size(&o.images)?,
			(w, h) => (w, h),
		};
		// QWEN_IMAGE_MIN_AREA: the canvas floor in pixels (the reference dumps' small canvases)
		let min_area = match MIN_AREA_OVERRIDE.load(Ordering::Relaxed) {
			0 => std::env::var("QWEN_IMAGE_MIN_AREA")
				.ok()
				.and_then(|v| v.parse::<usize>().ok())
				.map_or(MIN_AREA, |a| a.clamp(1024, MAX_AREA)),
			a => a.clamp(1024, MAX_AREA),
		};
		let (ch, cw) = canvas(height, width, min_area);
		if ch * cw > MAX_AREA {
			return Err(format!("size {width}x{height}: at most {MAX_AREA} pixels"));
		}
		let ratio = cfg.vae.ratio();
		let (lh, lw) = (ch / ratio, cw / ratio);
		let mut gen = TorchGen::new(o.seed);
		let t0 = Instant::now();
		let tenc = &self.te;
		let mut m = self.card.lock().unwrap_or_else(|e| e.into_inner());
		let m = &mut *m;
		let vae = Vae::open(dir, &cfg.vae)?;
		let (halves, edit) = (m.vae.clone(), !refs.is_empty());
		let (rows, r0, [t_te, t_venc, t_dit]) = std::thread::scope(|threads| {
			// (an error shows when a half asks for its weights again)
			threads.spawn(|| {
				(0..2).try_for_each(|i| match i == 1 || edit {
					true => halves.ready(&vae, i),
					false => Ok(()),
				})
			});
			progress("text encoder", 0, 0);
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
					Some(m.vision_rows(dir, tenc, &conds)?)
				}
			};
			let pads: Vec<usize> = vis
				.as_ref()
				.map_or_else(Vec::new, |v| v.grids.iter().map(|&(r, c)| r * c).collect());
			let (ids, tags) = super::te::presentation(&tenc.tok, &o.prompt, &pads)?;
			let hidden = m.encode(tenc, &ids, vis.as_ref())?;
			drop(vis);
			canceled()?;
			let t_te = t0.elapsed().as_secs_f64();

			let t1 = Instant::now();
			let mut ref_lat = Vec::with_capacity(refs.len());
			if !refs.is_empty() {
				progress("vae encoder", 0, 0);
				for r in &refs {
					ref_lat.push(m.reference(&vae, cfg, r, &mut gen)?);
					canceled()?;
				}
			}
			drop(refs);
			let t_venc = t1.elapsed().as_secs_f64();

			let t2 = Instant::now();
			let shapes: Vec<(usize, usize)> = ref_lat.iter().map(|&(_, h, w)| (h, w)).collect();
			let lay = layout::build(c, &tags, &shapes, (lh, lw));
			let rope = Rope::new(c, &lay.pos);
			let noise = gen.randn(c.in_ch * lh * lw);
			let target = layout::patchify(&noise, c.in_ch, lh, lw, c.patch);
			let mut rows = Vec::with_capacity((lay.refs + lay.target) * c.patch_dim());
			for (lat, h, w) in &ref_lat {
				let n = gen.randn(lat.len());
				let t = REF_T;
				let noised: Vec<f32> = lat
					.iter()
					.zip(&n)
					.map(|(&x, &e)| t * x + (1.0 - t) * e)
					.collect();
				rows.extend(layout::patchify(&noised, c.in_ch, *h, *w, c.patch));
			}
			drop(ref_lat);
			let r0 = rows.len();
			rows.extend(target);
			let (ts, sg) = cfg.schedule();
			m.dit.begin(&lay, &rope)?;
			let r = (|| {
				m.dit.text(&hidden)?;
				for (i, &tt) in ts.iter().enumerate() {
					canceled()?;
					progress("denoise", i + 1, ts.len());
					let ti = Instant::now();
					let v = m.dit.velocity(i, tt, &rows)?;
					let dt = sg[i] - sg[i + 1];
					rows[r0..]
						.iter_mut()
						.zip(&v)
						.for_each(|(x, &vv)| *x += dt * vv);
					if timing() {
						eprintln!("[h3] step {i}: {:.2} s", ti.elapsed().as_secs_f64());
					}
				}
				Ok::<(), String>(())
			})();
			m.dit.end();
			r?;
			drop(hidden);
			let t_dit = t2.elapsed().as_secs_f64();
			Ok::<_, String>((rows, r0, [t_te, t_venc, t_dit]))
		})?;
		canceled()?;

		progress("vae", 0, 0);
		let t3 = Instant::now();
		let mut z = layout::unpatchify(&rows[r0..], c.in_ch, lh, lw, c.patch);
		drop(rows);
		let p = lh * lw;
		for (chn, (&s, &mu)) in cfg.vae.std.iter().zip(&cfg.vae.mean).enumerate() {
			z[chn * p..(chn + 1) * p]
				.iter_mut()
				.for_each(|v| *v = *v * s + mu);
		}
		let (img, oh, ow) = m.vae.decode(&vae, &z, lh, lw)?;
		let mut rgb = to_rgb8(&img, oh, ow);
		if (oh, ow) != (height, width) {
			rgb = imgio::pil::resample(&rgb, 3, ow, oh, width, height, imgio::pil::Filter::Lanczos);
		}
		let t_vae = t3.elapsed().as_secs_f64();
		if timing() {
			eprintln!("[h3] card: text encoder {t_te:.2} s, VAE encoder {t_venc:.2} s, transformer {t_dit:.2} s, VAE decoder {t_vae:.2} s");
		}
		Ok(Output {
			width,
			height,
			rgba: rgb
				.chunks_exact(3)
				.flat_map(|p| [p[0], p[1], p[2], 255])
				.collect(),
			seed: o.seed,
			secs: [t_te, t_venc, t_dit, t_vae],
		})
	}
}

/// The VAE encoder's input of a reference: cropped at the top left to
/// whole VAE cells, ImageNet-normalized, channel-major `[3][h][w]`.
pub fn reference_pixels(cfg: &Config, r: &Reference) -> (Vec<f32>, usize, usize) {
	let ratio = cfg.vae.ratio();
	let (w, h, px) = (r.vae.0, r.vae.1, &r.vae.2);
	let (ph, pw) = (h / ratio * ratio, w / ratio * ratio);
	let mut chw = vec![0f32; 3 * ph * pw];
	for y in 0..ph {
		for x in 0..pw {
			for c in 0..3 {
				chw[(c * ph + y) * pw + x] =
					(px[(y * w + x) * 3 + c] as f32 / 255.0 - PIXEL_MEAN[c]) / PIXEL_STD[c];
			}
		}
	}
	(chw, ph, pw)
}

/// The normalized latents of moments `m` (`[2 latent][mh][mw]`): a
/// posterior sample off `gen` (drawn over the whole latent), rounded to f16,
/// cropped to whole patches.
pub fn sample_latents(
	cfg: &Config,
	m: &[f32],
	mh: usize,
	mw: usize,
	gen: &mut TorchGen,
) -> (Vec<f32>, usize, usize) {
	let z = cfg.vae.latent;
	let n = gen.randn(z * mh * mw);
	let p = cfg.dit.patch;
	let (lh, lw) = (mh / p * p, mw / p * p);
	let mut lat = vec![0f32; z * lh * lw];
	for c in 0..z {
		for y in 0..lh {
			for x in 0..lw {
				let i = (c * mh + y) * mw + x;
				let mean = m[i];
				let logvar = m[z * mh * mw + i].clamp(-30.0, 20.0);
				let s = mean + (0.5 * logvar).exp() * n[i];
				let s = quant::fp16_to_f32(quant::f32_to_fp16(s));
				lat[(c * lh + y) * lw + x] = (s - cfg.vae.mean[c]) / cfg.vae.std[c];
			}
		}
	}
	(lat, lh, lw)
}
