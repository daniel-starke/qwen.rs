//! Text to image and edits on the discrete GPU (an `image.card`): encode the
//! prompt (with the condition images through the vision tower), encode the
//! condition images with the VAE, denoise the latents over the schedule
//! (prefix K / V once, the target rows per step), decode.

#[cfg(feature = "vulkan")]
use super::cond;
#[cfg(feature = "vulkan")]
use super::config::Config;
#[cfg(feature = "vulkan")]
use super::dit::{layout, Rope};
#[cfg(feature = "vulkan")]
use super::sched::Schedule;
#[cfg(feature = "vulkan")]
use super::vae::{to_rgba8, Vae};
#[cfg(feature = "vulkan")]
use crate::cond::Cond;
#[cfg(feature = "vulkan")]
use crate::job::{mem_gb, ImageSrc, Options, Output};
#[cfg(feature = "vulkan")]
use crate::te::TextEncoder;
#[cfg(feature = "vulkan")]
use std::path::{Path, PathBuf};
#[cfg(feature = "vulkan")]
use std::sync::atomic::Ordering;
#[cfg(feature = "vulkan")]
use std::time::Instant;

/// The seed's initial noise as the pipeline draws it (`randn` of shape
/// `(1, 1, z, h, w)`), token-major `[h w][z]`.
pub fn noise(seed: u64, z: usize, h: usize, w: usize) -> Vec<f32> {
	let n = crate::rng::torch_randn(seed, z * h * w);
	let mut t = vec![0f32; n.len()];
	for c in 0..z {
		for p in 0..h * w {
			t[p * z + c] = n[c * h * w + p];
		}
	}
	t
}

/// The model held between jobs: an `image.card`'s parts on the discrete GPU,
/// their weights in RAM; the vision tower and the VAE's weights are read from
/// the checkpoint per job.
#[cfg(feature = "vulkan")]
pub struct Model {
	pub cfg: Config,
	/// The checkpoint directory.
	pub dir: PathBuf,
	/// The tokenizer and the embeddings.
	te: TextEncoder,
	card: std::sync::Mutex<OnCard>,
	/// Seconds the load took.
	pub load_secs: f64,
}

/// The parts on the discrete GPU. They keep their weights in RAM and no VRAM
/// between jobs.
#[cfg(feature = "vulkan")]
pub struct OnCard {
	pub card: offload::card::Card,
	pub te: crate::cardte::CardTe,
	pub dit: super::carddit::CardDit,
	pub vae: std::sync::Arc<super::cardvae::CardVae>,
	/// the tower's file; its configuration, its position grid and itself, read by
	/// the first edit
	vision: Option<PathBuf>,
	tower: Option<(usize, Vec<f32>, chat::vision::Tower)>,
}

#[cfg(feature = "vulkan")]
impl OnCard {
	pub fn load(
		c: &crate::config::CardCfg,
		cfg: &Config,
		te: &TextEncoder,
		mut progress: impl FnMut(&str, usize, usize),
	) -> Result<OnCard, String> {
		use crate::cardte::CardTe;
		let card = offload::card::Card::new(None)?;
		let dit = super::carddit::CardDit::load(&card, c, &cfg.dit, |l| {
			progress("load transformer", l + 1, cfg.dit.layers)
		})?;
		let te = match &c.te {
			Some(d) => CardTe::open(&card, &cfg.te, d)?,
			None => CardTe::float(&card, te, |l| {
				progress("load text encoder", l + 1, cfg.te.layers)
			})?,
		};
		Ok(OnCard {
			vae: std::sync::Arc::new(super::cardvae::CardVae::new(card.clone())?),
			card,
			te,
			dit,
			vision: c.vision.clone(),
			tower: None,
		})
	}

	/// The condition images through the vision tower.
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
}

#[cfg(feature = "vulkan")]
impl Model {
	/// True when `path` is something [`Self::load`] takes: an `image.card`.
	pub fn is_model(path: &Path) -> bool {
		is_card(path)
	}

	/// Load an `image.card`; `progress(stage, step, steps)` per layer.
	pub fn load(
		path: &Path,
		mut progress: impl FnMut(&str, usize, usize),
	) -> Result<Model, String> {
		let t = Instant::now();
		let cc = crate::config::CardCfg::parse(path)?;
		let dir = cc.checkpoint.as_path();
		let cfg = Config::load(dir)?;
		let te = TextEncoder::open(dir, &cfg.te)?;
		let card = std::sync::Mutex::new(OnCard::load(&cc, &cfg, &te, &mut progress)?);
		Ok(Model {
			dir: dir.to_path_buf(),
			te,
			card,
			load_secs: t.elapsed().as_secs_f64(),
			cfg,
		})
	}

	/// Bytes of the resident weights (text encoder, transformer).
	pub fn resident_bytes(&self) -> (usize, usize) {
		let c = self.card.lock().unwrap_or_else(|e| e.into_inner());
		(c.te.layers.resident(), c.dit.resident_bytes())
	}

	/// Compute in bf16 from now on ([`crate::card::Layers::bf16`]).
	pub fn round_to_bf16(&self) -> Result<(), String> {
		let mut c = self.card.lock().unwrap();
		if c.te.layers.fmt != crate::card::Fmt::F16 || c.dit.layers.fmt != crate::card::Fmt::F16 {
			return Err("only the checkpoint's own weights can".into());
		}
		(c.te.layers.bf16, c.dit.layers.bf16) = (true, true);
		Ok(())
	}

	/// What runs the transformer, for the log.
	pub fn backend(&self) -> &'static str {
		"the discrete GPU"
	}

	/// Generate one image. `progress(stage, step, steps)` is called before
	/// each denoising step and stage.
	pub fn generate(
		&self,
		o: &Options,
		mut progress: impl FnMut(&str, usize, usize),
	) -> Result<Output, String> {
		let (cfg, dir) = (&self.cfg, self.dir.as_path());
		let canceled = || {
			if o.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
				Err("canceled".to_string())
			} else {
				Ok(())
			}
		};
		if o.images.len() > MAX_IMAGES {
			return Err(format!(
				"{} condition images: an edit takes at most {MAX_IMAGES}",
				o.images.len()
			));
		}
		let conds: Vec<Cond> = o
			.images
			.iter()
			.map(|src| match src {
				ImageSrc::Path(p) => {
					Cond::load(p, o.resolution).map_err(|e| format!("{}: {e}", p.display()))
				}
				ImageSrc::Rgba(w, h, px) => Cond::new(*w, *h, px, o.resolution),
			})
			.collect::<Result<_, _>>()?;
		let (width, height) = match (o.width, o.height) {
			(0, 0) => cond::target(&conds, o.resolution).unwrap_or((o.resolution, o.resolution)),
			(w, h) => (w, h),
		};
		if width % 32 != 0 || height % 32 != 0 || width == 0 || height == 0 {
			return Err(format!(
				"size {width}x{height}: sides must be multiples of 32"
			));
		}
		let (h, w) = (height / 16, width / 16);
		let z = cfg.dit.in_ch;

		if std::env::var("QWEN_IMAGE_TIMING").is_ok_and(|v| v == "1") {
			eprintln!(
				"[mem] job start: ws / private {:.2} / {:.2} GB",
				mem_gb().0,
				mem_gb().1
			);
		}
		let tenc = &self.te;
		let mut card = self.card.lock().unwrap();
		progress("text encoder", 0, 0);
		let t0 = Instant::now();
		let vis = match conds.is_empty() {
			true => None,
			false => Some(card.vision_rows(dir, tenc, &conds)?),
		};
		let t_vis = t0.elapsed().as_secs_f64();
		let enc = tenc.encode_by(&o.prompt, vis.as_ref(), |ids| {
			card.te.encode_ids(tenc, ids, vis.as_ref())
		})?;
		let timing = std::env::var("QWEN_IMAGE_TIMING").is_ok_and(|v| v == "1");
		if timing {
			eprintln!(
				"[te] vision tower {t_vis:.1} s, text encoder {:.1} s ({} tokens)",
				t0.elapsed().as_secs_f64() - t_vis,
				enc.ids.len()
			);
		}
		drop(vis);
		let t_te = t0.elapsed().as_secs_f64();
		canceled()?;

		let t1 = Instant::now();
		let vae = Vae::open(dir, &cfg.vae)?;
		let mut refs = Vec::with_capacity(conds.len());
		if !conds.is_empty() {
			progress("vae encoder", 0, 0);
			for c in &conds {
				refs.push(card.vae.encode(&vae, &c.vae_pixels())?);
			}
		}
		let shapes: Vec<(usize, usize)> = conds.iter().map(|c| (c.h / 16, c.w / 16)).collect();
		drop(conds);
		let t_venc = t1.elapsed().as_secs_f64();
		canceled()?;

		let t2 = Instant::now();
		let lay = layout(&enc.image_pad, &shapes, (h, w))?;
		let rope = Rope::new(&cfg.dit, &lay.ids);
		let mut sched =
			Schedule::for_steps(&cfg.sched, cfg.sample_sigmas.as_deref(), o.steps, h * w);
		// an experiment: the sigmas as given (a terminal 0 appended)
		if let Ok(v) = std::env::var("QWEN_IMAGE_SIGMAS") {
			let mut s: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
			if s.last() != Some(&0.0) {
				s.push(0.0);
			}
			sched = Schedule::plain(s);
		}
		let mut x = match &o.noise {
			Some(n) if n.len() == h * w * z => n.clone(),
			Some(n) => return Err(format!("noise: {} values, expected {}", n.len(), h * w * z)),
			None => noise(o.seed, z, h, w),
		};
		let ts: Vec<f32> = (0..sched.steps())
			.map(|i| sched.t(i, cfg.sched.train_steps))
			.collect();
		let c = &mut *card;
		let decoder = c.vae.clone();
		let r = std::thread::scope(|threads| {
			// (an error shows when the decoder asks for them again)
			threads.spawn(|| decoder.ready(&vae));
			let d = &mut c.dit;
			d.begin(&lay, &rope, super::carddit::Mods::Times(&ts))?;
			d.prefix(&enc.hidden, &lay, &refs)?;
			if timing {
				eprintln!(
					"[dit] prefix {} rows in {:.2} s, keys and values in {}",
					lay.prefix,
					t2.elapsed().as_secs_f64(),
					if d.far() { "RAM" } else { "VRAM" }
				);
			}
			let mut last = Vec::new();
			for i in 0..sched.steps() {
				canceled()?;
				progress("denoise", i + 1, sched.steps());
				let v = d.velocity(i, &x)?;
				sched.step(i, &mut x, &v, &last);
				last = v;
			}
			Ok::<(), String>(())
		});
		if timing {
			let v = c.card.vram();
			eprintln!("[mem] denoising held {:.2} GB of VRAM", v.used as f64 / 1e9);
		}
		c.dit.end();
		r?;
		drop(refs);
		let t_dit = t2.elapsed().as_secs_f64();
		canceled()?;

		progress("vae", 0, 0);
		let t3 = Instant::now();
		let img = c.vae.decode(&vae, &x, h, w)?;
		let t_vae = t3.elapsed().as_secs_f64();
		Ok(Output {
			width: img.w,
			height: img.h,
			rgba: to_rgba8(&img),
			seed: o.seed,
			secs: [t_te, t_venc, t_dit, t_vae],
		})
	}
}

/// An image model's `image.card` (the card backend's set).
#[cfg(feature = "vulkan")]
fn is_card(p: &Path) -> bool {
	crate::config::CardCfg::is_image_card(p)
}

/// Most condition images an edit takes (every interface refuses more).
pub const MAX_IMAGES: usize = 10;
