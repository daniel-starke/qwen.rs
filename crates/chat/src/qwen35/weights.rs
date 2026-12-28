//! The model's files in VRAM.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use cardbuild::loyal::reference::Loyal;
use cardbuild::qwen35::build::{CONFIG, HEAD};
use cardbuild::qwen35::{drafter, looped};
use cardbuild::qwen4::{layer, layer_path};
use cardbuild::st::{parse_json, Checkpoint};
use cardbuild::{muse, refm};
use offload::card::{Buf, Card};
use quant::ltime::span;

use super::loyal;
use super::sizes::Sizes;
use crate::config::{Arch, Config};
use crate::embeds::Embeds;
use crate::layers::FEW;
use crate::weights::Dense;

/// Threads that read files.
const READERS: usize = 4;
/// Elements of an activation row of which the even ones come first (`act.glsl`'s OUT 3).
const SWAP: usize = 32;

/// A layer's file.
pub struct Layer {
	pub file: Dense,
	/// a delta-net's int8 projections a and b, their columns in the order of the activations
	pub small: Option<[Buf; 2]>,
	/// the scales of the second codes of [`FINE`]
	pub fine: Option<[Buf; 2]>,
}

/// Muse-Glimmer's matrices of 8 bits a weight: a second code has what the first one leaves over.
pub const FINE: [&str; 2] = ["attn.k", "attn.v"];

/// The names of [`Tables`].
const TABLES: [&str; 2] = ["selector.before", "selector.after"];

/// The drafter's tables in RAM, `[vocab][256]` f16: of the token before, and of the candidate.
pub struct Tables {
	pub before: Vec<u8>,
	pub after: Vec<u8>,
	pub mask: u32,
}

pub struct Files {
	pub card: Card,
	/// the model's sizes, its layers as often as they run
	pub d: Sizes,
	/// the MTP layer last, if it drafts
	pub layers: Vec<Layer>,
	/// which of them runs at each of `d`'s layers
	pub visits: Vec<usize>,
	/// what is before those that run more than once (`cardbuild::qwen35::looped`), and which these are
	pub looped: Option<(Dense, looped::Visits)>,
	/// the DFlash2 drafter, if that does
	pub dflash: Option<(drafter::Config, Dense)>,
	pub tables: Option<Tables>,
	pub head: Dense,
	pub vocab: usize,
	/// the GGUF that the layers and the head come from, if it is one
	pub loyal: Option<Loyal>,
}

/// `w` `[..][W]` with the columns of every [`SWAP`] in the order of the activations.
fn swapped(w: &[u8]) -> Vec<u8> {
	let even = |c: &[u8]| -> Vec<u8> {
		let half = |odd: usize| c.iter().skip(odd).step_by(2).copied();
		half(0).chain(half(1)).collect()
	};
	w.chunks_exact(SWAP).flat_map(even).collect()
}

/// What drafts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Drafts {
	/// the DFlash2 drafter: the faster one
	Dflash,
	/// the MTP layer: a quarter of the VRAM
	Mtp,
}

impl Drafts {
	/// Those of the model `c` and their file, the faster ones if it has both. `QWEN_DRAFTER` at load takes
	/// only one (`dflash`, `mtp`) or none (`none`).
	pub fn of(c: &Config) -> Result<Option<(Drafts, &Path)>, String> {
		let only = quant::knob::var("QWEN_DRAFTER");
		let (dflash, mtp) = match only.as_deref().map(str::trim) {
			None | Some("") => (true, true),
			Some("dflash") => (true, false),
			Some("mtp") => (false, true),
			Some("none") => (false, false),
			Some(o) => return Err(format!("QWEN_DRAFTER={o}: want dflash, mtp or none")),
		};
		let dflash = c.dflash.as_deref().filter(|_| dflash);
		let mtp = c.mtp.as_deref().filter(|_| mtp);
		let dflash = dflash.map(|p| (Drafts::Dflash, p));
		Ok(dflash.or(mtp.map(|p| (Drafts::Mtp, p))))
	}
}

/// The file `p` of layer `l`, with room in VRAM.
fn file(card: &Card, p: &Path, format: &str, l: usize) -> Result<(Dense, Checkpoint), String> {
	let (f, hadamard) = layer::open(p)?;
	let fits = f.meta("format") == Some(format) && f.meta("layer") == Some(&l.to_string());
	match fits && hadamard {
		true => Ok((Dense::new(card, p, &f)?, f)),
		false => Err(format!("{}: not a {format} file of layer {l}", p.display())),
	}
}

impl Files {
	/// VRAM for all of them, and those of a delta-net's projections that are stored otherwise there.
	pub fn open(c: &Config) -> Result<Files, String> {
		if let Some(p) = c.gguf() {
			return loyal::open(p, c.gpu.as_deref());
		}
		let _sp = span(|| "qwen35: files".into());
		let p = c.weights.join(CONFIG);
		let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
		let config = parse_json(&b)?;
		let (d, of): (Result<Sizes, String>, _) = match c.arch {
			Arch::Muse => (muse::Dims::from_config(&config).map(Sizes::from), "muse"),
			_ => (refm::Dims::from_config(&config).map(Sizes::from), "qwen35"),
		};
		let d = d.map_err(|e| format!("{}: {e}", p.display()))?;
		let (w, h) = (d.w, d.h);
		let card = Card::new(c.gpu.as_deref())?;
		let (head, f) = file(&card, &c.weights.join(HEAD), &format!("{of}-head"), d.nl)?;
		let vocab = f.shape("lm_head")?[0];
		let looped = match &c.looped {
			None => None,
			Some(p) => {
				let (all, f) = file(&card, p, "qwen35-loop", d.nl)?;
				Some((all, looped::Visits::read(&f, d.nl)?))
			}
		};
		let visits = match &looped {
			None => (0..d.nl).collect(),
			Some((_, v)) => v.layers(d.nl),
		};
		let mut s = Files {
			card: card.clone(),
			d: Sizes {
				nl: visits.len(),
				// (one that nothing drafts for but the caller, a few tokens at a time)
				few: if looped.is_some() { FEW } else { d.few },
				..d
			},
			layers: Vec::with_capacity(d.nl),
			visits,
			looped,
			head,
			vocab,
			dflash: None,
			tables: None,
			loyal: None,
		};
		for l in 0..d.nl {
			let (file, f) = file(&card, &layer_path(&c.weights, l), &format!("{of}-layer"), l)?;
			s.layers.push(Layer {
				file,
				small: None,
				fine: None,
			});
			if d.window.is_some() {
				let scales = |n: &str| {
					let by = |s: &str| f.vec(&format!("{n}.{s}"), d.kv());
					let both = by("scale")?.into_iter().zip(by("scale2")?);
					card.upload(&both.map(|(a, b)| a * b).collect::<Vec<f32>>())
				};
				s.layers[l].fine = Some([scales(FINE[0])?, scales(FINE[1])?]);
			} else if !d.is_attn(l) {
				let get = |n: &str| match (f.dtype(n)?, f.shape(n)?) {
					("I8", &[r, k]) if (r, k) == (h, w) => {
						card.upload(&swapped(&f.bytes(n, 0, h)?))
					}
					(t, s) => Err(format!("layer {l}: {n} is {t} {s:?}")),
				};
				s.layers[l].small = Some([get("delta.a")?, get("delta.b")?]);
			}
		}
		Ok(s)
	}

	/// Room in VRAM for what drafts too, from its file `p`.
	pub fn draft_with(&mut self, d: Drafts, p: &Path) -> Result<(), String> {
		if d == Drafts::Mtp {
			let file = file(&self.card, p, "qwen35-mtp", self.d.nl)?.0;
			self.layers.push(Layer {
				file,
				small: None,
				fine: None,
			});
			return Ok(());
		}
		let (f, hadamard) = layer::open(p)?;
		if f.meta("format") != Some("qwen35-dflash") || !hadamard {
			return Err(format!("{}: no drafter of this model", p.display()));
		}
		let vocab = self.vocab;
		let table = |n: &str| match (f.dtype(n)?, f.shape(n)?) {
			("F16", [v, 256]) if *v == vocab => f.bytes(n, 0, vocab),
			(t, s) => Err(format!("{}: {n} is {t} {s:?}", p.display())),
		};
		let d = drafter::Config::of_file(&f)?;
		if !d.fits(self.d.w, self.d.nl) {
			return Err(format!("{}: no drafter of this model", p.display()));
		}
		self.tables = Some(Tables {
			before: table(TABLES[0])?,
			after: table(TABLES[1])?,
			mask: d.mask,
		});
		self.dflash = Some((d, Dense::without(&self.card, p, &f, &TABLES)?));
		Ok(())
	}

	/// The token embeddings, read from the file `p` if they have one.
	pub fn embeddings(&self, p: &Path) -> Result<Embeds, String> {
		match &self.loyal {
			Some(lo) => loyal::embeddings(lo),
			None => Embeds::read(p, self.vocab, self.d.w, self.looped.is_none()),
		}
	}

	/// Read everything.
	pub fn load(&self) -> Result<(), String> {
		let _sp = span(|| "qwen35: read".into());
		let mut all: Vec<&Dense> = match &self.loyal {
			Some(lo) => {
				loyal::load(self, lo)?;
				Vec::new()
			}
			None => {
				let l = self.layers.iter().map(|l| &l.file);
				let more = self.looped.iter().map(|l| &l.0);
				l.chain(more).chain([&self.head]).collect()
			}
		};
		all.extend(self.dflash.iter().map(|d| &d.1));
		// (the copies share a queue, which takes one thread at a time)
		let (next, queue) = (AtomicUsize::new(0), Mutex::new(()));
		let work = || -> Result<(), String> {
			while let Some(d) = all.get(next.fetch_add(1, Relaxed)) {
				let p = d.read()?;
				let _one = queue.lock().map_err(|_| "a reader panicked")?;
				d.fill(&p)?;
			}
			Ok(())
		};
		std::thread::scope(|s| {
			let t: Vec<_> = (0..READERS).map(|_| s.spawn(work)).collect();
			let done = |t: std::thread::ScopedJoinHandle<'_, _>| {
				t.join().map_err(|_| "a reader panicked".to_string())?
			};
			// (all of them end before the first error goes out)
			let r: Vec<Result<(), String>> = t.into_iter().map(done).collect();
			r.into_iter().collect()
		})
	}
}

impl Drop for Files {
	fn drop(&mut self) {
		for l in &mut self.layers {
			let own = l.small.take().into_iter().chain(l.fine.take());
			own.flatten().for_each(|b| self.card.free(b));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_even_columns_come_first() {
		let w: Vec<u8> = (0..64).collect();
		let s = swapped(&w);
		assert_eq!((s[0], s[1], s[15], s[16], s[17]), (0, 2, 30, 1, 3));
		assert_eq!((s[32], s[48], s[63]), (32, 33, 63));
	}
}
