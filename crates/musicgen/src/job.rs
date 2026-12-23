//! One song from a request to sound, on the card: the language model, the transformer and the decoder
//! that a card file names, one after the other.
//!
//! The card file (`music.card`) has `arch = music`, `lm`, the directory of the language model's build
//! ([`crate::lm::build`]), and `checkpoint`, that of the original, from which the transformer
//! (`dit`) and the decoder (`decoder`) are read as they are.

use std::path::{Path, PathBuf};

use cardbuild::cardfile;

use crate::filter::Level;
use crate::stages::{Request, Song};
use crate::state::{State, EXTENSION};

/// The model's name.
pub const NAME: &str = "ACE Music v1 Flash (acemusic.ai)";
/// VRAM that a job asks a chat model in the same process for.
pub const VRAM: u64 = 6 << 30;

/// The card file's name in a build.
pub const CARD: &str = "music.card";
/// The language model's directory in a build.
const LM: &str = "lm";

/// Where the parts of a model are.
#[derive(Clone, Debug, PartialEq)]
pub struct Parts {
	pub lm: PathBuf,
	pub checkpoint: PathBuf,
}

impl Parts {
	/// Of the card file `p`.
	pub fn read(p: &Path) -> Result<Parts, String> {
		let e = cardfile::entries(p)?;
		let get = |k: &str| {
			let v = e.iter().find(|e| e.0 == k);
			v.map(|e| e.2.clone())
				.ok_or_else(|| format!("{}: no {k}", p.display()))
		};
		Ok(Parts {
			lm: get("lm")?,
			checkpoint: get("checkpoint")?,
		})
	}

	/// Writes the card file of the build `out` of the checkpoint `from`.
	pub fn write(out: &Path, from: &Path) -> Result<(), String> {
		let t = format!(
			"# ACE Music v1 Flash on the discrete GPU (acemusic.ai)
arch       = music
# the language model's build
lm         = {LM}
# the transformer and the decoder are read from here
checkpoint = {}
",
			from.display()
		);
		let p = out.join(CARD);
		std::fs::write(&p, t).map_err(|e| format!("{}: {e}", p.display()))
	}
}

/// What to make.
#[derive(Clone, Default)]
pub struct Options {
	pub request: Request,
	/// the plan and the score alone
	pub score_only: bool,
	/// go on with this song after so many seconds of it, in place of the request's texts
	pub retake: Option<(State, f64)>,
	/// evaluations of the transformer, 0 for the default
	pub steps: usize,
	/// the noise filter behind the decoder
	pub filter: Level,
	/// what is played, or a score alone, as a MIDI file too
	pub midi: bool,
}

impl Options {
	/// What a file with the extension `ext` asks for: `abc` the score alone, `mid` that as a MIDI file too.
	pub fn file(&mut self, ext: &str) {
		let is = |e: &str| ext.eq_ignore_ascii_case(e);
		self.score_only = is("abc") || is("mid");
		self.midi |= is("mid");
	}

	/// The MIDI file of a given score, if that is all there is to do: it takes no model.
	pub fn converted(&self) -> Option<Result<Vec<u8>, String>> {
		let r = &self.request;
		let score = r.score.as_ref().filter(|_| self.score_only && self.midi)?;
		Some(crate::midi::file(score, r.bpm))
	}

	/// Whether what is asked for goes together.
	pub fn check(&self) -> Result<(), String> {
		let r = &self.request;
		let has_score = match &self.retake {
			Some(_) if self.score_only => return Err("a retake makes no score".into()),
			Some((s, _)) => s.song.score.is_some(),
			None => r.score.is_some() || r.abc,
		};
		if self.midi && !has_score {
			return Err("a MIDI file is made from the score, and there is none".into());
		}
		if self.score_only && self.converted().is_none() && (r.score.is_some() || !r.abc) {
			return Err("an .abc file is for a score that the model writes".into());
		}
		Ok(())
	}
}

pub struct Output {
	pub state: State,
	/// left and right by turns; none with [`Options::score_only`]
	pub sound: Vec<f32>,
	/// seconds of the language model, beside which the texts are encoded, of the transformer, and of the
	/// decoder with the filter
	pub secs: [f64; 3],
}

impl Output {
	/// Writes the sound to `out`, and beside it the score (`.abc`) and what a retake needs (`.song`);
	/// without sound the score alone, to `out` if that is an `.abc` file. What was written.
	pub fn save(&self, out: &Path) -> Result<Vec<PathBuf>, String> {
		let put = |p: PathBuf, t: &str| {
			let r = std::fs::write(&p, t).map_err(|e| format!("{}: {e}", p.display()));
			r.map(|_| p)
		};
		let score = self.state.song.score.as_deref();
		if self.sound.is_empty() {
			let s = score.ok_or("the model wrote no score; another seed may help")?;
			let midi = out
				.extension()
				.is_some_and(|e| e.eq_ignore_ascii_case("mid"));
			let p = if midi {
				out.with_extension("abc")
			} else {
				out.into()
			};
			return Ok(vec![put(p, s)?]);
		}
		crate::wave::save(out, &self.sound)?;
		let mut all = vec![out.to_path_buf()];
		if let Some(s) = score {
			all.push(put(out.with_extension("abc"), s)?);
		}
		let p = out.with_extension(EXTENSION);
		self.state.save(&p)?;
		all.push(p);
		Ok(all)
	}

	/// Writes a MIDI file (`.mid`) of what is played, without sound of the score, to or beside `out`: where.
	pub fn save_midi(&self, out: &Path) -> Result<PathBuf, String> {
		let p = out.with_extension("mid");
		std::fs::write(&p, self.state.song.midi(&self.sound)?)
			.map_err(|e| format!("{}: {e}", p.display()))?;
		Ok(p)
	}
}

/// Told what is being done and how far it is; an error stops.
pub type On<'a> = &'a mut dyn FnMut(&str, usize, usize) -> Result<(), String>;
/// Told the song once its texts are written, before the music.
pub type Written<'a> = &'a mut dyn FnMut(&Song);

#[cfg(not(feature = "vulkan"))]
pub fn generate(_: &Path, _: &Options, _: On, _: Written) -> Result<Output, String> {
	Err("this program was built without the feature `vulkan`".into())
}

#[cfg(feature = "vulkan")]
pub use on_card::{build, generate};

#[cfg(feature = "vulkan")]
mod on_card {
	use std::sync::mpsc::{channel, Sender};
	use std::time::Instant;

	use super::*;
	use crate::cond::Condition;
	use crate::decoder::Decoder;
	use crate::dit::Dit;
	use crate::filter::Filter;
	use crate::lm::Lm;
	use crate::stages::{Stage, Stages};
	use crate::{flow, noise, LATENT, RATE};

	fn name(s: Stage) -> &'static str {
		match s {
			Stage::Plan => "plan",
			Stage::Score => "score",
			Stage::Music => "music",
		}
	}

	fn panicked<T>() -> Result<T, String> {
		Err("a loader panicked".into())
	}

	/// The song's texts and music tokens, and the rows of its latent that stay. `known` gets what the
	/// transformer is conditioned on before the music is written.
	fn write(
		lm: &mut Lm,
		o: &Options,
		known: Sender<Condition>,
		on: On,
		written: Written,
	) -> Result<(Song, Vec<f32>), String> {
		let tokenizer = lm.tokenizer.clone();
		let mut s = Stages::new(lm, &tokenizer)?;
		let mut step = |s, i, n| on(name(s), i, n);
		let r = &o.request;
		if let Some((old, from)) = &o.retake {
			let keep = (from * RATE as f64) as usize;
			let mut song = old.song.clone();
			if keep >= song.tokens.len() {
				return Err(format!(
					"the song has {:.1} s, a retake from {from:.1} s keeps all of it",
					song.seconds()
				));
			}
			song.tokens.truncate(keep);
			// (without a transformer nobody waits for it)
			let _ = known.send(song.condition.clone());
			if let Some(s) = r.seconds {
				song.lasts(s)?;
			}
			written(&song);
			s.play(&mut song, r.seconds, r.seed, &mut step)?;
			if song.tokens.len() <= keep {
				return Err("the model ends the song where the retake begins".into());
			}
			return Ok((song, old.latent[..keep * LATENT].to_vec()));
		}
		let mut song = s.compose(r, &mut step)?;
		written(&song);
		if !o.score_only {
			let _ = known.send(song.condition.clone());
			s.play(&mut song, r.seconds, r.seed, &mut step)?;
		}
		Ok((song, Vec::new()))
	}

	/// Makes a song with the model of the card file `card`. Each part is loaded while the one before it
	/// works, and the texts are encoded while the music tokens are written.
	pub fn generate(card: &Path, o: &Options, on: On, written: Written) -> Result<Output, String> {
		let p = Parts::read(card)?;
		let mut secs = [0f64; 3];
		let load = || Dit::load(&p.checkpoint.join("dit"), false);
		on("load", 0, 0)?;
		std::thread::spawn(crate::guess::prepare);
		let mut lm = Lm::load(&p.lm)?;
		let (known, condition) = channel::<Condition>();
		let (song, kept, dit) = std::thread::scope(|s| {
			let dit = (!o.score_only).then(|| {
				s.spawn(move || {
					let mut dit = load()?;
					let c = condition.recv().map_err(|_| "no song")?;
					let texts = c.encode(&mut dit)?;
					Ok((dit, texts))
				})
			});
			let t = Instant::now();
			let r = write(&mut lm, o, known, on, written);
			secs[0] = t.elapsed().as_secs_f64();
			let dit = dit.map(|d| d.join().unwrap_or_else(|_| panicked()));
			r.map(|(song, kept)| (song, kept, dit))
		})?;
		let mut lm = Some(lm);
		let mut state = State {
			song,
			seed: o.request.seed,
			latent: Vec::new(),
		};
		let Some(dit) = dit else {
			return Ok(Output {
				state,
				sound: Vec::new(),
				secs,
			});
		};
		on("load transformer", 0, 0)?;
		// (there may not have been room for both)
		let (mut dit, texts) = dit.or_else(|_| {
			drop(lm.take());
			let mut dit = load()?;
			let texts = state.song.condition.encode(&mut dit)?;
			Ok::<_, String>((dit, texts))
		})?;
		let dcard = dit.card();
		let (latent, decoder) = std::thread::scope(|s| {
			// (nobody needs to wait for the language model's end)
			s.spawn(move || drop(lm));
			let d = s.spawn(|| -> Result<(Decoder, Filter), String> {
				let d = Decoder::load(&dcard, &p.checkpoint.join("decoder"))?;
				Ok((d, Filter::load(&dcard)?))
			});
			let t = Instant::now();
			let r = render(&mut dit, &state, &texts, &kept, o.steps, on);
			secs[1] = t.elapsed().as_secs_f64();
			(r, d.join().unwrap_or_else(|_| panicked()))
		});
		state.latent = latent?;
		let (mut g, (d, filter)) = (dit.into_gpu(), decoder?);
		let t = Instant::now();
		let mut sound = d.decode(&mut g, &state.latent, &mut |i, n| on("decoder", i, n))?;
		filter.run(&mut g, &mut sound, o.filter)?;
		secs[2] = t.elapsed().as_secs_f64();
		Ok(Output { state, sound, secs })
	}

	/// The latent of a song's music tokens, whose first rows are `kept`.
	fn render(
		dit: &mut Dit,
		s: &State,
		texts: &[Vec<f32>; 2],
		kept: &[f32],
		steps: usize,
		on: On,
	) -> Result<Vec<f32>, String> {
		let song = &s.song;
		let texts = [&texts[0][..], &texts[1]];
		let noise = noise::seeded(song.tokens.len(), s.seed);
		let steps = if steps == 0 { flow::STEPS } else { steps };
		let mut step = |i, n| on("transformer", i, n);
		let sampler = flow::Sampler::Multistep(steps);
		dit.latent(&song.tokens, texts, &noise, kept, sampler, &mut step)
	}

	/// Builds the model of the original's directory `from` into `out`.
	pub fn build(from: &Path, out: &Path, log: &mut dyn FnMut(&str)) -> Result<(), String> {
		std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
		let f = cardbuild::qwen35::build::DECIDED;
		let ids = crate::guess::songs();
		crate::lm::build(&from.join("lm"), &ids, &out.join(LM), &f, log)?;
		let from = std::path::absolute(from).map_err(|e| format!("{}: {e}", from.display()))?;
		Parts::write(out, &from)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn what_goes_together() {
		let of =
			|ext: &str, midi: bool, score: Option<&str>, abc: bool, old: Option<Option<&str>>| {
				let mut o = Options {
					midi,
					..Options::default()
				};
				(o.request.score, o.request.abc) = (score.map(String::from), abc);
				o.retake = old.map(|s| {
					let mut state = State::default();
					state.song.score = s.map(String::from);
					(state, 1.0)
				});
				o.file(ext);
				o
			};
		let s = Some("K:C\nc|");
		for (o, ok) in [
			(of("flac", true, None, true, None), true),
			(of("flac", true, s, true, None), true),
			(of("flac", true, None, false, None), false),
			(of("flac", false, None, false, None), true),
			(of("ABC", true, None, true, None), true),
			(of("abc", false, s, true, None), false),
			(of("mid", false, None, false, None), false),
			(of("flac", true, None, true, Some(s)), true),
			(of("flac", true, None, true, Some(None)), false),
			(of("mid", false, None, true, Some(s)), false),
		] {
			assert_eq!(o.check().is_ok(), ok, "{:?} {}", o.request, o.midi);
			assert!(o.converted().is_none() || o.score_only);
		}
		let o = of("mid", false, s, true, None);
		assert!(o.check().is_ok() && o.midi);
		assert!(o.converted().unwrap().unwrap().starts_with(b"MThd"));
	}
}
