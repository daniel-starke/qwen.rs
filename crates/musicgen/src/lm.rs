//! The language model: its build, and it on the card for [`stages`](crate::stages).

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use cardbuild::qwen35::build::Formats;
use cardbuild::qwen35::looped::{self, Loop, LOOP, POSITIONS};
use cardbuild::refm::Dims;
use cardbuild::st::Checkpoint;
use chat::config::Config;
use chat::session::{Pick, Session};
use sampler::Fed;
use tokenizer::Tokenizer;

use crate::config;
use crate::stages::{Draw, Writer};

/// The seed of the random rows that the loop starts from.
const SEED: u64 = 42;

/// The checkpoint's directory `lm`: its tensors, its sizes, its loop.
pub fn open(dir: &Path) -> Result<(Checkpoint, Dims, Loop), String> {
	let ck = Checkpoint::open_dir(dir)?;
	let c = ck.config.get("text_config");
	let d = config::dims(c.ok_or("config.json: no text_config")?)?;
	let root = (d.w as f32).sqrt();
	let mut rows = quant::rng::torch_randn(SEED, POSITIONS * d.w);
	rows.iter_mut().for_each(|v| *v /= root);
	let lo = Loop::read(dir, &d, rows)?;
	Ok((ck, d, lo))
}

/// The model on the card, from its build's directory.
pub struct Lm {
	s: Session,
	pub tokenizer: Arc<Tokenizer>,
	/// the sequence it has been given
	fed: Vec<u32>,
	last: Vec<f32>,
	/// tokens of the last call that may be taken back in part
	call: usize,
}

impl Lm {
	pub fn load(dir: &Path) -> Result<Lm, String> {
		let c = Config::parse(&dir.join("model.card").to_string_lossy())?;
		let p = c.tokenizer.join("tokenizer.json");
		let (s, tokenizer) = std::thread::scope(|s| {
			let t = s.spawn(|| Tokenizer::from_hf_json(&p));
			(Session::load(&c, POSITIONS), t.join())
		});
		Ok(Lm {
			s: s?,
			tokenizer: Arc::new(tokenizer.map_err(|_| "a loader panicked")??),
			fed: Vec::new(),
			last: Vec::new(),
			call: 0,
		})
	}
}

impl Writer for Lm {
	fn start(&mut self, ids: &[u32], tokens: Range<usize>) -> Result<&[f32], String> {
		// (the logits come in steps of 128 tokens)
		self.s
			.only(tokens.start / 128 * 128..tokens.end.next_multiple_of(128))?;
		// (what the sequence goes on from is there; one token at least gives new logits)
		let same = self.fed.len() < ids.len() && ids.starts_with(&self.fed);
		if !same {
			self.fed.clear();
			self.s.reset()?;
		}
		let (new, at) = (&ids[self.fed.len()..], self.fed.len());
		self.last = self.s.forward(new)?;
		self.fed.extend_from_slice(&ids[at..]);
		Ok(&self.last)
	}

	fn go(&mut self, id: u32, drafts: &[u32]) -> Result<&[f32], String> {
		let at = self.fed.len();
		self.fed.push(id);
		self.fed.extend_from_slice(drafts);
		self.call = 1 + drafts.len();
		self.s.verify(&Fed::text(self.fed[at..].to_vec()))
	}

	fn keep(&mut self, n: usize) -> Result<(), String> {
		self.fed.truncate(self.fed.len() - (self.call - n));
		self.call = n;
		self.s.commit(&(0..n).collect::<Vec<_>>())
	}

	fn ahead(&self) -> usize {
		self.s.ahead()
	}

	fn run(
		&mut self,
		id: u32,
		said: &[u32],
		draws: &[f32],
		how: &Draw,
	) -> Result<Vec<u32>, String> {
		let how = Pick {
			tokens: how.tokens.clone(),
			stops: how.stops,
			temperature: how.recipe.temperature,
			top_k: how.recipe.top_k,
			top_p: how.recipe.top_p,
			penalty: how.recipe.penalty,
			window: how.recipe.window,
		};
		let new = self.s.write(id, said, draws, &how)?;
		if let Some((_, fed)) = new.split_last() {
			self.fed.push(id);
			self.fed.extend_from_slice(fed);
		}
		Ok(new)
	}

	fn context(&self) -> usize {
		self.s.context()
	}
}

/// Builds the model of the checkpoint's directory `dir` into `out`, calibrated on the sequences `ids`.
pub fn build(
	dir: &Path,
	ids: &[Vec<u32>],
	out: &Path,
	f: &Formats,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let (ck, d, lo) = open(dir)?;
	looped::build(&ck, d, &lo, ids, out, f, log)?;
	cardbuild::step_tokenizer(dir, out)?;
	let t = format!(
		"# ACE Music v1 Flash's language model on the discrete GPU
arch      = qwen35
weights   = .
emb       = emb_table.f16
tokenizer = tokenizer
# the middle layers run more than once
loop      = {LOOP}
"
	);
	let p = out.join("model.card");
	std::fs::write(&p, t).map_err(|e| format!("{}: {e}", p.display()))
}
