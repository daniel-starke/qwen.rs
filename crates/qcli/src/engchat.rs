//! What `--generate`, `--interactive` and `--serve` share on the card's
//! engines (`chatcmd`): the decode loop with drafts ([`decode`]) and images
//! through the engine's vision tower ([`encode_image`], [`feed_images`]).

use cardbuild::vis::VisCfg;
use chat::embeds::ImageSpan;
use sampler::{sample, Rng};
use server::suffix::{
	best_draft, ctx_policy, suffix_enabled, suffix_ev, suffix_min_engine, SuffixIndex, GRAM,
};
use tokenizer::Tokenizer;

use crate::chat::GenOptions;

/// What [`first_rows`] and [`decode`] need of an engine.
pub(crate) trait SpecEngine {
	fn spec_k(&self) -> usize;
	fn verify(&mut self, ids: &[u32]) -> Result<server::Rows<'_>, String>;
	fn commit(&mut self, n: usize) -> Result<(), String>;
	fn drafts(&mut self, next: u32) -> Result<Vec<u32>, String>;
	fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String>;
	fn feed(&mut self, ids: &[u32]) -> Result<(), String>;
	fn pos(&self) -> usize;
	fn context(&self) -> usize;
	/// The sampler's shared noise for the drafts (`server::coupled`).
	fn set_coupling(&mut self, _c: Option<sampler::Coupling>) {}
	/// `server::Engine::step_costs`.
	fn step_costs(&self) -> Option<Vec<f32>> {
		None
	}
}

/// What the image helpers need of an engine with a vision tower.
pub(crate) trait VisEngine: SpecEngine {
	fn vision(&self) -> Option<(&VisCfg, &[f32])>;
	fn encode_image(
		&mut self,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Vec<f32>, String>;
	fn feed_mm(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) -> Result<(), String>;
}

/// Feed `ids` and return the logits that follow: of the last token, or,
/// on an engine that drafts, of the verify step that fed the last token
/// (its drafts come from [`decode`]'s first accept).
pub(crate) fn first_rows<E: SpecEngine>(eng: &mut E, ids: &[u32]) -> Result<Vec<Vec<f32>>, String> {
	if eng.spec_k() > 1 {
		if ids.len() > 1 {
			eng.feed(&ids[..ids.len() - 1])?;
		}
		eng.verify(&ids[ids.len() - 1..])
			.map(server::Rows::into_vecs)
	} else {
		eng.forward(ids).map(|l| vec![l])
	}
}

/// Sample up to `max_new` tokens after `rows` (from [`first_rows`]), each
/// passed to `emit` and pushed on `history`, until a stop token. On an engine
/// that drafts (`spec_k` > 1) each step verifies the sampled token plus the
/// MTP drafts and keeps those the samples reproduce; the last token sampled
/// is not fed (as after a stop token). Returns (tokens, steps).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode<E: SpecEngine>(
	eng: &mut E,
	rows: Vec<Vec<f32>>,
	history: &mut Vec<u32>,
	stop: &[u32],
	opts: &GenOptions,
	rng: &mut Rng,
	nv: usize,
	mut emit: impl FnMut(u32),
) -> Result<(usize, usize), String> {
	let k = eng.spec_k();
	let mut rows: server::Rows = rows.into();
	let mut fed: Vec<u32> = history[history.len() - 1..].to_vec();
	let (mut produced, mut steps) = (0usize, 0usize);
	// context drafts (`server::suffix`) in place of the MTP's on a long match
	let mut ix = (k > 1 && suffix_enabled()).then(|| SuffixIndex::new(history));
	let mut bar = quant::progress::Decode::start(quant::progress::Show::Title);
	// the penalties see this reply's tokens only
	let start = history.len();
	let coupling =
		(k > 1 && opts.params.temperature > 0.0 && server::coupled()).then(|| sampler::Coupling {
			seed: rng.next_u64(),
			params: opts.params,
		});
	eng.set_coupling(coupling);
	// whether the last step's drafts were the model drafter's
	let mut model_last: Option<bool> = None;
	ctx_policy()
		.lock()
		.unwrap_or_else(|e| e.into_inner())
		.begin();
	loop {
		let (mut next, mut n, mut done) = (0, 0, false);
		for (j, l) in rows.iter().enumerate() {
			let l = &l[..l.len().min(nv)];
			next = match &coupling {
				Some(c) => sampler::sample_coupled(
					l,
					&history[start..],
					&opts.params,
					c,
					history.len() as u64,
				),
				None => sample(l, &history[start..], &opts.params, rng),
			};
			n = j + 1;
			if stop.contains(&next) {
				done = true;
				break;
			}
			history.push(next);
			if let Some(ix) = ix.as_mut() {
				ix.push(next);
			}
			produced += 1;
			bar.tokens(1);
			emit(next);
			if produced == opts.max_new {
				done = true;
				break;
			}
			if fed.get(j + 1) != Some(&next) {
				break;
			}
		}
		steps += 1;
		if k > 1 {
			bar.step();
		}
		if std::env::var_os("QWEN_NPU_SPEC_DEBUG").is_some() {
			eprintln!(
				"  [spec] pos {} fed {fed:?} -> kept {n}, next {next}",
				eng.pos()
			);
		}
		if k > 1 {
			eng.commit(n)?;
			if done {
				return Ok((produced, steps));
			}
			let room = (k - 1).min(eng.context().saturating_sub(eng.pos() + 1));
			let costs = eng.step_costs().filter(|_| suffix_ev());
			if let (Some(c), Some(true)) = (costs.as_deref(), model_last) {
				ctx_policy()
					.lock()
					.unwrap_or_else(|e| e.into_inner())
					.model_step(fed.len() - 1, n - 1, c);
			}
			let min = if costs.is_some() {
				GRAM
			} else {
				suffix_min_engine()
			};
			let ctxd = ix
				.as_ref()
				.map(|ix| best_draft(ix, None, room))
				.filter(|(d, m)| *m >= min && !d.is_empty());
			// by expected tokens per step cost (`server::suffix::CtxPolicy`)
			let ctxd = match (costs.as_deref(), ix.as_ref()) {
				(Some(c), Some(ix)) => {
					let mut p = ctx_policy().lock().unwrap_or_else(|e| e.into_inner());
					p.observe(ix.tail(ix.len()));
					ctxd.and_then(|(d, m)| p.choose(ix.len(), &d, m, c).map(|k| d[..k].to_vec()))
				}
				_ => ctxd.map(|(d, _)| d),
			};
			model_last = Some(ctxd.is_none());
			let drafts = match ctxd {
				Some(d) => d,
				None => eng.drafts(next)?,
			};
			fed = std::iter::once(next).chain(drafts).take(k).collect();
			rows = eng.verify(&fed)?;
		} else {
			if done {
				return Ok((produced, steps));
			}
			fed = vec![next];
			rows = vec![eng.forward(&fed)?].into();
		}
	}
}

pub(crate) fn spec_note<E: SpecEngine>(eng: &E, produced: usize, steps: usize) -> String {
	if eng.spec_k() > 1 {
		format!(", {:.2} tok/step", produced as f64 / steps.max(1) as f64)
	} else {
		String::new()
	}
}

/// The vision tower's configuration as `vision`'s (for its preprocessing).
fn vis_cfg(c: &VisCfg) -> vision::VisionConfig {
	vision::VisionConfig {
		image_size: 0,
		patch_size: c.patch,
		n_embd: c.embd,
		n_ff: 0,
		n_layer: c.layers,
		n_head: c.heads,
		proj_dim: c.proj,
		merge_size: c.merge,
		eps: 1e-6,
		mean: c.mean,
		std: c.std,
		n_pos: c.n_pos,
	}
}

/// Tokens an image is scaled up to at least.
pub(crate) fn least_tokens(c: &VisCfg) -> usize {
	c.least.unwrap_or(vision::DEFAULT_MIN_TOKENS)
}

/// The grid an image is resized to, at most `max_tokens` tokens.
pub(crate) fn image_grid(
	c: &VisCfg,
	img: &imgio::Image,
	max_tokens: usize,
) -> Result<vision::Grid, String> {
	vision::smart_resize(
		img.width,
		img.height,
		c.patch,
		c.merge,
		least_tokens(c),
		max_tokens.max(1),
	)
}

/// One image through the engine's tower: its embeddings (`[tokens][width]`)
/// and its grid.
pub(crate) fn encode_image<E: VisEngine>(
	eng: &mut E,
	img: &imgio::Image,
	max_tokens: usize,
) -> Result<(Vec<f32>, vision::Grid), String> {
	let (c, pos_w) = eng.vision().ok_or(
		"this model.card names no vision tower (vision = FILE), so the engine is text only",
	)?;
	let (c, vc) = (c.clone(), vis_cfg(c));
	let grid = image_grid(&c, img, max_tokens)?;
	let t = std::time::Instant::now();
	let patches = vision::patchify(img, &grid, c.patch, c.merge, c.mean, c.std);
	let pos = vision::tower::position_embedding(&vc, pos_w, &grid);
	let hw = vision::patch_positions(&grid, c.merge);
	let emb = eng.encode_image(&patches, &pos, &hw)?;
	let s = t.elapsed().as_secs_f64();
	eprintln!(
		"  [image] {}x{} px -> {}x{} patches -> {} tokens in {:.2} s ({:.0} tok/s)",
		grid.width,
		grid.height,
		grid.gw,
		grid.gh,
		grid.tokens(),
		s,
		grid.tokens() as f64 / s.max(1e-9)
	);
	Ok((emb, grid))
}

/// Feed `ids`, whose runs of `<|image_pad|>` stand for `images` (embeddings
/// and grid, in order).
pub(crate) fn feed_images<E: VisEngine>(
	eng: &mut E,
	tok: &Tokenizer,
	ids: &[u32],
	images: &[(Vec<f32>, vision::Grid)],
) -> Result<(), String> {
	if images.is_empty() {
		return eng.feed(ids);
	}
	let pad = vision::VisionTokens::resolve(tok)?.pad;
	let mut spans = Vec::with_capacity(images.len());
	let mut i = 0;
	for (emb, g) in images {
		while i < ids.len() && ids[i] != pad {
			i += 1;
		}
		let run = ids[i..].iter().take_while(|&&x| x == pad).count();
		if run != g.tokens() {
			return Err(format!("prompt: an image needs {} placeholder tokens, the encoded prompt has a run of {run}", g.tokens()));
		}
		spans.push(ImageSpan {
			start: i,
			grid_w: g.mw,
			grid_h: g.mh,
			emb,
		});
		i += run;
	}
	if ids[i..].contains(&pad) {
		return Err("prompt: more placeholder runs than images".into());
	}
	eng.feed_mm(ids, &spans)
}

/// [`first_rows`] for a prompt with images.
pub(crate) fn first_rows_mm<E: VisEngine>(
	eng: &mut E,
	tok: &Tokenizer,
	ids: &[u32],
	images: &[(Vec<f32>, vision::Grid)],
) -> Result<Vec<Vec<f32>>, String> {
	if images.is_empty() {
		return first_rows(eng, ids);
	}
	// (the last token is the assistant header's, never an image's)
	feed_images(eng, tok, &ids[..ids.len() - 1], images)?;
	first_rows(eng, &ids[ids.len() - 1..])
}
