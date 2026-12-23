//! The diffusion transformer on the card, with its two text encoders: from the music tokens and the
//! two texts to the latent of the whole song.
//!
//! All three are stacks of the 27B's layers. The encoders are causal and run in f16 as
//! `cardbuild::qwen35` computes them. The transformer's attention sees the whole sequence and
//! every other of its delta-nets goes through it backwards; its last six layers read learned keys
//! and values too. It runs in int8 ([`Tower`]), for checks in f16 like the encoders. Its sequence is the caption, the lyrics, a token in place of a
//! reference voice, one for the time, then a row for each music token.

use std::path::Path;

use cardbuild::gpu::{mode, At, El, Gpu, Steps};
use cardbuild::la::linear;
use cardbuild::qwen35::{small_at, Act, Consts, Net, Refiner, Way, Weights};
use cardbuild::refm::{norm_w, Dims, D, DA};
use cardbuild::st::{Checkpoint, Json};
use offload::card::Card;
use quant::ltime::span;
use tokenizer::Tokenizer;

use crate::cond::Condition;
use crate::flow::Sampler;
use crate::stages::TOKENS;
use crate::tower::{Kind, Tower};
use crate::{config, LATENT, MAX_SECONDS, RATE};

/// Tokens of the caption's and of the lyrics' text at most.
const TEXT: [usize; 2] = [512, 2048];
/// The names of the encoders' tensors.
const ENCODERS: [&str; 2] = ["prompt_encoder", "lyrics_encoder"];
/// Values of a time's embedding by sines and cosines.
const TIME: usize = 256;
/// Values of a music token's embedding.
const TOKEN: usize = 512;
/// Rows between two that carry the song's time.
const MARK: usize = 5;
/// Time marks there are.
const MARKS: usize = 4096;
/// The first layer with a [`Refiner`].
const REFINED: usize = 18;
/// Positions of the sequence at most.
const MOST: usize = TEXT[0] + TEXT[1] + 2 + MAX_SECONDS * RATE + 1;
const FLOAT: [Act; 4] = [Act::Float; 4];

/// Sees what an evaluation computes: its number, what it is, the values.
pub type Watch = Box<dyn FnMut(usize, &str, &[f32]) + Send>;

/// The transformer's layers.
enum Stack {
	Int8(Box<Tower>),
	/// as the checkpoint has them, in f16
	Float(Vec<(Consts, Weights, Kind)>),
}

/// The transformer, its weights in VRAM.
pub struct Dit {
	net: Net,
	ck: Checkpoint,
	tokenizer: Tokenizer,
	d: Dims,
	/// the encoders'
	text: Dims,
	layers: Stack,
	norm: At,
	/// matrices f32, of the latent's row and the source's `[w][LATENT]`, the time marks' `[w][w]`,
	/// the tokens' `[w][TOKEN]`, the texts' `[w][text.w]`, and the velocity's `[LATENT][w]`
	x: At,
	source: At,
	marks: At,
	tokens: At,
	texts: [At; 2],
	out: At,
	/// what is added to every row of the song, without and with a token
	base: [Vec<f32>; 2],
	/// to the texts' rows
	bias: [Vec<f32>; 2],
	/// to the velocity
	shift: Vec<f32>,
	voice: Vec<f32>,
	silence: Vec<f32>,
	/// the embeddings of the music tokens `[..][TOKEN]` and of the time marks `[MARKS][w]`
	codes: Vec<f32>,
	marked: Vec<f32>,
	/// the time embedding's two layers, weights and biases
	time: [(Vec<f32>, Vec<f32>); 2],
	/// for checks: the sequence, the residual after every layer, the velocity
	pub watch: Option<Watch>,
}

fn columns(w: &[f32], k: usize, from: usize, n: usize) -> Vec<f32> {
	let rows = w.chunks_exact(k);
	rows.flat_map(|r| &r[from..][..n]).copied().collect()
}

fn add(a: &mut [f32], b: &[f32]) {
	a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
}

impl Dit {
	/// From the checkpoint's directory `dit`; `exact`: in f16, for checks.
	pub fn load(dir: &Path, exact: bool) -> Result<Dit, String> {
		let _s = span(|| "music: transformer".into());
		let ck = Checkpoint::open_dir(dir)?;
		let part = |k: &str| {
			let c = ck.config.get(k);
			config::dims(c.ok_or_else(|| format!("config.json: no {k}"))?)
		};
		let (d, text) = (part("tower")?, part("text_tower")?);
		if ck.config.get("patch_size").and_then(Json::num) != Some(1.0) || d.nl != REFINED + 6 {
			return Err("dit: another patch size or depth".into());
		}
		let tokenizer = Tokenizer::from_hf_json(&dir.join("tokenizer").join("tokenizer.json"))?;
		let mut net = Net::new(d)?;
		let prefix = |l: usize| format!("model.transformer.layers.{l}");
		let mut kinds = Vec::with_capacity(d.nl);
		for l in 0..d.nl {
			let attn = d.is_attn(l);
			let refiner = match l >= REFINED {
				false => None,
				true => Some(refiner(&ck, &mut net, &d, attn, &prefix(l))?),
			};
			kinds.push(Kind {
				back: !attn && l % 2 == 1,
				refiner,
			});
		}
		let layers = match exact {
			false => Stack::Int8(Box::new(Tower::load(net.g(), &ck, d, &prefix, kinds)?)),
			true => {
				let mut all = Vec::with_capacity(d.nl);
				for (l, k) in kinds.into_iter().enumerate() {
					let (p, attn) = (prefix(l), d.is_attn(l));
					let c = net.consts(&small_at(&ck, &d, attn, &p)?, MOST)?;
					all.push((c, net.half_at(&ck, attn, &p)?, k));
				}
				Stack::Float(all)
			}
		};
		let w = d.w;
		let v = |n: &str, k: usize| ck.vec(&format!("model.{n}"), k);
		// (the four parts of a row, the latent, the source, whether there is a token and the
		// time mark, are joined and projected; here each has its own matrix)
		let join = v("proj_in.weight", w * 4 * w)?;
		let part = |i: usize| columns(&join, 4 * w, i * w, w);
		let fold = |i: usize, m: &str| -> Result<(Vec<f32>, Vec<f32>), String> {
			let (p, mt) = (part(i), v(&format!("{m}.weight"), w * LATENT)?);
			let folded = linear(&p, w, w, &transposed(&mt, LATENT), LATENT);
			let b = linear(&v(&format!("{m}.bias"), w)?, 1, w, &p, w);
			Ok((folded, b))
		};
		let (x, bx) = fold(0, "target_proj")?;
		let (source, bs) = fold(1, "src_proj")?;
		let mut rest = v("proj_in.bias", w)?;
		add(&mut rest, &bx);
		add(&mut rest, &bs);
		let mask = linear(
			&v("embeddings.mask_embed.weight", 2 * w)?,
			2,
			w,
			&part(2),
			w,
		);
		let base = std::array::from_fn(|i| {
			let mut b = rest.clone();
			add(&mut b, &mask[i * w..][..w]);
			b
		});
		let po = v("proj_out.weight", w * w)?;
		let head = v("flow_head.weight", LATENT * w)?;
		// (a transposed convolution: its weights are stored by input)
		let out = linear(&head, LATENT, w, &po, w);
		let mut shift = linear(&v("proj_out.bias", w)?, 1, w, &head, LATENT);
		add(&mut shift, &v("flow_head.bias", LATENT)?);
		let texts = ["prompt_proj", "lyric_proj"];
		let g = net.g();
		let mut put_text = |n: &str| g.put(&v(&format!("{n}.weight"), w * text.w)?);
		let texts_at = [put_text(texts[0])?, put_text(texts[1])?];
		let layer = |i: usize, k: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
			let n = format!("t_embed.mlp.{i}");
			Ok((
				v(&format!("{n}.weight"), w * k)?,
				v(&format!("{n}.bias"), w)?,
			))
		};
		let token = v("embeddings.ace_music_token_proj.weight", w * TOKEN)?;
		let silent = ck.shape("silence_latents")?.iter().product();
		Ok(Dit {
			norm: g.put(&norm_w(&ck, "model.final_norm.weight", w)?)?,
			x: g.put(&x)?,
			source: g.put(&source)?,
			marks: g.put(&part(3))?,
			tokens: g.put(&token)?,
			texts: texts_at,
			out: g.put(&out)?,
			base,
			bias: [v("prompt_proj.bias", w)?, v("lyric_proj.bias", w)?],
			shift,
			voice: v("vocal_ref_encoder.null_token", w)?,
			silence: ck.vec("silence_latents", silent)?,
			codes: v("embeddings.ace_music_token_embed.weight", TOKENS * TOKEN)?,
			marked: v("embeddings.time_embed.weight", MARKS * w)?,
			time: [layer(0, TIME)?, layer(2, w)?],
			watch: None,
			layers,
			net,
			ck,
			tokenizer,
			d,
			text,
		})
	}

	/// [`Tower::shares`]
	pub fn shares(&self) -> Vec<(&'static str, f64, usize)> {
		match &self.layers {
			Stack::Int8(t) => t.shares(),
			Stack::Float(_) => Vec::new(),
		}
	}

	/// The card.
	pub fn card(&mut self) -> Card {
		self.net.g().card().clone()
	}

	/// The card and all of its memory, for the decoder.
	pub fn into_gpu(self) -> Gpu {
		drop(self.layers);
		self.net.into_gpu()
	}

	/// The tokens of a text for encoder `i`.
	pub fn tokens_of(&self, i: usize, text: &str) -> Vec<u32> {
		let mut ids = self.tokenizer.encode(text);
		ids.truncate(TEXT[i]);
		ids
	}

	/// The last hidden states `[ids][text.w]` of encoder `i`, whose weights are in VRAM only
	/// meanwhile.
	pub fn encode(&mut self, i: usize, ids: &[u32]) -> Result<Vec<f32>, String> {
		let _s = span(|| format!("music: {}", ENCODERS[i]));
		let (p, t, n) = (ENCODERS[i], self.text, ids.len());
		let mut x = Vec::with_capacity(n * t.w);
		for &id in ids {
			let row = self.ck.rows(
				&format!("{p}.embed_tokens.weight"),
				id as usize,
				id as usize + 1,
			)?;
			x.extend(row);
		}
		self.net.d = t;
		let mark = self.net.g().mark();
		let r = self.encoder(p, &x, n);
		self.net.d = self.d;
		self.net.g().reset(&mark);
		r
	}

	fn encoder(&mut self, p: &str, x: &[f32], n: usize) -> Result<Vec<f32>, String> {
		let (net, t) = (&mut self.net, self.text);
		let xs = net.g().put(x)?;
		for l in 0..t.nl {
			let (p, attn) = (format!("{p}.transformer.layers.{l}"), t.is_attn(l));
			let mark = net.g().mark();
			let c = net.consts(&small_at(&self.ck, &t, attn, &p)?, n)?;
			let w = net.half_at(&self.ck, attn, &p)?;
			net.over(&c, &w, &FLOAT, (xs, n), None, &Way::default())?;
			net.g().reset(&mark);
		}
		let norm = net
			.g()
			.put(&norm_w(&self.ck, &format!("{p}.norm.weight"), t.w)?)?;
		let mut s = Steps::default();
		s.norm((xs, t.w), (norm, 1), xs, [n, t.w]);
		net.g().run(&s)?;
		net.g().download(xs, n * t.w)
	}

	/// The embeddings `[times][w]` of these times.
	fn times(&mut self, times: &[f32]) -> Result<At, String> {
		let (w, n) = (self.d.w, times.len());
		let half = TIME / 2;
		let rows = times.iter().flat_map(|&t| {
			let f = move |i: usize| t * (-(1e4f32.ln()) * i as f32 / half as f32).exp();
			let cos = (0..half).map(move |i| f(i).cos());
			cos.chain((0..half).map(move |i| f(i).sin()))
		});
		let g = self.net.g();
		let x = g.put(&rows.collect::<Vec<f32>>())?;
		let bias = |b: &[f32]| b.repeat(n);
		let [(w0, b0), (w1, b1)] = &self.time;
		let (y0, y1) = (g.put(&bias(b0))?, g.put(&bias(b1))?);
		let (w0, w1, one) = (g.put(w0)?, g.put(w1)?, g.put(&vec![1f32; n * w])?);
		let mut s = Steps::default();
		s.gemm((x, TIME), (w0, TIME), (y0, w), [n, w, TIME], mode::ADD)
			.then()
			.el(
				El::Act,
				[Some(y0), Some(one), Some(y0), None],
				[n, w],
				[w, 0],
			)
			.then()
			.gemm((y0, w), (w1, w), (y1, w), [n, w, w], mode::ADD);
		g.run(&s)?;
		Ok(y1)
	}

	/// The latent `[codes][LATENT]` for music tokens, from `noise` of that size. The first rows are
	/// those of `kept`, if there are any. `step(i, n)` comes before evaluation `i` of `n` and may
	/// stop it.
	pub fn latent(
		&mut self,
		codes: &[u32],
		texts: [&[f32]; 2],
		noise: &[f32],
		kept: &[f32],
		sampler: Sampler,
		step: &mut dyn FnMut(usize, usize) -> Result<(), String>,
	) -> Result<Vec<f32>, String> {
		let start = self.net.g().mark();
		let r = self.denoise(codes, texts, noise, kept, sampler, step);
		self.net.g().reset(&start);
		r
	}

	fn denoise(
		&mut self,
		codes: &[u32],
		texts: [&[f32]; 2],
		noise: &[f32],
		kept: &[f32],
		sampler: Sampler,
		step: &mut dyn FnMut(usize, usize) -> Result<(), String>,
	) -> Result<Vec<f32>, String> {
		let (w, tw, frames) = (self.d.w, self.text.w, codes.len());
		if frames == 0 || frames > MAX_SECONDS * RATE || noise.len() != frames * LATENT {
			return Err(format!(
				"{frames} music tokens and {} values of noise",
				noise.len()
			));
		}
		if kept.len() >= noise.len() || !kept.len().is_multiple_of(LATENT) {
			return Err(format!("{} values of a latent to keep", kept.len()));
		}
		// (an even number of rows: the last token again, over silence)
		let n = frames.next_multiple_of(2);
		let lens = texts.map(|t| t.len() / tw);
		let time = lens[0] + lens[1] + 1;
		let (from, all) = (time + 1, time + 1 + n);
		let source: Vec<f32> = {
			let s = self.silence.iter().cycle();
			s.take(n * LATENT).copied().collect()
		};

		// the rows of the sequence, without the latent's part and the time
		let mut rows = Vec::with_capacity(all * w);
		for (b, n) in self.bias.iter().zip(lens) {
			(0..n).for_each(|_| rows.extend_from_slice(b));
		}
		rows.extend_from_slice(&self.voice);
		rows.resize(from * w, 0.0);
		(0..n).for_each(|t| rows.extend_from_slice(&self.base[(t < frames) as usize]));
		let mark = |t: usize| match t.is_multiple_of(MARK) {
			true => (t / MARK + 1).min(MARKS - 1),
			false => 0,
		};
		let mut marks = Vec::with_capacity(n * w);
		(0..n).for_each(|t| marks.extend_from_slice(&self.marked[mark(t) * w..][..w]));
		let mut tokens = Vec::with_capacity(n * TOKEN);
		for t in 0..n {
			let c = codes[t.min(frames - 1)] as usize;
			let row = self.codes.chunks_exact(TOKEN).nth(c);
			tokens.extend_from_slice(row.ok_or_else(|| format!("no music token {c}"))?);
		}
		let times = sampler.evaluations();
		let embedded = self.times(&times)?;
		let turned: Vec<u32> = (0..all as u32).rev().collect();

		let (text, song) = (self.texts, [self.source, self.marks, self.tokens]);
		let g = self.net.g();
		let fixed = g.put(&rows)?;
		let back = g.put(&turned)?;
		let mut s = Steps::default();
		let mut at = 0;
		for ((t, n), m) in texts.iter().zip(lens).zip(text) {
			let x = g.put(t)?;
			s.gemm(
				(x, tw),
				(m, tw),
				(fixed.plus(at * w), w),
				[n, w, tw],
				mode::ADD,
			);
			at += n;
		}
		for ((x, k), m) in [(&source, LATENT), (&marks, w), (&tokens, TOKEN)]
			.into_iter()
			.zip(song)
		{
			let x = g.put(x)?;
			s.then().gemm(
				(x, k),
				(m, k),
				(fixed.plus(from * w), w),
				[n, w, k],
				mode::ADD,
			);
		}
		g.run(&s)?;

		let xs = g.alloc(all.next_multiple_of(64) * w)?;
		let (xt, y) = (g.alloc(n * LATENT)?, g.alloc(n * LATENT)?);
		let jobs = match &self.layers {
			Stack::Int8(t) => Some(t.jobs(g, xs, [all, from], self.watch.is_some())?),
			Stack::Float(_) => None,
		};
		let count = times.len();
		let velocity = |i: usize, t: f32, state: &[f32]| -> Result<Vec<f32>, String> {
			step(i, count)?;
			let mut x = state.to_vec();
			for ((x, r), e) in x.iter_mut().zip(kept).zip(noise) {
				*x = (1.0 - t) * r + t * e;
			}
			x.extend_from_slice(&source[frames * LATENT..]);
			let g = self.net.g();
			g.upload(xt, &x)?;
			let mut s = Steps::default();
			let row = embedded.plus(i * w);
			s.el(El::Zero, [None, None, Some(xs), None], [all, w], [0, 0])
				.then()
				.el(
					El::Add,
					[Some(fixed), None, Some(xs), None],
					[all, w],
					[0, 0],
				)
				.then()
				.el(
					El::Add,
					[Some(row), None, Some(xs.plus(time * w)), None],
					[1, w],
					[0, 0],
				)
				.gemm(
					(xt, LATENT),
					(self.x, LATENT),
					(xs.plus(from * w), w),
					[n, w, LATENT],
					mode::ADD,
				);
			g.run(&s)?;
			if let Some(f) = &mut self.watch {
				f(i, "X", &self.net.g().download::<f32>(xs, all * w)?);
			}
			// (for checks: the residual with what the next layer adds to it)
			let mut seen = |net: &mut Net, n: usize, more: Option<At>| -> Result<(), String> {
				let Some(f) = &mut self.watch else {
					return Ok(());
				};
				let mut x: Vec<f32> = net.g().download(xs, all * w)?;
				if let Some(m) = more {
					add(&mut x, &net.g().download::<f32>(m, all * w)?);
				}
				f(i, &format!("L{n}"), &x);
				Ok(())
			};
			match (&self.layers, &jobs) {
				(Stack::Int8(t), Some((jobs, side))) => {
					t.run(jobs, |n| seen(&mut self.net, n, Some(*side)))?;
					let mut s = Steps::default();
					s.el(
						El::Add,
						[Some(*side), None, Some(xs), None],
						[all, w],
						[0, 0],
					);
					self.net.g().run(&s)?;
				}
				(Stack::Float(layers), _) => {
					for (n, (c, m, k)) in layers.iter().enumerate() {
						let way = Way {
							full: true,
							back: k.back.then_some(back),
							refiner: k.refiner.map(|[k, v]| Refiner { k, v, from }),
						};
						self.net.over(c, m, &FLOAT, (xs, all), None, &way)?;
						seen(&mut self.net, n, None)?;
					}
				}
				_ => return Err("no jobs for the layers".into()),
			}
			let g = self.net.g();
			let song = xs.plus(from * w);
			let mut s = Steps::default();
			s.norm((song, w), (self.norm, 1), song, [n, w]).then().gemm(
				(song, w),
				(self.out, w),
				(y, LATENT),
				[n, LATENT, w],
				0,
			);
			g.run(&s)?;
			let mut v: Vec<f32> = g.download(y, frames * LATENT)?;
			for r in v.chunks_exact_mut(LATENT) {
				add(r, &self.shift);
			}
			if let Some(f) = &mut self.watch {
				f(i, "v", &v);
			}
			Ok(v)
		};
		let mut z = sampler.run(noise, velocity)?;
		z[..kept.len()].copy_from_slice(kept);
		Ok(z)
	}
}

/// `w` `[..][k]` transposed.
fn transposed(w: &[f32], k: usize) -> Vec<f32> {
	(0..k)
		.flat_map(|i| w.iter().skip(i).step_by(k).copied())
		.collect()
}

/// The learned keys and values of the layer `p`.
fn refiner(
	ck: &Checkpoint,
	net: &mut Net,
	d: &Dims,
	attn: bool,
	p: &str,
) -> Result<[At; 2], String> {
	let k = if attn { DA } else { D };
	let scale = ck.vec(&format!("{p}.refiner_scale"), 1)?[0];
	// (a score is divided by 16, the root of the attention's width)
	let root = 16.0 / (k as f32).sqrt();
	let mut one = |n: &str, by: f32| -> Result<At, String> {
		let v = ck.vec(&format!("{p}.{n}"), Refiner::ROWS * d.w)?;
		let heads = (0..d.w / k).flat_map(|h| columns(&v, d.w, h * k, k));
		net.g().put(&heads.map(|v| v * by).collect::<Vec<f32>>())
	};
	Ok([one("refiner_key", root)?, one("refiner_value", scale)?])
}

/// The rows of a file of reference data against ours: the difference's part of its size.
pub fn off(ours: &[f32], theirs: &[f32]) -> f64 {
	let sum = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
		let pairs = ours.iter().zip(theirs);
		pairs.map(|(&a, &b)| f(a as f64, b as f64)).sum()
	};
	(sum(&|a, b| (a - b).powi(2)) / sum(&|_, b| b * b)).sqrt()
}

impl Condition {
	/// Its two texts through the encoders of `dit`.
	pub fn encode(&self, dit: &mut Dit) -> Result<[Vec<f32>; 2], String> {
		let [a, b] = self.texts();
		let (a, b) = (dit.tokens_of(0, &a), dit.tokens_of(1, &b));
		Ok([dit.encode(0, &a)?, dit.encode(1, &b)?])
	}
}
