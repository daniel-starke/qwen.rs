//! The DFlash2 drafters of Qwen3.8-27B and Muse-Glimmer-1.5-30B for the discrete GPU: their float forward
//! ([`Drafter`]), their build, and how many of their drafts a text takes ([`Drafter::taken`]).
//!
//! It drafts a block at once: the last token and [`Config::block`] - 1 masks at the positions from
//! that token's on. The block attends to itself and to the positions before it, whose keys and values
//! come from the hidden states after five of the model's layers. A candidate selector then picks a
//! path through the best tokens of each position. The block's embeddings are the model's as its table has
//! them, also where the model itself normalizes them (Muse-Glimmer).
//!
//! `dflash.safetensors`, matrices as in [`super::build`]:
//!
//! | tensor | content |
//! |---|---|
//! | `fc.J` `[w][w]` | of the hidden states after the `J`th of those layers; the five products' sum, normed by `hidden_norm`, is what keys and values of earlier positions are made of |
//! | `layers.I.NAME` | a layer's matrices ([`MATS`]) and vectors ([`VECS`]) |
//! | `norm` | the final norm, before the model's output head |
//! | `selector.hidden` `[rank][w]` | of the head's input |
//! | `selector.before`, `selector.after` `F16` `[vocab][rank]` | the token before, and the candidate |
//!
//! The metadata's `config` is the checkpoint's `config.json`.

use super::build::{self, Cal, Format, Moments};
use super::*;
use crate::st::{parse_json, Json};

pub const FILE: &str = crate::cardfile::DFLASH;

/// Positions between two calibration blocks.
const STRIDE: usize = 16;

/// The matrices of a layer: name, the checkpoint's, and which of [`Config::widths`] they read.
const MATS: [(&str, &str, usize); 9] = [
	("attn_conv", "attention_conv.kernel_projection", 0),
	("attn.q", "self_attn.q_proj", 1),
	("attn.k", "self_attn.k_proj", 2),
	("attn.v", "self_attn.v_proj", 2),
	("attn.o", "self_attn.o_proj", 3),
	("mlp_conv", "mlp_conv.kernel_projection", 4),
	("mlp.gate", "mlp.gate_proj", 5),
	("mlp.up", "mlp.up_proj", 5),
	("mlp.down", "mlp.down_proj", 6),
];

/// The vectors of a layer.
const VECS: [(&str, &str); 6] = [
	("attn_norm", "input_layernorm.weight"),
	("mlp_norm", "post_attention_layernorm.weight"),
	("attn.q_norm", "self_attn.q_norm.weight"),
	("attn.k_norm", "self_attn.k_norm.weight"),
	("attn_conv.base", "attention_conv.base_kernel"),
	("mlp_conv.base", "mlp_conv.base_kernel"),
];

pub struct Config {
	/// the model's hidden size, which it has too
	pub w: usize,
	pub block: usize,
	pub mask: u32,
	/// the layers whose output it reads
	pub reads: Vec<usize>,
	layers: usize,
	window: usize,
	theta: f64,
	/// of all its norms
	pub eps: f32,
	heads: usize,
	kv: usize,
	hd: usize,
	ff: usize,
	/// channels that share a dynamic tap
	group: usize,
	rank: usize,
	best: usize,
}

impl Config {
	fn of(c: &Json) -> Result<Config, String> {
		let d = c.get("dflash_config").ok_or("config: no DFlash drafter")?;
		let num = |c: &Json, k: &str| {
			let v = c.get(k).and_then(Json::num);
			v.ok_or_else(|| format!("drafter's config: no {k}"))
		};
		let n = |c: &Json, k: &str| num(c, k).map(|v| v as usize);
		let reads = d.get("target_layer_ids").map_or(&[][..], Json::arr).iter();
		let rope = c.get("rope_parameters").ok_or("config: no rope")?;
		let o = Config {
			w: n(c, "hidden_size")?,
			block: n(d, "block_size")?,
			mask: n(d, "mask_token_id")? as u32,
			reads: reads.filter_map(Json::num).map(|v| v as usize).collect(),
			layers: n(c, "num_hidden_layers")?,
			window: n(c, "sliding_window")?,
			theta: num(rope, "rope_theta")?,
			eps: num(c, "rms_norm_eps")? as f32,
			heads: n(c, "num_attention_heads")?,
			kv: n(c, "num_key_value_heads")?,
			hd: n(c, "head_dim")?,
			ff: n(c, "intermediate_size")?,
			group: n(d, "conv_group_size")?,
			rank: n(d, "selector_rank")?,
			best: n(d, "selector_top_k")?,
		};
		match n(d, "conv_kernel_size")? == 2 && !o.reads.is_empty() {
			true => Ok(o),
			false => Err("the drafter is not for this model".into()),
		}
	}

	/// Whether it drafts for a model of the hidden size `w` with `nl` layers.
	pub fn fits(&self, w: usize, nl: usize) -> bool {
		self.w == w && self.reads.iter().all(|&l| l < nl)
	}

	/// Layers, positions before a block that it sees, heads, key heads, a head's width, width of the
	/// feed-forward part, channels of a tap, width of the selector.
	pub fn sizes(&self) -> [usize; 8] {
		[
			self.layers,
			self.window,
			self.heads,
			self.kv,
			self.hd,
			self.ff,
			self.group,
			self.rank,
		]
	}

	/// The base of its rotary angles.
	pub fn theta(&self) -> f64 {
		self.theta
	}

	/// Tokens of a position that the selector chooses from.
	pub fn best(&self) -> usize {
		self.best
	}

	/// That of the build's file `f`.
	pub fn of_file(f: &Checkpoint) -> Result<Config, String> {
		let c = f.meta("config").ok_or("drafter: no config")?;
		Config::of(&parse_json(c.as_bytes())?)
	}

	/// Widths of the inputs: the convolution's taps, queries, keys and values, output; the second
	/// convolution's, gate and up, down.
	fn widths(&self) -> [usize; 7] {
		let w = self.w;
		[w, w, w, self.heads * self.hd, w, w, self.ff]
	}

	/// Rows of each of [`MATS`].
	fn rows(&self) -> [usize; 9] {
		let w = self.w;
		let (taps, q, kv) = (4 * w / self.group, self.heads * self.hd, self.kv * self.hd);
		[taps, q, kv, kv, w, taps, self.ff, self.ff, w]
	}
}

/// Its attention.
impl Config {
	/// The attention of the blocks, each at its text's first row and its position there, on the card,
	/// with products in f16.
	fn gather_on(
		&self,
		g: &mut Gpu,
		seqs: &[Seq],
		[q, k, v, ck, cv]: [&[f32]; 5],
	) -> Result<Vec<f32>, String> {
		/// queries at once
		const ROWS: usize = 2048;
		let c = self;
		let (b, hd, wq, kv) = (c.block, c.hd, c.heads * c.hd, c.kv * c.hd);
		let mut o = Vec::with_capacity(q.len());
		for s in seqs {
			// (the products take whole blocks of 16 rows; those behind the last are zeros nobody sees)
			let nc = s.n.next_multiple_of(16);
			for blocks in s.blocks.chunks((ROWS / b).max(1)) {
				let (r0, m) = (o.len() / wq, blocks.len() * b);
				let (mp, start) = (m.next_multiple_of(16), g.mark());
				let nk = nc + mp;
				let whole = |x: &[f32], rows: usize, k: usize| {
					let mut x = x.to_vec();
					x.resize(rows * k, 0.0);
					x
				};
				let qa = g.put(&whole(&q[r0 * wq..][..m * wq], mp, wq))?;
				// the context's keys, then the blocks' own
				let mut both = |c: &[f32], own: &[f32]| {
					let mut x = whole(&c[s.at * kv..][..s.n * kv], nc, kv);
					x.extend(whole(&own[r0 * kv..][..m * kv], mp, kv));
					g.put(&x)
				};
				let (ka, va) = (both(ck, k)?, both(cv, v)?);
				let words = nk.div_ceil(32);
				let mut mask = vec![0u32; mp * words];
				for (r, row) in mask.chunks_exact_mut(words).take(m).enumerate() {
					let p = blocks[r / b];
					let first = (p + r % b + 1).saturating_sub(c.window).min(p);
					let own = nc + r / b * b;
					let seen = (first..p).chain(own..own + b);
					seen.for_each(|i| row[i / 32] |= 1 << (i % 32));
				}
				let (mask, oa) = (g.put(&mask)?, g.alloc(mp * wq)?);
				let heads = (g.free().0 as usize / (4 * mp * nk) / 2).clamp(1, c.heads);
				let sc = (0..heads).map(|_| g.alloc(mp * nk));
				let sc = sc.collect::<Result<Vec<_>, _>>()?;
				let of = |h: usize| h / (c.heads / c.kv) * hd;
				let mut st = Steps::default();
				for h0 in (0..c.heads).step_by(heads) {
					let hs = h0..(h0 + heads).min(c.heads);
					let at = |h: usize| (sc[h - h0], nk);
					st.then();
					for h in hs.clone() {
						let (q, k) = ((qa.plus(h * hd), wq), (ka.plus(of(h)), kv));
						st.gemm_half(q, k, at(h), [mp, nk, hd], false);
					}
					st.then();
					for h in hs.clone() {
						st.soft_masked(at(h).0, mask, [m, nk], hd);
					}
					st.then();
					for h in hs {
						let (v, o) = ((va.plus(of(h)), kv), (oa.plus(h * hd), wq));
						st.gemm_half(at(h), v, o, [mp, hd, nk], true);
					}
				}
				g.run(&st)?;
				o.extend(g.download::<f32>(oa, m * wq)?);
				g.reset(&start);
			}
		}
		Ok(o)
	}

	/// The same on the cores.
	fn gather(&self, blocks: &[(usize, usize)], [q, k, v, ck, cv]: [&[f32]; 5]) -> Vec<f32> {
		let c = self;
		let (b, hd, kv) = (c.block, c.hd, c.kv * c.hd);
		let mut o = vec![0f32; q.len()];
		refm::par_rows(&mut o, c.heads * hd, |r, o| {
			let (at, p) = blocks[r / b];
			// (a query sees the last `window` positions up to its own, and its whole block)
			let first = (p + r % b + 1).saturating_sub(c.window).min(p);
			for (h, o) in o.chunks_exact_mut(hd).enumerate() {
				let kh = h / (c.heads / c.kv) * hd;
				let q = &q[(r * c.heads + h) * hd..][..hd];
				let rows = (first..p).map(|j| (ck, cv, at + j));
				let own = (0..b).map(|j| (k, v, r / b * b + j));
				let rows: Vec<_> = rows.chain(own).collect();
				let score = |&(k, _, j): &(&[f32], &[f32], usize)| {
					dot(q, &k[j * kv + kh..][..hd]) / (hd as f32).sqrt()
				};
				let mut s: Vec<f32> = rows.iter().map(score).collect();
				let most = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
				s.iter_mut().for_each(|s| *s = (*s - most).exp());
				let sum: f32 = s.iter().sum();
				for (&(_, v, j), s) in rows.iter().zip(&s) {
					let (v, s) = (&v[j * kv + kh..][..hd], s / sum);
					o.iter_mut().zip(v).for_each(|(o, v)| *o += s * v);
				}
			}
		});
		o
	}
}

/// The model's embeddings `[ids][w]` of the tokens `ids`, as its table has them.
pub(crate) type Embed<'a> = &'a dyn Fn(&[u32]) -> Result<Vec<f32>, String>;

/// Where its weights are from.
enum From {
	Float(Checkpoint),
	Built(Checkpoint),
}

pub struct Drafter {
	pub c: Config,
	from: From,
}

/// A text: where its hidden states start, and the blocks' first positions in it.
struct Seq {
	at: usize,
	n: usize,
	blocks: Vec<usize>,
}

impl Drafter {
	/// The checkpoint in `dir`.
	pub fn open(dir: &Path) -> Result<Drafter, String> {
		let ck = Checkpoint::open_dir(dir)?;
		Ok(Drafter {
			c: Config::of(&ck.config)?,
			from: From::Float(ck),
		})
	}

	/// The build's file `p`.
	pub fn built(p: &Path) -> Result<Drafter, String> {
		let f = layer::open(p)?.0;
		Ok(Drafter {
			c: Config::of_file(&f)?,
			from: From::Built(f),
		})
	}

	/// Matrix `own` of the file, which is `theirs` in the checkpoint.
	fn mat(&self, own: &str, theirs: &str, rows: usize, k: usize) -> Result<Vec<f32>, String> {
		match &self.from {
			From::Float(ck) => ck.mat(&format!("{theirs}.weight"), rows, k),
			From::Built(f) => layer::read_float(f, own, true),
		}
	}

	fn vec(&self, own: &str, theirs: &str) -> Result<Vec<f32>, String> {
		match &self.from {
			From::Float(ck) => ck.f32(theirs),
			From::Built(f) => f.f32(own),
		}
	}

	fn fc(&self, j: usize) -> Result<Vec<f32>, String> {
		match &self.from {
			From::Float(ck) => {
				let all = self.c.reads.len() * self.c.w;
				let w = ck.mat("fc.weight", self.c.w, all)?;
				Ok(build::columns(&w, all, j * self.c.w, self.c.w))
			}
			From::Built(f) => layer::read_float(f, &format!("fc.{j}"), true),
		}
	}

	/// What the context's keys and values are made of, from the hidden states that `read` has after a
	/// layer; `done` gets each of the matrices and its input.
	fn context(
		&self,
		g: &mut Gpu,
		read: &dyn Fn(usize) -> Result<Vec<f32>, String>,
		done: &mut dyn FnMut(&mut Gpu, usize, Vec<f32>, &[f32]) -> Result<(), String>,
	) -> Result<Vec<f32>, String> {
		let mut y = Vec::new();
		for (j, &l) in self.c.reads.iter().enumerate() {
			let (x, w) = (read(l)?, self.fc(j)?);
			let mark = g.mark();
			let at = put_mat(g, &w, self.c.w)?;
			let p = products(g, &x, self.c.w, &[(at, self.c.w)], None)?.remove(0);
			g.reset(&mark);
			match y.is_empty() {
				true => y = p,
				false => y.iter_mut().zip(&p).for_each(|(a, b)| *a += b),
			}
			done(g, j, w, &x)?;
		}
		let norm = self.vec("hidden_norm", "hidden_norm.weight")?;
		Ok(self.norm(&y, &norm))
	}

	/// The rows `x` of its width, normalized, times `w`.
	fn norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
		refm::rmsnorm_eps(x, self.c.w, w, self.c.eps)
	}

	/// The embeddings of each block: `first`, then masks.
	fn start(&self, embed: Embed, first: &[u32]) -> Result<Vec<f32>, String> {
		let masks = std::iter::repeat_n(self.c.mask, self.c.block - 1);
		let block = |&t: &u32| std::iter::once(t).chain(masks.clone());
		embed(&first.iter().flat_map(block).collect::<Vec<_>>())
	}

	/// Layer `i` over the blocks `x` `[..][block][w]` of `seqs` with the context `ctx`; with `grams`
	/// the second moments of what its matrices read. The matrices, as read.
	fn layer(
		&self,
		g: &mut Gpu,
		i: usize,
		(seqs, ctx): (&[Seq], &[f32]),
		x: &mut [f32],
		grams: Option<&[At]>,
	) -> Result<Vec<Vec<f32>>, String> {
		let c = &self.c;
		let (rows, widths) = (c.rows(), c.widths());
		let name = |n: &str| format!("layers.{i}.{n}");
		let (mut mats, mut w) = (Vec::new(), Vec::new());
		for ((own, theirs, t), &n) in MATS.iter().zip(&rows) {
			let v = self.mat(&name(own), &name(theirs), n, widths[*t])?;
			w.push((put_mat(g, &v, n)?, n));
			mats.push(v);
		}
		let v = VECS.iter().map(|(a, b)| self.vec(&name(a), &name(b)));
		let v = v.collect::<Result<Vec<_>, _>>()?;
		let to = |t: usize| grams.map(|g| g[t]);
		let add = |x: &mut [f32], y: &[f32]| x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
		// attention
		let h = self.norm(x, &v[0]);
		let taps = products(g, &h, self.c.w, &w[..1], to(0))?.remove(0);
		let h = self.conv(&h, &taps, &v[4], 0);
		let q = products(g, &h, self.c.w, &w[1..2], to(1))?.remove(0);
		let mut own = products(g, &h, self.c.w, &w[2..4], to(2))?;
		let mut of = products(g, ctx, self.c.w, &w[2..4], to(2))?;
		let (val, k) = (own.remove(1), own.remove(0));
		let (cv, ck) = (of.remove(1), of.remove(0));
		let o = self.attend(g, seqs, [q, k, val, ck, cv], &v[2], &v[3])?;
		let o = products(g, &o, widths[3], &w[4..5], to(3))?.remove(0);
		add(x, &self.conv(&o, &taps, &v[4], 1));
		// feed-forward
		let h = self.norm(x, &v[1]);
		let taps = products(g, &h, self.c.w, &w[5..6], to(4))?.remove(0);
		let h = self.conv(&h, &taps, &v[5], 0);
		let mut o = Vec::with_capacity(h.len());
		for h in h.chunks(CHUNK * self.c.w) {
			let mut y = products(g, h, self.c.w, &w[6..8], to(5))?;
			let (mut up, gate) = (y.remove(1), y.remove(0));
			refm::par_rows(&mut up, c.ff, |t, up| {
				quant::act::silu_mul_assign(&gate[t * c.ff..][..c.ff], up)
			});
			o.extend(products(g, &up, c.ff, &w[8..9], to(6))?.remove(0));
		}
		add(x, &self.conv(&o, &taps, &v[5], 1));
		Ok(mats)
	}

	/// The convolution before (`half` 0) or after a sublayer, in each block: a position and the one
	/// before it, by static taps `base` `[2][2][w]` and those of each position, `[2][2][groups]`.
	fn conv(&self, h: &[f32], taps: &[f32], base: &[f32], half: usize) -> Vec<f32> {
		let (b, groups) = (self.c.block, self.c.w / self.c.group);
		let mut y = vec![0f32; h.len()];
		refm::par_rows(&mut y, self.c.w, |r, y| {
			for o in 0..(r % b + 1).min(2) {
				let at = 2 * half + o;
				let (x, s) = (
					&h[(r - o) * self.c.w..][..self.c.w],
					&base[at * self.c.w..][..self.c.w],
				);
				let d = &taps[r * 4 * groups + at * groups..][..groups];
				for (c, y) in y.iter_mut().enumerate() {
					*y += (s[c] + d[c / self.c.group]) * x[c];
				}
			}
		});
		y
	}

	/// The norm of each head's `x` `[..][hd]` and its rotation; `at`: the positions of the rows.
	fn turn(
		&self,
		x: &mut [f32],
		heads: usize,
		norm: &[f32],
		at: &(dyn Fn(usize) -> usize + Sync),
	) {
		let (hd, half) = (self.c.hd, self.c.hd / 2);
		let f: Vec<f64> = (0..half)
			.map(|i| self.c.theta.powf(-(i as f64) / half as f64))
			.collect();
		refm::par_rows(x, heads * hd, |r, x| {
			let p = at(r) as f64;
			let cs: Vec<(f64, f64)> = f.iter().map(|f| (p * f).sin_cos()).collect();
			for x in x.chunks_exact_mut(hd) {
				let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / hd as f64;
				let s = 1.0 / (ms + self.c.eps as f64).sqrt();
				let normed = x.iter_mut().zip(norm);
				normed.for_each(|(x, n)| *x = (*x as f64 * s) as f32 * n);
				for (i, &(s, c)) in cs.iter().enumerate() {
					let (a, b) = (x[i] as f64, x[i + half] as f64);
					x[i] = (a * c - b * s) as f32;
					x[i + half] = (b * c + a * s) as f32;
				}
			}
		});
	}

	/// What each block's positions gather: queries, keys and values of the blocks, keys and values of
	/// the context; `qn`, `kn`: the norms. On the cores, unless the card has [`Gpu::chains`].
	fn attend(
		&self,
		g: &mut Gpu,
		seqs: &[Seq],
		[mut q, mut k, v, mut ck, cv]: [Vec<f32>; 5],
		qn: &[f32],
		kn: &[f32],
	) -> Result<Vec<f32>, String> {
		let c = &self.c;
		let b = c.block;
		// the blocks: their text's first row in the context, and their position in it
		let blocks: Vec<(usize, usize)> = seqs
			.iter()
			.flat_map(|s| s.blocks.iter().map(move |&p| (s.at, p)))
			.collect();
		let pos: Vec<usize> = seqs.iter().flat_map(|s| 0..s.n).collect();
		self.turn(&mut q, c.heads, qn, &|r| blocks[r / b].1 + r % b);
		self.turn(&mut k, c.kv, kn, &|r| blocks[r / b].1 + r % b);
		self.turn(&mut ck, c.kv, kn, &|r| pos[r]);
		match g.chains {
			true => c.gather_on(g, seqs, [&q, &k, &v, &ck, &cv]),
			false => Ok(c.gather(&blocks, [&q, &k, &v, &ck, &cv])),
		}
	}

	/// How many of its drafts are the tokens that follow: per text, with its hidden states after the
	/// layers it reads `[..][n][w]`, the mean number a block. `head`: the model's. (The selector adds to
	/// that one's results as they are, also where the model limits its logits, as Muse-Glimmer does.)
	pub(crate) fn taken(
		&self,
		g: &mut Gpu,
		embed: Embed,
		head: &[f32],
		texts: &[(&Text, Vec<Vec<f32>>)],
	) -> Result<Vec<f64>, String> {
		/// positions between two blocks
		const EVERY: usize = 8;
		let (b, v) = (self.c.block, head.len() / self.c.w);
		let start = g.mark();
		let (mut seqs, mut first, mut at) = (Vec::new(), Vec::new(), 0);
		for (t, _) in texts {
			let n = t.ids.len();
			let blocks = t.scored.iter().copied().step_by(EVERY);
			let blocks: Vec<usize> = blocks.filter(|&p| p > 0 && p + b <= n).collect();
			first.extend(blocks.iter().map(|&p| t.ids[p]));
			seqs.push(Seq { at, n, blocks });
			at += n;
		}
		let read = |l: usize| {
			let j = self.c.reads.iter().position(|&r| r == l).unwrap();
			Ok(texts.iter().flat_map(|t| &t.1[j]).copied().collect())
		};
		let ctx = self.context(g, &read, &mut |_, _, _, _| Ok(()))?;
		let mut x = self.start(embed, &first)?;
		for i in 0..self.c.layers {
			let mark = g.mark();
			self.layer(g, i, (&seqs, &ctx), &mut x, None)?;
			g.reset(&mark);
		}
		let x = self.norm(&x, &self.vec("norm", "norm.weight")?);
		let (r, sel) = (self.c.rank, "candidate_selector");
		let w = self.mat(
			"selector.hidden",
			&format!("{sel}.hidden_projection"),
			r,
			self.c.w,
		)?;
		let w = (put_mat(g, &w, r)?, r);
		let hidden = products(g, &x, self.c.w, &[w], None)?.remove(0);
		let before = self.vec("selector.before", &format!("{sel}.predecessor_codebook"))?;
		let after = self.vec("selector.after", &format!("{sel}.successor_codebook"))?;
		// (the rows that the fast product takes, and the rest)
		let fast = v / 256 * 256;
		let mut parts = Vec::new();
		for r in [0..fast, fast..v].into_iter().filter(|r| !r.is_empty()) {
			let w = &head[r.start * self.c.w..r.end * self.c.w];
			parts.push((put_mat(g, w, r.len())?, r.len()));
		}
		// the best tokens of every position
		let mut best: Vec<Vec<(f32, u32)>> = Vec::new();
		for x in x.chunks(1024 * self.c.w) {
			let l = products(g, x, self.c.w, &parts, None)?;
			let mut top = vec![Vec::new(); x.len() / self.c.w];
			let p = top.as_mut_ptr() as usize;
			quant::par_for(top.len(), |r| {
				let row = |(l, p): (&Vec<f32>, &(_, usize))| l[r * p.1..][..p.1].to_vec();
				let row = l.iter().zip(&parts).flat_map(row);
				let mut o: Vec<(f32, u32)> = row.zip(0..).collect();
				o.select_nth_unstable_by(self.c.best, |a, b| b.0.total_cmp(&a.0));
				// (a vector of its own: the other one has room for all tokens)
				let o = o[..self.c.best].to_vec();
				// SAFETY: an element is one task's
				unsafe { *(p as *mut Vec<(f32, u32)>).add(r) = o };
			});
			best.append(&mut top);
		}
		g.reset(&start);
		let (mut out, mut at) = (Vec::new(), 0);
		for ((t, _), s) in texts.iter().zip(&seqs) {
			let mut sum = 0;
			for &p in &s.blocks {
				let mut last = t.ids[p];
				for j in 1..b {
					let by = &before[last as usize * r..][..r];
					let h = &hidden[(at * b + j) * r..][..r];
					let m: Vec<f32> = by.iter().zip(h).map(|(a, b)| a * b).collect();
					let all = best[at * b + j].iter();
					let all = all.map(|&(l, c)| (l + dot(&m, &after[c as usize * r..][..r]), c));
					last = all.max_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
					if last != t.ids[p + j] {
						break;
					}
					sum += 1;
				}
				at += 1;
			}
			out.push(sum as f64 / s.blocks.len() as f64);
		}
		Ok(out)
	}
}

/// Of a multiple of 16 values.
fn dot(a: &[f32], b: &[f32]) -> f32 {
	let mut s = [0f32; 16];
	for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
		(0..16).for_each(|i| s[i] += a[i] * b[i]);
	}
	s.iter().sum()
}

/// The drafter in `from`, calibrated on the hidden states that `cal` kept, to `p`. The card rests for
/// `pause` after each matrix of a layer.
pub(crate) fn build(
	g: &mut Gpu,
	from: &Path,
	cal: &Cal,
	p: &Path,
	(fmt, pause): (Format, Duration),
) -> Result<(), String> {
	let f = Drafter::open(from)?;
	if !f.c.fits(cal.w, cal.nl) {
		return Err(format!("{}: not a drafter of this model", from.display()));
	}
	let From::Float(own) = &f.from else {
		unreachable!()
	};
	let mut d = Dense(Vec::new());
	let ctx = f.context(g, &|l| cal.before(l + 1), &mut |g, j, w, x| {
		let start = g.mark();
		let fb = build::moments_of(g, x, f.c.w)?;
		build::quantize(g, &mut d, &format!("fc.{j}"), w, &fb, fmt)?;
		g.reset(&start);
		Ok(())
	})?;
	d.vector("hidden_norm", f.c.w, &own.f32("hidden_norm.weight")?);
	let (mut seqs, mut first, mut at) = (Vec::new(), Vec::new(), 0);
	for ids in &cal.ids {
		let n = ids.len();
		let blocks: Vec<usize> = (STRIDE / 2..n).step_by(STRIDE).collect();
		first.extend(blocks.iter().map(|&p| ids[p]));
		seqs.push(Seq { at, n, blocks });
		at += n;
	}
	let embed = |ids: &[u32]| embeddings(cal.ck, ids.iter().copied());
	let mut x = f.start(&embed, &first)?;
	let widths = f.c.widths();
	for i in 0..f.c.layers {
		let _s = span(|| format!("drafter layer {i}"));
		let start = g.mark();
		let grams = no_moments(g, &widths)?;
		let mats = f.layer(g, i, (&seqs, &ctx), &mut x, Some(&grams))?;
		let hs = grams.into_iter().zip(widths);
		let hs = hs.map(|(a, k)| Moments::at(g, a, k));
		let hs: Vec<Moments> = hs.collect::<Result<_, String>>()?;
		if !hs.iter().any(Moments::on_card) {
			g.reset(&start);
		}
		let jobs = MATS.iter().zip(mats);
		let jobs = jobs.map(|((n, _, t), w)| (format!("layers.{i}.{n}"), *t, fmt, w));
		build::encode(g, &mut d, jobs.collect(), hs, pause)?;
		g.reset(&start);
		for (n, theirs) in VECS {
			let v = own.f32(&format!("layers.{i}.{theirs}"))?;
			d.vector(&format!("layers.{i}.{n}"), v.len().min(f.c.w), &v);
		}
	}
	let norm = own.f32("norm.weight")?;
	d.vector("norm", f.c.w, &norm);
	let x = f.norm(&x, &norm);
	let (r, sel) = (f.c.rank, "candidate_selector");
	let w = own.mat(&format!("{sel}.hidden_projection.weight"), r, f.c.w)?;
	let fb = build::moments_of(g, &x, f.c.w)?;
	build::quantize(g, &mut d, "selector.hidden", w, &fb, fmt)?;
	for (n, theirs) in [("before", "predecessor"), ("after", "successor")] {
		let v = own.f32(&format!("{sel}.{theirs}_codebook"))?;
		let mut h = vec![0u16; v.len()];
		quant::f32_to_f16_slice(&v, &mut h);
		d.0.push(Tensor {
			name: format!("selector.{n}"),
			dtype: "F16",
			shape: vec![v.len() / r, r],
			data: h.iter().flat_map(|v| v.to_le_bytes()).collect(),
		});
	}
	let config = std::fs::read_to_string(own.dir.join(build::CONFIG));
	let config = config.map_err(|e| format!("drafter's config: {e}"))?;
	let config = config.split_whitespace().collect::<Vec<_>>().join(" ");
	let meta = [
		("format", "qwen35-dflash".to_string()),
		("basis", layer::basis(true).into()),
		("config", config.replace('"', "\\\"")),
	];
	file::write(p, &meta, &d.0)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::search::Rng;

	/// The attention on the card is that on the cores: texts that are longer than the window and
	/// shorter, blocks of 8 and of 16, at a text's start too.
	#[test]
	fn the_card_gathers_what_the_cores_do() {
		let Ok(mut g) = Gpu::new() else {
			eprintln!("no card: skipped");
			return;
		};
		let mut r = Rng(11);
		let mut random = |n: usize| -> Vec<f32> {
			let mut one = || (r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
			(0..n).map(|_| 2.0 * one()).collect()
		};
		for block in [8, 16] {
			let c = Config {
				w: 512,
				block,
				mask: 0,
				reads: vec![0],
				layers: 1,
				window: 100,
				theta: 1e4,
				eps: 1e-5,
				heads: 4,
				kv: 2,
				hd: 128,
				ff: 512,
				group: 1,
				rank: 1,
				best: 1,
			};
			let seq = |at, n: usize, by| Seq {
				at,
				n,
				blocks: (0..n).step_by(by).collect(),
			};
			let seqs = [seq(0, 333, 9), seq(333, 41, 40), seq(374, 2500, 11)];
			let blocks = seqs
				.iter()
				.flat_map(|s| s.blocks.iter().map(|&p| (s.at, p)));
			let blocks: Vec<_> = blocks.collect();
			let (rows, n) = (blocks.len() * block, 374 + 2500);
			let [q, k, v] = [512, 256, 256].map(|w| random(rows * w));
			let [ck, cv] = [256, 256].map(|w| random(n * w));
			let x = [&q[..], &k[..], &v[..], &ck[..], &cv[..]];
			let (a, b) = (c.gather_on(&mut g, &seqs, x).unwrap(), c.gather(&blocks, x));
			assert_eq!(a.len(), b.len());
			let off = a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum::<f32>();
			let off = (off / b.iter().map(|b| b * b).sum::<f32>()).sqrt();
			assert!(off < 1e-3, "{block}: {off}");
		}
	}
}
