//! The float model on the card, one layer at a time ([`Net`]), and its reference points
//! ([`write_ref`]), laid out as the 27B's ([`crate::qwen35`]) without the MTP layer's files. `X.f32`
//! has the embeddings behind their norm.

use std::path::Path;
use std::time::Instant;

use super::{Dims, CAP, DA, EPS, OUT, POST_EPS, QUERY};
use crate::flash::refpts::Kl;
use crate::gpu::{mode, At, El, Gpu, Steps};
use crate::qwen35::{self as q, Head, Matrix, Scores, Text, Weights, CHUNK, SHORT};
use crate::refm;
use crate::st::Checkpoint;

/// The widths of what a layer's matrices read: q, k, v and the gate, the attention's output matrix,
/// gate and up, down.
pub fn taps(d: &Dims) -> [usize; 4] {
	[d.w, d.wo(), d.w, d.ff]
}

/// The matrices of a layer.
pub fn matrices(d: &Dims) -> [Matrix; 8] {
	let (w, wo, kv, ff) = (d.w, d.wo(), d.kv(), d.ff);
	[
		("attn.q", "self_attn.q_proj", wo, 0),
		("attn.k", "self_attn.k_proj", kv, 0),
		("attn.v", "self_attn.v_proj", kv, 0),
		("attn.gate", "self_attn.gate_proj", wo, 0),
		("attn.o", "self_attn.o_proj", w, 1),
		("mlp.gate", "mlp.gate_proj", ff, 2),
		("mlp.up", "mlp.up_proj", ff, 2),
		("mlp.down", "mlp.down_proj", w, 3),
	]
	.map(|(name, tensor, n, tap)| Matrix {
		name,
		tensor,
		n,
		k: taps(d)[tap],
		tap,
	})
}

/// How an input is rounded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
	/// as for the 27B
	Of(q::Act),
	/// int8 as it is, not transformed, a scale per row
	Plain,
	/// NVFP4 with a factor per row
	Nv,
}

pub const FLOAT: [Act; 4] = [Act::Of(q::Act::Float); 4];

/// The norms of a layer, by their names in a build and in the checkpoint: before and behind the
/// attention, before and behind the feed-forward part.
pub const NORMS: [(&str, &str); 4] = [
	("mixer_norm", "input_layernorm"),
	("mixer_post_norm", "post_attention_layernorm"),
	("mlp_norm", "pre_feedforward_layernorm"),
	("mlp_post_norm", "post_feedforward_layernorm"),
];

/// The factors of the [`NORMS`] of layer `l`.
pub(super) fn norms(ck: &Checkpoint, l: usize) -> Result<Vec<Vec<f32>>, String> {
	let w = Dims::of(ck)?.w;
	let norm = |n: &(_, &str)| refm::norm_w(ck, &format!("{}.{}.weight", prefix(l), n.1), w);
	NORMS.iter().map(norm).collect()
}

pub(super) fn prefix(l: usize) -> String {
	format!("model.language_model.layers.{l}")
}

/// What a layer has beside its matrices, in VRAM.
pub struct Consts {
	norms: [At; 4],
	/// a head's factors behind the norm of the queries, and of the keys
	q: At,
	k: At,
	/// cosines and sines of the positions
	cs: At,
	/// positions a query sees; none: all up to its own
	window: Option<usize>,
}

/// The card and the layers' forward on it.
pub struct Net {
	g: Gpu,
	pub d: Dims,
	/// Positions of the feed-forward part, and queries of the attention, that are computed at once
	/// (a multiple of 64).
	chunk: usize,
}

impl Net {
	pub fn new(d: Dims) -> Result<Net, String> {
		let mut g = Gpu::new()?;
		g.chains = true;
		Ok(Net { g, d, chunk: CHUNK })
	}

	pub fn g(&mut self) -> &mut Gpu {
		&mut self.g
	}

	/// Those of layer `l`, for texts of up to `most` positions.
	pub fn consts(&mut self, ck: &Checkpoint, l: usize, most: usize) -> Result<Consts, String> {
		self.put_consts(&norms(ck, l)?, self.d.global(l), most)
	}

	/// Those of a layer with the factors `norms` of its four norms.
	pub(super) fn put_consts(
		&mut self,
		norms: &[Vec<f32>],
		global: bool,
		most: usize,
	) -> Result<Consts, String> {
		let (d, g) = (self.d, &mut self.g);
		let mut at = Vec::new();
		for w in norms {
			at.push(g.put(w)?);
		}
		// (a layer that sees all positions does not turn: angles of 0)
		let f = super::inv_freq().map(|f| if global { 0.0 } else { f });
		let cs: Vec<f32> = (0..most.next_multiple_of(64))
			.flat_map(|p| f.map(|w| (p as f64 * w).sin_cos()))
			.flat_map(|(s, c)| [c as f32, s as f32])
			.collect();
		Ok(Consts {
			norms: [at[0], at[1], at[2], at[3]],
			q: g.put(&[QUERY; DA])?,
			k: g.put(&[1f32; DA])?,
			cs: g.put(&cs)?,
			window: (!global).then_some(d.window),
		})
	}

	/// The checkpoint's matrices of layer `l`, bf16.
	pub fn float(&mut self, ck: &Checkpoint, l: usize) -> Result<Weights, String> {
		let mut out = Vec::new();
		for m in matrices(&self.d) {
			let (n, k) = (m.n, m.k);
			let name = format!("{}.{}.weight", prefix(l), m.tensor);
			if ck.dtype(&name)? != "BF16" || ck.shape(&name)? != [n, k] {
				return Err(format!(
					"{name}: {} {:?}, expected BF16 [{n}, {k}]",
					ck.dtype(&name)?,
					ck.shape(&name)?
				));
			}
			let mut b = vec![0u8; n * k * 2];
			ck.read_into(&name, &mut b)?;
			out.push((self.g.put(&b)?, mode::BF));
		}
		Ok(out)
	}

	/// `w` `[rows][k]` in VRAM for a product with it.
	pub fn put_mat(&mut self, w: &[f32], rows: usize) -> Result<(At, u32), String> {
		q::put_mat(&mut self.g, w, rows)
	}

	/// `x` `[n][k]` as `act` rounds it, in `r`.
	fn rounded(s: &mut Steps, x: At, r: At, [n, k]: [usize; 2], act: Act) -> At {
		match act {
			Act::Of(a) => return q::Net::rounded(s, x, r, [n, k], a, None),
			Act::Plain => s.then().act8_to(x, r, n * k, k).then(),
			Act::Nv => s.then().act_nv(x, r, [n, k]).then(),
		};
		r
	}

	/// The rows `x` `[..][k]` as `act` rounds them.
	pub fn round(&mut self, x: &[f32], k: usize, act: Act) -> Result<Vec<f32>, String> {
		let (mut out, mark) = (x.to_vec(), self.g.mark());
		for x in out.chunks_mut(self.chunk * k) {
			let at = self.g.put(x)?;
			let r = self.g.alloc(x.len())?;
			let mut s = Steps::default();
			let y = Self::rounded(&mut s, at, r, [x.len() / k, k], act);
			self.g.run(&s)?;
			self.g.download_to(y, x)?;
			self.g.reset(&mark);
		}
		Ok(out)
	}

	/// A layer over the sequence `x` `[n][w]` from its first position, in place, its matrices'
	/// inputs ([`taps`]) rounded as `act` says; adds their second moments, transformed, to `grams`.
	pub fn layer(
		&mut self,
		c: &Consts,
		ws: &Weights,
		act: &[Act; 4],
		x: &mut [f32],
		grams: Option<&[At]>,
	) -> Result<(), String> {
		let start = self.g.mark();
		let xs = self.g.put(x)?;
		self.over(c, ws, act, (xs, x.len() / self.d.w), grams)?;
		self.g.download_to(xs, x)?;
		self.g.reset(&start);
		Ok(())
	}

	/// The same over the `n` rows at `xs` in VRAM.
	pub fn over(
		&mut self,
		c: &Consts,
		ws: &Weights,
		act: &[Act; 4],
		(xs, n): (At, usize),
		grams: Option<&[At]>,
	) -> Result<(), String> {
		let (d, chunk, g) = (self.d, self.chunk, &mut self.g);
		let (w, ff, wo, kv, hq, hkv) = (d.w, d.ff, d.wo(), d.kv(), d.hq, d.hkv);
		// (the positions a product reads and writes)
		let all = n.next_multiple_of(64);
		let start = g.mark();
		let y = g.alloc(all.min(chunk) * w)?;
		let keep = g.mark();
		// room for `m` transformed or rounded rows, if anything is
		let spare = |g: &mut Gpu, m: usize, k: usize| match grams.is_some() || *act != FLOAT {
			true => g.alloc(q::Net::room(m * k)),
			false => Ok(xs),
		};
		// the input `x` of the matrices that read tap `t`
		let read = |s: &mut Steps, x: At, r: At, m: usize, t: usize| {
			let dims = [m, taps(&d)[t]];
			if let Some(g) = grams {
				q::Net::moments(s, x, r, dims, g[t]);
			}
			Self::rounded(s, x, r, dims, act[t])
		};
		// what a part makes of the rows from `t0` on, `y`, through its norm to the residual
		let add = |s: &mut Steps, t0: usize, m: usize, norm: At| {
			let to = [Some(y), None, Some(xs.plus(t0 * w)), None];
			s.then()
				.norm_eps((y, w), (norm, 1), y, [m, w], POST_EPS)
				.then()
				.el(El::Add, to, [m, w], [0, 0]);
		};

		// the attention; beside f16 weights with products in f16 too, over whole blocks of positions, of
		// which those behind the last are zeros that nobody sees
		let half = ws[0].1 == q::HALF;
		let np = if half { all } else { n };
		let (xn, r) = (g.alloc(all * w)?, spare(g, all, w)?);
		let (q0, gate) = (g.alloc(all * wo)?, g.alloc(all * wo)?);
		let (k0, v) = (g.alloc(all * kv)?, g.alloc(all * kv)?);
		let (q, k, o) = (g.alloc(np * wo)?, g.alloc(np * kv)?, g.alloc(all * wo)?);
		let mut s = Steps::default();
		s.norm_eps((xs, w), (c.norms[0], 1), xn, [n, w], EPS).then();
		let xa = read(&mut s, xn, r, n, 0);
		let rest = [None, None, Some(xa.plus(n * w)), None];
		s.then().el(El::Zero, rest, [np - n, w], [0, 0]).then();
		for (i, to) in [q0, k0, v, gate].into_iter().enumerate() {
			q::Net::mul(&mut s, xa, ws[i], to, [n, matrices(&d)[i].n, w]);
		}
		s.then()
			.norm_turn_all((q0, DA), c.q, c.cs, q, [np, hq, DA], EPS)
			.norm_turn_all((k0, DA), c.k, c.cs, k, [np, hkv, DA], EPS);
		// (the most keys that the queries of a chunk see)
		let seen = c.window.map_or(np, |w| np.min(chunk + w + 15));
		let one = np.min(chunk) * seen;
		let heads = (g.free().1 as usize / (4 * one) / 2).clamp(1, hq);
		let sc = (0..heads)
			.map(|_| g.alloc(one))
			.collect::<Result<Vec<_>, _>>()?;
		let gemm = |s: &mut Steps, a, b, c, dims: [usize; 3], tb: bool| match half {
			true => _ = s.gemm_half(a, b, c, dims, tb),
			false => _ = s.gemm(a, b, c, dims, if tb { mode::TB } else { 0 }),
		};
		for t0 in (0..np).step_by(chunk) {
			let m = chunk.min(np - t0);
			// the keys from `u0` on, `nk` of them
			let u0 = c.window.map_or(0, |w| (t0 + 1).saturating_sub(w));
			let u0 = if half { u0 / 16 * 16 } else { u0 };
			let nk = t0 + m - u0;
			for h0 in (0..hq).step_by(heads) {
				let hs = h0..(h0 + heads).min(hq);
				let of = |h: usize| h / (hq / hkv);
				s.then();
				for h in hs.clone() {
					let q = (q.plus((h * np + t0) * DA), DA);
					let k = (k.plus((of(h) * np + u0) * DA), DA);
					gemm(&mut s, q, k, (sc[h - h0], nk), [m, nk, DA], false);
				}
				s.then();
				for h in hs.clone() {
					s.soft_window(sc[h - h0], t0 - u0, [m, nk], DA, c.window);
				}
				s.then();
				for h in hs {
					let v = (v.plus(u0 * kv + of(h) * DA), kv);
					let o = (o.plus(t0 * wo + h * DA), wo);
					gemm(&mut s, (sc[h - h0], nk), v, o, [m, DA, nk], true);
				}
			}
		}
		let by = [Some(o), Some(gate), Some(o), None];
		s.then().el(El::Gate, by, [n, wo], [wo, wo]).then();
		let oa = read(&mut s, o, r, n, 1);
		for t0 in (0..n).step_by(chunk) {
			let m = chunk.min(n - t0);
			s.then();
			q::Net::mul(&mut s, oa.plus(t0 * wo), ws[4], y, [m, w, wo]);
			add(&mut s, t0, m, c.norms[1]);
		}
		g.run(&s)?;
		g.reset(&keep);

		// the feed-forward part
		let most = all.min(chunk);
		let (xn, r) = (g.alloc(most * w)?, spare(g, most, ff)?);
		let (gate, up) = (g.alloc(most * ff)?, g.alloc(most * ff)?);
		let mut s = Steps::default();
		for t0 in (0..n).step_by(chunk) {
			let m = chunk.min(n - t0);
			let x = (xs.plus(t0 * w), w);
			s.then()
				.norm_eps(x, (c.norms[2], 1), xn, [m, w], EPS)
				.then();
			let xa = read(&mut s, xn, r, m, 2);
			q::Net::mul(&mut s, xa, ws[5], gate, [m, ff, w]);
			q::Net::mul(&mut s, xa, ws[6], up, [m, ff, w]);
			let by = [Some(gate), Some(up), Some(up), None];
			s.then().el(El::Act, by, [m, ff], [ff, 0]).then();
			let da = read(&mut s, up, r, m, 3);
			q::Net::mul(&mut s, da, ws[7], y, [m, w, ff]);
			add(&mut s, t0, m, c.norms[3]);
		}
		g.run(&s)?;
		g.reset(&start);
		Ok(())
	}

	/// [`q::scores`] of this model's logits.
	pub(crate) fn kl(
		&mut self,
		bf: &Head,
		head: Option<&[f32]>,
		p: &[f32],
		qs: &[&[f32]],
		rows: &[usize],
	) -> Result<Vec<Scores>, String> {
		let cap = Some((CAP, OUT as f32));
		q::scores(&mut self.g, (self.d.w, cap), (bf, head), p, qs, rows)
	}
}

/// The first layer's input for the tokens `ids`, `[ids][w]`: their embeddings, normed.
pub fn embeddings(ck: &Checkpoint, ids: impl Iterator<Item = u32>) -> Result<Vec<f32>, String> {
	Ok(norm_embeddings(&Dims::of(ck)?, &q::embeddings(ck, ids)?))
}

/// The norm of the embeddings `x` `[..][w]`.
pub(super) fn norm_embeddings(d: &Dims, x: &[f32]) -> Vec<f32> {
	refm::rmsnorm_eps(x, d.w, &[1.0], EPS)
}

/// The factors of the norm behind the last layer, which the checkpoint has as they are.
pub(super) fn out_norm(ck: &Checkpoint, d: &Dims) -> Result<Vec<f32>, String> {
	ck.vec("model.language_model.norm.weight", d.w)
}

/// The output head's input from the hidden states `x` after the last layer.
pub fn final_norm(ck: &Checkpoint, x: &[f32]) -> Result<Vec<f32>, String> {
	let d = Dims::of(ck)?;
	Ok(refm::rmsnorm_eps(x, d.w, &out_norm(ck, &d)?, EPS))
}

/// Write the reference points of `texts` to `out`.
pub fn write_ref(
	ck: &Checkpoint,
	out: &Path,
	texts: &[Text],
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let d = Dims::of(ck)?;
	let most = texts.iter().map(|t| t.ids.len()).max().ok_or("no text")?;
	let mut net = Net::new(d)?;
	let mut xs = Vec::new();
	for t in texts {
		let dir = t.save(out)?;
		let x = embeddings(ck, t.ids.iter().copied())?;
		if t.ids.len() <= SHORT {
			q::put(&dir.join("X.f32"), &x)?;
		}
		xs.push(x);
	}
	for l in 0..d.nl {
		let t0 = Instant::now();
		let mark = net.g().mark();
		let (c, w) = (net.consts(ck, l, most)?, net.float(ck, l)?);
		for (t, x) in texts.iter().zip(&mut xs) {
			net.layer(&c, &w, &FLOAT, x, None)?;
			if t.ids.len() <= SHORT {
				q::put(&out.join(&t.name).join(format!("L{l}.f32")), x)?;
			}
		}
		net.g().reset(&mark);
		log(&format!("layer {l}: {:.1} s", t0.elapsed().as_secs_f64()));
	}
	for (t, x) in texts.iter().zip(&xs) {
		q::put(&out.join(&t.name).join("H.f32"), &final_norm(ck, x)?)?;
	}
	q::finish_ref(ck, out)
}

/// The reference points of a text in `dir` against another implementation's in `other`: of a short
/// one the input and the hidden states after every layer, and the logits; of a text longer than the
/// window also those of the positions that no longer see its beginning.
pub fn compare(
	dir: &Path,
	name: &str,
	other: &Path,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let p = dir.join("config.json");
	let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
	let d = Dims::from_config(&crate::st::parse_json(&b)?)?;
	let (t, a) = (Text::open(dir, name)?, dir.join(name));
	let n = t.ids.len();
	let past = (n > d.window).then_some(d.window);
	let both = |f: &str| -> Result<(Vec<f32>, Vec<f32>), String> {
		let (x, y) = (q::get(&a.join(f))?, q::get(&other.join(f))?);
		match x.len() == n * d.w && y.len() == n * d.w {
			true => Ok((x, y)),
			false => Err(format!("{f}: {} values and {}", x.len(), y.len())),
		}
	};
	let mut worst = [0f64; 2];
	let layers = (0..d.nl).map(|l| format!("L{l}.f32"));
	let files = ["X.f32".into()].into_iter().chain(layers);
	for (i, f) in files.enumerate().filter(|_| n <= SHORT) {
		let (x, y) = both(&f)?;
		let e = [0, past.unwrap_or(0)].map(|p| q::off(&x[p * d.w..], &y[p * d.w..]));
		worst = std::array::from_fn(|i| worst[i].max(e[i]));
		if i % 8 == 0 || i == d.nl {
			let far = past.map(|p| format!(", from position {p} on {:.1e}", e[1]));
			say(&format!("{f}: {:.1e} off{}", e[0], far.unwrap_or_default()));
		}
	}
	if n <= SHORT {
		say(&format!("at most: {:.1e}, {:.1e}", worst[0], worst[1]));
	}
	let (x, y) = both("H.f32")?;
	let (bf, mut net) = (Head::read(dir)?, Net::new(d)?);
	let rows: Vec<usize> = (0..n).collect();
	let k = &net.kl(&bf, None, &y, &[&x], &rows)?[0];
	say(&format!("H.f32: {:.1e} off; {}", q::off(&x, &y), Kl::of(k)));
	if let Some(p) = past {
		say(&format!("from position {p} on: {}", Kl::of(&k[p..])));
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::la::linear;
	use crate::refm::{rmsnorm_eps, sigmoid, silu};

	/// A layer in plain loops from its definition: `norms` and `ws` as [`Net`] has them.
	fn plain(d: &Dims, global: bool, norms: &[Vec<f32>], ws: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
		let (n, w) = (x.len() / d.w, d.w);
		let mul = |x: &[f32], i: usize| {
			let m = &matrices(d)[i];
			linear(x, n, m.k, &ws[i], m.n)
		};
		let plus = |x: &[f32], y: &[f32], norm: &[f32]| -> Vec<f32> {
			let y = rmsnorm_eps(y, w, norm, POST_EPS);
			x.iter().zip(&y).map(|(a, b)| a + b).collect()
		};
		let xn = rmsnorm_eps(x, w, &norms[0], EPS);
		let mut q = rmsnorm_eps(&mul(&xn, 0), DA, &[QUERY], EPS);
		let mut k = rmsnorm_eps(&mul(&xn, 1), DA, &[1.0], EPS);
		let (v, gate) = (mul(&xn, 2), mul(&xn, 3));
		if !global {
			for (t, heads) in [(&mut q, d.hq), (&mut k, d.hkv)] {
				for (r, row) in t.chunks_exact_mut(DA).enumerate() {
					let (a, b) = row.split_at_mut(DA / 2);
					for ((a, b), f) in a.iter_mut().zip(b).zip(crate::muse::inv_freq()) {
						let (s, c) = ((r / heads) as f64 * f).sin_cos();
						let (x, y) = (*a as f64, *b as f64);
						(*a, *b) = ((x * c - y * s) as f32, (y * c + x * s) as f32);
					}
				}
			}
		}
		let mut o = vec![0f32; n * d.wo()];
		for (i, o) in o.chunks_exact_mut(DA).enumerate() {
			let (t, h) = (i / d.hq, i % d.hq);
			let kh = h / (d.hq / d.hkv);
			let at = |u: usize| (u * d.hkv + kh) * DA;
			let from = if global {
				0
			} else {
				(t + 1).saturating_sub(d.window)
			};
			let score = |u: usize| -> f64 {
				let p = q[i * DA..][..DA].iter().zip(&k[at(u)..][..DA]);
				p.map(|(a, b)| (a * b) as f64).sum::<f64>() / (DA as f64).sqrt()
			};
			let e: Vec<f64> = (from..=t).map(|u| score(u).exp()).collect();
			let sum: f64 = e.iter().sum();
			for (u, e) in (from..=t).zip(&e) {
				let v = &v[at(u)..][..DA];
				o.iter_mut()
					.zip(v)
					.for_each(|(o, v)| *o += (e / sum) as f32 * v);
			}
			let g = &gate[i * DA..][..DA];
			o.iter_mut().zip(g).for_each(|(o, g)| *o *= sigmoid(*g));
		}
		let x = plus(x, &mul(&o, 4), &norms[1]);
		let xn = rmsnorm_eps(&x, w, &norms[2], EPS);
		let (g, mut u) = (mul(&xn, 5), mul(&xn, 6));
		u.iter_mut().zip(&g).for_each(|(u, g)| *u *= silu(*g));
		plus(&x, &mul(&u, 7), &norms[3])
	}

	/// Both kinds of layer over texts shorter and longer than the window and than what is computed
	/// at once.
	#[test]
	fn a_layer_is_that_of_its_definition() {
		let d = Dims {
			w: 512,
			ff: 1024,
			nl: 2,
			hq: 4,
			hkv: 2,
			every: 2,
			window: 70,
			vocab: 1,
		};
		let Ok(mut net) = Net::new(d) else {
			eprintln!("no card: skipped");
			return;
		};
		net.chunk = 64;
		let mut r = crate::search::Rng(5);
		let mut rnd = |n: usize, by: f32| -> Vec<f32> {
			let one = || ((r.draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * by;
			std::iter::repeat_with(one).take(n).collect()
		};
		let ws: Vec<Vec<f32>> = matrices(&d).iter().map(|m| rnd(m.n * m.k, 0.2)).collect();
		let norms: Vec<Vec<f32>> = (0..4)
			.map(|_| rnd(d.w, 1.0).iter().map(|v| 1.0 + v).collect())
			.collect();
		let x = rnd(300 * d.w, 2.0);
		for global in [false, true] {
			for n in [1, 64, 70, 71, 300] {
				let (x, mark) = (&x[..n * d.w], net.g().mark());
				let c = net.put_consts(&norms, global, n).unwrap();
				let mut at = Weights::new();
				for w in &ws {
					at.push((net.g().put(w).unwrap(), 0));
				}
				let mut got = x.to_vec();
				net.layer(&c, &at, &FLOAT, &mut got, None).unwrap();
				net.g().reset(&mark);
				let want = plain(&d, global, &norms, &ws, x);
				for (t, (g, w)) in got.chunks(d.w).zip(want.chunks(d.w)).enumerate() {
					let e = q::off(g, w);
					// (f32's rounding stays below half of this, a window off by one does not)
					assert!(
						e < 1e-5,
						"global {global}, {n} positions: {t} is {e:.1e} off"
					);
				}
			}
		}
	}
}
