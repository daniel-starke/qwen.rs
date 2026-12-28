//! The quantized matrices: int4 by GPTQ for the routed experts, int8 or the trellis
//! code for the dense ones.

use super::cal::Inputs;
use super::layer::{self, Input};
use super::trellis::{self, Feedback};
use crate::flash::refm::{Act8, Experts, Layer, Moe, HKV, RD};
use crate::gptq;
use crate::la::{self, Acc};
use crate::refm::rmsnorm;

/// `[n][k]` codes with one scale per `group` weights of a row.
pub struct Mat {
	pub n: usize,
	pub k: usize,
	pub group: usize,
	/// the weights are those of the input's Hadamard transform, in blocks of
	/// [`la::block`]
	pub rot: bool,
	pub q: Vec<i8>,
	pub s: Vec<f32>,
	/// offsets in the scales' order; empty = none
	pub o: Vec<f32>,
}

impl Mat {
	/// The matrix the codes stand for, for the input as it is.
	pub fn float(&self) -> Vec<f32> {
		let mut w = vec![0f32; self.q.len()];
		let ng = self.k / self.group;
		let p = w.as_mut_ptr() as usize;
		quant::par_for(self.n, |r| {
			// SAFETY: task r owns row r
			let w =
				unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r * self.k), self.k) };
			for (g, w) in w.chunks_exact_mut(self.group).enumerate() {
				let s = self.s[r * ng + g];
				let q = &self.q[r * self.k + g * self.group..][..self.group];
				let o = self.o.get(r * ng + g).copied().unwrap_or(0.0);
				w.iter_mut()
					.zip(q)
					.for_each(|(w, &q)| *w = q as f32 * s + o);
			}
			if self.rot {
				la::fwht_blocks(w, la::block(self.k));
			}
		});
		w
	}
}

/// A dense matrix in the trellis code: 4 bits a weight, or 8, a second code of what
/// the first one leaves over.
pub struct Coded {
	pub n: usize,
	pub k: usize,
	/// as [`Mat::rot`]
	pub rot: bool,
	/// codes `[n][k / 2]`, the even element of a row in a byte's low half
	pub q: Vec<u8>,
	pub s: Vec<f32>,
	/// the second code and its scales, relative to the first one's; empty = none
	pub q2: Vec<u8>,
	pub s2: Vec<f32>,
}

impl Coded {
	/// The weights as their codes stand for them, in their own basis.
	pub fn weights(&self) -> Vec<f32> {
		let k = self.k;
		let (a, b) = (
			trellis::decode_dense(&self.q, k),
			trellis::decode_dense(&self.q2, k),
		);
		let mut w = vec![0f32; a.len()];
		let p = w.as_mut_ptr() as usize;
		quant::par_for(self.n, |r| {
			// SAFETY: task r owns row r
			let w = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r * k), k) };
			w.iter_mut()
				.zip(&a[r * k..])
				.for_each(|(w, &a)| *w = a as f32);
			if let Some(s2) = self.s2.get(r) {
				w.iter_mut()
					.zip(&b[r * k..])
					.for_each(|(w, &b)| *w += s2 * b as f32);
			}
			w.iter_mut().for_each(|w| *w *= self.s[r]);
		});
		w
	}

	/// The matrix for the input as it is.
	pub fn float(&self) -> Vec<f32> {
		let mut w = self.weights();
		if self.rot {
			la::fwht_rows(&mut w, self.k, la::block(self.k));
		}
		w
	}
}

/// `w` `[..][k]` (its rows transformed with `rot`) in the trellis code, with `fine` in both
/// codes. `pass` encodes weights with these scales: packed codes.
pub fn coded(
	mut w: Vec<f32>,
	k: usize,
	rot: bool,
	fine: bool,
	pass: &mut dyn FnMut(&[f32], &[f32]) -> Result<Vec<u8>, String>,
) -> Result<Coded, String> {
	if rot {
		la::fwht_rows(&mut w, k, la::block(k));
	}
	let s = match fine {
		true => trellis::scales_first(&w, k),
		false => trellis::scales(&w, k),
	};
	let mut c = Coded {
		n: s.len(),
		k,
		rot,
		q: pass(&w, &s)?,
		s,
		q2: Vec::new(),
		s2: Vec::new(),
	};
	if fine {
		w.iter_mut().zip(c.weights()).for_each(|(w, q)| *w -= q);
		let s = trellis::scales(&w, k);
		c.q2 = pass(&w, &s)?;
		c.s2 = s.iter().zip(&c.s).map(|(a, b)| a / b).collect();
	}
	Ok(c)
}

/// How the routed experts are quantized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scheme {
	/// weights per scale, 0 = a whole row
	pub group: usize,
	pub rot: bool,
	/// else round to nearest
	pub gptq: bool,
	/// [`q4k_like`]'s scales and offsets per 32 weights
	pub offset: bool,
	/// Damping of the down matrices' GPTQ beyond [`gptq::factor`]'s, relative to the mean of the
	/// diagonal: an expert's own tokens are few.
	pub damp: f32,
	/// bits of a code; the files and the card's kernels take 4
	pub bits: u32,
}

impl Scheme {
	/// The largest code; the smallest is one further from 0.
	pub fn hi(&self) -> i8 {
		(1 << (self.bits - 1)) - 1
	}
}

/// How the build quantizes the routed experts.
pub const EXPERTS: Scheme = Scheme {
	group: 0,
	rot: true,
	gptq: true,
	offset: false,
	damp: 0.0,
	bits: 4,
};

fn scales(w: &[f32], n: usize, k: usize, group: usize, hi: f32) -> (usize, Vec<f32>) {
	let g = if group == 0 { k } else { group };
	(g, gptq::row_scales_to(w, n * k / g, g, hi))
}

/// `h += x^T x` of the rows `x` `[..][k]`.
pub(super) fn gram(h: &mut [f32], x: &[f32], k: usize) {
	let s = x.len() / k;
	if s == 0 {
		return;
	}
	let t = la::transpose(x, s, k);
	// SAFETY: t is [k][s], h [k][k]
	unsafe {
		la::gemm_nt_raw(
			t.as_ptr(),
			s,
			k,
			t.as_ptr(),
			s,
			k,
			s,
			h.as_mut_ptr(),
			k,
			Acc::Add,
		)
	}
}

fn int4(w: Vec<f32>, n: usize, k: usize, f: Option<&gptq::Factor>, c: &Scheme) -> Mat {
	if let (true, Some(f)) = (c.offset, f) {
		let mut v = vec![([0f32; 8], [0f32; 8]); w.len() / 256];
		let p = v.as_mut_ptr() as usize;
		quant::par_for(v.len(), |b| {
			// SAFETY: task b owns element b
			unsafe { *(p as *mut ([f32; 8], [f32; 8])).add(b) = q4k_scales(&w[b * 256..][..256]) };
		});
		// codes -8 to 7 as everywhere
		let s: Vec<f32> = v.iter().flat_map(|v| v.0).collect();
		let o: Vec<f32> = v.iter().flat_map(|v| v.1).collect();
		let o: Vec<f32> = o.iter().zip(&s).map(|(o, s)| o + 8.0 * s).collect();
		return Mat {
			n,
			k,
			group: 32,
			rot: c.rot,
			q: gptq::gptq_offset(w, n, f, &s, &o, -8.0, 7.0),
			s,
			o,
		};
	}
	let hi = c.hi() as f32;
	let (group, s) = scales(&w, n, k, c.group, hi);
	let q = match f {
		Some(f) => gptq::gptq_range(w, n, f, &s, -hi - 1.0, hi),
		None => gptq::rtn_to(&w, n * k / group, group, &s, hi),
	};
	Mat {
		n,
		k,
		group,
		rot: c.rot,
		q,
		s,
		o: Vec::new(),
	}
}

/// A layer's routed experts: (gate and up `[2 fe][w]`, down `[w][fe]`), and their codes as a file
/// has them if they are in the trellis code (`q` then holds levels), else nothing.
pub struct Routed(pub Vec<(Mat, Mat)>, pub Vec<Vec<u8>>);

impl Routed {
	/// int4 codes.
	pub fn int4(ex: Vec<(Mat, Mat)>) -> Routed {
		Routed(ex, Vec::new())
	}

	/// What the codes are.
	pub fn code(&self) -> super::layer::Code {
		match self.1.is_empty() {
			true => super::layer::Code::Int4,
			false => super::layer::Code::Trellis,
		}
	}
}

impl Experts for Routed {
	fn expert(&self, _: &Moe, e: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
		let (gu, dn) = &self.0[e];
		Ok((gu.float(), dn.float()))
	}
}

/// Quantize the routed experts of `m` on their calibration inputs: gate and
/// up on those of all experts together, which one expert sees too few of, down
/// on its own.
pub fn routed(ck: &dyn Experts, m: &Moe, i: &Inputs, c: &Scheme) -> Result<Routed, String> {
	some(ck, m, i, c, &(0..m.d.ne).collect::<Vec<_>>()).map(Routed::int4)
}

/// [`routed`] of the experts `of` alone.
pub fn some(
	ck: &dyn Experts,
	m: &Moe,
	i: &Inputs,
	c: &Scheme,
	of: &[usize],
) -> Result<Vec<(Mat, Mat)>, String> {
	let (w, fe) = (m.d.w, m.d.fe);
	let rot = |v: &mut [f32], k: usize| {
		if c.rot {
			la::fwht_rows(v, k, la::block(k));
		}
	};
	let factor = |x: &[f32], k: usize, damp: f32| {
		if !c.gptq {
			return Ok(None);
		}
		let mut x = x.to_vec();
		rot(&mut x, k);
		let mut h = vec![0f32; k * k];
		gram(&mut h, &x, k);
		let d = (0..k).map(|i| h[i * (k + 1)]).sum::<f32>() / k as f32 * damp;
		if d > 0.0 {
			(0..k).for_each(|i| h[i * (k + 1)] += d);
		}
		gptq::factor(h, k).map(Some)
	};
	let fg = factor(&i.moe, w, 0.0)?;
	let mut out = Vec::with_capacity(of.len());
	for &e in of {
		let a = &i.edown[e].1;
		let (mut gu, mut dn) = ck.expert(m, e)?;
		rot(&mut gu, w);
		rot(&mut dn, fe);
		// (an expert without a token is rounded to nearest: no statistics)
		let fd = factor(a, fe, c.damp)?;
		out.push((
			int4(gu, 2 * fe, w, fg.as_ref(), c),
			int4(dn, w, fe, fd.as_ref().filter(|_| !a.is_empty()), c),
		));
	}
	Ok(out)
}

/// `w` `[n][k]` as int8, one scale per row. With `f`, the factor of its
/// input's statistics, by GPTQ, else rounded to nearest.
pub fn int8(mut w: Vec<f32>, k: usize, rot: bool, f: Option<&gptq::Factor>) -> Mat {
	let n = w.len() / k;
	if rot {
		la::fwht_rows(&mut w, k, la::block(k));
	}
	let (mut q, s) = gptq::quant_i8(&w, n, k);
	if let Some(f) = f {
		q = gptq::gptq_range(w, n, f, &s, -127.0, 127.0);
	}
	Mat {
		n,
		k,
		group: k,
		rot,
		q,
		s,
		o: Vec::new(),
	}
}

/// How the dense matrices are quantized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseScheme {
	pub rot: bool,
	pub gptq: bool,
	/// The matrices that stay f32: those whose name ([`layer::dense`]) starts
	/// with one of these.
	pub float: &'static [&'static str],
	/// the trellis code in place of int8
	pub trellis: Option<Trellis>,
}

/// The dense matrices in the trellis code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trellis {
	/// times the mean of the diagonal that is added to the moments of a matrix' inputs
	pub ridge: f32,
	/// Matrices with 4 bits a weight, the others have 8: those whose name has one of
	/// these in it.
	pub coarse: &'static [&'static str],
}

impl Trellis {
	pub fn is_fine(&self, name: &str) -> bool {
		!self.coarse.iter().any(|c| name.contains(c))
	}
}

/// How the prefill rounds activations: int8 in the Hadamard basis, a scale per
/// row. The router and the hyper-connections take theirs as they are.
pub const ACT: Act8 = Act8 {
	gu: true,
	down: true,
	dense: true,
	router: false,
	rot: true,
	f16: false,
	dense16: false,
	out16: false,
};

/// The same for a model with its dense matrices in the trellis code, whose levels are f16 for a
/// piece: only the routed experts' activations are int8 then.
pub const ACT_DENSE16: Act8 = Act8 {
	dense16: true,
	..ACT
};

/// The same with int8 matrices for a model whose mixers' output projections have an input that is
/// transformed in blocks (`la::block`): an outlier stays in its block, so one int8 scale a row is too coarse
/// for the others, and the engine takes that input as f16.
pub const ACT_OUT16: Act8 = Act8 { out16: true, ..ACT };

/// How decode rounds them: f16, the one-token kernels' activation.
pub const ACT_DECODE: Act8 = Act8 { f16: true, ..ACT };

/// How the build quantizes the dense matrices.
pub const DENSE: DenseScheme = DenseScheme {
	rot: true,
	gptq: true,
	float: &["router"],
	trellis: None,
};

/// The same in the trellis code. 4 bits a weight where they save the most memory for the error
/// they make in a layer, and no loss shows over the whole model.
pub const DENSE_TRELLIS: DenseScheme = DenseScheme {
	trellis: Some(Trellis {
		ridge: 0.02,
		coarse: &["attn.q", "delta.z"],
	}),
	..DENSE
};

/// Who computes the dense matrices' GPTQ, or their trellis codes.
pub trait Solve {
	/// The factor of the second moments of the rows `x` `[..][k]`, after their Hadamard transform
	/// with `rot`.
	fn factor(&mut self, x: &[f32], k: usize, rot: bool) -> Result<gptq::Factor, String>;

	/// [`int8`] of `w` `[..][k]`.
	fn gptq(&mut self, w: Vec<f32>, k: usize, rot: bool, f: &gptq::Factor) -> Result<Mat, String>;

	/// The second moments `[k][k]` of those rows.
	fn moments(&mut self, x: &[f32], k: usize, rot: bool) -> Result<Vec<f32>, String>;

	/// [`coded`] of `w` `[..][k]` with the feedback `f`.
	fn trellis(
		&mut self,
		w: Vec<f32>,
		k: usize,
		rot: bool,
		f: &Feedback,
		fine: bool,
	) -> Result<Coded, String>;

	/// The feedback for inputs `x` `[..][k]`; no inputs: none.
	fn feedback(&mut self, x: &[f32], k: usize, rot: bool, ridge: f32) -> Result<Feedback, String> {
		if x.is_empty() {
			return Ok(Feedback::none(k));
		}
		let h = self.moments(x, k, rot)?;
		// (f32 may not be enough for moments that a few directions dominate)
		let mut f = Feedback::new(&h, k, ridge, true);
		for more in [4.0, 16.0, 64.0] {
			f = f.or_else(|_| Feedback::new(&h, k, more * ridge, true));
		}
		f
	}
}

/// The cores.
pub struct Cores;

impl Solve for Cores {
	fn factor(&mut self, x: &[f32], k: usize, rot: bool) -> Result<gptq::Factor, String> {
		gptq::factor(self.moments(x, k, rot)?, k)
	}

	fn gptq(&mut self, w: Vec<f32>, k: usize, rot: bool, f: &gptq::Factor) -> Result<Mat, String> {
		Ok(int8(w, k, rot, Some(f)))
	}

	fn moments(&mut self, x: &[f32], k: usize, rot: bool) -> Result<Vec<f32>, String> {
		let mut x = x.to_vec();
		if rot {
			la::fwht_rows(&mut x, k, la::block(k));
		}
		let mut h = vec![0f32; k * k];
		gram(&mut h, &x, k);
		Ok(h)
	}

	fn trellis(
		&mut self,
		w: Vec<f32>,
		k: usize,
		rot: bool,
		f: &Feedback,
		fine: bool,
	) -> Result<Coded, String> {
		coded(w, k, rot, fine, &mut |w, s| {
			let g = trellis::groups_dense(s.len(), k);
			let (mut q, mut l) = (vec![0u8; w.len()], vec![0i8; w.len()]);
			let (pq, pl) = (q.as_mut_ptr() as usize, l.as_mut_ptr() as usize);
			quant::par_for(g.len(), |i| {
				// SAFETY: the groups' rows are disjoint, and a group writes only its own
				let (q, l) = unsafe {
					(
						std::slice::from_raw_parts_mut(pq as *mut u8, w.len()),
						std::slice::from_raw_parts_mut(pl as *mut i8, w.len()),
					)
				};
				trellis::encode(w, s, (&f.m, &f.d), &g[i], q, l);
			});
			Ok(q.chunks_exact(2).map(|p| p[0] | p[1] << 4).collect())
		})
	}
}

/// Quantize the dense matrices of `l` on their calibration inputs (`ngram`:
/// the PLE layer's). In `l` they are replaced by what their codes stand for.
pub fn dense(
	l: &mut Layer,
	i: &Inputs,
	ngram: &[f32],
	c: &DenseScheme,
) -> Result<layer::Dense, String> {
	matrices(&mut |f| layer::dense(l, f), i, ngram, c, &mut Cores)
}

/// Gives every hyper-connection that `visit` goes through a [`gain`](crate::flash::refm::Hc::gain), which leaves
/// what it computes as it is. Some columns of its first matrix have weights many times larger than the
/// others: in int8 with a scale per row these set the scales, and all others are rounded coarsely. So each column is
/// divided by its largest weight. The norm before the matrix takes that up, and the injection weights and
/// the mix, which read the normed streams too, take it back.
fn balance(visit: &mut dyn FnMut(&mut layer::Visit) -> Result<(), String>) -> Result<(), String> {
	// by the hyper-connection's name
	let mut all: Vec<(String, Vec<f32>)> = Vec::new();
	visit(&mut |n, input, k, w| {
		if input == Input::Streams {
			let mut g = vec![0f32; k];
			for r in w.chunks_exact(k) {
				g.iter_mut().zip(r).for_each(|(g, w)| *g = g.max(w.abs()));
			}
			let mean = (g.iter().map(|&g| g as f64).sum::<f64>() / k as f64) as f32;
			// (a column of next to nothing would make the streams large there for no gain)
			g.iter_mut().for_each(|g| *g = (*g / mean).max(0.01));
			let name = n.rsplit_once('.').map_or(n, |n| n.0);
			all.push((name.to_string(), g));
		}
		Ok(())
	})?;
	visit(&mut |n, _, k, v| {
		let Some((name, what)) = n.rsplit_once('.') else {
			return Ok(());
		};
		let Some((_, g)) = all.iter().find(|a| a.0 == name) else {
			return Ok(());
		};
		let rows = |v: &mut [f32], f: &dyn Fn(f32, f32) -> f32| {
			for r in v.chunks_exact_mut(k) {
				r.iter_mut().zip(g).for_each(|(v, &g)| *v = f(*v, g));
			}
		};
		match what {
			"norm" => rows(v, &|v, g| v * g),
			"down" | "inject" => rows(v, &|v, g| v / g),
			"gain" => *v = g.iter().map(|g| 1.0 / g).collect(),
			_ => {}
		}
		Ok(())
	})
}

/// Prepares the attention's keys for the engine, which keeps them in int8 with a scale per row that the
/// largest channel sets. `x`: the calibration inputs of the projections. What a channel is on average over those
/// becomes [`Attn::kmean`](crate::flash::refm::Attn::kmean), which the engine takes off (but for the rotated channels, whose average
/// turns with the position). Then each channel is divided by its root mean square to the power 0.625 (with
/// 1 too many channels compete for the largest value). The key norm's weights take that up, the query norm's take it back, so
/// the scores stay as they are. Two channels that are rotated into each other get the same.
fn balance_keys(
	visit: &mut dyn FnMut(&mut layer::Visit) -> Result<(), String>,
	x: &[f32],
) -> Result<(), String> {
	let (mut keys, mut norm) = (Vec::new(), Vec::new());
	visit(&mut |n, _, k, v| {
		match n {
			"attn.k" if !x.is_empty() && x.len().is_multiple_of(k) => {
				keys = la::linear(x, x.len() / k, k, v, v.len() / k);
			}
			"attn.k_norm" => norm = v.clone(),
			_ => {}
		}
		Ok(())
	})?;
	let (n, all) = (norm.len(), HKV * norm.len());
	if keys.is_empty() || n < RD || !keys.len().is_multiple_of(all) {
		return Ok(());
	}
	let keys = rmsnorm(&keys, n, &norm);
	let rows = keys.chunks_exact(all);
	let tokens = rows.len() as f64;
	let mut mean = vec![0f64; all];
	for r in rows.clone() {
		mean.iter_mut().zip(r).for_each(|(m, v)| *m += *v as f64);
	}
	for (i, m) in mean.iter_mut().enumerate() {
		*m = if i % n < RD { 0.0 } else { *m / tokens };
	}
	let mut g = vec![0f64; n];
	for r in rows {
		for (i, (v, m)) in r.iter().zip(&mean).enumerate() {
			g[i % n] += (*v as f64 - m).powi(2);
		}
	}
	for i in 0..RD / 2 {
		let both = (g[i] + g[i + RD / 2]) / 2.0;
		(g[i], g[i + RD / 2]) = (both, both);
	}
	g.iter_mut()
		.for_each(|g| *g = (*g / tokens).powf(0.625 / 2.0));
	let size = g.iter().sum::<f64>() / n as f64;
	if size == 0.0 {
		return Ok(());
	}
	g.iter_mut().for_each(|g| *g = (*g / size).max(0.01));
	visit(&mut |name, _, _, v| {
		let f = |v: &mut [f32], f: &dyn Fn(f64, f64) -> f64| {
			v.iter_mut()
				.zip(&g)
				.for_each(|(v, &g)| *v = f(*v as f64, g) as f32);
		};
		match name {
			"attn.k_norm" => f(v, &|v, g| v / g),
			"attn.q_norm" => f(v, &|v, g| v * g),
			layer::K_MEAN => {
				let m = mean.iter().enumerate();
				*v = m.map(|(i, m)| (m / g[i % n]) as f32).collect();
			}
			_ => {}
		}
		Ok(())
	})
}

/// [`dense`] of the weights that `visit` goes through, by `by`. The hyper-connections and the keys are
/// balanced before ([`balance`], [`balance_keys`]).
pub fn matrices(
	visit: &mut dyn FnMut(&mut layer::Visit) -> Result<(), String>,
	i: &Inputs,
	ngram: &[f32],
	c: &DenseScheme,
	by: &mut dyn Solve,
) -> Result<layer::Dense, String> {
	balance(visit)?;
	balance_keys(visit, &i.proj)?;
	let mut out = layer::Dense(Vec::new());
	let mut factors: Vec<(Input, gptq::Factor)> = Vec::new();
	let mut feedback: Vec<(Input, Feedback)> = Vec::new();
	visit(&mut |n, input, k, v| {
		if input == Input::None && v.is_empty() {
			// (a layer whose keys had no inputs to balance them for)
			return Ok(());
		}
		if input == Input::None || c.float.iter().any(|f| n.starts_with(f)) {
			out.vector(n, k, v);
			return Ok(());
		}
		let x: &[f32] = match input {
			Input::Proj => &i.proj,
			Input::Out => &i.out,
			Input::MidA => &i.mid_a,
			Input::MidM => &i.mid_m,
			Input::Moe => &i.moe,
			Input::SharedDown => &i.sdown,
			Input::Ngram => ngram,
			Input::Mid => &i.mid,
			Input::Embedding => &i.emb,
			Input::Hidden => &i.hidden,
			Input::None | Input::Streams => &[],
		};
		let rot = c.rot && !x.is_empty();
		if let Some(t) = &c.trellis {
			if !feedback.iter().any(|f| f.0 == input) {
				feedback.push((input, by.feedback(x, k, rot, t.ridge)?));
			}
			let f = &feedback.iter().find(|f| f.0 == input).unwrap().1;
			let m = by.trellis(std::mem::take(v), k, rot, f, t.is_fine(n))?;
			out.coded(n, &m);
			*v = m.float();
			return Ok(());
		}
		if c.gptq && !x.is_empty() && !factors.iter().any(|f| f.0 == input) {
			factors.push((input, by.factor(x, k, rot)?));
		}
		let f = factors.iter().find(|f| f.0 == input).map(|f| &f.1);
		let v1 = std::mem::take(v);
		let m = match f {
			Some(f) => by.gptq(v1, k, rot, f)?,
			None => int8(v1, k, rot, None),
		};
		out.mat(n, &m);
		*v = m.float();
		Ok(())
	})?;
	Ok(out)
}

/// `Q4_K` as llama.cpp writes it without an importance matrix, as a
/// comparison: groups of 32 weights with a scale and an offset of 6 bits each,
/// against two f16 values per 256.
pub fn q4k_like(w: &mut [f32], k: usize) {
	assert!(k.is_multiple_of(256));
	let p = w.as_mut_ptr() as usize;
	quant::par_for(w.len() / 256, |b| {
		// SAFETY: task b owns its 256 weights
		q4k_block(unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(b * 256), 256) });
	});
}

/// Rounding of the routed experts that needs no calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
	/// [`q4k_like`]
	Q4k,
	/// int4 to nearest in the Hadamard basis, with this many weights a scale
	/// (0 = a row)
	Int4(usize),
}

/// Experts rounded as they are read.
pub struct Rounded<'a>(pub &'a dyn Experts, pub Round);

impl Experts for Rounded<'_> {
	fn expert(&self, m: &Moe, e: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
		let (g, d) = self.0.expert(m, e)?;
		let f = |mut w: Vec<f32>, k: usize| match self.1 {
			Round::Q4k => {
				q4k_like(&mut w, k);
				w
			}
			Round::Int4(group) => {
				la::fwht_rows(&mut w, k, la::block(k));
				let c = Scheme {
					group,
					gptq: false,
					..EXPERTS
				};
				let n = w.len() / k;
				int4(w, n, k, None, &c).float()
			}
		};
		Ok((f(g, m.d.w), f(d, m.d.fe)))
	}
}

fn q4k_code(v: f32, s: f32, lo: f32) -> f32 {
	((v - lo) / s).round_ties_even().clamp(0.0, 15.0)
}

fn q4k_block(x: &mut [f32]) {
	let (sc, lo) = q4k_scales(x);
	for (g, x) in x.chunks_exact_mut(32).enumerate() {
		x.iter_mut()
			.for_each(|v| *v = q4k_code(*v, sc[g], lo[g]) * sc[g] + lo[g]);
	}
}

/// The scales and offsets of 256 weights' groups of 32, for codes 0 to 15.
fn q4k_scales(x: &[f32]) -> ([f32; 8], [f32; 8]) {
	let code = q4k_code;
	let (mut sc, mut mi) = ([0f32; 8], [0f32; 8]);
	for (g, x) in x.chunks_exact(32).enumerate() {
		let av = (x.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
		let lo = x.iter().fold(0f32, |m, &v| m.min(v));
		let hi = x.iter().fold(f32::MIN, |m, &v| m.max(v));
		if hi <= lo {
			mi[g] = -lo;
			continue;
		}
		let err = |s: f32, lo: f32| -> f32 {
			x.iter()
				.map(|&v| (av + v.abs()) * (s * code(v, s, lo) + lo - v).powi(2))
				.sum()
		};
		let mut best = ((hi - lo) / 15.0, lo);
		let mut least = err(best.0, lo);
		for i in 0..=20 {
			let s = (hi - lo) / (14.0 + 0.1 * i as f32);
			// the scale and offset that fit these codes best
			let (mut n, mut l, mut l2, mut xl, mut xs) = (0f32, 0f32, 0f32, 0f32, 0f32);
			for &v in x {
				let (a, c) = (av + v.abs(), code(v, s, lo));
				n += a;
				l += a * c;
				l2 += a * c * c;
				xl += a * c * v;
				xs += a * v;
			}
			let d = n * l2 - l * l;
			if d <= 0.0 {
				continue;
			}
			let (mut s, mut lo) = ((n * xl - xs * l) / d, (l2 * xs - l * xl) / d);
			if lo > 0.0 {
				(s, lo) = (xl / l2, 0.0);
			}
			if s > 0.0 && err(s, lo) < least {
				(best, least) = ((s, lo), err(s, lo));
			}
		}
		(sc[g], mi[g]) = (best.0, -best.1);
	}
	let six = |v: &[f32; 8]| -> [f32; 8] {
		let d = v.iter().fold(0f32, |m, &v| m.max(v)) / 63.0;
		v.map(|v| {
			if d > 0.0 {
				(v / d).round_ties_even().min(63.0) * d
			} else {
				0.0
			}
		})
	};
	let (sc, mi) = (six(&sc), six(&mi));
	// any scale serves a group of equal weights
	(sc.map(|s| if s > 0.0 { s } else { 1e-12 }), mi.map(|m| -m))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::flash::refm::{attn_mixer, Attn, Dims, Hc, DA, HKV, ID, IH};

	#[test]
	fn q4k_like_keeps_16_values_a_group() {
		let x: Vec<f32> = (0..512)
			.map(|i| ((i * 37 % 101) as f32 - 40.0) / 50.0)
			.collect();
		let mut y = x.clone();
		q4k_like(&mut y, 256);
		for (x, y) in x.chunks_exact(32).zip(y.chunks_exact(32)) {
			let mut v: Vec<u32> = y.iter().map(|v| (v + 0.0).to_bits()).collect();
			v.sort_unstable();
			v.dedup();
			assert!(v.len() <= 16);
			// a range of 2 in 15 steps, and the 6-bit scales
			assert!(x.iter().zip(y).all(|(a, b)| (a - b).abs() < 0.1));
		}
	}

	/// Columns with weights 20 times the others' cost a balanced matrix no accuracy, and balancing
	/// alone changes nothing.
	#[test]
	fn balanced_streams_mix_as_before() {
		let d = Dims {
			w: 128,
			nl: 1,
			rank: 64,
			h: 1,
			hq: 2,
			ne: 2,
			topk: 1,
			fe: 64,
			vocab: 10,
			ngram_base: 100,
		};
		let rnd = |n: usize, by: f32| -> Vec<f32> {
			let one = |i: usize| ((i as f32 * 12.9898 + by).sin() * 43758.547).fract();
			(0..n).map(|i| one(i) * by).collect()
		};
		let k = d.hcw();
		let mut h = Hc {
			d,
			norm: rnd(k, 0.2).iter().map(|v| 1.0 + v).collect(),
			down: rnd(d.rank * k, 0.05),
			up: rnd(d.rank * k, 0.5),
			inject: Some(rnd(4 * k, 0.1)),
			gain: Vec::new(),
		};
		for r in h.down.chunks_exact_mut(k) {
			r.iter_mut().step_by(31).for_each(|v| *v *= 20.0);
		}
		let x = rnd(8 * k, 3.0);
		let off = |a: &[f32], b: &[f32]| {
			let e: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
			(e / b.iter().map(|b| b * b).sum::<f32>()).sqrt()
		};
		let want = h.apply(&x, 8);
		let mut plain = h.clone();
		plain.down = int8(h.down.clone(), k, false, None).float();
		let plain = off(&plain.apply(&x, 8).mid, &want.mid);

		let visit =
			&mut |h: &mut Hc, f: &mut layer::Visit| layer::hc("mixer_hc", Input::MidA, h, f);
		balance(&mut |f| visit(&mut h, f)).unwrap();
		let y = h.apply(&x, 8);
		assert!(h.gain.len() == k && y.xn != want.xn);
		assert!(off(&y.mixed, &want.mixed) < 1e-5 && off(&y.inj, &want.inj) < 1e-5);
		h.down = int8(h.down, k, false, None).float();
		let e = off(&h.apply(&x, 8).mid, &want.mid);
		assert!(e < 0.5 * plain, "{e} instead of {plain}");
	}

	/// A channel of the keys that dwarfs the others does so no longer, and the attention stays what it was.
	#[test]
	fn balanced_keys_attend_as_before() {
		let (w, s) = (64, 24);
		let d = Dims {
			w,
			nl: 1,
			rank: 64,
			h: 1,
			hq: 2,
			ne: 2,
			topk: 1,
			fe: 64,
			vocab: 10,
			ngram_base: 100,
		};
		let rnd = |n: usize, by: f32| -> Vec<f32> {
			let one = |i: usize| ((i as f32 * 78.233 + by).sin() * 24634.635).fract();
			(0..n).map(|i| one(i) * by).collect()
		};
		let near1 = |n: usize, by: f32| rnd(n, by).iter().map(|v| 1.0 + v).collect::<Vec<_>>();
		let mut a = Attn {
			d,
			wq: rnd(2 * d.hq * DA * w, 0.11),
			wk: rnd(HKV * DA * w, 0.12),
			wv: rnd(HKV * DA * w, 0.13),
			qnw: near1(DA, 0.2),
			knw: near1(DA, 0.21),
			wo: rnd(w * d.hq * DA, 0.14),
			wi: rnd((IH + 1) * ID * w, 0.15),
			iqn: near1(ID, 0.22),
			ikn: near1(ID, 0.23),
			kmean: Vec::new(),
			turns: None,
		};
		(a.knw[92], a.qnw[92]) = (40.0, 0.05);
		// (nearly constant, as such channels of real models are)
		for h in 0..HKV {
			a.wk[(h * DA + 157) * w] = 3.0;
		}
		let mut x = rnd(s * w, 2.0);
		x.iter_mut().step_by(w).for_each(|v| *v = 4.0);
		let size = |a: &Attn| {
			let mut k = rmsnorm(&la::linear(&x, s, w, &a.wk, HKV * DA), DA, &a.knw);
			for k in k.chunks_exact_mut(HKV * DA) {
				k.iter_mut().zip(&a.kmean).for_each(|(k, m)| *k -= m);
			}
			let peak = |r: &[f32]| r.iter().fold(0f32, |m, v| m.max(v.abs()));
			let rms = |r: &[f32]| (r.iter().map(|v| v * v).sum::<f32>() / DA as f32).sqrt();
			k.chunks_exact(DA).map(|r| peak(r) / rms(r)).sum::<f32>() / (s * HKV) as f32
		};
		let (want, before) = (attn_mixer(&a, &x, s), size(&a));
		balance_keys(
			&mut |f: &mut layer::Visit| {
				f("attn.k", Input::Proj, w, &mut a.wk)?;
				f("attn.q_norm", Input::None, DA, &mut a.qnw)?;
				f("attn.k_norm", Input::None, DA, &mut a.knw)?;
				f(layer::K_MEAN, Input::None, DA, &mut a.kmean)
			},
			&x,
		)
		.unwrap();
		let y = attn_mixer(&a, &x, s);
		let e: f32 = y.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
		let e = (e / want.iter().map(|b| b * b).sum::<f32>()).sqrt();
		assert!(e < 1e-5, "{e}");
		assert!(a.kmean[..RD].iter().all(|&m| m == 0.0) && a.kmean[157] != 0.0);
		assert!(size(&a) < 0.5 * before, "{} instead of {before}", size(&a));
	}

	#[test]
	fn finer_scales_follow_the_groups() {
		// the second half of a row 100 times smaller than the first
		let w: Vec<f32> = (0..256)
			.map(|i| (i as f32 * 0.7).sin() * if i % 128 < 64 { 1.0 } else { 0.01 })
			.collect();
		// uncorrelated inputs, which GPTQ takes in another order than stored
		let mut h = vec![0f32; 128 * 128];
		(0..128).for_each(|i| h[i * 129] = 1.0 + (i * 37 % 128) as f32);
		let f = gptq::factor(h, 128).unwrap();
		let err = |group: usize| {
			let c = Scheme {
				group,
				rot: false,
				gptq: true,
				offset: false,
				damp: 0.0,
				bits: 4,
			};
			let m = int4(w.clone(), 2, 128, Some(&f), &c).float();
			let small = |v: &[f32]| v[64..128].to_vec();
			small(&m)
				.iter()
				.zip(small(&w))
				.map(|(a, b)| (a - b).powi(2))
				.sum::<f32>()
		};
		assert!(err(64) < 0.05 * err(0), "{} {}", err(64), err(0));
	}
}
