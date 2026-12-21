//! Row-wise elementwise pieces of the models and their matmuls, f32, on the
//! pool (the reference).

use quant::par_for;

#[derive(Clone, Copy)]
pub(crate) struct Ptr(pub *mut f32);
// SAFETY: every user writes disjoint rows / chunks of the buffer.
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

/// `f(row)` for each `w`-wide row of `x`, in parallel.
pub fn rows_mut(x: &mut [f32], w: usize, f: impl Fn(&mut [f32]) + Sync + Send) {
	let n = x.len() / w;
	let p = Ptr(x.as_mut_ptr());
	par_for(n, move |r| {
		let p = p;
		// SAFETY: task r owns row r
		f(unsafe { std::slice::from_raw_parts_mut(p.0.add(r * w), w) })
	});
}

/// `f(r, row)` for each `w`-wide row `r` of `x`, in parallel.
pub fn rows_mut_idx(x: &mut [f32], w: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
	let n = x.len() / w;
	let p = Ptr(x.as_mut_ptr());
	par_for(n, move |r| {
		let p = p;
		// SAFETY: task r owns row r
		f(r, unsafe {
			std::slice::from_raw_parts_mut(p.0.add(r * w), w)
		})
	});
}

/// `f(i, chunk)` over chunks of `c` elements, in parallel.
pub fn chunks_mut(x: &mut [f32], c: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
	let n = x.len();
	let p = Ptr(x.as_mut_ptr());
	par_for(n.div_ceil(c), move |i| {
		let p = p;
		let (a, b) = (i * c, ((i + 1) * c).min(n));
		// SAFETY: task i owns [a, b)
		f(a, unsafe {
			std::slice::from_raw_parts_mut(p.0.add(a), b - a)
		})
	});
}

/// RMSNorm of one row: `x / rms(x) * w` (`w + 1` when `plus_one`, the
/// zero-centered form). Sums in f64 like an f32 reference summing pairwise.
pub fn rms_row(x: &mut [f32], w: &[f32], eps: f32, plus_one: bool) {
	let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
	let r = 1.0 / (ms as f32 + eps).sqrt();
	let o = if plus_one { 1.0 } else { 0.0 };
	for (v, &g) in x.iter_mut().zip(w) {
		*v = *v * r * (g + o);
	}
}

/// RMSNorm over every row of `x`.
pub fn rms(x: &mut [f32], w: &[f32], eps: f32, plus_one: bool) {
	let n = w.len();
	rows_mut(x, n, |r| rms_row(r, w, eps, plus_one));
}

/// LayerNorm without affine of one row, then `* (1 + scale)`.
pub fn ln_scale_row(x: &[f32], scale: &[f32], eps: f32, out: &mut [f32]) {
	let n = x.len() as f64;
	let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
	let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
	let r = 1.0 / (var as f32 + eps).sqrt();
	let m = mean as f32;
	for ((o, &v), &s) in out.iter_mut().zip(x).zip(scale) {
		*o = (v - m) * r * (1.0 + s);
	}
}

/// [`ln_scale_row`] over every row.
pub fn ln_scale(x: &[f32], scale: &[f32], eps: f32) -> Vec<f32> {
	let n = scale.len();
	let mut out = quant::uninit_vec(x.len());
	let p = Ptr(out.as_mut_ptr());
	par_for(x.len() / n, move |r| {
		let p = p;
		// SAFETY: task r owns row r of out
		let o = unsafe { std::slice::from_raw_parts_mut(p.0.add(r * n), n) };
		ln_scale_row(&x[r * n..(r + 1) * n], scale, eps, o);
	});
	out
}

#[inline]
pub fn silu(v: f32) -> f32 {
	v / (1.0 + (-v).exp())
}

#[inline]
pub fn gelu_tanh(v: f32) -> f32 {
	const C: f32 = 0.797_884_6; // sqrt(2 / pi)
	0.5 * v * (1.0 + (C * (v + 0.044715 * v * v * v)).tanh())
}

/// `x[i] = act(x[i])` in parallel.
pub fn map(x: &mut [f32], act: fn(f32) -> f32) {
	chunks_mut(x, 1 << 16, |_, c| c.iter_mut().for_each(|v| *v = act(*v)));
}

/// `x += g * y` per row (`g` one row of gates).
pub fn add_gated(x: &mut [f32], y: &[f32], g: &[f32]) {
	let n = g.len();
	assert_eq!(x.len(), y.len());
	let p = Ptr(x.as_mut_ptr());
	par_for(y.len() / n, move |r| {
		let p = p;
		// SAFETY: task r owns row r of x
		let xr = unsafe { std::slice::from_raw_parts_mut(p.0.add(r * n), n) };
		for ((a, &b), &gg) in xr.iter_mut().zip(&y[r * n..(r + 1) * n]).zip(g) {
			*a += gg * b;
		}
	});
}

/// `y[s][n] = x[s][k] w[n][k]^T` (f32, the cores).
pub fn linear(x: &[f32], s: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
	cardbuild::la::linear(x, s, k, w, n)
}

/// A matmul weight `[n][k]`, f32.
pub struct Lin {
	w: Vec<f32>,
	n: usize,
	k: usize,
}

impl Lin {
	pub fn new(w: Vec<f32>, n: usize, k: usize) -> Lin {
		assert_eq!(w.len(), n * k);
		Lin { w, n, k }
	}

	pub fn n(&self) -> usize {
		self.n
	}

	/// `y[s][n] = x[s][k] w^T`.
	pub fn apply(&self, x: &[f32], s: usize) -> Vec<f32> {
		linear(x, s, self.k, &self.w, self.n)
	}
}

/// Several weights on one activation `x` (`s` rows).
pub fn multi(ws: &[&Lin], x: &[f32], s: usize) -> Vec<Vec<f32>> {
	ws.iter().map(|w| w.apply(x, s)).collect()
}

/// `down(silu(gate) * up)`.
pub fn swiglu_down(down: &Lin, gate: &[f32], mut up: Vec<f32>, s: usize) -> Vec<f32> {
	quant::silu_mul_assign(gate, &mut up);
	down.apply(&up, s)
}

/// Rows per chunk of the MLPs (the hidden state of a chunk, not of the
/// whole sequence, is materialized).
pub const MLP_CHUNK: usize = 256;
