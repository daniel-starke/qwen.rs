//! How the routed experts are rounded: the trellis code ([`super::trellis`]), the build's, or int4
//! by GPTQ, then local search ([`crate::search`]) with one expert's own tokens.
//!
//! An expert sees few calibration tokens, so what limits the search is not how low it brings the
//! error on those but how much of that holds on others. Its ridges keep it close to the float weights.

use super::cal::Inputs;
use super::weights::{self, Mat, Routed, Scheme};
use crate::flash::refm::{Experts, Moe};
use crate::la;
use crate::search::{self, Own};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rounding {
	/// GPTQ's part: scales, basis, damping
	pub start: Scheme,
	/// the search's passes over down, 0 = no search, and over gate and up
	pub sweeps: usize,
	pub sweeps_gu: usize,
	/// Gate and up: how much the change of the weights themselves counts, next to the error on the
	/// tokens of all experts and that on an expert's own.
	pub ridge: f32,
	/// the same of down, next to the error on its own tokens
	pub ridge_down: f32,
	/// of the order in which the weights are visited
	pub seed: u64,
	/// The trellis code ([`super::trellis`]) in place of GPTQ and the search: gate and up for
	/// the inputs of all experts, `ridge` times the mean of their moments' diagonal added, then
	/// down for what the coded gate and up make of the expert's own, making up for their errors,
	/// with `ridge_down`.
	pub trellis: bool,
}

/// int4: GPTQ, then the local search.
pub const SEARCH: Rounding = Rounding {
	start: Scheme {
		damp: 1.0,
		..weights::EXPERTS
	},
	sweeps: 4,
	sweeps_gu: 2,
	ridge: 3.0,
	ridge_down: 1.0,
	seed: 1,
	trellis: false,
};

/// The trellis code, the build's rounding.
pub const TRELLIS: Rounding = Rounding {
	start: weights::EXPERTS,
	sweeps: 0,
	sweeps_gu: 0,
	ridge: 0.5,
	ridge_down: 1.0,
	seed: 1,
	trellis: true,
};

/// int4 by GPTQ, no search.
pub const GPTQ: Rounding = Rounding {
	start: weights::EXPERTS,
	sweeps: 0,
	..SEARCH
};

impl Rounding {
	/// `search` or `gptq`, changed by `name=value`s behind it, separated by `;`.
	pub fn parse(spec: &str) -> Result<Rounding, String> {
		let mut c = SEARCH;
		for f in spec.split(';').filter(|f| !f.is_empty()) {
			let (n, v) = f.split_once('=').unwrap_or((f, "1"));
			let v: f32 = v.parse().map_err(|_| format!("{f}: not a number"))?;
			match n {
				"search" => c = SEARCH,
				"gptq" => c = GPTQ,
				"trellis" => c = TRELLIS,
				"bits" => c.start.bits = v as u32,
				"damp" => c.start.damp = v,
				"sweeps" => c.sweeps = v as usize,
				"gu" => c.sweeps_gu = v as usize,
				"ridge" => c.ridge = v,
				"rd" => c.ridge_down = v,
				"seed" => c.seed = v as u64,
				_ => return Err(format!("no rounding option {n}")),
			}
		}
		Ok(c)
	}
}

/// `down(silu(gate x) * up x)`, with the matrices `[gate; up]` `[2 fe][w]` and `down` `[w][fe]`.
struct Gated {
	w: usize,
	fe: usize,
	/// the matrices are for the Hadamard transforms of their inputs; `x` comes transformed
	rot: bool,
	/// inputs `[s][w]`, what the float block makes of them `[s][w]`, and how much a sample counts
	x: Vec<f32>,
	y: Vec<f32>,
	c: Vec<f32>,
}

impl Gated {
	/// Gate and up products `[s][2 fe]`, down's input `[s][fe]` and the output `[s][w]`.
	fn run(&self, x: &[f32], s: usize, gu: &[f32], dn: &[f32]) -> [Vec<f32>; 3] {
		let (w, fe) = (self.w, self.fe);
		let h = la::linear(x, s, w, gu, 2 * fe);
		let mut a = vec![0f32; s * fe];
		for (a, h) in a.chunks_exact_mut(fe).zip(h.chunks_exact(2 * fe)) {
			let (g, u) = h.split_at(fe);
			for ((a, g), u) in a.iter_mut().zip(g).zip(u) {
				*a = g / (1.0 + (-g).exp()) * u;
			}
		}
		if self.rot {
			la::fwht_rows(&mut a, fe, la::block(fe));
		}
		let y = la::linear(&a, s, fe, dn, w);
		[h, a, y]
	}

	/// Down's input `[s][fe]` for `x` `[s][w]`, in its matrix' basis.
	fn inner(&self, x: &[f32], gu: &[f32]) -> Vec<f32> {
		let [_, a, _] = self.run(x, x.len() / self.w, gu, &vec![0.0; self.w * self.fe]);
		a
	}

	/// The output `[s][w]` for `x` `[s][w]`.
	fn out(&self, x: &[f32], gu: &[f32], dn: &[f32]) -> Vec<f32> {
		let [_, _, y] = self.run(x, x.len() / self.w, gu, dn);
		y
	}

	/// The weighted squared error over all samples, relative to the outputs.
	fn error(&self, gu: &[f32], dn: &[f32]) -> f64 {
		let (mut e, mut n) = (0f64, 0f64);
		let y = self.out(&self.x, gu, dn);
		for ((y, want), c) in y
			.chunks_exact(self.w)
			.zip(self.y.chunks_exact(self.w))
			.zip(&self.c)
		{
			let d: f32 = y.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
			e += (d * c) as f64;
			n += (want.iter().map(|v| v * v).sum::<f32>() * c) as f64;
		}
		e / n.max(f64::MIN_POSITIVE)
	}
}

/// The tokens `keep` of `i`, as far as the experts' matrices read them.
fn part(i: &Inputs, w: usize, keep: &dyn Fn(usize) -> bool) -> Inputs {
	let mut o = Inputs {
		edown: vec![Default::default(); i.edown.len()],
		..Default::default()
	};
	let mut to = vec![u32::MAX; i.tokens];
	for t in (0..i.tokens).filter(|&t| keep(t)) {
		to[t] = o.tokens as u32;
		o.tokens += 1;
		o.moe.extend_from_slice(&i.moe[t * w..][..w]);
		o.routes.push(i.routes[t].clone());
	}
	for ((toks, a), o) in i.edown.iter().zip(&mut o.edown) {
		let fe = a.len() / toks.len().max(1);
		for (j, &t) in toks.iter().enumerate() {
			if to[t as usize] != u32::MAX {
				o.0.push(to[t as usize]);
				o.1.extend_from_slice(&a[j * fe..][..fe]);
			}
		}
	}
	o
}

/// What expert `e` with the float matrices `gu`, `dn` (in the basis of `x`) makes of its tokens. A
/// token counts by the square of its routing weight, 1 in the mean.
fn samples(m: &Moe, x: &[f32], i: &Inputs, e: usize, gu: &[f32], dn: &[f32], rot: bool) -> Gated {
	let w = m.d.w;
	let toks = &i.edown[e].0;
	let mut s = Gated {
		w,
		fe: m.d.fe,
		rot,
		x: Vec::with_capacity(toks.len() * w),
		y: Vec::new(),
		c: Vec::with_capacity(toks.len()),
	};
	for &t in toks {
		s.x.extend_from_slice(&x[t as usize * w..][..w]);
		let r = i.routes[t as usize].iter().find(|r| r.0 as usize == e);
		s.c.push(r.map_or(0.0, |r| r.1 * r.1));
	}
	let mean = s.c.iter().sum::<f32>() / toks.len().max(1) as f32;
	s.c.iter_mut().for_each(|c| *c /= mean.max(1e-12));
	s.y = s.out(&s.x, gu, dn);
	s
}

fn codes(m: &Mat) -> Vec<f32> {
	let mut w = vec![0f32; m.q.len()];
	for (i, w) in w.iter_mut().enumerate() {
		*w = m.q[i] as f32 * m.s[i / m.group];
	}
	w
}

/// The weights of expert `e` in the basis of the codes.
fn float(ck: &dyn Experts, m: &Moe, e: usize, rot: bool) -> Result<(Vec<f32>, Vec<f32>), String> {
	let (mut gu, mut dn) = ck.expert(m, e)?;
	if rot {
		la::fwht_rows(&mut gu, m.d.w, la::block(m.d.w));
		la::fwht_rows(&mut dn, m.d.fe, la::block(m.d.fe));
	}
	Ok((gu, dn))
}

/// The search's changes to `q`: down against the error of its products, gate and up against
/// that of the activation they make, to first order, weighted by down's columns. `pool`: the
/// second moments of all experts' inputs, a mean over the tokens.
fn improve(
	s: &Gated,
	(gu, dn): (&[f32], &[f32]),
	q: &mut (Mat, Mat),
	pool: &[f32],
	c: &Rounding,
) -> Result<(), String> {
	let (w, fe, t) = (s.w, s.fe, s.c.len());
	let range = (-c.start.hi() - 1, c.start.hi());
	let h = la::linear(&s.x, t, w, gu, 2 * fe);
	let mut v = vec![0f32; 2 * fe * t];
	for j in 0..fe {
		for (i, h) in h.chunks_exact(2 * fe).enumerate() {
			let (g, u) = (h[j], h[fe + j]);
			let z = 1.0 / (1.0 + (-g).exp());
			v[j * t + i] = s.c[i] * (u * (z + g * z * (1.0 - z))).powi(2);
			v[(fe + j) * t + i] = s.c[i] * (g * z).powi(2);
		}
	}
	// every row's weights have the mean 1, and so has what it shares
	for v in v.chunks_exact_mut(t) {
		let m = v.iter().sum::<f32>() / t as f32;
		v.iter_mut().for_each(|v| *v /= (m * t as f32).max(1e-30));
	}
	let d = (0..w).map(|i| pool[i * (w + 1)]).sum::<f32>() / w as f32 * c.ridge;
	let mut p: Vec<f32> = pool.to_vec();
	(0..w).for_each(|i| p[i * (w + 1)] += d);
	let x = la::transpose(&s.x, t, w);
	let own = Some(Own { x: &x, v: &v });
	let passes = (c.sweeps_gu, c.seed);
	search::search(gu, &mut q.0.q, &q.0.s, range, &p, own, None, passes)?;
	// down, for the activations of the rounded gate and up, making up for their errors
	let (mut d, a) = (s.inner(&s.x, gu), s.inner(&s.x, &codes(&q.0)));
	let p = search::gram(&a, fe, &s.c, c.ridge_down);
	for ((d, a), c) in d.chunks_exact_mut(fe).zip(a.chunks_exact(fe)).zip(&s.c) {
		d.iter_mut().zip(a).for_each(|(d, a)| *d = (*d - a) * c);
	}
	let cross = la::linear(
		&la::transpose(&a, t, fe),
		fe,
		t,
		&la::transpose(&d, t, fe),
		fe,
	);
	let b = la::linear(dn, w, fe, &cross, fe);
	search::search(
		dn,
		&mut q.1.q,
		&q.1.s,
		range,
		&p,
		None,
		Some(&b),
		(c.sweeps, c.seed),
	)
}

/// The mean second moments of the inputs `x` `[..][w]`.
fn pooled(x: &[f32], w: usize) -> Vec<f32> {
	let n = x.len() / w;
	search::gram(x, w, &vec![1.0 / n as f32; n], 0.0)
}

/// The experts `of` of `m` in the trellis code, by [`TRELLIS`]'s steps with `c`'s ridges.
pub fn trellis(
	ck: &dyn Experts,
	m: &Moe,
	i: &Inputs,
	c: &Rounding,
	of: &[usize],
) -> Result<Routed, String> {
	use super::layer::{neuron, trellis_expert};
	use super::trellis::{self as tr, Feedback};
	let (w, fe) = (m.d.w, m.d.fe);
	let mut x = i.moe.clone();
	la::fwht_rows(&mut x, w, la::block(w));
	let n = x.len() / w;
	let fg = Feedback::new(&search::gram(&x, w, &vec![1.0; n], 0.0), w, c.ridge, true)?;
	// gate and up's rows as stored, as the matrix has them
	let gg: Vec<Vec<usize>> = tr::groups(2 * fe, true, fe)
		.iter()
		.map(|g| g.iter().map(|&r| r / fe * fe + neuron(r % fe)).collect())
		.collect();
	let gd = tr::groups(w, false, fe);
	let code = |w: &[f32], k: usize, f: &Feedback, groups: &[Vec<usize>]| {
		let s: Vec<f32> = w
			.chunks_exact(k)
			.map(|r| tr::scale((r.iter().map(|v| v * v).sum::<f32>() / k as f32).sqrt()))
			.collect();
		let (mut q, mut l) = (vec![0u8; w.len()], vec![0i8; w.len()]);
		let (pq, pl) = (q.as_mut_ptr() as usize, l.as_mut_ptr() as usize);
		quant::par_for(groups.len(), |g| {
			// SAFETY: the groups' rows are disjoint, and a group writes only its own
			let (q, l) = unsafe {
				(
					std::slice::from_raw_parts_mut(pq as *mut u8, w.len()),
					std::slice::from_raw_parts_mut(pl as *mut i8, w.len()),
				)
			};
			tr::encode(w, &s, (&f.m, &f.d), &groups[g], q, l);
		});
		let mat = |q: Vec<u8>, s: Vec<f32>| Mat {
			n: s.len(),
			k,
			group: k,
			rot: true,
			q: q.iter().map(|&q| q as i8).collect(),
			s,
			o: Vec::new(),
		};
		let lv: Vec<f32> = l
			.iter()
			.enumerate()
			.map(|(j, &l)| l as f32 * s[j / k])
			.collect();
		(mat(q, s), lv)
	};
	let mut out = Routed::int4(Vec::with_capacity(of.len()));
	for &e in of {
		let (gu, mut dn) = float(ck, m, e, true)?;
		let (mg, gq) = code(&gu, w, &fg, &gg);
		let s = samples(m, &x, i, e, &gu, &dn, true);
		let fd = match s.c.is_empty() {
			true => Feedback::new(&vec![0.0; fe * fe], fe, c.ridge_down, true)?,
			false => {
				let (a, aq) = (s.inner(&s.x, &gu), s.inner(&s.x, &gq));
				let h = search::gram(&aq, fe, &s.c, 0.0);
				// what makes the coded activations give the float ones' products
				let t = s.c.len();
				let mut df = a.clone();
				for ((d, q), c) in df.chunks_exact_mut(fe).zip(aq.chunks_exact(fe)).zip(&s.c) {
					d.iter_mut().zip(q).for_each(|(d, q)| *d = (*d - q) * c);
				}
				// cross [j][i] = sum_t aq_tj df_ti
				let cross = la::linear(
					&la::transpose(&aq, t, fe),
					fe,
					t,
					&la::transpose(&df, t, fe),
					fe,
				);
				let inv = inverse(&h, fe, c.ridge_down)?;
				// dn += dn cross^T h^-1
				let b = la::linear(&dn, w, fe, &cross, fe);
				let fix = la::linear(&b, w, fe, &inv, fe);
				dn.iter_mut().zip(&fix).for_each(|(d, f)| *d += f);
				Feedback::new(&h, fe, c.ridge_down, true)?
			}
		};
		let (md, _) = code(&dn, fe, &fd, &gd);
		let (ex, codes) = trellis_expert(&m.d, mg, md)?;
		out.0.push(ex);
		out.1.push(codes);
	}
	Ok(out)
}

/// The inverse of the moments `h` `[k][k]` as [`super::trellis::Feedback::new`] changes them.
pub fn inverse(h: &[f32], k: usize, ridge: f32) -> Result<Vec<f32>, String> {
	let (a, b) = super::trellis::ridged(h, k, ridge);
	let mut l: Vec<f64> = h.iter().map(|&v| (v * a) as f64).collect();
	(0..k).for_each(|i| l[i * (k + 1)] += b as f64);
	la::factor_inverse(&mut l, k)?;
	let mut inv = vec![0f32; k * k];
	for i in 0..k {
		for j in 0..=i {
			let v: f64 = (i..k).map(|t| l[t * k + i] * l[t * k + j]).sum();
			(inv[i * k + j], inv[j * k + i]) = (v as f32, v as f32);
		}
	}
	Ok(inv)
}

/// The routed experts of `m`, rounded by `c`. An expert without a token keeps GPTQ's.
pub fn routed(ck: &dyn Experts, m: &Moe, i: &Inputs, c: &Rounding) -> Result<Routed, String> {
	if c.trellis {
		return trellis(ck, m, i, c, &(0..m.d.ne).collect::<Vec<_>>());
	}
	let mut out = weights::routed(ck, m, i, &c.start)?;
	if c.sweeps == 0 {
		return Ok(out);
	}
	let mut x = i.moe.clone();
	if c.start.rot {
		la::fwht_rows(&mut x, m.d.w, la::block(m.d.w));
	}
	let pool = pooled(&x, m.d.w);
	for (e, q) in out.0.iter_mut().enumerate() {
		if !i.edown[e].0.is_empty() {
			let (gu, dn) = float(ck, m, e, c.start.rot)?;
			let s = samples(m, &x, i, e, &gu, &dn, c.start.rot);
			improve(&s, (&gu, &dn), q, &pool, c)?;
		}
	}
	Ok(out)
}

/// Round all experts of `m` by `with` and each of `specs` on four fifths of the calibration tokens,
/// and log the squared error of the output of the experts `of`, relative to [`GPTQ`]'s, there and
/// on the rest.
pub fn compare(
	ck: &dyn Experts,
	m: &Moe,
	i: &Inputs,
	of: &[usize],
	specs: &[(&str, Rounding)],
	with: &mut dyn FnMut(Inputs, &Rounding) -> Result<Routed, String>,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let w = m.d.w;
	let held = |t: usize| t / 1024 % 5 == 4;
	let mut parts = [part(i, w, &|t| !held(t)), part(i, w, &held)];
	let first = with(part(i, w, &|t| !held(t)), &GPTQ)?;
	for p in &mut parts {
		la::fwht_rows(&mut p.moe, w, la::block(w));
	}
	for (name, c) in specs {
		if !c.start.rot {
			return Err("the comparison is for the Hadamard basis".into());
		}
		let t0 = std::time::Instant::now();
		let all = with(part(i, w, &|t| !held(t)), c)?;
		let t = t0.elapsed().as_secs_f64();
		let (mut sum, mut n, mut line) = ([0f64; 2], 0.0, String::new());
		for &e in of.iter().filter(|&&e| !parts[0].edown[e].0.is_empty()) {
			let (gu, dn) = float(ck, m, e, true)?;
			let r = [0, 1].map(|j| {
				let s = samples(m, &parts[j].moe, &parts[j], e, &gu, &dn, true);
				let of = |q: &(Mat, Mat)| s.error(&codes(&q.0), &codes(&q.1));
				100.0 * (of(&all.0[e]) / of(&first.0[e]).max(f64::MIN_POSITIVE) - 1.0)
			});
			line += &format!(" {:+.0}/{:+.0}", r[0], r[1]);
			sum = [sum[0] + r[0], sum[1] + r[1]];
			n += 1.0;
		}
		log(&format!(
			"{name}: {:+.1} %, held out {:+.1} %, {t:.1} s for all experts (one by one:{line})",
			sum[0] / n,
			sum[1] / n,
		));
	}
	Ok(())
}
