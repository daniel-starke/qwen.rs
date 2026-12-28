//! One quantized layer and its file.
//!
//! | tensor | content |
//! |---|---|
//! | `experts` `U8` `[ne][3 fe w / 2]` | per expert its gate `[fe][w]`, up `[fe][w]` and down `[w][fe]` codes of 4 bits: the even element of a row in a byte's low half |
//! | `experts.scale` `F32` `[ne][2 fe + w]` | one scale per row of those |
//! | `experts.count` `F32` `[ne]` | tokens of the calibration texts each expert saw |
//! | `NAME` `I8` `[n][k]`, `NAME.scale` `F32` `[n]` | a dense matrix in int8 |
//! | `NAME` `U8` `[n][k / 2]`, `NAME.scale` `F32` `[n]` | a dense matrix in the trellis code ([`trellis::follow_dense`]), packed as `experts` |
//! | `NAME.2` `U8` `[n][k / 2]`, `NAME.scale2` `F32` `[n]` | with it: a second code of what the first one leaves over, its scales relative to the first one's |
//! | `NAME` `F32` | a vector or a small matrix; norm weights as `1 + w` |
//! | `HC.gain` `F32` `[4 w]` | what the mix of the hyper-connection `HC` multiplies the normed streams with ([`super::weights::matrices`]). Files without one have ones; those with one have another format's name ([`is`]), so that a program that does not know it refuses them |
//! | `attn.k_mean` `F32` `[2][256]` | what the engine takes off the keys of either head before it rounds them; files without it: nothing |
//!
//! `experts` comes first and starts on a page, so an expert is one run of
//! whole pages: the same bytes on disk, in RAM and in VRAM. Its gate and up
//! rows are stored in the order ([`neuron`]) in which the down matrix's int4
//! kernel wants its activation, so the product of the first needs no
//! reordering for the second.
//!
//! The metadata's `experts` names the code ([`Code`]): `trellis`, or nothing for
//! int4 in two's complement.
//!
//! The metadata's `basis` says which input the matrices are for: the
//! orthonormal Hadamard transform of the activation (`hadamard`), over its whole
//! width or, if that is no power of two, over blocks of the largest one that
//! divides it ([`crate::la::block`]), or the activation itself (`plain`). The hyper-connections'
//! first matrices always take theirs as it is.
//!
//! The MTP layer's file is an attention layer's with the tensors before and
//! after that layer ([`mtp`]), the final mixer's has only [`hc`]'s.

use std::path::Path;

use super::cal::Inputs;
use super::file::{self, Tensor};
use super::trellis;
use super::weights::{Coded, Mat, Routed};
use crate::flash::refm::{Act8, Attn, Delta, Dims, Hc, Layer, Mixer, Moe, Mtp, Ple, DA};
use crate::gptq;
use crate::st::Checkpoint;

/// What the codes of a file's routed experts stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Code {
	/// themselves
	Int4,
	/// levels ([`trellis`])
	Trellis,
}

/// What a dense weight is multiplied with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
	/// no product, or too small to quantize: kept as f32
	None,
	/// the normed streams
	Streams,
	/// the inner values of the mixer's or the MoE's hyper-connection
	MidA,
	MidM,
	/// the mixer's input, the input of its output matrix
	Proj,
	Out,
	/// the MoE's input, the input of the shared expert's down matrix
	Moe,
	SharedDown,
	/// the n-gram embeddings
	Ngram,
	/// the inner values of a final mixer
	Mid,
	/// the MTP layer's normed embedding of the next token, its normed streams
	Embedding,
	Hidden,
}

/// Is called with a weight's name, its input, its row width and its values.
pub type Visit<'a> = dyn FnMut(&str, Input, usize, &mut Vec<f32>) -> Result<(), String> + 'a;

/// [`Visit`]s every weight of the MTP layer but the routed experts', in the
/// file's order.
pub fn mtp(m: &mut Mtp, f: &mut Visit) -> Result<(), String> {
	let (w, hcw) = (m.d.w, m.d.hcw());
	f("embedding_norm", Input::None, w, &mut m.ne)?;
	f("embedding", Input::Embedding, w, &mut m.fe)?;
	f("hidden_norm", Input::None, hcw, &mut m.nh)?;
	f("hidden", Input::Hidden, w, &mut m.fh)?;
	dense(&mut m.layer, f)?;
	hc("mixer", Input::Mid, &mut m.mixer, f)
}

/// [`Visit`]s every weight of `l` but the routed experts', in the file's order.
pub fn dense(l: &mut Layer, f: &mut Visit) -> Result<(), String> {
	let d = l.moe.d;
	let (w, hcw) = (d.w, d.hcw());
	if let Some(p) = &mut l.ple {
		f("ple.key", Input::Ngram, w, &mut p.key)?;
		f("ple.value", Input::Ngram, w, &mut p.value)?;
		f("ple.key_norm", Input::None, hcw, &mut p.nkey)?;
		f("ple.query_norm", Input::None, hcw, &mut p.nquery)?;
		f("ple.conv_norm", Input::None, hcw, &mut p.nconv)?;
		f("ple.conv", Input::None, 4, &mut p.conv)?;
	}
	hc("mixer_hc", Input::MidA, &mut l.hc_a, f)?;
	match &mut l.mixer {
		Mixer::Delta(m) => {
			f("delta.qkv", Input::Proj, w, &mut m.wqkv)?;
			f("delta.z", Input::Proj, w, &mut m.wz)?;
			f("delta.a", Input::Proj, w, &mut m.wa)?;
			f("delta.b", Input::Proj, w, &mut m.wb)?;
			let k = m.wo.len() / w;
			f("delta.o", Input::Out, k.max(1), &mut m.wo)?;
			f("delta.conv", Input::None, 4, &mut m.conv)?;
			f("delta.dt_bias", Input::None, d.h, &mut m.dtb)?;
			f("delta.a_coef", Input::None, d.h, &mut m.acoef)?;
			let k = m.gnw.len();
			f("delta.norm", Input::None, k.max(1), &mut m.gnw)?;
		}
		Mixer::Attn(m) => {
			f("attn.q", Input::Proj, w, &mut m.wq)?;
			f("attn.k", Input::Proj, w, &mut m.wk)?;
			f("attn.v", Input::Proj, w, &mut m.wv)?;
			f("attn.index", Input::Proj, w, &mut m.wi)?;
			let k = m.wo.len() / w;
			f("attn.o", Input::Out, k.max(1), &mut m.wo)?;
			for (n, v) in [
				("attn.q_norm", &mut m.qnw),
				("attn.k_norm", &mut m.knw),
				("attn.index_q_norm", &mut m.iqn),
				("attn.index_k_norm", &mut m.ikn),
			] {
				let k = v.len();
				f(n, Input::None, k.max(1), v)?;
			}
			f(K_MEAN, Input::None, DA, &mut m.kmean)?;
		}
	}
	hc("moe_hc", Input::MidM, &mut l.hc_m, f)?;
	f("router", Input::Moe, w, &mut l.moe.gate)?;
	f("shared.gate", Input::Moe, w, &mut l.moe.sg)?;
	f("shared.up", Input::Moe, w, &mut l.moe.su)?;
	f("shared.down", Input::SharedDown, d.fe, &mut l.moe.sd)?;
	f("shared.switch", Input::None, w, &mut l.moe.sgate)
}

/// [`dense`] of one hyper-connection; `mid`: what its second matrix reads.
pub fn hc(n: &str, mid: Input, h: &mut Hc, f: &mut Visit) -> Result<(), String> {
	let (hcw, rank) = (h.d.hcw(), h.d.rank);
	f(&format!("{n}.norm"), Input::None, hcw, &mut h.norm)?;
	f(&format!("{n}.down"), Input::Streams, hcw, &mut h.down)?;
	f(&format!("{n}.up"), mid, rank, &mut h.up)?;
	if let Some(i) = &mut h.inject {
		f(&format!("{n}.inject"), Input::None, hcw, i)?;
	}
	f(&format!("{n}{GAIN}"), Input::None, hcw, &mut h.gain)
}

/// What the name of a [`Hc::gain`] ends with.
pub const GAIN: &str = ".gain";
/// The name of [`Attn::kmean`].
pub const K_MEAN: &str = "attn.k_mean";

fn empty_hc(d: Dims, inject: bool) -> Hc {
	Hc {
		d,
		norm: Vec::new(),
		down: Vec::new(),
		up: Vec::new(),
		inject: inject.then(Vec::new),
		gain: Vec::new(),
	}
}

/// A layer without weights, for [`dense`] to fill.
fn empty(d: Dims, attn: bool, ple: bool) -> Layer {
	let v = Vec::new;
	Layer {
		act8: Act8::default(),
		ple: ple.then(|| Ple {
			d,
			hash: d.hash(),
			key: v(),
			value: v(),
			nkey: v(),
			nquery: v(),
			nconv: v(),
			conv: v(),
		}),
		hc_a: empty_hc(d, true),
		mixer: if attn {
			Mixer::Attn(Attn {
				d,
				wq: v(),
				wk: v(),
				wv: v(),
				qnw: v(),
				knw: v(),
				wo: v(),
				wi: v(),
				iqn: v(),
				ikn: v(),
				kmean: v(),
				turns: None,
			})
		} else {
			Mixer::Delta(Delta {
				d,
				wqkv: v(),
				wz: v(),
				wa: v(),
				wb: v(),
				conv: v(),
				dtb: v(),
				acoef: v(),
				gnw: v(),
				wo: v(),
			})
		},
		hc_m: empty_hc(d, true),
		moe: Moe {
			d,
			gate: v(),
			sg: v(),
			su: v(),
			sd: v(),
			sgate: v(),
			pre: String::new(),
		},
	}
}

/// The MTP layer without weights, for [`mtp`] to fill.
fn empty_mtp(d: Dims) -> Mtp {
	Mtp {
		d,
		ne: Vec::new(),
		nh: Vec::new(),
		fe: Vec::new(),
		fh: Vec::new(),
		layer: empty(d, true, false),
		mixer: empty_hc(d, false),
	}
}

/// The neuron whose weights row `r` of a stored gate or up matrix holds: of
/// every 64 the even ones, then the odd ones.
pub fn neuron(r: usize) -> usize {
	let o = r % 64;
	r - o + if o < 32 { 2 * o } else { 2 * (o - 32) + 1 }
}

/// The codes, int4, and scales of one expert as the file has them.
fn pack(gu: &Mat, dn: &Mat) -> Result<(Vec<u8>, Vec<f32>), String> {
	if gu.group != gu.k || dn.group != dn.k {
		return Err("the file has one scale per row of an expert".into());
	}
	let fe = gu.n / 2;
	let mut c = Vec::with_capacity((gu.q.len() + dn.q.len()) / 2);
	let mut s = Vec::with_capacity(gu.n + dn.n);
	for r in 0..gu.n {
		let j = r / fe * fe + neuron(r % fe);
		c.extend(gptq::pack4(&gu.q[j * gu.k..][..gu.k]));
		s.push(gu.s[j]);
	}
	c.extend(gptq::pack4(&dn.q));
	s.extend_from_slice(&dn.s);
	Ok((c, s))
}

/// An expert in the trellis code from its codes, 0 to 15, in the places of the levels of `gu` and
/// `dn`: those levels, and the codes as the file has them.
pub fn trellis_expert(d: &Dims, mut gu: Mat, mut dn: Mat) -> Result<((Mat, Mat), Vec<u8>), String> {
	let (c, s) = pack(&gu, &dn)?;
	let (g, n) = unpack(d, gu.rot, Code::Trellis, &c, &s);
	(gu.q, dn.q) = (g.q, n.q);
	Ok(((gu, dn), c))
}

/// An expert of a file: the integers that its codes stand for, and its scales.
fn unpack(d: &Dims, rot: bool, code: Code, c: &[u8], s: &[f32]) -> (Mat, Mat) {
	let (w, fe) = (d.w, d.fe);
	let levels = match code {
		Code::Int4 => None,
		Code::Trellis => Some(trellis::decode(c, fe, w)),
	};
	let ints = |from: usize, n: usize| match &levels {
		None => gptq::unpack4(&c[from / 2..][..n / 2]),
		Some(l) => l[from..][..n].to_vec(),
	};
	let mut q = vec![0i8; 2 * fe * w];
	let mut sg = vec![0f32; 2 * fe];
	for r in 0..2 * fe {
		let j = r / fe * fe + neuron(r % fe);
		q[j * w..][..w].copy_from_slice(&ints(r * w, w));
		sg[j] = s[r];
	}
	let m = |n, k, q, s| Mat {
		n,
		k,
		group: k,
		rot,
		q,
		s,
		o: Vec::new(),
	};
	(
		m(2 * fe, w, q, sg),
		m(w, fe, ints(2 * fe * w, w * fe), s[2 * fe..].to_vec()),
	)
}

/// The dense weights of a layer as tensors, collected by [`dense`].
pub struct Dense(pub Vec<Tensor>);

impl Dense {
	pub fn vector(&mut self, n: &str, k: usize, v: &[f32]) {
		let shape = if v.len() == k {
			vec![k]
		} else {
			vec![v.len() / k, k]
		};
		self.0.push(Tensor::f32(n, &shape, v));
	}

	pub fn mat(&mut self, n: &str, m: &Mat) {
		self.0.push(Tensor::i8(n, &[m.n, m.k], &m.q));
		self.0
			.push(Tensor::f32(&format!("{n}.scale"), &[m.n], &m.s));
	}

	pub fn coded(&mut self, n: &str, m: &Coded) {
		let shape = [m.n, m.k / 2];
		let codes = |name: String, q: &[u8]| Tensor {
			name,
			dtype: "U8",
			shape: shape.to_vec(),
			data: q.to_vec(),
		};
		self.0.push(codes(n.to_string(), &m.q));
		self.0
			.push(Tensor::f32(&format!("{n}.scale"), &[m.n], &m.s));
		if !m.q2.is_empty() {
			self.0.push(codes(format!("{n}.2"), &m.q2));
			self.0
				.push(Tensor::f32(&format!("{n}.scale2"), &[m.n], &m.s2));
		}
	}
}

/// The name of a basis in the metadata.
pub fn basis(rot: bool) -> &'static str {
	if rot {
		"hadamard"
	} else {
		"plain"
	}
}

/// The routed experts as tensors; `i`: the layer's calibration inputs.
pub fn experts(d: &Dims, ex: &Routed, i: &Inputs) -> Result<Vec<Tensor>, String> {
	let n: Vec<f32> = i.edown.iter().map(|e| e.0.len() as f32).collect();
	let (mut c, mut s) = (Vec::new(), Vec::new());
	for (e, (gu, dn)) in ex.0.iter().enumerate() {
		let (a, b) = pack(gu, dn)?;
		match ex.1.get(e) {
			Some(t) => c.extend_from_slice(t),
			None => c.extend(a),
		}
		s.extend(b);
	}
	Ok(vec![
		Tensor {
			name: "experts".into(),
			dtype: "U8",
			shape: vec![d.ne, c.len() / d.ne],
			data: c,
		},
		Tensor::f32("experts.scale", &[d.ne, s.len() / d.ne], &s),
		Tensor::f32("experts.count", &[d.ne], &n),
	])
}

/// Behind the name of a format whose files have [`Hc::gain`]s.
const BALANCED: &str = "-balanced";

/// Whether the file is of `format`, with or without [`Hc::gain`]s.
pub fn is(f: &Checkpoint, format: &str) -> bool {
	let of = |m: &str| m.strip_suffix(BALANCED).unwrap_or(m) == format;
	f.meta("format").is_some_and(of)
}

/// Write a file of `format` for layer `l`, its matrices in the basis `rot`, its
/// routed experts, if it has any, in `code`.
pub fn write(
	p: &Path,
	format: &str,
	l: usize,
	rot: bool,
	code: Code,
	ts: &[Tensor],
) -> Result<(), String> {
	let balanced = ts.iter().any(|t| t.name.ends_with(GAIN));
	let mut meta = vec![
		(
			"format",
			format!("{format}{}", if balanced { BALANCED } else { "" }),
		),
		("layer", l.to_string()),
		("basis", basis(rot).into()),
	];
	if code == Code::Trellis {
		meta.push(("experts", TRELLIS.into()));
	}
	file::write(p, &meta, ts)
}

/// [`Code::Trellis`] in the metadata.
const TRELLIS: &str = "trellis";

/// The code of a file's routed experts.
pub fn code(f: &Checkpoint) -> Result<Code, String> {
	match f.meta("experts") {
		None => Ok(Code::Int4),
		Some(TRELLIS) => Ok(Code::Trellis),
		Some(c) => Err(format!("{}: experts in unknown code {c}", f.dir.display())),
	}
}

/// The file `p` and whether its matrices are in the Hadamard basis.
pub fn open(p: &Path) -> Result<(Checkpoint, bool), String> {
	let f = Checkpoint::open_file(p)?;
	let rot = match f.meta("basis") {
		Some("hadamard") => true,
		Some("plain") => false,
		_ => return Err(format!("{}: no basis", p.display())),
	};
	Ok((f, rot))
}

/// The weight `n` of a file ([`open`]) as the floats its codes stand for.
fn float(f: &Checkpoint, rot: bool, n: &str, input: Input) -> Result<Vec<f32>, String> {
	let rot = rot && input != Input::Streams;
	match f.dtype(n)? {
		"F32" => f.f32(n),
		_ => read_float(f, n, rot),
	}
}

/// [`float`] for a [`Visit`]; what older files do not have stays empty: a [`Hc::gain`], an [`Attn::kmean`].
fn fill(f: &Checkpoint, rot: bool, n: &str, input: Input, v: &mut Vec<f32>) -> Result<(), String> {
	if f.has(n) || !(n.ends_with(GAIN) || n == K_MEAN) {
		*v = float(f, rot, n, input)?;
	}
	Ok(())
}

/// A matrix of a file, int8 or in the trellis code, as the floats its codes stand for.
pub fn read_float(f: &Checkpoint, n: &str, rot: bool) -> Result<Vec<f32>, String> {
	if f.dtype(n)? == "I8" {
		return Ok(read_mat(f, n, rot)?.float());
	}
	let &[rows, b] = f.shape(n)? else {
		return Err(format!("{n}: not a matrix"));
	};
	let (n2, s2) = (format!("{n}.2"), format!("{n}.scale2"));
	let fine = f.has(&n2);
	let m = Coded {
		n: rows,
		k: 2 * b,
		rot,
		q: f.bytes(n, 0, rows)?,
		s: f.vec(&format!("{n}.scale"), rows)?,
		q2: if fine {
			f.bytes(&n2, 0, rows)?
		} else {
			Vec::new()
		},
		s2: if fine { f.vec(&s2, rows)? } else { Vec::new() },
	};
	Ok(m.float())
}

/// The final mixer from its file.
pub fn read_mixer(p: &Path, d: &Dims) -> Result<Hc, String> {
	let (f, rot) = open(p)?;
	let mut m = empty_hc(*d, false);
	hc("mixer", Input::Mid, &mut m, &mut |n, input, _, v| {
		fill(&f, rot, n, input, v)
	})?;
	Ok(m)
}

/// The MTP layer from its file.
pub fn read_mtp(p: &Path, d: &Dims) -> Result<(Mtp, Routed), String> {
	let (f, rot) = open(p)?;
	let mut m = empty_mtp(*d);
	mtp(&mut m, &mut |n, input, _, v| fill(&f, rot, n, input, v))?;
	Ok((m, read_experts(&f, d, rot)?))
}

/// A layer from its file, its matrices as the floats their codes stand for.
pub fn read(p: &Path, d: &Dims, attn: bool, ple: bool) -> Result<(Layer, Routed), String> {
	let (f, rot) = open(p)?;
	let mut l = empty(*d, attn, ple);
	dense(&mut l, &mut |n, input, _, v| fill(&f, rot, n, input, v))?;
	Ok((l, read_experts(&f, d, rot)?))
}

fn read_experts(f: &Checkpoint, d: &Dims, rot: bool) -> Result<Routed, String> {
	let want = [d.ne, 3 * d.fe * d.w / 2];
	if f.shape("experts")? != want {
		return Err(format!("{}: experts are not {want:?}", f.dir.display()));
	}
	let code = code(f)?;
	let mut ex = Routed::int4(Vec::with_capacity(d.ne));
	for e in 0..d.ne {
		let c = f.bytes("experts", e, e + 1)?;
		ex.0.push(unpack(
			d,
			rot,
			code,
			&c,
			&f.rows("experts.scale", e, e + 1)?,
		));
		if code == Code::Trellis {
			ex.1.push(c);
		}
	}
	Ok(ex)
}

/// An int8 matrix of a file.
pub fn read_mat(f: &Checkpoint, n: &str, rot: bool) -> Result<Mat, String> {
	let &[rows, k] = f.shape(n)? else {
		return Err(format!("{n}: not a matrix"));
	};
	Ok(Mat {
		n: rows,
		k,
		group: k,
		rot,
		q: f.bytes(n, 0, rows)?.iter().map(|&v| v as i8).collect(),
		s: f.vec(&format!("{n}.scale"), rows)?,
		o: Vec::new(),
	})
}

#[cfg(test)]
mod tests {
	use super::super::weights::{self, DenseScheme};
	use super::*;
	use crate::flash::refm::Experts;
	use crate::la::linear;

	/// Sizes as small as the kernels' row order allows.
	const D: Dims = Dims {
		w: 128,
		nl: 2,
		rank: 64,
		h: 1,
		hq: 2,
		ne: 2,
		topk: 1,
		fe: 64,
		vocab: 10,
		ngram_base: 100,
	};

	fn rnd(n: usize, seed: u64) -> Vec<f32> {
		let mut s = seed;
		(0..n)
			.map(|_| {
				s = s
					.wrapping_mul(6364136223846793005)
					.wrapping_add(1442695040888963407);
				(s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
			})
			.collect()
	}

	fn mat(n: usize, k: usize, seed: u64) -> Mat {
		Mat {
			n,
			k,
			group: k,
			rot: true,
			q: rnd(n * k, seed).iter().map(|v| (v * 15.9) as i8).collect(),
			s: rnd(n, seed + 1).iter().map(|v| v + 1.0).collect(),
			o: Vec::new(),
		}
	}

	#[test]
	fn an_expert_is_stored_in_the_kernels_order() {
		let (gu, dn) = (mat(2 * D.fe, D.w, 1), mat(D.w, D.fe, 3));
		let (c, s) = pack(&gu, &dn).unwrap();
		assert_eq!(c.len(), 3 * D.fe * D.w / 2);
		// row 33 of `up` holds neuron 3; element 5 is the high half of byte 2
		assert_eq!((neuron(33), neuron(31), neuron(64)), (3, 62, 64));
		let b = c[(D.fe + 33) * D.w / 2 + 2];
		assert_eq!((b as i8) >> 4, gu.q[(D.fe + 3) * D.w + 5]);
		assert_eq!(s[D.fe + 33], gu.s[D.fe + 3]);
		let (g, d) = unpack(&D, true, Code::Int4, &c, &s);
		assert!(g.q == gu.q && g.s == gu.s && d.q == dn.q && d.s == dn.s);
	}

	#[test]
	fn layers_survive_their_files() {
		// the MTP layer is an attention layer with more around it
		for (attn, ple, is_mtp) in [
			(false, true, false),
			(true, false, false),
			(true, false, true),
		] {
			let mut m = empty_mtp(D);
			m.layer = empty(D, attn, ple);
			let visit = |m: &mut Mtp, f: &mut Visit| match is_mtp {
				true => mtp(m, f),
				false => dense(&mut m.layer, f),
			};
			let (w, hcw) = (D.w, D.hcw());
			let mut seed = 10;
			visit(&mut m, &mut |n, _, k, v| {
				let (rows, k) = match n {
					"delta.o" => (w, D.h * 128),
					"attn.o" => (w, D.hq * 256),
					"mixer_hc.up" | "moe_hc.up" | "mixer.up" => (hcw, k),
					"mixer_hc.down" | "moe_hc.down" | "mixer.down" => (D.rank, k),
					"shared.down" => (w, k),
					_ => (5, k),
				};
				seed += 1;
				*v = rnd(rows * k, seed);
				Ok(())
			})
			.unwrap();
			let i = Inputs {
				tokens: 600,
				proj: rnd(600 * w, 1),
				mid_a: rnd(600 * D.rank, 6),
				mid_m: rnd(600 * D.rank, 7),
				out: rnd(600 * if attn { D.hq * 256 } else { D.h * 128 }, 2),
				moe: rnd(600 * w, 3),
				sdown: rnd(600 * D.fe, 4),
				mid: rnd(600 * D.rank, 8),
				emb: rnd(600 * w, 9),
				hidden: rnd(2400 * w, 10),
				edown: vec![(vec![1, 5, 7], Vec::new()), Default::default()],
				..Default::default()
			};
			let c = DenseScheme {
				rot: true,
				gptq: true,
				float: &["router"],
				// (the delta layer in int8, the attention layer in both codes)
				trellis: attn.then_some(weights::Trellis {
					ridge: 0.02,
					coarse: &["attn", "down"],
				}),
			};
			let ng = rnd(600 * w, 5);
			let dense =
				weights::matrices(&mut |f| visit(&mut m, f), &i, &ng, &c, &mut weights::Cores)
					.unwrap();
			let ex = Routed::int4(vec![
				(mat(2 * D.fe, w, 1), mat(w, D.fe, 2)),
				(mat(2 * D.fe, w, 3), mat(w, D.fe, 4)),
			]);
			let p =
				std::env::temp_dir().join(format!("q4l-{}-{attn}-{is_mtp}", std::process::id()));
			let mut ts = experts(&D, &ex, &i).unwrap();
			ts.extend(dense.0);
			write(&p, "test", 7, true, Code::Int4, &ts).unwrap();
			let f = Checkpoint::open_file(&p).unwrap();
			assert_eq!(f.f32("experts.count").unwrap(), [3.0, 0.0]);
			assert_eq!(f.offset("experts").unwrap() % file::PAGE as u64, 0);
			assert_eq!(f.meta("layer"), Some("7"));
			assert_eq!(code(&f), Ok(Code::Int4));
			let (mut back, ex2) = match is_mtp {
				true => read_mtp(&p, &D).unwrap(),
				false => {
					let (l, ex) = read(&p, &D, attn, ple).unwrap();
					let mut m = empty_mtp(D);
					m.layer = l;
					(m, ex)
				}
			};
			std::fs::remove_file(&p).unwrap();
			let mut want = Vec::new();
			visit(&mut m, &mut |n, _, _, v| {
				want.push((n.to_string(), v.clone()));
				Ok(())
			})
			.unwrap();
			let mut at = want.iter();
			visit(&mut back, &mut |n, _, _, v| {
				let (m, w) = at.next().unwrap();
				assert!(n == m && v == w, "{n}");
				Ok(())
			})
			.unwrap();
			assert!(at.next().is_none());
			for e in 0..2 {
				assert!(
					ex.expert(&m.layer.moe, e).unwrap() == ex2.expert(&m.layer.moe, e).unwrap()
				);
			}
		}
	}

	/// What the engine computes, codes times the transformed input, is the
	/// product with the original matrix.
	#[test]
	fn the_basis_cancels() {
		let (w, x) = (rnd(16 * 128, 1), rnd(3 * 128, 2));
		let m = weights::int8(w.clone(), 128, true, None);
		let mut t = x.clone();
		crate::la::fwht_rows(&mut t, 128, 128);
		let q: Vec<f32> = (0..16 * 128)
			.map(|i| m.q[i] as f32 * m.s[i / 128])
			.collect();
		let want = linear(&x, 3, 128, &w, 16);
		for y in [
			linear(&t, 3, 128, &q, 16),
			linear(&x, 3, 128, &m.float(), 16),
		] {
			for (a, b) in y.iter().zip(&want) {
				assert!((a - b).abs() < 4e-2, "{a} {b}");
			}
		}
	}
}
