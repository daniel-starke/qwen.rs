//! The text encoder ([`crate::te`]) on the discrete GPU: its layers
//! ([`crate::card::Layers`]) over the rows of a prompt, images' rows included.
//! The host looks up the embeddings and places the vision tower's rows.

use crate::card::{self, Here, Layers, Pool, Shape, Tap, Work, HP, TILE};
use crate::config::TeCfg;
use crate::te::{TextEncoder, VisionRows};
use offload::card::{Buf, Card, Disp, Pipe};
use std::path::Path;

pub struct CardTe {
	pub layers: Layers,
	rms: Pipe,
	qkv: Pipe,
	att: card::Att,
	eps: f32,
}

/// A prompt's rows for the layers.
pub struct Rows {
	pub x: Vec<f32>,
	/// cosines, sines `[s][2][64]`
	pub cs: Vec<f32>,
	/// an image's rows: the first one, how many
	pub runs: Vec<(usize, usize)>,
	/// what is added to the images' rows after the first layers
	pub deep: Vec<Vec<f32>>,
}

impl Rows {
	pub fn new(te: &TextEncoder, ids: &[u32], vis: Option<&VisionRows>) -> Result<Rows, String> {
		let grids: &[(usize, usize)] = vis.map_or(&[], |v| &v.grids);
		let (cos, sin) = te.rope_tables(&te.positions(ids, grids)?);
		let cs = cos
			.chunks_exact(64)
			.zip(sin.chunks_exact(64))
			.flat_map(|(c, s)| c.iter().chain(s))
			.copied()
			.collect();
		let (x, at) = te.inputs(ids, vis)?;
		let mut runs: Vec<(usize, usize)> = Vec::new();
		for p in at {
			match runs.last_mut() {
				Some(r) if r.0 + r.1 == p => r.1 += 1,
				_ => runs.push((p, 1)),
			}
		}
		Ok(Rows {
			x,
			cs,
			runs,
			deep: vis.map_or_else(Vec::new, |v| v.deep.clone()),
		})
	}
}

impl CardTe {
	pub fn shape(cfg: &TeCfg) -> Result<Shape, String> {
		let ok = cfg.head_dim == 128
			&& cfg.dim.is_multiple_of(256)
			&& cfg.ffn.is_multiple_of(256)
			&& cfg.heads.is_multiple_of(cfg.kv_heads.max(1));
		if !ok {
			return Err(format!(
				"text encoder: the card's kernels are not for {cfg:?}"
			));
		}
		Ok(Shape {
			layers: cfg.layers,
			d: cfg.dim,
			f: cfg.ffn,
			heads: cfg.heads,
			kv: cfg.kv_heads,
			// before the attention and before the MLP, the queries' and the keys'
			norms: 2 * cfg.dim + 256,
			glu: 1.0,
			// (its outliers cost int8 inputs twice the error)
			act8: false,
		})
	}

	pub fn new(layers: Layers, cfg: &TeCfg) -> Result<CardTe, String> {
		let c = layers.card.clone();
		let s = layers.shape;
		let (h, kv) = (s.heads as u32, s.kv as u32);
		Ok(CardTe {
			layers,
			rms: c.pipe(card::spv!("rms"), &[s.d as u32])?,
			qkv: c.pipe(card::spv!("te_qkv"), &[h, kv, 64])?,
			att: card::Att::new(&c, s.heads / s.kv, s.inner(), false)?,
			eps: cfg.eps,
		})
	}

	/// The weights of a build's directory.
	pub fn open(c: &Card, cfg: &TeCfg, dir: &Path) -> Result<CardTe, String> {
		Self::new(Layers::open(c, Self::shape(cfg)?, dir)?, cfg)
	}

	/// The checkpoint's weights as f16.
	pub fn float(
		c: &Card,
		te: &TextEncoder,
		mut progress: impl FnMut(usize),
	) -> Result<CardTe, String> {
		let l = Layers::new(
			c,
			Self::shape(&te.cfg)?,
			card::Fmt::F16,
			|_| Ok([false; 4]),
			|l, mut h| {
				card::fill_f16(&te.ck, &names(te, l), &mut h)?;
				norms(te, l, h.n)?;
				progress(l);
				Ok(())
			},
		)?;
		Self::new(l, &te.cfg)
	}

	/// Every row's output of the last of `layers`.
	pub fn pass(
		&mut self,
		r: &Rows,
		layers: std::ops::Range<usize>,
		tap: Option<&Tap>,
	) -> Result<Vec<f32>, String> {
		let s = self.layers.shape;
		let (d, heads) = (s.d, s.heads);
		let n = r.x.len() / d;
		let card = self.layers.card.clone();
		let mut p = Pool::new(&card);
		let slots = self.layers.slots(&mut p, n)?;
		let w = Work::new(&mut p, &s, n)?;
		card::write(&card, w.x, 0, &r.x)?;
		let k = p.vram(s.kv * w.rows * HP * 2)?;
		let v = p.vram(s.kv * w.rows * HP * 2)?;
		let cs = p.put(&r.cs)?;
		let one = p.put(&vec![1f32; d])?;
		let deep: Vec<Buf> = r.deep.iter().map(|d| p.put(d)).collect::<Result<_, _>>()?;
		let (rms, qkv, att, eps) = (&self.rms, &self.qkv, &self.att, self.eps.to_bits());
		let steps = steps_of(|ls, h| {
			let mut ds = Vec::new();
			let at = ls.norms(h);
			for c in (0..n).step_by(w.chunk) {
				let m = w.chunk.min(n - c);
				let x = w.x.addr + (c * d * 4) as u64;
				ds.push(card::rows(rms, &[x, at, w.hn.addr], &[eps], m));
				ls.mul(
					&mut ds,
					h,
					0,
					w.hn.addr,
					w.y.addr,
					m,
					tap.map(|t| (t, None)),
				);
				let a = [
					w.y.addr,
					at + (2 * d * 4) as u64,
					cs.addr,
					w.q.addr,
					k.addr,
					v.addr,
				];
				let r = w.rows as u32;
				ds.push(Disp {
					pipe: qkv,
					bufs: vec![],
					push: card::push(&a, &[m as u32, r, r, c as u32, c as u32, eps]),
					grid: [heads as u32, card::up(m, TILE) as u32, 1],
					args: None,
				});
			}
			let kv = |n| (k.addr, v.addr, w.rows, n);
			let q = (w.q.addr, w.rows);
			ds.push(card::attention(
				att,
				heads,
				q,
				[0, n],
				kv(n),
				kv(0),
				w.a.addr,
				true,
			));
			let all = [(0, n, one.addr)];
			ls.out(&mut ds, h, n, &w, &all, tap);
			let ln2 = at + (d * 4) as u64;
			ls.mlp(&mut ds, h, n, &w, &all, tap, &|ds, _, m, x, to| {
				ds.push(card::rows(rms, &[x, ln2, to], &[eps], m))
			});
			if let Some(dp) = deep.get(h.l) {
				let mut from = 0;
				for &(p, m) in &r.runs {
					let a = [p, from].map(|r| (r * d * 4) as u64);
					ds.push(card::rows(
						&ls.p.gate,
						&[w.x.addr + a[0], dp.addr + a[1], one.addr],
						&[],
						m,
					));
					from += m;
				}
			}
			ds
		});
		run(&mut self.layers, &slots, layers, &steps)?;
		card::read(&card, w.x, 0, n * d)
	}

	/// The text stack over `ids`, as [`TextEncoder::encode_ids`].
	pub fn encode_ids(
		&mut self,
		te: &TextEncoder,
		ids: &[u32],
		vis: Option<&VisionRows>,
	) -> Result<Vec<f32>, String> {
		let n = self.layers.shape.layers;
		self.pass(&Rows::new(te, ids, vis)?, 0..n, None)
	}
}

/// (gives a closure this type)
fn steps_of<'a, T: Fn(&'a Layers, Here) -> Vec<Disp<'a>>>(f: T) -> T {
	f
}

fn run<'a>(
	l: &'a mut Layers,
	slots: &card::Slots,
	r: std::ops::Range<usize>,
	steps: &dyn Fn(&'a Layers, Here) -> Vec<Disp<'a>>,
) -> Result<(), String> {
	l.run(slots, r, &|_| Vec::new(), steps, &|_| Vec::new())
}

impl Drop for CardTe {
	fn drop(&mut self) {
		for p in [&self.rms, &self.qkv].into_iter().chain(self.att.pipes()) {
			self.layers.card.drop_pipe(*p);
		}
	}
}

/// The tensors of layer `l`'s matrices.
pub fn names(te: &TextEncoder, l: usize) -> [Vec<card::Part>; card::MATS] {
	let n = |x: &str| card::Part::from(te.tensor(&format!("layers.{l}.{x}.weight")));
	[
		vec![
			n("self_attn.q_proj"),
			n("self_attn.k_proj"),
			n("self_attn.v_proj"),
		],
		vec![n("self_attn.o_proj")],
		vec![n("mlp.gate_proj"), n("mlp.up_proj")],
		vec![n("mlp.down_proj")],
	]
}

/// Layer `l`'s norms.
pub fn norms(te: &TextEncoder, l: usize, to: &mut [f32]) -> Result<(), String> {
	let n = |x: &str| te.ck.f32(&te.tensor(&format!("layers.{l}.{x}.weight")));
	let v = [
		n("input_layernorm")?,
		n("post_attention_layernorm")?,
		n("self_attn.q_norm")?,
		n("self_attn.k_norm")?,
	]
	.concat();
	if v.len() != to.len() {
		return Err(format!(
			"text encoder: {} values of norms in layer {l}",
			v.len()
		));
	}
	to.copy_from_slice(&v);
	Ok(())
}
