//! The DFlash2 drafter (`cardbuild::qwen35::drafter`): a block of the last token and masks behind it, in
//! one pass through five layers that attend to the block and to the last positions before it.
//!
//! The keys and values of the positions before come from the model's hidden states after five of its
//! layers. Every call of the model computes them too ([`Layers::context`]), so the drafter is never
//! behind. They are in rings, so what a call wrote of positions that are taken back is
//! overwritten before it is read.

use cardbuild::qwen35::drafter::Config;

use super::*;

/// Heads, key heads, and positions of the rings: more than the 2048 a query sees and a block.
const HQ: usize = 32;
const HK: usize = 8;
const RING: usize = 2304;
const HD: usize = 128;
/// `df_heads.glsl`'s and `df_att.glsl`'s constants.
pub(super) const HEADS: [u32; 3] = [HQ as u32, HK as u32, RING as u32];
/// Width of the attention's result, of keys or values.
pub(super) const WO: usize = HQ * HD;
const KV: usize = HK * HD;
/// Channels that share a convolution's dynamic tap, and the selector's width.
const GROUP: usize = 16;
const RANK: usize = 256;
/// Bytes of the rings.
const KEPT: usize = 5 * 2 * KV * RING * 2;
/// Bytes a position of the projections that the rings' rows are made of.
pub(super) const CONTEXT: usize = 5 * 2 * KV * 4;
/// Logits of a block of `peaks.glsl`.
pub const PEAK: usize = 512;
/// The largest logits of a position that the host gets, the selector's candidates (`tops.glsl`).
pub const TOPS: usize = 16;
/// Positions before a block that it sees.
pub const WINDOW: usize = 2048;

struct Conv {
	taps: Mat,
	base: u64,
	norm: u64,
}

struct Layer {
	attn: Conv,
	q: Mat,
	k: Mat,
	v: Mat,
	o: Mat,
	q_norm: u64,
	k_norm: u64,
	mlp: Conv,
	gate: Mat,
	up: Mat,
	down: Mat,
}

pub(super) struct Drafter {
	/// the layers it reads, and the matrices for their hidden states
	reads: Vec<(usize, Mat)>,
	hidden_norm: u64,
	layers: Vec<Layer>,
	norm: u64,
	/// `[RANK][w]`, the selector's, of the output head's input
	hidden: Mat,
	/// `[layers][2][HK][RING][HD]` f16
	pub kv: Buf,
	/// `[CHUNK][w]` f32: the sum over what it reads
	ctx: Buf,
	/// `[block][w]` f32, `[block][taps]` f32
	x: Buf,
	taps: Buf,
	/// `[block - 1][vocab / PEAK, rounded up][2]` f32
	peaks: Buf,
	/// cosines and sines of positions up to 1024, and of multiples of 1024
	turns: [Buf; 2],
}

/// `theta`: the base of the angles.
fn turns(theta: f64, step: usize) -> Vec<f32> {
	let row = |i: usize| {
		let a = move |j: usize| (i * step) as f64 * theta.powf(-(j as f64) / 64.0);
		let cos = (0..64).map(move |j| a(j).cos() as f32);
		cos.chain((0..64).map(move |j| a(j).sin() as f32))
	};
	(0..ROPE).flat_map(row).collect()
}

impl Drafter {
	/// For a model of the sizes `dm`, whose feed-forward width it has too.
	pub fn new(
		(c, f): &(Config, Dense),
		(dm, vocab): (&Sizes, usize),
		p: &mut Pool,
	) -> Result<Drafter, String> {
		if (c.block, c.reads.len(), c.best()) != (dm.block, 5, TOPS)
			|| c.sizes() != [5, WINDOW, HQ, HK, HD, dm.ff, GROUP, RANK]
			|| !c.fits(dm.w, dm.nl)
			|| !vocab.is_multiple_of(4)
		{
			return Err("the kernels are not for this drafter".into());
		}
		let (w, ff, taps) = (dm.w, dm.ff, Self::taps(dm));
		let v = |n: &str, shape: &[usize]| addr(f, n, "F32", shape);
		let mut layers = Vec::new();
		for i in 0..5 {
			let m = |n: &str, rows: usize, k: usize| mat(f, &format!("layers.{i}.{n}"), rows, k);
			let v = |n: &str, shape: &[usize]| v(&format!("layers.{i}.{n}"), shape);
			let conv = |n: &str| -> Result<Conv, String> {
				Ok(Conv {
					taps: m(&format!("{n}_conv"), taps, w)?,
					base: v(&format!("{n}_conv.base"), &[4, w])?,
					norm: v(&format!("{n}_norm"), &[w])?,
				})
			};
			layers.push(Layer {
				attn: conv("attn")?,
				q: m("attn.q", WO, w)?,
				k: m("attn.k", KV, w)?,
				v: m("attn.v", KV, w)?,
				o: m("attn.o", w, WO)?,
				q_norm: v("attn.q_norm", &[HD])?,
				k_norm: v("attn.k_norm", &[HD])?,
				mlp: conv("mlp")?,
				gate: m("mlp.gate", ff, w)?,
				up: m("mlp.up", ff, w)?,
				down: m("mlp.down", w, ff)?,
			});
		}
		let reads = c.reads.iter().enumerate();
		let reads = reads.map(|(j, &l)| Ok((l, mat(f, &format!("fc.{j}"), w, w)?)));
		let turns = [
			p.card.upload(&turns(c.theta(), 1))?,
			p.card.upload(&turns(c.theta(), ROPE))?,
		];
		p.bufs.extend(turns);
		Ok(Drafter {
			reads: reads.collect::<Result<_, String>>()?,
			hidden_norm: v("hidden_norm", &[w])?,
			layers,
			norm: v("norm", &[w])?,
			hidden: mat(f, "selector.hidden", RANK, w)?,
			kv: p.vram(KEPT)?,
			ctx: p.vram((CHUNK + TILE) * w * 4)?,
			x: p.vram(dm.block * w * 4)?,
			taps: p.vram(dm.block * taps * 4)?,
			peaks: p.vram(dm.block * vocab.div_ceil(PEAK) * 8)?,
			turns,
		})
	}

	/// Width of the convolutions' taps.
	fn taps(dm: &Sizes) -> usize {
		4 * dm.w / GROUP
	}
}

impl Layers {
	/// Whether there is a DFlash2 drafter.
	pub fn has_dflash(&self) -> bool {
		self.dflash.is_some()
	}

	fn drafter(&self) -> &Drafter {
		self.dflash.as_ref().expect("a model with its drafter")
	}

	/// The keys and values of the drafter, and the heads that they are.
	pub(super) fn ring_of_moves(&self) -> Option<(u64, usize)> {
		let d = self.dflash.as_ref()?;
		Some((d.kv.addr, 2 * HK * d.layers.len()))
	}

	/// After layer `l`: what the drafter reads of its `n` rows.
	pub fn read(&self, l: usize, n: usize) -> Steps<'_> {
		let Some(d) = &self.dflash else {
			return Vec::new();
		};
		let Some(j) = d.reads.iter().position(|r| r.0 == l) else {
			return Vec::new();
		};
		let (ctx, side) = (d.ctx.addr, self.w.side.addr);
		let to = if j == 0 { ctx } else { side };
		let x = self.act((self.dm.w, PLAIN), [self.x.addr, 0, 0], n);
		let mut s = vec![
			("draft: read", vec![x]),
			("draft: read", vec![self.mul(&d.reads[j].1, to, n, false)]),
		];
		if j > 0 {
			s.push(("draft: read", vec![self.add(ctx, side, n)]));
		}
		s
	}

	/// After all layers: the drafter's keys and values of the call's positions.
	pub fn context(&self, c: Call) -> Steps<'_> {
		let Some(d) = &self.dflash else {
			return Vec::new();
		};
		// (rows of 1024, as many as the products write)
		let part = ((CHUNK + TILE) * KV * 4) as u64;
		let at = |i: usize| self.w.big.addr + i as u64 * part;
		let mats = d.layers.iter().flat_map(|l| [&l.k, &l.v]);
		let muls = mats
			.enumerate()
			.map(|(i, m)| self.mul(m, at(i), c.n, false));
		let heads = (0..d.layers.len()).map(|i| self.df_heads(i, [0, at(2 * i), at(2 * i + 1)], c));
		let x = self.act((self.dm.w, NORM), [d.ctx.addr, 0, d.hidden_norm], c.n);
		vec![
			("draft: keys", vec![x]),
			("draft: keys", muls.collect()),
			("draft: keys", heads.collect()),
		]
	}

	/// The heads of layer `i` from its projections; without queries only those of keys and values.
	fn df_heads(&self, i: usize, [q, k, v]: [u64; 3], c: Call) -> Disp<'_> {
		let (d, w) = (self.drafter(), &self.w);
		let l = &d.layers[i];
		let part = (KV * RING * 2) as u64;
		let kc = d.kv.addr + 2 * i as u64 * part;
		let pos = self.pos.addr + 4 * c.slot as u64;
		let [lo, hi] = d.turns.map(|b| b.addr);
		let a = [
			q,
			k,
			v,
			l.q_norm,
			l.k_norm,
			lo,
			hi,
			w.heads,
			kc,
			kc + part,
			pos,
		];
		let first = if q == 0 { HQ } else { 0 };
		let mut p = push(&a, &[first as u32]);
		p.push(0);
		// (the drafter's own blocks are no trees)
		p.extend(push(&[if q == 0 { self.shape_of(c) } else { 0 }], &[]));
		self.d(Kernel::DfHeads, p, HQ + 2 * HK - first, c.n)
	}

	/// A block from the embeddings `e`, f16, whose first position is in `slot`: of all but its first position
	/// the [`TOPS`] largest logits, each with its token, and behind them the sum of e^(v - largest) over all,
	/// `[..][TOPS + 1][2]` at `tops`, and the selector's `[..][256]` f32 at `z`, host memory. (Its own final norm makes logits of the
	/// output head's results: Muse-Glimmer's limit is not for them.) `stays`: what [`Layers::undo`] is to
	/// leave of the last call; that runs beside the block.
	/// `wide`: drafts may be any token ([`Layers::drafted`]).
	pub fn block(
		&self,
		e: u64,
		slot: usize,
		[tops, z]: [u64; 2],
		stays: Stays,
		wide: bool,
	) -> Steps<'_> {
		let (d, w, nb) = (self.drafter(), &self.w, self.dm.block);
		let (x, taps) = (d.x.addr, d.taps.addr);
		let (big, side, heads, out) = (w.big.addr, w.side.addr, w.heads, w.out.addr);
		let c = Call {
			n: nb,
			slot,
			undo: false,
			ahead: false,
			fork: 0,
		};
		let conv = |m: &Conv, h: u64, y: u64, after: bool| {
			let p = push(&[h, taps, m.base, y], &[after as u32, after as u32]);
			self.d(Kernel::DfConv, p, self.by_row(), nb)
		};
		// the sublayer's input to `w.act`
		let before = |m: &Conv| -> Steps<'_> {
			vec![
				(
					"block: norm",
					vec![
						self.act((self.dm.w, NORM), [x, 0, m.norm], nb),
						self.norm(x, m.norm, out, nb),
					],
				),
				("block: taps", vec![self.mul(&m.taps, taps, nb, false)]),
				("block: conv", vec![conv(m, out, heads, false)]),
				(
					"block: norm",
					vec![self.act((self.dm.w, PLAIN), [heads, 0, 0], nb)],
				),
			]
		};
		let mut s: Steps = vec![("embed", vec![self.raw_to(x, e, nb)])];
		for (i, l) in d.layers.iter().enumerate() {
			s.extend(before(&l.attn));
			let [k, v] = [side, side + (nb * KV * 4) as u64];
			s.push((
				"block: project",
				vec![
					self.mul(&l.q, big, nb, false),
					self.mul(&l.k, k, nb, false),
					self.mul(&l.v, v, nb, false),
				],
			));
			s.push(("block: heads", vec![self.df_heads(i, [big, k, v], c)]));
			let part = (KV * RING * 2) as u64;
			let kc = d.kv.addr + 2 * i as u64 * part;
			let pos = self.pos.addr + 4 * slot as u64;
			let p = push(&[heads, kc, kc + part, out, pos], &[]);
			s.push(("block: attention", vec![self.d(Kernel::DfAtt, p, HK, nb)]));
			s.push(("block: norm", vec![self.act((WO, PLAIN), [out, 0, 0], nb)]));
			s.push(("block: out", vec![self.mul(&l.o, side, nb, false)]));
			s.push(("block: conv", vec![conv(&l.attn, side, x, true)]));
			s.extend(before(&l.mlp));
			s.extend(self.feed_forward([&l.gate, &l.up, &l.down], nb));
			s.push(("block: conv", vec![conv(&l.mlp, side, x, true)]));
		}
		let m = nb - 1;
		let parts = self.drafted(wide);
		let rows = (x + (self.dm.w * 4) as u64, d.norm);
		let mut last = self.logits_of(rows, m, (0, Kernel::Copy), &parts);
		if self.head.code == Code::Q3 {
			// (that one's input is another)
			let a = [x + (self.dm.w * 4) as u64, 0, d.norm];
			last[0].1.push(self.act((self.dm.w, NORM), a, m));
		}
		last[1].1.push(self.mul(&d.hidden, side, m, false));
		// (the logits stay on the card)
		last[2].1 = vec![self.copy(side, z, m * 256 / 4)];
		let vocab = self.head.rows;
		let (logits, peaks) = (self.w.logits.addr, d.peaks.addr);
		// blocks that are not computed
		let gap = match &parts[..] {
			[a, b] => [a.end, b.start].map(|t| (t / PEAK) as u32),
			_ => [0; 2],
		};
		let p = push(
			&[logits, peaks, tops],
			&[(vocab / 4) as u32, gap[0], gap[1]],
		);
		last.push(("best", vec![self.d(Kernel::Tops, p, 1, m)]));
		for r in parts {
			let l = logits + (r.start * 4) as u64;
			let to = peaks + (r.start / PEAK * 8) as u64;
			let p = push(&[l, to], &[(vocab / 4) as u32, (r.len() / 4) as u32]);
			let d = self.d(Kernel::Peaks, p, r.len().div_ceil(PEAK), m);
			last[2].1.push(d);
		}
		if stays == Stays::Path {
			// (before the first layer reads the drafter's keys)
			for (to, (_, d)) in s.iter_mut().zip(self.moves()) {
				to.1.extend(d);
			}
		}
		if stays != Stays::All {
			// (a few layers' beside each step)
			let steps = s.len();
			for (i, d) in self.undo_deltas(stays).into_iter().enumerate() {
				s[i % steps].1.push(d);
			}
		}
		s.extend(last);
		s
	}
}
