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
pub(super) const KEPT: usize = 5 * 2 * KV * RING * 2;
/// Positions of a block.
pub const BLOCK: usize = FEW;
/// Logits of which the card gives the host the largest and the sum of e^(v - largest) (`peaks.glsl`).
pub const PEAK: usize = 512;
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
	/// `[BLOCK][w]` f32, `[BLOCK][taps]` f32
	x: Buf,
	taps: Buf,
	/// cosines and sines of positions up to 1024, and of multiples of 1024
	turns: [Buf; 2],
}

fn turns(step: usize) -> Vec<f32> {
	let row = |i: usize| {
		let a = move |j: usize| (i * step) as f64 * 1e7f64.powf(-(j as f64) / 64.0);
		let cos = (0..64).map(move |j| a(j).cos() as f32);
		cos.chain((0..64).map(move |j| a(j).sin() as f32))
	};
	(0..ROPE).flat_map(row).collect()
}

impl Drafter {
	/// For a model of the sizes `dm`, whose feed-forward width it has too.
	pub fn new(
		(c, f): &(Config, Dense),
		(dm, vocab): (&Dims, usize),
		p: &mut Pool,
	) -> Result<Drafter, String> {
		if (c.block, c.reads.len()) != (BLOCK, 5)
			|| c.sizes() != [5, WINDOW, HQ, HK, HD, dm.ff, GROUP, RANK]
			|| !c.fits(dm)
			|| !vocab.is_multiple_of(PEAK)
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
		let turns = [p.card.upload(&turns(1))?, p.card.upload(&turns(ROPE))?];
		p.bufs.extend(turns);
		Ok(Drafter {
			reads: reads.collect::<Result<_, String>>()?,
			hidden_norm: v("hidden_norm", &[w])?,
			layers,
			norm: v("norm", &[w])?,
			hidden: mat(f, "selector.hidden", RANK, w)?,
			kv: p.vram(KEPT)?,
			ctx: p.vram((CHUNK + TILE) * w * 4)?,
			x: p.vram(BLOCK * w * 4)?,
			taps: p.vram(BLOCK * taps * 4)?,
			turns,
		})
	}

	/// Width of the convolutions' taps.
	fn taps(dm: &Dims) -> usize {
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
			w.heads.addr,
			kc,
			kc + part,
			pos,
		];
		let first = if q == 0 { HQ } else { 0 };
		let p = push(&a, &[first as u32]);
		self.d(Kernel::DfHeads, p, HQ + 2 * HK - first, c.n)
	}

	/// A block from the embeddings `e`, f16, whose first position is in `slot`: the logits of all but its
	/// first position at the address `y`, their peaks (`[7][vocab / PEAK][2]` f32) at `peaks`, and the
	/// selector's `[7][256]` f32 at `z`, host memory. `undo`: the last call keeps only so many positions
	/// ([`Layers::undo`]), if not 0; what that does runs beside the block, which reads nothing of it.
	/// `wide`: drafts may be any token ([`Layers::drafted`]).
	pub fn block(
		&self,
		e: u64,
		slot: usize,
		[y, peaks, z]: [u64; 3],
		undo: usize,
		wide: bool,
	) -> Steps<'_> {
		const N: usize = BLOCK;
		let (d, w) = (self.drafter(), &self.w);
		let (x, taps) = (d.x.addr, d.taps.addr);
		let (big, side, heads, out) = (w.big.addr, w.side.addr, w.heads.addr, w.out.addr);
		let c = Call {
			n: N,
			slot,
			undo: false,
			ahead: false,
		};
		let conv = |m: &Conv, h: u64, y: u64, after: bool| {
			let p = push(&[h, taps, m.base, y], &[after as u32, after as u32]);
			self.d(Kernel::DfConv, p, self.dm.w / 1024, N)
		};
		// the sublayer's input to `w.act`
		let before = |m: &Conv| -> Steps<'_> {
			vec![
				(
					"block: norm",
					vec![
						self.act((self.dm.w, NORM), [x, 0, m.norm], N),
						self.norm(x, m.norm, out, N),
					],
				),
				("block: taps", vec![self.mul(&m.taps, taps, N, false)]),
				("block: conv", vec![conv(m, out, heads, false)]),
				(
					"block: norm",
					vec![self.act((self.dm.w, PLAIN), [heads, 0, 0], N)],
				),
			]
		};
		let mut s: Steps = vec![("embed", vec![self.embed_to(x, e, N)])];
		for (i, l) in d.layers.iter().enumerate() {
			s.extend(before(&l.attn));
			let [k, v] = [side, side + (N * KV * 4) as u64];
			s.push((
				"block: project",
				vec![
					self.mul(&l.q, big, N, false),
					self.mul(&l.k, k, N, false),
					self.mul(&l.v, v, N, false),
				],
			));
			s.push(("block: heads", vec![self.df_heads(i, [big, k, v], c)]));
			let part = (KV * RING * 2) as u64;
			let kc = d.kv.addr + 2 * i as u64 * part;
			let pos = self.pos.addr + 4 * slot as u64;
			let p = push(&[heads, kc, kc + part, out, pos], &[]);
			s.push(("block: attention", vec![self.d(Kernel::DfAtt, p, HK, N)]));
			s.push(("block: norm", vec![self.act((WO, PLAIN), [out, 0, 0], N)]));
			s.push(("block: out", vec![self.mul(&l.o, side, N, false)]));
			s.push(("block: conv", vec![conv(&l.attn, side, x, true)]));
			s.extend(before(&l.mlp));
			s.extend(self.feed_forward([&l.gate, &l.up, &l.down], N));
			s.push(("block: conv", vec![conv(&l.mlp, side, x, true)]));
		}
		let m = N - 1;
		let parts = self.drafted(wide);
		let mut last = self.logits_of(x + (self.dm.w * 4) as u64, d.norm, m, y, &parts);
		if self.head.code == Code::Q3 {
			// (that one's input is another)
			let a = [x + (self.dm.w * 4) as u64, 0, d.norm];
			last[0].1.push(self.act((self.dm.w, NORM), a, m));
		}
		last[1].1.push(self.mul(&d.hidden, side, m, false));
		last[2].1.push(self.copy(side, z, m * 256 / 4));
		let vocab = self.head.rows;
		for r in parts {
			let l = self.w.logits.addr + (r.start * 4) as u64;
			let to = peaks + (r.start / PEAK * 8) as u64;
			let p = push(&[l, to], &[(vocab / 4) as u32]);
			let d = self.d(Kernel::Peaks, p, r.len() / PEAK, m);
			last[2].1.push(d);
		}
		if undo > 0 {
			// (a few layers' beside each step)
			let all = self.undo(undo).into_iter().flat_map(|s| s.1);
			let steps = s.len();
			for (i, d) in all.enumerate() {
				s[i % steps].1.push(d);
			}
		}
		s.extend(last);
		s
	}
}
