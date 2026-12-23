//! The transformer on the discrete GPU: its blocks ([`crate::card::Layers`]) and
//! its small matrices (`txt_in`, `img_in`, the modulation, `proj_out`; f32
//! sums over the checkpoint's values as f16).
//!
//! An image is a job: [`CardDit::begin`] takes the sequence and the timesteps,
//! [`CardDit::prefix`] runs the prompt's and the condition images' rows through
//! every block once and keeps their keys and values, [`CardDit::velocity`] the
//! target's rows per step, [`CardDit::end`] gives all VRAM back. The prefix' keys
//! and values stay in VRAM if they fit there, else in RAM, from where a
//! layer's come up with its weights.

use super::config::DitCfg;
use super::dit::{Dit, Layout, Modulation, Rope, Src};
use crate::card::{
	self, Att, Copies, Here, Layers, Pool, Shape, Slots, Tap, Work, D, HEADS, HP, SLOTS, TILE,
};
use crate::config::CardCfg;
use cardbuild::st::Checkpoint;
use offload::card::{Buf, Card, Disp, Mem, Pages, Pipe};
use offload::vram;

/// f32 values of a block's norms: the queries' and the keys'.
const NORMS: usize = 256;
/// Values of a timestep's sinusoidal embedding.
const TIME: usize = 256;
/// A modulation row: two scales and two gates.
const MOD: usize = 4 * D;
/// VRAM left free next to the prefix' keys and values.
const RESERVE: u64 = 1 << 30;

/// The small matrices, and where they start.
const REST: [&str; 9] = [
	"txt_in.text_norm.weight",
	"txt_in.in_layer.weight",
	"txt_in.out_layer.weight",
	"img_in.weight",
	"time_text_embed.timestep_embedder.linear_1.weight",
	"time_text_embed.timestep_embedder.linear_2.weight",
	"modulation.1.weight",
	"norm_out.linear.weight",
	"proj_out.weight",
];

struct Rest {
	pages: Pages,
	buf: Buf,
	at: [u64; REST.len()],
}

/// The step's modulations: made from the timesteps, or given (checks).
pub enum Mods<'a> {
	Times(&'a [f32]),
	Given(&'a [Modulation]),
}

/// An image's buffers.
struct Image {
	pool: Pool,
	slots: Slots,
	rest: Buf,
	w: Work,
	/// keys and values of the rows being computed
	kv: (Buf, Buf),
	cs: Buf,
	/// `[steps + 1][4][4096]`, the prefix' last, and `[steps + 1][4096]`
	mods: Buf,
	outs: Buf,
	steps: usize,
	/// latents or velocities `[n][channels]`
	lat: Buf,
	/// the prefix' keys and values, by layer; in RAM if there are slots for them
	pre: Vec<(Buf, Buf)>,
	by: Option<[(Buf, Buf); SLOTS]>,
	/// rows of the prefix and their stride
	pre_n: usize,
	pre_s: usize,
	segments: Vec<(usize, usize, bool)>,
}

struct Pipes {
	ln: Pipe,
	/// to int8; with the attention's gated residual before
	ln8: [Pipe; 2],
	ln_f: Pipe,
	rms_f: Pipe,
	/// of f32 and of f16 products
	qkv: [Pipe; 2],
	att: Att,
	/// queries and keys are int8
	keys8: bool,
}

pub struct CardDit {
	card: Card,
	pub layers: Layers,
	p: Pipes,
	rest: Rest,
	ch: [usize; 2],
	eps: f32,
	im: Option<Image>,
	/// Run the first `limit` blocks only (checks).
	pub limit: Option<usize>,
}

impl CardDit {
	pub fn shape(cfg: &DitCfg) -> Result<Shape, String> {
		let have = [
			cfg.dim(),
			cfg.heads,
			cfg.head_dim,
			cfg.mlp_ratio * D,
			cfg.ctx_dim,
		];
		if have != [D, HEADS, 128, card::F, D] {
			return Err(format!(
				"transformer: the card's kernels are not for {cfg:?}"
			));
		}
		Ok(Shape {
			layers: cfg.layers,
			d: D,
			f: card::F,
			heads: HEADS,
			kv: HEADS,
			norms: NORMS,
			glu: 1.0,
			act8: true,
		})
	}

	/// The blocks of a build's directory, or with none the checkpoint's as f16.
	pub fn load(
		card: &Card,
		c: &CardCfg,
		cfg: &DitCfg,
		mut progress: impl FnMut(usize),
	) -> Result<CardDit, String> {
		let ck = Checkpoint::open_dir(&c.checkpoint.join("transformer"))?;
		let shape = Self::shape(cfg)?;
		// (the small matrices meanwhile: they take a third as long as the layers)
		let (layers, small) = std::thread::scope(|s| {
			let small = s.spawn(|| small(&ck));
			let layers = match &c.dit {
				Some(d) => Layers::open(card, shape, d),
				None => Layers::new(
					card,
					shape,
					card::Fmt::F16,
					|_| Ok([false; 4]),
					|l, mut h| {
						card::fill_f16(&ck, &names(l), &mut h)?;
						norms(&ck, l, h.n)?;
						progress(l);
						Ok(())
					},
				),
			};
			(layers, small.join().expect("the small matrices' thread"))
		});
		let (mut layers, (pages, at)) = (layers?, small?);
		let buf = card.import(pages.ptr(), pages.bytes().len() as u64)?;
		let keys8 = layers.shape.act8 && layers.fmt == card::Fmt::Trellis;
		let p = Pipes {
			ln: card.pipe(card::spv!("dit_ln"), &[])?,
			ln8: [
				card.pipe(card::spv!("pre_ln"), &card::pre_spec(D, 1.0, 1.0)[..5])?,
				card.pipe(card::spv!("pre_gln"), &card::pre_spec(D, 1.0, 1.0))?,
			],
			ln_f: card.pipe(card::spv!("dit_ln_f"), &[])?,
			rms_f: card.pipe(card::spv!("rms_f"), &[])?,
			qkv: [
				match keys8 {
					true => card.pipe(card::spv!("dit_qkv_i"), &[])?,
					false => card.pipe(card::spv!("dit_qkv"), &[])?,
				},
				card.pipe(card::spv!("dit_qkv_hi"), &[])?,
			],
			att: Att::new(card, 1, D, keys8)?,
			keys8,
		};
		layers.call(&p.ln, "norm");
		layers.call(&p.ln8[0], "norm to int8");
		layers.call(&p.ln8[1], "gate, norm to int8");
		for q in &p.qkv {
			layers.call(q, "qkv to heads");
		}
		for a in p.att.pipes() {
			layers.call(a, "attention");
		}
		Ok(CardDit {
			card: card.clone(),
			layers,
			p,
			rest: Rest { pages, buf, at },
			ch: [cfg.in_ch, cfg.out_ch],
			eps: cfg.eps,
			im: None,
			limit: None,
		})
	}

	pub fn resident_bytes(&self) -> usize {
		self.layers.resident() + self.rest.pages.bytes().len()
	}

	fn at(&self, name: &str) -> u64 {
		let i = REST
			.iter()
			.position(|n| *n == name)
			.expect("a small matrix");
		self.im.as_ref().expect("an image").rest.addr + self.rest.at[i]
	}

	/// Start an image: buffers, rotations, modulations.
	pub fn begin(&mut self, lay: &Layout, rope: &Rope, mods: Mods) -> Result<(), String> {
		self.end();
		let c = &self.card;
		let mut p = Pool::new(c);
		let (pre, all) = (lay.prefix, lay.ids.len());
		let target = all - pre;
		let slots = self.layers.slots(&mut p, pre.max(target))?;
		let rest = p.vram(self.rest.buf.size as usize)?;
		c.run_copy(&[(self.rest.buf, rest, vec![(0, 0, rest.size)])])?;
		let w = Work::new(&mut p, &self.layers.shape, pre.max(target))?;
		let k_bytes = |rows: usize| match self.p.keys8 {
			true => card::keys8(HEADS, rows),
			false => HEADS * rows * HP * 2,
		};
		let kv = (p.vram(k_bytes(w.rows))?, p.vram(HEADS * w.rows * HP * 2)?);
		let cs: Vec<f32> = rope
			.cos
			.chunks_exact(64)
			.zip(rope.sin.chunks_exact(64))
			.flat_map(|(c, s)| c.iter().chain(s))
			.copied()
			.collect();
		let steps = match &mods {
			Mods::Times(t) => t.len(),
			Mods::Given(m) => m.len(),
		};
		let pre_s = card::up(pre, TILE);
		let (one_k, one_v) = (k_bytes(pre_s), HEADS * pre_s * HP * 2);
		let cs = p.put(&cs)?;
		let mods_b = p.vram((steps + 1) * MOD * 4)?;
		let outs = p.vram((steps + 1) * D * 4)?;
		let lat = p.vram(all * self.ch[0].max(self.ch[1]) * 4)?;
		let n = self.layers.shape.layers;
		let mut im = Image {
			slots,
			rest,
			w,
			kv,
			cs,
			mods: mods_b,
			outs,
			steps,
			lat,
			pre: Vec::new(),
			by: None,
			pre_n: pre,
			pre_s,
			segments: lay.segments.clone(),
			pool: p,
		};
		if pre > 0 {
			let room = c.vram().left(vram::reserve(RESERVE));
			let far = room < ((one_k + one_v) * n) as u64;
			let kind = if far { Mem::HostCached } else { Mem::Vram };
			if far {
				let mut s = || Ok::<_, String>((im.pool.vram(one_k)?, im.pool.vram(one_v)?));
				im.by = Some([s()?, s()?]);
			}
			for _ in 0..n {
				let k = im.pool.get(one_k, kind)?;
				im.pre.push((k, im.pool.get(one_v, kind)?));
			}
		}
		if steps > 1 {
			let left = vram::reserve(RESERVE);
			self.layers.stay(&mut im.pool, &mut im.slots, left)?;
		}
		self.im = Some(im);
		match mods {
			Mods::Times(t) => self.modulate(t),
			Mods::Given(m) => {
				let im = self.im.as_ref().unwrap();
				let mut v: Vec<f32> = m.iter().flat_map(|m| m.target.iter().copied()).collect();
				v.extend(m.first().ok_or("no steps")?.prefix.iter());
				card::write(&self.card, im.mods, 0, &v)?;
				let o: Vec<f32> = m.iter().flat_map(|m| m.out_scale.iter().copied()).collect();
				card::write(&self.card, im.outs, 0, &o)
			}
		}
	}

	/// The modulations of the timesteps `ts`, and of 0.
	fn modulate(&self, ts: &[f32]) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no image")?;
		let mut ts = ts.to_vec();
		ts.push(0.0);
		let n = ts.len();
		let mut t = Pool::new(&self.card);
		let e = t.put(&Dit::time_embedding(&ts, TIME))?;
		let (a, b) = (t.vram(n * D * 4)?, t.vram(n * D * 4)?);
		let time = |i: u32| {
			self.at(&format!(
				"time_text_embed.timestep_embedder.linear_{i}.weight"
			))
		};
		let [silu, _, gates, plain] = &self.layers.p.lin;
		let ds = [
			card::lin(silu, time(1), [D, TIME], e.addr, a.addr, n),
			card::lin(silu, time(2), [D, D], a.addr, b.addr, n),
			card::lin(
				gates,
				self.at("modulation.1.weight"),
				[MOD, D],
				b.addr,
				im.mods.addr,
				n,
			),
			card::lin(
				plain,
				self.at("norm_out.linear.weight"),
				[D, D],
				b.addr,
				im.outs.addr,
				n,
			),
		];
		self.card.record(&ds, 1, true)?.run().map(|_| ())
	}

	/// The modulation of step `i` as the card has it (checks).
	pub fn modulation(&self, i: usize) -> Result<Modulation, String> {
		let im = self.im.as_ref().ok_or("no image")?;
		Ok(Modulation {
			target: card::read(&self.card, im.mods, i * MOD * 4, MOD)?,
			prefix: card::read(&self.card, im.mods, im.steps * MOD * 4, MOD)?,
			out_scale: card::read(&self.card, im.outs, i * D * 4, D)?,
		})
	}

	/// The prefix' rows ([`Dit::prefix_rows`]) from the text encoder's output and the
	/// condition images' latents, into place.
	pub fn embed(&self, te: &[f32], lay: &Layout, refs: &[Vec<f32>]) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no image")?;
		let mut p = Pool::new(&self.card);
		let mut ds = Vec::new();
		let [_, gelu, _, plain] = &self.layers.p.lin;
		for &(s0, s1, text) in &lay.segments {
			let (n, to) = (s1 - s0, im.w.x.addr + (s0 * D * 4) as u64);
			match lay.rows[s0] {
				Src::Text(r) if text => {
					let x = te.get(r * D..(r + n) * D).ok_or("text rows out of range")?;
					let (x, t) = (p.put(x)?, p.vram(n * D * 4)?);
					let norm = self.at("txt_in.text_norm.weight");
					let eps = [self.eps.to_bits()];
					ds.push(card::rows(&self.p.rms_f, &[x.addr, norm, x.addr], &eps, n));
					let m = [D, D];
					let (a, b) = (
						self.at("txt_in.in_layer.weight"),
						self.at("txt_in.out_layer.weight"),
					);
					ds.push(card::lin(gelu, a, m, x.addr, t.addr, n));
					ds.push(card::lin(plain, b, m, t.addr, to, n));
				}
				Src::Image(j, 0) if !text => {
					let l = refs.get(j).filter(|l| l.len() == n * self.ch[0]);
					let x = p.put(l.ok_or("condition latents do not match the layout")?)?;
					let w = self.at("img_in.weight");
					ds.push(card::lin(plain, w, [D, self.ch[0]], x.addr, to, n));
				}
				s => return Err(format!("a segment starts with {s:?}")),
			}
		}
		self.card.record(&ds, 1, true)?.run().map(|_| ())
	}

	/// The rows in place, the first `n` (checks).
	pub fn rows(&self, n: usize) -> Result<Vec<f32>, String> {
		let im = self.im.as_ref().ok_or("no image")?;
		card::read(&self.card, im.w.x, 0, n * D)
	}

	/// Put rows there (checks, the build).
	pub fn set_rows(&self, x: &[f32]) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no image")?;
		card::write(&self.card, im.w.x, 0, x)
	}

	/// The prefix' rows in place through `blocks`; their keys and values are kept.
	pub fn prefix_blocks(
		&mut self,
		blocks: std::ops::Range<usize>,
		tap: Option<&Tap>,
	) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no image")?;
		let n = im.pre_n;
		if n == 0 {
			return Ok(());
		}
		let b = Block {
			p: &self.p,
			im,
			eps: self.eps.to_bits(),
			tap,
		};
		let m = im.mods.addr + (im.steps * MOD * 4) as u64;
		let steps = |ls, h: Here| {
			let (k, v) = im.by.map_or(im.pre[h.l], |s| s[h.slot]);
			let att = |ds: &mut Vec<_>| {
				for &(s0, s1, text) in &im.segments {
					let kv = |n| (k.addr, v.addr, im.pre_s, n);
					ds.push(b.attention([s0, s1 - s0], kv(s1), kv(0), text));
				}
			};
			b.steps(ls, h, n, 0, m, (k, v, im.pre_s), &att)
		};
		let keep = |h: Here| -> Copies {
			im.by.map_or(Vec::new(), |s| {
				let ((a, b), (c, d)) = (s[h.slot], im.pre[h.l]);
				vec![(a, c, vec![(0, 0, a.size)]), (b, d, vec![(0, 0, b.size)])]
			})
		};
		self.layers
			.run(&im.slots, blocks, &|_| Vec::new(), &steps, &keep)
	}

	/// The target's rows in place through `blocks` at step `i`.
	pub fn target_blocks(
		&mut self,
		i: usize,
		n: usize,
		blocks: std::ops::Range<usize>,
		tap: Option<&Tap>,
	) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no image")?;
		let b = Block {
			p: &self.p,
			im,
			eps: self.eps.to_bits(),
			tap,
		};
		let m = im.mods.addr + (i * MOD * 4) as u64;
		let (k, v) = im.kv;
		let steps = |ls, h: Here| {
			let pre = match im.by {
				Some(s) => s[h.slot],
				None => im.pre.get(h.l).copied().unwrap_or((k, v)),
			};
			let att = |ds: &mut Vec<_>| {
				let pre = (pre.0.addr, pre.1.addr, im.pre_s, im.pre_n);
				ds.push(b.attention([0, n], pre, (k.addr, v.addr, im.w.rows, n), false));
			};
			b.steps(ls, h, n, im.pre_n, m, (k, v, im.w.rows), &att)
		};
		let bring = |h: Here| -> Copies {
			im.by.map_or(Vec::new(), |s| {
				let ((a, b), (c, d)) = (s[h.slot], im.pre[h.l]);
				vec![(c, a, vec![(0, 0, a.size)]), (d, b, vec![(0, 0, b.size)])]
			})
		};
		self.layers
			.run(&im.slots, blocks, &bring, &steps, &|_| Vec::new())
	}

	/// The prompt and the condition images, once per image.
	pub fn prefix(&mut self, te: &[f32], lay: &Layout, refs: &[Vec<f32>]) -> Result<(), String> {
		self.embed(te, lay, refs)?;
		self.prefix_blocks(0..self.layers.shape.layers, None)
	}

	/// `img_in` of the target's latents, into place.
	pub fn embed_target(&self, lat: &[f32]) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no image")?;
		let n = lat.len() / self.ch[0];
		card::write(&self.card, im.lat, 0, lat)?;
		let (w, m) = (self.at("img_in.weight"), [D, self.ch[0]]);
		let d = card::lin(&self.layers.p.lin[3], w, m, im.lat.addr, im.w.x.addr, n);
		self.card.record(&[d], 1, true)?.run().map(|_| ())
	}

	/// The target rows' residual after the blocks (or the first `limit`).
	pub fn residual(&mut self, i: usize, lat: &[f32]) -> Result<Vec<f32>, String> {
		let n = lat.len() / self.ch[0];
		self.embed_target(lat)?;
		let l = self.layers.shape.layers;
		self.target_blocks(i, n, 0..self.limit.unwrap_or(l).min(l), None)?;
		self.rows(n)
	}

	/// The velocity for the target's latents `lat` `[n][channels]` at step `i`.
	pub fn velocity(&mut self, i: usize, lat: &[f32]) -> Result<Vec<f32>, String> {
		let n = lat.len() / self.ch[0];
		self.embed_target(lat)?;
		self.target_blocks(i, n, 0..self.layers.shape.layers, None)?;
		let im = self.im.as_ref().ok_or("no image")?;
		let (w, s) = (
			self.at("proj_out.weight"),
			im.outs.addr + (i * D * 4) as u64,
		);
		let eps = [self.eps.to_bits()];
		let ds = [
			card::rows(&self.p.ln_f, &[im.w.x.addr, s, im.w.y.addr], &eps, n),
			card::lin(
				&self.layers.p.lin[3],
				w,
				[self.ch[1], D],
				im.w.y.addr,
				im.lat.addr,
				n,
			),
		];
		self.card.record(&ds, 1, true)?.run()?;
		card::read(&self.card, im.lat, 0, n * self.ch[1])
	}

	/// Whether the prefix' keys and values are in RAM.
	pub fn far(&self) -> bool {
		self.im.as_ref().is_some_and(|i| i.by.is_some())
	}

	/// The image is done: its buffers are freed.
	pub fn end(&mut self) {
		self.im = None;
	}
}

/// What a block's steps need.
struct Block<'a> {
	p: &'a Pipes,
	im: &'a Image,
	eps: u32,
	tap: Option<&'a Tap>,
}

impl<'a> Block<'a> {
	fn attention(
		&self,
		q: [usize; 2],
		k0: (u64, u64, usize, usize),
		k1: (u64, u64, usize, usize),
		causal: bool,
	) -> Disp<'a> {
		let w = &self.im.w;
		card::attention(
			&self.p.att,
			HEADS,
			(w.q.addr, w.rows),
			q,
			k0,
			k1,
			w.a.addr,
			causal,
		)
	}

	/// The block at `h` over the `n` rows in place, at sequence position `p0`, with the
	/// modulation at `m` (scale, gate, scale, gate), its keys and values to `kv` (with
	/// their stride), its attention by `att`.
	#[allow(clippy::too_many_arguments)]
	fn steps(
		&self,
		ls: &'a Layers,
		h: Here,
		n: usize,
		p0: usize,
		m: u64,
		(k, v, ks): (Buf, Buf, usize),
		att: &dyn Fn(&mut Vec<Disp<'a>>),
	) -> Vec<Disp<'a>> {
		let (w, p, eps) = (&self.im.w, self.p, self.eps);
		let mv = |i: u64| m + i * D as u64 * 4;
		let int8 = ls.int8(h);
		let mut ds = Vec::new();
		for c in (0..n).step_by(w.chunk) {
			let r = w.chunk.min(n - c);
			let x = w.x.addr + (c * D * 4) as u64;
			if int8 {
				let hn = w.int8(w.hn, D);
				let a = [x, mv(0), hn.0, hn.1, 0, 0];
				ds.push(card::rows(&p.ln8[0], &a, &[eps], r));
				ls.mul8(&mut ds, h, 0, hn, w.y.addr, r);
			} else {
				let hn = w.hn.addr;
				ds.push(card::rows(&p.ln, &[x, mv(0), hn], &[eps], r));
				let tap = self.tap.map(|t| (t, None));
				ls.mul(&mut ds, h, 0, hn, w.y.addr, r, tap);
			}
			let a = [
				w.y.addr,
				ls.norms(h),
				self.im.cs.addr,
				w.q.addr,
				k.addr,
				v.addr,
			];
			let b = [r, w.rows, ks, c, p0 + c].map(|v| v as u32);
			ds.push(Disp {
				pipe: &p.qkv[int8 as usize],
				bufs: vec![],
				push: card::push(&a, &[&b[..], &[eps]].concat()),
				grid: [HEADS as u32, card::up(r, TILE) as u32, 1],
				args: None,
			});
		}
		att(&mut ds);
		if int8 {
			ls.rest8(&mut ds, h, n, w, &[(0, n, mv(3))], &|ds, _, r, a| {
				let [x, y, o, ts] = a;
				let a = [x, mv(2), o, ts, y, mv(1)];
				ds.push(card::rows(&p.ln8[1], &a, &[eps], r));
			});
			return ds;
		}
		ls.out(&mut ds, h, n, w, &[(0, n, mv(1))], self.tap);
		ls.mlp(
			&mut ds,
			h,
			n,
			w,
			&[(0, n, mv(3))],
			self.tap,
			&|ds, _, r, x, to| ds.push(card::rows(&p.ln, &[x, mv(2), to], &[eps], r)),
		);
		ds
	}
}

impl Drop for CardDit {
	fn drop(&mut self) {
		self.end();
		self.card.free(self.rest.buf);
		let p = &self.p;
		let all = [&p.ln, &p.ln_f, &p.rms_f].into_iter().chain(&p.ln8);
		for p in all.chain(&p.qkv).chain(p.att.pipes()) {
			self.card.drop_pipe(*p);
		}
	}
}

/// The small matrices in RAM and where they start: f16, the text norm f32 and more by 1 (the checkpoint has
/// it centered on 0).
fn small(ck: &Checkpoint) -> Result<(Pages, [u64; REST.len()]), String> {
	let mut at = [0; REST.len()];
	let mut data: Vec<u8> = Vec::new();
	for (n, at) in REST.iter().zip(&mut at) {
		data.resize(data.len().next_multiple_of(256), 0);
		*at = data.len() as u64;
		let mut v = ck.f32(n)?;
		if v.len() == D {
			v.iter_mut().for_each(|v| *v += 1.0);
			data.extend(card::bytes(&v));
		} else {
			let mut h = vec![0u16; v.len()];
			quant::f32_to_f16_slice(&v, &mut h);
			data.extend(card::bytes(&h));
		}
	}
	let mut pages = Pages::new(data.len())?;
	pages.bytes_mut()[..data.len()].copy_from_slice(&data);
	Ok((pages, at))
}

/// The tensors of block `l`'s matrices.
pub fn names(l: usize) -> [Vec<card::Part>; card::MATS] {
	let p = |n: &str| card::Part::from(format!("transformer_blocks.{l}.{n}.weight"));
	[
		vec![p("attn.to_q"), p("attn.to_k"), p("attn.to_v")],
		vec![p("attn.to_out.0")],
		vec![p("img_mlp.gate_layer"), p("img_mlp.proj")],
		vec![p("img_mlp.out")],
	]
}

/// Block `l`'s norms.
pub fn norms(ck: &Checkpoint, l: usize, to: &mut [f32]) -> Result<(), String> {
	for (n, to) in ["norm_q", "norm_k"].iter().zip(to.chunks_exact_mut(128)) {
		to.copy_from_slice(&ck.vec(&format!("transformer_blocks.{l}.attn.{n}.weight"), 128)?);
	}
	Ok(())
}
