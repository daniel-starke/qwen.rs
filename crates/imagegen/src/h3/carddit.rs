//! MiniMax-H3-Image's transformer ([`super::dit`]) on the discrete GPU: the 50
//! blocks ([`crate::card::Layers`], in the trellis code or the checkpoint's
//! weights as f16), the token refiner's two blocks (f16), and the small parts
//! (`context_embedder`, `proj_in`, `norm_out`, the output heads; f16 weights, f32
//! sums and biases).
//!
//! The modulation depends on the timestep only, and a job's timesteps are the
//! schedule's and the references' [`REF_T`]: the AdaLN projections become tables
//! `[block][timestep][modality][6][hidden]` (and `norm_out`'s `[timestep][2][hidden]`),
//! made on the card from the checkpoint at load, or read from a build's
//! `tables.safetensors`. A row takes the entry of its timestep and modality; the
//! rows of one entry are consecutive, so every modulated step runs once per run of
//! rows.
//!
//! A job: [`CardDit::begin`] takes the layout, [`CardDit::text`] makes the text
//! rows once, [`CardDit::velocity`] runs every row through the blocks per step
//! (full attention: nothing carries over between steps but the text rows),
//! [`CardDit::end`] gives all VRAM back.

use super::config::{DitCfg, MODALITIES, REF_T};
use super::dit::{sinusoid, with_ref, Rope};
use super::layout::Layout;
use crate::card::{self, Here, Layers, Part, Pool, Shape, Slots, Tap, Work, HP, TILE};
use cardbuild::qwen4::file::{self, Tensor};
use cardbuild::st::Checkpoint;
use offload::card::{Buf, Card, Disp, Pages, Pipe};
use offload::vram;
use std::path::Path;

/// The file of a build's tables, in its `dit` directory.
pub const TABLES: &str = "tables.safetensors";

/// VRAM a job leaves free when it keeps decoded weights there.
const RESERVE: u64 = 1 << 30;

/// The small matrices (f16) and vectors (f32).
struct Rest {
	pages: Pages,
	buf: Buf,
	at: Vec<(String, u64)>,
}

struct Pipes {
	/// the modulated norm to f16, to f32
	md: [Pipe; 2],
	/// to int8, and with a gated residual before it
	md8: [Pipe; 2],
	/// RMSNorm to f16, to f32
	rms: [Pipe; 2],
	/// queries, keys and values with the rotary, without it (the refiner), int8 ones with it
	qkv: [Pipe; 3],
	/// over f16 rows, over int8 ones
	att: [card::Att; 2],
	/// with a bias: as it is, SiLU
	lin: [Pipe; 2],
}

/// A job's buffers.
struct Image {
	/// (holds the buffers)
	pool: Pool,
	slots: Slots,
	rest: Buf,
	tab: Buf,
	w: Work,
	k: Buf,
	v: Buf,
	cs: Buf,
	/// the text rows after the refiner, `[text][hidden]` f32
	txt: Buf,
	/// the image rows' latents, then the target's velocity, `[rows][patch]` f32
	lat: Buf,
	text: usize,
	n: usize,
	/// every row's modality
	tags: Vec<u8>,
	refs: usize,
}

pub struct CardDit {
	card: Card,
	pub cfg: DitCfg,
	pub layers: Layers,
	refiner: Layers,
	p: Pipes,
	rest: Rest,
	/// the tables' timesteps, and the tables in RAM: `[block][ts][MODALITIES][6][hidden]`,
	/// then `[ts][2][hidden]`
	ts: Vec<f32>,
	tables: (Pages, Buf),
	im: Option<Image>,
}

/// The shape of the blocks (and of the refiner's).
pub fn shape(cfg: &DitCfg, layers: usize) -> Result<Shape, String> {
	let ok = cfg.head_dim == 128
		&& cfg.hidden.is_multiple_of(256)
		&& cfg.ffn.is_multiple_of(256)
		&& 6 * cfg.rope_freq <= 128;
	if !ok {
		return Err(format!(
			"transformer: the card's kernels are not for {cfg:?}"
		));
	}
	Ok(Shape {
		layers,
		d: cfg.hidden,
		f: cfg.ffn,
		heads: cfg.heads,
		kv: cfg.heads,
		// norm1, norm2, the queries' and the keys'
		norms: 2 * cfg.hidden + 256,
		// (the hidden state reaches 3e5)
		glu: 1.0 / 256.0,
		act8: true,
	})
}

/// The tensors of a block's matrices (`prefix` `transformer_blocks.L.` or
/// `token_refiner.refiner_blocks.L.`): the SwiGLU's gate half first.
pub fn names(prefix: &str, f: usize) -> [Vec<Part>; card::MATS] {
	let p = |n: &str| Part::from(format!("{prefix}{n}.weight"));
	let ff = format!("{prefix}ff.net.0.proj.weight");
	let half = |a, b| Part {
		name: ff.clone(),
		rows: Some((a, b)),
	};
	[
		vec![p("attn.to_q"), p("attn.to_k"), p("attn.to_v")],
		vec![p("attn.to_out.0")],
		vec![half(f, 2 * f), half(0, f)],
		vec![p("ff.net.2")],
	]
}

/// A block's norms: norm1, norm2, the queries' and the keys'.
pub fn norms(ck: &Checkpoint, prefix: &str, to: &mut [f32]) -> Result<(), String> {
	let v = [
		ck.f32(&format!("{prefix}norm1.weight"))?,
		ck.f32(&format!("{prefix}norm2.weight"))?,
		ck.f32(&format!("{prefix}attn.norm_q.weight"))?,
		ck.f32(&format!("{prefix}attn.norm_k.weight"))?,
	]
	.concat();
	if v.len() != to.len() {
		return Err(format!("{prefix}: {} values of norms", v.len()));
	}
	to.copy_from_slice(&v);
	Ok(())
}

fn float_layers(
	card: &Card,
	ck: &Checkpoint,
	s: Shape,
	prefix: &dyn Fn(usize) -> String,
	progress: &mut dyn FnMut(usize),
) -> Result<Layers, String> {
	Layers::new(
		card,
		s,
		card::Fmt::F16,
		|_| Ok([false; 4]),
		|l, mut h| {
			card::fill_f16(ck, &names(&prefix(l), s.f), &mut h)?;
			norms(ck, &prefix(l), h.n)?;
			progress(l);
			Ok(())
		},
	)
}

impl CardDit {
	/// The blocks of a build's directory `dit` (with its tables), or with none the
	/// checkpoint's as f16 (the tables made on the card). `dir` is the checkpoint.
	pub fn load(
		card: &Card,
		dir: &Path,
		dit: Option<&Path>,
		cfg: &DitCfg,
		ts: &[f32],
		mut progress: impl FnMut(usize),
	) -> Result<CardDit, String> {
		let ck = Checkpoint::open_dir(&dir.join("transformer_diffusers"))?;
		let s = shape(cfg, cfg.layers)?;
		let mut layers = match dit {
			Some(d) => Layers::open(card, s, d)?,
			None => float_layers(
				card,
				&ck,
				s,
				&|l| format!("transformer_blocks.{l}."),
				&mut progress,
			)?,
		};
		let refiner = float_layers(
			card,
			&ck,
			shape(cfg, cfg.refiner_layers)?,
			&|j| format!("token_refiner.refiner_blocks.{j}."),
			&mut |_| {},
		)?;
		let d = cfg.hidden as u32;
		let qkv = |spv: &[u8], half: usize| {
			let spec = [cfg.heads, cfg.heads, half].map(|v| v as u32);
			card.pipe(spv, &spec)
		};
		let half = 3 * cfg.rope_freq;
		let md8 = card::pre_spec(s.d, 1.0, 1.0 / s.glu);
		let p = Pipes {
			md: [
				card.pipe(card::spv!("h3_mod"), &[d])?,
				card.pipe(card::spv!("h3_mod_f"), &[d])?,
			],
			md8: [
				card.pipe(card::spv!("pre_rms"), &md8[..5])?,
				card.pipe(card::spv!("pre_grms"), &md8)?,
			],
			rms: [
				card.pipe(card::spv!("rms"), &[d])?,
				card.pipe(card::spv!("rms_f"), &[d])?,
			],
			qkv: [
				qkv(card::spv!("te_qkv"), half)?,
				qkv(card::spv!("te_qkv"), 0)?,
				qkv(card::spv!("te_qkv_i"), half)?,
			],
			att: [
				card::Att::new(card, 1, s.inner(), false)?,
				card::Att::new(card, 1, s.inner(), true)?,
			],
			lin: [
				card.pipe(card::spv!("lin"), &[0, 1])?,
				card.pipe(card::spv!("lin"), &[1, 1])?,
			],
		};
		layers.call(&p.md[0], "norm");
		layers.call(&p.md8[0], "norm to int8");
		layers.call(&p.md8[1], "gate, norm to int8");
		for q in &p.qkv {
			layers.call(q, "qkv to heads");
		}
		for a in p.att.iter().flat_map(|a| a.pipes()) {
			layers.call(a, "attention");
		}
		let ts = with_ref(ts);
		let t = match dit.map(|d| d.join(TABLES)).filter(|p| p.exists()) {
			Some(p) => read_tables(&p, cfg, &ts)?,
			None => make_tables(card, &p.lin, cfg, &ts, &ck)?,
		};
		let mut pages = Pages::new(t.len() * 4)?;
		pages.bytes_mut()[..t.len() * 4].copy_from_slice(card::bytes(&t));
		let buf = card.import(pages.ptr(), pages.bytes().len() as u64)?;
		Ok(CardDit {
			card: card.clone(),
			cfg: cfg.clone(),
			layers,
			refiner,
			p,
			rest: rest(card, &ck, cfg)?,
			ts,
			tables: (pages, buf),
			im: None,
		})
	}

	pub fn resident_bytes(&self) -> usize {
		self.layers.resident()
			+ self.refiner.resident()
			+ self.rest.pages.bytes().len()
			+ self.tables.0.bytes().len()
	}

	/// Entries of the tables: timesteps times modalities.
	fn entries(&self) -> usize {
		self.ts.len() * MODALITIES
	}

	/// Write the tables to a build's `dit` directory.
	pub fn write_tables(&self, dir: &Path) -> Result<(), String> {
		let n = table_len(&self.cfg, self.ts.len());
		let t = card::read(&self.card, self.tables.1, 0, n)?;
		file::write(
			&dir.join(TABLES),
			&[("format", "h3-adaln".into())],
			&[
				Tensor::f32("ts", &[self.ts.len()], &self.ts),
				Tensor::f32("tables", &[n], &t),
			],
		)
	}

	fn at(&self, name: &str) -> u64 {
		let o = self.rest.at.iter().find(|(n, _)| n == name);
		let im = self.im.as_ref().expect("a job");
		im.rest.addr + o.expect("a small tensor").1
	}

	/// The entry of timestep `t` and modality `tag`.
	fn entry(&self, t: f32, tag: u8) -> Result<usize, String> {
		let i = self.ts.iter().position(|&x| x == t);
		let i = i.ok_or(format!("no table of timestep {t}"))?;
		Ok(i * MODALITIES + tag as usize)
	}

	/// Start a job: its buffers and rotations.
	pub fn begin(&mut self, lay: &Layout, rope: &Rope) -> Result<(), String> {
		self.end();
		let c = &self.card;
		let s = self.layers.shape;
		let n = lay.len();
		let mut p = Pool::new(c);
		let slots = self.layers.slots(&mut p, n)?;
		let rest = p.vram(self.rest.buf.size as usize)?;
		let tab = p.vram(self.tables.1.size as usize)?;
		c.run_copy(&[
			(self.rest.buf, rest, vec![(0, 0, rest.size)]),
			(self.tables.1, tab, vec![(0, 0, tab.size)]),
		])?;
		let w = Work::new(&mut p, &s, n)?;
		let kv = s.heads * w.rows * HP * 2;
		let (k, v) = (p.vram(kv)?, p.vram(kv)?);
		let h = rope.half;
		let cs: Vec<f32> = rope
			.cos
			.chunks_exact(h)
			.zip(rope.sin.chunks_exact(h))
			.flat_map(|(c, s)| {
				let pad = std::iter::repeat_n(0.0, 64 - h);
				c.iter()
					.copied()
					.chain(pad.clone())
					.chain(s.iter().copied())
					.chain(pad)
			})
			.collect();
		let cs = p.put(&cs)?;
		let txt = p.vram(lay.text.max(1) * s.d * 4)?;
		let lat = p.vram((n - lay.text).max(1) * self.cfg.patch_dim() * 4)?;
		self.im = Some(Image {
			slots,
			rest,
			tab,
			w,
			k,
			v,
			cs,
			txt,
			lat,
			text: lay.text,
			n,
			tags: lay.tags.clone(),
			refs: lay.refs,
			pool: p,
		});
		Ok(())
	}

	/// The text rows from the text encoder's `[text][text_dim]`. Then the blocks' decoded weights
	/// may take what VRAM is left.
	pub fn text(&mut self, te: &[f32]) -> Result<(), String> {
		self.refine(te)?;
		let im = self.im.as_mut().ok_or("no job")?;
		let left = vram::reserve(RESERVE);
		self.layers.stay(&mut im.pool, &mut im.slots, left)
	}

	/// `context_embedder`, the refiner, its norm.
	fn refine(&mut self, te: &[f32]) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no job")?;
		let (c, s) = (&self.cfg, self.refiner.shape);
		let n = im.text;
		if te.len() != n * c.text_dim {
			return Err(format!("{} values of text rows for {n} rows", te.len()));
		}
		if n == 0 {
			return Ok(());
		}
		let card = self.card.clone();
		let mut p = Pool::new(&card);
		let slots = self.refiner.slots(&mut p, n)?;
		let w = Work::new(&mut p, &s, n)?;
		let x = p.put(te)?;
		let ctx = (
			self.at("context_embedder.weight"),
			self.at("context_embedder.bias"),
		);
		let ds = [lin_b2(
			&self.p.lin[0],
			ctx,
			[s.d, c.text_dim],
			x.addr,
			w.x.addr,
			n,
		)];
		card.record(&ds, 1, true)?.run()?;
		let kv = s.heads * w.rows * HP * 2;
		let (k, v) = (p.vram(kv)?, p.vram(kv)?);
		let one = p.put(&vec![1f32; s.d])?;
		let (pp, eps, qe) = (&self.p, c.eps.to_bits(), c.qk_eps.to_bits());
		let cs = im.cs.addr;
		let steps = steps_of(|ls, h| {
			let mut ds = Vec::new();
			let at = ls.norms(h);
			let ln = [at, at + (s.d * 4) as u64];
			qkv_steps(
				&mut ds,
				ls,
				h,
				&w,
				(k, v),
				cs,
				&pp.qkv[1],
				qe,
				n,
				None,
				&|ds, _, r, x, to| ds.push(card::rows(&pp.rms[0], &[x, ln[0], to], &[eps], r)),
			);
			ds.push(attention(&pp.att[0], s.heads, &w, (k, v), n));
			let all = [(0, n, one.addr)];
			ls.out(&mut ds, h, n, &w, &all, None);
			ls.mlp(&mut ds, h, n, &w, &all, None, &|ds, _, r, x, to| {
				ds.push(card::rows(&pp.rms[0], &[x, ln[1], to], &[eps], r))
			});
			ds
		});
		let l = s.layers;
		self.refiner
			.run(&slots, 0..l, &|_| Vec::new(), &steps, &|_| Vec::new())?;
		let norm = self.at("token_refiner.final_norm.weight");
		let fe = c.final_eps.to_bits();
		let ds = [card::rows(
			&self.p.rms[1],
			&[w.x.addr, norm, im.txt.addr],
			&[fe],
			n,
		)];
		card.record(&ds, 1, true)?.run().map(|_| ())
	}

	/// The text rows as the refiner left them (checks).
	pub fn text_rows(&self) -> Result<Vec<f32>, String> {
		let im = self.im.as_ref().ok_or("no job")?;
		card::read(&self.card, im.txt, 0, im.text * self.cfg.hidden)
	}

	/// Every row's input of the blocks at step `t`: the text rows, `proj_in` of the image
	/// rows' latents `img` `[refs + target][patch]`.
	pub fn embed(&self, img: &[f32]) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no job")?;
		let (d, pd) = (self.cfg.hidden, self.cfg.patch_dim());
		let m = im.n - im.text;
		if img.len() != m * pd {
			return Err(format!("{} values of image rows for {m} rows", img.len()));
		}
		card::write(&self.card, im.lat, 0, img)?;
		let w = (self.at("proj_in.weight"), self.at("proj_in.bias"));
		let ds: Vec<Disp> = (0..m)
			.step_by(card::ROWS)
			.map(|r| {
				let x = im.lat.addr + (r * pd * 4) as u64;
				let to = im.w.x.addr + ((im.text + r) * d * 4) as u64;
				lin_b2(&self.p.lin[0], w, [d, pd], x, to, card::ROWS.min(m - r))
			})
			.collect();
		self.card
			.run_copy(&[(im.txt, im.w.x, vec![(0, 0, (im.text * d * 4) as u64)])])?;
		self.card.record(&ds, 1, true)?.run().map(|_| ())
	}

	/// The rows in place (checks, the build).
	pub fn rows(&self) -> Result<Vec<f32>, String> {
		let im = self.im.as_ref().ok_or("no job")?;
		card::read(&self.card, im.w.x, 0, im.n * self.cfg.hidden)
	}

	pub fn set_rows(&self, x: &[f32]) -> Result<(), String> {
		let im = self.im.as_ref().ok_or("no job")?;
		card::write(&self.card, im.w.x, 0, x)
	}

	/// Runs of rows of one entry at the step at `t`: `(first, end, entry)`.
	fn runs(&self, t: f32) -> Result<Vec<(usize, usize, usize)>, String> {
		let im = self.im.as_ref().ok_or("no job")?;
		let mut r: Vec<(usize, usize, usize)> = Vec::new();
		let (a, b) = (im.text, im.text + im.refs);
		for (i, &tag) in im.tags.iter().enumerate() {
			let e = self.entry(if (a..b).contains(&i) { REF_T } else { t }, tag)?;
			match r.last_mut() {
				Some(l) if l.2 == e => l.1 = i + 1,
				_ => r.push((i, i + 1, e)),
			}
		}
		Ok(r)
	}

	/// The rows in place through `blocks` at the step at `t`.
	pub fn blocks(
		&mut self,
		t: f32,
		blocks: std::ops::Range<usize>,
		tap: Option<&Tap>,
	) -> Result<(), String> {
		let runs = self.runs(t)?;
		let im = self.im.as_ref().ok_or("no job")?;
		let (c, s) = (&self.cfg, self.layers.shape);
		let (n, d) = (im.n, s.d);
		let (pp, eps, qe) = (&self.p, c.eps.to_bits(), c.qk_eps.to_bits());
		let e = self.entries();
		// the entry's shift, scale, gate, shift, scale, gate of block l
		let tab =
			|l: usize, ent: usize, j: usize| im.tab.addr + (((l * e + ent) * 6 + j) * d * 4) as u64;
		let w = &im.w;
		let steps = steps_of(|ls, h| {
			let mut ds = Vec::new();
			let at = ls.norms(h);
			let ln = [at, at + (d * 4) as u64];
			let l = h.l;
			let at_l = |ent, j| tab(l, ent, j);
			let mods = Mods {
				p: pp,
				runs: &runs,
				tab: &at_l,
				d,
				eps,
			};
			let gates = |j| -> Vec<(usize, usize, u64)> {
				runs.iter()
					.map(|&(a, b, ent)| (a, b, tab(l, ent, j)))
					.collect()
			};
			if ls.int8(h) {
				for c in (0..n).step_by(w.chunk) {
					let r = w.chunk.min(n - c);
					let x = w.x.addr + (c * d * 4) as u64;
					let hn = w.int8(w.hn, d);
					mods.push8(&mut ds, ln[0], (c, r), [x, 0, hn.0, hn.1]);
					ls.mul8(&mut ds, h, 0, hn, w.y.addr, r);
					let kv = (im.k, im.v);
					let rows = [r, w.rows, w.rows, c, c];
					ds.push(heads(&pp.qkv[2], w, kv, im.cs.addr, ls, h, rows, qe));
				}
				ds.push(attention(&pp.att[1], s.heads, w, (im.k, im.v), n));
				ls.rest8(&mut ds, h, n, w, &gates(5), &|ds, c, r, a| {
					mods.push8(ds, ln[1], (c, r), a)
				});
				return ds;
			}
			qkv_steps(
				&mut ds,
				ls,
				h,
				w,
				(im.k, im.v),
				im.cs.addr,
				&pp.qkv[0],
				qe,
				n,
				tap,
				&|ds, c0, r, x, to| mods.push(ds, 0, ln[0], (c0, r), x, to),
			);
			ds.push(attention(&pp.att[0], s.heads, w, (im.k, im.v), n));
			ls.out(&mut ds, h, n, w, &gates(2), tap);
			ls.mlp(&mut ds, h, n, w, &gates(5), tap, &|ds, c0, r, x, to| {
				mods.push(ds, 3, ln[1], (c0, r), x, to)
			});
			ds
		});
		let slots = im.slots.clone();
		self.layers
			.run(&slots, blocks, &|_| Vec::new(), &steps, &|_| Vec::new())
	}

	/// The velocity of the target's rows at step `i` (at `t`), from the image rows'
	/// latents `img` `[refs + target][patch]`.
	pub fn velocity(&mut self, i: usize, t: f32, img: &[f32]) -> Result<Vec<f32>, String> {
		self.embed(img)?;
		self.blocks(t, 0..self.cfg.layers, None)?;
		self.out(i, t)
	}

	/// `norm_out` and the output head `i` of the target's rows in place.
	pub fn out(&self, i: usize, t: f32) -> Result<Vec<f32>, String> {
		let im = self.im.as_ref().ok_or("no job")?;
		let c = &self.cfg;
		let (d, pd) = (c.hidden, c.patch_dim());
		let r0 = im.text + im.refs;
		let m = im.n - r0;
		let ti = self
			.ts
			.iter()
			.position(|&x| x == t)
			.ok_or("no table of the timestep")?;
		let ss = im.tab.addr + ((c.layers * self.entries() * 6 + ti * 2) * d * 4) as u64;
		let x = im.w.x.addr + (r0 * d * 4) as u64;
		let norm = self.at("norm_out.norm.weight");
		let head = (
			self.at(&format!("pdd_proj_out.{i}.weight")),
			self.at(&format!("pdd_proj_out.{i}.bias")),
		);
		let eps = c.final_eps.to_bits();
		let y = im.w.y.addr;
		let ds = [
			card::rows(&self.p.md[1], &[x, norm, ss, y], &[eps], m),
			lin_b2(&self.p.lin[0], head, [pd, d], y, im.lat.addr, m),
		];
		self.card.record(&ds, 1, true)?.run()?;
		card::read(&self.card, im.lat, 0, m * pd)
	}

	/// Round every matrix' input and result and the residual to bf16 (the gate's float
	/// noise; f16 weights only).
	pub fn round_to_bf16(&mut self) -> Result<(), String> {
		if self.layers.fmt != card::Fmt::F16 {
			return Err("only the checkpoint's own weights can".into());
		}
		(self.layers.bf16, self.refiner.bf16) = (true, true);
		Ok(())
	}

	/// The job is done: its buffers are freed.
	pub fn end(&mut self) {
		self.im = None;
	}
}

/// The tables from the checkpoint's projections, on the card.
fn make_tables(
	card: &Card,
	lin: &[Pipe; 2],
	c: &DitCfg,
	ts: &[f32],
	ck: &Checkpoint,
) -> Result<Vec<f32>, String> {
	let (n, d) = (ts.len(), c.hidden);
	let mut p = Pool::new(card);
	let e = p.put(&sinusoid(ts, c.freq_dim))?;
	let mats = |p: &mut Pool, w: &str, b: &str| -> Result<(Buf, Buf), String> {
		let w = ck.f32(w)?;
		let mut h = vec![0u16; w.len()];
		quant::f32_to_f16_slice(&w, &mut h);
		Ok((p.put(&h)?, p.put(&ck.f32(b)?)?))
	};
	// SiLU(temb)
	let (a, b) = (p.vram(n * c.temb_hidden * 4)?, p.vram(n * c.temb_dim * 4)?);
	let l1 = mats(
		&mut p,
		"time_embedder.linear_1.weight",
		"time_embedder.linear_1.bias",
	)?;
	let l2 = mats(
		&mut p,
		"time_embedder.linear_2.weight",
		"time_embedder.linear_2.bias",
	)?;
	let ds = [
		lin_b(&lin[1], l1, [c.temb_hidden, c.freq_dim], e.addr, a.addr, n),
		lin_b(&lin[1], l2, [c.temb_dim, c.temb_hidden], a.addr, b.addr, n),
	];
	card.record(&ds, 1, true)?.run()?;
	let mut t = Vec::with_capacity(table_len(c, n));
	let rows = MODALITIES * 6 * d;
	let y = p.vram(n * rows * 4)?;
	for l in 0..c.layers {
		let mut q = Pool::new(card);
		let pre = format!("transformer_blocks.{l}.adaln_proj.linear.");
		let w = mats(&mut q, &format!("{pre}weight"), &format!("{pre}bias"))?;
		let ds = [lin_b(&lin[0], w, [rows, c.temb_dim], b.addr, y.addr, n)];
		card.record(&ds, 1, true)?.run()?;
		t.extend(card::read(card, y, 0, n * rows)?);
	}
	let w = mats(&mut p, "norm_out.linear.weight", "norm_out.linear.bias")?;
	let ds = [lin_b(&lin[0], w, [2 * d, c.temb_dim], b.addr, y.addr, n)];
	card.record(&ds, 1, true)?.run()?;
	t.extend(card::read(card, y, 0, n * 2 * d)?);
	Ok(t)
}

/// f32 values of the tables of `n` timesteps: the blocks', then `norm_out`'s.
fn table_len(c: &DitCfg, n: usize) -> usize {
	c.layers * n * MODALITIES * 6 * c.hidden + n * 2 * c.hidden
}

fn read_tables(p: &Path, c: &DitCfg, ts: &[f32]) -> Result<Vec<f32>, String> {
	let f = Checkpoint::open_file(p)?;
	if f.f32("ts")? != ts {
		return Err(format!("{}: tables of other timesteps", p.display()));
	}
	let t = f.f32("tables")?;
	if t.len() != table_len(c, ts.len()) {
		return Err(format!("{}: tables of another model", p.display()));
	}
	Ok(t)
}

/// The modulated norm of rows by the entries of their runs.
struct Mods<'a, 'r> {
	p: &'a Pipes,
	runs: &'r [(usize, usize, usize)],
	/// the address of part `j` of an entry
	tab: &'r dyn Fn(usize, usize) -> u64,
	d: usize,
	eps: u32,
}

impl<'a> Mods<'a, '_> {
	/// Rows `c0 .. c0 + r` from `x` normed by `ln` and modulated by part `j` (shift, then
	/// scale) to `to`.
	fn push(
		&self,
		ds: &mut Vec<Disp<'a>>,
		j: usize,
		ln: u64,
		(c0, r): (usize, usize),
		x: u64,
		to: u64,
	) {
		let d = self.d;
		for &(a, b, ent) in self.runs {
			let (a, b) = (a.max(c0), b.min(c0 + r));
			if a < b {
				let o = (a - c0) as u64;
				let push = [
					x + o * (d * 4) as u64,
					ln,
					(self.tab)(ent, j),
					to + o * (d * 2) as u64,
				];
				ds.push(card::rows(&self.p.md[0], &push, &[self.eps], b - a));
			}
		}
	}

	/// Rows `c0 .. c0 + r` of the residual at `x` normed by `ln` and modulated to int8 at `o`, their
	/// scales at `ts`: before the attention, or with its result `y` before the MLP, added times
	/// its gates first.
	fn push8(
		&self,
		ds: &mut Vec<Disp<'a>>,
		ln: u64,
		(c0, r): (usize, usize),
		[x, y, o, ts]: [u64; 4],
	) {
		let d = self.d;
		let mlp = y > 0;
		let (pipe, j) = (&self.p.md8[mlp as usize], if mlp { 3 } else { 0 });
		for &(a, b, ent) in self.runs {
			let (a, b) = (a.max(c0), b.min(c0 + r));
			if a < b {
				let at = (a - c0) as u64;
				let row = at * d as u64;
				let gate = if mlp { (self.tab)(ent, 2) } else { 0 };
				let tab = (self.tab)(ent, j);
				let a8 = [
					x + row * 4,
					tab,
					o + row,
					ts + at * 4,
					y + row * 2,
					gate,
					ln,
				];
				ds.push(card::rows(pipe, &a8, &[self.eps], b - a));
			}
		}
	}
}

/// (gives a closure this type)
fn steps_of<'a, T: Fn(&'a Layers, Here) -> Vec<Disp<'a>>>(f: T) -> T {
	f
}

/// A block's steps up to its attention: the norm by `norm` (`(dispatches, first row,
/// rows, from, to)`), the fused product, queries / keys / values with their norms and
/// rotation by `qkv`.
#[allow(clippy::too_many_arguments)]
fn qkv_steps<'a>(
	ds: &mut Vec<Disp<'a>>,
	ls: &'a Layers,
	h: Here,
	w: &Work,
	(k, v): (Buf, Buf),
	cs: u64,
	qkv: &'a Pipe,
	qe: u32,
	n: usize,
	tap: Option<&Tap>,
	norm: &dyn Fn(&mut Vec<Disp<'a>>, usize, usize, u64, u64),
) {
	let s = ls.shape;
	for c in (0..n).step_by(w.chunk) {
		let r = w.chunk.min(n - c);
		let x = w.x.addr + (c * s.d * 4) as u64;
		norm(ds, c, r, x, w.hn.addr);
		ls.mul(ds, h, 0, w.hn.addr, w.y.addr, r, tap.map(|t| (t, None)));
		let rows = [r, w.rows, w.rows, c, c];
		ds.push(heads(qkv, w, (k, v), cs, ls, h, rows, qe));
	}
}

/// The product `w.y` of a chunk to its rows of queries, keys and values: `rows` the chunk's, the
/// strides of queries and of keys, its first row there, its first position.
#[allow(clippy::too_many_arguments)]
fn heads<'a>(
	pipe: &'a Pipe,
	w: &Work,
	(k, v): (Buf, Buf),
	cs: u64,
	ls: &Layers,
	h: Here,
	rows: [usize; 5],
	qe: u32,
) -> Disp<'a> {
	let s = &ls.shape;
	let nw = ls.norms(h) + (2 * s.d * 4) as u64;
	let a = [w.y.addr, nw, cs, w.q.addr, k.addr, v.addr];
	let n: Vec<u32> = rows.iter().map(|&v| v as u32).chain([qe]).collect();
	Disp {
		pipe,
		bufs: vec![],
		push: card::push(&a, &n),
		grid: [s.heads as u32, card::up(rows[0], TILE) as u32, 1],
		args: None,
	}
}

fn attention<'a>(
	att: &'a card::Att,
	heads: usize,
	w: &Work,
	(k, v): (Buf, Buf),
	n: usize,
) -> Disp<'a> {
	let kv = |m| (k.addr, v.addr, w.rows, m);
	card::attention(
		att,
		heads,
		(w.q.addr, w.rows),
		[0, n],
		kv(n),
		kv(0),
		w.a.addr,
		false,
	)
}

/// `lin.glsl` with a bias: weights and bias in buffers.
fn lin_b<'a>(
	pipe: &'a Pipe,
	(w, b): (Buf, Buf),
	m: [usize; 2],
	x: u64,
	y: u64,
	n: usize,
) -> Disp<'a> {
	lin_b2(pipe, (w.addr, b.addr), m, x, y, n)
}

/// `lin.glsl` with a bias at addresses.
fn lin_b2<'a>(
	pipe: &'a Pipe,
	(w, b): (u64, u64),
	[r, k]: [usize; 2],
	x: u64,
	y: u64,
	n: usize,
) -> Disp<'a> {
	let mut push = card::push(&[w, x, y], &[r as u32, k as u32]);
	push.extend(card::push(&[b], &[]));
	Disp {
		pipe,
		bufs: vec![],
		push,
		grid: [r.div_ceil(256) as u32, n as u32, 1],
		args: None,
	}
}

/// The small tensors in RAM: matrices f16, vectors f32.
fn rest(card: &Card, ck: &Checkpoint, cfg: &DitCfg) -> Result<Rest, String> {
	let mut names: Vec<String> = [
		"context_embedder.weight",
		"context_embedder.bias",
		"proj_in.weight",
		"proj_in.bias",
		"token_refiner.final_norm.weight",
		"norm_out.norm.weight",
	]
	.map(String::from)
	.to_vec();
	for i in 0..cfg.pdd_heads {
		names.push(format!("pdd_proj_out.{i}.weight"));
		names.push(format!("pdd_proj_out.{i}.bias"));
	}
	let mut at = Vec::new();
	let mut data: Vec<u8> = Vec::new();
	for n in names {
		data.resize(data.len().next_multiple_of(256), 0);
		at.push((n.clone(), data.len() as u64));
		let v = ck.f32(&n)?;
		if ck.shape(&n)?.len() == 1 {
			data.extend(card::bytes(&v));
		} else {
			let mut h = vec![0u16; v.len()];
			quant::f32_to_f16_slice(&v, &mut h);
			data.extend(card::bytes(&h));
		}
	}
	let mut pages = Pages::new(data.len())?;
	pages.bytes_mut()[..data.len()].copy_from_slice(&data);
	let buf = card.import(pages.ptr(), pages.bytes().len() as u64)?;
	Ok(Rest { pages, buf, at })
}

impl Drop for CardDit {
	fn drop(&mut self) {
		self.end();
		self.card.free(self.rest.buf);
		self.card.free(self.tables.1);
		let p = &self.p;
		for p in
			p.md.iter()
				.chain(&p.md8)
				.chain(&p.rms)
				.chain(&p.qkv)
				.chain(&p.lin)
				.chain(p.att.iter().flat_map(|a| a.pipes()))
		{
			self.card.drop_pipe(*p);
		}
	}
}
