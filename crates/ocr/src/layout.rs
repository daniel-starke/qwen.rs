//! PP-DocLayoutV3 on the card: the regions of a page, what each one is, and in which order they are read.
//!
//! The page comes as 800 x 800 pixels. A convolutional network (HGNetV2-L) makes maps of 100, 50 and 25 pixels
//! a side of it, an encoder mixes these, and a decoder moves 300 queries, which start from the most promising
//! pixels, to the regions. A convolution is a matrix over the pixels it sees (`lay_col.glsl`, then the
//! tower's product); its batch norm is part of the matrix. The maps are f16, the decoder is f32.

use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;

use cardbuild::st::Checkpoint;
use offload::card::{Buf, Card, Disp, Mem};
use quant::ltime::span;

use crate::card::{push, Act, Kernel, Kernels, Pool, Read, Then, NARROW};
use crate::regions::{is_checkpoint, Found, SIDE, SURE};
use crate::weights::{InVram, Stored};

/// Classes, queries, width of the encoder and the decoder, layers of the decoder.
pub const CLASSES: usize = 25;
const QUERIES: usize = 300;
const D: usize = 256;
const LAYERS: usize = 6;
/// Sides of the encoder's maps, and all of their pixels.
const SIDES: [usize; 3] = [100, 50, 25];
const PIXELS: usize = 100 * 100 + 50 * 50 + 25 * 25;
/// The backbone's stages: width of the input, of the layers and of the result, blocks, and whether the
/// layers are a matrix and a convolution of 5 x 5 of each channel.
const STAGES: [(usize, usize, usize, usize, bool); 4] = [
	(48, 48, 128, 1, false),
	(128, 96, 512, 1, false),
	(512, 192, 1024, 3, true),
	(1024, 384, 2048, 1, true),
];
/// Convolutions of a block.
const DEPTH: usize = 6;
/// Pages whose queries go through the decoder together: its steps are small, and as fast for all of them as for
/// one.
pub const TOGETHER: usize = 7;
/// Bytes of VRAM for the maps and the rows of a page, and then for the decoders' rows of all pages.
const ROOM: usize = 450 << 20;
/// Bytes that the decoder needs of a page's first half: the features, the memory and the masks.
const KEPT: [usize; 3] = [
	PIXELS.next_multiple_of(128) * D * 4,
	PIXELS.next_multiple_of(128) * D * 2,
	(200usize * 200).next_multiple_of(128) * 64 * 2,
];

fn up(n: usize) -> usize {
	n.next_multiple_of(64)
}

/// The tensors of the checkpoint as the kernels want them.
struct Made<'a> {
	ck: &'a Checkpoint,
	all: Vec<(String, Vec<usize>, Vec<f32>, bool)>,
}

/// Names of a convolution and of its batch norm.
#[derive(Clone, Copy)]
enum Parts {
	Long,
	Short,
	Numbers,
}

impl Made<'_> {
	/// A convolution's weights `[out][in][t][t]` and bias with its batch norm in them.
	fn fused(&self, name: &str, parts: Parts) -> Result<(Vec<f32>, Vec<f32>, [usize; 3]), String> {
		let (conv, norm) = match parts {
			Parts::Long => ("convolution", "normalization"),
			Parts::Short => ("conv", "norm"),
			Parts::Numbers => ("0", "1"),
		};
		let n = format!("{name}.{conv}.weight");
		let &[co, ci, t, _] = self.ck.shape(&n)? else {
			return Err(format!("{n}: no convolution"));
		};
		let mut w = self.ck.vec(&n, co * ci * t * t)?;
		let of = |s: &str| self.ck.vec(&format!("{name}.{norm}.{s}"), co);
		let (g, b, mean, var) = (
			of("weight")?,
			of("bias")?,
			of("running_mean")?,
			of("running_var")?,
		);
		let mut bias = Vec::with_capacity(co);
		for (r, row) in w.chunks_exact_mut(ci * t * t).enumerate() {
			let s = g[r] / (var[r] + 1e-5).sqrt();
			row.iter_mut().for_each(|w| *w *= s);
			bias.push(b[r] - mean[r] * s);
		}
		Ok((w, bias, [co, ci, t]))
	}

	/// As a matrix `[out][t t in]`, rows and columns filled up.
	fn matrix(&mut self, to: &str, w: &[f32], bias: Vec<f32>, [co, ci, t]: [usize; 3]) {
		// (the kernels read four channels at once: a pixel's colors get a fourth)
		let c = ci.next_multiple_of(4);
		let (rows, k) = (up(co), up(t * t * c));
		let mut m = vec![0f32; rows * k];
		for (row, w) in m.chunks_exact_mut(k).zip(w.chunks_exact(ci * t * t)) {
			for (i, &w) in w.iter().enumerate() {
				row[i % (t * t) * c + i / (t * t)] = w;
			}
		}
		let mut b = bias;
		b.resize(rows, 0.0);
		self.all.push((format!("{to}.bias"), vec![rows], b, false));
		self.all.push((to.into(), vec![rows, k], m, true));
	}

	fn conv(&mut self, name: &str, parts: Parts) -> Result<(), String> {
		let (w, b, shape) = self.fused(name, parts)?;
		self.matrix(name, &w, b, shape);
		Ok(())
	}

	/// A convolution of each channel by itself: `[t t][channels]`.
	fn depthwise(&mut self, name: &str) -> Result<(), String> {
		let (w, b, [c, _, t]) = self.fused(name, Parts::Long)?;
		let n = t * t;
		let turned = (0..n * c).map(|i| w[i % c * n + i / c]).collect();
		self.all.push((format!("{name}.bias"), vec![c], b, false));
		self.all.push((name.into(), vec![n, c], turned, false));
		Ok(())
	}

	/// A matrix and its bias as they are.
	fn dense(&mut self, name: &str) -> Result<(), String> {
		let n = format!("{name}.weight");
		let &[r, k] = self.ck.shape(&n)? else {
			return Err(format!("{n}: no matrix"));
		};
		let (w, b) = (
			self.ck.vec(&n, r * k)?,
			self.ck.vec(&format!("{name}.bias"), r)?,
		);
		self.all.push((format!("{name}.bias"), vec![r], b, false));
		self.all.push((name.into(), vec![r, k], w, false));
		Ok(())
	}

	/// The same for the product over all pixels.
	fn wide(&mut self, name: &str) -> Result<(), String> {
		let w = self.ck.vec(&format!("{name}.weight"), D * D)?;
		let b = self.ck.vec(&format!("{name}.bias"), D)?;
		self.matrix(name, &w, b, [D, D, 1]);
		Ok(())
	}

	/// A layer norm: the weight, then the bias.
	fn norm(&mut self, name: &str) -> Result<(), String> {
		let mut w = self.ck.vec(&format!("{name}.weight"), D)?;
		w.extend(self.ck.vec(&format!("{name}.bias"), D)?);
		self.all.push((name.into(), vec![2, D], w, false));
		Ok(())
	}
}

/// The checkpoint in RAM.
pub fn read(dir: &Path) -> Result<Stored, String> {
	let _s = span(|| "ocr: layout checkpoint".into());
	if !is_checkpoint(dir) {
		return Err(format!(
			"{}: not a PP-DocLayoutV3 checkpoint",
			dir.display()
		));
	}
	let ck = Checkpoint::open_dir(dir)?;
	let mut m = Made {
		ck: &ck,
		all: Vec::new(),
	};
	use Parts::*;
	for s in ["stem1", "stem2a", "stem2b", "stem3", "stem4"] {
		m.conv(&format!("model.backbone.model.embedder.{s}"), Long)?;
	}
	for (i, (_, _, _, blocks, light)) in STAGES.into_iter().enumerate() {
		let stage = format!("model.backbone.model.encoder.stages.{i}");
		if i > 0 {
			m.depthwise(&format!("{stage}.downsample"))?;
		}
		for b in 0..blocks {
			for l in 0..DEPTH {
				let n = format!("{stage}.blocks.{b}.layers.{l}");
				match light {
					false => m.conv(&n, Long)?,
					true => {
						m.conv(&format!("{n}.conv1"), Long)?;
						m.depthwise(&format!("{n}.conv2"))?;
					}
				}
			}
			for a in 0..2 {
				m.conv(&format!("{stage}.blocks.{b}.aggregation.{a}"), Long)?;
			}
		}
	}
	for i in 0..3 {
		m.conv(&format!("model.encoder_input_proj.{i}"), Numbers)?;
		m.conv(&format!("model.decoder_input_proj.{i}"), Numbers)?;
	}
	for i in 0..2 {
		m.conv(&format!("model.encoder.lateral_convs.{i}"), Short)?;
		m.conv(&format!("model.encoder.downsample_convs.{i}"), Short)?;
		for b in ["fpn", "pan"] {
			let n = format!("model.encoder.{b}_blocks.{i}");
			m.conv(&format!("{n}.conv1"), Short)?;
			m.conv(&format!("{n}.conv2"), Short)?;
			for j in 0..3 {
				// (the branch of single pixels is the middle of the other one)
				let n = format!("{n}.bottlenecks.{j}");
				let (mut w, mut bias, shape) = m.fused(&format!("{n}.conv1"), Short)?;
				let (one, more, _) = m.fused(&format!("{n}.conv2"), Short)?;
				(one.iter().enumerate()).for_each(|(i, v)| w[i * 9 + 4] += v);
				(bias.iter_mut().zip(more)).for_each(|(b, m)| *b += m);
				m.matrix(&n, &w, bias, shape);
			}
		}
	}
	let mask = "model.encoder.mask_feature_head";
	for n in ["0.layers.0", "1.layers.0", "2.layers.0", "2.layers.2"] {
		m.conv(&format!("{mask}.scale_heads.{n}"), Long)?;
	}
	m.conv(&format!("{mask}.output_conv"), Long)?;
	m.conv("model.encoder.encoder_mask_lateral", Long)?;
	m.conv("model.encoder.encoder_mask_output.base_conv", Long)?;
	let n = "model.encoder.encoder_mask_output.conv";
	let (w, b) = (
		ck.vec(&format!("{n}.weight"), 32 * 64)?,
		ck.vec(&format!("{n}.bias"), 32)?,
	);
	m.matrix(n, &w, b, [32, 64, 1]);
	let mut layers = vec!["model.encoder.encoder.0.layers.0".to_string()];
	layers.extend((0..LAYERS).map(|l| format!("model.decoder.layers.{l}")));
	for (i, l) in layers.iter().enumerate() {
		for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
			m.dense(&format!("{l}.self_attn.{p}"))?;
		}
		m.dense(&format!("{l}.fc1"))?;
		m.dense(&format!("{l}.fc2"))?;
		m.norm(&format!("{l}.self_attn_layer_norm"))?;
		m.norm(&format!("{l}.final_layer_norm"))?;
		if i > 0 {
			for p in ["sampling_offsets", "attention_weights", "output_proj"] {
				m.dense(&format!("{l}.encoder_attn.{p}"))?;
			}
			m.wide(&format!("{l}.encoder_attn.value_proj"))?;
			m.norm(&format!("{l}.encoder_attn_layer_norm"))?;
		}
	}
	m.wide("model.enc_output.0")?;
	for n in ["enc_score_head", "decoder_global_pointer.dense"] {
		m.dense(&format!("model.{n}"))?;
	}
	m.dense(&format!("model.decoder_order_head.{}", LAYERS - 1))?;
	for i in 0..3 {
		m.dense(&format!("model.enc_bbox_head.layers.{i}"))?;
		m.dense(&format!("model.mask_query_head.layers.{i}"))?;
	}
	for i in 0..2 {
		m.dense(&format!("model.decoder.query_pos_head.layers.{i}"))?;
	}
	m.norm("model.enc_output.1")?;
	m.norm("model.decoder_norm")?;
	m.all.push((
		"sines".into(),
		vec![SIDES[2] * SIDES[2], D],
		sines(SIDES[2]),
		false,
	));
	Stored::new(m.all)
}

/// The places of a map of `side` x `side` pixels: sines and cosines of the row, then of the column.
fn sines(side: usize) -> Vec<f32> {
	let n = D / 4;
	let of = |p: usize, i: usize| {
		let v = if i < 2 * n { p / side } else { p % side };
		let a = v as f64 / 10000f64.powf((i % n) as f64 / n as f64);
		if (i / n).is_multiple_of(2) {
			a.sin() as f32
		} else {
			a.cos() as f32
		}
	};
	(0..side * side)
		.flat_map(|p| (0..D).map(move |i| of(p, i)))
		.collect()
}

/// A map in VRAM: `[h w][stride]` f16, of which `c` channels count. Whoever reads it applies `act` first.
#[derive(Clone, Copy)]
struct Map {
	at: u64,
	h: usize,
	w: usize,
	c: usize,
	stride: usize,
	act: Act,
}

impl Map {
	fn pixels(&self) -> usize {
		self.h * self.w
	}
}

/// A dispatch before its kernel is made.
struct Step {
	kernel: Kernel,
	push: Vec<u32>,
	grid: [usize; 3],
}

/// The steps of the model for a page, and the places of what they make.
struct Net<'a> {
	v: &'a InVram,
	steps: Vec<Vec<Step>>,
	/// where the next map goes, and the rows of the convolutions, which one after the other share
	next: u64,
	end: u64,
	rows: u64,
}

/// `n` groups over two dimensions.
fn grid(n: usize) -> [usize; 3] {
	[n.min(32768), n.div_ceil(32768), 1]
}

impl Net<'_> {
	fn take(&mut self, bytes: usize) -> Result<u64, String> {
		let at = self.next;
		self.next += bytes.next_multiple_of(256) as u64;
		match self.next > self.end {
			true => Err("layout: the maps take more than their room".into()),
			false => Ok(at),
		}
	}

	/// Room for `n` rows of `k` f32 values.
	fn floats(&mut self, n: usize, k: usize) -> Result<u64, String> {
		// (a product writes whole tiles of 128 rows)
		self.take(n.next_multiple_of(128) * k * 4)
	}

	fn map(&mut self, h: usize, w: usize, c: usize, act: Act) -> Result<Map, String> {
		let at = self.take((h * w).next_multiple_of(128) * up(c) * 2)?;
		Ok(Map {
			at,
			h,
			w,
			c,
			stride: up(c),
			act,
		})
	}

	fn step(&mut self, all: Vec<Step>) {
		self.steps.push(all);
	}

	/// The convolution `name` with `t` x `t` pixels over the maps `from`, side by side, each read as it says;
	/// `pad` pixels are before the first one. The result has `size` pixels and is activated by `act`.
	#[allow(clippy::too_many_arguments)]
	fn conv(
		&mut self,
		name: &str,
		from: &[(Map, Read)],
		[t, stride, pad]: [usize; 3],
		size: usize,
		co: usize,
		act: Act,
	) -> Result<Map, String> {
		let to = self.map(size, size, co, act)?;
		self.product(name, from, [t, stride, pad], size, up(co), Then::F16, to.at)?;
		Ok(to)
	}

	#[allow(clippy::too_many_arguments)]
	fn product(
		&mut self,
		name: &str,
		from: &[(Map, Read)],
		[t, stride, pad]: [usize; 3],
		size: usize,
		rows: usize,
		then: Then,
		to: u64,
	) -> Result<(), String> {
		let all: usize = from.iter().map(|m| m.0.c).sum();
		let (n, k) = (size * size, up(t * t * all));
		if n.next_multiple_of(128) * k * 2 > ROWS {
			return Err(format!("layout: {name} has too many rows"));
		}
		let mut at = 0;
		let mut cols = Vec::new();
		for (i, (m, read)) in from.iter().enumerate() {
			let last = (i + 1 == from.len()) as usize;
			let num = [
				size, size, m.h, m.w, m.c, m.stride, at, all, k, stride, pad, last,
			];
			cols.push(Step {
				kernel: Kernel::Col(t, m.act, *read),
				push: push(&[m.at, self.rows], &num),
				grid: grid(n),
			});
			at += m.c;
		}
		self.step(cols);
		let a = [
			self.v.at(name, &[rows, k])?,
			self.v.at(&format!("{name}.bias"), &[rows])?,
			self.rows,
			to,
		];
		let [br, bt, zp] = NARROW;
		self.step(vec![Step {
			kernel: Kernel::Mul(k, then, NARROW),
			push: push(&a, &[rows, n]),
			grid: [zp, rows.div_ceil(64 * br), n.div_ceil(16 * bt * zp)],
		}]);
		Ok(())
	}

	fn depthwise(
		&mut self,
		name: &str,
		m: Map,
		[t, stride]: [usize; 2],
		act: Act,
	) -> Result<Map, String> {
		let to = self.map(m.h.div_ceil(stride), m.w.div_ceil(stride), m.c, act)?;
		let a = [
			m.at,
			self.v.at(name, &[t * t, m.c])?,
			self.v.at(&format!("{name}.bias"), &[m.c])?,
			to.at,
		];
		self.step(vec![Step {
			kernel: Kernel::Dw(t, m.act),
			push: push(&a, &[to.h, to.w, m.h, m.w, m.c, stride]),
			grid: grid(to.pixels()),
		}]);
		Ok(to)
	}

	/// `a + b`, `b` half as large with `twice`.
	fn sum(&mut self, a: Option<Map>, b: Map, twice: bool) -> Result<Map, String> {
		let f = 1 + twice as usize;
		let to = self.map(b.h * f, b.w * f, b.c, Act::None)?;
		let act = a.map_or(Act::None, |a| a.act);
		let p = push(
			&[a.map_or(0, |a| a.at), b.at, to.at],
			&[to.h, to.w, to.stride],
		);
		self.step(vec![Step {
			kernel: Kernel::Sum(act, b.act, twice),
			push: p,
			grid: grid(to.pixels()),
		}]);
		Ok(to)
	}

	/// The dense layer `name` over `n` rows `x`, to which `p` is added first.
	fn dense_step(
		&self,
		name: &str,
		(x, p, y): (u64, u64, u64),
		n: usize,
		[r, k]: [usize; 2],
		act: Act,
	) -> Result<Step, String> {
		let a = [
			x,
			p,
			self.v.at(name, &[r, k])?,
			self.v.at(&format!("{name}.bias"), &[r])?,
			y,
		];
		Ok(Step {
			kernel: Kernel::Dense(k, r, act),
			push: push(&a, &[n]),
			grid: grid(n.div_ceil(8)),
		})
	}

	fn dense(
		&mut self,
		name: &str,
		x: u64,
		n: usize,
		shape: [usize; 2],
		act: Act,
	) -> Result<u64, String> {
		let y = self.floats(n, shape[0])?;
		let s = self.dense_step(name, (x, 0, y), n, shape, act)?;
		self.step(vec![s]);
		Ok(y)
	}

	/// The dense layers `name.0`, `name.1`, ... of these widths, with ReLU between them.
	fn head(&mut self, name: &str, x: u64, n: usize, widths: &[usize]) -> Result<u64, String> {
		let mut x = x;
		for (i, w) in widths.windows(2).enumerate() {
			let last = i + 2 == widths.len();
			let act = if last { Act::None } else { Act::Relu };
			x = self.dense(&format!("{name}.{i}"), x, n, [w[1], w[0]], act)?;
		}
		Ok(x)
	}

	/// The layer norm `name` of `x + r`.
	fn norm(&mut self, name: &str, x: u64, r: u64, n: usize) -> Result<u64, String> {
		let y = self.floats(n, D)?;
		let a = [x, r, self.v.at(name, &[2, D])?, y];
		self.step(vec![Step {
			kernel: Kernel::Ln,
			push: push(&a, &[n]),
			grid: grid(n),
		}]);
		Ok(y)
	}

	/// The attention of layer `l` of the `n` rows `x` to each other, with `p` added to queries and keys,
	/// and the norm behind it.
	fn attention(&mut self, l: &str, x: u64, p: u64, n: usize) -> Result<u64, String> {
		let mut qkv = [0; 3];
		let mut s = Vec::new();
		for (i, part) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
			qkv[i] = self.floats(n, D)?;
			let of = (x, if i < 2 { p } else { 0 }, qkv[i]);
			let name = format!("{l}.self_attn.{part}");
			s.push(self.dense_step(&name, of, n, [D, D], Act::None)?);
		}
		self.step(s);
		let o = self.floats(n, D)?;
		self.step(vec![Step {
			kernel: Kernel::LayAtt,
			push: push(&[qkv[0], qkv[1], qkv[2], o], &[n]),
			grid: [8, n, 1],
		}]);
		let o = self.dense(&format!("{l}.self_attn.out_proj"), o, n, [D, D], Act::None)?;
		self.norm(&format!("{l}.self_attn_layer_norm"), o, x, n)
	}

	/// The two dense layers of layer `l`, and the norm behind them.
	fn mlp(&mut self, l: &str, x: u64, n: usize, act: Act) -> Result<u64, String> {
		let y = self.dense(&format!("{l}.fc1"), x, n, [1024, D], act)?;
		let y = self.dense(&format!("{l}.fc2"), y, n, [D, 1024], Act::None)?;
		self.norm(&format!("{l}.final_layer_norm"), y, x, n)
	}

	/// A block of the encoder over two maps of the same size.
	fn mix(&mut self, name: &str, from: [(Map, Read); 2], size: usize) -> Result<Map, String> {
		let one = [1, 1, 0];
		let mut a = self.conv(&format!("{name}.conv1"), &from, one, size, D, Act::Silu)?;
		for j in 0..3 {
			let n = format!("{name}.bottlenecks.{j}");
			a = self.conv(&n, &[(a, Read::Same)], [3, 1, 1], size, D, Act::Silu)?;
		}
		let b = self.conv(&format!("{name}.conv2"), &from, one, size, D, Act::Silu)?;
		self.sum(Some(a), b, false)
	}

	/// The backbone: the results of its stages.
	fn backbone(&mut self, page: Map) -> Result<Vec<Map>, String> {
		use Read::*;
		let relu = Act::Relu;
		let stem = |s: &str| format!("model.backbone.model.embedder.{s}");
		let x = self.conv(&stem("stem1"), &[(page, Same)], [3, 2, 1], 400, 32, relu)?;
		// (the pixels behind the last ones are 0)
		let y = self.conv(&stem("stem2a"), &[(x, Same)], [2, 1, 0], 400, 16, relu)?;
		let y = self.conv(&stem("stem2b"), &[(y, Same)], [2, 1, 0], 400, 32, relu)?;
		let x = self.pooled(&stem("stem3"), x, y)?;
		let mut x = self.conv(&stem("stem4"), &[(x, Same)], [1, 1, 0], 200, 48, relu)?;
		let mut out = Vec::new();
		for (i, (_, mid, wide, blocks, light)) in STAGES.into_iter().enumerate() {
			let stage = format!("model.backbone.model.encoder.stages.{i}");
			if i > 0 {
				x = self.depthwise(&format!("{stage}.downsample"), x, [3, 2], Act::None)?;
			}
			let size = x.h;
			for b in 0..blocks {
				let mut all = vec![(x, Same)];
				for l in 0..DEPTH {
					let n = format!("{stage}.blocks.{b}.layers.{l}");
					let from = [all[l]];
					let y = match light {
						false => self.conv(&n, &from, [3, 1, 1], size, mid, relu)?,
						true => {
							let n1 = format!("{n}.conv1");
							let y = self.conv(&n1, &from, [1, 1, 0], size, mid, Act::None)?;
							self.depthwise(&format!("{n}.conv2"), y, [5, 1], relu)?
						}
					};
					all.push((y, Same));
				}
				let n = |a: usize| format!("{stage}.blocks.{b}.aggregation.{a}");
				let y = self.conv(&n(0), &all, [1, 1, 0], size, wide / 2, relu)?;
				let y = self.conv(&n(1), &[(y, Same)], [1, 1, 0], size, wide, relu)?;
				x = match b {
					0 => y,
					_ => self.sum(Some(x), y, false)?,
				};
			}
			out.push(x);
		}
		Ok(out)
	}

	/// The stem's third convolution, over the largest of 2 x 2 pixels of `x` beside `y`.
	fn pooled(&mut self, name: &str, x: Map, y: Map) -> Result<Map, String> {
		let from = [(x, Read::Pool), (y, Read::Same)];
		self.conv(name, &from, [3, 2, 1], 200, 32, Act::Relu)
	}
}

/// Where the host finds what it needs, f32: the scores `[PIXELS][CLASSES]` of all pixels, and of the queries
/// the logits, the boxes, and the chances `[QUERIES][QUERIES]` that one comes before another.
struct Back {
	scores: u64,
	logits: u64,
	boxes: u64,
	before: u64,
}

impl Back {
	/// Where its parts end, each on a whole line: the kernels write vectors.
	const ENDS: [usize; 4] = {
		let q = QUERIES;
		let n = [PIXELS * CLASSES, q * CLASSES, q * 4, q * q];
		let (mut ends, mut at, mut i) = ([0; 4], 0, 0);
		while i < 4 {
			at += (n[i] * 4).next_multiple_of(256);
			ends[i] = at;
			i += 1;
		}
		ends
	};
	const BYTES: usize = Back::ENDS[3];

	fn at(back: u64) -> Back {
		let [logits, boxes, before, _] = Back::ENDS.map(|e| back + e as u64);
		Back {
			scores: back,
			logits,
			boxes,
			before,
		}
	}
}

/// What the first half of the steps makes for the second one.
struct Places {
	/// the pixels of the encoder's maps `[PIXELS][D]` f16, one map after the other
	memory: Map,
	/// what the queries take of the best ones, f32
	features: u64,
	/// for checks: maps on the way
	maps: Vec<(&'static str, Map)>,
	/// `[200 200]` pixels
	masks: Map,
}

/// The model on the card.
pub struct Layout {
	card: Card,
	k: Kernels,
	v: InVram,
}

/// For checks: what a page's steps have made, by name: rows, their width, values.
pub type Seen = RefCell<Vec<(String, Vec<f32>)>>;

impl Layout {
	pub fn new(card: &Card, w: &Stored) -> Result<Layout, String> {
		let _s = span(|| "ocr: layout model".into());
		let v = InVram::new(card, w)?;
		// (the steps of an empty page say which kernels there are)
		let mut n = Net {
			v: &v,
			steps: Vec::new(),
			next: 0,
			end: u64::MAX,
			rows: 0,
		};
		let to = Back::at(0);
		let p = first(&mut n, 0, 0, &to)?;
		second(&mut n, &p, 0, &to)?;
		let mut all: Vec<Kernel> = Vec::new();
		let mut seen = HashSet::new();
		for s in n.steps.iter().flatten() {
			if seen.insert(s.kernel) {
				all.push(s.kernel);
			}
		}
		let k = Kernels::new(card, &all)?;
		Ok(Layout {
			card: card.clone(),
			k,
			v,
		})
	}

	/// The regions of each of `pages`, which have [`SIDE`] x [`SIDE`] pixels, `[..][3]` bytes, that are at least
	/// `least` sure.
	pub fn find(
		&self,
		pages: &[&[u8]],
		least: f32,
		seen: Option<&Seen>,
	) -> Result<Vec<Vec<Found>>, String> {
		let _s = span(|| format!("ocr: layout, {} pages", pages.len()));
		if pages.iter().any(|p| p.len() != SIDE * SIDE * 3) {
			return Err("layout: a page of another size".into());
		}
		let mut pool = Pool::new(&self.card);
		let kept: usize = KEPT.iter().sum();
		let most = pages.len().min(TOGETHER);
		let room = pool.get(ROOM + most * kept, Mem::Vram)?;
		let host = pool.get(SIDE * SIDE * 4 * 2, Mem::HostWc)?;
		let rows = pool.get((PIXELS + most * QUERIES) * 4, Mem::Bar)?;
		let from = rows.slice::<u32>(PIXELS + most * QUERIES);
		let inner = inner();
		(0..PIXELS).for_each(|i| from[i] = if inner(i) { i as u32 } else { u32::MAX });
		let back = pool.get(most * Back::BYTES, Mem::HostCached)?;
		let mut n = Net {
			v: &self.v,
			steps: Vec::new(),
			next: room.addr,
			end: room.addr + ROOM as u64,
			rows: 0,
		};
		n.rows = n.take(ROWS)?;
		let p = first(&mut n, host.addr, rows.addr, &Back::at(back.addr))?;
		let looks = std::mem::take(&mut n.steps);
		// the decoders' rows go where the maps have been
		n.next = room.addr;
		let mut decides = Vec::with_capacity(most);
		let mut keep = Vec::with_capacity(most);
		for i in 0..most {
			let at = (ROOM + i * kept) as u64;
			let parts = [0, KEPT[0], KEPT[0] + KEPT[1]].map(|o| at + o as u64);
			let [features, memory, masks] = parts.map(|o| room.addr + o);
			let of = [p.features, p.memory.at, p.masks.at].map(|a| a - room.addr);
			let copy = (0..3).map(|k| (of[k], parts[k], KEPT[k] as u64));
			keep.push(copy.collect::<Vec<_>>());
			let own = Places {
				memory: Map {
					at: memory,
					..p.memory
				},
				features,
				maps: Vec::new(),
				masks: Map {
					at: masks,
					..p.masks
				},
			};
			let ids = rows.addr + 4 * (PIXELS + i * QUERIES) as u64;
			let to = Back::at(back.addr + (i * Back::BYTES) as u64);
			let states = second(&mut n, &own, ids, &to)?;
			decides.push((std::mem::take(&mut n.steps), states, to));
		}
		let value: Vec<f32> = (0..256).map(|v| v as f32 / 255.0).collect();
		let mut half = [0u16; 256];
		quant::f32_to_f16_slice(&value, &mut half);
		let values = |at: u64, len: usize| {
			let all = back.slice::<f32>(most * Back::BYTES / 4);
			&all[((at - back.addr) / 4) as usize..][..len]
		};
		let mut all = Vec::with_capacity(pages.len());
		for some in pages.chunks(most.max(1)) {
			for (i, page) in some.iter().enumerate() {
				let px = host.slice::<[u16; 4]>(SIDE * SIDE);
				for (to, p) in px.iter_mut().zip(page.chunks_exact(3)) {
					let [r, g, b] = [p[0], p[1], p[2]].map(|v| half[v as usize]);
					*to = [r, g, b, 0];
				}
				self.run(&[&looks])?;
				let scores = values(back.addr, PIXELS * CLASSES);
				let mut best: Vec<(f32, u32)> = scores
					.chunks_exact(CLASSES)
					.zip(0..)
					.map(|(row, i)| (row.iter().copied().fold(f32::MIN, f32::max), i))
					.collect();
				let first =
					|a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
				best.select_nth_unstable_by(QUERIES, first);
				best[..QUERIES].sort_by(first);
				let to = &mut from[PIXELS + i * QUERIES..][..QUERIES];
				for (to, a) in to.iter_mut().zip(&best) {
					*to = a.1;
				}
				if let Some(s) = seen {
					let mut s = s.borrow_mut();
					s.push(("score".into(), scores.to_vec()));
					let v = self.floats(room, p.features, PIXELS * D)?;
					s.push(("enc_output".into(), v));
					for &(n, m) in p.maps.iter().chain(&[("mask_feat", p.masks)]) {
						s.push((n.into(), self.halves(room, m)?));
					}
				}
				self.card.run_copy(&[(room, room, keep[i].clone())])?;
			}
			let steps: Vec<&Vec<Vec<Step>>> = decides[..some.len()].iter().map(|d| &d.0).collect();
			self.run(&steps)?;
			for (_, states, to) in &decides[..some.len()] {
				let logits = values(to.logits, QUERIES * CLASSES);
				let boxes = values(to.boxes, QUERIES * 4);
				if let Some(s) = seen {
					let mut s = s.borrow_mut();
					let v = self.floats(room, *states, QUERIES * D)?;
					s.push((format!("dec{}", LAYERS - 1), v));
					s.push(("logits".into(), logits.to_vec()));
					s.push(("boxes".into(), boxes.to_vec()));
				}
				let before = values(to.before, QUERIES * QUERIES);
				all.push(found(logits, boxes, before, least));
			}
		}
		Ok(all)
	}

	/// `len` values from `at` in `room` on.
	fn floats(&self, room: Buf, at: u64, len: usize) -> Result<Vec<f32>, String> {
		let bytes = (len * 4) as u64;
		if at < room.addr || at + bytes > room.addr + room.size {
			return Err("layout: a result outside of the room".into());
		}
		let mut pool = Pool::new(&self.card);
		let back = pool.get(len * 4, Mem::HostCached)?;
		self.card
			.run_copy(&[(room, back, vec![(at - room.addr, 0, bytes)])])?;
		Ok(back.slice::<f32>(len).to_vec())
	}

	/// The channels of `m`, activated, `[c][h][w]`.
	fn halves(&self, room: Buf, m: Map) -> Result<Vec<f32>, String> {
		let len = m.pixels() * m.stride;
		let mut pool = Pool::new(&self.card);
		let to = pool.get(len * 2, Mem::HostCached)?;
		let part = vec![(m.at - room.addr, 0, len as u64 * 2)];
		self.card.run_copy(&[(room, to, part)])?;
		let v = to.slice::<u16>(len);
		let at = |c: usize, p: usize| {
			let x = quant::fp16_to_f32(v[p * m.stride + c]);
			match m.act {
				Act::Relu => x.max(0.0),
				Act::Silu => x / (1.0 + (-x).exp()),
				_ => x,
			}
		};
		Ok((0..m.c)
			.flat_map(|c| (0..m.pixels()).map(move |p| (c, p)))
			.map(|(c, p)| at(c, p))
			.collect())
	}

	/// Run the same steps of several pages, each one for all of them at once.
	fn run(&self, pages: &[&Vec<Vec<Step>>]) -> Result<(), String> {
		let disp = |s: &Step| self.k.disp(s.kernel, s.push.clone(), s.grid);
		let all = |i: usize| pages.iter().flat_map(move |p| &p[i]);
		let steps: Vec<(&str, Vec<Disp>)> = (0..pages.first().map_or(0, |p| p.len()))
			.map(|i| (name(&pages[0][i][0].kernel), all(i).map(disp).collect()))
			.collect();
		crate::steps::run(&self.card, "ocr", vec![steps], 1)
	}
}

/// What the time of a kernel is counted as.
fn name(k: &Kernel) -> &'static str {
	match k {
		Kernel::Col(..) => "lay rows",
		Kernel::Mul(..) => "lay product",
		Kernel::Dw(..) => "lay channels",
		Kernel::Sum(..) => "lay sum",
		_ => "lay decoder",
	}
}

/// Bytes of the rows of the largest convolution: 9 pixels of 128 channels each for 200 x 200 pixels.
const ROWS: usize = 40_064 * 9 * 128 * 2;

/// Whether a pixel of the encoder's maps may be a region's middle: those at the edge of the two larger maps
/// are not.
fn inner() -> impl Fn(usize) -> bool {
	|i| {
		let (side, i) = match i {
			0..10000 => (100, i),
			10000..12500 => (50, i - 10000),
			_ => return true,
		};
		let edge = |v: usize| v == 0 || v + 1 == side;
		!edge(i / side) && !edge(i % side)
	}
}

/// The steps up to the scores of all pixels. `page`: its pixels, `inner`: the rows of the memory that count.
fn first(n: &mut Net, page: u64, inner: u64, to: &Back) -> Result<Places, String> {
	use Read::*;
	let page = Map {
		at: page,
		h: SIDE,
		w: SIDE,
		c: 4,
		stride: 4,
		act: Act::None,
	};
	let stages = n.backbone(page)?;
	let one = [1, 1, 0];
	let enc = |s: &str| format!("model.encoder.{s}");
	let mut maps = Vec::new();
	for i in 0..2 {
		let from = [(stages[i + 1], Same)];
		let name = format!("model.encoder_input_proj.{i}");
		maps.push(n.conv(&name, &from, one, SIDES[i], D, Act::None)?);
	}
	// the smallest map's pixels look at each other
	let few = SIDES[2] * SIDES[2];
	let mut x = n.floats(few, D)?;
	let from = [(stages[3], Same)];
	n.product(
		"model.encoder_input_proj.2",
		&from,
		one,
		SIDES[2],
		D,
		Then::F32,
		x,
	)?;
	let l = "model.encoder.encoder.0.layers.0";
	let sines = n.v.at("sines", &[few, D])?;
	x = n.attention(l, x, sines, few)?;
	x = n.mlp(l, x, few, Act::Gelu)?;
	// from the smallest map up, and down again
	let name = enc("lateral_convs.0");
	let top = n.lateral(&name, x)?;
	let mid = n.mix(
		&enc("fpn_blocks.0"),
		[(top, Twice), (maps[1], Same)],
		SIDES[1],
	)?;
	let name = enc("lateral_convs.1");
	let mid = n.conv(&name, &[(mid, Same)], one, SIDES[1], D, Act::Silu)?;
	let p0 = n.mix(
		&enc("fpn_blocks.1"),
		[(mid, Twice), (maps[0], Same)],
		SIDES[0],
	)?;
	let mut pan = vec![p0];
	for (i, m) in [mid, top].into_iter().enumerate() {
		let name = enc(&format!("downsample_convs.{i}"));
		let size = SIDES[i + 1];
		let d = n.conv(&name, &[(pan[i], Same)], [3, 2, 1], size, D, Act::Silu)?;
		let name = enc(&format!("pan_blocks.{i}"));
		pan.push(n.mix(&name, [(d, Same), (m, Same)], size)?);
	}
	// the map that the queries' masks are made of
	let three = [3, 1, 1];
	let head = |s: &str| enc(&format!("mask_feature_head.{s}"));
	let mut heads = Vec::new();
	for (i, &m) in pan.iter().enumerate() {
		let name = head(&format!("scale_heads.{i}.layers.0"));
		heads.push(n.conv(&name, &[(m, Same)], three, SIDES[i], 64, Act::Silu)?);
	}
	let up = n.sum(None, heads[2], true)?;
	let name = head("scale_heads.2.layers.2");
	let small = n.conv(&name, &[(up, Same)], three, SIDES[1], 64, Act::Silu)?;
	let m = n.sum(Some(heads[0]), heads[1], true)?;
	let m = n.sum(Some(m), small, true)?;
	let m = n.conv(
		&head("output_conv"),
		&[(m, Same)],
		three,
		100,
		64,
		Act::Silu,
	)?;
	let name = enc("encoder_mask_lateral");
	let side = n.conv(&name, &[(stages[0], Same)], three, 200, 64, Act::Silu)?;
	let m = n.sum(Some(side), m, true)?;
	let name = enc("encoder_mask_output.base_conv");
	let m = n.conv(&name, &[(m, Same)], three, 200, 64, Act::Silu)?;
	let name = enc("encoder_mask_output.conv");
	let masks = n.conv(&name, &[(m, Same)], one, 200, 32, Act::None)?;
	// all pixels of the three maps, one after the other
	let memory = Map {
		at: n.take(PIXELS.next_multiple_of(128) * D * 2)?,
		h: PIXELS,
		w: 1,
		c: D,
		stride: D,
		act: Act::None,
	};
	let mut at = memory.at;
	for (i, &m) in pan.iter().enumerate() {
		// (each product writes over the first rows of the next one's)
		let name = format!("model.decoder_input_proj.{i}");
		n.product(&name, &[(m, Same)], one, SIDES[i], D, Then::F16, at)?;
		at += (SIDES[i] * SIDES[i] * D * 2) as u64;
	}
	let some = Map {
		at: n.take(PIXELS.next_multiple_of(128) * D * 2)?,
		..memory
	};
	n.step(vec![Step {
		kernel: Kernel::Take(true),
		push: push(&[memory.at, inner, some.at], &[PIXELS]),
		grid: grid(PIXELS),
	}]);
	let y = n.floats(PIXELS, D)?;
	let s = n.many("model.enc_output.0", some, y)?;
	n.step(vec![s]);
	let features = n.norm("model.enc_output.1", y, 0, PIXELS)?;
	let how = (features, 0, to.scores);
	let shape = [CLASSES, D];
	let s = n.dense_step("model.enc_score_head", how, PIXELS, shape, Act::None)?;
	n.step(vec![s]);
	let names = [
		"stage1", "stage2", "stage3", "stage4", "pan0", "pan1", "pan2",
	];
	let maps = names.into_iter().zip(stages.into_iter().chain(pan));
	Ok(Places {
		maps: maps.collect(),
		memory,
		features,
		masks,
	})
}

impl Net<'_> {
	/// The dense layer `name` over all pixels of the memory `m`, to `y` f32.
	fn many(&self, name: &str, m: Map, y: u64) -> Result<Step, String> {
		let w = self.v.at(name, &[D, D])?;
		let b = self.v.at(&format!("{name}.bias"), &[D])?;
		let [br, bt, zp] = NARROW;
		Ok(Step {
			kernel: Kernel::Mul(D, Then::F32, NARROW),
			push: push(&[w, b, m.at, y], &[D, PIXELS]),
			grid: [zp, D / (64 * br), PIXELS.div_ceil(16 * bt * zp)],
		})
	}

	/// The convolution of single pixels `name` over the smallest map, which is f32: `x` `[..][D]`.
	fn lateral(&mut self, name: &str, x: u64) -> Result<Map, String> {
		// (its rows are the matrix's as they are)
		let size = SIDES[2];
		let to = self.map(size, size, D, Act::Silu)?;
		let half = self.map(size, size, D, Act::None)?;
		self.step(vec![Step {
			kernel: Kernel::Halve,
			push: push(&[x, half.at], &[size * size]),
			grid: grid(size * size),
		}]);
		self.product(
			name,
			&[(half, Read::Same)],
			[1, 1, 0],
			size,
			D,
			Then::F16,
			to.at,
		)?;
		Ok(to)
	}
}

/// The steps behind the choice of the pixels `from` that the queries start from. The place of the queries'
/// last states, for checks.
fn second(n: &mut Net, p: &Places, from: u64, to: &Back) -> Result<u64, String> {
	const Q: usize = QUERIES;
	let mut x = n.floats(Q, D)?;
	n.step(vec![Step {
		kernel: Kernel::Take(false),
		push: push(&[p.features, from, x], &[Q]),
		grid: grid(Q),
	}]);
	let y = n.norm("model.decoder_norm", x, 0, Q)?;
	let y = n.head("model.mask_query_head.layers", y, Q, &[D, D, D, 32])?;
	let first = n.floats(Q, 4)?;
	n.step(vec![Step {
		kernel: Kernel::Mask,
		push: push(&[y, p.masks.at, first], &[Q]),
		grid: [1, Q.div_ceil(4), 1],
	}]);
	let mut boxes = first;
	let v = n.floats(PIXELS, D)?;
	for l in 0..LAYERS {
		let last = l + 1 == LAYERS;
		let l = format!("model.decoder.layers.{l}");
		let pos = n.head(
			"model.decoder.query_pos_head.layers",
			boxes,
			Q,
			&[4, 512, D],
		)?;
		x = n.attention(&l, x, pos, Q)?;
		let part = |s: &str| format!("{l}.encoder_attn.{s}");
		let (off, att) = (n.floats(Q, 192)?, n.floats(Q, 96)?);
		let s = vec![
			n.dense_step(
				&part("sampling_offsets"),
				(x, pos, off),
				Q,
				[192, D],
				Act::None,
			)?,
			n.dense_step(
				&part("attention_weights"),
				(x, pos, att),
				Q,
				[96, D],
				Act::None,
			)?,
			n.many(&part("value_proj"), p.memory, v)?,
		];
		n.step(s);
		let o = n.floats(Q, D)?;
		n.step(vec![Step {
			kernel: Kernel::Look,
			push: push(&[v, off, att, boxes, o], &[]),
			grid: [1, Q, 1],
		}]);
		let o = n.dense(&part("output_proj"), o, Q, [D, D], Act::None)?;
		x = n.norm(&format!("{l}.encoder_attn_layer_norm"), o, x, Q)?;
		x = n.mlp(&l, x, Q, Act::Relu)?;
		let d = n.head("model.enc_bbox_head.layers", x, Q, &[D, D, D, 4])?;
		let moved = match last {
			true => to.boxes,
			false => n.floats(Q, 4)?,
		};
		n.step(vec![Step {
			kernel: Kernel::Box,
			push: push(&[boxes, d, moved], &[]),
			grid: [1, Q, 1],
		}]);
		boxes = moved;
	}
	let y = n.norm("model.decoder_norm", x, 0, Q)?;
	let shape = [CLASSES, D];
	let s = n.dense_step(
		"model.enc_score_head",
		(y, 0, to.logits),
		Q,
		shape,
		Act::None,
	)?;
	n.step(vec![s]);
	let name = format!("model.decoder_order_head.{}", LAYERS - 1);
	let y = n.dense(&name, y, Q, [D, D], Act::None)?;
	let y = n.dense(
		"model.decoder_global_pointer.dense",
		y,
		Q,
		[128, D],
		Act::None,
	)?;
	n.step(vec![Step {
		kernel: Kernel::Order,
		push: push(&[y, to.before], &[Q]),
		grid: [1, Q, 1],
	}]);
	Ok(x)
}

/// The regions that are at least `least` sure, in the order they are read: a region has a vote of each other
/// one of at least [`SURE`] that comes before it. (The reference counts those of all queries, most of which
/// stand for nothing: neighbors are then a vote apart or none.) One that is less sure stands between two of
/// these, by the votes of its like. A query may stand for several classes.
fn found(logits: &[f32], boxes: &[f32], before: &[f32], least: f32) -> Vec<Found> {
	let mut all: Vec<(f32, usize)> = logits
		.iter()
		.enumerate()
		.map(|(i, &v)| (1.0 / (1.0 + (-v).exp()), i))
		.filter(|a| a.0 >= least)
		.collect();
	all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
	all.truncate(QUERIES);
	let sure = all.iter().take_while(|a| a.0 >= SURE).count();
	let queries = |some: &[(f32, usize)]| {
		let mut q: Vec<usize> = some.iter().map(|a| a.1 / CLASSES).collect();
		q.sort_unstable();
		q.dedup();
		q
	};
	let (first, weak) = (queries(&all[..sure]), queries(&all[sure..]));
	let votes =
		|of: &[usize], q: usize| -> f32 { of.iter().map(|&i| before[q * QUERIES + i]).sum() };
	let order = |score: f32, q: usize| match score >= SURE {
		true => votes(&first, q),
		false => votes(&first, q) - 0.5 + 0.5 * votes(&weak, q) / (weak.len() + 1) as f32,
	};
	let of = |&(score, i): &(f32, usize)| {
		let q = i / CLASSES;
		let b = &boxes[q * 4..][..4];
		let (w, h) = (b[2] / 2.0, b[3] / 2.0);
		Found {
			class: i % CLASSES,
			score,
			area: [b[0] - w, b[1] - h, b[0] + w, b[1] + h],
			order: order(score, q),
		}
	};
	let mut all: Vec<Found> = all.iter().map(of).collect();
	all.sort_by(|a, b| a.order.total_cmp(&b.order));
	all
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn regions_are_ordered_by_each_other_only() {
		let mut logits = vec![-9.0; QUERIES * CLASSES];
		let mut before = vec![0.0; QUERIES * QUERIES];
		// queries 7, 3, 250 in this order; all others say that 7 is the last one
		for (q, class) in [(7, 22), (3, 21), (250, 5)] {
			logits[q * CLASSES + class] = 1.0;
		}
		logits[3 * CLASSES + 22] = 0.0;
		(0..QUERIES).for_each(|i| before[7 * QUERIES + i] = 1.0);
		for (a, b) in [(7, 3), (7, 250), (3, 250)] {
			(before[b * QUERIES + a], before[a * QUERIES + b]) = (1.0, 0.0);
		}
		before[7 * QUERIES + 7] = 0.0;
		let boxes: Vec<f32> = (0..QUERIES).flat_map(|_| [0.5, 0.5, 0.2, 0.4]).collect();
		let f = found(&logits, &boxes, &before, 0.3);
		let classes: Vec<usize> = f.iter().map(|f| f.class).collect();
		assert_eq!(classes, [22, 21, 22, 5]);
		assert!((f[0].area[0] - 0.4).abs() < 1e-6 && (f[0].area[3] - 0.7).abs() < 1e-6);
		// two that are not sure, 9 before 8, both between 3 and 250, whose order stays
		for q in [8, 9] {
			logits[q * CLASSES + 22] = -2.0;
			(before[q * QUERIES + 7], before[q * QUERIES + 3]) = (1.0, 1.0);
			before[250 * QUERIES + q] = 1.0;
		}
		before[8 * QUERIES + 9] = 1.0;
		let f = found(&logits, &boxes, &before, 0.05);
		let weak: Vec<bool> = f.iter().map(|f| f.score < SURE).collect();
		assert_eq!(weak, [false, false, false, true, true, false]);
		assert!(f[3].order < f[4].order);
		let sure: Vec<usize> = f
			.iter()
			.filter(|f| f.score >= SURE)
			.map(|f| f.class)
			.collect();
		assert_eq!(sure, classes);
	}

	#[test]
	fn the_edge_of_the_large_maps_is_no_middle() {
		let i = inner();
		assert!(!i(0) && !i(99) && !i(100) && i(101) && !i(9999) && !i(10000) && i(10051));
		assert!(i(12500) && i(PIXELS - 1));
		assert!((Back::ENDS.iter()).all(|e| e.is_multiple_of(256)));
	}
}
