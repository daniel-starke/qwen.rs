//! A model of the family whose middle layers run more than once a token (ACE Music v1 Flash's language
//! model): its float forward on the card, its build and the check of that.
//!
//! The layers before [`Loop::core`] run once, those in it `depth` times with the same weights and a
//! recurrence, keys and values of each visit's own, then the others. Before every visit the residual is
//! made anew ([`Loop::enter`]): what the first layers left, projected, is written into it, and of what
//! was there stays the part at right angles to that, less a decay. The first visit starts from random
//! rows, one for each position.
//!
//! The output head is the table of the token embeddings.

use std::ops::Range;

use super::build::{encode, named, quantize, Fed, Formats, Moments, CONFIG, HEAD};
use super::*;
use crate::refm::norm_w;

/// The file of [`Loop`] in a build.
pub const LOOP: &str = "loop.safetensors";
/// Positions a sequence may have, for which there are random rows.
pub const POSITIONS: usize = 24576;
/// The head's rows, and the embeddings', are filled up to a multiple of this.
pub const ROWS: usize = 128;
const LAYERS: &str = "model.language_model.layers";
const TABLE: &str = "model.language_model.embed_tokens.weight";
const NORM: &str = "model.language_model.norm.weight";

/// Which layers run more than once, and how often.
#[derive(Clone, Debug, PartialEq)]
pub struct Visits {
	pub core: Range<usize>,
	pub depth: usize,
	/// added to the size of what was written, by which is divided
	pub eps: f32,
}

impl Visits {
	/// From [`LOOP`] of a model of `nl` layers.
	pub fn read(f: &Checkpoint, nl: usize) -> Result<Visits, String> {
		let (v, eps) = (f.vec("core", 3)?, f.vec("eps", 1)?[0]);
		let [a, b, depth] = [v[0], v[1], v[2]].map(|v| v as usize);
		match a < b && b <= nl && depth > 0 {
			true => Ok(Visits {
				core: a..b,
				depth,
				eps,
			}),
			false => Err(format!("{LOOP}: layers {a} to {b} of {nl}, {depth} times")),
		}
	}

	/// The layer behind each visit, in a model of `nl` layers.
	pub fn layers(&self, nl: usize) -> Vec<usize> {
		let again = std::iter::repeat_n(self.core.clone(), self.depth).flatten();
		(0..self.core.start)
			.chain(again)
			.chain(self.core.end..nl)
			.collect()
	}

	/// Whether the residual is made anew before visit `v`, and whether from random rows.
	pub fn entry(&self, v: usize) -> Option<bool> {
		let (at, n) = (v.checked_sub(self.core.start)?, self.core.len());
		(at < n * self.depth && at.is_multiple_of(n)).then_some(at == 0)
	}
}

/// How the middle layers are entered.
pub struct Loop {
	pub visits: Visits,
	/// `[w][w]`
	pub projection: Vec<f32>,
	pub scale: Vec<f32>,
	pub decay: Vec<f32>,
	/// `[POSITIONS][w]`
	pub initial: Vec<f32>,
}

impl Loop {
	/// From the directory `loop` of a checkpoint of the sizes `d`; `initial`: the random rows.
	pub fn read(dir: &Path, d: &Dims, initial: Vec<f32>) -> Result<Loop, String> {
		let ck = Checkpoint::open_dir(&dir.join("loop"))?;
		let num = |k: &str| ck.config.get(k).and_then(|v| v.num());
		let layout = ck.config.get("layout").map_or(&[][..], |v| v.arr());
		let layout: Vec<usize> = (layout.iter().filter_map(|v| v.num()))
			.map(|v| v as usize)
			.collect();
		let kind = ck.config.get("injection").and_then(|v| v.str());
		let (&[a, b, c], Some("orthoinj")) = (&layout[..], kind) else {
			return Err("loop/config.json: another layout or injection".into());
		};
		let whole = [a, b].iter().all(|n| n.is_multiple_of(d.every));
		if a + b + c != d.nl || !whole || initial.len() != POSITIONS * d.w {
			return Err("loop/config.json: does not fit the model".into());
		}
		let step: Vec<f32> = ck
			.vec("dt_bias", d.w)?
			.iter()
			.map(|v| v.exp().ln_1p())
			.collect();
		let rate = ck.vec("log_a", d.w)?;
		let decay = step.iter().zip(&rate).map(|(s, a)| (-s * a.exp()).exp());
		Ok(Loop {
			visits: Visits {
				core: a..a + b,
				depth: num("depth").unwrap_or(1.0) as usize,
				eps: num("ortho_eps").unwrap_or(1e-6) as f32,
			},
			projection: ck.mat("projection.weight", d.w, d.w)?,
			decay: decay.collect(),
			scale: step,
			initial,
		})
	}

	/// The residual `x` `[..][w]` of sequences of these lengths before a visit; `write`: what the first
	/// one wrote. `y`: with `first`, the product of `x` with the projection.
	fn enter(&self, first: Option<&[f32]>, x: &mut [f32], write: &mut Vec<f32>, pieces: &[usize]) {
		let w = self.scale.len();
		if let Some(y) = first {
			let rows = y.chunks_exact(w);
			*write = rows
				.flat_map(|r| r.iter().zip(&self.scale).map(|(y, s)| y * s))
				.collect();
			let mut at = 0;
			for n in pieces {
				x[at..][..n * w].copy_from_slice(&self.initial[..n * w]);
				at += n * w;
			}
		}
		refm::par_rows(x, w, |t, x| {
			let a = &write[t * w..][..w];
			x.iter_mut().zip(&self.decay).for_each(|(x, d)| *x *= d);
			let dot = |x: &[f32]| x.iter().zip(a).map(|(x, a)| (x * a) as f64).sum::<f64>();
			let c = (dot(x) / (dot(a) + self.visits.eps as f64)) as f32;
			x.iter_mut().zip(a).for_each(|(x, a)| *x += (1.0 - c) * a);
		});
	}
}

/// Where a forward's weights come from, and what is taken on the way.
struct Run<'a> {
	ck: &'a Checkpoint,
	lo: &'a Loop,
	/// a build's directory in place of the checkpoint's weights
	built: Option<&'a Path>,
	act: Act,
}

impl Run<'_> {
	/// The head's input for sequences of the lengths `pieces` whose embeddings are `x`. `each` sees the
	/// residual after every visit. With `grams` the second moments of every layer's inputs, of the
	/// projection's and of the head's are added to those.
	fn go(
		&self,
		net: &mut Net,
		mut x: Vec<f32>,
		pieces: &[usize],
		grams: Option<&(Vec<[At; 4]>, [At; 2])>,
		each: &mut dyn FnMut(usize, &[f32]) -> Result<(), String>,
	) -> Result<Vec<f32>, String> {
		let (d, lo) = (net.d, self.lo);
		let most = *pieces.iter().max().ok_or("no text")?;
		let file = |f: String| match self.built {
			Some(p) => layer::open(&p.join(f)).map(|f| Some(f.0)),
			None => Ok(None),
		};
		let mut write = Vec::new();
		for (v, l) in lo.visits.layers(d.nl).into_iter().enumerate() {
			let (mark, attn) = (net.g().mark(), d.is_attn(l));
			if let Some(first) = lo.visits.entry(v) {
				let y = match first {
					false => None,
					true => {
						let p = match file(LOOP.into())? {
							Some(f) => layer::read_float(&f, "projection", true)?,
							None => lo.projection.clone(),
						};
						let at = net.put_mat(&p, d.w)?;
						let input = self.rounded(net, &x, d.w)?;
						let gram = grams.map(|g| g.1[0]);
						Some(net.products(&input, d.w, &[(at, d.w)], gram)?.remove(0))
					}
				};
				lo.enter(y.as_deref(), &mut x, &mut write, pieces);
			}
			let p = format!("{LAYERS}.{l}");
			let c = net.consts(&small_at(self.ck, &d, attn, &p)?, most)?;
			let w = match self.built {
				None => net.half_at(self.ck, attn, &p)?,
				Some(dir) => {
					let f = layer::open(&crate::qwen4::layer_path(dir, l))?.0;
					let mut w = Vec::new();
					for m in matrices(&d, attn) {
						w.push(net.put_mat(&layer::read_float(&f, m.name, true)?, m.n)?);
					}
					w
				}
			};
			net.layers(
				&c,
				&w,
				&[self.act; 4],
				&mut x,
				pieces,
				grams.map(|g| &g.0[l]),
			)?;
			net.g().reset(&mark);
			each(v, &x)?;
		}
		let h = refm::rmsnorm(&x, d.w, &norm_w(self.ck, NORM, d.w)?);
		if let Some(g) = grams {
			net.products(&h, d.w, &[], Some(g.1[1]))?;
		}
		self.rounded(net, &h, d.w)
	}

	/// `x` `[..][k]` as a matrix' input is rounded.
	fn rounded(&self, net: &mut Net, x: &[f32], k: usize) -> Result<Vec<f32>, String> {
		if self.act == Act::Float {
			return Ok(x.to_vec());
		}
		let mark = net.g().mark();
		let (a, r) = (net.g().put(x)?, net.g().alloc(x.len())?);
		let mut s = Steps::default();
		Net::rounded(&mut s, a, r, [x.len() / k, k], self.act, None);
		net.g().run(&s)?;
		let y = net.g().download(r, x.len());
		net.g().reset(&mark);
		y
	}
}

fn embedded(ck: &Checkpoint, w: usize, ids: &[Vec<u32>]) -> Result<Vec<f32>, String> {
	let b = ck.bytes(TABLE, 0, ck.shape(TABLE)?[0])?;
	let mut x = Vec::new();
	for &i in ids.iter().flatten() {
		let row = b[i as usize * 2 * w..][..2 * w].chunks_exact(2);
		x.extend(row.map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)));
	}
	Ok(x)
}

/// The float model on one sequence: `each` sees the residual after every visit; the head's input.
pub fn forward(
	ck: &Checkpoint,
	d: Dims,
	lo: &Loop,
	ids: &[u32],
	each: &mut dyn FnMut(usize, &[f32]) -> Result<(), String>,
) -> Result<Vec<f32>, String> {
	let mut net = Net::new(d)?;
	let ids = [ids.to_vec()];
	let x = embedded(ck, d.w, &ids)?;
	let run = Run {
		ck,
		lo,
		built: None,
		act: Act::Float,
	};
	run.go(&mut net, x, &[ids[0].len()], None, each)
}

/// Writes the reference points of `texts` to `out` for the checks of an engine, as
/// [`super::write_ref`] does, but of the head's input alone.
pub fn write_ref(
	ck: &Checkpoint,
	d: Dims,
	lo: &Loop,
	out: &Path,
	texts: &[Part],
) -> Result<(), String> {
	let er = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
	for t in texts {
		let to = out.join(&t.name);
		crate::mkdir(&to)?;
		let list = |f: &str, v: Vec<String>| {
			let p = to.join(f);
			std::fs::write(&p, v.join(" ") + "\n").map_err(|e| er(&p, e))
		};
		let on = |i| t.parts.iter().any(|p| p.1.contains(&i)) as u8;
		list("ids.txt", t.ids.iter().map(u32::to_string).collect())?;
		list(
			"scored.txt",
			(0..t.ids.len()).map(|i| on(i).to_string()).collect(),
		)?;
		let h = forward(ck, d, lo, &t.ids, &mut |_, _| Ok(()))?;
		super::put(&to.join("H.f32"), &h)?;
	}
	let n = ck.shape(TABLE)?[0];
	let mut b = ck.bytes(TABLE, 0, n)?;
	b.resize(n.next_multiple_of(ROWS) * d.w * 2, 0);
	crate::qwen4::cal::put(&out.join("head.bf16"), &b)?;
	let p = out.join(CONFIG);
	std::fs::write(&p, d.config_json()).map_err(|e| er(&p, e))
}

/// Builds the model into `out` (without `model.card` and the tokenizer), calibrated on the sequences `ids`.
pub fn build(
	ck: &Checkpoint,
	d: Dims,
	lo: &Loop,
	ids: &[Vec<u32>],
	out: &Path,
	f: &Formats,
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	crate::mkdir(out)?;
	let mut net = Net::new(d)?;
	let t0 = Instant::now();
	let start = net.g().mark();
	let mut layers = Vec::with_capacity(d.nl);
	for _ in 0..d.nl {
		let g = no_moments(net.g(), &taps(&d))?;
		layers.push([g[0], g[1], g[2], g[3]]);
	}
	let g = no_moments(net.g(), &[d.w, d.w])?;
	let grams = (layers, [g[0], g[1]]);
	let run = Run {
		ck,
		lo,
		built: None,
		act: Act::Float,
	};
	let pieces: Vec<usize> = ids.iter().map(Vec::len).collect();
	let x = embedded(ck, d.w, ids)?;
	log(&format!("{} calibration tokens", x.len() / d.w));
	run.go(&mut net, x, &pieces, Some(&grams), &mut |_, _| Ok(()))?;
	let mut hs: Vec<Vec<Moments>> = Vec::with_capacity(d.nl);
	for g in &grams.0 {
		let one = g.iter().zip(taps(&d));
		hs.push(
			one.map(|(&a, k)| Moments::at(net.g(), a, k))
				.collect::<Result<_, String>>()?,
		);
	}
	let of_loop = Fed::Ram(feedback_of(net.g(), grams.1[0], d.w)?);
	let of_head = Fed::Ram(feedback_of(net.g(), grams.1[1], d.w)?);
	net.g().reset(&start);
	log(&format!("forward {:.1} s", t0.elapsed().as_secs_f64()));
	for (l, h) in hs.into_iter().enumerate() {
		let p = format!("{LAYERS}.{l}");
		let mats = matrices(&d, d.is_attn(l))
			.iter()
			.map(|m| ck.mat(&format!("{p}.{}.weight", m.tensor), m.n, m.k))
			.collect::<Result<Vec<_>, _>>()?;
		let mut o = Dense(Vec::new());
		let jobs = named(&d, l, mats, f.layers);
		encode(net.g(), &mut o, jobs, h, Duration::ZERO)?;
		for (n, k, v) in &small_at(ck, &d, d.is_attn(l), &p)? {
			o.vector(n, *k, v);
		}
		super::build::write(&crate::qwen4::layer_path(out, l), "qwen35-layer", l, &o)?;
		log(&format!("layer {l}: {:.1} s", t0.elapsed().as_secs_f64()));
	}
	let mut o = Dense(Vec::new());
	quantize(
		net.g(),
		&mut o,
		"projection",
		lo.projection.clone(),
		&of_loop,
		f.layers,
	)?;
	o.vector("scale", d.w, &lo.scale);
	o.vector("decay", d.w, &lo.decay);
	let v = &lo.visits;
	o.vector("eps", 1, &[v.eps]);
	o.vector(
		"core",
		3,
		&[v.core.start as f32, v.core.end as f32, v.depth as f32],
	);
	let mut half = vec![0u16; lo.initial.len()];
	quant::f32_to_f16_slice(&lo.initial, &mut half);
	let half = half.iter().flat_map(|v| v.to_le_bytes()).collect();
	o.0.push(Tensor {
		name: "initial".into(),
		dtype: "F16",
		shape: vec![POSITIONS, d.w],
		data: half,
	});
	super::build::write(&out.join(LOOP), "qwen35-loop", d.nl, &o)?;
	let mut o = Dense(Vec::new());
	let v = ck.shape(TABLE)?[0];
	let mut head = ck.mat(TABLE, v, d.w)?;
	head.resize(v.next_multiple_of(ROWS) * d.w, 0.0);
	let mut half = vec![0u16; head.len()];
	quant::f32_to_f16_slice(&head, &mut half);
	// SAFETY: u16 has no padding and any alignment suits bytes
	let b = unsafe { std::slice::from_raw_parts(half.as_ptr() as *const u8, 2 * half.len()) };
	crate::qwen4::cal::put(&out.join("emb_table.f16"), b)?;
	o.vector("norm", d.w, &norm_w(ck, NORM, d.w)?);
	quantize(net.g(), &mut o, "lm_head", head, &of_head, f.head)?;
	super::build::write(&out.join(HEAD), "qwen35-head", d.nl, &o)?;
	let p = out.join(CONFIG);
	std::fs::write(&p, d.config_json()).map_err(|e| format!("{}: {e}", p.display()))?;
	log(&format!("all {:.1} s", t0.elapsed().as_secs_f64()));
	Ok(())
}

/// A sequence of the check, and the positions that count: by the name of its parts.
pub struct Part {
	pub name: String,
	pub ids: Vec<u32>,
	pub parts: Vec<(&'static str, Range<usize>)>,
}

/// The logits of the build in `out` against the checkpoint's: a line for each part of `texts`.
pub fn check(
	ck: &Checkpoint,
	d: Dims,
	lo: &Loop,
	out: &Path,
	texts: &[Part],
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let mut net = Net::new(d)?;
	let ids: Vec<Vec<u32>> = texts.iter().map(|t| t.ids.clone()).collect();
	let pieces: Vec<usize> = ids.iter().map(Vec::len).collect();
	let x = embedded(ck, d.w, &ids)?;
	let none = &mut |_: usize, _: &[f32]| Ok(());
	let run = |built, act| Run { ck, lo, built, act };
	let want = run(None, Act::Float).go(&mut net, x.clone(), &pieces, None, none)?;
	let float = run(Some(out), Act::Float).go(&mut net, x.clone(), &pieces, None, none)?;
	let ours = run(Some(out), Act::Row).go(&mut net, x, &pieces, None, none)?;
	let v = ck.shape(TABLE)?[0];
	let bf = Head {
		bytes: ck.bytes(TABLE, 0, v)?,
		f32: false,
	};
	let f = layer::open(&out.join(HEAD))?.0;
	let mut head = layer::read_float(&f, "lm_head", true)?;
	head.truncate(v * d.w);
	let (mut at, mut rows) = (0, Vec::new());
	for t in texts {
		rows.extend(t.parts.iter().flat_map(|p| p.1.clone()).map(|r| at + r));
		at += t.ids.len();
	}
	let k = net.kl(&bf, Some(&head), &want, &[&float, &ours], &rows)?;
	let mut at = 0;
	let parts = texts
		.iter()
		.flat_map(|t| t.parts.iter().map(move |p| (&t.name, p)));
	for (name, (part, rows)) in parts {
		let n = rows.len();
		let of = |k: &Scores| {
			let r = Kl::of(&k[at..at + n]);
			format!("{:.4} {:.1} %", r.mean, 100.0 * r.top1 as f64 / r.n as f64)
		};
		say(&format!(
			"{name:8} {part:6} {n:5} positions: float inputs {}, int8 {}",
			of(&k[0]),
			of(&k[1])
		));
		at += n;
	}
	Ok(())
}
