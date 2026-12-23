//! The decoder on the card, from the latent to 48 kHz stereo: a convolutional network that
//! predicts the complex spectrum of each channel, and the inverse transform of that.
//!
//! The latent goes through in pieces of [`CHUNK`] rows, [`OVERLAP`] of them shared with the piece
//! before, of which each gives the half next to it. A piece starts as rows of 8192 values, which are
//! 1024 channels of 8 frequencies; the network makes 4 frames of 2048 frequencies of each row, for one
//! channel after the other. Everything is f16 but the sums and the transform. The weights stay in RAM
//! and are in VRAM while it runs.

use std::collections::HashMap;
use std::path::Path;

use cardbuild::gpu::{At, Gpu};
use cardbuild::st::Checkpoint;
use offload::card::{Card, Disp, Job, Pipe};
use quant::ltime::span;

use crate::{HOP, LATENT};

/// Rows of a piece, and those it shares with the next.
const CHUNK: usize = 256;
const OVERLAP: usize = 20;
/// Frames of a row, and frequencies of a frame.
const FRAMES: usize = 4;
const BINS: usize = 2048;
/// Channels and frequencies that the network starts with.
const FIRST: [usize; 2] = [1024, 8];
/// Channels out and strides in time and frequency of its blocks.
const BLOCKS: [(usize, [usize; 2]); 7] = [
	(1024, [2, 2]),
	(512, [2, 2]),
	(512, [1, 2]),
	(512, [1, 2]),
	(256, [1, 4]),
	(256, [1, 2]),
	(128, [1, 2]),
];
/// Taps of the last convolution in either direction. It makes two values of a pixel, the spectrum's real
/// and imaginary part: a pixel's products with all taps are one matrix, whose rows are filled up to
/// [`TAPPED`], and `taps.glsl` adds them up.
const LAST_TAPS: usize = 7;
const TAPPED: usize = 128;

/// `conv.glsl`'s constants, for output channels that are multiples of 128.
const WIDE: [u32; 4] = [2, 8, 16, 128];

macro_rules! spv {
	($p:literal) => {
		include_bytes!(concat!("shaders/", $p, ".spv")).as_slice()
	};
}

/// Taps of a convolution: their numbers in both directions, how far the first is before the pixel, and
/// the kernel's own indices of them.
struct Taps {
	n: [usize; 2],
	pad: [usize; 2],
	of: Vec<usize>,
}

impl Taps {
	/// All of a kernel of `k` x `k`.
	fn all(k: usize) -> Taps {
		Taps {
			n: [k; 2],
			pad: [k / 2; 2],
			of: (0..k * k).collect(),
		}
	}

	/// Those of the pixels at `phase` of a transposed convolution of stride `s`.
	fn phase(s: [usize; 2], phase: [usize; 2]) -> Taps {
		let one = |i: usize| -> (usize, Vec<usize>) {
			let k = (2 * s[i]).max(3);
			// the input `e` further than the pixel's own has the kernel's index
			let at = |e: isize| (phase[i] + (k - s[i]) / 2) as isize - e * s[i] as isize;
			let es = (-1..=1).filter(|&e| (0..k as isize).contains(&at(e)));
			let es: Vec<isize> = es.collect();
			(
				-es[0] as usize,
				es.iter().map(|&e| at(e) as usize).collect(),
			)
		};
		let ((pt, t), (pf, f)) = (one(0), one(1));
		let kf = (2 * s[1]).max(3);
		Taps {
			n: [t.len(), f.len()],
			pad: [pt, pf],
			of: t
				.iter()
				.flat_map(|t| f.iter().map(move |f| t * kf + f))
				.collect(),
		}
	}
}

/// A tensor in RAM, f16 of a weight or f32.
enum Data {
	Half(Vec<u16>),
	Full(Vec<f32>),
}

pub struct Decoder {
	card: Card,
	pipes: Vec<Pipe>,
	data: HashMap<String, Data>,
}

/// The last convolution's names here: its products by tap, and its bias.
const LAST: &str = "output_conv";
const SHIFT: &str = "output_conv.shift";

const SNAKE: usize = 0;
const CONV: usize = 1;
const TAPS: usize = 2;
const ISPEC: usize = 3;
const OLA: usize = 4;

/// A map in VRAM: rows, columns, channels.
#[derive(Clone, Copy)]
struct Map {
	at: At,
	h: usize,
	w: usize,
	c: usize,
}

/// The two forms that a block takes its input in: as it is, and activated with a border.
#[derive(Clone, Copy)]
struct Input {
	raw: Option<Map>,
	act: Map,
}

/// What [`Net::join`] takes: phases of a map, their number in both directions, the shortcut.
struct Joined<'a> {
	y: Map,
	s: [usize; 2],
	p: Option<At>,
	/// channels of the source from which on, and those of the result
	c: [usize; 2],
	/// the activation's name; by channel, frequencies as channels
	act: &'a str,
	flags: u32,
	/// pixels of border, and whether the map is wanted as it is
	bd: usize,
	raw: bool,
}

const BY_CHANNEL: u32 = 1;
const FOLD: u32 = 2;
/// The map goes on without an activation.
const PLAIN: u32 = 4;

/// Room for the maps of a piece in units of 4 bytes, which one after the other share.
#[derive(Default)]
struct Room {
	/// free pieces by place, none next to another
	free: Vec<(usize, usize)>,
	taken: HashMap<usize, usize>,
	/// what was taken at most
	most: usize,
}

impl Room {
	fn take(&mut self, n: usize) -> usize {
		// (the kernels' vectors, and tiles, start on whole lines)
		let n = n.next_multiple_of(64);
		let at = match self.free.iter().position(|f| f.1 >= n) {
			Some(i) => {
				let f = &mut self.free[i];
				let at = f.0;
				*f = (at + n, f.1 - n);
				if f.1 == 0 {
					self.free.remove(i);
				}
				at
			}
			None => {
				// (behind the last one, whose end may be free)
				let end = self.most;
				let at = match self.free.last().filter(|f| f.0 + f.1 == end) {
					Some(&(at, _)) => {
						self.free.pop();
						at
					}
					None => end,
				};
				self.most = at + n;
				at
			}
		};
		self.taken.insert(at, n);
		at
	}

	fn give_back(&mut self, at: usize) {
		let n = self.taken.remove(&at).expect("room that was taken");
		let i = self.free.partition_point(|f| f.0 < at);
		self.free.insert(i, (at, n));
		if i + 1 < self.free.len() && at + n == self.free[i + 1].0 {
			self.free[i].1 += self.free.remove(i + 1).1;
		}
		if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == at {
			self.free[i - 1].1 += self.free.remove(i).1;
		}
	}
}

/// A piece's dispatches, and where its tensors are.
struct Net<'a> {
	d: &'a Decoder,
	g: &'a mut Gpu,
	at: HashMap<String, At>,
	/// the maps' room, what it is so far, and maps that nobody reads after this step
	base: At,
	room: Room,
	done: Vec<At>,
	steps: Vec<Vec<Disp<'a>>>,
	/// for checks: the maps as they are, what reads them, and the steps after which they are there
	seen: Vec<(String, Map, usize)>,
}

fn push(a: &[Option<At>], n: &[usize]) -> Vec<u32> {
	let a = a.iter().map(|a| a.map_or(0, |a| a.addr()));
	let mut v: Vec<u32> = a.flat_map(|a| [a as u32, (a >> 32) as u32]).collect();
	v.extend(n.iter().map(|&n| n as u32));
	v
}

impl<'a> Net<'a> {
	fn new(d: &'a Decoder, g: &'a mut Gpu) -> Result<Net<'a>, String> {
		Ok(Net {
			d,
			at: HashMap::new(),
			base: g.alloc(1)?,
			room: Room::default(),
			done: Vec::new(),
			steps: vec![Vec::new()],
			seen: Vec::new(),
			g,
		})
	}

	/// Room for a map of f16 values, its pixels up to a multiple of 16, `n` of them.
	fn map(&mut self, h: usize, w: usize, c: usize, n: usize) -> Result<Map, String> {
		let at = self.take((h * w).next_multiple_of(16) * c * n / 2);
		Ok(Map { at, h, w, c })
	}

	fn take(&mut self, n: usize) -> At {
		self.base.plus(self.room.take(n))
	}

	/// Nobody reads `m` after this step.
	fn free(&mut self, m: At) {
		self.done.push(m);
	}

	fn add(&mut self, pipe: usize, push: Vec<u32>, grid: [usize; 3]) {
		let d = Disp {
			pipe: &self.d.pipes[pipe],
			bufs: Vec::new(),
			push,
			grid: grid.map(|g| g as u32),
			args: None,
		};
		self.steps.last_mut().expect("a step").push(d);
	}

	fn then(&mut self) {
		self.steps.push(Vec::new());
		for m in std::mem::take(&mut self.done) {
			self.room
				.give_back(((m.addr() - self.base.addr()) / 4) as usize);
		}
	}

	/// The weights of `name` for the taps `t`, in VRAM.
	fn weights(&mut self, name: &str, t: &Taps, ci: usize) -> Result<At, String> {
		let key = format!("{name} {:?}", t.of);
		if let Some(&a) = self.at.get(&key) {
			return Ok(a);
		}
		let Some(Data::Half(w)) = self.d.data.get(&format!("{name}.weight")) else {
			return Err(format!("decoder: no {name}"));
		};
		let all = self.d.taps(name);
		// (a transposed convolution may take all of them in another order)
		let a = match t.of.iter().copied().eq(0..all) {
			true => self.g.put(w)?,
			false => {
				let mut some = Vec::with_capacity(w.len() / all * t.of.len());
				for row in w.chunks_exact(all * ci) {
					(t.of.iter()).for_each(|&i| some.extend_from_slice(&row[i * ci..][..ci]));
				}
				self.g.put(&some)?
			}
		};
		self.at.insert(key, a);
		Ok(a)
	}

	fn vector(&mut self, name: &str) -> Result<At, String> {
		if let Some(&a) = self.at.get(name) {
			return Ok(a);
		}
		let Some(Data::Full(v)) = self.d.data.get(name) else {
			return Err(format!("decoder: no {name}"));
		};
		let a = self.g.put(v)?;
		self.at.insert(name.into(), a);
		Ok(a)
	}

	/// The convolution `name` of `x`, which has a border of `bd` pixels, to `y`.
	fn conv(&mut self, name: &str, t: &Taps, x: Map, bd: usize, y: Map) -> Result<(), String> {
		let m = self.weights(name, t, x.c)?;
		let b = self.vector(&format!("{name}.bias"))?;
		let n = [x.h, x.w, x.c, y.c, t.n[0], t.n[1], t.pad[0], t.pad[1], bd];
		let [br, bt, zp, nl] = WIDE.map(|v| v as usize);
		let grid = [zp, y.c / (nl / 2 * br), (x.h * x.w).div_ceil(16 * bt * zp)];
		self.add(
			CONV,
			push(&[Some(x.at), Some(m), Some(b), Some(y.at)], &n),
			grid,
		);
		Ok(())
	}

	/// The next block's input from a transposed convolution's result.
	fn join(&mut self, j: Joined) -> Result<Input, String> {
		let ([st, sf], y, [c0, c]) = (j.s, j.y, j.c);
		let (h, w) = (y.h * st, y.w * sf);
		let raw = match j.raw {
			true => Some(self.map(h, w, c, 1)?),
			false => None,
		};
		let act = Map {
			h,
			w,
			..self.map(h + 2 * j.bd, w + 2 * j.bd, c, 1)?
		};
		let a = self.vector(&format!("{}.alpha", j.act))?;
		let b = self.vector(&format!("{}.inverse_beta", j.act))?;
		let to = [
			Some(y.at),
			j.p,
			raw.map(|r| r.at),
			Some(act.at),
			Some(a),
			Some(b),
		];
		let n = [y.h, y.w, c, y.c, c0, st, sf, j.bd, j.flags as usize];
		let grid = [((w + 2 * j.bd) * c).div_ceil(1024), h + 2 * j.bd, 1];
		self.add(SNAKE, push(&to, &n), grid);
		if let Some(r) = raw {
			self.seen.push((j.act.into(), r, self.steps.len()));
		}
		Ok(Input { raw, act })
	}

	/// A block's convolutions of `x`: the phases of its result, and its shortcut.
	fn block(
		&mut self,
		name: &str,
		x: Input,
		co: usize,
		s: [usize; 2],
	) -> Result<(Map, At), String> {
		let raw = x.raw.ok_or("decoder: no input for a shortcut")?;
		let (h, w) = (raw.h, raw.w);
		let p = self.map(h, w, co, 1)?;
		let y = self.map(h, w, co, 1)?;
		self.then();
		self.conv(&format!("{name}.projection"), &Taps::all(1), raw, 0, p)?;
		self.conv(&format!("{name}.conv1"), &Taps::all(3), x.act, 1, y)?;
		self.free(raw.at);
		self.free(x.act.at);
		self.then();
		let act = format!("{name}.act");
		let x = self.join(Joined {
			y,
			s: [1, 1],
			p: None,
			c: [0, co],
			act: &act,
			flags: 0,
			bd: 1,
			raw: false,
		})?;
		self.free(y.at);
		self.then();
		let z = self.map(h, w, co, s[0] * s[1])?;
		let one = (h * w).next_multiple_of(16) * co / 2;
		for t in 0..s[0] {
			for f in 0..s[1] {
				let to = Map {
					at: z.at.plus((t * s[1] + f) * one),
					..z
				};
				let name = format!("{name}.transposed_conv");
				self.conv(&name, &Taps::phase(s, [t, f]), x.act, 1, to)?;
			}
		}
		self.free(x.act.at);
		self.then();
		Ok((z, p.at))
	}

	/// [`Net::all`] once to see how much room the maps need, and again in that room.
	fn plan(&mut self, n: usize) -> Result<[At; 2], String> {
		self.all(n)?;
		self.base = self.g.alloc(self.room.most)?;
		(self.room, self.done) = (Room::default(), Vec::new());
		self.steps = vec![Vec::new()];
		self.seen.clear();
		self.all(n)
	}

	/// All of it for `n` rows of the latent, f16, at the first place; the sound `[n HOP][2]` comes to the
	/// second.
	fn all(&mut self, n: usize) -> Result<[At; 2], String> {
		let latent = self.map(n, 1, LATENT, 1)?;
		let wide = FIRST[0] * FIRST[1];
		let one = Taps::all(1);
		let short = self.map(n, 1, wide, 1)?;
		let along = |y: Map, act| Joined {
			y,
			s: [1, 1],
			p: None,
			c: [0, y.c],
			act,
			flags: BY_CHANNEL,
			bd: 0,
			raw: false,
		};
		self.then();
		self.conv("bottleneck_block.shortcut", &one, latent, 0, short)?;
		let x = self.join(along(latent, "bottleneck_block.act"))?;
		self.then();
		let y = self.map(n, 1, wide, 1)?;
		self.conv("bottleneck_block.conv1", &one, x.act, 0, y)?;
		self.then();
		let x = self.join(along(y, "bottleneck_block.act2"))?;
		self.then();
		let y = self.map(n, 1, wide, 1)?;
		self.conv("bottleneck_block.conv2", &one, x.act, 0, y)?;
		self.then();
		let x = self.join(Joined {
			y: Map { w: FIRST[1], ..y },
			s: [1, 1],
			p: Some(short.at),
			c: [0, FIRST[0]],
			act: "pre_split_block.act",
			flags: FOLD,
			bd: 1,
			raw: true,
		})?;
		let (z, p) = self.block("pre_split_block", x, 2 * FIRST[0], [1, 1])?;
		let spectra = [
			self.map(n * FRAMES, BINS, 2, 1)?,
			self.map(n * FRAMES, BINS, 2, 1)?,
		];
		for (side, spectrum) in spectra.into_iter().enumerate() {
			self.then();
			let name = |i: usize| match i == BLOCKS.len() {
				true => format!("decoder_stream.{}.act", i - 1),
				false => format!("decoder_stream.{i}.act"),
			};
			let mut x = self.join(Joined {
				y: z,
				s: [1, 1],
				p: Some(p),
				c: [side * FIRST[0], FIRST[0]],
				act: &name(0),
				flags: 0,
				bd: 1,
				raw: true,
			})?;
			if side == 1 {
				self.free(z.at);
				self.free(p);
			}
			for (i, (co, s)) in BLOCKS.into_iter().enumerate() {
				let (y, p) = self.block(&format!("decoder_stream.{i}"), x, co, s)?;
				let last = i + 1 == BLOCKS.len();
				x = self.join(Joined {
					y,
					s,
					p: Some(p),
					c: [0, co],
					act: &name(i + 1),
					flags: if last { PLAIN } else { 0 },
					bd: if last { 0 } else { 1 },
					raw: !last,
				})?;
				self.free(y.at);
				self.free(p);
			}
			self.then();
			let z = self.map(n * FRAMES, BINS, TAPPED, 1)?;
			self.conv(LAST, &Taps::all(1), x.act, 0, z)?;
			self.free(x.act.at);
			self.then();
			let shift = self.vector(SHIFT)?;
			let at = [z.at, shift, spectrum.at].map(Some);
			self.add(TAPS, push(&at, &[z.h, z.w]), [z.w / 256, z.h, 1]);
			self.free(z.at);
			let name = ["left", "right"][side].into();
			self.seen.push((name, spectrum, self.steps.len()));
		}
		self.then();
		let frames = self.take(n * FRAMES * 2 * BINS * 2);
		let sound = self.take(n * HOP * 2);
		let [l, r] = spectra.map(|s| Some(s.at));
		let at = [l, r, Some(frames)];
		self.add(ISPEC, push(&at, &[n * FRAMES]), [n * FRAMES, 1, 1]);
		self.then();
		let at = [Some(frames), Some(sound)];
		let grid = [(n * HOP).div_ceil(256), 1, 1];
		self.add(OLA, push(&at, &[n * FRAMES, n * HOP]), grid);
		Ok([latent.at, sound])
	}
}

impl Decoder {
	/// From the checkpoint's directory `decoder`.
	pub fn load(card: &Card, dir: &Path) -> Result<Decoder, String> {
		let _s = span(|| "music: decoder".into());
		let ck = Checkpoint::open_dir(dir)?;
		let mut data = HashMap::new();
		for n in ck.names() {
			let shape = ck.shape(n)?;
			let mut v = ck.vec(n, shape.iter().product())?;
			if n == "output_conv.weight" {
				// `[2][taps][channels]` to `[taps][2][channels]`
				let ci = v.len() / 2 / (LAST_TAPS * LAST_TAPS);
				let (a, b) = v.split_at(v.len() / 2);
				let pairs = a.chunks_exact(ci).zip(b.chunks_exact(ci));
				v = pairs.flat_map(|(a, b)| [a, b].concat()).collect();
				v.resize(TAPPED * ci, 0.0);
			}
			// (the products of single taps have no bias)
			let n = match n {
				"output_conv.bias" => {
					data.insert(format!("{LAST}.bias"), Data::Full(vec![0.0; TAPPED]));
					SHIFT
				}
				n => n,
			};
			let d = match n.ends_with(".weight") {
				false => Data::Full(v),
				true => {
					let mut h = vec![0u16; v.len()];
					const PART: usize = 1 << 18;
					let p = h.as_mut_ptr() as usize;
					quant::par_for(v.len().div_ceil(PART), |i| {
						let v = &v[i * PART..((i + 1) * PART).min(v.len())];
						// SAFETY: a part is one task's
						let h = unsafe {
							std::slice::from_raw_parts_mut((p as *mut u16).add(i * PART), v.len())
						};
						quant::f32_to_f16_slice(v, h);
					});
					Data::Half(h)
				}
			};
			data.insert(n.to_string(), d);
		}
		let mut d = Decoder {
			card: card.clone(),
			pipes: Vec::new(),
			data,
		};
		for (s, spec) in [
			(spv!("snake"), &[][..]),
			(spv!("conv"), &WIDE),
			(spv!("taps"), &[LAST_TAPS as u32]),
			(spv!("ispec"), &[]),
			(spv!("ola"), &[]),
		] {
			d.pipes.push(card.pipe(s, spec)?);
		}
		Ok(d)
	}

	/// Taps of the convolution `name`.
	fn taps(&self, name: &str) -> usize {
		let last = name.rsplit('.').next().unwrap_or("");
		let stride = |i: usize| BLOCKS[i].1.map(|s| (2 * s).max(3));
		match (last, name.split('.').nth(1)) {
			("transposed_conv", Some(i)) if i != last => {
				stride(i.parse().unwrap_or(0)).iter().product()
			}
			("transposed_conv", _) => 9,
			("conv1", _) if !name.starts_with("bottleneck") => 9,
			_ => 1,
		}
	}

	/// The sound of `latent` `[rows][LATENT]`, left and right by turns. `step(i, n)` comes before
	/// piece `i` of `n` and may stop it.
	pub fn decode(
		&self,
		g: &mut Gpu,
		latent: &[f32],
		step: &mut dyn FnMut(usize, usize) -> Result<(), String>,
	) -> Result<Vec<f32>, String> {
		let start = g.mark();
		let r = self.pieces(g, latent, step);
		g.reset(&start);
		r
	}

	/// For checks: what goes into each block and both spectra, of the first 128 rows: the name of what
	/// reads it, rows, columns, channels, values.
	pub fn maps(
		&self,
		g: &mut Gpu,
		latent: &[f32],
	) -> Result<Vec<(String, [usize; 3], Vec<f32>)>, String> {
		let start = g.mark();
		let n = 128.min(latent.len() / LATENT);
		let mut net = Net::new(self, g)?;
		let [from, _] = net.plan(n)?;
		let mut jobs = Vec::new();
		for (name, m, upto) in std::mem::take(&mut net.seen) {
			let some = net.steps[..upto].iter().filter(|s| !s.is_empty());
			let steps: Vec<&[Disp]> = some.map(|s| &s[..]).collect();
			jobs.push((name, m, self.card.record_steps(&steps, 1, false)?));
		}
		let mut half = vec![0u16; n * LATENT];
		quant::f32_to_f16_slice(&latent[..n * LATENT], &mut half);
		g.upload(from, &half)?;
		let mut out = Vec::new();
		for (name, m, job) in jobs {
			job.run()?;
			let h: Vec<u16> = g.download(m.at, m.h * m.w * m.c)?;
			let mut o = vec![0f32; h.len()];
			quant::f16_to_f32_slice(&h, &mut o);
			out.push((name, [m.h, m.w, m.c], o));
		}
		g.reset(&start);
		Ok(out)
	}

	fn pieces(
		&self,
		g: &mut Gpu,
		latent: &[f32],
		step: &mut dyn FnMut(usize, usize) -> Result<(), String>,
	) -> Result<Vec<f32>, String> {
		let rows = latent.len() / LATENT;
		if rows == 0 {
			return Err("no latent to decode".into());
		}
		let n = rows.min(CHUNK);
		let mut net = Net::new(self, g)?;
		let [from, to] = net.plan(n)?;
		let steps: Vec<&[Disp]> = net
			.steps
			.iter()
			.filter(|s| !s.is_empty())
			.map(|s| &s[..])
			.collect();
		// (in parts, for the desktop's turn)
		let jobs: Vec<Job> = steps
			.chunks(steps.len().div_ceil(8))
			.map(|s| self.card.record_steps(s, 1, false))
			.collect::<Result<_, _>>()?;
		let last = rows - n;
		let mut starts: Vec<usize> = (0..last).step_by(CHUNK - OVERLAP).collect();
		starts.push(last);
		let mut out = Vec::with_capacity(rows * HOP * 2);
		let mut half = vec![0u16; n * LATENT];
		for (i, &at) in starts.iter().enumerate() {
			step(i, starts.len())?;
			let end = match at == last {
				true => rows,
				false => at + n - OVERLAP / 2,
			};
			quant::f32_to_f16_slice(&latent[at * LATENT..][..n * LATENT], &mut half);
			g.upload(from, &half)?;
			jobs.iter().try_for_each(Job::submit)?;
			jobs.iter().try_for_each(|j| j.wait().map(|_| ()))?;
			let sound: Vec<f32> = g.download(to, n * HOP * 2)?;
			let done = out.len() - at * HOP * 2;
			out.extend_from_slice(&sound[done..(end - at) * HOP * 2]);
		}
		Ok(out)
	}
}

impl Drop for Decoder {
	fn drop(&mut self) {
		self.card.settle();
		for p in self.pipes.drain(..) {
			self.card.drop_pipe(p);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn room_is_shared() {
		let mut r = Room::default();
		let (a, b, c) = (r.take(64), r.take(100), r.take(64));
		assert_eq!((a, b, c, r.most), (0, 64, 192, 256));
		r.give_back(b);
		assert_eq!((r.take(64), r.take(64)), (64, 128));
		[a, 64, 128].into_iter().for_each(|m| r.give_back(m));
		assert_eq!(r.free, [(0, 192)]);
		r.give_back(c);
		// (what is behind the last one is free and grows)
		assert_eq!((r.take(1000), r.most), (0, 1024));
	}

	/// The phases' taps are those that a transposed convolution adds up.
	#[test]
	fn phases_of_a_transposed_convolution() {
		for s in [1usize, 2, 4] {
			let k = (2 * s).max(3);
			let p = (k - s) / 2;
			for o in 8 * s..9 * s {
				let want: Vec<(usize, usize)> = (0..20)
					.filter_map(|i| Some((i, (o + p).checked_sub(i * s)?)))
					.filter(|t| t.1 < k)
					.collect();
				let t = Taps::phase([1, s], [0, o % s]);
				let first = o / s - t.pad[1];
				let ours: Vec<_> = (0..t.n[1]).map(|i| (first + i, t.of[i] % k)).collect();
				assert_eq!(ours, want, "stride {s}, pixel {o}");
				assert_eq!((t.n[0], t.pad[0]), (3, 1));
			}
		}
	}
}
