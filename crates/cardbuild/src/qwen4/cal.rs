//! Calibration of a model of the `qwen4` family: the float model runs the calibration texts
//! layer by layer and hands every layer's MatMul inputs to the quantizer.
//!
//! The streams that enter a layer are kept in `CAL/X{l}.f32`, so that a build
//! goes on at the layer it was stopped in and one layer can be quantized
//! again by itself. `CAL/ids.txt` and `CAL/ngram.f32` hold the texts' tokens
//! and n-gram embeddings.

use std::path::{Path, PathBuf};

use crate::flash::refm::{self as fr, Dims, Hc, Layer, Mtp, Routes, Taps};
use crate::la;
use crate::st::Checkpoint;

/// Tokens of a calibration sequence at most. Past 2051 the attention layers
/// are sparse, which shorter ones would never show the quantizer.
pub const PIECE: usize = 4096;

/// The calibration texts as token sequences.
pub fn pieces(tok: &tokenizer::Tokenizer, texts: &[&str]) -> Vec<Vec<u32>> {
	texts
		.iter()
		.flat_map(|t| {
			tok.encode(t)
				.chunks(PIECE)
				.map(<[u32]>::to_vec)
				.collect::<Vec<_>>()
		})
		.collect()
}

fn bytes(v: &[f32]) -> &[u8] {
	// SAFETY: f32 has no padding and any alignment suits bytes
	unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

fn read(p: &Path, n: usize) -> Result<Vec<f32>, String> {
	use std::io::Read;
	let er = |e: std::io::Error| format!("{}: {e}", p.display());
	let mut f = std::fs::File::open(p).map_err(er)?;
	if f.metadata().map_err(er)?.len() != n as u64 * 4 {
		return Err(format!("{}: not {n} values", p.display()));
	}
	let mut v = vec![0f32; n];
	// SAFETY: as in `bytes`; every bit pattern is an f32
	let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
	f.read_exact(b).map_err(er)?;
	Ok(v)
}

/// Write a file under another name first, so that one that exists is whole.
pub fn put(p: &Path, b: &[u8]) -> Result<(), String> {
	let tmp = p.with_extension("tmp");
	std::fs::write(&tmp, b)
		.and_then(|_| std::fs::rename(&tmp, p))
		.map_err(|e| format!("{}: {e}", p.display()))
}

/// What the MatMuls of one layer read over all calibration tokens, rows in
/// token order.
#[derive(Default)]
pub struct Inputs {
	pub tokens: usize,
	/// the mixer's projections `[n][w]`, its output matrix `[n][..]`
	pub proj: Vec<f32>,
	pub out: Vec<f32>,
	/// the second matrix of the mixer's and the MoE's hyper-connection
	/// `[n][rank]`
	pub mid_a: Vec<f32>,
	pub mid_m: Vec<f32>,
	/// the MoE's matrices `[n][w]`, the shared expert's down matrix `[n][fe]`
	pub moe: Vec<f32>,
	pub sdown: Vec<f32>,
	/// per routed expert the tokens it saw and its down inputs `[..][fe]`
	pub edown: Vec<(Vec<u32>, Vec<f32>)>,
	/// their second moments `[ne][fe][fe]` in the Hadamard basis, if the card made these
	/// inputs; it leaves out the inputs themselves
	pub gdown: Vec<f32>,
	pub routes: Routes,
	/// the final mixer's second matrix `[n][rank]`, the main model's or the
	/// MTP layer's
	pub mid: Vec<f32>,
	/// the MTP layer's fusion of embedding `[n][w]` and streams `[4 n][w]`
	pub emb: Vec<f32>,
	pub hidden: Vec<f32>,
}

impl Inputs {
	pub(super) fn new(ne: usize) -> Inputs {
		Inputs {
			edown: vec![Default::default(); ne],
			..Default::default()
		}
	}

	/// What the MatMuls of a layer read over the first `n` tokens alone.
	pub fn first(&self, n: usize) -> Inputs {
		let cut = |v: &[f32]| v[..v.len() / self.tokens * n].to_vec();
		let edown = |(toks, a): &(Vec<u32>, Vec<f32>)| {
			let k = toks.partition_point(|&t| (t as usize) < n);
			let w = a.len() / toks.len().max(1);
			(toks[..k].to_vec(), a[..k * w].to_vec())
		};
		Inputs {
			tokens: n,
			proj: cut(&self.proj),
			out: cut(&self.out),
			mid_a: cut(&self.mid_a),
			mid_m: cut(&self.mid_m),
			moe: cut(&self.moe),
			sdown: cut(&self.sdown),
			edown: self.edown.iter().map(edown).collect(),
			gdown: Vec::new(),
			routes: self.routes[..n].to_vec(),
			mid: cut(&self.mid),
			emb: cut(&self.emb),
			hidden: cut(&self.hidden),
		}
	}

	/// Fill [`Inputs::gdown`] from the down inputs `[..][fe]`, on the cores.
	pub fn down_moments(&mut self, fe: usize) {
		self.gdown = vec![0f32; self.edown.len() * fe * fe];
		for ((_, a), h) in self.edown.iter().zip(self.gdown.chunks_exact_mut(fe * fe)) {
			let mut a = a.clone();
			la::fwht_rows(&mut a, fe, la::block(fe));
			super::weights::gram(h, &a, fe);
		}
	}

	/// Append what a layer read over the next `s` tokens.
	fn add(&mut self, t: Taps, s: usize) {
		let t0 = self.tokens as u32;
		self.proj.extend(t.proj);
		self.out.extend(t.out);
		self.mid_a.extend(t.mid_a);
		self.mid_m.extend(t.mid_m);
		self.moe.extend(t.moe);
		self.sdown.extend(t.sdown);
		self.routes.extend(t.routes);
		for (o, (toks, a)) in self.edown.iter_mut().zip(t.edown) {
			o.0.extend(toks.iter().map(|t| t + t0));
			o.1.extend(a);
		}
		self.tokens += s;
	}
}

/// The calibration texts on their way through the float model.
#[derive(Clone)]
pub struct Cal {
	dir: PathBuf,
	d: Dims,
	ids: Vec<Vec<u32>>,
	/// n-gram embeddings `[tokens][w]`
	e: Vec<f32>,
	/// the streams `[tokens][4 w]` that enter layer `at`, past the last layer
	/// those that leave it
	x: Vec<f32>,
	pub at: usize,
	/// the layer whose streams were saved last, to go with the next ones
	last: Option<usize>,
}

impl Cal {
	fn path(dir: &Path, l: usize) -> PathBuf {
		dir.join(format!("X{l}.f32"))
	}

	/// Whether the streams that enter layer `l` are kept.
	pub fn has(dir: &Path, l: usize) -> bool {
		Cal::path(dir, l).exists()
	}

	/// Start at layer `l`, or at the last one before it whose streams are kept.
	/// The n-gram table is the build's copy beside `dir`, if there is one.
	pub fn open(ck: &Checkpoint, dir: &Path, ids: Vec<Vec<u32>>, l: usize) -> Result<Cal, String> {
		std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
		let d = Dims::of(ck)?;
		let n: usize = ids.iter().map(Vec::len).sum();
		let text: Vec<String> = ids
			.iter()
			.map(|p| p.iter().map(u32::to_string).collect::<Vec<_>>().join(" ") + "\n")
			.collect();
		let (text, pi, pe) = (text.concat(), dir.join("ids.txt"), dir.join("ngram.f32"));
		if std::fs::read_to_string(&pi).is_ok_and(|t| t != text) {
			return Err(format!(
				"{}: made from other calibration texts; remove it",
				dir.display()
			));
		}
		put(&pi, text.as_bytes())?;
		let e = if pe.exists() {
			read(&pe, n * d.w)?
		} else {
			let hash = fr::ngram_hash(ck)?;
			let rows: Vec<_> = ids.iter().flat_map(|s| fr::ngram_ids(&hash, s)).collect();
			let e = fr::ngram_rows(ck, &dir.with_file_name("ngram.bf16"), &rows)?;
			put(&pe, bytes(&e))?;
			e
		};
		let at = (1..=l).rev().find(|&l| Cal::path(dir, l).exists());
		let x = match at {
			Some(l) => read(&Cal::path(dir, l), n * d.hcw())?,
			None => fr::embed(ck, &ids.concat())?,
		};
		Ok(Cal {
			dir: dir.to_path_buf(),
			d,
			ids,
			e,
			x,
			at: at.unwrap_or(0),
			last: None,
		})
	}

	/// Run layer `at` and move on to the next.
	pub fn step(&mut self, ck: &Checkpoint, layer: &Layer) -> Result<Inputs, String> {
		let (w, hcw) = (self.d.w, self.d.hcw());
		let mut o = Inputs::new(self.d.ne);
		for ids in &self.ids {
			let (t0, s) = (o.tokens, ids.len());
			let x = &mut self.x[t0 * hcw..][..s * hcw];
			let t = fr::forward(ck, layer, x, Some(&self.e[t0 * w..][..s * w]), s)?;
			o.add(t, s);
		}
		self.at += 1;
		Ok(o)
	}

	/// [`Cal::step`] on the card.
	#[cfg(feature = "vulkan")]
	pub fn step_on(
		&mut self,
		g: &mut super::oncard::OnCard,
		raw: &super::oncard::Raw,
		layer: &Layer,
	) -> Result<Inputs, String> {
		let n: Vec<usize> = self.ids.iter().map(Vec::len).collect();
		let o = g.forward(raw, layer, &mut self.x, &self.e, &n)?;
		self.at += 1;
		Ok(o)
	}

	/// [`Cal::mtp`] on the card.
	#[cfg(feature = "vulkan")]
	pub fn mtp_on(
		&self,
		ck: &Checkpoint,
		g: &mut super::oncard::OnCard,
		raw: &super::oncard::Raw,
		m: &Mtp,
	) -> Result<Inputs, String> {
		let (mut x, mut emb, mut hidden, mut n) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
		let (hcw, mut t0) = (self.d.hcw(), 0);
		for ids in &self.ids {
			let (h, s) = (&self.x[t0 * hcw..], ids.len() - 1);
			t0 += ids.len();
			if s == 0 {
				continue;
			}
			let f = m.fuse(&h[..s * hcw], &fr::embeddings(ck, &ids[1..])?);
			x.extend(f.x);
			emb.extend(f.emb);
			hidden.extend(f.hidden);
			n.push(s);
		}
		let o = g.forward(raw, &m.layer, &mut x, &[], &n)?;
		let mid = m.mixer.apply(&x, o.tokens).mid;
		Ok(Inputs {
			emb,
			hidden,
			mid,
			..o
		})
	}

	/// The streams `[tokens][4 w]`.
	pub fn streams(&self) -> &[f32] {
		&self.x
	}

	/// What the final mixer reads of the streams after the last layer, and what it makes of
	/// them for the output head `[tokens][w]`.
	pub fn mixer(&self, m: &Hc) -> (Inputs, Vec<f32>) {
		let (mut o, mut y) = (Inputs::default(), Vec::new());
		for ids in &self.ids {
			let x = &self.x[o.tokens * self.d.hcw()..][..ids.len() * self.d.hcw()];
			let h = m.apply(x, ids.len());
			o.mid.extend(h.mid);
			y.extend(h.mixed);
			o.tokens += ids.len();
		}
		(o, y)
	}

	/// What the MTP layer reads: at every token but a text piece's last, the
	/// streams after the last layer and the next token.
	pub fn mtp(&self, ck: &Checkpoint, m: &Mtp) -> Result<Inputs, String> {
		let (mut o, mut t0) = (Inputs::new(self.d.ne), 0);
		for ids in &self.ids {
			let (x, s) = (&self.x[t0 * self.d.hcw()..], ids.len() - 1);
			t0 += ids.len();
			if s == 0 {
				continue;
			}
			let mut f = m.fuse(&x[..s * self.d.hcw()], &fr::embeddings(ck, &ids[1..])?);
			let (h, t) = m.forward(ck, &mut f.x, s)?;
			o.emb.extend(f.emb);
			o.hidden.extend(f.hidden);
			o.mid.extend(h.mid);
			o.add(t, s);
		}
		Ok(o)
	}

	/// Save the streams that enter layer `at` in place of those this run saved
	/// before. With `keep` they stay.
	pub fn save(&mut self, keep: bool) -> Result<(), String> {
		let new = self.write()?;
		self.saved(new && !keep);
		Ok(())
	}

	/// Write the streams that enter layer `at`; false if they are there already: they are the
	/// same, and another run's.
	pub fn write(&self) -> Result<bool, String> {
		let p = Cal::path(&self.dir, self.at);
		if p.exists() {
			return Ok(false);
		}
		put(&p, bytes(&self.x)).map(|_| true)
	}

	/// To time longer texts: all of them `k` times, one copy behind the other. Not to be saved.
	pub fn repeat(&mut self, k: usize) {
		let one = self.ids.clone();
		self.ids = std::iter::repeat_n(one, k).flatten().collect();
		self.e = self.e.repeat(k);
		self.x = self.x.repeat(k);
	}

	/// Go back to the last saved streams at or before layer `l`, after a step that failed.
	#[cfg(feature = "vulkan")]
	pub fn back(&mut self, ck: &Checkpoint, l: usize) -> Result<(), String> {
		let new = Cal::open(ck, &self.dir, self.ids.clone(), l)?;
		let last = self.last;
		*self = Cal { last, ..new };
		Ok(())
	}

	/// The streams of layer `at` are written: those this run saved before can go, and with
	/// `mine` these too, later.
	pub fn saved(&mut self, mine: bool) {
		if let Some(l) = self.last {
			let _ = std::fs::remove_file(Cal::path(&self.dir, l));
		}
		self.last = mine.then_some(self.at);
	}

	/// The n-gram embeddings, the PLE layer's input.
	pub fn ngram(&self) -> &[f32] {
		&self.e
	}
}
