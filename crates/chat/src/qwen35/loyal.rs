//! Loyal-6GB's GGUF (`cardbuild::loyal`) in VRAM, under the names that the 27B's files give their
//! tensors. The ternary matrices and the output head are put in the order that their kernels read
//! (`tn_code.glsl`, `q3_code.glsl`) on the card, weight for weight: the signs of the file's transform
//! go into the ternary weights, so that a matrix reads its input in the transform's basis, and the
//! rows of value heads get the checkpoint's order. The delta-nets' two small projections, f16 in the
//! file, become int8 with a scale per row in the same basis.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use cardbuild::loyal::reference::Loyal;
use cardbuild::loyal::Mixer;
use cardbuild::refm::{CONV, D, HK};
use gguf::GgmlType;
use offload::card::{Buf, Card, Disp, Mem, Pages, Pipe};
use quant::ltime::span;

use super::weights::{Files, Layer};
use crate::layers::{push, spv};
use crate::weights::Dense;

/// Threads that read the file.
const READERS: usize = 4;
/// `f16`, `Q3_K` and ternary weights as their kernels take them ([`Dense::made`]).
pub const TERNARY: &str = "TERNARY";
pub const Q3: &str = "Q3_K";

/// Bytes of a ternary matrix without its scales: 104 words of 16 bytes for 16 rows and 512 columns.
fn ternary_bytes(rows: usize, k: usize) -> usize {
	rows / 16 * (k / 512) * 104 * 16
}

/// Bytes of a Q3_K matrix: 228 words of 16 bytes for 32 rows and 256 columns.
pub fn q3_bytes(rows: usize, k: usize) -> usize {
	rows / 32 * (k / 256) * 228 * 16
}

/// A matrix of the file: its name here, its tensor, and the first of its rows that are value heads.
struct Matrix {
	name: &'static str,
	tensor: usize,
	heads: Option<usize>,
}

/// The ternary matrices of layer `l`.
fn matrices(lo: &Loyal, l: usize) -> Vec<Matrix> {
	let ly = &lo.map.layers[l];
	let m = |name, tensor| Matrix {
		name,
		tensor,
		heads: None,
	};
	let mut v = match &ly.mixer {
		Mixer::Attn(a) => vec![
			m("attn.q", a.q),
			m("attn.k", a.k),
			m("attn.v", a.v),
			m("attn.o", a.o),
		],
		Mixer::Delta(d) => vec![
			Matrix {
				heads: Some(2 * HK * D),
				..m("delta.qkv", d.qkv)
			},
			Matrix {
				heads: Some(0),
				..m("delta.z", d.z)
			},
			m("delta.o", d.out),
		],
	};
	v.extend([
		m("mlp.gate", ly.gate),
		m("mlp.up", ly.up),
		m("mlp.down", ly.down),
	]);
	v
}

/// The layers and the head, with VRAM for all of them.
pub fn open(path: &Path, gpu: Option<&str>) -> Result<Files, String> {
	let _sp = span(|| "loyal: file".into());
	let lo = Loyal::open(path)?;
	let (d, vocab) = (lo.map.dims, lo.map.vocab);
	if !vocab.is_multiple_of(32) {
		return Err(format!("{}: a vocabulary of {vocab}", path.display()));
	}
	let card = Card::new(gpu)?;
	let mut layers = Vec::with_capacity(d.nl);
	for l in 0..d.nl {
		let mut t = Vec::new();
		for m in matrices(&lo, l) {
			let dims = &lo.g.tensors[m.tensor].dims;
			let (k, rows) = (dims[0] as usize, dims[1] as usize);
			let scales = vec![k / 256, rows];
			t.push((
				m.name.to_string(),
				TERNARY,
				vec![rows, k],
				ternary_bytes(rows, k),
			));
			t.push((
				format!("{}.scale", m.name),
				"F16",
				scales,
				rows * k / 256 * 2,
			));
		}
		let attn = d.is_attn(l);
		let mut f32s = |n: &str, shape: Vec<usize>| {
			let len = shape.iter().product::<usize>() * 4;
			t.push((n.to_string(), "F32", shape, len));
		};
		f32s("mixer_norm", vec![d.w]);
		f32s("mlp_norm", vec![d.w]);
		if attn {
			f32s("attn.q_norm", vec![cardbuild::refm::DA]);
			f32s("attn.k_norm", vec![cardbuild::refm::DA]);
		} else {
			f32s("delta.conv", vec![d.nqkv(), CONV]);
			f32s("delta.dt_bias", vec![d.h]);
			f32s("delta.a_coef", vec![d.h]);
			f32s("delta.norm", vec![D]);
			f32s("delta.a.scale", vec![d.h]);
			f32s("delta.b.scale", vec![d.h]);
			for n in ["delta.a", "delta.b"] {
				t.push((n.into(), "I8", vec![d.h, d.w], d.h * d.w));
			}
		}
		layers.push(Layer {
			file: Dense::made(&card, path, t)?,
			small: None,
			fine: None,
		});
	}
	let head = vec![
		("norm".to_string(), "F32", vec![d.w], d.w * 4),
		(
			"lm_head".to_string(),
			Q3,
			vec![vocab, d.w],
			q3_bytes(vocab, d.w),
		),
	];
	Ok(Files {
		head: Dense::made(&card, path, head)?,
		card,
		d: d.into(),
		visits: (0..layers.len()).collect(),
		looped: None,
		layers,
		vocab,
		dflash: None,
		tables: None,
		loyal: Some(lo),
	})
}

/// `w` `[..][k]` in int8 with a scale per row.
fn int8(w: &[f32], k: usize) -> (Vec<u8>, Vec<u8>) {
	let (mut q, mut s) = (Vec::with_capacity(w.len()), Vec::new());
	for r in w.chunks_exact(k) {
		let m = r.iter().fold(1e-20f32, |m, v| m.max(v.abs())) / 127.0;
		q.extend(r.iter().map(|v| (v / m).round_ties_even() as i8 as u8));
		s.extend(m.to_le_bytes());
	}
	(q, s)
}

fn bytes(v: &[f32]) -> Vec<u8> {
	v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// What puts the file's matrices in order.
struct Put {
	card: Card,
	/// weights, scales, the head
	pipes: [Pipe; 3],
	/// the columns with the other sign, by width
	signs: Vec<(usize, Buf)>,
	/// a file's tensors as they are
	raw: Buf,
}

impl Put {
	fn new(card: &Card, lo: &Loyal, most: usize) -> Result<Put, String> {
		let mut signs = Vec::new();
		for (k, s) in &lo.map.signs {
			let word = |c: &[i8]| {
				let bit = |(i, &s): (usize, &i8)| ((s < 0) as u32) << i;
				c.iter().enumerate().map(bit).sum::<u32>()
			};
			let words: Vec<u32> = s.chunks(32).map(word).collect();
			signs.push((*k, card.upload(&words)?));
		}
		Ok(Put {
			card: card.clone(),
			pipes: [
				card.pipe(spv!("tn_put"), &[0])?,
				card.pipe(spv!("tn_put"), &[1])?,
				card.pipe(spv!("q3_put"), &[])?,
			],
			signs,
			raw: card.buf(most as u64, Mem::Vram)?,
		})
	}

	fn disp(&self, pipe: usize, push: Vec<u32>, x: usize, y: usize) -> Disp<'_> {
		Disp {
			pipe: &self.pipes[pipe],
			bufs: Vec::new(),
			push,
			grid: [x as u32, y as u32, 1],
			args: None,
		}
	}

	/// Fill `to`: the tensors `small` are ready, `staged` has those of `ms` at their offsets.
	fn fill(
		&self,
		lo: &Loyal,
		to: &Dense,
		(staged, ms): (&Pages, &[(Matrix, usize)]),
		small: &[(&str, Vec<u8>)],
	) -> Result<(), String> {
		to.put(small)?;
		let from = self
			.card
			.import(staged.ptr(), staged.bytes().len() as u64)?;
		let r = self
			.card
			.run_copy(&[(from, self.raw, vec![(0, 0, from.size)])]);
		self.card.free(from);
		r?;
		let mut ds = Vec::new();
		for (m, at) in ms {
			let (raw, w) = (self.raw.addr + *at as u64, to.tensor(m.name)?);
			let (rows, k) = (w.shape[0], w.shape[1]);
			if w.dtype == Q3 {
				let p = push(&[raw, w.addr], &[(k / 256) as u32]);
				ds.push(self.disp(2, p, k / 256, rows / 32));
				continue;
			}
			let signs = self.signs.iter().find(|s| s.0 == k);
			let signs = signs.ok_or("a width without signs")?.1.addr;
			let scale = to.tensor(&format!("{}.scale", m.name))?.addr;
			let v0 = m.heads.unwrap_or(rows);
			let n = [k, rows, v0, lo.map.dims.h / HK].map(|n| n as u32);
			let p = push(&[raw, signs, w.addr, scale], &n);
			ds.push(self.disp(0, p.clone(), k / 512, rows / 16));
			ds.push(self.disp(1, p, k / 256, rows / 32));
		}
		self.card.record(&ds, 1, false)?.run().map(|_| ())
	}
}

impl Drop for Put {
	fn drop(&mut self) {
		for (_, b) in self.signs.drain(..) {
			self.card.free(b);
		}
		self.card.free(self.raw);
		for p in self.pipes {
			self.card.drop_pipe(p);
		}
	}
}

/// The file's tensors `ms` one after the other, and where each starts.
fn read(lo: &Loyal, ms: Vec<Matrix>) -> Result<(Pages, Vec<(Matrix, usize)>), String> {
	let er = |e: std::io::Error| format!("{}: {e}", lo.path.display());
	let mut at = 0;
	let placed = ms.into_iter().map(|m| {
		let here = at;
		at += lo.g.tensors[m.tensor].byte_length().next_multiple_of(256);
		(m, here)
	});
	let mut placed: Vec<_> = placed.collect();
	let mut p = Pages::new(at)?;
	placed.sort_by_key(|(m, _)| lo.g.tensors[m.tensor].offset);
	let mut f = std::fs::File::open(&lo.path).map_err(er)?;
	for (m, at) in &placed {
		let t = &lo.g.tensors[m.tensor];
		f.seek(SeekFrom::Start(lo.g.data_offset + t.offset))
			.map_err(er)?;
		f.read_exact(&mut p.bytes_mut()[*at..][..t.byte_length()])
			.map_err(er)?;
	}
	Ok((p, placed))
}

/// The tensors of layer `l` that are not ternary.
fn small(lo: &Loyal, l: usize) -> Result<Vec<(&'static str, Vec<u8>)>, String> {
	let of = |(n, _, v): (&'static str, usize, Vec<f32>)| (n, bytes(&v));
	let mut v: Vec<_> = lo.small(l)?.into_iter().map(of).collect();
	if let Mixer::Delta(d) = &lo.map.layers[l].mixer {
		let names = [("delta.a", "delta.a.scale"), ("delta.b", "delta.b.scale")];
		for ((n, ns), i) in names.into_iter().zip([d.a, d.b]) {
			let (q, s) = int8(&lo.turned(i)?, lo.map.dims.w);
			v.extend([(n, q), (ns, s)]);
		}
	}
	Ok(v)
}

/// Read everything that [`open`] made room for.
pub fn load(f: &Files, lo: &Loyal) -> Result<(), String> {
	let _sp = span(|| "loyal: read".into());
	let head = || {
		vec![Matrix {
			name: "lm_head",
			tensor: lo.map.head,
			heads: None,
		}]
	};
	let size = |ms: Vec<Matrix>| -> usize {
		let n = |m: &Matrix| lo.g.tensors[m.tensor].byte_length().next_multiple_of(256);
		ms.iter()
			.map(n)
			.sum::<usize>()
			.next_multiple_of(Pages::ALIGN)
	};
	let nl = f.d.nl;
	let most = (0..nl).map(|l| size(matrices(lo, l))).max().unwrap_or(0);
	let put = Put::new(&f.card, lo, most.max(size(head())))?;
	let (next, one) = (AtomicUsize::new(0), Mutex::new(()));
	let work = || -> Result<(), String> {
		loop {
			// (the head, the largest, first)
			let i = next.fetch_add(1, Relaxed);
			if i > nl {
				return Ok(());
			}
			let (to, ms) = match i {
				0 => (&f.head, head()),
				_ => (&f.layers[i - 1].file, matrices(lo, i - 1)),
			};
			let (p, ms) = read(lo, ms)?;
			// (the card's queue and the host's pool take one thread at a time)
			let _one = one.lock().map_err(|_| "a reader panicked")?;
			let small = match i {
				0 => vec![("norm", bytes(&lo.floats(lo.map.norm)?))],
				_ => small(lo, i - 1)?,
			};
			put.fill(lo, to, (&p, &ms), &small)?;
		}
	};
	std::thread::scope(|s| {
		let t: Vec<_> = (0..READERS).map(|_| s.spawn(work)).collect();
		let done = |t: std::thread::ScopedJoinHandle<'_, _>| {
			t.join().map_err(|_| "a reader panicked".to_string())?
		};
		// (all of them end before the first error goes out)
		let r: Vec<Result<(), String>> = t.into_iter().map(done).collect();
		r.into_iter().collect()
	})
}

/// The token embeddings, Q2_K blocks.
pub fn embeddings(lo: &Loyal) -> Result<crate::embeds::Embeds, String> {
	let t = &lo.g.tensors[lo.map.embed];
	if t.ggml_type != GgmlType::Q2_K {
		return Err(format!("{}: not Q2_K", t.name));
	}
	Ok(crate::embeds::Embeds::q2_k(
		lo.bytes(lo.map.embed)?,
		lo.map.dims.w,
	))
}
