//! Loyal-6GB's float model on the card: the 27B's forward ([`Net`]) on the file's weights in f32,
//! the ternary matrices as stored (`W H D`) with their signs multiplied into the columns, so that a
//! matrix reads its input in the transform's basis, `H x` in blocks of [`HAD`] ([`Net::fold`]).
//! The decay and strength projections, which are not folded, are multiplied by `H` for that. Rows
//! of value heads come in the checkpoint's grouped order. Reference points ([`write_ref`]) are laid
//! out as the 27B's ([`crate::qwen35`]), without the MTP layer's files, with the output head in
//! `head.f32` (the file's Q3_K values exactly).

use std::path::{Path, PathBuf};
use std::time::Instant;

use gguf::{dequant, GgufFile};

use super::{Map, Mixer, HAD};
use crate::la;
use crate::qwen35::{self as q, Act, Head, Net, Small, Text};
use crate::refm::{self, CONV, D, HK};

/// A Loyal-6GB file, its tensors mapped.
pub struct Loyal {
	pub path: PathBuf,
	pub g: GgufFile,
	pub map: Map,
}

/// `f(i, part)` for the parts of `PART` values of `y`, on all threads.
fn par_parts(y: &mut [f32], part: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
	let (p, n) = (y.as_mut_ptr() as usize, y.len());
	quant::par_for(n.div_ceil(part), |i| {
		let len = part.min(n - i * part);
		// SAFETY: a part is one task's
		let y = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(i * part), len) };
		f(i, y);
	});
}

/// The rows `[h hd][k]` of `x`, value heads of `hd` rows in llama.cpp's tiled order (head `r HK + j`
/// is the `r`-th of key head `j`), in the grouped order (`j rep + r`).
pub fn grouped(x: &[f32], h: usize, hd: usize) -> Vec<f32> {
	let (k, rep) = (x.len() / (h * hd), h / HK);
	let mut y = vec![0f32; x.len()];
	for g in 0..h {
		let t = (g % rep) * HK + g / rep;
		y[g * hd * k..][..hd * k].copy_from_slice(&x[t * hd * k..][..hd * k]);
	}
	y
}

impl Loyal {
	pub fn open(path: &Path) -> Result<Loyal, String> {
		let g = gguf::parse_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
		let map = Map::of(&g)?;
		Ok(Loyal {
			path: path.into(),
			g,
			map,
		})
	}

	/// The bytes of tensor `i`.
	pub fn bytes(&self, i: usize) -> Result<Vec<u8>, String> {
		let t = &self.g.tensors[i];
		self.g
			.read_tensor_bytes(&self.path, t)
			.map_err(|e| format!("{}: {}: {e}", self.path.display(), t.name))
	}

	/// Tensor `i`'s values.
	pub fn floats(&self, i: usize) -> Result<Vec<f32>, String> {
		const PART: usize = 1 << 18;
		let (t, b) = (&self.g.tensors[i], self.bytes(i)?);
		let ty = t.ggml_type;
		let per = PART / ty.block_elements() * ty.block_bytes();
		let mut y = vec![0f32; t.num_elements()];
		par_parts(&mut y, PART, |i, y| {
			let b = &b[i * per..][..y.len() / ty.block_elements() * ty.block_bytes()];
			dequant::into(ty, b, y).expect("a type the map takes");
		});
		Ok(y)
	}

	/// Ternary matrix `i` `[n][k]` with its signs in the columns: `W H` of the checkpoint's `W`.
	fn folded(&self, i: usize) -> Result<Vec<f32>, String> {
		let k = self.g.tensors[i].dims[0] as usize;
		let (mut w, s) = (self.floats(i)?, self.map.signs_of(k));
		par_parts(&mut w, 64 * k, |_, w| {
			for r in w.chunks_exact_mut(k) {
				r.iter_mut().zip(s).for_each(|(w, &s)| *w *= s as f32);
			}
		});
		Ok(w)
	}

	/// A delta-net's projection `i` `[h][w]`, which the file does not fold, in the transform's basis.
	pub fn turned(&self, i: usize) -> Result<Vec<f32>, String> {
		let d = &self.map.dims;
		let mut w = grouped(&self.floats(i)?, d.h, 1);
		la::fwht_rows(&mut w, d.w, HAD);
		Ok(w)
	}

	/// The matrices of layer `l`, as [`q::matrices`] lists them.
	pub fn matrices(&self, l: usize) -> Result<Vec<Vec<f32>>, String> {
		let (d, ly) = (self.map.dims, &self.map.layers[l]);
		let mut out = match &ly.mixer {
			Mixer::Attn(a) => vec![
				self.folded(a.q)?,
				self.folded(a.k)?,
				self.folded(a.v)?,
				self.folded(a.o)?,
			],
			Mixer::Delta(m) => {
				let mut qkv = self.folded(m.qkv)?;
				let v0 = 2 * HK * D * d.w;
				let v = grouped(&qkv[v0..], d.h, D);
				qkv[v0..].copy_from_slice(&v);
				vec![
					qkv,
					grouped(&self.folded(m.z)?, d.h, D),
					self.turned(m.a)?,
					self.turned(m.b)?,
					self.folded(m.out)?,
				]
			}
		};
		for i in [ly.gate, ly.up, ly.down] {
			out.push(self.folded(i)?);
		}
		Ok(out)
	}

	/// What layer `l` has beside its matrices, as [`Net`] takes it.
	pub fn small(&self, l: usize) -> Result<Small, String> {
		let (d, ly) = (self.map.dims, &self.map.layers[l]);
		let attn = matches!(ly.mixer, Mixer::Attn(_));
		let mut v = Vec::new();
		match &ly.mixer {
			Mixer::Attn(a) => {
				for i in [a.norm, ly.ff_norm, a.q_norm, a.k_norm] {
					v.push(self.floats(i)?);
				}
			}
			Mixer::Delta(m) => {
				let mut conv = self.floats(m.conv)?;
				let v0 = 2 * HK * D * CONV;
				let g = grouped(&conv[v0..], d.h, D);
				conv[v0..].copy_from_slice(&g);
				v.push(self.floats(m.norm)?);
				v.push(self.floats(ly.ff_norm)?);
				v.push(conv);
				v.push(grouped(&self.floats(m.dt_bias)?, d.h, 1));
				v.push(grouped(&self.floats(m.a_neg)?, d.h, 1));
				v.push(self.floats(m.ssm_norm)?);
			}
		}
		Ok(q::small_names(&d, attn)
			.into_iter()
			.zip(v)
			.map(|((n, k), v)| (n, k, v))
			.collect())
	}

	/// The embeddings `[ids][w]`.
	pub fn embeddings(&self, ids: impl Iterator<Item = u32>) -> Result<Vec<f32>, String> {
		let (w, t) = (self.map.dims.w, self.map.embed);
		let b = self.bytes(t)?;
		let ty = self.g.tensors[t].ggml_type;
		let row = w / ty.block_elements() * ty.block_bytes();
		let mut x = Vec::new();
		for i in ids {
			let at = x.len();
			x.resize(at + w, 0.0);
			let at_b = i as usize * row;
			let b = b.get(at_b..at_b + row).ok_or("an id past the vocabulary")?;
			dequant::into(ty, b, &mut x[at..]).expect("Q2_K");
		}
		Ok(x)
	}

	/// The final norm of the hidden states `x` `[s][w]`: the head's input.
	pub fn final_norm(&self, x: &[f32]) -> Result<Vec<f32>, String> {
		Ok(refm::rmsnorm(
			x,
			self.map.dims.w,
			&self.floats(self.map.norm)?,
		))
	}

	/// [`Net`] for the file's matrices.
	pub fn net(&self) -> Result<Net, String> {
		let mut net = Net::new(self.map.dims)?;
		net.fold = Some(HAD);
		Ok(net)
	}

	/// Layer `l` in VRAM, for texts of up to `most` positions.
	pub(crate) fn put(
		&self,
		net: &mut Net,
		l: usize,
		most: usize,
	) -> Result<(q::Consts, q::Weights), String> {
		let c = net.consts(&self.small(l)?, most)?;
		let ms = self.matrices(l)?;
		let w = ms.iter().map(|m| Ok((net.g().put(m)?, 0)));
		Ok((c, w.collect::<Result<_, String>>()?))
	}
}

/// Write the reference points of `texts` to `out`.
pub fn write_ref(
	lo: &Loyal,
	out: &Path,
	texts: &[Text],
	log: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let er = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
	let short = |t: &Text| t.ids.len() <= q::SHORT;
	let d = lo.map.dims;
	let mut xs = Vec::new();
	for t in texts {
		let dir = out.join(&t.name);
		std::fs::create_dir_all(&dir).map_err(|e| er(&dir, e))?;
		let list = |f: &str, v: Vec<String>| {
			let p = dir.join(f);
			std::fs::write(&p, v.join(" ") + "\n").map_err(|e| er(&p, e))
		};
		list("ids.txt", t.ids.iter().map(u32::to_string).collect())?;
		if t.scored.len() < t.ids.len() {
			let on = |i| (t.scored.binary_search(&i).is_ok() as u8).to_string();
			list("scored.txt", (0..t.ids.len()).map(on).collect())?;
		}
		let x = lo.embeddings(t.ids.iter().copied())?;
		if short(t) {
			q::put(&dir.join("X.f32"), &x)?;
		}
		xs.push(x);
	}
	let most = texts.iter().map(|t| t.ids.len()).max().ok_or("no text")?;
	let mut net = lo.net()?;
	for l in 0..d.nl {
		let t0 = Instant::now();
		let mark = net.g().mark();
		let (c, w) = lo.put(&mut net, l, most)?;
		for (t, x) in texts.iter().zip(&mut xs) {
			net.layer(&c, &w, &[Act::Float; 4], x, None)?;
			if short(t) {
				q::put(&out.join(&t.name).join(format!("L{l}.f32")), x)?;
			}
		}
		net.g().reset(&mark);
		log(&format!("layer {l}: {:.1} s", t0.elapsed().as_secs_f64()));
	}
	for (t, x) in texts.iter().zip(&xs) {
		q::put(&out.join(&t.name).join("H.f32"), &lo.final_norm(x)?)?;
	}
	q::put(&out.join("head.f32"), &lo.floats(lo.map.head)?)?;
	let p = out.join("config.json");
	std::fs::write(&p, d.config_json()).map_err(|e| er(&p, e))
}

/// The reference points `dir` against the simulation of an engine with int8 inputs (`acts`: one
/// scale per row or per block of the transform) on `texts`: each layer alone on the reference's input
/// of the short text `alone`, and the whole model. With `base`, the reference points of the
/// checkpoint Loyal-6GB comes from on the same texts, also the reference against those.
pub fn check(
	lo: &Loyal,
	dir: &Path,
	(texts, alone): (&[&str], &str),
	acts: &[Act],
	base: Option<&Path>,
	say: &mut dyn FnMut(&str),
) -> Result<(), String> {
	let texts = texts.iter().map(|t| Text::open(dir, t));
	let texts = texts.collect::<Result<Vec<_>, _>>()?;
	let pieces: Vec<usize> = texts.iter().map(|t| t.ids.len()).collect();
	let d = lo.map.dims;
	let most = *pieces.iter().max().ok_or("no text")?;
	let x = lo.embeddings(texts.iter().flat_map(|t| t.ids.iter().copied()))?;
	let mut xs: Vec<Vec<f32>> = acts.iter().map(|_| x.clone()).collect();
	let mut net = lo.net()?;
	let mut want = q::get(&dir.join(alone).join("X.f32"))?;
	let mut worst = vec![0f64; acts.len()];
	for l in 0..d.nl {
		let mark = net.g().mark();
		let (c, ws) = lo.put(&mut net, l, most.max(want.len() / d.w))?;
		let x = std::mem::replace(
			&mut want,
			q::get(&dir.join(alone).join(format!("L{l}.f32")))?,
		);
		let off = |a: &[f32], b: &[f32]| -> f64 {
			a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum()
		};
		let mut line = format!("layer {l:2}");
		for (i, &a) in acts.iter().enumerate() {
			let mut y = x.clone();
			net.layer(&c, &ws, &[a; 4], &mut y, None)?;
			let e = (off(&y, &want) / off(&x, &want)).sqrt();
			line += &format!("  {a:?} {e:.4}");
			worst[i] = worst[i].max(e);
			let mut rest = &mut xs[i][..];
			for &n in &pieces {
				let (a1, b) = rest.split_at_mut(n * d.w);
				net.layer(&c, &ws, &[a; 4], a1, None)?;
				rest = b;
			}
		}
		say(&line);
		net.g().reset(&mark);
	}
	say(&format!("each layer alone, at most: {worst:.4?}"));
	let head = Head::read(dir)?;
	let rows_of = |texts: &[Text]| {
		let (mut rows, mut counts, mut at) = (Vec::new(), Vec::new(), 0);
		for t in texts {
			let had = rows.len();
			rows.extend(t.scored.iter().map(|r| at + r));
			counts.push(rows.len() - had);
			at += t.ids.len();
		}
		(rows, counts)
	};
	let (rows, counts) = rows_of(&texts);
	let mut p = Vec::new();
	for t in &texts {
		p.extend(q::get(&dir.join(&t.name).join("H.f32"))?);
	}
	let hs: Vec<Vec<f32>> = xs
		.iter()
		.map(|x| lo.final_norm(x))
		.collect::<Result<_, _>>()?;
	let qs: Vec<&[f32]> = hs.iter().map(|h| &h[..]).collect();
	let k = net.kl(&head, None, &p, &qs, &rows)?;
	let mut tell = |what: &str, k: &[(f64, bool)]| {
		let mut k = k;
		for (t, &n) in texts.iter().zip(&counts) {
			let (a, b) = k.split_at(n);
			say(&format!("{what}  {:6} {}", t.name, refpts_kl(a)));
			k = b;
		}
	};
	for (a, k) in acts.iter().zip(&k) {
		tell(&format!("{a:?}"), k);
	}
	if let Some(base) = base {
		let bf = Head::read(base)?;
		let mut b = Vec::new();
		for t in &texts {
			let bt = Text::open(base, &t.name)?;
			if bt.ids != t.ids {
				return Err(format!("{}: other ids in {}", t.name, base.display()));
			}
			b.extend(q::get(&base.join(&t.name).join("H.f32"))?);
		}
		let k = net.kl(&bf, Some(&head.floats()), &b, &[&p], &rows)?;
		tell("against the checkpoint", &k[0]);
	}
	Ok(())
}

fn refpts_kl(k: &[(f64, bool)]) -> crate::flash::refpts::Kl {
	crate::flash::refpts::Kl::of(k)
}
