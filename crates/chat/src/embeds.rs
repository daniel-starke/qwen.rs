//! The embeddings of a sequence's tokens: the model's table, and an image's from the vision tower.

use std::path::Path;

use cardbuild::filemap::FileMap;
use cardbuild::flash::mrope::Img;
use cardbuild::half::f16_bits;
use gguf::dequant;
use offload::card::Pages;

use crate::weights::read_direct;

/// An image in the tokens of a call: its run of placeholder tokens and the
/// tower's embeddings that take their place.
pub struct ImageSpan<'a> {
	/// Index of the run's first token.
	pub start: usize,
	/// The merged grid: the run is `grid_w * grid_h` tokens, row by row.
	pub grid_w: usize,
	pub grid_h: usize,
	/// `[grid_w * grid_h][width]`, the text model's width.
	pub emb: &'a [f32],
}

/// The model's table `[vocab][w]`.
enum Table {
	/// f16
	Half(Pages),
	/// the same in its file, of which only the rows that are looked up are read
	Mapped(FileMap),
	/// Q2_K blocks, whose values become f16 when they are looked up
	Q2k(Vec<u8>),
}

pub struct Embeds {
	table: Table,
	/// bytes of a row
	row: usize,
	/// the first positions of the images that were given last, and their embeddings, f16
	given: Vec<(usize, Vec<u8>)>,
}

impl Embeds {
	/// The table `[vocab][w]` in the file `p`, `whole` or as it is needed: for texts that are short
	/// against the table.
	pub fn read(p: &Path, vocab: usize, w: usize, whole: bool) -> Result<Embeds, String> {
		let len = vocab * w * 2;
		let file = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
		if file.metadata().map_or(0, |m| m.len()) != len as u64 {
			return Err(format!("{}: not [{vocab}][{w}] f16", p.display()));
		}
		let map = if whole { None } else { FileMap::new(&file) };
		Ok(Embeds {
			table: match map {
				Some(m) => Table::Mapped(m),
				None => Table::Half(read_direct(p, 0, len)?),
			},
			row: w * 2,
			given: Vec::new(),
		})
	}

	/// A table of rows of `w` values in Q2_K blocks.
	pub fn q2_k(table: Vec<u8>, w: usize) -> Embeds {
		Embeds {
			table: Table::Q2k(table),
			row: w * 2,
			given: Vec::new(),
		}
	}

	/// That of the token `t` at position `pos` to `to`: an image's, if it is one's.
	fn put(&self, t: u32, pos: usize, to: &mut [u8]) {
		let of = |(at, v): &'_ (usize, Vec<u8>)| {
			let i = pos.checked_sub(*at)? * self.row;
			(i < v.len()).then_some(i)
		};
		if let Some((g, i)) = self.given.iter().find_map(|g| Some((g, of(g)?))) {
			return to.copy_from_slice(&g.1[i..][..self.row]);
		}
		match &self.table {
			Table::Half(b) => to.copy_from_slice(&b.bytes()[t as usize * self.row..][..self.row]),
			Table::Mapped(b) => to.copy_from_slice(&b.bytes()[t as usize * self.row..][..self.row]),
			Table::Q2k(b) => {
				let (n, bytes) = (
					self.row / 2 / gguf::QK_K,
					gguf::GgmlType::Q2_K.block_bytes(),
				);
				let row = b[t as usize * n * bytes..].chunks_exact(bytes);
				for (b, to) in row.zip(to.chunks_exact_mut(2 * gguf::QK_K)) {
					let (mut levels, mut y) = ([0u16; 64], [0u16; gguf::QK_K]);
					quant::attn::f32_to_f16_slice(&dequant::q2_k_levels(b), &mut levels);
					dequant::q2_k_block(b, &levels, &mut y);
					to.copy_from_slice(&y.map(u16::to_le_bytes).concat());
				}
			}
		}
	}

	/// The table's rows of these tokens, f16, if it has them so.
	pub fn rows(&self, tokens: &std::ops::Range<usize>) -> Option<&[u8]> {
		let r = tokens.start * self.row..tokens.end * self.row;
		match &self.table {
			Table::Half(b) => b.bytes().get(r),
			Table::Mapped(b) => {
				b.prefetch(std::iter::once((r.start, r.len())));
				b.bytes().get(r)
			}
			Table::Q2k(_) => None,
		}
	}

	/// Those of the tokens `ids`, from position `pos` on, to `to`, mapped memory.
	pub fn write(&self, ids: impl Iterator<Item = u32>, pos: usize, to: &mut [u8]) {
		for ((t, p), to) in ids.zip(pos..).zip(to.chunks_exact_mut(self.row)) {
			self.put(t, p, to);
		}
	}

	/// The images of the `n` tokens from position `pos` on.
	pub fn give(
		&mut self,
		pos: usize,
		n: usize,
		spans: &[ImageSpan<'_>],
	) -> Result<Vec<Img>, String> {
		let (w, mut at) = (self.row / 2, 0);
		let (mut images, mut given) = (Vec::new(), Vec::new());
		for s in spans {
			let k = s.grid_w * s.grid_h;
			if k == 0 || s.start < at || s.start + k > n || s.emb.len() != k * w {
				return Err(format!(
					"an image of {} x {} tokens and {} values at {} of {n} tokens",
					s.grid_w,
					s.grid_h,
					s.emb.len(),
					s.start,
				));
			}
			at = s.start + k;
			images.push(Img {
				start: pos + s.start,
				gw: s.grid_w,
				gh: s.grid_h,
			});
			let emb = s.emb.iter().flat_map(|&v| f16_bits(v as f64).to_le_bytes());
			given.push((pos + s.start, emb.collect()));
		}
		self.given.extend(given);
		Ok(images)
	}

	/// Images whose embeddings are kept.
	pub fn held(&self) -> usize {
		self.given.len()
	}

	/// Forget the first `n` of them.
	pub fn forget(&mut self, n: usize) {
		self.given.drain(..n);
	}

	/// Forget those from position `pos` on.
	pub fn cut(&mut self, pos: usize) {
		self.given.retain(|g| g.0 < pos);
	}

	pub fn clear(&mut self) {
		self.given.clear();
	}
}
