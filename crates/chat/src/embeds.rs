//! The embeddings of a sequence's tokens: the model's table, and an image's from the vision tower.

use std::path::Path;

use cardbuild::flash::mrope::Img;
use cardbuild::half::f16_bits;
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

pub struct Embeds {
	/// `[vocab][w]` f16
	table: Pages,
	/// bytes of a row
	row: usize,
	/// the first positions of the images that were given last, and their embeddings, f16
	given: Vec<(usize, Vec<u8>)>,
}

impl Embeds {
	/// The table `[vocab][w]` in the file `p`.
	pub fn read(p: &Path, vocab: usize, w: usize) -> Result<Embeds, String> {
		let len = vocab * w * 2;
		if std::fs::metadata(p).map_or(0, |m| m.len()) != len as u64 {
			return Err(format!("{}: not [{vocab}][{w}] f16", p.display()));
		}
		Ok(Embeds {
			table: read_direct(p, 0, len)?,
			row: w * 2,
			given: Vec::new(),
		})
	}

	/// That of the token `t` at position `pos`: an image's, if it is one's.
	pub fn row(&self, t: u32, pos: usize) -> &[u8] {
		let of = |(at, v): &'_ (usize, Vec<u8>)| {
			let i = pos.checked_sub(*at)? * self.row;
			(i < v.len()).then_some(i)
		};
		match self.given.iter().find_map(|g| Some((g, of(g)?))) {
			Some((g, i)) => &g.1[i..][..self.row],
			None => &self.table.bytes()[t as usize * self.row..][..self.row],
		}
	}

	/// Those of the tokens `ids`, from position `pos` on, to `to`, mapped memory.
	pub fn write(&self, ids: impl Iterator<Item = u32>, pos: usize, to: &mut [u8]) {
		for ((t, p), to) in ids.zip(pos..).zip(to.chunks_exact_mut(self.row)) {
			to.copy_from_slice(self.row(t, p));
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
