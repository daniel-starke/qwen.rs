//! Where the positions of a sequence with images stand in the rotary embedding.

/// An image's run of `gw * gh` positions from `start` on, row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Img {
	pub start: usize,
	pub gw: usize,
	pub gh: usize,
}

impl Img {
	/// Its positions.
	pub fn tokens(&self) -> usize {
		self.gw * self.gh
	}
}

/// The MRoPE coordinates (t, h, w) of sequence position `p` after the
/// images `imgs`: text advances all three together; an image's positions
/// share one `t`, `h` / `w` are that plus the token's row / column, and the
/// text after it resumes one past the largest coordinate it used (as
/// `crate::engine`'s `mm_positions`). The rotary pair `i` turns by coordinate
/// `i % 3`.
pub fn mrope(imgs: &[Img], p: usize) -> [u32; 3] {
	let mut shift = 0;
	for im in imgs {
		if p < im.start {
			break;
		}
		let n = im.tokens();
		if p < im.start + n {
			let (b, i) = (im.start - shift, p - im.start);
			return [b, b + i / im.gw, b + i % im.gw].map(|v| v as u32);
		}
		shift += n - im.gw.max(im.gh);
	}
	[(p - shift) as u32; 3]
}

/// Images as they are kept in a saved state, and back.
pub fn to_bytes(imgs: &[Img]) -> Vec<u8> {
	imgs.iter()
		.flat_map(|im| [im.start, im.gw, im.gh])
		.flat_map(|v| (v as u64).to_le_bytes())
		.collect()
}

/// [`to_bytes`] back; none if they are not the images of `pos` positions.
pub fn from_bytes(b: &[u8], pos: usize) -> Option<Vec<Img>> {
	let v: Vec<usize> = b
		.chunks(8)
		.map(|c| Some(u64::from_le_bytes(c.try_into().ok()?) as usize))
		.collect::<Option<_>>()?;
	let (mut at, mut out) = (0, Vec::new());
	for c in v.chunks(3) {
		let &[start, gw, gh] = c else { return None };
		let end = start.checked_add(gw.checked_mul(gh)?)?;
		if end == start || start < at || end > pos {
			return None;
		}
		at = end;
		out.push(Img { start, gw, gh });
	}
	Some(out)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The coordinates of every position equal the 27B engine's
	/// `mm_positions` (the model's `build_image_prompt`).
	#[test]
	fn image_positions_match_the_27b_engine() {
		for (n, spans) in [(6, vec![(1, 2, 2)]), (12, vec![(2, 3, 2), (9, 1, 2)])] {
			let (want, _) = crate::engine::mm_positions(0, n, &spans).unwrap();
			let imgs: Vec<Img> = spans
				.iter()
				.map(|&(start, gw, gh)| Img { start, gw, gh })
				.collect();
			for (p, w) in want.iter().enumerate() {
				assert_eq!(mrope(&imgs, p), w.map(|v| v as u32), "position {p}");
			}
		}
		assert_eq!(mrope(&[], 7), [7; 3]);
	}

	#[test]
	fn saved_images_come_back() {
		let im = |start, gw, gh| Img { start, gw, gh };
		let v = vec![im(2, 3, 2), im(9, 1, 2)];
		let b = to_bytes(&v);
		assert_eq!(from_bytes(&b, 11), Some(v));
		assert_eq!(from_bytes(&[], 0), Some(Vec::new()));
		// behind the end, cut off, of no size, one in the other
		assert_eq!(from_bytes(&b, 10), None);
		assert_eq!(from_bytes(&b[..40], 11), None);
		assert_eq!(from_bytes(&to_bytes(&[im(2, 0, 2)]), 11), None);
		assert_eq!(from_bytes(&to_bytes(&[im(2, 3, 2), im(7, 1, 1)]), 11), None);
	}
}
