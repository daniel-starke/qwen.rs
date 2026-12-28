//! An image as the vision tower takes it: resized to whole tokens, cut into patches.

use imgio::pil::{resample, Filter};
use imgio::Image;
use vision::Grid;

use crate::config::{MERGE, PATCH, PLEN};

/// Pixels of a token's side.
pub const SIDE: usize = PATCH * MERGE;
/// Tokens of an image at least and at most. The checkpoint counts the pixels of two frames.
pub const LEAST: usize = 12544 / (2 * SIDE * SIDE);
pub const MOST: usize = 9_633_792 / (2 * SIDE * SIDE);
/// A side is so many times as long as the other one at most.
const RATIO: f64 = 200.0;

const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const DEVIATION: [f32; 3] = [0.26862954, 0.2613026, 0.2757771];

/// The grid of an image of these pixels, with `most` tokens at most, as `Glm46VImageProcessor`'s
/// `smart_resize` finds it.
pub fn grid(width: usize, height: usize, most: usize) -> Result<Grid, String> {
	if width == 0 || height == 0 {
		return Err("an image without pixels".into());
	}
	let side = SIDE as f64;
	let (mut h, mut w) = (height as f64, width as f64);
	if h < side || w < side {
		let s = (side / h).max(side / w);
		(h, w) = ((h * s).trunc(), (w * s).trunc());
	}
	let ratio = h.max(w) / h.min(w);
	if ratio > RATIO {
		return Err(format!(
			"an image of {width} x {height} pixels: one side is more than {RATIO} times the other"
		));
	}
	let whole = |v: f64, f: fn(f64) -> f64| f(v / side) as usize;
	// (Python rounds a half to the even number)
	let mut n = [h, w].map(|v| whole(v, f64::round_ties_even));
	let (least, most) = (LEAST, most.clamp(LEAST, MOST));
	let area = h * w / (side * side);
	if n[0] * n[1] > most {
		let s = (area / most as f64).sqrt();
		n = [h, w].map(|v| whole(v / s, f64::floor).max(1));
	} else if n[0] * n[1] < least {
		let s = (least as f64 / area).sqrt();
		n = [h, w].map(|v| whole(v * s, f64::ceil));
	}
	let [mh, mw] = n;
	Ok(Grid {
		width: mw * SIDE,
		height: mh * SIDE,
		gw: mw * MERGE,
		gh: mh * MERGE,
		mw,
		mh,
	})
}

/// The patches of `img` on `g`, `[g.patches()][3][PATCH][PATCH]`: a token's four one after the other, the
/// tokens row by row.
pub fn patches(img: &Image, g: &Grid) -> Vec<f32> {
	let from = (img.width, img.height);
	let px = resample(
		&img.rgb,
		3,
		from.0,
		from.1,
		g.width,
		g.height,
		Filter::Bicubic,
	);
	let value: Vec<[f32; 256]> = (0..3)
		.map(|c| std::array::from_fn(|v| (v as f32 / 255.0 - MEAN[c]) / DEVIATION[c]))
		.collect();
	let at = vision::patch_positions(g, MERGE);
	let mut out = vec![0f32; at.len() * PLEN];
	for (out, (row, col)) in out.chunks_exact_mut(PLEN).zip(at) {
		let first = (row as usize * PATCH * g.width + col as usize * PATCH) * 3;
		for y in 0..PATCH {
			let line = &px[first + y * g.width * 3..][..PATCH * 3];
			for (x, p) in line.chunks_exact(3).enumerate() {
				for c in 0..3 {
					out[(c * PATCH + y) * PATCH + x] = value[c][p[c] as usize];
				}
			}
		}
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Sizes in pixels (width, height) and the reference's grids of patches (rows, columns).
	#[test]
	fn grids_are_the_references() {
		for (size, want) in [
			((540, 666), (48, 38)),
			((843, 596), (42, 60)),
			((1080, 1080), (78, 78)),
			((399, 314), (22, 28)),
			((1700, 2200), (158, 122)),
			((1920, 1653), (118, 138)),
		] {
			let g = grid(size.0, size.1, MOST).unwrap();
			assert_eq!((g.gh, g.gw), want, "{size:?}");
		}
		// a cap of one's own
		let g = grid(1700, 2200, 1024).unwrap();
		assert!(g.tokens() <= 1024 && g.tokens() > 900);
		assert!(grid(0, 5, MOST).is_err() && grid(6000, 28, MOST).is_err());
	}

	#[test]
	fn a_patch_has_its_own_pixels() {
		// (the red channel says the column of patches, the green one the row)
		let (w, h) = (4 * SIDE, 2 * SIDE);
		let rgb = (0..h)
			.flat_map(|y| (0..w).flat_map(move |x| [(x / PATCH) as u8, (y / PATCH) as u8, 0]));
		let img = Image::from_rgb(w, h, rgb.collect()).unwrap();
		let g = grid(w, h, MOST).unwrap();
		assert_eq!((g.width, g.height), (w, h));
		let p = patches(&img, &g);
		let back = |v: f32, c: usize| ((v * DEVIATION[c] + MEAN[c]) * 255.0).round() as u32;
		for (p, (r, c)) in p.chunks_exact(PLEN).zip(vision::patch_positions(&g, MERGE)) {
			let n = PATCH * PATCH;
			assert!(p[..n].iter().all(|&v| back(v, 0) == c));
			assert!(p[n..2 * n].iter().all(|&v| back(v, 1) == r));
		}
	}
}
