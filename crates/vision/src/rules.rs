//! How a tower wants its images prepared: the grid they are resized to, the filter for that, and
//! the places of the patches in the learned position grid.

use imgio::pil::{resample, Filter};
use imgio::Image;

use super::preprocess::{patches_of, smart_resize, Grid};
use super::{tower, VisionConfig};

/// The families of towers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Rules {
	/// Qwen3-VL's: [`smart_resize`], a bicubic filter, [`tower::position_embedding`]
	#[default]
	Qwen,
	/// Muse-Glimmer's: [`closest`], a Lanczos filter, [`sampled`]
	Muse,
}

impl Rules {
	/// Their name in a tower's configuration.
	pub fn name(self) -> &'static str {
		match self {
			Rules::Qwen => "qwen",
			Rules::Muse => "muse",
		}
	}

	pub fn of(name: &str) -> Option<Rules> {
		[Rules::Qwen, Rules::Muse]
			.into_iter()
			.find(|r| r.name() == name)
	}

	/// The grid of an image of `width` x `height` pixels: `patch * merge` pixels a side of a token,
	/// `least` to `most` tokens.
	pub fn grid(
		self,
		[width, height]: [usize; 2],
		[patch, merge]: [usize; 2],
		[least, most]: [usize; 2],
	) -> Result<Grid, String> {
		match self {
			Rules::Qwen => smart_resize(width, height, patch, merge, least, most.max(1)),
			Rules::Muse => closest([width, height], [patch, merge], most.max(1)),
		}
	}

	/// `img` resized to `g`: per patch, block of `merge` x `merge` after block, its normalized
	/// `[3][patch][patch]`.
	pub fn patches(self, c: &VisionConfig, img: &Image, g: &Grid) -> Vec<f32> {
		let resized = match self {
			Rules::Qwen => img.resized(g.width, g.height),
			Rules::Muse => {
				let (w, h) = (g.width, g.height);
				let rgb = resample(&img.rgb, 3, img.width, img.height, w, h, Filter::Lanczos);
				Image {
					width: w,
					height: h,
					rgb,
				}
			}
		};
		patches_of(&resized, g, c.patch_size, c.merge_size, c.mean, c.std)
	}

	/// The position embeddings of these patches, `[patches][n_embd]`, from the learned grid.
	pub fn positions(self, c: &VisionConfig, grid: &[f32], g: &Grid) -> Vec<f32> {
		match self {
			Rules::Qwen => tower::position_embedding(c, grid, g),
			Rules::Muse => sampled(c, grid, g),
		}
	}
}

/// The grid of whole tokens whose sides are as near as possible to the image's in proportion, among the
/// four around its size, or around the largest it may have. Of two that are as good (a square image
/// has them) the larger one; the reference takes the one that its hash table has first.
pub fn closest(
	[width, height]: [usize; 2],
	[patch, merge]: [usize; 2],
	most: usize,
) -> Result<Grid, String> {
	if width == 0 || height == 0 {
		return Err("vision: zero-sized image".into());
	}
	let side = (patch * merge) as f64;
	let (mut h, mut w) = (height as f64 / side, width as f64 / side);
	let ratio = w / h;
	if h * w > most as f64 {
		h = (most as f64 / ratio).sqrt();
		w = h * ratio;
	}
	let want = height as f64 / width as f64;
	let mut best: Option<(f64, usize, usize)> = None;
	for r in [h.floor(), h.ceil()].map(|v| v as usize) {
		for c in [w.floor(), w.ceil()].map(|v| v as usize) {
			if r == 0 || c == 0 || r * c > most {
				continue;
			}
			let off = (r as f64 / c as f64 - want).abs();
			if best.is_none_or(|(o, br, bc)| off < o || (off == o && r * c > br * bc)) {
				best = Some((off, r, c));
			}
		}
	}
	// (one side is less than a token, and the other one more than `most`)
	let (mh, mw) = best.map_or_else(
		|| match h < w {
			true => (1, most),
			false => (most, 1),
		},
		|b| (b.1, b.2),
	);
	Ok(Grid {
		width: mw * patch * merge,
		height: mh * patch * merge,
		gw: mw * merge,
		gh: mh * merge,
		mw,
		mh,
	})
}

/// The learned grid `[side][side][n_embd]` as an image, sampled at the patches' centers: bilinear, zeros
/// around it (`grid_sample` without `align_corners`).
pub fn sampled(c: &VisionConfig, grid: &[f32], g: &Grid) -> Vec<f32> {
	let (e, side) = (c.n_embd, c.n_pos.isqrt());
	// (in f32, as the reference has it)
	let axis = |n: usize| -> Vec<[(usize, f32); 2]> {
		let at = |i: usize| {
			let v = (i as f32 + 0.5) * side as f32 / n as f32 - 0.5;
			let lo = v.floor();
			let tap = |o: f32| {
				let (t, w) = (lo + o, 1.0 - (v - lo - o).abs());
				match (0.0..side as f32).contains(&t) {
					true => (t as usize, w),
					false => (0, 0.0),
				}
			};
			[tap(0.0), tap(1.0)]
		};
		(0..n).map(at).collect()
	};
	let (rows, cols) = (axis(g.gh), axis(g.gw));
	let hw = super::patch_positions(g, c.merge_size);
	let mut out = vec![0f32; hw.len() * e];
	let to = out.as_mut_ptr() as usize;
	quant::par_for(hw.len(), |i| {
		// SAFETY: task i owns row i
		let to = unsafe { std::slice::from_raw_parts_mut((to as *mut f32).add(i * e), e) };
		let (r, c) = hw[i];
		for (y, a) in rows[r as usize] {
			for (x, b) in cols[c as usize] {
				let w = a * b;
				if w != 0.0 {
					let from = &grid[(y * side + x) * e..][..e];
					to.iter_mut().zip(from).for_each(|(o, v)| *o += w * v);
				}
			}
		}
	});
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Sizes in pixels and the grids of tokens that the reference gives them.
	#[test]
	fn the_closest_grid_is_the_references() {
		for (size, most, want) in [
			([1920, 1080], 4096, (69, 39)),
			([1920, 1080], 1024, (42, 24)),
			([1400, 260], 4096, (50, 9)),
			([330, 1500], 4096, (12, 54)),
			([700, 420], 4096, (25, 15)),
			([47, 19], 4096, (2, 1)),
			([1024, 1024], 256, (16, 16)),
			([1024, 1024], 1000, (31, 31)),
			([1024, 1024], 64, (8, 8)),
			([2048, 2048], 4096, (64, 64)),
		] {
			let g = closest(size, [14, 2], most).unwrap();
			assert_eq!((g.mw, g.mh), want, "{size:?} in {most}");
			assert_eq!((g.width, g.gh), (want.0 * 28, want.1 * 2));
		}
		// as good: 36 x 36 and 37 x 37
		assert_eq!(closest([1024, 1024], [14, 2], 4096).unwrap().mw, 37);
		// thinner than a token
		let g = closest([90_000, 20], [14, 2], 64).unwrap();
		assert_eq!((g.mw, g.mh), (64, 1));
		assert!(closest([0, 5], [14, 2], 64).is_err());
	}

	/// A grid whose values are its places: the samples are the patches', less towards the edges, where
	/// the zeros around it count.
	#[test]
	fn a_patch_reads_the_grid_at_its_own_row_and_column() {
		let c = VisionConfig {
			n_embd: 2,
			n_pos: 16,
			merge_size: 2,
			patch_size: 14,
			..VisionConfig::default()
		};
		let table: Vec<f32> = (0..16)
			.flat_map(|i| [1.0 + (i / 4) as f32, 1.0 + (i % 4) as f32])
			.collect();
		// 4 rows and 8 columns of patches: the rows' centers are the grid's
		let g = closest([112, 56], [14, 2], 64).unwrap();
		assert_eq!((g.gh, g.gw), (4, 8));
		let p = sampled(&c, &table, &g);
		for (i, (r, k)) in crate::patch_positions(&g, 2).into_iter().enumerate() {
			let x = (k as f32 + 0.5) / 2.0 - 0.5;
			let edge = if k == 0 || k == 7 { 0.75 } else { 1.0 };
			let col = match k {
				0 => 0.75,
				7 => 0.75 * 4.0,
				_ => 1.0 + x,
			};
			let want = [(1.0 + r as f32) * edge, col];
			for (a, b) in p[i * 2..][..2].iter().zip(want) {
				assert!((a - b).abs() < 1e-6, "row {r}, column {k}: {a} {b}");
			}
		}
	}
}
