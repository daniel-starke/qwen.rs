//! How high the letters of an image are, by its connected pieces of ink: the model misreads small ones, so that
//! an image with these is shown to it enlarged.

use imgio::Image;

use crate::regions::{light, INK};

/// Pixels that small letters without their tails should have at least: those of 10 points at 200 dots an inch.
/// An image is enlarged so many times at most.
const HIGH: f64 = 13.0;
const ZOOM: f64 = 4.0;
/// How far from the background's brightness ink is at least.
const FAINT: u8 = 24;

/// How much larger the model sees `img` than it is.
pub fn zoom(img: &Image) -> f64 {
	height(img).map_or(1.0, |h| (HIGH / h as f64).clamp(1.0, ZOOM))
}

/// A connected piece of ink: its first and last row and column, and its pixels.
#[derive(Clone, Copy)]
struct Piece {
	rows: [usize; 2],
	cols: [usize; 2],
	ink: usize,
}

impl Piece {
	fn with(self, o: Piece) -> Piece {
		Piece {
			rows: [self.rows[0].min(o.rows[0]), self.rows[1].max(o.rows[1])],
			cols: [self.cols[0].min(o.cols[0]), self.cols[1].max(o.cols[1])],
			ink: self.ink + o.ink,
		}
	}

	fn high(&self) -> usize {
		self.rows[1] - self.rows[0] + 1
	}

	fn wide(&self) -> usize {
		self.cols[1] - self.cols[0] + 1
	}
}

/// The piece that `i` has become a part of.
fn root(of: &mut [usize], mut i: usize) -> usize {
	while of[i] != i {
		of[i] = of[of[i]];
		i = of[i];
	}
	i
}

/// The connected pieces of what is not as bright as most of `img`.
fn pieces(img: &Image) -> Vec<Piece> {
	let bright: Vec<u8> = img.rgb.chunks_exact(3).map(light).collect();
	let mut many = [0usize; 256];
	bright.iter().for_each(|&v| many[v as usize] += 1);
	let mut seen = 0;
	let ground = many.iter().position(|m| {
		seen += m;
		2 * seen > bright.len()
	});
	let ground = ground.unwrap_or(255) as u8;
	// (faint writing, as of a stamp, would come to pieces: ink begins half way to what is the furthest off)
	let mut off = [0usize; 256];
	(0..256usize).for_each(|v| off[v.abs_diff(ground as usize)] += many[v]);
	let mut seen = 0;
	let most = off.iter().rposition(|m| {
		seen += m;
		200 * seen >= bright.len()
	});
	let least = (most.unwrap_or(0) / 2).clamp(FAINT as usize, INK as usize) as u8;
	let ink = |v: u8| v.abs_diff(ground) > least;
	let (mut all, mut of): (Vec<Piece>, Vec<usize>) = (Vec::new(), Vec::new());
	// (the runs of ink of the row above, each with its piece)
	let mut above: Vec<([usize; 2], usize)> = Vec::new();
	for (y, row) in bright.chunks_exact(img.width).enumerate() {
		let mut runs = Vec::new();
		let mut x = 0;
		let mut first = 0;
		while x < row.len() {
			if !ink(row[x]) {
				x += 1;
				continue;
			}
			let from = x;
			while x < row.len() && ink(row[x]) {
				x += 1;
			}
			let me = all.len();
			all.push(Piece {
				rows: [y, y],
				cols: [from, x - 1],
				ink: x - from,
			});
			of.push(me);
			// (corners touch too)
			while first < above.len() && above[first].0[1] + 1 < from {
				first += 1;
			}
			for (r, piece) in above[first..].iter().take_while(|a| a.0[0] <= x) {
				debug_assert!(r[1] + 1 >= from);
				let (a, b) = (root(&mut of, *piece), root(&mut of, me));
				if a != b {
					all[a] = all[a].with(all[b]);
					of[b] = a;
				}
			}
			runs.push(([from, x - 1], me));
		}
		above = runs;
	}
	(0..all.len())
		.filter(|&i| of[i] == i)
		.map(|i| all[i])
		.collect()
}

/// The height in pixels that half of the writing in `img` has at least, small letters without their tails; `None`
/// if there is hardly any.
fn height(img: &Image) -> Option<usize> {
	// (a rule is long, a frame is empty; what touches at a low resolution may be a word)
	let letter =
		|p: &Piece| p.high() >= 2 && p.wide() <= 20 * p.high() && 10 * p.ink >= p.high() * p.wide();
	let mut some: Vec<[usize; 2]> = pieces(img)
		.iter()
		.filter(|p| letter(p))
		.map(|p| [p.high(), p.wide()])
		.collect();
	some.sort_unstable();
	let all: usize = some.iter().map(|p| p[1]).sum();
	let mut seen = 0;
	let half = some.iter().find(|p| {
		seen += p[1];
		2 * seen >= all
	});
	half.filter(|_| some.len() >= 3).map(|p| p[0])
}

#[cfg(test)]
mod tests {
	use super::*;

	/// An image of `w` x `h` pixels with these boxes of ink: left, top, width, height.
	fn image(w: usize, h: usize, ink: &[[usize; 4]]) -> Image {
		let mut rgb = vec![240u8; w * h * 3];
		for &[x, y, wide, high] in ink {
			for y in y..y + high {
				rgb[(y * w + x) * 3..][..wide * 3].fill(20);
			}
		}
		Image::from_rgb(w, h, rgb).unwrap()
	}

	#[test]
	fn small_letters_are_enlarged() {
		// 20 letters of 5 x `high`, a few with tails, a dot, a rule and a frame
		let of = |high: usize| {
			let mut ink: Vec<[usize; 4]> = (0..20).map(|i| [10 + 8 * i, 20, 5, high]).collect();
			(0..4).for_each(|i| ink[5 * i][3] += high / 2);
			ink.extend([[172, 24, 2, 2], [5, 60, 180, 2]]);
			ink.extend([
				[1, 1, 198, 1],
				[1, 78, 198, 1],
				[1, 1, 1, 78],
				[198, 1, 1, 78],
			]);
			image(200, 80, &ink)
		};
		for high in [5, 9, 13, 20] {
			assert_eq!(height(&of(high)), Some(high));
		}
		assert_eq!((zoom(&of(20)), zoom(&of(13))), (1.0, 1.0));
		assert_eq!(zoom(&of(5)), HIGH / 5.0);
		assert_eq!(zoom(&of(3)), ZOOM);
	}

	#[test]
	fn pieces_grow_together() {
		// a U, whose sides meet in the last row, and a pixel at its corner
		let u = image(
			20,
			20,
			&[[4, 4, 2, 8], [10, 4, 2, 8], [4, 12, 8, 2], [12, 14, 1, 1]],
		);
		let p = pieces(&u);
		assert_eq!(p.len(), 1);
		assert_eq!((p[0].high(), p[0].wide(), p[0].ink), (11, 9, 49));
		// (ink that is faint in part stays in one piece)
		let mut faint = u.clone();
		faint
			.rgb
			.iter_mut()
			.for_each(|v| *v = if *v == 20 { 170 } else { *v });
		faint.rgb[(8 * 20 + 4) * 3..][..6].fill(190);
		assert_eq!(pieces(&faint).len(), 1);
		// (bright on dark is ink too, and an empty image has none)
		let mut dark = image(20, 20, &[[0, 0, 20, 20]]);
		dark.rgb[3 * 45..3 * 48].fill(250);
		assert_eq!(pieces(&dark).len(), 1);
		assert_eq!(zoom(&image(9, 9, &[])), 1.0);
	}
}
