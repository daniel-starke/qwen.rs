//! How large a page is drawn.

/// Dots an inch of a page.
const DPI: f64 = 200.0;
/// A smaller page is drawn larger, until its longer side has so many pixels (a page of 11 inches has them), but
/// with no more dots an inch than this: its letters are sharp then where a reader would enlarge the image.
const LONG: f64 = 2200.0;
const FINEST: f64 = 600.0;
/// A page of scans is drawn no finer than they are, but with so many dots an inch at least.
const LEAST: f64 = 72.0;
/// Pixels of a page and of a side at most: a page of 24 x 16 inches still has all its dots.
const MOST: f64 = 24e6;
const SIDE: f64 = 32768.0;

/// Points an inch.
pub const POINTS: f64 = 72.0;

/// Width and height in pixels of a page of `points`; `scan`: the dots an inch of its finest image if there is
/// nothing else on it. None for a page without an area.
pub fn pixels(points: [f64; 2], scan: Option<f64>) -> Option<[usize; 2]> {
	let [w, h] = points;
	if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
		return None;
	}
	let long = w.max(h);
	let mut dpi = (LONG * POINTS / long).clamp(DPI, FINEST);
	if let Some(s) = scan {
		dpi = dpi.min(s.max(LEAST));
	}
	let most = (MOST / (w * h)).sqrt().min(SIDE / long);
	let scale = (dpi / POINTS).min(most);
	Some([w, h].map(|n| (n * scale).round().max(1.0) as usize))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn pages_have_200_dots_an_inch() {
		let letter = [612.0, 792.0];
		assert_eq!(pixels(letter, None), Some([1700, 2200]));
		assert_eq!(pixels([842.0, 1191.0], None), Some([2339, 3308]));
		// small ones have more, up to 600
		assert_eq!(pixels([306.0, 396.0], None), Some([1700, 2200]));
		assert_eq!(pixels([144.0, 72.0], None), Some([1200, 600]));
		// a scan has its own, if they are fewer
		assert_eq!(pixels(letter, Some(100.0)), Some([850, 1100]));
		assert_eq!(pixels(letter, Some(300.0)), Some([1700, 2200]));
		assert_eq!(pixels(letter, Some(0.1)), Some([612, 792]));
		// a photo of 12 MP on a page with a point a pixel
		assert_eq!(pixels([3024.0, 4032.0], Some(72.0)), Some([3024, 4032]));
	}

	#[test]
	fn no_page_is_too_large() {
		let [w, h] = pixels([2384.0, 3370.0], None).unwrap();
		assert!((w * h) as f64 <= MOST * 1.001 && w * h > 23_900_000);
		let [w, h] = pixels([14400.0, 1.0], None).unwrap();
		assert_eq!((w, h), (32768, 2));
		for bad in [
			[0.0, 5.0],
			[5.0, -1.0],
			[f64::NAN, 5.0],
			[5.0, f64::INFINITY],
		] {
			assert_eq!(pixels(bad, None), None);
		}
	}
}
