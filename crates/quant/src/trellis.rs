//! The trellis code's level function and chain order, shared by the
//! quantizer (`cardbuild::qwen4::trellis`) and `matbench`'s reference. The
//! kernels' copies are `chat/src/shaders/trellis.glsl` (`pair`, `four`) and
//! `cardbuild/src/shaders/trellis.glsl`; a GPU test compares them with
//! [`level`] over all windows.

/// The level of a window, the weight's own bits lowest. Bits above 12 do not
/// count. A sum of two scrambled numbers, so it is rarely near the ends, as
/// weights are; shifts and logic, so a kernel's word computes 4 levels at once.
pub fn level(window: u32) -> i8 {
	let (p, q) = (window & 0xFF, window >> 4 & 0xFF);
	let a = (p << 5 & 0x60) ^ (q >> 1 & 0x7F);
	let b = (p << 3 & 0x78) ^ (q << 2 & 0x7C);
	((a + b) as i32 - 128) as i8
}

/// The row that follows row `r` of an expert's gate and up (`gu`, gate first,
/// `fe` rows each) or down in its group.
pub fn follow(r: usize, gu: bool, fe: usize) -> Option<usize> {
	match (gu, r % 32 < 16) {
		(true, true) => Some(r + 16),
		(true, false) => (r < fe).then(|| r - 16 + fe),
		_ => (r % 256 < 240).then_some(r + 16),
	}
}
