//! Rows of a checkpoint's values: from BF16, and to int8 with one scale.

/// `dst[i]` = the BF16 value of bytes `2 i` and `2 i + 1`.
pub fn bf16_to_f32_slice(src: &[u8], dst: &mut [f32]) {
	assert_eq!(src.len(), 2 * dst.len());
	#[cfg(target_arch = "x86_64")]
	if std::is_x86_feature_detected!("avx2") {
		// SAFETY: the feature is checked
		return unsafe { widen_avx2(src, dst) };
	}
	widen(src, dst);
}

#[inline(always)]
fn widen(src: &[u8], dst: &mut [f32]) {
	for (d, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
		*d = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
	}
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn widen_avx2(src: &[u8], dst: &mut [f32]) {
	widen(src, dst);
}

/// `dst[i]` = `src[i]` / scale, rounded to nearest, ties to even: the scale, which brings the largest element to 127.
pub fn f32_to_i8_row(src: &[f32], dst: &mut [i8]) -> f32 {
	assert_eq!(src.len(), dst.len());
	#[cfg(target_arch = "x86_64")]
	if std::is_x86_feature_detected!("avx2") {
		// SAFETY: the feature is checked
		return unsafe { round_avx2(src, dst) };
	}
	let top = src.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
	round(src, dst, 127.0 / top);
	top / 127.0
}

fn round(src: &[f32], dst: &mut [i8], f: f32) {
	for (d, v) in dst.iter_mut().zip(src) {
		*d = (v * f).round_ties_even() as i8;
	}
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn round_avx2(src: &[f32], dst: &mut [i8]) -> f32 {
	use std::arch::x86_64::*;
	let (all, rest) = src.as_chunks::<8>();
	let sign = _mm256_set1_ps(-0.0);
	let mut top = _mm256_set1_ps(1e-30);
	for v in all {
		// SAFETY: eight values
		top = _mm256_max_ps(
			top,
			_mm256_andnot_ps(sign, unsafe { _mm256_loadu_ps(v.as_ptr()) }),
		);
	}
	let mut m = [0f32; 8];
	// SAFETY: eight values
	unsafe { _mm256_storeu_ps(m.as_mut_ptr(), top) };
	let top = m.iter().chain(rest).fold(0f32, |m, v| m.max(v.abs()));
	let f = 127.0 / top;
	let (four, left) = src.as_chunks::<32>();
	let (to, to_left) = dst.as_chunks_mut::<32>();
	// (the packs work on the halves of 128 bits)
	let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	for (v, to) in four.iter().zip(to) {
		let of = |i: usize| {
			// SAFETY: 32 values
			let x = unsafe { _mm256_loadu_ps(v.as_ptr().add(8 * i)) };
			_mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(f)))
		};
		let (a, b) = (
			_mm256_packs_epi32(of(0), of(1)),
			_mm256_packs_epi32(of(2), of(3)),
		);
		let r = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
		// SAFETY: 32 bytes
		unsafe { _mm256_storeu_si256(to.as_mut_ptr() as *mut __m256i, r) };
	}
	round(left, to_left, f);
	top / 127.0
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_row_in_int8_is_the_same_with_and_without_vectors() {
		for n in [1, 31, 32, 200] {
			let v: Vec<f32> = (0..n)
				.map(|i| ((i * i) as f32 * 0.37).sin() * 0.02)
				.collect();
			let (mut a, mut b) = (vec![0i8; n], vec![0i8; n]);
			let s = f32_to_i8_row(&v, &mut a);
			let top = v.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
			round(&v, &mut b, 127.0 / top);
			assert_eq!((s, &a), (top / 127.0, &b));
			assert!(n == 1 || a.iter().any(|v| v.abs() == 127));
		}
		assert_eq!(f32_to_i8_row(&[0.0; 40], &mut [1; 40]), 1e-30 / 127.0);
	}

	#[test]
	fn bf16_is_the_upper_half_of_f32() {
		let v: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.5).collect();
		let two = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
		let mut to = vec![0f32; v.len()];
		bf16_to_f32_slice(&v.iter().flat_map(two).collect::<Vec<u8>>(), &mut to);
		assert_eq!(to, v);
	}
}
