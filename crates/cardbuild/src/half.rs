//! IEEE half precision.

/// f64 -> IEEE half, round to nearest even (as `np.float16(x)`).
pub fn f16_bits(x: f64) -> u16 {
	let b = x.to_bits();
	let sign = ((b >> 48) & 0x8000) as u16;
	let e = ((b >> 52) & 0x7ff) as i32;
	let m = b & 0x000f_ffff_ffff_ffff;
	if e == 0x7ff {
		return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
	}
	if e == 0 && m == 0 {
		return sign;
	}
	// value = 1.m * 2^(e - 1023) (subnormal doubles are far below half's range)
	let exp = e - 1023;
	if exp > 15 {
		return sign | 0x7c00;
	}
	let full = m | (1u64 << 52);
	// half: normal for exp >= -14 with 10 mantissa bits, else subnormal
	let shift = if exp >= -14 { 42 } else { 42 + (-14 - exp) };
	if shift > 63 {
		return sign;
	}
	let mut q = full >> shift;
	let rem = full & ((1u64 << shift) - 1);
	let half = 1u64 << (shift - 1);
	if rem > half || (rem == half && q & 1 == 1) {
		q += 1;
	}
	if exp >= -14 {
		// q in [2^10, 2^11]: a carry to 2^11 moves to the next exponent
		let mut he = (exp + 15) as u64;
		if q == 1 << 11 {
			q >>= 1;
			he += 1;
		}
		if he >= 31 {
			return sign | 0x7c00;
		}
		sign | ((he as u16) << 10) | ((q & 0x3ff) as u16)
	} else {
		// subnormal (q may round up to 2^10 = the smallest normal: same bits)
		sign | q as u16
	}
}

pub fn f16_to_f32(h: u16) -> f32 {
	quant::fp16_to_f32(h)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn half_rounds_like_numpy() {
		// values checked against np.float16
		for (x, h) in [
			(0.0, 0x0000u16),
			(1.0, 0x3c00),
			(-2.0, 0xc000),
			(65504.0, 0x7bff),
			(65520.0, 0x7c00),
			(0.0001, 0x068e),
			(6.2e-05, 0x0410),
			(5.960464477539063e-08, 0x0001),
			(2.9802322387695312e-08, 0x0000),
			(2.98023223876954e-08, 0x0001),
			(0.1, 0x2e66),
			(0.3333333333333333, 0x3555),
			(0.00390625, 0x1c00),
			(38.484848484848484, 0x50d0),
			(3e-05, 0x01f7),
			(-7.3e-06, 0x807a),
			(1234.5678, 0x64d3),
			(0.9999999, 0x3c00),
		] {
			assert_eq!(f16_bits(x), h, "{x}");
		}
		assert_eq!(f16_bits(f64::INFINITY), 0x7c00);
	}
}
