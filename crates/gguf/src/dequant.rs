//! Dequantization of the block types a ternary model's file holds, element for element as ggml's
//! `dequantize_row_*` (`ggml-quants.c`) computes them in f32.

use crate::{GgmlType, QK_K};

/// An IEEE half's value.
pub fn half(h: u16) -> f32 {
	let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
	let bits = match (e, m) {
		(0, 0) => s << 31,
		// subnormal: m 2^-24
		(0, m) => return if s == 1 { -1.0 } else { 1.0 } * m as f32 * (-24f32).exp2(),
		(31, m) => (s << 31) | 0x7f80_0000 | (m << 13),
		(e, m) => (s << 31) | ((e + 112) << 23) | (m << 13),
	};
	f32::from_bits(bits)
}

fn f16_at(b: &[u8], i: usize) -> f32 {
	half(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// The trits of a TQ1_0 block (54 bytes, 256 weights) as -1 / 0 / 1, and its scale.
pub fn tq1_0_block(b: &[u8], out: &mut [i8; QK_K]) -> f32 {
	const POW3: [u8; 5] = [1, 3, 9, 27, 81];
	let trit = |q: u8, n: usize| ((q.wrapping_mul(POW3[n]) as u16 * 3) >> 8) as i8 - 1;
	let (qs, qh) = (&b[..48], &b[48..52]);
	let mut o = 0;
	// the first 32 bytes, then 16, five trits each; then the 4 bytes of four trits
	for (j, len) in [(0, 32), (32, 16)] {
		for n in 0..5 {
			for m in 0..len {
				out[o] = trit(qs[j + m], n);
				o += 1;
			}
		}
	}
	for n in 0..4 {
		for &q in qh {
			out[o] = trit(q, n);
			o += 1;
		}
	}
	f16_at(b, 52)
}

fn tq1_0(b: &[u8], y: &mut [f32]) {
	let mut t = [0i8; QK_K];
	let d = tq1_0_block(b, &mut t);
	y.iter_mut().zip(t).for_each(|(y, t)| *y = t as f32 * d);
}

/// The four values that the weights of each of the 16 parts of a Q2_K block (84 bytes, 256 weights)
/// have.
pub fn q2_k_levels(b: &[u8]) -> [f32; 64] {
	let (d, min) = (f16_at(b, 80), f16_at(b, 82));
	std::array::from_fn(|i| {
		let s = b[i / 4];
		d * (s & 15) as f32 * (i % 4) as f32 - min * (s >> 4) as f32
	})
}

/// The weights of a Q2_K block, `levels` being what [`q2_k_levels`] says in any type.
pub fn q2_k_block<T: Copy>(b: &[u8], levels: &[T; 64], y: &mut [T]) {
	for (part, y) in y.chunks_exact_mut(16).enumerate() {
		let q = &b[16 + part / 8 * 32 + part % 2 * 16..][..16];
		let shift = part % 8 / 2 * 2;
		for (y, &v) in y.iter_mut().zip(q) {
			*y = levels[4 * part + (v >> shift & 3) as usize];
		}
	}
}

fn q2_k(b: &[u8], y: &mut [f32]) {
	q2_k_block(b, &q2_k_levels(b), y);
}

fn q3_k(b: &[u8], y: &mut [f32]) {
	let (hm, q, raw, d) = (&b[..32], &b[32..96], &b[96..108], f16_at(b, 108));
	let w = |i: usize| u32::from_le_bytes(raw[4 * i..][..4].try_into().unwrap());
	let (a0, a1, tmp) = (w(0), w(1), w(2));
	let (m1, m2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
	let aux = [
		(a0 & m2) | ((tmp & m1) << 4),
		(a1 & m2) | (((tmp >> 2) & m1) << 4),
		((a0 >> 4) & m2) | (((tmp >> 4) & m1) << 4),
		((a1 >> 4) & m2) | (((tmp >> 6) & m1) << 4),
	];
	let scale = |i: usize| (aux[i / 4] >> (8 * (i % 4))) as u8 as i8 as i32 - 32;
	let (mut o, mut is, mut m) = (0, 0, 1u8);
	for n in 0..2 {
		let q = &q[n * 32..][..32];
		for shift in [0, 2, 4, 6] {
			for half in 0..2 {
				let dl = d * scale(is) as f32;
				is += 1;
				for l in half * 16..half * 16 + 16 {
					let lo = ((q[l] >> shift) & 3) as i32;
					let v = lo - if hm[l] & m != 0 { 0 } else { 4 };
					y[o] = dl * v as f32;
					o += 1;
				}
			}
			m <<= 1;
		}
	}
}

/// The `y.len()` values in `b` of type `ty`; `None` for a type this module does not decode.
pub fn into(ty: GgmlType, b: &[u8], y: &mut [f32]) -> Option<()> {
	let mut blocks = |f: fn(&[u8], &mut [f32])| {
		let bb = ty.block_bytes();
		assert_eq!(b.len(), y.len() / QK_K * bb, "{}: bytes", ty.name());
		y.chunks_exact_mut(QK_K)
			.zip(b.chunks_exact(bb))
			.for_each(|(y, b)| f(b, y));
	};
	match ty {
		GgmlType::F32 => y
			.iter_mut()
			.zip(b.chunks_exact(4))
			.for_each(|(y, b)| *y = f32::from_le_bytes(b.try_into().unwrap())),
		GgmlType::F16 => y
			.iter_mut()
			.zip(b.chunks_exact(2))
			.for_each(|(y, b)| *y = f16_at(b, 0)),
		GgmlType::TQ1_0 => blocks(tq1_0),
		GgmlType::Q2_K => blocks(q2_k),
		GgmlType::Q3_K => blocks(q3_k),
		_ => return None,
	}
	Some(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn halves() {
		for (h, v) in [
			(0x3c00, 1.0),
			(0xc000, -2.0),
			(0x0001, 5.960_464_5e-8),
			(0x7bff, 65504.0),
			(0x3555, 0.333_251_95),
		] {
			assert_eq!(half(h), v, "{h:#x}");
		}
	}

	/// A TQ1_0 block of known trits, packed as ggml's `quantize_row_tq1_0_ref` packs them.
	#[test]
	fn tq1_0_round_trip() {
		let want: Vec<i8> = (0..QK_K).map(|i| ((i * 7 + i / 5) % 3) as i8 - 1).collect();
		let pack = |t: &[i8]| {
			let q = t.iter().fold(0u16, |q, &t| q * 3 + (t + 1) as u16);
			// (q * 256 + 242) / 243 as in ggml, rounding up so the multiply reads the trits back
			((q * 256).div_ceil(243)) as u8
		};
		let mut b = vec![0u8; 54];
		let mut i = 0;
		for (j, len) in [(0, 32), (32, 16)] {
			for m in 0..len {
				let t: Vec<i8> = (0..5).map(|n| want[i + n * len + m]).collect();
				b[j + m] = pack(&t);
			}
			i += 5 * len;
		}
		for j in 0..4 {
			let t: Vec<i8> = (0..4).map(|n| want[i + n * 4 + j]).collect();
			let q = t.iter().fold(0u16, |q, &t| q * 3 + (t + 1) as u16) * 3;
			b[48 + j] = ((q * 256).div_ceil(243)) as u8;
		}
		b[52..54].copy_from_slice(&0x3800u16.to_le_bytes());
		let mut got = [0i8; QK_K];
		assert_eq!(tq1_0_block(&b, &mut got), 0.5);
		assert_eq!(&got[..], &want[..]);
	}
}
