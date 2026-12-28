//! The faint noise that the features are made with, value for value the one of the reference: normal values as
//! `torch.randn` draws them on the cores, by a Mersenne Twister and Box and Muller's method over 16 at a time.

use quant::lanes::{self, L};

/// Numbers that the generator makes at a time.
const BLOCK: usize = 624;

struct Twister {
	state: [u32; BLOCK],
	/// from 0 up to 1, in steps of 2^-24
	ready: [f32; BLOCK],
	at: usize,
}

impl Twister {
	fn new(seed: u32) -> Twister {
		let mut state = [seed; BLOCK];
		for i in 1..BLOCK {
			let last = state[i - 1];
			state[i] = (last ^ last >> 30)
				.wrapping_mul(1_812_433_253)
				.wrapping_add(i as u32);
		}
		Twister {
			state,
			ready: [0.0; BLOCK],
			at: BLOCK,
		}
	}

	#[inline(always)]
	fn turn(&mut self) {
		let next = |now: u32, behind: u32, far: u32| {
			let y = now & 0x8000_0000 | behind & 0x7fff_ffff;
			far ^ y >> 1 ^ (y & 1).wrapping_neg() & 0x9908_b0df
		};
		// (each is made of ones that this round has not reached or has left behind)
		const FAR: usize = 397;
		let (front, back) = self.state.split_at_mut(BLOCK - FAR);
		let first = back[0];
		for i in 0..front.len() {
			let behind = *front.get(i + 1).unwrap_or(&first);
			front[i] = next(front[i], behind, back[i + 2 * FAR - BLOCK]);
		}
		// (in stretches as long as the front, which the next one is made of)
		let n = front.len();
		for i in 0..n.min(back.len()) {
			back[i] = next(back[i], back[i + 1], front[i]);
		}
		for i in n..back.len() {
			let behind = *back.get(i + 1).unwrap_or(&front[0]);
			back[i] = next(back[i], behind, back[i - n]);
		}
		for (y, to) in self.state.iter().zip(&mut self.ready) {
			let mut y = *y;
			y ^= y >> 11;
			y ^= y << 7 & 0x9d2c_5680;
			y ^= y << 15 & 0xefc6_0000;
			y ^= y >> 18;
			*to = (y & 0xff_ffff) as i32 as f32 * (1.0 / (1 << 24) as f32);
		}
		self.at = 0;
	}

	/// The next ones, as many as `to` takes.
	#[inline(always)]
	fn uniform(&mut self, mut to: &mut [f32]) {
		while !to.is_empty() {
			if self.at == BLOCK {
				self.turn();
			}
			let n = to.len().min(BLOCK - self.at);
			let (now, rest) = to.split_at_mut(n);
			now.copy_from_slice(&self.ready[self.at..][..n]);
			(self.at, to) = (self.at + n, rest);
		}
	}
}

/// Uniform values as normal ones.
#[inline(always)]
fn normal(x: &mut [f32; 16]) {
	let (a, b): (L, L) = (
		std::array::from_fn(|i| x[i]),
		std::array::from_fn(|i| x[i + 8]),
	);
	let r = lanes::map(a, |a| (-2.0 * lanes::ln(1.0 - a)).sqrt());
	for i in 0..8 {
		let (s, c) = lanes::sin_cos(b[i]);
		(x[i], x[i + 8]) = (r[i] * c, r[i] * s);
	}
}

/// Normal values from the seed `x.len()`, 16 at least.
#[inline(always)]
pub fn noise(x: &mut [f32]) {
	let n = x.len();
	let mut t = Twister::new(n as u32);
	t.uniform(x);
	x.as_chunks_mut::<16>().0.iter_mut().for_each(normal);
	if !n.is_multiple_of(16) {
		if let Some(last) = x.last_chunk_mut::<16>() {
			t.uniform(last);
			normal(last);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn as_torch_draws_it() {
		let mut x = vec![0.0; 100_003];
		noise(&mut x);
		let of = [0, 1, 2, 8, 9, 100_000, 100_001, 100_002].map(|i| x[i]);
		let want = [
			-1.191209, -0.161492, 0.041555, -0.793001, -0.143199, 0.715877, -0.024924, -0.843472,
		];
		for (a, b) in of.iter().zip(want) {
			assert!((a - b).abs() < 2e-6, "{of:?}");
		}
	}
}
