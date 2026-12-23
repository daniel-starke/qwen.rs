//! The attention kernels of the image transformers (`dit_att.glsl`) and of Qwen-Image's VAE
//! (`vae_att.glsl`) on the discrete GPU against the same sums on the host, in all their forms.
//! They keep scores and weights in registers and so depend on which elements of a cooperative
//! matrix a lane holds, which a driver may change.

#![cfg(feature = "vulkan")]

use imagegen::card::{attention, keys8, up, Att, Pool, HP, SLACK, TILE};
use offload::card::Card;

const HEADS: usize = 4;

fn halves(v: &[f32]) -> Vec<u16> {
	let mut h = vec![0u16; v.len()];
	quant::f32_to_f16_slice(v, &mut h);
	h
}

/// `[HEADS][rows][128]` values as int8 with a scale a row behind them, and what they are then.
fn rounded(v: &[f32]) -> (Vec<u8>, Vec<f32>) {
	let (mut b, mut s, mut r) = (Vec::new(), Vec::new(), Vec::new());
	for v in v.chunks_exact(HP) {
		let f = v.iter().fold(1e-20f32, |a, v| a.max(v.abs())) / 127.0;
		for v in v {
			b.push((v / f).round() as i8 as u8);
			r.push((v / f).round() * f);
		}
		s.extend(f.to_le_bytes());
	}
	b.extend(s);
	(b, r)
}

/// Largest error of `nq` queries from row `off` on over `n0` and `n1` keys, by the values' size.
fn error(c: &Card, int8: bool, [off, nq, n0, n1]: [usize; 4], causal: bool) -> f64 {
	let rows = up((off + nq).max(n0).max(n1), TILE) + SLACK;
	let mut p = Pool::new(c);
	let att = Att::new(c, 1, HEADS * HP, int8).unwrap();
	let n = HEADS * rows * HP;
	let make = |seed: u64, s: f32| -> Vec<f32> {
		let v = imagegen::rng::torch_randn(seed, n);
		v.iter().map(|v| v * s).collect()
	};
	let mut q = make(1, 3.0 / 128f32.sqrt());
	let mut k = [make(2, 1.0), make(3, 1.0)];
	let v = [make(4, 1.0), make(5, 1.0)];
	let vb = [0, 1].map(|i| p.put(&halves(&v[i])).unwrap());
	let (qb, kb);
	if int8 {
		let (b, r) = rounded(&q);
		assert_eq!(b.len(), keys8(HEADS, rows));
		(qb, q) = (p.put(&b).unwrap(), r);
		kb = [0, 1].map(|i| {
			let (b, r) = rounded(&k[i]);
			k[i] = r;
			p.put(&b).unwrap()
		});
	} else {
		qb = p.put(&halves(&q)).unwrap();
		kb = [0, 1].map(|i| p.put(&halves(&k[i])).unwrap());
	}
	let out = p.put(&vec![0x7E00u16; n]).unwrap();
	let range = |i: usize, n: usize| (kb[i].addr, vb[i].addr, rows, n);
	let (r0, r1) = (range(0, n0), range(1, n1));
	let q0 = (qb.addr, rows);
	let d = attention(&att, HEADS, q0, [off, nq], r0, r1, out.addr, causal);
	c.record(&[d], 1, true).unwrap().run().unwrap();
	let h = c.download::<u16>(out, n).unwrap();
	let mut got = vec![0f32; n];
	quant::f16_to_f32_slice(&h, &mut got);
	let mut worst = 0f64;
	for h in 0..HEADS {
		for t in off..off + nq {
			let row = |v: &[f32], t: usize| -> Vec<f64> {
				let at = (h * rows + t) * HP;
				v[at..at + HP].iter().map(|v| *v as f64).collect()
			};
			let a = row(&q, t);
			let seen = if causal { n0.min(t + 1) } else { n0 };
			let keys = (0..seen).map(|i| (0, i)).chain((0..n1).map(|i| (1, i)));
			let keys: Vec<(usize, usize)> = keys.collect();
			let s: Vec<f64> = (keys.iter())
				.map(|&(r, i)| row(&k[r], i).iter().zip(&a).map(|(k, q)| k * q).sum())
				.collect();
			let top = s.iter().fold(f64::MIN, |a, s| a.max(*s));
			let w: Vec<f64> = s.iter().map(|s| (s - top).exp()).collect();
			let sum: f64 = w.iter().sum();
			let mut want = vec![0f64; HP];
			for (&(r, i), w) in keys.iter().zip(&w) {
				for (o, v) in want.iter_mut().zip(row(&v[r], i)) {
					*o += w / sum * v;
				}
			}
			for (d, want) in want.iter().enumerate() {
				let got = got[t * HEADS * HP + h * HP + d] as f64;
				assert!(got.is_finite(), "row {t} head {h} channel {d}");
				worst = worst.max((got - want).abs());
			}
		}
	}
	for p in att.pipes() {
		c.drop_pipe(*p);
	}
	worst
}

#[test]
fn the_kernels_sum_as_the_host_does() {
	let Ok(c) = Card::new(None) else {
		eprintln!("no card: skipped");
		return;
	};
	for int8 in [false, true] {
		// few and many queries, ranges that end within a step, a prompt's own rows
		for (at, causal) in [
			([0, 37, 21, 50], false),
			([5, 20, 25, 0], true),
			([0, 150, 150, 0], true),
			([3, 600, 77, 600], false),
			([0, 1, 1, 0], true),
		] {
			let e = error(&c, int8, at, causal);
			println!("int8 {int8}, {at:?}, causal {causal}: {e:.1e}");
			assert!(e < 4e-3, "int8 {int8}, {at:?}, causal {causal}: {e}");
		}
	}
}

#[test]
fn the_vaes_kernel_sums_as_the_host_does() {
	let Ok(c) = Card::new(None) else {
		eprintln!("no card: skipped");
		return;
	};
	let v = imagegen::qimage::cardvae::CardVae::new(c).unwrap();
	for (n, ch) in [(1, 768), (150, 768), (256, 1152), (333, 1152)] {
		// (scores of a standard deviation of 3, as f16 has them)
		let mut x = imagegen::rng::torch_randn(6, n * 3 * ch);
		for r in x.chunks_exact_mut(3 * ch) {
			r[..ch].iter_mut().for_each(|v| *v *= 3.0);
		}
		let got = v.attention_rows(&x, ch).unwrap();
		let part = |t: usize, i: usize| &x[(t * 3 + i) * ch..][..ch];
		let (mut worst, mut sq) = (0f64, 0f64);
		for t in 0..n {
			let s: Vec<f64> = (0..n)
				.map(|k| {
					let p = part(t, 0).iter().zip(part(k, 1));
					p.map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / (ch as f64).sqrt()
				})
				.collect();
			let top = s.iter().fold(f64::MIN, |a, s| a.max(*s));
			let w: Vec<f64> = s.iter().map(|s| (s - top).exp()).collect();
			let sum: f64 = w.iter().sum();
			let mut want = vec![0f64; ch];
			for (k, w) in w.iter().enumerate() {
				for (o, v) in want.iter_mut().zip(part(k, 2)) {
					*o += w / sum * *v as f64;
				}
			}
			for (d, want) in want.iter().enumerate() {
				let got = got[t * ch + d] as f64;
				assert!(got.is_finite(), "row {t} channel {d}");
				let e = (got - want).abs();
				sq += e * e;
				worst = worst.max(e);
			}
		}
		let rms = (sq / (n * ch) as f64).sqrt();
		println!("{n} pixels, {ch} channels: rms {rms:.1e}, worst {worst:.1e}");
		// (f16's rounding; of a large score it moves a key's weight by some thousandths)
		assert!(
			rms < 5e-4 && worst < 1e-2,
			"{n} pixels, {ch} channels: {rms} {worst}"
		);
	}
}
