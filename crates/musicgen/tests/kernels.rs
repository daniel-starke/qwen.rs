//! The transformer's kernels on made-up operands against the host.
#![cfg(feature = "vulkan")]

use offload::card::{Card, Disp, Pipe};

const CONV: &[u8] = include_bytes!("../src/shaders/delta_conv.spv");
const INV: &[u8] = include_bytes!("../src/shaders/recur_inv.spv");
const BIG: &[u8] = include_bytes!("../src/shaders/recur_big.spv");
/// Value heads, the width of a head, all values of a row; rows there is room for.
const HV: usize = 16;
const D: usize = 128;
const W: usize = (32 + HV) * D;
const ROOM: usize = 128;

fn step<'a>(pipe: &'a Pipe, addr: &[u64], n: usize, grid: [usize; 3]) -> Disp<'a> {
	let a = addr.iter().flat_map(|a| [*a as u32, (*a >> 32) as u32]);
	Disp {
		pipe,
		bufs: Vec::new(),
		push: a.chain([n as u32]).collect(),
		grid: grid.map(|g| g as u32),
		args: None,
	}
}

/// How far `b` is from `a`, by the size of `a`.
fn off(a: &[f32], b: &[f32]) -> f64 {
	assert_eq!(a.len(), b.len());
	let sum = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
		let v = a.iter().zip(b).map(|(a, b)| f(*a as f64, *b as f64));
		v.sum()
	};
	(sum(&|a, b| (a - b) * (a - b)) / sum(&|a, _| a * a)).sqrt()
}

fn halves(x: &[f32]) -> Vec<u16> {
	let mut h = vec![0; x.len()];
	quant::f32_to_f16_slice(x, &mut h);
	h
}

fn floats(h: &[u16]) -> Vec<f32> {
	let mut x = vec![0.0; h.len()];
	quant::f16_to_f32_slice(h, &mut x);
	x
}

/// The delta-net of a whole sequence step by step, its rows in the order of time: the convolution's
/// rows, the queries before their norm, the results.
fn host(x: &[f32], taps: &[f32], rates: &[f32]) -> [Vec<f32>; 3] {
	let n = x.len() / W;
	let (mut rows, mut plain, mut out) = (Vec::new(), Vec::new(), Vec::new());
	for t in 0..n {
		let mut a: Vec<f32> = (0..W)
			.map(|i| {
				let of = |d: usize| taps[4 * i + 3 - d] * x[(t - d) * W + i];
				let v: f32 = (0..=t.min(3)).map(of).sum();
				v / (1.0 + (-v).exp())
			})
			.collect();
		plain.extend_from_slice(&a[..16 * D]);
		for (h, a) in a.chunks_exact_mut(D).enumerate().take(32) {
			let l = (a.iter().map(|a| a * a).sum::<f32>() + 1e-6).sqrt();
			let l = if h < 16 { l * (D as f32).sqrt() } else { l };
			a.iter_mut().for_each(|a| *a /= l);
		}
		rows.extend(a);
	}
	let mut state = vec![0f32; HV * D * D];
	for (row, rates) in rows.chunks_exact(W).zip(rates.chunks_exact(2 * HV)) {
		let head = |h: usize| &row[h * D..][..D];
		for (h, s) in state.chunks_exact_mut(D * D).enumerate() {
			let kh = h / (HV / 16);
			let (q, k, v) = (head(kh), head(16 + kh), head(32 + h));
			let (beta, g) = (rates[2 * h], rates[2 * h + 1]);
			// (a column of the state is a row here)
			for (s, v) in s.chunks_exact_mut(D).zip(v) {
				s.iter_mut().for_each(|s| *s *= g);
				let had: f32 = s.iter().zip(k).map(|(s, k)| s * k).sum();
				let d = beta * (v - had);
				s.iter_mut().zip(k).for_each(|(s, k)| *s += d * k);
				out.push(s.iter().zip(q).map(|(s, q)| s * q).sum());
			}
		}
	}
	[rows, plain, out]
}

/// The rows of `x`, `w` values each, from the last to the first.
fn turned(x: &[f32], w: usize) -> Vec<f32> {
	x.chunks_exact(w).rev().flatten().copied().collect()
}

/// A delta-net over a whole sequence, from the first row to the last and from the last to the first, in
/// blocks of 16 rows: with a block that is not full, and nothing usable behind the end.
#[test]
fn a_sequence_goes_both_ways_as_single_steps_do() -> Result<(), String> {
	let Ok(card) = Card::new(None) else {
		eprintln!("no card: skipped");
		return Ok(());
	};
	let mut x = 7u64;
	// (sums of four draws: values around 0, about 1 in size)
	let mut draw = || {
		let mut s = 0.0;
		for _ in 0..4 {
			x = x
				.wrapping_mul(6_364_136_223_846_793_005)
				.wrapping_add(1_442_695_040_888_963_407);
			s += (x >> 40) as f32 / (1 << 24) as f32 - 0.5;
		}
		1.7 * s
	};
	for (n, back) in [(100, false), (100, true), (7, true), (32, true)] {
		let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| draw()).collect() };
		// (rows of a head have much in common, as real ones)
		let base = fill(W);
		let mut raw = fill(ROOM * W);
		for (i, v) in raw.iter_mut().enumerate() {
			*v += 1.5 * base[i % W];
		}
		raw[n * W..].fill(f32::NAN);
		let raw = halves(&raw);
		let taps = fill(4 * W);
		let mut rates = fill(ROOM * HV * 2);
		for r in rates.chunks_exact_mut(2) {
			(r[0], r[1]) = (1.0 / (1.0 + (2.0 - r[0]).exp()), (-0.03 * r[1].exp()).exp());
		}
		rates[n * HV * 2..].fill(f32::NAN);

		let seen = floats(&raw[..n * W]);
		let want = match back {
			false => host(&seen, &taps, &rates[..n * HV * 2]),
			true => {
				let [rows, plain, out] = host(
					&turned(&seen, W),
					&taps,
					// (pairs keep their order)
					&turned(&rates[..n * HV * 2], HV * 2),
				);
				[
					turned(&rows, W),
					turned(&plain, 16 * D),
					turned(&out, HV * D),
				]
			}
		};

		let nan = vec![f32::NAN; ROOM * W];
		let bufs = [
			card.upload(&raw)?,
			card.upload(&taps)?,
			card.upload(&rates)?,
			card.upload(&nan)?,
			card.upload(&nan)?,
			card.upload(&nan)?,
			card.upload(&nan)?,
		];
		let [raw, taps, rates, rows, plain, blocks, out] = bufs.each_ref().map(|b| b.addr);
		let sizes = [(19, HV as u32)];
		let spec = [back as u32];
		let conv = card.pipe_with(CONV, &spec, &sizes)?;
		let inv = card.pipe_with(INV, &spec, &sizes)?;
		let big = card.pipe_with(BIG, &spec, &sizes)?;
		let runs = n.div_ceil(16);
		let steps = [
			step(&conv, &[raw, taps, rows, plain], n, [W / 1024, runs, 1]),
			step(&inv, &[rows, rates, blocks], n, [16, runs, 1]),
			step(&big, &[rows, blocks, out], n, [2 * HV, 1, 1]),
		];
		card.record(&steps, 1, true)?.run()?;
		let half = |b, n| -> Result<Vec<f32>, String> { Ok(floats(&card.download::<u16>(b, n)?)) };
		let got = [
			half(bufs[3], n * W)?,
			half(bufs[4], n * 16 * D)?,
			card.download::<f32>(bufs[6], n * HV * D)?,
		];
		let errors = [0, 1, 2].map(|i| off(&want[i], &got[i]));
		println!("{n} rows, back {back}: {errors:?} off");
		// (f16 rounds by up to 5e-4)
		assert!(errors.iter().all(|e| *e < 1e-3), "{n} {back}: {errors:?}");
		for b in bufs {
			card.free(b);
		}
		for p in [conv, inv, big] {
			card.drop_pipe(p);
		}
	}
	Ok(())
}
