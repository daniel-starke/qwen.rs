//! Kernels of the engines on made-up operands against the host.
#![cfg(feature = "vulkan")]

use offload::card::{Card, Disp, Mem, Pipe};

const PEAKS: &[u8] = include_bytes!("../src/shaders/peaks.spv");
const TOPS: &[u8] = include_bytes!("../src/shaders/tops.spv");
const CONV: &[u8] = include_bytes!("../src/shaders/conv.spv");
const CONV_BIG: &[u8] = include_bytes!("../src/shaders/conv_big.spv");
const RECUR: &[u8] = include_bytes!("../src/shaders/recur.spv");
const RECUR_INV: &[u8] = include_bytes!("../src/shaders/recur_inv.spv");
const RECUR_BIG: &[u8] = include_bytes!("../src/shaders/recur_big.spv");
/// Logits of a block, candidates of a row.
const BLOCK: usize = 512;
const TOP: usize = 16;

fn step<'a>(pipe: &'a Pipe, addr: &[u64], n: &[u32], grid: [u32; 3]) -> Disp<'a> {
	let a = addr.iter().flat_map(|a| [*a as u32, (*a >> 32) as u32]);
	Disp {
		pipe,
		bufs: Vec::new(),
		push: a.chain(n.iter().copied()).collect(),
		grid,
		args: None,
	}
}

/// The largest logits of rows of a vocabulary that fills no whole block, some of whose blocks nobody
/// computed, with many equal values.
#[test]
fn the_card_finds_the_largest_logits() -> Result<(), String> {
	let Ok(card) = Card::new(None) else {
		eprintln!("no card: skipped");
		return Ok(());
	};
	const ROWS: usize = 15;
	const V: usize = 202_048;
	// (the blocks between are not computed)
	const GAP: [usize; 2] = [98_304, 199_680];
	let mut x = 1u64;
	let mut draw = || {
		x = x
			.wrapping_mul(6_364_136_223_846_793_005)
			.wrapping_add(1_442_695_040_888_963_407);
		// (few different values, so that equal ones stand at every rank)
		((x >> 40) % 3000) as f32 * 0.01 - 20.0
	};
	let all: Vec<f32> = (0..ROWS * V).map(|_| draw()).collect();
	let l = card.upload(&all)?;
	let np = V.div_ceil(BLOCK);
	let peaks = card.buf((ROWS * np * 8) as u64, Mem::Vram)?;
	let to = card.buf((ROWS * (TOP + 1) * 8) as u64, Mem::HostCached)?;
	let (p, t) = (card.pipe(PEAKS, &[])?, card.pipe(TOPS, &[])?);
	let words = (V / 4) as u32;
	let part = |from: usize, end: usize| {
		let at = [
			l.addr + 4 * from as u64,
			peaks.addr + (from / BLOCK * 8) as u64,
		];
		let blocks = (end - from).div_ceil(BLOCK) as u32;
		step(
			&p,
			&at,
			&[words, ((end - from) / 4) as u32],
			[blocks, ROWS as u32, 1],
		)
	};
	let first = [part(0, GAP[0]), part(GAP[1], V)];
	let gap = GAP.map(|g| (g / BLOCK) as u32);
	let at = [l.addr, peaks.addr, to.addr];
	let second = [step(&t, &at, &[words, gap[0], gap[1]], [1, ROWS as u32, 1])];
	card.record_steps(&[&first, &second], 1, false)?.run()?;
	let got = to.slice::<[u32; 2]>(ROWS * (TOP + 1));
	for (row, got) in all.chunks_exact(V).zip(got.chunks_exact(TOP + 1)) {
		let there = |i: &u32| !(GAP[0]..GAP[1]).contains(&(*i as usize));
		let mut c: Vec<(f32, u32)> = row
			.iter()
			.copied()
			.zip(0..)
			.filter(|c| there(&c.1))
			.collect();
		c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
		let best: Vec<_> = got[..TOP]
			.iter()
			.map(|g| (f32::from_bits(g[0]), g[1]))
			.collect();
		assert_eq!(best, c[..TOP]);
		let sum: f64 = c.iter().map(|v| ((v.0 - c[0].0) as f64).exp()).sum();
		let off = f32::from_bits(got[TOP][0]) as f64 / sum - 1.0;
		assert!(off.abs() < 1e-4, "the sum is {off:e} off");
	}
	for b in [l, peaks, to] {
		card.free(b);
	}
	card.drop_pipe(p);
	card.drop_pipe(t);
	Ok(())
}

/// How far `b` is from `a`, by the size of `a`.
fn off(a: &[f32], b: &[f32]) -> f64 {
	let sum = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
		let v = a.iter().zip(b).map(|(a, b)| f(*a as f64, *b as f64));
		v.sum()
	};
	(sum(&|a, b| (a - b) * (a - b)) / sum(&|a, _| a * a)).sqrt()
}

/// A delta-net's convolution and recurrence of a piece, in blocks of positions, against those of a few
/// positions, step by step: with a last block that is not full, and nothing usable behind it.
#[test]
fn a_piece_goes_as_single_positions_do() -> Result<(), String> {
	let Ok(card) = Card::new(None) else {
		eprintln!("no card: skipped");
		return Ok(());
	};
	const N: usize = 100;
	const ROOM: usize = 128;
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
	// value heads of Qwen4-35B-A3B, of Qwen3.8-27B
	for hv in [32usize, 48] {
		let w = (32 + hv) * 128;
		let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| draw()).collect() };
		// (rows of a head have much in common, as real ones)
		let base = fill(w);
		let mut raw = fill(ROOM * w);
		for (i, v) in raw.iter_mut().enumerate() {
			*v += 1.5 * base[i % w];
		}
		raw[N * w..].fill(f32::NAN);
		let (before, taps, state) = (fill(3 * w), fill(4 * w), fill(hv * 128 * 128));
		let mut rates = fill(ROOM * hv * 2);
		for r in rates.chunks_exact_mut(2) {
			(r[0], r[1]) = (1.0 / (1.0 + (2.0 - r[0]).exp()), (-0.03 * r[1].exp()).exp());
		}
		rates[N * hv * 2..].fill(f32::NAN);
		let mut bufs = Vec::new();
		let mut put = |v: &[f32]| -> Result<u64, String> {
			let b = card.upload(v)?;
			bufs.push(b);
			Ok(b.addr)
		};
		let (raw, before, taps) = (put(&raw)?, put(&before)?, put(&taps)?);
		let (rates, few, big) = (put(&rates)?, put(&state)?, put(&state)?);
		let states = [bufs[4], bufs[5]];
		let nan = vec![f32::NAN; ROOM * w];
		let heads = [card.upload(&nan)?, card.upload(&nan)?];
		let out = [card.upload(&nan)?, card.upload(&nan)?];
		let blocks = card.upload(&vec![f32::NAN; ROOM / 16 * hv * 288])?;
		let sizes = [(19, hv as u32)];
		let pipes = [CONV, CONV_BIG, RECUR, RECUR_INV, RECUR_BIG]
			.into_iter()
			.map(|k| card.pipe_with(k, &[], &sizes))
			.collect::<Result<Vec<_>, _>>()?;
		let [conv, conv_big, recur, inv, go] = &pipes[..] else {
			unreachable!()
		};
		let (n, groups, runs) = (N as u32, (w / 1024) as u32, N.div_ceil(16) as u32);
		let [h, h16] = heads.map(|b| b.addr);
		let [o, o16] = out.map(|b| b.addr);
		let steps = [
			step(conv, &[raw, before, taps, h], &[], [groups, n, 1]),
			step(conv_big, &[raw, before, taps, h16], &[n], [groups, runs, 1]),
			step(
				recur,
				&[few, h, rates, o, 0],
				&[n, 0],
				[32 * hv as u32, 1, 1],
			),
			step(inv, &[h16, rates, blocks.addr], &[n], [16, runs, 1]),
			step(
				go,
				&[big, h16, blocks.addr, o16],
				&[n],
				[2 * hv as u32, 1, 1],
			),
		];
		card.record(&steps, 1, true)?.run()?;
		let want = card.download::<f32>(heads[0], N * w)?;
		let got: Vec<u16> = card.download(heads[1], N * w)?;
		let mut half = vec![0f32; N * w];
		quant::f16_to_f32_slice(&got, &mut half);
		let mut errors = vec![off(&want, &half)];
		for (b, n) in [(out, N * hv * 128), (states, hv * 128 * 128)] {
			let [a, b] = b.map(|b| card.download::<f32>(b, n));
			errors.push(off(&a?, &b?));
		}
		println!("{hv} heads: {errors:?} off");
		// (f16 rounds by up to 5e-4)
		assert!(errors.iter().all(|e| *e < 1e-3), "{hv} heads: {errors:?}");
		for b in bufs.into_iter().chain(heads).chain(out).chain([blocks]) {
			card.free(b);
		}
		for p in pipes {
			card.drop_pipe(p);
		}
	}
	Ok(())
}
