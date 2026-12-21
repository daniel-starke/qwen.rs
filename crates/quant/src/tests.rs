//! Test / benchmark module for the `quant` crate.

use super::*;

#[test]
fn fp16_known_values() {
	assert_eq!(fp16_to_f32(0x3C00), 1.0);
	assert_eq!(fp16_to_f32(0x3E00), 1.5);
	assert_eq!(fp16_to_f32(0x3400), 0.25);
	assert_eq!(fp16_to_f32(0x0000), 0.0);
	assert_eq!(fp16_to_f32(0xBC00), -1.0);
	// subnormal half values: value = mant * 2^-24
	assert_eq!(fp16_to_f32(0x0001), 5.960_464_5e-8);
	assert_eq!(fp16_to_f32(0x8001), -5.960_464_5e-8);
	assert_eq!(fp16_to_f32(0x03FF), 6.097_555e-5);
}

#[test]
fn par_for_covers_all_indices() {
	// Stripe partitioning must visit every index exactly once and never
	// race on disjoint writes. The closure stays `Fn` (par_for calls it
	// from many threads) by reconstructing the slice from a raw pointer.
	let n = 1000usize;
	let mut out = vec![0u32; n];
	let ptr = out.as_mut_ptr() as usize;
	par_for(n, |i| {
		let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u32, n) };
		slice[i] = (i as u32) * 3 + 1;
	});
	for i in 0..n {
		assert_eq!(out[i], (i as u32) * 3 + 1, "index {i} not set");
	}
}

/// The pool hands work out through a shared cursor that `dispatch` rewinds.
/// Two back-to-back dispatches must therefore each visit every index: the
/// property that broke for a one-thread pool, where the reset was skipped and
/// every dispatch after the first became a no-op.
#[test]
fn par_for_visits_every_index_on_consecutive_dispatches() {
	use std::sync::atomic::{AtomicUsize, Ordering};
	const N: usize = 733;
	for round in 0..3 {
		let hits: Vec<AtomicUsize> = (0..N).map(|_| AtomicUsize::new(0)).collect();
		super::par_for(N, |i| {
			hits[i].fetch_add(1, Ordering::Relaxed);
		});
		for (i, h) in hits.iter().enumerate() {
			assert_eq!(h.load(Ordering::Relaxed), 1, "round {round}, index {i}");
		}
	}
}

/// Two-pass reference for `attn_causal`: full score row, max, exp, normalize.
fn attn_causal_ref(
	q: &[f32],
	k: &[f32],
	v: &[f32],
	nq: usize,
	t0: usize,
	n_head: usize,
	n_kv: usize,
	hd: usize,
	scale: f32,
) -> Vec<f32> {
	attn_ref(q, k, v, nq, t0, n_head, n_kv, hd, scale, 0)
}

/// Keys `< full` are visible to every query besides its causal range.
#[allow(clippy::too_many_arguments)]
fn attn_ref(
	q: &[f32],
	k: &[f32],
	v: &[f32],
	nq: usize,
	t0: usize,
	n_head: usize,
	n_kv: usize,
	hd: usize,
	scale: f32,
	full: usize,
) -> Vec<f32> {
	let (qs, ks, hpg) = (n_head * hd, n_kv * hd, n_head / n_kv);
	let mut out = vec![0.0f32; nq * qs];
	for t in 0..nq {
		let n = (t0 + t + 1).max(full);
		for h in 0..n_head {
			let g = h / hpg;
			let qr = &q[t * qs + h * hd..t * qs + (h + 1) * hd];
			let mut s: Vec<f64> = (0..n)
				.map(|j| {
					let kr = &k[j * ks + g * hd..j * ks + (g + 1) * hd];
					qr.iter()
						.zip(kr)
						.map(|(a, b)| *a as f64 * *b as f64)
						.sum::<f64>() * scale as f64
				})
				.collect();
			let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
			let mut sum = 0.0;
			for x in &mut s {
				*x = (*x - mx).exp();
				sum += *x;
			}
			for d in 0..hd {
				let mut a = 0.0f64;
				for j in 0..n {
					a += s[j] * v[j * ks + g * hd + d] as f64;
				}
				out[t * qs + h * hd + d] = (a / sum) as f32;
			}
		}
	}
	out
}

/// Tiled online-softmax attention vs the two-pass reference, over the shapes
/// that take distinct paths: decode (split-K), short verify batches, partial
/// tiles, block-unaligned causal limits, a non-6 head group and the scalar
/// fallback (`hd` not a multiple of 16).
#[test]
fn attn_causal_matches_reference() {
	let mut st = 0x1357_9BDFu32;
	let mut next = move || {
		st ^= st << 13;
		st ^= st >> 17;
		st ^= st << 5;
		(st % 2000) as f32 / 1000.0 - 1.0
	};
	for &(nq, t0, n_head, n_kv, hd) in &[
		(1usize, 0usize, 24usize, 4usize, 256usize),
		(1, 3000, 24, 4, 256),
		(4, 1500, 24, 4, 256),
		(37, 100, 24, 4, 256),
		(200, 0, 24, 4, 256),
		(70, 65, 6, 2, 64),
		(9, 700, 4, 4, 32),
		(13, 40, 6, 3, 24),
	] {
		let tk = t0 + nq;
		let q: Vec<f32> = (0..nq * n_head * hd).map(|_| next() * 2.0).collect();
		let k: Vec<f32> = (0..tk * n_kv * hd).map(|_| next() * 2.0).collect();
		let v: Vec<f32> = (0..tk * n_kv * hd).map(|_| next()).collect();
		let scale = 1.0 / (hd as f32).sqrt();
		let want = attn_causal_ref(&q, &k, &v, nq, t0, n_head, n_kv, hd, scale);
		let mut got = vec![f32::NAN; nq * n_head * hd];
		super::attn_causal(&q, &k, &v, nq, t0, n_head, n_kv, hd, scale, &mut got);
		let worst = got
			.iter()
			.zip(&want)
			.map(|(a, b)| (a - b).abs())
			.fold(0.0f32, f32::max);
		assert!(
			worst <= 2e-5,
			"nq={nq} t0={t0} heads={n_head}/{n_kv} hd={hd}: max diff {worst}"
		);

		// Half-precision cache: same kernel, rows widened on load. Against the
		// reference run on the rounded values, the error budget is unchanged.
		let (mut kh, mut vh) = (Vec::new(), Vec::new());
		super::kv_extend(&mut kh, &k);
		super::kv_extend(&mut vh, &v);
		let kr: Vec<f32> = kh.iter().map(|&h| super::fp16_to_f32(h)).collect();
		let vr: Vec<f32> = vh.iter().map(|&h| super::fp16_to_f32(h)).collect();
		let want = attn_causal_ref(&q, &kr, &vr, nq, t0, n_head, n_kv, hd, scale);
		got.fill(f32::NAN);
		super::attn_causal(&q, &kh, &vh, nq, t0, n_head, n_kv, hd, scale, &mut got);
		let worst = got
			.iter()
			.zip(&want)
			.map(|(a, b)| (a - b).abs())
			.fold(0.0f32, f32::max);
		assert!(
			worst <= 2e-5,
			"f16 nq={nq} t0={t0} heads={n_head}/{n_kv} hd={hd}: max diff {worst}"
		);
	}
}

/// `attn_block`: an image block sees every key before it and the whole
/// block (a diffusion transformer's block-causal attention).
#[test]
fn attn_block_matches_reference() {
	let mut st = 0x2468_ACE1u32;
	let mut next = move || {
		st ^= st << 13;
		st ^= st >> 17;
		st ^= st << 5;
		(st % 2000) as f32 / 1000.0 - 1.0
	};
	for &(nq, t0, n_head, n_kv, hd) in &[
		(1usize, 0usize, 4usize, 4usize, 128usize),
		(300, 0, 4, 4, 128),
		(900, 20, 2, 2, 64),
		(130, 37, 8, 8, 128),
		(9, 700, 4, 2, 32),
		(70, 65, 6, 3, 24),
	] {
		let tk = t0 + nq;
		let q: Vec<f32> = (0..nq * n_head * hd).map(|_| next() * 2.0).collect();
		let k: Vec<f32> = (0..tk * n_kv * hd).map(|_| next() * 2.0).collect();
		let v: Vec<f32> = (0..tk * n_kv * hd).map(|_| next()).collect();
		let scale = 1.0 / (hd as f32).sqrt();
		let want = attn_ref(&q, &k, &v, nq, t0, n_head, n_kv, hd, scale, tk);
		let mut got = vec![f32::NAN; nq * n_head * hd];
		super::attn_block(&q, &k, &v, nq, t0, n_head, n_kv, hd, scale, &mut got);
		let worst = got
			.iter()
			.zip(&want)
			.map(|(a, b)| (a - b).abs())
			.fold(0.0f32, f32::max);
		assert!(
			worst <= 2e-5,
			"nq={nq} t0={t0} heads={n_head}/{n_kv} hd={hd}: max diff {worst}"
		);
	}
}

/// `attn_block_rows`: a block's queries run in slices give the whole
/// block's result (the image transformer's attention per 256-row chunk).
#[test]
fn attn_block_rows_slices_match_reference() {
	let mut st = 0x1357_9BDFu32;
	let mut next = move || {
		st ^= st << 13;
		st ^= st >> 17;
		st ^= st << 5;
		(st % 2000) as f32 / 1000.0 - 1.0
	};
	for &(nq, t0, nh, hd, sl) in &[
		(1024usize, 24usize, 4usize, 128usize, 256usize),
		(300, 0, 2, 64, 128),
		(130, 37, 3, 32, 50),
	] {
		let tk = t0 + nq;
		let q: Vec<f32> = (0..nq * nh * hd).map(|_| next() * 2.0).collect();
		let k: Vec<f32> = (0..tk * nh * hd).map(|_| next() * 2.0).collect();
		let v: Vec<f32> = (0..tk * nh * hd).map(|_| next()).collect();
		let scale = 1.0 / (hd as f32).sqrt();
		let want = attn_ref(&q, &k, &v, nq, t0, nh, nh, hd, scale, tk);
		let mut got = vec![f32::NAN; nq * nh * hd];
		let w = nh * hd;
		for r0 in (0..nq).step_by(sl) {
			let r1 = (r0 + sl).min(nq);
			super::attn_block_rows(
				&q[r0 * w..r1 * w],
				&k,
				&v,
				r1 - r0,
				t0 + r0,
				nh,
				nh,
				hd,
				scale,
				tk,
				&mut got[r0 * w..r1 * w],
			);
		}
		let worst = got
			.iter()
			.zip(&want)
			.map(|(a, b)| (a - b).abs())
			.fold(0.0f32, f32::max);
		assert!(
			worst <= 2e-5,
			"nq={nq} t0={t0} slice={sl}: max diff {worst}"
		);
	}
}

/// `kv_extend` rounds like a correctly rounded f32 -> half conversion,
/// keeps subnormals, and clamps out-of-range values to the largest half.
#[test]
fn kv_extend_rounds_and_clamps() {
	let xs: Vec<f32> = (0..1000)
		.map(|i| (i as f32 * 0.7311).sin() * 10f32.powi(i % 13 - 8))
		.chain([
			1e9,
			-1e9,
			65519.0,
			3e-8,
			-6e-6,
			0.0,
			-0.0,
			1.0 + 1.0 / 2048.0,
		])
		.collect();
	let mut h = Vec::new();
	super::kv_extend(&mut h, &xs);
	assert_eq!(h.len(), xs.len());
	for (&x, &hb) in xs.iter().zip(&h) {
		let y = super::fp16_to_f32(hb);
		let c = x.clamp(-65504.0, 65504.0);
		// Exactly the nearest half: no other half is closer.
		let up = super::fp16_to_f32(hb.wrapping_add(1));
		let dn = super::fp16_to_f32(hb.wrapping_sub(1));
		assert!(y.is_finite(), "{x} -> {y}");
		assert!(
			(c - y).abs() <= (c - up).abs() || !up.is_finite() || (hb & 0x7fff) == 0x7bff,
			"{x} -> {y} vs {up}"
		);
		assert!(
			(c - y).abs() <= (c - dn).abs() || (hb & 0x7fff) == 0,
			"{x} -> {y} vs {dn}"
		);
	}
}

/// Prefill-shaped attention throughput (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn bench_attn_causal() {
	use std::time::Instant;
	let (n_head, n_kv, hd) = (24usize, 4usize, 256usize);
	fn run<T: super::KvElem>(
		tag: &str,
		k: &[T],
		v: &[T],
		nq: usize,
		t0: usize,
		n_head: usize,
		n_kv: usize,
		hd: usize,
	) {
		let q = vec![0.01f32; nq * n_head * hd];
		let mut out = vec![0.0f32; nq * n_head * hd];
		super::attn_causal(&q, k, v, nq, t0, n_head, n_kv, hd, 0.0625, &mut out);
		let reps = if nq == 1 { 50 } else { 3 };
		let t = Instant::now();
		for _ in 0..reps {
			super::attn_causal(&q, k, v, nq, t0, n_head, n_kv, hd, 0.0625, &mut out);
		}
		let s = t.elapsed().as_secs_f64() / reps as f64;
		let keys = nq as f64 * (t0 as f64 + (nq as f64 + 1.0) / 2.0);
		let flop = 4.0 * n_head as f64 * hd as f64 * keys;
		let bytes = 2.0 * (t0 + nq) as f64 * (n_kv * hd * std::mem::size_of::<T>()) as f64;
		println!(
			"attn_causal {tag} nq={nq} t0={t0}: {:.2} ms, {:.0} GFLOP/s, cache {:.1} GB/s",
			s * 1e3,
			flop / s / 1e9,
			bytes / s / 1e9
		);
	}
	for &(nq, t0) in &[
		(2048usize, 0usize),
		(2048, 8192),
		(1, 10240),
		(1, 32768),
		(8, 32768),
		(1, 131072),
	] {
		let tk = t0 + nq;
		let k: Vec<f32> = (0..tk * n_kv * hd)
			.map(|i| ((i % 97) as f32) * 1e-3)
			.collect();
		let v = k.clone();
		run("f32", &k, &v, nq, t0, n_head, n_kv, hd);
		let mut kh = Vec::new();
		super::kv_extend(&mut kh, &k);
		let vh = kh.clone();
		drop((k, v));
		run("f16", &kh, &vh, nq, t0, n_head, n_kv, hd);
	}
}

/// The recycling allocator hands a freed large block back for the same
/// layout, zeroes it for `alloc_zeroed`, and never keeps more than its bound.
#[test]
fn recycling_alloc_reuses_and_zeroes() {
	use std::alloc::{GlobalAlloc, Layout};
	let a = super::alloc::RecyclingAlloc::new();
	let big = Layout::from_size_align(4 << 20, 64).unwrap();
	unsafe {
		let p = a.alloc(big);
		std::ptr::write_bytes(p, 0xAB, big.size());
		a.dealloc(p, big);
		let z = a.alloc_zeroed(big);
		assert_eq!(z, p, "same layout reuses the block");
		assert!(std::slice::from_raw_parts(z, big.size())
			.iter()
			.all(|&b| b == 0));
		// A different size is not a hit.
		let other = Layout::from_size_align(3 << 20, 64).unwrap();
		let o = a.alloc(other);
		assert_ne!(o, z);
		a.dealloc(o, other);
		a.dealloc(z, big);
		// Small blocks bypass the cache entirely.
		let small = Layout::from_size_align(4096, 8).unwrap();
		let s = a.alloc(small);
		a.dealloc(s, small);
	}
}

#[test]
fn silu_mul_matches_scalar() {
	let n = 1003;
	let g: Vec<f32> = (0..n)
		.map(|i| (i as f32 - 500.0) * 0.07 + if i % 97 == 0 { 120.0 } else { 0.0 })
		.collect();
	let u: Vec<f32> = (0..n)
		.map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
		.collect();
	let mut out = vec![0.0f32; n];
	crate::silu_mul(&g, &u, &mut out);
	for i in 0..n {
		let r = (g[i] as f64 / (1.0 + (-(g[i] as f64)).exp())) * u[i] as f64;
		let err = (out[i] as f64 - r).abs();
		assert!(
			err <= 1e-6 * r.abs().max(1e-3),
			"i={i} g={} got {} want {r}",
			g[i],
			out[i]
		);
	}
}

#[test]
fn conv_silu_matches_scalar() {
	let (ksz, c_n) = (4, 203);
	let w: Vec<f32> = (0..ksz * c_n)
		.map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.05)
		.collect();
	let rows: Vec<Vec<f32>> = (0..ksz)
		.map(|f| {
			(0..c_n)
				.map(|c| ((c * 7 + f * 13) % 23) as f32 * 0.1 - 1.1)
				.collect()
		})
		.collect();
	let rr: Vec<&[f32]> = rows.iter().map(|r| &r[..]).collect();
	let mut out = vec![0.0f32; c_n];
	crate::conv_silu(&rr, &w, &mut out);
	let mut x = rows[0].clone();
	crate::silu_mul_assign(&rows[1], &mut x);
	for c in 0..c_n {
		let s: f64 = (0..ksz)
			.map(|f| w[f * c_n + c] as f64 * rows[f][c] as f64)
			.sum();
		let r = s / (1.0 + (-s).exp());
		assert!(
			(out[c] as f64 - r).abs() <= 1e-6 * r.abs().max(1e-2),
			"c={c} got {} want {r}",
			out[c]
		);
		let g = rows[1][c] as f64;
		let r2 = rows[0][c] as f64 * g / (1.0 + (-g).exp());
		assert!(
			(x[c] as f64 - r2).abs() <= 1e-6 * r2.abs().max(1e-2),
			"c={c}"
		);
	}
}

/// A width cap must still cover every index exactly once, and switching it
/// between dispatches (parked, excluded and spinning workers mixed) must not
/// lose a wake-up or run a shard twice.
#[test]
fn width_cap_covers_every_index() {
	use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
	for cap in [0, 1, 2, 5, 0, 3, 16, 0] {
		let _w = super::parallel::limit_width(cap);
		for _ in 0..300 {
			let hits: Vec<AtomicUsize> = (0..997).map(|_| AtomicUsize::new(0)).collect();
			super::par_for(hits.len(), |i| {
				hits[i].fetch_add(1, Relaxed);
			});
			assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "cap {cap}");
		}
		// Let the excluded workers reach their park.
		std::thread::sleep(std::time::Duration::from_millis(2));
	}
}

/// Multi-head (one head per KV group) block attention at the image
/// transformer's 1 MP shape (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn bench_attn_block_mha() {
	use std::time::Instant;
	let (nq, t0, nh, hd) = (4096usize, 36usize, 32usize, 128usize);
	let tk = t0 + nq;
	let mut st = 7u64;
	let mut next = || {
		st = st
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		((st >> 33) % 2000) as f32 / 1000.0 - 1.0
	};
	let q: Vec<f32> = (0..nq * nh * hd).map(|_| next()).collect();
	let k: Vec<f32> = (0..tk * nh * hd).map(|_| next()).collect();
	let v: Vec<f32> = (0..tk * nh * hd).map(|_| next()).collect();
	let mut out = vec![0f32; nq * nh * hd];
	super::attn_block(&q, &k, &v, nq, t0, nh, nh, hd, 0.088, &mut out);
	let t = Instant::now();
	for _ in 0..3 {
		super::attn_block(&q, &k, &v, nq, t0, nh, nh, hd, 0.088, &mut out);
	}
	let s = t.elapsed().as_secs_f64() / 3.0;
	let flop = 4.0 * (nh * hd) as f64 * nq as f64 * tk as f64;
	println!(
		"attn_block mha {nq}x{tk}x{nh}: {:.1} ms, {:.0} GFLOP/s",
		s * 1e3,
		flop / s / 1e9
	);
}

/// Random f16 rows `[n][w]`, with channel 5 of every head offset by `bias`
/// (K's large constant channels).
fn k8_rows(n: usize, nh: usize, hd: usize, seed: u64, bias: f32) -> Vec<u16> {
	let mut st = seed;
	(0..n * nh * hd)
		.map(|i| {
			st = st
				.wrapping_mul(6364136223846793005)
				.wrapping_add(1442695040888963407);
			let x = ((st >> 33) % 2000) as f32 / 1000.0 - 1.0;
			let x = if i % hd == 5 { x + bias } else { x };
			super::f32_to_fp16(x)
		})
		.collect()
}

/// `attn_block_rows_k8` against the float kernel on the same half K / V:
/// int8 Q.K error only (a few 1e-3 of the output's RMS).
#[test]
fn attn_block_rows_k8_matches_float() {
	if !super::K8::supported(128) {
		return;
	}
	let (nq, t0, nh, hd) = (37usize, 51usize, 4usize, 128usize);
	let tk = t0 + nq + 3;
	let k = k8_rows(tk, nh, hd, 3, 20.0);
	let v = k8_rows(tk, nh, hd, 5, 3.0);
	let qh = k8_rows(nq, nh, hd, 9, 0.0);
	let q: Vec<f32> = qh.iter().map(|&h| super::fp16_to_f32(h) * 3.0).collect();
	let mut k8 = super::K8::default();
	k8.pack(&k, tk, nh, hd);
	let scale = 1.0 / (hd as f32).sqrt();
	for (full, pv) in [(t0 + nq, false), (tk, false), (t0 + nq, true), (tk, true)] {
		if pv {
			k8.pack_v(&v);
		}
		let mut want = vec![0f32; nq * nh * hd];
		let mut got = vec![0f32; nq * nh * hd];
		super::attn_block_rows(&q, &k, &v, nq, t0, nh, nh, hd, scale, full, &mut want);
		super::attn_block_rows_k8(&q, &k, &k8, &v, nq, t0, nh, hd, scale, full, &mut got);
		let rms = (want.iter().map(|x| x * x).sum::<f32>() / want.len() as f32).sqrt();
		let err = (want
			.iter()
			.zip(&got)
			.map(|(a, b)| (a - b) * (a - b))
			.sum::<f32>()
			/ want.len() as f32)
			.sqrt();
		println!("k8 full {full} int8 V {pv}: rel {:.2e}", err / rms);
		assert!(
			err / rms < if pv { 3e-2 } else { 1e-2 },
			"rel {}",
			err / rms
		);
	}
}

/// `K8::begin` + `pack_rows` / `pack_v_rows` in pieces at a foreign mean
/// (another set of keys'): the same attention as the one-shot pack within
/// the int8 error, the pieces' order and split irrelevant, `key_mean` the
/// keys' own means.
#[test]
fn k8_pack_in_pieces() {
	if !super::K8::supported(128) {
		return;
	}
	let (nq, nh, hd) = (29usize, 3usize, 128usize);
	let tk = 77usize;
	let k = k8_rows(tk, nh, hd, 3, 20.0);
	let v = k8_rows(tk, nh, hd, 5, 3.0);
	let other = k8_rows(tk, nh, hd, 7, 18.0);
	let q: Vec<f32> = k8_rows(nq, nh, hd, 9, 0.0)
		.iter()
		.map(|&h| super::fp16_to_f32(h) * 3.0)
		.collect();
	let mut one = super::K8::default();
	one.pack(&k, tk, nh, hd);
	one.pack_v(&v);
	let mut ref8 = super::K8::default();
	ref8.pack(&other, tk, nh, hd);
	let mean = ref8.key_mean();
	let pieces = |cuts: &[usize]| {
		let mut k8 = super::K8::default();
		// a stale, larger packing first: buffers are reused
		let big = k8_rows(tk + 13, nh, hd, 11, 5.0);
		k8.pack(&big, tk + 13, nh, hd);
		k8.pack_v(&big);
		k8.begin(tk, nh, hd, &mean, true);
		for w in cuts.windows(2).rev() {
			k8.pack_rows(&k, w[0], w[1]);
			k8.pack_v_rows(&v, w[0], w[1]);
		}
		k8
	};
	let a = pieces(&[0, tk]);
	let b = pieces(&[0, 5, 21, 22, 64, tk]);
	let scale = 1.0 / (hd as f32).sqrt();
	let run = |k8: &super::K8| {
		let mut o = vec![0f32; nq * nh * hd];
		super::attn_block_rows_k8(&q, &k, k8, &v, nq, 0, nh, hd, scale, tk, &mut o);
		o
	};
	let (oa, ob, o1) = (run(&a), run(&b), run(&one));
	assert_eq!(oa, ob, "the split changed the result");
	let mut want = vec![0f32; nq * nh * hd];
	super::attn_block_rows(&q, &k, &v, nq, 0, nh, nh, hd, scale, tk, &mut want);
	let rel = |x: &[f32]| {
		let rms = (want.iter().map(|x| x * x).sum::<f32>() / want.len() as f32).sqrt();
		(want
			.iter()
			.zip(x)
			.map(|(a, b)| (a - b) * (a - b))
			.sum::<f32>()
			/ want.len() as f32)
			.sqrt() / rms
	};
	println!("one-shot {:.2e}, pieces {:.2e}", rel(&o1), rel(&oa));
	assert!(rel(&oa) < 3e-2 && rel(&oa) < 2.0 * rel(&o1) + 1e-3);
	let (ma, m1) = (b.key_mean(), one.key_mean());
	for (x, y) in ma.iter().zip(&m1) {
		assert!((x - y).abs() <= 1e-5 * y.abs().max(1.0), "{x} vs {y}");
	}
}

/// [`bench_attn_block_mha`] for the int8 Q.K kernel on half K / V, against
/// the float one on the same half K / V.
#[test]
#[ignore]
fn bench_attn_k8() {
	use std::time::Instant;
	let (nq, t0, nh, hd) = (4096usize, 36usize, 32usize, 128usize);
	let tk = t0 + nq;
	let k = k8_rows(tk, nh, hd, 3, 4.0);
	let v = k8_rows(tk, nh, hd, 5, 0.0);
	let q: Vec<f32> = k8_rows(nq, nh, hd, 9, 0.0)
		.iter()
		.map(|&h| super::fp16_to_f32(h))
		.collect();
	let mut out = vec![0f32; nq * nh * hd];
	let flop = 4.0 * (nh * hd) as f64 * nq as f64 * tk as f64;
	let mut k8 = super::K8::default();
	for round in 0..3 {
		let t = Instant::now();
		super::attn_block_rows(&q, &k, &v, nq, t0, nh, nh, hd, 0.088, tk, &mut out);
		let a = t.elapsed().as_secs_f64();
		let t = Instant::now();
		k8.pack(&k, tk, nh, hd);
		let p = t.elapsed().as_secs_f64();
		let t = Instant::now();
		super::attn_block_rows_k8(&q, &k, &k8, &v, nq, t0, nh, hd, 0.088, tk, &mut out);
		let b = t.elapsed().as_secs_f64();
		let t = Instant::now();
		k8.pack_v(&v);
		let pv = t.elapsed().as_secs_f64();
		let t = Instant::now();
		super::attn_block_rows_k8(&q, &k, &k8, &v, nq, t0, nh, hd, 0.088, tk, &mut out);
		let c = t.elapsed().as_secs_f64();
		println!(
			"round {round}: f16 {:.1} ms ({:.0} GFLOP/s), k8 {:.1} ms ({:.0}) + pack {:.1} ms, kv8 {:.1} ms ({:.0}) + pack {:.1} ms",
			a * 1e3,
			flop / a / 1e9,
			b * 1e3,
			flop / b / 1e9,
			p * 1e3,
			c * 1e3,
			flop / c / 1e9,
			pv * 1e3
		);
	}
}
