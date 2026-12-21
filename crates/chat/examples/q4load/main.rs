//! Loads Qwen4-35B-A3B and checks that every byte arrived: the dense parts by
//! reading VRAM back, the experts by a checksum the card computes over each
//! one at the address its table has. Then exchanges experts between RAM and
//! VRAM, with the checksums computed during and after each exchange.
//!
//!     cargo run --release -p chat --features vulkan --example q4load -- MODEL.card [ROUNDS]
//!
//! `QWEN_VRAM_CAP_MB` stands in for a smaller card, `vramhog` (an example of
//! `offload`) for another application; `QWEN_LOAD_TIMING=1` shows the load's
//! parts.

use std::time::Instant;

use chat::config::Config;
use chat::weights::{read_direct, Files, Weights};
use offload::card::{Card, Disp, Job, Mem};

type Res<T> = Result<T, String>;

/// Experts an exchange moves.
const MOVES: usize = 96;

fn checksum(b: &[u8]) -> u32 {
	b.chunks_exact(4)
		.map(|c| u32::from_le_bytes(c.try_into().unwrap()))
		.zip((1u32..).step_by(2))
		.fold(0, |s, (w, k)| s.wrapping_add(w.wrapping_mul(k)))
}

fn main() -> Res<()> {
	quant::ltime::start();
	let a: Vec<String> = std::env::args().skip(1).collect();
	let c = Config::parse(a.first().ok_or("q4load MODEL.card [ROUNDS]")?)?;
	let rounds = a.get(1).map_or(Ok(8), |v| v.parse::<usize>());
	let rounds = rounds.map_err(|_| "ROUNDS is a number")?;
	let t = Instant::now();
	let w = Files::open(&c)?.load()?;
	println!("loaded in {:.2} s", t.elapsed().as_secs_f64());
	dense(&w, &c)?;
	experts(w, rounds)
}

/// The dense parts in VRAM against the files.
fn dense(w: &Weights, c: &Config) -> Res<()> {
	let mut n = 0;
	for d in w.layers.iter().chain([&w.mixer, &w.head]) {
		let got = d.download()?;
		let b = read_direct(d.path(), d.start(), got.len())?;
		if b.bytes()[..got.len()] != got[..] {
			return Err(format!("{}: differs in VRAM", d.path().display()));
		}
		n += got.len();
	}
	// one tensor by its name
	let t = w.layers[0].tensor("router")?;
	if t.shape != [w.dims.ne, w.dims.w] || t.dtype != "F32" {
		return Err(format!("router is {t:?}"));
	}
	println!(
		"dense parts: {:.2} GiB in VRAM as in the files of {}",
		n as f64 / (1u64 << 30) as f64,
		c.weights.display()
	);
	Ok(())
}

fn experts(mut w: Weights, rounds: usize) -> Res<()> {
	let card: Card = w.card.clone();
	let n = w.experts.places().experts();
	let size = w.experts.bytes(0).len();
	let mut want = vec![0u32; n];
	{
		let (x, p) = (&w.experts, want.as_mut_ptr() as usize);
		quant::par_for(n, move |e| {
			let s = checksum(x.bytes(e as u32));
			// SAFETY: every call has its own element
			unsafe { *(p as *mut u32).add(e) = s };
		});
	}
	let pipe = card.pipe(include_bytes!("sum.spv"), &[])?;
	let out = card.buf(n as u64 * 4, Mem::HostCached)?;
	// a layer a dispatch; a job of them all runs for up to a second
	let ds: Vec<Disp> = (0..n)
		.step_by(w.dims.ne)
		.map(|first| Disp {
			pipe: &pipe,
			bufs: vec![w.experts.table(), out],
			push: vec![first as u32, size as u32 / 16],
			grid: [w.dims.ne as u32, 1, 1],
			args: None,
		})
		.collect();
	let jobs: Vec<Job> = ds
		.iter()
		.map(|d| card.record(std::slice::from_ref(d), 1, false))
		.collect::<Res<_>>()?;
	let start = || -> Res<()> {
		out.slice::<u32>(n).fill(0);
		jobs.iter().try_for_each(Job::submit)
	};
	let finish = |when: &str| -> Res<f64> {
		let t = jobs.iter().map(Job::wait).sum::<Res<f64>>()?;
		let got = out.slice::<u32>(n);
		let bad: Vec<usize> = (0..n).filter(|&e| got[e] != want[e]).collect();
		if !bad.is_empty() {
			return Err(format!("{when}: {} experts differ: {bad:?}", bad.len()));
		}
		Ok(t)
	};
	start()?;
	println!(
		"experts: all {n} correct, {} of them in VRAM, read in {:.0} ms",
		w.experts.places().slots(),
		1e3 * finish("after the load")?
	);
	let slots = w.experts.places().slots();
	let mut r = 0x9E37_79B9_7F4A_7C15u64;
	let mut next = |m: usize| {
		r ^= r << 13;
		r ^= r >> 7;
		r ^= r << 17;
		(r >> 16) as usize % m
	};
	let k = MOVES.min(slots).min(n - slots);
	let (mut begin, mut seen) = (0f64, std::collections::HashSet::new());
	for i in 0..rounds {
		let mut moves: Vec<(u32, u32)> = Vec::new();
		while moves.len() < k {
			let m = (next(n) as u32, next(slots) as u32);
			let p = w.experts.places();
			if p.slot(m.0).is_none() && moves.iter().all(|o| o.0 != m.0 && o.1 != m.1) {
				moves.push(m);
			}
		}
		seen.extend(moves.iter().map(|m| m.1));
		let t = Instant::now();
		w.experts.begin(&moves)?;
		begin += t.elapsed().as_secs_f64();
		start()?;
		finish(&format!("exchange {i}, under way"))?;
		w.experts.end()?;
		if let Some(m) = moves
			.iter()
			.find(|m| w.experts.places().slot(m.0) != Some(m.1))
		{
			return Err(format!("expert {} is not in slot {}", m.0, m.1));
		}
		start()?;
		finish(&format!("exchange {i}, done"))?;
	}
	println!(
		"{rounds} exchanges of {k} experts over {} slots: all correct during and after each; {:.0} us to start one",
		seen.len(),
		1e6 * begin / rounds.max(1) as f64
	);
	let back = w.experts.fit()?;
	start()?;
	finish("after giving slots back")?;
	let v = w.card.vram();
	println!(
		"{back} slots given back since the load, {} left; {:.2} GiB of VRAM in use, {:.2} granted",
		w.experts.places().slots(),
		v.used as f64 / (1u64 << 30) as f64,
		v.budget as f64 / (1u64 << 30) as f64
	);
	drop((jobs, ds));
	card.drop_pipe(pipe);
	card.free(out);
	Ok(())
}
