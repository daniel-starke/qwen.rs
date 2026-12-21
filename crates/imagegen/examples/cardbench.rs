//! `cardbench IMAGE.card [SIDE] [STEPS] [PROMPT_ROWS]`: seconds of a denoising step of the card
//! backend's transformer at SIDE x SIDE pixels (default 1024), and of the text encoder.

#[cfg(feature = "vulkan")]
fn run() -> Result<(), String> {
	use imagegen::config::CardCfg;
	use imagegen::qimage::{
		carddit::Mods,
		dit::{layout, Rope},
		pipeline::{noise, OnCard},
		Config,
	};
	use std::time::Instant;
	let a: Vec<String> = std::env::args().collect();
	let num = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
	let (side, steps, rows) = (num(2, 1024) / 16, num(3, 4), num(4, 60));
	let c = CardCfg::parse(
		a.get(1)
			.ok_or("cardbench IMAGE.card [SIDE] [STEPS]")?
			.as_ref(),
	)?;
	let cfg = Config::load(&c.checkpoint)?;
	let te = imagegen::te::TextEncoder::open(&c.checkpoint, &cfg.te)?;
	let mut m = OnCard::load(&c, &cfg, &te, |_, _, _| {})?;
	let ids: Vec<u32> = (0..rows as u32).map(|i| 1000 + 37 * i).collect();
	let mut hidden = Vec::new();
	for _ in 0..3 {
		let t = Instant::now();
		hidden = m.te.encode_ids(&te, &ids, None)?;
		println!(
			"text encoder {rows} rows: {:.3} s",
			t.elapsed().as_secs_f64()
		);
	}
	let lay = layout(&vec![false; rows], &[], (side, side))?;
	let d = &mut m.dit;
	d.begin(&lay, &Rope::new(&cfg.dit, &lay.ids), Mods::Times(&[0.7]))?;
	d.prefix(&hidden, &lay, &[])?;
	let x = noise(1, cfg.dit.in_ch, side, side);
	let mut sum = 0f64;
	for i in 0..steps {
		let t = Instant::now();
		let e = quant::energy::now();
		let v = d.velocity(0, &x)?;
		let s = t.elapsed().as_secs_f64();
		let e = quant::energy::now().since(&e).gpu.unwrap_or(0.0);
		println!("step {i}: {s:.3} s, {:.0} W", e / s);
		sum = v.iter().map(|v| *v as f64).sum();
	}
	println!(
		"sum {sum:.6}, VRAM {:.2} GB",
		m.card.vram().used as f64 / 1e9
	);
	Ok(())
}

fn main() {
	#[cfg(feature = "vulkan")]
	if let Err(e) = run() {
		eprintln!("cardbench: {e}");
		std::process::exit(1);
	}
}
