//! The discrete GPU's limit of workgroups a dispatch: a kernel that takes a row a workgroup can
//! pass it with a large image, and the card would then compute some of the rows without an error.

#![cfg(feature = "vulkan")]

use imagegen::card::{push, Pool, ROWS};
use offload::card::{Card, Disp};

/// `rms.glsl` over `n` rows of 256: what it returns, and the rows it wrote.
fn normed(c: &Card, n: usize) -> Result<usize, String> {
	const D: usize = 256;
	let pipe = c.pipe(include_bytes!("../src/shaders/rms_f.spv"), &[D as u32])?;
	let mut p = Pool::new(c);
	let (x, w) = (p.put(&vec![2f32; n * D])?, p.put(&vec![1f32; D])?);
	let y = p.put(&vec![0f32; n * D])?;
	let d = Disp {
		pipe: &pipe,
		bufs: vec![],
		push: push(&[x.addr, w.addr, y.addr], &[0]),
		grid: [1, n as u32, 1],
		args: None,
	};
	let r = c.record(&[d], 1, true).and_then(|j| j.run());
	c.drop_pipe(pipe);
	r?;
	let y = imagegen::card::read(c, y, 0, n * D)?;
	Ok(y.chunks_exact(D)
		.filter(|r| r.iter().all(|&v| v == 1.0))
		.count())
}

#[test]
fn a_dispatch_past_the_limit_is_refused() {
	let Ok(c) = Card::new(None) else {
		eprintln!("no card: skipped");
		return;
	};
	assert_eq!(normed(&c, ROWS).unwrap(), ROWS);
	let e = normed(&c, 65536 + 128).unwrap_err();
	assert!(e.contains("workgroups"), "{e}");
}
