//! The zones behind the pieces of the build's VRAM (`cardbuild::gpu::GUARD`): in a test binary of its
//! own, since they hold for a whole process.
#![cfg(feature = "vulkan")]

use cardbuild::gpu::{El, Gpu, Steps, GUARD};

#[test]
fn a_kernel_that_writes_behind_its_piece_is_named() {
	GUARD.get_or_init(|| 0x7fff_7fff);
	let Ok(mut g) = Gpu::new() else {
		eprintln!("no card: skipped");
		return;
	};
	let start = g.mark();
	let zero = |g: &mut Gpu, at, n: usize| {
		g.run(Steps::default().el(El::Zero, [None, None, Some(at), None], [n, 1], [0, 0]))
	};
	let (a, b) = (g.alloc(1024).unwrap(), g.alloc(1000).unwrap());
	zero(&mut g, a, 1024).unwrap();
	zero(&mut g, b, 1000).unwrap();
	// (within the arena, so the card reports nothing)
	let e = zero(&mut g, a, 1024 + 256).unwrap_err();
	assert!(
		e.starts_with("256 values written behind a piece of 4096 bytes, the first 0 bytes"),
		"{e}"
	);
	assert!(e.contains("Zero") || e.contains("El"), "{e}");
	// what is given back and taken again has whole zones
	g.reset(&start);
	let a = g.alloc(1024).unwrap();
	zero(&mut g, a, 1024).unwrap();
	assert_eq!(g.download::<u32>(a, 1024).unwrap(), [0; 1024]);
}
