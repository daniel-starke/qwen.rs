//! Muse-Glimmer-1.5-30B's matrices (`nv`) in the engine's 4-bit trellis code and in NVFP4, at the
//! model's sizes: a layer's products in the order the engine needs them, four layers of random
//! weights one after the other, for one position, a few, and a piece; and the output head.
//!
//! The trellis code goes through the engine's kernels, int8 activations. NVFP4 has a scale for every
//! 16 weights:
//!
//! - codes `[rows][k / 32][16]`, a byte the same element of two blocks that follow each other, the first
//!   one's in the low half
//! - scales, E4M3, `[rows / 16][k / 16][16 rows]`
//!
//! and takes int8 activations (`nv_gemv.glsl`), or f16 ones (`-DXF`, and `nv_gemm.glsl` for a piece).

use super::*;
use quant::trellis::level;

/// layers, and that of the head
const LAYERS: usize = 52;
/// layers of weights: more than the card's cache holds
const COPIES: usize = 4;
/// Positions of a piece.
const PIECE: usize = 1024;
/// A layer's steps, rows and columns: q, k, v and the gate, o, gate and up, down.
const STEPS: [[usize; 2]; 4] = [[8704, 6656], [6656, 4096], [39936, 6656], [6656, 19968]];
const HEAD: [usize; 2] = [202048, 6656];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
	Trellis,
	NvInt8,
	NvF16,
}

/// A matrix: its codes, and a scale per row or per block.
struct Mat {
	n: usize,
	k: usize,
	q: Buf,
	s: Buf,
	/// the same on the host, of the first copy
	host: Option<(Vec<u8>, Vec<u8>)>,
	bytes: usize,
}

impl Mat {
	fn new(vk: &Vk, r: &mut Rng, [n, k]: [usize; 2], nv: bool, keep: bool) -> Res<Mat> {
		let mut q = r.bytes(n * k / 2);
		let s: Vec<u8> = match nv {
			true => {
				// (no code is a negative zero, no scale is below the normal ones)
				for b in &mut q {
					*b &= if *b & 15 == 8 { 0xF0 } else { 0xFF };
					*b &= if *b >> 4 == 8 { 0x0F } else { 0xFF };
				}
				let s = r.bytes(n * k / 16);
				s.iter().map(|b| 0x40 + b % 0x38).collect()
			}
			false => (0..n)
				.flat_map(|i| (1e-3 * (1.0 + (i % 97) as f32 / 97.0)).to_le_bytes())
				.collect(),
		};
		Ok(Mat {
			n,
			k,
			q: vk.upload(&q)?,
			s: vk.upload(&s)?,
			bytes: q.len() + s.len(),
			host: keep.then_some((q, s)),
		})
	}

	/// The value of weight `e` of row `r`, with its scale.
	fn weight(&self, r: usize, e: usize, nv: bool) -> f64 {
		let (q, s) = self.host.as_ref().expect("kept");
		let (row, k) = (self.k / 2, self.k);
		if nv {
			let c = q[r * row + e / 32 * 16 + e % 16] >> (4 * (e / 16 % 2)) & 15;
			let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
			let b = s[(r / 16 * (k / 16) + e / 16) * 16 + r % 16];
			let by = (1.0 + (b & 7) as f64 / 8.0) * 2f64.powi((b >> 3) as i32 - 7);
			return if c & 8 != 0 { -v * by } else { v * by };
		}
		// what follows the byte: 32 further in the row, or in the row 16 further on
		let (span, i) = ((8192 / k).next_power_of_two(), e / 2);
		let next = match i + 32 < row {
			true => q[r * row + i + 32],
			false if !(r / 16 + 1).is_multiple_of(span) => q[(r + 16) * row + i % 32],
			false => q[r * row + i],
		};
		let z = q[r * row + i] as u32 | (next as u32) << 8;
		let by = f32::from_le_bytes(s[4 * r..4 * r + 4].try_into().unwrap());
		level(z >> (4 * (e % 2)) & 0xFFF) as f64 * by as f64
	}
}

/// Subgroups of a workgroup and rows of each for so many positions, as the engine takes them.
fn shared_out(rows: usize, np: usize, four: bool) -> [usize; 2] {
	let even = if np <= 2 { 1024 } else { 512 };
	let last = if np <= 2 && !four { 5 } else { 4 };
	let shares = &[[8, 4], [4, 4], [2, 4], [1, 4], [1, 2]][..last];
	let fits = shares.iter().find(|[sg, r]| rows / (sg * r) >= even);
	*fits.unwrap_or(&shares[last - 1])
}

/// What every product reads and writes beside its matrix.
struct Io {
	/// by width: int8 activations and f16 ones `[positions][k]`
	x: Vec<(usize, Buf, Buf)>,
	xi: Vec<i8>,
	ts: Buf,
	y: Buf,
}

const G: f32 = 1e-3;

/// The kernel of a product and its dispatch.
fn product(
	vk: &Vk,
	kind: Kind,
	m: &Mat,
	io: &Io,
	np: usize,
	form: [u32; 3],
) -> Res<(Pipe, [u32; 3], Vec<u32>)> {
	let (n, k) = (m.n as u32, m.k as u32);
	let (_, xi, xf) = io.x.iter().find(|x| x.0 == m.k).ok_or("no input")?;
	let x = if kind == Kind::NvF16 { xf } else { xi };
	let mut push: Vec<u32> = [m.q, m.s, *x, io.ts, io.y]
		.iter()
		.flat_map(|b| [b.addr as u32, (b.addr >> 32) as u32])
		.collect();
	push.push(n);
	if kind != Kind::Trellis {
		push.push(G.to_bits());
	}
	let (p, grid) = if np <= 8 {
		let [sg, r] = shared_out(m.n, np, kind != Kind::Trellis).map(|v| v as u32);
		let p = match kind {
			Kind::Trellis => vk.pipe(
				spv!("../../../chat/src/shaders/pl_gemv"),
				&[32 * sg, k, np as u32, 0, r],
			)?,
			Kind::NvInt8 => vk.pipe(spv!("nv_gemv"), &[32 * sg, k, np as u32])?,
			Kind::NvF16 => vk.pipe(spv!("nv_gemv_f"), &[32 * sg, k, np as u32])?,
		};
		(p, [n / (sg * r), 1, 1])
	} else {
		let [br, bt, sum] = form;
		let p = match kind {
			Kind::Trellis => vk.pipe(spv!("../../../chat/src/shaders/pl_gemm"), &[k, bt, br])?,
			_ => vk.pipe(spv!("nv_gemm"), &[k, br, bt, sum])?,
		};
		(p, [n / (64 * br), np as u32 / (16 * bt), 1])
	};
	Ok((p, grid, push))
}

/// The largest error of sampled results against f64 sums, relative to the operands' norms.
fn check(vk: &Vk, kind: Kind, m: &Mat, io: &Io, np: usize) -> Res<f64> {
	let y: Vec<f32> = vk.download(io.y, m.n * np)?;
	let mut worst = 0f64;
	for i in 0..60 {
		// the last row of the last position is among them
		let (r, p) = (m.n - 1 - i * 1009 % m.n, np - 1 - i * 7 % np);
		let (mut sum, mut a, mut b) = (0f64, 0f64, 0f64);
		for e in 0..m.k {
			// (the trellis kernels take of every 32 elements the even ones first)
			let at = match kind {
				Kind::Trellis => e / 32 * 32 + e % 32 / 2 + e % 2 * 16,
				_ => e,
			};
			let x = io.xi[p * m.k + at] as f64;
			let x = if kind == Kind::NvF16 {
				from_f16(to_f16(x as f32 / 128.0)) as f64
			} else {
				x
			};
			let w = m.weight(r, e, kind != Kind::Trellis);
			sum += w * x;
			(a, b) = (a + w * w, b + x * x);
		}
		let by = 0.01
			* (1.0 + (p % 89) as f64 / 89.0)
			* if kind == Kind::Trellis { 1.0 } else { G as f64 };
		let got = y[p * m.n + r] as f64 / by;
		worst = worst.max((got - sum).abs() / (a * b).sqrt());
	}
	Ok(worst)
}

pub fn nv(vk: &Vk, secs: f64) -> Res<()> {
	println!(
		"Windows grants this process {:.2} GiB",
		vk.vram().budget as f64 / (1u64 << 30) as f64
	);
	let mut r = Rng(0x9E37_79B9_7F4A_7C15);
	let widest = STEPS.iter().map(|s| s[1]).max().unwrap();
	let xi: Vec<i8> = r
		.bytes(PIECE * widest)
		.iter()
		.map(|&b| (b as i8).max(-127))
		.collect();
	let xf: Vec<u16> = xi.iter().map(|&v| to_f16(v as f32 / 128.0)).collect();
	let mut x = Vec::new();
	for k in [4096, 6656, 19968] {
		x.push((
			k,
			vk.upload(&xi[..PIECE * k])?,
			vk.upload(&xf[..PIECE * k])?,
		));
	}
	let ts: Vec<f32> = (0..PIECE)
		.map(|i| 0.01 * (1.0 + (i % 89) as f32 / 89.0))
		.collect();
	let most = STEPS.iter().map(|s| s[0]).max().unwrap() * PIECE;
	let io = Io {
		x,
		xi,
		ts: vk.upload(&ts)?,
		y: vk.buf(4 * most as u64, Mem::Vram)?,
	};
	for nv in [false, true] {
		let mut ms = Vec::new();
		for c in 0..COPIES {
			for s in STEPS {
				ms.push(Mat::new(vk, &mut r, s, nv, c == 0)?);
			}
		}
		let head = Mat::new(vk, &mut r, HEAD, nv, true)?;
		let layers: usize = ms.iter().map(|m| m.bytes).sum();
		let all = (layers / COPIES * LAYERS + head.bytes) as f64;
		println!(
			"{}: layers and head {:.2} GiB",
			if nv { "NVFP4" } else { "trellis code" },
			all / (1u64 << 30) as f64
		);
		let kinds = if nv {
			&[Kind::NvInt8, Kind::NvF16][..]
		} else {
			&[Kind::Trellis]
		};
		for &kind in kinds {
			// (rows and positions of a subgroup in 16s, sums of a step in f16)
			let pieces: &[[u32; 3]] = match kind {
				Kind::Trellis => &[[2, 8, 0]],
				Kind::NvInt8 => &[],
				Kind::NvF16 => &[[4, 4, 0], [4, 4, 1], [2, 8, 0], [2, 8, 1], [2, 4, 1]],
			};
			let few = [1, 2, 4, 8].map(|np| (np, [0; 3]));
			for (np, form) in few.into_iter().chain(pieces.iter().map(|&f| (PIECE, f))) {
				let one = |ms: &[&Mat], secs: f64| -> Res<(f64, f64, f64)> {
					let mut err = 0f64;
					let ps = ms.iter().map(|m| product(vk, kind, m, &io, np, form));
					let ps = ps.collect::<Res<Vec<_>>>()?;
					let ds: Vec<Disp> = ps
						.iter()
						.map(|(pipe, grid, push)| Disp {
							pipe,
							bufs: Vec::new(),
							push: push.clone(),
							grid: *grid,
							args: None,
						})
						.collect();
					for (m, d) in ms.iter().zip(&ds).filter(|(m, _)| m.host.is_some()) {
						vk.record(std::slice::from_ref(d), 1, true)?.run()?;
						err = err.max(check(vk, kind, m, &io, np)?);
					}
					let steps: Vec<&[Disp]> = ds.iter().map(std::slice::from_ref).collect();
					let t1 = vk.record_chain(&steps, 1, false)?.run()?.max(1e-6);
					let reps = (0.02 / t1).ceil() as usize;
					let (t, watts) = sustained(&vk.record_chain(&steps, reps, false)?, secs)?;
					ps.into_iter().for_each(|p| vk.drop_pipe(p.0));
					Ok((t / reps as f64, watts, err))
				};
				let (t, watts, e) = one(&ms.iter().collect::<Vec<_>>(), secs)?;
				let mut line = format!("  {kind:?} {np:>4}");
				if np == PIECE {
					let macs =
						(STEPS.iter().map(|s| s[0] * s[1]).sum::<usize>() * COPIES * np) as f64;
					line += &format!(
						" {form:?}: a layer {:>7.1} us, {:>5.1} TMAC/s, all layers {:>6.1} ms",
						t / COPIES as f64 * 1e6,
						macs / t / 1e12,
						t / COPIES as f64 * LAYERS as f64 * 1e3
					);
				} else {
					let (h, _, eh) = one(&[&head], secs.min(0.5))?;
					line += &format!(
						": a layer {:>7.1} us, {:>4.0} GB/s, head {:>7.1} us, all {:>6.2} ms",
						t / COPIES as f64 * 1e6,
						layers as f64 / t / GB,
						h * 1e6,
						(t / COPIES as f64 * LAYERS as f64 + h) * 1e3
					);
					// (this closure's error is the worse of both)
					line += if eh > 1e-3 { "  HEAD WRONG" } else { "" };
				}
				println!(
					"{line}  {watts:>4.0} W  err {e:.1e}{}",
					if e > 1e-3 { "  WRONG" } else { "" }
				);
			}
		}
		for m in ms.iter().chain([&head]) {
			vk.free(m.q);
			vk.free(m.s);
		}
	}
	for (_, a, b) in io.x {
		vk.free(a);
		vk.free(b);
	}
	vk.free(io.ts);
	vk.free(io.y);
	Ok(())
}
