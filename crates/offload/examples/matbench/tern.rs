//! Ternary GEMVs on the matrices of a ternary GGUF (`--gguf FILE`, TQ1_0):
//! the matrices of its first four layers (three delta-nets and an attention
//! layer, a quarter of the 27B's pattern) one after the other as a decoded
//! token runs them, in layouts of the same weights (`TERN_FMT`):
//!
//! - 0-3 packed dot products (`tern.glsl`): TQ1_0's bytes, 2-bit codes, +1 / -1
//!   bit planes, 2-bit codes two words a lane
//! - 4, 5 (8 positions only) cooperative matrices loaded by `coopMatLoad`,
//!   2-bit codes decoded element by element or through shared memory
//!   (`tern_cm.glsl`)
//! - 6, 7 cooperative matrices the lanes fill from their own loads, 1 to 8
//!   positions as 8: 2-bit codes (`tern_cl.glsl`), five trits a byte
//!   (`tern_c3.glsl`)
//! - 8, 9 five trits a byte with x through shared memory: A too (8), A filled
//!   by the lanes (9); 9 with a pair's loads issued at its start (10), and
//!   the next pair's weights loaded ahead (11) (`tern_c3h.glsl`)
//!
//! `TERN_R` rows a subgroup (0-3), 16-row tiles a subgroup (4, 5, 7-11) (4),
//! `TERN_SG` subgroups a workgroup (4; `TERN_SGK=K:N,..`: N for matrices of
//! width K), `TERN_KS` / `TERN_KSW` workgroups that split a row tile's blocks
//! for matrices of up to 6144 rows / wider ones (10, 11; 1), `TERN_NC`
//! positions a chunk (0-3; 8: all), `TERN_UN` blocks a step (6; 1),
//! `TERN_PPS` pairs of blocks a subgroup (7-11: subgroups by the matrix width
//! instead of `TERN_SG`), `TERN_FMT` / `TERN_NP` only that layout / position
//! count, `TERN_MERGE` the matrices of a layer that read the same input as one
//! (q, k, v and the gates; the MLP's gate and up: what the engine runs side by
//! side in one step), `TERN_ROWS=A-B` only the matrices of A to B rows.
//! Between the dispatches a barrier that drains the card (default),
//! `TERN_CHAIN` compute-to-compute barriers only (how the engine orders a
//! token's steps), `TERN_FREE` none. `TERN_EACH` each matrix alone too (20
//! times: small ones then come from the L2 cache), `TERN_ONE` one workgroup a
//! dispatch (timing only: a step's fixed cost).

use super::*;
use std::path::Path;

const QK: usize = 256;
/// bytes of a TQ1_0 block: qs[48], qh[4], the f16 scale
const TQ1: usize = 54;
/// layers read
const LAYERS: usize = 4;

/// One matrix: its trits `[rows][k]` and block scales `[rows][k / 256]`.
struct Tern {
	rows: usize,
	k: usize,
	t: Vec<i8>,
	d: Vec<f32>,
	/// TQ1_0's 52 code bytes a block, as stored
	raw: Vec<[u8; 52]>,
}

/// Trit `n` of byte `c` (TQ1_0): -1, 0 or 1.
fn trit(c: u8, n: u32) -> i8 {
	let q = c.wrapping_mul(3u8.pow(n)) as u16;
	((q * 3) >> 8) as i8 - 1
}

fn decode(rows: usize, k: usize, b: &[u8]) -> Tern {
	let nb = k / QK;
	let mut t = vec![0i8; rows * k];
	let mut d = vec![0f32; rows * nb];
	let mut raw = Vec::with_capacity(rows * nb);
	for (i, blk) in b.chunks_exact(TQ1).enumerate() {
		let o = &mut t[i * QK..(i + 1) * QK];
		for r in 0..QK {
			o[r] = match r {
				0..160 => trit(blk[r % 32], (r / 32) as u32),
				160..240 => trit(blk[32 + (r - 160) % 16], ((r - 160) / 16) as u32),
				_ => trit(blk[48 + (r - 240) % 4], ((r - 240) / 4) as u32),
			};
		}
		d[i] = from_f16(u16::from_le_bytes([blk[52], blk[53]]));
		raw.push(blk[..52].try_into().unwrap());
	}
	Tern { rows, k, t, d, raw }
}

/// The words of `m` in layout `fmt`, block by block.
fn layout(m: &Tern, fmt: u32) -> Vec<u32> {
	let nb = m.k / QK;
	let wb = if fmt == 0 { 13 } else { 16 };
	let mut w = vec![0u32; m.rows * wb * nb];
	for r in 0..m.rows {
		for b in 0..nb {
			let t = &m.t[(r * nb + b) * QK..][..QK];
			let mut words = [0u32; 16];
			match fmt {
				0 => {
					let raw = &m.raw[r * nb + b];
					for (k, c) in raw.chunks_exact(4).enumerate() {
						words[k] = u32::from_le_bytes(c.try_into().unwrap());
					}
				}
				4 => {
					// bits 2j of byte c of a 128 chunk: element 32 j + c
					for (e, &v) in t.iter().enumerate() {
						let (h, j, c) = (e / 128, (e % 128) / 32, e % 32);
						let by = h * 32 + c;
						words[by / 4] |= ((v + 1) as u32) << (8 * (by % 4) + 2 * j);
					}
				}
				1 => {
					// bits 2j of word k: elements 4 (16 j + k) ..+3
					for (e, &v) in t.iter().enumerate() {
						let (xw, by) = (e / 4, e % 4);
						let (j, k) = (xw / 16, xw % 16);
						words[k] |= ((v + 1) as u32) << (8 * by + 2 * j);
					}
				}
				_ => {
					for (e, &v) in t.iter().enumerate() {
						let (k, i) = (e / 32, e % 32);
						match v {
							1 => words[k] |= 1 << i,
							-1 => words[8 + k] |= 1 << i,
							_ => {}
						}
					}
				}
			}
			for (k, &v) in words.iter().take(wb).enumerate() {
				w[(r * nb + b) * wb + k] = v;
			}
		}
	}
	w
}

/// `tern_cl.glsl`'s weights: per 16 rows, block and half a uvec4 a lane,
/// bytes in the A fragment's order, bits 2 j the code of product 4 h + j.
fn lane_layout(m: &Tern) -> Vec<u32> {
	let nb = m.k / QK;
	let mut w = vec![0u32; m.rows * m.k / 16];
	for rt in 0..m.rows / 16 {
		for b in 0..nb {
			for h in 0..2 {
				for l in 0..32 {
					let o = (((rt * nb + b) * 2 + h) * 32 + l) * 4;
					for q in 0..16 {
						let row = rt * 16 + l / 4 + if q >= 8 { 8 } else { 0 };
						for j in 0..4 {
							let e = (l % 4) * 64 + (4 * h + j) * 8 + q % 8;
							let c = (m.t[row * m.k + b * QK + e] + 1) as u32;
							w[o + q / 4] |= c << (8 * (q % 4) + 2 * j);
						}
					}
				}
			}
		}
	}
	w
}

/// `tern_c3.glsl`'s weights: per pair of blocks and lane 12 words of five
/// trits a byte and a word of 2-bit codes. `at(l, product, q)` says which
/// weight byte q of a lane's product is: (row in the 16, element of the block).
fn base3_layout(m: &Tern, at: impl Fn(usize, usize, usize) -> (usize, usize)) -> Vec<u32> {
	let nb = m.k / QK;
	let npr = nb / 2;
	let mut w = vec![0u32; m.rows / 16 * npr * 104 * 4];
	for rt in 0..m.rows / 16 {
		for pr in 0..npr {
			let wb = (rt * npr + pr) * 104 * 4;
			for l in 0..32 {
				// digits of the lane's 48 bytes, trit n of byte j at [j][n]
				let mut dig = [[0u32; 5]; 48];
				for be in 0..2 {
					let b = 2 * pr + be;
					for mm in 0..8 {
						for q in 0..16 {
							let (wd, by) = (q / 4, q % 4);
							let (ro, e) = at(l, mm, q);
							let c = (m.t[(rt * 16 + ro) * m.k + b * QK + e] + 1) as u32;
							let el = 4 * mm + wd;
							if el < 30 {
								let f = 30 * be + el;
								dig[(f / 5) * 4 + by][f % 5] = c;
							} else {
								w[(wb + 96 * 4) + l] |= c << (8 * by + 2 * (2 * be + el - 30));
							}
						}
					}
				}
				for (j, d) in dig.iter().enumerate() {
					let v: u32 = (0..5).map(|n| d[n] * 3u32.pow(4 - n as u32)).sum();
					let c = (v * 256).div_ceil(243) as u8;
					for (n, &dn) in d.iter().enumerate() {
						assert_eq!(trit(c, n as u32) as i32 + 1, dn as i32);
					}
					// word k = j / 4: uvec4 k / 4 of the lane, component k % 4
					let k = j / 4;
					w[wb + ((k / 4) * 32 + l) * 4 + k % 4] |= (c as u32) << (8 * (j % 4));
				}
			}
		}
	}
	w
}

fn read(path: &Path, merge: bool) -> Res<Vec<Tern>> {
	let g = gguf::parse_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
	let mut v: Vec<((usize, usize, &str), Tern)> = Vec::new();
	for t in &g.tensors {
		let l: Option<usize> = t
			.name
			.strip_prefix("blk.")
			.and_then(|s| s.split('.').next())
			.and_then(|s| s.parse().ok());
		if t.ggml_type != gguf::GgmlType::TQ1_0 || l.is_none_or(|l| l >= LAYERS) {
			continue;
		}
		let (k, rows) = (t.dims[0] as usize, t.dims[1] as usize);
		let b = g
			.read_tensor_bytes(path, t)
			.map_err(|e| format!("{}: {e}", t.name))?;
		let m = decode(rows, k, &b);
		// matrices of a layer that read the same input: one dispatch
		let group = match t.name.rsplit('.').nth(1) {
			Some("attn_qkv" | "attn_gate" | "attn_q" | "attn_k" | "attn_v") => "in",
			Some("ffn_gate" | "ffn_up") => "ffn",
			_ => "",
		};
		let key = (l.unwrap(), k, group);
		match v
			.iter_mut()
			.find(|(k2, _): &&mut (_, Tern)| merge && !group.is_empty() && *k2 == key)
		{
			Some((_, o)) => {
				o.rows += m.rows;
				o.t.extend(m.t);
				o.d.extend(m.d);
				o.raw.extend(m.raw);
			}
			None => v.push((key, m)),
		}
	}
	// TERN_ROWS=A-B: only the matrices of A to B rows
	if let Some((a, b)) = std::env::var("TERN_ROWS").ok().and_then(|r| {
		let (a, b) = r.split_once('-')?;
		Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
	}) {
		v.retain(|(_, m)| (a..=b).contains(&m.rows));
	}
	if v.is_empty() {
		return Err(format!("{}: no TQ1_0 matrices", path.display()));
	}
	Ok(v.into_iter().map(|(_, m)| m).collect())
}

pub fn tern(vk: &Vk, path: &Path, secs: f64) -> Res<()> {
	let (rr, sg): (u32, u32) = (
		std::env::var("TERN_R")
			.ok()
			.and_then(|v| v.parse().ok())
			.unwrap_or(4),
		std::env::var("TERN_SG")
			.ok()
			.and_then(|v| v.parse().ok())
			.unwrap_or(4),
	);
	let nc: u32 = std::env::var("TERN_NC")
		.ok()
		.and_then(|v| v.parse().ok())
		.unwrap_or(8);
	let pps: u32 = std::env::var("TERN_PPS")
		.ok()
		.and_then(|v| v.parse().ok())
		.unwrap_or(0);
	let un: u32 = std::env::var("TERN_UN")
		.ok()
		.and_then(|v| v.parse().ok())
		.unwrap_or(1);
	println!(
		"rows a subgroup {rr}, subgroups a workgroup {sg}, positions a chunk {nc}, blocks a step {un}"
	);
	let ms = read(path, std::env::var("TERN_MERGE").is_ok())?;
	let weights: usize = ms.iter().map(|m| m.rows * m.k).sum();
	println!(
		"{} matrices of layers 0-{}, {:.2} G weights a pass",
		ms.len(),
		LAYERS - 1,
		weights as f64 / GB
	);
	let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
	let kmax = ms.iter().map(|m| m.k).max().unwrap();
	let rmax = ms.iter().map(|m| m.rows).max().unwrap();
	let np_max = 8;
	let xi: Vec<i8> = rng
		.bytes(np_max * kmax)
		.iter()
		.map(|&b| (b as i8).max(-127))
		.collect();
	let ts = vec![1f32; np_max];
	let gts = vk.upload(&ts)?;
	let y = vk.buf((np_max * rmax * 4) as u64, Mem::Vram)?;
	let names = [
		"TQ1_0",
		"2-bit",
		"+/- planes",
		"2-bit, 2 words a lane",
		"2-bit, cooperative matrices",
		"2-bit, cooperative matrices, decoded in shared memory",
		"2-bit, cooperative matrices filled by the lanes",
		"base 3, cooperative matrices filled by the lanes",
		"base 3, cooperative matrices through shared memory",
		"base 3, lanes fill A, x through shared memory",
		"base 3, FMT 9 with a pair's loads first",
		"base 3, FMT 10 with the next pair's weights loaded ahead",
	];
	let only = |n: &str| std::env::var(n).ok().and_then(|v| v.parse::<usize>().ok());
	for fmt in 0..12u32 {
		if only("TERN_FMT").is_some_and(|f| f != fmt as usize) {
			continue;
		}
		let mut bufs = Vec::new();
		let mut bytes = 0usize;
		for m in &ms {
			let w = if fmt == 7 {
				// the A fragments' order: rows l / 4 and + 8, columns 4 (l % 4)
				// and + 16
				base3_layout(m, |l, mm, q| {
					(
						l / 4 + if q >= 8 { 8 } else { 0 },
						(l % 4) * 64 + mm * 8 + q % 8,
					)
				})
			} else if fmt >= 9 {
				// the A fragments' order over x elements 32 m ..+31
				base3_layout(m, |l, mm, q| {
					(
						l / 4 + if q >= 8 { 8 } else { 0 },
						32 * mm + 4 * (l % 4) + q % 4 + if q % 8 >= 4 { 16 } else { 0 },
					)
				})
			} else if fmt == 8 {
				// A row l / 2, column 16 (l % 2) + q of product m: x element
				// 32 m + 16 (l % 2) + q
				base3_layout(m, |l, mm, q| (l / 2, 32 * mm + 16 * (l % 2) + q))
			} else if fmt == 6 {
				lane_layout(m)
			} else {
				layout(
					m,
					match fmt {
						3 => 1,
						5 => 4,
						_ => fmt,
					},
				)
			};
			bytes += w.len() * 4 + m.d.len() * 2;
			if fmt >= 4 {
				// scales [k / 256][rows]
				let nb = m.k / QK;
				let dt: Vec<f32> = (0..nb * m.rows)
					.map(|i| m.d[(i % m.rows) * nb + i / m.rows])
					.collect();
				bufs.push((vk.upload(&w)?, vk.upload(&dt)?));
			} else {
				bufs.push((vk.upload(&w)?, vk.upload(&m.d)?));
			}
		}
		println!(
			"{}: {:.1} MB, {:.3} bits a weight",
			names[fmt as usize],
			bytes as f64 / MB,
			8.0 * bytes as f64 / weights as f64
		);
		for np in [1usize, 2, 4, 8] {
			if only("TERN_NP").is_some_and(|n| n != np) || ((4..6).contains(&fmt) && np != 8) {
				continue;
			}
			// activations per matrix width: x [np][k / 4] words, block sums [np][k / 256]
			let mut xs_bufs = std::collections::HashMap::new();
			for m in &ms {
				if xs_bufs.contains_key(&m.k) {
					continue;
				}
				// FMT 6 and 7 always take 8 positions: those past np are zeros
				let npx = if fmt >= 6 { 8 } else { np };
				let x: Vec<i8> = (0..npx)
					.flat_map(|p| {
						let v = &xi[p * kmax..p * kmax + m.k];
						v.iter().map(move |&e| if p < np { e } else { 0 })
					})
					.collect();
				let mut sums: Vec<i32> = x
					.chunks_exact(QK)
					.map(|c| c.iter().map(|&v| v as i32).sum())
					.collect();
				if fmt >= 4 {
					// [k / 256][npx]
					let nb = m.k / QK;
					sums = (0..nb * npx)
						.map(|i| sums[(i % npx) * nb + i / npx])
						.collect();
				}
				xs_bufs.insert(m.k, (vk.upload(&x)?, vk.upload(&sums)?, x));
			}
			// FMT 10, 11: workgroups a row tile (KS) for matrices of up to 6144
			// rows (TERN_KS) and wider ones (TERN_KSW)
			let ks_of = |m: &Tern| -> u32 {
				let v = if m.rows <= 6144 {
					"TERN_KS"
				} else {
					"TERN_KSW"
				};
				match fmt >= 10 {
					true => only(v).unwrap_or(1) as u32,
					false => 1,
				}
			};
			// TERN_SGK=K:N,..: N subgroups a workgroup for matrices of width K
			let sg_of = |k: usize| -> Option<u32> {
				std::env::var("TERN_SGK").ok()?.split(',').find_map(|e| {
					let (a, b) = e.split_once(':')?;
					(a.parse::<usize>().ok()? == k).then_some(b.parse().ok()?)
				})
			};
			let mut pipes = std::collections::HashMap::new();
			for m in &ms {
				if let std::collections::hash_map::Entry::Vacant(e) = pipes.entry((m.k, ks_of(m))) {
					e.insert(if fmt >= 4 {
						vk.pipe(
							if fmt == 11 {
								spv!("tern_c3p")
							} else if fmt == 10 {
								spv!("tern_c3h")
							} else if fmt == 9 {
								spv!("tern_c3b")
							} else if fmt == 8 {
								spv!("tern_c3s")
							} else if fmt == 7 {
								spv!("tern_c3")
							} else if fmt == 6 {
								spv!("tern_cl")
							} else if fmt == 5 {
								spv!("tern_cms")
							} else {
								spv!("tern_cm")
							},
							&[
								32 * if let Some(n) = sg_of(m.k) {
									n
								} else if fmt >= 7 && pps > 0 {
									// subgroups by the matrix width
									(m.k as u32 / 512).div_ceil(pps).clamp(1, 32)
								} else {
									sg
								},
								m.k as u32,
								if fmt == 6 { un } else { rr },
								ks_of(m),
							][..if fmt >= 10 { 4 } else { 3 }],
						)?
					} else {
						vk.pipe(spv!("tern"), &[32 * sg, m.k as u32, np as u32, fmt, rr, nc])?
					});
				}
			}
			// FMT 10, 11: each dispatch's partial sums and counters
			let mut parts = Vec::new();
			for m in &ms {
				let ks = ks_of(m) as usize;
				parts.push((
					vk.buf((ks * 8 * m.rows * 4) as u64, Mem::Vram)?,
					vk.upload(&vec![0u32; m.rows / 16])?,
				));
			}
			let disp: Vec<Disp> = ms
				.iter()
				.zip(&bufs)
				.zip(&parts)
				.map(|((m, &(w, d)), &(pt, cn))| {
					let (x, xs, _) = &xs_bufs[&m.k];
					let mut b = vec![w, d, *x, *xs, y, gts];
					if fmt >= 10 {
						b.extend([pt, cn]);
					}
					Disp {
						pipe: &pipes[&(m.k, ks_of(m))],
						bufs: b,
						push: vec![m.rows as u32],
						grid: [
							if fmt >= 4 {
								m.rows as u32 / if fmt == 6 { 16 } else { 16 * rr }
							} else {
								(m.rows as u32).div_ceil(rr * sg)
							},
							ks_of(m),
							1,
						],
						args: None,
					}
				})
				.collect();
			// TERN_ONE: one workgroup a dispatch (timing only: a step's
			// fixed cost and one workgroup's latency)
			let mut disp = disp;
			if std::env::var("TERN_ONE").is_ok() {
				for d in &mut disp {
					d.grid[0] = 1;
				}
			}
			// check rows of each matrix against f64 products
			let mut err = 0f64;
			for (i, m) in ms.iter().enumerate() {
				vk.record(&disp[i..i + 1], 1, true)?.run()?;
				let got: Vec<f32> = vk.download(y, np * m.rows)?;
				let x = &xs_bufs[&m.k].2;
				let nb = m.k / QK;
				for p in 0..np {
					// 64 rows spread over the matrix, the last one included
					for r in (0..64).map(|i| (i * (m.rows - 1)) / 63) {
						let mut s = 0f64;
						for b in 0..nb {
							let mut q = 0i64;
							for e in 0..QK {
								q += m.t[r * m.k + b * QK + e] as i64
									* x[p * m.k + b * QK + e] as i64;
							}
							s += q as f64 * m.d[r * nb + b] as f64;
						}
						let g = got[p * m.rows + r] as f64;
						err = err.max((g - s).abs() / (s.abs() + 1.0));
					}
				}
			}
			if std::env::var("TERN_EACH").is_ok() {
				for (i, m) in ms.iter().enumerate() {
					let job = vk.record(&disp[i..i + 1], 20, true)?;
					let (t, _) = sustained(&job, 0.2)?;
					let by = (m.rows * m.k) as f64 * bytes as f64 / weights as f64;
					println!(
						"    {:>5} x {:>5}: {:>7.1} us, {:>4.0} GB/s",
						m.rows,
						m.k,
						t / 20.0 * 1e6,
						by / (t / 20.0) / GB
					);
				}
			}
			// TERN_CHAIN: compute-to-compute barriers only, as the engine
			// orders a decoded token's steps
			let job = if std::env::var("TERN_CHAIN").is_ok() {
				let steps: Vec<&[Disp]> = disp.iter().map(std::slice::from_ref).collect();
				vk.record_chain(&steps, 1, false)?
			} else {
				vk.record(&disp, 1, std::env::var("TERN_FREE").is_err())?
			};
			let (t, watts) = sustained(&job, secs)?;
			let model = t * 16.0;
			println!(
				"  np {np}: {:>8.1} us a pass, {:>5.0} GB/s, {:>4.0} W, all 64 layers {:>5.2} ms ({:>5.0} positions/s)  err {err:.1e}{}",
				t * 1e6,
				bytes as f64 / t / GB,
				watts,
				model * 1e3,
				np as f64 / model,
				if err > 1e-4 { "  WRONG" } else { "" }
			);
			drop(job);
			for (_, p) in pipes {
				vk.drop_pipe(p);
			}
			for (_, (x, xs, _)) in xs_bufs {
				vk.free(x);
				vk.free(xs);
			}
			for (pt, cn) in parts {
				vk.free(pt);
				vk.free(cn);
			}
		}
		for (w, d) in bufs {
			vk.free(w);
			vk.free(d);
		}
	}
	vk.free(gts);
	vk.free(y);
	Ok(())
}
