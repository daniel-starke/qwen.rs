//! `kernbench`: kernels of the image transformers alone, from `.spv` files, on made-up
//! operands of a block's sizes: their time, and how far their results are from the first one's.
//!
//! ```text
//! kernbench att NQ NK FILE.spv:SPEC,.. ...    attention of 32 heads, NK keys in two ranges;
//!                                             a file with `_i` in its name takes int8 rows
//! kernbench mul ROWS K N FILE.spv:SPEC,.. ...  f16 products of N positions
//! kernbench muli ROWS K N FILE.spv:SPEC,.. ... int8 ones, checked against the host's
//! kernbench chat ROWS K N FILE.spv:SPEC,.. ... the chat engines' products of a piece by file name
//!                                             (`gemm_x*`, `pl_gemm`, `tn_gem*`, `ex_*`; `mulh`): whether
//!                                             all write the same bytes, else how far the results (of
//!                                             dense f32 forms) are from the first's; experts: ROWS 1024
//!                                             (gate, up), 2048
//! kernbench raw GRID,.. FILE.spv:SPEC,..       a kernel that takes one address
//! kernbench map FILE.spv                       what `raw`'s wrote, 16 numbers a lane
//! ```
//! A `mul` or `muli` form's tile is its second and third constant (blocks of 16 rows a subgroup,
//! of 16 positions), the tiles of a run its fourth one (an attention's is its invocations).

#[cfg(feature = "vulkan")]
mod run {
	use imagegen::card::{self, Pool, HP, SLACK, TILE};
	use offload::card::{Buf, Card, Disp, Pipe};

	struct Form {
		name: String,
		/// with its directory
		path: String,
		pipe: Pipe,
		spec: Vec<u32>,
	}

	/// `dims.glsl`'s constants for Qwen4-35B-A3B; kernels without them do not mind.
	const DIMS: [u32; 8] = [512, 2048, 256, 32, 16, 256, 8, 512];

	fn forms(c: &Card, a: &[String]) -> Result<Vec<Form>, String> {
		let dims: Vec<(u32, u32)> = (16..).zip(DIMS).collect();
		a.iter()
			.map(|f| {
				// (a drive's colon is not a separator)
				let (p, s) = match f.rfind(".spv:") {
					Some(i) => (&f[..i + 4], &f[i + 5..]),
					None => (f.as_str(), ""),
				};
				let spec: Vec<u32> = s.split(',').filter_map(|v| v.parse().ok()).collect();
				let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
				Ok(Form {
					name: f.rsplit(['/', '\\']).next().unwrap_or(f).into(),
					path: match f.rmatch_indices(['/', '\\']).nth(1) {
						Some((i, _)) => f[i + 1..].into(),
						None => f.clone(),
					},
					pipe: c.pipe_with(&b, &spec, &dims)?,
					spec,
				})
			})
			.collect()
	}

	/// `n` f16 values of a normal distribution times `s`.
	fn normal(n: usize, s: f32, seed: u64) -> Vec<u16> {
		let part = 1 << 16;
		let base = imagegen::rng::torch_randn(seed, part);
		let v: Vec<f32> = (0..n)
			.map(|i| s * base[(i.wrapping_mul(40503) ^ (i >> 16).wrapping_mul(7919)) % part])
			.collect();
		let mut h = vec![0u16; n];
		quant::f32_to_f16_slice(&v, &mut h);
		h
	}

	/// Median seconds of `d`, run alone again and again, and the watts meanwhile. The first 0.3 s
	/// do not count: the card's clock rises.
	fn time(c: &Card, d: Disp) -> Result<(f64, f64), String> {
		time_for(c, d, 0.3, 0.7)
	}

	fn time_for(c: &Card, d: Disp, rise: f64, run: f64) -> Result<(f64, f64), String> {
		let j = c.record(&[d], 1, true)?;
		let s = std::time::Instant::now();
		while s.elapsed().as_secs_f64() < rise {
			j.run()?;
		}
		let e = quant::energy::now();
		let (s, mut t) = (std::time::Instant::now(), Vec::new());
		while s.elapsed().as_secs_f64() < run {
			t.push(j.run()?);
		}
		let w = quant::energy::now().since(&e).gpu.unwrap_or(0.0) / s.elapsed().as_secs_f64();
		t.sort_by(f64::total_cmp);
		Ok((t[t.len() / 2], w))
	}

	/// The grid of a kernel for runs of positions, its constants K, BR, BT, tiles of a run.
	fn grid(s: &[u32], rows: usize, n: usize) -> [u32; 3] {
		let at = |i: usize| s[i] as usize;
		[at(3), rows / (64 * at(1)), n.div_ceil(16 * at(2) * at(3))].map(|v| v as u32)
	}

	fn off(a: &[f32], b: &[f32]) -> f64 {
		let (mut d, mut s) = (0f64, 0f64);
		for (x, y) in a.iter().zip(b) {
			d += (*x as f64 - *y as f64).powi(2);
			s += (*x as f64).powi(2);
		}
		(d / s).sqrt()
	}

	fn halves(c: &Card, b: Buf, n: usize) -> Result<Vec<f32>, String> {
		let h = c.download::<u16>(b, n)?;
		let mut v = vec![0f32; n];
		quant::f16_to_f32_slice(&h, &mut v);
		Ok(v)
	}

	pub fn main() -> Result<(), String> {
		let a: Vec<String> = std::env::args().skip(1).collect();
		let num = |i: usize| -> Result<usize, String> {
			let v = a.get(i).and_then(|v| v.parse().ok());
			v.ok_or("see the first lines of kernbench.rs".into())
		};
		let c = Card::new(None)?;
		let mut p = Pool::new(&c);
		let mut first: Option<Vec<f32>> = None;
		match a.first().map(String::as_str) {
			Some("att") => {
				let (nq, nk, heads) = (num(1)?, num(2)?, 32);
				let rows = card::up(nk.max(nq), TILE) + SLACK;
				let n0 = (nk / 9).max(1);
				let mut make = |s: f32, seed: u64| {
					let v = normal(heads * rows * HP, s, seed);
					p.put(&v)
				};
				// (scores of a standard deviation of 3)
				let q = make(3.0 / 128f32.sqrt(), 1)?;
				let k = make(1.0, 2)?;
				let v = make(1.0, 3)?;
				// int8 rows and their scales, other numbers than the f16 ones
				let mut make8 = |s: f32, seed: u64| {
					let r = imagegen::rng::torch_randn(seed, 1 << 16);
					let n = heads * rows * HP;
					let mut b: Vec<u8> = (0..n)
						.map(|i| (r[i.wrapping_mul(40503) % r.len()] * 30.0) as i8 as u8)
						.collect();
					b.extend((0..heads * rows).flat_map(|_| (s / 30.0).to_le_bytes()));
					p.put(&b)
				};
				let (q8, k8) = (make8(3.0 / 128f32.sqrt(), 1)?, make8(1.0, 2)?);
				let out = p.vram(rows * heads * 128 * 2)?;
				for f in forms(&c, &a[3..])? {
					let (q, k) = if f.name.contains("_i") {
						(q8, k8)
					} else {
						(q, k)
					};
					let d = || {
						// blocks of 16 queries, invocations
						let at = |i: usize| f.spec.get(i).map_or(1, |v| *v as usize);
						let one = 16 * at(0) * (at(3) / 32).max(1);
						// (both ranges of keys from the first row on)
						let n = [rows, 0, rows, n0, rows, nk - n0, 0, nq].map(|v| v as u32);
						Disp {
							pipe: &f.pipe,
							bufs: vec![],
							push: card::push(
								&[q.addr, k.addr, v.addr, k.addr, v.addr, out.addr],
								&n,
							),
							grid: [nq.div_ceil(one) as u32, heads as u32, 1],
							args: None,
						}
					};
					let (t, w) = time(&c, d())?;
					let y = halves(&c, out, nq * heads * 128)?;
					let e = first.as_ref().map_or(0.0, |r| off(r, &y));
					let macs = (heads * nq * nk * 256) as f64;
					println!(
						"{:40} {:8.3} ms {:6.1} TMAC/s {w:4.0} W off {e:.1e}",
						f.name,
						1e3 * t,
						macs / t / 1e12
					);
					first.get_or_insert(y);
					c.drop_pipe(f.pipe);
				}
			}
			Some("mul") => {
				let (rows, k, n) = (num(1)?, num(2)?, num(3)?);
				let w = p.put(&normal(rows * k, 0.02, 1))?;
				let x = p.put(&normal(n * k, 1.0, 2))?;
				let y = p.vram(rows * n * 4)?;
				for f in forms(&c, &a[4..])? {
					let d = || Disp {
						pipe: &f.pipe,
						bufs: vec![],
						push: card::push(&[w.addr, 0, x.addr, y.addr], &[rows as u32, n as u32]),
						grid: grid(&f.spec, rows, n),
						args: None,
					};
					let (t, w) = time(&c, d())?;
					let r = c.download::<f32>(y, rows * n)?;
					let e = first.as_ref().map_or(0.0, |f| off(f, &r));
					println!(
						"{:40} {:8.3} ms {:6.1} TMAC/s {w:4.0} W off {e:.1e}",
						f.name,
						1e3 * t,
						(rows * k * n) as f64 / t / 1e12
					);
					first.get_or_insert(r);
					c.drop_pipe(f.pipe);
				}
			}
			Some("muli") => {
				let (rows, k, n) = (num(1)?, num(2)?, num(3)?);
				let bytes = |n: usize, seed: u64| -> Vec<i8> {
					let r = imagegen::rng::torch_randn(seed, 1 << 16);
					let at =
						|i: usize| (i.wrapping_mul(40503) ^ (i >> 16).wrapping_mul(7919)) % r.len();
					(0..n)
						.map(|i| (r[at(i)] * 32.0).clamp(-127.0, 127.0) as i8)
						.collect()
				};
				let (w, x) = (bytes(rows * k, 1), bytes(n * k, 2));
				let (wb, xb) = (p.put(&w)?, p.put(&x)?);
				let y = p.vram(rows * n * 2)?;
				for f in forms(&c, &a[4..])? {
					// the elements that share a scale are the fifth constant
					let b = f.spec.get(4).map_or(k, |v| *v as usize);
					let rs: Vec<f32> = (0..rows)
						.map(|r| 1e-3 * (1.0 + r as f32 / rows as f32))
						.collect();
					let ts: Vec<f32> = (0..n * k / b)
						.map(|t| 0.01 + 1e-3 * (t % 7) as f32)
						.collect();
					let (rb, tb) = (p.put(&rs)?, p.put(&ts)?);
					let d = || Disp {
						pipe: &f.pipe,
						bufs: vec![],
						push: card::push(
							&[wb.addr, rb.addr, xb.addr, tb.addr, y.addr],
							&[rows as u32, n as u32],
						),
						grid: grid(&f.spec, rows, n),
						args: None,
					};
					let (t, watts) = time(&c, d())?;
					let r = halves(&c, y, rows * n)?;
					// some of the results on the host
					let (mut want, mut got) = (Vec::new(), Vec::new());
					for i in 0..4000 {
						let (t, q) = (i * 7919 % n, i * 104729 % rows);
						let mut v = 0f32;
						for (j, s) in ts[t * (k / b)..][..k / b].iter().enumerate() {
							let (w, x) = (&w[q * k + j * b..][..b], &x[t * k + j * b..][..b]);
							let d: i32 = w.iter().zip(x).map(|(w, x)| *w as i32 * *x as i32).sum();
							v += d as f32 * s;
						}
						want.push(v * rs[q]);
						got.push(r[t * rows + q]);
					}
					println!(
						"{:40} {:8.3} ms {:6.1} TMAC/s {watts:4.0} W off {:.1e}",
						f.name,
						1e3 * t,
						(rows * k * n) as f64 / t / 1e12,
						off(&want, &got)
					);
					c.drop_pipe(f.pipe);
				}
			}
			Some("chat") => {
				let (rows, k, n) = (num(1)?, num(2)?, num(3)?);
				let (up, experts) = (n.next_multiple_of(128), 128);
				let bytes = |n: usize, seed: u64| -> Vec<u8> {
					let r = imagegen::rng::torch_randn(seed, 1 << 16);
					let at = |i: usize| i.wrapping_mul(40503) ^ (i >> 16).wrapping_mul(7919);
					(0..n)
						.map(|i| (r[at(i) % r.len()] * 32.0).clamp(-127.0, 127.0) as i8 as u8)
						.collect()
				};
				let scales = |n: usize| -> Vec<f32> {
					(0..n)
						.map(|i| 1e-3 * (1.0 + (i % 97) as f32 / 97.0))
						.collect()
				};
				let ex = a.get(4).is_some_and(|f| f.contains("ex_"));
				let size = if ex { experts * (3 << 19) } else { rows * k };
				let (w, x) = (p.put(&bytes(size, 1))?, p.put(&bytes(up * k, 2))?);
				let (wh, xh) = match ["gemm_xs", "gemm_ws", "gemm_xf", "mulh"]
					.iter()
					.any(|f| a[4].contains(f))
				{
					true => (
						p.put(&normal(size, 0.02, 1))?,
						p.put(&normal(up * k, 1.0, 2))?,
					),
					false => (w, x),
				};
				let x32 = match a[4].contains("mulh") {
					true => {
						let r = imagegen::rng::torch_randn(5, 1 << 16);
						let v = |i: usize| r[(i.wrapping_mul(40503) ^ (i >> 16)) % r.len()];
						p.put(&(0..up * k).map(v).collect::<Vec<f32>>())?
					}
					false => x,
				};
				let rs = p.put(&scales(rows.max(experts * 3072)))?;
				let ts = p.put(&scales(up))?;
				let (d, sums) = (
					p.put(&normal(rows * k / 256, 0.02, 3))?,
					p.vram(k * 18 + 4096)?,
				);
				let table: Vec<u64> = (0..experts as u64)
					.map(|e| w.addr + e * (3 << 19))
					.collect();
				let table = p.put(&table)?;
				let y = p.vram(rows * up * 16)?;
				let mut first: Option<Vec<u32>> = None;
				for f in forms(&c, &a[4..])? {
					c.record_zero(&[y, sums])?.run()?;
					let at = |i: usize| f.spec[i] as usize;
					let has = |s: &str| f.name.contains(s);
					let r = [rows as u32];
					// (a kernel that reads or writes past a buffer stops the card and the desktop with it)
					// positions of a tile / 16, rows of a workgroup, columns, most positions
					let (tile, wg, cols, most) = match () {
						// (their constants: positions / 16, invocations, rows of a subgroup / 16)
						_ if has("ex_gu") => (at(0), 1024, 2048, up),
						_ if has("ex_") => (at(0), 2048, 512, up),
						_ if has("tn_gemm") && at(5) == 1152 => {
							(at(3), at(0) * at(2) / 2, at(1), 1024)
						}
						// (the sixth constant: positions, 8 or 16)
						_ if has("tn_gemv") && at(4) == 1152 => (
							1,
							16 * at(2),
							at(1),
							f.spec.get(5).map_or(8, |&n| n as usize),
						),
						_ if has("mulh") => (4, 256, at(0), up),
						// (positions / 8, blocks of 16 rows)
						_ if has("pl_gemmf") => (1, 16 * at(3), at(0), 8 * at(1)),
						_ if has("pl_gemv") => (1, at(4) * at(0) / 32, at(1), at(2)),
						_ if has("pl_gemm") => (at(1), 64 * at(2), at(0), up),
						_ if has("gemm_") && at(4) <= 4 => (at(3), at(0) * at(2) / 2, at(1), up),
						_ => (0, 1, 0, 0),
					};
					let fits = [1, 2, 4, 8].contains(&tile) && (!ex || tile * at(2) <= 16);
					if !fits || wg == 0 || rows % wg != 0 || cols != k || n % 8 != 0 || n > most {
						return Err(format!("{}: does not fit the operands", f.path));
					}
					let (push, grid) = if has("ex_") {
						let one = 16 * at(0);
						let t: Vec<[u32; 2]> = (0..n / one)
							.map(|i| [(i * one / 128 * 7 % experts) as u32, (i * one) as u32])
							.collect();
						let t = p.put(&t)?;
						let a = [table.addr, rs.addr, t.addr, x.addr, ts.addr, y.addr];
						let half = if has("ex_gu") { 512 } else { 1024 };
						(
							card::push(&a, &[]),
							[half * 4 / (at(1) * at(2)), n / one, 1],
						)
					} else if has("tn_") {
						let a = [w.addr, d.addr, x.addr, sums.addr, ts.addr, y.addr];
						let g = match has("tn_gemm") {
							true => [rows * 2 / (at(0) * at(2)), n.div_ceil(16 * at(3)), 1],
							false => [rows / (16 * at(2)), 1, 1],
						};
						(card::push(&a, &r), g)
					} else if has("mulh") {
						let a = [x32.addr, wh.addr, y.addr];
						let g = [16, rows / 256, n.div_ceil(16 * 64)];
						(card::push(&a, &[rows as u32, n as u32]), g)
					} else if has("pl_gemmf") || has("pl_gemv") {
						let a = [w.addr, rs.addr, x.addr, ts.addr, y.addr];
						(card::push(&a, &r), [rows / wg, 1, 1])
					} else if has("pl_") {
						let a = [w.addr, rs.addr, x.addr, ts.addr, y.addr];
						// (the fourth constant: workgroups of rows that go over all positions at a time)
						let g = rows / (64 * at(2));
						let run = f.spec.get(3).map_or(g, |v| (*v as usize).min(g));
						(
							card::push(&a, &r),
							[run, n.div_ceil(16 * at(1)), g.div_ceil(run)],
						)
					} else {
						let w = if has("gemm_ws") { wh } else { w };
						let x = if has("gemm_x.") || has("gemm_x_") {
							x
						} else {
							xh
						};
						let a = [w.addr, rs.addr, x.addr, ts.addr, y.addr];
						let g = [rows * 2 / (at(0) * at(2)), n.div_ceil(16 * at(3)), at(4)];
						(card::push(&a, &r), g)
					};
					let d = || Disp {
						pipe: &f.pipe,
						bufs: vec![],
						push: push.clone(),
						grid: grid.map(|v| v as u32),
						args: None,
					};
					// (short: the clock stays up from one form to the next)
					let rise = if first.is_none() { 0.3 } else { 0.1 };
					let (t, watts) = time_for(&c, d(), rise, 0.25)?;
					let r = c.download::<u32>(y, rows * n)?;
					let same = first.as_ref().is_none_or(|f| *f == r);
					let how = match &first {
						Some(f) if !same => {
							let v = |r: &[u32]| {
								r.iter().map(|v| f32::from_bits(*v)).collect::<Vec<_>>()
							};
							format!("OTHER BYTES, off {:.1e}", off(&v(f), &v(&r)))
						}
						_ => "same".into(),
					};
					println!(
						"{:40} {:9.2} us {:6.1} TMAC/s {watts:4.0} W {how}",
						f.path,
						1e6 * t,
						(rows * k * n) as f64 / t / 1e12,
					);
					first.get_or_insert(r);
					c.drop_pipe(f.pipe);
				}
			}
			Some("raw") => {
				// GRID,.. FILE.spv:SPEC: microseconds of a kernel that takes one address
				let o = p.vram(1 << 20)?;
				c.record_zero(&[o])?.run()?;
				for f in forms(&c, &a[2..])? {
					for g in a[1].split(',').filter_map(|g| g.parse().ok()) {
						let d = || Disp {
							pipe: &f.pipe,
							bufs: vec![],
							push: card::push(&[o.addr], &[]),
							grid: [g, 1, 1],
							args: None,
						};
						let (t, w) = time(&c, d())?;
						println!("{:28} grid {g:6} {:9.2} us {w:4.0} W", f.name, 1e6 * t);
					}
				}
			}
			Some("map") => {
				let o = p.vram(32 * 16 * 4)?;
				for f in forms(&c, &a[1..])? {
					let d = card::rows(&f.pipe, &[o.addr], &[], 1);
					c.record(&[d], 1, true)?.run()?;
					let v = c.download::<u32>(o, 32 * 16)?;
					for (l, v) in v.chunks_exact(16).enumerate().take(9) {
						println!("{l}: {:?} {:?}", &v[..8], &v[8..]);
					}
				}
			}
			_ => return Err("see the first lines of kernbench.rs".into()),
		}
		Ok(())
	}
}

fn main() {
	#[cfg(feature = "vulkan")]
	if let Err(e) = run::main() {
		eprintln!("kernbench: {e}");
		std::process::exit(1);
	}
}
