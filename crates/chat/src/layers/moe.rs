//! The routed experts of a piece: each expert's positions are gathered and
//! computed at once, in tiles of 64, 32 and 16 rows.
//!
//! The card makes the lists itself from the routes the layer's steps chose, so
//! a piece never waits for the host.

use super::*;

/// Grids in `args`, 16 bytes each: rows, gate and up by tile, down by tile,
/// fetches.
const ROWS: usize = 0;
const GU: usize = 1;
const DN: usize = 4;
const FETCH: usize = 7;
/// Rows of a tile.
const TILE_ROWS: [usize; 3] = [64, 32, 16];
/// Positions from which an expert's rows are padded to 32, not 16: a tile of
/// 16 rows decodes the expert's weights for a quarter of the positions of a
/// tile of 64, but with few positions an expert has only 1 to 3 rows.
const PAD32: usize = 512;
/// Subgroups of a product's workgroup.
const SG: u32 = 4;

/// The buffers of the pass.
pub(super) struct Moe {
	/// the MoE's transformed input, int8 `[n][2048]`, and its scales
	pub xq: Buf,
	pub qs: Buf,
	src: Buf,
	row: Buf,
	tiles: Buf,
	fetch: Buf,
	args: Buf,
	/// per layer and expert its last position plus 1, cached host memory
	last: Buf,
	/// by row: the activations and scales of gate and up, their result, down's
	/// activations and scales, its result
	x: Buf,
	xs: Buf,
	h: Buf,
	hq: Buf,
	hs: Buf,
	d: Buf,
	/// tiles of 64 rows at most
	t64: usize,
}

impl Moe {
	/// For `n` positions and `layers` layers.
	pub fn new(p: &mut Pool, d: &Dims, n: usize, layers: usize) -> Result<Moe, String> {
		let (w, topk, ne, fe) = (d.w, d.topk, d.ne, d.fe);
		let rows = n * topk + ne * if n < PAD32 { 15 } else { 31 };
		let t64 = rows / 64;
		Ok(Moe {
			xq: p.vram(n * w)?,
			qs: p.vram(n * 4)?,
			src: p.vram(rows * 4)?,
			row: p.vram(n * topk * 4)?,
			// (an expert has at most one tile of 32 and one of 16 rows)
			tiles: p.vram((t64 + 2 * ne) * 8)?,
			fetch: p.vram(ne * 4)?,
			args: p.vram(8 * 16)?,
			last: p.get(layers * ne * 4, Mem::HostCached)?,
			x: p.vram(rows * w)?,
			xs: p.vram(rows * 4)?,
			h: p.vram(rows * fe * 2)?,
			hq: p.vram(rows * fe)?,
			hs: p.vram(rows * 4)?,
			d: p.vram(rows * w * 2)?,
			t64,
		})
	}
}

impl Pipes {
	pub(super) fn add_moe(&mut self, codes: &[Code]) -> Result<(), String> {
		use Kernel::*;
		self.add(Lists, spv!("ex_lists"), &[])?;
		self.add(Fetch, spv!("ex_fetch"), &[])?;
		let w = self.dims.w;
		self.add(Gather, spv!("ex_gather"), &[w as u32 / 16])?;
		self.add(Sum, spv!("ex_sum"), &[w as u32 / 8])?;
		let spec = act_spec(self.dims.fe, ROUTED16, 0);
		self.add(Act(ROUTED16, 0), spv!("act"), &spec)?;
		for rows in TILE_ROWS {
			let spec = [rows as u32 / 16, 32 * SG];
			for (code, gu, dn) in [
				(Code::Int4, spv!("ex_gu"), spv!("ex_dn")),
				(Code::Trellis, spv!("ex_gut"), spv!("ex_dnt")),
			] {
				if codes.contains(&code) {
					self.add(ExGu(code, rows), gu, &spec)?;
					self.add(ExDn(code, rows), dn, &spec)?;
				}
			}
		}
		Ok(())
	}
}

impl Layers {
	/// The routed experts' sum of layer `l` for the first `n` positions of the
	/// piece, whose routes [`Layers::first`] chose: `io.routed`. `experts` is
	/// the address of the experts' table. With `from`, a table of the same
	/// form, the experts chosen that have an address there are copied from it
	/// to where `experts` says first.
	pub fn pass(&self, l: usize, n: usize, experts: u64, from: Option<u64>) -> Steps<'_> {
		let t = experts + (l * self.dims.ne * 8) as u64;
		let mut s = self.share_out(l, n, t, from);
		s.extend(self.round(l, t));
		s.extend(self.add_up(n));
		s
	}

	/// The first part of [`Layers::pass`]: who takes which expert, and the
	/// experts' inputs. `tab` is the layer's part of the table.
	pub fn share_out(&self, l: usize, n: usize, tab: u64, from: Option<u64>) -> Steps<'_> {
		let m = self.moe.as_ref().expect("made for pieces");
		assert!(n > 0 && n <= self.piece, "{n} positions");
		let (w, ne, fe) = (self.dims.w, self.dims.ne, self.dims.fe);
		let io = &self.io;
		let from = from.map(|t| t + (l * ne * 8) as u64);
		let gx = [
			fe as u32 / (32 * SG),
			w as u32 / (64 * SG),
			(3 * fe * w / 2).div_ceil(1 << 16) as u32,
		];
		let list = push(
			&[
				io.picks.addr,
				m.src.addr,
				m.row.addr,
				m.tiles.addr,
				m.fetch.addr,
				from.unwrap_or(0),
				m.last.addr + (l * ne * 4) as u64,
				m.args.addr,
			],
			&[
				n as u32,
				m.t64 as u32,
				0,
				0,
				gx[0],
				gx[1],
				gx[2],
				if n < PAD32 { 16 } else { 32 },
			],
		);
		let a = [m.xq.addr, m.qs.addr, m.src.addr, m.x.addr, m.xs.addr];
		let gather = self.many(Kernel::Gather, ROWS, push(&a, &[]));
		vec![
			vec![self.d(Kernel::Lists, list, 1, 1)],
			// beside each other: neither reads what the other writes
			from.map(|from| {
				let a = [m.fetch.addr, from, tab];
				self.many(Kernel::Fetch, FETCH, push(&a, &[]))
			})
			.into_iter()
			.chain([gather])
			.collect(),
		]
	}

	/// As many as the lists say.
	fn many(&self, k: Kernel, args: usize, push: Vec<u32>) -> Disp<'_> {
		let m = self.moe.as_ref().expect("made for pieces");
		Disp {
			args: Some((m.args, args as u64 * 16)),
			..self.d(k, push, 0, 0)
		}
	}

	/// The experts' products after [`Layers::share_out`], of those that have an
	/// address in `tab`. The others are other rounds'.
	pub fn round(&self, l: usize, tab: u64) -> Steps<'_> {
		let m = self.moe.as_ref().expect("made for pieces");
		let (ne, scales) = (self.dims.ne, self.layers[l].scales);
		let code = self.layers[l].code;
		let tiles =
			|k: fn(Code, usize) -> Kernel, args: usize, x: Buf, s: Buf, y: Buf| -> Vec<Disp> {
				let at = [0, m.t64, m.t64 + ne];
				TILE_ROWS
					.iter()
					.enumerate()
					.map(|(i, &rows)| {
						let tiles = m.tiles.addr + at[i] as u64 * 8;
						let p = push(&[tab, scales, tiles, x.addr, s.addr, y.addr], &[]);
						self.many(k(code, rows), args + i, p)
					})
					.collect()
			};
		let gu = tiles(Kernel::ExGu, GU, m.x, m.xs, m.h);
		// (all rows: those of the rounds before get what they had)
		let a = [m.h.addr, 0, 0, m.hq.addr, m.hs.addr, 0, 0];
		let act = self.many(Kernel::Act(ROUTED16, 0), ROWS, push(&a, &[]));
		vec![gu, vec![act], tiles(Kernel::ExDn, DN, m.hq, m.hs, m.d)]
	}

	/// The last part of [`Layers::pass`], after all rounds: each position's sum.
	pub fn add_up(&self, n: usize) -> Steps<'_> {
		let m = self.moe.as_ref().expect("made for pieces");
		let a = [
			m.d.addr,
			m.row.addr,
			self.io.picks.addr,
			self.io.routed.addr,
		];
		vec![vec![self.d(Kernel::Sum, push(&a, &[]), 2, n)]]
	}

	/// Per expert of layer `l` the last position that chose it, plus 1, in the
	/// last run of [`Layers::pass`]; 0: none did.
	pub fn chosen(&self, l: usize) -> &[u32] {
		let ne = self.dims.ne;
		let m = self.moe.as_ref().expect("made for pieces");
		&m.last.slice::<u32>(self.layers.len() * ne)[l * ne..][..ne]
	}
}
