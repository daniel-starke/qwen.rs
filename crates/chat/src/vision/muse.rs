//! Muse-Glimmer's tower (`cardbuild::muse::tower`): in three of four blocks a patch sees those of its
//! window of 32 x 32 only, else all. The last matrices are the projection to the model's width; the norm
//! behind it is the one that the model has for all its embeddings.
//!
//! The rows of an image are its patches window by window, and the four patches of a token one after the
//! other. Each window begins at a multiple of 16 rows, so some have rows without a patch at their
//! end, which nobody sees.
//!
//! The attention's projections are computed for [`QUERIES`] rows at once and the wide part for [`ROWS`]:
//! that takes half the memory that all rows would.

use cardbuild::muse::tower::{EVERY, INNER, PATCH, WINDOW};
use cardbuild::qwen4::tower as shared;

use super::*;

// the sizes the kernels are written for
const E: usize = 1536;
const HEADS: usize = 16;
const HD: usize = 96;
const FF: usize = 8960;
const MERGED: usize = 4 * E;

const QUERIES: usize = 4096;
const ROWS: usize = 2048;
/// `mul_f.glsl`'s BR, BT and ZP: blocks of 16 rows and of 16 positions of a subgroup, and tiles of
/// positions that follow each other with the same rows.
const BLOCKS: [usize; 3] = [2, 8, 16];
/// Rows the work buffers come in multiples of: a matrix of the projection writes
/// tiles of 128 tokens.
const ROOM: usize = 4 * 16 * BLOCKS[1];
/// Rows of a tile of the attention.
const KEYS: usize = 16;
/// Queries from which on more of them share a subgroup.
const MANY: usize = 512;

/// `vis_heads.glsl`'s WHAT.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum What {
	Values = 0,
	Keys = 1,
	Queries = 2,
}

pub(super) fn fits(c: &VisCfg) -> bool {
	let sizes = [c.patch, c.merge, c.embd, c.heads, c.n_pos];
	sizes == [14, 2, E, HEADS, WINDOW * WINDOW]
		&& c.proj.is_multiple_of(shared::ROWS)
		&& c.deep.is_empty()
}

pub(super) fn pipes(t: &mut Tower) -> Result<(), String> {
	t.add(Kernel::Norm, spv!("vm_norm"), &[])?;
	t.add(Kernel::First, spv!("vm_first"), &[])?;
	for w in [What::Values, What::Keys, What::Queries] {
		t.add(Kernel::Heads(w), spv!("vm_heads"), &[w as u32])?;
	}
	for many in [true, false] {
		let spec = [1 + many as u32, 1, E as u32, 128, 1];
		t.add(Kernel::Windows(many), spv!("vm_att"), &spec)?;
	}
	for (k, then) in [
		(E, Then::F16),
		(E, Then::Add),
		(E, Then::GeluErf),
		(FF, Then::Add),
		(MERGED, Then::GeluErf),
		(INNER, Then::GeluErf),
		(INNER, Then::F32),
	] {
		let [br, bt, zp] = BLOCKS;
		// (sums of 64 products in f16: a third faster, and no further off the float tower)
		let spec = [k, br, bt, zp, 1, then as usize].map(|v| v as u32);
		t.add(Kernel::Wide(k, then), spv!("vm_mul"), &spec)?;
	}
	t.add_muls(&[(PATCH, Then::F32)])
}

/// The rows of an image.
struct Rows {
	/// each one's patch, if it has one
	of: Vec<Option<u32>>,
	windows: Vec<Range<usize>>,
}

impl Rows {
	/// `hw`: the patches' rows and columns, a token's four one after the other.
	fn new(hw: &[(u32, u32)]) -> Rows {
		let window = |i: u32| {
			let (r, c) = hw[i as usize];
			(r / WINDOW as u32, c / WINDOW as u32)
		};
		let mut all: Vec<u32> = (0..hw.len() as u32).collect();
		all.sort_by_key(|&i| window(i));
		let mut r = Rows {
			of: Vec::with_capacity(hw.len()),
			windows: Vec::new(),
		};
		for w in all.chunk_by(|&a, &b| window(a) == window(b)) {
			let from = r.of.len();
			r.of.extend(w.iter().map(|&i| Some(i)));
			r.of.resize(r.of.len().next_multiple_of(KEYS), None);
			r.windows.push(from..r.of.len());
		}
		r
	}

	/// How many the work buffers have room for.
	fn room(&self) -> usize {
		self.of.len().next_multiple_of(ROOM)
	}
}

/// Bytes of the work buffers: the residual, a norm's or the attention's result, the results of wide
/// matrices, keys, values, queries.
pub(super) fn sizes(hw: &[(u32, u32)]) -> [usize; 6] {
	let n = Rows::new(hw).room();
	let big = (n.min(ROWS) * FF).max(3 * n.min(QUERIES) * E);
	[
		n * E * 4,
		n * E * 2,
		big * 2,
		n * E * 2,
		n * E * 2,
		n.min(QUERIES) * E * 2,
	]
}

/// The addresses a part's steps work on.
struct Work<'a> {
	rows: &'a Rows,
	/// `[rows][592]` f16, `[rows][1536]` f32: the patches and their position embeddings
	patches: u64,
	pos: u64,
	/// the residual `[rows][1536]` f32
	x: u64,
	/// `[rows][1536]` f16
	h: u64,
	big: u64,
	/// `[16][rows][96]` f16 each, `[16][rows, up to QUERIES][96]`
	k: u64,
	v: u64,
	q: u64,
	/// `vis_heads.glsl`'s tables
	places: u64,
	turns: u64,
	/// `[rows / 16]` u32: how many of these 16 have a patch
	seen: u64,
	/// the embeddings, f32
	out: u64,
}

/// `all` in pieces of `most`.
fn pieces(all: usize, most: usize) -> impl Iterator<Item = Range<usize>> {
	(0..all).step_by(most).map(move |a| a..(a + most).min(all))
}

impl Tower {
	fn muse_steps(&self, i: usize, base: u64, w: &Work) -> Result<Steps<'_>, String> {
		let (n, tokens) = (w.rows.of.len(), w.rows.of.len().div_ceil(4));
		let mul = |name: &str, [rows, k]: [usize; 2], then: Then, x: u64, y: u64, n: usize| {
			let m = self.tensor(name, &[rows, k], base)?;
			let b = self.tensor(&format!("{name}.bias"), &[rows], base)?;
			let p = push(&[m, b, x, y], &[rows as u32, n as u32]);
			let [br, bt, zp] = BLOCKS;
			let mut d = self.d(Kernel::Wide(k, then), p, zp, rows / (64 * br));
			d.grid[2] = n.div_ceil(16 * bt * zp) as u32;
			Ok::<_, String>(d)
		};
		let norm = |name: &str| {
			let m = self.tensor(name, &[2, E], base)?;
			let d = self.d(Kernel::Norm, push(&[w.x, m, w.h], &[]), 1, n);
			Ok::<_, String>(("norm", vec![d]))
		};
		let l = match self.plan[i] {
			Does::Patch => {
				let m = self.tensor("patch.norm", &[2, E], base)?;
				let first = push(&[w.x, m, w.x, w.pos], &[]);
				let of = [w.patches, w.x];
				let d = self.mul((base, "patch"), [E, PATCH], Then::F32, of, n)?;
				return Ok(vec![
					("patch", vec![d]),
					("norm", vec![self.d(Kernel::First, first, 1, n)]),
				]);
			}
			Does::Merger(0) => {
				let m = [INNER, MERGED];
				let d = mul("merger.1", m, Then::GeluErf, w.h, w.big, tokens)?;
				return Ok(vec![norm("merger.norm")?, ("project", vec![d])]);
			}
			Does::Merger(1) => {
				let m = [INNER; 2];
				let d = mul("merger.2", m, Then::GeluErf, w.big, w.h, tokens)?;
				return Ok(vec![("project", vec![d])]);
			}
			Does::Merger(_) => {
				let m = [self.cfg.proj, INNER];
				let d = mul("merger.3", m, Then::F32, w.h, w.out, tokens)?;
				return Ok(vec![("project", vec![d])]);
			}
			Does::Mlp(l) => {
				let name = |s: &str| format!("blocks.{l}.{s}");
				let mut s = vec![norm(&name("norm2"))?];
				for r in pieces(n, ROWS) {
					let (h, x) = (at(w.h, r.start, 2), at(w.x, r.start, 4));
					let up = mul(&name("up"), [FF, E], Then::GeluErf, h, w.big, r.len())?;
					let down = mul(&name("down"), [E, FF], Then::Add, w.big, x, r.len())?;
					s.extend([("up", vec![up]), ("down", vec![down])]);
				}
				return Ok(s);
			}
			Does::Attention(l) => l,
			Does::Block(_) | Does::Deep(..) => unreachable!("another tower's"),
		};
		let name = |s: &str| format!("blocks.{l}.{s}");
		// (rows from one head to the next, and of the pieces)
		let stride = w.rows.room();
		let few = stride.min(QUERIES);
		// (each as wide as the residual)
		let part = |i: usize| w.big + (i * few * E * 2) as u64;
		let project = |s: &str, i: usize, r: &Range<usize>| {
			let h = at(w.h, r.start, 2);
			mul(&name(s), [E, E], Then::F16, h, part(i), r.len())
		};
		let heads = |what: What, i: usize, r: &Range<usize>, (y, all): (u64, usize)| {
			let a = [part(i), y, w.places + 4 * r.start as u64, w.turns];
			self.d(Kernel::Heads(what), push(&a, &[all as u32]), 1, r.len())
		};
		let mut s = vec![norm(&name("norm1"))?];
		// the queries of one piece have room, all keys and values
		let whole = n <= QUERIES;
		let row = |r: &Range<usize>| (r.start * HD * 2) as u64;
		for r in pieces(n, QUERIES) {
			let mut p = vec![project("k", 0, &r)?, project("v", 1, &r)?];
			let mut h = vec![
				heads(What::Keys, 0, &r, (w.k + row(&r), stride)),
				heads(What::Values, 1, &r, (w.v + row(&r), stride)),
			];
			if whole {
				p.push(project("q", 2, &r)?);
				h.push(heads(What::Queries, 2, &r, (w.q, few)));
			}
			s.extend([("qkv", p), ("heads", h)]);
		}
		let all = 0..n;
		let last = l + 1 == self.cfg.layers;
		let windows = match l % EVERY == EVERY - 1 || last {
			true => std::slice::from_ref(&all),
			false => &w.rows.windows,
		};
		for r in pieces(n, QUERIES) {
			if !whole {
				s.push(("qkv", vec![project("q", 2, &r)?]));
				let h = heads(What::Queries, 2, &r, (w.q, few));
				s.push(("heads", vec![h]));
			}
			let some = windows.iter().filter_map(|k| {
				let q = r.start.max(k.start)..r.end.min(k.end);
				let many = q.len() >= MANY;
				let seen = w.seen + (k.start / KEYS * 4) as u64;
				let a = [w.q, 0, 0, w.k + row(k), w.v + row(k), at(w.h, r.start, 2)];
				let n = [few, q.start.wrapping_sub(r.start), 0, 0, stride];
				let mut p = push(&a, &n.map(|v| v as u32));
				p.extend([k.len() as u32, 0, q.len() as u32]);
				p.extend([seen as u32, (seen >> 32) as u32]);
				let groups = q.len().div_ceil(64 * (1 + many as usize));
				(!q.is_empty()).then(|| self.d(Kernel::Windows(many), p, groups, HEADS))
			});
			s.push(("attention", some.collect()));
		}
		let out = mul(&name("out"), [E, E], Then::Add, w.h, w.x, n)?;
		s.push(("out", vec![out]));
		Ok(s)
	}

	pub(super) fn encode_muse(
		&mut self,
		p: &mut Pool,
		mut room: Room,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Seen, String> {
		let slots = [(); SLOTS].map(|_| room.take(self.slot()));
		let [x, h, big, k, v, q] = sizes(hw).map(|b| room.buf.addr + room.take(b));
		let rows = Rows::new(hw);
		let (n, plen) = (rows.of.len(), self.cfg.plen());
		// (the places count from 1)
		let most = hw.iter().map(|p| p.0.max(p.1)).max().unwrap_or(0) as usize + 2;
		let tokens = rows.room() / 4;
		let host = [
			p.get(rows.room() * PATCH * 2, Mem::HostWc)?,
			p.get(n * E * 4, Mem::HostWc)?,
		];
		let tables = [
			p.get(n * 4, Mem::Bar)?,
			p.get(most * HD * 2, Mem::Bar)?,
			p.get(n / KEYS * 4, Mem::Bar)?,
		];
		let out = p.get(tokens * self.cfg.proj * 4, Mem::HostCached)?;
		let w = Work {
			patches: host[0].addr,
			pos: host[1].addr,
			x,
			h,
			big,
			k,
			v,
			q,
			places: tables[0].addr,
			turns: tables[1].addr,
			seen: tables[2].addr,
			out: out.addr,
			rows: &rows,
		};
		let (px, ps) = (host[0].slice::<u16>(n * PATCH), host[1].slice::<f32>(n * E));
		let places = tables[0].slice::<u32>(n);
		let to = px.chunks_exact_mut(PATCH).zip(ps.chunks_exact_mut(E));
		for ((i, (px, ps)), place) in rows.of.iter().zip(to).zip(places) {
			let Some(i) = i.map(|i| i as usize) else {
				px.fill(0);
				ps.fill(0.0);
				*place = 0;
				continue;
			};
			quant::f32_to_f16_slice(&patches[i * plen..][..plen], &mut px[..plen]);
			px[plen..].fill(0);
			ps.copy_from_slice(&pos[i * E..][..E]);
			*place = (hw[i].0 + 1) << 16 | (hw[i].1 + 1);
		}
		let half = HD / 4;
		let angles: Vec<[f32; 2]> = angles(HD, most).collect();
		let turns = tables[1].slice::<f32>(most * HD / 2);
		for (a, t) in angles
			.chunks_exact(half)
			.zip(turns.chunks_exact_mut(HD / 2))
		{
			for (j, [cos, sin]) in a.iter().enumerate() {
				(t[j], t[half + j]) = (*cos, *sin);
			}
		}
		let seen = tables[2].slice::<u32>(n / KEYS);
		for (s, r) in seen.iter_mut().zip(rows.of.chunks_exact(KEYS)) {
			*s = r.iter().flatten().count() as u32;
		}
		let sent = self.sent;
		self.sent += self.parts.len() as u64;
		self.run(sent, (room.buf, slots), None, |i, base| {
			self.muse_steps(i, base, &w)
		})?;
		let proj = self.cfg.proj;
		let mut emb = vec![0f32; hw.len() / 4 * proj];
		let got = out.slice::<f32>(tokens * proj);
		for (t, r) in rows.of.chunks_exact(4).enumerate() {
			if let Some(i) = r[0] {
				let to = i as usize / 4 * proj;
				emb[to..][..proj].copy_from_slice(&got[t * proj..][..proj]);
			}
		}
		Ok((emb, Vec::new()))
	}
}

/// Row `r` of the rows as wide as the residual at `a`, of values of so many bytes.
fn at(a: u64, r: usize, bytes: usize) -> u64 {
	a + (r * E * bytes) as u64
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Every patch has a row, a token's side by side, and a window's rows only its patches.
	#[test]
	fn rows_go_window_by_window() {
		let g = vision::rules::closest([70 * 28, 23 * 28], [14, 2], 4096).unwrap();
		let hw = vision::patch_positions(&g, 2);
		assert_eq!((g.gh, g.gw), (46, 140));
		let r = Rows::new(&hw);
		assert_eq!(r.windows.len(), 2 * 5);
		let mut seen = vec![false; hw.len()];
		for w in &r.windows {
			assert!(w.start.is_multiple_of(KEYS) && w.end.is_multiple_of(KEYS));
			let of: Vec<u32> = r.of[w.clone()].iter().flatten().copied().collect();
			let one = |i: u32| (hw[i as usize].0 / 32, hw[i as usize].1 / 32);
			assert!(of.iter().all(|&i| one(i) == one(of[0])));
			// (hidden ones are the last)
			assert!(r.of[w.clone()][..of.len()].iter().all(|i| i.is_some()));
			for t in of.chunks_exact(4) {
				assert!(t[0].is_multiple_of(4) && t[3] == t[0] + 3);
			}
			of.iter().for_each(|&i| seen[i as usize] = true);
		}
		assert!(seen.iter().all(|s| *s));
		// 14 x 12 patches are 168 of 176 rows
		assert_eq!(r.windows[9].len(), 176);
	}
}
