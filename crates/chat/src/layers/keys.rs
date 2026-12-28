//! The attention's keys and values, and the block indexer that chooses which
//! of them a query reads.
//!
//! A short context has all keys and values in VRAM. A longer one
//! ([`Keys::paged`]) has them in host memory, and
//!
//! - a piece's attention, which reads nearly all blocks, finds a copy of the
//!   whole layer in VRAM, which [`Layers::bring`] uploads while the layers
//!   before compute. All layers share the room for it.
//! - calls of a few positions read the last blocks from a ring in VRAM and older
//!   ones from a cache, where the card itself puts those it had to read from
//!   host memory, beside the steps after the attention.
//!
//! Keys and values are int8 with a scale per row and head, 1040 bytes a position (`kv.glsl`). A call writes them
//! to VRAM, and whole blocks go from there to host memory.
//!
//! The indexer's own keys, 132 bytes for 4 positions, are always in VRAM.

use super::*;

mod audit;
mod saved;
pub use audit::Audit;

/// Positions of a context up to which all keys and values are in VRAM
/// (`QWEN_KV_VRAM`).
const RESIDENT: usize = 32768;
/// Blocks of the ring and of the cache, per layer. The last call's blocks must
/// fit the ring.
const RING: usize = 1024;
const CACHE: usize = 4096;
/// Rows `ix_old.glsl` keeps: those of an incomplete block, also after a call of
/// [`FEW`] positions was taken back.
const OLD: usize = 16;
/// Subgroups of a workgroup of the scores, of 64 blocks each.
pub(super) const SG: u32 = 4;
/// Blocks a workgroup scores.
const PART: usize = 64 * SG as usize;
/// Queries whose scores are held at once, and how many times that is a call.
const QUERIES: usize = 256;
const TURNS: usize = CHUNK / QUERIES;
/// Bytes of a block's keys, or values, and of their scales.
const ROWS: usize = IBLK * KV;
const SCALES: usize = IBLK * 2 * HKV * 4;

/// What the keys and values of a saved state are, for those that outlive the program: a state of
/// another form is none for these layers.
pub const STATES: &str = "keys and values int8 in blocks";

/// Queries of a call whose attention one workgroup computes (`att_t.glsl`'s
/// T, `QWEN_ATT_TILE`, up to 4), so that they load the keys they share once. More
/// queries read more blocks that are not their own: 4 are slower than 2 past ~16k
/// positions.
pub(super) fn together() -> usize {
	static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
	*T.get_or_init(|| {
		let v = std::env::var("QWEN_ATT_TILE").ok();
		v.and_then(|v| v.trim().parse().ok())
			.filter(|t| [1, 2, 4].contains(t))
			.unwrap_or(2)
	})
}

/// Entries of the blocks that `t` queries read at most (`att_uni.glsl`'s UMAX).
fn entries(t: usize) -> usize {
	(t * (ITOP + 1)).next_multiple_of(64)
}

/// Blocks with room in a context of `ctx` positions, whole workgroups of scores. One more than it has:
/// a query reads the block after its last complete one, also where nothing is in that yet, and
/// behind the end of a buffer such a read can stop the card.
fn blocks(ctx: usize) -> usize {
	(ctx / IBLK + 1).next_multiple_of(PART)
}

/// What all layers share.
pub(super) struct Keys {
	/// blocks of the context, whole workgroups of scores
	blocks: usize,
	pub paged: bool,
	/// per slot and turn the grid of the scores, mapped
	grids: Buf,
	/// the queries' codes `[4][128]` and scales
	q: Buf,
	qs: Buf,
	/// `[QUERIES][blocks]` f16
	scores: Buf,
	/// the blocks chosen `[512]` u32, of a query with more than that
	sel: Buf,
	/// the blocks that queries taken together read, and how many
	uni: Buf,
	cnt: Buf,
	/// room for a layer's keys and values for a piece, if `paged`
	stage: Option<Buf>,
	/// the cache's copies and their grid
	list: Buf,
	many: Buf,
}

/// A layer's own.
pub(super) struct Kv {
	/// keys, then values: all of them, or the ring and the cache
	near: Buf,
	/// all of them, if `near` has not
	far: Option<Buf>,
	/// with `far`: `kv_plan.glsl`'s `tab`, `own`, `used` and `hand`
	dir: Option<Buf>,
	/// the indexer's keys `[128]` int8 of the complete blocks, and their scales
	codes: Buf,
	scales: Buf,
	/// the indexer's rows of the last [`OLD`] positions
	old: Buf,
}

impl Kv {
	/// What must be zero when a sequence starts.
	pub fn state(&self) -> Option<Buf> {
		self.dir
	}
}

/// Bytes of the keys and values of so many blocks.
fn size(blocks: usize) -> usize {
	blocks * (2 * ROWS + SCALES)
}

/// The keys and values in a buffer that has room for so many blocks (`kv.glsl`). The kernels find
/// the scales behind them by these two.
fn both(b: Buf, blocks: usize) -> [u64; 2] {
	[b.addr, b.addr + (blocks * ROWS) as u64]
}

/// The parts of a buffer with room for `of` blocks that hold the `n` blocks from `from` on: the
/// keys, the values and the scales, first byte and number.
fn parts(of: usize, from: usize, n: usize) -> [(u64, u64); 3] {
	[(0, ROWS), (of * ROWS, ROWS), (2 * of * ROWS, SCALES)]
		.map(|(at, len)| ((at + from * len) as u64, (n * len) as u64))
}

fn resident() -> usize {
	let v = std::env::var("QWEN_KV_VRAM").ok();
	v.and_then(|v| v.trim().parse().ok()).unwrap_or(RESIDENT)
}

impl Keys {
	pub fn new(p: &mut Pool, piece: usize, ctx: usize) -> Result<Keys, String> {
		let blocks = blocks(ctx);
		let (n, paged, t) = (CHUNK + TILE, ctx > resident(), together());
		let grids = p.get(SLOTS * TURNS * 16, Mem::Bar)?;
		grids.slice::<u32>(SLOTS * TURNS * 4).fill(0);
		Ok(Keys {
			blocks,
			paged,
			grids,
			q: p.vram(n * 512)?,
			qs: p.vram(n * 4 * 16)?,
			scores: p.vram(QUERIES * blocks * 2)?,
			sel: p.vram(n * ITOP * 4)?,
			uni: p.vram(n.div_ceil(t) * entries(t) * 4)?,
			cnt: p.vram(n.div_ceil(t) * 4)?,
			stage: match paged && piece > FEW {
				true => Some(p.vram(size(blocks))?),
				false => None,
			},
			list: p.vram(ITOP * 8)?,
			many: p.vram(16)?,
		})
	}

	pub fn layer(&self, p: &mut Pool) -> Result<Kv, String> {
		let far = |p: &mut Pool| -> Result<(Buf, Buf), String> {
			Ok((
				p.get(size(self.blocks), Mem::HostCached)?,
				p.vram((self.blocks + 2 * CACHE + 4) * 4)?,
			))
		};
		let (far, dir) = match self.paged {
			true => far(p).map(|(a, b)| (Some(a), Some(b)))?,
			false => (None, None),
		};
		Ok(Kv {
			near: p.vram(size(match self.paged {
				true => RING + CACHE,
				false => self.blocks,
			}))?,
			far,
			dir,
			codes: p.vram(self.blocks * 128)?,
			scales: p.vram(self.blocks * 4)?,
			old: p.vram(OLD * 128 * 4)?,
		})
	}

	/// How much there is to score for `n` positions from `pos` on.
	pub fn set_pos(&self, slot: usize, pos: usize, n: usize) {
		let g = self.grids.slice::<u32>(SLOTS * TURNS * 4);
		let g = g[slot * TURNS * 4..][..TURNS * 4].chunks_exact_mut(4);
		for (i, g) in g.enumerate() {
			g[..3].copy_from_slice(&Self::grid((pos + n) / IBLK, n, i));
		}
	}

	/// The grid of the scores of turn `i` of `n` queries over `blocks` blocks;
	/// empty if they may read all of them.
	fn grid(blocks: usize, n: usize, i: usize) -> [u32; 3] {
		let x = if blocks > ITOP {
			blocks.div_ceil(PART)
		} else {
			0
		};
		let n = n.saturating_sub(i * QUERIES).min(QUERIES);
		[x as u32, n.div_ceil(4 * Self::at_once(n)) as u32, 1]
	}

	/// `idx.glsl`'s BT for `n` queries.
	fn at_once(n: usize) -> usize {
		match n <= FEW {
			true => 2,
			false => 4,
		}
	}
}

impl Layers {
	/// Whether calls up to position `end` need the block indexer: a query sees
	/// more blocks than it may read.
	pub fn sparse(end: usize) -> bool {
		end > DENSE_CTX
	}

	/// The first step of an attention layer from its projections: its keys and
	/// values, the indexer's keys, and with `queries` both kinds of queries. Then
	/// what must come after it, beside anything.
	pub(super) fn heads(
		&self,
		m: &Attn,
		kv: &Kv,
		[side, vals, index]: [u64; 3],
		n: usize,
		slot: usize,
		queries: bool,
	) -> (Vec<Disp<'_>>, Vec<Disp<'_>>) {
		let (w, ks) = (&self.w, &self.keys);
		let pos = self.pos.addr + 4 * slot as u64;
		let rope = [self.rope[0].addr, self.rope[1].addr];
		let near = self.near(kv);
		// (without queries nobody reads the room all layers share)
		let line = match queries || !ks.paged {
			true => self.line(kv, n),
			false => [0; 2],
		};
		let ring = if ks.paged { near } else { [0; 2] };
		let head = [
			w.big.addr,
			side,
			vals,
			m.q_norm,
			m.k_norm,
			rope[0],
			rope[1],
			w.heads.addr,
			line[0],
			line[1],
			ring[0],
			ring[1],
			pos,
			m.k_mean,
		];
		let q = [
			index,
			m.index_q_norm,
			rope[0],
			rope[1],
			ks.q.addr,
			ks.qs.addr,
			pos,
			0,
		];
		let k = [
			index,
			m.index_k_norm,
			rope[0],
			rope[1],
			kv.codes.addr,
			kv.scales.addr,
			pos,
			kv.old.addr,
		];
		let rows = [n as u32];
		let (all, skip) = (self.dims.hq + 4, if queries { 0 } else { self.dims.hq });
		let mut head = push(&head, &[self.ring(), skip as u32]);
		let mut kernel = Kernel::Heads;
		if !Self::few(n) {
			head.push(n as u32);
			kernel = Kernel::HeadsPiece;
		}
		let mut s = vec![
			self.d(kernel, head, all - skip, n),
			self.d(Kernel::IxK, push(&k, &rows), n / IBLK + 1, 1),
		];
		if queries {
			s.push(self.d(Kernel::IxQ, push(&q, &rows), 4, n));
		}
		// (it overwrites rows the keys were made of)
		let old = push(&[index, kv.old.addr, pos], &rows);
		let mut then = vec![self.d(Kernel::IxOld, old, 1, 1)];
		if let Some(b) = kv.far {
			let far = both(b, ks.blocks);
			let a = push(
				&[far[0], far[1], near[0], near[1], pos],
				&[self.ring(), n as u32],
			);
			then.push(self.d(Kernel::KvStore, a, n.div_ceil(IBLK) + 1, 1));
		}
		(s, then)
	}

	/// Blocks of the ring, 0 if there is none.
	fn ring(&self) -> u32 {
		if self.keys.paged {
			RING as u32
		} else {
			0
		}
	}

	/// A layer's keys and values in VRAM: all, or the ring and the cache.
	fn near(&self, kv: &Kv) -> [u64; 2] {
		let ks = &self.keys;
		let blocks = if ks.paged { RING + CACHE } else { ks.blocks };
		both(kv.near, blocks)
	}

	/// Where `n` queries read them in the order of the positions, if they do.
	fn line(&self, kv: &Kv, n: usize) -> [u64; 2] {
		let ks = &self.keys;
		match (&ks.stage, Self::few(n)) {
			(Some(b), false) => both(*b, ks.blocks),
			_ if ks.paged => [0; 2],
			_ => self.near(kv),
		}
	}

	/// The steps of an attention layer from its projections, of which the
	/// first two are in `w.big` and, keys before values, at `sides`, whose third is
	/// the indexer's. Its result is in `w.out`. The second value goes beside the
	/// next steps, in their order.
	pub(super) fn attention(
		&self,
		m: &Attn,
		kv: &Kv,
		sides: [u64; 3],
		n: usize,
		slot: usize,
		sparse: bool,
	) -> (Steps<'_>, Vec<Disp<'_>>) {
		let (w, ks) = (&self.w, &self.keys);
		let pos = self.pos.addr + 4 * slot as u64;
		let (heads, out) = (w.heads.addr, w.out.addr);
		let far = kv.far.map_or([0; 2], |b| both(b, ks.blocks));
		let (near, line, win) = (self.near(kv), self.line(kv, n), self.ring());
		let (first, old) = self.heads(m, kv, sides, n, slot, true);
		let (mut s, mut old) = (vec![first], old);
		if sparse {
			for i in 0..n.div_ceil(QUERIES) {
				let at = i * QUERIES;
				let k = QUERIES.min(n - at);
				let a = [
					kv.codes.addr,
					kv.scales.addr,
					ks.q.addr + (at * 512) as u64,
					ks.qs.addr + (at * 64) as u64,
					ks.scores.addr,
				];
				let score = Disp {
					args: Some((ks.grids, ((slot * TURNS + i) * 16) as u64)),
					..self.d(
						Kernel::Idx(Keys::at_once(k) as u32),
						push(&a, &[ks.blocks as u32]),
						0,
						0,
					)
				};
				s.push(
					[score]
						.into_iter()
						.chain(std::mem::take(&mut old))
						.collect(),
				);
				let a = [ks.scores.addr, ks.sel.addr + (at * ITOP * 4) as u64, pos];
				let top = push(&a, &[ks.blocks as u32, at as u32]);
				s.push(vec![self.d(Kernel::TopK, top, k, 1)]);
			}
		}
		let at = s.len();
		if !Self::few(n) {
			let (uni, cnt, tiles) = (ks.uni.addr, ks.cnt.addr, n.div_ceil(together()));
			let u = [ks.sel.addr, uni, cnt, pos];
			s.push(vec![self.d(Kernel::Uni, push(&u, &[n as u32]), tiles, 1)]);
			let a = [line[0], line[1], heads, uni, cnt, out, pos];
			s.push(vec![self.d(Kernel::AttT, push(&a, &[n as u32]), 2, tiles)]);
			s[at].extend(old);
			return (s, Vec::new());
		}
		let tab = kv.dir.map_or(0, |d| d.addr);
		let a = [
			near[0],
			near[1],
			heads,
			ks.sel.addr,
			out,
			w.scores.addr,
			pos,
			tab,
			far[0],
			far[1],
		];
		let per = heads_at_once(&self.dims).1;
		let grids = [2 * 520 / 8, self.dims.hq, per * super::ATT_SPLIT, per];
		for (i, x) in grids.into_iter().enumerate() {
			s.push(vec![self.d(
				Kernel::Att1(i),
				push(&a, &[win, n as u32]),
				x,
				n,
			)]);
		}
		s[at].extend(old);
		if !ks.paged {
			return (s, Vec::new());
		}
		let own = tab + (ks.blocks * 4) as u64;
		let used = own + (CACHE * 4) as u64;
		let a = [
			ks.sel.addr,
			pos,
			tab,
			own,
			used,
			used + (CACHE * 4) as u64,
			ks.list.addr,
			ks.many.addr,
		];
		let plan = push(&a, &[win, CACHE as u32, n as u32]);
		let a = [ks.list.addr, far[0], far[1], near[0], near[1]];
		let copy = Disp {
			args: Some((ks.many, 0)),
			..self.d(Kernel::KvCopy, push(&a, &[win]), 0, 0)
		};
		(s, vec![self.d(Kernel::KvPlan, plan, 1, 1), copy])
	}

	/// The copies that bring layer `l`'s keys and values of the first `pos`
	/// positions to where a piece reads them, in `jobs` jobs of the same size;
	/// none if it needs none. They may run once the attention layer before is
	/// done, and the piece before.
	pub fn bring(&self, l: usize, pos: usize, jobs: usize) -> Result<Vec<Job>, String> {
		let Mixer::Attn { kv, .. } = &self.layers[l].mixer else {
			return Ok(Vec::new());
		};
		let (Some(far), Some(stage)) = (kv.far, self.keys.stage) else {
			return Ok(Vec::new());
		};
		if pos == 0 {
			return Ok(Vec::new());
		}
		let block = |i: usize| pos.div_ceil(IBLK) * i / jobs;
		(0..jobs)
			.map(|i| {
				let n = block(i + 1) - block(i);
				let all = parts(self.keys.blocks, block(i), n);
				let all = all.map(|(at, len)| (at, at, len));
				// (a copy of nothing is not allowed)
				let c = (n > 0).then_some((far, stage, all.to_vec()));
				self.card.record_copy(c.as_slice())
			})
			.collect()
	}

	/// The key positions the last attention layer's queries attended to, the
	/// `n` of a call from `pos` on.
	pub fn attended(&self, pos: usize, n: usize) -> Result<Vec<Vec<u32>>, String> {
		let sel: Vec<u32> = self.card.download(self.keys.sel, n * ITOP)?;
		Ok((pos..pos + n)
			.zip(sel.chunks_exact(ITOP))
			.map(|(t, sel)| {
				let all = (t + 1) / IBLK;
				let mut b: Vec<u32> = match all > ITOP {
					true => sel.to_vec(),
					false => (0..all as u32).collect(),
				};
				b.sort_unstable();
				let of = |b: u32| b * IBLK as u32..(b + 1) * IBLK as u32;
				let tail = (all * IBLK) as u32..=t as u32;
				b.into_iter().flat_map(of).chain(tail).collect()
			})
			.collect())
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_last_query_reads_no_block_behind_the_end() {
		for ctx in (1..5000).chain([32768, 262144, 1 << 20]) {
			// (`att_uni.glsl`'s `all` of the last position)
			let all = ctx / IBLK;
			assert!(all < blocks(ctx) && ctx <= blocks(ctx) * IBLK, "{ctx}");
		}
	}

	#[test]
	fn the_parts_of_all_blocks_cover_the_buffer_once() {
		let of = 512;
		// (`kv.glsl`'s `scales_at`)
		let [k, v, s] = parts(of, 0, of).map(|p| p.0);
		assert_eq!(s, 2 * v - k);
		let mut all: Vec<(u64, u64)> = (0..of)
			.step_by(8)
			.flat_map(|b| [parts(of, b, 3), parts(of, b + 3, 5)])
			.flatten()
			.collect();
		all.sort_unstable();
		let end = all.iter().fold(0, |end, p| {
			assert_eq!(p.0, end);
			end + p.1
		});
		assert_eq!(end, size(of) as u64);
	}

	#[test]
	fn the_scores_cover_every_query_and_block() {
		for n in (1..=CHUNK).step_by(7).chain([FEW, QUERIES, CHUNK]) {
			for blocks in [ITOP, ITOP + 1, 5000, 65536] {
				let mut queries = 0;
				for i in 0..TURNS {
					let here = n.saturating_sub(i * QUERIES).min(QUERIES);
					let [x, y, _] = Keys::grid(blocks, n, i);
					assert_eq!(x as usize * PART >= blocks, blocks > ITOP);
					let rows = y as usize * 4 * Keys::at_once(here);
					assert!(rows >= here && rows <= QUERIES, "{n}: {rows}");
					queries += here;
				}
				assert_eq!(queries, n);
			}
		}
		// a call's own blocks never meet in the ring
		assert!(CHUNK / IBLK + 1 < RING && RING.is_multiple_of(IBLK));
	}
}
