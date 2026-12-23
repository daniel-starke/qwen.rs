//! The keys and values of all attention layers, in pages of [`PG`] positions of one layer each
//! (`pages.glsl`): int8 with a scale per row.
//!
//! Every token reads all of them. VRAM holds as many pages as fit, those of the first positions.
//! The others are in RAM, taken as the sequence grows. The kernels add up page after page, so the
//! results are the same bit by bit wherever the pages are.
//!
//! A layer's pages in RAM reach its attention in one of two ways:
//!
//! - **ahead** ([`Call::ahead`]): the transfer queue copies them to a ring in VRAM while the layers
//!   before compute, [`BATCH`] at a time. The page that the call writes cannot come ahead, so it has a
//!   second place in VRAM ([`Ring::tail`]).
//! - by kernels between the steps of the attention, through a stage of two pages in VRAM, of which one
//!   is filled while the attention reads the other: for calls that write two pages, and for the MTP layer's drafts.

use offload::card::Job;

use super::*;

/// Positions of a page.
pub(super) const PG: usize = 4096;
/// Rows of values that lie in one block (`pages.glsl`).
const BLOCK_OF_VALUES: usize = 64;
/// Keys that a workgroup of a few queries' attention takes (`pl_att1.glsl`): so few that one page's
/// are work for the whole card.
pub(super) fn keys(d: &Dims) -> usize {
	match d.hkv <= 2 {
		true => 64,
		false => 128,
	}
}

/// Pages whose sums it holds at once: these are 1 KiB for each of a workgroup's queries.
pub(super) fn many(d: &Dims) -> usize {
	match d.hkv <= 2 {
		true => 4,
		false => 2,
	}
}

/// Workgroups that take the keys of one key head in all of these pages.
fn segments(d: &Dims) -> usize {
	many(d) * PG / keys(d)
}

/// Query heads that a workgroup of a piece's attention takes (`pl_att.glsl`'s HT).
const HEADS: usize = 2;
/// Queries with a state: a piece's, whole tiles.
const QUERIES: usize = CHUNK + TILE;
/// [`Pages::table`]'s parts.
const TABLES: usize = 4;
/// Pages that come ahead at once, and batches that the ring holds.
const BATCH: usize = 3;
pub const BATCHES: usize = 4;
/// Bytes of a layer's page of a model of the sizes `d`.
pub fn page(d: &Dims) -> usize {
	let (_, scales) = vals(d);
	scales + 2 * d.hkv * PG * 4
}

/// Where in a page its values and its keys' scales begin (the values' scales behind those).
fn vals(d: &Dims) -> (usize, usize) {
	let vals = PG * d.kv();
	(vals, 2 * vals)
}

/// Bytes of the sums of [`many`] pages a few queries' attention holds, and of their largest scores.
fn sums(d: &Dims) -> (usize, usize) {
	let rows = 2 * segments(d) * FEW * d.hq;
	(rows * DA * 4, rows * 8)
}

/// Bytes of VRAM beside the pages, and beside them if some pages are in RAM.
pub(super) fn fixed(d: &Dims) -> usize {
	let (parts, most) = sums(d);
	2 * page(d) + parts + most + QUERIES * d.hq * 8
}

/// What lets pages come ahead.
struct Ring {
	/// `[BATCHES][BATCH]` pages
	pages: Buf,
	/// the page that is written, of all layers
	tail: Buf,
	/// which one that is, if it has all that the page in RAM has
	held: Option<usize>,
}

/// The name of an empty step: what follows reads the next batch of pages that came ahead.
pub const AHEAD: &str = "ahead";

pub(super) struct Pages {
	d: Dims,
	/// bytes of a page ([`page`])
	page: usize,
	/// attention layers
	layers: usize,
	/// pages of the longest sequence
	most: usize,
	/// the first `near.len()` ones, all layers' of a page side by side
	near: Vec<Buf>,
	/// per page room in RAM for all layers, if some layer's is there and the sequence was as long
	far: Vec<Option<Buf>>,
	/// pages in VRAM at most (`QWEN_KV_VRAM_MAX`)
	limit: usize,
	/// pages the calls recorded last read
	pub used: usize,
	/// the page of the next position
	open: usize,
	/// per layer the addresses of its pages, of where the attention reads them, where they are when
	/// they came ahead, and of the written page's second place; mapped
	table: Buf,
	stage: Buf,
	ring: Option<Ring>,
	/// `pl_att1.glsl`'s sums of two rounds, their largest scores, and each query's so far
	parts: Buf,
	heads: Buf,
	state: Buf,
}

/// Pages `from..to` of a layer that the attention takes in one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Round {
	from: usize,
	to: usize,
	far: bool,
}

/// Those of `used` pages, of which `near` are in VRAM, up to `most` of these at once.
fn rounds(used: usize, near: usize, most: usize) -> Vec<Round> {
	let near = near.min(used);
	let a = (0..near).step_by(most).map(|from| Round {
		from,
		to: (from + most).min(near),
		far: false,
	});
	let b = (near..used).map(|from| Round {
		from,
		to: from + 1,
		far: true,
	});
	a.chain(b).collect()
}

/// The same when pages come ahead: batches of those in RAM up to the `open` one, which goes with the
/// last of them.
fn ahead(open: usize, near: usize, most: usize) -> Vec<Round> {
	let mut v = rounds((open + 1).min(near), near, most);
	let far = (near..open).step_by(BATCH).map(|from| Round {
		from,
		to: (from + BATCH).min(open),
		far: true,
	});
	v.extend(far);
	if open >= near {
		match v.last_mut().filter(|r| r.far) {
			Some(r) => r.to += 1,
			None => v.push(Round {
				from: open,
				to: open + 1,
				far: true,
			}),
		}
	}
	v
}

impl Pages {
	/// For sequences of `ctx` positions, in up to `free` bytes of VRAM.
	fn new(card: &Card, d: Dims, layers: usize, ctx: usize, free: u64) -> Result<Pages, String> {
		let (most, page, fixed, (parts, heads)) = (ctx.div_ceil(PG), page(&d), fixed(&d), sums(&d));
		let limit = quant::knob::parse::<usize>("QWEN_KV_VRAM_MAX");
		let limit = limit.map_or(most, |n| most.min(n.div_ceil(PG))) * layers;
		let ring = [BATCH * BATCHES * page, layers * page];
		let fit = |fixed: usize| (free as usize).saturating_sub(fixed) / page;
		// (with room for one page of each layer more than the ring takes, it is worth that)
		let all = fit(fixed) >= limit && limit == layers * most;
		let far = !all && free as usize > fixed + ring[0] + ring[1];
		let fit = fit(fixed + if far { ring[0] + ring[1] } else { 0 });
		let mut p = Pool {
			card,
			bufs: Vec::new(),
		};
		let table = p.get(TABLES * layers * most * 8, Mem::Bar)?;
		table.slice::<u64>(TABLES * layers * most).fill(0);
		let mut s = Pages {
			d,
			page,
			layers,
			most,
			near: Vec::new(),
			far: vec![None; most],
			limit,
			used: 0,
			table,
			open: 0,
			stage: p.vram(2 * page)?,
			ring: match far {
				true => Some(Ring {
					pages: p.vram(ring[0])?,
					tail: p.vram(ring[1])?,
					held: None,
				}),
				false => None,
			},
			parts: p.vram(parts)?,
			heads: p.vram(heads)?,
			state: p.vram(QUERIES * d.hq * 8)?,
		};
		for _ in 0..fit.min(limit) {
			s.near.push(p.vram(page)?);
		}
		p.bufs.clear();
		// (the attention multiplies the scales of rows that nobody wrote yet by 0, which must not be
		// infinite: whatever was in this memory before)
		let ring = s.ring.iter().flat_map(|r| [r.pages, r.tail]);
		let all: Vec<Buf> = s
			.near
			.iter()
			.copied()
			.chain([s.stage])
			.chain(ring)
			.collect();
		card.record_zero(&all)?.run()?;
		s.reach(card, 1)?;
		Ok(s)
	}

	/// Pages of layer `l` in VRAM.
	fn near(&self, l: usize) -> usize {
		self.near.len() / self.layers + (l < self.near.len() % self.layers) as usize
	}

	/// Where page `g` of layer `l` is: buffer and first byte.
	fn at(&self, l: usize, g: usize) -> (Buf, usize) {
		match self.near.get(g * self.layers + l) {
			Some(&b) => (b, 0),
			None => (self.far[g].expect("a page within reach"), l * self.page),
		}
	}

	/// Tell the kernels where the pages are.
	fn point(&self) {
		let n = self.layers * self.most;
		let t = self.table.slice::<u64>(TABLES * n);
		for l in 0..self.layers {
			for g in 0..self.most {
				let near = g < self.near(l);
				if !near && self.far[g].is_none() {
					continue;
				}
				let (b, at) = self.at(l, g);
				let own = b.addr + at as u64;
				t[l * self.most + g] = own;
				t[n + l * self.most + g] = match near {
					true => own,
					false => self.through(l, g),
				};
				t[2 * n + l * self.most + g] = own;
				t[3 * n + l * self.most + g] = 0;
			}
		}
		let Some(r) = &self.ring else { return };
		for (i, b) in self.batches().iter().enumerate() {
			for (j, &(l, g)) in b.iter().enumerate() {
				let at = (i % BATCHES * BATCH + j) * self.page;
				t[2 * n + l * self.most + g] = r.pages.addr + at as u64;
			}
		}
		for l in (0..self.layers).filter(|&l| self.near(l) <= self.open) {
			let tail = r.tail.addr + (l * self.page) as u64;
			t[2 * n + l * self.most + self.open] = tail;
			t[3 * n + l * self.most + self.open] = tail;
		}
	}

	/// The pages in RAM behind which the open one is, of the model's layers, as they come ahead: layer
	/// and page.
	fn batches(&self) -> Vec<Vec<(usize, usize)>> {
		let of = |l: usize| {
			let g: Vec<_> = (self.near(l)..self.open).map(|g| (l, g)).collect();
			g.chunks(BATCH).map(<[_]>::to_vec).collect::<Vec<_>>()
		};
		(0..self.d.attn_layers()).flat_map(of).collect()
	}

	/// Where in the stage page `g` of layer `l`, one in RAM, passes through.
	fn through(&self, l: usize, g: usize) -> u64 {
		self.stage.addr + ((g - self.near(l)) % 2 * self.page) as u64
	}

	/// Room for the first `pages` pages.
	fn reach(&mut self, card: &Card, pages: usize) -> Result<(), String> {
		let mut new = false;
		for g in self.near.len() / self.layers..pages.min(self.most) {
			if self.far[g].is_none() {
				self.far[g] = Some(self.far_page(card)?);
				new = true;
			}
		}
		if new || self.used == 0 {
			self.point();
		}
		Ok(())
	}

	/// Room in RAM for a page of all layers, its scales 0 as those in VRAM.
	fn far_page(&self, card: &Card) -> Result<Buf, String> {
		let n = self.layers * self.page;
		let b = card.buf(n as u64, Mem::HostCached)?;
		let scales = vals(&self.d).1;
		for page in b.slice::<u8>(n).chunks_exact_mut(self.page) {
			page[scales..].fill(0);
		}
		Ok(b)
	}

	fn tables(&self, l: usize) -> [u64; TABLES] {
		let t = |i: usize| self.table.addr + ((i * self.layers + l) * self.most * 8) as u64;
		std::array::from_fn(t)
	}

	fn free(&mut self, card: &Card) {
		let far = self.far.iter_mut().filter_map(Option::take);
		let all = self.near.drain(..).chain(far);
		let own = [self.table, self.stage, self.parts, self.heads, self.state];
		let ring = self.ring.take().into_iter().flat_map(|r| [r.pages, r.tail]);
		all.chain(own).chain(ring).for_each(|b| card.free(b));
	}
}

impl Layers {
	/// Room for the keys and values of up to `ctx` positions, as much of it in VRAM as `free` bytes
	/// hold. To be made once the weights are in VRAM.
	pub fn make_keys(&mut self, ctx: usize, free: u64) -> Result<(), String> {
		let layers = self.dm.attn_layers() + self.mtp.is_some() as usize;
		self.keys = Some(Pages::new(&self.card, self.dm, layers, ctx, free)?);
		self.reset()
	}

	/// Bytes of VRAM that `d` takes beside its file, and that `ctx` positions take with it, for a
	/// model of the sizes `dm`.
	pub fn needs(dm: &Dims, d: Drafts, ctx: usize) -> u64 {
		let layers = dm.attn_layers() + (d == Drafts::Mtp) as usize;
		let x = (CHUNK + TILE) * dm.w * 4;
		let own = if d == Drafts::Dflash { dflash::KEPT } else { 0 };
		(fixed(dm) + ctx.div_ceil(PG) * layers * page(dm) + x + own) as u64
	}

	pub(super) fn pages(&self) -> &Pages {
		self.keys.as_ref().expect("room for keys")
	}

	/// Positions whose keys and values are in VRAM, of all layers.
	pub fn near(&self) -> usize {
		let p = self.pages();
		p.near.len() / p.layers * PG
	}

	/// Room for `end` positions; whether the jobs recorded before still read what they have to.
	/// No job may be running.
	pub fn reach(&mut self, end: usize) -> Result<bool, String> {
		let card = self.card.clone();
		let p = self.keys.as_mut().expect("room for keys");
		let need = end.div_ceil(PG);
		if need > p.most {
			return Err(format!("{end} positions of {}", p.most * PG));
		}
		p.reach(&card, need)?;
		// (one too many costs little, and drafts go back and forth)
		let same = need == p.used || need + 1 == p.used;
		if !same {
			p.used = need;
		}
		Ok(same)
	}

	/// Whether a call at `pos` with `n` positions may have its pages ahead, for which the open page gets
	/// its second place. Behind [`Layers::reach`]; `same` as there.
	pub fn open(&mut self, pos: usize, n: usize, same: &mut bool) -> Result<bool, String> {
		let card = self.card.clone();
		let p = self.keys.as_mut().expect("room for keys");
		let (open, layers) = (pos / PG, p.layers);
		if open != p.open {
			p.open = open;
			p.point();
			*same = false;
		}
		let first = (0..layers).map(|l| p.near(l)).min().unwrap_or(0);
		let Some(r) = &mut p.ring else {
			return Ok(false);
		};
		if first > open || (pos + n - 1) / PG != open {
			// (what goes to the next page has no second place)
			r.held = r.held.filter(|_| first > open);
			return Ok(false);
		}
		if r.held != Some(open) {
			if let Some(f) = p.far[open].filter(|_| !pos.is_multiple_of(PG)) {
				card.run_copy(&[(f, r.tail, vec![(0, 0, (layers * p.page) as u64)])])?;
			}
			r.held = Some(open);
		}
		Ok(true)
	}

	/// The copies that bring pages ahead, in the order of [`AHEAD`]'s steps.
	pub fn fetches(&self) -> Result<Vec<Job>, String> {
		let p = self.pages();
		let r = p.ring.as_ref().ok_or("no room for pages that come ahead")?;
		let job = |(i, b): (usize, &Vec<(usize, usize)>)| {
			let c = b.iter().enumerate().map(|(j, &(l, g))| {
				let (from, at) = p.at(l, g);
				let to = (i % BATCHES * BATCH + j) * p.page;
				(from, r.pages, vec![(at as u64, to as u64, p.page as u64)])
			});
			self.card.record_copy(&c.collect::<Vec<_>>())
		};
		p.batches().iter().enumerate().map(job).collect()
	}

	/// Pages were written otherwise than by the kernels.
	pub fn changed(&mut self) {
		if let Some(r) = self.keys.as_mut().and_then(|p| p.ring.as_mut()) {
			r.held = None;
		}
	}

	/// Free the VRAM of `n` pages, the last ones, which go to RAM; how many it had. No job may be
	/// running, and those recorded are void.
	pub fn give_back(&mut self, n: usize) -> Result<usize, String> {
		let card = self.card.clone();
		let p = self.keys.as_mut().expect("room for keys");
		let n = n.min(p.near.len());
		let keep = p.near.len() - n;
		let gone = p.near[keep..].to_vec();
		for (i, b) in (keep..).zip(gone) {
			let (g, l) = (i / p.layers, i % p.layers);
			if g >= p.used.max(1) {
				continue;
			}
			if p.far[g].is_none() {
				p.far[g] = Some(p.far_page(&card)?);
			}
			let to = p.far[g].expect("just made");
			card.run_copy(&[(b, to, vec![(0, (l * p.page) as u64, p.page as u64)])])?;
		}
		p.near.drain(keep..).for_each(|b| card.free(b));
		p.point();
		self.changed();
		Ok(n)
	}

	/// Take VRAM for up to `n` more pages; how many it got. As for [`Layers::give_back`].
	pub fn take_more(&mut self, n: usize) -> Result<usize, String> {
		let card = self.card.clone();
		let p = self.keys.as_mut().expect("room for keys");
		let (from, all) = (p.near.len(), p.limit);
		for i in from..(from + n).min(all) {
			// (a refusal means what the driver reports is out of date)
			let Ok(b) = card.buf(p.page as u64, Mem::Vram) else {
				break;
			};
			let (g, l) = (i / p.layers, i % p.layers);
			let done = match p.far[g] {
				Some(f) => card.run_copy(&[(f, b, vec![((l * p.page) as u64, 0, p.page as u64)])]),
				None => card.record_zero(&[b]).and_then(|j| j.run()),
			};
			if let Err(e) = done {
				card.free(b);
				return Err(e);
			}
			p.near.push(b);
			if l + 1 == p.layers {
				p.far[g].take().into_iter().for_each(|b| card.free(b));
			}
		}
		p.point();
		let n = p.near.len() - from;
		self.changed();
		Ok(n)
	}

	/// Pages that [`Layers::take_more`] may take still.
	pub fn missing(&self) -> usize {
		let p = self.pages();
		p.limit.saturating_sub(p.near.len())
	}

	/// Let the keys and values of only so many positions be in VRAM.
	pub fn limit(&mut self, positions: usize) -> Result<(), String> {
		let p = self.keys.as_mut().expect("room for keys");
		p.limit = p.most.min(positions.div_ceil(PG)) * p.layers;
		let more = p.near.len().saturating_sub(p.limit);
		self.give_back(more).map(|_| ())
	}

	/// Bytes of VRAM that the pages take.
	pub fn held(&self) -> u64 {
		let p = self.pages();
		(p.near.len() * p.page) as u64
	}

	/// Where the kernels find the keys and values of layer `l` to write them.
	pub(super) fn own(&self, l: usize) -> [u64; 2] {
		let t = self.pages().tables(self.dm.attn_index(l));
		[t[0], t[3]]
	}

	/// The attention of the queries in `w.heads` over all keys of layer `l`, to `w.out`.
	pub(super) fn over_pages(&self, l: usize, c: Call) -> Steps<'_> {
		let (w, n, p, l) = (&self.w, c.n, self.pages(), self.dm.attn_index(l));
		let (hq, hkv) = (self.dm.hq, self.dm.hkv);
		let pos = self.pos.addr + 4 * c.slot as u64;
		let (heads, out) = (w.heads.addr, w.out.addr);
		let tab = p.tables(l)[1 + c.ahead as usize];
		let few = n <= FEW;
		let most = if few { many(&self.dm) } else { usize::MAX };
		let all = match c.ahead {
			true => ahead(p.open, p.near(l), most),
			false => rounds(p.used, p.near(l), most),
		};
		let fetch = |r: &Round| {
			let (b, at) = p.at(l, r.from);
			let a = [b.addr + at as u64, p.through(l, r.from), pos];
			let x = p.page >> 16;
			self.d(
				Kernel::Page,
				push(&a, &[n as u32, (r.from * PG) as u32]),
				x,
				1,
			)
		};
		let mut s: Steps = Vec::new();
		let fetched = |r: &&Round| r.far && !c.ahead;
		if let Some(r) = all.first().filter(fetched) {
			s.push(("fetch keys", vec![fetch(r)]));
		}
		// what adds a round's sums to those before
		let mut join = None;
		for (i, r) in all.iter().enumerate() {
			if c.ahead && r.far && r.from < p.open {
				s.push((AHEAD, Vec::new()));
			}
			let last = (i + 1 == all.len()) as u32;
			let range = [r.from as u32, r.to as u32, last, n as u32];
			let mut step: Vec<Disp> = join.take().into_iter().collect();
			if few {
				let k = (i % 2 * segments(&self.dm) * FEW * hq) as u64;
				let sums = [p.parts.addr + k * (DA * 4) as u64, p.heads.addr + k * 8];
				let a = [heads, tab, out, sums[0], sums[1], p.state.addr, pos];
				let x = hkv * (r.to - r.from) * PG / keys(&self.dm);
				let rows = (n * hq / hkv).div_ceil(16);
				step.push(self.d(Kernel::AttFew(rows), push(&a, &range), x, 1));
				join = Some(self.d(Kernel::AttSum, push(&a, &range), hq, n));
			} else {
				let a = [heads, tab, out, self.count.addr, pos, p.state.addr];
				let x = push(&a, &[n as u32, range[0], range[1], last]);
				step.push(self.d(Kernel::Att, x, hq / HEADS, n.div_ceil(16)));
			}
			step.extend(all.get(i + 1).filter(fetched).map(fetch));
			s.push(("attention", step));
		}
		s.extend(join.map(|j| ("attention, sum", vec![j])));
		s
	}

	/// Per layer the keys by head, the values, and the scales of both.
	pub(super) fn places(&self, seg: usize, n: usize) -> Vec<Place> {
		let Some(p) = &self.keys else {
			return Vec::new();
		};
		let (g, i, hkv) = (seg * SEG / PG, seg * SEG % PG, p.d.hkv);
		let (vals, scales) = vals(&p.d);
		let mut v = Vec::with_capacity(p.layers * 4 * hkv);
		for l in 0..p.layers {
			let (b, at) = p.at(l, g);
			for (from, row) in [(0, DA), (vals, DA), (scales, 4), (scales + hkv * PG * 4, 4)] {
				let n = match from == vals {
					true => n.next_multiple_of(BLOCK_OF_VALUES),
					false => n,
				};
				v.extend((0..hkv).map(|h| {
					let at = at + from + (h * PG + i) * row;
					(b, at as u64, (n * row) as u64)
				}));
			}
		}
		v
	}

	pub(super) fn free_keys(&mut self) {
		if let Some(mut p) = self.keys.take() {
			p.free(&self.card);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn what_comes_ahead_covers_all_pages_once() {
		for (open, near, most) in [
			(0, 0, 4),
			(5, 0, 4),
			(6, 0, 4),
			(9, 5, 4),
			(3, 5, 4),
			(5, 5, 99),
		] {
			let r = ahead(open, near, most);
			assert_eq!(r[0].from, 0);
			assert_eq!(r[r.len() - 1].to, open + 1, "{open} {near} {r:?}");
			assert!(r.windows(2).all(|w| w[0].to == w[1].from));
			assert!(r.iter().all(|r| r.to > r.from && r.to - r.from <= most));
			assert!(r.iter().all(|r| r.far == (r.from >= near)));
		}
	}

	#[test]
	fn rounds_cover_all_pages_once() {
		for (used, near, most) in [
			(1, 9, 4),
			(9, 9, 4),
			(11, 6, 4),
			(3, 0, 4),
			(7, 5, usize::MAX),
		] {
			let r = rounds(used, near, most);
			assert_eq!(r[0].from, 0);
			assert_eq!(r[r.len() - 1].to, used);
			assert!(r.windows(2).all(|w| w[0].to == w[1].from));
			for r in &r {
				assert_eq!(r.far, r.from >= near);
				assert!(if r.far {
					r.to == r.from + 1
				} else {
					r.to <= near
				});
			}
		}
	}
}
