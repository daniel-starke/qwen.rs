//! The keys and values of all attention layers, in pages of [`PG`] positions of one layer each
//! (`pages.glsl`): int8 with a scale per row.
//!
//! Every token reads all of them. VRAM holds as many pages as fit, those of the first positions.
//! The others are in RAM, taken as the sequence grows. The kernels add up page after page, so the
//! results are the same bit by bit wherever the pages are.
//!
//! A layer's pages in RAM reach its attention in one of two ways:
//!
//! - **ahead**: the transfer queue copies them to a ring in VRAM while the layers before compute,
//!   [`batch`] of them at a time.
//! - by kernels between the steps of the attention, through a stage of two pages in VRAM, of which one
//!   is filled while the attention reads the other: for calls that write two pages, and for the MTP
//!   layer's drafts.
//!
//! The page that a call writes has a second place in VRAM ([`Tail`]), which the attention reads; what is new
//! there goes to RAM in whole lines (`pl_store.glsl`). Only a call that writes two pages writes to RAM
//! directly, which takes far longer ([`Call::ahead`] is off then).
//!
//! A layer that sees a window only has one page ([`Windows`]), which position after position goes round:
//! more than the window and a call together have.

use offload::card::Job;

use super::*;

/// Positions of a page.
pub const PG: usize = 4096;
/// Rows of values that lie in one block (`pages.glsl`).
const BLOCK_OF_VALUES: usize = 64;
/// Keys that a workgroup of a few queries' attention takes (`pl_att1.glsl`): so few that one page's
/// are work for the whole card.
pub(super) fn keys(d: &Sizes) -> usize {
	match d.hkv <= 2 && d.da == DA {
		true => 64,
		false => 128,
	}
}

/// Pages whose sums it holds at once: these are 1 KiB for each of a workgroup's queries, so the more
/// positions a call may have, the fewer.
pub(super) fn many(d: &Sizes) -> usize {
	match d.hkv <= 2 {
		true => (4 * crate::layers::FEW / d.few).max(1),
		false => 2,
	}
}

/// Workgroups that take the keys of one key head in all of these pages.
fn segments(d: &Sizes) -> usize {
	many(d) * PG / keys(d)
}

/// Pieces of [`keys`] keys that the windows of a call of up to [`Sizes::few`] positions touch.
pub(super) fn pieces(d: &Sizes, window: usize) -> usize {
	(window + d.few - 2).div_ceil(keys(d)) + 1
}

/// Workgroups of a piece's attention (`mu_att.glsl`), each of four tiles of 16 queries: of as many heads that
/// read the same keys, or of two.
fn grid(d: &Sizes, n: usize) -> [usize; 2] {
	let (heads, tiles) = match d.da == DA {
		true => (2, 2),
		false => (4, 1),
	};
	[d.hq / heads, n.div_ceil(16 * tiles)]
}
/// Queries with a state: a piece's, whole tiles.
const QUERIES: usize = CHUNK + TILE;
/// [`Pages::table`]'s parts.
const TABLES: usize = 5;
/// Bytes of the pages that come ahead at once, and batches that the ring holds.
const AT_ONCE: usize = 25 << 20;
pub const BATCHES: usize = 4;

/// Pages that come ahead at once.
fn batch(d: &Sizes) -> usize {
	(AT_ONCE / page(d)).max(1)
}

/// Bytes of a layer's page of a model of the sizes `d`.
pub fn page(d: &Sizes) -> usize {
	let (_, scales) = vals(d);
	scales + 2 * d.hkv * PG * 4
}

/// Where in a page its values and its keys' scales begin (the values' scales behind those).
fn vals(d: &Sizes) -> (usize, usize) {
	let vals = PG * d.kv();
	(vals, 2 * vals)
}

/// The first `n` rows of chunk `seg` in the page at `at`: the keys by head, the values, and the scales
/// of both.
fn rows(d: &Sizes, (b, at): (Buf, usize), seg: usize, n: usize) -> Vec<Place> {
	let (i, hkv, da) = (seg * SEG % PG, d.hkv, d.da);
	let (vals, scales) = vals(d);
	let all = [
		(0, da, n),
		(vals, da, n.next_multiple_of(BLOCK_OF_VALUES)),
		(scales, 4, n),
		(scales + hkv * PG * 4, 4, n),
	];
	let head = |(from, row, n): (usize, usize, usize)| {
		(0..hkv).map(move |h| {
			let at = at + from + (h * PG + i) * row;
			(b, at as u64, (n * row) as u64)
		})
	};
	all.into_iter().flat_map(head).collect()
}

/// Bytes of the sums of [`many`] pages a few queries' attention holds, and of their largest scores.
fn sums(d: &Sizes) -> (usize, usize) {
	let rows = 2 * segments(d) * d.few * d.hq;
	(rows * d.da * 4, rows * 8)
}

/// Bytes of VRAM beside the pages; the sums have room elsewhere in a model whose layers see windows
/// ([`Layers::room_for_sums`]).
pub(super) fn fixed(d: &Sizes) -> usize {
	let (parts, most) = sums(d);
	let parts = if d.windows() > 0 { 0 } else { parts };
	(2 + d.windows()) * page(d) + parts + most + QUERIES * d.hq * 8
}

/// The keys and values of the layers that see a window only.
struct Windows {
	/// a page of each
	pages: Buf,
	/// per layer the address of its page, as often as the longest sequence has pages, and then as many
	/// zeros: the pages have no second place; mapped
	table: Buf,
}

/// The page that is written, of all layers.
struct Tail {
	pages: Buf,
	/// which one that is, if it has all that the page in RAM has
	held: Option<usize>,
}

/// The name of an empty step: what follows reads the next batch of pages that came ahead.
pub const AHEAD: &str = "ahead";

pub(super) struct Pages {
	d: Sizes,
	/// bytes of a page ([`page`])
	page: usize,
	/// attention layers
	layers: usize,
	/// pages that come ahead at once ([`batch`])
	batch: usize,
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
	/// per layer the addresses of its pages, of where the attention reads them, where it reads and the
	/// heads write them with [`Call::ahead`], of the written page's second place, and zeros; mapped
	table: Buf,
	stage: Buf,
	/// `[BATCHES][batch]` pages that come ahead, if not all pages are to be in VRAM
	ring: Option<Buf>,
	/// likewise
	tail: Option<Tail>,
	windows: Option<Windows>,
	/// `pl_att1.glsl`'s sums of two rounds, and their memory if they have some of their own
	parts: ([u64; 2], Option<Buf>),
	/// their largest scores, and each query's so far
	heads: Buf,
	state: Buf,
}

/// Pages `from..to` of a layer that the attention takes in one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Round {
	from: usize,
	to: usize,
	far: bool,
	/// the first of a batch that comes ahead
	waits: bool,
}

/// Those of `used` pages, of which `near` are in VRAM, up to `most` of these at once.
fn rounds(used: usize, near: usize, most: usize) -> Vec<Round> {
	let near = near.min(used);
	let a = (0..near).step_by(most).map(|from| Round {
		from,
		to: (from + most).min(near),
		far: false,
		waits: false,
	});
	let b = (near..used).map(|from| Round {
		from,
		to: from + 1,
		far: true,
		waits: false,
	});
	a.chain(b).collect()
}

/// The same when pages come ahead: batches of `batch` of those in RAM up to the `open` one, which goes
/// with the last of them.
fn ahead(open: usize, near: usize, most: usize, batch: usize) -> Vec<Round> {
	let mut v = rounds((open + 1).min(near), near, most);
	if open < near {
		return v;
	}
	let mut from = near;
	while from <= open {
		let waits = from < open;
		let to = match from + batch {
			to if to < open => to,
			_ => open + 1,
		};
		v.extend((from..to).step_by(most).map(|a| Round {
			from: a,
			to: a.saturating_add(most).min(to),
			far: true,
			waits: waits && a == from,
		}));
		from = to;
	}
	v
}

/// The same when the `open` page has its second place and no page comes ahead.
fn to_tail(open: usize, near: usize, most: usize) -> Vec<Round> {
	if open < near {
		return rounds(open + 1, near, most);
	}
	let mut v = rounds(open, near, most);
	v.push(Round {
		from: open,
		to: open + 1,
		far: false,
		waits: false,
	});
	v
}

impl Pages {
	/// For sequences of `ctx` positions, in up to `free` bytes of VRAM. `parts_at`: room for the
	/// sums of each of two rounds, if there is some.
	fn new(
		card: &Card,
		d: Sizes,
		(layers, ctx): (usize, usize),
		free: u64,
		parts_at: Option<[u64; 2]>,
	) -> Result<Pages, String> {
		let (most, page, fixed, (parts, heads)) = (ctx.div_ceil(PG), page(&d), fixed(&d), sums(&d));
		let limit = quant::knob::parse::<usize>("QWEN_KV_VRAM_MAX");
		let limit = limit.map_or(most, |n| most.min(n.div_ceil(PG))) * layers;
		let fit = |fixed: usize| (free as usize).saturating_sub(fixed) / page;
		let batch = batch(&d);
		let ring = [batch * BATCHES * page, layers * page];
		// (without a ring a token waits for every page in turn: if there is no room for it, it comes out of
		// the reserve)
		let all = fit(fixed) >= limit && limit == layers * most;
		let fit = fit(fixed + if all { 0 } else { ring[0] + ring[1] });
		let mut p = Pool {
			card,
			bufs: Vec::new(),
		};
		let table = p.get(TABLES * layers * most * 8, Mem::Bar)?;
		table.slice::<u64>(TABLES * layers * most).fill(0);
		let windows = match d.windows() {
			0 => None,
			n => {
				let w = Windows {
					pages: p.vram(n * page)?,
					table: p.get((n + 1) * most * 8, Mem::Bar)?,
				};
				let t = w.table.slice::<u64>((n + 1) * most);
				t.fill(0);
				for (l, t) in t.chunks_exact_mut(most).take(n).enumerate() {
					t.fill(w.pages.addr + (l * page) as u64);
				}
				Some(w)
			}
		};
		let mut s = Pages {
			d,
			page,
			layers,
			batch,
			most,
			near: Vec::new(),
			far: vec![None; most],
			limit,
			used: 0,
			table,
			open: 0,
			stage: p.vram(2 * page)?,
			ring: (!all).then(|| p.vram(ring[0])).transpose()?,
			tail: match all {
				true => None,
				false => Some(Tail {
					pages: p.vram(ring[1])?,
					held: None,
				}),
			},
			windows,
			parts: match parts_at {
				Some(at) => (at, None),
				None => {
					let b = p.vram(parts)?;
					([b.addr, b.addr + b.size / 2], Some(b))
				}
			},
			heads: p.vram(heads)?,
			state: p.vram(QUERIES * d.hq * 8)?,
		};
		for _ in 0..fit.min(limit) {
			s.near.push(p.vram(page)?);
		}
		p.bufs.clear();
		// (the attention multiplies the scales of rows that nobody wrote yet by 0, which must not be
		// infinite: whatever was in this memory before)
		let ring = s.ring.into_iter().chain(s.tail.iter().map(|t| t.pages));
		let all: Vec<Buf> = s
			.near
			.iter()
			.copied()
			.chain([s.stage])
			.chain(ring)
			.chain(s.windows.iter().map(|w| w.pages))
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
				let read = match near {
					true => own,
					false => self.through(l, g),
				};
				t[n + l * self.most + g] = read;
				t[2 * n + l * self.most + g] = read;
				t[3 * n + l * self.most + g] = 0;
			}
		}
		if let Some(r) = &self.ring {
			for (i, b) in self.batches().iter().enumerate() {
				for (j, &(l, g)) in b.iter().enumerate() {
					let at = (i % BATCHES * self.batch + j) * self.page;
					t[2 * n + l * self.most + g] = r.addr + at as u64;
				}
			}
		}
		let Some(r) = &self.tail else { return };
		for l in (0..self.layers).filter(|&l| self.near(l) <= self.open) {
			let tail = r.pages.addr + (l * self.page) as u64;
			t[2 * n + l * self.most + self.open] = tail;
			t[3 * n + l * self.most + self.open] = tail;
		}
	}

	/// The pages in RAM behind which the open one is, of the model's layers, as they come ahead: layer
	/// and page.
	fn batches(&self) -> Vec<Vec<(usize, usize)>> {
		let of = |l: usize| {
			let g: Vec<_> = (self.near(l)..self.open).map(|g| (l, g)).collect();
			g.chunks(self.batch).map(<[_]>::to_vec).collect::<Vec<_>>()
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
		let own = [self.table, self.stage, self.heads, self.state];
		let own = own.into_iter().chain(self.parts.1.take());
		let ring = self.ring.take().into_iter();
		let ring = ring.chain(self.tail.take().map(|t| t.pages));
		let windows = self.windows.take().into_iter();
		let windows = windows.flat_map(|w| [w.pages, w.table]);
		let all = all.chain(own).chain(ring).chain(windows);
		all.for_each(|b| card.free(b));
	}
}

impl Layers {
	/// Room for the keys and values of up to `ctx` positions, as much of it in VRAM as `free` bytes
	/// hold. To be made once the weights are in VRAM.
	pub fn make_keys(&mut self, ctx: usize, free: u64) -> Result<(), String> {
		let layers = self.dm.attn_layers() + self.mtp.is_some() as usize;
		let parts = self.room_for_sums(sums(&self.dm).0 / 2);
		self.keys = Some(Pages::new(&self.card, self.dm, (layers, ctx), free, parts)?);
		self.reset()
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

	/// Whether a call at `pos` with `n` positions may be one with [`Call::ahead`], for which the open page
	/// gets its second place. Behind [`Layers::reach`]; `same` as there.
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
		let Some(r) = &mut p.tail else {
			return Ok(false);
		};
		if first > open || (pos + n - 1) / PG != open {
			// (what goes to the next page has no second place)
			r.held = r.held.filter(|_| first > open);
			return Ok(false);
		}
		if r.held != Some(open) {
			if let Some(f) = p.far[open].filter(|_| !pos.is_multiple_of(PG)) {
				card.run_copy(&[(f, r.pages, vec![(0, 0, (layers * p.page) as u64)])])?;
			}
			r.held = Some(open);
		}
		Ok(true)
	}

	/// The copies that bring pages ahead, in the order of [`AHEAD`]'s steps; none without a ring.
	pub fn fetches(&self) -> Result<Vec<Job>, String> {
		let p = self.pages();
		let Some(ring) = p.ring else {
			return Ok(Vec::new());
		};
		let job = |(i, b): (usize, &Vec<(usize, usize)>)| {
			let c = b.iter().enumerate().map(|(j, &(l, g))| {
				let (from, at) = p.at(l, g);
				let to = (i % BATCHES * p.batch + j) * p.page;
				(from, ring, vec![(at as u64, to as u64, p.page as u64)])
			});
			self.card.record_copy(&c.collect::<Vec<_>>())
		};
		p.batches().iter().enumerate().map(job).collect()
	}

	/// Pages were written otherwise than by the kernels.
	pub fn changed(&mut self) {
		if let Some(r) = self.keys.as_mut().and_then(|p| p.tail.as_mut()) {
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

	/// Where the kernels find the keys and values of layer `l` to write them in a call with
	/// [`Call::ahead`] as `ahead`.
	pub(super) fn own(&self, l: usize, ahead: bool) -> [u64; 2] {
		if let Some((at, zeros)) = self.window_tables(l) {
			return [at, zeros];
		}
		let t = self.pages().tables(self.dm.attn_index(l));
		if ahead {
			[t[2], t[4]]
		} else {
			[t[0], t[3]]
		}
	}

	/// For a layer with a window: where its page is, and where there is none.
	fn window_tables(&self, l: usize) -> Option<(u64, u64)> {
		let (i, p) = (self.dm.windowed(l)?, self.pages());
		let t = p.windows.as_ref()?.table.addr;
		let at = |i: usize| t + (i * p.most * 8) as u64;
		Some((at(i), at(self.dm.windows())))
	}

	/// For [`Layers::undo`] behind a tree: tables with the pages that the last call wrote, their layers and
	/// pages a layer.
	pub(super) fn tables_of_moves(&self) -> Vec<(u64, usize, usize)> {
		let p = self.pages();
		let windows = p.windows.iter();
		let windows = windows.map(|w| (w.table.addr, self.dm.windows(), p.most));
		// (a page in RAM without a second place was written there)
		let own = if p.tail.is_some() { 2 } else { 0 };
		let paged = (p.tables(0)[own], self.dm.attn_layers(), p.most);
		windows.chain([paged]).collect()
	}

	/// The `n` rows from the position at the address `pos` on, of the open page of every layer that has a
	/// second place for it, to RAM.
	pub(super) fn stores(&self, pos: u64, n: usize) -> Vec<Disp<'_>> {
		let layers = 0..self.dm.attn_layers();
		layers.filter_map(|l| self.store(l, pos, n)).collect()
	}

	/// The same for layer `l`.
	fn store(&self, l: usize, pos: u64, n: usize) -> Option<Disp<'_>> {
		let p = self.pages();
		let t = p.tail.as_ref().filter(|_| p.near(l) <= p.open)?;
		let (b, at) = p.at(l, p.open);
		let from = t.pages.addr + (l * p.page) as u64;
		let x = push(&[from, b.addr + at as u64, pos], &[n as u32]);
		let parts = 2 * self.dm.hkv * self.dm.da / 64 + 1;
		Some(self.d(Kernel::Store, x, parts, n.div_ceil(64) + 1))
	}

	/// The attention of the queries in `w.heads` over the window of layer `l`, whose keys are in the pages
	/// of the table `tab`, to `w.out`.
	fn over_window(&self, tab: u64, window: usize, c: Call) -> Steps<'_> {
		let (w, n, p, d) = (&self.w, c.n, self.pages(), &self.dm);
		let pos = self.pos.addr + 4 * c.slot as u64;
		let (heads, out) = (w.heads, w.out.addr);
		// (the kernels take from the positions what there is to add up)
		let (from, to, last) = (0, u32::MAX / PG as u32, 1);
		if n > d.few {
			let a = [heads, tab, out, pos, p.state.addr];
			let x = push(&a, &[n as u32, from, to, last]);
			let [heads, tiles] = grid(d, n);
			let step = self.d(Kernel::Window, x, heads, tiles);
			return vec![("attention, window", vec![step])];
		}
		let a = [
			heads,
			tab,
			out,
			p.parts.0[0],
			p.heads.addr,
			p.state.addr,
			pos,
		];
		let mut x = push(&a, &[from, to, last, n as u32]);
		x.extend(push(&[self.shape_of(c)], &[]));
		let rows = (n * d.hq / d.hkv).div_ceil(16);
		let first = Kernel::WindowFew;
		let first = self.d(first, x.clone(), d.hkv * pieces(d, window), rows);
		vec![
			("attention, window", vec![first]),
			(
				"attention, window",
				vec![self.d(Kernel::WindowSum, x, d.hq, n)],
			),
		]
	}

	/// The attention of the queries in `w.heads` over all keys of layer `l`, to `w.out`.
	pub(super) fn over_pages(&self, l: usize, c: Call) -> Steps<'_> {
		if let (Some((tab, _)), Some(n)) = (self.window_tables(l), self.dm.window) {
			return self.over_window(tab, n, c);
		}
		let (w, n, p, l) = (&self.w, c.n, self.pages(), self.dm.attn_index(l));
		let (hq, hkv) = (self.dm.hq, self.dm.hkv);
		let pos = self.pos.addr + 4 * c.slot as u64;
		let (heads, out) = (w.heads, w.out.addr);
		let tab = p.tables(l)[1 + c.ahead as usize];
		let few = n <= self.dm.few;
		let most = if few { many(&self.dm) } else { usize::MAX };
		let comes = c.ahead && p.ring.is_some();
		let all = match c.ahead {
			true if comes => ahead(p.open, p.near(l), most, p.batch),
			true => to_tail(p.open, p.near(l), most),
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
		let fetched = |r: &&Round| r.far && !comes;
		if let Some(r) = all.first().filter(fetched) {
			s.push(("fetch keys", vec![fetch(r)]));
		}
		// what adds a round's sums to those before; beside the first round, the new rows go to RAM
		let mut join = None;
		let mut store = if c.ahead { self.store(l, pos, n) } else { None };
		for (i, r) in all.iter().enumerate() {
			// (the kernels would write behind the sums' room)
			assert!(!few || r.to - r.from <= most, "{r:?} of {most} pages");
			if r.waits {
				s.push((AHEAD, Vec::new()));
			}
			let last = (i + 1 == all.len()) as u32;
			let range = [r.from as u32, r.to as u32, last, n as u32];
			let mut step: Vec<Disp> = join.take().into_iter().chain(store.take()).collect();
			if few {
				let k = (i % 2 * segments(&self.dm) * self.dm.few * hq) as u64;
				let sums = [p.parts.0[i % 2], p.heads.addr + k * 8];
				let a = [heads, tab, out, sums[0], sums[1], p.state.addr, pos];
				let x = hkv * (r.to - r.from) * PG / keys(&self.dm);
				let rows = (n * hq / hkv).div_ceil(16);
				let text = |past: usize| push(&a, &[&range[..], &[past as u32]].concat());
				let tree = [push(&a, &range), push(&[self.shape_of(c)], &[])].concat();
				let (first, second, sum) = match (self.has_deltas(), c.fork > 0) {
					// (heads that do not fill a tile: the keys next to a tree's rows have a kernel of their own)
					(true, true) => (text(keys(&self.dm) + n - 1), tree, Kernel::AttSumTree),
					(true, false) => (text(0), text(0), Kernel::AttSum),
					(false, _) => (tree.clone(), tree, Kernel::AttSum),
				};
				if c.fork > 0 && (r.from..r.to).contains(&p.open) {
					step.push(self.d(Kernel::AttTree, second.clone(), 2 * hkv, n));
				}
				step.push(self.d(Kernel::AttFew, first, x, rows));
				join = Some(self.d(sum, second, hq, n));
			} else {
				let a = [heads, tab, out, pos, p.state.addr];
				let x = push(&a, &[n as u32, range[0], range[1], last]);
				let [heads, tiles] = grid(&self.dm, n);
				step.push(self.d(Kernel::Att, x, heads, tiles));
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
		let g = seg * SEG / PG;
		let rows = |l| rows(&p.d, p.at(l, g), seg, n);
		(0..p.layers).flat_map(rows).collect()
	}

	/// The same for the layers with a window.
	pub(super) fn window_places(&self, seg: usize, n: usize) -> Vec<Place> {
		let Some((p, w)) = self
			.keys
			.as_ref()
			.and_then(|p| Some((p, p.windows.as_ref()?)))
		else {
			return Vec::new();
		};
		let rows = |l| rows(&p.d, (w.pages, l * p.page), seg, n);
		(0..p.d.windows()).flat_map(rows).collect()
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
		for (open, near, most, batch) in [
			(0, 0, 4, 3),
			(5, 0, 4, 3),
			(6, 0, 4, 3),
			(9, 5, 4, 3),
			(3, 5, 4, 3),
			(5, 5, 99, 3),
			(7, 0, 2, 3),
			(12, 3, 2, 3),
			(12, 3, usize::MAX, 3),
			(255, 40, 4, 12),
		] {
			let r = ahead(open, near, most, batch);
			assert_eq!(r[0].from, 0);
			assert_eq!(r[r.len() - 1].to, open + 1, "{open} {near} {r:?}");
			assert!(r.windows(2).all(|w| w[0].to == w[1].from));
			assert!(r.iter().all(|r| r.to > r.from && r.to - r.from <= most));
			assert!(r.iter().all(|r| r.far == (r.from >= near)));
			// a batch is waited for where its first page is read
			let waits: Vec<_> = r.iter().filter(|r| r.waits).map(|r| r.from).collect();
			let first: Vec<_> = (near..open).step_by(batch).collect();
			assert_eq!(waits, first, "{open} {near} {r:?}");
		}
	}

	#[test]
	fn the_open_page_is_read_in_its_second_place() {
		for (open, near, most) in [(0, 0, 2), (5, 0, 2), (9, 5, 4), (3, 5, 4), (5, 5, 4)] {
			let r = to_tail(open, near, most);
			assert_eq!((r[0].from, r[r.len() - 1].to), (0, open + 1), "{r:?}");
			assert!(r.windows(2).all(|w| w[0].to == w[1].from));
			assert!(r.iter().all(|r| r.to > r.from && r.to - r.from <= most));
			let far: Vec<_> = r.iter().filter(|r| r.far).map(|r| r.from).collect();
			assert_eq!(far, (near..open).collect::<Vec<_>>(), "{open} {near} {r:?}");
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
