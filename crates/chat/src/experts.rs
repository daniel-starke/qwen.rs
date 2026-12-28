//! The routed experts' memory.
//!
//! RAM holds every expert, in pages the card has imported, so it can copy or
//! read any of them without the host. VRAM holds copies of as many as its
//! plan leaves room for. The kernels follow a table of addresses, one per
//! expert, and need not know which memory an address is in.
//!
//! A call of a few positions keeps what it reads from RAM: [`Experts::open`]
//! empties some slots before it, the card gives them to the experts it finds missing
//! and stores their bytes there as it reads them, and [`Experts::end`] points the
//! table at them. So an expert crosses the bus once.
//!
//! An exchange takes two calls, each at a moment when no submitted work reads
//! the table: [`Experts::begin`] points the table at RAM for the experts that
//! lose their slots and starts the copies, [`Experts::end`] points it at the
//! slots for those that got them. Between the two the card may compute with
//! any expert.
//!
//! A prefill goes through all experts layer by layer. It borrows slots
//! ([`Experts::stage`]) through which those that are in RAM only pass.
//!
//! What Windows grants the process changes with what others use, and it lowers
//! its figure only after memory was taken. [`Experts::fit`] gives slots back
//! when the process holds more than that, [`Experts::grow`] takes more when there
//! is room again.

use offload::card::{Buf, Card, Job, Mem, Pages};

use crate::places::Places;

/// Slots of one allocation at most, so that a smaller card, or one that is
/// filled by others meanwhile, gets fewer slots and not none.
const CHUNK: usize = 256;

/// Empty slots: the VRAM for experts.
pub struct Slots {
	card: Card,
	/// bytes of an expert
	size: usize,
	/// [`CHUNK`] slots each, the last one fewer
	bufs: Vec<Buf>,
	pub count: usize,
}

impl Slots {
	/// As many slots of `size` bytes as VRAM has room for, `reserve` bytes
	/// less, and at most `want`. Everything else that stays in VRAM must be
	/// allocated already.
	pub fn new(card: &Card, size: usize, want: usize, reserve: u64) -> Slots {
		let mut s = Slots {
			card: card.clone(),
			size,
			bufs: Vec::new(),
			count: 0,
		};
		let room = || (card.vram().left(reserve) / size as u64) as usize;
		while s.count < want {
			let n = CHUNK.min(want - s.count).min(room());
			if n == 0 {
				break;
			}
			// (a refusal means what the driver reports is out of date)
			let Ok(b) = card.buf((n * size) as u64, Mem::Vram) else {
				break;
			};
			s.bufs.push(b);
			s.count += n;
		}
		s
	}

	/// The buffer of slot `s` and where in it the slot starts.
	fn at(&self, s: u32) -> (Buf, u64) {
		let s = s as usize;
		(self.bufs[s / CHUNK], (s % CHUNK * self.size) as u64)
	}
}

impl Drop for Slots {
	fn drop(&mut self) {
		for b in self.bufs.drain(..) {
			self.card.free(b);
		}
	}
}

/// One layer's experts in RAM.
struct Layer {
	/// the card's view of `pages`
	buf: Buf,
	pages: Pages,
}

pub struct Experts {
	card: Card,
	slots: Slots,
	/// experts of a layer
	per: usize,
	layers: Vec<Option<Layer>>,
	/// per expert its address, mapped
	table: Buf,
	places: Places,
	/// per expert its place in the calibration's ranking, 0 the most used
	rank: Vec<u32>,
	moving: Option<Moving>,
	stage: Option<Stage>,
	/// per expert its address in RAM while the card itself is to copy it from
	/// there to where `table` says, else 0; mapped
	from: Buf,
	/// per expert 1 if it is in RAM only, else 0, mapped; the card makes it 2 when
	/// it asks for a slot
	claim: Buf,
	/// how many slots the card asked for, how many there are, the address of each;
	/// mapped
	land: Buf,
	/// per slot of `land` the expert that got it, host memory
	landed: Buf,
	/// the slots of `land`
	open: Vec<u32>,
}

/// Slots [`Experts::open`] offers at most: what calls of 8 positions miss.
pub const LAND: usize = 1024;
/// No expert.
const NOBODY: u32 = u32::MAX;

/// Where the card finds the experts and puts those it reads from RAM: the
/// addresses of [`Experts`]' tables.
#[derive(Debug, Clone, Copy)]
pub struct Reach {
	pub table: u64,
	pub claim: u64,
	pub land: u64,
	pub landed: u64,
}

/// What [`Experts::stage`] arranged.
struct Stage {
	/// the rounds of all layers, one after the other: the experts that pass
	/// through slots, and which
	rounds: Vec<Vec<(u32, u32)>>,
	/// per layer its first round, and how many there are in all
	first: Vec<usize>,
	/// sets of slots, taken by the rounds in turns
	sets: usize,
	/// the copies of each round's first `ahead`; the card's kernels make the
	/// others'
	ups: Vec<Job>,
	ahead: usize,
	/// per round a layer's part of the table, with 0 for the experts of its
	/// other rounds; mapped. None if every layer has one round
	tables: Option<Buf>,
}

/// Experts of a round that has no slots and reads them from RAM in place.
const IN_PLACE: usize = 64;
/// Slots of a set with which rounds are worth the copies.
const WORTH: usize = 32;

/// Copies under way, and which expert gets which slot by them.
struct Moving {
	job: Job,
	moves: Vec<(u32, u32)>,
}

impl Experts {
	/// The experts of `layers` layers, whose bytes [`Experts::add`] brings,
	/// `ranked` the most used first.
	pub fn new(
		card: &Card,
		slots: Slots,
		places: Places,
		ranked: &[u32],
		layers: usize,
	) -> Result<Self, String> {
		let n = places.experts();
		if ranked.len() != n {
			return Err(format!("a ranking of {} experts, not {n}", ranked.len()));
		}
		let mut rank = vec![0; n];
		for (i, &e) in (0..).zip(ranked) {
			rank[e as usize] = i;
		}
		if !n.is_multiple_of(layers) || places.slots() > slots.count {
			return Err(format!(
				"{n} experts, {} of them in VRAM, in {layers} layers and {} slots",
				places.slots(),
				slots.count
			));
		}
		Ok(Experts {
			card: card.clone(),
			slots,
			per: n / layers,
			layers: (0..layers).map(|_| None).collect(),
			table: card.buf((n * 8) as u64, Mem::Bar)?,
			from: {
				let b = card.buf((n * 8) as u64, Mem::Bar)?;
				b.slice::<u64>(n).fill(0);
				b
			},
			claim: {
				let b = card.buf((n * 4) as u64, Mem::Bar)?;
				b.slice::<u32>(n).fill(0);
				b
			},
			land: {
				let b = card.buf((8 + LAND * 8) as u64, Mem::Bar)?;
				b.slice::<u32>(2).fill(0);
				b
			},
			landed: {
				let b = card.buf((LAND * 4) as u64, Mem::HostCached)?;
				b.slice::<u32>(LAND).fill(NOBODY);
				b
			},
			open: Vec::new(),
			places,
			rank,
			moving: None,
			stage: None,
		})
	}

	/// Take the bytes of layer `l`'s experts. The table points at them until
	/// the job returned, which copies those with a slot to VRAM, has run and
	/// [`Experts::arrived`] is called.
	pub fn add(&mut self, l: usize, pages: Pages) -> Result<Job, String> {
		let len = (self.per * self.slots.size).next_multiple_of(Pages::ALIGN);
		if pages.bytes().len() < len {
			return Err(format!("a layer's experts take {len} bytes"));
		}
		let buf = self.card.import(pages.ptr(), len as u64)?;
		self.layers[l] = Some(Layer { buf, pages });
		for e in self.of(l) {
			self.point(e, self.ram(e));
		}
		let own: Vec<(u32, u32)> = self
			.of(l)
			.filter_map(|e| Some((e, self.places.slot(e)?)))
			.collect();
		self.copy(&own)
	}

	/// The table of addresses, `u64` per expert.
	pub fn table(&self) -> Buf {
		self.table
	}

	/// For the calls of a few positions.
	pub fn reach(&self) -> Reach {
		Reach {
			table: self.table.addr,
			claim: self.claim.addr,
			land: self.land.addr,
			landed: self.landed.addr,
		}
	}

	pub fn places(&self) -> &Places {
		&self.places
	}

	/// The experts, those the calibration used most first.
	pub fn ranking(&self) -> Vec<u32> {
		let mut v = vec![0; self.rank.len()];
		for (e, &r) in (0..).zip(&self.rank) {
			v[r as usize] = e;
		}
		v
	}

	/// The bytes of expert `e`.
	pub fn bytes(&self, e: u32) -> &[u8] {
		let (l, at) = self.home(e);
		&self.layer(l).pages.bytes()[at as usize..][..self.slots.size]
	}

	/// The layer of expert `e` and where its bytes start there.
	fn home(&self, e: u32) -> (usize, u64) {
		let e = e as usize;
		(e / self.per, (e % self.per * self.slots.size) as u64)
	}

	fn ram(&self, e: u32) -> u64 {
		let (l, at) = self.home(e);
		self.layer(l).buf.addr + at
	}

	fn layer(&self, l: usize) -> &Layer {
		self.layers[l].as_ref().expect("the layer is loaded")
	}

	fn point(&self, e: u32, addr: u64) {
		// the card reads the entry whole or not at all: no work that reads
		// the table is under way
		self.table.slice::<u64>(self.places.experts())[e as usize] = addr;
		let far = self.places.slot(e).is_none();
		self.claim.slice::<u32>(self.places.experts())[e as usize] = far as u32;
	}

	/// The job that copies each expert of `moves` to its slot.
	fn copy(&self, moves: &[(u32, u32)]) -> Result<Job, String> {
		let c: Vec<_> = moves
			.iter()
			.map(|&(e, s)| {
				let ((l, from), (to, at)) = (self.home(e), self.slots.at(s));
				let r = vec![(from, at, self.slots.size as u64)];
				(self.layer(l).buf, to, r)
			})
			.collect();
		self.card.record_copy(&c)
	}

	/// The slots of layer `l`'s experts hold them: let the table say so.
	pub fn arrived(&self, l: usize) {
		for e in self.of(l) {
			if let Some(s) = self.places.slot(e) {
				self.point(e, self.vram(s));
			}
		}
	}

	fn of(&self, l: usize) -> std::ops::Range<u32> {
		(l * self.per) as u32..((l + 1) * self.per) as u32
	}

	fn vram(&self, s: u32) -> u64 {
		let (b, at) = self.slots.at(s);
		b.addr + at
	}

	/// Give slots back, the last ones first, until the process is within what
	/// it may hold of VRAM; how many that were. No submitted work may read the
	/// table or an expert.
	pub fn fit(&mut self) -> Result<usize, String> {
		self.end()?;
		let before = self.slots.count;
		while self.slots.count > 0 && self.card.vram().crowded() {
			self.give_back();
		}
		Ok(before - self.slots.count)
	}

	/// Give slots back until the process may take `bytes` more of VRAM, for a short
	/// time; how many that were. As for [`Experts::fit`], no submitted work may read
	/// the table.
	pub fn make_room(&mut self, bytes: u64) -> Result<usize, String> {
		self.end()?;
		let before = self.slots.count;
		while self.slots.count > 0 && self.card.vram().left(0) < bytes {
			self.give_back();
		}
		Ok(before - self.slots.count)
	}

	/// Take one more chunk of slots, empty ones, if VRAM has room for it,
	/// `reserve` bytes less, and not all experts have a slot; how many slots
	/// there were before and are now. As for [`Experts::fit`], no submitted work
	/// may read the table.
	pub fn grow(&mut self, reserve: u64) -> Result<(usize, usize), String> {
		self.end()?;
		let before = self.slots.count;
		let (all, size) = (self.places.experts(), self.slots.size as u64);
		// (the last chunk may be a small one, which a whole one replaces)
		let keep = before / CHUNK * CHUNK;
		let n = CHUNK.min(all - keep);
		let room = self.card.vram().left(reserve);
		if before >= all || room < n as u64 * size {
			return Ok((before, before));
		}
		if keep < before {
			self.give_back();
		}
		// (a refusal means what the driver reports is out of date)
		if let Ok(b) = self.card.buf(n as u64 * size, Mem::Vram) {
			self.slots.bufs.push(b);
			self.slots.count += n;
			self.places.grow(n);
		}
		Ok((keep, self.slots.count))
	}

	/// Free the last chunk of slots; its experts are read from RAM then.
	fn give_back(&mut self) {
		let Some(b) = self.slots.bufs.pop() else {
			return;
		};
		self.slots.count = self.slots.bufs.len() * CHUNK;
		for e in self.places.shrink(self.slots.count) {
			self.point(e, self.ram(e));
		}
		self.card.free(b);
	}

	/// Let the experts of the first `layers` layers that are in RAM only pass
	/// through `slots`, whose own experts lose them. With `sets` = 2 one half
	/// of the slots serves the even layers and the other the odd ones, so that a
	/// layer's copies ([`Experts::uploads`]) can run while the layer before
	/// computes: the `ahead` of a layer's experts that are most `likely`, of
	/// equals those the calibration used most, and the kernels copy those of the
	/// others that the layer chooses ([`Experts::from`]). With 1 all layers share
	/// the slots, and the kernels copy all. The most likely experts get the slots,
	/// what finds none is read from RAM in place; but if all are to be uploaded ahead, a layer with more
	/// experts than a set has slots takes several rounds ([`Experts::round`]), and
	/// the rounds take the sets in turns. From here on until [`Experts::unstage`] the table says
	/// where an expert is while its layer computes.
	pub fn stage(
		&mut self,
		slots: &[u32],
		sets: usize,
		layers: usize,
		ahead: usize,
		likely: impl Fn(u32) -> f64,
	) -> Result<(), String> {
		self.end()?;
		for &s in slots {
			if let Some(e) = self.places.evict(s) {
				self.point(e, self.ram(e));
			}
		}
		let each = slots.len() / sets;
		let ahead = if sets == 1 { 0 } else { ahead };
		let (mut pass, mut first): (Vec<Vec<(u32, u32)>>, _) = (Vec::new(), vec![0]);
		// per round the experts it computes, where a layer has several
		let mut parts: Vec<(usize, Vec<u32>)> = Vec::new();
		for l in 0..layers {
			let mut e = self.missing(l);
			let rank = |e: u32| self.rank[e as usize];
			e.sort_unstable_by(|&a, &b| {
				let more = likely(b).total_cmp(&likely(a));
				more.then(rank(a).cmp(&rank(b)))
			});
			let per = match ahead {
				usize::MAX if each >= WORTH => each,
				usize::MAX => IN_PLACE,
				_ => usize::MAX,
			};
			let many = e.len() > per;
			let mut rounds: Vec<&[u32]> = e.chunks(per.min(self.per)).collect();
			if !many {
				rounds = vec![&e];
			}
			for r in rounds {
				let set = &slots[pass.len() % sets * each..][..each];
				if many {
					parts.push((pass.len(), r.to_vec()));
				}
				let own = if many && each < WORTH { &[] } else { set };
				pass.push(r.iter().copied().zip(own.iter().copied()).collect());
			}
			first.push(pass.len());
		}
		let ups = match sets {
			1 => Vec::new(),
			_ => pass
				.iter()
				.map(|p| self.copy(&p[..ahead.min(p.len())]))
				.collect::<Result<_, _>>()?,
		};
		let from = self.from.slice::<u64>(self.places.experts());
		for p in &pass {
			for (i, &(e, s)) in p.iter().enumerate() {
				self.point(e, self.vram(s));
				if i >= ahead {
					from[e as usize] = self.ram(e);
				}
			}
		}
		let tables = match parts.is_empty() {
			true => None,
			false => {
				let n = pass.len() * self.per;
				let b = self.card.buf((n * 8) as u64, Mem::Bar)?;
				let (t, all) = (
					b.slice::<u64>(n),
					self.table.slice::<u64>(self.places.experts()),
				);
				t.fill(0);
				for (r, e) in &parts {
					let t = &mut t[r * self.per..][..self.per];
					let l = first.partition_point(|f| f <= r) - 1;
					// (those in VRAM go with the first round)
					let here = self
						.of(l)
						.filter(|&e| first[l] == *r && self.places.slot(e).is_some());
					for e in here.chain(e.iter().copied()) {
						t[e as usize % self.per] = all[e as usize];
					}
				}
				Some(b)
			}
		};
		self.stage = Some(Stage {
			rounds: pass,
			first,
			tables,
			sets,
			ups,
			ahead,
		});
		Ok(())
	}

	/// The experts of layer `l` that are in RAM only.
	fn missing(&self, l: usize) -> Vec<u32> {
		let here = |e: &u32| self.places.slot(*e).is_none();
		self.of(l).filter(here).collect()
	}

	/// Whether the missing experts of each of the first `layers` layers find room
	/// in a set of `each` slots.
	pub fn fits(&self, layers: usize, each: usize) -> bool {
		(0..layers).all(|l| self.missing(l).len() <= each)
	}

	/// The rounds of layer `l` since [`Experts::stage`], counted over all layers.
	pub fn rounds(&self, l: usize) -> std::ops::Range<usize> {
		self.stage
			.as_ref()
			.map_or(l..l + 1, |s| s.first[l]..s.first[l + 1])
	}

	/// The address of round `r`'s table, of the experts of its layer `l` only.
	pub fn round(&self, l: usize, r: usize) -> u64 {
		match self.stage.as_ref().and_then(|s| s.tables) {
			Some(t) if self.rounds(l).len() > 1 => t.addr + (r * self.per * 8) as u64,
			_ => self.table.addr + (l * self.per * 8) as u64,
		}
	}

	/// Per round the copies [`Experts::stage`] arranged; none if the kernels
	/// make them.
	pub fn uploads(&self) -> &[Job] {
		self.stage.as_ref().map_or(&[], |s| &s.ups)
	}

	/// The table of the addresses the kernels are to copy experts from.
	pub fn from(&self) -> Buf {
		self.from
	}

	/// End what [`Experts::stage`] began. The slots keep what passed through
	/// them last, if it is `there`, which also learns whether it was uploaded
	/// ahead. No submitted work may use the table or the slots.
	pub fn unstage(&mut self, there: impl Fn(u32, bool) -> bool) {
		let Some(st) = self.stage.take() else {
			return;
		};
		let from = self.from.slice::<u64>(self.places.experts());
		if let Some(b) = st.tables {
			self.card.free(b);
		}
		let last = st.rounds.len().saturating_sub(st.sets);
		for (l, p) in st.rounds.iter().enumerate() {
			for (i, &(e, s)) in p.iter().enumerate() {
				from[e as usize] = 0;
				if l >= last && there(e, i < st.ahead) {
					self.places.settle(e, s);
					self.point(e, self.vram(s));
				} else {
					self.point(e, self.ram(e));
				}
			}
		}
	}

	/// Whether slots are open for the experts the next calls miss.
	pub fn is_open(&self) -> bool {
		!self.open.is_empty()
	}

	/// Empty the slots `least`, and offer all that are empty, up to [`LAND`], to the
	/// experts that the calls up to the next [`Experts::end`] read from RAM. No
	/// submitted work may read the table.
	pub fn open(&mut self, least: &[u32]) -> Result<(), String> {
		self.end()?;
		for &s in least {
			if let Some(e) = self.places.evict(s) {
				self.point(e, self.ram(e));
			}
		}
		self.open = (0..self.places.slots() as u32)
			.filter(|&s| self.places.owner(s).is_none())
			.take(LAND)
			.collect();
		let at = &mut self.land.slice::<u64>(1 + LAND)[1..];
		for (at, &s) in at.iter_mut().zip(&self.open) {
			*at = self.vram(s);
		}
		self.land
			.slice::<u32>(2)
			.copy_from_slice(&[0, self.open.len() as u32]);
		Ok(())
	}

	/// The experts that got the slots of [`Experts::open`] are there now; how many.
	fn close(&mut self) -> usize {
		let open = std::mem::take(&mut self.open);
		if open.is_empty() {
			return 0;
		}
		let asked = self.land.slice::<u32>(2)[0] as usize;
		self.land.slice::<u32>(2)[1] = 0;
		let got = asked.min(open.len());
		for (&s, e) in open.iter().zip(&mut self.landed.slice::<u32>(LAND)[..got]) {
			let e = std::mem::replace(e, NOBODY);
			if e != NOBODY {
				self.places.settle(e, s);
				self.point(e, self.vram(s));
			}
		}
		if asked > got {
			// (those that got none may ask again)
			let claim = self.claim.slice::<u32>(self.places.experts());
			for (e, c) in (0..).zip(claim) {
				*c = self.places.slot(e).is_none() as u32;
			}
		}
		got
	}

	/// Start to give each expert of `moves`, none of them in VRAM, the slot
	/// named with it. An exchange under way is ended first.
	pub fn begin(&mut self, moves: &[(u32, u32)]) -> Result<(), String> {
		self.end()?;
		if moves.is_empty() {
			return Ok(());
		}
		if let Some(e) = self.places.refuse(moves) {
			return Err(format!("exchange of experts: {e}"));
		}
		let job = self.copy(moves)?;
		for &(_, s) in moves {
			if let Some(old) = self.places.evict(s) {
				self.point(old, self.ram(old));
			}
		}
		job.submit()?;
		self.moving = Some(Moving {
			job,
			moves: moves.to_vec(),
		});
		Ok(())
	}

	/// Use what the calls since [`Experts::open`] kept, and what
	/// [`Experts::begin`] copied, which this waits for; how many experts the calls
	/// kept.
	pub fn end(&mut self) -> Result<usize, String> {
		let kept = self.close();
		let Some(m) = self.moving.take() else {
			return Ok(kept);
		};
		m.job.wait()?;
		for &(e, s) in &m.moves {
			self.places.settle(e, s);
			self.point(e, self.vram(s));
		}
		Ok(kept)
	}
}

impl Drop for Experts {
	fn drop(&mut self) {
		// (an error means that nothing is freed any more)
		let _ = self.end();
		self.card.free(self.table);
		for b in [self.from, self.claim, self.land, self.landed] {
			self.card.free(b);
		}
		for l in self.layers.iter().flatten() {
			self.card.free(l.buf);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use offload::card::Disp;

	const SIZE: usize = 4096;
	const PER: usize = 200;
	const N: usize = 2 * PER;

	/// Every expert as the card reads it through the table: its checksum.
	fn sums(x: &Experts) -> Vec<u32> {
		sums_by(x, x.table())
	}

	fn sums_by(x: &Experts, table: Buf) -> Vec<u32> {
		let c = &x.card;
		let pipe = c
			.pipe(include_bytes!("../examples/q4load/sum.spv"), &[])
			.unwrap();
		let out = c.buf(N as u64 * 4, Mem::HostCached).unwrap();
		let d = [Disp {
			pipe: &pipe,
			bufs: vec![table, out],
			push: vec![0, SIZE as u32 / 16],
			grid: [N as u32, 1, 1],
			args: None,
		}];
		c.record(&d, 1, false).unwrap().run().unwrap();
		let v = out.slice::<u32>(N).to_vec();
		c.free(out);
		c.drop_pipe(pipe);
		v
	}

	#[test]
	fn the_card_finds_every_expert_wherever_it_is() {
		let card = match Card::new(None) {
			Ok(c) => c,
			Err(e) => {
				eprintln!("skipped: {e}");
				return;
			}
		};
		let slots = Slots::new(&card, SIZE, 300, 0);
		assert_eq!((slots.count, slots.bufs.len()), (300, 2));
		// the last experts first
		let ranked: Vec<u32> = (0..N as u32).rev().collect();
		let mut x = Experts::new(&card, slots, Places::new(&ranked, 300), &ranked, 2).unwrap();
		// word i of expert e is (e << 16 | i), so the checksum is known
		let want: Vec<u32> = (0..N as u32)
			.map(|e| {
				(0..SIZE as u32 / 4).fold(0u32, |s, i| {
					s.wrapping_add((e << 16 | i).wrapping_mul(2 * i + 1))
				})
			})
			.collect();
		let mut jobs = Vec::new();
		for l in [1, 0] {
			let mut p = Pages::new(PER * SIZE).unwrap();
			for (i, w) in p.bytes_mut().chunks_exact_mut(4).enumerate() {
				let (e, i) = (l * PER + i / (SIZE / 4), i % (SIZE / 4));
				w.copy_from_slice(&((e << 16 | i) as u32).to_le_bytes());
			}
			jobs.push((l, x.add(l, p).unwrap()));
		}
		assert_eq!(sums(&x), want, "from RAM");
		for (l, j) in jobs {
			j.run().unwrap();
			x.arrived(l);
		}
		assert_eq!(x.table.slice::<u64>(N)[399], x.vram(0));
		assert_eq!(x.table.slice::<u64>(N)[5], x.ram(5));
		assert_eq!(sums(&x), want, "loaded");
		// 399 and 100 lose slots 0 and 299, one in each chunk
		x.begin(&[(7, 0), (8, 299)]).unwrap();
		assert_eq!(x.table.slice::<u64>(N)[399], x.ram(399));
		assert_eq!(sums(&x), want, "exchange under way");
		assert!(x.begin(&[(8, 1)]).is_err(), "8 has a slot since");
		assert_eq!(x.places().slot(7), Some(0));
		assert_eq!(x.places().slot(100), None);
		assert_eq!(sums(&x), want, "exchange done");
		// two sets of 40 slots: layer 0 misses 138 experts, layer 1 the 42 and 37
		// others, so they take several rounds
		let slots: Vec<u32> = (0..80).collect();
		assert!(!x.fits(2, 40) && x.fits(2, 200));
		x.stage(&slots, 2, 2, usize::MAX, |_| 0.0).unwrap();
		let gone = |l| x.missing(l).len();
		assert_eq!(x.rounds(0), 0..gone(0).div_ceil(40));
		assert_eq!(x.rounds(1).len(), gone(1).div_ceil(40));
		assert!(x.rounds(0).len() > 1 && x.rounds(1).len() > 1);
		assert_eq!(x.uploads().len(), x.rounds(1).end);
		let tables = x.stage.as_ref().unwrap().tables.unwrap();
		for l in 0..2 {
			let mut had = [0; PER];
			for r in x.rounds(l) {
				x.uploads()[r].run().unwrap();
				let at = tables.slice::<u64>(x.rounds(1).end * PER)[r * PER..][..PER].to_vec();
				assert_eq!(x.round(l, r), tables.addr + (r * PER * 8) as u64);
				// what is not this round's: any address will do
				let t = x.card.buf(N as u64 * 8, Mem::Bar).unwrap();
				let all = t.slice::<u64>(N);
				all.fill(x.ram(0));
				for (e, &a) in at.iter().enumerate().filter(|a| *a.1 != 0) {
					all[l * PER + e] = a;
					had[e] += 1;
				}
				let got = sums_by(&x, t);
				for e in (0..PER).filter(|&e| at[e] != 0) {
					assert_eq!(got[l * PER + e], want[l * PER + e], "{l} {r} {e}");
				}
				x.card.free(t);
			}
			assert_eq!(had, [1; PER], "each expert once");
		}
		assert_eq!(x.places().slot(7), None);
		x.unstage(|_, up| up);
		assert_eq!(sums(&x), want, "passed through");
		// too few slots for copies: rounds that read in place
		x.stage(&slots[..10], 2, 2, usize::MAX, |_| 0.0).unwrap();
		assert_eq!(x.rounds(0).len(), x.missing(0).len().div_ceil(IN_PLACE));
		assert_eq!(sums(&x), want, "in place");
		x.unstage(|_, _| false);
		// the last 300 have slots again, 100 the first one
		for e in 0..N as u32 {
			if let Some(s) = x.places().slot(e) {
				x.places.evict(s);
				x.point(e, x.ram(e));
			}
		}
		let first: Vec<(u32, u32)> = (0..300)
			.map(|s| match s {
				0 => (100, 0),
				299 => (399, 299),
				s => (399 - s, s),
			})
			.collect();
		x.begin(&first).unwrap();
		x.end().unwrap();
		let slots: Vec<u32> = (0..10).collect();
		// two of each layer uploaded, the kernels copy the others
		x.stage(&slots, 2, 2, 2, |_| 0.0).unwrap();
		for u in x.uploads() {
			u.run().unwrap();
		}
		let (from, at) = (x.from.slice::<u64>(N), x.table.slice::<u64>(N));
		assert_eq!((from[100], from[99], at[99]), (0, 0, x.vram(1)));
		assert_eq!((from[98], at[98]), (x.ram(98), x.vram(2)));
		x.unstage(|_, up| up);
		assert_eq!((x.places().slot(99), x.places().slot(98)), (Some(1), None));
		x.stage(&slots, 1, 2, usize::MAX, |_| 0.0).unwrap();
		let (from, at) = (x.from.slice::<u64>(N), x.table.slice::<u64>(N));
		assert!(x.uploads().is_empty());
		assert_eq!((from[100], at[100]), (x.ram(100), x.vram(0)));
		// (nobody copied anything)
		x.unstage(|_, _| false);
		assert_eq!(x.from.slice::<u64>(N), [0; N]);
		assert_eq!(sums(&x), want, "nothing was there");
		// the card asks for slots only for experts that are in RAM
		let marks = |x: &Experts| {
			let c = x.claim.slice::<u32>(N).to_vec();
			(0..N as u32).all(|e| c[e as usize] == x.places().slot(e).is_none() as u32)
		};
		x.stage(&slots, 2, 2, usize::MAX, |_| 0.0).unwrap();
		x.unstage(|_, _| false);
		x.stage(&slots, 1, 2, 0, |_| 0.0).unwrap();
		x.unstage(|_, _| true);
		x.begin(&[]).unwrap();
		assert!(marks(&x), "after a prefill");
		// what a call does with three slots and four missing experts, 1 of them of
		// layer 1
		let gone: Vec<u32> = (0..N as u32)
			.filter(|&e| x.places().slot(e).is_none())
			.take(3)
			.collect();
		let empty = (0..300).filter(|&s| x.places().owner(s).is_none()).count();
		let least: Vec<u32> = (0..300)
			.filter(|&s| x.places().owner(s).is_some())
			.take(3usize.saturating_sub(empty))
			.collect();
		x.open(&least).unwrap();
		let many = x.open.len();
		assert!(many >= 3 && x.is_open() && marks(&x));
		x.land.slice::<u32>(2)[0] = many as u32 + 1;
		for (k, &e) in gone.iter().enumerate() {
			x.claim.slice::<u32>(N)[e as usize] = 2;
			x.landed.slice::<u32>(LAND)[k] = e;
			let (from, to) = (x.home(e), x.slots.at(x.open[k]));
			let r = vec![(from.1, to.1, SIZE as u64)];
			x.card.run_copy(&[(x.layer(from.0).buf, to.0, r)]).unwrap();
		}
		let to: Vec<u32> = x.open[..3].to_vec();
		x.end().unwrap();
		assert!(!x.is_open() && marks(&x));
		for (e, s) in gone.iter().zip(to) {
			assert_eq!(x.places().slot(*e), Some(s));
		}
		assert_eq!(sums(&x), want, "kept by a call");
		x.places.evict(x.places().slot(8).unwrap_or(0));
		x.give_back();
		assert_eq!((x.places().slots(), x.places().slot(8)), (CHUNK, None));
		assert_eq!(sums(&x), want, "slots given back");
		assert_eq!(x.grow(0).unwrap(), (CHUNK, N));
		assert_eq!(x.grow(0).unwrap(), (N, N), "all have a slot");
		let s = CHUNK as u32;
		assert_eq!(x.places().owner(s), None);
		x.begin(&[(8, s)]).unwrap();
		x.end().unwrap();
		assert_eq!(x.places().slot(8), Some(s));
		assert_eq!(sums(&x), want, "more slots");
		let before = card.vram();
		drop(x);
		assert!(card.vram().used <= before.used);
	}
}
