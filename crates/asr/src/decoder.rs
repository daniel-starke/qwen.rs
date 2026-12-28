//! The decoder on the card: the next tokens of all pieces that are being written down, one a call and piece, and
//! their prompts.
//!
//! 8 layers of attention over the text so far, attention over what is heard, and a SwiGLU. A piece has a slot with
//! the keys and values of both (`slots.glsl`). Weights and activations are int8. What a row of a call comes to does not
//! depend on the other rows nor on their number: its products are exact within a block, the blocks' sums have a fixed
//! order, and its attention is its own.
//!
//! A call takes its tokens from the one before it on the card, so the next one is sent before the host has read the last.

use std::collections::{HashMap, VecDeque};

use ocr::card::{push, Pool, Then};
use ocr::steps::{self, Steps};
use ocr::weights::InVram;
use offload::card::{Buf, Card, Disp, Job, Mem};
use quant::ltime::span;

use crate::card::{few8, turns, Kernel, Kernels, Rows8};
use crate::config::*;
use crate::encoder::HEARD;

/// Pieces at the same time, and rows of a call at most: all of them with a token each, or fewer with their prompts.
pub const SLOTS: usize = 192;
pub const ROWS: usize = 256;
/// Bytes of a slot: of what is heard, in int8 with a scale a row, and of the text.
const SOUND: usize = LAYERS * 2 * HQ * HEARD * (DA + 4);
const OWN: usize = LAYERS * 2 * HKV * LONGEST * DA * 2;
/// Rows of the matrix of queries, keys and values.
const QKV: usize = (HQ + 2 * HKV) * DA;

/// A row of a call as `slots.glsl` has it.
pub type Row = [u32; 4];
/// A row's token is the best one of the row of the last call that the other bits tell.
pub const LAST: u32 = 1 << 31;

/// What the host writes for a call and reads of it. There are two, so that a call can wait on the card while the host
/// reads the one before.
struct Side {
	info: Buf,
	/// the best tokens, as `pick.glsl` writes them
	best: Buf,
	/// `[ROWS][HEARD]`: how much each row looked at what is heard, by the head `SEEN_BY`
	seen: Buf,
}

pub struct Decoder {
	card: Card,
	/// by the side, and the number of rows, a multiple of 16
	jobs: HashMap<(usize, usize), Job>,
	/// the calls that were sent and not taken, the first one first, and the side of the next one
	sent: VecDeque<(usize, usize)>,
	next: usize,
	/// the side of the call that was taken last
	taken: usize,
	/// with `QWEN_CARD_SHARES`: the seconds of a call's steps by name, and the calls
	shares: Option<(HashMap<&'static str, f64>, usize)>,
	names: Vec<&'static str>,
	/// calls, their rows, and the seconds of the card
	ran: [f64; 3],
	sides: [Side; 2],
	turns: Buf,
	/// the keys and values of what is heard and of the texts, by slot
	pub sound: u64,
	own: u64,
	pub slots: usize,
	x: u64,
	/// a product's activations in int8, with a scale for each 128 elements or, of the SwiGLU's, 32
	h: Rows8,
	big: u64,
	glu: Rows8,
	y: u64,
	/// the queries to the texts
	q: u64,
	logits: u64,
	pool: Pool,
}

impl Decoder {
	/// Bytes of VRAM that it takes besides the weights, rounded up, and those of a slot.
	pub const FIXED: u64 = 48 << 20;
	pub const SLOT: u64 = (SOUND + OWN) as u64;

	pub fn new(card: &Card, slots: usize) -> Result<Decoder, String> {
		let mut pool = Pool::new(card);
		let [logits, x, h, hs, big, glu, gs, y, q] = pool.areas([
			ROWS * VOCAB * 4,
			ROWS * W * 4,
			ROWS * W,
			ROWS * W / 128 * 4,
			ROWS * QKV * 2,
			ROWS * FF,
			ROWS * FF / 32 * 4,
			ROWS * W * 4,
			ROWS * HQ * DA * 2,
		])?;
		let t = pool.get(LONGEST * DA * 4, Mem::Bar)?;
		turns(DA / 2, t.slice(LONGEST * DA));
		let mut side = || {
			Ok::<_, String>(Side {
				info: pool.get(ROWS * 16, Mem::Bar)?,
				best: pool.get(ROWS * 8, Mem::HostCached)?,
				seen: pool.get(ROWS * HEARD * 4, Mem::HostCached)?,
			})
		};
		let sides = [side()?, side()?];
		Ok(Decoder {
			card: card.clone(),
			jobs: HashMap::new(),
			sent: VecDeque::new(),
			next: 0,
			taken: 0,
			sides,
			shares: steps::marks().then(Default::default),
			names: Vec::new(),
			ran: [0.0; 3],
			turns: t,
			sound: pool.get(slots * SOUND, Mem::Vram)?.addr,
			own: pool.get(slots * OWN, Mem::Vram)?.addr,
			slots,
			x,
			h: [h, hs],
			big,
			glu: [glu, gs],
			y,
			q,
			logits,
			pool,
		})
	}

	/// Feed `rows` (slot, place in the text, rows of its piece, token or [`LAST`] and a row): the best token behind
	/// each. Rows of a slot stand in the order of their places.
	pub fn step(&mut self, k: &Kernels, v: &InVram, rows: &[Row]) -> Result<Vec<u32>, String> {
		self.send(k, v, rows)?;
		self.take()
	}

	/// [`Decoder::step`] without waiting. One other call at most may still be on its way.
	pub fn send(&mut self, k: &Kernels, v: &InVram, rows: &[Row]) -> Result<(), String> {
		let ok = |r: &Row| {
			let [slot, at, heard, token] = r.map(|v| v as usize);
			let known = token < VOCAB || r[3] & LAST != 0 && (r[3] & !LAST) < ROWS as u32;
			slot < self.slots && at < LONGEST && (1..=HEARD).contains(&heard) && known
		};
		if rows.is_empty() || rows.len() > ROWS || !rows.iter().all(ok) || self.sent.len() > 1 {
			return Err(format!("a call of {} rows", rows.len()));
		}
		let at = (self.next, rows.len().next_multiple_of(16));
		let info = self.sides[at.0].info.slice::<Row>(ROWS);
		info[..at.1].fill([0; 4]);
		info[..rows.len()].copy_from_slice(rows);
		if !self.jobs.contains_key(&at) {
			let steps = self.steps(k, v, at)?;
			let all: Vec<&[Disp]> = steps.iter().map(|s| &s.1[..]).collect();
			let job = self.card.record_chain(&all, 1, self.shares.is_some())?;
			self.names = steps.iter().map(|s| s.0).collect();
			self.jobs.insert(at, job);
		}
		self.jobs[&at].submit()?;
		self.sent.push_back(at);
		self.next = 1 - self.next;
		Ok(())
	}

	/// The best token behind each row of the first call that was sent and not taken, and behind those that fill it up.
	pub fn take(&mut self) -> Result<Vec<u32>, String> {
		let at = self.sent.pop_front().ok_or("no call was sent")?;
		let job = &self.jobs[&at];
		let seconds = job.wait()?;
		self.ran = [
			self.ran[0] + 1.0,
			self.ran[1] + at.1 as f64,
			self.ran[2] + seconds,
		];
		if let Some((all, calls)) = &mut self.shares {
			for (n, t) in self.names.iter().zip(job.marks()?) {
				*all.entry(n).or_default() += t;
			}
			*calls += 1;
		}
		self.taken = at.0;
		let best = self.sides[at.0].best.slice::<[u32; 2]>(ROWS);
		Ok(best[..at.1].iter().map(|b| b[0]).collect())
	}

	/// Whether there are calls that were sent and not taken.
	pub fn is_busy(&self) -> bool {
		!self.sent.is_empty()
	}

	/// Wait until the card has done with all calls.
	pub fn settle(&mut self) {
		while let Some(at) = self.sent.pop_front() {
			// (an error is one of the card's, which ends its jobs)
			let _ = self.jobs[&at].wait();
		}
	}

	/// How much row `row` of the call that was taken last looked at each row of what is heard: weights that add up to 1.
	pub fn seen(&self, row: usize) -> &[f32] {
		&self.sides[self.taken].seen.slice::<f32>(ROWS * HEARD)[row * HEARD..][..HEARD]
	}

	/// The steps of a call of `n` rows on a side.
	fn steps<'a>(
		&self,
		k: &'a Kernels,
		v: &InVram,
		(side, n): (usize, usize),
	) -> Result<Steps<'a>, String> {
		let (own, last) = (&self.sides[side], &self.sides[1 - side]);
		let (info, turns) = (own.info.addr, self.turns.addr);
		let (x, h, big, glu, y, q) = (self.x, self.h, self.big, self.glu, self.y, self.q);
		let few = |name: &str, shape: [usize; 2], then: Then, x: Rows8, y: u64| {
			Ok::<_, String>(vec![few8(k, v, name, shape, then, (x, [y, 0]), n)?])
		};
		// a part's result `y` to the residual, and that through the next part's norm
		let norm = |add: bool, name: &str| {
			let a = [y, x, v.at(name, &[W])?, h[0], h[1]];
			let d = k.disp(Kernel::NormW8(add), push(&a, &[]), [1, n, 1]);
			Ok::<_, String>(("norm", vec![d]))
		};
		let a = [v.at("table", &[VOCAB, W])?, info, x, last.best.addr];
		let mut s: Steps = vec![
			(
				"embed",
				vec![k.disp(Kernel::Embed, push(&a, &[]), [1, n, 1])],
			),
			norm(false, "layers.0.norm1")?,
		];
		for l in 0..LAYERS {
			let name = |s: &str| format!("layers.{l}.{s}");
			s.push(("qkv", few(&name("qkv"), [QKV, W], Then::F16, h, big)?));
			let turned = v.at(&name("turned"), &[2, DA])?;
			let p = push(&[big, turned, info, turns, q, self.own], &[l]);
			s.push(("heads", vec![k.disp(Kernel::Heads, p, [2, n, 1])]));
			let p = push(&[q, info, self.own, h[0], h[1]], &[l]);
			s.push(("attention", vec![k.disp(Kernel::Look, p, [HQ, n, 1])]));
			s.push(("out", few(&name("out"), [W, HQ * DA], Then::F32, h, y)?));
			s.push(norm(true, &name("norm2"))?);
			let shape = [HQ * DA, W];
			s.push(("sound q", few(&name("sound.q"), shape, Then::F16, h, big)?));
			let turned = v.at(&name("sound.turned"), &[2, DA])?;
			let told = Kernel::Hear(l == SEEN_BY[0]);
			let p = push(
				&[big, turned, info, self.sound, h[0], h[1], own.seen.addr],
				&[l],
			);
			s.push(("sound", vec![k.disp(told, p, [HQ, n, 1])]));
			let shape = [W, HQ * DA];
			s.push(("out", few(&name("sound.out"), shape, Then::F32, h, y)?));
			s.push(norm(true, &name("norm3"))?);
			s.push((
				"gate, up",
				vec![few8(
					k,
					v,
					&name("gu"),
					[2 * FF, W],
					Then::Glu,
					(h, glu),
					n,
				)?],
			));
			s.push(("down", few(&name("down"), [W, FF], Then::F32, glu, y)?));
			let next = match l + 1 < LAYERS {
				true => format!("layers.{}.norm1", l + 1),
				false => "norm".into(),
			};
			s.push(norm(true, &next)?);
		}
		s.push(("head", few("head", [VOCAB, W], Then::F32, h, self.logits)?));
		let a = [self.logits, own.best.addr];
		s.push(("pick", vec![k.disp(Kernel::Pick, push(&a, &[]), [1, n, 1])]));
		Ok(s)
	}

	/// For checks: the logits of the first `n` rows of the last call.
	pub fn logits(&self, n: usize) -> Result<Vec<f32>, String> {
		let _s = span(|| "asr: logits".into());
		let mut p = Pool::new(&self.card);
		let to = p.get(n * VOCAB * 4, Mem::HostCached)?;
		let from = self.pool.at(self.logits).ok_or("no areas")?;
		self.card.run_copy(&[(from, to, vec![(0, 0, to.size)])])?;
		Ok(to.slice::<f32>(n * VOCAB).to_vec())
	}
}

impl Drop for Decoder {
	fn drop(&mut self) {
		self.settle();
		let [calls, rows, seconds] = self.ran;
		if quant::ltime::on() && calls > 0.0 {
			eprintln!(
				"[load] asr: {calls} calls of the decoder, {:.1} rows, {:.3} ms",
				rows / calls,
				1e3 * seconds / calls
			);
		}
		if let Some((all, calls)) = self.shares.take().filter(|s| s.1 > 0) {
			eprintln!("  [asr] a call of the decoder, of {calls}:");
			let each = all.into_iter().map(|(n, t)| (n, t / calls as f64));
			steps::report("asr", each);
		}
	}
}
