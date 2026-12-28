//! Tokens that the card draws by itself (`pl_pick.glsl`): a run of calls of one position, each with the
//! token that the one before it drew, without the host between them.

use super::*;
use crate::session::Pick;

/// Calls of a job, and jobs of a run: the desktop gets its turn between two jobs.
const CALLS: usize = 16;
const JOBS: usize = 2;
/// Tokens of a run, the last one of which is not fed.
pub(super) const RUN: usize = CALLS * JOBS;
/// The last tokens that a penalty may count.
const WINDOW: usize = 128;
/// Where the kernel finds the random numbers and the text's last tokens.
const DRAWS: usize = 2;
const SAID: usize = DRAWS + RUN;

/// What a run needs beside the layers.
pub(super) struct Own {
	how: Pick,
	pipe: Pipe,
	/// the tokens' embeddings, `[how.tokens][w]` f16
	emb: Buf,
	/// the kernel's state, mapped
	io: Buf,
	/// the tokens drawn, host memory
	to: Buf,
}

impl Own {
	fn new(e: &Engine, how: &Pick) -> Result<Own, String> {
		let card = &e.files.card;
		let rows = e.emb.rows(&how.tokens);
		let rows = rows.ok_or("no table of embeddings for the card")?;
		// (their VRAM is none that others wait for)
		if card.vram().left(vram::reserve(RESERVE)) < rows.len() as u64 {
			return Err("no room for the embeddings".into());
		}
		let per = e.tokens.len().div_ceil(4096) as u32;
		Ok(Own {
			how: how.clone(),
			pipe: e.layers.pick_pipe(per)?,
			emb: card.upload(rows)?,
			io: card.buf(((SAID + WINDOW + RUN) * 4) as u64, Mem::Bar)?,
			to: card.buf((RUN * 4) as u64, Mem::HostCached)?,
		})
	}

	pub fn free(self, card: &Card) {
		card.drop_pipe(self.pipe);
		for b in [self.emb, self.io, self.to] {
			card.free(b);
		}
	}

	/// The kernel's constants.
	fn push(&self, l: &Layers, tokens: &Range<usize>) -> Vec<u32> {
		let a = [self.io, self.to, self.emb].map(|b| b.addr);
		let h = &self.how;
		let n = [
			tokens.start,
			h.tokens.start,
			h.tokens.end,
			h.stops[0] as usize,
			h.stops[1] as usize,
			SAID,
			h.window,
			h.top_k,
		];
		let f = [h.temperature, h.top_p, h.penalty].map(f32::to_bits);
		let n: Vec<u32> = n.into_iter().map(|n| n as u32).chain(f).collect();
		l.pick_push(a, &n)
	}
}

impl Engine {
	/// Tokens that a run writes now, 0 if there can be none.
	pub(super) fn ahead_of(&self) -> usize {
		let room = self.pos + RUN <= self.ctx.min(self.layers.near());
		// (the kernel takes the logits and the embeddings as they are, which Muse-Glimmer does not)
		let plain =
			self.drafts.is_none() && self.layers.images.is_empty() && self.files.d.window.is_none();
		match room && plain && !self.no_run {
			true => RUN,
			false => 0,
		}
	}

	/// [`Core::write`]
	pub(super) fn write_on(
		&mut self,
		next: u32,
		said: &[u32],
		draws: &[f32],
		how: &Pick,
	) -> Result<Vec<u32>, String> {
		self.check(&[next])?;
		let fits = how.window <= WINDOW
			&& (1..=128).contains(&how.top_k)
			&& self.tokens.start <= how.tokens.start
			&& how.tokens.end <= self.tokens.end
			&& how
				.stops
				.iter()
				.all(|&s| self.tokens.contains(&(s as usize)));
		if draws.len() != RUN || !fits {
			return Err("no run of tokens on the card".into());
		}
		self.spec.back.tried = None;
		self.settle()?;
		self.fit()?;
		let pos = self.pos;
		let card = self.files.card.clone();
		if self.own.as_ref().is_some_and(|o| o.how != *how) {
			self.jobs.remove(&Key::Run);
			self.own.take().into_iter().for_each(|o| o.free(&card));
		}
		if self.own.is_none() {
			self.own = Own::new(self, how).ok();
			self.no_run = self.own.is_none();
		}
		if self.ahead_of() == 0 {
			return Ok(Vec::new());
		}
		self.reach(pos, RUN)?;
		let jobs = match self.jobs.remove(&Key::Run) {
			Some(j) => j,
			None => self.run_jobs()?,
		};
		self.layers.set_pos(0, pos, RUN)?;
		self.saved.touch(pos, RUN);
		let to = self.layers.tokens.slice(self.files.d.w * 2);
		self.emb.write(std::iter::once(next), pos, to);
		let own = self.own.as_ref().expect("just made");
		let io = own.io.slice::<u32>(SAID + WINDOW);
		let said = &said[said.len() - said.len().min(how.window)..];
		io[..DRAWS].copy_from_slice(&[0, said.len() as u32]);
		for (to, v) in io[DRAWS..].iter_mut().zip(draws) {
			*to = v.to_bits();
		}
		io[SAID..][..said.len()].copy_from_slice(said);
		let done = self.run(&jobs);
		self.jobs.insert(Key::Run, jobs);
		done?;
		self.pos += RUN;
		self.stats.positions += RUN;
		self.spec.back = Back::default();
		let own = self.own.as_ref().expect("just made");
		Ok(own.to.slice::<u32>(RUN).to_vec())
	}

	fn run_jobs(&self) -> Result<Jobs, String> {
		let l = &self.layers;
		let own = self.own.as_ref().ok_or("no run")?;
		let c = Call {
			n: 1,
			slot: 0,
			undo: false,
			ahead: false,
			fork: 0,
		};
		let mut s: Steps = Vec::new();
		for i in 0..l.dm.nl {
			s.extend(l.enter(i, 1));
			s.extend(l.layer(i, c));
		}
		s.extend(l.logits(0, 1, self.logits.addr, &self.tokens));
		// (the host does not want them)
		s.pop();
		let pick = own.push(l, &self.tokens);
		s.push(("pick", vec![l.pick(&own.pipe, pick)]));
		let s = l.fused(s);
		let mut jobs = Jobs::one(self.record(&l.embed(1), 1, true)?);
		for _ in 0..JOBS {
			jobs.steps.push((self.record(&s, CALLS, true)?, None));
		}
		Ok(jobs)
	}
}
