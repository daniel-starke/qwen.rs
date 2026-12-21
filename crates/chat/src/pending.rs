//! What calls that can be taken back in part leave for the next one, the same
//! for every engine with an MTP layer.
//!
//! A call that drafts are verified with is [`Tried`] until the engine is told
//! how many of its positions stay. The MTP layer reads the streams a call
//! leaves and the token after each position, so its keys and values are one
//! position behind the model's ([`Pend`]) until the next token is known. The
//! engines supply what differs between them through [`Undoable`]'s hooks.

/// Positions whose streams the MTP layer has not had.
#[derive(Debug, Clone)]
pub(crate) struct Pend {
	/// the first one's row of the streams
	pub row: usize,
	pub n: usize,
	/// the first one's position
	pub pos: usize,
	/// the tokens after all but the last one
	pub next: Vec<u32>,
	/// the MTP layer has had them with a token that may not be the one that comes
	pub fed: bool,
}

/// A call that may be taken back in part: its tokens, its first position and
/// the engine's own state `S` from before it.
pub(crate) struct Tried<S> {
	pub ids: Vec<u32>,
	pub pos: usize,
	pub state: S,
}

/// What an engine keeps of both.
pub(crate) struct Back<S> {
	pub pend: Option<Pend>,
	pub tried: Option<Tried<S>>,
}

impl<S> Default for Back<S> {
	fn default() -> Back<S> {
		Back {
			pend: None,
			tried: None,
		}
	}
}

/// An engine whose calls can be taken back in part. The provided methods are
/// the walk; the engine supplies the rest.
pub(crate) trait Undoable {
	/// What the engine restores besides the position when a call is taken back.
	type State;

	fn back(&mut self) -> &mut Back<Self::State>;

	/// Whether an MTP layer reads the streams of each call.
	fn has_mtp(&self) -> bool;

	/// The embeddings of `ids`, from position `pos` on, to where the MTP layer
	/// reads the tokens after its positions.
	fn embed_next(&self, ids: impl Iterator<Item = u32>, pos: usize);

	/// The MTP layer's keys and values of `n` positions from `pos` on, whose
	/// streams are there from row `row` on, after [`Undoable::embed_next`].
	fn run_keys(&mut self, row: usize, pos: usize, n: usize) -> Result<(), String>;

	/// Take back all but the first `n` positions of the last call on the card.
	fn run_undo(&mut self, n: usize) -> Result<(), String>;

	/// The host's side of keeping the first `n` positions of `t`.
	fn kept(&mut self, t: Tried<Self::State>, n: usize);

	/// The last call fed `ids` from `pos` on, with `state` from before it.
	fn tried(&mut self, ids: &[u32], pos: usize, state: Self::State) {
		self.back().tried = Some(Tried {
			ids: ids.to_vec(),
			pos,
			state,
		});
	}

	/// Keep the first `n` positions of the last tried call; all of them if
	/// there is none or `n` covers it.
	fn keep(&mut self, n: usize) -> Result<(), String> {
		let Some(t) = self.back().tried.take().filter(|t| n < t.ids.len()) else {
			return Ok(());
		};
		if n == 0 {
			return Err("a call cannot be taken back as a whole".into());
		}
		self.run_undo(n)?;
		let (pos, next) = (t.pos, t.ids[1..n].to_vec());
		self.kept(t, n);
		self.left(0, n, pos, &next);
		Ok(())
	}

	/// The streams of `n` positions from `pos` on are there from row `row` on,
	/// and the tokens after all but the last one are `next`.
	fn left(&mut self, row: usize, n: usize, pos: usize, next: &[u32]) {
		let pend = self.has_mtp().then(|| Pend {
			row,
			n,
			pos,
			next: next.to_vec(),
			fed: false,
		});
		self.back().pend = pend;
	}

	/// The keys and values of all pending positions, of which the last one is
	/// followed by `next`. To be called before anything else writes the streams.
	fn catch_up(&mut self, next: u32) -> Result<(), String> {
		match self.back().pend.take().filter(|p| !p.fed) {
			Some(p) => self.keys(&p, p.n, Some(next)),
			None => Ok(()),
		}
	}

	/// The same for the first `n` of `p`.
	fn keys(&mut self, p: &Pend, n: usize, next: Option<u32>) -> Result<(), String> {
		if n == 0 {
			return Ok(());
		}
		self.embed_next(p.next.iter().copied().chain(next), p.pos + 1);
		self.run_keys(p.row, p.pos, n)
	}

	/// For a snapshot: only the last position is pending. Its row.
	fn one_pending(&mut self) -> Result<usize, String> {
		let Some(p) = self.back().pend.take() else {
			return Ok(0);
		};
		let before = p.n - 1;
		if !p.fed {
			self.keys(&p, before, None)?;
		}
		let row = p.row + before;
		self.back().pend = Some(Pend {
			row,
			n: 1,
			pos: p.pos + before,
			next: Vec::new(),
			fed: p.fed,
		});
		Ok(row)
	}
}
