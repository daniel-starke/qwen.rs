//! The MTP layer, which drafts: from the model's streams after its last layer at
//! a position and the token after it, the token after that.
//!
//! It is an attention layer like the others, behind a fusion of its two inputs,
//! with a final mixer of its own before the shared output head. Its row for a
//! position has that position's number, so it stays one row behind the
//! model until the next token is known. [`Layers::draft`] computes rows as a
//! whole; those that no draft starts from only leave their keys and values
//! ([`Layers::draft_keys`]).

use super::*;

/// What the MTP layer's file has beside a layer.
pub(super) struct Fusion {
	/// the norms of the embedding and of the streams
	e_norm: u64,
	h_norm: u64,
	e: Mat,
	h: Mat,
	mixer: Hc,
}

impl Fusion {
	/// `to`: as for [`mat`]; `plain`: for what its file does not have.
	pub fn new(f: &Dense, d: &Dims, to: &Cell<u64>, plain: Plain) -> Result<Fusion, String> {
		let w = d.w;
		Ok(Fusion {
			e_norm: addr(f, "embedding_norm", "F32", &[w])?,
			h_norm: addr(f, "hidden_norm", "F32", &[d.hcw()])?,
			e: mat(f, "embedding", w, w, to)?,
			h: mat(f, "hidden", w, w, to)?,
			mixer: hc(f, d, "mixer", false, to, plain)?,
		})
	}

	pub fn mats(&self) -> Vec<Mat> {
		[[self.e, self.h], self.mixer.mats()].concat()
	}
}

impl Layers {
	/// Whether there is an MTP layer.
	pub fn drafts(&self) -> bool {
		self.fusion.is_some()
	}

	pub(super) fn fusion(&self) -> &Fusion {
		self.fusion.as_ref().expect("a model with its MTP layer")
	}

	/// The layer's input streams for `n` rows at the address `to`, from the streams
	/// at `h` and the embeddings of the tokens after them at `e`, f16.
	fn fuse(&self, h: u64, e: u64, to: u64, n: usize) -> Steps<'_> {
		let (w, f) = (&self.w, self.fusion());
		let (en, hn) = (w.mixed.addr, w.heads.addr);
		let (act, big, side) = (w.act.addr, w.big.addr, w.side.addr);
		// (the streams are four rows each, whose activations need more room)
		let hq = [w.out.addr, w.gate.addr];
		vec![
			vec![self.d(
				Kernel::FuseNorm,
				push(&[e, f.e_norm, en, h, f.h_norm, hn], &[]),
				2,
				n,
			)],
			vec![
				self.act(PLAIN, [en, 0, 0], n),
				self.act_to(PLAIN, [hn, 0, 0], hq, 4 * n),
			],
			vec![
				self.mul(Kind::Int8, &f.e, act, side, n),
				self.mul_by(Kind::Int8, &f.h, hq, big, 4 * n),
			],
			vec![self.d(Kernel::FuseAdd, push(&[to, big, side], &[]), 4, n)],
		]
	}

	/// The keys and values of `n` rows, up to [`CHUNK`], of the MTP layer, from the
	/// streams at the address `h` and the embeddings `e`. `slot`: as in [`Call`]. More than
	/// [`FEW`] need [`Layers::unpack`] before.
	pub fn draft_keys(&self, h: u64, e: u64, n: usize, slot: usize) -> Steps<'_> {
		assert!(n > 0 && n <= CHUNK, "{n} rows");
		let l = &self.layers[self.nl];
		let Mixer::Attn { w: m, kv } = &l.mixer else {
			unreachable!("the MTP layer has attention")
		};
		let w = &self.w;
		let mut s = self.fuse(h, e, w.big.addr, n);
		s.extend(self.hc(&l.mixer_hc, w.big.addr, w.mixed.addr, w.part.addr, n));
		s.push(vec![self.act(PLAIN, [w.mixed.addr, 0, 0], n)]);
		let sides = self.sides();
		s.push(self.key_rows(m, sides, n));
		let (rows, old) = self.heads(m, kv, sides, n, slot, false);
		s.extend([rows, old]);
		s
	}

	/// All of the MTP layer over rows `at..at + n` of `io`, up to [`FEW`], which
	/// it makes from the streams at the address `h` and the embeddings at `e`,
	/// and the output head's input of the last one. Its streams afterwards are
	/// what a further draft starts from. `experts`: as in [`Layers::whole`].
	pub fn draft(&self, h: u64, e: u64, c: Call, experts: Reach) -> Steps<'_> {
		let mut s = self.fuse(h, e, self.streams(c.at), c.n);
		s.extend(self.whole(self.nl, c, experts));
		s.extend(self.draft_mix(c.at + c.n - 1, 1));
		s
	}

	/// [`Layers::mix`] with the MTP layer's mixer.
	pub fn draft_mix(&self, at: usize, n: usize) -> Steps<'_> {
		self.mix_by(&self.fusion().mixer, at, n)
	}

	/// The address of row `at` of `io.x`.
	pub fn streams(&self, at: usize) -> u64 {
		self.io.x.addr + (at * self.dims.hcw() * 4) as u64
	}

	/// [`Layers::fuse`] into rows `at..at + n` of `io.x`, up to [`CHUNK`].
	pub fn draft_input(&self, h: u64, e: u64, at: usize, n: usize) -> Steps<'_> {
		self.check(at, n);
		self.fuse(h, e, self.streams(at), n)
	}
}
