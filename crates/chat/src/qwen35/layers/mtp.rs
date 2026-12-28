//! The MTP layer, which drafts: from the output head's input at a position and the token after it, the
//! token after that.
//!
//! It is an attention layer like the others, behind a fusion of its two inputs, with a final norm of
//! its own before the shared output head. Its row for a position has that position's number, so it
//! stays one row behind the model until the next token is known.

use super::*;

/// What the MTP layer has beside a layer.
pub(super) struct Fusion {
	e_norm: u64,
	h_norm: u64,
	e: Mat,
	h: Mat,
	norm: u64,
	/// `[CHUNK][w]` f32: its residual
	x: Buf,
}

impl Fusion {
	pub fn new(f: &Dense, w: usize, p: &mut Pool) -> Result<Fusion, String> {
		let v = |n: &str| addr(f, n, "F32", &[w]);
		Ok(Fusion {
			e_norm: v("embedding_norm")?,
			h_norm: v("hidden_norm")?,
			e: mat(f, "embedding", w, w)?,
			h: mat(f, "hidden", w, w)?,
			norm: v("norm")?,
			x: p.vram((CHUNK + TILE) * w * 4)?,
		})
	}
}

impl Layers {
	/// Whether there is an MTP layer.
	pub fn has_mtp(&self) -> bool {
		self.mtp.is_some()
	}

	fn fusion(&self) -> &Fusion {
		self.mtp.as_ref().expect("a model with its MTP layer")
	}

	/// The layer's residual for `n` rows, from the residuals `h` of which `norm` is the final norm and the
	/// embeddings `e` of the tokens after them, f16.
	fn fuse(&self, h: u64, norm: u64, e: u64, n: usize) -> Steps<'_> {
		let (w, f) = (&self.w, self.fusion());
		let (en, hn) = (w.out.addr, w.heads);
		let first = self.acts();
		let rows = (CHUNK + TILE) as u64;
		let second = [first[0] + rows * self.dm.w as u64, first[1] + rows * 4];
		vec![
			(
				"draft: fuse",
				vec![self.embed_to(en, e, n), self.norm(h, norm, hn, n)],
			),
			(
				"draft: fuse",
				vec![
					self.act_to((self.dm.w, NORM), [en, 0, f.e_norm], first, n),
					self.act_to((self.dm.w, NORM), [hn, 0, f.h_norm], second, n),
				],
			),
			(
				"draft: fuse",
				vec![
					self.mul_by(&f.e, first, f.x.addr, n, false),
					self.mul_by(&f.h, second, w.side.addr, n, false),
				],
			),
			("draft: fuse", vec![self.add(f.x.addr, w.side.addr, n)]),
		]
	}

	/// The keys and values of `n` rows, up to [`CHUNK`], from row `row` of the residual on and the
	/// embeddings `e`. `slot`: that of the first row's position.
	pub fn draft_keys(&self, row: usize, e: u64, n: usize, slot: usize) -> Steps<'_> {
		let l = &self.layers[self.dm.nl];
		let Mixer::Attn(m) = &l.mixer else {
			unreachable!("the MTP layer has attention")
		};
		let mut s = self.fuse(self.x.addr + (row * self.dm.w * 4) as u64, self.norm, e, n);
		let x = self.fusion().x.addr;
		s.push((
			"draft: keys",
			vec![self.act((self.dm.w, NORM), [x, 0, l.norm], n)],
		));
		let c = Call {
			n,
			slot,
			undo: false,
			ahead: false,
			fork: 0,
		};
		s.extend(self.heads(m, self.dm.nl, c, true));
		s
	}

	/// All of the MTP layer over the `n` rows, up to [`Sizes::few`], from row `row` of the residual on, or
	/// without it the layer's own last one of a call of so many rows, and the logits of the last one at
	/// the address `y`, of any token if `wide` ([`Layers::drafted`]).
	pub fn draft(
		&self,
		row: Result<usize, usize>,
		e: u64,
		c: Call,
		y: u64,
		wide: bool,
	) -> Steps<'_> {
		let f = self.fusion();
		let at = |i: usize| (i * self.dm.w * 4) as u64;
		let mut s = match row {
			Ok(r) => self.fuse(self.x.addr + at(r), self.norm, e, c.n),
			Err(n) => self.fuse(f.x.addr + at(n - 1), f.norm, e, c.n),
		};
		s.extend(self.layer_on(self.dm.nl, f.x.addr, c));
		let last = (f.x.addr + at(c.n - 1), f.norm);
		s.extend(self.logits_of(last, 1, (y, Kernel::Copy), &self.drafted(wide)));
		s
	}
}
