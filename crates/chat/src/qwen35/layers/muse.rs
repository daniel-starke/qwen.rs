//! Muse-Glimmer's layers (`cardbuild::muse`): attention in all of them, heads of 128 whose queries and
//! keys are normalized without weights, a gate that is a matrix of its own, and norms behind the parts
//! of a layer too. Three of four layers see the last positions only ([`Sizes::window`]) and rotate
//! queries and keys; the fourth sees all and does not.

use cardbuild::muse::{inv_freq, DA};

use super::super::weights::{Layer, FINE};
use super::*;

/// `act.glsl`'s PRE with POST: the attention's result times its gate, and a sum of which one part is
/// normalized, normalized again.
const GATE: u32 = 12;
const ADD_BOTH: u32 = 13;

pub(super) struct Attn {
	pub q: Mat,
	gate: Mat,
	/// two codes each, whose products are added
	k: [Mat; 2],
	v: [Mat; 2],
	pub o: Mat,
}

impl Attn {
	pub fn new(f: &Layer, d: &Sizes) -> Result<Attn, String> {
		let (w, wo, kv, file) = (d.w, d.wo(), d.kv(), &f.file);
		let m = |n: &str, rows: usize, k: usize| mat(file, n, rows, k);
		let fine = f.fine.as_ref().ok_or("matrices without a second code")?;
		let both = |i: usize| -> Result<[Mat; 2], String> {
			let first = m(FINE[i], kv, w)?;
			let codes = addr(file, &format!("{}.2", FINE[i]), "U8", &[kv, w / 2])?;
			let second = Mat {
				w: codes,
				s: fine[i].addr,
				..first
			};
			Ok([first, second])
		};
		Ok(Attn {
			q: m("attn.q", wo, w)?,
			gate: m("attn.gate", wo, w)?,
			k: both(0)?,
			v: both(1)?,
			o: m("attn.o", w, wo)?,
		})
	}
}

/// Cosines, then sines of the positions `i * step`, `[ROPE][DA]` (`mu_heads.glsl`).
pub(super) fn turns(step: usize) -> Vec<f32> {
	let f = inv_freq();
	let row = |i: usize| {
		let a = f.map(|f| ((i * step) as f64 * f).sin_cos());
		let cos = a.map(|a| a.1 as f32);
		cos.into_iter().chain(a.map(|a| a.0 as f32))
	};
	(0..ROPE).flat_map(row).collect()
}

/// All kernels of a model of the sizes `d`, whose window is `window`.
pub(super) fn pipes(card: &Card, d: &Sizes, window: usize) -> Result<Pipes, String> {
	use Kernel::*;
	let (w, ff, wo, hkv) = (d.w, d.ff, d.wo(), d.hkv as u32);
	let whole = d.da == DA
		&& window + CHUNK <= pages::PG
		&& (d.hq / d.hkv).is_multiple_of(16)
		&& w.is_multiple_of(256)
		&& w / 8 <= 1024
		&& (d.few, d.block, dflash::WO) == (16, 16, wo);
	if !whole {
		return Err(format!("the kernels are not for a model of {d:?}"));
	}
	let (b, norm) = (blocks(ff, false) as u32, [w as u32 / 8]);
	let (win, keys) = (window as u32, pages::keys(d) as u32);
	let (many, pieces, most) = (
		pages::many(d) as u32,
		pages::pieces(d, window) as u32,
		d.few as u32,
	);
	let few = [hkv, 0, keys, many, 0, most];
	let some = [hkv, 0, keys, pieces, win, most];
	let mut all = Pipes::new();
	let mut add = |k: Kernel, spv: &[u8], spec: &[u32]| -> Result<(), String> {
		all.insert(k, card.pipe_with(spv, spec, &dims(d, w))?);
		Ok(())
	};
	add(Embed, spv!("mu_emb"), &norm)?;
	add(AddNormed, spv!("mu_add"), &norm)?;
	add(MuseHeads(false), spv!("mu_heads"), &[hkv, 0])?;
	add(MuseHeads(true), spv!("mu_heads"), &[hkv, 1])?;
	add(Att, spv!("mu_att"), &[hkv])?;
	add(Window, spv!("mu_att_w"), &[hkv, win])?;
	add(AttFew, spv!("mu_att1_0"), &few)?;
	add(AttSum, spv!("mu_att1_1"), &few)?;
	add(WindowFew, spv!("mu_att1_w0"), &some)?;
	add(WindowSum, spv!("mu_att1_w1"), &some)?;
	add(Page, spv!("mu_page"), &[hkv])?;
	add(Store, spv!("mu_store"), &[hkv])?;
	add(Glu, spv!("pl_glu"), &[ff as u32, b, b / 4])?;
	add(Quant, spv!("mu_quant"), &[ff as u32, 0, b])?;
	add(Mid, spv!("pl_mid"), &mid_spec(ff))?;
	add(Move, spv!("mu_move"), &[hkv])?;
	add(MoveRing, spv!("mu_dfmove"), &[])?;
	add(Copy, spv!("copy"), &[])?;
	add(Capped, spv!("mu_cap"), &[])?;
	// (the drafter's, whose blocks are as long as a call of a few positions)
	add(Raw, spv!("mu_raw"), &[])?;
	add(Add, spv!("mu_sum"), &[])?;
	add(Norm, spv!("mu_norm"), &norm)?;
	add(Peaks, spv!("peaks"), &[])?;
	add(Tops, spv!("tops"), &[])?;
	add(DfConv, spv!("mu_dfconv"), &[])?;
	add(DfHeads, spv!("mu_dfheads"), &dflash::HEADS)?;
	add(DfAtt, spv!("mu_dfatt"), &dflash::HEADS)?;
	let acts = [
		(w, NORM),
		(w, ADD_BOTH),
		(wo, GATE),
		(w, PLAIN),
		(wo, PLAIN),
	];
	for (k, pre) in acts {
		add(Act(k, pre), spv!("mu_act"), &act_spec(k, pre, SPLIT))?;
	}
	// (only gate's and up's results are f16)
	let widths = [(w, false), (w, true), (wo, false), (ff, false)];
	let widths = widths.map(|(k, half)| (k, half, true));
	products(card, d, &widths, &mut all)?;
	Ok(all)
}

impl Layers {
	/// Where calls of a few positions have room for two times `bytes`, the sums of their attention: behind
	/// their own rows of the projections, and before the queries.
	pub(super) fn room_for_sums(&self, bytes: usize) -> Option<[u64; 2]> {
		let (w, own) = (&self.w, self.dm.few * self.dm.ff * 2);
		let ends = [w.side.addr + w.side.size, w.heads];
		let from = [w.side.addr, w.big.addr].map(|a| a + own as u64);
		let fits = (0..2).all(|i| from[i] + bytes as u64 <= ends[i]);
		(self.dm.window.is_some() && fits).then_some(from)
	}

	/// `x += y`, the rows `y` normalized and times `w` before.
	pub(super) fn add_normed(&self, x: u64, y: u64, w: u64, n: usize) -> Disp<'_> {
		self.d(Kernel::AddNormed, push(&[y, w, x], &[]), 1, n)
	}

	/// Makes of the norm `n`, a matrix' input, the one that does the sum `a` ([`Layers::add_normed`])
	/// before it, if that is what it norms.
	pub(super) fn add_and_norm<'a>(&'a self, a: &Disp<'a>, n: &mut Disp<'a>) -> bool {
		let own = &self.pipes[&Kernel::Act(self.dm.w, NORM)];
		let same = a.push[4..6] == n.push[..2] && a.grid[1] == n.grid[1];
		if !std::ptr::eq(n.pipe, own) || !same {
			return false;
		}
		n.push[2..4].copy_from_slice(&a.push[..2]);
		n.push[10..12].copy_from_slice(&a.push[2..4]);
		n.pipe = &self.pipes[&Kernel::Act(self.dm.w, ADD_BOTH)];
		true
	}

	/// The attention of layer `l` from its input in `w.act` to that of its output matrix there.
	pub(super) fn muse_attention(&self, m: &Attn, l: usize, c: Call) -> Steps<'_> {
		let (w, n, d) = (&self.w, c.n, &self.dm);
		// (those of a few positions are side by side, before the sums' room)
		let most = if n <= d.few { d.few } else { CHUNK + TILE };
		let rows = |i: usize, width: usize| (i * most * width * 4) as u64;
		let (q, gate) = (w.big.addr, w.big.addr + rows(1, d.wo()));
		let [k, k2, v, v2] = std::array::from_fn(|i| w.side.addr + rows(i, d.kv()));
		let all = [
			(&m.q, q),
			(&m.gate, gate),
			(&m.k[0], k),
			(&m.k[1], k2),
			(&m.v[0], v),
			(&m.v[1], v2),
		];
		let [lo, hi] = self.rope.map(|b| b.addr);
		let [own, also] = self.own(l, c.ahead);
		let pos = self.pos.addr + 4 * c.slot as u64;
		let a = [
			q,
			k,
			k2,
			v,
			v2,
			lo,
			hi,
			w.heads,
			own,
			also,
			pos,
			self.shape_of(c),
		];
		let turned = Kernel::MuseHeads(d.windowed(l).is_some());
		let groups = (d.hq + 2 * d.hkv).div_ceil(4);
		let mut s: Steps = vec![
			("project", all.map(|(m, y)| self.mul(m, y, n, false)).into()),
			("heads", vec![self.d(turned, push(&a, &[]), groups, n)]),
		];
		s.extend(self.over_pages(l, c));
		let x = [w.out.addr, gate, 0];
		s.push(("gated", vec![self.act((m.o.k, GATE), x, n)]));
		s
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The angles of a position are those of its two parts, also at the last one.
	#[test]
	fn the_two_tables_give_every_angle() {
		let (lo, hi, half) = (turns(1), turns(ROPE), DA / 2);
		let f = inv_freq();
		for p in [0, 1, 1023, 1024, 262_143, 1_048_575] {
			let (a, b) = (&lo[p % ROPE * DA..][..DA], &hi[p / ROPE * DA..][..DA]);
			for j in 0..half {
				let (c, s) = (
					a[j] * b[j] - a[half + j] * b[half + j],
					a[half + j] * b[j] + a[j] * b[half + j],
				);
				let (ws, wc) = (p as f64 * f[j]).sin_cos();
				let off = (c as f64 - wc).abs().max((s as f64 - ws).abs());
				assert!(off < 3e-7, "position {p}, {j}: {off:e}");
			}
		}
	}
}
