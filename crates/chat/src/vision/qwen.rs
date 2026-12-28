//! Qwen3-VL's towers: every patch sees all others, the patches of a merged token side by side.

use cardbuild::qwen4::tower::{HEAD, ROWS};

use super::*;

// the sizes the kernels are written for
const E: usize = 1152;
const HEADS: usize = 16;
const HD: usize = 72;
/// values of a patch, width of the MLP and of a merged token
const PATCH: usize = 768;
const FF: usize = 4352;
const MERGED: usize = 4 * E;
/// width of the projections and of the attention's result, with the heads' room
const QKV: usize = 3 * HEADS * HEAD;
const OUT: usize = HEADS * HEAD;

/// Blocks of 16 queries that a subgroup of [`Kernel::Att`] takes.
const QUERIES: usize = 2;
/// Patches the work buffers come in multiples of: a matrix of the merger writes
/// tiles of 64 tokens.
const ROOM: usize = 4 * 16 * TILE[1];

pub(super) fn fits(c: &VisCfg) -> bool {
	[c.patch, c.merge, c.embd, c.heads, c.proj % ROWS] == [16, 2, E, HEADS, 0]
}

pub(super) fn pipes(t: &mut Tower) -> Result<(), String> {
	use Kernel::*;
	t.add(Norm, spv!("vis_norm"), &[])?;
	t.add(NormWide, spv!("vis_normw"), &[])?;
	t.add(Rope, spv!("vis_rope"), &[])?;
	t.add(Att, spv!("vis_att"), &[QUERIES as u32])?;
	t.add_muls(&[
		(PATCH, Then::Add),
		(E, Then::F16),
		(OUT, Then::Add),
		(E, Then::GeluTanh),
		(FF, Then::Add),
		(MERGED, Then::GeluErf),
		(MERGED, Then::F32),
	])
}

/// Bytes of the work buffers for `n` patches: the residual, a norm's result, the
/// widest results, the attention's inputs.
pub(super) fn sizes(n: usize) -> [usize; 4] {
	let n = n.next_multiple_of(ROOM);
	[n * E * 4, n * E * 2, n * FF * 2, n * QKV * 2]
}

/// The addresses a part's steps work on.
#[derive(Clone, Copy)]
struct Work {
	/// the patches `[n][768]` f16
	patches: u64,
	/// the residual `[n][1152]` f32
	x: u64,
	/// a norm's result `[n][1152]` f16
	h: u64,
	/// the widest results, f16
	big: u64,
	/// the attention's queries, keys, values `[16][n][80]` f16 each
	qkv: [u64; 3],
	/// cosines and sines of the patches' places
	cs: u64,
	/// the embeddings, f32, then the deepstack mergers'
	out: u64,
	/// bytes of each
	part: u64,
}

impl Tower {
	/// The steps of part `i`, whose weights are at `base`, for `n` patches.
	fn qwen_steps(&self, i: usize, base: u64, w: &Work, n: usize) -> Result<Steps<'_>, String> {
		let mul = |name: &str, shape: [usize; 2], then: Then, x: u64, y: u64, n: usize| {
			self.mul((base, name), shape, then, [x, y], n)
		};
		let norm = |name: &str| {
			let m = self.tensor(name, &[2, E], base)?;
			Ok::<_, String>(self.d(Kernel::Norm, push(&[w.x, m, w.h], &[]), 1, n))
		};
		let tokens = n / 4;
		let shape = [self.cfg.proj, MERGED];
		let block = match self.plan[i] {
			Does::Patch => {
				let m = [E, PATCH];
				let d = mul("patch", m, Then::Add, w.patches, w.x, n)?;
				return Ok(vec![("patch", vec![d])]);
			}
			Does::Merger(0) => {
				// (a token's four patches are side by side)
				let d = mul("merger.1", [MERGED; 2], Then::GeluErf, w.h, w.big, tokens)?;
				return Ok(vec![
					("norm", vec![norm("merger.norm")?]),
					("merger", vec![d]),
				]);
			}
			Does::Merger(_) => {
				let d = mul("merger.2", shape, Then::F32, w.big, w.out, tokens)?;
				return Ok(vec![("merger", vec![d])]);
			}
			Does::Deep(j, 0) => {
				let name = |s: &str| format!("deep.{j}.{s}");
				let m = self.tensor(&name("norm"), &[2, MERGED], base)?;
				let a = push(&[w.x, m, w.h], &[]);
				let d = mul(&name("1"), [MERGED; 2], Then::GeluErf, w.h, w.big, tokens)?;
				return Ok(vec![
					("norm", vec![self.d(Kernel::NormWide, a, 1, tokens)]),
					("merger", vec![d]),
				]);
			}
			Does::Deep(j, _) => {
				let (name, to) = (format!("deep.{j}.2"), w.out + (1 + j as u64) * w.part);
				let d = mul(&name, shape, Then::F32, w.big, to, tokens)?;
				return Ok(vec![("merger", vec![d])]);
			}
			Does::Block(l) => l,
			Does::Attention(_) | Does::Mlp(_) => unreachable!("another tower's"),
		};
		let name = |s: &str| format!("blocks.{block}.{s}");
		let all = n.next_multiple_of(16 * QUERIES);
		let [q, k, v] = w.qkv;
		let rope = push(&[w.big, w.cs, q, k, v], &[n as u32, all as u32]);
		let att = push(&[q, k, v, w.big], &[all as u32]);
		let one = |n, d| (n, vec![d]);
		Ok(vec![
			one("norm", norm(&name("norm1"))?),
			one(
				"qkv",
				mul(&name("qkv"), [QKV, E], Then::F16, w.h, w.big, n)?,
			),
			one("heads", self.d(Kernel::Rope, rope, 1, all)),
			one(
				"attention",
				self.d(Kernel::Att, att, all / (16 * QUERIES), HEADS),
			),
			one(
				"out",
				mul(&name("out"), [E, OUT], Then::Add, w.big, w.x, n)?,
			),
			one("norm", norm(&name("norm2"))?),
			one(
				"up",
				mul(&name("up"), [FF, E], Then::GeluTanh, w.h, w.big, n)?,
			),
			one(
				"down",
				mul(&name("down"), [E, FF], Then::Add, w.big, w.x, n)?,
			),
		])
	}

	pub(super) fn encode_qwen(
		&mut self,
		p: &mut Pool,
		mut room: Room,
		patches: &[f32],
		pos: &[f32],
		hw: &[(u32, u32)],
	) -> Result<Seen, String> {
		let n = hw.len();
		let slots = [(); SLOTS].map(|_| room.take(self.slot()));
		let [x, h, big, qkv] = sizes(n).map(|b| room.take(b));
		let rows = n.next_multiple_of(ROOM);
		let host = [
			p.get(rows * PATCH * 2, Mem::HostWc)?,
			p.get(rows * 2 * HD * 4, Mem::HostWc)?,
			p.get(n * E * 4, Mem::HostWc)?,
		];
		let (deep, proj) = (self.cfg.deep.len(), self.cfg.proj);
		let each = rows / 4 * proj;
		let out = p.get((1 + deep) * each * 4, Mem::HostCached)?;
		let part = (rows * HEADS * HEAD * 2) as u64;
		let at = room.buf.addr;
		let w = Work {
			patches: host[0].addr,
			x: at + x,
			h: at + h,
			big: at + big,
			qkv: [0, 1, 2].map(|i| at + qkv + i * part),
			cs: host[1].addr,
			out: out.addr,
			part: (each * 4) as u64,
		};
		quant::f32_to_f16_slice(patches, host[0].slice(patches.len()));
		turns(hw, host[1].slice(n * HD));
		host[2].slice::<f32>(pos.len()).copy_from_slice(pos);
		let sent = self.sent;
		self.sent += self.parts.len() as u64;
		self.run(sent, (room.buf, slots), Some((host[2], x)), |i, base| {
			self.qwen_steps(i, base, &w, n)
		})?;
		let all = out.slice::<f32>((1 + deep) * each);
		let mut v = all.chunks_exact(each).map(|v| v[..n / 4 * proj].to_vec());
		let first = v.next().unwrap_or_default();
		Ok((first, v.collect()))
	}
}

/// The cosines, then the sines of each patch: half the channels turn with its
/// row and half with its column.
fn turns(hw: &[(u32, u32)], to: &mut [f32]) {
	let axis = HD / 4;
	let most = hw.iter().map(|p| p.0.max(p.1)).max().unwrap_or(0);
	let table: Vec<[f32; 2]> = angles(HD, most as usize + 1).collect();
	for (&(r, c), to) in hw.iter().zip(to.chunks_exact_mut(HD)) {
		for (at, p) in [(0, r), (axis, c)] {
			for (k, [cos, sin]) in table[p as usize * axis..][..axis].iter().enumerate() {
				to[at + k] = *cos;
				to[2 * axis + at + k] = *sin;
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn patches_turn_as_in_the_float_tower() {
		let c = vision::VisionConfig {
			n_embd: E,
			n_head: HEADS,
			..vision::VisionConfig::default()
		};
		let hw = [(0, 0), (3, 1), (62, 127)];
		let (cos, sin) = vision::tower::rope_tables_at(&c, &hw);
		let mut t = vec![0f32; hw.len() * HD];
		turns(&hw, &mut t);
		for (i, t) in t.chunks_exact(HD).enumerate() {
			let want = cos[i * 36..][..36].iter().chain(&sin[i * 36..][..36]);
			assert!(t.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{i}");
		}
	}
}
