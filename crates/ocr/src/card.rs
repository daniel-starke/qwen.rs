//! What the tower and the language model share: their kernels, and the matrix products. The speech model
//! (`asr`) uses the products too, with kernels of its own ([`Make`]).

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};

use offload::card::{Buf, Card, Disp, Mem, Pipe};

use crate::config::*;
use crate::weights::InVram;

macro_rules! spv {
	($p:literal) => {
		include_bytes!(concat!("shaders/", $p, ".spv")).as_slice()
	};
}

/// What becomes of a product (ACT of `mul.glsl` and `few.glsl`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Then {
	F16 = 0,
	/// added to f32 values; for many positions only
	Add = 1,
	F32 = 2,
	/// the SwiGLU of the rows, whose first half is the gate, in f16
	Glu = 3,
	/// the GLU of the rows, whose second half is the gate, in f16; for many positions only
	Gated = 4,
}

impl Then {
	/// Rows of a matrix for each one of the result.
	fn halves(self) -> usize {
		1 + matches!(self, Then::Glu | Then::Gated) as usize
	}
}

/// The activations of `fn.glsl`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Act {
	None = 0,
	Relu = 1,
	Silu = 2,
	Gelu = 3,
}

/// `lay_col.glsl`'s MODE.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Read {
	Same = 0,
	/// the largest of 2 x 2 pixels
	Pool = 1,
	/// each pixel four times
	Twice = 2,
}

/// How a norm lays its rows (`norm.glsl`'s OUT).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Laid {
	Rows = 0,
	/// for [`Kernels::few`]
	Tiles = 1,
	/// and the sums of each 4 elements beside them, for a draft's token
	Sums = 2,
}

/// Blocks of 16 rows and of 16 positions that a subgroup of a product for many positions takes, and the
/// workgroups over positions that follow each other for the same rows.
pub type Blocks = [usize; 3];
/// The blocks for matrices whose rows are no multiple of 128.
pub const NARROW: Blocks = [1, 8, 16];
/// The products for many positions read and write rows up to a multiple of so many.
pub const RUN: usize = 384;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kernel {
	/// width of the input
	Mul(usize, Then, Blocks),
	/// for a few positions: width of the input, blocks of 16 rows and of 16 positions of a workgroup
	Few(usize, Then, [usize; 2]),
	/// width of the rows; whether a part's result comes in, whether another part follows, and how its input
	/// is laid
	Norm(usize, bool, bool, Laid),
	/// the projector's layer norm and GELU
	LnGelu,
	/// a head's queries, keys and values: the tower's, the language model's for many positions or few
	HeadsV,
	Heads(bool),
	/// attention: the tower's for many queries or few, the language model's for a prompt
	AttV(bool),
	Att(bool),
	/// the language model's for a few positions
	Att0,
	Att1,
	Pick,
	/// the token of a draft
	Guess,
	Embed,
	/// what the MTP layer starts from, for a prompt or a few positions
	Join(bool),
	/// the layout model's (`lay_*.glsl`): pixels of a side of a convolution, its input's activation, how the
	/// input is read
	Col(usize, Act, Read),
	Dw(usize, Act),
	/// activations of both, whether the second one is half as large
	Sum(Act, Act, bool),
	/// widths of the input and of the result
	Dense(usize, usize, Act),
	Ln,
	LayAtt,
	Look,
	/// whether the rows are f16
	Take(bool),
	Mask,
	Box,
	Order,
	Halve,
}

/// Threads that kernels are compiled by.
const THREADS: usize = 16;

/// A kernel with its constants: what a model's [`Kernels`] are told apart by.
pub trait Make: Copy + Eq + Hash + Debug + Send + Sync {
	fn make(self, card: &Card) -> Result<Pipe, String>;
	/// `mul.glsl` for an input of this width
	fn mul(k: usize, then: Then, blocks: Blocks) -> Self;
	/// `few.glsl`
	fn few(k: usize, then: Then, blocks: [usize; 2]) -> Self;
}

/// The kernels of a model.
pub struct Kernels<K: Make = Kernel> {
	card: Card,
	pipes: HashMap<K, Pipe>,
}

impl<K: Make> Kernels<K> {
	/// All of `list`. The driver compiles those that it does not have in its cache, which takes seconds for all
	/// of them one after the other.
	pub fn new(card: &Card, list: &[K]) -> Result<Kernels<K>, String> {
		let mut seen = HashSet::new();
		let list: Vec<K> = list.iter().copied().filter(|&l| seen.insert(l)).collect();
		let next = AtomicUsize::new(0);
		let work = || {
			let mut own = Vec::new();
			while let Some(&l) = list.get(next.fetch_add(1, Ordering::Relaxed)) {
				own.push((l, l.make(card).map_err(|e| format!("{l:?}: {e}"))));
			}
			own
		};
		let all: Vec<_> = std::thread::scope(|s| {
			let all: Vec<_> = (0..THREADS.min(list.len()))
				.map(|_| s.spawn(work))
				.collect();
			all.into_iter()
				.filter_map(|t| t.join().ok())
				.flatten()
				.collect()
		});
		let mut k = Kernels {
			card: card.clone(),
			pipes: HashMap::new(),
		};
		let mut failed = None;
		for (l, p) in all {
			match p {
				Ok(p) => {
					k.pipes.insert(l, p);
				}
				Err(e) => failed = Some(e),
			}
		}
		match failed {
			Some(e) => Err(e),
			None if k.pipes.len() < list.len() => Err("a kernel was not made".into()),
			None => Ok(k),
		}
	}

	pub fn disp(&self, k: K, push: Vec<u32>, grid: [usize; 3]) -> Disp<'_> {
		Disp {
			pipe: &self.pipes[&k],
			bufs: Vec::new(),
			push,
			grid: grid.map(|g| g as u32),
			args: None,
		}
	}

	/// `y = x w + b` for `n` positions, by the matrix `name` `[rows][k]`.
	pub fn mul(
		&self,
		w: &InVram,
		name: &str,
		[rows, k]: [usize; 2],
		then: Then,
		[x, y]: [u64; 2],
		n: usize,
	) -> Result<Disp<'_>, String> {
		let a = [w.at(name, &[rows, k])?, w.bias(name, rows)?, x, y];
		let blocks = wide(then, n);
		let [br, bt, zp] = blocks;
		let grid = [zp, rows.div_ceil(64 * br), n.div_ceil(16 * bt * zp)];
		let p = push(&a, &[rows / then.halves(), n]);
		Ok(self.disp(K::mul(k, then, blocks), p, grid))
	}

	/// [`Kernels::mul`] for a few positions, whose `x` is in tiles (`tile.glsl`), and without a bias.
	pub fn few(
		&self,
		w: &InVram,
		name: &str,
		[rows, k]: [usize; 2],
		then: Then,
		[x, y]: [u64; 2],
		n: usize,
	) -> Result<Disp<'_>, String> {
		let a = [w.at(name, &[rows, k])?, x, y];
		let rows = rows / then.halves();
		let [br, bt] = blocks(k, then, n);
		let grid = [n.div_ceil(16 * bt), rows.div_ceil(16 * br), 1];
		Ok(self.disp(K::few(k, then, [br, bt]), push(&a, &[rows]), grid))
	}
}

/// The fastest blocks of 16 rows and of 16 positions for a workgroup of `few.glsl`, for `n` positions. Up to
/// 32 positions all wait for the weights; wide blocks load each activation for more rows.
fn blocks(k: usize, then: Then, n: usize) -> [usize; 2] {
	match (n.div_ceil(16), then) {
		(0..=1, _) => [1, 1],
		(2, _) | (3..=4, Then::Glu) => [1, 2],
		(3..=4, _) if k < FF => [2, 2],
		(_, Then::Glu) => [2, 4],
		// (more tiles than the shared memory has room for, else)
		_ if k > 2048 => [2, 2],
		_ if k == 2048 => [2, 4],
		_ => [4, 4],
	}
}

/// The fastest blocks for a product of `n` positions, many of them.
fn wide(then: Then, n: usize) -> Blocks {
	match then.halves() > 1 || n > 1024 {
		true => [2, 6, 16],
		false => [2, 4, 16],
	}
}

/// All that [`Kernels::mul`] may take for matrices of `k` columns.
pub fn many<K: Make>(k: usize, then: Then) -> impl Iterator<Item = K> {
	let n = [1, RUN * RUN];
	n.into_iter().map(move |n| K::mul(k, then, wide(then, n)))
}

/// All that [`Kernels::few`] may take for matrices of `k` columns.
pub fn few<K: Make>(k: usize, then: Then) -> impl Iterator<Item = K> {
	let n = [16, 32, 64, 256];
	n.into_iter()
		.map(move |n| K::few(k, then, blocks(k, then, n)))
}

impl<K: Make> Drop for Kernels<K> {
	fn drop(&mut self) {
		for (_, p) in self.pipes.drain() {
			self.card.drop_pipe(p);
		}
	}
}

impl Make for Kernel {
	fn make(self, card: &Card) -> Result<Pipe, String> {
		make(card, self)
	}

	fn mul(k: usize, then: Then, blocks: Blocks) -> Kernel {
		Kernel::Mul(k, then, blocks)
	}

	fn few(k: usize, then: Then, blocks: [usize; 2]) -> Kernel {
		Kernel::Few(k, then, blocks)
	}
}

/// The constants of `mul.glsl`; `half`: products are summed in f16 first.
pub fn mul_spec(k: usize, then: Then, [br, bt, zp]: Blocks, half: bool) -> Vec<usize> {
	vec![k, br, bt, zp, then as usize, half as usize]
}

/// Those of `few.glsl`.
pub fn few_spec(k: usize, then: Then, [br, bt]: [usize; 2]) -> Vec<usize> {
	let parts = (k / 512).max(1);
	vec![k, parts, br, bt, then as usize, 32 * parts]
}

/// Those of `dit_att.glsl` for a pass over all rows at once: a subgroup takes one block of 16 queries or two, `share`
/// heads of the queries have one of the keys, a result's row is `width` wide.
pub fn att_spec(two: bool, share: usize, width: usize) -> Vec<usize> {
	vec![1 + two as usize, share, width, 128, 1]
}

fn make(card: &Card, k: Kernel) -> Result<Pipe, String> {
	let (code, spec): (&[u8], Vec<usize>) = match k {
		// (the layout model's maps are summed in f32: in f16 they are three times as far off)
		Kernel::Mul(k, then, blocks) => (spv!("mul"), mul_spec(k, then, blocks, blocks != NARROW)),
		Kernel::Few(k, then, blocks) => (spv!("few"), few_spec(k, then, blocks)),
		Kernel::Norm(d, post, pre, laid) => {
			let [post, pre] = [post, pre].map(usize::from);
			(spv!("norm"), vec![d, post, pre, d / 4, laid as usize])
		}
		Kernel::LnGelu => (spv!("lngelu"), vec![]),
		Kernel::HeadsV => (spv!("heads_v"), vec![]),
		Kernel::Heads(many) => (spv!("heads"), vec![many as usize]),
		Kernel::AttV(many) => (spv!("att_v"), att_spec(many, 1, EH * ED)),
		Kernel::Att(many) => (spv!("att"), att_spec(many, HQ / HKV, HQ * DA)),
		Kernel::Att0 => (spv!("att0"), vec![]),
		Kernel::Att1 => (spv!("att1"), vec![]),
		Kernel::Pick => (spv!("pick"), vec![VOCAB]),
		Kernel::Guess => (spv!("guess"), vec![VOCAB]),
		Kernel::Embed => (spv!("embed"), vec![]),
		Kernel::Col(t, act, read) => (spv!("lay_col"), vec![t, act as usize, read as usize]),
		Kernel::Dw(t, act) => (spv!("lay_dw"), vec![t, act as usize]),
		Kernel::Sum(a, b, up) => (spv!("lay_sum"), vec![a as usize, b as usize, up as usize]),
		Kernel::Dense(k, r, act) => (spv!("lay_dense"), vec![k, r, act as usize]),
		Kernel::Ln => (spv!("lay_ln"), vec![]),
		Kernel::LayAtt => (spv!("lay_att"), vec![]),
		Kernel::Look => (spv!("lay_look"), vec![]),
		Kernel::Take(false) => (spv!("lay_take"), vec![]),
		Kernel::Take(true) => (spv!("lay_take_h"), vec![]),
		Kernel::Mask => (spv!("lay_mask"), vec![]),
		Kernel::Box => (spv!("lay_box"), vec![]),
		Kernel::Order => (spv!("lay_order"), vec![]),
		Kernel::Halve => (spv!("lay_half"), vec![]),
		Kernel::Join(many) => (spv!("join"), vec![many as usize]),
	};
	let spec: Vec<u32> = spec.into_iter().map(|s| s as u32).collect();
	card.pipe(code, &spec)
}

/// Push constants: addresses, then numbers.
pub fn push(a: &[u64], n: &[usize]) -> Vec<u32> {
	let a = a.iter().flat_map(|&a| [a as u32, (a >> 32) as u32]);
	a.chain(n.iter().map(|&n| n as u32)).collect()
}

/// Buffers that are freed together.
pub struct Pool {
	card: Card,
	bufs: Vec<Buf>,
}

impl Pool {
	pub fn new(card: &Card) -> Pool {
		Pool {
			card: card.clone(),
			bufs: Vec::new(),
		}
	}

	pub fn get(&mut self, bytes: usize, m: Mem) -> Result<Buf, String> {
		let b = self.card.buf(bytes.max(256) as u64, m)?;
		self.bufs.push(b);
		Ok(b)
	}

	/// The buffer that starts at `addr`.
	pub fn at(&self, addr: u64) -> Option<Buf> {
		self.bufs.iter().find(|b| b.addr == addr).copied()
	}

	/// One piece of VRAM for areas of these sizes: where each starts.
	pub fn areas<const N: usize>(&mut self, bytes: [usize; N]) -> Result<[u64; N], String> {
		let up = |b: usize| b.next_multiple_of(4096) as u64;
		let all: u64 = bytes.iter().map(|&b| up(b)).sum();
		let mut at = self.get(all as usize, Mem::Vram)?.addr;
		Ok(bytes.map(|b| {
			at += up(b);
			at - up(b)
		}))
	}
}

impl Drop for Pool {
	fn drop(&mut self) {
		for b in self.bufs.drain(..) {
			self.card.free(b);
		}
	}
}
