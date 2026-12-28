//! The build's computations on the discrete GPU: matrix products, Hadamard transforms,
//! GPTQ and the like in f32 (`shaders/`), on matrices the caller places in VRAM.
//!
//! Work is a list of [`Steps`]: operations of one step run side by side, the next
//! step sees their results. Every kernel adds in a fixed order, so the same steps give the
//! same bits. VRAM is one arena, taken once; what a computation needs is placed in it
//! and given back by [`Gpu::reset`].

use std::collections::HashMap;

use offload::card::{Buf, Card, Disp, Job, Mem, Pipe};
use offload::vram;

use crate::gptq::Factor;
use crate::la;

macro_rules! spv {
	($($k:ident = $n:literal),* $(,)?) => {
		#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
		pub enum Kernel { $($k),* }

		impl Kernel {
			fn code(self) -> &'static [u8] {
				match self {
					$(Kernel::$k => include_bytes!(concat!(
						env!("CARGO_MANIFEST_DIR"), "/src/shaders/", $n, ".spv"
					)).as_slice()),*
				}
			}
		}
	};
}

spv!(
	Gemm = "gemm",
	GemmH = "gemmh",
	Had = "had",
	Elem = "elem",
	Norm = "norm",
	Conv = "conv",
	Recur = "recur",
	Soft = "soft",
	Scale = "scale",
	Gptq = "gptq",
	Near = "near",
	Ridge = "ridge",
	SeekGu = "seek_gu",
	SeekDn = "seek_dn",
	Trellis = "trellis",
	Chain = "chain",
	Chol = "chol",
	Fit = "fit",
	Act = "act",
	ActNv = "act_nv",
	Kl = "kl",
	MulH = "mulh",
	GramH = "gramh",
	Levels = "levels",
);

/// Bytes of VRAM the arena takes at most, at least, and leaves free for others.
const MOST: u64 = 9 << 30;
const LEAST: u64 = 3 << 30;
const RESERVE: u64 = 768 << 20;
/// Bytes of one block of it; the driver allocates less than 4 GiB at once.
const BLOCK: u64 = 4000 << 20;
/// Bytes of a staging buffer.
const STAGE: usize = 128 << 20;
/// What a job holds at most, in multiply-adds, so that it ends long before Windows
/// takes it for a hang.
const JOB: f64 = 4e11;

/// A place in VRAM.
#[derive(Clone, Copy)]
pub struct At {
	buf: Buf,
	off: u64,
}

impl At {
	/// `n` floats further.
	pub fn plus(self, n: usize) -> At {
		At {
			off: self.off + 4 * n as u64,
			..self
		}
	}

	/// As a kernel takes it.
	pub fn addr(self) -> u64 {
		self.buf.addr + self.off
	}
}

/// A matrix there: its first element and its row stride in elements.
pub type M = (At, usize);

/// How [`Steps::gemm`] reads and writes.
pub mod mode {
	/// subtract the product from C
	pub const SUB: u32 = 1;
	/// B is stored `[k][n]`
	pub const TB: u32 = 2;
	/// C's lower triangle only, and some of the rest
	pub const LOWER: u32 = 4;
	/// add the product to C
	pub const ADD: u32 = 8;
	/// A is stored `[k][m]`
	pub const TA: u32 = 16;
	/// B's elements squared
	pub const SQUARE: u32 = 32;
	/// B is bf16 (its stride in elements too)
	pub const BF: u32 = 64;
}

/// The operations of `elem.glsl`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum El {
	Mid = 0,
	Weight = 1,
	Mix = 2,
	Inject = 3,
	Act = 4,
	Gather = 5,
	Scatter = 6,
	GateRow = 7,
	Gate = 8,
	Add = 9,
	Error = 10,
	Decode = 11,
	RootRow = 12,
	Diff = 13,
	Permute = 14,
	Restore = 15,
	Transpose = 16,
	Bytes = 17,
	Nearest = 18,
	Zero = 19,
	Mul = 20,
	AddDiagonal = 21,
	GateSilu = 22,
	Cap = 23,
	Reverse = 24,
	Columns = 25,
	Nibbles = 26,
	Halves = 27,
}

struct Op {
	k: Kernel,
	spec: Vec<u32>,
	push: Vec<u32>,
	grid: [u32; 3],
	/// multiply-adds, roughly
	cost: f64,
}

/// What a push constant is made of.
#[derive(Clone, Copy)]
enum P {
	A(At),
	N(usize),
	F(f32),
	Null,
}

fn push(p: &[P]) -> Vec<u32> {
	let mut v = Vec::new();
	for p in p {
		match *p {
			P::A(a) => v.extend([a.addr() as u32, (a.addr() >> 32) as u32]),
			P::Null => v.extend([0, 0]),
			P::N(n) => v.push(n as u32),
			P::F(f) => v.push(f.to_bits()),
		}
	}
	v
}

/// `n` workgroups over two dimensions.
fn grid(n: usize) -> [u32; 3] {
	let x = n.clamp(1, 32768);
	[x as u32, n.div_ceil(x).max(1) as u32, 1]
}

/// Operations to run, step after step.
pub struct Steps(Vec<Vec<Op>>);

impl Default for Steps {
	fn default() -> Steps {
		Steps(vec![Vec::new()])
	}
}

impl Steps {
	/// What follows needs what is there so far.
	pub fn then(&mut self) -> &mut Self {
		if self.0.last().is_some_and(|s| !s.is_empty()) {
			self.0.push(Vec::new());
		}
		self
	}

	fn op(&mut self, k: Kernel, spec: &[u32], p: &[P], grid: [u32; 3], cost: f64) -> &mut Self {
		let (spec, push) = (spec.to_vec(), push(p));
		let op = Op {
			k,
			spec,
			push,
			grid,
			cost,
		};
		self.0.last_mut().unwrap().push(op);
		self
	}

	/// `C[m][n] = A[m][k] B[n][k]^T` by [`mode`].
	pub fn gemm(&mut self, a: M, b: M, c: M, [m, n, k]: [usize; 3], mode: u32) -> &mut Self {
		if m * n * k == 0 {
			return self;
		}
		let bf = mode & mode::BF != 0;
		let p = [
			P::A(a.0),
			P::A(b.0),
			P::A(c.0),
			P::N(a.1),
			P::N(b.1),
			P::N(c.1),
			P::N(m),
			P::N(n),
			P::N(k),
			P::N((mode & !mode::BF) as usize),
		];
		let g = [m.div_ceil(128) as u32, n.div_ceil(64) as u32, 1];
		let cost = (m * n * k) as f64;
		self.op(Kernel::Gemm, &[bf as u32], &p, g, cost)
	}

	/// [`Steps::gemm`] with products in f16 and sums in f32, `tb` for [`mode::TB`]; sizes and row
	/// strides are multiples of 16.
	pub fn gemm_half(&mut self, a: M, b: M, c: M, dims: [usize; 3], tb: bool) -> &mut Self {
		self.gemm_half_with(&[tb as u32], a, b, c, dims)
	}

	/// `C[n][n] -= A[n][k] B[n][k]^T` in C's lower triangle, and some of the rest, as
	/// [`Steps::gemm_half`] computes.
	pub fn rest_half(&mut self, a: M, b: M, c: M, [n, k]: [usize; 2]) -> &mut Self {
		self.gemm_half_with(&[0, 1], a, b, c, [n, n, k])
	}

	fn gemm_half_with(
		&mut self,
		spec: &[u32],
		a: M,
		b: M,
		c: M,
		[m, n, k]: [usize; 3],
	) -> &mut Self {
		if m * n * k == 0 {
			return self;
		}
		let of = [a.1, b.1, c.1, m, n, k];
		assert!(of.iter().all(|v| v.is_multiple_of(16)), "{of:?}");
		let mut p = vec![P::A(a.0), P::A(b.0), P::A(c.0)];
		p.extend(of.map(P::N));
		let g = [m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1];
		let cost = (m * n * k) as f64 / 8.0;
		self.op(Kernel::GemmH, spec, &p, g, cost)
	}

	/// `h += x^T x` `[k][k]` of `n` rows. Sums of many rows lose digits in f32, so they are made of
	/// sums of few.
	pub fn gram(&mut self, x: At, h: At, n: usize, k: usize) -> &mut Self {
		const ROWS: usize = 2048;
		for t in (0..n).step_by(ROWS) {
			let x = (x.plus(t * k), k);
			let dims = [k, k, ROWS.min(n - t)];
			self.then()
				.gemm(x, x, (h, k), dims, mode::TA | mode::TB | mode::ADD);
		}
		self.then()
	}

	/// `y[n][rows] = x[n][k] w[rows][k]^T` of f16 weights with products in f16 and sums in f32.
	/// `rows`: a multiple of 256; `x` and `y` have room for a multiple of 64 positions.
	pub fn mul(&mut self, x: At, w: At, y: At, [n, rows, k]: [usize; 3]) -> &mut Self {
		assert!(rows.is_multiple_of(256) && k.is_multiple_of(64));
		let p = [P::A(x), P::A(w), P::A(y), P::N(rows), P::N(n)];
		// (runs of 16 tiles of 64 positions)
		let g = [16, rows as u32 / 256, n.div_ceil(16 * 64) as u32];
		self.op(
			Kernel::MulH,
			&[k as u32],
			&p,
			g,
			(n * rows * k) as f64 / 8.0,
		)
	}

	/// `h += x^T x` of `n` rows (a multiple of 16) of f16 values, computed as [`Steps::mul`] does; of `h`
	/// `[k][k]` at least the lower triangle.
	pub fn gram_half(&mut self, x: At, h: At, n: usize, k: usize) -> &mut Self {
		assert!(n.is_multiple_of(16) && k.is_multiple_of(64));
		// (squares of 16 x 16 blocks of 64 x 64)
		let g = k.div_ceil(16 * 64);
		let p = [P::A(x), P::A(h), P::N(n)];
		let cost = (n * k * k) as f64 / 16.0;
		let g = grid(256 * (g * (g + 1) / 2));
		self.op(Kernel::GramH, &[k as u32], &p, g, cost)
	}

	/// The Hadamard transform of the `n` rows of `k` values at `x`, to `y`, over
	/// blocks of [`la::block`].
	pub fn hadamard(&mut self, x: At, y: At, n: usize, k: usize, bf: bool) -> &mut Self {
		self.hadamard_in(x, y, n, k, la::block(k), bf)
	}

	/// The same in blocks of `b` values.
	pub fn hadamard_in(
		&mut self,
		x: At,
		y: At,
		n: usize,
		k: usize,
		b: usize,
		bf: bool,
	) -> &mut Self {
		assert!(b.is_power_of_two() && k.is_multiple_of(b));
		// (a row longer than a workgroup's memory: its blocks as rows)
		let (n, k) = match k > 8192 {
			true => (n * (k / b), b),
			false => (n, k),
		};
		let cost = (n * k * 30) as f64;
		let p = [P::A(x), P::A(y), P::N(n)];
		let spec = [k as u32, bf as u32, b as u32];
		self.op(Kernel::Had, &spec, &p, grid(n), cost)
	}

	/// `c = op(a, b, d)` over `[n][k]` elements; what `p` and `q` mean, and which of the places count,
	/// the kernel says.
	pub fn el(
		&mut self,
		op: El,
		[a, b, c, d]: [Option<At>; 4],
		[n, k]: [usize; 2],
		[p, q]: [usize; 2],
	) -> &mut Self {
		if n * k == 0 {
			return self;
		}
		let o = |a: Option<At>| a.map_or(P::Null, P::A);
		let push = [o(a), o(b), o(c), o(d), P::N(n), P::N(k), P::N(p), P::N(q)];
		let g = grid((n * k).div_ceil(256));
		self.op(Kernel::Elem, &[op as u32], &push, g, (n * k * 8) as f64)
	}

	/// The RMS norm of `n` rows of `k` values, `ld` apart, by weights that repeat after `wr` rows.
	pub fn norm(&mut self, x: M, w: (At, usize), y: At, dims: [usize; 2]) -> &mut Self {
		self.norm_with(&[dims[1] as u32], x, w, y, dims)
	}

	/// The same with `eps` added to the mean square.
	pub fn norm_eps(
		&mut self,
		x: M,
		w: (At, usize),
		y: At,
		dims: [usize; 2],
		eps: f32,
	) -> &mut Self {
		self.norm_with(&[dims[1] as u32, 64, eps.to_bits()], x, w, y, dims)
	}

	fn norm_with(
		&mut self,
		spec: &[u32],
		x: M,
		w: (At, usize),
		y: At,
		[n, k]: [usize; 2],
	) -> &mut Self {
		let p = [
			P::A(x.0),
			P::A(w.0),
			P::A(y),
			P::Null,
			P::N(n),
			P::N(w.1),
			P::N(x.1),
			P::N(1),
		];
		self.op(Kernel::Norm, spec, &p, grid(n), (n * k * 10) as f64)
	}

	/// The norm of `[n][heads][k]` values and the rotation of the first 64 of each head by `cs`, to
	/// `[heads][n][k]`.
	pub fn norm_turn(&mut self, x: M, w: At, cs: At, y: At, dims: [usize; 3]) -> &mut Self {
		self.norm_turn_with(&[dims[2] as u32], x, w, cs, y, dims)
	}

	/// The same with whole heads rotated and `eps` added to the mean square.
	pub fn norm_turn_all(
		&mut self,
		x: M,
		w: At,
		cs: At,
		y: At,
		dims: [usize; 3],
		eps: f32,
	) -> &mut Self {
		let k = dims[2] as u32;
		self.norm_turn_with(&[k, k, eps.to_bits()], x, w, cs, y, dims)
	}

	fn norm_turn_with(
		&mut self,
		spec: &[u32],
		x: M,
		w: At,
		cs: At,
		y: At,
		[n, heads, k]: [usize; 3],
	) -> &mut Self {
		let rows = n * heads;
		let p = [
			P::A(x.0),
			P::A(w),
			P::A(y),
			P::A(cs),
			P::N(rows),
			P::N(1),
			P::N(x.1),
			P::N(heads),
		];
		let cost = (rows * k * 10) as f64;
		self.op(Kernel::Norm, spec, &p, grid(rows), cost)
	}

	/// The delta-net's convolution of `[n][nq]`.
	pub fn conv(&mut self, x: At, w: At, y: At, [n, nq]: [usize; 2]) -> &mut Self {
		let p = [P::A(x), P::A(w), P::A(y), P::N(n), P::N(nq)];
		let cost = (n * nq * 10) as f64;
		self.op(Kernel::Conv, &[], &p, grid(n * nq / 128), cost)
	}

	/// Its query heads alone, `[n][16][128]`, without their norm.
	pub fn conv_queries(&mut self, x: At, w: At, y: At, [n, nq]: [usize; 2]) -> &mut Self {
		let p = [P::A(x), P::A(w), P::A(y), P::N(n), P::N(nq)];
		self.op(Kernel::Conv, &[1], &p, grid(n * 16), (n * 20480) as f64)
	}

	/// The delta-net's recurrence with `h` value heads: `x`, `pa`, `pb`, `bias`, `coef`, result.
	pub fn recur(&mut self, at: [At; 6], n: usize, h: usize) -> &mut Self {
		let mut p = at.map(P::A).to_vec();
		p.push(P::N(n));
		let cost = (n * h * 128 * 128 * 4) as f64;
		self.op(Kernel::Recur, &[h as u32], &p, grid(32 * h), cost)
	}

	/// Attention weights of `[n][n]` products, in place.
	pub fn soft(&mut self, s: At, mask: At, n: usize) -> &mut Self {
		let p = [P::A(s), P::A(mask), P::N(n), P::N(0)];
		self.op(Kernel::Soft, &[], &p, grid(n), (n * n * 20) as f64)
	}

	/// The same of the products `[m][n]` of `m <= n` queries with the keys of heads of `width` values.
	pub fn soft_masked(&mut self, s: At, mask: At, [m, n]: [usize; 2], width: usize) -> &mut Self {
		assert!(m <= n);
		let p = [P::A(s), P::A(mask), P::N(n), P::N(0)];
		let spec = [(width as f32).sqrt().to_bits()];
		self.op(Kernel::Soft, &spec, &p, grid(m), (m * n * 20) as f64)
	}

	/// The same of the products `[m][n]` of the queries from `t0` on with all keys, each query
	/// seeing those up to its own.
	pub fn soft_causal(&mut self, s: At, t0: usize, [m, n]: [usize; 2]) -> &mut Self {
		let p = [P::A(s), P::Null, P::N(n), P::N(t0)];
		self.op(Kernel::Soft, &[], &p, grid(m), (m * n * 20) as f64)
	}

	/// The same for heads of `width` values; with a `window` a query sees that many keys, its own the
	/// last.
	pub fn soft_window(
		&mut self,
		s: At,
		t0: usize,
		[m, n]: [usize; 2],
		width: usize,
		window: Option<usize>,
	) -> &mut Self {
		let p = [P::A(s), P::Null, P::N(n), P::N(t0)];
		let root = (width as f32).sqrt().to_bits();
		let spec = [root, window.unwrap_or(0) as u32];
		self.op(Kernel::Soft, &spec, &p, grid(m), (m * n * 20) as f64)
	}

	/// [`Steps::soft_causal`] with each of the `m` queries seeing all `n` keys.
	pub fn soft_all(&mut self, s: At, [m, n]: [usize; 2]) -> &mut Self {
		let p = [P::A(s), P::N(m), P::N(0), P::N(n), P::N(u32::MAX as usize)];
		self.op(Kernel::Soft, &[], &p, grid(m), (m * n * 20) as f64)
	}

	/// `n` values in place as int8 codes with a scale per `b` of them stand for them.
	pub fn act8(&mut self, x: At, n: usize, b: usize) -> &mut Self {
		self.act8_to(x, x, n, b)
	}

	/// The same to `y`.
	pub fn act8_to(&mut self, x: At, y: At, n: usize, b: usize) -> &mut Self {
		let p = [P::A(x), P::A(y), P::N(b)];
		self.op(Kernel::Act, &[], &p, grid(n / b), (n * 4) as f64)
	}

	/// To `y` what NVFP4 with a factor per row stands for of the `n` rows of `k` values at `x`
	/// ([`crate::muse::nvfp4::rounded`]).
	pub fn act_nv(&mut self, x: At, y: At, [n, k]: [usize; 2]) -> &mut Self {
		assert!(k.is_multiple_of(128));
		let p = [P::A(x), P::A(y), P::N(k)];
		self.op(Kernel::ActNv, &[], &p, grid(n), (n * k * 20) as f64)
	}

	/// To `o` `[n][2]` the KL divergence of each row of logits `q` `[n][v]` from `p`'s, and 1 where
	/// the arg max agrees.
	pub fn kl(&mut self, p: At, q: At, o: At, [n, v]: [usize; 2]) -> &mut Self {
		let a = [P::A(p), P::A(q), P::A(o), P::N(v)];
		self.op(Kernel::Kl, &[], &a, grid(n), (n * v * 60) as f64)
	}

	/// Scales `s` for `[n][k]` weights and codes up to `hi`.
	pub fn scales(&mut self, w: At, s: At, [n, k]: [usize; 2], hi: usize) -> &mut Self {
		let p = [P::A(w), P::A(s), P::N(n), P::N(k), P::N(hi), P::F(0.0)];
		self.op(Kernel::Scale, &[], &p, grid(n), (n * k * 60) as f64)
	}

	/// The scales of `n` rows of `k` weights for the trellis code ([`crate::qwen4::trellis::scales`]),
	/// or with `first` for the first of two ([`crate::qwen4::trellis::scales_first`]).
	pub fn fit(&mut self, w: At, s: At, [n, k]: [usize; 2], first: bool) -> &mut Self {
		let (error, tries) = crate::qwen4::trellis::tries(first);
		let p = [P::A(w), P::A(s), P::N(n), P::N(k)];
		let spec = [tries as u32, error.to_bits()];
		let cost = (n * k * tries * 4) as f64;
		self.op(Kernel::Fit, &spec, &p, grid(n), cost)
	}

	/// `f` times the root mean square of each of `n` rows of `k` weights, to `s`.
	pub fn rms(&mut self, w: At, s: At, [n, k]: [usize; 2], f: f32) -> &mut Self {
		let p = [P::A(w), P::A(s), P::N(n), P::N(k), P::N(0), P::F(f)];
		self.op(Kernel::Scale, &[], &p, grid(n), (n * k * 2) as f64)
	}

	/// The trellis code of the groups of rows `j.rows` (`qwen4::trellis::encode`), in parts that
	/// each end soon.
	pub fn trellis(&mut self, j: &Trellis) -> &mut Self {
		const PART: usize = 1024;
		for g in (0..j.groups).step_by(PART) {
			let n = PART.min(j.groups - g);
			let p = [
				P::A(j.w),
				P::A(j.s),
				P::A(j.m),
				P::A(j.d),
				P::A(j.q),
				P::A(j.c),
				P::A(j.e),
				P::A(j.rows.plus(g * j.cr)),
				P::N(j.k),
				P::N(j.per),
				P::N(j.cr),
				P::N(j.each as usize),
			];
			let cost = (n * j.cr * j.k * (j.k + 256 * 40)) as f64;
			self.then().op(Kernel::Trellis, &[], &p, grid(n), cost);
		}
		self.then()
	}

	/// The feedback ([`crate::qwen4::trellis::Feedback`], `d` not yet 1 in the mean) of the second
	/// moments `h` `[k][k]`, of which the lower triangle counts, with `add` on their diagonal and all
	/// else times `by`: to `m` `[k][k]` and `d` `[k]`, through `r` `[k][k]`. `order`: the encoder's.
	/// `k`: a multiple of [`FACTOR`]. Moments that are not positive leave NaN in `d`.
	pub fn feedback(&mut self, j: &Moments, (by, add): (f32, f32)) -> &mut Self {
		const B: usize = FACTOR;
		let k = j.k;
		assert!(k.is_multiple_of(B));
		let ridge = [by, add].map(|v| v.to_bits() as usize);
		self.then()
			.el(El::Zero, [None, None, Some(j.m), None], [k, k], [0, 0])
			.el(
				El::Reverse,
				[Some(j.h), Some(j.order), Some(j.r), None],
				[k, k],
				ridge,
			);
		for c in (0..k).step_by(B) {
			let (at, rest) = (j.r.plus(c * k + c), k - c - B);
			let p = [P::A(at), P::A(j.l), P::A(j.x), P::N(k)];
			self.then()
				.op(Kernel::Chol, &[], &p, [1, 1, 1], (B * B * B) as f64)
				.then();
			// L21 = A21 L11^-T, A22 -= L21 L21^T
			let (a21, l21) = ((at.plus(B * k), k), (j.l21, B));
			self.gemm(a21, (j.x, B), l21, [rest, B, B], 0).then();
			let to = [Some(j.l21), Some(j.l), Some(j.m), Some(j.d)];
			self.el(El::Columns, to, [k - c, B], [k, c]);
			let a22 = (at.plus(B * k + B), k);
			self.rest_half(l21, l21, a22, [rest, B]);
		}
		self.then()
	}

	/// Chain `c` of the trellis code of the groups of rows `j.rows`, after the chains before it
	/// (`chain.glsl`).
	pub fn chain(&mut self, j: &Chains, c: usize) -> &mut Self {
		let (k, l) = (j.k, j.k / 32);
		let j0 = c * l;
		// (the feedback's rows are zero from their own weight on)
		self.then()
			.gemm_half(
				(j.e, k),
				(j.m.plus(j0 * k), k),
				(j.t, l),
				[j.n, l, j0 + l],
				false,
			)
			.then();
		for (rows, groups, cr) in &j.rows {
			let p = [
				P::A(j.s),
				P::A(j.m),
				P::A(j.d),
				P::A(j.t),
				P::A(j.c),
				P::A(j.e),
				P::A(*rows),
				P::N(k),
				P::N(*cr),
				P::N(j0),
			];
			let cost = (groups * cr * l * 256 * 20) as f64;
			self.op(Kernel::Chain, &[l as u32], &p, grid(*groups), cost);
		}
		self.then()
	}

	/// Every window's trellis level as the encoder's and the engine's kernels compute
	/// them, `o` `[4][4096]` u32 (`levels.glsl`); for the test against `quant::trellis::level`.
	pub fn levels(&mut self, o: At) -> &mut Self {
		self.then()
			.op(Kernel::Levels, &[], &[P::A(o)], grid(16), 4096.0)
			.then()
	}

	/// The slopes' weights of [`Kernel::Near`]: `h` `[t][2 fe]`, `c` `[t]`, `v` `[2 fe][ld]`.
	pub fn near(&mut self, h: At, c: At, v: M, [t, fe]: [usize; 2]) -> &mut Self {
		let p = [P::A(h), P::A(c), P::A(v.0), P::N(t), P::N(fe), P::N(v.1)];
		let cost = (2 * fe * v.1 * 20) as f64;
		self.op(Kernel::Near, &[], &p, grid(2 * fe), cost)
	}

	/// `p = f p`, `ridge` times the mean of the old diagonal added to the diagonal.
	pub fn ridge(&mut self, p: At, k: usize, f: f32, ridge: f32) -> &mut Self {
		let a = [P::A(p), P::N(k), P::F(f), P::F(ridge)];
		self.op(Kernel::Ridge, &[], &a, [1, 1, 1], (k * k * 100) as f64)
	}

	/// The codes of several matrices by GPTQ, side by side.
	pub fn gptq(&mut self, jobs: &[Gptq]) -> &mut Self {
		self.then();
		for j in jobs {
			let at = [Some(j.w), Some(j.f.perm), Some(j.wp), None];
			self.el(El::Permute, at, [j.n, j.f.k], [0, 0]);
		}
		let most = jobs.iter().map(|j| j.f.k).max().unwrap_or(0);
		for i1 in (0..most).step_by(128) {
			self.then();
			for j in jobs.iter().filter(|j| i1 < j.f.k) {
				let (k, bs) = (j.f.k, 128.min(j.f.k - i1));
				let p = [
					P::A(j.wp),
					P::A(j.qp),
					P::A(j.e),
					P::A(j.f.u),
					P::A(j.s),
					P::N(j.n),
					P::N(k),
					P::N(i1),
					P::N(bs),
					P::F(j.range.0),
					P::F(j.range.1),
				];
				let cost = (j.n * bs * bs * 4) as f64;
				self.op(Kernel::Gptq, &[], &p, grid(j.n.div_ceil(4)), cost);
			}
			self.then();
			for j in jobs.iter().filter(|j| i1 + 128 < j.f.k) {
				let (k, i2) = (j.f.k, i1 + 128);
				self.gemm(
					(j.e, 128),
					(j.f.u.plus(i1 * k + i2), k),
					(j.wp.plus(i2), k),
					[j.n, k - i2, 128],
					mode::SUB | mode::TB,
				);
			}
		}
		self.then();
		for j in jobs {
			let at = [Some(j.qp), Some(j.f.perm), Some(j.q), None];
			self.el(El::Restore, at, [j.n, j.f.k], [0, 0]);
		}
		self.then()
	}

	/// Local search over `[n][k]` codes with samples of the rows' own.
	pub fn seek_gu(&mut self, j: &Seek, [y, x, v, d]: [At; 4], ld: usize) -> &mut Self {
		// samples that fit into a workgroup's memory
		let room = [1024, 2048, 4096, 8192].into_iter().find(|&r| ld <= r);
		let spec = [j.k as u32, room.map_or(1, |r| r as u32 / 4)];
		let p = [
			P::A(j.q),
			P::A(j.s),
			P::A(j.z),
			P::A(y),
			P::A(x),
			P::A(v),
			P::A(j.p),
			P::A(d),
			P::A(j.order),
			P::N(j.n),
			P::N(j.steps),
			P::N(ld),
			P::F(j.range.0),
			P::F(j.range.1),
		];
		let cost = (j.n * j.steps * (ld + 1024) * 2) as f64;
		self.op(Kernel::SeekGu, &spec, &p, grid(j.n), cost)
	}

	/// The same without samples.
	pub fn seek_dn(&mut self, j: &Seek) -> &mut Self {
		let p = [
			P::A(j.q),
			P::A(j.s),
			P::A(j.z),
			P::A(j.p),
			P::A(j.order),
			P::N(j.n),
			P::N(j.steps),
			P::F(j.range.0),
			P::F(j.range.1),
		];
		let cost = (j.n * j.steps * 512) as f64;
		let g = grid(j.n.div_ceil(4));
		self.op(Kernel::SeekDn, &[j.k as u32], &p, g, cost)
	}
}

/// A [`Factor`] in VRAM.
#[derive(Clone, Copy)]
pub struct Upper {
	pub k: usize,
	/// the factor `[k][k]`, rows and columns in the order `perm` (the highest
	/// bit: a dead column)
	pub u: At,
	pub perm: At,
}

/// One matrix for [`Steps::gptq`]: weights `[n][k]`, scales `[n]`, codes.
pub struct Gptq {
	pub n: usize,
	pub w: At,
	pub s: At,
	pub q: At,
	pub f: Upper,
	/// the smallest and the largest code
	pub range: (f32, f32),
	/// room for weights and codes `[n][k]` and errors `[n][128]`
	pub wp: At,
	pub qp: At,
	pub e: At,
}

/// One matrix or several for [`Steps::trellis`]: weights `[..][k]`, scales, feedback, and where the
/// codes (a byte a weight), the levels and the errors go.
pub struct Trellis {
	pub w: At,
	pub s: At,
	/// `[k][k]` and `[k]`; with `each`, those of the next matrix follow every `per` rows
	pub m: At,
	pub d: At,
	pub each: bool,
	pub per: usize,
	pub k: usize,
	pub q: At,
	pub c: At,
	pub e: At,
	/// `[groups][cr]`: the rows of each group, the chain's last row first
	pub rows: At,
	pub groups: usize,
	pub cr: usize,
}

/// Columns that [`Steps::feedback`] factors at once (`chol.glsl`).
pub const FACTOR: usize = 128;

/// Second moments for [`Steps::feedback`], and where its results and what it works in are.
pub struct Moments {
	pub k: usize,
	pub h: At,
	pub order: At,
	pub m: At,
	pub d: At,
	pub r: At,
	/// `[FACTOR][FACTOR]`
	pub l: At,
	pub x: At,
	/// `[k][FACTOR]`
	pub l21: At,
}

/// A matrix for [`Steps::chain`]: `n` rows of `k` weights.
pub struct Chains {
	pub n: usize,
	pub k: usize,
	/// a scale a row
	pub s: At,
	/// the feedback `[k][k]` and `[k]`
	pub m: At,
	pub d: At,
	/// room for a chain's feedback `[n][k / 32]`
	pub t: At,
	/// where the codes go, a byte a weight
	pub c: At,
	/// the weights `[n][k]` in the encoder's order, of which the errors are left
	pub e: At,
	/// by the groups' size `cr`: the rows of each group `[groups][cr]`, the chain's last row first,
	/// how many groups, `cr`
	pub rows: Vec<(At, usize, usize)>,
}

/// What both searches need.
pub struct Seek {
	pub n: usize,
	pub k: usize,
	pub q: At,
	pub s: At,
	pub z: At,
	pub p: At,
	/// the columns to visit
	pub order: At,
	pub steps: usize,
	pub range: (f32, f32),
}

/// What of the arena is taken.
#[derive(Clone)]
pub struct Mark(Vec<u64>);

/// With a value here every piece of the arena is followed by a zone of [`ZONE`] bytes of it, and
/// [`Gpu::run`] fails if its kernels wrote to one. Kernels take addresses and the arena is a few
/// large buffers, so the card itself reports nothing that stays within them. Two runs with different
/// values show reads there: they give other results. This crate's own tests always have zones.
pub static GUARD: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
/// (more than a row of any matrix or of logits, so that what leaves out columns is seen too)
const ZONE: u64 = 1 << 20;

fn guard() -> Option<u32> {
	// (NaN as f32 and as f16)
	(GUARD.get().copied()).or(cfg!(test).then_some(0x7fff_7fff))
}

pub struct Gpu {
	card: Card,
	pipes: HashMap<(Kernel, Vec<u32>), Pipe>,
	arena: Vec<Buf>,
	used: Mark,
	/// Zones of [`GUARD`]: the block of the arena, where in it, and the bytes of the piece before
	zones: Vec<(usize, u64, u64)>,
	/// two for each direction
	up: [Buf; 2],
	down: [Buf; 2],
	/// seconds the card computed
	pub busy: f64,
	/// Where to: per kernel (the first of a step), if this is there. Every step is timed by
	/// itself then.
	pub shares: Option<HashMap<(Kernel, Vec<u32>), f64>>,
	/// Dense matrices are encoded chain by chain ([`Steps::chain`]) where their width allows it:
	/// the same search several times as fast, whose sums are rounded differently, so that some codes
	/// are others.
	pub chains: bool,
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
	// SAFETY: plain values, read as bytes
	unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

/// Copy on several cores.
fn copy(from: &[u8], to: &mut [u8]) {
	const PART: usize = 1 << 20;
	assert_eq!(from.len(), to.len());
	let (n, p) = (from.len(), to.as_mut_ptr() as usize);
	quant::par_for(n.div_ceil(PART), |i| {
		let r = i * PART..((i + 1) * PART).min(n);
		// SAFETY: every part is one task's
		unsafe {
			let to = (p as *mut u8).add(r.start);
			std::ptr::copy_nonoverlapping(from[r.clone()].as_ptr(), to, r.len());
		}
	});
}

impl Gpu {
	/// The discrete GPU, with as much of its memory as there is, within limits.
	pub fn new() -> Result<Gpu, String> {
		let card = Card::new(None)?;
		let mut g = Gpu {
			arena: Vec::new(),
			used: Mark(Vec::new()),
			zones: Vec::new(),
			up: [
				card.buf(STAGE as u64, Mem::HostWc)?,
				card.buf(STAGE as u64, Mem::HostWc)?,
			],
			down: [
				card.buf(STAGE as u64, Mem::HostCached)?,
				card.buf(STAGE as u64, Mem::HostCached)?,
			],
			pipes: HashMap::new(),
			busy: 0.0,
			shares: None,
			chains: false,
			card,
		};
		let room = g.card.vram().left(vram::reserve(RESERVE));
		if room < LEAST {
			return Err(format!(
				"{}: {} MiB of VRAM free, the build needs {}",
				g.card.name,
				room >> 20,
				LEAST >> 20
			));
		}
		let mut left = room.min(MOST);
		while left >= 1 << 28 {
			let n = left.min(BLOCK);
			g.arena.push(g.card.buf(n, Mem::Vram)?);
			g.used.0.push(0);
			left -= n;
		}
		Ok(g)
	}

	pub fn name(&self) -> &str {
		&self.card.name
	}

	pub fn card(&self) -> &Card {
		&self.card
	}

	/// Another application was given memory that this process holds, so Windows has moved some of it
	/// to RAM.
	pub fn crowded(&self) -> bool {
		self.card.vram().crowded()
	}

	/// Whether a failure may go away with a new [`Gpu`]: the device is lost, or another application
	/// had the memory.
	pub fn may_pass(&self) -> bool {
		self.card.is_lost()
			|| self.arena.iter().map(|b| b.size).sum::<u64>() < MOST.min(vram::cap())
	}

	/// Free a buffer of the card's that is not of the arena, after a loss too.
	pub fn release(&self, b: Buf) {
		self.card.settle();
		self.card.free(b);
	}

	pub fn mark(&self) -> Mark {
		self.used.clone()
	}

	/// Give back everything that was taken.
	pub fn clear(&mut self) {
		self.used.0.fill(0);
	}

	/// Give back what was taken since `m`.
	pub fn reset(&mut self, m: &Mark) {
		self.used = m.clone();
	}

	/// The largest free piece, in bytes, and all that is free.
	pub fn free(&self) -> (u64, u64) {
		let f = self.arena.iter().zip(&self.used.0).map(|(b, u)| b.size - u);
		(f.clone().max().unwrap_or(0), f.sum())
	}

	/// Room for `n` values of 4 bytes.
	pub fn alloc(&mut self, n: usize) -> Result<At, String> {
		let size = (4 * n as u64).next_multiple_of(256);
		let zone = guard().map_or(0, |_| ZONE);
		for (i, (&buf, used)) in self.arena.iter().zip(&mut self.used.0).enumerate() {
			if buf.size - *used >= size + zone {
				let off = *used;
				*used += size + zone;
				if let Some(v) = guard() {
					// (what was given back since, and is taken again now)
					self.zones.retain(|z| z.0 != i || z.1 + ZONE <= off);
					self.zones.push((i, off + size, size));
					let at = At {
						buf,
						off: off + size,
					};
					self.upload(at, &vec![v; ZONE as usize / 4])?;
				}
				return Ok(At { buf, off });
			}
		}
		Err(format!(
			"{}: no room for {} MiB of VRAM",
			self.card.name,
			size >> 20
		))
	}

	/// Whether all zones of [`GUARD`] still have its value.
	fn intact(&mut self, s: &Steps) -> Result<(), String> {
		let Some(v) = guard() else {
			return Ok(());
		};
		let used = &self.used.0;
		self.zones.retain(|z| z.1 + ZONE <= used[z.0]);
		for zones in self.zones.chunks(STAGE / ZONE as usize) {
			let to = self.down[0];
			let part = |(n, z): (usize, &(usize, u64, u64))| {
				(self.arena[z.0], to, vec![(z.1, n as u64 * ZONE, ZONE)])
			};
			let parts: Vec<_> = zones.iter().enumerate().map(part).collect();
			self.card.run_copy(&parts)?;
			let all = to.slice::<u32>(zones.len() * ZONE as usize / 4);
			for (z, (.., size)) in all.chunks(ZONE as usize / 4).zip(zones) {
				let n = z.iter().filter(|&&x| x != v).count();
				if n > 0 {
					let at = 4 * z.iter().position(|&x| x != v).unwrap_or(0);
					let ks: Vec<_> = s.0.iter().flatten().map(|o| (o.k, &o.spec)).collect();
					return Err(format!(
						"{n} values written behind a piece of {size} bytes, the first {at} bytes behind it, by one of {ks:?}"
					));
				}
			}
		}
		Ok(())
	}

	/// Write `v` (4-byte values) to `to`.
	pub fn upload<T: Copy>(&mut self, to: At, v: &[T]) -> Result<(), String> {
		let b = bytes(v);
		let mut jobs: [Option<Job>; 2] = [None, None];
		for (i, part) in b.chunks(STAGE).enumerate() {
			if let Some(j) = jobs[i & 1].take() {
				j.wait()?;
			}
			let s = self.up[i & 1];
			copy(part, s.slice::<u8>(part.len()));
			let r = (0, to.off + (i * STAGE) as u64, part.len() as u64);
			let j = self.card.record_copy(&[(s, to.buf, vec![r])])?;
			j.submit()?;
			jobs[i & 1] = Some(j);
		}
		jobs.into_iter()
			.flatten()
			.try_for_each(|j| j.wait().map(|_| ()))
	}

	/// [`Gpu::upload`] to new room.
	pub fn put<T: Copy>(&mut self, v: &[T]) -> Result<At, String> {
		let a = self.alloc(size_of_val(v).div_ceil(4))?;
		self.upload(a, v)?;
		Ok(a)
	}

	/// Copy from memory the card has imported.
	pub fn fetch(&mut self, c: &[(Buf, usize, At, usize)]) -> Result<(), String> {
		let c: Vec<_> = c
			.iter()
			.map(|&(b, at, to, n)| (b, to.buf, vec![(at as u64, to.off, n as u64)]))
			.collect();
		self.card.run_copy(&c).map(|_| ())
	}

	/// Read `v.len()` values from `from`.
	pub fn download_to<T: Copy>(&mut self, from: At, v: &mut [T]) -> Result<(), String> {
		let n = size_of_val(v);
		// SAFETY: plain values of any bits (the caller's kernels wrote them)
		let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n) };
		let send = |i: usize| -> Result<Option<Job>, String> {
			let at = i * STAGE;
			if at >= n {
				return Ok(None);
			}
			let r = (from.off + at as u64, 0, STAGE.min(n - at) as u64);
			let j = self
				.card
				.record_copy(&[(from.buf, self.down[i & 1], vec![r])])?;
			j.submit()?;
			Ok(Some(j))
		};
		let mut next = send(0)?;
		for (i, part) in b.chunks_mut(STAGE).enumerate() {
			let j = std::mem::replace(&mut next, send(i + 1)?);
			j.ok_or("no copy")?.wait()?;
			copy(self.down[i & 1].slice::<u8>(part.len()), part);
		}
		Ok(())
	}

	pub fn download<T: Copy + Default>(&mut self, from: At, n: usize) -> Result<Vec<T>, String> {
		let mut v = vec![T::default(); n];
		self.download_to(from, &mut v)?;
		Ok(v)
	}

	/// Run the steps and wait for the last.
	pub fn run(&mut self, s: &Steps) -> Result<(), String> {
		for o in s.0.iter().flatten() {
			let key = (o.k, o.spec.clone());
			if !self.pipes.contains_key(&key) {
				let p = self.card.pipe(o.k.code(), &o.spec)?;
				self.pipes.insert(key, p);
			}
		}
		let steps: Vec<Vec<Disp>> =
			s.0.iter()
				.map(|s| {
					s.iter()
						.map(|o| Disp {
							pipe: &self.pipes[&(o.k, o.spec.clone())],
							bufs: Vec::new(),
							push: o.push.clone(),
							grid: o.grid,
							args: None,
						})
						.collect()
				})
				.collect();
		let mut jobs = Vec::new();
		let (mut from, mut cost) = (0, 0.0);
		for (i, st) in s.0.iter().enumerate() {
			cost += st.iter().map(|o| o.cost).sum::<f64>();
			if cost > JOB || i + 1 == s.0.len() {
				let part: Vec<&[Disp]> = steps[from..=i].iter().map(|v| &v[..]).collect();
				let j = self.card.record_steps(&part, 1, self.shares.is_some())?;
				j.submit()?;
				jobs.push((j, from));
				(from, cost) = (i + 1, 0.0);
			}
		}
		for (j, from) in &jobs {
			self.busy += j.wait()?;
			if let Some(sh) = &mut self.shares {
				for (st, t) in s.0[*from..].iter().zip(j.marks()?) {
					if let Some(o) = st.first() {
						*sh.entry((o.k, o.spec.clone())).or_default() += t;
					}
				}
			}
		}
		self.intact(s)
	}

	/// `x^T x` `[k][k]` of the rows `x`, after their Hadamard transform with `rot`.
	pub fn moments(&mut self, x: &[f32], k: usize, rot: bool) -> Result<Vec<f32>, String> {
		let m = self.mark();
		let h = self.alloc(k * k)?;
		self.run(Steps::default().el(El::Zero, [None, None, Some(h), None], [k, k], [0, 0]))?;
		let rows = (512 << 20) / (4 * k);
		let a = self.alloc(rows.min(x.len() / k) * k)?;
		for x in x.chunks(rows * k) {
			let n = x.len() / k;
			self.upload(a, x)?;
			let mut s = Steps::default();
			if rot {
				s.hadamard(a, a, n, k, false);
			}
			s.gram(a, h, n, k);
			self.run(&s)?;
		}
		let h = self.download(h, k * k);
		self.reset(&m);
		h
	}

	/// The encoder's feedback from the second moments `h` `[k][k]` (their lower triangle), as
	/// [`crate::qwen4::trellis::Feedback::new`] makes it with the first of the `ridges` that is
	/// enough: `[k][k]` and `[k]`.
	pub fn feedback(&mut self, h: At, k: usize, ridges: &[f32]) -> Result<[At; 2], String> {
		let (m, d) = (self.alloc(k * k)?, self.alloc(k)?);
		let mark = self.mark();
		let order = crate::qwen4::trellis::order(k);
		let order: Vec<u32> = order.iter().map(|&c| c as u32).collect();
		let j = Moments {
			k,
			h,
			order: self.put(&order)?,
			m,
			d,
			r: self.alloc(k * k)?,
			l: self.alloc(FACTOR * FACTOR)?,
			x: self.alloc(FACTOR * FACTOR)?,
			l21: self.alloc(k * FACTOR)?,
		};
		let mut s = Steps::default();
		s.el(El::Zero, [None, None, Some(d), None], [1, k], [0, 0]);
		s.then().el(
			El::AddDiagonal,
			[Some(d), Some(h), Some(d), None],
			[1, k],
			[0, 0],
		);
		self.run(&s)?;
		let diagonal: Vec<f32> = self.download(d, k)?;
		let mean = diagonal.iter().map(|&v| v as f64).sum::<f64>() / k as f64;
		for ridge in ridges {
			// (1 in the mean, so that the factor is well within f16)
			let how = match mean > 0.0 {
				true => ((1.0 / mean) as f32, *ridge),
				false => (0.0, 1.0),
			};
			self.run(Steps::default().feedback(&j, how))?;
			let mut v: Vec<f32> = self.download(d, k)?;
			if v.iter().all(|v| v.is_finite() && *v > 0.0) {
				let mean = v.iter().sum::<f32>() / k as f32;
				v.iter_mut().for_each(|v| *v /= mean);
				self.upload(d, &v)?;
				self.reset(&mark);
				return Ok([m, d]);
			}
		}
		Err(format!("moments of {k} columns are not positive"))
	}

	/// `f` in VRAM.
	pub fn factor(&mut self, f: &Factor) -> Result<Upper, String> {
		let u: Vec<f32> = f.x.iter().rev().copied().collect();
		let dead = |&p: &u32| p | (f.dead[p as usize] as u32) << 31;
		let perm: Vec<u32> = f.perm.iter().map(dead).collect();
		Ok(Upper {
			k: f.k,
			u: self.put(&u)?,
			perm: self.put(&perm)?,
		})
	}

	/// [`crate::gptq::gptq_range`] with one scale a row.
	pub fn gptq(
		&mut self,
		w: &[f32],
		f: &Factor,
		s: &[f32],
		lo: f32,
		hi: f32,
	) -> Result<Vec<i8>, String> {
		let (n, k) = (s.len(), f.k);
		let m = self.mark();
		let j = Gptq {
			n,
			w: self.put(w)?,
			s: self.put(s)?,
			q: self.alloc(n * k)?,
			f: self.factor(f)?,
			range: (lo, hi),
			wp: self.alloc(n * k)?,
			qp: self.alloc(n * k)?,
			e: self.alloc(n * 128)?,
		};
		let mut st = Steps::default();
		st.gptq(std::slice::from_ref(&j));
		st.el(
			El::Bytes,
			[Some(j.q), None, Some(j.wp), None],
			[n * k / 4, 1],
			[0, 0],
		);
		self.run(&st)?;
		let q = self.download(j.wp, n * k);
		self.reset(&m);
		q
	}
}

impl Drop for Gpu {
	fn drop(&mut self) {
		// (after a loss nothing is freed before the device is idle)
		self.card.settle();
		for (_, p) in self.pipes.drain() {
			self.card.drop_pipe(p);
		}
		for b in self.arena.drain(..).chain(self.up).chain(self.down) {
			self.card.free(b);
		}
	}
}

/// The factors of many small Hessians `[k][k]` one after the other in `h`, on the cores, one a
/// core. None for those that are all zero.
pub fn factors(h: &[f32], k: usize, damp: f32) -> Result<Vec<Option<Factor>>, String> {
	let n = h.len() / (k * k);
	let out: Vec<_> = (0..n).map(|_| std::sync::Mutex::new(Ok(None))).collect();
	quant::par_for(n, |i| {
		let h = &h[i * k * k..][..k * k];
		if h.iter().step_by(k + 1).all(|&d| d == 0.0) {
			return;
		}
		*out[i].lock().unwrap() = small(h.to_vec(), k, damp).map(Some);
	});
	out.into_iter().map(|o| o.into_inner().unwrap()).collect()
}

/// [`crate::gptq::factor`] on this core, with `damp` times the mean of the diagonal added first.
fn small(mut h: Vec<f32>, k: usize, damp: f32) -> Result<Factor, String> {
	let d = (0..k).map(|i| h[i * (k + 1)]).sum::<f32>() / k as f32 * damp;
	(0..k).for_each(|i| h[i * (k + 1)] += d);
	let mut p = crate::gptq::prepare_by(h, k, |n, f| (0..n).for_each(f));
	let mut a: Vec<f64> = p.hr.iter().map(|&v| v as f64).collect();
	la::factor_inverse(&mut a, k)?;
	p.hr.clear();
	Ok(p.finish(a.iter().map(|&v| v as f32).collect()))
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The products of matrices of several sizes, both ways B is stored: small whole numbers, whose
	/// sums are exact; what is not of the result stays.
	#[test]
	fn half_products_are_whole() {
		let Ok(mut g) = Gpu::new() else {
			eprintln!("no card: skipped");
			return;
		};
		let whole = |i: usize, by: usize| ((i.wrapping_mul(by) >> 7) as i32 % 5 - 2) as f32;
		for ([m, n, k], more) in [([16, 16, 16], 0), ([64, 208, 48], 16), ([176, 80, 208], 32)] {
			for tb in [false, true] {
				let mark = g.mark();
				let (la, lb, lc) = (k + more, more + if tb { n } else { k }, n + more);
				let a: Vec<f32> = (0..m * la).map(|i| whole(i, 40503)).collect();
				let rows = if tb { k } else { n };
				let b: Vec<f32> = (0..rows * lb).map(|i| whole(i, 7919)).collect();
				let (pa, pb) = (g.put(&a).unwrap(), g.put(&b).unwrap());
				let pc = g.put(&vec![-7f32; m * lc]).unwrap();
				let mut s = Steps::default();
				s.gemm_half((pa, la), (pb, lb), (pc, lc), [m, n, k], tb);
				g.run(&s).unwrap();
				let got: Vec<f32> = g.download(pc, m * lc).unwrap();
				for (i, got) in got.iter().enumerate() {
					let (i, j) = (i / lc, i % lc);
					let at = |t: usize| b[if tb { t * lb + j } else { j * lb + t }];
					let want = match j < n {
						true => (0..k).map(|t| a[i * la + t] * at(t)).sum(),
						false => -7.0,
					};
					assert_eq!(*got, want, "{m} {n} {k} {tb}: {i}, {j}");
				}
				g.reset(&mark);
			}
		}
	}

	/// Every position and row, also where the last run of positions is not full: small whole
	/// numbers, whose sums are exact.
	#[test]
	fn products_cover_every_position() {
		let Ok(mut g) = Gpu::new() else {
			eprintln!("no card: skipped");
			return;
		};
		let (rows, k) = (512, 192);
		let whole = |i: usize, by: usize| (i.wrapping_mul(by) >> 7) as i32 % 5 - 2;
		for n in [1, 64, 1000, 1024, 2100] {
			let m = g.mark();
			let x: Vec<f32> = (0..n * k).map(|i| whole(i, 40503) as f32).collect();
			let w: Vec<f32> = (0..rows * k).map(|i| whole(i, 7919) as f32).collect();
			let mut h = vec![0u16; w.len()];
			quant::f32_to_f16_slice(&w, &mut h);
			let all = n.next_multiple_of(64);
			let (xb, yb) = (g.alloc(all * k).unwrap(), g.alloc(all * rows).unwrap());
			g.upload(xb, &x).unwrap();
			let wb = g.put(&h).unwrap();
			let mut s = Steps::default();
			s.mul(xb, wb, yb, [n, rows, k]);
			g.run(&s).unwrap();
			let got: Vec<f32> = g.download(yb, n * rows).unwrap();
			for t in 0..n {
				for r in 0..rows {
					let p = x[t * k..][..k].iter().zip(&w[r * k..][..k]);
					let want: f32 = p.map(|(a, b)| a * b).sum();
					assert_eq!(got[t * rows + r], want, "{n} positions: {t}, row {r}");
				}
			}
			g.reset(&m);
		}
	}
}
