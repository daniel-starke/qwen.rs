//! The PLE layer's n-gram embedding: 8 hash heads each for the bigram and
//! the trigram ending at a token, 16 rows of 160 BF16 from one 320M-row table
//! (95 GB), concatenated to the token's 2560-wide embedding.
//!
//! The ids follow `Qwen4ExpTextNGramEmbedding`: the n-gram's tokens times
//! per-position odd multipliers, XORed, modulo a distinct prime per head,
//! plus the head's offset. Tokens before the start or across an `eos` read
//! as `eos`. The multipliers and primes are derived from the configuration
//! (`seed` 1234, layer 0 of the PLE layers) exactly as the reference does;
//! the checkpoint stores them too (`layer_multipliers`,
//! `ngram_heads_vocab_sizes`, `ngram_heads_offsets`), which the builder
//! checks against.
//!
//! The table is one row-major BF16 file (the build's `ngram` step), read per token
//! with positional reads: 16 x 320 B per token.

use crate::filemap::FileMap;
use crate::filemap::ReadAt;
use std::sync::Arc;

pub const N: usize = 3;
pub const HEADS_PER: usize = 8;
pub const HEADS: usize = (N - 1) * HEADS_PER;
pub const DIM: usize = 160;
const VOCAB_BASE: u64 = 20_000_000;
const SEED: u64 = 1234;

/// Multipliers, head sizes and offsets of one PLE layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Hash {
	pub mult: [i64; N],
	pub sizes: [i64; HEADS],
	pub offs: [i64; HEADS],
}

fn splitmix64(v: u64) -> u64 {
	let v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
	let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
	if v < 2 {
		return false;
	}
	if v.is_multiple_of(2) {
		return v == 2;
	}
	let mut d = 3;
	while d * d <= v {
		if v.is_multiple_of(d) {
			return false;
		}
		d += 2;
	}
	true
}

impl Hash {
	/// The hash of PLE layer `ple_index` (0 for the model's one PLE layer)
	/// for a token vocabulary of `vocab`.
	pub fn new(vocab: u64, ple_index: u64) -> Hash {
		Hash::with_base(vocab, VOCAB_BASE, ple_index)
	}

	/// [`Hash::new`] for a model whose heads take the primes from `base` on
	/// (`ngram_vocab_size_base`).
	pub fn with_base(vocab: u64, base: u64, ple_index: u64) -> Hash {
		let half = ((i64::MAX as u64) / vocab.max(1) / 2).max(1);
		let seed = SEED.wrapping_add(10007u64.wrapping_mul(ple_index));
		let mut mult = [0i64; N];
		for (i, m) in mult.iter_mut().enumerate() {
			let v = seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1));
			*m = (2 * (splitmix64(v) % half) + 1) as i64;
		}
		let mut sizes = [0i64; HEADS];
		let mut offs = [0i64; HEADS];
		let mut p = base - 1;
		// global head g takes the (g + 1)-th prime after base - 1
		for _ in 0..ple_index as usize * HEADS {
			p += 1;
			while !is_prime(p) {
				p += 1;
			}
		}
		let mut total = 0i64;
		for h in 0..HEADS {
			p += 1;
			while !is_prime(p) {
				p += 1;
			}
			sizes[h] = p as i64;
			offs[h] = total;
			total += p as i64;
		}
		Hash { mult, sizes, offs }
	}

	/// Rows of the table (incl. padding to 128) a layer's heads span.
	pub fn rows(&self) -> u64 {
		let t = (self.offs[HEADS - 1] + self.sizes[HEADS - 1]) as u64;
		t.div_ceil(128) * 128
	}

	/// The 16 row ids of the token whose n-gram tokens are `s[0]` (itself),
	/// `s[1]` (previous), `s[2]`.
	pub fn ids(&self, s: [u32; N]) -> [u64; HEADS] {
		let m = |i: usize| (s[i] as i64).wrapping_mul(self.mult[i]);
		let bi = m(0) ^ m(1);
		let tri = bi ^ m(2);
		let mut out = [0u64; HEADS];
		for h in 0..HEADS {
			let x = if h < HEADS_PER { bi } else { tri };
			out[h] = (x.rem_euclid(self.sizes[h]) + self.offs[h]) as u64;
		}
		out
	}
}

/// The n-gram context carried from token to token (part of the run state):
/// the two previous tokens and how many tokens since the last `eos` (capped
/// at 2), so a prefix cache snapshot restores it exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ctx {
	pub prev: [u32; N - 1],
	pub seg: u8,
}

impl Ctx {
	pub fn new(eos: u32) -> Ctx {
		Ctx {
			prev: [eos; N - 1],
			seg: 0,
		}
	}

	/// The n-gram tokens of `tok` (itself first), then advance past it.
	pub fn push(&mut self, tok: u32, eos: u32) -> [u32; N] {
		let s = [
			tok,
			if self.seg >= 1 { self.prev[0] } else { eos },
			if self.seg >= 2 { self.prev[1] } else { eos },
		];
		self.prev = [tok, self.prev[0]];
		self.seg = if tok == eos { 0 } else { (self.seg + 1).min(2) };
		s
	}
}

/// The table file: rows of `dim` BF16.
pub struct Table {
	f: std::fs::File,
	path: std::path::PathBuf,
	dim: usize,
	pub rows: u64,
	/// [`Table::gather`]'s reader threads, started on first use
	readers: std::sync::Mutex<Readers>,
	/// the file for [`Table::gather_many`], mapped on first use
	map: std::sync::OnceLock<Option<Arc<FileMap>>>,
}

/// A part of a [`Table::gather`]: rows from `at` (in rows of the gather).
struct Job {
	rows: Vec<u64>,
	at: usize,
	/// copy from here instead of reading the file
	map: Option<Arc<FileMap>>,
	done: std::sync::mpsc::Sender<(usize, Result<Vec<u16>, String>)>,
}

/// Persistent reader threads, each with its own handle of the table (one
/// a decode step started 16 threads that each opened the file: ~7800
/// short-lived threads in a few minutes of a Zed loop). They exit when the
/// table is dropped (the queue's sender with it).
struct Readers {
	tx: std::sync::mpsc::Sender<Job>,
	rx: std::sync::Arc<std::sync::Mutex<std::sync::mpsc::Receiver<Job>>>,
	n: usize,
}

/// A [`Table::gather`] in flight ([`Table::gather_async`]).
pub struct Pending {
	rx: std::sync::mpsc::Receiver<(usize, Result<Vec<u16>, String>)>,
	parts: usize,
	len: usize,
	dim: usize,
}

impl Pending {
	/// Wait for every part; the embeddings `[t][HEADS * dim]`.
	pub fn wait(self) -> Result<Vec<u16>, String> {
		let mut out = vec![0u16; self.len * self.dim];
		let mut err = Ok(());
		for _ in 0..self.parts {
			let (at, r) = self
				.rx
				.recv()
				.map_err(|_| "n-gram reader panicked".to_string())?;
			match r {
				Ok(v) => out[at * self.dim..][..v.len()].copy_from_slice(&v),
				Err(e) => err = Err(e),
			}
		}
		err.map(|_| out)
	}
}

impl Table {
	/// Flash-Next's table, rows of [`DIM`].
	pub fn open(path: &std::path::Path) -> Result<Table, String> {
		Table::with_dim(path, DIM)
	}

	pub fn with_dim(path: &std::path::Path, dim: usize) -> Result<Table, String> {
		let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
		let len = f.metadata().map_err(|e| e.to_string())?.len();
		if len % (dim as u64 * 2) != 0 {
			return Err(format!("{}: not rows of {dim} BF16", path.display()));
		}
		let (tx, rx) = std::sync::mpsc::channel();
		Ok(Table {
			f,
			path: path.to_path_buf(),
			dim,
			rows: len / (dim as u64 * 2),
			readers: std::sync::Mutex::new(Readers {
				tx,
				rx: std::sync::Arc::new(std::sync::Mutex::new(rx)),
				n: 0,
			}),
			map: Default::default(),
		})
	}

	/// Row `r` as BF16 bits, `out` as long as a row.
	pub fn row(&self, r: u64, out: &mut [u16]) -> Result<(), String> {
		assert_eq!(out.len(), self.dim);
		Self::row_from(&self.f, self.rows, r, out)
	}

	/// Row `r` of a table whose rows are as long as `out`.
	fn row_from(f: &std::fs::File, rows: u64, r: u64, out: &mut [u16]) -> Result<(), String> {
		if r >= rows {
			return Err(format!("n-gram row {r} past the table's {rows}"));
		}
		let mut b = vec![0u8; out.len() * 2];
		let (mut done, b_len) = (0, b.len() as u64);
		while done < b.len() {
			let n = f
				.seek_read(&mut b[done..], r * b_len + done as u64)
				.map_err(|e| format!("n-gram table: {e}"))?;
			if n == 0 {
				return Err("n-gram table: short read".into());
			}
			done += n;
		}
		for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
			*o = u16::from_le_bytes([c[0], c[1]]);
		}
		Ok(())
	}

	/// The embeddings `[t][HEADS * dim]` (BF16 bits) of `ids` `[t][HEADS]`,
	/// read in `threads` parts (NVMe reads overlap), each by a reader with
	/// its own handle: Windows runs synchronous reads of one handle one at a
	/// time, so through a shared one the threads overlapped nothing (65536
	/// cold rows 6.5 s).
	pub fn gather(&self, ids: &[[u64; HEADS]], threads: usize) -> Result<Vec<u16>, String> {
		self.gather_async(ids, threads)?.wait()
	}

	/// [`Self::gather`], the reads queued to the readers; wait with
	/// [`Pending::wait`].
	pub fn gather_async(&self, ids: &[[u64; HEADS]], threads: usize) -> Result<Pending, String> {
		self.queue(ids, threads, None)
	}

	/// The same for the thousands of rows of a prefill: through a mapping of the
	/// file, which takes a quarter of the time for rows on disk and next to none
	/// for cached ones.
	pub fn gather_many(&self, ids: &[[u64; HEADS]], threads: usize) -> Result<Pending, String> {
		let map = self.map.get_or_init(|| FileMap::new(&self.f).map(Arc::new));
		self.queue(ids, threads, map.clone())
	}

	fn queue(
		&self,
		ids: &[[u64; HEADS]],
		threads: usize,
		map: Option<Arc<FileMap>>,
	) -> Result<Pending, String> {
		let threads = threads.max(1);
		let rows: Vec<u64> = ids.iter().flatten().copied().collect();
		let per = rows.len().div_ceil(threads).max(1);
		let (done, rx) = std::sync::mpsc::channel();
		let mut parts = 0;
		let mut rd = self.readers.lock().unwrap();
		while rd.n < threads {
			let (q, path) = (rd.rx.clone(), self.path.clone());
			let (nrows, dim) = (self.rows, self.dim);
			std::thread::Builder::new()
				.name("ngram-read".into())
				.spawn(move || Self::reader(q, path, nrows, dim))
				.map_err(|e| format!("n-gram reader: {e}"))?;
			rd.n += 1;
		}
		for (i, part) in rows.chunks(per).enumerate() {
			rd.tx
				.send(Job {
					rows: part.to_vec(),
					at: i * per,
					map: map.clone(),
					done: done.clone(),
				})
				.map_err(|_| "n-gram readers stopped".to_string())?;
			parts += 1;
		}
		Ok(Pending {
			rx,
			parts,
			len: rows.len(),
			dim: self.dim,
		})
	}

	/// `rows` of a mapped table of `n`, side by side in `out`.
	fn rows_from(m: &FileMap, n: u64, rows: &[u64], out: &mut [u16]) -> Result<(), String> {
		if let Some(r) = rows.iter().find(|&&r| r >= n) {
			return Err(format!("n-gram row {r} past the table's {n}"));
		}
		let dim = out.len() / rows.len().max(1);
		let at = |r: u64| r as usize * dim * 2;
		m.prefetch(rows.iter().map(|&r| (at(r), dim * 2)));
		for (&r, out) in rows.iter().zip(out.chunks_exact_mut(dim)) {
			let b = &m.bytes()[at(r)..][..dim * 2];
			for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
				*o = u16::from_le_bytes([c[0], c[1]]);
			}
		}
		Ok(())
	}

	/// One reader: takes jobs from the queue until the table is dropped.
	fn reader(
		q: std::sync::Arc<std::sync::Mutex<std::sync::mpsc::Receiver<Job>>>,
		path: std::path::PathBuf,
		nrows: u64,
		dim: usize,
	) {
		let f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()));
		loop {
			let Ok(job) = q.lock().unwrap().recv() else {
				return;
			};
			let r = f.as_ref().map_err(|e| e.clone()).and_then(|f| {
				let mut out = vec![0u16; job.rows.len() * dim];
				if let Some(m) = &job.map {
					Self::rows_from(m, nrows, &job.rows, &mut out)?;
					return Ok(out);
				}
				for (&r, o) in job.rows.iter().zip(out.chunks_exact_mut(dim)) {
					Self::row_from(f, nrows, r, o)?;
				}
				Ok(out)
			});
			// the gather may have been dropped (its result unused)
			let _ = job.done.send((job.at, r));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn ctx_matches_the_reference_shift() {
		// shifts of [eos, eos] ++ ids, eos resetting the segment
		let eos = 9;
		let ids = [1u32, 2, 9, 3, 4, 5];
		let mut c = Ctx::new(eos);
		let got: Vec<[u32; 3]> = ids.iter().map(|&t| c.push(t, eos)).collect();
		assert_eq!(
			got,
			vec![
				[1, 9, 9],
				[2, 1, 9],
				[9, 2, 1],
				[3, 9, 9],
				[4, 3, 9],
				[5, 4, 3]
			]
		);
	}

	#[test]
	fn both_ways_of_reading_give_the_same_rows() {
		let p = std::env::temp_dir().join(format!("qwen-ngram-{}.bin", std::process::id()));
		let (rows, dim) = (5000u64, 8usize);
		let b: Vec<u8> = (0..rows as usize * dim)
			.flat_map(|i| (i as u16).to_le_bytes())
			.collect();
		std::fs::write(&p, b).unwrap();
		let t = Table::with_dim(&p, dim).unwrap();
		let ids: Vec<[u64; HEADS]> = (0..100)
			.map(|i| std::array::from_fn(|k| (i * 977 + k as u64 * 1999 + 4999) % rows))
			.collect();
		let want = t.gather(&ids, 3).unwrap();
		assert_eq!(want[0], (4999 * dim) as u16);
		assert_eq!(t.gather_many(&ids, 7).unwrap().wait().unwrap(), want);
		let past = t.gather_many(&[[rows; HEADS]], 1).unwrap().wait();
		assert!(past.unwrap_err().contains("past the table"));
		drop(t);
		let _ = std::fs::remove_file(&p);
	}

	#[test]
	fn hash_of_layer_zero_is_stable() {
		let h = Hash::new(248320, 0);
		// the first heads take the primes after 20M
		assert_eq!(h.sizes[0], 20_000_003);
		assert!(h.mult.iter().all(|m| m % 2 == 1 && *m > 0));
		assert_eq!(h.offs[1], h.sizes[0]);
	}

	#[test]
	fn the_base_moves_the_heads_only() {
		// Qwen4-35B-A3B: the first primes after 10M, the same multipliers
		let h = Hash::with_base(248320, 10_000_000, 0);
		assert_eq!(h.sizes[..2], [10_000_019, 10_000_079]);
		assert_eq!(h.mult, Hash::new(248320, 0).mult);
	}

	/// The ids of `flash_ref.py --dump` (`QWEN_TEST_NGRAM_IDS`, its
	/// `ngram_ids.i64`) for its prompt (`QWEN_TEST_IDS`, the `ids.txt` it
	/// read): `cargo test --release -p npu flash::ngram -- --ignored`.
	#[test]
	#[ignore]
	fn ids_match_the_torch_reference() {
		let file = |var: &str| std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
		let ids: Vec<u32> = std::fs::read_to_string(file("QWEN_TEST_IDS"))
			.unwrap()
			.split_whitespace()
			.map(|s| s.parse().unwrap())
			.collect();
		let want: Vec<u64> = std::fs::read(file("QWEN_TEST_NGRAM_IDS"))
			.unwrap()
			.chunks_exact(8)
			.map(|b| u64::from_le_bytes(b.try_into().unwrap()))
			.collect();
		let h = Hash::new(248320, 0);
		let mut c = Ctx::new(super::super::EOS);
		for (t, &tok) in ids.iter().enumerate() {
			let got = h.ids(c.push(tok, super::super::EOS));
			assert_eq!(&got[..], &want[t * HEADS..(t + 1) * HEADS], "token {t}");
		}
	}
}
