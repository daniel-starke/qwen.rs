//! The model's files in RAM and VRAM.
//!
//! Every file's dense part, all but the routed experts, goes to VRAM as it
//! is, in one buffer. VRAM is planned by allocation order: first the dense
//! parts ([`Files::open`]), then whatever else the engine keeps there, then
//! the experts' slots ([`Files::load`]), which take what is left.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use cardbuild::flash::refm::Dims;
use cardbuild::qwen4::layer::Code;
use cardbuild::qwen4::{self, layer};
use cardbuild::st::{parse_json, Checkpoint};
use offload::card::{Buf, Card, Job, Mem, Pages};
use offload::vram;
use quant::ltime::span;

use crate::config::Config;
use crate::experts::{Experts, Slots};
use crate::places::{rank, Places};

/// VRAM the plan leaves free for the driver and the desktop's next window
/// (`QWEN_VRAM_RESERVE_MB`).
pub const RESERVE: u64 = 512 << 20;
/// Threads that read layers.
const READERS: usize = 4;
/// Bytes of one read.
const READ: usize = 16 << 20;

/// A tensor in VRAM.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
	pub addr: u64,
	pub shape: Vec<usize>,
	/// `F32`, `I8` or `U8`
	pub dtype: String,
}

/// A file's dense part in VRAM.
pub struct Dense {
	card: Card,
	buf: Buf,
	tensors: HashMap<String, Tensor>,
	path: PathBuf,
	/// of the file's routed experts, if it has any
	code: Code,
	/// where it starts in the file, and its bytes
	at: u64,
	len: usize,
	/// the first bytes in RAM, once they were lent
	kept: Option<Buf>,
}

impl Dense {
	/// Room in VRAM for all of `f`, one file, but its routed experts.
	pub(crate) fn new(card: &Card, path: &Path, f: &Checkpoint) -> Result<Dense, String> {
		Dense::without(card, path, f, &["experts"])
	}

	/// Room for all of `f` but the tensors `skip`, which are before or behind all others.
	pub(crate) fn without(
		card: &Card,
		path: &Path,
		f: &Checkpoint,
		skip: &[&str],
	) -> Result<Dense, String> {
		let er = |e| format!("{}: {e}", path.display());
		let names: Vec<&str> = f.names().filter(|n| !skip.contains(n)).collect();
		let first = names.iter().filter_map(|n| f.offset(n)).min();
		let at = first.ok_or_else(|| er("no tensors".into()))?;
		let size = std::fs::metadata(path)
			.map_err(|e| er(e.to_string()))?
			.len();
		let behind = skip.iter().filter_map(|n| f.offset(n)).filter(|&o| o > at);
		let len = behind.min().unwrap_or(size).saturating_sub(at) as usize;
		if !at.is_multiple_of(Pages::ALIGN as u64) || len == 0 {
			return Err(er("its tensors do not start on a page".into()));
		}
		let buf = card.buf(len.next_multiple_of(Pages::ALIGN) as u64, Mem::Vram)?;
		let mut d = Dense {
			card: card.clone(),
			buf,
			tensors: HashMap::new(),
			path: path.to_path_buf(),
			code: layer::code(f)?,
			at,
			len,
			kept: None,
		};
		for n in names {
			let t = Tensor {
				addr: buf.addr + f.offset(n).unwrap_or(at) - at,
				shape: f.shape(n)?.to_vec(),
				dtype: f.dtype(n)?.to_string(),
			};
			d.tensors.insert(n.to_string(), t);
		}
		Ok(d)
	}

	/// Room for tensors (name, type, shape, bytes) that are made from those of the file `path`, for
	/// [`Dense::put`] and kernels to fill.
	pub(crate) fn made(
		card: &Card,
		path: &Path,
		all: Vec<(String, &str, Vec<usize>, usize)>,
	) -> Result<Dense, String> {
		let place = |n: usize| n.next_multiple_of(256);
		let len = all.iter().map(|t| place(t.3)).sum();
		let buf = card.buf(len as u64, Mem::Vram)?;
		let mut at = 0;
		let tensors = all.into_iter().map(|(n, dtype, shape, bytes)| {
			let t = Tensor {
				addr: buf.addr + at as u64,
				shape,
				dtype: dtype.to_string(),
			};
			at += place(bytes);
			(n, t)
		});
		Ok(Dense {
			card: card.clone(),
			buf,
			tensors: tensors.collect(),
			path: path.to_path_buf(),
			code: Code::Int4,
			at: 0,
			len,
			kept: None,
		})
	}

	/// The bytes of these tensors of [`Dense::made`].
	pub(crate) fn put(&self, all: &[(&str, Vec<u8>)]) -> Result<(), String> {
		let n: usize = all.iter().map(|t| t.1.len()).sum();
		let staged = self.card.buf(n.max(1) as u64, Mem::HostWc)?;
		let go = || {
			let (mut at, mut parts) = (0, Vec::new());
			for (name, b) in all {
				staged.slice::<u8>(n)[at..][..b.len()].copy_from_slice(b);
				let to = self.tensor(name)?.addr - self.buf.addr;
				parts.push((at as u64, to, b.len() as u64));
				at += b.len();
			}
			self.card.run_copy(&[(staged, self.buf, parts)])
		};
		let r = go();
		self.card.free(staged);
		r.map(|_| ())
	}

	pub fn tensor(&self, name: &str) -> Result<&Tensor, String> {
		let t = self.tensors.get(name);
		t.ok_or_else(|| format!("{}: no {name}", self.path.display()))
	}

	/// All of them, by name.
	pub fn tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
		self.tensors.iter().map(|(n, t)| (n.as_str(), t))
	}

	pub fn path(&self) -> &Path {
		&self.path
	}

	/// The code of the file's routed experts.
	pub fn code(&self) -> Code {
		self.code
	}

	/// Where it starts in its file.
	pub fn start(&self) -> u64 {
		self.at
	}

	/// Its bytes as they are in VRAM.
	pub fn download(&self) -> Result<Vec<u8>, String> {
		self.card.download(self.buf, self.len)
	}

	/// Its bytes in VRAM.
	pub(crate) fn size(&self) -> u64 {
		self.buf.size
	}

	/// Lets `f` have its first `bytes` in VRAM to work in, and puts back what was there. No job that reads
	/// them may be running.
	pub(crate) fn lend<T>(
		&mut self,
		bytes: u64,
		f: impl FnOnce(Buf) -> Result<T, String>,
	) -> Result<T, String> {
		let all = |n: u64| vec![(0, 0, n)];
		let kept = match self.kept.filter(|b| b.size >= bytes) {
			Some(b) => b,
			None => {
				self.kept.take().into_iter().for_each(|b| self.card.free(b));
				let b = self.card.buf(bytes, Mem::HostCached)?;
				if let Err(e) = self.card.run_copy(&[(self.buf, b, all(bytes))]) {
					self.card.free(b);
					return Err(e);
				}
				*self.kept.insert(b)
			}
		};
		let r = f(self.buf);
		let back = self.card.run_copy(&[(kept, self.buf, all(bytes))]);
		r.and_then(|v| back.map(|_| v))
	}

	pub(crate) fn read(&self) -> Result<Pages, String> {
		read_direct(&self.path, self.at, self.len)
	}

	/// Its bytes, as [`Dense::read`] gives them, to VRAM.
	pub(crate) fn fill(&self, p: &Pages) -> Result<(), String> {
		let staged = self.card.import(p.ptr(), p.bytes().len() as u64)?;
		let r = self
			.card
			.run_copy(&[(staged, self.buf, vec![(0, 0, self.buf.size)])]);
		self.card.free(staged);
		r.map(|_| ())
	}
}

impl Drop for Dense {
	fn drop(&mut self) {
		self.kept.take().into_iter().for_each(|b| self.card.free(b));
		self.card.free(self.buf);
	}
}

/// `n` bytes of a file from `at`, a page boundary, on, read into fresh pages
/// past the file cache, which would keep a second copy of everything.
pub fn read_direct(p: &Path, at: u64, n: usize) -> Result<Pages, String> {
	use std::io::{Read, Seek, SeekFrom};
	let er = |e: std::io::Error| format!("{}: {e}", p.display());
	let mut o = std::fs::OpenOptions::new();
	o.read(true);
	#[cfg(windows)]
	std::os::windows::fs::OpenOptionsExt::custom_flags(&mut o, 0x2000_0000); // FILE_FLAG_NO_BUFFERING
	let mut f = o.open(p).map_err(er)?;
	f.seek(SeekFrom::Start(at)).map_err(er)?;
	let mut b = Pages::new(n)?;
	let mut got = 0;
	while got < n {
		let end = (got + READ).min(b.bytes().len());
		let k = f.read(&mut b.bytes_mut()[got..end]).map_err(er)?;
		if k == 0 {
			return Err(format!("{}: ends too early", p.display()));
		}
		got += k;
	}
	Ok(b)
}

/// The model's files, opened, with VRAM allocated for their dense parts.
pub struct Files {
	pub card: Card,
	pub dims: Dims,
	/// the layers, the MTP layer last if there is one
	layers: Vec<Dense>,
	/// per expert of those how many calibration tokens used it
	counts: Vec<f32>,
	mixer: Dense,
	head: Dense,
}

/// The loaded model.
pub struct Weights {
	pub dims: Dims,
	/// the layers' dense parts, the MTP layer's last if there is one
	pub layers: Vec<Dense>,
	pub mixer: Dense,
	pub head: Dense,
	pub experts: Experts,
	pub card: Card,
}

impl Files {
	pub fn open(c: &Config) -> Result<Files, String> {
		let sp = span(|| "qwen4: device".into());
		let card = Card::new(c.gpu.as_deref())?;
		sp.end();
		Files::open_on(card, c)
	}

	pub fn open_on(card: Card, c: &Config) -> Result<Files, String> {
		let _sp = span(|| "qwen4: files".into());
		let p = c.weights.join(qwen4::CONFIG);
		let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
		let dims = Dims::from_config(&parse_json(&b)?)?;
		let file = |p: &Path, format: &str| -> Result<(Dense, Checkpoint), String> {
			let (f, hadamard) = layer::open(p)?;
			if !layer::is(&f, format) || !hadamard {
				return Err(format!("{}: not a {format} file", p.display()));
			}
			Ok((Dense::new(&card, p, &f)?, f))
		};
		let mut paths: Vec<_> = (0..dims.nl)
			.map(|l| (qwen4::layer_path(&c.weights, l), "qwen4-layer"))
			.collect();
		paths.extend(c.mtp.clone().map(|p| (p, "qwen4-mtp")));
		let (mut layers, mut counts) = (Vec::new(), Vec::new());
		for (l, (p, format)) in paths.iter().enumerate() {
			let (d, f) = file(p, format)?;
			if f.meta("layer") != Some(&l.to_string())
				|| f.offset("experts") != Some(d.at - (dims.ne * expert(&dims)) as u64)
				|| f.shape("experts")? != [dims.ne, expert(&dims)]
			{
				return Err(format!("{}: not layer {l} of this model", p.display()));
			}
			counts.extend(f.vec("experts.count", dims.ne)?);
			layers.push(d);
		}
		Ok(Files {
			mixer: file(&c.weights.join(qwen4::MIXER), "qwen4-mixer")?.0,
			head: file(&c.weights.join(qwen4::HEAD), "qwen4-head")?.0,
			card,
			dims,
			layers,
			counts,
		})
	}

	/// The layers' dense parts, the MTP layer's last if there is one.
	pub fn layers(&self) -> &[Dense] {
		&self.layers
	}

	pub fn mixer(&self) -> &Dense {
		&self.mixer
	}

	pub fn head(&self) -> &Dense {
		&self.head
	}

	/// Load the routed experts of these layers only, to check single layers: the others must not
	/// be computed then.
	pub fn only(&mut self, layers: &[usize]) {
		for (l, c) in self.counts.chunks_exact_mut(self.dims.ne).enumerate() {
			if !layers.contains(&l) {
				// (behind all that are loaded)
				c.fill(-1.0);
			}
		}
	}

	/// Read everything. The experts get the VRAM that is left now.
	pub fn load(self) -> Result<Weights, String> {
		let Files {
			card,
			dims,
			layers,
			counts,
			mixer,
			head,
		} = self;
		let (nl, size) = (layers.len(), expert(&dims));
		let sp = span(|| "qwen4: VRAM for experts".into());
		let loaded = counts.iter().filter(|&&c| c >= 0.0).count();
		let slots = Slots::new(&card, size, loaded, vram::reserve(RESERVE));
		let ranked = rank(&counts);
		let places = Places::new(&ranked, slots.count);
		sp.end();
		let mut experts = Experts::new(&card, slots, places, &ranked, nl)?;
		// what is read: the layers, then the other two files
		let (next, read) = (
			std::sync::atomic::AtomicUsize::new(0),
			span(|| "qwen4: read".into()),
		);
		let (tx, rx) = mpsc::sync_channel::<Result<Part, String>>(READERS);
		let dense: Vec<&Dense> = layers.iter().chain([&mixer, &head]).collect();
		std::thread::scope(|s| {
			for _ in 0..READERS {
				let (tx, next, dense, counts) = (tx.clone(), &next, &dense, &counts);
				s.spawn(move || loop {
					let l = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
					let Some(d) = dense.get(l) else { break };
					let len = dims.ne * size;
					let part = (|| {
						let ex = match l < nl && counts[l * dims.ne] >= 0.0 {
							true => Some(read_direct(&d.path, d.at - len as u64, len)?),
							false => None,
						};
						Ok(Part {
							l,
							experts: ex,
							dense: d.read()?,
						})
					})();
					// (nobody listens after an error)
					if tx.send(part).is_err() {
						break;
					}
				});
			}
			drop(tx);
			let rx = rx;
			let mut up: std::collections::VecDeque<Upload> = Default::default();
			let settle = |u: Upload, x: &mut Experts| -> Result<(), String> {
				if let Some(l) = u.finish()? {
					x.arrived(l);
				}
				Ok(())
			};
			for p in &rx {
				let p = p?;
				let staged = card.import(p.dense.ptr(), p.dense.bytes().len() as u64)?;
				let to = dense[p.l].buf;
				let mut jobs = vec![card.record_copy(&[(staged, to, vec![(0, 0, to.size)])])?];
				let has_experts = p.experts.is_some();
				if let Some(b) = p.experts {
					jobs.push(experts.add(p.l, b)?);
				}
				jobs.iter().try_for_each(Job::submit)?;
				up.push_back(Upload {
					card: card.clone(),
					layer: has_experts.then_some(p.l),
					jobs,
					staged,
					_pages: p.dense,
				});
				if up.len() > READERS {
					if let Some(u) = up.pop_front() {
						settle(u, &mut experts)?;
					}
				}
			}
			up.into_iter().try_for_each(|u| settle(u, &mut experts))
		})?;
		read.end();
		let back = experts.fit()?;
		let (v, n) = (card.vram(), experts.places().slots());
		eprintln!(
			"qwen4: {}: {:.2} of {:.2} GiB of experts in VRAM, {:.2} GiB in use of {:.2} granted{}",
			card.name,
			gib((n * size) as u64),
			gib((counts.len() * size) as u64),
			gib(v.used),
			gib(v.budget),
			match back {
				0 => String::new(),
				n => format!(
					" ({:.2} GiB given back to other applications)",
					gib((n * size) as u64)
				),
			}
		);
		Ok(Weights {
			dims,
			layers,
			mixer,
			head,
			experts,
			card,
		})
	}
}

fn gib(b: u64) -> f64 {
	b as f64 / (1u64 << 30) as f64
}

/// Bytes of one routed expert: gate, up and down, 4 bits a weight.
fn expert(d: &Dims) -> usize {
	3 * d.fe * d.w / 2
}

/// One file as a reader hands it over.
struct Part {
	l: usize,
	experts: Option<Pages>,
	dense: Pages,
}

/// One file on its way to VRAM.
struct Upload {
	card: Card,
	/// the layer whose experts are in it
	layer: Option<usize>,
	/// submitted
	jobs: Vec<Job>,
	staged: Buf,
	/// what `staged` stands for
	_pages: Pages,
}

impl Upload {
	/// Wait for it.
	fn finish(mut self) -> Result<Option<usize>, String> {
		for j in self.jobs.drain(..) {
			j.wait()?;
		}
		Ok(self.layer)
	}
}

impl Drop for Upload {
	fn drop(&mut self) {
		for j in self.jobs.drain(..) {
			let _ = j.wait();
		}
		self.card.free(self.staged);
	}
}
