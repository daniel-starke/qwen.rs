//! The side that wants pages. A renderer's process is started for the first PDF, and again after it was lost.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::limits::Held;
use crate::wire::{self, Message};
use crate::worker::WORKER;

/// How long a page may take, or opening a PDF.
pub const LIMIT: Duration = Duration::from_secs(30);
/// After so many pages one after the other that the renderer was lost on, a PDF is given up.
const LOST: u32 = 3;
/// How often a wait looks whether it is to end.
const LOOK: Duration = Duration::from_millis(50);
/// Bytes of an answer at most: a picture has 24 million pixels.
const MOST: u64 = 100 << 20;

/// Where a PDF comes from.
pub enum Input {
	File(PathBuf),
	Bytes(Vec<u8>),
}

/// A page: width, height, and red, green and blue of each pixel, over white.
pub struct Picture {
	pub width: usize,
	pub height: usize,
	pub rgb: Vec<u8>,
}

/// The process that draws, shared by the documents of a job.
pub struct Renderer {
	program: PathBuf,
	args: Vec<OsString>,
	limit: Duration,
	process: Mutex<Option<Process>>,
}

struct Process {
	child: Child,
	/// (ends the process on Windows, however this one ends)
	_held: Held,
	to: ChildStdin,
	from: Receiver<std::io::Result<Message>>,
	/// the document it has open
	open: Option<u64>,
}

impl Drop for Process {
	fn drop(&mut self) {
		let _ = self.child.kill();
		let _ = self.child.wait();
	}
}

/// Why there is no answer.
enum Fault {
	/// nobody wants it any more
	Stopped,
	/// the process is lost, for this reason
	Lost(String),
	/// it cannot be started
	None(String),
}

impl Renderer {
	/// The renderer that this program is.
	pub fn new() -> Result<Arc<Renderer>, String> {
		let program = std::env::current_exe().map_err(|e| format!("this program's path: {e}"))?;
		Ok(Renderer::with(program, vec![WORKER.into()], LIMIT))
	}

	/// The one that `program` is with the arguments `args`, which has `limit` for each answer.
	pub fn with(program: PathBuf, args: Vec<OsString>, limit: Duration) -> Arc<Renderer> {
		Arc::new(Renderer {
			program,
			args,
			limit,
			process: Mutex::new(None),
		})
	}

	fn start(&self) -> std::io::Result<Process> {
		let mut c = Command::new(&self.program);
		c.args(&self.args)
			.stdin(Stdio::piped())
			.stdout(Stdio::piped())
			.stderr(Stdio::null());
		#[cfg(windows)]
		{
			use std::os::windows::process::CommandExt;
			const CREATE_NO_WINDOW: u32 = 0x0800_0000;
			c.creation_flags(CREATE_NO_WINDOW);
		}
		let mut child = c.spawn()?;
		let (to, out) = (child.stdin.take(), child.stdout.take());
		// (it has nothing to do before it is asked: the limits are there in time)
		let held = Held::new(&child).inspect_err(|_| {
			let _ = child.kill();
			let _ = child.wait();
		})?;
		let (Some(to), Some(mut out)) = (to, out) else {
			return Err(std::io::ErrorKind::BrokenPipe.into());
		};
		let (tell, from) = channel();
		std::thread::spawn(move || {
			while let Some(m) = wire::get(&mut out, MOST).transpose() {
				let end = m.is_err();
				if tell.send(m).is_err() || end {
					return;
				}
			}
		});
		Ok(Process {
			child,
			_held: held,
			to,
			from,
			open: None,
		})
	}

	/// What the process answers about `d`, to `page` if that is asked for, else to its opening.
	fn ask(&self, d: &Document, page: Option<u32>, stop: &AtomicBool) -> Result<Message, Fault> {
		let mut process = self.process.lock().unwrap_or_else(|e| e.into_inner());
		if stop.load(Ordering::Relaxed) {
			return Err(Fault::Stopped);
		}
		let none = |e| Fault::None(format!("{}: {e}", self.program.display()));
		let p = match &mut *process {
			Some(p) => p,
			none_yet => none_yet.insert(self.start().map_err(none)?),
		};
		let r = self.talk(p, d, page, stop);
		if r.is_err() {
			// (whatever it is at now)
			*process = None;
		}
		r
	}

	fn talk(
		&self,
		p: &mut Process,
		d: &Document,
		page: Option<u32>,
		stop: &AtomicBool,
	) -> Result<Message, Fault> {
		if p.open != Some(d.id) || page.is_none() {
			p.open = None;
			let r = match &d.input {
				Input::File(f) => wire::put(&mut p.to, wire::FILE, &[&path(f)?]),
				Input::Bytes(b) => wire::put(&mut p.to, wire::BYTES, &[b]),
			};
			let m = self.wait(p, r, stop)?;
			if m.kind == wire::COUNT {
				p.open = Some(d.id);
			}
			if page.is_none() || m.kind != wire::COUNT {
				return Ok(m);
			}
		}
		let r = wire::put(&mut p.to, wire::PAGE, &[&page.unwrap_or(0).to_le_bytes()]);
		self.wait(p, r, stop)
	}

	fn wait(
		&self,
		p: &mut Process,
		sent: std::io::Result<()>,
		stop: &AtomicBool,
	) -> Result<Message, Fault> {
		let since = Instant::now();
		loop {
			match p.from.recv_timeout(LOOK) {
				Ok(Ok(m)) if sent.is_ok() => return Ok(m),
				Err(RecvTimeoutError::Timeout) if sent.is_ok() => {}
				_ => {
					let _ = p.child.kill();
					let how = p.child.wait().map(|s| s.to_string());
					let how = how.unwrap_or_else(|e| e.to_string());
					return Err(Fault::Lost(format!("the PDF renderer has crashed ({how})")));
				}
			}
			if stop.load(Ordering::Relaxed) {
				return Err(Fault::Stopped);
			}
			if since.elapsed() > self.limit {
				let s = self.limit.as_secs_f32();
				return Err(Fault::Lost(format!(
					"the PDF renderer took more than {s} s"
				)));
			}
		}
	}
}

/// A path as pdfium takes it.
fn path(p: &std::path::Path) -> Result<Vec<u8>, Fault> {
	// (the renderer has another directory if this program changes its own)
	let full = std::path::absolute(p).map_err(|e| Fault::None(e.to_string()))?;
	#[cfg(unix)]
	{
		use std::os::unix::ffi::OsStrExt;
		Ok(full.as_os_str().as_bytes().to_vec())
	}
	#[cfg(not(unix))]
	{
		let s = full.to_str();
		let s = s.ok_or_else(|| Fault::None("a path that is no Unicode".into()))?;
		Ok(s.as_bytes().to_vec())
	}
}

/// A PDF whose pages can be drawn, by several threads too, one after the other.
pub struct Document {
	by: Arc<Renderer>,
	input: Input,
	id: u64,
	lost: AtomicU32,
}

impl Document {
	pub fn new(by: Arc<Renderer>, input: Input) -> Document {
		static NEXT: AtomicU64 = AtomicU64::new(0);
		Document {
			by,
			input,
			id: NEXT.fetch_add(1, Ordering::Relaxed),
			lost: AtomicU32::new(0),
		}
	}

	/// How many pages it has, or why it cannot be read; `stop` ends the wait.
	pub fn pages(&self, stop: &AtomicBool) -> Result<usize, String> {
		let m = self.ask(None, stop)?;
		let n = wire::number(&m.body, 0).filter(|_| m.kind == wire::COUNT);
		Ok(n.ok_or("the PDF renderer gave no number")? as usize)
	}

	/// Page `i`, from 0 on.
	pub fn page(&self, i: usize, stop: &AtomicBool) -> Result<Picture, String> {
		let i = u32::try_from(i).map_err(|_| "no such page")?;
		let m = self.ask(Some(i), stop)?;
		let [w, h] = [0, 1].map(|i| wire::number(&m.body, i).unwrap_or(0) as usize);
		if m.kind != wire::PICTURE || w * h == 0 || m.body.len() != 8 + w * h * 3 {
			return Err("the PDF renderer gave no picture".into());
		}
		let mut rgb = m.body;
		rgb.drain(..8);
		Ok(Picture {
			width: w,
			height: h,
			rgb,
		})
	}

	fn ask(&self, page: Option<u32>, stop: &AtomicBool) -> Result<Message, String> {
		if self.lost.load(Ordering::Relaxed) >= LOST {
			return Err(format!(
				"given up: the PDF renderer was lost on {LOST} pages before"
			));
		}
		match self.by.ask(self, page, stop) {
			Ok(m) => {
				self.lost.store(0, Ordering::Relaxed);
				match m.kind {
					wire::FAILED => Err(String::from_utf8_lossy(&m.body).into_owned()),
					_ => Ok(m),
				}
			}
			Err(Fault::Stopped) => Err("canceled".into()),
			Err(Fault::None(e)) => Err(format!("the PDF renderer does not start: {e}")),
			Err(Fault::Lost(e)) => {
				self.lost.fetch_add(1, Ordering::Relaxed);
				Err(e)
			}
		}
	}
}
