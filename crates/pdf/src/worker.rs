//! The process that draws: it answers on its standard output what it is asked on its standard input, one thing
//! after the other, and ends when nothing more can come.

use std::io::{Read, Write};

use crate::limits;
use crate::pdfium::{Open, Pdfium};
use crate::render::LIMIT;
use crate::wire::{self, Message};

/// The first argument that makes this program the renderer.
pub const WORKER: &str = "--pdf-worker";

/// A PDF of this size at most is taken as bytes.
const MOST: u64 = 2 << 30;

/// Be the renderer; the process' exit code.
pub fn worker() -> i32 {
	limits::here();
	let (mut from, mut to) = (std::io::stdin().lock(), std::io::stdout().lock());
	match serve(&mut from, &mut to) {
		Ok(()) => 0,
		Err(_) => 1,
	}
}

fn serve(from: &mut impl Read, to: &mut impl Write) -> std::io::Result<()> {
	let mut library = None;
	let mut open = None;
	while let Some(m) = wire::get(from, MOST)? {
		// (longer than the other side waits, which ends this process itself)
		limits::within(LIMIT.as_secs() as u32 + 5);
		let library = &*library.get_or_insert_with(|| {
			// (its memory is given back by the process' end)
			Pdfium::load().map(|p| &*Box::leak(Box::new(p)))
		});
		let r = match library {
			Ok(l) => answer(l, &mut open, m, to)?,
			Err(e) => Err(format!("PDF files need pdfium: {e}")),
		};
		if let Err(e) = r {
			wire::put(to, wire::FAILED, &[e.as_bytes()])?;
		}
		limits::within(0);
	}
	Ok(())
}

/// Answer `m`, or say why not. An error of the outer kind is the pipe's.
fn answer(
	l: &'static Pdfium,
	open: &mut Option<Open<'static>>,
	m: Message,
	to: &mut impl Write,
) -> std::io::Result<Result<(), String>> {
	if m.kind == wire::PAGE {
		let (Some(o), Some(i)) = (open, wire::number(&m.body, 0)) else {
			return Ok(Err("no PDF is open".into()));
		};
		let p = match o.draw(i as usize) {
			Ok(p) => p,
			Err(e) => return Ok(Err(e)),
		};
		let [w, h] = [p.width, p.height].map(|n| (n as u32).to_le_bytes());
		return wire::put(to, wire::PICTURE, &[&w, &h, &p.rgb]).map(Ok);
	}
	// (one at a time)
	*open = None;
	let new = match m.kind {
		wire::FILE => l.file(m.body),
		_ => l.bytes(m.body),
	};
	match new {
		Ok(o) => {
			let n = open.insert(o).pages() as u32;
			wire::put(to, wire::COUNT, &[&n.to_le_bytes()]).map(Ok)
		}
		Err(e) => Ok(Err(e)),
	}
}
