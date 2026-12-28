//! Pages of PDF files as images, drawn by [pdfium](https://pdfium.googlesource.com/pdfium/), the renderer of
//! Chrome. Its library lies beside the program and is loaded when the first PDF is opened.
//!
//! A PDF may come from anywhere, and pdfium is a large program in C++: it runs in a process of its own with
//! limits on time and memory. That process is this program again, started with [`WORKER`]; a page that it
//! crashes or hangs on costs that page.
//!
//! - `render`: the side that wants pages: starts the process, asks it, and ends it.
//! - `worker`: the process.
//! - `wire`: what goes between the two.
//! - `limits`: what the process may take.
//! - `pdfium`: the library.
//! - `size`: how large a page is drawn.

mod limits;
mod pdfium;
mod render;
mod size;
mod wire;
mod worker;

pub use pdfium::{library, NAME, PATH_VAR};
pub use render::{Document, Input, Picture, Renderer};
pub use worker::{worker, WORKER};

/// Whether a file that begins with `head` is a PDF: a reader takes one with something before its first line.
pub fn is_pdf(head: &[u8]) -> bool {
	let head = &head[..head.len().min(HEAD)];
	head.windows(5).any(|w| w == b"%PDF-")
}

/// Bytes at the start of a file that tell whether it is a PDF.
pub const HEAD: usize = 1024;

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_pdf_is_told_by_its_start() {
		assert!(is_pdf(b"%PDF-1.7\n") && is_pdf(b"\xef\xbb\xbf\r\n%PDF-2.0"));
		assert!(!is_pdf(b"") && !is_pdf(b"%PDF") && !is_pdf(b"\x89PNG\r\n\x1a\n"));
		let late = [&[b' '; HEAD][..], b"%PDF-1.7"].concat();
		assert!(!is_pdf(&late));
	}
}
