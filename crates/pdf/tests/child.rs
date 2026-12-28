//! The renderer in its process. This program is that process too, when it is started with the arguments for it,
//! and renderers that crash or hang.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pdf::{Document, Input, Picture, Renderer};

static NEVER: AtomicBool = AtomicBool::new(false);

fn main() {
	match std::env::args().nth(1).as_deref() {
		Some(pdf::WORKER) => std::process::exit(pdf::worker()),
		Some("--count-then-hang") => {
			use std::io::{Read, Write};
			let mut b = [0; 9];
			let _ = std::io::stdin().read_exact(&mut b);
			let _ = std::io::stdout().write_all(b"N\x04\0\0\0\0\0\0\0\x05\0\0\0");
			let _ = std::io::stdout().flush();
			std::thread::sleep(Duration::from_secs(600));
		}
		Some("--crash") => std::process::abort(),
		Some("--nonsense") => print!("Hello, this is no answer at all"),
		_ => tests(),
	}
}

fn tests() {
	lost_renderers_cost_their_pages();
	let r = Renderer::new().unwrap();
	let blank = page_of("0 0 612 792", "", "");
	match of(&r, blank).pages(&NEVER) {
		Ok(1) => {}
		Err(e) if e.contains("need pdfium") && std::env::var_os(pdf::PATH_VAR).is_none() => {
			eprintln!("no pdfium: the tests that need it are skipped ({e})");
			return;
		}
		r => panic!("{r:?}"),
	}
	pages_are_drawn(&r);
	scans_keep_their_dots(&r);
	fields_and_notes_are_drawn(&r);
	files_and_bytes(&r);
	what_cannot_be_read(&r);
	eprintln!("the renderer's tests have passed");
}

fn of(r: &Arc<Renderer>, b: Vec<u8>) -> Document {
	Document::new(r.clone(), Input::Bytes(b))
}

/// The renderer that this program is with the argument `arg`.
fn odd(arg: &str, limit: f32) -> Arc<Renderer> {
	let own = std::env::current_exe().unwrap();
	Renderer::with(own, vec![arg.into()], Duration::from_secs_f32(limit))
}

fn lost_renderers_cost_their_pages() {
	let why = |r: Result<Picture, String>| r.err().unwrap();
	for arg in ["--crash", "--nonsense"] {
		let d = of(&odd(arg, 20.0), Vec::new());
		for _ in 0..3 {
			let e = why(d.page(0, &NEVER));
			assert!(e.contains("has crashed"), "{arg}: {e}");
		}
		assert!(why(d.page(3, &NEVER)).contains("given up"));
	}
	let d = of(&odd("--count-then-hang", 1.0), Vec::new());
	assert_eq!(d.pages(&NEVER), Ok(5));
	let e = why(d.page(0, &NEVER));
	assert!(e.contains("more than 1 s"), "{e}");
	// another thread wants no more
	let (d, stop) = (
		of(&odd("--count-then-hang", 600.0), Vec::new()),
		AtomicBool::new(false),
	);
	let t = Instant::now();
	std::thread::scope(|s| {
		let all: Vec<_> = (0..3)
			.map(|i| {
				s.spawn({
					let (d, stop) = (&d, &stop);
					move || why(d.page(i, stop))
				})
			})
			.collect();
		std::thread::sleep(Duration::from_millis(300));
		stop.store(true, Ordering::Relaxed);
		for a in all {
			assert_eq!(a.join().unwrap(), "canceled");
		}
	});
	assert!(t.elapsed() < Duration::from_secs(20));
	let none = Renderer::with(
		PathBuf::from("/no/such/program"),
		Vec::new(),
		Duration::from_secs(1),
	);
	assert!(why(of(&none, Vec::new()).page(0, &NEVER)).contains("does not start"));
}

/// A PDF of the objects `all`, from number 1 on, the first of which is its catalog; `more` goes into the trailer.
fn file(all: &[Vec<u8>], more: &str) -> Vec<u8> {
	let mut b = b"%PDF-1.7\n".to_vec();
	let mut at = Vec::new();
	for (i, o) in all.iter().enumerate() {
		at.push(b.len());
		b.extend(format!("{} 0 obj\n", i + 1).bytes());
		b.extend(o);
		b.extend(b"\nendobj\n");
	}
	let start = b.len();
	b.extend(format!("xref\n0 {}\n0000000000 65535 f \n", all.len() + 1).bytes());
	for a in at {
		b.extend(format!("{a:010} 00000 n \n").bytes());
	}
	let n = all.len() + 1;
	let end = format!("trailer\n<< /Size {n} /Root 1 0 R {more} >>\nstartxref\n{start}\n%%EOF\n");
	b.extend(end.bytes());
	b
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
	let head = format!("<< {dict} /Length {} >>\nstream\n", data.len());
	[head.as_bytes(), data, b"\nendstream"].concat()
}

/// The objects of a PDF with one page: 1 is the catalog, 3 the page, 4 what it draws; more follow from 5 on.
fn objects(area: &str, page: &str, draws: &str, catalog: &str) -> Vec<Vec<u8>> {
	vec![
		format!("<< /Type /Catalog /Pages 2 0 R {catalog} >>").into(),
		"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
		format!("<< /Type /Page /Parent 2 0 R /MediaBox [{area}] /Contents 4 0 R {page} >>").into(),
		stream("", draws.as_bytes()),
	]
}

fn page_of(area: &str, page: &str, draws: &str) -> Vec<u8> {
	file(&objects(area, page, draws, ""), "")
}

fn pixel(p: &Picture, x: usize, y: usize) -> [u8; 3] {
	p.rgb[(y * p.width + x) * 3..][..3].try_into().unwrap()
}

/// How many pixels are not white.
fn ink(p: &Picture) -> usize {
	p.rgb.chunks_exact(3).filter(|p| **p != [255; 3]).count()
}

const WHITE: [u8; 3] = [255; 3];

fn pages_are_drawn(r: &Arc<Renderer>) {
	// a red square of an inch, an inch from the left and the bottom
	let d = of(r, page_of("0 0 612 792", "", "1 0 0 rg 72 72 72 72 re f"));
	let p = d.page(0, &NEVER).unwrap();
	assert_eq!((p.width, p.height), (1700, 2200));
	assert_eq!(pixel(&p, 300, 1900), [255, 0, 0]);
	assert_eq!(
		[(150, 1900), (300, 1700), (450, 1900), (300, 2100)].map(|(x, y)| pixel(&p, x, y)),
		[WHITE; 4]
	);
	assert!(ink(&p).abs_diff(200 * 200) < 900);
	// the page turned, and cut to its left half
	let d = of(
		r,
		page_of(
			"0 0 612 792",
			"/Rotate 90 /CropBox [0 0 306 792]",
			"0 0 1 rg 72 72 72 72 re f",
		),
	);
	let p = d.page(0, &NEVER).unwrap();
	assert_eq!((p.width, p.height), (2200, 850));
	assert_eq!(pixel(&p, 300, 300), [0, 0, 255]);
	// a font that the file does not have
	let font =
		"/Resources << /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >>";
	let d = of(
		r,
		page_of("0 0 612 792", font, "BT /F 24 Tf 72 700 Td (Hello) Tj ET"),
	);
	let n = ink(&d.page(0, &NEVER).unwrap());
	assert!((1000..20_000).contains(&n), "{n}");
	assert!(d.page(1, &NEVER).err().unwrap().contains("cannot be read"));
	// (that has cost nothing)
	assert_eq!(ink(&d.page(0, &NEVER).unwrap()), n);
}

fn scans_keep_their_dots(r: &Arc<Renderer>) {
	// 85 x 110 dots on a page of letter size are 10 an inch, 850 x 1100 are 100
	let scan = |w: usize, h: usize, draws: &str| {
		let font = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>";
		let page = format!("/Resources << /XObject << /I 5 0 R >> {font} >>");
		let mut all = objects("0 0 612 792", &page, draws, "");
		let dict = format!("/Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 8 /ColorSpace /DeviceGray");
		all.push(stream(&dict, &vec![128; w * h]));
		let p = of(r, file(&all, "")).page(0, &NEVER).unwrap();
		assert_eq!(pixel(&p, p.width / 2, p.height / 2), [128; 3]);
		(p.width, p.height)
	};
	let all = "q 612 0 0 792 0 0 cm /I Do Q";
	assert_eq!(scan(850, 1100, all), (850, 1100));
	assert_eq!(scan(85, 110, all), (612, 792));
	assert_eq!(scan(2550, 3300, all), (1700, 2200));
	// turned by 90 degrees
	assert_eq!(
		scan(1100, 850, "q 0 792 -612 0 612 0 cm /I Do Q"),
		(850, 1100)
	);
	// with the text that was recognized behind it, and with one that is seen
	let text = |mode: u8| format!("{all} BT /F 24 Tf {mode} Tr 72 700 Td (Hello) Tj ET");
	assert_eq!(scan(850, 1100, &text(3)), (850, 1100));
	assert_eq!(scan(850, 1100, &text(0)), (1700, 2200));
}

fn fields_and_notes_are_drawn(r: &Arc<Renderer>) {
	let ink_of = |annotation: &str| {
		let form = "/AcroForm << /Fields [5 0 R] /NeedAppearances true /DR << /Font << /F 6 0 R >> >> /DA (/F 12 Tf 0 g) >>";
		let mut all = objects("0 0 612 792", "/Annots [5 0 R]", "", form);
		all.push(format!("<< /Type /Annot /Rect [72 600 300 630] {annotation} >>").into());
		all.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into());
		ink(&of(r, file(&all, "")).page(0, &NEVER).unwrap())
	};
	// what somebody has filled in, though the file does not say how that looks
	let field = "/Subtype /Widget /FT /Tx /T (name) /F 4 /DA (/F 12 Tf 0 g)";
	let (none, some) = (ink_of(field), ink_of(&format!("{field} /V (Jane Doe)")));
	assert!(some > none + 300, "{none}, {some}");
	let square = ink_of("/Subtype /Square /C [0 0 0] /IC [0 0 0] /F 4");
	assert!(square > 30_000, "{square}");
}

fn files_and_bytes(r: &Arc<Renderer>) {
	let dir = std::env::temp_dir().join(format!("pdf-child-{}", std::process::id()));
	std::fs::create_dir_all(&dir).unwrap();
	// two documents by turns, one with a name in other scripts
	let p = dir.join("帳票 é.pdf");
	std::fs::write(&p, page_of("0 0 612 792", "", "0 1 0 rg 0 0 612 792 re f")).unwrap();
	let a = Document::new(r.clone(), Input::File(p));
	let b = of(r, page_of("0 0 792 612", "", ""));
	assert_eq!((a.pages(&NEVER), b.pages(&NEVER)), (Ok(1), Ok(1)));
	std::thread::scope(|s| {
		for _ in 0..4 {
			s.spawn(|| {
				let p = a.page(0, &NEVER).unwrap();
				assert_eq!((p.width, pixel(&p, 5, 5)), (1700, [0, 255, 0]));
				let p = b.page(0, &NEVER).unwrap();
				assert_eq!((p.width, ink(&p)), (2200, 0));
			});
		}
	});
	let none = Document::new(r.clone(), Input::File(dir.join("none.pdf")));
	assert!(none.pages(&NEVER).unwrap_err().contains("cannot be opened"));
	std::fs::remove_dir_all(&dir).unwrap();
}

fn what_cannot_be_read(r: &Arc<Renderer>) {
	let why = |b: Vec<u8>| of(r, b).pages(&NEVER).unwrap_err();
	assert!(why(b"%PDF-1.7 and no more".to_vec()).contains("damaged"));
	assert!(why(Vec::new()).contains("damaged"));
	let zero = "00".repeat(32);
	let crypt = format!(
		"/Encrypt << /Filter /Standard /V 1 /R 2 /P -4 /O <{zero}> /U <{zero}> >> /ID [<00> <00>]"
	);
	let e = why(file(&objects("0 0 612 792", "", "", ""), &crypt));
	assert!(e.contains("password"), "{e}");
	let e = of(r, page_of("0 0 0 0", "/CropBox [5 5 5 5]", "")).page(0, &NEVER);
	assert!(e.is_err() || e.is_ok_and(|p| p.width * p.height > 1));
}
