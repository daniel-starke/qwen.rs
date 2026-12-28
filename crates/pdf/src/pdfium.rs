//! pdfium's library, loaded at run time: what is used of its C interface (`fpdfview.h`, `fpdf_edit.h`,
//! `fpdf_formfill.h`).

use std::ffi::{c_char, c_float, c_int, c_uint, c_ulong, c_void, CString};
use std::path::{Path, PathBuf};
use std::ptr::null;

use crate::size;

/// The library's file.
#[cfg(windows)]
pub const NAME: &str = "pdfium.dll";
#[cfg(target_vendor = "apple")]
pub const NAME: &str = "libpdfium.dylib";
#[cfg(not(any(windows, target_vendor = "apple")))]
pub const NAME: &str = "libpdfium.so";

/// The variable that names another one.
pub const PATH_VAR: &str = "QWEN_PDFIUM";

/// Where the library is: the variable's, else beside this program. Elsewhere than on Windows it may also be one
/// of the system's, which has no path here.
pub fn library() -> Option<PathBuf> {
	if let Some(p) = std::env::var_os(PATH_VAR).filter(|p| !p.is_empty()) {
		return Some(p.into());
	}
	let own = std::env::current_exe().ok()?;
	// (a program may be a link to where it lies with its library)
	let real = std::fs::canonicalize(&own).ok();
	let dirs = [Some(own), real];
	let mut dirs = dirs.iter().flatten().filter_map(|p| p.parent());
	dirs.find_map(|d| Some(d.join(NAME)).filter(|p| p.is_file()))
}

#[cfg(windows)]
mod sys {
	use super::*;
	use std::os::windows::ffi::OsStrExt;
	use std::ptr::null_mut;

	#[link(name = "kernel32")]
	extern "system" {
		fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
		fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *mut c_void;
	}
	/// what the library needs comes from Windows' own directory alone
	const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

	pub fn open(path: Option<&Path>) -> Result<*mut c_void, String> {
		let path = path.ok_or_else(|| format!("no {NAME} beside this program"))?;
		let er = |e: std::io::Error| format!("{}: {e}", path.display());
		let full = std::path::absolute(path).map_err(er)?;
		let name: Vec<u16> = full.as_os_str().encode_wide().chain([0]).collect();
		// SAFETY: a name that ends in 0.
		let h = unsafe { LoadLibraryExW(name.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
		match h.is_null() {
			true => Err(er(std::io::Error::last_os_error())),
			false => Ok(h),
		}
	}

	pub fn symbol(library: *mut c_void, name: &CString) -> *mut c_void {
		// SAFETY: an open library, and a name that ends in 0.
		unsafe { GetProcAddress(library, name.as_ptr()) }
	}
}

#[cfg(not(windows))]
mod sys {
	use super::*;
	use std::ffi::CStr;
	use std::os::unix::ffi::OsStrExt;

	extern "C" {
		fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
		fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
		fn dlerror() -> *const c_char;
	}
	const RTLD_NOW: c_int = 2;

	pub fn open(path: Option<&Path>) -> Result<*mut c_void, String> {
		// (a name without a directory is looked for in the system's)
		let full = match path {
			Some(p) => std::path::absolute(p).map_err(|e| format!("{}: {e}", p.display()))?,
			None => NAME.into(),
		};
		let name = CString::new(full.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
		// SAFETY: a name that ends in 0; the message is copied before the next call.
		unsafe {
			let h = dlopen(name.as_ptr(), RTLD_NOW);
			if !h.is_null() {
				return Ok(h);
			}
			let e = dlerror();
			let e = (!e.is_null()).then(|| CStr::from_ptr(e).to_string_lossy().into_owned());
			Err(match path {
				Some(_) => e.unwrap_or_else(|| format!("{}: not loaded", full.display())),
				None => format!("no {NAME} beside this program, nor one of the system's"),
			})
		}
	}

	pub fn symbol(library: *mut c_void, name: &CString) -> *mut c_void {
		// SAFETY: an open library, and a name that ends in 0.
		unsafe { dlsym(library, name.as_ptr()) }
	}
}

type Handle = *mut c_void;

/// The functions, each a field of its name.
macro_rules! functions {
	($($name:ident($($arg:ty),*) $(-> $ret:ty)?;)*) => {
		#[allow(non_snake_case)]
		struct Functions {
			$($name: unsafe extern "system" fn($($arg),*) $(-> $ret)?,)*
		}

		impl Functions {
			fn new(library: Handle) -> Result<Functions, String> {
				Ok(Functions {
					$($name: {
						let name = CString::new(stringify!($name)).unwrap_or_default();
						let p = sys::symbol(library, &name);
						if p.is_null() {
							return Err(format!("{NAME} has no {}", stringify!($name)));
						}
						// SAFETY: the function of that name has this signature in pdfium's headers.
						unsafe {
							std::mem::transmute::<Handle, unsafe extern "system" fn($($arg),*) $(-> $ret)?>(p)
						}
					},)*
				})
			}
		}
	};
}

functions! {
	FPDF_InitLibrary();
	FPDF_GetLastError() -> c_ulong;
	FPDF_LoadDocument(*const c_char, *const c_char) -> Handle;
	FPDF_LoadMemDocument64(*const c_void, usize, *const c_char) -> Handle;
	FPDF_CloseDocument(Handle);
	FPDF_GetPageCount(Handle) -> c_int;
	FPDF_LoadPage(Handle, c_int) -> Handle;
	FPDF_ClosePage(Handle);
	FPDF_GetPageWidthF(Handle) -> c_float;
	FPDF_GetPageHeightF(Handle) -> c_float;
	FPDFBitmap_Create(c_int, c_int, c_int) -> Handle;
	FPDFBitmap_Destroy(Handle);
	FPDFBitmap_FillRect(Handle, c_int, c_int, c_int, c_int, c_ulong) -> c_int;
	FPDFBitmap_GetBuffer(Handle) -> *const c_void;
	FPDFBitmap_GetStride(Handle) -> c_int;
	FPDF_RenderPageBitmap(Handle, Handle, c_int, c_int, c_int, c_int, c_int, c_int);
	FPDFDOC_InitFormFillEnvironment(Handle, *mut c_void) -> Handle;
	FPDFDOC_ExitFormFillEnvironment(Handle);
	FORM_OnAfterLoadPage(Handle, Handle);
	FORM_OnBeforeClosePage(Handle, Handle);
	FPDF_FFLDraw(Handle, Handle, Handle, c_int, c_int, c_int, c_int, c_int, c_int);
	FPDFPage_GetAnnotCount(Handle) -> c_int;
	FPDFPage_CountObjects(Handle) -> c_int;
	FPDFPage_GetObject(Handle, c_int) -> Handle;
	FPDFPageObj_GetType(Handle) -> c_int;
	FPDFPageObj_GetMatrix(Handle, *mut [c_float; 6]) -> c_int;
	FPDFImageObj_GetImagePixelSize(Handle, *mut c_uint, *mut c_uint) -> c_int;
	FPDFTextObj_GetTextRenderMode(Handle) -> c_int;
}

const TEXT: c_int = 1;
const IMAGE: c_int = 3;
/// a text's mode in which nothing is drawn, as behind a scan
const INVISIBLE: c_int = 3;
/// draw annotations too
const ANNOTATIONS: c_int = 1;
const WHITE: c_ulong = 0xffff_ffff;

/// The library, which one thread at a time may use: it stays with the one that has opened it.
pub struct Pdfium {
	f: Functions,
}

/// An open PDF.
pub struct Open<'a> {
	f: &'a Functions,
	doc: Handle,
	form: Handle,
	/// what the forms of the document may call: nothing. pdfium keeps its address.
	_calls: Box<[usize; 128]>,
	/// the file's bytes, unless pdfium reads it itself
	_bytes: Vec<u8>,
}

/// A page's picture: width, height, and red, green and blue of each pixel.
pub struct Drawn {
	pub width: usize,
	pub height: usize,
	pub rgb: Vec<u8>,
}

impl Pdfium {
	pub fn load() -> Result<Pdfium, String> {
		let f = Functions::new(sys::open(library().as_deref())?)?;
		// SAFETY: once a process.
		unsafe { (f.FPDF_InitLibrary)() };
		Ok(Pdfium { f })
	}

	/// The PDF at the path `p`, as the system's bytes on Unix and in UTF-8 on Windows.
	pub fn file(&self, p: Vec<u8>) -> Result<Open<'_>, String> {
		let p = CString::new(p).map_err(|_| "a path with a zero in it".to_string())?;
		// SAFETY: a path that ends in 0, and no password.
		let doc = unsafe { (self.f.FPDF_LoadDocument)(p.as_ptr(), null()) };
		self.open(doc, Vec::new())
	}

	pub fn bytes(&self, b: Vec<u8>) -> Result<Open<'_>, String> {
		// SAFETY: the bytes stay where they are as long as the document is open.
		let doc = unsafe { (self.f.FPDF_LoadMemDocument64)(b.as_ptr().cast(), b.len(), null()) };
		self.open(doc, b)
	}

	fn open(&self, doc: Handle, bytes: Vec<u8>) -> Result<Open<'_>, String> {
		let f = &self.f;
		if doc.is_null() {
			// SAFETY: right after the call that failed.
			return Err(match unsafe { (f.FPDF_GetLastError)() } {
				2 => "the file cannot be opened",
				3 => "not a PDF, or a damaged one",
				4 => "the PDF is protected by a password",
				5 => "the PDF is encrypted in a way that is not supported",
				_ => "the PDF cannot be read",
			}
			.into());
		}
		// (version 1 of the structure: its number, then functions)
		let mut calls = Box::new([0usize; 128]);
		calls[0] = 1;
		// SAFETY: the structure is larger than pdfium's and stays where it is until the environment is closed.
		let form = unsafe { (f.FPDFDOC_InitFormFillEnvironment)(doc, calls.as_mut_ptr().cast()) };
		Ok(Open {
			f,
			doc,
			form,
			_calls: calls,
			_bytes: bytes,
		})
	}
}

impl Drop for Open<'_> {
	fn drop(&mut self) {
		// SAFETY: both are open, and no page is.
		unsafe {
			(self.f.FPDFDOC_ExitFormFillEnvironment)(self.form);
			(self.f.FPDF_CloseDocument)(self.doc);
		}
	}
}

/// A page that is open.
struct Page<'a>(&'a Open<'a>, Handle);

impl Drop for Page<'_> {
	fn drop(&mut self) {
		let Page(o, page) = *self;
		// SAFETY: the page is open, and so is its document.
		unsafe {
			(o.f.FORM_OnBeforeClosePage)(page, o.form);
			(o.f.FPDF_ClosePage)(page);
		}
	}
}

struct Bitmap<'a>(&'a Functions, Handle);

impl Drop for Bitmap<'_> {
	fn drop(&mut self) {
		// SAFETY: made by `FPDFBitmap_Create`.
		unsafe { (self.0.FPDFBitmap_Destroy)(self.1) };
	}
}

impl Open<'_> {
	pub fn pages(&self) -> usize {
		// SAFETY: the document is open.
		unsafe { (self.f.FPDF_GetPageCount)(self.doc) }.max(0) as usize
	}

	/// The picture of page `i`, from 0 on, over white.
	pub fn draw(&self, i: usize) -> Result<Drawn, String> {
		let f = self.f;
		// SAFETY: an open document; pdfium checks the number.
		let page = unsafe { (f.FPDF_LoadPage)(self.doc, i as c_int) };
		if page.is_null() {
			return Err("the page cannot be read".into());
		}
		let page = Page(self, page);
		// SAFETY: an open page and its document's forms.
		let points = unsafe {
			(f.FORM_OnAfterLoadPage)(page.1, self.form);
			[
				(f.FPDF_GetPageWidthF)(page.1),
				(f.FPDF_GetPageHeightF)(page.1),
			]
		};
		let size = size::pixels(points.map(f64::from), self.scan(&page));
		let [width, height] = size.ok_or("the page has no area")?;
		let (w, h) = (width as c_int, height as c_int);
		// SAFETY: sizes above 0; the picture is checked for null before it is used, and its buffer has `h` rows of
		// `stride` bytes.
		unsafe {
			let b = Bitmap(f, (f.FPDFBitmap_Create)(w, h, 0));
			if b.1.is_null() {
				return Err(format!("no memory for {width} x {height} pixels"));
			}
			(f.FPDFBitmap_FillRect)(b.1, 0, 0, w, h, WHITE);
			(f.FPDF_RenderPageBitmap)(b.1, page.1, 0, 0, w, h, 0, ANNOTATIONS);
			// (fields of forms are drawn by nothing else)
			(f.FPDF_FFLDraw)(self.form, b.1, page.1, 0, 0, w, h, 0, ANNOTATIONS);
			let at = (f.FPDFBitmap_GetBuffer)(b.1).cast::<u8>();
			let stride = (f.FPDFBitmap_GetStride)(b.1) as usize;
			if at.is_null() || stride < width * 4 {
				return Err("the page's picture cannot be read".into());
			}
			let all = std::slice::from_raw_parts(at, stride * height);
			let mut rgb = Vec::with_capacity(width * height * 3);
			for row in all.chunks_exact(stride) {
				let row = row[..width * 4].chunks_exact(4);
				rgb.extend(row.flat_map(|p| [p[2], p[1], p[0]]));
			}
			Ok(Drawn { width, height, rgb })
		}
	}

	/// The dots an inch of the finest image on a page that has nothing to see but images.
	fn scan(&self, page: &Page) -> Option<f64> {
		let f = self.f;
		let mut finest: Option<f64> = None;
		// SAFETY: an open page and its objects; the places that are written to are of the types of the headers.
		unsafe {
			if (f.FPDFPage_GetAnnotCount)(page.1) > 0 {
				return None;
			}
			for i in 0..(f.FPDFPage_CountObjects)(page.1) {
				let o = (f.FPDFPage_GetObject)(page.1, i);
				if o.is_null() {
					return None;
				}
				match (f.FPDFPageObj_GetType)(o) {
					TEXT if (f.FPDFTextObj_GetTextRenderMode)(o) == INVISIBLE => continue,
					IMAGE => {}
					_ => return None,
				}
				let (mut m, mut w, mut h) = ([0f32; 6], 0, 0);
				let ok = (f.FPDFPageObj_GetMatrix)(o, &mut m) != 0
					&& (f.FPDFImageObj_GetImagePixelSize)(o, &mut w, &mut h) != 0;
				if !ok {
					return None;
				}
				// (the matrix has the sides of the image on the page)
				let dots = |n: c_uint, x: f32, y: f32| match x.hypot(y) as f64 {
					side if side > 0.0 => n as f64 * size::POINTS / side,
					_ => 0.0,
				};
				let dpi = dots(w, m[0], m[1]).max(dots(h, m[2], m[3]));
				finest = Some(finest.unwrap_or(0.0).max(dpi));
			}
		}
		finest
	}
}
