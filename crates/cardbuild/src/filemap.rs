//! A file mapped for reading, for many small reads all over it.
//!
//! Windows makes the cached reads of a file wait for each other (2 us each,
//! whatever the number of threads and handles). Copies from a mapping do not,
//! and [`FileMap::prefetch`] queues the disk reads of many places at once. A
//! disk that fails under a mapping ends the process, so this is for local files.

/// The bytes of a file.
pub struct FileMap {
	ptr: *const u8,
	len: usize,
}

// SAFETY: read-only memory until it is dropped
unsafe impl Send for FileMap {}
unsafe impl Sync for FileMap {}

impl FileMap {
	pub fn bytes(&self) -> &[u8] {
		// SAFETY: mapped for as long as `self` lives
		unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
	}

	/// All of `f`; `None` where that is not to be had.
	#[cfg(windows)]
	pub fn new(f: &std::fs::File) -> Option<FileMap> {
		use std::os::windows::io::AsRawHandle;
		const PAGE_READONLY: u32 = 2;
		const FILE_MAP_READ: u32 = 4;
		let len = usize::try_from(f.metadata().ok()?.len()).ok()?;
		// SAFETY: plain calls on a live handle; a view outlives its mapping's handle
		let ptr = unsafe {
			let h = win::CreateFileMappingW(
				f.as_raw_handle(),
				std::ptr::null(),
				PAGE_READONLY,
				0,
				0,
				std::ptr::null(),
			);
			if h.is_null() {
				return None;
			}
			let p = win::MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0);
			win::CloseHandle(h);
			p
		};
		(!ptr.is_null()).then_some(FileMap { ptr, len })
	}

	#[cfg(not(windows))]
	pub fn new(_: &std::fs::File) -> Option<FileMap> {
		None
	}

	/// Have the parts `(first byte, bytes)` read, and return once they are, or
	/// nearly: it only makes the copies from them fast.
	#[cfg(windows)]
	pub fn prefetch(&self, parts: impl Iterator<Item = (usize, usize)>) {
		let r: Vec<win::Range> = parts
			.filter(|&(at, n)| at.checked_add(n).is_some_and(|e| e <= self.len))
			.map(|(at, bytes)| win::Range {
				// SAFETY: within the mapping
				at: unsafe { self.ptr.add(at) },
				bytes,
			})
			.collect();
		if !r.is_empty() {
			// SAFETY: ranges of the mapping; a refusal changes nothing
			unsafe {
				win::PrefetchVirtualMemory(win::GetCurrentProcess(), r.len(), r.as_ptr(), 0);
			}
		}
	}

	#[cfg(not(windows))]
	pub fn prefetch(&self, _: impl Iterator<Item = (usize, usize)>) {}
}

impl Drop for FileMap {
	fn drop(&mut self) {
		#[cfg(windows)]
		// SAFETY: mapped in `new`
		unsafe {
			win::UnmapViewOfFile(self.ptr);
		}
	}
}

#[cfg(windows)]
mod win {
	use std::ffi::c_void;

	/// `WIN32_MEMORY_RANGE_ENTRY`
	#[repr(C)]
	pub struct Range {
		pub at: *const u8,
		pub bytes: usize,
	}

	#[link(name = "kernel32")]
	extern "system" {
		pub fn CreateFileMappingW(
			file: *mut c_void,
			security: *const c_void,
			protect: u32,
			size_high: u32,
			size_low: u32,
			name: *const u16,
		) -> *mut c_void;
		pub fn MapViewOfFile(
			map: *mut c_void,
			access: u32,
			at_high: u32,
			at_low: u32,
			bytes: usize,
		) -> *const u8;
		pub fn UnmapViewOfFile(at: *const u8) -> i32;
		pub fn CloseHandle(h: *mut c_void) -> i32;
		pub fn GetCurrentProcess() -> isize;
		pub fn PrefetchVirtualMemory(p: isize, n: usize, r: *const Range, flags: u32) -> i32;
	}
}

/// Positional reads of a file, on Windows and elsewhere.
pub trait ReadAt {
	fn seek_read(&self, buf: &mut [u8], off: u64) -> std::io::Result<usize>;
}

impl ReadAt for std::fs::File {
	#[cfg(windows)]
	fn seek_read(&self, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
		std::os::windows::fs::FileExt::seek_read(self, buf, off)
	}

	#[cfg(unix)]
	fn seek_read(&self, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
		std::os::unix::fs::FileExt::read_at(self, buf, off)
	}
}
