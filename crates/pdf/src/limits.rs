//! What the renderer's process may take. It ends with this one, whatever becomes of it.

/// Bytes of memory. (macOS does not hold a process to that.)
const MEMORY: u64 = 4 << 30;

#[cfg(windows)]
pub use windows::Held;

#[cfg(windows)]
mod windows {
	use std::ffi::c_void;
	use std::io::Error;
	use std::os::windows::io::AsRawHandle;
	use std::process::Child;

	#[repr(C)]
	#[derive(Default)]
	struct Basic {
		process_time: i64,
		job_time: i64,
		flags: u32,
		least_set: usize,
		most_set: usize,
		processes: u32,
		affinity: usize,
		priority: u32,
		scheduling: u32,
	}

	#[repr(C)]
	#[derive(Default)]
	struct Extended {
		basic: Basic,
		io: [u64; 6],
		process_memory: usize,
		job_memory: usize,
		peak_process: usize,
		peak_job: usize,
	}

	/// `JobObjectExtendedLimitInformation`
	const EXTENDED: i32 = 9;
	const ACTIVE_PROCESS: u32 = 0x8;
	const PROCESS_MEMORY: u32 = 0x100;
	/// a crash ends it without a window that asks
	const DIE_ON_UNHANDLED_EXCEPTION: u32 = 0x400;
	const KILL_ON_JOB_CLOSE: u32 = 0x2000;

	#[link(name = "kernel32")]
	extern "system" {
		fn CreateJobObjectW(security: *const c_void, name: *const u16) -> *mut c_void;
		fn SetInformationJobObject(
			job: *mut c_void,
			class: i32,
			info: *const c_void,
			size: u32,
		) -> i32;
		fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
		fn CloseHandle(h: *mut c_void) -> i32;
	}

	/// A process under its limits; it ends when this is dropped.
	pub struct Held(*mut c_void);

	// SAFETY: a handle of the kernel's, which any thread may use.
	unsafe impl Send for Held {}

	impl Held {
		pub fn new(child: &Child) -> std::io::Result<Held> {
			let info = Extended {
				basic: Basic {
					flags: ACTIVE_PROCESS
						| PROCESS_MEMORY | DIE_ON_UNHANDLED_EXCEPTION
						| KILL_ON_JOB_CLOSE,
					processes: 1,
					..Basic::default()
				},
				process_memory: super::MEMORY as usize,
				..Extended::default()
			};
			let ok = |r: i32| match r {
				0 => Err(Error::last_os_error()),
				_ => Ok(()),
			};
			// SAFETY: no name, no attributes; `info` is the structure of that class and lives through the call; the
			// child's handle is open as long as `child` is.
			unsafe {
				let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
				if job.is_null() {
					return Err(Error::last_os_error());
				}
				let held = Held(job);
				let size = std::mem::size_of::<Extended>() as u32;
				ok(SetInformationJobObject(
					job,
					EXTENDED,
					(&raw const info).cast(),
					size,
				))?;
				ok(AssignProcessToJobObject(job, child.as_raw_handle().cast()))?;
				Ok(held)
			}
		}
	}

	impl Drop for Held {
		fn drop(&mut self) {
			// SAFETY: the handle is this one's own.
			unsafe { CloseHandle(self.0) };
		}
	}
}

/// Elsewhere the process sets its limits itself ([`here`], [`within`]).
#[cfg(not(windows))]
pub struct Held;

#[cfg(not(windows))]
impl Held {
	pub fn new(_: &std::process::Child) -> std::io::Result<Held> {
		Ok(Held)
	}
}

#[cfg(unix)]
extern "C" {
	fn setrlimit(what: std::ffi::c_int, limit: *const [u64; 2]) -> std::ffi::c_int;
	fn alarm(seconds: std::ffi::c_uint) -> std::ffi::c_uint;
}

/// The renderer calls this at its start.
pub fn here() {
	#[cfg(all(unix, target_pointer_width = "64"))]
	{
		// `RLIMIT_AS`
		let what = if cfg!(target_os = "linux") { 9 } else { 5 };
		// SAFETY: both numbers of an `rlimit` have 64 bits here.
		unsafe { setrlimit(what, &[MEMORY; 2]) };
	}
}

/// The renderer calls this before and after a piece of work: unless it is called again within `seconds`, the
/// process ends, also if nobody is there any more to end it. 0: no work.
pub fn within(seconds: u32) {
	#[cfg(unix)]
	// SAFETY: the signal's default is to end the process.
	unsafe {
		alarm(seconds);
	}
	#[cfg(not(unix))]
	let _ = seconds;
}
