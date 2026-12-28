//! Sound of other kinds than WAV and FLAC, and that of videos, by `ffmpeg`, if it lies beside this program or in a
//! directory of `PATH`. It only decodes: rate and channels stay the file's, and are made the model's as a WAV file's
//! are.

use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::sound::Sound;
use crate::wav;

/// Endings of the files that it is given when a directory stands for the recordings in it.
pub const ENDINGS: [&str; 44] = [
	"3gp", "aac", "ac3", "aif", "aifc", "aiff", "amr", "ape", "asf", "au", "avi", "caf", "dts",
	"eac3", "flv", "m2ts", "m4a", "m4b", "m4v", "mka", "mkv", "mov", "mp2", "mp3", "mp4", "mpeg",
	"mpg", "mts", "mxf", "oga", "ogg", "ogv", "opus", "spx", "tak", "ts", "tta", "vob", "w64",
	"weba", "webm", "wma", "wmv", "wv",
];

/// The formats that it may take a file for. Playlists and other lists of files are not among them: one that a client
/// sends must not make it open files of this machine, or addresses.
const FORMATS: &str = "aac,ac3,aiff,amr,amrnb,amrwb,ape,asf,au,avi,caf,dsf,dts,dtshd,eac3,flac,flv,g722,g729,\
	gsm,iff,loas,matroska,mlp,mov,mp3,mpc,mpc8,mpeg,mpegts,mxf,nistsphere,nut,ogg,qcp,rm,sox,tak,truehd,tta,voc,w64,\
	wav,wtv,wv,xwma";

/// Its place in a video's time is kept: silence goes before a sound that begins later than the picture, and where
/// some is missing. A file of sound alone is not changed by that.
const IN_TIME: &str = "aresample=async=1:first_pts=0";

/// Bytes of its messages that are kept.
const SAID: usize = 4096;

/// `ffmpeg`: the one beside this program, else the first in `PATH`.
pub fn program() -> Option<PathBuf> {
	let own = std::env::current_exe().ok();
	find(
		own.as_deref().and_then(Path::parent),
		std::env::var_os("PATH").as_deref(),
	)
}

fn find(own: Option<&Path>, path: Option<&OsStr>) -> Option<PathBuf> {
	let name = format!("ffmpeg{}", std::env::consts::EXE_SUFFIX);
	let path = path.into_iter().flat_map(std::env::split_paths);
	// (a relative one would be in whatever directory this program was started from)
	let all = own.map(Path::to_path_buf).into_iter().chain(path);
	all.filter(|d| d.is_absolute())
		.map(|d| d.join(&name))
		.find(|p| is_program(p))
}

#[cfg(unix)]
fn is_program(p: &Path) -> bool {
	use std::os::unix::fs::PermissionsExt;
	std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_program(p: &Path) -> bool {
	p.is_file()
}

/// What reads until it is told to stop.
struct Until<'a, R>(R, &'a AtomicBool);

impl<R: Read> Read for Until<'_, R> {
	fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
		match self.1.load(Ordering::Relaxed) {
			true => Err(std::io::Error::other("canceled")),
			false => self.0.read(b),
		}
	}
}

/// The sound of the file `p` by the `ffmpeg` at `program`, until `stop` is set.
pub fn file(program: &Path, p: &Path, stop: &AtomicBool) -> Result<Sound, String> {
	// (without the protocol, a name with a colon would be an address)
	let mut input = OsString::from("file:");
	input.push(p);
	let mut c = Command::new(program);
	c.args(["-nostdin", "-hide_banner", "-v", "error"])
		.args(["-protocol_whitelist", "file", "-format_whitelist", FORMATS])
		.arg("-i")
		.arg(input)
		.args(["-vn", "-sn", "-dn", "-af", IN_TIME])
		.args(["-c:a", "pcm_f32le", "-f", "wav", "-"])
		.stdin(Stdio::null())
		.stdout(Stdio::piped())
		.stderr(Stdio::piped());
	#[cfg(windows)]
	{
		use std::os::windows::process::CommandExt;
		const CREATE_NO_WINDOW: u32 = 0x0800_0000;
		c.creation_flags(CREATE_NO_WINDOW);
	}
	let er = |e: std::io::Error| format!("{}: {e}", program.display());
	let mut child = c.spawn().map_err(er)?;
	let (out, err) = (child.stdout.take(), child.stderr.take());
	// (it waits for a reader of its messages as for one of the sound)
	let said = std::thread::spawn(move || err.map_or(String::new(), first));
	let sound = out.map(|o| wav::decode(Until(o, stop), 0));
	if !matches!(sound, Some(Ok(_))) {
		let _ = child.kill();
	}
	let status = child.wait().map_err(er)?;
	let said = said.join().unwrap_or_default();
	match sound {
		_ if stop.load(Ordering::Relaxed) => Err("canceled".into()),
		_ if said.contains("not on whitelist") => {
			Err("a playlist, or a file of a kind that is not read".into())
		}
		_ if said.contains("does not contain any stream") => Err("there is no sound in it".into()),
		Some(Ok(s)) if status.success() => Ok(Sound {
			damage: (!said.is_empty()).then_some(said),
			..s
		}),
		_ if !said.is_empty() => Err(format!("ffmpeg: {said}")),
		Some(Err(e)) => Err(format!("ffmpeg: {}", e.why())),
		_ => Err(format!("ffmpeg: {status}")),
	}
}

/// The first line of what it says, which tells the most, without the part's name before it; the rest is read too.
fn first(mut r: impl Read) -> String {
	let mut b = Vec::new();
	let _ = r.by_ref().take(SAID as u64).read_to_end(&mut b);
	let _ = std::io::copy(&mut r, &mut std::io::sink());
	let text = String::from_utf8_lossy(&b);
	let line = text.lines().map(str::trim).find(|l| !l.is_empty());
	let line = line.unwrap_or("");
	let line = match line.strip_prefix('[').and_then(|l| l.split_once("] ")) {
		Some((_, l)) => l,
		None => line,
	};
	line.chars().take(200).collect()
}

/// The sound of a file that is there as its bytes: for `ffmpeg` they go to a file for as long as it reads them, since
/// the index of many videos and M4A files is at their end.
pub fn bytes(program: &Path, b: &[u8], stop: &AtomicBool) -> Result<Sound, String> {
	let er = |e: std::io::Error| format!("a temporary file: {e}");
	let t = Temporary::new(&std::env::temp_dir(), b).map_err(er)?;
	file(program, &t.0, stop)
}

/// A file that is gone with this.
struct Temporary(PathBuf);

impl Temporary {
	fn new(dir: &Path, b: &[u8]) -> std::io::Result<Temporary> {
		static NEXT: AtomicU64 = AtomicU64::new(0);
		let mut o = std::fs::OpenOptions::new();
		o.write(true).create_new(true);
		#[cfg(unix)]
		std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
		loop {
			let n = NEXT.fetch_add(1, Ordering::Relaxed);
			let p = dir.join(format!("qcli-sound-{}-{n}", std::process::id()));
			match o.open(&p) {
				Ok(mut f) => {
					let t = Temporary(p);
					f.write_all(b)?;
					return Ok(t);
				}
				// (left behind by a program that was killed)
				Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
				Err(e) => return Err(e),
			}
		}
	}
}

impl Drop for Temporary {
	fn drop(&mut self) {
		let _ = std::fs::remove_file(&self.0);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// An empty directory for a test.
	fn dir(name: &str) -> PathBuf {
		let d = std::env::temp_dir().join(format!("qcli-convert-{name}-{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&d);
		std::fs::create_dir_all(&d).unwrap();
		d
	}

	#[test]
	fn the_one_beside_this_program_comes_first() {
		let d = dir("find");
		let name = format!("ffmpeg{}", std::env::consts::EXE_SUFFIX);
		let [own, a, b] = ["own", "a", "b"].map(|n| d.join(n));
		for p in [&own, &a, &b] {
			std::fs::create_dir_all(p).unwrap();
		}
		let path = std::env::join_paths([Path::new("relative"), &a, &b]).unwrap();
		let of = || find(Some(&own), Some(&path));
		assert_eq!(of(), None);
		let make = |d: &Path| {
			let p = d.join(&name);
			std::fs::write(&p, b"").unwrap();
			#[cfg(unix)]
			{
				use std::os::unix::fs::PermissionsExt;
				assert_ne!(of().as_ref(), Some(&p), "not executable yet");
				std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
			}
			p
		};
		let in_b = make(&b);
		assert_eq!(of(), Some(in_b));
		let in_a = make(&a);
		assert_eq!(of(), Some(in_a));
		let beside = make(&own);
		assert_eq!(of(), Some(beside));
		assert_eq!(find(None, None), None);
		// a directory of that name is no program
		std::fs::remove_file(own.join(&name)).unwrap();
		std::fs::create_dir(own.join(&name)).unwrap();
		assert_eq!(of(), Some(a.join(&name)));
		std::fs::remove_dir_all(&d).unwrap();
	}

	#[test]
	fn the_first_message_counts() {
		let of = |s: &str| first(s.as_bytes());
		assert_eq!(
			of("\r\n[in#0 @ 0000] Error opening input: Invalid data\r\nError opening\r\n"),
			"Error opening input: Invalid data"
		);
		assert_eq!(of("a: Invalid [data] found\n"), "a: Invalid [data] found");
		assert_eq!(
			(of(""), of(&"é".repeat(9000)).chars().count()),
			(String::new(), 200)
		);
	}

	/// With a real one, where there is one.
	#[test]
	fn other_files_are_converted() {
		let Some(by) = program() else {
			eprintln!("no ffmpeg: skipped");
			return;
		};
		let never = AtomicBool::new(false);
		// two channels of 0.1 s in the 8 bits of telephones, silence and full scale: half of it on average
		let data = [0xff, 0x80].repeat(800);
		let mut b = wav::tests::file(7, 2, 8000, 8, &data);
		// (it takes no list as short as the one in there)
		let at = b.windows(4).position(|w| w == b"LIST").unwrap();
		b.drain(at..at + 12);
		let s = bytes(&by, &b, &never).unwrap();
		assert_eq!((s.rate, s.samples.len(), s.damage), (8000, 800, None));
		assert!(s.samples.iter().all(|v| (v.abs() - 0.49).abs() < 0.01));
		let d = dir("real");
		// a name that looks like an address or an option, and characters of other scripts
		let p = d.join("-i 録音 é.bin");
		std::fs::write(&p, &b).unwrap();
		assert_eq!(file(&by, &p, &never).unwrap().samples, s.samples);
		let e = file(&by, &p, &AtomicBool::new(true)).unwrap_err();
		assert_eq!(e, "canceled");
		// a list of files does not open them
		let list = d.join("list.ffconcat");
		std::fs::write(d.join("a.wav"), &b).unwrap();
		std::fs::write(&list, "ffconcat version 1.0\nfile a.wav\n").unwrap();
		assert!(file(&by, &list, &never).is_err());
		std::fs::write(&p, "no sound").unwrap();
		assert!(file(&by, &p, &never).unwrap_err().starts_with("ffmpeg: "));
		std::fs::remove_dir_all(&d).unwrap();
	}

	#[test]
	fn a_temporary_file_goes() {
		let d = dir("temporary");
		let (a, b) = (
			Temporary::new(&d, b"abc").unwrap(),
			Temporary::new(&d, b"").unwrap(),
		);
		assert_ne!(a.0, b.0);
		assert_eq!(std::fs::read(&a.0).unwrap(), b"abc");
		drop((a, b));
		assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
		std::fs::remove_dir_all(&d).unwrap();
	}
}
