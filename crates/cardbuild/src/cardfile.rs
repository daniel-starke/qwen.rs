//! The file that names a build's parts: `key = value` lines, `#` comments. Its
//! contents say what it is ([`kind`]): `arch = qwen4`, `qwen35` or `muse` a chat model
//! (`model.card`, read by `chat::config`), `arch = music` a music model (`music.card`, read by
//! `musicgen`), a `checkpoint` line without an `arch` an image model (`image.card`, read by
//! `imagegen`). A GGUF is a chat model of its own
//! ([`crate::loyal`]). Its name does not count.

use std::path::{Path, PathBuf};

/// The DFlash2 drafter's file of a Qwen3.8-27B build, or beside a GGUF.
pub const DFLASH: &str = "dflash.safetensors";

/// What a card file describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
	/// A chat model with hyper-connections and routed experts (`arch = qwen4`).
	Qwen4,
	/// A chat model with a plain residual and dense feed-forward parts (`arch = qwen35`).
	Qwen35,
	/// Muse-Glimmer-1.5-30B ([`crate::muse`]), a chat model with attention only (`arch = muse`).
	Muse,
	/// An image model; which one its checkpoint says.
	Image,
	/// A music model.
	Music,
	/// No card file but a GGUF: a ternary Qwen3.8-27B ([`crate::loyal`]), if any we run.
	Gguf,
}

/// Whether the file at `path` starts as a GGUF does.
pub fn is_gguf(path: impl AsRef<Path>) -> bool {
	use std::io::Read;
	let mut b = [0u8; 4];
	let f = std::fs::File::open(path);
	f.is_ok_and(|mut f| f.read_exact(&mut b).is_ok()) && &b == b"GGUF"
}

/// The lines of the file at `path`: key, value, and the value as a path, a
/// relative one from the file's directory on.
pub fn entries(path: impl AsRef<Path>) -> Result<Vec<(String, String, PathBuf)>, String> {
	let path = path.as_ref();
	let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
	let dir = path.parent().unwrap_or(Path::new("."));
	t.lines()
		.map(str::trim)
		.filter(|l| !l.is_empty() && !l.starts_with('#'))
		.map(|l| {
			let (k, v) = l
				.split_once('=')
				.ok_or_else(|| format!("{}: bad line {l}", path.display()))?;
			let (k, v) = (k.trim(), v.trim());
			// (`join` takes an absolute `v` as it is)
			Ok((k.to_string(), v.to_string(), dir.join(v)))
		})
		.collect()
}

/// What the card file at `path` describes, by its contents; an error names the file.
pub fn kind(path: impl AsRef<Path>) -> Result<Kind, String> {
	let path = path.as_ref();
	if !path.is_file() {
		return Err(format!("{}: no such file", path.display()));
	}
	if is_gguf(path) {
		return Ok(Kind::Gguf);
	}
	let e = entries(path)?;
	let key = |k: &str| e.iter().find(|e| e.0 == k).map(|e| e.1.as_str());
	match (key("arch"), key("checkpoint")) {
		(Some("qwen4"), _) => Ok(Kind::Qwen4),
		(Some("qwen35"), _) => Ok(Kind::Qwen35),
		(Some("muse"), _) => Ok(Kind::Muse),
		(Some("music"), _) => Ok(Kind::Music),
		(Some(a), _) => Err(format!("{}: unknown arch {a}", path.display())),
		(None, Some(_)) => Ok(Kind::Image),
		(None, None) => Err(format!(
			"{}: neither a chat model (arch = qwen4, qwen35 or muse) nor one for music (arch = music) or images (checkpoint = ...)",
			path.display()
		)),
	}
}

/// The `checkpoint` of an image model's card file, from the file's directory on.
pub fn checkpoint(path: impl AsRef<Path>) -> Option<PathBuf> {
	let path = path.as_ref();
	if kind(path).ok()? != Kind::Image {
		return None;
	}
	entries(path)
		.ok()?
		.into_iter()
		.find(|e| e.0 == "checkpoint")
		.map(|e| e.2)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn keys_values_and_paths() {
		let d = std::env::temp_dir();
		let p = d.join(format!("cardfile-{}.card", std::process::id()));
		std::fs::write(&p, "# a comment\n\narch = x\n emb=a/b \n").unwrap();
		let e = entries(&p).unwrap();
		assert_eq!(e[0], ("arch".into(), "x".into(), d.join("x")));
		assert_eq!(e[1], ("emb".into(), "a/b".into(), d.join("a/b")));
		std::fs::write(&p, "arch = x\nno value\n").unwrap();
		assert!(entries(&p).unwrap_err().contains("no value"));
		std::fs::remove_file(&p).unwrap();
	}

	#[test]
	fn the_contents_say_what_it_is() {
		let d = std::env::temp_dir();
		let p = d.join(format!("cardkind-{}.card", std::process::id()));
		for (t, k) in [
			("arch = qwen4\nweights = .", Ok(Kind::Qwen4)),
			("# 27B\narch = qwen35\n", Ok(Kind::Qwen35)),
			("arch = muse\nweights = .", Ok(Kind::Muse)),
			("checkpoint = ck\nte = te\n", Ok(Kind::Image)),
			("arch = music\ncheckpoint = ck\n", Ok(Kind::Music)),
			("arch = llama\n", Err("unknown arch llama")),
			("te = te\n", Err("neither a chat model")),
			("", Err("neither a chat model")),
			("bad line", Err("bad line")),
		] {
			std::fs::write(&p, t).unwrap();
			match (kind(&p), k) {
				(Ok(a), Ok(b)) => assert_eq!(a, b, "{t}"),
				(Err(a), Err(b)) => assert!(a.contains(b) && a.contains("cardkind-"), "{t}: {a}"),
				(a, b) => panic!("{t}: {a:?} vs {b:?}"),
			}
		}
		std::fs::write(&p, b"GGUF\x03\0\0\0\xFF").unwrap();
		assert_eq!(kind(&p), Ok(Kind::Gguf));
		std::fs::write(&p, "checkpoint = ck\n").unwrap();
		assert_eq!(checkpoint(&p), Some(d.join("ck")));
		std::fs::write(&p, "arch = qwen4\ncheckpoint = ck\n").unwrap();
		assert_eq!(checkpoint(&p), None);
		std::fs::remove_file(&p).unwrap();
		assert!(kind(&p).unwrap_err().contains("no such file"));
		assert!(kind(&d).is_err());
	}
}
