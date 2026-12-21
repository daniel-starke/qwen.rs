//! The `.npu` file that describes a model: `key = value` lines, `#` comments.

use std::path::{Path, PathBuf};

/// The lines of the file at `path`: key, value, and the value as a path, a
/// relative one from the file's directory on.
pub fn entries(path: &str) -> Result<Vec<(String, String, PathBuf)>, String> {
	let t = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
	let dir = Path::new(path).parent().unwrap_or(Path::new("."));
	t.lines()
		.map(str::trim)
		.filter(|l| !l.is_empty() && !l.starts_with('#'))
		.map(|l| {
			let (k, v) = l
				.split_once('=')
				.ok_or_else(|| format!("{path}: bad line {l}"))?;
			let (k, v) = (k.trim(), v.trim());
			// (`join` takes an absolute `v` as it is)
			Ok((k.to_string(), v.to_string(), dir.join(v)))
		})
		.collect()
}

/// The model family the file names (`arch = ...`); the 27B's files name none.
pub fn arch(path: &str) -> Option<String> {
	let e = entries(path).ok()?;
	e.into_iter().find(|e| e.0 == "arch").map(|e| e.1)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn keys_values_and_paths() {
		let d = std::env::temp_dir();
		let p = d.join(format!("npufile-{}.npu", std::process::id()));
		std::fs::write(&p, "# a comment\n\narch = x\n emb=a/b \n").unwrap();
		let s = p.to_str().unwrap();
		let e = entries(s).unwrap();
		assert_eq!(arch(s).as_deref(), Some("x"));
		assert_eq!(e[1], ("emb".into(), "a/b".into(), d.join("a/b")));
		std::fs::write(&p, "arch = x\nno value\n").unwrap();
		assert!(entries(s).unwrap_err().contains("no value"));
		std::fs::remove_file(&p).unwrap();
	}
}
