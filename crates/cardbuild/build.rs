//! Deflates the built-in calibration texts (`calib/*.txt`) into
//! `OUT_DIR/<name>.z`, embedded with `quant::packed_str!("<name>")`.

use std::env;
use std::path::PathBuf;

fn main() {
	let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
	for f in [
		"calib/base.txt",
		"calib/code.txt",
		"calib/poetry.txt",
		"calib/mixed.txt",
		"calib/chat.txt",
		"calib/assist.txt",
		"calib/multi.txt",
		"calib/muse_chat.txt",
		"calib/muse_assist.txt",
		"calib/muse_multi.txt",
	] {
		println!("cargo::rerun-if-changed={f}");
		let raw = std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"));
		let name = format!("{}.z", f.rsplit('/').next().unwrap());
		std::fs::write(
			out.join(name),
			miniz_oxide::deflate::compress_to_vec(&raw, 10),
		)
		.expect("OUT_DIR");
	}
}
