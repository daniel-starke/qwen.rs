//! The quantized model's files: safetensors, whose data starts on a page
//! boundary, so that a first tensor of whole pages can be read into memory a
//! graphics card imports.

use std::path::Path;

/// What the data's offset in the file is a multiple of: the alignment of
/// imported host memory.
pub const PAGE: usize = 4096;

/// A tensor to write.
pub struct Tensor {
	pub name: String,
	/// `F32`, `F16`, `BF16`, `I8` or `U8`
	pub dtype: &'static str,
	pub shape: Vec<usize>,
	pub data: Vec<u8>,
}

impl Tensor {
	pub fn f32(name: &str, shape: &[usize], v: &[f32]) -> Tensor {
		Tensor {
			name: name.into(),
			dtype: "F32",
			shape: shape.into(),
			data: v.iter().flat_map(|v| v.to_le_bytes()).collect(),
		}
	}

	pub fn i8(name: &str, shape: &[usize], v: &[i8]) -> Tensor {
		Tensor {
			name: name.into(),
			dtype: "I8",
			shape: shape.into(),
			data: v.iter().map(|&v| v as u8).collect(),
		}
	}
}

/// Write `ts` in this order, without gaps between them. The file appears
/// under its name once it is whole.
pub fn write(p: &Path, meta: &[(&str, String)], ts: &[Tensor]) -> Result<(), String> {
	use std::io::Write;
	let m: Vec<String> = meta
		.iter()
		.map(|(k, v)| format!("\"{k}\":\"{v}\""))
		.collect();
	let mut h = format!("{{\"__metadata__\":{{{}}}", m.join(","));
	let mut at = 0;
	for t in ts {
		let size = match t.dtype {
			"F32" => 4,
			"F16" | "BF16" => 2,
			_ => 1,
		};
		if t.shape.iter().product::<usize>() * size != t.data.len() {
			return Err(format!(
				"{}: {} bytes for {:?}",
				t.name,
				t.data.len(),
				t.shape
			));
		}
		h += &format!(
			",\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{at},{}]}}",
			t.name,
			t.dtype,
			t.shape,
			at + t.data.len()
		);
		at += t.data.len();
	}
	h.push('}');
	// the format allows spaces behind the header
	let n = (h.len() + 8).next_multiple_of(PAGE) - 8;
	h += &" ".repeat(n - h.len());
	let tmp = p.with_extension("tmp");
	let er = |e: std::io::Error| format!("{}: {e}", p.display());
	let mut f = std::fs::File::create(&tmp).map_err(er)?;
	f.write_all(&(n as u64).to_le_bytes()).map_err(er)?;
	f.write_all(h.as_bytes()).map_err(er)?;
	for t in ts {
		f.write_all(&t.data).map_err(er)?;
	}
	f.sync_all().map_err(er)?;
	drop(f);
	std::fs::rename(&tmp, p).map_err(er)
}
