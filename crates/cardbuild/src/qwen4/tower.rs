//! The vision tower's file, for the discrete GPU's kernels (`qwen4::vision`).
//!
//! | tensor | content |
//! |---|---|
//! | `pos` `F32` `[n_pos][embd]` | the learned position grid |
//! | `patch` | the patch embedding, a still image's two frames added up |
//! | `blocks.L.norm1`, `.qkv`, `.out`, `.norm2`, `.up`, `.down` | block `L` |
//! | `merger.norm`, `merger.1`, `merger.2` | the merger |
//! | `deep.J.norm`, `.1`, `.2` | deepstack merger `J`, its norm over the merged width |
//!
//! A norm is `F32` `[2][embd]`, its weight and its bias. A matrix `NAME` is
//! `F16` `[rows][k]`, which holds the checkpoint's bf16 values exactly unless they are
//! tiny, with `NAME.bias` `F32` `[rows]`. The kernels compute 64 rows at once and 16
//! values of a row, so some matrices have zeros in between: each head of 72 has
//! room for [`HEAD`], and the MLP is as wide as the next multiple of 64.
//!
//! The metadata's `config` is the text of a tower set's `vis.cfg`.

use std::path::Path;

use super::file::{self, Tensor};
use crate::st::Checkpoint;
use crate::vis;

pub const FORMAT: &str = "qwen4-tower";
/// Values a head has room for.
pub const HEAD: usize = 80;
/// Rows of a matrix come in multiples of this.
pub const ROWS: usize = 64;

/// How rows or columns are spread: each group of so many gets room for so many.
pub(crate) type Room = (usize, usize);
pub(crate) const DENSE: Room = (1, 1);

/// `w` `[n][k]` with zeros behind each group of rows and of columns.
fn spread(w: &[f32], k: usize, rows: Room, cols: Room) -> Vec<f32> {
	let n = w.len() / k;
	let width = k.div_ceil(cols.0) * cols.1;
	let mut o = vec![0f32; n.div_ceil(rows.0) * rows.1 * width];
	for (r, row) in w.chunks_exact(k).enumerate() {
		let at = r / rows.0 * rows.1 + r % rows.0;
		let to = o[at * width..][..width].chunks_exact_mut(cols.1);
		for (a, b) in to.zip(row.chunks(cols.0)) {
			a[..b.len()].copy_from_slice(b);
		}
	}
	o
}

/// The matrix `w` of rows of `k` and its bias.
pub(crate) fn mat(
	name: &str,
	(w, b): (&[f32], &[f32]),
	k: usize,
	rows: Room,
	cols: Room,
) -> [Tensor; 2] {
	let (w, b) = (spread(w, k, rows, cols), spread(b, 1, rows, DENSE));
	let mut h = vec![0u16; w.len()];
	quant::f32_to_f16_slice(&w, &mut h);
	[
		Tensor {
			name: name.into(),
			dtype: "F16",
			shape: vec![b.len(), w.len() / b.len()],
			data: h.iter().flat_map(|v| v.to_le_bytes()).collect(),
		},
		Tensor::f32(&format!("{name}.bias"), &[b.len()], &b),
	]
}

pub(crate) fn norm(name: &str, w: &[f32], b: &[f32]) -> Tensor {
	Tensor::f32(name, &[2, w.len()], &[w, b].concat())
}

/// Write the tower of `ck` to `p`.
pub fn write(ck: &Checkpoint, p: &Path) -> Result<(), String> {
	write_model(&vis::model(ck)?, &vis::set_cfg(ck)?, p)
}

/// Write a tower with deepstack mergers (an image model's text encoder's).
pub fn write_deep(ck: &Checkpoint, p: &Path) -> Result<(), String> {
	let m = vis::model_deepstack(ck)?;
	let deep: Vec<usize> = m.deepstack.iter().map(|d| d.layer).collect();
	write_model(&m, &vis::cfg_text_deep(&m.cfg, vis::S, &deep), p)
}

fn write_model(m: &vision::VisionModel, config: &str, p: &Path) -> Result<(), String> {
	let c = &m.cfg;
	let (e, ff, hd) = (c.n_embd, c.n_ff, c.head_dim());
	if hd > HEAD || !e.is_multiple_of(ROWS) || !c.proj_dim.is_multiple_of(ROWS) {
		return Err(format!("the kernels are not for a vision tower of {c:?}"));
	}
	let (heads, wide) = ((hd, HEAD), (ff, ff.next_multiple_of(ROWS)));
	let mut ts = vec![Tensor::f32("pos", &[c.n_pos, e], &m.pos_w)];
	let plen = 3 * c.patch_size * c.patch_size;
	ts.extend(mat("patch", (&m.patch_w, &m.patch_b), plen, DENSE, DENSE));
	for (l, b) in m.blocks.iter().enumerate() {
		let n = |s: &str| format!("blocks.{l}.{s}");
		ts.push(norm(&n("norm1"), &b.ln1_w, &b.ln1_b));
		ts.push(norm(&n("norm2"), &b.ln2_w, &b.ln2_b));
		ts.extend(mat(&n("qkv"), (&b.qkv_w, &b.qkv_b), e, heads, DENSE));
		ts.extend(mat(&n("out"), (&b.out_w, &b.out_b), e, DENSE, heads));
		ts.extend(mat(&n("up"), (&b.up_w, &b.up_b), e, wide, DENSE));
		ts.extend(mat(&n("down"), (&b.down_w, &b.down_b), ff, DENSE, wide));
	}
	let merged = e * c.merge_size * c.merge_size;
	ts.push(norm("merger.norm", &m.post_ln_w, &m.post_ln_b));
	let (a, b) = ((&m.mm0_w[..], &m.mm0_b[..]), (&m.mm2_w[..], &m.mm2_b[..]));
	ts.extend(mat("merger.1", a, merged, DENSE, DENSE));
	ts.extend(mat("merger.2", b, merged, DENSE, DENSE));
	for (j, d) in m.deepstack.iter().enumerate() {
		let n = |s: &str| format!("deep.{j}.{s}");
		ts.push(norm(&n("norm"), &d.ln_w, &d.ln_b));
		let (a, b) = ((&d.fc1_w[..], &d.fc1_b[..]), (&d.fc2_w[..], &d.fc2_b[..]));
		ts.extend(mat(&n("1"), a, merged, DENSE, DENSE));
		ts.extend(mat(&n("2"), b, merged, DENSE, DENSE));
	}
	let config = config.replace('\n', "\\n");
	file::write(p, &[("format", FORMAT.into()), ("config", config)], &ts)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn zeros_come_behind_each_group() {
		let w: Vec<f32> = (1..=8).map(|v| v as f32).collect();
		// two heads of one row, and two of two columns
		assert_eq!(
			spread(&w, 4, (1, 2), (2, 3)),
			[
				[1., 2., 0., 3., 4., 0.],
				[0.; 6],
				[5., 6., 0., 7., 8., 0.],
				[0.; 6]
			]
			.concat()
		);
		// a last group that is not full
		assert_eq!(spread(&w[..3], 3, DENSE, (3, 4)), [1., 2., 3., 0.]);
		assert_eq!(spread(&w, 8, DENSE, DENSE), w);
	}
}
