//! Qwen3-VL vision tower + projector (M9).
//!
//! - **Author:** Daniel Starke
//! - **Copyright:** Copyright 2026 Daniel Starke
//!
//! The f32 reference of the tower (its weights from a checkpoint,
//! `cardbuild::vis`) and the preprocessing the card engines share: it turns
//! an image into the `[n_tokens, n_embd_text]` block of embeddings that gets
//! spliced into the text model's prompt in place of its `<|image_pad|>`
//! tokens.
//!
//! Shape of the thing, for the 27B's tower:
//!
//! ```text
//!   image -> smart_resize -> patches [P, 3*16*16]      (merge-block order)
//!         -> patch_embd (fused Conv3d)   -> [P, 1152]
//!         -+ interpolated position embd  -> [P, 1152]
//!         -> 27 x { LN, 2-D RoPE attn, LN, MLP }
//!         -> post_ln, 2x2 merge          -> [P/4, 4608]
//!         -> mm.0, GELU, mm.2            -> [P/4, 5120]
//! ```
//!
//! Two details are easy to get wrong and produce plausible-looking nonsense
//! rather than an error, so they are called out where they happen: the
//! **merge-block patch order** (`preprocess`) and the fact that the patch
//! embedding is a **Conv3d with temporal patch size 2** whose two temporal
//! slices are both fed the same still frame (summed when the weights load).

pub mod linalg;
pub mod preprocess;
pub mod prompt;
pub mod rules;
#[cfg(test)]
mod tests;
pub mod tower;

pub use preprocess::{patch_positions, patchify, smart_resize, Grid};
pub use prompt::placeholder;
pub use rules::Rules;

/// Default cap on how many merged tokens one image may occupy. 1024 tokens is
/// a 1024x1024-ish image; the tower is O(n^2) in patches, so this is the knob
/// that decides whether an image costs a second or a minute.
/// A tower's own limit takes its place, if its file names one.
pub const DEFAULT_MAX_TOKENS: usize = 1024;
/// Floor, so a thumbnail is still upscaled to something the tower can use.
pub const DEFAULT_MIN_TOKENS: usize = 4;

/// Hyperparameters read from the mmproj's `clip.*` metadata.
#[derive(Debug, Clone, Default)]
pub struct VisionConfig {
	/// how its images are prepared
	pub rules: Rules,
	pub image_size: usize,
	pub patch_size: usize,
	pub n_embd: usize,
	pub n_ff: usize,
	pub n_layer: usize,
	pub n_head: usize,
	/// Output width of the projector: the text model's `n_embd`.
	pub proj_dim: usize,
	pub merge_size: usize,
	pub eps: f32,
	pub mean: [f32; 3],
	pub std: [f32; 3],
	/// Rows in `v.position_embd.weight`; its square root is the side of the
	/// learned position grid that gets interpolated to the real one.
	pub n_pos: usize,
}

impl VisionConfig {
	pub fn head_dim(&self) -> usize {
		self.n_embd / self.n_head
	}
}

/// One transformer block of the tower. Everything is `f32`: the mmproj is BF16
/// on disk (~0.9 GB) and expands to ~1.8 GB, which is noise next to the text
/// model's 16.8 GB and saves a second dequantization path.
pub struct VisionBlock {
	pub ln1_w: Vec<f32>,
	pub ln1_b: Vec<f32>,
	pub ln2_w: Vec<f32>,
	pub ln2_b: Vec<f32>,
	/// `[3 * n_embd, n_embd]`, Q rows then K rows then V rows.
	pub qkv_w: Vec<f32>,
	pub qkv_b: Vec<f32>,
	pub out_w: Vec<f32>,
	pub out_b: Vec<f32>,
	pub up_w: Vec<f32>,
	pub up_b: Vec<f32>,
	pub down_w: Vec<f32>,
	pub down_b: Vec<f32>,
}

/// A Qwen3-VL **deepstack** merger: block `layer`'s output, 2x2-merged,
/// LayerNorm over the merged width (the "post-shuffle" norm), then `fc1`,
/// GELU, `fc2` to the text width. Its rows are added to the text stack's
/// hidden states at the image tokens after one of the first text layers.
pub struct DeepMerger {
	pub layer: usize,
	pub ln_w: Vec<f32>,
	pub ln_b: Vec<f32>,
	pub fc1_w: Vec<f32>,
	pub fc1_b: Vec<f32>,
	pub fc2_w: Vec<f32>,
	pub fc2_b: Vec<f32>,
}

pub struct VisionModel {
	pub cfg: VisionConfig,
	pub blocks: Vec<VisionBlock>,
	/// Patch embedding, `[n_embd, 3 * patch * patch]`, with both temporal
	/// slices already summed.
	pub patch_w: Vec<f32>,
	pub patch_b: Vec<f32>,
	/// Learned position embedding, `[n_pos, n_embd]`.
	pub pos_w: Vec<f32>,
	pub post_ln_w: Vec<f32>,
	pub post_ln_b: Vec<f32>,
	pub mm0_w: Vec<f32>,
	pub mm0_b: Vec<f32>,
	pub mm2_w: Vec<f32>,
	pub mm2_b: Vec<f32>,
	/// Deepstack mergers, by block (empty for the 27B's tower).
	pub deepstack: Vec<DeepMerger>,
	/// The mergers' GELU is the exact (erf) form, as transformers'
	/// `nn.GELU()`; false is llama.cpp's tanh form.
	pub gelu_erf: bool,
}

impl VisionModel {
	/// Grid this model would use for an image of `width x height`.
	pub fn grid_for(&self, width: usize, height: usize, max_tokens: usize) -> Result<Grid, String> {
		smart_resize(
			width,
			height,
			self.cfg.patch_size,
			self.cfg.merge_size,
			DEFAULT_MIN_TOKENS,
			max_tokens.max(1),
		)
	}

	/// Encode one image into `[grid.tokens(), proj_dim]` embeddings, ready to
	/// be spliced over the prompt's `<|image_pad|>` positions.
	pub fn encode(
		&self,
		img: &imgio::Image,
		max_tokens: usize,
	) -> Result<(Vec<f32>, Grid), String> {
		let grid = self.grid_for(img.width, img.height, max_tokens)?;
		let patches = patchify(
			img,
			&grid,
			self.cfg.patch_size,
			self.cfg.merge_size,
			self.cfg.mean,
			self.cfg.std,
		);
		let out = tower::forward(self, &patches, &grid);
		Ok((out, grid))
	}
}
