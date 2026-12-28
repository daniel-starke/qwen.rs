//! The vision tower (Qwen3-VL ViT + merger): its configuration and weights
//! from the checkpoint ([`model`]: a `vision::VisionModel`, the f32
//! reference), and `vis.cfg`, the tower's description beside
//! its weights ([`cfg_text_deep`], read back by [`VisCfg`]).

use crate::st::{parse_json, Checkpoint, Json};
use std::path::Path;
use vision::{Rules, VisionBlock, VisionConfig, VisionModel};

/// Patches per job (`s` of `vis.cfg`).
pub const S: usize = 256;

/// True when the checkpoint has a vision tower.
pub fn has_tower(ck: &Checkpoint) -> bool {
	ck.config.get("vision_config").is_some() && ck.has("model.visual.patch_embed.proj.weight")
}

fn vnum(ck: &Checkpoint, k: &str) -> Result<usize, String> {
	let vc = ck
		.config
		.get("vision_config")
		.ok_or("config.json: no vision_config")?;
	vc.get(k)
		.and_then(Json::num)
		.map(|v| v as usize)
		.ok_or(format!("config.json: vision_config has no {k}"))
}

/// The blocks whose outputs feed deepstack mergers (`deepstack_visual_indexes`).
pub fn deepstack_layers(ck: &Checkpoint) -> Vec<usize> {
	ck.config
		.get("vision_config")
		.and_then(|v| v.get("deepstack_visual_indexes"))
		.map_or(&[][..], Json::arr)
		.iter()
		.filter_map(Json::num)
		.map(|x| x as usize)
		.collect()
}

/// The tower's configuration (`config.json`, `preprocessor_config.json`);
/// an error for a tower with deepstack mergers.
pub fn config(ck: &Checkpoint) -> Result<VisionConfig, String> {
	if !deepstack_layers(ck).is_empty() {
		return Err("vision: deepstack layers are not supported".into());
	}
	config_any(ck)
}

/// [`config`] with or without deepstack mergers.
pub fn config_any(ck: &Checkpoint) -> Result<VisionConfig, String> {
	let num = |k: &str| vnum(ck, k);
	let pp = std::fs::read(ck.dir.join("preprocessor_config.json"))
		.ok()
		.and_then(|b| parse_json(&b).ok());
	let triple = |k: &str| -> [f32; 3] {
		let v: Vec<f32> = pp
			.as_ref()
			.and_then(|p| p.get(k))
			.map_or(&[][..], Json::arr)
			.iter()
			.filter_map(Json::num)
			.map(|x| x as f32)
			.collect();
		if v.len() == 3 {
			[v[0], v[1], v[2]]
		} else {
			[0.5; 3]
		}
	};
	Ok(VisionConfig {
		rules: Rules::Qwen,
		image_size: 0,
		patch_size: num("patch_size")?,
		n_embd: num("hidden_size")?,
		n_ff: num("intermediate_size")?,
		n_layer: num("depth")?,
		n_head: num("num_heads")?,
		proj_dim: num("out_hidden_size")?,
		merge_size: num("spatial_merge_size")?,
		eps: 1e-6,
		mean: triple("image_mean"),
		std: triple("image_std"),
		n_pos: num("num_position_embeddings")?,
	})
}

/// The tokens an image is scaled up to at least (`preprocessor_config.json`:
/// `size.shortest_edge`, which counts pixels).
pub fn least_tokens(ck: &Checkpoint) -> Result<usize, String> {
	let side = vnum(ck, "patch_size")? * vnum(ck, "spatial_merge_size")?;
	let pixels = std::fs::read(ck.dir.join("preprocessor_config.json"))
		.ok()
		.and_then(|b| parse_json(&b).ok())
		.and_then(|p| p.get("size")?.get("shortest_edge")?.num());
	Ok(pixels.map_or(vision::DEFAULT_MIN_TOKENS, |p| {
		(p as usize).div_ceil(side * side)
	}))
}

/// The learned position grid, `[n_pos][embd]`.
pub fn pos_grid(ck: &Checkpoint, cfg: &VisionConfig) -> Result<Vec<f32>, String> {
	ck.mat("model.visual.pos_embed.weight", cfg.n_pos, cfg.n_embd)
}

/// The tower's weights from the checkpoint (`model.visual.*`).
pub fn model(ck: &Checkpoint) -> Result<VisionModel, String> {
	model_with(ck, config(ck)?)
}

/// The tower with its deepstack mergers (Qwen3-VL as Qwen-Image's text
/// encoder).
pub fn model_deepstack(ck: &Checkpoint) -> Result<VisionModel, String> {
	let mut m = model_with(ck, config_any(ck)?)?;
	let merged = m.cfg.n_embd * m.cfg.merge_size * m.cfg.merge_size;
	let p = |n: &str| format!("model.visual.{n}");
	for (j, layer) in deepstack_layers(ck).into_iter().enumerate() {
		if layer >= m.cfg.n_layer {
			return Err(format!(
				"vision: deepstack layer {layer} past the {} blocks",
				m.cfg.n_layer
			));
		}
		let d = |n: &str| p(&format!("deepstack_merger_list.{j}.{n}"));
		m.deepstack.push(vision::DeepMerger {
			layer,
			ln_w: ck.vec(&d("norm.weight"), merged)?,
			ln_b: ck.vec(&d("norm.bias"), merged)?,
			fc1_w: ck.mat(&d("linear_fc1.weight"), merged, merged)?,
			fc1_b: ck.vec(&d("linear_fc1.bias"), merged)?,
			fc2_w: ck.mat(&d("linear_fc2.weight"), m.cfg.proj_dim, merged)?,
			fc2_b: ck.vec(&d("linear_fc2.bias"), m.cfg.proj_dim)?,
		});
	}
	Ok(m)
}

fn model_with(ck: &Checkpoint, cfg: VisionConfig) -> Result<VisionModel, String> {
	let (e, ff, depth, patch, merge) = (
		cfg.n_embd,
		cfg.n_ff,
		cfg.n_layer,
		cfg.patch_size,
		cfg.merge_size,
	);
	let tp = vnum(ck, "temporal_patch_size")?;
	let p = |n: &str| format!("model.visual.{n}");
	// the patch embedding is a Conv3d [e, 3, tp, patch, patch]; a still image
	// is the same frame `tp` times, so its temporal slices sum
	let plen = 3 * patch * patch;
	let w5 = ck.mat(&p("patch_embed.proj.weight"), e, 3 * tp * patch * patch)?;
	let mut patch_w = vec![0f32; e * plen];
	for o in 0..e {
		for c in 0..3 {
			for t in 0..tp {
				let src =
					&w5[(o * 3 + c) * tp * patch * patch + t * patch * patch..][..patch * patch];
				for (d, s) in patch_w[o * plen + c * patch * patch..][..patch * patch]
					.iter_mut()
					.zip(src)
				{
					*d += *s;
				}
			}
		}
	}
	let mut blocks = Vec::with_capacity(depth);
	for l in 0..depth {
		let b = |n: &str| p(&format!("blocks.{l}.{n}"));
		blocks.push(VisionBlock {
			ln1_w: ck.vec(&b("norm1.weight"), e)?,
			ln1_b: ck.vec(&b("norm1.bias"), e)?,
			ln2_w: ck.vec(&b("norm2.weight"), e)?,
			ln2_b: ck.vec(&b("norm2.bias"), e)?,
			qkv_w: ck.mat(&b("attn.qkv.weight"), 3 * e, e)?,
			qkv_b: ck.vec(&b("attn.qkv.bias"), 3 * e)?,
			out_w: ck.mat(&b("attn.proj.weight"), e, e)?,
			out_b: ck.vec(&b("attn.proj.bias"), e)?,
			up_w: ck.mat(&b("mlp.linear_fc1.weight"), ff, e)?,
			up_b: ck.vec(&b("mlp.linear_fc1.bias"), ff)?,
			down_w: ck.mat(&b("mlp.linear_fc2.weight"), e, ff)?,
			down_b: ck.vec(&b("mlp.linear_fc2.bias"), e)?,
		});
	}
	let merged = e * merge * merge;
	Ok(VisionModel {
		patch_b: ck.vec(&p("patch_embed.proj.bias"), e)?,
		pos_w: pos_grid(ck, &cfg)?,
		post_ln_w: ck.vec(&p("merger.norm.weight"), e)?,
		post_ln_b: ck.vec(&p("merger.norm.bias"), e)?,
		mm0_w: ck.mat(&p("merger.linear_fc1.weight"), merged, merged)?,
		mm0_b: ck.vec(&p("merger.linear_fc1.bias"), merged)?,
		mm2_w: ck.mat(&p("merger.linear_fc2.weight"), cfg.proj_dim, merged)?,
		mm2_b: ck.vec(&p("merger.linear_fc2.bias"), cfg.proj_dim)?,
		deepstack: Vec::new(),
		// (transformers' merger: `nn.GELU()`, whatever the blocks' `hidden_act` is)
		gelu_erf: true,
		cfg,
		blocks,
		patch_w,
	})
}

/// `vis.cfg` of a tower set: what the engine needs besides the blobs and
/// `pos.f32` (the learned position grid, `[n_pos][embd]` f32).
pub fn cfg_text(c: &VisionConfig, s: usize) -> String {
	cfg_text_deep(c, s, &[])
}

/// [`cfg_text_deep`] of the checkpoint's tower, and what its images need.
pub fn set_cfg(ck: &Checkpoint) -> Result<String, String> {
	let t = cfg_text_deep(&config_any(ck)?, S, &deepstack_layers(ck));
	Ok(t + &format!("least = {}\n", least_tokens(ck)?))
}

/// [`cfg_text`] of a tower with deepstack mergers at blocks `deep`.
pub fn cfg_text_deep(c: &VisionConfig, s: usize, deep: &[usize]) -> String {
	let t = |v: [f32; 3]| format!("{},{},{}", v[0], v[1], v[2]);
	let d = if deep.is_empty() {
		String::new()
	} else {
		let v: Vec<String> = deep.iter().map(usize::to_string).collect();
		format!("deep = {}\n", v.join(","))
	};
	let d = match c.rules {
		Rules::Qwen => d,
		r => format!("rules = {}\n{d}", r.name()),
	};
	d + &format!(
		"patch = {}\nmerge = {}\nembd = {}\nheads = {}\nlayers = {}\nproj = {}\nnpos = {}\ns = {s}\nmean = {}\nstd = {}\n",
		c.patch_size,
		c.merge_size,
		c.n_embd,
		c.n_head,
		c.n_layer,
		c.proj_dim,
		c.n_pos,
		t(c.mean),
		t(c.std)
	)
}

/// An image as a tower takes it ([`VisCfg::prepare`]).
pub struct Prepared {
	pub patches: Vec<f32>,
	pub pos: Vec<f32>,
	pub hw: Vec<(u32, u32)>,
}

/// `vis.cfg` of a tower, as [`cfg_text_deep`] writes it.
#[derive(Clone, Debug, Default)]
pub struct VisCfg {
	pub patch: usize,
	pub merge: usize,
	pub embd: usize,
	pub heads: usize,
	pub layers: usize,
	/// Width of an output token (the text model's).
	pub proj: usize,
	/// Rows of the learned position grid.
	pub n_pos: usize,
	/// Patches per job.
	pub s: usize,
	pub mean: [f32; 3],
	pub std: [f32; 3],
	/// The blocks whose outputs feed deepstack mergers.
	pub deep: Vec<usize>,
	/// Tokens an image is scaled up to at least, if the set says.
	pub least: Option<usize>,
	/// Tokens an image may have at most, if the set says.
	pub most: Option<usize>,
	/// How its images are prepared.
	pub rules: Rules,
}

impl VisCfg {
	pub fn parse(path: &Path) -> Result<VisCfg, String> {
		let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
		Self::of(&t, path)
	}

	/// The same from the text `t`, which `path` has.
	pub fn of(t: &str, path: &Path) -> Result<VisCfg, String> {
		let mut c = VisCfg::default();
		for line in t
			.lines()
			.map(str::trim)
			.filter(|l| !l.is_empty() && !l.starts_with('#'))
		{
			let (k, v) = line
				.split_once('=')
				.ok_or(format!("{}: bad line {line}", path.display()))?;
			let (k, v) = (k.trim(), v.trim());
			let n = || {
				v.parse::<usize>()
					.map_err(|_| format!("{}: bad value in {line}", path.display()))
			};
			let t3 = || -> Result<[f32; 3], String> {
				let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
				<[f32; 3]>::try_from(f)
					.map_err(|_| format!("{}: bad value in {line}", path.display()))
			};
			match k {
				"patch" => c.patch = n()?,
				"merge" => c.merge = n()?,
				"embd" => c.embd = n()?,
				"heads" => c.heads = n()?,
				"layers" => c.layers = n()?,
				"proj" => c.proj = n()?,
				"npos" => c.n_pos = n()?,
				"s" => c.s = n()?,
				"least" => c.least = Some(n()?),
				"most" => c.most = Some(n()?),
				"rules" => {
					c.rules = Rules::of(v)
						.ok_or_else(|| format!("{}: unknown rules {v}", path.display()))?
				}
				"mean" => c.mean = t3()?,
				"std" => c.std = t3()?,
				"deep" => {
					c.deep = v
						.split(',')
						.map(|x| x.trim().parse::<usize>())
						.collect::<Result<_, _>>()
						.map_err(|_| format!("{}: bad value in {line}", path.display()))?
				}
				_ => return Err(format!("{}: unknown key {k}", path.display())),
			}
		}
		let mm = c.merge * c.merge;
		if c.patch == 0
			|| mm == 0
			|| c.embd == 0
			|| c.heads == 0
			|| c.layers == 0
			|| c.proj == 0
			|| c.s == 0
			|| c.s % mm != 0
			|| c.embd % c.heads != 0
			|| c.deep.iter().any(|&l| l >= c.layers)
		{
			return Err(format!("{}: incomplete", path.display()));
		}
		Ok(c)
	}

	/// Features of one patch (`3 * patch * patch`).
	pub fn plen(&self) -> usize {
		3 * self.patch * self.patch
	}

	/// Tokens an image may have at most: `asked` or, without that, what the model takes, which is the
	/// limit in any case.
	pub fn cap(&self, asked: Option<usize>) -> usize {
		let most = self.most.unwrap_or(usize::MAX);
		let own = self.most.unwrap_or(vision::DEFAULT_MAX_TOKENS);
		asked.unwrap_or(own).min(most)
	}

	/// The grid an image of `width` x `height` pixels is resized to, with [`VisCfg::cap`] tokens at most.
	pub fn grid(&self, size: [usize; 2], asked: Option<usize>) -> Result<vision::Grid, String> {
		let most = self.cap(asked);
		let least = self.least.unwrap_or(vision::DEFAULT_MIN_TOKENS);
		self.rules
			.grid(size, [self.patch, self.merge], [least, most])
	}

	/// What a tower takes of the image `img` on the grid `g`: its patches ([`Rules::patches`]), their
	/// position embeddings from the learned grid `pos`, and their rows and columns.
	pub fn prepare(&self, img: &imgio::Image, g: &vision::Grid, pos: &[f32]) -> Prepared {
		let c = VisionConfig {
			rules: self.rules,
			patch_size: self.patch,
			n_embd: self.embd,
			merge_size: self.merge,
			mean: self.mean,
			std: self.std,
			n_pos: self.n_pos,
			..VisionConfig::default()
		};
		Prepared {
			patches: self.rules.patches(&c, img, g),
			pos: self.rules.positions(&c, pos, g),
			hw: vision::patch_positions(g, self.merge),
		}
	}
}

#[cfg(test)]
mod tests {
	#[test]
	fn tower_config_parses() {
		let d = std::env::temp_dir().join(format!("qwen-rs-viscfg-{}", std::process::id()));
		std::fs::create_dir_all(&d).unwrap();
		let f = d.join("vis.cfg");
		std::fs::write(&f, "# a tower\npatch = 16\nmerge = 2\nembd = 1152\nheads = 16\nlayers = 27\nproj = 5120\nnpos = 2304\ns = 256\nmean = 0.5,0.5,0.5\nstd = 0.5, 0.25, 0.5\n").unwrap();
		let c = super::VisCfg::parse(&f).unwrap();
		assert_eq!(
			(c.patch, c.merge, c.embd, c.heads, c.layers, c.proj, c.n_pos, c.s),
			(16, 2, 1152, 16, 27, 5120, 2304, 256)
		);
		assert_eq!((c.std, c.plen()), ([0.5, 0.25, 0.5], 768));
		assert_eq!((c.rules, c.most), (vision::Rules::Qwen, None));
		let t = "rules = muse\nmost = 9\npatch = 14\nmerge = 2\nembd = 8\nheads = 2\nlayers = 1\nproj = 8\nnpos = 4\ns = 4\n";
		let c = super::VisCfg::of(t, &f).unwrap();
		assert_eq!((c.rules, c.most), (vision::Rules::Muse, Some(9)));
		assert_eq!(c.grid([280, 280], Some(100)).unwrap().tokens(), 9);
		assert_eq!([None, Some(4), Some(100)].map(|n| c.cap(n)), [9, 4, 9]);
		let c = super::VisCfg::default();
		assert_eq!([None, Some(5000)].map(|n| c.cap(n)), [1024, 5000]);
		assert!(super::VisCfg::of("rules = other", &f).is_err());
		// a job must hold whole tokens; an unknown key is an error
		std::fs::write(
			&f,
			"patch = 16\nmerge = 2\nembd = 8\nheads = 2\nlayers = 1\nproj = 8\nnpos = 4\ns = 6\n",
		)
		.unwrap();
		assert!(super::VisCfg::parse(&f).is_err());
		std::fs::write(&f, "patch = 16\nwidth = 3\n").unwrap();
		assert!(super::VisCfg::parse(&f).is_err());
		let _ = std::fs::remove_dir_all(&d);
	}
}
