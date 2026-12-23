//! The image models behind one interface: the `image.card` path picks the
//! model (its checkpoint's `model_index.json` class), and [`Info`] holds
//! what the interfaces (CLI, MCP, OpenAI Images) need to know before it is
//! loaded: its name, sizes, reference count and knobs.

use crate::h3;
use crate::job::{Options, Output};
use crate::qimage::pipeline;
use std::path::Path;

/// Which model a path holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
	/// Qwen-Image-2.1 (`docs/image.md`).
	QwenImage,
	/// MiniMax-H3-Image (`docs/h3image.md`).
	H3,
}

/// What the interfaces show and check per model.
#[derive(Clone, Copy, Debug)]
pub struct Info {
	/// The id the OpenAI Images routes report.
	pub id: &'static str,
	/// The name in tool descriptions and logs.
	pub name: &'static str,
	/// Most reference images an edit takes.
	pub max_images: usize,
	/// Pixels of the default canvas (and of a size given as an aspect).
	pub area: usize,
	/// Explicit sides: multiples of 32 within this range.
	pub sides: (usize, usize),
	/// Most pixels of an explicit size.
	pub max_area: usize,
	/// Whether a job may choose its denoising steps.
	pub steps: bool,
	/// Whether the output can keep an alpha channel.
	pub alpha: bool,
	/// Whether a smaller image is generated at [`Self::area`] and scaled down.
	pub floor: bool,
	/// What the MCP tools and their instructions say beyond the numbers above.
	pub text: Texts,
}

/// The model's words in the MCP tools and instructions (`server::mcp` writes the rest
/// from [`Info`]'s numbers).
#[derive(Clone, Copy, Debug)]
pub struct Texts {
	/// How to write a prompt: "generate_image makes an image from ...".
	pub prompting: &'static str,
	/// The `prompt` field's description.
	pub prompt_field: &'static str,
	/// What generate_image takes, and a note on sizes and time (may be empty).
	pub gen_what: &'static str,
	pub gen_note: &'static str,
	/// How a prompt names an edit's inputs (`None`: in words, as an example shows).
	pub refs: Option<&'static str>,
	/// Examples of edit prompts.
	pub edit_example: &'static str,
	/// What references cost, a sentence (may be empty).
	pub edit_cost: &'static str,
	/// The canvas, a sentence of the instructions (may be empty).
	pub canvas: &'static str,
	/// Times on this machine's GPU, a sentence of the instructions.
	pub times: &'static str,
	/// The `steps` field's description, if a job may choose its steps.
	pub steps_field: &'static str,
	/// The aspect ratios the tools offer.
	pub aspects: &'static [&'static str],
}

/// One image model: which checkpoints are its, what the interfaces show, and how it
/// is loaded and built.
struct Entry {
	kind: Kind,
	/// Whether a checkpoint directory is this model's; the last entry takes any.
	detect: fn(&Path) -> bool,
	info: Info,
	#[cfg(feature = "vulkan")]
	load: fn(&Path, &mut dyn FnMut(&str, usize, usize)) -> Result<ImageModel, String>,
	/// `(checkpoint, out, parts, say)`, see [`build`].
	#[cfg(feature = "vulkan")]
	build: fn(&Path, &Path, &str, &mut dyn FnMut(&str)) -> Result<(), String>,
}

/// The image models, in the order a checkpoint is matched against them.
static MODELS: [Entry; 2] = [
	Entry {
		kind: Kind::H3,
		detect: h3::config::is_checkpoint,
		info: Info {
			id: "minimax-h3-image",
			name: "MiniMax-H3-Image",
			max_images: h3::pipeline::MAX_IMAGES,
			area: h3::pipeline::MIN_AREA,
			sides: (256, 8192),
			max_area: h3::pipeline::MAX_AREA,
			steps: false,
			alpha: false,
			floor: true,
			text: Texts {
				prompting: "a long, precise English description (subject, composition, camera, style, lighting, colors, any text to render in quotes); the model follows detailed descriptions, so write one rather than a short phrase",
				prompt_field: "A long, precise English description of the image: subject, composition, camera and lens, style, lighting, colors; text to render in quotes. For an edit, refer to the inputs as <Picture 1>, <Picture 2>, ...",
				gen_what: "a detailed text description",
				gen_note: ", 4-16 megapixels, about 8 s for 4 MP",
				refs: Some("<Picture 1>, <Picture 2>, ..."),
				edit_example: "'Put the cat from <Picture 1> on the sofa of <Picture 2>'",
				edit_cost: " Each reference makes the job slower: a 4 MP reference makes a 4 MP image more than twice as long.",
				canvas: "Images are generated at 4 megapixels or more (2048x2048 by default; smaller sizes are generated at 4 MP and scaled down) and look best toward 16 MP. ",
				times: "This is a large model: a 4 MP image takes about 8 s on the GPU (16 MP several times that), and every reference image makes each of the 6 steps longer (a 4 MP reference makes a 4 MP image more than twice as long)",
				steps_field: "",
				aspects: &["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9", "9:21"],
			},
		},
		#[cfg(feature = "vulkan")]
		load: |p, f| Ok(ImageModel::H3(Box::new(h3::pipeline::Model::load(p, f)?))),
		#[cfg(feature = "vulkan")]
		build: h3::cardbuild::build,
	},
	Entry {
		kind: Kind::QwenImage,
		detect: |_| true,
		info: Info {
			id: "qwen-image-2.1-turbo",
			name: "Qwen-Image-2.1",
			max_images: pipeline::MAX_IMAGES,
			area: 1024 * 1024,
			sides: (256, 2048),
			max_area: 2048 * 2048,
			steps: true,
			alpha: true,
			floor: false,
			text: Texts {
				prompting: "a detailed prompt (describe subject, composition, style, lighting, any text to render in quotes)",
				prompt_field: "What to draw: subject, composition, style, lighting, colors; text to render in quotes.",
				gen_what: "a text prompt",
				gen_note: "",
				refs: None,
				edit_example: "'replace the sky with a sunset', 'put the cat from image 1 on the sofa of image 2'",
				edit_cost: "",
				canvas: "",
				times: "A 1 MP image takes about 4 s on the GPU, and each reference image adds about 2 s",
				steps_field: "Denoising steps. Leave it out: the default takes 8 steps, the last one for fine texture. 8 = the model's schedule as shipped (as fast, softer detail), 9 = that and the texture step (~10 % slower, hardly different from the default), 7 and 6 = drafts, 12 and 25 % faster, with frayed small text. Other counts stretch the schedule: they change the composition and look over-sharpened from about 12 on; rarely useful.",
				aspects: &["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"],
			},
		},
		#[cfg(feature = "vulkan")]
		load: |p, f| {
			Ok(ImageModel::QwenImage(Box::new(pipeline::Model::load(
				p, f,
			)?)))
		},
		#[cfg(feature = "vulkan")]
		build: crate::qimage::cardbuild::build,
	},
];

impl Kind {
	fn entry(self) -> &'static Entry {
		MODELS
			.iter()
			.find(|e| e.kind == self)
			.expect("every kind has an entry")
	}

	/// The model whose checkpoint directory `dir` is.
	pub fn of_checkpoint(dir: &Path) -> Kind {
		let e = MODELS.iter().find(|e| (e.detect)(dir));
		e.expect("the last entry takes any").kind
	}

	/// The model at `path`, if it is an image model's card file
	/// ([`cardbuild::cardfile::kind`]): the one its checkpoint is.
	pub fn of(path: &Path) -> Option<Kind> {
		Some(Kind::of_checkpoint(&cardbuild::cardfile::checkpoint(path)?))
	}

	pub fn info(self) -> Info {
		self.entry().info
	}
}

/// Build the image model of the checkpoint `dir` into `out`: `parts` (`te`, `dit`,
/// comma-separated, [`crate::PARTS`]); `say` gets a line per layer.
#[cfg(feature = "vulkan")]
pub fn build(dir: &Path, out: &Path, parts: &str, say: &mut dyn FnMut(&str)) -> Result<(), String> {
	(Kind::of_checkpoint(dir).entry().build)(dir, out, parts, say)
}

impl Info {
	/// Check an explicit size against [`Self::sides`] and [`Self::max_area`].
	pub fn check_size(&self, w: usize, h: usize) -> Result<(usize, usize), String> {
		let (lo, hi) = self.sides;
		if !w.is_multiple_of(32)
			|| !h.is_multiple_of(32)
			|| !(lo..=hi).contains(&w)
			|| !(lo..=hi).contains(&h)
		{
			return Err(format!(
				"size {w}x{h}: sides must be multiples of 32 between {lo} and {hi}"
			));
		}
		if w * h > self.max_area {
			return Err(format!(
				"size {w}x{h}: at most {:.1} megapixels",
				self.max_area as f64 / 1048576.0
			));
		}
		Ok((w, h))
	}
}

/// A loaded image model.
pub enum ImageModel {
	#[cfg(feature = "vulkan")]
	QwenImage(Box<pipeline::Model>),
	#[cfg(feature = "vulkan")]
	H3(Box<h3::pipeline::Model>),
	/// Without the feature `vulkan` there is none.
	#[cfg(not(feature = "vulkan"))]
	None(std::convert::Infallible),
}

impl ImageModel {
	/// True when `path` is something [`Self::load`] takes.
	pub fn is_model(path: &Path) -> bool {
		Kind::of(path).is_some()
	}

	/// Load the model `path` holds; `progress(stage, step, steps)` per layer.
	#[cfg(feature = "vulkan")]
	pub fn load(
		path: &Path,
		mut progress: impl FnMut(&str, usize, usize),
	) -> Result<ImageModel, String> {
		match Kind::of(path) {
			Some(k) => (k.entry().load)(path, &mut progress),
			None => Err(format!(
				"{}: not an image model (a Qwen-Image or MiniMax-H3-Image image.card)",
				path.display()
			)),
		}
	}

	/// Image models run on the discrete GPU only.
	#[cfg(not(feature = "vulkan"))]
	pub fn load(
		path: &Path,
		_progress: impl FnMut(&str, usize, usize),
	) -> Result<ImageModel, String> {
		Err(format!(
			"{}: image models need a build with the feature vulkan",
			path.display()
		))
	}

	pub fn kind(&self) -> Kind {
		match self {
			#[cfg(feature = "vulkan")]
			ImageModel::QwenImage(_) => Kind::QwenImage,
			#[cfg(feature = "vulkan")]
			ImageModel::H3(_) => Kind::H3,
			#[cfg(not(feature = "vulkan"))]
			ImageModel::None(n) => match *n {},
		}
	}

	pub fn info(&self) -> Info {
		self.kind().info()
	}

	/// Round to bf16 as a program computing in bf16 does (the image gate's float noise;
	/// an `image.card` with the checkpoint's weights).
	#[cfg(feature = "vulkan")]
	pub fn round_to_bf16(&self) -> Result<(), String> {
		match self {
			ImageModel::QwenImage(m) => m.round_to_bf16(),
			ImageModel::H3(m) => m.round_to_bf16(),
		}
	}

	pub fn generate(
		&self,
		o: &Options,
		progress: impl FnMut(&str, usize, usize),
	) -> Result<Output, String> {
		#[cfg(not(feature = "vulkan"))]
		let _ = (o, progress);
		match self {
			#[cfg(feature = "vulkan")]
			ImageModel::QwenImage(m) => m.generate(o, progress),
			#[cfg(feature = "vulkan")]
			ImageModel::H3(m) => m.generate(o, progress),
			#[cfg(not(feature = "vulkan"))]
			ImageModel::None(n) => match *n {},
		}
	}

	/// Bytes of the resident weights (text encoder, transformer).
	pub fn resident_bytes(&self) -> (usize, usize) {
		match self {
			#[cfg(feature = "vulkan")]
			ImageModel::QwenImage(m) => m.resident_bytes(),
			#[cfg(feature = "vulkan")]
			ImageModel::H3(m) => m.resident_bytes(),
			#[cfg(not(feature = "vulkan"))]
			ImageModel::None(n) => match *n {},
		}
	}

	/// What runs the transformer, for the log.
	pub fn backend(&self) -> &'static str {
		match self {
			#[cfg(feature = "vulkan")]
			ImageModel::QwenImage(m) => m.backend(),
			#[cfg(feature = "vulkan")]
			ImageModel::H3(m) => m.backend(),
			#[cfg(not(feature = "vulkan"))]
			ImageModel::None(n) => match *n {},
		}
	}

	/// Seconds the load took.
	pub fn load_secs(&self) -> f64 {
		match self {
			#[cfg(feature = "vulkan")]
			ImageModel::QwenImage(m) => m.load_secs,
			#[cfg(feature = "vulkan")]
			ImageModel::H3(m) => m.load_secs,
			#[cfg(not(feature = "vulkan"))]
			ImageModel::None(n) => match *n {},
		}
	}
}

/// Load the model `path` holds and generate one image, the last thing the process does: the model
/// is left to its end, since giving back 14 GB of pages the card has imported takes as long as
/// two denoising steps.
pub fn generate(
	path: &Path,
	o: &Options,
	mut progress: impl FnMut(&str, usize, usize),
) -> Result<Output, String> {
	let m = std::mem::ManuallyDrop::new(ImageModel::load(path, &mut progress)?);
	m.generate(o, progress)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn parts_are_checked() {
		assert!(crate::check_parts("te,dit").is_ok() && crate::check_parts("dit").is_ok());
		let e = crate::check_parts("te,vae").unwrap_err();
		assert!(e.contains("\"vae\"") && e.contains("te,dit"), "{e}");
		assert!(crate::check_parts("").is_err());
	}

	#[test]
	fn the_card_file_says_which_model() {
		let d = std::env::temp_dir().join(format!("imgkind-{}", std::process::id()));
		let (h3, other) = (d.join("h3"), d.join("qimage"));
		std::fs::create_dir_all(&h3).unwrap();
		std::fs::create_dir_all(&other).unwrap();
		let index = r#"{"_class_name": "MiniMaxH3ImagePipeline"}"#;
		std::fs::write(h3.join("model_index.json"), index).unwrap();
		let p = d.join("image.card");
		for (t, k) in [
			("checkpoint = h3\nte = te\n", Some(Kind::H3)),
			("checkpoint = qimage\ndit = dit\n", Some(Kind::QwenImage)),
			("arch = qwen4\nweights = .\n", None),
			("te = te\n", None),
		] {
			std::fs::write(&p, t).unwrap();
			assert_eq!(Kind::of(&p), k, "{t}");
			assert_eq!(ImageModel::is_model(&p), k.is_some());
		}
		// the name does not count
		let q = d.join("image.txt");
		std::fs::write(&q, "checkpoint = qimage\n").unwrap();
		assert_eq!(Kind::of(&q), Some(Kind::QwenImage));
		std::fs::remove_dir_all(&d).unwrap();
	}
}
