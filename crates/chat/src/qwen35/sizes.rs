//! The sizes of a model that this engine runs, and which layers it has.

use cardbuild::{muse, refm};

use crate::engine::drafts::CONTROL;
use crate::layers::FEW;

/// Muse-Glimmer's first control token.
const MUSE_CONTROL: usize = 200_000;

/// The last of every [`Sizes::every`] layers is attention to all positions. The others are gated
/// delta-nets (Qwen3.8-27B and its kin), or attention to the last [`Sizes::window`] positions
/// (Muse-Glimmer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sizes {
	/// hidden size
	pub w: usize,
	/// width of the feed-forward part
	pub ff: usize,
	/// layers, as often as they run (the MTP layer is layer `nl`)
	pub nl: usize,
	/// delta-net value heads, if there are delta-nets
	pub h: usize,
	/// attention query heads, key / value heads
	pub hq: usize,
	pub hkv: usize,
	/// width of an attention head
	pub da: usize,
	pub every: usize,
	/// positions that the layers in between see, a position's own among them; none: they are delta-nets
	pub window: Option<usize>,
	/// positions of a call at most that is one job, all of them with logits: a token and the drafts behind it
	pub few: usize,
	/// positions of the drafter's block: a token and as many drafts as may follow each other
	pub block: usize,
}

impl From<refm::Dims> for Sizes {
	fn from(d: refm::Dims) -> Sizes {
		Sizes {
			w: d.w,
			ff: d.ff,
			nl: d.nl,
			h: d.h,
			hq: d.hq,
			hkv: d.hkv,
			da: refm::DA,
			every: d.every,
			window: None,
			few: 2 * FEW,
			block: FEW,
		}
	}
}

impl From<muse::Dims> for Sizes {
	fn from(d: muse::Dims) -> Sizes {
		Sizes {
			w: d.w,
			ff: d.ff,
			nl: d.nl,
			h: 0,
			hq: d.hq,
			hkv: d.hkv,
			da: muse::DA,
			every: d.every,
			window: Some(d.window),
			few: 2 * FEW,
			block: 2 * FEW,
		}
	}
}

impl Sizes {
	/// Whether layer `l` of the main model is attention to all positions.
	pub fn is_attn(&self, l: usize) -> bool {
		l % self.every == self.every - 1
	}

	/// These layers.
	pub fn attn_layers(&self) -> usize {
		self.nl / self.every
	}

	/// Whether an image's tokens turn by their rows and columns; Muse-Glimmer's have positions as any text.
	pub fn by_grid(&self) -> bool {
		self.window.is_none()
	}

	/// The first of the control tokens, which are behind all others.
	pub fn control(&self) -> usize {
		match self.window {
			Some(_) => MUSE_CONTROL,
			None => CONTROL,
		}
	}

	/// Which of them layer `l` is; the MTP layer (`nl`) comes after them.
	pub fn attn_index(&self, l: usize) -> usize {
		l / self.every
	}

	/// Which of the layers with a window layer `l` is, if it is one.
	pub fn windowed(&self, l: usize) -> Option<usize> {
		let one = self.window.is_some() && l < self.nl && !self.is_attn(l);
		one.then(|| l - l / self.every)
	}

	/// The layers with a window.
	pub fn windows(&self) -> usize {
		self.window.map_or(0, |_| self.nl - self.attn_layers())
	}

	/// Width of the mixers' output: the attention's heads, the same as the delta-net's.
	pub fn wo(&self) -> usize {
		self.hq * self.da
	}

	/// Width of the delta-net's joint q / k / v projection, 0 without delta-nets.
	pub fn nqkv(&self) -> usize {
		match self.h {
			0 => 0,
			h => (2 * refm::HK + h) * refm::D,
		}
	}

	/// Width of the attention's keys, and of its values.
	pub fn kv(&self) -> usize {
		self.hkv * self.da
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn each_layer_has_its_keys_in_one_place() {
		let mut d = Sizes {
			w: 6656,
			ff: 19968,
			nl: 52,
			h: 0,
			hq: 32,
			hkv: 2,
			da: 128,
			every: 4,
			window: Some(2048),
			few: 16,
			block: 16,
		};
		assert_eq!((d.wo(), d.kv(), d.nqkv()), (4096, 256, 0));
		assert_eq!((d.attn_layers(), d.windows()), (13, 39));
		let all: Vec<_> = (0..d.nl).filter_map(|l| d.windowed(l)).collect();
		assert_eq!(all, (0..39).collect::<Vec<_>>());
		let all: Vec<_> = (0..d.nl)
			.filter(|&l| d.windowed(l).is_none())
			.map(|l| d.attn_index(l))
			.collect();
		assert_eq!(all, (0..13).collect::<Vec<_>>());
		// (delta-nets keep none, nor does the MTP layer have a window)
		(d.window, d.h) = (None, 48);
		assert_eq!(
			(d.windows(), d.windowed(0), d.windowed(52)),
			(0, None, None)
		);
	}
}
