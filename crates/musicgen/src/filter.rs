//! The noise filter behind the decoder. The decoder can place noise only on the grid of its latent's rows:
//! above some kHz, breath, consonants and cymbals have the same waveform again after one, two or three
//! rows, which sounds like interference on the voice. The filter looks for that in spectra of 21 ms and
//! puts other noise in its place, of the same power by frequency and time and the same covariance of the
//! channels (`shaders/nf_cell.glsl`). Attacks stay as they are, and with [`Level::Balanced`] partials
//! too, which are taken out before (`shaders/nf_tone.glsl`).
//!
//! The new noise depends on a sample's place in the song alone, so the pieces that a song is filtered in
//! do not show, and what a retake keeps of a song stays the same.

/// How much is filtered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Level {
	/// the decoder's sound as it is
	Off,
	/// partials are spared
	#[default]
	Balanced,
	/// everything that comes again, for voices with much noise; takes some of the overtones too
	Strong,
}

impl Level {
	/// The levels' names.
	pub const NAMES: [&str; 3] = ["off", "balanced", "strong"];

	pub fn of(name: &str) -> Result<Level, String> {
		match Level::NAMES.iter().position(|n| *n == name) {
			Some(0) => Ok(Level::Off),
			Some(1) => Ok(Level::Balanced),
			Some(_) => Ok(Level::Strong),
			None => Err(format!(
				"noise filter {name:?}: want one of {}",
				Level::NAMES.join(", ")
			)),
		}
	}
}

#[cfg(feature = "vulkan")]
pub use on_card::Filter;

#[cfg(feature = "vulkan")]
mod on_card {
	use cardbuild::gpu::{At, Gpu};
	use offload::card::{Card, Disp, Pipe};

	use super::Level;
	use crate::HOP;

	/// Samples that a piece gives, and those around it that they depend on at most; whole rows of the
	/// latent, on which both kinds of frames begin.
	const PIECE: usize = 250 * HOP;
	const AROUND: usize = 13 * HOP;
	/// Samples of the long and the short frames, and from one to the next.
	const LONG: [usize; 2] = [4096, 480];
	const SHORT: [usize; 2] = [1024, 192];
	/// Likeness from which on noise is exchanged, and from which on all of it.
	const LIKE: [f32; 2] = [0.12, 0.35];
	/// How far a partial stands out: one whose phase moves from row to row, and one whose phase stands
	/// still, as that of a line of repeating noise does.
	const PARTIAL: [f32; 2] = [3.0, 8.0];
	const TONE: usize = 3;
	const CELL: usize = 6;

	macro_rules! spv {
		($p:literal) => {
			include_bytes!(concat!("shaders/", $p, ".spv")).as_slice()
		};
	}

	pub struct Filter {
		card: Card,
		/// spectra, frames and their sum, for long and short frames
		long: [Pipe; 3],
		short: [Pipe; 3],
		tone: Vec<Pipe>,
		cell: Vec<Pipe>,
	}

	fn push(a: &[Option<At>], n: &[usize], f: &[f32]) -> Vec<u32> {
		let a = a.iter().map(|a| a.map_or(0, |a| a.addr()));
		let mut v: Vec<u32> = a.flat_map(|a| [a as u32, (a >> 32) as u32]).collect();
		v.extend(n.iter().map(|&n| n as u32));
		v.extend(f.iter().map(|f| f.to_bits()));
		v
	}

	fn disp(pipe: &Pipe, push: Vec<u32>, grid: [usize; 3]) -> Disp<'_> {
		Disp {
			pipe,
			bufs: Vec::new(),
			push,
			grid: grid.map(|g| g as u32),
			args: None,
		}
	}

	impl Filter {
		pub fn load(card: &Card) -> Result<Filter, String> {
			let one = |s: &[u8]| card.pipe(s, &[]);
			let all = |s: &[u8], n: usize| -> Result<Vec<Pipe>, String> {
				(0..n as u32).map(|i| card.pipe(s, &[i])).collect()
			};
			Ok(Filter {
				card: card.clone(),
				long: [
					one(spv!("nf_spec_l"))?,
					one(spv!("nf_back_l"))?,
					one(spv!("ola"))?,
				],
				short: [
					one(spv!("nf_spec_s"))?,
					one(spv!("nf_back_s"))?,
					one(spv!("ola_s"))?,
				],
				tone: all(spv!("nf_tone"), TONE)?,
				cell: all(spv!("nf_cell"), CELL)?,
			})
		}

		/// Filters `sound`, left and right by turns.
		pub fn run(&self, g: &mut Gpu, sound: &mut [f32], level: Level) -> Result<(), String> {
			if level == Level::Off || sound.is_empty() {
				return Ok(());
			}
			let start = g.mark();
			let r = self.pieces(g, sound, level == Level::Strong, PIECE);
			g.reset(&start);
			r
		}

		/// In pieces of `piece` samples, whole rows of the latent.
		pub(super) fn pieces(
			&self,
			g: &mut Gpu,
			sound: &mut [f32],
			strong: bool,
			piece: usize,
		) -> Result<(), String> {
			let all = sound.len() / 2;
			let most = all.min(piece + 2 * AROUND);
			let t = |[_, hop]: [usize; 2]| most / hop + 1;
			let s = g.alloc(2 * most)?;
			let part = g.alloc(2 * most)?;
			let tones = match strong {
				true => None,
				false => {
					let n = t(LONG) * LONG[0];
					// spectra, stillness, peaks, the partials' spectra, frames, sound
					let a = [2 * n, n, n / 2, 2 * n, 2 * n, 2 * most].map(|n| g.alloc(n));
					Some(a.into_iter().collect::<Result<Vec<_>, _>>()?)
				}
			};
			let n = t(SHORT) * SHORT[0];
			// spectra of the sound and of noise, power, u, power around, c, d, g, change, frames
			let a = [
				2 * n,
				2 * n,
				n / 2,
				2 * n,
				n / 2,
				2 * n,
				2 * n,
				n,
				2 * n,
				2 * n,
			];
			let cells = a.map(|n| g.alloc(n));
			let cells = cells.into_iter().collect::<Result<Vec<_>, _>>()?;
			// (a piece needs the sound before it as it was)
			let mut before = Vec::new();
			for at in (0..all).step_by(piece) {
				let from = at.saturating_sub(AROUND);
				let to = (at + piece + AROUND).min(all);
				let mut x = std::mem::take(&mut before);
				x.extend_from_slice(&sound[2 * at..2 * to]);
				g.upload(s, &x)?;
				let end = (at + piece).min(all);
				before = x[2 * (end.saturating_sub(AROUND) - from)..2 * (end - from)].to_vec();
				let chain = self.chain(s, part, tones.as_deref(), &cells, from, to - from);
				let steps: Vec<&[Disp]> = chain.iter().map(std::slice::from_ref).collect();
				self.card.record_steps(&steps, 1, false)?.run()?;
				let y: Vec<f32> = g.download(part.plus(2 * (at - from)), 2 * (end - at))?;
				let o = &mut sound[2 * at..2 * end];
				o.iter_mut().zip(y).for_each(|(o, y)| *o += y);
			}
			Ok(())
		}

		/// What puts the change of the `n` samples at `s`, the first of which is sample `at` of the song,
		/// into `part`, one after the other.
		fn chain(
			&self,
			s: At,
			part: At,
			tones: Option<&[At]>,
			cells: &[At],
			at: usize,
			n: usize,
		) -> Vec<Disp<'_>> {
			let mut c = Vec::new();
			let [x, w, p, u, e, sums, wide, how, change, frames] = cells[..] else {
				unreachable!("the buffers of `pieces`")
			};
			let groups = n.div_ceil(256);
			if let Some(&[l, still, peaks, only, back, tone]) = tones {
				let t = n / LONG[1] + 1;
				let spec = push(&[Some(s), None, Some(l)], &[t, n, at], &[]);
				c.push(disp(&self.long[0], spec, [1, t, 1]));
				for pipe in &self.tone {
					let to = [l, still, peaks, only].map(Some);
					let to = push(&to, &[t], &PARTIAL);
					c.push(disp(pipe, to, [LONG[0] / 512, t, 1]));
				}
				let to = push(&[Some(only), Some(back)], &[t], &[]);
				c.push(disp(&self.long[1], to, [1, t, 1]));
				let to = push(&[Some(back), Some(tone)], &[t, n], &[]);
				c.push(disp(&self.long[2], to, [groups, 1, 1]));
			}
			let t = n / SHORT[1] + 1;
			let tone = tones.map(|t| t[5]);
			for (from, less, to) in [(Some(s), tone, x), (None, None, w)] {
				let spec = push(&[from, less, Some(to)], &[t, n, at], &[]);
				c.push(disp(&self.short[0], spec, [1, t, 1]));
			}
			for pipe in &self.cell {
				let to = [x, w, p, u, e, sums, wide, how, change].map(Some);
				let to = push(&to, &[t], &LIKE);
				c.push(disp(pipe, to, [SHORT[0] / 512, t, 1]));
			}
			let to = push(&[Some(change), Some(frames)], &[t], &[]);
			c.push(disp(&self.short[1], to, [1, t, 1]));
			let to = push(&[Some(frames), Some(part)], &[t, n], &[]);
			c.push(disp(&self.short[2], to, [groups, 1, 1]));
			c
		}
	}

	impl Drop for Filter {
		fn drop(&mut self) {
			self.card.settle();
			let all = self.long.iter().chain(&self.short);
			let all = all.chain(&self.tone).chain(&self.cell);
			all.for_each(|p| self.card.drop_pipe(*p));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn levels_by_name() {
		assert_eq!(Level::of("balanced"), Ok(Level::default()));
		assert_eq!(Level::of("off"), Ok(Level::Off));
		assert_eq!(Level::of("strong"), Ok(Level::Strong));
		assert!(Level::of("on")
			.unwrap_err()
			.contains("off, balanced, strong"));
	}
	/// Noise that comes again after each row of the latent, a tone and a click, by turns of a second.
	#[cfg(feature = "vulkan")]
	fn sound(rows: usize) -> Vec<f32> {
		use crate::{HOP, SAMPLES};
		let row = crate::noise::seeded(2 * HOP / crate::LATENT, 7);
		let one = |i: usize| {
			let (s, side) = (i / 2, i % 2);
			let t = s as f64 / SAMPLES as f64;
			match s / SAMPLES % 3 {
				0 => 0.05 * row[2 * (s % HOP) + side],
				1 => 0.1 * (t * 6010.0 * std::f64::consts::TAU).sin() as f32,
				_ if s % SAMPLES == SAMPLES / 2 => 0.5,
				_ => 0.0,
			}
		};
		(0..2 * rows * HOP).map(one).collect()
	}

	/// One channel from 5 to 18 kHz, where noise is exchanged in full.
	#[cfg(feature = "vulkan")]
	fn treble(x: &[f32]) -> Vec<f32> {
		use std::f64::consts::PI;
		let taps: Vec<f32> = (-128..=128)
			.map(|i| {
				let i = i as f64;
				let low = |hz: f64| match i == 0.0 {
					true => 2.0 * hz / 48e3,
					false => (2.0 * PI * hz / 48e3 * i).sin() / (PI * i),
				};
				((low(18e3) - low(5e3)) * (0.5 + 0.5 * (PI * i / 129.0).cos())) as f32
			})
			.collect();
		let one: Vec<f32> = x.iter().step_by(2).copied().collect();
		one.windows(taps.len())
			.map(|w| w.iter().zip(&taps).map(|(a, b)| a * b).sum())
			.collect()
	}

	/// The repeating noise is new noise as loud as it was, tone and click stay, and the pieces do not show.
	#[cfg(feature = "vulkan")]
	#[test]
	fn repeating_noise_alone_is_exchanged() {
		use crate::{HOP, SAMPLES};
		let Ok(mut g) = cardbuild::gpu::Gpu::new() else {
			eprintln!("no card: skipped");
			return;
		};
		let f = Filter::load(&g.card().clone()).unwrap();
		let x = sound(300);
		let mut y = x.clone();
		f.run(&mut g, &mut y, Level::Balanced).unwrap();
		let mut z = x.clone();
		f.pieces(&mut g, &mut z, false, 40 * HOP).unwrap();
		let most =
			|a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
		assert!(most(&y, &z) < 1e-5, "pieces: {}", most(&y, &z));
		// the middle of second `s`
		let part = |v: &[f32], s: usize, late: usize| {
			let at = 2 * (s * SAMPLES + SAMPLES / 4 + late);
			v[at..at + SAMPLES].to_vec()
		};
		let like = |v: &[f32], s: usize| {
			let (a, b) = (treble(&part(v, s, 0)), treble(&part(v, s, HOP)));
			let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
			(dot(&a, &b) / dot(&a, &a), dot(&a, &a))
		};
		let ((was, loud), (is, now)) = (like(&x, 3), like(&y, 3));
		assert!(was > 0.99 && is < 0.25, "likeness {was} -> {is}");
		assert!((now / loud - 1.0).abs() < 0.1, "power {loud} -> {now}");
		for s in [4, 5] {
			let d = most(&part(&x, s, 0), &part(&y, s, 0));
			assert!(d < 2e-3, "second {s}: {d}");
		}
	}
}
