//! How much of the card's memory the process may take.
//!
//! Windows does not refuse an allocation beyond what it grants a process, it
//! moves memory of the process to system RAM without a word, and every kernel
//! that touches it crawls over the bus. So whoever fills VRAM asks here first.
//!
//! There is one plan for the process, whatever models are in it: the limit counts
//! what all of them hold, on however many devices ([`held`]). A model that fills
//! VRAM takes what is left ([`State::left`]); one that works next to it, as an
//! image model does for a job, has it give some back first.

use std::sync::atomic::AtomicU64;
use std::sync::Mutex;

/// The process's own limit, everything included: 15.5 GiB.
pub const CAP: u64 = 31 << 29;

/// The card's memory as the driver reports it (`VK_EXT_memory_budget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
	/// what Windows grants the process now; other applications lower it, but
	/// the figure follows only once this process takes memory, up to a tenth of
	/// a second later
	pub budget: u64,
	/// what the process holds already
	pub used: u64,
}

impl State {
	/// What the process may still allocate: up to `cap` and the budget,
	/// less `reserve`.
	fn room(&self, cap: u64, reserve: u64) -> u64 {
		cap.min(self.budget)
			.saturating_sub(self.used)
			.saturating_sub(reserve)
	}

	/// The process holds more than `cap` or than it is granted, so Windows
	/// moves memory of it to system RAM.
	fn over(&self, cap: u64) -> bool {
		self.used > cap.min(self.budget)
	}

	/// What the process may still allocate of it, less `reserve`.
	pub fn left(&self, reserve: u64) -> u64 {
		self.room(cap(), reserve)
	}

	/// The process holds more than it may: something has to be given back.
	pub fn crowded(&self) -> bool {
		self.over(cap())
	}
}

/// The bytes that the process' devices hold of the card of this name, which they
/// keep up to date: the driver's figure may come late.
pub fn held(card: &str) -> &'static AtomicU64 {
	static ALL: Mutex<Vec<(String, &'static AtomicU64)>> = Mutex::new(Vec::new());
	let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
	if let Some((_, n)) = all.iter().find(|(c, _)| c == card) {
		return n;
	}
	let n: &'static AtomicU64 = Box::leak(Box::default());
	all.push((card.to_string(), n));
	n
}

fn mb(name: &str) -> Option<u64> {
	let v = std::env::var(name).ok()?;
	Some(v.trim().parse::<u64>().ok()? << 20)
}

/// [`CAP`], or what `QWEN_VRAM_CAP_MB` lowers it to.
pub fn cap() -> u64 {
	mb("QWEN_VRAM_CAP_MB").map_or(CAP, |v| v.min(CAP))
}

/// What a plan leaves free: `QWEN_VRAM_RESERVE_MB`, else `default` bytes.
pub fn reserve(default: u64) -> u64 {
	mb("QWEN_VRAM_RESERVE_MB").unwrap_or(default)
}

#[cfg(test)]
mod tests {
	use super::*;

	const G: u64 = 1 << 30;

	#[test]
	fn a_card_is_counted_once_for_all_its_devices() {
		use std::sync::atomic::Ordering::Relaxed;
		held("a card of a test").fetch_add(3, Relaxed);
		held("another one").fetch_add(5, Relaxed);
		assert_eq!(held("a card of a test").fetch_add(4, Relaxed), 3);
		assert_eq!(held("a card of a test").load(Relaxed), 7);
	}

	#[test]
	fn the_smaller_limit_counts() {
		let s = |budget, used| State { budget, used };
		assert_eq!(s(20 * G, 2 * G).room(CAP, G), CAP - 3 * G);
		assert_eq!(s(14 * G, 2 * G).room(CAP, G), 11 * G);
		// more in use than granted: nothing, not a wrap around
		assert_eq!(s(2 * G, 3 * G).room(CAP, G), 0);
		assert_eq!(s(2 * G, G).room(CAP, 2 * G), 0);
		assert!(s(14 * G, 15 * G).over(CAP) && s(20 * G, 16 * G).over(CAP));
		assert!(!s(14 * G, 14 * G).over(CAP));
	}
}
