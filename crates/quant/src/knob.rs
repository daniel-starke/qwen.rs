//! Per-thread overrides of `QWEN_*` variables (a request's profile), and the
//! registry of the variables a user sets ([`KNOBS`]).
//!
//! The decode knobs of the speculative paths (draft counts, cut-offs, the
//! context-draft match lengths, Flash-Next's MTP cost model) are read with
//! [`var`] where they are used, every step: a value set for the current
//! thread by a [`Scope`] wins over the process environment. The server
//! opens one per request with the values its profile gives that request's
//! mode and context depth (`server::profile`), and `--tune-profile` opens
//! one per trial. A request's decode loop runs on the thread that handles
//! it, so two requests never see each other's values.
//!
//! A variable the user set in the shell before [`freeze_user_env`] wins
//! over a scope: it is a deliberate override of a profile file. Variables
//! the process sets itself afterwards (a profile's load-time section) do
//! not.

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::OnceLock;

thread_local! {
	static OVERLAY: RefCell<Vec<(String, String)>> = const { RefCell::new(Vec::new()) };
}

static USER_ENV: OnceLock<HashSet<String>> = OnceLock::new();

/// Record which `QWEN_*` variables the environment holds now: from here on
/// they beat any [`Scope`]. Call once at startup, before setting any (the
/// server; `--tune-profile` does not call it, so its trials win).
pub fn freeze_user_env() {
	USER_ENV.get_or_init(|| {
		std::env::vars()
			.map(|(k, _)| k)
			.filter(|k| k.starts_with("QWEN_"))
			.collect()
	});
}

/// Whether the user set `name` before [`freeze_user_env`].
pub fn user_set(name: &str) -> bool {
	USER_ENV.get().is_some_and(|u| u.contains(name))
}

/// The value of `name`: the innermost [`Scope`]'s on this thread, else the
/// environment's; unless the user set it (see [`freeze_user_env`]).
pub fn var(name: &str) -> Option<String> {
	let scoped = || {
		OVERLAY.with(|o| {
			o.borrow()
				.iter()
				.rev()
				.find(|(k, _)| k == name)
				.map(|(_, v)| v.clone())
		})
	};
	let env = || std::env::var(name).ok();
	if user_set(name) {
		env().or_else(scoped)
	} else {
		scoped().or_else(env)
	}
}

/// [`var`] parsed; `None` when unset or unparsable.
pub fn parse<T: std::str::FromStr>(name: &str) -> Option<T> {
	var(name).and_then(|v| v.trim().parse().ok())
}

/// Values of `QWEN_*` variables for this thread until dropped.
pub struct Scope {
	n: usize,
}

impl Scope {
	pub fn new<K: AsRef<str>, V: AsRef<str>>(vals: &[(K, V)]) -> Scope {
		OVERLAY.with(|o| {
			let mut o = o.borrow_mut();
			o.extend(
				vals.iter()
					.map(|(k, v)| (k.as_ref().to_string(), v.as_ref().to_string())),
			);
		});
		Scope { n: vals.len() }
	}
}

impl Drop for Scope {
	fn drop(&mut self) {
		OVERLAY.with(|o| {
			let mut o = o.borrow_mut();
			let keep = o.len() - self.n;
			o.truncate(keep);
		});
	}
}

/// The engines or modes that read a [`Knob`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
	/// Any mode.
	All,
	/// Both card chat engines (`model.card`), and the server in front of them.
	Chat,
	/// The Qwen4 family's engine: Qwen4-35B-A3B and Flash-Next.
	Qwen4,
	/// The 27B's engine (`arch = qwen35`).
	Qwen35,
	/// Image generation.
	Image,
}

/// What `--tune-profile` tries for a per-request knob.
#[derive(Clone, Copy, Debug)]
pub struct Tune {
	/// Where the descent starts; `None`: the engine's draft width less one.
	pub start: Option<&'static str>,
	/// The candidate values, and the fewer ones of `--tune-quick`.
	pub full: &'static [&'static str],
	pub quick: &'static [&'static str],
}

/// A `QWEN_*` variable a user sets: the ones `crates/qcli/README.md` lists.
#[derive(Clone, Copy, Debug)]
pub struct Knob {
	pub name: &'static str,
	/// The value when unset, as the README states it.
	pub default: &'static str,
	pub meaning: &'static str,
	/// Read with [`var`] per request: a profile's sections may set it
	/// (others only its `[load]`).
	pub per_request: bool,
	pub arch: Arch,
	/// The tuner's candidates (per-request knobs only).
	pub tune: Option<Tune>,
}

const fn k(name: &'static str, default: &'static str, arch: Arch, meaning: &'static str) -> Knob {
	Knob {
		name,
		default,
		meaning,
		per_request: false,
		arch,
		tune: None,
	}
}

/// A per-request knob, with the tuner's candidates if any.
const fn r(
	name: &'static str,
	default: &'static str,
	arch: Arch,
	tune: Option<Tune>,
	meaning: &'static str,
) -> Knob {
	Knob {
		name,
		default,
		meaning,
		per_request: true,
		arch,
		tune,
	}
}

const PMIN: Tune = Tune {
	start: Some("0"),
	full: &["0", "0.02", "0.05", "0.1"],
	quick: &["0", "0.05"],
};

/// Every registered knob.
pub const KNOBS: &[Knob] = &[
	// host
	k("QWEN_THREADS", "cores", Arch::All, "worker-pool size of the host-side helpers"),
	k("QWEN_ALLOC_CACHE_MB", "4096", Arch::All, "bound on the recycling allocator; 0 disables it"),
	k("QWEN_KEEP_AWAKE", "on", Arch::All, "0: allow display and system sleep (--no-keep-awake)"),
	k("QWEN_ENERGY", "on", Arch::All, "the energy part of the [eff] line"),
	k("QWEN_POOL_STATS", "unset", Arch::All, "1: [pool] lines after [eff]"),
	k("QWEN_VRAM_RESERVE_MB", "512", Arch::All, "VRAM left free besides the plan"),
	// speculative decoding
	k("QWEN_SUFFIX", "on", Arch::Chat, "context drafts"),
	k("QWEN_SUFFIX_GLOBAL_TOKENS", "1048576", Arch::Chat, "tokens of earlier responses kept for context drafts (server)"),
	r(
		"QWEN_SUFFIX_ENGINE_MIN",
		"6",
		Arch::Chat,
		Some(Tune {
			start: Some("6"),
			full: &["4", "6", "9", "12"],
			quick: &["4", "6", "12"],
		}),
		"match length a context draft needs to replace the engine's drafts, where no step costs choose",
	),
	r(
		"QWEN_SUFFIX_EV",
		"on",
		Arch::Chat,
		Some(Tune {
			start: Some("1"),
			full: &["1", "0"],
			quick: &["1", "0"],
		}),
		"context drafts chosen by expected tokens per step cost; 0: by match length",
	),
	r("QWEN_FLASH_COUPLED", "off", Arch::Chat, None, "1: coupled sampling on a drafting engine"),
	k("QWEN_DRAFT_LOG", "unset", Arch::Chat, "1: a log line per drafted decode step (server)"),
	// the card
	k("QWEN_VRAM_CAP_MB", "15872", Arch::All, "VRAM the process uses at most"),
	k(
		"QWEN_KV_VRAM",
		"32768",
		Arch::Qwen4,
		"contexts of up to N positions keep all keys and values in VRAM; 0: the paged path",
	),
	k(
		"QWEN_KV_VRAM_MAX",
		"the whole context",
		Arch::Qwen35,
		"keys and values of at most N positions in VRAM, as far as they fit",
	),
	k(
		"QWEN_DRAFTER",
		"by the context",
		Arch::Qwen35,
		"at load: dflash or mtp loads only that drafter, none neither",
	),
	k("QWEN_GPU_RECOVER_SECS", "15", Arch::Chat, "seconds to retry loading after a lost device"),
	k(
		"QWEN_PREFILL_EARLY",
		"by the length",
		Arch::Qwen4,
		"experts a short prefill uploads ahead per layer",
	),
	k("QWEN_CARD_SHARES", "unset", Arch::All, "1: the card's time per kernel"),
	k("QWEN_NPU_TIMING", "unset", Arch::Chat, "1: prefill steps and a request timeline per request (server)"),
	k("QWEN_ENGINE_LIVE", "on", Arch::Chat, "0: restore a checkpoint for every request (server)"),
	k("QWEN_NPU_SPEC_DEBUG", "unset", Arch::Chat, "speculative-decoding step log of --generate"),
	k("QWEN_LOAD_TIMING", "unset", Arch::All, "1: [load] spans of a load"),
	// prefix cache, profiles, server
	k("QWEN_PROFILE", "unset", Arch::Chat, "the profile file when --profile is not given"),
	r(
		"QWEN_MTP_N",
		"the build's",
		Arch::Chat,
		Some(Tune {
			start: None,
			full: &["2", "3", "4", "5", "7"],
			quick: &["3", "5", "7"],
		}),
		"MTP drafts per step at most; 0: none",
	),
	r(
		"QWEN_DFLASH_N",
		"the build's",
		Arch::Qwen35,
		Some(Tune {
			start: None,
			full: &["3", "4", "5", "7", "10", "15"],
			quick: &["3", "5", "7", "15"],
		}),
		"DFlash2 drafts per step at most; 0: none",
	),
	r("QWEN_MTP_PMIN", "0", Arch::Chat, Some(PMIN), "an MTP chain ends below this probability of all its drafts"),
	r("QWEN_DFLASH_PMIN", "0", Arch::Qwen35, Some(PMIN), "a DFlash2 chain ends below this probability of all its drafts"),
	k("QWEN_CACHE_INTERVAL", "2.5 s of prefill", Arch::Chat, "a prefix-cache checkpoint every N prompt tokens"),
	k("QWEN_CACHE_BETA", "0.3", Arch::Chat, "eviction weight of a state a kept state extends"),
	k("QWEN_CACHE_HALF_LIFE", "64", Arch::Chat, "cache operations for the recency weight to halve"),
	k("QWEN_CACHE_SHARED_WEIGHT", "2", Arch::Chat, "eviction weight of shared prefixes"),
	k("QWEN_CACHE_WEAR_S_PER_GB", "30", Arch::Chat, "prefill seconds a disk write must save per GB"),
	k("QWEN_CACHE_WRITE_GB_DAY", "64", Arch::Chat, "GB the disk tier writes per day at most"),
	k("QWEN_CACHE_WAIT", "30", Arch::Chat, "seconds a request waits for a state another one stores"),
	k("QWEN_PROGRESS", "unset", Arch::All, "1: --progress"),
	// text recognition
	k("QWEN_PDFIUM", "beside qcli", Arch::All, "pdfium's library, which draws the pages of PDF files"),
	// image generation
	k("QWEN_IMAGE_TIMING", "unset", Arch::Image, "1: per-stage times and memory"),
	k("QWEN_IMAGE_SIGMAS", "unset", Arch::Image, "the denoising sigmas as given"),
	k("QWEN_IMAGE_MIN_AREA", "4 MP", Arch::Image, "MiniMax-H3-Image: the canvas floor in pixels"),
	// measurement / debug
	k("QWEN_VISION_TIMING", "unset", Arch::Chat, "1: per-phase times of the reference vision tower"),
	k("QWEN_SERVER_DEBUG", "unset", Arch::Chat, "1: the exact prompt and raw completion per request"),
];

/// The registered knob `name`.
pub fn knob(name: &str) -> Option<&'static Knob> {
	KNOBS.iter().find(|k| k.name == name)
}

/// Whether `name` is a per-request knob (a profile section may set it).
pub fn per_request(name: &str) -> bool {
	knob(name).is_some_and(|k| k.per_request)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn scopes_nest_and_unwind() {
		let k = "QWEN_KNOB_TEST_UNSET";
		assert_eq!(var(k), None);
		{
			let _a = Scope::new(&[(k, "1")]);
			assert_eq!(parse::<u32>(k), Some(1));
			{
				let _b = Scope::new(&[(k, "2")]);
				assert_eq!(var(k).as_deref(), Some("2"));
			}
			assert_eq!(var(k).as_deref(), Some("1"));
			// other threads do not see it
			std::thread::spawn(move || assert_eq!(var(k), None))
				.join()
				.unwrap();
		}
		assert_eq!(var(k), None);
	}

	#[test]
	fn knobs_are_registered_once() {
		for (i, a) in KNOBS.iter().enumerate() {
			assert!(a.name.starts_with("QWEN_"), "{}", a.name);
			assert!(KNOBS[..i].iter().all(|b| b.name != a.name), "{}", a.name);
			assert!(a.tune.is_none() || a.per_request, "{}", a.name);
		}
		assert!(per_request("QWEN_MTP_N") && !per_request("QWEN_KV_VRAM"));
	}
}
