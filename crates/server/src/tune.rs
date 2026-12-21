//! `qcli MODEL --tune-profile OUT`: measure this machine's best decode knobs
//! for agentic coding, per thinking mode and context depth, and write them
//! as a profile (`profile.rs`).
//!
//! It loads the model as `--serve` would and runs real requests through
//! the server's own path ([`generate`]: prompt template, tools, prefix
//! cache, drafts), no HTTP:
//!
//! - **Workload.** One agentic conversation: a coding-agent system prompt,
//!   six tools (Read, Edit, Write, Bash, Grep, Glob), a task, then Read
//!   calls whose results are source files (the embedded corpus of this
//!   repository's larger sources, or `--tune-corpus DIR`). It grows to each
//!   depth of `--tune-depths` (default: the base prompt, 16k, 64k and the
//!   context less the decode); at each depth the last tool result carries a
//!   user line asking for the change, so the reply is a short plan and an
//!   Edit call (non-thinking) or reasoning (thinking). Each depth's prompt
//!   extends the previous one, so the prefix cache prefills only what a
//!   depth adds, and every trial at a depth restores the same state.
//! - **Knobs.** Coordinate descent from the code defaults (then from the
//!   previous depth's result): for each knob, every candidate value is run
//!   in `--tune-rounds` interleaved rounds (a round runs all values with
//!   the same seed, so the outputs agree but for near-ties); a value
//!   replaces the current one only when its mean rate relative to the
//!   current one's in the same round exceeds 1 + `MARGIN` (this host has
//!   ~35 % performance-state swings; interleaving is what makes a 2 %
//!   difference visible).
//!
//! Sampling is not tuned: it is the model's, not the machine's (the cards'
//! sets, or the `--profile` given). Earlier responses are cleared before
//! every trial so the cross-request context drafts cannot copy the
//! previous trial's answer.

use super::*;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What `--tune-profile` was asked for.
#[derive(Clone, Debug)]
pub struct TuneOpts {
	pub out: PathBuf,
	/// Prompt depths in tokens; empty = the default ladder.
	pub depths: Vec<usize>,
	/// Tokens decoded per trial.
	pub tokens: usize,
	pub rounds: usize,
	/// Modes to tune (`true` = thinking).
	pub modes: Vec<bool>,
	/// Source files for the tool results instead of the embedded corpus.
	pub corpus: Option<PathBuf>,
	/// Fewer candidate values.
	pub quick: bool,
}

/// A candidate's mean rate must beat the current value's by this much.
const MARGIN: f64 = 0.02;

/// Source files the tool results show, embedded so the tuner needs nothing
/// beside the binary: ~1.1 MB of Rust, ~330k tokens, deflated by
/// `build.rs` (the file list is there). (path, text) per file.
fn embedded_corpus() -> Vec<(String, String)> {
	let mut rest = quant::packed!("corpus.bin");
	let take = |rest: &mut &[u8]| {
		let (n, r) = rest.split_at(4);
		let n = u32::from_le_bytes(n.try_into().unwrap()) as usize;
		let (s, r) = r.split_at(n);
		*rest = r;
		String::from_utf8(s.to_vec()).expect("embedded corpus")
	};
	let mut out = Vec::new();
	while !rest.is_empty() {
		let path = take(&mut rest);
		out.push((path, take(&mut rest)));
	}
	out
}

const SYSTEM: &str = "You are a coding agent working in a user's repository. You \
help with software engineering tasks: reading and changing code, running commands, \
explaining what you find.\n\n\
# How to work\n\
- Read the code before you change it. Use the Read tool for files, Grep and Glob to \
find things, Bash to build and test.\n\
- Keep changes small and in the style of the surrounding code: same naming, same \
comment density, same idioms.\n\
- Prefer editing existing files with the Edit tool over writing new ones. An Edit's \
old_string must match the file exactly, including indentation.\n\
- Do not guess: if a fact can be checked in the code, check it.\n\
- After a change, build and run the tests that cover it, and report the outcome \
faithfully, including failures.\n\n\
# Output\n\
- Be concise. Lead with the result. Do not restate the request.\n\
- Reference code as path:line.\n\
- Before each tool call, say in one short sentence what you are doing.";

const TASK: &str = "The server takes its sampling defaults from a profile now \
(`server::profile`), but nothing reports which values a request actually used. \
Read the server's request path and the files it calls into, one file at a time with \
the Read tool, until you understand where the sampling parameters and the decode \
knobs are resolved. Then add a `sampling` object to the `usage` of every response \
(both APIs) that lists temperature, top_p, top_k, min_p and the penalties the \
request ran with. Keep the change minimal and match the code style.";

/// The user line on the last tool result of each depth.
const NUDGE: &str = "That is enough reading. Write the change now: a short plan, then \
the first Edit call.";

const TOOLS: &str = r#"[
{"name":"Read","description":"Read a file from the local filesystem. Returns its contents.","input_schema":{"type":"object","properties":{"file_path":{"type":"string","description":"Absolute or repository-relative path"},"offset":{"type":"integer","description":"Line to start at"},"limit":{"type":"integer","description":"Number of lines"}},"required":["file_path"]}},
{"name":"Edit","description":"Replace an exact string in a file. old_string must occur exactly once.","input_schema":{"type":"object","properties":{"file_path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["file_path","old_string","new_string"]}},
{"name":"Write","description":"Write a file, replacing it if it exists.","input_schema":{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"}},"required":["file_path","content"]}},
{"name":"Bash","description":"Run a shell command and return its output.","input_schema":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}},
{"name":"Grep","description":"Search file contents with a regular expression.","input_schema":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"glob":{"type":"string"}},"required":["pattern"]}},
{"name":"Glob","description":"Find files by glob pattern.","input_schema":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}},"required":["pattern"]}}
]"#;

/// One knob and its candidate values.
struct Param {
	name: &'static str,
	values: Vec<String>,
}

fn param(name: &'static str, values: &[&str]) -> Param {
	Param {
		name,
		values: values.iter().map(|v| v.to_string()).collect(),
	}
}

/// What the loaded backend drafts with, which decides the knobs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
	/// The discrete GPU's engine with an MTP layer; the verify call's width. The engine
	/// measures its own call costs, so only the knobs are tuned.
	Card(usize),
	/// The same with the DFlash2 drafter.
	CardDflash(usize),
	/// Another engine that verifies drafts.
	EngineSpec,
	EnginePlain,
}

fn kind(l: &Loaded) -> Kind {
	let info = &l.info;
	let k = l.eng.lock().unwrap_or_else(|e| e.into_inner()).spec_k();
	if k <= 1 {
		Kind::EnginePlain
	} else {
		match (info.kind.family, info.kind.drafter) {
			(crate::Family::Other, _) => Kind::EngineSpec,
			(_, crate::Drafter::Dflash) => Kind::CardDflash(k),
			_ => Kind::Card(k),
		}
	}
}

/// The knobs to tune on backend `k`, by name: their candidates and starts
/// come from `quant::knob::KNOBS`.
fn tuned(k: Kind) -> &'static [&'static str] {
	// (context drafts are chosen by expected tokens per call cost; with
	// `QWEN_SUFFIX_EV=0` by match length, `QWEN_SUFFIX_ENGINE_MIN`)
	match k {
		Kind::Card(_) => &["QWEN_MTP_N", "QWEN_MTP_PMIN", "QWEN_SUFFIX_EV"],
		Kind::CardDflash(_) => &["QWEN_DFLASH_N", "QWEN_DFLASH_PMIN", "QWEN_SUFFIX_EV"],
		Kind::EngineSpec => &["QWEN_SUFFIX_ENGINE_MIN"],
		Kind::EnginePlain => &[],
	}
}

/// The code defaults (where descent starts) and the knobs to tune. A
/// draft count's candidates stop at the engine's draft width less one,
/// which is also its start.
fn knobs(k: Kind, quick: bool) -> (Vec<(String, String)>, Vec<Param>) {
	let width = match k {
		Kind::Card(w) | Kind::CardDflash(w) => w,
		Kind::EngineSpec | Kind::EnginePlain => 1,
	};
	let mut defaults = Vec::new();
	let mut params = Vec::new();
	for &name in tuned(k) {
		let t = quant::knob::knob(name)
			.and_then(|k| k.tune)
			.unwrap_or_else(|| panic!("{name} has no tuner candidates"));
		let all = if quick { t.quick } else { t.full };
		let (start, values): (String, Vec<&str>) = match t.start {
			Some(s) => (s.into(), all.to_vec()),
			None => (
				(width - 1).to_string(),
				all.iter()
					.copied()
					.filter(|v| v.parse::<usize>().is_ok_and(|n| n < width))
					.collect(),
			),
		};
		defaults.push((name.to_string(), start));
		params.push(param(name, &values));
	}
	(defaults, params)
}

/// The growing conversation: JSON message objects.
struct Conv {
	files: Vec<(String, String)>,
	/// Next file to read.
	next: usize,
	msgs: Vec<String>,
	/// Estimated prompt tokens of `msgs` (exact after [`Conv::count`]).
	est: usize,
	/// Times the corpus wrapped around.
	wraps: usize,
}

impl Conv {
	fn new(mut files: Vec<(String, String)>) -> Conv {
		// small files first: the base prompt reads one whole
		files.sort_by_key(|f| f.1.len());
		Conv {
			files,
			next: 0,
			msgs: vec![format!(r#"{{"role":"user","content":{}}}"#, jstr(TASK))],
			est: 0,
			wraps: 0,
		}
	}

	/// The request for the conversation so far.
	fn request(&self, think: bool, max_tokens: usize, seed: u64) -> String {
		let thinking = if think {
			// `medium`: no effort instruction in the system turn, so both
			// modes share every cached prefix
			r#""thinking":{"type":"enabled"},"output_config":{"effort":"medium"}"#
		} else {
			r#""thinking":{"type":"disabled"}"#
		};
		format!(
			r#"{{"model":"tune","max_tokens":{max_tokens},"seed":{seed},"stream":false,{thinking},"system":{},"tools":{TOOLS},"messages":[{}]}}"#,
			jstr(SYSTEM),
			self.msgs.join(",")
		)
	}

	/// Read calls until the prompt is about `target` tokens (0: one whole
	/// file); the last result carries [`NUDGE`].
	fn grow(&mut self, tok: &Tokenizer, target: usize) {
		loop {
			let left = target.saturating_sub(self.est);
			if self.msgs.len() > 1 && (target == 0 || left < 64) {
				break;
			}
			if self.next == self.files.len() {
				self.next = 0;
				self.wraps += 1;
			}
			let (path, text) = &self.files[self.next];
			self.next += 1;
			let mut text = text.clone();
			let mut n = tok.encode(&text).len() + 40;
			if target > 0 && n > left + 64 {
				// cut by lines to fit
				let keep = text.len() * left.saturating_sub(40) / n.max(1);
				let cut = text[..keep.min(text.len())].rfind('\n').unwrap_or(0);
				text.truncate(cut);
				n = tok.encode(&text).len() + 40;
			}
			let id = format!("toolu_{:04}", self.msgs.len());
			self.msgs.push(format!(
				r#"{{"role":"assistant","content":[{{"type":"text","text":{}}},{{"type":"tool_use","id":"{id}","name":"Read","input":{{"file_path":{}}}}}]}}"#,
				jstr(&format!("Reading {path}.")),
				jstr(path)
			));
			self.msgs.push(format!(
				r#"{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"{id}","content":{}}}]}}"#,
				jstr(&text)
			));
			self.est += n;
		}
		// the nudge, on the last result
		let last = self.msgs.pop().unwrap();
		let last = last.strip_suffix("]}").unwrap();
		self.msgs.push(format!(
			r#"{last},{{"type":"text","text":{}}}]}}"#,
			jstr(NUDGE)
		));
	}

	/// The exact prompt length of the request (as `count_tokens`).
	fn count(&mut self, l: &Loaded, think: bool) -> Result<usize, String> {
		let req = Json::parse(self.request(think, 1, 0).as_bytes())?;
		let n = count_tokens(l, &req)?;
		self.est = n;
		Ok(n)
	}
}

/// The tool-result files: `dir`'s text sources (sorted, skipping build
/// output), else the embedded corpus.
fn corpus(dir: Option<&Path>) -> Result<Vec<(String, String)>, String> {
	let Some(dir) = dir else {
		return Ok(embedded_corpus());
	};
	let exts = [
		"rs", "py", "c", "h", "cc", "cpp", "hpp", "js", "ts", "go", "java", "md", "toml", "glsl",
		"txt", "json", "sh",
	];
	let mut out = Vec::new();
	let mut stack = vec![dir.to_path_buf()];
	while let Some(d) = stack.pop() {
		let mut ents: Vec<_> = std::fs::read_dir(&d)
			.map_err(|e| format!("{}: {e}", d.display()))?
			.filter_map(|e| e.ok())
			.collect();
		ents.sort_by_key(|e| e.path());
		for e in ents {
			let p = e.path();
			let name = e.file_name().to_string_lossy().into_owned();
			if p.is_dir() {
				if !name.starts_with('.') && name != "target" && name != "node_modules" {
					stack.push(p);
				}
			} else if p
				.extension()
				.is_some_and(|x| exts.contains(&x.to_string_lossy().as_ref()))
			{
				let Ok(t) = std::fs::read_to_string(&p) else {
					continue;
				};
				if (512..400_000).contains(&t.len()) {
					let rel = p.strip_prefix(dir).unwrap_or(&p);
					out.push((rel.to_string_lossy().replace('\\', "/"), t));
				}
			}
		}
	}
	if out.is_empty() {
		return Err(format!("--tune-corpus {}: no source files", dir.display()));
	}
	Ok(out)
}

/// One request; its numbers.
fn trial(l: &Loaded, req: &str) -> Result<GenStats, String> {
	// no drafts from earlier trials' answers
	*l.responses.lock().unwrap_or_else(|e| e.into_inner()) = Arc::default();
	*l.last.lock().unwrap_or_else(|e| e.into_inner()) = None;
	let req = Json::parse(req.as_bytes())?;
	let mut sink: Vec<u8> = Vec::new();
	let mut wire = AnthropicWire {
		stream: false,
		id: new_id(),
		model: "tune".into(),
		open: None,
		index: 0,
	};
	generate(&mut sink, l, &req, &mut wire, 1).map_err(|e| e.to_string())?;
	l.last
		.lock()
		.unwrap_or_else(|e| e.into_inner())
		.take()
		.ok_or_else(|| {
			let body = String::from_utf8_lossy(&sink);
			format!(
				"request failed: {}",
				body.lines().last().unwrap_or_default()
			)
		})
}

fn rate(s: &GenStats) -> f64 {
	s.output_tokens as f64 / s.decode_s.max(1e-9)
}

/// `cur` with `name` set to `v`.
fn with(cur: &[(String, String)], name: &str, v: &str) -> Vec<(String, String)> {
	let mut o: Vec<(String, String)> = cur.iter().filter(|(k, _)| k != name).cloned().collect();
	o.push((name.to_string(), v.to_string()));
	o
}

fn get<'a>(cur: &'a [(String, String)], name: &str) -> Option<&'a str> {
	cur.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// The result of one (depth, mode).
struct Tuned {
	knobs: Vec<(String, String)>,
	default_rate: f64,
	rate: f64,
	tokens_per_step: f64,
}

/// Coordinate descent over `params` from `start` (`fixed` held constant).
#[allow(clippy::too_many_arguments)]
fn descend(
	l: &Loaded,
	conv: &Conv,
	think: bool,
	o: &TuneOpts,
	fixed: &[(String, String)],
	start: &[(String, String)],
	defaults: &[(String, String)],
	params: &[Param],
	label: &str,
) -> Result<Tuned, String> {
	let run = |knobs: &[(String, String)], round: usize| -> Result<GenStats, String> {
		let mut all = fixed.to_vec();
		all.extend(knobs.iter().cloned());
		let _s = quant::knob::Scope::new(&all);
		trial(l, &conv.request(think, o.tokens, 7919 + round as u64))
	};
	let show = |knobs: &[(String, String)]| {
		knobs
			.iter()
			.map(|(k, v)| format!("{}={v}", k.trim_start_matches("QWEN_")))
			.collect::<Vec<_>>()
			.join(" ")
	};
	// the defaults, once per round, for the summary
	let mut def_rate = 0.0;
	for r in 0..o.rounds {
		let s = run(defaults, r)?;
		def_rate += rate(&s) / o.rounds as f64;
	}
	let mut cur = start.to_vec();
	let mut last = (0.0, 0.0);
	for p in params {
		let cv = get(&cur, p.name).unwrap_or_default().to_string();
		let mut vals = p.values.clone();
		if !vals.contains(&cv) {
			vals.push(cv.clone());
		}
		let mut ratio = vec![0.0f64; vals.len()];
		let mut base_sum = (0.0, 0.0);
		for r in 0..o.rounds {
			let base = run(&cur, r)?;
			let br = rate(&base);
			base_sum.0 += br / o.rounds as f64;
			base_sum.1 += base.output_tokens as f64 / base.steps.max(1) as f64 / o.rounds as f64;
			// rotate the order per round
			let n = vals.len();
			for i in 0..n {
				let j = (i + r) % n;
				let v = &vals[j];
				let x = if *v == cv {
					br
				} else {
					let s = run(&with(&cur, p.name, v), r)?;
					let x = rate(&s);
					eprintln!(
						"tune: {label} {}={v}: {x:.2} tok/s ({:.2} tok/step, {} tok) vs {br:.2}",
						p.name.trim_start_matches("QWEN_"),
						s.output_tokens as f64 / s.steps.max(1) as f64,
						s.output_tokens
					);
					x
				};
				ratio[j] += x / br.max(1e-9) / o.rounds as f64;
			}
		}
		let (bi, &best) = ratio
			.iter()
			.enumerate()
			.max_by(|a, b| a.1.total_cmp(b.1))
			.unwrap();
		if vals[bi] != cv && best > 1.0 + MARGIN {
			eprintln!(
				"tune: {label} {} {cv} -> {} (+{:.1} %)",
				p.name.trim_start_matches("QWEN_"),
				vals[bi],
				(best - 1.0) * 100.0
			);
			cur = with(&cur, p.name, &vals[bi]);
			last = (base_sum.0 * best, base_sum.1);
		} else {
			eprintln!(
				"tune: {label} {} stays {cv} (best other {:+.1} %)",
				p.name.trim_start_matches("QWEN_"),
				ratio
					.iter()
					.enumerate()
					.filter(|&(i, _)| vals[i] != cv)
					.map(|(_, &x)| (x - 1.0) * 100.0)
					.fold(f64::NEG_INFINITY, f64::max)
			);
			last = base_sum;
		}
	}
	eprintln!(
		"tune: {label} result {} ({:.2} tok/s, defaults {def_rate:.2})",
		show(&cur),
		last.0
	);
	Ok(Tuned {
		knobs: cur,
		default_rate: def_rate,
		rate: last.0,
		tokens_per_step: last.1,
	})
}

/// Today as YYYY-MM-DD (UTC).
fn today() -> String {
	let secs = std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map_or(0, |d| d.as_secs()) as i64;
	// civil from days (H. Hinnant)
	let z = secs / 86400 + 719468;
	let era = z.div_euclid(146097);
	let doe = z - era * 146097;
	let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
	let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
	let mp = (5 * doy + 2) / 153;
	let d = doy - (153 * mp + 2) / 5 + 1;
	let m = if mp < 10 { mp + 3 } else { mp - 9 };
	let y = yoe + era * 400 + (m <= 2) as i64;
	format!("{y:04}-{m:02}-{d:02}")
}

/// Run the tuner on `l` (see the module docs), whose profile holds only
/// sampling ([`crate::serve_engine`]): the trials' knobs are the only ones.
pub(crate) fn run(l: &Loaded, o: TuneOpts) -> Result<(), String> {
	let t_all = Instant::now();
	let base = &l.cfg.profile;
	let k = kind(l);
	let (defaults, params) = knobs(k, o.quick);
	eprintln!("tune: backend {k:?}, {} knobs", params.len());
	if !l.cache.enabled() {
		eprintln!("tune: warning: no prefix cache (--prompt-cache-mb 0?): every trial prefills its whole prompt");
	}
	let mut conv = Conv::new(corpus(o.corpus.as_deref())?);
	// the base prompt: system, tools, task and one file
	conv.grow(&l.tok, 0);
	let base_n = conv.count(l, false)?;
	let ctx = l.ctx();
	let top = ctx.saturating_sub(o.tokens + 1024);
	let mut depths: Vec<usize> = if o.depths.is_empty() {
		[base_n, 16384, 65536, top].to_vec()
	} else {
		o.depths.clone()
	};
	for d in depths.iter_mut() {
		*d = (*d).max(base_n);
	}
	depths.retain(|&d| d <= top);
	depths.sort_unstable();
	depths.dedup();
	if depths.is_empty() {
		return Err(format!(
			"no depth fits: base prompt {base_n} tokens, context {ctx} (--ctx)"
		));
	}
	eprintln!(
		"tune: depths {depths:?}, {} tokens per trial, {} rounds, context {ctx}",
		o.tokens, o.rounds
	);

	let mut prof = profile::Profile::default();
	prof.load = base.load.clone();
	let mut summary: Vec<String> = Vec::new();
	let mut prev: Vec<Option<Vec<(String, String)>>> = vec![None; 2];
	let mut written: Vec<Vec<(String, String)>> = vec![Vec::new(); 2];
	for (j, &d) in depths.iter().enumerate() {
		if j > 0 || d > conv.est {
			// (the per-file estimate runs ~0.1 % short of the exact count)
			conv.grow(&l.tok, d.saturating_sub(d / 200 + 256).max(conv.est + 1));
		}
		let n = conv.count(l, false)?;
		if n > top {
			return Err(format!(
				"depth {d}: the prompt came out at {n} tokens, past {top}"
			));
		}
		// the band this depth's values apply to: from the geometric middle
		// to the previous depth
		let from = if j == 0 {
			0
		} else {
			((depths[j - 1] as f64 * d as f64).sqrt() as usize) / 1024 * 1024
		};
		// prefill (cached for every trial below)
		let t = Instant::now();
		let s = trial(l, &conv.request(false, 1, 1))?;
		let pre = (s.input_tokens - s.reused) as f64 / s.prefill_s.max(1e-9);
		eprintln!(
			"tune: depth {n}: prefilled {} new tokens in {:.1} s ({pre:.1} tok/s), {:.1} s in all",
			s.input_tokens - s.reused,
			s.prefill_s,
			t.elapsed().as_secs_f64()
		);
		if conv.wraps > 0 {
			eprintln!("tune: warning: the corpus wrapped around {} times (pass a larger --tune-corpus): context drafts will find repeated files", conv.wraps);
		}
		let fixed = Vec::new();
		for &think in &o.modes {
			let mi = think as usize;
			let label = format!("depth {n} {}", if think { "think" } else { "nothink" });
			let start = prev[mi].clone().unwrap_or_else(|| defaults.clone());
			let r = descend(
				l, &conv, think, &o, &fixed, &start, &defaults, &params, &label,
			)?;
			summary.push(format!(
				"{label}: {:.2} tok/s ({:.2} tok/step) tuned, {:.2} with the defaults; prefill {pre:.0} tok/s",
				r.rate, r.tokens_per_step, r.default_rate
			));
			// a section holds what changed against the band before
			let mut vals: Vec<(String, String)> = Vec::new();
			if j == 0 {
				let p = base.resolve(think, 0).params;
				vals.extend([
					("temperature".into(), fmt(p.temperature)),
					("top_p".into(), fmt(p.top_p)),
					("top_k".into(), p.top_k.to_string()),
					("min_p".into(), fmt(p.min_p)),
					("presence_penalty".into(), fmt(p.presence_penalty)),
					("frequency_penalty".into(), fmt(p.frequency_penalty)),
					("repetition_penalty".into(), fmt(p.repeat_penalty)),
				]);
			}
			for (kk, v) in &r.knobs {
				if get(&written[mi], kk) != Some(v.as_str()) {
					vals.push((kk.clone(), v.clone()));
				}
			}
			written[mi] = r.knobs.clone();
			if !vals.is_empty() {
				prof.push(Some(think), from, vals);
			}
			prev[mi] = Some(r.knobs);
		}
		write(&o, &prof, l, k, &depths[..=j], &summary, t_all)?;
	}
	eprintln!(
		"tune: done in {:.1} min: {}",
		t_all.elapsed().as_secs_f64() / 60.0,
		o.out.display()
	);
	for s in &summary {
		eprintln!("tune:   {s}");
	}
	Ok(())
}

fn fmt(x: f32) -> String {
	let s = format!("{x}");
	if s.contains('.') || s.contains('e') {
		s
	} else {
		format!("{s}.0")
	}
}

fn write(
	o: &TuneOpts,
	prof: &profile::Profile,
	l: &Loaded,
	k: Kind,
	depths: &[usize],
	summary: &[String],
	t0: Instant,
) -> Result<(), String> {
	let mut h = vec![
		format!("qwen.rs profile, written by --tune-profile on {}", today()),
		format!(
			"model {} ({k:?}), context {}, {} logical CPUs, {}",
			l.model_id(),
			l.ctx(),
			std::thread::available_parallelism().map_or(0, |n| n.get()),
			std::env::consts::OS
		),
		format!(
			"{} tokens per trial, {} rounds, depths {depths:?}, {:.0} min",
			o.tokens,
			o.rounds,
			t0.elapsed().as_secs_f64() / 60.0
		),
		"".into(),
		"Measured (decode, agentic coding conversation at each depth):".into(),
	];
	h.extend(summary.iter().map(|s| format!("  {s}")));
	h.extend([
		"".into(),
		"Sampling is the model's (the cards' sets unless --profile gave others);".into(),
		"the QWEN_* knobs are this machine's: rerun --tune-profile on another one.".into(),
		"Format and precedence: crates/server/src/profile.rs.".into(),
	]);
	std::fs::write(&o.out, prof.to_text(&h)).map_err(|e| format!("{}: {e}", o.out.display()))
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The knobs, candidates and starts per backend.
	#[test]
	fn knob_lists() {
		let names = |p: &[Param]| -> Vec<(String, Vec<String>)> {
			p.iter()
				.map(|p| (p.name.to_string(), p.values.clone()))
				.collect()
		};
		let v = |s: &[&str]| s.iter().map(|s| s.to_string()).collect::<Vec<_>>();
		let (d, p) = knobs(Kind::Card(8), false);
		assert_eq!(
			d,
			[
				("QWEN_MTP_N", "7"),
				("QWEN_MTP_PMIN", "0"),
				("QWEN_SUFFIX_EV", "1")
			]
			.map(|(a, b)| (a.to_string(), b.to_string()))
		);
		assert_eq!(
			names(&p),
			vec![
				("QWEN_MTP_N".into(), v(&["2", "3", "4", "5", "7"])),
				("QWEN_MTP_PMIN".into(), v(&["0", "0.02", "0.05", "0.1"])),
				("QWEN_SUFFIX_EV".into(), v(&["1", "0"])),
			]
		);
		let (d, p) = knobs(Kind::CardDflash(5), true);
		assert_eq!(d[0], ("QWEN_DFLASH_N".to_string(), "4".to_string()));
		assert_eq!(names(&p)[0].1, v(&["3"]));
		assert_eq!(names(&p)[1].1, v(&["0", "0.05"]));
		let (d, p) = knobs(Kind::EngineSpec, false);
		assert_eq!(
			d,
			vec![("QWEN_SUFFIX_ENGINE_MIN".to_string(), "6".to_string())]
		);
		assert_eq!(names(&p)[0].1, v(&["4", "6", "9", "12"]));
		assert!(knobs(Kind::EnginePlain, false).1.is_empty());
	}

	#[test]
	fn embedded_corpus_unpacks_to_the_sources() {
		let c = embedded_corpus();
		assert_eq!(c.len(), 21);
		assert_eq!(c[0].0, "crates/server/src/lib.rs");
		assert_eq!(c[0].1, include_str!("lib.rs"));
		assert_eq!(c[20].0, "crates/chat/src/engine.rs");
		assert_eq!(c[20].1, include_str!("../../chat/src/engine.rs"));
	}

	#[test]
	fn knob_grids_hold_the_defaults_range() {
		for k in [Kind::Card(8), Kind::CardDflash(8), Kind::EngineSpec] {
			let (d, p) = knobs(k, false);
			for x in &p {
				assert!(!x.values.is_empty(), "{k:?} {}", x.name);
				assert!(get(&d, x.name).is_some(), "{k:?} {} has no default", x.name);
			}
		}
	}

	#[test]
	fn today_is_a_date() {
		let t = today();
		assert_eq!(t.len(), 10);
		assert!(t.starts_with("20"));
	}
}
