//! One request on the engine: prefill (prefix cache, checkpoint cuts),
//! decode (drafts, sampling, the reply's output), the request's log lines.

use crate::*;

/// Answer one request through `wire`: everything between the parsed request
/// (Anthropic-shaped; other APIs translate into it) and the response format.
/// `default_max_tokens` applies when the request sets none; either way the
/// generation is capped at what is left of the context.
pub(crate) fn generate(
	w: &mut dyn Write,
	loaded: &Loaded,
	req: &Json,
	wire: &mut dyn Wire,
	default_max_tokens: usize,
) -> std::io::Result<()> {
	let max_tokens = req
		.get("max_tokens")
		.and_then(|v| v.as_f64())
		.map(|n| n as usize)
		.unwrap_or(default_max_tokens);
	let stop_seqs: Vec<String> = req
		.get("stop_sequences")
		.and_then(|v| v.as_array())
		.map(|a| {
			a.iter()
				.filter_map(|x| x.as_str().map(|s| s.to_string()))
				.collect()
		})
		.unwrap_or_default();

	let tok = &loaded.tok;

	let family = loaded.chat_family();
	let tool_specs = tools::specs_from_request(req, family);
	// The images are only *encoded* (the tower: seconds each) once the prefix
	// cache has said which of them it already holds; an agent session resends
	// every screenshot every turn.
	let def = loaded.cfg.default_thinking();
	let prompt = render_request(tok, family, def, req, &tool_specs, &mut |img| {
		let grid = match &loaded.info.image {
			Some(g) => g.grid(img.width, img.height),
			None => {
				return Err(
					"this engine has no vision tower, so it cannot accept image blocks".into(),
				)
			}
		}
		.map_err(|e| format!("image encode failed: {e}"))?;
		Ok((grid.tokens(), (img, grid)))
	});
	let prompt = match prompt {
		Ok(p) => p,
		Err(e) => return write_error(w, 400, &e),
	};
	let mut prompt = prompt;
	let out = Output::new(tok, &mut prompt, &stop_seqs, loaded.cfg.stream_interval());
	let Prompt {
		ids,
		text,
		images,
		thinking,
		opening,
		..
	} = prompt;
	let input_tokens = ids.len();
	// Generation stops at the end of the context, whatever was asked for; a
	// prompt that does not leave room for one token is refused up front, as
	// llama.cpp does, rather than overrunning the KV reservation. The message is
	// Anthropic's own and the code OpenAI's: clients (Claude Code, OpenCode)
	// recognize these as a context overflow and compact the conversation instead
	// of failing the turn.
	let ctx = loaded.ctx();
	if input_tokens >= ctx {
		return write_error_coded(
			w,
			400,
			&format!(
				"prompt is too long: {input_tokens} tokens > {} maximum (--ctx {ctx})",
				ctx - 1
			),
			Some("context_length_exceeded"),
		);
	}
	let max_tokens = max_tokens.min(ctx - input_tokens);
	// `QWEN_SERVER_DEBUG=1`: the exact prompt and the raw completion, on stderr.
	// Everything about tool use is a text protocol between the template and the
	// parser, and when a call does not come back there is no way to tell which
	// side is wrong without seeing both.
	let debug = out.debug;
	if debug {
		eprintln!(
			"--- PROMPT ({input_tokens} tok) ---
{text}
--- END PROMPT ---"
		);
	}

	// Sampling: the profile's for this mode and prompt length (built in: the
	// model cards' thinking / non-thinking sets), under what the request
	// sets. The penalties apply to the generated tokens only. The Messages
	// API has no repetition-penalty knob, and one hardcoded at 1.1 was
	// actively harmful to tool use: a call is built from repeated tokens by
	// construction (`<parameter=` and `</parameter>` once per argument).
	// `repetition_penalty`, `presence_penalty`, `frequency_penalty` and
	// `min_p` in the request are non-standard escape hatches.
	let prof = loaded.cfg.profile.resolve(thinking, input_tokens);
	let mut params = prof.params;
	for k in profile::SAMPLING_KEYS {
		if let Some(v) = req.get(k).and_then(|v| v.as_f64()) {
			let _ = profile::set_param(&mut params, k, &v.to_string());
		}
	}
	let asked = |k: &str| req.get(k).is_some();
	if asked("temperature") && params.temperature <= 0.0 {
		profile::greedy_penalties(&mut params, &asked);
	}
	// the profile's decode knobs (draft counts, cut-offs; `quant::knob`)
	// for everything this request runs on this thread
	let _knobs = quant::knob::Scope::new(&prof.knobs);
	if debug {
		eprintln!("--- SAMPLING {params:?} knobs {:?}", prof.knobs);
	}
	// Seed per request, not from a constant.
	//
	// This was `Rng::new(1234)`, which made every identical request return a
	// byte-identical reply at *any* temperature: `temperature: 1` asked twice
	// for a made-up coffee shop name returned the same name and the same
	// slogan. The sampling path was working; it was just being handed the same
	// stream every time, so nothing above temperature 0 meant anything across
	// requests. The Messages API has no `seed`, so one is derived from the
	// clock and a counter; `seed` in the request is a non-standard escape
	// hatch for reproducing a run.
	let rng = Rng::new(match req.get("seed").and_then(|v| v.as_f64()) {
		Some(n) => n as u64,
		None => {
			let t = std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.map(|d| d.as_nanos() as u64)
				.unwrap_or(0);
			t ^ MSG_CTR
				.load(Ordering::Relaxed)
				.wrapping_mul(0x9e37_79b9_7f4a_7c15)
		}
	});

	let spans = match image_spans(tok, family.format(), &ids, &images) {
		Ok(s) => s,
		Err(e) => return write_error(w, 400, &e),
	};
	let key = cache_key(&ids, &spans, &images);
	let images = spans
		.iter()
		.zip(images)
		.map(|(s, (img, _))| (s.0, s.1, img))
		.collect();
	let job = EngineJob {
		ids,
		key,
		images,
		input_tokens,
		max_tokens,
		params,
		rng,
		tool_specs,
		opening,
	};
	generate_engine(w, loaded, job, out, wire)
}

/// Between two messages of a reply.
pub(crate) const GAP: &str = "\n\n";

/// The generated tokens' way to the client, the same for every backend:
/// text decoding, the tool-call splitter, stop sequences.
pub(crate) struct Output<'a> {
	tok: &'a Tokenizer,
	/// Reassembles multi-byte characters across tokens; emitting each
	/// token's lossy decode would send U+FFFD for every byte of an emoji.
	sd: StreamDecoder,
	/// Separates prose from `<tool_call>` blocks as they stream. Seeded with
	/// the forced prefix so a `tool_choice`-opened call is parsed like any
	/// other.
	sp: tools::OutputSplitter,
	gate: LeadingSpace,
	/// Another message to the user, or of reasoning, has begun: a blank line
	/// parts it from the one before.
	gaps: [bool; 2],
	stop_seqs: &'a [String],
	debug: bool,
	raw_out: String,
	/// All the visible text so far.
	full: String,
	/// The chat family's parser of calls.
	codec: &'static dyn family::Codec,
	/// The markers are these tokens and never text (Qwen4, Muse-Glimmer), or
	/// text (`None`).
	controls: Option<family::Controls>,
	/// Whether the request asked for thinking: the reply's reasoning goes to the
	/// client. Without it a think block is dropped.
	think: bool,
	/// All the reasoning so far.
	full_think: String,
	/// `thinking.budget_tokens`: tokens inside think blocks after which
	/// they are closed for the model ([`Output::forced`]).
	budget: Option<usize>,
	think_tokens: usize,
	/// Tokens fed in place of samples: the think block's closing, once the
	/// budget is spent.
	queue: std::collections::VecDeque<u32>,
	/// What closes it the first time, and after that ([`Prompt::think_end`]).
	think_end: [Vec<u32>; 2],
	/// Streamed deltas are coalesced: text of kind `pend_think` (reasoning
	/// or visible text) waits in `pend` until `interval` has passed since
	/// the last delta (`sent`). The first delta, a switch of kind and the
	/// end go out at once.
	pend: String,
	pend_think: bool,
	sent: Option<std::time::Instant>,
	interval: std::time::Duration,
}

impl<'a> Output<'a> {
	fn new<T>(
		tok: &'a Tokenizer,
		prompt: &mut Prompt<T>,
		stop_seqs: &'a [String],
		interval: std::time::Duration,
	) -> Output<'a> {
		let on = prompt.thinking;
		let codec = codec(prompt.opening.family);
		Output {
			tok,
			sd: StreamDecoder::new(),
			sp: std::mem::take(&mut prompt.reply),
			gate: LeadingSpace::default(),
			gaps: [false; 2],
			stop_seqs,
			debug: std::env::var("QWEN_SERVER_DEBUG").is_ok(),
			raw_out: String::new(),
			full: String::new(),
			codec,
			controls: codec.controls(tok),
			think: on,
			full_think: String::new(),
			budget: prompt.budget.filter(|_| on),
			think_tokens: 0,
			queue: Default::default(),
			think_end: std::mem::take(&mut prompt.think_end),
			pend: String::new(),
			pend_think: false,
			sent: None,
			interval,
		}
	}

	/// Queue a delta of reasoning (`think`) or visible text; a pending
	/// delta of the other kind goes out first.
	fn queue_delta(
		&mut self,
		w: &mut dyn Write,
		wire: &mut dyn Wire,
		think: bool,
		text: &str,
	) -> std::io::Result<()> {
		if self.pend_think != think {
			self.send(w, wire)?;
			self.pend_think = think;
		}
		self.pend.push_str(text);
		Ok(())
	}

	/// Send the pending delta when `interval` has passed since the last one.
	fn tick(&mut self, w: &mut dyn Write, wire: &mut dyn Wire) -> std::io::Result<()> {
		if self.sent.is_none_or(|t| t.elapsed() >= self.interval) {
			self.send(w, wire)?;
		}
		Ok(())
	}

	/// Send the pending delta, if any.
	fn send(&mut self, w: &mut dyn Write, wire: &mut dyn Wire) -> std::io::Result<()> {
		if self.pend.is_empty() {
			return Ok(());
		}
		let text = std::mem::take(&mut self.pend);
		self.sent = Some(std::time::Instant::now());
		if self.pend_think {
			wire.thinking(w, &text)
		} else {
			wire.text(w, &text)
		}
	}

	/// The next token to feed instead of sampling one: the think block's
	/// end as the model writes it ([`Format::think_end`]) once the reasoning
	/// has used up `budget_tokens`. The model then answers as it would after
	/// closing the block itself.
	fn forced(&mut self) -> Option<u32> {
		let spent = self.budget.is_some_and(|b| self.think_tokens >= b);
		if spent && self.queue.is_empty() && self.sp.in_think() {
			let [now, later] = &mut self.think_end;
			self.queue.extend(std::mem::replace(now, later.clone()));
		}
		self.queue.pop_front()
	}

	/// One generated token; true when a stop sequence has matched.
	fn token(
		&mut self,
		w: &mut dyn Write,
		wire: &mut dyn Wire,
		next: u32,
	) -> std::io::Result<bool> {
		if self.sp.in_think() {
			self.think_tokens += 1;
		}
		let mark = self.controls.as_ref().and_then(|c| c.mark(next));
		let piece = match mark {
			Some(_) => self.sd.flush(), // no character spans a marker
			None => self.sd.push(self.tok, next, true),
		};
		let vis = self.split(&piece);
		let vis = self.visible(&vis);
		if let Some(m) = mark {
			self.sp.mark(m);
			if self.sp.take_begun() {
				self.gate = LeadingSpace::default();
				let gap = |s: &String| !s.is_empty() && !s.ends_with(GAP);
				self.gaps = [gap(&self.full), gap(&self.full_think)];
			}
			if self.debug {
				self.raw_out.push_str(&self.tok.decode(&[next], false));
			}
		}
		self.reasoning(w, wire)?;
		if !vis.is_empty() {
			self.full.push_str(&vis);
			self.queue_delta(w, wire, false, &vis)?;
		}
		self.tick(w, wire)?;
		// Stop sequences match the *visible* text: a client's sequence should
		// not be triggered by the markup of a tool call it never sees.
		Ok(self
			.stop_seqs
			.iter()
			.any(|st| self.full.ends_with(st.as_str())))
	}

	/// What goes to the client of the visible text `t`.
	fn visible(&mut self, t: &str) -> String {
		let mut t = self.gate.push(t);
		if !t.is_empty() && std::mem::take(&mut self.gaps[0]) {
			t.insert_str(0, GAP);
		}
		t
	}

	/// Pass `piece` through the splitter; returns its visible text.
	fn split(&mut self, piece: &str) -> String {
		if self.debug {
			self.raw_out.push_str(piece);
		}
		if self.controls.is_some() {
			self.sp.push_plain(piece)
		} else {
			self.sp.push(piece)
		}
	}

	/// Flush the tail, parse the tool calls and write the response's end.
	fn finish(
		mut self,
		w: &mut dyn Write,
		wire: &mut dyn Wire,
		tool_specs: &[tools::ToolSpec],
		mut stop: Stop,
		usage: &Usage,
	) -> std::io::Result<()> {
		let flushed = self.sd.flush();
		let tail = self.split(&flushed);
		let tail = self.visible(&tail);
		let rest = self.sp.finish();
		let tail = tail + &self.visible(&rest);
		self.reasoning(w, wire)?;
		if !tail.is_empty() {
			self.full.push_str(&tail);
			self.queue_delta(w, wire, false, &tail)?;
		}
		self.send(w, wire)?;

		if self.debug {
			eprintln!(
				"--- RAW OUT ---
{}
--- END RAW ({} calls) ---",
				self.raw_out,
				self.sp.calls.len()
			);
			for (n, c) in self.sp.calls.iter().enumerate() {
				eprintln!(
					"--- CALL {n} ---
{c}
--- END CALL ---"
				);
			}
		}

		// Turn the captured blocks into `tool_use`. A block the parser cannot
		// make a call out of is dropped: the alternative is a `tool_use` with no
		// name, which the client would try to execute.
		let calls: Vec<tools::ParsedCall> = self
			.sp
			.calls
			.iter()
			.flat_map(|raw| self.codec.parse_calls(raw, tool_specs))
			.collect();
		if !calls.is_empty() {
			stop = Stop::ToolUse;
		}
		wire.finish(w, &self.full, &self.full_think, &calls, stop, usage)
	}

	/// Pass on the reasoning the splitter has released, when asked for.
	fn reasoning(&mut self, w: &mut dyn Write, wire: &mut dyn Wire) -> std::io::Result<()> {
		let mut t = self.sp.take_think();
		if self.think && !t.is_empty() {
			if std::mem::take(&mut self.gaps[1]) {
				t.insert_str(0, GAP);
			}
			self.full_think.push_str(&t);
			self.queue_delta(w, wire, true, &t)?;
		}
		Ok(())
	}
}

/// A request's inputs past the prompt, for [`generate_engine`].
pub(crate) struct EngineJob {
	ids: Vec<u32>,
	/// The prefix cache's key for `ids` (`cache_key`: an image's run is a
	/// hash of its pixels).
	key: Vec<u32>,
	/// (start, tokens, pixels) of each image's placeholder run in `ids`.
	images: Vec<(usize, usize, imgio::Image)>,
	input_tokens: usize,
	max_tokens: usize,
	params: SampleParams,
	rng: Rng,
	tool_specs: Vec<tools::ToolSpec>,
	/// For the shared-prefix cuts (`shared_cuts`).
	opening: Opening,
}

/// `generate` on the engine: it is reset, restored from the
/// longest cached prefix when it can snapshot its state (`crates/prefixcache`:
/// turn checkpoints and shared prefixes, on `Loaded::cache`), the rest of the prompt prefilled, then one token
/// per `forward` (or a verify step with the engine's drafts). Images are fed
/// where their runs fall ([`Engine::feed_images`]); a cached prefix's are not
/// encoded again.
pub(crate) fn generate_engine(
	w: &mut dyn Write,
	loaded: &Loaded,
	job: EngineJob,
	mut out: Output,
	wire: &mut dyn Wire,
) -> std::io::Result<()> {
	let EngineJob {
		mut ids,
		key,
		images,
		input_tokens,
		max_tokens,
		params,
		mut rng,
		tool_specs,
		opening,
	} = job;
	// One conversation at a time: the engine's state is the conversation.
	let t_wait = std::time::Instant::now();
	let info = &loaded.info;
	let mut eng = loaded.eng.lock().unwrap_or_else(|e| e.into_inner());
	let waited = t_wait.elapsed().as_secs_f64();
	if waited > 0.5 {
		eprintln!(
			"{}: waited {waited:.1} s for the previous request",
			info.name
		);
	}
	// Prefill before the response starts, so a failure is still an HTTP error.
	let t = std::time::Instant::now();
	let m_prefill = quant::cputime::Meter::start();
	let _ = (quant::parallel::stats(), quant::parallel::stats_sites());
	let cache = &loaded.cache;
	let cacheable = cache.enabled();
	let diverging = if cacheable {
		cache.diverging(&key)
	} else {
		None
	};
	let mut reused = 0usize;
	// `--progress`: the request's log in one prefill and one decode line
	let compact = quant::progress::enabled();
	let mut stored: Vec<(usize, Class)> = Vec::new();
	let spec_k = eng.spec_k();
	let spans: Vec<(usize, usize)> = images.iter().map(|i| (i.0, i.1)).collect();
	let mut n_encoded = 0usize;
	// tokens `a..b`, with the images whose runs they hold
	let mut feed = |eng: &mut Box<dyn Engine>, a: usize, b: usize| -> Result<(), String> {
		let imgs: Vec<(usize, &imgio::Image)> = images
			.iter()
			.filter(|i| i.0 >= a && i.0 + i.1 <= b)
			.map(|i| (i.0 - a, &i.2))
			.collect();
		if imgs.is_empty() {
			return eng.feed(&ids[a..b]);
		}
		n_encoded += imgs.len();
		eng.feed_images(&ids[a..b], &imgs)
	};
	// `QWEN_NPU_TIMING=1`: one line per request with the time of each step
	// of the prefill below (what the `prefilled ... tok/s` line sums)
	let phases = std::cell::RefCell::new(Vec::<(String, f64)>::new());
	let lap = std::cell::Cell::new(std::time::Instant::now());
	let mark = |what: String| {
		let now = std::time::Instant::now();
		phases
			.borrow_mut()
			.push((what, (now - lap.replace(now)).as_secs_f64()));
	};
	// The engine's state after the previous request (its prompt and reply),
	// when this prompt extends it: continued as is, no reset or restore,
	// and the reply is not prefilled again. Taken: a failure leaves none.
	let live = loaded
		.live
		.lock()
		.unwrap_or_else(|e| e.into_inner())
		.take()
		.filter(|l| {
			loaded.keep_live
				&& (spec_k > 1 || cacheable)
				&& images.is_empty()
				&& l.len() < ids.len()
				&& ids.starts_with(l)
		});
	let r = (|| -> Result<Rows<'static>, String> {
		if let Some(l) = &live {
			reused = l.len();
			mark(format!("live {reused}"));
		} else {
			eng.reset()?;
			mark("reset".into());
		}
		if let Some(h) = if cacheable && live.is_none() {
			cache.lookup(&key)
		} else {
			None
		} {
			// (a cached state ends outside every image)
			let split = spans.iter().any(|&(s, n)| s < h.len && h.len < s + n);
			match if split {
				Err("it ends inside an image".to_string())
			} else {
				eng.restore(&h.snap)
			} {
				Ok(()) => reused = h.len,
				Err(e) => {
					eprintln!(
						"{}: prefix cache restore failed ({e}); prefilling from scratch",
						info.name
					);
					eng.reset()?;
				}
			}
			mark(format!(
				"restore {reused}{}",
				if h.from_disk { " (disk)" } else { "" }
			));
		}
		let mut from = reused;
		// (timed from `t`, as the `prefilled ... tok/s` line: reset and restore
		// included)
		let bar = quant::progress::Prefill::start_at(ids.len() - reused, t);
		bar.summarized();
		// `ids[a..b]` through the engine, timed for the cache's cost model
		let mut run = |eng: &mut Box<dyn Engine>, a: usize, b: usize| -> Result<(), String> {
			let t = std::time::Instant::now();
			feed(eng, a, b)?;
			if cacheable {
				cache.observe_prefill(a, b, t.elapsed().as_secs_f64());
			}
			mark(format!("feed {a}..{b}"));
			Ok(())
		};
		if cacheable {
			// Checkpoint at the last turn opening (see `crates/prefixcache`),
			// shared prefixes, a branch point and interval checkpoints on the
			// way there.
			let c = turn_cut(&loaded.tok, loaded.format(), &ids).max(reused);
			let piece = eng.piece_len();
			if c > 0 {
				for (s, class) in plan_cuts(
					&loaded.tok,
					cache,
					&opening,
					&ids,
					diverging.as_ref(),
					reused,
					c,
					&spans,
					piece,
				) {
					run(&mut eng, from, s)?;
					from = s;
					if !cache.contains(&key[..s]) {
						if let Some(snap) = eng.snapshot() {
							cache.insert(key[..s].to_vec(), snap.into(), class);
							stored.push((s, class));
						}
						mark(format!("snapshot {s} + cache"));
					}
				}
				if c > from {
					run(&mut eng, from, c)?;
					from = c;
				}
				// (a hit is not consumed: every checkpoint stays for branches
				// until the cache needs its room)
				if !cache.contains(&key[..c]) {
					if let Some(snap) = eng.snapshot() {
						mark(format!("snapshot {c}"));
						cache.insert(key[..c].to_vec(), snap.into(), Class::Turn);
						mark("cache put".into());
					}
				}
			}
		}
		let rows = if spec_k > 1 {
			// the last prompt token through a verify step: the drafts that
			// follow come from its accept
			feed(&mut eng, from, ids.len() - 1)?;
			mark(format!("feed {from}..{}", ids.len() - 1));
			let last = Fed::text(ids[ids.len() - 1..].to_vec());
			let r = eng.verify(&last).map(Rows::owned);
			mark("verify".into());
			r
		} else if images.iter().any(|i| i.0 >= from) {
			// (the last prompt token is the assistant header's: no image's)
			feed(&mut eng, from, ids.len() - 1)?;
			eng.forward(&ids[ids.len() - 1..]).map(|l| vec![l].into())
		} else {
			eng.forward(&ids[from..]).map(|l| vec![l].into())
		}?;
		bar.done();
		Ok(rows)
	})();
	if std::env::var_os("QWEN_NPU_TIMING").is_some() {
		let ph = phases.borrow();
		eprintln!(
			"{}: request prefill steps: {}",
			info.name,
			ph.iter()
				.map(|(w, t)| format!("{w} {:.0} ms", t * 1e3))
				.collect::<Vec<_>>()
				.join(", ")
		);
	}
	let mut rows = match r {
		Ok(l) => l,
		Err(e) => {
			eprintln!("{}: prefill failed: {e}", info.name);
			return write_error(w, 500, &format!("prefill failed: {e}"));
		}
	};
	let s = t.elapsed().as_secs_f64();
	let (_, prefill_cpu) = m_prefill.read();
	let prefill_pool = (quant::parallel::stats(), quant::parallel::stats_sites());
	let fed = input_tokens - reused;
	let imgs = if images.is_empty() {
		String::new()
	} else {
		format!(", encoded {n_encoded} of {} images", images.len())
	};
	if compact {
		let cached = cacheable.then(|| cache.summary());
		quant::progress::line(&prefill_line(
			fed,
			input_tokens,
			reused,
			cached,
			&stored,
			s,
			&imgs,
		));
	} else {
		for (s, class) in &stored {
			eprintln!(
				"prefix cache: {} state of {s} tokens stored",
				class_name(*class)
			);
		}
		eprintln!(
			"{}: prefilled {fed} tok in {s:.1} s ({:.2} tok/s){imgs}",
			info.name,
			fed as f64 / s.max(1e-9)
		);
		if cacheable {
			eprintln!(
				"prefix cache: reused {reused} of {input_tokens} prompt tokens ({})",
				cache.summary()
			);
		}
	}
	if cacheable {
		log_divergence(&loaded.tok, &key, reused, diverging);
	}
	wire.start(w, input_tokens)?;

	let mut output_tokens = 0usize;
	let mut stop = Stop::MaxTokens;
	let t_decode = std::time::Instant::now();
	let m_decode = quant::cputime::Meter::start();
	// the tokens behind `rows`: row j's logits follow the j-th; a sample that
	// equals a draft behind it is accepted, and that one's row continues
	let mut fed = Fed::text(ids[ids.len() - 1..].to_vec());
	let mut steps = 0usize;
	// context drafts ([`suffix`]) in place of the engine's own on a
	// long match: this conversation and earlier responses
	let global = loaded
		.responses
		.lock()
		.unwrap_or_else(|e| e.into_inner())
		.clone();
	let mut ix = (spec_k > 1 && suffix_enabled()).then(|| SuffixIndex::new(&ids));
	let mut ctx_steps = 0usize;
	// `QWEN_NPU_TIMING`: per draft source (engine, context): drafts verified,
	// accepted, steps with drafts, steps whose first draft was accepted
	let mut dstat = [[0usize; 4]; 2];
	let mut fed_src = 0usize;
	let (mut fed_m, mut fed_glob) = (0usize, false);
	let mut ev_costs: Option<Vec<f32>> = None;
	ctx_policy()
		.lock()
		.unwrap_or_else(|e| e.into_inner())
		.begin();
	let draft_log = std::env::var("QWEN_DRAFT_LOG").is_ok_and(|v| v == "1");
	// Mid-stream there is no status line left to fail with: drop the
	// connection, which the client sees as a truncated response.
	let fail = |e: String| {
		eprintln!("{}: decode failed: {e}", info.name);
		std::io::Error::other(e)
	};
	// coupled sampling: the drafts share the sampler's noise
	let coupling =
		(spec_k > 1 && params.temperature > 0.0 && coupled()).then(|| sampler::Coupling {
			seed: rng.next_u64(),
			params,
		});
	eng.set_coupling(coupling);
	let mut bar = quant::progress::Decode::start(quant::progress::Show::Stderr);
	bar.summarized();
	// `QWEN_NPU_TIMING`: decode's host time (sampling, the response
	// stream, context drafts) against the engine's (accept, verify)
	let timing = std::env::var_os("QWEN_NPU_TIMING").is_some();
	let (mut t_host, mut t_ctx, mut t_accept, mut t_verify) = (0f64, 0f64, 0f64, 0f64);
	let mut t_first: Option<f64> = None;
	let mut lap = std::time::Instant::now();
	let mut tick = |acc: &mut f64| {
		if timing {
			let now = std::time::Instant::now();
			*acc += (now - lap).as_secs_f64();
			lap = now;
		}
	};
	// the rows of the last step used and the tokens the engine then holds:
	// the state left for the next request ([`Loaded::live`])
	let (mut path, mut live_len) = (Vec::new(), 0usize);
	'decode: while output_tokens < max_tokens {
		let mut next;
		// (the first token fed is the last of `ids` here, up to which the engine holds them)
		live_len = ids.len();
		path = vec![0];
		loop {
			let j = path[path.len() - 1];
			let logits = rows.row(j);
			next = match (out.forced(), &coupling) {
				(Some(t), _) => t,
				(None, Some(c)) => sampler::sample_coupled(
					logits,
					&ids[input_tokens..],
					&params,
					c,
					ids.len() as u64,
				),
				(None, None) => sample(logits, &ids[input_tokens..], &params, &mut rng),
			};
			if info.stop.contains(&next) {
				stop = Stop::EndTurn;
				break 'decode;
			}
			ids.push(next);
			if let Some(ix) = ix.as_mut() {
				ix.push(next);
			}
			output_tokens += 1;
			bar.tokens(1);
			let stopped = out.token(w, wire, next)?;
			if t_first.is_none() {
				t_first = Some(t_decode.elapsed().as_secs_f64());
			}
			if stopped {
				stop = Stop::StopSequence;
				break 'decode;
			}
			if output_tokens == max_tokens {
				break 'decode;
			}
			let Some(k) = fed.next(j, next) else {
				break;
			};
			path.push(k);
			live_len += 1;
		}
		let (n, drafts) = (path.len(), fed.ids.len() - 1);
		tick(&mut t_host);
		steps += 1;
		// the drafts of the step whose rows these were: n rows were used,
		// so n - 1 drafts were accepted
		if drafts > 0 && draft_log {
			eprintln!(
				"draftlog src={} m={fed_m} len={} acc={} pos={}",
				["mtp", "ctx", "glob"][fed_src + fed_glob as usize],
				drafts,
				n - 1,
				ids.len()
			);
		}
		if let (Some(c), 0) = (ev_costs.as_deref(), fed_src) {
			ctx_policy()
				.lock()
				.unwrap_or_else(|e| e.into_inner())
				.model_step(drafts, n - 1, c);
		}
		if drafts > 0 {
			let d = &mut dstat[fed_src];
			d[0] += drafts;
			d[1] += n - 1;
			d[2] += 1;
			d[3] += (n > 1) as usize;
		}
		if spec_k > 1 {
			bar.step();
			let room = (spec_k - 1).min(info.ctx.saturating_sub(ids.len()));
			ev_costs = eng.step_costs().filter(|_| suffix_ev());
			let min = if ev_costs.is_some() {
				GRAM
			} else {
				suffix_min_engine()
			};
			let ctxd = ix
				.as_ref()
				.map(|ix| best_draft_src(ix, Some(&global), room))
				.filter(|(d, m, _)| *m >= min && !d.is_empty());
			// by expected tokens per step cost against the MTP's recent rate
			let ctxd = match (ev_costs.as_deref(), ix.as_ref()) {
				(Some(c), Some(ix)) => {
					let mut p = ctx_policy().lock().unwrap_or_else(|e| e.into_inner());
					p.observe(ix.tail(ix.len()));
					ctxd.and_then(|(d, m, g)| {
						p.choose(ix.len(), &d, m, c)
							.map(|k| (d[..k].to_vec(), m, g))
					})
				}
				_ => ctxd,
			};
			tick(&mut t_ctx);
			fed = match ctxd {
				Some((d, m, g)) => {
					(fed_m, fed_glob) = (m, g);
					ctx_steps += 1;
					fed_src = 1;
					eng.accept(&path, None).map_err(fail)?;
					Fed::text(std::iter::once(next).chain(d).collect())
				}
				None => {
					(fed_m, fed_glob) = (0, false);
					fed_src = 0;
					eng.accept(&path, Some(next)).map_err(fail)?
				}
			};
			tick(&mut t_accept);
			rows = eng.verify(&fed).map_err(fail)?;
			tick(&mut t_verify);
		} else {
			fed = Fed::text(vec![next]);
			rows = vec![eng.forward(&fed.ids).map_err(fail)?].into();
			tick(&mut t_verify);
		}
	}
	tick(&mut t_host);
	drop(bar);
	let ms = t_decode.elapsed().as_secs_f64() * 1e3;
	let (_, decode_cpu) = m_decode.read();
	let decode_pool = (quant::parallel::stats(), quant::parallel::stats_sites());
	let t_post = std::time::Instant::now();
	// in place: `make_mut` would copy the whole index while `global` lives
	drop(global);
	if spec_k > 1 {
		let mut g = loaded.responses.lock().unwrap_or_else(|e| e.into_inner());
		Arc::make_mut(&mut g).push_doc(&ids[input_tokens..], suffix_global_cap());
	}
	let per_step = if spec_k > 1 {
		format!(
			", {:.2} tok/step, {ctx_steps} of {steps} steps context drafts",
			output_tokens as f64 / steps.max(1) as f64
		)
	} else {
		String::new()
	};
	if quant::progress::enabled() {
		quant::progress::line(&decode_line(output_tokens, ms, &per_step));
	} else {
		eprintln!(
			"decode: {output_tokens} tok in {ms:.0} ms ({:.2} tok/s{per_step})",
			output_tokens as f64 * 1e3 / ms.max(1e-9)
		);
	}
	*loaded.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(GenStats {
		input_tokens,
		reused,
		prefill_s: s,
		output_tokens,
		decode_s: ms / 1e3,
		steps,
	});
	let usage = Usage {
		input: input_tokens,
		output: output_tokens,
		cached: reused,
	};
	let r = out.finish(w, wire, &tool_specs, stop, &usage);
	// keep the rows the last step used (the rest was fed tentatively): the
	// engine then holds ids[..live_len], which the next request continues
	// when its prompt extends them
	if loaded.keep_live
		&& (spec_k > 1 || cacheable)
		&& images.is_empty()
		&& !path.is_empty()
		&& r.is_ok()
	{
		let ok = spec_k <= 1 || eng.accept(&path, None).is_ok();
		if ok && live_len <= ids.len() {
			*loaded.live.lock().unwrap_or_else(|e| e.into_inner()) = Some(ids[..live_len].to_vec());
		}
	}
	let done = std::time::Instant::now();
	let prev = LAST_DONE
		.lock()
		.unwrap_or_else(|e| e.into_inner())
		.replace(done);
	if timing {
		let msf = |d: std::time::Duration| d.as_secs_f64() * 1e3;
		let (read, parse) = REQ_CLOCK.with(|c| c.get()).map_or((0.0, 0.0), |(a, b)| {
			(
				msf(b.saturating_duration_since(a)),
				msf(t_wait.saturating_duration_since(b)),
			)
		});
		let gap = prev.map_or(String::new(), |p| {
			let start = REQ_CLOCK.with(|c| c.get()).map_or(t_wait, |c| c.0);
			format!(
				", idle since the previous request {:.0} ms",
				msf(start.saturating_duration_since(p))
			)
		});
		eprintln!(
			"{}: request timeline: body {read:.0} ms, parse + render + tokenize {parse:.0}, \
			 lock wait {:.0}, prefill {:.0}, first token after {:.0}; decode {ms:.0} = host \
			 {:.0} (sample, stream) + context drafts {:.0} + accept {:.0} + verify {:.0} over \
			 {steps} steps; after decode {:.0}{gap}",
			info.name,
			waited * 1e3,
			s * 1e3,
			(s + t_first.unwrap_or(0.0)) * 1e3,
			t_host * 1e3,
			t_ctx * 1e3,
			t_accept * 1e3,
			t_verify * 1e3,
			msf(done - t_post),
		);
		let ds = |d: [usize; 4]| {
			format!(
				"{} of {} accepted ({:.0} %), first draft {} of {} steps",
				d[1],
				d[0],
				100.0 * d[1] as f64 / d[0].max(1) as f64,
				d[3],
				d[2]
			)
		};
		eprintln!(
			"{}: drafts: engine {}; context {}",
			info.name,
			ds(dstat[0]),
			ds(dstat[1])
		);
		eprintln!(
			"{}: [eff] prefill {}  decode {}",
			info.name,
			quant::cputime::describe(s, prefill_cpu, input_tokens - reused),
			quant::cputime::describe(ms / 1e3, decode_cpu, output_tokens)
		);
		for (what, (st, sites)) in [("prefill", &prefill_pool), ("decode", &decode_pool)] {
			if st.3 == 0 {
				continue;
			}
			eprintln!(
				"{}: [pool] {what} work {:.2} s, spin {:.2} s, join {:.2} s, {} dispatches, {} parks",
				info.name, st.0, st.1, st.2, st.3, st.4
			);
			for (site, work, wall, n) in sites.iter().take(12) {
				eprintln!(
					"{}: [pool]   {work:8.2} s shard, {wall:7.2} s wall, {:5.1} x, {n:6} calls  {site}",
					info.name,
					work / wall.max(1e-9)
				);
			}
		}
	}
	r
}

/// `POST /v1/messages`.
pub(crate) fn handle_messages(
	w: &mut dyn Write,
	loaded: &Loaded,
	req: &Json,
) -> std::io::Result<()> {
	let mut wire = AnthropicWire {
		stream: req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
		id: new_id(),
		model: req
			.get("model")
			.and_then(|v| v.as_str())
			.unwrap_or(loaded.model_id())
			.to_string(),
		open: None,
		index: 0,
	};
	// `max_tokens` is required by the Messages API; 256 covers a client that
	// leaves it out anyway.
	generate(w, loaded, req, &mut wire, 256)
}

/// The checkpoints a prefill from `reused` to the turn checkpoint `c`
/// leaves on its way, ascending: the shared prefixes (tool preamble, system
/// turn), where the prompt parts from a cached one (`diverge_cut`; a shared
/// state when inside the conversation's opening, as a new session repeating
/// an earlier one's system prompt and first message), and every
/// `QWEN_CACHE_INTERVAL` tokens. Shared ones not past an image (no
/// conversation's common opening), none inside one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cuts(
	tok: &Tokenizer,
	cache: &Cache,
	opening: &Opening,
	ids: &[u32],
	diverging: Option<&(usize, usize, Vec<u32>)>,
	reused: usize,
	c: usize,
	spans: &[(usize, usize)],
	piece: usize,
) -> Vec<(usize, Class)> {
	let first_image = spans.first().map_or(usize::MAX, |s| s.0);
	let first_reply = turn_starts(tok, opening.family.format(), ids)
		.nth(opening.system_turns + 1)
		.unwrap_or(ids.len());
	let mut cuts: Vec<(usize, Class)> = shared_cuts(tok, opening, ids)
		.into_iter()
		.filter(|&s| s <= first_image)
		.map(|s| (s, Class::Shared))
		.collect();
	if let Some(s) = diverge_cut(diverging, reused).filter(|&s| s <= first_image) {
		cuts.push((
			s,
			if s <= first_reply {
				Class::Shared
			} else {
				Class::Branch
			},
		));
	}
	cuts.extend(
		cache
			.interval_cuts(reused, c)
			.into_iter()
			.map(|s| (s, Class::Interval)),
	);
	cuts.retain(|&(s, _)| s > reused && s < c && !spans.iter().any(|&(a, n)| a < s && s < a + n));
	// (at one position the weightier class: Shared < Turn < Interval < Branch)
	cuts.sort_by_key(|&(s, k)| (s, k as u8));
	cuts.dedup_by_key(|x| x.0);
	if piece > 0 {
		drop_costly_intervals(&mut cuts, reused, c, piece);
	}
	cuts
}

/// Leave out each interval cut that makes the feed from the cut before it
/// (or `reused`) to the next non-interval cut (or `c`) take more pieces of
/// `piece` tokens than without it: a follow-up turn of ~2k tokens that
/// crosses a multiple of the interval was fed as two pieces, paying the
/// engine's per-piece cost twice (Flash-Next: ~2.7 s). Its turn checkpoint
/// at `c` is stored all the same; a cold prefill's intervals line up with
/// the pieces and stay.
pub(crate) fn drop_costly_intervals(
	cuts: &mut Vec<(usize, Class)>,
	reused: usize,
	c: usize,
	piece: usize,
) {
	let np = |a: usize, b: usize| (b - a).div_ceil(piece);
	let mut prev = reused;
	let mut i = 0;
	while i < cuts.len() {
		let (s, class) = cuts[i];
		if matches!(class, Class::Interval) {
			let next = cuts[i + 1..]
				.iter()
				.find(|x| !matches!(x.1, Class::Interval))
				.map_or(c, |x| x.0);
			if np(prev, s) + np(s, next) > np(prev, next) {
				cuts.remove(i);
				continue;
			}
		}
		prev = s;
		i += 1;
	}
}

pub(crate) fn class_name(c: Class) -> &'static str {
	match c {
		Class::Shared => "shared",
		Class::Turn => "turn",
		Class::Interval => "interval",
		Class::Branch => "branch",
	}
}

/// Where a prompt that parts from a cached one at token `n` (`d`, from
/// [`Cache::diverging`]) should be snapshotted, when that saves at
/// least 1024 tokens of prefill over `reused`: a new session whose opening
/// (system prompt, an AGENTS.md / CLAUDE.md in its first message) repeats an
/// earlier session's, or a branch off a conversation at a point no
/// checkpoint marks (an edited message). The next prompt that shares the
/// run then restores it. A few tokens short of `n`, since the tokens just
/// before a difference may tokenize differently next time.
pub(crate) fn diverge_cut(d: Option<&(usize, usize, Vec<u32>)>, reused: usize) -> Option<usize> {
	const MIN_TOKENS: usize = 1024;
	const BACK: usize = 16;
	let s = d?.0.checked_sub(BACK)?;
	(s >= reused + MIN_TOKENS).then_some(s)
}

/// Log why a request reused less than a cached state holds: `d` is
/// `Cache::diverging` for its `key`, taken before the request's own
/// entries went in. A client that resends the conversation with anything
/// changed before its last turn (a timestamp in the system prompt, a
/// re-encoded image, a reworded message) pays for everything from there on,
/// and without this line that looks like a cache that does not work.
pub(crate) fn log_divergence(
	tok: &Tokenizer,
	key: &[u32],
	reused: usize,
	d: Option<(usize, usize, Vec<u32>)>,
) {
	let Some((n, len, old)) = d else { return };
	// (a few shared tokens are another conversation's opening, not a
	// changed one: every prompt starts with a turn's opening)
	if n < reused + 64 {
		return;
	}
	// (an image's run in a key is a hash of its pixels, top bit set)
	let text = |k: &[u32]| {
		if k.first().is_some_and(|&x| x >= 0x8000_0000) {
			"an image".to_string()
		} else {
			format!(
				"{:?}",
				tok.decode(
					&k[..k.iter().position(|&x| x >= 0x8000_0000).unwrap_or(k.len())],
					false
				)
			)
		}
	};
	let before = &key[n.saturating_sub(16)..n];
	let before = &before[before
		.iter()
		.rposition(|&x| x >= 0x8000_0000)
		.map_or(0, |p| p + 1)..];
	let now = &key[n..key.len().min(n + 16)];
	eprintln!(
		"prefix cache: a cached state of {len} tokens matches this prompt only up to token {n} (a state cannot be cut back to there): after {:?} it has {}, the prompt {}",
		tok.decode(before, false),
		text(&old),
		text(now),
	);
}

/// The prefix-cache key for `ids`: the ids themselves, with each image's
/// placeholder run overwritten by a hash of its pixels. The placeholder ids
/// are identical for every image, so without this two conversations that
/// differ only in a screenshot would share a cache entry. The hash is spread
/// over the run as 31-bit halves with the top bit set, which no vocabulary id
/// reaches, so a key never collides with plain text either.
pub(crate) fn cache_key(
	ids: &[u32],
	spans: &[(usize, usize)],
	images: &[(imgio::Image, vision::Grid)],
) -> Vec<u32> {
	let mut key = ids.to_vec();
	for (&(s, n), (img, _)) in spans.iter().zip(images) {
		let h = image_hash(img);
		let halves = [
			0x8000_0000 | (h >> 33) as u32,
			0x8000_0000 | (h as u32 & 0x7fff_ffff),
		];
		for (j, k) in key[s..s + n].iter_mut().enumerate() {
			*k = halves[j % 2];
		}
	}
	key
}

/// 64-bit hash of an image's size and pixels (word-wise multiply-rotate,
/// murmur3's finalizer). Not cryptographic: it only has to tell a client's
/// screenshots apart, and the text around them is part of the key too.
pub(crate) fn image_hash(img: &imgio::Image) -> u64 {
	const K: u64 = 0x9e37_79b9_7f4a_7c15;
	let mut h = 0xcbf2_9ce4_8422_2325u64 ^ ((img.width as u64) << 32 | img.height as u64);
	let mut words = img.rgb.chunks_exact(8);
	for w in &mut words {
		h = (h ^ u64::from_le_bytes(w.try_into().unwrap()))
			.wrapping_mul(K)
			.rotate_left(31);
	}
	for &b in words.remainder() {
		h = (h ^ b as u64).wrapping_mul(K).rotate_left(31);
	}
	h ^= img.rgb.len() as u64;
	h ^= h >> 33;
	h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
	h ^= h >> 33;
	h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
	h ^ (h >> 33)
}

/// Holds back whitespace until real text follows it.
///
/// The template puts a blank line between the closing think tag and the call,
/// so a turn that is *only* a tool call still emits `"\n\n"` as visible text.
/// Sent as-is that becomes a whitespace-only text block in front of every
/// `tool_use`: harmless to read, but it is content the assistant did not
/// write, and in streaming it cannot be taken back once flushed.
#[derive(Default)]
pub(crate) struct LeadingSpace {
	/// Whitespace seen since the last real character.
	held: String,
	started: bool,
}

impl LeadingSpace {
	pub(crate) fn push(&mut self, text: &str) -> String {
		if self.started {
			return text.to_string();
		}
		match text.find(|c: char| !c.is_whitespace()) {
			Some(i) => {
				// The held run is leading whitespace by construction, so it is
				// dropped rather than flushed. Everything from the first real
				// character on is passed through untouched, interior whitespace
				// included.
				self.started = true;
				self.held.clear();
				text[i..].to_string()
			}
			None => {
				self.held.push_str(text);
				String::new()
			}
		}
	}
}

/// `--progress`: a request's prefill in one line, in place of the bar's
/// final line and the separate prefill / prefix cache lines: `fed` of
/// `input` prompt tokens prefilled (`reused` from the prefix cache, which
/// holds `cached`; shared prefixes `stored` on the way) in `secs`.
pub(crate) fn prefill_line(
	fed: usize,
	input: usize,
	reused: usize,
	cached: Option<String>,
	stored: &[(usize, Class)],
	secs: f64,
	imgs: &str,
) -> String {
	let mut cache = Vec::new();
	if reused > 0 {
		cache.push(format!("{reused} reused"));
	}
	if let Some(c) = cached {
		cache.push(c);
	}
	if !stored.is_empty() {
		let s: Vec<String> = stored
			.iter()
			.map(|(s, c)| format!("{s} {}", class_name(*c)))
			.collect();
		cache.push(format!("stored {}", s.join(", ")));
	}
	let cache = if cache.is_empty() {
		String::new()
	} else {
		format!(" ({})", cache.join("; "))
	};
	let of = if fed == input {
		format!("{input}")
	} else {
		format!("{fed} of {input}")
	};
	format!(
		"prefill {of} tok{cache} in {}, {:.1} tok/s{imgs}",
		quant::progress::fmt_secs(secs, 1),
		fed as f64 / secs.max(1e-9)
	)
}

/// `--progress`: a request's decode in one line, in place of the bar's
/// final line and the `decode:` line; `more` is appended (draft stats).
pub(crate) fn decode_line(tokens: usize, ms: f64, more: &str) -> String {
	format!(
		"decode {tokens} tok in {}, {:.1} tok/s{more}",
		quant::progress::fmt_secs(ms / 1e3, 1),
		tokens as f64 * 1e3 / ms.max(1e-9)
	)
}

thread_local! {
	/// This connection's request: when its request line and its body had
	/// arrived (`QWEN_NPU_TIMING`'s request timeline).
	pub(crate) static REQ_CLOCK: std::cell::Cell<Option<(std::time::Instant, std::time::Instant)>> =
		const { std::cell::Cell::new(None) };
}

/// When the last engine request finished (the timeline's gap to the next).
pub(crate) static LAST_DONE: Mutex<Option<std::time::Instant>> = Mutex::new(None);
