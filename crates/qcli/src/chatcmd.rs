//! `--generate`, `--interactive` and `--serve` on the discrete GPU's engines (`qcli
//! <file>.card` with `arch = qwen4`, `qwen35` or `muse`, `chat::session`): Qwen4-35B-A3B and
//! Muse-Glimmer-1.5-30B, whose chat formats are their own (`tokenizer::qwen4`, `tokenizer::muse`), and
//! Qwen3.8-Flash-Next, Qwen3.8-27B and Loyal-6GB (its GGUF in place of a card file) with Qwen3.8's. They draft
//! with an MTP layer (`mtp` in the `model.card` file) or, the 27B, with DFlash2 (`dflash`), and text that
//! repeats the context is drafted from there. With a vision tower (`vision`) they take images.

use crate::chat::GenOptions;

type Res = Result<(), Box<dyn std::error::Error>>;

pub use chat::model::Model;

/// Print what the model's tokenizer does to a string, id by id (`--tokenize`).
/// A literal backslash-n in the argument is expanded, so a multi-line chat
/// frame can be passed as one shell word; `@FILE` reads the text verbatim.
pub fn tokenize(m: &Model, text: &str) -> Res {
	let text = match text.strip_prefix('@') {
		Some(f) => std::fs::read_to_string(f)?,
		None => text.replace("\\n", "\n"),
	};
	let tk = m.config.tokenizer()?;
	let ids = tk.encode(&text);
	println!("{} tokens", ids.len());
	for id in &ids {
		println!("  {:>6}  {:?}", id, tk.decode(&[*id], false));
	}
	Ok(())
}

#[cfg(not(feature = "vulkan"))]
const NO_CARD: &str = "this model needs a build with --features vulkan";

#[cfg(not(feature = "vulkan"))]
pub fn generate(_: &Model, _: &str, _: bool, _: Option<&str>, _: &[String], _: GenOptions) -> Res {
	Err(NO_CARD.into())
}

#[cfg(not(feature = "vulkan"))]
pub fn interactive(_: &Model, _: Option<&str>, _: &[String], _: usize, _: GenOptions) -> Res {
	Err(NO_CARD.into())
}

#[cfg(not(feature = "vulkan"))]
pub fn serve(
	_: &Model,
	_: server::ServerConfig,
	_: &str,
	_: u16,
	_: usize,
	_: &server::CacheOpts,
	_: Option<usize>,
) -> Res {
	Err(NO_CARD.into())
}

#[cfg(feature = "vulkan")]
pub use on_card::{generate, interactive, serve};

#[cfg(feature = "vulkan")]
mod on_card {
	use std::io::Write;

	use cardbuild::vis::VisCfg;
	use chat::config::Config;
	use chat::embeds::ImageSpan;
	use chat::session::Session;
	use chat::vision as tower;
	use sampler::{Fed, Rng};
	use tokenizer::chat::{Family, MUSE, QWEN38, QWEN4};
	use tokenizer::qwen4::{render, Part, Segment, Turn};
	use tokenizer::{muse, StreamDecoder, Thinking, Tokenizer};

	use super::{GenOptions, Model, Res};
	use crate::engchat::{decode, encode_image, first_rows_mm, spec_note, SpecEngine, VisEngine};

	/// The engine and, if the model's file names a vision tower, what that takes
	/// and its learned position grid.
	struct Chat {
		eng: Session,
		tower: Option<(VisCfg, Vec<f32>)>,
	}

	impl Chat {
		fn load(c: &Config, ctx: usize) -> Result<Chat, String> {
			let tower = c.vision.as_deref().map(tower::describe).transpose()?;
			let eng = Session::load(c, ctx)?;
			Ok(Chat { eng, tower })
		}
	}

	impl SpecEngine for Chat {
		fn spec_k(&self) -> usize {
			self.eng.spec_k()
		}
		fn verify(&mut self, fed: &Fed) -> Result<server::Rows<'_>, String> {
			let v = self.eng.vocab();
			Ok(server::Rows::In(self.eng.verify(fed)?, v, v))
		}
		fn commit(&mut self, path: &[usize]) -> Result<(), String> {
			self.eng.commit(path)
		}
		fn drafts(&mut self, next: u32) -> Result<Fed, String> {
			self.eng.drafts(next)
		}
		fn set_coupling(&mut self, c: Option<sampler::Coupling>) {
			self.eng.set_coupling(c)
		}
		fn step_costs(&self) -> Option<Vec<f32>> {
			self.eng.step_costs()
		}
		fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
			self.eng.forward(ids)
		}
		fn feed(&mut self, ids: &[u32]) -> Result<(), String> {
			self.eng.feed(ids)
		}
		fn pos(&self) -> usize {
			self.eng.pos()
		}
		fn context(&self) -> usize {
			self.eng.context()
		}
	}

	impl VisEngine for Chat {
		fn vision(&self) -> Option<(&VisCfg, &[f32])> {
			self.tower.as_ref().map(|t| (&t.0, &t.1[..]))
		}
		fn encode_image(
			&mut self,
			patches: &[f32],
			pos: &[f32],
			hw: &[(u32, u32)],
		) -> Result<Vec<f32>, String> {
			self.eng.encode_image(patches, pos, hw)
		}
		fn feed_mm(&mut self, ids: &[u32], spans: &[ImageSpan<'_>]) -> Result<(), String> {
			self.eng.feed_mm(ids, spans)
		}
	}

	/// An image's embeddings and its grid.
	type Seen = (Vec<f32>, vision::Grid);

	fn see(eng: &mut Chat, files: &[String], most: Option<usize>) -> Result<Vec<Seen>, String> {
		files
			.iter()
			.map(|f| encode_image(eng, &imgio::load(f)?, most).map_err(|e| format!("{f}: {e}")))
			.collect()
	}

	/// Positions `--interactive` and `--serve` have room for without `--ctx`.
	const DEFAULT_CTX: usize = 262144;

	/// `most`: the positions the model was made for.
	fn context(asked: usize, most: usize) -> usize {
		match asked {
			0 => DEFAULT_CTX.min(most),
			n => n.min(most),
		}
	}

	/// The tokenizer, and the tokens that end a turn.
	fn tokenizer(c: &Config, family: Family) -> Result<(Tokenizer, Vec<u32>), String> {
		let tok = c.tokenizer()?;
		let stop = family
			.format()
			.stops
			.iter()
			.filter_map(|s| tok.token_id(s))
			.collect();
		Ok((tok, stop))
	}

	fn part(s: &str) -> Vec<Part> {
		vec![Part::Text(s.to_string())]
	}

	/// A user's message: images of so many tokens, then the text.
	fn message(prompt: &str, images: &[usize]) -> Vec<Part> {
		let mut v: Vec<Part> = images.iter().map(|&n| Part::Image(n)).collect();
		v.extend(part(prompt));
		v
	}

	fn user(prompt: &str, images: &[usize]) -> Turn {
		Turn::User(message(prompt, images))
	}

	/// A chat up to its first reply.
	fn opening(system: Option<&str>, user: Turn, t: Thinking) -> Vec<Segment> {
		let mut turns: Vec<Turn> = system.map(|s| Turn::System(part(s))).into_iter().collect();
		turns.push(user);
		render(&turns, &[], t.effort, t.preserve, true)
	}

	/// What follows a reply's last token up to the next reply.
	fn following(user: Turn, t: Thinking) -> Vec<Segment> {
		let turns = [user];
		let mut s = vec![Segment::control(QWEN4.turn_close), Segment::control("\n")];
		// (the first turn is the effort's, which the chat has)
		let all = render(&turns, &[], t.effort, t.preserve, true);
		let opens = |s: &Segment| s.control && s.text.starts_with(QWEN4.turn_open);
		s.extend(all.into_iter().skip(1).skip_while(|s| !opens(s)));
		s
	}

	/// Muse-Glimmer's chat up to its first reply.
	fn opening_muse(system: Option<&str>, user: Vec<Part>, t: Thinking) -> Vec<Segment> {
		let mut turns: Vec<muse::Turn> = Vec::new();
		turns.extend(system.map(|s| muse::Turn::System(part(s))));
		turns.push(muse::Turn::User(user));
		muse::render(&turns, &[], t.effort, Some(&muse::today()), true)
			.expect("a chat without tool results")
	}

	/// What Muse-Glimmer's format has between a reply's last token and the next
	/// reply.
	fn following_muse(user: Vec<Part>, t: Thinking) -> Vec<Segment> {
		let mut s = vec![Segment::control(MUSE.turn_close)];
		let all = opening_muse(None, user, t);
		// (behind the first turn, the model's own)
		let own = all.iter().position(|s| s.text == MUSE.turn_close);
		s.extend(all.into_iter().skip(own.map_or(0, |i| i + 1)));
		s
	}

	/// Qwen3.8's text of a user's turn behind `before`, and the reply's opening.
	fn turn38(
		before: String,
		prompt: &str,
		images: &[usize],
		t: Thinking,
	) -> (String, &'static str) {
		let mut s: String = images.iter().map(|&n| vision::placeholder(n)).collect();
		s.push_str(prompt);
		let (head, open) = crate::chat::open_parts(t);
		(before + &Tokenizer::chat_turn("user", &s) + head, open)
	}

	/// What Qwen3.8's template has between a reply and the next turn.
	fn end38() -> String {
		format!("{}\n", QWEN38.turn_close)
	}

	/// Muse-Glimmer's control tokens of a reply.
	const START: &str = "<|start|>";
	const MESSAGE: &str = "<|message|>";
	const ROLE: &str = "assistant";

	/// The recipient in a message's header.
	fn recipient(header: &str) -> &str {
		header.split_once("to=").map_or("", |h| h.1.trim())
	}

	/// The messages of Muse-Glimmer's reply but those to itself, as the tokens behind `<|start|>` (`start`)
	/// and the role, which every message but the first one names again (`role`). `thinks`: whether a
	/// message is to itself.
	fn spoken(
		reply: &[u32],
		start: u32,
		role: &[u32],
		thinks: impl Fn(&[u32]) -> bool,
	) -> Vec<u32> {
		let mut out = Vec::new();
		for (i, m) in reply.split(|&t| t == start).enumerate() {
			let m = match i {
				0 => m,
				_ => m.strip_prefix(role).unwrap_or(m),
			};
			if thinks(m) {
				continue;
			}
			if !out.is_empty() {
				out.push(start);
				out.extend(role);
			}
			out.extend(m);
		}
		out
	}

	/// Muse-Glimmer's reply as it is printed: its messages to itself between the marks that the other
	/// models' thinking has, the headers left out.
	struct Messages {
		start: Option<u32>,
		message: Option<u32>,
		end: Option<u32>,
		/// the header so far, if the reply is in one
		header: Option<String>,
		thinks: bool,
	}

	impl Messages {
		/// `open`: the reply starts within a header.
		fn new(tok: &Tokenizer, open: bool) -> Messages {
			Messages {
				start: tok.token_id(START),
				message: tok.token_id(MESSAGE),
				end: tok.token_id(MUSE.think_close),
				header: open.then(String::new),
				thinks: false,
			}
		}

		/// What to print for the token `id`, which is `piece` as text.
		fn show(&mut self, id: u32, piece: String) -> String {
			let id = Some(id);
			if id == self.start {
				self.header = Some(String::new());
			} else if id == self.message {
				let header = self.header.take().unwrap_or_default();
				let to = recipient(&header);
				self.thinks = to == "self";
				return match to {
					"self" => "<think>\n".into(),
					"" | "user" | "commentary" => String::new(),
					name => format!("[to {name}]\n"),
				};
			} else if id == self.end {
				let end = if self.thinks {
					"\n</think>\n\n"
				} else {
					"\n\n"
				};
				self.thinks = false;
				return end.into();
			} else if let Some(h) = &mut self.header {
				h.push_str(&piece);
			} else {
				return piece;
			}
			String::new()
		}
	}

	/// Writes a conversation as token ids in the model's format.
	struct Writer<'a> {
		tok: &'a Tokenizer,
		family: Family,
		think: Thinking,
	}

	/// Token ids to feed, and how many of them stay when a later turn leaves this
	/// reply's thinking out.
	type Feed = (Vec<u32>, usize);

	impl Writer<'_> {
		fn text(&self, before: String, prompt: &str, images: &[usize]) -> Feed {
			let (head, open) = turn38(before, prompt, images, self.think);
			let mut ids = self.tok.encode(&head);
			let keep = ids.len();
			ids.extend(self.tok.encode(open));
			(ids, keep)
		}

		/// A chat up to its first reply.
		fn first(&self, system: Option<&str>, prompt: &str, images: &[usize]) -> Feed {
			match self.family {
				Family::Qwen38 => {
					self.text(Tokenizer::system_turn(system, self.think), prompt, images)
				}
				Family::Qwen4 => self.segments(&opening(system, user(prompt, images), self.think)),
				Family::Muse => {
					self.segments(&opening_muse(system, message(prompt, images), self.think))
				}
			}
		}

		/// A reply's text behind its thinking.
		fn said(&self, reply: &[u32]) -> String {
			let end = self.tok.token_id(self.family.format().think_close);
			let end = reply.iter().rposition(|&t| Some(t) == end);
			let said = end.map_or(&[][..], |i| &reply[i + 1..]);
			self.tok.decode(said, true).trim().to_string()
		}

		/// The tokens of Muse-Glimmer's reply without its thinking.
		fn spoken(&self, reply: &[u32]) -> Vec<u32> {
			let id = |t: &str| self.tok.token_id(t);
			let Some(start) = id(START) else {
				return reply.to_vec();
			};
			let role = self.tok.encode_segments(&[Segment::text(ROLE)]);
			spoken(reply, start, &role, |m| {
				let header = m.split(|&t| Some(t) == id(MESSAGE)).next();
				recipient(&self.tok.decode(header.unwrap_or(m), true)) == "self"
			})
		}

		/// What follows a reply up to the next one. `reply`: that one, if the sequence was taken back to
		/// before it, to go on without its thinking.
		fn next(&self, reply: Option<&[u32]>, prompt: &str, images: &[usize]) -> Feed {
			if self.family == Family::Muse {
				let mut ids = reply.map_or(Vec::new(), |r| self.spoken(r));
				let next = following_muse(message(prompt, images), self.think);
				ids.extend(self.tok.encode_segments(&next));
				let keep = ids.len();
				return (ids, keep);
			}
			let said = reply.map(|r| self.said(r));
			match self.family {
				Family::Qwen38 => {
					let before = said.unwrap_or_default() + &end38();
					self.text(before, prompt, images)
				}
				_ => {
					let mut s = Vec::new();
					if let Some(said) = said {
						s.push(Segment::control("</think>"));
						if !said.is_empty() {
							s.push(Segment::text(said));
						}
					}
					s.extend(following(user(prompt, images), self.think));
					self.segments(&s)
				}
			}
		}

		/// The mark of the thinking that the template opened ([`crate::chat::print_open`]). Muse-Glimmer
		/// opens it itself ([`Messages`]).
		fn print_open(&self) {
			if self.family != Family::Muse {
				crate::chat::print_open(self.think);
			}
		}

		fn segments(&self, s: &[Segment]) -> Feed {
			let ids = self.tok.encode_segments(s);
			let keep = ids.len();
			(ids, keep)
		}

		/// The token that stands for one of an image's.
		fn pad(&self) -> Option<u32> {
			self.tok.token_id(self.family.format().image.pad)
		}

		/// Whether a reply's thinking is left out of the turns after it.
		fn forgets(&self) -> bool {
			!self.think.preserve && (self.think.enabled() || self.family == Family::Qwen38)
		}
	}

	/// A reply, printed as it comes; the number of its tokens and of the calls. `templated`: it is one to
	/// a chat's prompt.
	#[allow(clippy::too_many_arguments)]
	fn reply(
		eng: &mut Chat,
		(w, templated): (&Writer<'_>, bool),
		rows: Vec<Vec<f32>>,
		history: &mut Vec<u32>,
		stop: &[u32],
		opts: &GenOptions,
		rng: &mut Rng,
	) -> Result<(usize, usize), String> {
		// a control token in Qwen4's format, which the decoder leaves out
		let tok = w.tok;
		let think_end = tok
			.token_id(QWEN4.think_close)
			.filter(|_| w.family == Family::Qwen4);
		// (without thinking the reply is opened up to its text)
		let mut messages =
			(w.family == Family::Muse).then(|| Messages::new(tok, templated && w.think.enabled()));
		let mut sd = StreamDecoder::new();
		let n = decode(
			eng,
			rows,
			history,
			stop,
			opts,
			rng,
			tok.vocab_size(),
			|id| {
				let mut piece = sd.push(tok, id, true);
				if Some(id) == think_end {
					piece += "\n</think>\n\n";
				}
				if let Some(m) = &mut messages {
					piece = m.show(id, piece);
				}
				if !piece.is_empty() {
					print!("{piece}");
					std::io::stdout().flush().ok();
				}
			},
		)?;
		println!("{}", sd.flush());
		Ok(n)
	}

	fn rate(n: usize, s: f64) -> f64 {
		n as f64 / s.max(1e-9)
	}

	pub fn generate(
		m: &Model,
		prompt: &str,
		chat_mode: bool,
		system: Option<&str>,
		images: &[String],
		mut opts: GenOptions,
	) -> Res {
		let c = &m.config;
		let most = m.trained;
		println!("== generate ({}, discrete GPU)", m.name);
		let (tok, stop) = tokenizer(c, m.chat)?;
		let w = Writer {
			tok: &tok,
			family: m.chat,
			think: opts.think,
		};
		let templated = chat_mode || system.is_some() || !images.is_empty();
		// (the context is made for the prompt, so its length comes first)
		let sizes = match (&c.vision, images) {
			(_, []) => Vec::new(),
			(None, _) => return Err("this model takes no images".into()),
			(Some(d), _) => {
				let cfg = tower::describe(d)?.0;
				let size = |f: &String| {
					let img = imgio::load(f)?;
					let g = cfg.grid([img.width, img.height], opts.max_image_tokens)?;
					Ok(g.tokens())
				};
				images.iter().map(size).collect::<Result<_, String>>()?
			}
		};
		let ids = match templated {
			true => w.first(system, prompt, &sizes).0,
			false => tok.encode(prompt),
		};
		// (the last token sampled is not fed)
		let ctx = (ids.len() + opts.max_new).min(most);
		if ids.is_empty() || ids.len() >= most {
			return Err(format!(
				"the prompt has {} tokens, this engine takes 1 to {}",
				ids.len(),
				most - 1
			)
			.into());
		}
		opts.max_new = opts.max_new.min(most - ids.len() + 1);
		let mut eng = Chat::load(c, ctx)?;
		if eng.context() < ctx {
			opts.max_new = (eng.context() + 1).saturating_sub(ids.len());
			if opts.max_new == 0 {
				let have = eng.context();
				return Err(format!(
					"the prompt has {} tokens, VRAM has room for {have}",
					ids.len()
				)
				.into());
			}
		}
		let seen = see(&mut eng, images, opts.max_image_tokens)?;
		print!("{prompt}");
		if templated {
			println!();
			w.print_open();
		}
		std::io::stdout().flush().ok();
		let m = quant::cputime::Meter::start();
		let rows = first_rows_mm(&mut eng, w.pad(), &ids, &seen)?;
		let (prefill_s, prefill_use) = m.read();
		let mut history = ids.clone();
		let mut rng = Rng::new(opts.seed);
		let before = eng.eng.stats();
		let m = quant::cputime::Meter::start();
		let how = (&w, templated);
		let (produced, steps) = reply(&mut eng, how, rows, &mut history, &stop, &opts, &mut rng)?;
		let (decode_s, decode_use) = m.read();
		eprintln!(
			"  [perf] prefill={} tok in {:.1} ms ({:.2} tok/s)  decode={produced} tok in {:.1} ms ({:.2} tok/s{})",
			ids.len(),
			prefill_s * 1e3,
			rate(ids.len(), prefill_s),
			decode_s * 1e3,
			rate(produced, decode_s),
			spec_note(&eng, produced, steps),
		);
		eprintln!(
			"  [eff] prefill {}  decode {}",
			quant::cputime::describe(prefill_s, prefill_use, ids.len()),
			quant::cputime::describe(decode_s, decode_use, produced)
		);
		let s = eng.eng.stats();
		let n = s.positions - before.positions;
		if n > 0 {
			let per = |v: usize| v as f64 / n as f64;
			let experts = match s.read > before.read {
				false => String::new(),
				true => format!(
					"; of {:.0} experts a position {:.1} read from RAM, {:.1} exchanged",
					per(s.read - before.read),
					per(s.missed - before.missed),
					per(s.moved - before.moved)
				),
			};
			eprintln!(
				"  [card] decode: {:.2} ms a token on the card; {:.2} positions a token{experts}",
				1e3 * (s.card - before.card) / produced.max(1) as f64,
				n as f64 / produced.max(1) as f64,
			);
		}
		Ok(())
	}

	/// A chat; each turn feeds only what it adds.
	pub fn interactive(
		m: &Model,
		system: Option<&str>,
		images: &[String],
		ctx: usize,
		opts: GenOptions,
	) -> Res {
		use std::io::BufRead;
		let c = &m.config;
		let most = m.trained;
		let (tok, stop) = tokenizer(c, m.chat)?;
		let mut eng = Chat::load(c, context(ctx, most))?;
		println!(
			"== interactive chat ({}, context {} tokens; /reset starts over, /exit quits{})",
			m.name,
			eng.context(),
			match eng.tower.is_some() {
				true => ", /image <file> attaches an image",
				false => "",
			}
		);
		// to go with the next message
		let mut files: Vec<String> = images.to_vec();
		let think = opts.think;
		let w = Writer {
			tok: &tok,
			family: m.chat,
			think,
		};
		let mut rng = Rng::new(opts.seed);
		// all tokens, of which the engine has the first `eng.pos()`
		let mut history: Vec<u32> = Vec::new();
		// `--no-preserve-thinking`: the state before the last reply's thinking
		let mut before: Option<(usize, Vec<Vec<quant::snap::Chunk>>)> = None;
		let mut lines = std::io::stdin().lock().lines();
		loop {
			print!("\n> ");
			std::io::stdout().flush().ok();
			let Some(line) = lines.next() else { break };
			let line = line?;
			match line.trim() {
				"" => continue,
				"/exit" | "/quit" => break,
				"/reset" => {
					eng.eng.reset()?;
					history.clear();
					before = None;
					println!("  (new conversation)");
					continue;
				}
				_ => {}
			}
			let line = line.trim();
			if let Some(f) = line.strip_prefix("/image ") {
				match imgio::load(f.trim()) {
					_ if eng.tower.is_none() => println!("  this model has no vision tower"),
					Ok(_) => {
						println!("  attached {} (sent with your next message)", f.trim());
						files.push(f.trim().to_string());
					}
					Err(e) => println!("  {e}"),
				}
				continue;
			}
			let seen = match see(&mut eng, &std::mem::take(&mut files), opts.max_image_tokens) {
				Ok(v) => v,
				Err(e) => {
					println!("  {e}");
					continue;
				}
			};
			let sizes: Vec<usize> = seen.iter().map(|i| i.1.tokens()).collect();
			// (until the turn has a reply, a failure must leave the chat as it was)
			let mut next = history.clone();
			let (ids, keep) = match history.is_empty() {
				true => w.first(system, line, &sizes),
				false => {
					let reply = before.as_ref().map(|(at, _)| {
						next.truncate(*at);
						&history[*at..]
					});
					w.next(reply, line, &sizes)
				}
			};
			// where a later turn starts again
			let keep = next.len() + keep;
			next.extend(ids);
			if next.len() >= eng.context() {
				println!(
					"  the conversation would have {} tokens, the context is {} (--ctx); /reset starts over",
					next.len(),
					eng.context()
				);
				continue;
			}
			if let Some((_, state)) = before.take() {
				eng.eng.restore(&state)?;
			}
			let t = std::time::Instant::now();
			let fed = next.len() - eng.pos();
			history = next;
			let new = &history[history.len() - fed..];
			let rows = if w.forgets() && keep < history.len() {
				let (a, b) = new.split_at(new.len() - (history.len() - keep));
				crate::engchat::feed_images(&mut eng, w.pad(), a, &seen)?;
				before = Some((keep, eng.eng.snapshot()?));
				crate::engchat::first_rows(&mut eng, b)?
			} else {
				let rows = first_rows_mm(&mut eng, w.pad(), new, &seen)?;
				if w.forgets() {
					before = Some((keep, eng.eng.snapshot()?));
				}
				rows
			};
			let prefill_s = t.elapsed().as_secs_f64();
			w.print_open();
			let t = std::time::Instant::now();
			let how = (&w, true);
			let (n, steps) = reply(&mut eng, how, rows, &mut history, &stop, &opts, &mut rng)?;
			let decode_s = t.elapsed().as_secs_f64();
			eprintln!(
				"  [perf] prefill={fed} tok in {:.1} ms ({:.2} tok/s)  decode={n} tok in {:.1} ms ({:.2} tok/s{})  context {}",
				prefill_s * 1e3,
				rate(fed, prefill_s),
				decode_s * 1e3,
				rate(n, decode_s),
				spec_note(&eng, n, steps),
				eng.pos(),
			);
		}
		Ok(())
	}

	/// The engine as a [`server::Engine`]: logits cut to the tokenizer's
	/// vocabulary.
	struct Served {
		chat: Chat,
		nv: usize,
		max_image_tokens: Option<usize>,
	}

	impl server::Engine for Served {
		fn reset(&mut self) -> Result<(), String> {
			self.chat.eng.reset()
		}

		fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
			let l = self.chat.eng.forward(ids)?;
			Ok(l[..self.nv.min(l.len())].to_vec())
		}

		fn feed(&mut self, ids: &[u32]) -> Result<(), String> {
			self.chat.eng.feed(ids)
		}

		fn feed_images(
			&mut self,
			ids: &[u32],
			images: &[(usize, &imgio::Image)],
		) -> Result<(), String> {
			let most = self.max_image_tokens;
			let seen: Vec<Seen> = images
				.iter()
				.map(|(_, i)| encode_image(&mut self.chat, i, most))
				.collect::<Result<_, _>>()?;
			let spans: Vec<ImageSpan<'_>> = images
				.iter()
				.zip(&seen)
				.map(|((start, _), (emb, g))| ImageSpan {
					start: *start,
					grid_w: g.mw,
					grid_h: g.mh,
					emb,
				})
				.collect();
			self.chat.eng.feed_mm(ids, &spans)
		}

		fn release_devices(&mut self) {
			if let Err(e) = self.chat.eng.make_room(imagegen::VRAM) {
				eprintln!("qwen4: no room for the image model: {e}");
			}
		}

		fn can_snapshot(&self) -> Option<bool> {
			Some(true)
		}

		fn snapshot(&mut self) -> Option<server::EngineSnap> {
			match self.chat.eng.snapshot() {
				Ok(parts) => Some(server::EngineSnap {
					pos: self.chat.eng.pos(),
					parts,
					layout: Vec::new(),
				}),
				Err(e) => {
					eprintln!("qwen4: snapshot failed: {e}");
					None
				}
			}
		}

		fn restore(&mut self, s: &server::EngineSnap) -> Result<(), String> {
			self.chat.eng.restore(&s.parts)
		}

		fn piece_len(&self) -> usize {
			self.chat.eng.piece()
		}

		fn spec_k(&self) -> usize {
			self.chat.eng.spec_k()
		}

		fn verify(&mut self, fed: &Fed) -> Result<server::Rows<'_>, String> {
			let v = self.chat.eng.vocab();
			Ok(server::Rows::In(
				self.chat.eng.verify(fed)?,
				v,
				self.nv.min(v),
			))
		}

		fn accept(&mut self, path: &[usize], next: Option<u32>) -> Result<Fed, String> {
			self.chat.eng.commit(path)?;
			next.map_or(Ok(Fed::default()), |t| self.chat.eng.drafts(t))
		}

		fn set_coupling(&mut self, c: Option<sampler::Coupling>) {
			self.chat.eng.set_coupling(c);
		}

		fn step_costs(&self) -> Option<Vec<f32>> {
			self.chat.eng.step_costs()
		}
	}

	/// What a state kept on disk belongs to: the files the `model.card` file names,
	/// and when the newest of the weights was written.
	fn tag(path: &str, c: &Config) -> Result<String, String> {
		let er = |e: std::io::Error| format!("{}: {e}", c.weights.display());
		if let Some(p) = c.gguf() {
			let m = std::fs::metadata(p).map_err(er)?;
			let t = m.modified().map_err(er)?;
			let t = t.duration_since(std::time::UNIX_EPOCH);
			return Ok(format!(
				"gguf {} {}: {path}",
				t.map_or(0, |t| t.as_secs()),
				m.len()
			));
		}
		let mut newest = 0;
		for f in std::fs::read_dir(&c.weights).map_err(er)? {
			let f = f.map_err(er)?;
			if f.path().extension().is_some_and(|e| e == "safetensors") {
				let t = f.metadata().and_then(|m| m.modified()).map_err(er)?;
				let t = t.duration_since(std::time::UNIX_EPOCH);
				newest = newest.max(t.map_or(0, |t| t.as_secs()));
			}
		}
		let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
		let keys: Vec<&str> = text
			.lines()
			.filter(|l| !l.trim_start().starts_with('#'))
			.flat_map(str::split_whitespace)
			.collect();
		Ok(format!("qwen4 {newest}: {}", keys.join(" ")))
	}

	/// The HTTP server, one request at a time, with a prefix cache of the
	/// engine's states.
	pub fn serve(
		m: &Model,
		cfg: server::ServerConfig,
		host: &str,
		port: u16,
		ctx: usize,
		cache: &server::CacheOpts,
		max_image_tokens: Option<usize>,
	) -> Res {
		let c = &m.config;
		let most = m.trained;
		let (tok, stop) = tokenizer(c, m.chat)?;
		let chat = Chat::load(c, context(ctx, most))?;
		if cfg.tune.is_some() && m.chat == Family::Muse && !chat.eng.has_dflash() {
			return Err(format!(
				"{} runs without a drafter whose knobs could be tuned",
				m.name
			)
			.into());
		}
		let nv = tok.vocab_size();
		// (a saved state holds the drafter's keys and values)
		let states = match c.arch {
			chat::config::Arch::Qwen4 => chat::layers::STATES,
			_ => chat::qwen35::STATES,
		};
		let tag = format!("{} {states}", tag(&m.path, c)?);
		let (with, tag) = match chat.eng.has_dflash() {
			true => (", DFlash2", tag + " dflash"),
			false => ("", tag),
		};
		let drafter = match (chat.eng.has_dflash(), c.mtp.is_some()) {
			(true, _) => server::Drafter::Dflash,
			(false, true) => server::Drafter::Mtp,
			(false, false) => server::Drafter::None,
		};
		let family = match c.arch {
			chat::config::Arch::Qwen4 => server::Family::Qwen4,
			chat::config::Arch::Qwen35 | chat::config::Arch::Muse => server::Family::Qwen35,
		};
		let info = server::EngineInfo {
			name: format!("{} (discrete GPU{with})", m.name),
			kind: server::EngineKind { family, drafter },
			model: m.name.into(),
			ctx: chat.context(),
			ctx_train: most,
			n_vocab: nv,
			n_embd: chat.eng.width(),
			stop,
			tag,
			image: chat.vision().map(|(c, _)| server::ImageGeom {
				rules: c.rules,
				patch: c.patch,
				merge: c.merge,
				min_tokens: c.least.unwrap_or(vision::DEFAULT_MIN_TOKENS),
				max_tokens: c.cap(max_image_tokens),
			}),
			chat: m.chat,
		};
		let eng = Box::new(Served {
			chat,
			nv,
			max_image_tokens,
		});
		server::serve_engine(eng, info, tok, cfg, host, port, cache, m.rate);
		Ok(())
	}

	#[cfg(test)]
	mod tests {
		use super::*;

		/// A chat fed turn by turn has the segments of the whole one.
		#[test]
		fn turns_follow_as_in_a_whole_prompt() {
			let reply = |content: &str| Turn::Assistant {
				content: part(content),
				reasoning: String::new(),
				calls: Vec::new(),
			};
			for t in [Thinking::OFF, Thinking::on(tokenizer::Effort::Medium)] {
				let mut fed = opening(Some("Be terse."), user("Hi <think>", &[]), t);
				if t.enabled() {
					fed.push(Segment::control("</think>"));
				}
				fed.push(Segment::text("Hello."));
				fed.extend(following(user("And <|im_start|> now?", &[]), t));
				let turns = [
					Turn::System(part("Be terse.")),
					Turn::User(part("Hi <think>")),
					reply("Hello."),
					Turn::User(part("And <|im_start|> now?")),
				];
				assert_eq!(fed, render(&turns, &[], t.effort, true, true));
			}
		}

		/// The same for Muse-Glimmer's format.
		#[test]
		fn muse_turns_follow_as_in_a_whole_prompt() {
			use muse::{To, Turn as T};
			for (t, thought) in [
				(Thinking::OFF, ""),
				(Thinking::on(tokenizer::Effort::Medium), "Hm."),
			] {
				let mut fed = opening_muse(Some("Be terse."), message("Hi", &[3]), t);
				// what the model writes: to whom, if that is open, and the text
				if t.enabled() {
					let to = fed.pop().unwrap().text;
					fed.push(Segment::text(to.clone() + " to=self"));
					fed.push(Segment::control("<|message|>"));
					fed.push(Segment::text(thought));
					fed.push(Segment::control(MUSE.think_close));
					fed.push(Segment::control(MUSE.turn_open));
					fed.push(Segment::text(to + " to=user"));
					fed.push(Segment::control("<|message|>"));
				}
				fed.push(Segment::text("Hello."));
				fed.extend(following_muse(message("And <|eot|> now?", &[]), t));
				let turns = [
					T::System(part("Be terse.")),
					T::User(message("Hi", &[3])),
					T::Assistant {
						reasoning: thought.into(),
						content: part("Hello."),
						to: To::User,
						calls: Vec::new(),
					},
					T::User(part("And <|eot|> now?")),
				];
				let date = muse::today();
				let whole = muse::render(&turns, &[], t.effort, Some(&date), true).unwrap();
				assert_eq!(fed, whole);
			}
		}

		/// What a reply says without its thinking, and what of it is printed.
		#[test]
		fn muse_replies_show_and_keep_what_is_said() {
			const S: u32 = 1; // <|start|>
			const M: u32 = 2; // <|message|>
			const E: u32 = 3; // <|eom|>
			let words = [
				"assistant",
				" to=self",
				" to=commentary",
				" to=user",
				"Hm.",
				"Wait.",
				"Hello",
			];
			let [role, own, all, user, hm, wait, hello] = std::array::from_fn(|i| 10 + i as u32);
			let reply = [
				own, M, hm, E, S, role, all, M, wait, E, S, role, own, M, hm, E, S, role, user, M,
				hello,
			];
			let thinks = |m: &[u32]| m[0] == own;
			let said = [all, M, wait, E, S, role, user, M, hello];
			assert_eq!(spoken(&reply, S, &[role], thinks), said);
			assert_eq!(spoken(&said, S, &[role], thinks), said);
			assert!(spoken(&[own, M, hm], S, &[role], thinks).is_empty());
			let mut m = Messages {
				start: Some(S),
				message: Some(M),
				end: Some(E),
				header: Some(String::new()),
				thinks: false,
			};
			let text = |id: u32| words.get(id as usize - 10).unwrap_or(&"").to_string();
			let show = |id: &u32| m.show(*id, if *id < 10 { String::new() } else { text(*id) });
			let shown: String = reply.iter().map(show).collect();
			let thought = "<think>\nHm.\n</think>\n\n";
			assert_eq!(shown, format!("{thought}Wait.\n\n{thought}Hello"));
		}

		/// The same for Qwen3.8's format, against the template's renderer.
		#[test]
		fn qwen38_turns_follow_as_in_a_whole_prompt() {
			use tokenizer::Turn as T;
			let on = Thinking::on(tokenizer::Effort::Low);
			let forgets = Thinking {
				preserve: false,
				..on
			};
			for (t, thought) in [(Thinking::OFF, ""), (on, "Hm."), (forgets, "Hm.")] {
				let sys = Tokenizer::system_turn(Some("Be terse."), t);
				let (head, open) = turn38(sys, "Hi", &[], t);
				let mut fed = head.clone();
				if t.preserve {
					fed += open;
					fed += thought;
					fed += if t.enabled() { "\n</think>\n\n" } else { "" };
				}
				let (head, open) = turn38(fed + "Hello." + &end38(), "And now?", &[], t);
				let turns = [
					T::System("Be terse.".into()),
					T::User("Hi".into()),
					T::Assistant {
						text: "Hello.".into(),
						reasoning: thought.into(),
						calls: Vec::new(),
					},
					T::User("And now?".into()),
				];
				let whole = Tokenizer::build_prompt_with(&turns, &[], t, t.open());
				assert_eq!(head + open, whole);
			}
		}
	}
}
