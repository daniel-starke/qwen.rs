//! What the language model writes for a song, one after the other: the plan, the score, the music
//! tokens. Each stage goes on from a text of its own and samples in its own way, from its own tokens.

use std::ops::Range;

use sampler::{sample, Rng, SampleParams};
use tokenizer::Tokenizer;

use crate::cond::Condition;
use crate::guess::Guesses;
use crate::plan::{header, language, whole_bars, Plan};
use crate::{MAX_SECONDS, RATE};

/// Music tokens there are.
pub const TOKENS: usize = 32768;
/// Characters of the description and the lyrics with their headings at most.
const PROMPT: usize = 4096;
/// Seconds of a song at least, if the model chooses.
const SHORTEST: f64 = 30.0;
/// Plans that are tried before it is an error.
const PLANS: u64 = 5;
/// Between the seeds of two plans.
const STRIDE: u64 = 1_000_003;
/// The same music token so often in a row is no music: the stage goes on from before them with other
/// random numbers, so often.
const STUCK: usize = 16;
const AGAIN: u64 = 3;
/// Tokens of a plan and of a score at most.
const PLAN: usize = 1024;
const SCORE: usize = 8192;

/// Guesses of a call at most.
pub const DRAFTS: usize = 7;

const OPEN: &str = "\n<abc>\n";
const CLOSE: &str = "</abc>";

/// The model as the stages use it.
pub trait Writer {
	/// The logits after the sequence `ids`, those of `tokens` at least, from now on.
	fn start(&mut self, ids: &[u32], tokens: Range<usize>) -> Result<&[f32], String>;
	/// Feeds `id` and the guesses behind it, up to [`DRAFTS`]: a row of logits after each of them.
	fn go(&mut self, id: u32, drafts: &[u32]) -> Result<&[f32], String>;
	/// Takes back all but the first `n` tokens of the last [`Writer::go`].
	fn keep(&mut self, n: usize) -> Result<(), String>;
	/// Tokens that [`Writer::run`] would write now, 0 if it cannot.
	fn ahead(&self) -> usize {
		0
	}
	/// Feeds `id`, the last token of `said`, and then the tokens that follow, drawn as `how` says with
	/// a number of `draws` each: these tokens. The last one is not fed. None, and nothing is fed,
	/// if it cannot.
	fn run(&mut self, _: u32, _: &[u32], _: &[f32], _: &Draw) -> Result<Vec<u32>, String> {
		Ok(Vec::new())
	}
	/// Positions of a sequence at most.
	fn context(&self) -> usize;
}

/// What [`Writer::run`] draws from.
pub struct Draw {
	pub tokens: Range<usize>,
	/// they may come too
	pub stops: [u32; 2],
	pub recipe: Recipe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
	Plan,
	Score,
	Music,
}

/// How a stage samples. A token among the last `window` of the stage has its logit divided by
/// `penalty`, or multiplied if it is negative, as often as it is there.
#[derive(Clone, Copy)]
pub struct Recipe {
	pub temperature: f32,
	pub top_k: usize,
	pub top_p: f32,
	pub penalty: f32,
	pub window: usize,
}

impl Stage {
	fn recipe(self) -> Recipe {
		let (temperature, top_k, top_p, penalty, window) = match self {
			Stage::Plan => (1.0, 30, 0.9, 1.0, 0),
			Stage::Score => (0.7, 30, 0.9, 1.005, 100),
			Stage::Music => (1.0, 100, 0.95, 1.2, 50),
		};
		Recipe {
			temperature,
			top_k,
			top_p,
			penalty,
			window,
		}
	}
}

/// What is asked for. Values that are given stand in the plan as they are.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
	pub caption: String,
	pub lyrics: String,
	pub seconds: Option<f64>,
	pub bpm: Option<f64>,
	pub key: Option<String>,
	/// beats of a bar
	pub metre: Option<u32>,
	pub language: Option<String>,
	/// a score to follow, in ABC notation
	pub score: Option<String>,
	/// without one: whether the model writes one
	pub abc: bool,
	pub seed: u64,
}

/// A song as far as it is written, from which it can be gone on with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Song {
	/// the request's
	pub caption: String,
	pub lyrics: String,
	/// `<think>` to `</think>`
	pub plan: String,
	/// in ABC notation, up to the mark that closes it
	pub score: Option<String>,
	pub condition: Condition,
	/// 0 to [`TOKENS`], [`RATE`] a second
	pub tokens: Vec<u32>,
}

/// Whether the lyrics have nothing to sing: only lines of `[...]`.
fn instrumental(lyrics: &str) -> bool {
	lyrics.lines().all(|l| {
		let mut l = l.trim();
		while let Some((inner, rest)) = l.strip_prefix('[').and_then(|r| r.split_once(']')) {
			if inner.is_empty() {
				return false;
			}
			l = rest.trim_start();
		}
		l.is_empty()
	})
}

/// The conversation up to the model's turn, as it was trained with.
fn chat(caption: &str, lyrics: &str, abc: bool) -> Result<String, String> {
	let caption = caption.trim_start_matches('\u{feff}').trim();
	if caption.is_empty() {
		return Err("a song needs a description".into());
	}
	let lyrics = lyrics.trim_start_matches('\u{feff}');
	let lyrics = match instrumental(lyrics) {
		true => "[Instrumental]".into(),
		false => lyrics.lines().map(str::trim).collect::<Vec<_>>().join("\n"),
	};
	let user = format!("# Caption\n{caption}\n\n# Lyric\n{lyrics}\n");
	let n = user.chars().count();
	if n > PROMPT {
		return Err(format!(
			"the description and the lyrics have {} characters too many",
			n - PROMPT
		));
	}
	Ok(format!(
		"<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {abc}<|im_end|>\n<|im_start|>assistant\n"
	))
}

impl Song {
	/// The text that the music tokens follow.
	pub fn prompt(&self) -> Result<String, String> {
		let chat = chat(&self.caption, &self.lyrics, self.score.is_some())?;
		Ok(match &self.score {
			Some(s) => format!("{chat}{}{OPEN}{s}{CLOSE}\n\n", self.plan),
			None => format!("{chat}{}\n\n", self.plan),
		})
	}

	/// The plan says now that the song lasts `seconds`; what the transformer is told stays, so that a
	/// retake goes on as the song began.
	pub fn lasts(&mut self, seconds: f64) -> Result<(), String> {
		let plan = Plan::read(&self.plan)?;
		self.plan = plan.with("duration", &seconds.to_string())?.text;
		Ok(())
	}

	/// What was written before the music, for people: the plan, the score, and the two texts that the
	/// transformer is told.
	pub fn texts(&self) -> String {
		let [caption, lyrics] = self.condition.texts();
		let score = self.score.as_ref().map(|s| ("Score", s));
		let all = [("Plan", &self.plan)].into_iter().chain(score);
		let all = all.chain([
			("Description for the transformer", &caption),
			("Lyrics for the transformer", &lyrics),
		]);
		let all: Vec<String> = all
			.map(|(name, t)| format!("=== {name} ===\n{}\n", t.trim_end()))
			.collect();
		all.join("\n")
	}

	/// A MIDI file: of what is played in `sound`, left and right by turns, or without one of the score.
	pub fn midi(&self, sound: &[f32]) -> Result<Vec<u8>, String> {
		let score = self.score.as_deref();
		let score = score.ok_or("the song has no score; another seed may help")?;
		let bpm = self.condition.bpm.as_ref();
		let bpm = bpm.and_then(|b| b.trim().parse().ok());
		crate::midi::played(score, bpm, &self.condition.caption, sound)
	}

	/// Seconds of what is written.
	pub fn seconds(&self) -> f64 {
		self.tokens.len() as f64 / RATE as f64
	}
}

/// How a stage ended.
#[derive(Debug, PartialEq)]
enum End {
	/// by itself
	Stop,
	/// no more tokens allowed
	Limit,
	/// [`STUCK`]
	Stuck,
}

/// Told after every token of a stage how many it has and may have; an error stops.
pub type Step<'a> = &'a mut dyn FnMut(Stage, usize, usize) -> Result<(), String>;

pub struct Stages<'a> {
	model: &'a mut dyn Writer,
	tokenizer: &'a Tokenizer,
	/// the first music token
	first: u32,
	/// what ends a turn and a text, and the plan
	stops: [u32; 2],
	think: u32,
}

impl<'a> Stages<'a> {
	pub fn new(model: &'a mut dyn Writer, tokenizer: &'a Tokenizer) -> Result<Self, String> {
		let id = |t: &str| {
			tokenizer
				.token_id(t)
				.ok_or_else(|| format!("tokenizer: no {t}"))
		};
		let last = format!("<|{:05}|>", TOKENS - 1);
		let first = id("<|00000|>")?;
		if id(&last)? != first + TOKENS as u32 - 1 {
			return Err("tokenizer: the music tokens are not in one piece".into());
		}
		Ok(Stages {
			first,
			stops: [id("<|endoftext|>")?, id("<|im_end|>")?],
			think: id("</think>")?,
			model,
			tokenizer,
		})
	}

	fn text(&self, ids: &[u32]) -> String {
		self.tokenizer.decode(ids, false)
	}

	/// The tokens a stage may write: those of a range, and more.
	fn allowed(&self, s: Stage) -> (Range<usize>, &[u32]) {
		let first = self.first as usize;
		match s {
			Stage::Plan => (0..first, &[]),
			Stage::Score => (0..self.stops[0] as usize, &[]),
			Stage::Music => (first..first + TOKENS, &self.stops),
		}
	}

	/// Write on after `prefix` and `ids`, until the stage has `limit` tokens.
	fn write(
		&mut self,
		s: Stage,
		prefix: &[u32],
		ids: &mut Vec<u32>,
		(limit, seed): (usize, u64),
		step: Step,
	) -> Result<End, String> {
		let limit = limit.min(self.model.context().saturating_sub(prefix.len()));
		if ids.len() >= limit {
			return Ok(End::Limit);
		}
		let (range, more) = self.allowed(s);
		let more = more.to_vec();
		let least = more.iter().map(|&m| m as usize).chain([range.start]).min();
		let part = least.unwrap_or(0)..range.end;
		let r = s.recipe();
		let how = SampleParams {
			temperature: r.temperature,
			top_k: r.top_k,
			top_p: r.top_p,
			..SampleParams::greedy()
		};
		let mut rng = Rng::new(seed);
		let (mut l, mut tail) = (Vec::new(), Vec::new());
		let whole = [prefix, ids].concat();
		// (music does not repeat itself token by token)
		let text = s != Stage::Music;
		let mut said = Guesses::default();
		if text {
			whole.iter().for_each(|&t| said.push(t));
		}
		let mut all = self.model.start(&whole, part)?;
		let vocab = all.len();
		// the guesses of the last call, and those that were right
		let (mut drafts, mut right) = (Vec::new(), 0);
		// music is drawn by the model itself, some tokens at once
		let draw = Draw {
			tokens: range.clone(),
			stops: self.stops,
			recipe: r,
		};
		let mut drawn = Vec::new().into_iter();
		let end = loop {
			let t = match drawn.next() {
				Some(t) => t,
				None => {
					let logits = &all[right * vocab..][..vocab];
					l.clear();
					l.extend_from_slice(&logits[range.clone()]);
					l.extend(more.iter().map(|&m| logits[m as usize]));
					for t in &ids[ids.len().saturating_sub(r.window)..] {
						// (none of `more` is ever among them: they end the stage)
						let v = &mut l[*t as usize - range.start];
						*v = if *v < 0.0 {
							*v * r.penalty
						} else {
							*v / r.penalty
						};
					}
					let i = sample(&l, &[], &how, &mut rng) as usize;
					match i.checked_sub(range.len()) {
						Some(i) => more[i],
						None => (range.start + i) as u32,
					}
				}
			};
			if self.stops.contains(&t) {
				break End::Stop;
			}
			ids.push(t);
			step(s, ids.len(), limit)?;
			let done = match s {
				Stage::Plan => t == self.think,
				Stage::Score => {
					tail.extend(self.tokenizer.decode_bytes(&[t], false));
					let done = tail.windows(CLOSE.len()).any(|w| w == CLOSE.as_bytes());
					tail.drain(..tail.len().saturating_sub(CLOSE.len()));
					done
				}
				Stage::Music => {
					let run = ids.iter().rev().take_while(|&&i| i == t).count();
					if run >= STUCK {
						ids.truncate(ids.len() - run);
						break End::Stuck;
					}
					false
				}
			};
			if done {
				break End::Stop;
			}
			if ids.len() >= limit {
				break End::Limit;
			}
			if text {
				said.push(t);
			}
			// (all but the last one of those are fed)
			if drawn.len() > 0 {
				continue;
			}
			if drafts.get(right) == Some(&t) {
				right += 1;
				continue;
			}
			if right < drafts.len() {
				self.model.keep(right + 1)?;
			}
			drafts = said.next(DRAFTS.min(limit - ids.len()));
			(right, all) = (0, &[]);
			let n = if text { 0 } else { self.model.ahead() };
			if n > 0 {
				let mut then = rng.clone();
				let draws: Vec<f32> = (0..n).map(|_| then.next_f32()).collect();
				drawn = self.model.run(t, ids, &draws, &draw)?.into_iter();
				if drawn.len() > 0 {
					rng = then;
					continue;
				}
			}
			all = self.model.go(t, &drafts)?;
		};
		if right < drafts.len() {
			self.model.keep(right + 1)?;
		}
		Ok(end)
	}

	/// The plan of `r`, and the song's length in seconds.
	fn plan(&mut self, r: &Request, chat: &str, step: Step) -> Result<(Plan, f64), String> {
		let mut given = Vec::new();
		let most = MAX_SECONDS as f64;
		if let Some(v) = r.bpm {
			given.push(("bpm", v.to_string()));
		}
		if let Some(v) = r.seconds {
			given.push(("duration", v.min(most).to_string()));
		}
		if let Some(v) = &r.key {
			given.push(("keyscale", v.clone()));
		}
		if let Some(v) = &r.language {
			given.push(("language", language(v)));
		}
		if let Some(v) = r.metre {
			given.push(("timesignature", v.to_string()));
		}
		for (k, v) in r.score.as_deref().map(header).unwrap_or_default() {
			if given.iter().all(|g| g.0 != k) {
				given.push((k, v));
			}
		}
		// (the tempo comes first in a plan: it is there before the model starts)
		let begun = given.iter().find(|g| g.0 == "bpm");
		let begun = begun.map_or(String::new(), |g| format!("<think>\nbpm: {}\n", g.1));
		let prefix = self.tokenizer.encode(chat);
		let mut why = String::new();
		for attempt in 0..PLANS {
			let mut ids = self.tokenizer.encode(&begun);
			// (each pass sets at least one of the given values)
			for _ in 0..=given.len() {
				let seed = r.seed.wrapping_add(attempt * STRIDE);
				self.write(Stage::Plan, &prefix, &mut ids, (PLAN, seed), step)?;
				let read = Plan::read(&self.text(&ids));
				let p = match read {
					Ok(p) => p,
					Err(e) => {
						why = e;
						break;
					}
				};
				if let Some(t) = p.corrected(&given) {
					why = "the model does not keep the given values".into();
					ids = self.tokenizer.encode(&t);
					continue;
				}
				let s = match p.seconds() {
					Ok(s) => s,
					Err(e) => {
						why = e;
						break;
					}
				};
				if r.seconds.is_some() {
					return Ok((p, s));
				}
				let fits = s.clamp(SHORTEST, most);
				let p = match fits == s {
					true => p,
					false => p.with("duration", &fits.to_string())?,
				};
				return Ok((p, fits));
			}
		}
		Err(format!("no plan after {PLANS} tries: {why}"))
	}

	/// The plan and the score of a song.
	pub fn compose(&mut self, r: &Request, step: Step) -> Result<Song, String> {
		if r.seconds
			.is_some_and(|s| !s.is_finite() || s * (RATE as f64) < 2.0)
		{
			return Err("a song of no length".into());
		}
		let given = r.score.as_deref().map(|s| format!("{}\n", s.trim_end()));
		if given.as_deref().is_some_and(|s| whole_bars(s).is_empty()) {
			return Err("the score has no key (K:) or no bar with notes".into());
		}
		let abc = given.is_some() || r.abc;
		let before = chat(&r.caption, &r.lyrics, abc)?;
		let (mut plan, seconds) = self.plan(r, &before, step)?;
		let mut score = given;
		if score.is_none() && abc {
			let prefix = self
				.tokenizer
				.encode(&format!("{before}{}{OPEN}", plan.text));
			let mut ids = Vec::new();
			self.write(Stage::Score, &prefix, &mut ids, (SCORE, r.seed), step)?;
			let text = self.text(&ids);
			score = match (text.find(CLOSE), whole_bars(&text)) {
				(Some(end), _) => Some(text[..end].into()),
				// (it did not come to its end)
				(None, "") => None,
				(None, bars) => Some(format!("{bars}\n")),
			};
		}
		// The music tokens come after both, so the plan says what the score does where the request
		// said nothing.
		let asked = [
			("bpm", r.bpm.is_some()),
			("keyscale", r.key.is_some()),
			("timesignature", r.metre.is_some()),
		];
		for (k, v) in score.as_deref().map(header).unwrap_or_default() {
			let free = asked.iter().any(|a| a.0 == k && !a.1);
			if free && plan.get(k) != Some(&v) {
				plan = plan.with(k, &v)?;
			}
		}
		let get = |k: &str| plan.get(k).map(String::from);
		Ok(Song {
			caption: r.caption.clone(),
			lyrics: r.lyrics.replace("\r\n", "\n"),
			condition: Condition {
				caption: get("caption").unwrap_or_else(|| r.caption.clone()),
				lyrics: r.lyrics.replace("\r\n", "\n"),
				seconds,
				bpm: get("bpm"),
				metre: get("timesignature"),
				key: get("keyscale"),
				language: get("language"),
			},
			plan: plan.text,
			score,
			tokens: Vec::new(),
		})
	}

	/// The music tokens of `song` after those it has, up to `seconds` in all; without, as long as the
	/// model likes.
	pub fn play(
		&mut self,
		song: &mut Song,
		seconds: Option<f64>,
		seed: u64,
		step: Step,
	) -> Result<(), String> {
		let most = seconds
			.unwrap_or(MAX_SECONDS as f64)
			.min(MAX_SECONDS as f64);
		let limit = (most * RATE as f64).floor() as usize;
		let prefix = self.tokenizer.encode(&song.prompt()?);
		let mut ids: Vec<u32> = song.tokens.iter().map(|t| t + self.first).collect();
		let mut end = End::Stuck;
		for again in 0..=AGAIN {
			let seed = seed.wrapping_add(1 + again);
			end = self.write(Stage::Music, &prefix, &mut ids, (limit, seed), step)?;
			if end != End::Stuck {
				break;
			}
		}
		if end == End::Stuck {
			return Err(format!(
				"the model repeats itself after {:.0} s of music; another seed may help",
				ids.len() as f64 / RATE as f64
			));
		}
		if ids.is_empty() {
			return Err("the model wrote no music".into());
		}
		song.tokens = ids.iter().map(|i| i - self.first).collect();
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_conversation() {
		assert!(instrumental("[Intro]\n\n [Solo - Guitar] [Outro]\n"));
		assert!(instrumental("") && !instrumental("[Verse] la\n") && !instrumental("[]"));
		let c = chat(" A song. ", "[Verse]\r\n la la \n", true).unwrap();
		assert!(c.starts_with("<|im_start|>system\n# Instruction\n"));
		let user = "conditions:<|im_end|>\n<|im_start|>user\n# Caption\nA song.\n\n# Lyric\n[Verse]\nla la\n\n\n# Reference\nnone\nuse_abc: true<|im_end|>\n<|im_start|>assistant\n";
		assert!(c.ends_with(user), "{c}");
		assert!(chat("A", "[Intro]", false)
			.unwrap()
			.contains("\n[Instrumental]\n"));
		assert!(chat(" ", "la", true).is_err() && chat("a", &"la ".repeat(2000), true).is_err());
	}

	/// Says `script` by the ids' order, whatever it is asked.
	struct Says {
		script: Vec<u32>,
		at: usize,
		vocab: usize,
		logits: Vec<f32>,
		starts: Vec<Vec<u32>>,
		/// tokens of the last call, calls, tokens in them that were kept
		last: usize,
		calls: usize,
	}

	impl Says {
		fn next(&mut self, n: usize) -> &[f32] {
			self.logits.clear();
			self.logits.resize(n * self.vocab, -1e9);
			for i in 0..n {
				let t = self.script.get(self.at + i).copied().unwrap_or(0);
				self.logits[i * self.vocab + t as usize] = 1.0;
			}
			(self.at, self.last) = (self.at + n, n);
			self.calls += 1;
			&self.logits
		}
	}

	impl Writer for Says {
		fn start(&mut self, ids: &[u32], _: Range<usize>) -> Result<&[f32], String> {
			self.starts.push(ids.to_vec());
			Ok(self.next(1))
		}
		fn go(&mut self, _: u32, drafts: &[u32]) -> Result<&[f32], String> {
			assert!(drafts.len() <= DRAFTS);
			Ok(self.next(1 + drafts.len()))
		}
		fn keep(&mut self, n: usize) -> Result<(), String> {
			assert!(n > 0 && n < self.last);
			(self.at, self.last) = (self.at - (self.last - n), n);
			Ok(())
		}
		fn context(&self) -> usize {
			24576
		}
	}

	/// A tokenizer of single bytes and the tokens the stages need.
	fn tokenizer() -> Tokenizer {
		let plain = |b: &u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
		let mut other = 256..;
		let symbol = |b: u32| match plain(&b) {
			true => b,
			false => other.next().unwrap(),
		};
		let mut t: Vec<String> = (0..256)
			.map(symbol)
			.map(|c| char::from_u32(c).unwrap().into())
			.collect();
		for s in [
			"<|endoftext|>",
			"<|im_start|>",
			"<|im_end|>",
			"<think>",
			"</think>",
		] {
			t.push(s.into());
		}
		t.extend((0..TOKENS).map(|i| format!("<|{i:05}|>")));
		let types = (0..t.len()).map(|i| if i < 256 { 1 } else { 4 }).collect();
		Tokenizer::from_lists(t, Vec::new(), types, 256).unwrap()
	}

	fn run(script: &str, r: &Request) -> (Result<Song, String>, Vec<String>) {
		let t = tokenizer();
		let mut w = Says {
			script: t.encode(script),
			at: 0,
			vocab: t.vocab_size(),
			logits: Vec::new(),
			starts: Vec::new(),
			last: 0,
			calls: 0,
		};
		let mut s = Stages::new(&mut w, &t).unwrap();
		let song = s.compose(r, &mut |_, _, _| Ok(())).and_then(|mut song| {
			s.play(&mut song, r.seconds, r.seed, &mut |_, _, _| Ok(()))?;
			Ok(song)
		});
		let starts = w.starts.iter().map(|i| t.decode(i, false)).collect();
		(song, starts)
	}

	#[test]
	fn guesses_change_nothing() {
		// a text that repeats its lines comes out the same in fewer calls
		let score = "X:1\nK:C\n".to_string() + &"abcd efga|".repeat(8);
		let r = request();
		let say = format!("{PLANNED}{score}\n</abc><|00007|><|im_end|>");
		let song = run(&say, &r).0.unwrap();
		assert_eq!(song.score.unwrap(), score + "\n");
	}

	const PLANNED: &str = "<think>\nbpm: 98\ncaption: Soft.\nduration: 60\nkeyscale: C major\nlanguage: en\ntimesignature: 4\n</think>";
	const ABC: &str = "X:1\nM:4/4\nQ:1/4=90\nK:C\nabc|";

	fn request() -> Request {
		Request {
			caption: "A song.".into(),
			lyrics: "la".into(),
			abc: true,
			..Request::default()
		}
	}

	#[test]
	fn a_song_from_plan_to_music() {
		let say = format!("{PLANNED}{ABC}\n</abc><|00007|><|00009|><|im_end|>");
		let (song, starts) = run(&say, &request());
		let song = song.unwrap();
		assert_eq!(song.tokens, [7, 9]);
		assert_eq!(song.score, Some(format!("{ABC}\n")));
		// the score's tempo stands in the plan that the music follows
		assert_eq!(song.condition.bpm.as_deref(), Some("90"));
		let plan = PLANNED.replace("98", "90");
		assert!(starts[2].ends_with(&format!("{plan}\n<abc>\n{ABC}\n</abc>\n\n")));
		assert_eq!((song.condition.seconds, starts.len()), (60.0, 3));
		let texts = song.texts();
		assert!(texts.starts_with(&format!("=== Plan ===\n{plan}\n\n=== Score ===\n{ABC}\n\n")));
		assert!(texts.contains("\n\n=== Description for the transformer ===\n# Instruction\n"));
		assert!(texts.ends_with("# Lyric\nla<|endoftext|>\n"));
		assert!(song.midi(&[]).unwrap().starts_with(b"MThd"));
	}

	#[test]
	fn given_values_stand_in_the_plan() {
		let (head, tail) = PLANNED.split_once("duration: 60\n").unwrap();
		let say = format!("{}{tail}<|00001|><|00002|>", &PLANNED[16..]);
		let r = Request {
			bpm: Some(98.0),
			seconds: Some(0.08),
			abc: false,
			..request()
		};
		let (song, starts) = run(&say, &r);
		let song = song.unwrap();
		assert!(starts[0].ends_with("assistant\n<think>\nbpm: 98\n"));
		assert!(starts[1].ends_with(&format!("{head}duration: 0.08\n")));
		assert_eq!(song.tokens, [1, 2]);
		assert!(song.prompt().unwrap().contains("use_abc: false"));
		assert!(!song.texts().contains("=== Score") && song.midi(&[]).is_err());
	}

	#[test]
	fn a_run_of_one_token_is_taken_back() {
		let run_of = "<|00003|>".repeat(STUCK);
		let say = format!("{PLANNED}<|00001|>{run_of}<|00004|><|im_end|>");
		let r = Request {
			abc: false,
			..request()
		};
		assert_eq!(run(&say, &r).0.unwrap().tokens, [1, 4]);
		let say = format!("{PLANNED}{}", run_of.repeat(4));
		assert!(run(&say, &r).0.unwrap_err().contains("repeats itself"));
	}
}
