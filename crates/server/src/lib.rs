//! `server`: standalone HTTP front-end for qwen.rs.
//!
//! Implements an Anthropic Messages API-compatible endpoint
//! (`POST /v1/messages` with SSE streaming), `GET /v1/models`, and
//! `GET /health`. It is intentionally **dependency-free** (only `std`): the
//! project targets a standalone Windows `.exe` and the only toolchain present
//! is a cross-compile `cargo.exe` whose access to crate registries is
//! uncertain, so we avoid pulling in `axum`/`tokio`/`serde`. A tiny HTTP/1.1
//! server, a minimal JSON reader, and a hand-rolled JSON writer cover exactly
//! the Anthropic schema we need.
//!
//! The engine (and tokenizer) are loaded **once** at server startup and shared
//! across all request-handling threads behind an `Arc<Loaded>`; a request
//! holds the engine's lock from its prefill to its last token.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

pub mod asr;
mod auth;
mod chatfmt;
mod config;
mod family;
mod generate;
mod http;
pub mod images;
mod json;
mod mcp;
mod musefmt;
pub mod music;
pub mod ocr;
mod openai;
mod opencode;
pub mod profile;
mod render;
mod snapdir;
pub mod suffix;
mod thinking;
mod tools;
mod tune;
mod wire;

pub use auth::ApiKeys;
pub use config::*;
use generate::*;
pub use http::*;
pub use json::*;
use render::*;
use thinking::*;
use wire::*;

pub use tune::TuneOpts;

use family::{codec, Opening};
pub use prefixcache;
use prefixcache::{Cache, Class};
pub use prefixcache::{Layout, Snap as EngineSnap};
use sampler::{sample, Fed, Rng, SampleParams};
use suffix::{
	best_draft_src, ctx_policy, suffix_enabled, suffix_ev, suffix_global_cap, suffix_min_engine,
	SuffixIndex, GRAM,
};
use tokenizer::chat::{self, Format, QWEN38};
use tokenizer::qwen4::Segment;
use tokenizer::{StreamDecoder, Thinking, Tokenizer, Turn};

/// `QWEN_FLASH_COUPLED=1` (a decode knob, default off): coupled sampling on an engine that drafts, at temperature > 0. The
/// sampler draws each token by Gumbel-max with noise fixed by the request's
/// seed and the token's position ([`sampler::sample_coupled`]: the same
/// distribution as [`sampler::sample`]), and the engine's drafter picks
/// with the same noise ([`Engine::set_coupling`]), so a draft matches the
/// sample whenever the drafter's distribution is close to the model's, not
/// only when the model's most likely token is drawn.
pub fn coupled() -> bool {
	quant::knob::var("QWEN_FLASH_COUPLED").is_some_and(|v| v.trim() == "1")
}

/// The logits of a verify step's positions, a row each: the engine's own
/// buffer where it keeps them in host memory, since a copy of rows of the
/// vocabulary's size per step costs as much as sampling them.
pub enum Rows<'a> {
	Own(Vec<Vec<f32>>),
	/// `[n][v]`, of which the first `nv` of each row are tokens
	In(&'a [f32], usize, usize),
}

impl Rows<'_> {
	pub fn len(&self) -> usize {
		match self {
			Rows::Own(r) => r.len(),
			Rows::In(l, v, _) => l.len() / v,
		}
	}

	pub fn is_empty(&self) -> bool {
		self.len() == 0
	}

	pub fn row(&self, j: usize) -> &[f32] {
		match self {
			Rows::Own(r) => &r[j],
			Rows::In(l, v, nv) => &l[j * v..][..*nv],
		}
	}

	pub fn iter(&self) -> impl Iterator<Item = &[f32]> {
		(0..self.len()).map(|j| self.row(j))
	}

	/// The rows as copies, for one that outlives the engine's next step.
	pub fn owned(self) -> Rows<'static> {
		match self {
			Rows::Own(r) => Rows::Own(r),
			r => Rows::Own(r.iter().map(<[f32]>::to_vec).collect()),
		}
	}

	pub fn into_vecs(self) -> Vec<Vec<f32>> {
		match self.owned() {
			Rows::Own(r) => r,
			Rows::In(..) => unreachable!(),
		}
	}
}

impl From<Vec<Vec<f32>>> for Rows<'_> {
	fn from(r: Vec<Vec<f32>>) -> Self {
		Rows::Own(r)
	}
}

/// An inference engine served through the routes: the card engines
/// (`crates/qcli/src/chatcmd.rs`). It holds one
/// conversation's state; the server resets it at the start of every request
/// and runs one request at a time on it. Text only, unless its
/// [`EngineInfo::image`] says it takes images ([`Engine::feed_images`]).
pub trait Engine: Send {
	/// Start a new conversation: forget every token fed so far.
	fn reset(&mut self) -> Result<(), String>;
	/// Feed `ids` after everything fed since the last reset and return the
	/// last position's logits, one per tokenizer id.
	fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String>;
	/// Feed `ids` when no logits are needed (prompt pieces before a prefix
	/// cache checkpoint).
	fn feed(&mut self, ids: &[u32]) -> Result<(), String> {
		self.forward(ids).map(|_| ())
	}
	/// A copy of the state after everything fed so far, for the prefix
	/// cache; `None` when the engine cannot copy its state (no cache).
	fn snapshot(&mut self) -> Option<EngineSnap> {
		None
	}
	/// Whether [`Engine::snapshot`] gives a state, when the engine knows
	/// without taking one (`None`: the server takes one to see; on
	/// Flash-Next that is ~113 MB of state copied out at startup).
	fn can_snapshot(&self) -> Option<bool> {
		None
	}
	/// The tokens of one prefill piece when a feed is cut into pieces
	/// that each pay a fixed cost whatever their length (Flash-Next: 4096,
	/// ~2.7 s a piece at 12k-17k depth); 0 = no such cost. The server then
	/// leaves out an interval checkpoint that would cost a piece more.
	fn piece_len(&self) -> usize {
		0
	}
	/// The cost of a [`Engine::verify`] step of 1, 2, ... positions with its
	/// drafts (any unit; the last repeats). With it the server picks context
	/// drafts by expected tokens per cost ([`suffix::CtxPolicy`]);
	/// `None`: by match length alone.
	fn step_costs(&self) -> Option<Vec<f32>> {
		None
	}
	/// Replace the state with one from [`Engine::snapshot`].
	fn restore(&mut self, _snap: &EngineSnap) -> Result<(), String> {
		Err("this engine cannot restore a snapshot".into())
	}
	/// Speculative decoding: the most tokens a [`Engine::verify`] step
	/// takes (the sampled token plus drafts); 0 when the engine does not
	/// draft.
	fn spec_k(&self) -> usize {
		0
	}
	/// Feed the tokens of `fed` (at most `spec_k`) tentatively and return the logits of
	/// every one.
	fn verify(&mut self, _fed: &Fed) -> Result<Rows<'_>, String> {
		Err("this engine does not verify drafts".into())
	}
	/// Of the last `verify` keep the tokens at the places `path`, each behind the one
	/// before it; with `next` (the token sampled after them, not fed yet) return it
	/// and the drafts to follow it, else nothing.
	fn accept(&mut self, _path: &[usize], _next: Option<u32>) -> Result<Fed, String> {
		Err("this engine does not verify drafts".into())
	}
	/// The sampler's shared noise for this request's drafts ([`coupled`]);
	/// an engine that ignores it drafts as before.
	fn set_coupling(&mut self, _c: Option<sampler::Coupling>) {}
	/// [`Engine::feed`] for tokens with images: `images` are (index of the
	/// first pad token of its run in `ids`, pixels), in order; each
	/// run is as long as [`ImageGeom::grid`] says. The engine encodes them.
	fn feed_images(
		&mut self,
		_ids: &[u32],
		_images: &[(usize, &imgio::Image)],
	) -> Result<(), String> {
		Err("this engine takes no images".into())
	}
	/// Free what the engine holds on the devices beyond its state, before an
	/// image job runs (`images::run`, no request running): an NPU engine's
	/// graphs share the driver's memory with the image model's. The engine
	/// loads them again when it next needs them.
	fn release_devices(&mut self) {}
}

/// What the server needs to know of an engine's vision tower to lay an
/// image out in the prompt (the engine itself encodes it).
#[derive(Clone, Copy, Debug)]
pub struct ImageGeom {
	/// How the tower's images are prepared.
	pub rules: vision::Rules,
	/// Pixels of a patch side, patches of a token's side.
	pub patch: usize,
	pub merge: usize,
	/// Tokens an image is scaled up to at least.
	pub min_tokens: usize,
	/// Cap on tokens per image.
	pub max_tokens: usize,
}

impl ImageGeom {
	/// The grid an image of `width x height` pixels is resized to.
	pub fn grid(&self, width: usize, height: usize) -> Result<vision::Grid, String> {
		self.rules.grid(
			[width, height],
			[self.patch, self.merge],
			[self.min_tokens, self.max_tokens],
		)
	}
}

/// The engine family behind an [`Engine`], set by the adapter that serves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Family {
	/// The discrete GPU's engine of Qwen4-35B-A3B and Qwen3.8-Flash-Next (`chat`).
	Qwen4,
	/// The discrete GPU's engine of Qwen3.8-27B (`chat::qwen35`).
	Qwen35,
	/// Any other (the tests' scripted engines).
	#[default]
	Other,
}

/// What an [`Engine`] drafts with besides the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Drafter {
	#[default]
	None,
	/// The model's MTP layer.
	Mtp,
	/// The DFlash2 drafter.
	Dflash,
}

/// What an engine is: [`tune`] picks its knobs by it, [`EngineInfo::name`] is
/// display only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct EngineKind {
	pub family: Family,
	pub drafter: Drafter,
}

/// An [`Engine`]'s state ([`EngineSnap`], `prefixcache::Snap`) is opaque
/// parts the engine alone interprets, plus a layout hint per part: a KV
/// part marked [`Layout::Rows`] is paged by the prefix cache and shared
/// between checkpoints. An engine may also hand the same chunk to several
/// snapshots (the Flash-Next KV cache's sealed segments); the cache counts
/// it once.
/// What the routes need to know about an [`Engine`] without taking its lock
/// (`/props` must answer while a generation runs).
#[derive(Clone, Debug)]
pub struct EngineInfo {
	/// Shown in the startup line and the logs.
	pub name: String,
	pub kind: EngineKind,
	/// The model id the REST API reports (`/v1/models`, `/props`, the
	/// `model` of a response that names none).
	pub model: String,
	/// Context in tokens: prompt plus generation.
	pub ctx: usize,
	pub ctx_train: usize,
	pub n_vocab: usize,
	pub n_embd: usize,
	/// Tokens that end a turn.
	pub stop: Vec<u32>,
	/// Identifies the weights a persisted snapshot belongs to
	/// (`--prompt-cache-dir`).
	pub tag: String,
	/// The engine takes image blocks.
	pub image: Option<ImageGeom>,
	/// The chat family the model was trained on: how prompts and replies are
	/// written (`tokenizer::chat`, [`family`]).
	pub chat: chat::Family,
}

/// Everything the server needs for inference, loaded once at startup.
pub struct Loaded {
	/// The engine that runs the forward pass: a prefix cache when it can
	/// snapshot its state ([`Loaded::cache`]), drafts and images when it has
	/// them. Each request holds the lock from its prefill to its last token.
	pub eng: Mutex<Box<dyn Engine>>,
	pub info: EngineInfo,
	pub tok: Tokenizer,
	/// States kept across requests, keyed on the prompt prefix they have
	/// consumed (`crates/prefixcache`). Disabled until `serve_engine` sets it.
	pub cache: Cache,
	/// Earlier responses, for context drafts across requests
	/// ([`suffix`]). A request decodes against a snapshot; finished
	/// responses are added copy-on-write.
	pub responses: Mutex<Arc<SuffixIndex>>,
	/// The last request's numbers (`--tune-profile` reads them).
	pub(crate) last: Mutex<Option<GenStats>>,
	/// The tokens an engine's state holds after the last request (its prompt
	/// and the reply's tokens fed): a request whose prompt extends them
	/// continues that state instead of restoring a checkpoint and prefilling
	/// the reply again. `None` after a failure or an image request.
	live: Mutex<Option<Vec<u32>>>,
	/// `QWEN_ENGINE_LIVE` (default on; `0` restores a checkpoint for every
	/// request, the A/B): use [`Loaded::live`].
	keep_live: bool,
	/// The server's settings ([`serve_engine`] sets them; the defaults
	/// until then).
	pub cfg: Arc<ServerConfig>,
}

fn live_on() -> bool {
	std::env::var("QWEN_ENGINE_LIVE").map_or(true, |v| v != "0")
}

/// What one request cost, for [`tune`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GenStats {
	pub input_tokens: usize,
	pub reused: usize,
	pub prefill_s: f64,
	pub output_tokens: usize,
	pub decode_s: f64,
	/// Verify / forward passes of the decode.
	pub steps: usize,
}

impl Loaded {
	/// Serve `eng` (see [`Engine`]).
	pub fn from_engine(eng: Box<dyn Engine>, info: EngineInfo, tok: Tokenizer) -> Loaded {
		Loaded {
			eng: Mutex::new(eng),
			info,
			tok,
			cache: Cache::off(),
			responses: Mutex::default(),
			last: Mutex::default(),
			live: Mutex::default(),
			keep_live: live_on(),
			cfg: Arc::default(),
		}
	}

	/// Context in tokens: prompt plus generation.
	pub fn ctx(&self) -> usize {
		self.info.ctx
	}

	/// The model id the REST API reports.
	pub fn model_id(&self) -> &str {
		&self.info.model
	}

	pub fn chat_family(&self) -> chat::Family {
		self.info.chat
	}

	/// The chat family's tokens and levels.
	pub fn format(&self) -> &'static Format {
		self.info.chat.format()
	}

	/// The tokens of [`Loaded::live`].
	#[cfg(test)]
	pub(crate) fn held(&self) -> Option<Vec<u32>> {
		self.live.lock().unwrap().clone()
	}

	/// `(n_ctx_train, n_vocab, n_embd)`, for llama-server's model `meta`.
	pub fn dims(&self) -> (usize, usize, usize) {
		let i = &self.info;
		(i.ctx_train, i.n_vocab, i.n_embd)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn parse_anthropic_request() {
		let body = r#"{
            "model": "Qwen3.8-27B",
            "max_tokens": 128,
            "temperature": 0.7,
            "stream": true,
            "system": "You are helpful.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi!"}]},
                {"role": "user", "content": [{"type": "text", "text": "How are you?"}]}
            ],
            "stop_sequences": ["STOP"]
        }"#;
		let j = Json::parse(body.as_bytes()).expect("parse");
		assert_eq!(j.get("model").and_then(|v| v.as_str()), Some("Qwen3.8-27B"));
		assert_eq!(j.get("max_tokens").and_then(|v| v.as_f64()), Some(128.0));
		assert_eq!(j.get("temperature").and_then(|v| v.as_f64()), Some(0.7));
		assert_eq!(j.get("stream").and_then(|v| v.as_bool()), Some(true));
		assert_eq!(
			text_of(j.get("system")),
			Some("You are helpful.".to_string())
		);
		let msgs = j.get("messages").and_then(|v| v.as_array()).unwrap();
		assert_eq!(text_of(msgs[0].get("content")), Some("Hello".to_string()));
		assert_eq!(text_of(msgs[1].get("content")), Some("Hi!".to_string()));
		assert_eq!(
			text_of(msgs[2].get("content")),
			Some("How are you?".to_string())
		);
		let stops = j.get("stop_sequences").and_then(|v| v.as_array()).unwrap();
		assert_eq!(stops[0].as_str(), Some("STOP"));
	}

	#[test]
	fn parse_unicode_escape() {
		let j = Json::parse(br#""caf\u00e9 \uD83D\uDE00""#).expect("parse");
		assert_eq!(j.as_str(), Some("café 😀"));
	}

	/// A full Claude-Code-shaped tool conversation must land in the template's
	/// turns in the right order and the right roles.
	///
	/// This is the part of the path that fails *quietly*: put a tool result in
	/// the wrong turn, drop an assistant's call, or render `input` as JSON where
	/// the template wants bare text, and the model still answers; just worse.
	/// Nothing downstream would notice.
	#[test]
	fn a_tool_conversation_becomes_the_right_turns() {
		let req = Json::parse(
			br#"{
              "system": "Be terse.",
              "messages": [
                {"role": "user", "content": "how big is main.rs?"},
                {"role": "assistant", "content": [
                   {"type": "text", "text": "Checking."},
                   {"type": "tool_use", "id": "toolu_1", "name": "Read",
                    "input": {"file_path": "/a/main.rs", "limit": 100}}]},
                {"role": "user", "content": [
                   {"type": "tool_result", "tool_use_id": "toolu_1", "content": "fn main() {}"}]},
                {"role": "user", "content": "thanks"}
              ]}"#,
		)
		.unwrap();
		let turns = turns_from_request(&req, &mut |_| Ok(String::new())).unwrap();
		let got = Tokenizer::build_prompt(&turns, &[], Tokenizer::ASSISTANT_OPEN_NOTHINK);
		assert_eq!(
			got,
			"<|im_start|>system\nBe terse.<|im_end|>\n\
             <|im_start|>user\nhow big is main.rs?<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\nChecking.\n\n\
             <tool_call>\n<function=Read>\n\
             <parameter=file_path>\n/a/main.rs\n</parameter>\n\
             <parameter=limit>\n100\n</parameter>\n\
             </function>\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\nfn main() {}\n</tool_response><|im_end|>\n\
             <|im_start|>user\nthanks<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
		);
	}

	/// A string argument goes into the prompt as bare text and a non-string as
	/// JSON: the same split the template makes when it writes a call out, and
	/// the one the parser reverses. Quoting a string here would teach the model
	/// to quote them back.
	#[test]
	fn tool_use_input_renders_strings_bare_and_others_as_json() {
		let input = Json::parse(br#"{"s":"a b","n":3,"b":true,"o":{"k":[1,2]}}"#).unwrap();
		assert_eq!(
			render_args(&input),
			vec![
				("s".to_string(), "a b".to_string()),
				("n".to_string(), "3".to_string()),
				("b".to_string(), "true".to_string()),
				("o".to_string(), r#"{"k": [1, 2]}"#.to_string()),
			]
		);
	}

	/// A failed tool must not read like a successful one. The model's
	/// `<tool_response>` has no error channel, so `is_error` has to become
	/// words or it is lost entirely.
	#[test]
	fn an_errored_tool_result_says_so() {
		let req = Json::parse(
			br#"{"messages":[{"role":"user","content":[
                 {"type":"tool_result","tool_use_id":"t","content":"no such file","is_error":true}]}]}"#,
		)
		.unwrap();
		let turns = turns_from_request(&req, &mut |_| Ok(String::new())).unwrap();
		let got = Tokenizer::build_prompt(&turns, &[], "");
		assert!(
			got.contains("<tool_response>\nError: no such file\n</tool_response>"),
			"{got}"
		);
	}

	/// An image in a tool result (an agent reading a PNG) is encoded and its
	/// placeholder rendered inside the `<tool_response>`, between the text
	/// parts; the results' images reach `on_image` before the turn's own,
	/// in the order the prompt renders them.
	#[test]
	fn tool_result_images_are_rendered_in_prompt_order() {
		let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
		let req = Json::parse(
			format!(
				r#"{{"messages":[{{"role":"user","content":[
                 {{"type":"text","text":"and this "}},
                 {{"type":"image","source":{{"type":"base64","data":"{png}"}}}},
                 {{"type":"tool_result","tool_use_id":"t","content":[
                   {{"type":"text","text":"a.png:"}},
                   {{"type":"image","source":{{"type":"base64","data":"data:image/png;base64,{png}"}}}},
                   {{"type":"text","text":"done"}}]}}]}}]}}"#
			)
			.as_bytes(),
		)
		.unwrap();
		let mut n = 0;
		let turns = turns_from_request(&req, &mut |img| {
			assert_eq!((img.width, img.height), (1, 1));
			n += 1;
			Ok(format!("[img{n}]"))
		})
		.unwrap();
		let got = Tokenizer::build_prompt(&turns, &[], "");
		assert_eq!(
			got,
			"<|im_start|>user\n<tool_response>\na.png:[img1]done\n</tool_response><|im_end|>\n\
             <|im_start|>user\nand this [img2]<|im_end|>\n"
		);
	}

	/// Parallel calls in one assistant turn stay in one turn, and their results
	/// come back in one user frame.
	#[test]
	fn parallel_calls_and_results_stay_grouped() {
		let req = Json::parse(
			br#"{"messages":[
                {"role":"assistant","content":[
                  {"type":"tool_use","id":"a","name":"A","input":{}},
                  {"type":"tool_use","id":"b","name":"B","input":{}}]},
                {"role":"user","content":[
                  {"type":"tool_result","tool_use_id":"a","content":"1"},
                  {"type":"tool_result","tool_use_id":"b","content":"2"}]}]}"#,
		)
		.unwrap();
		let turns = turns_from_request(&req, &mut |_| Ok(String::new())).unwrap();
		let got = Tokenizer::build_prompt(&turns, &[], "");
		assert_eq!(
			got,
			"<|im_start|>assistant\n<think>\n\n</think>\n\n\
             <tool_call>\n<function=A>\n</function>\n</tool_call>\n\
             <tool_call>\n<function=B>\n</function>\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\n1\n</tool_response>\
             \n<tool_response>\n2\n</tool_response><|im_end|>\n"
		);
	}

	/// `tool_choice: none` means the tools must not be offered at all; leaving
	/// the preamble in would invite exactly the calls the caller forbade.
	#[test]
	fn tool_choice_none_drops_the_tool_preamble() {
		let req = Json::parse(
			br#"{"tool_choice":{"type":"none"},
                 "tools":[{"name":"X","input_schema":{"type":"object"}}]}"#,
		)
		.unwrap();
		let specs = tools::specs_from_request(&req, chat::Family::Qwen38);
		assert_eq!(specs.len(), 1);
		assert_eq!(tools::choice_from_request(&req), tools::Choice::None);
	}

	#[test]
	fn json_round_trips_through_the_writer() {
		for src in [
			r#"{"a":1,"b":[true,null,"x"],"c":{"d":-2.5}}"#,
			r#"[]"#,
			r#"{"n":100}"#,
		] {
			let v = Json::parse(src.as_bytes()).unwrap();
			assert_eq!(v.to_string(), src);
		}
		// Integral floats must not gain a `.0`: these land in a prompt, where
		// `"maxLength": 100.0` describes something different to the model than
		// `"maxLength": 100`.
		assert_eq!(Json::Num(100.0).to_string(), "100");
		assert_eq!(Json::Num(1.5).to_string(), "1.5");
	}

	/// A number is written as Python's `json.dumps` writes it, and a string
	/// with its short escapes: the chat templates put both into a prompt.
	#[test]
	fn json_is_spelled_as_python_does() {
		for (src, want) in [
			("1.0", "1.0"),
			("1.50", "1.5"),
			("-0", "0"),
			("-0.0", "-0.0"),
			("1e2", "100.0"),
			("1e15", "1000000000000000.0"),
			("1e16", "1e+16"),
			("1.5E300", "1.5e+300"),
			("1e-4", "0.0001"),
			("0.00001", "1e-05"),
			("1565464747620426.25", "1565464747620426.2"),
			("12345678901234567890", "12345678901234567890"),
			(r#""\b\f\u001f\u007f\u00e9\/""#, "\"\\b\\f\\u001f\u{7f}é/\""),
		] {
			let v = Json::parse(src.as_bytes()).unwrap();
			assert_eq!(v.to_string(), want, "{src}");
		}
		for src in ["007", "-01", "1.", "-", "1.e5", "1e", "--1"] {
			assert!(Json::parse(src.as_bytes()).is_err(), "{src}");
		}
	}

	/// Leading whitespace is dropped, interior whitespace is not, and the gate
	/// must behave the same however the stream is chunked: in SSE the text has
	/// already left the building by the time the tool call is recognized.
	#[test]
	fn leading_whitespace_is_gated_but_interior_is_kept() {
		let mut g = LeadingSpace::default();
		assert_eq!(
			g.push(
				"

"
			),
			""
		);
		assert_eq!(g.push("  "), "");
		assert_eq!(g.push("  hello"), "hello");
		assert_eq!(
			g.push(
				"

world"
			),
			"

world"
		);

		// A turn that is nothing but whitespace emits nothing at all.
		let mut g = LeadingSpace::default();
		assert_eq!(
			g.push(
				"

"
			),
			""
		);
		assert_eq!(g.push(" 	"), "");
	}

	/// A query string must not change the route. Claude Code posts to
	/// `/v1/messages?beta=true`; routing on the raw target 404'd it, and the
	/// client rendered that as a model-availability error, which is about as
	/// far from the cause as a message can get.
	#[test]
	fn routes_ignore_the_query_string() {
		let mut out: Vec<u8> = Vec::new();
		handle_request("GET", "/health?x=1", b"", None, &mut out).unwrap();
		let s = String::from_utf8(out).unwrap();
		assert!(s.starts_with("HTTP/1.1 200"), "{s}");

		// And an unknown path is still a 404.
		let mut out: Vec<u8> = Vec::new();
		handle_request("GET", "/nope?x=1", b"", None, &mut out).unwrap();
		assert!(String::from_utf8(out).unwrap().starts_with("HTTP/1.1 404"));
	}

	#[test]
	fn jstr_escapes() {
		assert_eq!(jstr("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
	}

	/// A string is taken in runs between quotes and escapes (it was
	/// validated from every character to the end of the body: a megabyte of
	/// base64 took 13 s).
	#[test]
	fn parse_strings_in_runs() {
		let j = Json::parse("\"h\u{e9}llo \\\"w\\\" \u{1F600}\\n\"".as_bytes()).unwrap();
		assert_eq!(j.as_str(), Some("h\u{e9}llo \"w\" \u{1F600}\n"));
		assert!(Json::parse(b"\"a\xffb\"").is_err());
		assert!(Json::parse(b"\"open").is_err());
		let big = format!("{{\"data\":\"{}\"}}", "A".repeat(8 << 20));
		let t = std::time::Instant::now();
		let j = Json::parse(big.as_bytes()).unwrap();
		assert_eq!(
			j.get("data").and_then(|v| v.as_str()).map(str::len),
			Some(8 << 20)
		);
		assert!(t.elapsed().as_secs() < 10, "{:?}", t.elapsed());
	}

	#[test]
	fn parse_invalid() {
		assert!(Json::parse(b"{not valid").is_err());
	}

	fn body_of(out: &[u8]) -> String {
		// strip HTTP headers, return everything after the first blank line
		let s = String::from_utf8_lossy(out);
		match s.find("\r\n\r\n") {
			Some(i) => s[i + 4..].to_string(),
			None => s.to_string(),
		}
	}

	#[test]
	fn route_health() {
		let mut out: Vec<u8> = Vec::new();
		handle_request("GET", "/health", b"", None, &mut out).unwrap();
		assert!(String::from_utf8_lossy(&out).starts_with("HTTP/1.1 200 OK"));
		assert_eq!(body_of(&out), "{\"status\":\"ok\"}");
	}

	#[test]
	fn route_models() {
		let mut out: Vec<u8> = Vec::new();
		handle_request("GET", "/v1/models", b"", None, &mut out).unwrap();
		// no chat engine and no image model: nothing to list
		assert_eq!(body_of(&out), "{\"object\":\"list\",\"data\":[]}");
		// no chat engine: the image model
		let g = images::Images::new(images::qwen_image_test());
		let r = Route {
			loaded: None,
			images: Some(&g),
			music: None,
			ocr: None,
			asr: None,
		};
		let mut out: Vec<u8> = Vec::new();
		handle_request_h("GET", "/v1/models", &[], None, b"", r, &mut out).unwrap();
		let id = g.info().id;
		assert!(body_of(&out).contains(&format!("\"id\":\"{id}\"")));
	}

	#[test]
	fn route_not_found() {
		let mut out: Vec<u8> = Vec::new();
		handle_request("GET", "/nope", b"", None, &mut out).unwrap();
		assert!(String::from_utf8_lossy(&out).contains("404"));
	}

	#[test]
	fn route_bad_json() {
		let mut out: Vec<u8> = Vec::new();
		handle_request("POST", "/v1/messages", b"{bad", None, &mut out).unwrap();
		let b = body_of(&out);
		assert!(b.contains("\"type\":\"error\""));
		assert!(b.contains("invalid JSON"));
	}

	#[test]
	fn messages_without_loaded_model_errors() {
		// A /v1/messages request arriving before the model is loaded (e.g. in a
		// unit test) must yield a well-formed error, not a panic.
		let mut out: Vec<u8> = Vec::new();
		let req = br#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#;
		handle_request("POST", "/v1/messages", req, None, &mut out).unwrap();
		let s = String::from_utf8_lossy(&out);
		assert!(s.contains("\"type\":\"error\""));
	}

	fn img(w: usize, h: usize, fill: u8) -> (imgio::Image, vision::Grid) {
		let grid = vision::Grid {
			width: 64,
			height: 64,
			gw: 4,
			gh: 4,
			mw: 2,
			mh: 2,
		};
		(
			imgio::Image {
				width: w,
				height: h,
				rgb: vec![fill; w * h * 3],
			},
			grid,
		)
	}

	#[test]
	fn cache_key_tells_images_apart_and_keeps_the_text() {
		let pad = 9;
		let ids = vec![1, 2, pad, pad, pad, pad, 3, pad, pad, pad, pad, 4];
		let spans = vec![(2, 4), (7, 4)];
		let a = [img(8, 8, 10), img(8, 8, 20)];
		let ka = cache_key(&ids, &spans, &a);
		// Text untouched, every placeholder replaced by a non-vocabulary id.
		assert_eq!((ka[0], ka[1], ka[6], ka[11]), (1, 2, 3, 4));
		assert!(spans
			.iter()
			.all(|&(s, n)| ka[s..s + n].iter().all(|&k| k >= 0x8000_0000)));
		// The same pixels give the same key; one changed image changes only
		// its own run, so the prefix before it still matches.
		assert_eq!(ka, cache_key(&ids, &spans, &[img(8, 8, 10), img(8, 8, 20)]));
		let kb = cache_key(&ids, &spans, &[img(8, 8, 10), img(8, 8, 21)]);
		assert_eq!(ka[..7], kb[..7]);
		assert_ne!(ka[7..11], kb[7..11]);
		// Same bytes, different shape.
		assert_ne!(image_hash(&img(8, 2, 0).0), image_hash(&img(2, 8, 0).0));
	}

	#[test]
	fn one_pixel_changes_the_image_hash() {
		let (mut a, _) = img(33, 7, 0);
		let h = image_hash(&a);
		let last = a.rgb.len() - 1;
		a.rgb[last] = 1; // in the tail the word loop does not cover
		assert_ne!(h, image_hash(&a));
		a.rgb[last] = 0;
		a.rgb[0] = 1;
		assert_ne!(h, image_hash(&a));
	}

	// --- the engine, on a scripted engine and a byte-level tokenizer ---

	/// A tokenizer with one token per byte (id = byte value) and the chat /
	/// tool specials, written as a Hugging Face `tokenizer.json`. Qwen4's and
	/// Muse-Glimmer's have control tokens only.
	fn byte_tokenizer() -> Tokenizer {
		byte_tokenizer_for(chat::Family::Qwen38)
	}

	fn byte_tokenizer_for(format: chat::Family) -> Tokenizer {
		let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
		let mut map = vec![0u32; 256];
		for &b in &bs {
			map[b as usize] = b;
		}
		let mut n = 0;
		for b in 0u32..=255 {
			if !bs.contains(&b) {
				bs.push(b);
				map[b as usize] = 256 + n;
				n += 1;
			}
		}
		let vocab: Vec<String> = (0..256)
			.map(|b| format!("{}:{b}", jstr(&char::from_u32(map[b]).unwrap().to_string())))
			.collect();
		let muse = format == chat::Family::Muse;
		let specials: &[(&str, bool)] = if muse { &MUSE_SPECIALS } else { &SPECIALS };
		let added: Vec<String> = specials
			.iter()
			.enumerate()
			.map(|(i, (s, sp))| {
				format!(
					"{{\"id\":{},\"content\":{},\"special\":{}}}",
					256 + i,
					jstr(s),
					*sp || format == chat::Family::Qwen4
				)
			})
			.collect();
		let json = format!(
			"{{\"added_tokens\":[{}],\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
			added.join(","),
			vocab.join(",")
		);
		static N: AtomicU64 = AtomicU64::new(0);
		let dir = std::env::temp_dir().join(format!(
			"qwen-rs-server-test-{}-{}",
			std::process::id(),
			N.fetch_add(1, Ordering::Relaxed)
		));
		std::fs::create_dir_all(&dir).unwrap();
		std::fs::write(dir.join("tokenizer.json"), json).unwrap();
		std::fs::write(
			dir.join("tokenizer_config.json"),
			format!(
				"{{\"eos_token\":\"{}\"}}",
				if muse {
					"<|end_of_text|>"
				} else {
					"<|im_end|>"
				}
			),
		)
		.unwrap();
		let tok = Tokenizer::from_hf_json(&dir.join("tokenizer.json")).unwrap();
		let _ = std::fs::remove_dir_all(&dir);
		tok
	}

	const SPECIALS: [(&str, bool); 12] = [
		("<|im_start|>", true),
		("<|im_end|>", true),
		("<|endoftext|>", true),
		("<|vision_start|>", true),
		("<|vision_end|>", true),
		("<|image_pad|>", true),
		("<tool_call>", false),
		("</tool_call>", false),
		("<think>", false),
		("</think>", false),
		("<tool_response>", false),
		("</tool_response>", false),
	];

	const MUSE_SPECIALS: [(&str, bool); 9] = [
		("<|begin_of_text|>", true),
		("<|start|>", true),
		("<|message|>", true),
		("<|eom|>", true),
		("<|eot|>", true),
		("<|end_of_text|>", true),
		("<|image_start|>", true),
		("<|patch|>", true),
		("<|image_end|>", true),
	];

	#[derive(Default)]
	pub(crate) struct Log {
		pub resets: usize,
		/// Length of each `forward` call.
		calls: Vec<usize>,
		/// Tokens fed since the last reset.
		fed: usize,
		/// `restore` calls, with the position restored to.
		pub restores: Vec<usize>,
		/// Images fed: (position of the run's first token, pixels).
		images: Vec<(usize, usize)>,
	}

	/// Answers every conversation with `reply` (token ids), one-hot logits.
	struct Scripted {
		reply: Vec<u32>,
		nv: usize,
		log: Arc<Mutex<Log>>,
		/// Tokens of the reply given. A call with several ids is a prompt's, and
		/// the reply starts over.
		k: usize,
		/// Whether `snapshot` / `restore` work (a prefix cache).
		snaps: bool,
	}

	impl Engine for Scripted {
		fn reset(&mut self) -> Result<(), String> {
			let mut l = self.log.lock().unwrap();
			l.resets += 1;
			l.fed = 0;
			self.k = 0;
			Ok(())
		}

		fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
			let mut l = self.log.lock().unwrap();
			l.calls.push(ids.len());
			l.fed += ids.len();
			if ids.len() > 1 {
				self.k = 0;
			}
			let mut v = vec![0.0; self.nv];
			v[self.reply[self.k.min(self.reply.len() - 1)] as usize] = 1.0;
			self.k += 1;
			Ok(v)
		}

		fn feed(&mut self, ids: &[u32]) -> Result<(), String> {
			let mut l = self.log.lock().unwrap();
			l.calls.push(ids.len());
			l.fed += ids.len();
			Ok(())
		}

		fn snapshot(&mut self) -> Option<EngineSnap> {
			let fed = self.log.lock().unwrap().fed;
			self.snaps.then(|| EngineSnap {
				pos: fed,
				parts: vec![quant::snap::part(vec![fed as u8; 3])],
				layout: Vec::new(),
			})
		}

		fn restore(&mut self, snap: &EngineSnap) -> Result<(), String> {
			assert_eq!(snap.parts, vec![quant::snap::part(vec![snap.pos as u8; 3])]);
			let mut l = self.log.lock().unwrap();
			l.fed = snap.pos;
			l.restores.push(snap.pos);
			Ok(())
		}

		fn feed_images(
			&mut self,
			ids: &[u32],
			images: &[(usize, &imgio::Image)],
		) -> Result<(), String> {
			let mut l = self.log.lock().unwrap();
			for (start, img) in images {
				let at = l.fed + start;
				l.images.push((at, img.width * img.height));
			}
			l.calls.push(ids.len());
			l.fed += ids.len();
			Ok(())
		}
	}

	fn engine_server(reply: &str, ctx: usize) -> (Loaded, Arc<Mutex<Log>>) {
		engine_server_with(reply, ctx, false)
	}

	fn engine_server_with(reply: &str, ctx: usize, snaps: bool) -> (Loaded, Arc<Mutex<Log>>) {
		let tok = byte_tokenizer();
		let reply = tok.encode(reply);
		scripted_server(tok, chat::Family::Qwen38, reply, ctx, snaps)
	}

	/// A server for a Qwen4 model that answers with `reply`.
	pub(crate) fn qwen4_server(reply: &[tokenizer::qwen4::Segment]) -> (Loaded, Arc<Mutex<Log>>) {
		let tok = byte_tokenizer_for(chat::Family::Qwen4);
		let mut reply = tok.encode_segments(reply);
		reply.push(tok.eos());
		scripted_server(tok, chat::Family::Qwen4, reply, 1 << 20, true)
	}

	/// A server for Muse-Glimmer that answers with `reply` and ends the turn.
	pub(crate) fn muse_server(reply: &[tokenizer::qwen4::Segment]) -> (Loaded, Arc<Mutex<Log>>) {
		let tok = byte_tokenizer_for(chat::Family::Muse);
		let mut reply = tok.encode_segments(reply);
		reply.push(tok.token_id("<|eot|>").unwrap());
		scripted_server(tok, chat::Family::Muse, reply, 1 << 20, true)
	}

	fn scripted_server(
		tok: Tokenizer,
		chat: chat::Family,
		reply: Vec<u32>,
		ctx: usize,
		snaps: bool,
	) -> (Loaded, Arc<Mutex<Log>>) {
		let log = Arc::new(Mutex::new(Log::default()));
		let nv = tok.vocab_size();
		let info = EngineInfo {
			name: "scripted".into(),
			kind: EngineKind::default(),
			model: "test-model".into(),
			ctx,
			ctx_train: 4096,
			n_vocab: nv,
			n_embd: 8,
			stop: chat
				.format()
				.stops
				.iter()
				.map(|s| tok.token_id(s).unwrap())
				.collect(),
			tag: "scripted".into(),
			image: None,
			chat,
		};
		let eng = Scripted {
			reply,
			nv,
			log: log.clone(),
			k: 0,
			snaps,
		};
		(Loaded::from_engine(Box::new(eng), info, tok), log)
	}

	#[test]
	fn client_ignore_drops_the_named_fields() {
		let body = br#"{"model":"m","temperature":1.0,"top_p":0.9,"max_tokens":8,"messages":[]}"#;
		let zed = "Zed/1.27.0+stable (windows; x86_64)";
		// The default drops every client's temperature, nothing else.
		let def = ClientIgnore::defaults();
		for ua in [zed, "claude-cli/2.0", ""] {
			let out = drop_client_fields(&def, ua, body).expect("rewritten");
			let j = Json::parse(&out).unwrap();
			assert!(j.get("temperature").is_none());
			assert_eq!(j.get("top_p").and_then(|v| v.as_f64()), Some(0.9));
			assert_eq!(j.get("max_tokens").and_then(|v| v.as_f64()), Some(8.0));
		}
		// A request without the fields, and a rule for another client, leave
		// the body alone.
		assert!(drop_client_fields(&def, zed, br#"{"messages":[]}"#).is_none());
		let zed_only = vec![ClientIgnore::parse("Zed/=temperature").unwrap()];
		assert!(drop_client_fields(&zed_only, "claude-cli/2.0", body).is_none());
		assert!(drop_client_fields(&zed_only, zed, body).is_some());
		assert!(drop_client_fields(&[], zed, body).is_none());
		// `*` matches every client; several fields per rule.
		let any = vec![ClientIgnore::parse("*=temperature, top_p").unwrap()];
		let j = Json::parse(&drop_client_fields(&any, "curl/8", body).unwrap()).unwrap();
		assert!(j.get("temperature").is_none() && j.get("top_p").is_none());
		assert!(ClientIgnore::parse("Zed/").is_err());
		assert!(ClientIgnore::parse("=temperature").is_err());
	}

	#[test]
	fn engine_prefix_cache_reuses_the_conversation() {
		let (mut l, log) = engine_server_with("Paris.<|im_end|>", 4096, true);
		l.cache = Cache::new(prefixcache::Config::new(1 << 20, 100.0));
		l.keep_live = false;
		let first = r#"{"max_tokens":32,"temperature":0,"system":"Be terse.","messages":[{"role":"user","content":"Capital of France?"}]}"#;
		// The llama-server dialect defaults thinking on; this one says off so
		// both requests render the same prompt.
		let second = r#"{"max_tokens":32,"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"system","content":"Be terse."},{"role":"user","content":"Capital of France?"},{"role":"assistant","content":"Paris."},{"role":"user","content":"And Spain?"}]}"#;
		let a = post(&l, "/v1/messages", first);
		assert!(a.contains("\"text\":\"Paris.\""), "{a}");
		let b = post(&l, "/v1/chat/completions", second);
		assert!(b.contains("Paris."), "{b}");
		let render = |turns: &[Turn]| {
			l.tok.encode(&Tokenizer::build_prompt(
				turns,
				&[],
				Tokenizer::ASSISTANT_OPEN_NOTHINK,
			))
		};
		let p1 = render(&[
			Turn::System("Be terse.".into()),
			Turn::User("Capital of France?".into()),
		]);
		let im = l.tok.token_id("<|im_start|>").unwrap();
		let c1 = p1.iter().rposition(|&x| x == im).unwrap();
		let g = log.lock().unwrap();
		// The second request starts from the first one's checkpoint ...
		assert_eq!(g.restores, vec![c1]);
		assert!(b.contains(&format!("\"cached_tokens\":{c1}")), "{b}");
		// ... and the first request split its prompt there: feed(..c1), then
		// forward(c1..), then one call per generated token but the last.
		assert_eq!(&g.calls[..2], &[c1, p1.len() - c1]);
		drop(g);
		// A third request on another conversation misses and prefills it all.
		let c = post(
			&l,
			"/v1/messages",
			r#"{"max_tokens":32,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(c.contains("Paris."), "{c}");
		assert_eq!(log.lock().unwrap().restores.len(), 1);
		// The cache holds every checkpoint: a hit does not consume one.
		assert_eq!(l.cache.len(), 3);
		// So a branch off the first turn (another follow-up than the second
		// request's) still restores the first checkpoint, which the second
		// request used to consume.
		let branch = r#"{"max_tokens":32,"temperature":0,"system":"Be terse.","messages":[{"role":"user","content":"Capital of France?"},{"role":"assistant","content":"Paris."},{"role":"user","content":"And Italy?"}]}"#;
		let d = post(&l, "/v1/messages", branch);
		assert!(d.contains("Paris."), "{d}");
		assert_eq!(log.lock().unwrap().restores, vec![c1, c1]);
	}

	#[test]
	fn a_prompt_that_extends_the_last_one_goes_on_from_its_reply() {
		let (mut l, log) = engine_server_with("Paris.<|im_end|>", 4096, true);
		l.cache = Cache::new(prefixcache::Config::new(1 << 20, 100.0));
		l.keep_live = true;
		let req = |more: &str| {
			format!(
				r#"{{"max_tokens":32,"temperature":0,"messages":[{{"role":"user","content":"Capital of France?"}}{more}]}}"#
			)
		};
		post(&l, "/v1/messages", &req(""));
		let held = l.live.lock().unwrap().clone().expect("a live state");
		assert_eq!(log.lock().unwrap().fed, held.len());
		let more =
			r#",{"role":"assistant","content":"Paris."},{"role":"user","content":"And Spain?"}"#;
		let b = post(&l, "/v1/messages", &req(more));
		assert!(b.contains("\"text\":\"Paris.\""), "{b}");
		assert_eq!(l.last.lock().unwrap().unwrap().reused, held.len());
		{
			let g = log.lock().unwrap();
			assert_eq!((g.resets, g.restores.len()), (1, 0));
		}
		// another conversation does not
		let c = post(
			&l,
			"/v1/messages",
			r#"{"max_tokens":32,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(c.contains("Paris."), "{c}");
		assert_eq!(log.lock().unwrap().resets, 2);
	}

	#[test]
	fn interval_cuts_that_cost_a_piece_are_dropped() {
		let iv = |v: &[usize]| v.iter().map(|&s| (s, Class::Interval)).collect::<Vec<_>>();
		// a follow-up turn across 12288: one piece, not two
		let mut c = iv(&[12_288]);
		drop_costly_intervals(&mut c, 11_366, 13_394, 4096);
		assert!(c.is_empty());
		// a cold prefill: the intervals are the pieces' ends
		let mut c = iv(&[4096, 8192, 12_288]);
		drop_costly_intervals(&mut c, 0, 13_000, 4096);
		assert_eq!(c, iv(&[4096, 8192, 12_288]));
		// a long follow-up: the cut costs no piece (922 + 4096 + 3616)
		let mut c = iv(&[12_288, 16_384]);
		drop_costly_intervals(&mut c, 11_366, 20_000, 4096);
		assert_eq!(c, iv(&[12_288, 16_384]));
		// other classes stay, and bound the intervals' pieces
		let mut c = vec![(5000, Class::Shared), (8192, Class::Interval)];
		drop_costly_intervals(&mut c, 4500, 9000, 4096);
		assert_eq!(c, vec![(5000, Class::Shared)]);
	}

	#[test]
	fn interval_checkpoints_serve_an_edited_message() {
		let (mut l, log) = engine_server_with("Ok.<|im_end|>", 4096, true);
		let mut cfg = prefixcache::Config::new(1 << 20, 100.0);
		cfg.interval = 64;
		l.cache = Cache::new(cfg);
		let long = "a".repeat(150) + &"b".repeat(150);
		let edited = "a".repeat(150) + &"c".repeat(150);
		let req = |text: &str| {
			format!(
				r#"{{"max_tokens":8,"temperature":0,"messages":[{{"role":"user","content":"{text}"}}]}}"#
			)
		};
		let a = post(&l, "/v1/messages", &req(&long));
		assert!(a.contains("Ok."), "{a}");
		// every 64 tokens of the prompt left a state (and the turn one)
		assert!(l.cache.len() >= 4, "{}", l.cache.len());
		// the same message edited after its first 150 characters restores
		// the last interval state before the edit, not nothing
		let b = post(&l, "/v1/messages", &req(&edited));
		assert!(b.contains("Ok."), "{b}");
		let g = log.lock().unwrap();
		assert_eq!(g.restores.len(), 1);
		let r = g.restores[0];
		assert!(r % 64 == 0 && r > 64 && r <= 150 + 16, "{r}");
	}

	#[test]
	fn diverge_cut_marks_a_long_shared_run_only() {
		// a cached prompt shares 5000 tokens, the best hit holds 1000
		assert_eq!(diverge_cut(Some(&(5000, 9000, vec![])), 1000), Some(4984));
		// not worth a snapshot: under 1024 tokens beyond the hit
		assert_eq!(diverge_cut(Some(&(2000, 9000, vec![])), 1000), None);
		assert_eq!(diverge_cut(None, 0), None);
	}

	/// An engine with a vision tower: an image's run of placeholders is
	/// sized from the engine's geometry and fed through `feed_images`, the
	/// prefix cache tells images apart by their pixels, and an image inside
	/// a restored prefix is not fed again.
	/// Text that names `<|image_pad|>` is not an image's placeholder run.
	#[test]
	fn image_pad_in_text_is_text() {
		let tok = byte_tokenizer();
		let pad = tok.token_id("<|image_pad|>").unwrap();
		let ph = vision::placeholder(4);
		let ids = encode_prompt(
			&tok,
			&QWEN38,
			&format!("the `<|image_pad|>` token{ph}and <|image_pad|><|image_pad|> again"),
		);
		let runs: Vec<usize> = ids
			.iter()
			.enumerate()
			.filter(|&(i, &x)| x == pad && (i == 0 || ids[i - 1] != pad))
			.map(|(i, _)| i)
			.collect();
		assert_eq!(runs.len(), 1);
		assert_eq!(ids.iter().filter(|&&x| x == pad).count(), 4);
		assert_eq!(
			tok.decode(&ids, false),
			format!("the `<|image_pad|>` token{ph}and <|image_pad|><|image_pad|> again")
		);
		// a prompt without the token is untouched
		assert_eq!(
			encode_prompt(&tok, &QWEN38, "plain <|im_end|>"),
			tok.encode("plain <|im_end|>")
		);
	}

	#[test]
	fn engine_takes_images() {
		let (mut l, log) = engine_server_with("Red.<|im_end|>", 4096, true);
		l.cache = Cache::new(prefixcache::Config::new(1 << 20, 100.0));
		// 1 x 1 px at 4 tokens: resized to 64 x 64 px, 2 x 2 tokens
		let geom = ImageGeom {
			rules: vision::Rules::Qwen,
			patch: 16,
			merge: 2,
			min_tokens: 4,
			max_tokens: 4,
		};
		assert_eq!(geom.grid(1, 1).unwrap().tokens(), 4);
		l.info.image = Some(geom);
		let (red, blue) = ("UDYKMSAxCjI1NQr/AAA=", "UDYKMSAxCjI1NQoAAP8=");
		let turn = |data: &str| {
			format!(
				r#"{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/x-portable-pixmap","data":"{data}"}}}},{{"type":"text","text":"Which color?"}}]}}"#
			)
		};
		let a = post(
			&l,
			"/v1/messages",
			&format!(
				r#"{{"max_tokens":16,"temperature":0,"messages":[{}]}}"#,
				turn(red)
			),
		);
		assert!(a.contains("\"text\":\"Red.\""), "{a}");
		let pad = l.tok.token_id("<|image_pad|>").unwrap();
		let p1 = l.tok.encode(&Tokenizer::build_prompt(
			&[Turn::User(format!(
				"{}Which color?",
				vision::placeholder(4)
			))],
			&[],
			Tokenizer::ASSISTANT_OPEN_NOTHINK,
		));
		let at = p1.iter().position(|&x| x == pad).unwrap();
		assert_eq!(p1.iter().filter(|&&x| x == pad).count(), 4);
		assert_eq!(log.lock().unwrap().images, vec![(at, 1)]);
		// the next turn of that conversation: restored past the image
		let b = post(
			&l,
			"/v1/messages",
			&format!(
				r#"{{"max_tokens":16,"temperature":0,"messages":[{},{{"role":"assistant","content":"Red."}},{{"role":"user","content":"Sure?"}}]}}"#,
				turn(red)
			),
		);
		assert!(b.contains("\"text\":\"Red.\""), "{b}");
		{
			let g = log.lock().unwrap();
			assert_eq!(g.restores.len(), 1);
			assert_eq!(g.images.len(), 1);
		}
		// the same text around other pixels is another conversation
		let c = post(
			&l,
			"/v1/messages",
			&format!(
				r#"{{"max_tokens":16,"temperature":0,"messages":[{},{{"role":"assistant","content":"Red."}},{{"role":"user","content":"Sure?"}}]}}"#,
				turn(blue)
			),
		);
		assert!(c.contains("\"text\":\"Red.\""), "{c}");
		let g = log.lock().unwrap();
		assert_eq!(g.restores.len(), 1);
		assert_eq!(g.images, vec![(at, 1), (at, 1)]);
		// `/props` says so
		drop(g);
		let mut out = Vec::new();
		handle_request("GET", "/props", b"", Some(&l), &mut out).unwrap();
		assert!(String::from_utf8_lossy(&out).contains("\"vision\":true"));
	}

	/// Answers with `reply` through speculative verify steps of 4: it drafts
	/// the reply itself, with the second draft of every other step wrong and a tree in every third.
	struct SpecScripted {
		reply: Vec<u32>,
		nv: usize,
		/// positions fed (committed), the position whose logits give reply[0]
		pos: usize,
		base: Option<usize>,
		pending: usize,
		verifies: Arc<Mutex<Vec<usize>>>,
	}

	impl SpecScripted {
		fn row(&self, q: usize) -> Vec<f32> {
			let mut v = vec![0.0; self.nv];
			v[self.reply[(q - self.base.unwrap()).min(self.reply.len() - 1)] as usize] = 1.0;
			v
		}
	}

	impl Engine for SpecScripted {
		fn reset(&mut self) -> Result<(), String> {
			(self.pos, self.base, self.pending) = (0, None, 0);
			Ok(())
		}

		fn forward(&mut self, _ids: &[u32]) -> Result<Vec<f32>, String> {
			Err("a drafting engine is driven through verify".into())
		}

		fn feed(&mut self, ids: &[u32]) -> Result<(), String> {
			assert_eq!(self.pending, 0, "feed with a verify step pending");
			self.pos += ids.len();
			Ok(())
		}

		fn spec_k(&self) -> usize {
			4
		}

		fn verify(&mut self, fed: &Fed) -> Result<Rows<'_>, String> {
			assert!(!fed.ids.is_empty() && fed.ids.len() <= 4 && self.pending == 0);
			self.base.get_or_insert(self.pos);
			self.pending = fed.ids.len();
			self.verifies.lock().unwrap().push(fed.ids.len());
			// (by the token's depth in the tree)
			let mut depth = vec![0];
			for &a in fed.after() {
				depth.push(depth[a] + 1);
			}
			let rows: Vec<Vec<f32>> = depth.iter().map(|d| self.row(self.pos + d)).collect();
			Ok(rows.into())
		}

		fn accept(&mut self, path: &[usize], next: Option<u32>) -> Result<Fed, String> {
			assert!(!path.is_empty() && path.iter().all(|&p| p < self.pending));
			self.pending = 0;
			self.pos += path.len();
			let g = self.pos - self.base.unwrap();
			assert_eq!(
				next.map(|t| t == self.reply[g - 1]),
				next.map(|_| true),
				"next is the reply token sampled last"
			);
			let Some(next) = next else {
				return Ok(Fed::default());
			};
			let steps = self.verifies.lock().unwrap().len();
			let d = self.reply[g.min(self.reply.len())..].iter().copied();
			let mut ids: Vec<u32> = std::iter::once(next).chain(d.take(3)).collect();
			if steps.is_multiple_of(3) && ids.len() == 4 {
				// a wrong guess beside the right one, which the third one follows
				return Ok(Fed::tree(vec![next, 0, ids[1], ids[2]], vec![0, 0, 2]));
			}
			if steps.is_multiple_of(2) && ids.len() > 2 {
				ids[2] = 0;
			}
			Ok(Fed::text(ids))
		}
	}

	#[test]
	fn engine_speculative_decoding_matches_the_reply() {
		let tok = byte_tokenizer();
		let reply = tok.encode("Hello speculative world.<|im_end|>");
		let nv = tok.vocab_size();
		let verifies = Arc::new(Mutex::new(Vec::new()));
		let info = EngineInfo {
			name: "spec".into(),
			kind: EngineKind::default(),
			model: "test-model".into(),
			ctx: 4096,
			ctx_train: 4096,
			n_vocab: nv,
			n_embd: 8,
			stop: vec![tok.eos(), tok.token_id("<|endoftext|>").unwrap()],
			tag: "spec".into(),
			image: None,
			chat: chat::Family::Qwen38,
		};
		let eng = SpecScripted {
			reply: reply.clone(),
			nv,
			pos: 0,
			base: None,
			pending: 0,
			verifies: verifies.clone(),
		};
		let l = Loaded::from_engine(Box::new(eng), info, tok);
		let a = post(
			&l,
			"/v1/messages",
			r#"{"max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(a.contains("\"text\":\"Hello speculative world.\""), "{a}");
		assert!(a.contains("\"stop_reason\":\"end_turn\""), "{a}");
		// 24 reply tokens in far fewer verify steps (drafts rejected half the time)
		let v = verifies.lock().unwrap().clone();
		assert!(v.len() < 14 && v[0] == 1, "{v:?}");
		// max_tokens and stop sequences end it mid-step
		let r = post(
			&l,
			"/v1/messages",
			r#"{"max_tokens":7,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(
			r.contains("\"text\":\"Hello s\"") && r.contains("\"stop_reason\":\"max_tokens\""),
			"{r}"
		);
		let r = post(
			&l,
			"/v1/messages",
			r#"{"max_tokens":64,"temperature":0,"stop_sequences":["ive"],"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(
			r.contains("\"text\":\"Hello speculative\"")
				&& r.contains("\"stop_reason\":\"stop_sequence\""),
			"{r}"
		);
	}

	pub(crate) fn post(l: &Loaded, path: &str, body: &str) -> String {
		let mut out: Vec<u8> = Vec::new();
		handle_request("POST", path, body.as_bytes(), Some(l), &mut out).unwrap();
		String::from_utf8_lossy(&out).into_owned()
	}

	#[test]
	fn engine_resets_for_every_request() {
		let (l, log) = engine_server("Paris.<|im_end|>", 4096);
		let req = r#"{"max_tokens":32,"temperature":0,"messages":[{"role":"user","content":"Capital of France?"}]}"#;
		let a = post(&l, "/v1/messages", req);
		let b = post(&l, "/v1/messages", req);
		assert!(a.contains("\"text\":\"Paris.\""), "{a}");
		assert!(a.contains("\"stop_reason\":\"end_turn\""), "{a}");
		assert!(b.contains("\"text\":\"Paris.\""), "{b}");
		let g = log.lock().unwrap();
		assert_eq!(g.resets, 2);
		// Each request: the whole prompt in one call, then one call per
		// generated token but the last (`P`, `a`, ..., `.`: 6 tokens, EOS ends).
		let n = l.tok.encode(&Tokenizer::build_prompt(
			&[Turn::User("Capital of France?".into())],
			&[],
			Tokenizer::ASSISTANT_OPEN_NOTHINK,
		));
		assert_eq!(
			g.calls,
			[vec![n.len()], vec![1; 6], vec![n.len()], vec![1; 6]].concat()
		);
		assert!(a.contains(&format!("\"input_tokens\":{}", n.len())), "{a}");
	}

	#[test]
	fn engine_streams_and_stops() {
		let (l, log) = engine_server("Hello world<|endoftext|>", 4096);
		let req = r#"{"max_tokens":32,"temperature":0,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
		let s = post(&l, "/v1/messages", req);
		assert!(s.contains("event: message_start"), "{s}");
		assert!(s.contains("\"text_delta\",\"text\":\"H\""), "{s}");
		// The first delta goes out at once, the rest within 500 ms in one.
		assert!(s.contains("\"text_delta\",\"text\":\"ello world\""), "{s}");
		assert!(s.contains("\"stop_reason\":\"end_turn\""), "{s}");
		assert!(s.contains("event: message_stop"), "{s}");
		// A stop sequence ends it early; `max_tokens` too, without feeding
		// the last token.
		let r = post(
			&l,
			"/v1/messages",
			r#"{"max_tokens":32,"temperature":0,"stop_sequences":["lo"],"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(
			r.contains("\"text\":\"Hello\"") && r.contains("\"stop_reason\":\"stop_sequence\""),
			"{r}"
		);
		let r = post(
			&l,
			"/v1/messages",
			r#"{"max_tokens":3,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(
			r.contains("\"text\":\"Hel\"") && r.contains("\"stop_reason\":\"max_tokens\""),
			"{r}"
		);
		let n = l
			.tok
			.encode(&Tokenizer::build_prompt(
				&[Turn::User("hi".into())],
				&[],
				Tokenizer::ASSISTANT_OPEN_NOTHINK,
			))
			.len();
		assert_eq!(log.lock().unwrap().fed, n + 2);
		// OpenAI, streamed.
		let o = post(
			&l,
			"/v1/chat/completions",
			r#"{"stream":true,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
		);
		assert!(
			o.contains("\"finish_reason\":\"stop\"") && o.contains("data: [DONE]"),
			"{o}"
		);
	}

	#[test]
	fn engine_tool_call_and_refusals() {
		let call = "<tool_call>\n<function=Bash>\n<parameter=command>\nls /tmp\n</parameter>\n</function>\n</tool_call><|im_end|>";
		let (l, _) = engine_server(call, 4096);
		let req = r#"{"max_tokens":200,"temperature":0,"tools":[{"name":"Bash","description":"run","input_schema":{"type":"object","properties":{"command":{"type":"string"}}}}],"messages":[{"role":"user","content":"list /tmp"}]}"#;
		let r = post(&l, "/v1/messages", req);
		assert!(
			r.contains("\"type\":\"tool_use\"") && r.contains("\"name\":\"Bash\""),
			"{r}"
		);
		assert!(
			r.contains("\"command\":\"ls /tmp\"") && r.contains("\"stop_reason\":\"tool_use\""),
			"{r}"
		);
		// No vision tower: an image block is a 400.
		let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
		let img = format!(
			r#"{{"max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{png}"}}}}]}}]}}"#
		);
		let r = post(&l, "/v1/messages", &img);
		assert!(
			r.starts_with("HTTP/1.1 400") && r.contains("no vision tower"),
			"{r}"
		);
		// A prompt that does not fit the context is a 400 before the engine runs,
		// worded as clients detect a context overflow (Anthropic's message,
		// OpenAI's code) on both APIs.
		let (small, log) = engine_server("x", 8);
		let r = post(
			&small,
			"/v1/messages",
			r#"{"max_tokens":8,"messages":[{"role":"user","content":"a long enough prompt"}]}"#,
		);
		assert!(r.starts_with("HTTP/1.1 400"), "{r}");
		assert!(r.contains("\"message\":\"prompt is too long: "), "{r}");
		assert!(r.contains(" tokens > 7 maximum (--ctx 8)\""), "{r}");
		assert!(r.contains("\"code\":\"context_length_exceeded\""), "{r}");
		let r = post(
			&small,
			"/v1/chat/completions",
			r#"{"max_tokens":8,"messages":[{"role":"user","content":"a long enough prompt"}]}"#,
		);
		assert!(
			r.starts_with("HTTP/1.1 400") && r.contains("prompt is too long: "),
			"{r}"
		);
		assert!(r.contains("\"code\":\"context_length_exceeded\""), "{r}");
		assert_eq!(log.lock().unwrap().resets, 0);
		// `/props` and the model `meta` come from the engine's info.
		let mut out = Vec::new();
		handle_request("GET", "/props", b"", Some(&small), &mut out).unwrap();
		assert!(String::from_utf8_lossy(&out).contains("\"n_ctx\":8"));
	}

	#[test]
	fn opencode_well_known() {
		let (l, _) = engine_server("x", 4096);
		let mut out = Vec::new();
		let host = [("host".to_string(), "127.0.0.1:8080".to_string())];
		handle_request_h(
			"GET",
			"/.well-known/opencode",
			&host,
			None,
			b"",
			Route {
				loaded: Some(&l),
				images: None,
				music: None,
				ocr: None,
				asr: None,
			},
			&mut out,
		)
		.unwrap();
		let r = String::from_utf8_lossy(&out).into_owned();
		assert!(r.starts_with("HTTP/1.1 200"), "{r}");
		let body = Json::parse(r.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
		let auth = body.get("auth").unwrap();
		assert_eq!(
			auth.get("env").and_then(|v| v.as_str()),
			Some("QWEN_RS_API_KEY")
		);
		let p = body
			.get("config")
			.and_then(|c| c.get("provider"))
			.and_then(|p| p.get("qwen-rs"))
			.unwrap();
		assert_eq!(
			p.get("npm").and_then(|v| v.as_str()),
			Some("@ai-sdk/anthropic")
		);
		let o = p.get("options").unwrap();
		assert_eq!(
			o.get("baseURL").and_then(|v| v.as_str()),
			Some("http://127.0.0.1:8080/v1")
		);
		assert_eq!(
			o.get("apiKey").and_then(|v| v.as_str()),
			Some("{env:QWEN_RS_API_KEY}")
		);
		let m = p.get("models").and_then(|m| m.get(l.model_id())).unwrap();
		assert!(
			m.to_string().contains("\"context\":4096"),
			"{}",
			m.to_string()
		);
		assert!(
			m.to_string().contains("\"attachment\":false"),
			"{}",
			m.to_string()
		);
		let v = m.get("variants").unwrap();
		assert_eq!(
			v.get("xhigh")
				.and_then(|x| x.get("effort"))
				.and_then(|e| e.as_str()),
			Some("max")
		);
		assert!(body.get("config").unwrap().get("mcp").is_none());
	}

	/// With keys set the configuration takes the key from the user's
	/// variable, which the login's credential must not replace.
	#[test]
	fn opencode_well_known_with_keys() {
		let (mut l, _) = engine_server("x", 4096);
		let doc = |l: &Loaded| {
			let d = opencode::well_known_json(l, "h:1", [true, false, false, false]);
			assert!(!d.contains("secret"), "{d}");
			Json::parse(d.as_bytes()).unwrap()
		};
		let at = |j: &Json, path: &[&str]| {
			let v = path.iter().try_fold(j, |j, k| j.get(k));
			v.and_then(|v| v.as_str()).map(str::to_string)
		};
		let env = ["auth", "env"];
		let key = ["config", "provider", "qwen-rs", "options", "apiKey"];
		let mcp = ["config", "mcp", "qwen-image", "headers", "Authorization"];
		let open = doc(&l);
		assert_eq!(at(&open, &env).as_deref(), Some("QWEN_RS_API_KEY"));
		assert_eq!(at(&open, &mcp), None);
		let mut cfg = ServerConfig::default();
		cfg.api_keys.add("secret").unwrap();
		l.cfg = Arc::new(cfg);
		let keyed = doc(&l);
		assert_eq!(at(&keyed, &env).as_deref(), Some("QWEN_RS_LOGIN"));
		assert_eq!(at(&keyed, &key).as_deref(), Some("{env:QWEN_RS_API_KEY}"));
		assert_eq!(
			at(&keyed, &mcp).as_deref(),
			Some("Bearer {env:QWEN_RS_API_KEY}")
		);
	}

	#[test]
	fn opencode_well_known_without_host() {
		let (l, _) = engine_server("x", 4096);
		let mut out = Vec::new();
		let local = "[::1]:9123".parse().ok();
		handle_request_h(
			"GET",
			"/.well-known/opencode",
			&[],
			local,
			b"",
			Route {
				loaded: Some(&l),
				images: None,
				music: None,
				ocr: None,
				asr: None,
			},
			&mut out,
		)
		.unwrap();
		let r = String::from_utf8_lossy(&out).into_owned();
		let body = Json::parse(r.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
		let url = body
			.get("config")
			.and_then(|c| c.get("provider"))
			.and_then(|p| p.get("qwen-rs"))
			.and_then(|p| p.get("options"))
			.and_then(|o| o.get("baseURL"))
			.and_then(|v| v.as_str())
			.map(str::to_string);
		assert_eq!(url.as_deref(), Some("http://[::1]:9123/v1"));
	}
}
