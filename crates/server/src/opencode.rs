//! `GET /.well-known/opencode`: the server's own OpenCode configuration.
//!
//! `opencode auth login URL` reads this document, runs `auth.command` and keeps
//! what it prints as the credential for `URL`. On every start OpenCode then
//! reads the document again and merges its `config` into the user's global
//! configuration, with the credential in the environment variable `auth.env`.
//! So the provider entry follows the loaded model: its id, the context of
//! `--ctx`, vision, the model's thinking efforts, and the image tools when an
//! image model is served.
//!
//! The document is read without credentials, and `auth.command` runs without
//! input, so neither can hand over a key of `--api-key`: with keys set, the
//! configuration refers to the client's own [`KEY_ENV`] instead.

use tokenizer::Effort;

use crate::{jstr, Loaded};

/// The environment variable the configuration takes the key from. Without
/// `--api-key` OpenCode puts the login's credential there: the server checks no
/// key, but the Anthropic package needs one to send a request. With it, the
/// user sets the variable.
const KEY_ENV: &str = "QWEN_RS_API_KEY";

/// Where the login's credential goes with `--api-key`: it would hide the user's
/// [`KEY_ENV`] there.
const LOGIN_ENV: &str = "QWEN_RS_LOGIN";

/// Output tokens OpenCode may ask for, at most the context.
const MAX_OUTPUT: usize = 32768;

/// The document for a client that reached the server at `host` (the request's
/// `Host` header); `media`: whether the image tools, those for music, the one that reads images and the one
/// that writes down speech are served.
pub fn well_known_json(loaded: &Loaded, host: &str, media: [bool; 4]) -> String {
	let base = format!("http://{host}");
	let id = loaded.model_id();
	let ctx = loaded.ctx();
	let vision = loaded.info.image.is_some();
	// One variant per level of the model, named as the model names it, with
	// Anthropic's effort name, which OpenCode's Anthropic package passes on as
	// `output_config.effort` (`max` for `xhigh`), and a budget that grows with
	// the level.
	let levels = loaded.format().levels;
	let variants = levels
		.iter()
		.enumerate()
		.map(|(i, &level)| {
			let budget = match i {
				0 => 4096,
				_ => 32768usize >> (levels.len() - 1 - i),
			};
			let name = level.name();
			let effort = if level == Effort::Xhigh { "max" } else { name };
			let budget = budget.min(ctx / 2);
			format!(
				"{n}:{{\"thinking\":{{\"type\":\"enabled\",\"budgetTokens\":{budget}}},\"effort\":{e}}}",
				n = jstr(name),
				e = jstr(effort)
			)
		})
		.collect::<Vec<_>>()
		.join(",");
	let input = if vision {
		"[\"text\",\"image\"]"
	} else {
		"[\"text\"]"
	};
	let model = format!(
		"{{\"name\":{name},\"tool_call\":true,\"reasoning\":true,\"attachment\":{vision},\"modalities\":{{\"input\":{input},\"output\":[\"text\"]}},\"limit\":{{\"context\":{ctx},\"output\":{out}}},\"variants\":{{{variants}}}}}",
		name = jstr(&format!("{id} (qwen.rs)")),
		out = MAX_OUTPUT.min(ctx),
	);
	let provider = format!(
		"\"qwen-rs\":{{\"npm\":\"@ai-sdk/anthropic\",\"name\":\"qwen.rs\",\"options\":{{\"baseURL\":{url},\"apiKey\":\"{{env:{KEY_ENV}}}\"}},\"models\":{{{id}:{model}}}}}",
		url = jstr(&format!("{base}/v1")),
		id = jstr(id),
	);
	let name = match media {
		[true, ..] => "qwen-image",
		[_, true, ..] => "ace-music",
		[.., true, _] => "glm-ocr",
		[.., true] => "cohere-transcribe",
		_ => "",
	};
	let keys = !loaded.cfg.api_keys.is_empty();
	let auth_env = if keys { LOGIN_ENV } else { KEY_ENV };
	let mcp = if name.is_empty() {
		String::new()
	} else {
		format!(
			",\"mcp\":{{\"{name}\":{{\"type\":\"remote\",\"url\":{}{}}}}}",
			jstr(&format!("{base}/mcp")),
			if keys {
				format!(",\"headers\":{{\"Authorization\":\"Bearer {{env:{KEY_ENV}}}\"}}")
			} else {
				String::new()
			}
		)
	};
	// `auth.command` runs on the client and only has to print something: the
	// credential is not checked. `opencode --version` exists wherever OpenCode
	// runs, unlike a shell's `echo`.
	format!(
		"{{\"auth\":{{\"command\":[\"opencode\",\"--version\"],\"env\":\"{auth_env}\"}},\"config\":{{\"provider\":{{{provider}}}{mcp}}}}}"
	)
}
