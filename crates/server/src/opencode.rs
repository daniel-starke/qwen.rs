//! `GET /.well-known/opencode`: the server's own OpenCode configuration.
//!
//! `opencode auth login URL` reads this document, runs `auth.command` and keeps
//! what it prints as the credential for `URL`. On every start OpenCode then
//! reads the document again and merges its `config` into the user's global
//! configuration, with the credential in the environment variable `auth.env`.
//! So the provider entry follows the loaded model: its id, the context of
//! `--ctx`, vision, the model's thinking efforts, and the image tools when an
//! image model is served.

use tokenizer::Effort;

use crate::{jstr, Loaded};

/// The environment variable OpenCode puts the credential in. The server checks
/// no key; the Anthropic package needs one to send a request.
const KEY_ENV: &str = "QWEN_RS_API_KEY";

/// Output tokens OpenCode may ask for, at most the context.
const MAX_OUTPUT: usize = 32768;

/// The document for a client that reached the server at `host` (the request's
/// `Host` header), with `images` when the image tools are served.
pub fn well_known_json(loaded: &Loaded, host: &str, images: bool) -> String {
	let base = format!("http://{host}");
	let id = loaded.model_id();
	let ctx = loaded.ctx();
	let vision = loaded.info.image.is_some();
	// One variant per level of the model, named as the model names it, with
	// Anthropic's effort name, which OpenCode's Anthropic package passes on as
	// `output_config.effort` (`max` for `xhigh`), and a budget that grows with
	// the level.
	let variants = loaded
		.format()
		.levels
		.iter()
		.zip([4096usize, 16384, 32768])
		.map(|(&level, budget)| {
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
	let mcp = if images {
		format!(
			",\"mcp\":{{\"qwen-image\":{{\"type\":\"remote\",\"url\":{}}}}}",
			jstr(&format!("{base}/mcp"))
		)
	} else {
		String::new()
	};
	// `auth.command` runs on the client and only has to print something: the
	// credential is not checked. `opencode --version` exists wherever OpenCode
	// runs, unlike a shell's `echo`.
	format!(
		"{{\"auth\":{{\"command\":[\"opencode\",\"--version\"],\"env\":\"{KEY_ENV}\"}},\"config\":{{\"provider\":{{{provider}}}{mcp}}}}}"
	)
}
