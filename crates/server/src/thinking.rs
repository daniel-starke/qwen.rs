//! A Qwen3.8 request's thinking switches on top of the server's default
//! (Qwen4's: `chatfmt.rs`).

use crate::*;

/// The thinking one request asks for.
pub(crate) struct ThinkReq {
	pub think: Thinking,
	/// `thinking.budget_tokens`: reasoning tokens after which the server
	/// closes the think block for the model.
	pub budget: Option<usize>,
}

/// The thinking switches of a Qwen3.8 request (Messages shape; `openai.rs`
/// translates into it), on top of the server default `def`
/// ([`ServerConfig::default_thinking`]).
///
/// Thinking is OFF by default, which is what this model's own template does
/// for `enable_thinking: false`. The reason is `max_tokens`: reasoning counts
/// against it, so with thinking on a caller who asks for 40 tokens spends all
/// 40 inside the think block and receives an empty message - measured, not
/// hypothesized. It also costs ~40 % more tokens per tool call (43 against
/// 27), which at this machine's decode rate is seconds per turn. (An earlier
/// revision defaulted this ON and blamed non-thinking mode for garbled tool
/// calls. That was wrong: the garbling was a hardcoded repetition penalty.)
///
/// * `thinking: {"type": "enabled" | "adaptive" | "disabled"}`, with
///   `budget_tokens` (enabled) enforced as a cap on the reasoning.
/// * The effort: `output_config.effort` (Anthropic: `low`, `medium`, `high`
///   / `xhigh` / `max` = the template's `xhigh`), or `reasoning_effort`
///   (top level or in `chat_template_kwargs`, the template's names). Only
///   with thinking on, as in the template; the template's default is
///   `xhigh`. An unknown level is an error, as in the template.
/// * `preserve_thinking` (top level or in `chat_template_kwargs`): replay
///   the reasoning of turns before the last user message (default on).
pub(crate) fn thinking_from_request(req: &Json, def: Thinking) -> Result<ThinkReq, String> {
	let kw = req.get("chat_template_kwargs");
	let t = req.get("thinking");
	let enabled = match t.and_then(|t| t.get("type")).and_then(|v| v.as_str()) {
		Some("enabled" | "adaptive") => true,
		Some("disabled") => false,
		Some(o) => return Err(format!("unknown thinking type {o:?}")),
		None => def.enabled(),
	};
	let level = req
		.get("output_config")
		.and_then(|o| o.get("effort"))
		.or_else(|| req.get("reasoning_effort"))
		.or_else(|| kw.and_then(|k| k.get("reasoning_effort")))
		.and_then(|v| v.as_str());
	let effort = match level {
		Some(l) => QWEN38.request_level(l).flatten().ok_or_else(|| {
			format!(
				"unexpected reasoning effort {l:?}: supported are {}",
				QWEN38.request_help
			)
		})?,
		None => def.effort.unwrap_or(QWEN38.default_effort),
	};
	Ok(ThinkReq {
		think: Thinking {
			effort: enabled.then_some(effort),
			preserve: preserve_thinking(req, def.preserve),
		},
		budget: thinking_budget(req),
	})
}

/// `preserve_thinking` (top level or in `chat_template_kwargs`), else the
/// server's default `def`.
pub(crate) fn preserve_thinking(req: &Json, def: bool) -> bool {
	req.get("preserve_thinking")
		.or_else(|| {
			req.get("chat_template_kwargs")
				.and_then(|k| k.get("preserve_thinking"))
		})
		.and_then(|v| v.as_bool())
		.unwrap_or(def)
}

/// `thinking.budget_tokens`.
pub(crate) fn thinking_budget(req: &Json) -> Option<usize> {
	req.get("thinking")
		.and_then(|t| t.get("budget_tokens"))
		.and_then(|v| v.as_f64())
		.map(|n| n.max(0.0) as usize)
}
