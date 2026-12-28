//! What the server is started with: [`ServerConfig`], the `--client-ignore`
//! rules, the prefix cache's settings.

use crate::*;

/// One `--client-ignore` rule: requests whose `User-Agent` starts with
/// `prefix` (`*`: every client) lose these top-level fields.
#[derive(Clone, Debug, PartialEq)]
pub struct ClientIgnore {
	pub prefix: String,
	pub fields: Vec<String>,
}

impl ClientIgnore {
	/// `PREFIX=FIELD[,FIELD...]`.
	pub fn parse(spec: &str) -> Result<ClientIgnore, String> {
		let (p, f) = spec.split_once('=').ok_or_else(|| {
			format!("--client-ignore wants PREFIX=FIELD[,FIELD...], got {spec:?}")
		})?;
		let fields: Vec<String> = f
			.split(',')
			.map(|s| s.trim().to_string())
			.filter(|s| !s.is_empty())
			.collect();
		if p.is_empty() || fields.is_empty() {
			return Err(format!(
				"--client-ignore wants PREFIX=FIELD[,FIELD...], got {spec:?}"
			));
		}
		Ok(ClientIgnore {
			prefix: p.to_string(),
			fields,
		})
	}

	/// The default rules: every client's `temperature` is dropped, so the
	/// profile's for the request's mode and depth applies. Clients send their
	/// own fixed value whatever the mode: Zed's agent `temperature: 1.0` on
	/// every request, which overrode the model card's 0.7 for non-thinking
	/// requests.
	pub fn defaults() -> Vec<ClientIgnore> {
		vec![ClientIgnore {
			prefix: "*".into(),
			fields: vec!["temperature".into()],
		}]
	}
}

/// `--stream-ms`: the least time between two streamed deltas of a reply.
pub const DEFAULT_STREAM_MS: u64 = 500;

/// What `qcli --serve` configures, fixed for the server's life: built
/// before [`serve_engine`] / [`serve_images`] and passed to them.
#[derive(Clone, Debug)]
pub struct ServerConfig {
	/// The profile requests take their defaults from (`profile.rs`).
	pub profile: profile::Profile,
	/// `--api-key`: a request needs one of them (empty: none needed).
	pub api_keys: ApiKeys,
	/// `--client-ignore`: fields dropped from requests ([`ClientIgnore::defaults`];
	/// empty: none).
	pub client_ignore: Vec<ClientIgnore>,
	/// `--stream-ms`: streamed text and reasoning go out in chunks at most
	/// once per this many milliseconds (`0`: one delta per token).
	pub stream_ms: u64,
	/// `--think LEVEL` / `--no-preserve-thinking`: the thinking of requests
	/// that do not say. `None` (not given): off and preserving on the
	/// Messages API, on in the llama-server dialect (`openai.rs`), as
	/// llama-server does.
	pub thinking: Option<Thinking>,
	/// `--record-requests DIR` (an existing directory): every generation
	/// request is written there as it arrives (before `client_ignore`), one
	/// file per request (`examples/replay.rs` posts them again).
	pub record_dir: Option<std::path::PathBuf>,
	/// `--image-model` and its options: the image routes.
	pub images: Option<images::ImageCfg>,
	/// `--music-model`: the MCP tool for music.
	pub music: Option<music::MusicCfg>,
	/// `--ocr-model`: the MCP tool that reads images.
	pub ocr: Option<ocr::OcrCfg>,
	/// `--asr-model`: the MCP tool and the route that write down speech.
	pub asr: Option<asr::AsrCfg>,
	/// `--tune-profile`: [`serve_engine`] runs the tuner instead of listening.
	pub tune: Option<TuneOpts>,
}

impl Default for ServerConfig {
	fn default() -> ServerConfig {
		ServerConfig {
			profile: profile::Profile::default(),
			api_keys: ApiKeys::default(),
			client_ignore: ClientIgnore::defaults(),
			stream_ms: DEFAULT_STREAM_MS,
			thinking: None,
			record_dir: None,
			images: None,
			music: None,
			ocr: None,
			asr: None,
			tune: None,
		}
	}
}

impl ServerConfig {
	/// The thinking of a request that does not say ([`ServerConfig::thinking`]).
	pub fn default_thinking(&self) -> Thinking {
		self.thinking.unwrap_or(Thinking::OFF)
	}

	pub(crate) fn stream_interval(&self) -> std::time::Duration {
		std::time::Duration::from_millis(self.stream_ms)
	}
}

/// The prefix cache's settings (`--prompt-cache-*`).
#[derive(Clone, Debug, Default)]
pub struct CacheOpts {
	/// RAM budget in MB; 0 disables the cache.
	pub mb: usize,
	/// `--prompt-cache-dir`: the disk tier (shared prefixes persist).
	pub dir: Option<String>,
	/// Its budget in MB (default: `mb`).
	pub disk_mb: Option<usize>,
	/// `--prompt-cache-spill`: states evicted from RAM go to disk too.
	pub spill: bool,
}

impl CacheOpts {
	/// The cache for a backend prefilling about `tok_s` tokens per second
	/// (the cost model's prior), its disk tier on `self.dir` for the model
	/// `tag`.
	pub fn build(&self, tok_s: f64, tag: &str) -> Cache {
		let c = Cache::new(prefixcache::Config::new(self.mb << 20, tok_s));
		let Some(dir) = &self.dir else { return c };
		let mut d = prefixcache::DiskCfg::new(
			std::path::Path::new(dir),
			tag.to_string(),
			(self.disk_mb.unwrap_or(self.mb) as u64) << 20,
		);
		d.spill = self.spill;
		match Cache::new(prefixcache::Config::new(self.mb << 20, tok_s)).with_disk(d) {
			Ok(c) => {
				eprintln!(
					"prompt cache dir: {dir}{} ({})",
					if self.spill {
						", spilling evicted states"
					} else {
						""
					},
					c.summary()
				);
				c
			}
			Err(e) => {
				eprintln!("prompt cache dir: {dir}: {e}; not persisting");
				c
			}
		}
	}
}
