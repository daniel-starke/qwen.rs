//! `qcli`: the qwen.rs front-end binary.
//!
//! The model path picks what runs: a chat model's `model.card` (`chatcmd`),
//! an image model's `image.card` (`imagecmd`, `server::images`), or a BF16
//! checkpoint for `--card-build`. Argument parsing is handled by the custom
//! `getopt` module.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::process::exit;
use std::rc::Rc;

/// Large prefill buffers are recycled instead of re-faulted per layer; see
/// `quant::alloc`.
#[global_allocator]
static ALLOC: quant::alloc::RecyclingAlloc = quant::alloc::RecyclingAlloc::new();

mod asrcmd;
mod awake;
mod cardbuildcmd;
// only the card engines read it (`--features vulkan`)
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
mod chat;
mod chatcmd;
#[cfg(feature = "vulkan")]
mod engchat;
mod getopt;
mod imagecmd;
mod mcpstdio;
mod musiccmd;
mod ocrcmd;
mod tst;

use chat::GenOptions;
use getopt::{Arg, Command, Config, Error, Parser};
use tokenizer::Thinking;

/// A model path that is no chat model of ours.
/// Why `path` is no chat model's file.
fn not_a_model(path: &str) -> Box<dyn std::error::Error> {
	match cardbuild::cardfile::kind(path) {
		Err(e) => {
			format!("{e} (a chat model is a model.card of --card-build or Loyal-6GB's GGUF)").into()
		}
		Ok(_) => format!("{path}: not a chat model (a model.card of --card-build)").into(),
	}
}

/// Modes selected by the command-line flags.
enum Mode {
	None,
	Generate,
	Interactive,
	Tokenize,
	Serve,
	TuneProfile,
}

/// Argument source that lets us re-inject a token that was consumed as an
/// optional value but is actually a following flag (e.g. `--generate --temp`).
struct InjectIter {
	queue: Rc<RefCell<VecDeque<String>>>,
	inner: std::vec::IntoIter<String>,
}

impl Iterator for InjectIter {
	type Item = String;

	fn next(&mut self) -> Option<String> {
		if let Some(s) = self.queue.borrow_mut().pop_front() {
			return Some(s);
		}
		self.inner.next()
	}
}

fn main() {
	quant::ltime::start();
	// (this program started by itself, to draw the pages of PDFs)
	if std::env::args_os().nth(1).is_some_and(|a| a == pdf::WORKER) {
		exit(pdf::worker());
	}
	let args: Vec<String> = std::env::args().collect();
	if args.len() < 2 {
		eprintln!(
			"usage: {0} --version
       {0} <model.card> [--generate [<prompt>] | --interactive | --tokenize <text> | --serve [PORT]]  (a --card-build output)\n\
             \n\
             generation : [--chat] [--system <text>] [--think off|low|medium|high|xhigh]  (high: Qwen4, Muse-Glimmer) [--no-preserve-thinking] [--progress] [--no-keep-awake] [--max-new N --temp T --top-k K --top-p P --min-p P --presence-penalty X --rep R --seed S --ctx N]\n\
             profile    : [--profile FILE]  (sampling and decode knobs per thinking mode and depth; else QWEN_PROFILE, else <model>.profile beside the model, else built in)\n\
             drafts     : [--dflash FILE]  (a GGUF's DFlash2 drafter; else dflash.safetensors beside the GGUF, if there is one)\n\
             vision     : [--image <png|jpg|bmp|ppm>]... [--image-max-tokens N]  (with `vision = FILE` in model.card)\n\
             profiles   : {0} <model.card> --tune-profile OUT [--ctx N] [--tune-depths D,D,..] [--tune-tokens N] [--tune-rounds N]\n             \
             [--tune-modes think,nothink] [--tune-corpus DIR] [--tune-quick]  (measure this machine's decode knobs per mode and depth, write a profile)\n\
             server     : --serve [PORT] [--host H --ctx N] [--api-key KEY]...  (requests need one of the keys) [--prompt-cache-mb N] [--prompt-cache-dir DIR [--prompt-cache-disk-mb N] [--prompt-cache-spill]] [--client-ignore PREFIX=FIELD[,FIELD...]|off]...  (drop request fields of clients whose User-Agent starts with PREFIX, * = all; default *=temperature) [--stream-ms N]  (streamed text at most once per N ms, default 500, 0 = per token) [--record-requests DIR]  (save each POST, for `examples/replay.rs`)\n\
             image      : {0} <image.card> --txt2img PROMPT -o FILE.png [--image FILE]... [--resolution N] [--size WxH] [--seed N] [--steps N] [--noise FILE.f32] [--progress]
             image server: any --serve above, or {0} <image.card> --serve [PORT] (images only), with [--image-model image.card] [--image-out-dir DIR]... [--image-idle SECS]  (MCP at /mcp, /v1/images/*)
             music server: any --serve above, or {0} <music.card> --serve [PORT] (music only), with [--music-model music.card] [--image-out-dir DIR]...  (MCP at /mcp)
             music      : {0} <music.card> --txt2music DESCRIPTION -o FILE.flac|.wav|.abc|.mid [--lyrics FILE|TEXT] [--duration S] [--bpm N] [--key K] [--metre N] [--language CODE] [--score FILE.abc | --no-score] [--midi]  (melodies, chords, bass and drums as FILE.mid too) [--print-text]  (plan, score and the transformer's texts on stdout) [--seed N] [--steps N] [--noise-filter off|balanced|strong] [--progress]
                          {0} <music.card> --retake FILE.song --from S -o FILE.flac|.wav [--duration S] [--midi] [--print-text] [--seed N] [--steps N] [--noise-filter off|balanced|strong] [--progress]  (the model is ACE Music v1 Flash, acemusic.ai)
                          {0} <music.card> --score FILE.abc -o FILE.mid [--bpm N]  (a score as a MIDI file, without the model)
             ocr        : {0} <GLM-OCR checkpoint dir> --ocr IMAGE|PDF... [--pages 5-9,12] [--layout-model PP-DocLayoutV3 checkpoint dir] [--task page|text|table|formula | --fields FILE.json|JSON | --prompt TEXT] [-o FILE] [--page-numbers] [--first-page N] [--image-max-tokens N] [--max-new N] [--progress]  (what images and PDFs say, pages in Markdown with --layout-model)
             ocr server : any --serve above, or {0} <GLM-OCR checkpoint dir> --serve [PORT] (OCR only), with [--ocr-model GLM-OCR checkpoint dir] [--layout-model PP-DocLayoutV3 checkpoint dir] [--image-out-dir DIR]...  (MCP at /mcp)
             speech     : {0} <Cohere Transcribe 2 checkpoint dir> --transcribe AUDIO.wav|.flac|DIR...  (others and videos by ffmpeg, beside {0} or in PATH) [--language CODE|auto] [--clean]  (without fillers and repeated words) [--format text|srt|vtt|json] [--align TEXT.txt]  (when each word of a known text is said) [-o FILE|DIR] [--progress]
             speech server: any --serve above, or {0} <Cohere Transcribe 2 checkpoint dir> --serve [PORT] (speech only), with [--asr-model Cohere Transcribe 2 checkpoint dir] [--image-out-dir DIR]...  (MCP at /mcp, /v1/audio/transcriptions)
             mcp stdio  : {0} --mcp-stdio [URL] [--api-key KEY]  (stdio <-> URL/mcp bridge for clients that only start commands; default http://127.0.0.1:8080)
             card build : {0} <bf16-checkpoint-dir> --card-build OUT  (the model's files for the discrete GPU: OUT/model.card, image.card or music.card)
                          chat models: [--card-steps STEP,..] [--card-no-gpu] [--card-drafter DFLASH2_DIR]  (steps by arch: {1}; a drafter for {2})
                          image models: [--card-parts {3}]",
			args.first().map(|s| s.as_str()).unwrap_or("qwen-rs"),
			cardbuild::FAMILIES
				.iter()
				.map(|f| format!("{} {}", f.arch, f.steps.join(",")))
				.collect::<Vec<_>>()
				.join("; "),
			cardbuild::FAMILIES
				.iter()
				.filter(|f| f.drafter)
				.map(|f| f.arch)
				.collect::<Vec<_>>()
				.join(", "),
			imagegen::PARTS.join(","),
		);
		exit(2);
	}
	if args[1] == "--version" || args[1] == "-V" {
		println!("qwen.rs {}", env!("CARGO_PKG_VERSION"));
		return;
	}
	if args[1] == "--mcp-stdio" {
		exit(mcpstdio::main(&args[2..]));
	}
	let path = args[1].clone();
	if let Some(i) = args.iter().position(|a| a == "--card-build") {
		if cardbuild::st::Checkpoint::is_checkpoint(std::path::Path::new(&path)) {
			exit(cardbuildcmd::main(&path, &args[2..]));
		}
		if musicgen::is_checkpoint(std::path::Path::new(&path)) {
			exit(musiccmd::card_build(&path, args.get(i + 1)));
		}
		let p = args.iter().position(|a| a == "--card-parts");
		let parts = p.and_then(|p| args.get(p + 1));
		exit(imagecmd::card_build(
			&path,
			args.get(i + 1),
			&parts.map_or(imagegen::PARTS.join(","), |p| p.clone()),
		));
	}
	if args.iter().any(|a| a == "--txt2img") {
		exit(imagecmd::main(&path, &args[2..]));
	}
	if args.iter().any(|a| a == "--ocr") {
		exit(ocrcmd::main(&path, &args[2..]));
	}
	if args.iter().any(|a| a == "--transcribe") {
		exit(asrcmd::main(&path, &args[2..]));
	}
	let music = ["--txt2music", "--retake", "--score"];
	if args.iter().any(|a| music.contains(&a.as_str())) {
		exit(musiccmd::main(&path, &args[2..]));
	}

	let opts = vec![
		Config::new_long("generate", Arg::Optional),
		Config::new_long("tokenize", Arg::Required),
		Config::new_long("serve", Arg::Optional),
		Config::new_long("host", Arg::Required),
		Config::new_long("api-key", Arg::Required),
		Config::new_long("chat", Arg::None),
		Config::new_long("progress", Arg::None),
		Config::new_long("no-keep-awake", Arg::None),
		Config::new_long("interactive", Arg::None),
		Config::new_long("system", Arg::Required),
		Config::new_long("think", Arg::Required),
		Config::new_long("no-preserve-thinking", Arg::None),
		Config::new_long("client-ignore", Arg::Required),
		Config::new_long("stream-ms", Arg::Required),
		Config::new_long("record-requests", Arg::Required),
		Config::new_long("image", Arg::Required),
		Config::new_long("image-max-tokens", Arg::Required),
		Config::new_long("max-new", Arg::Required),
		Config::new_long("temp", Arg::Required),
		Config::new_long("top-k", Arg::Required),
		Config::new_long("top-p", Arg::Required),
		Config::new_long("rep", Arg::Required),
		Config::new_long("seed", Arg::Required),
		Config::new_long("ctx", Arg::Required),
		Config::new_long("prompt-cache-mb", Arg::Required),
		Config::new_long("prompt-cache-dir", Arg::Required),
		Config::new_long("prompt-cache-disk-mb", Arg::Required),
		Config::new_long("prompt-cache-spill", Arg::None),
		Config::new_long("tune-rounds", Arg::Required),
		Config::new_long("tune-profile", Arg::Required),
		Config::new_long("tune-depths", Arg::Required),
		Config::new_long("tune-tokens", Arg::Required),
		Config::new_long("tune-modes", Arg::Required),
		Config::new_long("tune-corpus", Arg::Required),
		Config::new_long("tune-quick", Arg::None),
		Config::new_long("profile", Arg::Required),
		Config::new_long("dflash", Arg::Required),
		Config::new_long("min-p", Arg::Required),
		Config::new_long("presence-penalty", Arg::Required),
		Config::new_long("image-model", Arg::Required),
		Config::new_long("music-model", Arg::Required),
		Config::new_long("ocr-model", Arg::Required),
		Config::new_long("asr-model", Arg::Required),
		Config::new_long("layout-model", Arg::Required),
		Config::new_long("image-out-dir", Arg::Required),
		Config::new_long("image-idle", Arg::Required),
	];

	let queue: Rc<RefCell<VecDeque<String>>> = Rc::new(RefCell::new(VecDeque::new()));
	let inner: Vec<String> = args.iter().skip(2).cloned().collect();
	let iter = InjectIter {
		queue: queue.clone(),
		inner: inner.into_iter(),
	};
	let mut parser = Parser::new(opts, iter);

	let mut mode = Mode::None;
	let mut gen_prompt = String::new();
	let mut tokenize_text = String::new();
	let mut host = String::from("127.0.0.1");
	let mut port = 8080u16;
	let mut api_keys = server::ApiKeys::default();
	let mut chat_mode = false;
	let mut keep_awake = awake::from_env();
	let mut system: Option<String> = None;
	// `--think LEVEL` / `--no-preserve-thinking`: the chat template's
	// `reasoning_effort` (`enable_thinking: false` for `off`) and
	// `preserve_thinking`.
	let mut think: Option<Thinking> = None;
	let mut preserve_thinking = true;
	// `--client-ignore`: `None` keeps the server's defaults.
	let mut client_ignore: Option<Vec<server::ClientIgnore>> = None;
	let mut stream_ms = server::DEFAULT_STREAM_MS;
	let mut record_dir: Option<std::path::PathBuf> = None;
	let mut image_model: Option<String> = None;
	let mut music_model: Option<String> = None;
	let mut ocr_model: Option<String> = None;
	let mut asr_model: Option<String> = None;
	let mut layout_model: Option<String> = None;
	let mut image_out: Vec<std::path::PathBuf> = Vec::new();
	let mut image_idle = 300u64;
	let mut images: Vec<String> = Vec::new();
	let mut image_max_tokens: Option<usize> = None;
	let mut max_new = 16usize;
	// Sampling: the profile's for the thinking mode unless given (the
	// built-in profile is the model cards' sets; `server::profile`).
	let mut temperature: Option<f32> = None;
	let mut top_k: Option<usize> = None;
	let mut top_p: Option<f32> = None;
	let mut min_p: Option<f32> = None;
	let mut presence: Option<f32> = None;
	let mut rep: Option<f32> = None;
	let mut seed = 1234u64;
	let mut profile_path: Option<String> = None;
	// Context window; 0 = the engine's default.
	let mut ctx: usize = 0;
	// Server prefix cache budget (MiB of run state kept across requests).
	let mut prompt_cache_mb: usize = 32 * 1024;
	// Where the prefix cache persists its shared entries (off unless given).
	let mut prompt_cache_dir: Option<String> = None;
	let mut prompt_cache_disk_mb: Option<usize> = None;
	let mut prompt_cache_spill = false;
	let mut tune_rounds: Option<usize> = None;
	// --tune-profile: where to write it, and what to measure.
	let mut tune_out: Option<String> = None;
	let mut tune_depths: Vec<usize> = Vec::new();
	let mut tune_tokens: usize = 96;
	let mut tune_modes: Vec<bool> = vec![false, true];
	let mut tune_corpus: Option<String> = None;
	let mut tune_quick = false;
	// the chat model of the card file, read once (`None`: no chat model's file)
	let mut model = ::chat::config::is_card(&path).then(|| chatcmd::Model::open(&path));
	// the chat family's levels and defaults (Qwen3.8's without a chat model)
	let format = match &model {
		Some(Ok(m)) => m.chat.format(),
		_ => &tokenizer::chat::QWEN38,
	};

	loop {
		match parser.next_opt() {
			Ok(Command::Rest(rest)) => {
				// a stray word ends the options: never serve without the keys
				// that stand behind it
				if rest.iter().any(|a| a == "--api-key") {
					eprintln!(
						"error: {:?} is no option, --api-key after it would be ignored",
						rest[0]
					);
					exit(2);
				}
				break;
			}
			Ok(Command::Opt(cfg, val)) => match cfg.long.as_str() {
				"generate" => {
					mode = Mode::Generate;
					match val {
						Some(v) if v.starts_with('-') => {
							// A flag was consumed as the optional prompt; re-inject it.
							gen_prompt.clear();
							queue.borrow_mut().push_back(v);
						}
						// `@FILE` reads the prompt from a file: a long prompt
						// does not fit a Windows command line (8191 chars).
						Some(v) if v.starts_with('@') => {
							gen_prompt = std::fs::read_to_string(&v[1..]).unwrap_or_else(|e| {
								eprintln!("--generate {v}: {e}");
								exit(2)
							})
						}
						Some(v) => gen_prompt = v,
						None => gen_prompt.clear(),
					}
				}
				"tokenize" => {
					mode = Mode::Tokenize;
					tokenize_text = val.unwrap_or_default();
				}
				"chat" => chat_mode = true,
				"progress" => quant::progress::set_enabled(true),
				"no-keep-awake" => keep_awake = false,
				"interactive" => {
					mode = Mode::Interactive;
					chat_mode = true;
				}
				"system" => system = Some(val.expect("system")),
				"think" => {
					let v = val.expect("think");
					match format.thinking(&v) {
						Some(t) => think = Some(t),
						None => {
							eprintln!("--think wants one of {}, got {v}", format.cli_help());
							exit(2)
						}
					}
					// a thinking level is a chat-template switch
					chat_mode = true;
				}
				"no-preserve-thinking" => preserve_thinking = false,
				// The first one replaces the defaults; `off` clears the list.
				"client-ignore" => {
					let v = val.expect("client-ignore");
					let rules = client_ignore.get_or_insert_with(Vec::new);
					if v == "off" {
						rules.clear();
					} else {
						match server::ClientIgnore::parse(&v) {
							Ok(r) => rules.push(r),
							Err(e) => {
								eprintln!("{e}");
								exit(2);
							}
						}
					}
				}
				"stream-ms" => match val.expect("stream-ms").parse::<u64>() {
					Ok(ms) => stream_ms = ms,
					Err(_) => {
						eprintln!("--stream-ms wants a number of milliseconds");
						exit(2);
					}
				},
				"record-requests" => {
					let d = std::path::PathBuf::from(val.expect("record-requests"));
					if let Err(e) = std::fs::create_dir_all(&d) {
						eprintln!("error: --record-requests {}: {e}", d.display());
						exit(2);
					}
					record_dir = Some(d);
				}
				"image-model" => image_model = Some(val.expect("image-model")),
				"music-model" => music_model = Some(val.expect("music-model")),
				"ocr-model" => ocr_model = Some(val.expect("ocr-model")),
				"asr-model" => asr_model = Some(val.expect("asr-model")),
				"layout-model" => layout_model = Some(val.expect("layout-model")),
				"image-out-dir" => {
					let d = std::path::PathBuf::from(val.expect("image-out-dir"));
					let d = std::fs::canonicalize(&d).unwrap_or_else(|e| {
						eprintln!("error: --image-out-dir {}: {e}", d.display());
						exit(2)
					});
					// canonicalize gives \\?\C:\..., which clients never send
					let s = d.to_string_lossy().to_string();
					image_out.push(s.strip_prefix(r"\\?\").unwrap_or(&s).into());
				}
				"image-idle" => image_idle = val.expect("image-idle").parse().expect("image-idle"),
				"image" => images.push(val.expect("image")),
				"image-max-tokens" => {
					let n = val.expect("image-max-tokens").parse();
					image_max_tokens = Some(n.expect("image-max-tokens"))
				}
				"host" => host = val.expect("host").to_string(),
				"api-key" => {
					if let Err(e) = api_keys.add(&val.expect("api-key")) {
						eprintln!("error: {e}");
						exit(2);
					}
				}
				"serve" => {
					mode = Mode::Serve;
					match val {
						Some(v) if v.starts_with('-') => {
							// A flag was consumed as the optional port; re-inject it.
							queue.borrow_mut().push_back(v);
						}
						Some(v) => port = v.parse().expect("port"),
						None => {}
					}
				}
				"max-new" => max_new = val.expect("max-new").parse().expect("max-new"),
				"temp" => temperature = Some(val.expect("temp").parse().expect("temp")),
				"top-k" => top_k = Some(val.expect("top-k").parse().expect("top-k")),
				"top-p" => top_p = Some(val.expect("top-p").parse().expect("top-p")),
				"min-p" => min_p = Some(val.expect("min-p").parse().expect("min-p")),
				"presence-penalty" => {
					presence = Some(
						val.expect("presence-penalty")
							.parse()
							.expect("presence-penalty"),
					)
				}
				"rep" => rep = Some(val.expect("rep").parse().expect("rep")),
				"dflash" => {
					let f = val.expect("dflash");
					if let Some(Ok(m)) = &mut model {
						if let Err(e) = m.config.draft_with(&f) {
							eprintln!("error: {e}");
							exit(2);
						}
					}
				}
				"profile" => profile_path = Some(val.expect("profile")),
				"seed" => seed = val.expect("seed").parse().expect("seed"),
				"ctx" => ctx = val.expect("ctx").parse().expect("ctx"),
				"prompt-cache-mb" => {
					prompt_cache_mb = val
						.expect("prompt-cache-mb")
						.parse()
						.expect("prompt-cache-mb")
				}
				"prompt-cache-dir" => prompt_cache_dir = Some(val.expect("prompt-cache-dir")),
				"prompt-cache-disk-mb" => {
					prompt_cache_disk_mb = Some(
						val.expect("prompt-cache-disk-mb")
							.parse()
							.expect("prompt-cache-disk-mb"),
					)
				}
				"prompt-cache-spill" => prompt_cache_spill = true,
				"tune-rounds" => {
					tune_rounds = Some(val.expect("tune-rounds").parse().expect("tune-rounds"))
				}
				"tune-profile" => {
					mode = Mode::TuneProfile;
					tune_out = Some(val.expect("tune-profile"));
				}
				"tune-depths" => {
					tune_depths = val
						.expect("tune-depths")
						.split(',')
						.filter(|s| !s.trim().is_empty())
						.map(|s| s.trim().parse().expect("tune-depths"))
						.collect()
				}
				"tune-tokens" => {
					tune_tokens = val.expect("tune-tokens").parse().expect("tune-tokens")
				}
				"tune-modes" => {
					tune_modes = Vec::new();
					for m in val.expect("tune-modes").split(',') {
						match m.trim() {
							"think" => tune_modes.push(true),
							"nothink" => tune_modes.push(false),
							o => {
								eprintln!("--tune-modes wants think and / or nothink, got {o}");
								exit(2)
							}
						}
					}
				}
				"tune-corpus" => tune_corpus = Some(val.expect("tune-corpus")),
				"tune-quick" => tune_quick = true,
				_ => {}
			},
			Err(Error::MissingArgument(cmd)) => {
				eprintln!("error: missing required argument for {cmd}");
				exit(2);
			}
			Err(Error::InvalidCommand(cmd)) => {
				eprintln!("error: invalid command {cmd}");
				exit(2);
			}
		}
	}
	let chat_model = || match &model {
		Some(Ok(m)) => Ok(m),
		Some(Err(e)) => Err(Box::<dyn std::error::Error>::from(e.clone())),
		None => Err(not_a_model(&path)),
	};
	if keep_awake {
		if awake::keep_awake() {
			eprintln!("keep-awake: display and system held on until exit");
		} else {
			eprintln!("keep-awake: not available here");
		}
	}
	// The profile: `--profile`, else `QWEN_PROFILE`, else `<model>.profile`
	// beside the model, else the built-in one. The shell's `QWEN_*`
	// variables win over its knobs (not over a tuner's trials).
	let tuning = matches!(mode, Mode::TuneProfile);
	if !tuning {
		quant::knob::freeze_user_env();
	}
	let profile_file = profile_path
		.map(std::path::PathBuf::from)
		.or_else(|| std::env::var_os("QWEN_PROFILE").map(Into::into))
		.or_else(|| server::profile::Profile::beside(&path));
	let mut profile = match &profile_file {
		Some(f) => match server::profile::Profile::read(f) {
			Ok(p) => p,
			Err(e) => {
				eprintln!("error: {e}");
				exit(2)
			}
		},
		None => server::profile::Profile::default(),
	};
	profile.family = format.family;
	profile.apply_load();
	// `--serve`: the default of requests that do not say (off, preserving,
	// unless given). Generation: the family's level unless given (Qwen3.8:
	// medium, the template's open `<think>` with no instruction).
	let mut srv_cfg = server::ServerConfig {
		profile: profile.clone(),
		api_keys,
		client_ignore: client_ignore.unwrap_or_else(server::ClientIgnore::defaults),
		stream_ms,
		thinking: (think.is_some() || !preserve_thinking).then(|| Thinking {
			preserve: preserve_thinking,
			..think.unwrap_or(Thinking::OFF)
		}),
		record_dir,
		images: None,
		music: None,
		ocr: None,
		asr: None,
		tune: None,
	};
	let think = Thinking {
		preserve: preserve_thinking,
		..think.unwrap_or(Thinking::on(format.cli_effort))
	};

	// an image model's `image.card` as the model path serves images only
	let image_only = imagegen::ImageModel::is_model(std::path::Path::new(&path));
	if image_only && image_model.is_none() {
		image_model = Some(path.clone());
	}
	if let (Mode::Serve, Some(dir)) = (&mode, &image_model) {
		let Some(kind) = imagegen::Kind::of(std::path::Path::new(dir)) else {
			eprintln!("error: --image-model {dir}: not an image model (a Qwen-Image or MiniMax-H3-Image image.card)");
			exit(2);
		};
		srv_cfg.images = Some(server::images::ImageCfg {
			kind,
			dir: dir.into(),
			out_dirs: image_out.clone(),
			idle_secs: image_idle,
		});
	}
	let is_music =
		|p: &str| cardbuild::cardfile::kind(p).is_ok_and(|k| k == cardbuild::cardfile::Kind::Music);
	let music_only = is_music(&path);
	if music_only && music_model.is_none() {
		music_model = Some(path.clone());
	}
	if let (Mode::Serve, Some(card)) = (&mode, &music_model) {
		if !is_music(card) {
			eprintln!("error: --music-model {card}: not a music model (a music.card)");
			exit(2);
		}
		srv_cfg.music = Some(server::music::MusicCfg {
			card: card.into(),
			out_dirs: image_out.clone(),
		});
	}
	let ocr_only = ocr::is_checkpoint(std::path::Path::new(&path));
	if ocr_only && ocr_model.is_none() {
		ocr_model = Some(path.clone());
	}
	if let (Mode::Serve, Some(dir)) = (&mode, &ocr_model) {
		if !ocr::is_checkpoint(std::path::Path::new(dir)) {
			eprintln!("error: --ocr-model {dir}: not the directory of a GLM-OCR checkpoint");
			exit(2);
		}
		let layout = layout_model.as_ref().map(std::path::PathBuf::from);
		if let Some(l) = layout.as_ref().filter(|l| !ocr::is_layout(l)) {
			let l = l.display();
			eprintln!(
				"error: --layout-model {l}: not the directory of a PP-DocLayoutV3 checkpoint"
			);
			exit(2);
		}
		srv_cfg.ocr = Some(server::ocr::OcrCfg {
			dir: dir.into(),
			layout,
			out_dirs: image_out.clone(),
		});
	}
	let asr_only = asr::is_checkpoint(std::path::Path::new(&path));
	if asr_only && asr_model.is_none() {
		asr_model = Some(path.clone());
	}
	if let (Mode::Serve, Some(dir)) = (&mode, &asr_model) {
		if !asr::is_checkpoint(std::path::Path::new(dir)) {
			eprintln!(
				"error: --asr-model {dir}: not the directory of a Cohere Transcribe 2 checkpoint"
			);
			exit(2);
		}
		srv_cfg.asr = Some(server::asr::AsrCfg {
			dir: dir.into(),
			out_dirs: image_out.clone(),
			stays: asr_only
				&& srv_cfg.images.is_none()
				&& srv_cfg.music.is_none()
				&& srv_cfg.ocr.is_none(),
		});
	}
	let media_only = image_only || music_only || ocr_only || asr_only;
	if let (Mode::Serve, true) = (&mode, media_only) {
		server::serve_media(srv_cfg, &host, port);
		exit(0);
	}
	let cache_opts = server::CacheOpts {
		mb: prompt_cache_mb,
		dir: prompt_cache_dir.clone(),
		disk_mb: prompt_cache_disk_mb,
		spill: prompt_cache_spill,
	};
	let result = match mode {
		Mode::None => {
			eprintln!("error: {path}: give a mode (--generate, --interactive, --serve, --tokenize, --tune-profile)");
			exit(2)
		}
		Mode::Generate | Mode::Interactive => {
			// a completion without the template: the non-thinking set
			let templated = chat_mode || !images.is_empty() || system.is_some();
			let r = profile.resolve(think.enabled() && templated, 0);
			let mut params = r.params;
			params.temperature = temperature.unwrap_or(params.temperature);
			params.top_k = top_k.unwrap_or(params.top_k);
			params.top_p = top_p.unwrap_or(params.top_p);
			params.min_p = min_p.unwrap_or(params.min_p);
			params.presence_penalty = presence.unwrap_or(params.presence_penalty);
			params.repeat_penalty = rep.unwrap_or(params.repeat_penalty);
			if temperature.is_some_and(|t| t <= 0.0) {
				server::profile::greedy_penalties(&mut params, &|k| match k {
					"presence_penalty" => presence.is_some(),
					"repetition_penalty" => rep.is_some(),
					_ => false,
				});
			}
			eprintln!("{}", profile.describe());
			// the profile's decode knobs, for the whole run on this thread
			let _knobs = quant::knob::Scope::new(&r.knobs);
			let opts = GenOptions {
				max_new,
				params,
				seed,
				max_image_tokens: image_max_tokens,
				think,
			};
			chat_model().and_then(|m| match mode {
				Mode::Interactive => chatcmd::interactive(m, system.as_deref(), &images, ctx, opts),
				_ => chatcmd::generate(m, &gen_prompt, chat_mode, system.as_deref(), &images, opts),
			})
		}
		Mode::Serve => chat_model().and_then(|m| {
			chatcmd::serve(m, srv_cfg, &host, port, ctx, &cache_opts, image_max_tokens)
		}),
		Mode::Tokenize => chat_model().and_then(|m| chatcmd::tokenize(m, &tokenize_text)),
		Mode::TuneProfile => {
			srv_cfg.tune = Some(server::TuneOpts {
				out: tune_out.clone().unwrap().into(),
				depths: tune_depths.clone(),
				tokens: tune_tokens,
				rounds: tune_rounds.unwrap_or(2),
				modes: tune_modes.clone(),
				corpus: tune_corpus.clone().map(Into::into),
				quick: tune_quick,
			});
			// as `--serve`, without a listener and without persisting
			// snapshots
			let mem_only = server::CacheOpts {
				mb: prompt_cache_mb,
				..Default::default()
			};
			chat_model().and_then(|m| {
				chatcmd::serve(m, srv_cfg, &host, port, ctx, &mem_only, image_max_tokens)
			})
		}
	};

	if let Err(e) = result {
		eprintln!("error: {e}");
		exit(1);
	}
}

#[cfg(test)]
mod tests {
	/// The variables the README's tables list are the registered knobs
	/// (`quant::knob::KNOBS`), each once.
	#[test]
	fn readme_lists_the_registered_knobs() {
		let readme = include_str!("../README.md");
		let mut listed: Vec<&str> = Vec::new();
		for row in readme.lines().filter(|l| l.starts_with("| `QWEN_")) {
			let first = row.split('|').nth(1).unwrap_or("");
			for part in first.split('`').skip(1).step_by(2) {
				let name = part.split('=').next().unwrap_or(part);
				assert!(!listed.contains(&name), "{name} listed twice");
				listed.push(name);
			}
		}
		for k in quant::knob::KNOBS {
			assert!(
				listed.contains(&k.name),
				"the README does not list {}",
				k.name
			);
		}
		for name in &listed {
			assert!(
				quant::knob::knob(name).is_some(),
				"{name} is in the README, not in quant::knob::KNOBS"
			);
		}
	}
}
