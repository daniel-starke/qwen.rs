//! The HTTP server: connections, recording, routing, serving an engine or
//! images only.

use crate::*;

/// What a connection's thread serves: the settings, the chat engine if
/// any, image and music generation, the reading of images and the writing down of speech if configured.
pub(crate) struct Service {
	cfg: Arc<ServerConfig>,
	loaded: Option<Arc<Loaded>>,
	images: Option<Arc<images::Images>>,
	music: Option<music::Music>,
	ocr: Option<ocr::Ocr>,
	asr: Option<asr::Asr>,
}

pub(crate) fn handle_conn(stream: TcpStream, srv: &Service) {
	let _ = stream.set_nodelay(true);
	let local = stream.local_addr().ok();
	let mut buf = BufReader::new(stream);
	let mut request_line = String::new();
	if buf.read_line(&mut request_line).is_err() {
		return;
	}
	let t_arrive = std::time::Instant::now();
	let mut it = request_line.split_whitespace();
	let method = it.next().unwrap_or("");
	let path = it.next().unwrap_or("/");

	let mut headers: Vec<(String, String)> = Vec::new();
	loop {
		let mut line = String::new();
		if buf.read_line(&mut line).is_err() {
			return;
		}
		let l = line.trim_end_matches(['\r', '\n']);
		if l.is_empty() {
			break;
		}
		if let Some(p) = l.find(':') {
			headers.push((
				l[..p].trim().to_ascii_lowercase(),
				l[p + 1..].trim().to_string(),
			));
		}
	}

	let cl = headers
		.iter()
		.find(|(k, _)| k == "content-length")
		.and_then(|(_, v)| v.parse::<usize>().ok())
		.unwrap_or(0);
	if !srv.cfg.api_keys.allow(method, path, &headers) {
		refuse(&mut buf, method, path, cl);
		return;
	}
	let mut body = vec![0u8; cl];
	if cl > 0 && buf.read_exact(&mut body).is_err() {
		return;
	}

	let ua = headers
		.iter()
		.find(|(k, _)| k == "user-agent")
		.map_or("", |(_, v)| v.as_str());
	if let Some(dir) = &srv.cfg.record_dir {
		record_request(dir, method, path, &headers, &body);
	}
	REQ_CLOCK.with(|c| c.set(Some((t_arrive, std::time::Instant::now()))));
	if let Some(b) = drop_client_fields(&srv.cfg.client_ignore, ua, &body) {
		body = b;
	}

	request_header(method, path, ua);
	let w = buf.get_mut();
	let r = Route {
		loaded: srv.loaded.as_deref(),
		images: srv.images.as_deref(),
		music: srv.music.as_ref(),
		ocr: srv.ocr.as_ref(),
		asr: srv.asr.as_ref(),
	};
	let _ = handle_request_h(method, path, &headers, local, &body, r, w);
}

/// Answer a request without a valid key ([`ServerConfig::api_keys`]) whose
/// body has `len` bytes. The body is read first and dropped: closing the
/// connection on unread bytes resets it, and the client may not see the
/// answer. How much and how long is limited, as anyone can send one.
fn refuse(buf: &mut BufReader<TcpStream>, method: &str, path: &str, len: usize) {
	const MAX_BODY: u64 = 64 << 20;
	const PATIENCE: std::time::Duration = std::time::Duration::from_secs(10);
	let from = buf
		.get_ref()
		.peer_addr()
		.map_or(String::new(), |a| format!(" from {a}"));
	quant::progress::line(&format!(
		"401: {method:?} {path:?}{from} without a valid API key"
	));
	let _ = buf.get_ref().set_read_timeout(Some(PATIENCE));
	let body = &mut buf.by_ref().take(MAX_BODY.min(len as u64));
	let _ = std::io::copy(body, &mut std::io::sink());
	let _ = write_unauthorized(buf.get_mut());
}

/// A recorded request ([`ServerConfig::record_dir`]): `METHOD PATH`, the
/// headers as `name: value`, an empty line, the body. Named
/// `{unix ms}-{n}.req` in `dir`, so the names sort in arrival order and keep
/// the original gaps.
pub(crate) fn record_request(
	dir: &std::path::Path,
	method: &str,
	path: &str,
	headers: &[(String, String)],
	body: &[u8],
) {
	static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
	if method != "POST" {
		return;
	}
	let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
	let ms = std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map_or(0, |d| d.as_millis());
	let mut f = format!("{method} {path}\n").into_bytes();
	for (k, v) in headers {
		// (an API key is not recorded)
		if k == "authorization" || k == "x-api-key" {
			continue;
		}
		f.extend_from_slice(format!("{k}: {v}\n").as_bytes());
	}
	f.push(b'\n');
	f.extend_from_slice(body);
	let p = dir.join(format!("{ms}-{n:05}.req"));
	if let Err(e) = std::fs::write(&p, f) {
		eprintln!("--record-requests: {}: {e}", p.display());
	}
}

/// `--progress`: one line at the start of each generation request (chat or
/// image), so requests stand apart in the log: a running number, the route
/// and the client.
pub(crate) fn request_header(method: &str, path: &str, ua: &str) {
	static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
	let route = path.split('?').next().unwrap_or(path);
	let gen = matches!(
		route,
		"/v1/messages"
			| "/v1/chat/completions"
			| "/chat/completions"
			| "/v1/images/generations"
			| "/v1/images/edits"
			| "/v1/audio/transcriptions"
	);
	if method != "POST" || !gen || !quant::progress::enabled() {
		return;
	}
	let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
	let ua = if ua.is_empty() { "no user agent" } else { ua };
	quant::progress::line(&format!("--- #{n} {route} ({ua})"));
}

/// Remove the fields the matching rules name from a request body, so the
/// server's defaults (the profile's sampling for the request's mode and
/// depth, ...) apply instead of a client's fixed value. `None`: the body is
/// used as it is.
pub(crate) fn drop_client_fields(
	rules: &[ClientIgnore],
	user_agent: &str,
	body: &[u8],
) -> Option<Vec<u8>> {
	let drop: Vec<&str> = rules
		.iter()
		.filter(|r| r.prefix == "*" || user_agent.starts_with(&r.prefix))
		.flat_map(|r| r.fields.iter().map(|f| f.as_str()))
		.collect();
	if drop.is_empty() {
		return None;
	}
	let Ok(Json::Obj(mut o)) = Json::parse(body) else {
		return None;
	};
	let n = o.len();
	o.retain(|(k, _)| !drop.contains(&k.as_str()));
	if std::env::var("QWEN_SERVER_DEBUG").is_ok() && o.len() != n {
		eprintln!(
			"--client-ignore: dropped {} field(s) of a request from {user_agent:?}",
			n - o.len()
		);
	}
	(o.len() != n).then(|| Json::Obj(o).to_string().into_bytes())
}

/// Route a single parsed request. Split out from `handle_conn` so it can be
/// exercised in tests with an in-memory writer. `loaded` is `None` only in
/// unit tests for the model-less routes; production always passes `Some`.
#[cfg(test)]
pub(crate) fn handle_request(
	method: &str,
	path: &str,
	body: &[u8],
	loaded: Option<&Loaded>,
	w: &mut dyn Write,
) -> std::io::Result<()> {
	let r = Route {
		loaded,
		images: None,
		music: None,
		ocr: None,
		asr: None,
	};
	handle_request_h(method, path, &[], None, body, r, w)
}

/// What a request may reach: the chat engine, image and music generation, the readers of images and of speech.
#[derive(Clone, Copy)]
pub(crate) struct Route<'a> {
	pub(crate) loaded: Option<&'a Loaded>,
	pub(crate) images: Option<&'a images::Images>,
	pub(crate) music: Option<&'a music::Music>,
	pub(crate) ocr: Option<&'a ocr::Ocr>,
	pub(crate) asr: Option<&'a asr::Asr>,
}

/// [`handle_request`] with the request's headers (lower-case names) and the
/// connection's local address, the address the client reached.
pub(crate) fn handle_request_h(
	method: &str,
	path: &str,
	headers: &[(String, String)],
	local: Option<SocketAddr>,
	body: &[u8],
	r: Route,
	w: &mut dyn Write,
) -> std::io::Result<()> {
	let Route {
		loaded,
		images: img,
		music,
		ocr,
		asr,
	} = r;
	// Route on the path alone. Claude Code posts to `/v1/messages?beta=true`,
	// and matching the raw request target meant that 404'd, which the client
	// renders as "there's an issue with the selected model (…). It may not
	// exist or you may not have access to it", a message that sends you looking
	// at model names and auth for as long as you believe it. Stripped here
	// rather than at the call site so every caller, tests included, routes the
	// same way.
	let path = path.split('?').next().unwrap_or(path);
	// chat waits for a running image job (and an image job for chat)
	let _devices = matches!(
		path,
		"/v1/chat/completions" | "/chat/completions" | "/v1/messages"
	)
	.then(|| images::DEVICES.read().unwrap_or_else(|e| e.into_inner()));
	let ct = headers
		.iter()
		.find(|(k, _)| k == "content-type")
		.map_or("", |(_, v)| v.as_str());
	match (method, path) {
		("GET", "/health") => respond_json(w, 200, "OK", "{\"status\":\"ok\"}"),
		// `opencode auth login URL` and every OpenCode start read this (`opencode.rs`).
		("GET", "/.well-known/opencode") => match loaded {
			Some(l) => {
				// `Host` keeps a name the client used and survives forwarding;
				// without it the connection's local address is what the client
				// reached.
				let host = headers
					.iter()
					.find(|(k, _)| k == "host")
					.map(|(_, v)| v.clone())
					.or_else(|| local.map(|a| a.to_string()))
					.unwrap_or_else(|| "127.0.0.1".to_string());
				let media = [img.is_some(), music.is_some(), ocr.is_some(), asr.is_some()];
				let body = opencode::well_known_json(l, &host, media);
				respond_json(w, 200, "OK", &body)
			}
			None => write_error(w, 503, "model not loaded"),
		},
		(_, "/mcp") => {
			let tools = mcp::Tools {
				images: img,
				music,
				ocr,
				asr,
			};
			match tools.any() {
				true => mcp::handle(w, tools, method, headers, body),
				false => write_error(
					w,
					404,
					"MCP tools need --image-model, --music-model, --ocr-model or --asr-model",
				),
			}
		}
		("POST", "/v1/images/generations" | "/images/generations") => match img {
			Some(g) => images::handle_generations(w, g, body),
			None => write_error(w, 404, "image generation is not enabled (--image-model)"),
		},
		("POST", "/v1/images/edits" | "/images/edits") => match img {
			Some(g) => images::handle_edits(w, g, ct, body),
			None => write_error(w, 404, "image generation is not enabled (--image-model)"),
		},
		("POST", "/v1/audio/transcriptions" | "/audio/transcriptions") => match asr {
			Some(m) => asr::handle(w, m, ct, body),
			None => write_error(w, 404, "speech recognition is not enabled (--asr-model)"),
		},
		// `/models` is llama-server's alias. The `meta` object is llama-server's
		// too (an OpenAI or Anthropic client ignores it); there must be no
		// `status` field, which is what tells Zed's llama.cpp provider it is
		// talking to a multi-model router rather than one loaded model.
		// Without a chat engine the image, music, OCR or speech model is the one listed, if any.
		("GET", "/v1/models" | "/models") => {
			let meta = loaded.map_or(String::new(), |l| {
				format!(",\"meta\":{}", openai::model_meta_json(l))
			});
			let id = loaded
				.map(|l| l.model_id())
				.or_else(|| img.map(|g| g.info().id))
				.or_else(|| music.map(|_| "ace-music-v1-flash"))
				.or_else(|| ocr.map(|_| "glm-ocr"))
				.or_else(|| asr.map(|_| asr::ID));
			let data = id.map_or(String::new(), |m| {
				format!(
					"{{\"id\":{},\"type\":\"model\",\"object\":\"model\",\"created\":0,\"owned_by\":\"qwen.rs\"{meta}}}",
					jstr(m)
				)
			});
			let body = format!("{{\"object\":\"list\",\"data\":[{data}]}}");
			respond_json(w, 200, "OK", &body)
		}
		("GET", "/props") => match loaded {
			Some(l) => respond_json(w, 200, "OK", &openai::props_json(l)),
			None => write_error(w, 503, "model not loaded"),
		},
		// OpenAI Chat Completions, as llama-server serves it; Zed's llama.cpp
		// provider. See `openai.rs`.
		("POST", "/v1/chat/completions" | "/chat/completions") => match (Json::parse(body), loaded)
		{
			(Ok(req), Some(loaded)) => openai::handle_chat(w, loaded, &req),
			(Ok(_), None) => write_error(w, 500, "model not loaded"),
			(Err(e), _) => write_error(w, 400, &format!("invalid JSON: {e}")),
		},
		// Claude Code asks how big a request is before sending it, to decide
		// whether to compact the conversation. Answering 404 does not break it,
		// but it then has to guess.
		("POST", "/v1/messages/count_tokens") => match (Json::parse(body), loaded) {
			(Ok(req), Some(loaded)) => {
				let n = match count_tokens(loaded, &req) {
					Ok(n) => n,
					Err(e) => return write_error(w, 400, &e),
				};
				respond_json(w, 200, "OK", &format!("{{\"input_tokens\":{n}}}"))
			}
			(Err(e), _) => write_error(w, 400, &format!("invalid JSON: {e}")),
			(_, None) => write_error(w, 503, "model not loaded"),
		},
		("POST", "/v1/messages") => match (Json::parse(body), loaded) {
			(Ok(req), Some(loaded)) => handle_messages(w, loaded, &req),
			(Ok(_), None) => write_error(w, 500, "model not loaded"),
			(Err(e), _) => write_error(w, 400, &format!("invalid JSON: {e}")),
		},
		_ => write_error(w, 404, &format!("no route for {method} {path}")),
	}
}

/// Run the blocking HTTP server on `eng` with the settings `cfg`: binds
/// `host:port` and serves requests until the process is terminated, one at
/// a time (with `cfg.tune`, runs the tuner instead). With a cache budget and
/// an engine that can snapshot its state, a prefix cache (and its disk
/// tier); `tok_s` is about the engine's prefill speed.
#[allow(clippy::too_many_arguments)]
pub fn serve_engine(
	mut eng: Box<dyn Engine>,
	info: EngineInfo,
	tok: Tokenizer,
	mut cfg: ServerConfig,
	host: &str,
	port: u16,
	cache_opts: &CacheOpts,
	tok_s: f64,
) {
	let cache = cache_opts.mb > 0
		&& eng
			.can_snapshot()
			.unwrap_or_else(|| eng.snapshot().is_some());
	let what = format!(
		"{}, context {} tokens; {}, one request at a time, {}",
		info.name,
		info.ctx,
		match &info.image {
			Some(g) => format!("images of up to {} tokens", g.max_tokens),
			None => "text only".into(),
		},
		if cache {
			format!("prefix cache {} MB", cache_opts.mb)
		} else {
			"no prefix cache".into()
		}
	);
	let tag = info.tag.clone();
	let _sp = quant::ltime::span(|| "server: setup".into());
	let tune = cfg.tune.take();
	if tune.is_some() {
		// the trials' knobs must be the only ones: the profile keeps its
		// sampling, loses its knobs
		cfg.profile = cfg.profile.sampling_only();
	}
	let mut loaded = Loaded::from_engine(eng, info, tok);
	loaded.cfg = Arc::new(cfg);
	if cache {
		loaded.cache = cache_opts.build(tok_s, &tag);
		if let Some(dir) = &cache_opts.dir {
			let known = |t: &[u32]| loaded.cache.contains(t);
			for (tokens, s) in
				snapdir::import::<EngineSnap>(std::path::Path::new(dir), &tag, &known)
			{
				loaded.cache.insert(tokens, s.into(), Class::Shared);
			}
		}
	}
	if let Some(o) = tune {
		eprintln!("qwen.rs tuning ({what})");
		if let Err(e) = tune::run(&loaded, o) {
			eprintln!("tune: {e}");
			std::process::exit(1);
		}
		return;
	}
	serve_loaded(loaded, host, port, &what);
}

/// Whether requests need a key, beside the address the server listens on.
fn announce_keys(cfg: &ServerConfig) {
	if !cfg.api_keys.is_empty() {
		eprintln!("requests need an API key, except for /health and /.well-known/opencode");
	}
}

/// Serve only the image routes (`/mcp`, `/v1/images/*`), music, OCR (`/mcp`) and speech (`/mcp`,
/// `/v1/audio/transcriptions`) with the settings `cfg`: no chat model.
pub fn serve_media(cfg: ServerConfig, host: &str, port: u16) {
	let cfg = Arc::new(cfg);
	let srv = Arc::new(Service {
		images: cfg.images.clone().map(images::Images::start),
		music: cfg.music.clone().map(music::Music::new),
		ocr: cfg.ocr.clone().map(ocr::Ocr::new),
		asr: cfg.asr.clone().map(asr::Asr::new),
		cfg,
		loaded: None,
	});
	let addr = format!("{host}:{port}");
	let listener = match TcpListener::bind(&addr) {
		Ok(l) => l,
		Err(e) => {
			eprintln!("server: bind {addr} failed: {e}");
			return;
		}
	};
	let images = srv.cfg.images.as_ref();
	let images = images.map(|c| format!("images: {}", c.dir.display()));
	let music = srv.cfg.music.as_ref();
	let music = music.map(|c| format!("music: {}", c.card.display()));
	let ocr = srv.cfg.ocr.as_ref();
	let ocr = ocr.map(|c| format!("OCR: {}", c.dir.display()));
	let speech = srv.cfg.asr.as_ref();
	let speech = speech.map(|c| format!("speech: {}", c.dir.display()));
	let what = images.into_iter().chain(music).chain(ocr).chain(speech);
	let what: Vec<String> = what.collect();
	eprintln!(
		"qwen.rs HTTP server listening on http://{addr}  ({}, loaded for a job; no chat; MCP at /mcp)",
		what.join(", ")
	);
	announce_keys(&srv.cfg);
	for s in listener.incoming().flatten() {
		let srv = srv.clone();
		thread::spawn(move || handle_conn(s, &srv));
	}
}

pub(crate) fn serve_loaded(loaded: Loaded, host: &str, port: u16, what: &str) {
	eprintln!("{}", loaded.cfg.profile.describe());
	let loaded = Arc::new(loaded);
	let images = loaded.cfg.images.clone().map(|c| {
		let l = loaded.clone();
		let g = images::Images::start(c);
		g.on_job(move || {
			l.eng
				.lock()
				.unwrap_or_else(|e| e.into_inner())
				.release_devices();
		});
		g
	});
	let music = loaded.cfg.music.clone().map(|c| {
		let l = loaded.clone();
		let m = music::Music::new(c);
		m.on_job(move || {
			l.eng
				.lock()
				.unwrap_or_else(|e| e.into_inner())
				.release_devices();
		});
		m
	});
	let ocr = loaded.cfg.ocr.clone().map(|c| {
		let l = loaded.clone();
		let o = ocr::Ocr::new(c);
		o.on_job(move || {
			l.eng
				.lock()
				.unwrap_or_else(|e| e.into_inner())
				.release_devices();
		});
		o
	});
	let asr = loaded.cfg.asr.clone().map(|c| {
		let l = loaded.clone();
		let a = asr::Asr::new(c);
		a.on_job(move || {
			l.eng
				.lock()
				.unwrap_or_else(|e| e.into_inner())
				.release_devices();
		});
		a
	});
	let srv = Arc::new(Service {
		cfg: loaded.cfg.clone(),
		loaded: Some(loaded),
		images,
		music,
		ocr,
		asr,
	});
	let addr = format!("{host}:{port}");
	let listener = match TcpListener::bind(&addr) {
		Ok(l) => l,
		Err(e) => {
			eprintln!("server: bind {addr} failed: {e}");
			return;
		}
	};
	eprintln!("qwen.rs HTTP server listening on http://{addr}  ({what})");
	announce_keys(&srv.cfg);
	if quant::ltime::on() {
		eprintln!("[load] {:6.2}  listening", quant::ltime::now());
	}
	for s in listener.incoming().flatten() {
		let srv = srv.clone();
		thread::spawn(move || handle_conn(s, &srv));
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The answer of a server without a model to `head` and `body`.
	fn ask(keys: &[&str], head: &str, body: &[u8]) -> String {
		let mut cfg = ServerConfig::default();
		keys.iter().for_each(|k| cfg.api_keys.add(k).unwrap());
		let srv = Service {
			cfg: Arc::new(cfg),
			loaded: None,
			images: None,
			music: None,
			ocr: None,
			asr: None,
		};
		let listener = TcpListener::bind("127.0.0.1:0").unwrap();
		let addr = listener.local_addr().unwrap();
		thread::scope(|s| {
			s.spawn(|| handle_conn(listener.accept().unwrap().0, &srv));
			let mut c = TcpStream::connect(addr).unwrap();
			write!(c, "{head}\r\ncontent-length: {}\r\n\r\n", body.len()).unwrap();
			c.write_all(body).unwrap();
			let mut r = String::new();
			c.read_to_string(&mut r).unwrap();
			r
		})
	}

	#[test]
	fn a_request_needs_one_of_the_keys() {
		let keys = ["one", "two"];
		let post = "POST /v1/messages?beta=true HTTP/1.1";
		// larger than the sockets' buffers: the whole body has to be taken
		// for the client to see the answer
		let body = vec![b' '; 8 << 20];
		for h in ["", "\r\nX-Api-Key: three", "\r\nAuthorization: Bearer on"] {
			let r = ask(&keys, &format!("{post}{h}"), &body);
			assert!(r.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{r}");
			let j = Json::parse(r.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
			let e = j.get("error").unwrap();
			assert_eq!(
				e.get("type").and_then(|t| t.as_str()),
				Some("authentication_error")
			);
		}
		// with a key the request is routed: there is no model
		for h in ["X-Api-Key: one", "Authorization: Bearer two"] {
			let r = ask(&keys, &format!("{post}\r\n{h}"), b"{}");
			assert!(r.contains("model not loaded"), "{r}");
		}
		assert!(ask(&[], post, b"{}").contains("model not loaded"));
	}

	#[test]
	fn open_routes_need_no_key() {
		let r = ask(&["one"], "GET /health HTTP/1.1", b"");
		assert!(r.starts_with("HTTP/1.1 200"), "{r}");
		let r = ask(&["one"], "GET /.well-known/opencode HTTP/1.1", b"");
		assert!(r.contains("model not loaded"), "{r}");
		for path in ["/v1/models", "/props"] {
			let r = ask(&["one"], &format!("GET {path} HTTP/1.1"), b"");
			assert!(r.starts_with("HTTP/1.1 401"), "{r}");
		}
	}
}
