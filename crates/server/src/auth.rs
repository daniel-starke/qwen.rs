//! `--api-key`: which requests need a key, and whether they carry one.

/// The keys of `--api-key`, all of the same scope: each opens every route.
/// None given: no request needs one.
#[derive(Clone, Default)]
pub struct ApiKeys(Vec<String>);

/// Without the keys themselves: the configuration may end up in a log.
impl std::fmt::Debug for ApiKeys {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		write!(f, "ApiKeys({})", self.0.len())
	}
}

impl ApiKeys {
	/// One more key. It has to be one a header can carry unchanged; above all
	/// an empty one (an unset variable in a script) is an error, not a server
	/// without keys.
	pub fn add(&mut self, key: &str) -> Result<(), String> {
		if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
			return Err(
				"--api-key wants a key of printable ASCII characters without spaces".to_string(),
			);
		}
		if !self.0.iter().any(|k| k == key) {
			self.0.push(key.to_string());
		}
		Ok(())
	}

	pub fn is_empty(&self) -> bool {
		self.0.is_empty()
	}

	/// Whether a request may be served: it needs no key, or one of its headers
	/// (lower-case names) has one, as `Authorization: Bearer KEY` (OpenAI, MCP)
	/// or `x-api-key: KEY` (Anthropic). `path` may carry a query.
	pub(crate) fn allow(&self, method: &str, path: &str, headers: &[(String, String)]) -> bool {
		self.is_empty()
			|| is_open(method, path)
			|| headers.iter().any(|(k, v)| match k.as_str() {
				"x-api-key" => self.has(v),
				"authorization" => v.split_once(' ').is_some_and(|(scheme, key)| {
					scheme.eq_ignore_ascii_case("bearer") && self.has(key.trim())
				}),
				_ => false,
			})
	}

	/// Compares with every key in full, so the time taken does not tell how
	/// much of a guess is right.
	fn has(&self, key: &str) -> bool {
		self.0.iter().fold(false, |found, k| {
			let diff = k.bytes().zip(key.bytes()).fold(0, |d, (a, b)| d | (a ^ b));
			found | (k.len() == key.len() && std::hint::black_box(diff) == 0)
		})
	}
}

/// Requests that never need a key: the health check, the document OpenCode
/// reads without credentials (`opencode.rs`), and a browser's preflight, which
/// cannot carry one.
fn is_open(method: &str, path: &str) -> bool {
	let path = path.split('?').next().unwrap_or(path);
	match method {
		"OPTIONS" => true,
		"GET" => matches!(path, "/health" | "/.well-known/opencode"),
		_ => false,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn keys(k: &[&str]) -> ApiKeys {
		let mut a = ApiKeys::default();
		k.iter().for_each(|k| a.add(k).unwrap());
		a
	}

	fn allow(a: &ApiKeys, method: &str, path: &str, header: &str) -> bool {
		let h: Vec<(String, String)> = header
			.split_once(": ")
			.map(|(k, v)| (k.to_string(), v.to_string()))
			.into_iter()
			.collect();
		a.allow(method, path, &h)
	}

	#[test]
	fn any_key_opens_every_route() {
		let a = keys(&["one", "two"]);
		for path in ["/v1/messages?beta=true", "/v1/chat/completions", "/mcp"] {
			for h in [
				"x-api-key: one",
				"x-api-key: two",
				"authorization: Bearer one",
				"authorization: bearer  two",
			] {
				assert!(allow(&a, "POST", path, h), "{path} {h}");
			}
			for h in [
				"",
				"x-api-key: ",
				"x-api-key: on",
				"x-api-key: onee",
				"x-api-key: One",
				"x-api-key: one,two",
				"authorization: one",
				"authorization: Basic one",
				"authorization: Bearer ",
				"x-other: one",
			] {
				assert!(!allow(&a, "POST", path, h), "{path} {h}");
			}
		}
	}

	#[test]
	fn a_wrong_header_does_not_spoil_a_right_one() {
		let h = [("x-api-key", "dummy"), ("authorization", "Bearer one")]
			.map(|(k, v)| (k.to_string(), v.to_string()));
		assert!(keys(&["one"]).allow("POST", "/v1/messages", &h));
	}

	#[test]
	fn open_routes() {
		let a = keys(&["one"]);
		for path in ["/health", "/health?x=1", "/.well-known/opencode"] {
			assert!(allow(&a, "GET", path, ""), "{path}");
			assert!(!allow(&a, "POST", path, ""), "{path}");
		}
		assert!(allow(&a, "OPTIONS", "/mcp", ""));
		for path in ["/v1/models", "/models", "/props", "/mcp", "/health/", "/"] {
			assert!(!allow(&a, "GET", path, ""), "{path}");
		}
	}

	#[test]
	fn no_keys_no_check() {
		assert!(allow(&ApiKeys::default(), "POST", "/v1/messages", ""));
	}

	#[test]
	fn unusable_keys_are_errors() {
		let mut a = ApiKeys::default();
		for k in ["", " ", "a b", "a\r\nb", "schl\u{fc}ssel"] {
			assert!(a.add(k).is_err(), "{k:?}");
		}
		assert!(a.is_empty());
		a.add("secret").unwrap();
		a.add("secret").unwrap();
		assert_eq!(format!("{a:?}"), "ApiKeys(1)");
	}
}
