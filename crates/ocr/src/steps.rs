//! Steps of dispatches that a model's passes are made of, and running them.

use offload::card::{Card, Disp, Job};

/// Dispatches that may run at the same time, by a name for their share of the time.
pub type Steps<'a> = Vec<(&'static str, Vec<Disp<'a>>)>;

/// Whether the time of each step is wanted (`QWEN_CARD_SHARES`).
pub fn marks() -> bool {
	std::env::var_os("QWEN_CARD_SHARES").is_some_and(|v| v != "0")
}

/// Print the seconds of steps by name, those of the model `who`.
pub fn report<'a>(who: &str, steps: impl Iterator<Item = (&'a str, f64)>) {
	let mut all: Vec<(&str, f64, usize)> = Vec::new();
	for (n, t) in steps {
		match all.iter_mut().find(|a| a.0 == n) {
			Some(a) => (a.1, a.2) = (a.1 + t, a.2 + 1),
			None => all.push((n, t, 1)),
		}
	}
	all.sort_by(|a, b| b.1.total_cmp(&a.1));
	for (n, t, k) in all {
		eprintln!("  [{who}] {n:12} {:8.3} ms, {k} steps", 1e3 * t);
	}
}

/// Run `parts` in this order, `group` of them a job; `who`: the model, for the times.
pub fn run(card: &Card, who: &str, parts: Vec<Steps>, group: usize) -> Result<(), String> {
	run_when(card, who, parts, group, &|_| Ok(()))
}

/// [`run`], but `ready(i)` returns once part `i` and those before it may run.
pub fn run_when(
	card: &Card,
	who: &str,
	parts: Vec<Steps>,
	group: usize,
	ready: &dyn Fn(usize) -> Result<(), String>,
) -> Result<(), String> {
	let marks = marks();
	let mut jobs: Vec<(Job, Vec<&str>)> = Vec::new();
	let mut send = || -> Result<(), String> {
		for (i, p) in parts.chunks(group).enumerate() {
			let steps: Vec<&[Disp]> = p.iter().flatten().map(|s| &s.1[..]).collect();
			let j = card.record_chain(&steps, 1, marks)?;
			ready(i * group + p.len() - 1)?;
			j.submit()?;
			jobs.push((j, p.iter().flatten().map(|s| s.0).collect()));
		}
		Ok(())
	};
	// whatever was sent must end before anything it uses goes away
	let mut done = send();
	for (j, _) in &jobs {
		done = j.wait().map(|_| ()).and(done);
	}
	done?;
	if marks {
		let mut all = Vec::new();
		for (j, names) in &jobs {
			all.extend(names.iter().copied().zip(j.marks()?));
		}
		report(who, all.into_iter());
	}
	Ok(())
}
