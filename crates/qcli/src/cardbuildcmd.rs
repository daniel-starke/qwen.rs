//! `qcli BF16_DIR --card-build OUT ...`: build a chat model for the discrete
//! GPU from its BF16 checkpoint (`cardbuild`).

/// Run the build; the process exit code.
pub fn main(src: &str, args: &[String]) -> i32 {
	if !cardbuild::is_checkpoint(src) {
		eprintln!("error: {src} is not a checkpoint directory (no model.safetensors.index.json)");
		return 2;
	}
	let mut o = cardbuild::Options::new(src, "");
	let mut it = args.iter();
	while let Some(a) = it.next() {
		let mut val = |what: &str| -> String {
			it.next().cloned().unwrap_or_else(|| {
				eprintln!("error: {what} needs a value");
				std::process::exit(2)
			})
		};
		match a.as_str() {
			"--card-build" => o.out = val("--card-build").into(),
			"--card-drafter" => o.drafter = Some(val("--card-drafter").into()),
			"--card-steps" => {
				o.steps = val("--card-steps")
					.split(',')
					.map(|s| s.to_string())
					.collect()
			}
			"--card-no-gpu" => o.gpu = false,
			a => {
				eprintln!("error: unknown option {a} (with --card-build)");
				return 2;
			}
		}
	}
	if o.out.as_os_str().is_empty() {
		eprintln!("error: --card-build needs the output directory");
		return 2;
	}
	match cardbuild::build(&o) {
		Ok(()) => 0,
		Err(e) => {
			eprintln!("error: {e}");
			1
		}
	}
}
