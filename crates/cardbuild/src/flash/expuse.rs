//! Which routed experts should be in VRAM during decode: a fixed set against
//! sets that follow the text, simulated on the routing of reference points
//! ([`super::refpts`]). An expert is numbered `layer * experts + expert`.
//!
//! The simulated engine learns a token's routing when the token is done and
//! exchanges experts before the next one, as it would without stopping the
//! card inside a token. A read of an expert outside the set is a miss.

/// How the set is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Policy {
	/// the experts with the largest prior
	Fixed,
	/// the largest prior and use in the prompt, then fixed
	Prompt,
	/// the most used experts of the decoded tokens themselves: what no
	/// fixed set can beat
	Hindsight,
	/// every missed expert replaces the one not used for longest
	Recent,
	/// a missed expert replaces the one with the lowest score, if its own is
	/// higher: uses that lose half their weight every so many tokens, plus
	/// the prior
	Decayed(f64),
}

/// Means per decoded token, but for `refill`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Use {
	/// reads of experts outside the set
	pub misses: f64,
	/// experts exchanged while decoding
	pub swaps: f64,
	/// experts exchanged between prompt and decode, against the prior's set
	pub refill: usize,
}

/// The weight of the prior in a score, in tokens.
const PRIOR: f64 = 256.0;

/// The `n` largest scores, the lower number first among equals.
fn best(score: &[f64], n: usize) -> Vec<bool> {
	let mut i: Vec<usize> = (0..score.len()).collect();
	i.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
	let mut r = vec![false; score.len()];
	i[..n].iter().for_each(|&e| r[e] = true);
	r
}

/// Decode the tokens from `from` on with room for `room` experts. `reads`:
/// per token the experts it reads, `prior`: per expert its reads per token of
/// other texts.
pub fn simulate(
	reads: &[Vec<u32>],
	prior: &[f64],
	room: usize,
	from: usize,
	policy: Policy,
) -> Use {
	let count = |t: &[Vec<u32>]| {
		let mut c = vec![0f64; prior.len()];
		t.iter().flatten().for_each(|&e| c[e as usize] += 1.0);
		c
	};
	let (prompt, decoded) = reads.split_at(from);
	let with_prior =
		|c: &[f64]| -> Vec<f64> { c.iter().zip(prior).map(|(c, p)| c + PRIOR * p).collect() };
	let fixed = best(prior, room);
	// scores by which a set changes, without the prior's part
	let mut score = vec![0f64; prior.len()];
	let keep = match policy {
		Policy::Decayed(half) => 0.5f64.powf(1.0 / half),
		_ => 1.0,
	};
	for (t, r) in prompt.iter().enumerate() {
		match policy {
			Policy::Recent => r.iter().for_each(|&e| score[e as usize] = (t + 1) as f64),
			Policy::Decayed(_) => {
				score.iter_mut().for_each(|s| *s *= keep);
				r.iter().for_each(|&e| score[e as usize] += 1.0);
			}
			_ => {}
		}
	}
	let mut set = match policy {
		Policy::Fixed => fixed.clone(),
		Policy::Prompt => best(&with_prior(&count(prompt)), room),
		Policy::Hindsight => best(&count(decoded), room),
		// the prior decides among the experts the prompt did not use
		Policy::Recent => best(
			&score
				.iter()
				.zip(prior)
				.map(|(s, p)| s + p / (1.0 + p))
				.collect::<Vec<_>>(),
			room,
		),
		Policy::Decayed(_) => best(&with_prior(&score), room),
	};
	let refill = set.iter().zip(&fixed).filter(|(a, b)| **a && !**b).count();
	let (mut misses, mut swaps) = (0usize, 0usize);
	for (t, r) in decoded.iter().enumerate() {
		let miss: Vec<usize> = r.iter().map(|&e| e as usize).filter(|&e| !set[e]).collect();
		misses += miss.len();
		let pseudo = match policy {
			Policy::Recent => {
				r.iter()
					.for_each(|&e| score[e as usize] = (from + t + 1) as f64);
				0.0
			}
			Policy::Decayed(_) => {
				score.iter_mut().for_each(|s| *s *= keep);
				r.iter().for_each(|&e| score[e as usize] += 1.0);
				PRIOR
			}
			_ => continue,
		};
		let value = |e: usize| score[e] + pseudo * prior[e];
		for e in miss {
			let out = (0..set.len())
				.filter(|&i| set[i])
				.min_by(|&a, &b| value(a).total_cmp(&value(b)));
			if let Some(out) = out.filter(|&o| value(o) < value(e)) {
				set[out] = false;
				set[e] = true;
				swaps += 1;
			}
		}
	}
	let n = decoded.len().max(1) as f64;
	Use {
		misses: misses as f64 / n,
		swaps: swaps as f64 / n,
		refill,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn sets_follow_the_text() {
		// four experts, room for two; the prior favours 0 and 1, the prompt
		// uses 2 and 3, the decoded tokens 2, then 0 for good
		let prior = [0.9, 0.8, 0.1, 0.0];
		let mut reads = vec![vec![2u32, 3]; 1000];
		reads.extend(vec![vec![2]; 10]);
		reads.extend(vec![vec![0]; 90]);
		let go = |p| simulate(&reads, &prior, 2, 1000, p);
		assert_eq!(
			go(Policy::Fixed),
			Use {
				misses: 0.1,
				swaps: 0.0,
				refill: 0
			}
		);
		assert_eq!(
			go(Policy::Prompt),
			Use {
				misses: 0.9,
				swaps: 0.0,
				refill: 2
			}
		);
		assert_eq!(go(Policy::Hindsight).misses, 0.0);
		// one miss, then 0 takes the place of 3
		assert_eq!(
			go(Policy::Recent),
			Use {
				misses: 0.01,
				swaps: 0.01,
				refill: 2
			}
		);
		// a short memory never outweighs this prior, a long one keeps the
		// prompt's experts
		assert_eq!(go(Policy::Decayed(16.0)), go(Policy::Fixed));
		assert_eq!(go(Policy::Decayed(1e6)), go(Policy::Prompt));
	}
}
