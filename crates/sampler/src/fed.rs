//! What an engine is fed to verify drafts, and which of it the text takes.

/// The tokens of a call that verifies drafts. The first one is certain, every other one, a draft, is a guess at
/// what follows an earlier one: the one before it if this is a text, any of them if it is a tree.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fed {
	pub ids: Vec<u32>,
	/// of each token but the first the place of the one it follows
	after: Vec<usize>,
}

impl Fed {
	/// Each follows the one before it.
	pub fn text(ids: Vec<u32>) -> Fed {
		let after = (0..ids.len().saturating_sub(1)).collect();
		Fed { ids, after }
	}

	/// Token i + 1 follows the earlier one at `after`[i].
	pub fn tree(ids: Vec<u32>, after: Vec<usize>) -> Fed {
		let earlier = after.iter().enumerate().all(|(i, &a)| a <= i);
		assert!(ids.len() == after.len() + 1 && earlier, "no tree of drafts");
		Fed { ids, after }
	}

	pub fn after(&self) -> &[usize] {
		&self.after
	}

	pub fn is_text(&self) -> bool {
		in_place(&self.after)
	}

	/// The place of the draft `token` that follows the token at `at`.
	pub fn next(&self, at: usize, token: u32) -> Option<usize> {
		let all = self.after.iter().zip(&self.ids[self.ids.len().min(1)..]);
		let found = all.into_iter().position(|(&a, &t)| (a, t) == (at, token));
		found.map(|i| i + 1)
	}
}

/// Whether the rows `path` that a text takes are the first ones of their call, so that they are where they
/// belong.
pub fn in_place(path: &[usize]) -> bool {
	path.iter().enumerate().all(|(i, &r)| i == r)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_text_is_walked_token_by_token() {
		let f = Fed::text(vec![7, 8, 8, 9]);
		assert!(f.is_text());
		assert_eq!((f.next(0, 8), f.next(1, 8)), (Some(1), Some(2)));
		assert_eq!((f.next(0, 9), f.next(3, 9)), (None, None));
		assert_eq!(Fed::text(vec![7]).next(0, 7), None);
		assert_eq!(Fed::default().next(0, 7), None);
	}

	#[test]
	fn a_tree_is_walked_along_its_branches() {
		// 1 -> 2 -> 3, 1 -> 4 -> 3 -> 5
		let f = Fed::tree(vec![1, 2, 3, 4, 3, 5], vec![0, 1, 0, 3, 4]);
		assert!(!f.is_text());
		let mut path = vec![0];
		for t in [4, 3, 5, 6] {
			path.extend(f.next(path[path.len() - 1], t));
		}
		assert_eq!(path, [0, 3, 4, 5]);
		assert!(!in_place(&path) && in_place(&[0, 1, 2]));
		assert_eq!(f.next(1, 3), Some(2));
	}
}
