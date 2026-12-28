//! Calls of a few positions whose rows are a tree of drafts (`tree.glsl`): each row follows an earlier one.
//!
//! A row's position is that of the call's first one plus its depth, and its keys and values stand where its
//! number puts them. Attention sees a row's own path in the order of its positions, a delta-net goes along each
//! path from the state before the call (`walk.glsl`). So a row's logits are those of the plain text bit by
//! bit. Then the text takes a path ([`Layers::keep_path`]), and [`Layers::undo`] makes the state that of the
//! path.

use super::*;

/// Rows that the tables have room for, and that a walk's bytes can name.
const ROWS: usize = 32;
const WALKED: usize = 16;
/// Words of [`Layers::shape`]'s table (`tree.glsl`), of what [`Layers::keep_path`] notes behind it
/// (`mu_move.glsl`), of a walk (`walk.glsl`), and of all: the walks of the call and of the path are last.
const SHAPE: usize = 1 + ROWS + ROWS * ROWS;
const MOVES: usize = 2 + ROWS;
const WALK: usize = 1 + WALKED / 4;
pub(super) const TREE: usize = SHAPE + MOVES + 2 * WALK;

/// What stays of the last call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stays {
	All,
	/// so many of its first rows
	First(usize),
	/// the rows that [`Layers::keep_path`] noted
	Path,
}

/// Steps over the rows of a tree, of which row i + 1 follows the earlier row `after`[i]: every row behind the one
/// it follows. A step's bits are `walk.glsl`'s. Of the rows behind another one that with the most rows behind it
/// comes last, so for 16 rows no more than 3 states are kept at once.
fn walk(after: &[usize]) -> Vec<u8> {
	let n = after.len() + 1;
	let mut size = vec![1; n];
	for (row, &a) in (1..n).zip(after).rev() {
		size[a] += size[row];
	}
	let mut kids = vec![Vec::new(); n];
	for (row, &a) in (1..n).zip(after) {
		kids[a].push(row);
	}
	let mut steps = Vec::with_capacity(n);
	// rows to come, the next one last: the place that a row starts from, those in use when it does
	let mut open = vec![(0, 0, 0)];
	while let Some((row, from, used)) = open.pop() {
		let kids = &mut kids[row];
		kids.sort_by_key(|&k| std::cmp::Reverse(size[k]));
		let own = if kids.len() > 1 { used + 1 } else { 0 };
		steps.push((row | from << 4 | own << 6) as u8);
		// (the first one goes on from the registers; the last one is done with the place)
		let last = kids.len().saturating_sub(1);
		open.extend(kids.iter().enumerate().map(|(i, &k)| {
			let from = if i == last { 0 } else { own };
			(k, from, if i == 0 { used } else { own })
		}));
	}
	steps
}

/// The steps `s` as the kernels read them.
fn write_walk(to: &mut [u32], s: &[u8]) {
	to.fill(0);
	to[0] = s.len() as u32;
	for (i, &b) in s.iter().enumerate() {
		to[1 + i / 4] |= (b as u32) << (i % 4 * 8);
	}
}

impl Layers {
	fn table(&self) -> u64 {
		self.tree.map_or(0, |t| t.addr)
	}

	/// Whether calls may be trees.
	pub fn may_fork(&self) -> bool {
		self.tree.is_some()
	}

	/// If the next call takes other kernels than a text: how many states of a delta-net it keeps at once, which is
	/// not 0 for a tree.
	pub fn forks(&self) -> usize {
		let Some(t) = self.tree.filter(|_| self.has_deltas()) else {
			return 0;
		};
		let (shape, more) = t.slice::<u32>(TREE).split_at(SHAPE);
		if shape[0] == 0 {
			return 0;
		}
		let steps = more[MOVES + 1..][..WALK - 1].iter();
		let places = steps.flat_map(|w| w.to_le_bytes()).map(|b| b >> 6);
		places.max().unwrap_or(0) as usize
	}

	/// Where the kernels find how the rows of `c` follow each other, 0 if they are a text.
	pub(super) fn shape_of(&self, c: Call) -> u64 {
		// (Muse-Glimmer's look themselves whether they do)
		let any = c.n <= self.dm.few && (c.fork > 0 || !self.has_deltas());
		if any {
			self.table()
		} else {
			0
		}
	}

	/// The walk over the rows of a call, or over those that stay of it.
	pub(super) fn walk_at(&self, stay: bool) -> u64 {
		self.table() + 4 * (SHAPE + MOVES + stay as usize * WALK) as u64
	}

	/// How the rows of the next call of a few positions in slot 0 follow each other: row i + 1 is behind the
	/// earlier row `after`[i]. Without any, each is behind the one before it. No job may be running.
	pub fn shape(&self, after: &[usize]) {
		let Some(t) = self.tree else { return };
		let (t, more) = t.slice::<u32>(TREE).split_at_mut(SHAPE);
		if after.iter().enumerate().all(|(i, &a)| i == a) {
			t[0] = 0;
			return;
		}
		assert!(
			after.len() < self.dm.few,
			"{} rows of a tree",
			after.len() + 1
		);
		let (n, rest) = t.split_at_mut(1);
		let (depth, path) = rest.split_at_mut(ROWS);
		n[0] = after.len() as u32 + 1;
		(depth[0], path[0]) = (0, 0);
		for (row, &a) in (1..).zip(after) {
			assert!(a < row, "row {row} behind row {a}");
			let d = depth[a] as usize + 1;
			depth[row] = d as u32;
			path.copy_within(a * ROWS..a * ROWS + d, row * ROWS);
			path[row * ROWS + d] = row as u32;
		}
		if self.has_deltas() {
			write_walk(&mut more[MOVES..][..WALK], &walk(after));
		}
	}

	/// Of the last call, whose first row was position `pos`, the text took the rows `path`, not all in their
	/// places; [`Layers::undo`] is to bring them there. No job may be running.
	pub fn keep_path(&self, pos: usize, path: &[usize]) {
		let t = self.tree.expect("a tree");
		let t = &mut t.slice::<u32>(TREE)[SHAPE..];
		(t[0], t[1]) = (pos as u32, path.len() as u32);
		for (to, &row) in t[2..].iter_mut().zip(path) {
			*to = row as u32;
		}
		if self.has_deltas() {
			let steps: Vec<u8> = path.iter().map(|&row| row as u8).collect();
			write_walk(&mut t[MOVES + WALK..], &steps);
		}
	}

	/// What [`Layers::keep_path`] noted, for the keys and values of the model and its drafter: two steps, the
	/// second one for pages in RAM.
	pub(super) fn moves(&self) -> Steps<'_> {
		let at = self.table() + 4 * SHAPE as u64;
		let tables = self.tables_of_moves().into_iter();
		let mut s: Vec<_> = tables
			.map(|(tab, layers, most)| {
				let p = push(&[tab, at], &[most as u32]);
				self.d(Kernel::Move, p, layers * self.dm.hkv, 1)
			})
			.collect();
		if let Some((ring, heads)) = self.ring_of_moves() {
			s.push(self.d(Kernel::MoveRing, push(&[ring, at], &[]), heads, 1));
		}
		vec![("move", s), ("move", self.stores(at, self.dm.few))]
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Goes along `walk` as the kernels do: every row must start from the state of the one it follows.
	fn check(after: &[usize]) {
		let s = walk(after);
		let (mut kept, mut state, mut seen) = ([usize::MAX; 3], usize::MAX, vec![false; s.len()]);
		for &b in &s {
			let (row, from, to) = ((b & 15) as usize, (b >> 4 & 3) as usize, (b >> 6) as usize);
			if from > 0 {
				state = kept[from - 1];
			}
			let want = if row == 0 { usize::MAX } else { after[row - 1] };
			assert_eq!(state, want, "row {row} of {after:?}: {s:?}");
			assert!(!std::mem::replace(&mut seen[row], true));
			state = row;
			if to > 0 {
				kept[to - 1] = row;
			}
		}
		assert!(seen.iter().all(|&s| s) && s.len() == after.len() + 1);
	}

	#[test]
	fn a_walk_starts_every_row_where_it_belongs() {
		check(&[]);
		check(&(0..15).collect::<Vec<_>>());
		check(&[0; 15]);
		// two of each, down to the leaves: the most states at once
		check(&(0..15).map(|i| i / 2).collect::<Vec<_>>());
		let mut x = 1u32;
		for _ in 0..20_000 {
			let mut any = |n: usize| {
				x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
				(x >> 8) as usize % n
			};
			let n = any(16);
			let near = any(3) == 0;
			let after: Vec<usize> = (0..n)
				.map(|i| {
					if near {
						i - any(i.min(2) + 1)
					} else {
						any(i + 1)
					}
				})
				.collect();
			check(&after);
		}
	}
}
