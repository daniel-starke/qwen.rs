//! What the model is asked: one image, then an instruction.

use tokenizer::Tokenizer;
use vision::Grid;

/// What to read from an image. The model knows the first three by these words, and a form by the shape of
/// its JSON.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Task {
	/// a whole page in Markdown: its regions are found first, and each one is read by its kind
	Page,
	/// running text, with formulas in LaTeX; the model leaves out tables among it
	#[default]
	Text,
	/// a table, in HTML
	Table,
	/// a formula, in LaTeX
	Formula,
	/// a JSON object whose empty values the model fills in
	Form(String),
	/// an instruction as it is
	Free(String),
}

impl Task {
	pub const NAMES: [&'static str; 4] = ["page", "text", "table", "formula"];

	/// The task of this name.
	pub fn of(name: &str) -> Option<Task> {
		match name {
			"page" => Some(Task::Page),
			"text" => Some(Task::Text),
			"table" => Some(Task::Table),
			"formula" => Some(Task::Formula),
			_ => None,
		}
	}

	/// The instruction.
	pub fn words(&self) -> String {
		match self {
			// (a page has no words of its own: its regions have)
			Task::Page | Task::Text => "Text Recognition:".into(),
			Task::Table => "Table Recognition:".into(),
			Task::Formula => "Formula Recognition:".into(),
			// (as the model was trained: "give what the image says in this JSON format")
			Task::Form(json) => format!("请按下列JSON格式输出图中信息:\n{}", json.trim()),
			Task::Free(t) => t.clone(),
		}
	}
}

/// A prompt's tokens; those of the image are `image` from `from` on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
	pub ids: Vec<u32>,
	pub from: usize,
	/// rows and columns of the image's tokens
	pub grid: [usize; 2],
}

impl Prompt {
	/// The chat template's text of one user turn with an image on `g` and the task's instruction.
	pub fn new(t: &Tokenizer, image: u32, g: &Grid, task: &Task) -> Prompt {
		let mut ids = t.encode("[gMASK]<sop><|user|>\n<|begin_of_image|>");
		let from = ids.len();
		ids.resize(from + g.tokens(), image);
		ids.extend(t.encode("<|end_of_image|>"));
		// (words of the caller's are never control tokens)
		ids.extend(t.encode_plain(&task.words()));
		ids.extend(t.encode("<|assistant|>\n"));
		Prompt {
			ids,
			from,
			grid: [g.mh, g.mw],
		}
	}

	/// Where the tokens are in time, by row and by column, and the position of the token behind the last
	/// one. An image's tokens share the time of its first one, and the text goes on behind its longer side.
	pub fn positions(&self) -> (Vec<[u32; 3]>, u32) {
		let [rows, cols] = self.grid;
		let (from, n) = (self.from as u32, rows * cols);
		let after = from + rows.max(cols) as u32;
		let of = |i: usize| match i.checked_sub(self.from) {
			None => [i as u32; 3],
			Some(k) if k < n => [from, from + (k / cols) as u32, from + (k % cols) as u32],
			Some(k) => [after + (k - n) as u32; 3],
		};
		let all: Vec<_> = (0..self.ids.len()).map(of).collect();
		let next = after + (self.ids.len() - self.from - n) as u32;
		(all, next)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn an_image_has_rows_and_columns() {
		let p = Prompt {
			ids: vec![0; 5 + 11 * 14 + 7],
			from: 5,
			grid: [11, 14],
		};
		let (at, next) = p.positions();
		// (as `get_rope_index` has them)
		assert_eq!((at[4], at[5], at[6]), ([4; 3], [5; 3], [5, 5, 6]));
		assert_eq!((at[5 + 14], at[5 + 153]), ([5, 6, 5], [5, 15, 18]));
		assert_eq!((at[159], at[165], next), ([19; 3], [25; 3], 26));
	}

	#[test]
	fn a_form_keeps_its_json() {
		let t = Task::Form("{\"name\": \"\"}\n".into());
		assert!(t.words().ends_with(":\n{\"name\": \"\"}"));
		for n in Task::NAMES {
			assert!(Task::of(n).is_some());
		}
	}
}
