//! Reading a number of images on the card. The host's threads open them; the layout model finds the regions
//! of those that are whole pages, which the threads cut out. Images and regions go through the tower and the
//! prompt in groups, and are written together, as many as the VRAM has keys and values for. The tower works at
//! the same time as the rest, on a queue of its own: it waits for arithmetic, the texts for the VRAM.
//!
//! What an image's or a region's text is does not depend on the others.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use imgio::Image;
use offload::card::Card;
use offload::vram;
use tokenizer::Tokenizer;
use vision::Grid;

use crate::card::Kernels;
use crate::image;
use crate::job::{self, End, On, Options, Progress, Reply, REPLY_MOST};
use crate::layout::{self, Layout};
use crate::letters;
use crate::markdown::{self, Part};
use crate::prompt::{Prompt, Task};
use crate::regions::{self, Found, Piece, Region, Use};
use crate::text::{self, Seq, Text};
use crate::tower;
use crate::weights::{InVram, Stored, Weights};

/// VRAM left to the desktop.
const RESERVE: u64 = 512 << 20;
/// VRAM of the tower, of prompts or of the layout model at work, besides the weights and what a call takes; and
/// what the tower takes beside the others.
const WORK: u64 = 700 << 20;
const BESIDE: u64 = 500 << 20;
/// Pages that an image must find free beyond its prompt's: it writes more in the end, and one that finds
/// none then starts again later.
const AHEAD: usize = 2;
/// Images that are ready or on their way before they are needed, and the threads for that.
const AHEAD_IMAGES: usize = 160;
const THREADS: usize = 8;
/// How long the job waits for the threads before it says how far it is, and hears whether it is to end.
const LOOK: Duration = Duration::from_millis(200);
/// Free places that prompts wait for, so that several go through together, unless there are no more prompts;
/// and texts that are enough for the card while the tower waits for more images to look at together.
const TOGETHER: usize = 8;
const BUSY: usize = text::SEQS / 2;
/// Pixels around a region that are read with it, so that no letter at its edge is cut.
const MARGIN: usize = 2;
/// Lines of a piece of a very long text, whose pieces are written at the same time: else it is written alone in
/// the end. Shorter pieces are no faster, and the model leaves out accents if it sees few lines.
const LINES: usize = 36;
/// Regions of a page are shown as large as if its longer side had so many pixels (a page at 200 dots an
/// inch), but no more than so many times larger than they are.
const LARGE: f64 = 2200.0;
const ZOOM: f64 = 3.0;
/// The time of a call without drafts by that of one draft more for each text, and how far back a text's
/// drafts count: each call's weigh so much of the next one's.
const CALL: f32 = 5.3;
const FADE: f32 = 0.95;
/// A reply whose last so many tokens are one piece of text again and again has come to a loop, or so many
/// where the piece is of a table, which may have many empty rows; and the longest such piece.
const LOOP: usize = 1024;
const LOOP_TABLE: usize = 4096;
const UNIT: usize = 256;

/// A reply and a prompt have their places in time.
const _: () = assert!(REPLY_MOST + text::PROMPT <= text::TIMES);

/// The model in RAM, and the one that finds the regions of a page. They take VRAM only while they read.
pub struct Model {
	w: Weights,
	layout: Option<Stored>,
	tokenizer: Tokenizer,
}

impl Run<'_> {
	/// These wait for VRAM; what takes long comes first.
	fn wait(&mut self, seen: Vec<Reading>) {
		self.waiting.extend(seen);
		let waiting = self.waiting.make_contiguous();
		waiting.sort_by_key(|r| std::cmp::Reverse(r.long()));
	}
}

/// An image to read: a page as a whole or one of its regions.
#[derive(Clone)]
struct Unit {
	page: usize,
	/// which of the page's parts it is, and which piece of that
	part: usize,
	piece: usize,
	task: Task,
}

/// An image that is ready for the tower.
struct Prepared {
	unit: Unit,
	prompt: Prompt,
	grid: Grid,
	/// as [`tower::Input`] has them
	patches: Vec<u16>,
}

/// An image that is being read, or was, and starts again for want of VRAM.
struct Reading {
	unit: Unit,
	prompt: Prompt,
	embeddings: Vec<f32>,
	said: Vec<u32>,
	luck: Luck,
}

/// How the drafts of a text have turned out: the right ones, and those that were looked at.
#[derive(Clone, Copy)]
struct Luck(f32, f32);

/// A region to cut out of its page.
struct Cut {
	unit: Unit,
	image: Arc<Image>,
	area: [usize; 4],
	/// whether it may be read in pieces
	runs: bool,
}

/// A page before its regions are known.
struct Opened {
	page: usize,
	image: Arc<Image>,
	/// as the layout model takes it
	small: Vec<u8>,
}

/// What is made of a page.
#[derive(Default)]
struct Page {
	/// its regions if it was taken apart, and what the pieces of each one say
	regions: Vec<Region>,
	replies: Vec<Vec<Said>>,
	/// width and height, and what the regions say, once all are read
	size: [usize; 2],
	parts: Vec<Part>,
	/// images that are not read yet
	left: usize,
	done: Option<Result<Reply, String>>,
}

/// What a piece of a region says, once it is read; and whether it goes on from the one before.
struct Said {
	goes_on: bool,
	reply: Option<Reply>,
}

/// What the threads have made.
enum Made {
	Page(Opened),
	/// the pieces of a page or of a region, and whether each one goes on from the one before
	Images(Vec<(Prepared, bool)>),
	/// a page, and why it cannot be read
	Failed(usize, String),
	/// a region that is too thin to say anything
	Nothing(Unit),
	/// a group of images with their embeddings
	Seen(Result<Vec<Reading>, String>),
}

/// The threads' work: pages are opened in their order, but regions that wait to be cut out come first.
struct Shop {
	state: Mutex<State>,
	changed: Condvar,
}

#[derive(Default)]
struct State {
	/// the next page to open
	next: usize,
	cuts: VecDeque<Cut>,
	made: VecDeque<Made>,
	/// pieces of work that threads are at
	busy: usize,
	/// images that are ready for the tower, and whether it is at some
	ready: Vec<Prepared>,
	looking: bool,
	/// images that wait for VRAM with their embeddings, and the texts that are written besides
	waiting: usize,
	active: usize,
	/// nobody wants any more
	over: bool,
}

/// What a thread does next.
enum Work {
	Open(usize),
	Cut(Cut),
}

impl State {
	/// Whether more images are on their way.
	fn coming(&self, all: usize) -> bool {
		self.busy > 0 || !self.cuts.is_empty() || !self.made.is_empty() || self.next < all
	}

	/// The images that the tower is to look at next, if `most` others do not wait already.
	fn group(&mut self, all: usize, most: usize) -> Option<Vec<Prepared>> {
		let rows = |p: &Prepared| p.grid.patches().next_multiple_of(16);
		let ready: usize = self.ready.iter().map(rows).sum();
		// (many at once are faster)
		let busy = self.active + self.waiting >= BUSY;
		if self.waiting >= most || (ready < tower::ROWS && busy && self.coming(all)) {
			return None;
		}
		// (what takes long comes first, else it is written alone in the end)
		self.ready
			.sort_by_key(|p| std::cmp::Reverse(long(&p.unit.task, p.grid.tokens())));
		let mut patches = 0;
		let fits = |p: &&Prepared| {
			patches += rows(p);
			patches <= tower::ROWS
		};
		let n = self.ready.iter().take_while(fits).count();
		let n = n.max(1).min(self.ready.len());
		Some(self.ready.drain(..n).collect()).filter(|g: &Vec<_>| !g.is_empty())
	}
}

impl Shop {
	fn lock(&self) -> MutexGuard<'_, State> {
		self.state.lock().unwrap_or_else(|e| e.into_inner())
	}

	/// A thread's work until there is no more of it.
	fn work(&self, all: usize, does: &(dyn Fn(Work) -> Made + Sync)) {
		loop {
			let work = {
				let idle = |s: &mut State| {
					let full = s.made.len() + s.busy >= AHEAD_IMAGES;
					let page = s.next < all && !full;
					// (a page that is open may still have regions to cut)
					!s.over && s.cuts.is_empty() && !page
				};
				let s = self.changed.wait_while(self.lock(), idle);
				let mut s = s.unwrap_or_else(|e| e.into_inner());
				if s.over {
					return;
				}
				s.busy += 1;
				match s.cuts.pop_front() {
					Some(c) => Work::Cut(c),
					None => {
						s.next += 1;
						Work::Open(s.next - 1)
					}
				}
			};
			let made = does(work);
			let mut s = self.lock();
			s.busy -= 1;
			s.made.push_back(made);
			self.changed.notify_all();
		}
	}

	/// The tower's thread until nobody wants any more: `look` makes the embeddings.
	fn watch(&self, all: usize, look: &dyn Fn(Vec<Prepared>) -> Result<Vec<Reading>, String>) {
		loop {
			let mut group = None;
			let idle = |s: &mut State| {
				group = s.group(all, text::SEQS);
				group.is_none() && !s.over
			};
			let s = self.changed.wait_while(self.lock(), idle);
			let mut s = s.unwrap_or_else(|e| e.into_inner());
			let Some(group) = group.filter(|_| !s.over) else {
				return;
			};
			s.looking = true;
			drop(s);
			let seen = look(group);
			let mut s = self.lock();
			s.looking = false;
			s.made.push_back(Made::Seen(seen));
			self.changed.notify_all();
		}
	}

	/// The tower cannot work.
	fn fail(&self, e: String) {
		self.lock().made.push_back(Made::Seen(Err(e)));
		self.changed.notify_all();
	}

	/// Images for the tower.
	fn show(&self, some: impl Iterator<Item = Prepared>) {
		self.lock().ready.extend(some);
		self.changed.notify_all();
	}

	/// Tell the tower how many images wait and how many texts are written.
	fn tell(&self, waiting: usize, active: usize) {
		let mut s = self.lock();
		if (s.waiting, s.active) != (waiting, active) {
			(s.waiting, s.active) = (waiting, active);
			self.changed.notify_all();
		}
	}

	/// What is made so far; with `wait` at least something, unless nothing is on its way. None: it takes
	/// longer than [`LOOK`].
	fn take(&self, all: usize, wait: bool) -> Option<VecDeque<Made>> {
		let none = |s: &mut State| {
			let tower = s.looking || !s.ready.is_empty();
			wait && s.made.is_empty() && (tower || s.coming(all))
		};
		let s = self.changed.wait_timeout_while(self.lock(), LOOK, none);
		let (mut s, late) = s.unwrap_or_else(|e| e.into_inner());
		self.changed.notify_all();
		(!late.timed_out()).then(|| std::mem::take(&mut s.made))
	}

	fn cut(&self, all: Vec<Cut>) {
		self.lock().cuts.extend(all);
		self.changed.notify_all();
	}

	fn end(&self) {
		self.lock().over = true;
		self.changed.notify_all();
	}
}

/// What a job works with.
struct Run<'a> {
	/// the card, if the tower does not work beside the texts
	card: Option<&'a Card>,
	text: Text,
	layout: Option<Layout>,
	shop: &'a Shop,
	pages: Vec<Page>,
	/// pages whose regions are not known yet
	opened: VecDeque<Opened>,
	/// images with embeddings that wait for VRAM, and those that are read
	waiting: VecDeque<Reading>,
	active: Vec<(Reading, Seq)>,
	tokens: usize,
}

impl Model {
	/// Read the checkpoint of the directory `dir`, and that of the layout model from `layout`, which tasks
	/// of [`Task::Page`] need; `step(i, n)` comes before part `i` of `n`.
	pub fn load(
		dir: &Path,
		layout: Option<&Path>,
		step: &mut dyn FnMut(usize, usize),
	) -> Result<Model, String> {
		Ok(Model {
			layout: layout.map(layout::read).transpose()?,
			tokenizer: Tokenizer::from_hf_json(&dir.join("tokenizer.json"))?,
			w: Weights::read(dir, step)?,
		})
	}

	/// What each of the images `pages` says, or why it cannot be read. An error of the whole is one of the
	/// card's, or `on`'s.
	pub fn read(
		&self,
		pages: &[job::Page],
		o: &Options,
		on: On,
	) -> Result<Vec<Result<Reply, String>>, String> {
		if pages.is_empty() {
			return Ok(Vec::new());
		}
		let apart = pages.iter().any(|p| p.task == Task::Page);
		let layout = self.layout.as_ref().filter(|_| apart);
		if apart && layout.is_none() {
			return Err("pages with tables and pictures need the layout model".into());
		}
		let shop = Shop {
			state: Mutex::default(),
			changed: Condvar::new(),
		};
		let stop = AtomicBool::new(false);
		let does = |w: Work| match w {
			Work::Open(i) => self.open(i, &pages[i], o, &stop),
			Work::Cut(c) => {
				let unit = c.unit.clone();
				self.cut_out(c, o).map_or(Made::Nothing(unit), Made::Images)
			}
		};
		let all: Result<Vec<Page>, String> = std::thread::scope(|s| {
			// (all this is ready by the time the card is)
			for _ in 0..THREADS {
				s.spawn(|| shop.work(pages.len(), &does));
			}
			s.spawn(text::rotations);
			let mut read = || {
				let card = Card::with_side(None)?;
				let mut run = self.set_up(&card, layout, &shop, pages.len())?;
				if let Some(side) = card.aside().filter(|_| run.card.is_none()) {
					let t = &run.text;
					let (k, v, shop) = (t.kernels().clone(), t.v.clone(), &shop);
					// (the layout model does not wait for these weights)
					s.spawn(move || match v.fill(&side, &self.w.all) {
						Ok(()) => shop.watch(pages.len(), &|group| self.look(&side, &k, &v, group)),
						Err(e) => shop.fail(e),
					});
				}
				self.run(&mut run, o, on)?;
				Ok(run.pages)
			};
			let r = read();
			// (the threads end whatever became of it, also one that waits for a page of a PDF)
			stop.store(true, Ordering::Relaxed);
			shop.end();
			r
		});
		let mut all = all?;
		// (what stands around the text is known when all pages are)
		let parts = all
			.iter_mut()
			.map(|p| (p.size, std::mem::take(&mut p.parts)));
		let parts = markdown::settled(parts.collect());
		for (page, (p, parts)) in pages.iter().zip(all.iter_mut().zip(parts)) {
			if let Some(Ok(r)) = p.done.as_mut().filter(|_| !parts.is_empty()) {
				r.printed = markdown::printed(&parts);
				r.text = markdown::page(&parts, page.number);
			}
		}
		let lost = || Err("not read".to_string());
		let done = |p: Page| p.done.unwrap_or_else(lost);
		Ok(all.into_iter().map(done).collect())
	}

	/// The models on the card for a job of `n` pages.
	fn set_up<'a>(
		&self,
		card: &'a Card,
		layout: Option<&Stored>,
		shop: &'a Shop,
		n: usize,
	) -> Result<Run<'a>, String> {
		let mut kernels = text::kernels();
		kernels.extend(tower::kernels());
		let kernels = Kernels::new(card, &kernels)?;
		let left = card.vram().left(vram::reserve(RESERVE));
		let fixed = self.w.all.size() + layout.map_or(0, Stored::size) + Text::FIXED + WORK;
		let least = fixed + Text::bytes(&self.w.cfg, text::PROMPT + 2 * text::PAGE);
		if left < least {
			return Err(format!(
				"{:.1} GiB of VRAM are free, reading takes {:.1}",
				left as f64 / GIB,
				least as f64 / GIB
			));
		}
		let v = InVram::room(card, &self.w.all)?;
		let two = card.aside().is_some() && left >= least + BESIDE;
		let room = left - fixed - if two { BESIDE } else { 0 };
		if !two {
			v.fill(card, &self.w.all)?;
		}
		Ok(Run {
			card: (!two).then_some(card),
			text: Text::with(card, kernels, Arc::new(v), &self.w.cfg, room)?,
			layout: layout.map(|l| Layout::new(card, l)).transpose()?,
			shop,
			pages: (0..n).map(|_| Page::default()).collect(),
			opened: VecDeque::new(),
			waiting: VecDeque::new(),
			active: Vec::new(),
			tokens: 0,
		})
	}

	fn open(&self, page: usize, p: &job::Page, o: &Options, stop: &AtomicBool) -> Made {
		let made = || {
			let image = p.image.open(stop)?;
			if p.task == Task::Page {
				return Ok(Made::Page(Opened {
					page,
					small: regions::page(&image),
					image: Arc::new(image),
				}));
			}
			let unit = Unit {
				page,
				part: 0,
				piece: 0,
				task: p.task.clone(),
			};
			let zoom = if o.enlarge {
				letters::zoom(&image)
			} else {
				1.0
			};
			let one = self.prepare(&image, unit, zoom, o)?;
			Ok(Made::Images(vec![(one, false)]))
		};
		made().unwrap_or_else(|e| Made::Failed(page, e))
	}

	/// The pieces of a region.
	fn cut_out(&self, c: Cut, o: &Options) -> Result<Vec<(Prepared, bool)>, String> {
		let img = part_of(&c.image, c.area)?;
		let pieces = match c.runs {
			true => regions::pieces(&img, LINES),
			false => vec![Piece {
				top: 0,
				bottom: img.height,
				goes_on: false,
			}],
		};
		let one = |(piece, p): (usize, &Piece)| {
			let mut img = part_of(&img, [0, p.top, img.width, p.bottom])?;
			if pieces.len() > 1 {
				// (its last row is empty, or the first one of the last piece)
				fill(&mut img, zoom(&c.image), piece + 1 == pieces.len());
			}
			let unit = Unit {
				piece,
				..c.unit.clone()
			};
			Ok((self.prepare(&img, unit, zoom(&c.image), o)?, p.goes_on))
		};
		pieces.iter().enumerate().map(one).collect()
	}

	/// `zoom`: how much larger the model sees the image than it is.
	fn prepare(&self, img: &Image, unit: Unit, zoom: f64, o: &Options) -> Result<Prepared, String> {
		let [w, h] = [img.width, img.height].map(|n| (n as f64 * zoom).round() as usize);
		let grid = image::grid(w, h, o.image_tokens)?;
		let prompt = Prompt::new(&self.tokenizer, self.w.cfg.image, &grid, &unit.task);
		let most = text::PROMPT;
		if text::rows([prompt.ids.len()].into_iter()) > most {
			return Err(format!(
				"image and instruction have {} tokens, {most} are possible",
				prompt.ids.len()
			));
		}
		Ok(Prepared {
			patches: tower::halves(&image::patches(img, &grid)),
			unit,
			prompt,
			grid,
		})
	}

	fn run(&self, r: &mut Run, o: &Options, on: On) -> Result<(), String> {
		let most = o.reply.clamp(1, REPLY_MOST);
		let all = r.pages.len();
		loop {
			r.shop.tell(r.waiting.len(), r.active.len());
			if let Some(card) = r.card {
				self.see(r, card)?;
			}
			let idle = r.active.is_empty() && r.waiting.is_empty();
			self.sort(r, idle, o)?;
			while self.start(r)? {}
			on(Progress {
				done: r.pages.iter().filter(|p| p.done.is_some()).count(),
				all,
				tokens: r.tokens,
			})?;
			if r.active.is_empty() {
				if r.pages.iter().all(|p| p.done.is_some()) {
					return Ok(());
				}
				if !r.waiting.is_empty() {
					return Err("an image that finds no room".into());
				}
				continue;
			}
			self.write(r, most)?;
		}
	}

	/// Take what the threads have made: find the regions of some pages, and let the threads cut them out.
	fn sort(&self, r: &mut Run, wait: bool, o: &Options) -> Result<(), String> {
		let wait = wait && r.opened.is_empty();
		// (the job may have been canceled meanwhile)
		let Some(made) = r.shop.take(r.pages.len(), wait) else {
			return Ok(());
		};
		if wait && made.is_empty() && r.pages.iter().any(|p| p.done.is_none()) {
			return Err("a page got lost".into());
		}
		for m in made {
			match m {
				Made::Page(p) => r.opened.push_back(p),
				Made::Images(all) => {
					let Some(u) = all.first().map(|a| &a.0.unit) else {
						continue;
					};
					let page = &mut r.pages[u.page];
					if page.replies.is_empty() {
						(page.replies, page.left) = (vec![Vec::new()], 1);
					}
					// (a page that has failed is not read any more)
					if page.done.is_some() {
						continue;
					}
					page.left += all.len() - 1;
					page.replies[u.part] = all.iter().map(|a| Said::new(a.1)).collect();
					r.shop.show(all.into_iter().map(|a| a.0));
				}
				Made::Nothing(u) => {
					r.pages[u.page].replies[u.part] = vec![Said::new(false)];
					self.done(&mut r.pages, &u, &[], End::Done);
				}
				Made::Failed(page, e) => {
					r.pages[page].done.get_or_insert(Err(e));
				}
				Made::Seen(group) => {
					r.wait(group?);
				}
			}
		}
		if r.opened.is_empty() {
			return Ok(());
		}
		let n = r.opened.len().min(layout::TOGETHER);
		let some: Vec<Opened> = r.opened.drain(..n).collect();
		let small: Vec<&[u8]> = some.iter().map(|p| &p.small[..]).collect();
		let layout = r.layout.as_ref().ok_or("no layout model")?;
		let found = layout.find(&small, regions::WEAK, None)?;
		let mut cuts = Vec::new();
		for (p, found) in some.iter().zip(found) {
			cuts.extend(self.take_apart(&mut r.pages[p.page], p, &found, o));
		}
		r.shop.cut(cuts);
		Ok(())
	}

	/// The parts of the page `p` that are read.
	fn take_apart(&self, page: &mut Page, p: &Opened, found: &[Found], o: &Options) -> Vec<Cut> {
		let size = [p.image.width, p.image.height];
		let mut all = Vec::new();
		let cut = |part: usize, task: Task, area: [usize; 4], runs: bool| Cut {
			unit: Unit {
				page: p.page,
				part,
				piece: 0,
				task,
			},
			image: p.image.clone(),
			area,
			runs,
		};
		page.size = size;
		let regions = regions::merged(found, &p.image);
		let text = |r: &Region| !r.class.how().edge();
		for r in regions.iter().filter(|_| regions.iter().any(text)) {
			let task = match r.class.how() {
				Use::Number if !o.printed => None,
				Use::Leave => None,
				Use::Picture | Use::Header | Use::Footer | Use::Number => Some(Task::Text),
				Use::Read(task) => Some(task),
			};
			match task {
				None => continue,
				Some(task) => {
					let [a, b, c, d] = r.area;
					let area = [
						a.saturating_sub(MARGIN),
						b.saturating_sub(MARGIN),
						(c + MARGIN).min(size[0]),
						(d + MARGIN).min(size[1]),
					];
					all.push(cut(page.regions.len(), task, area, r.class.runs()));
				}
			}
			page.regions.push(*r);
		}
		if all.is_empty() {
			// (a line cut out of a page may have no region of its own)
			let whole = [0, 0, size[0], size[1]];
			all.push(cut(0, Task::Text, whole, false));
		}
		page.left = all.len();
		page.replies = all.iter().map(|_| Vec::new()).collect();
		all
	}

	/// The tower's work on the queue that the texts are written on, for as many as can be fed then.
	fn see(&self, r: &mut Run, card: &Card) -> Result<(), String> {
		loop {
			let most = text::SEQS - r.active.len();
			let Some(group) = r.shop.lock().group(r.pages.len(), most) else {
				return Ok(());
			};
			let seen = self.look(card, r.text.kernels(), &r.text.v, group)?;
			r.wait(seen);
			r.shop.tell(r.waiting.len(), r.active.len());
		}
	}

	/// The images `group` with their embeddings.
	fn look(
		&self,
		card: &Card,
		k: &Kernels,
		v: &InVram,
		group: Vec<Prepared>,
	) -> Result<Vec<Reading>, String> {
		let input: Vec<tower::Input> = group
			.iter()
			.map(|p| tower::Input {
				patches: &p.patches,
				grid: p.grid,
			})
			.collect();
		let all = tower::encode(card, k, v, self.w.cfg.blocks, &input)?;
		drop(input);
		let reading = |(p, embeddings): (Prepared, Vec<f32>)| Reading {
			unit: p.unit,
			prompt: p.prompt,
			embeddings,
			said: Vec::new(),
			luck: Luck::NEW,
		};
		Ok(group.into_iter().zip(all).map(reading).collect())
	}

	/// Feed the prompts of those that wait, the first ones first, as long as there is room; whether there
	/// were any.
	fn start(&self, r: &mut Run) -> Result<bool, String> {
		let places = text::SEQS - r.active.len();
		if places < TOGETHER.min(r.waiting.len()) {
			return Ok(false);
		}
		let (mut rows, mut free) = (0, r.text.left());
		let mut group = Vec::new();
		while let Some(w) = r.waiting.front() {
			let n = w.prompt.ids.len() + w.said.len();
			let need = n.div_ceil(text::PAGE) + AHEAD;
			rows += text::rows([n].into_iter());
			let room = r.active.len() + group.len() < text::SEQS;
			if !room || need > free || rows > text::PROMPT {
				break;
			}
			free -= need;
			group.extend(r.waiting.pop_front());
		}
		if group.is_empty() {
			return Ok(false);
		}
		// (one that starts again goes on behind what it has said)
		let prompts: Vec<Prompt> = group
			.iter()
			.map(|r| {
				let mut p = r.prompt.clone();
				p.ids.extend(&r.said);
				p
			})
			.collect();
		let t = &mut r.text;
		let mut seqs = group
			.iter()
			.map(|_| t.start())
			.collect::<Result<Vec<_>, _>>()?;
		let all: Vec<(&Prompt, &[f32])> = prompts
			.iter()
			.zip(&group)
			.map(|(p, r)| (p, &r.embeddings[..]))
			.collect();
		let first = t.prompts(&mut seqs, &all, &self.w)?;
		drop(all);
		for ((mut w, s), id) in group.into_iter().zip(seqs).zip(first) {
			if r.text.cfg.stops.contains(&id) {
				r.text.end(s);
				self.done(&mut r.pages, &w.unit, &w.said, End::Done);
				continue;
			}
			w.said.push(id);
			r.active.push((w, s));
		}
		Ok(true)
	}

	/// The next tokens of all images that are read, up to `most` each.
	fn write(&self, r: &mut Run, most: usize) -> Result<(), String> {
		let t = &mut r.text;
		// a call takes a page for each that is at the end of one: the last ones to come make room
		let k = match t.cfg.mtp {
			true => {
				let most = text::DRAFTS.min(text::FEW / r.active.len() - 1);
				drafts(r.active.iter().map(|a| a.0.luck), most)
			}
			false => 0,
		};
		let mut k = vec![k; r.active.len()];
		let wants = |all: &[(Reading, Seq)], k: &[usize]| {
			let each = all.iter().zip(k).map(|(a, &k)| a.1.wants(k));
			each.sum::<usize>()
		};
		while wants(&r.active, &k) > t.left() {
			if r.active.len() == 1 {
				return Err("no VRAM for the text of one image".into());
			}
			let Some((w, s)) = r.active.pop() else { break };
			k.pop();
			t.end(s);
			r.waiting.push_front(w);
		}
		let mut seqs: Vec<&mut Seq> = r.active.iter_mut().map(|a| &mut a.1).collect();
		let new = t.step(&mut seqs, &k)?;
		for i in (0..r.active.len()).rev() {
			r.active[i].0.luck.add(new[i].len() - 1, k[i]);
			let said = &mut r.active[i].0.said;
			let mut end = None;
			for &id in &new[i] {
				if t.cfg.stops.contains(&id) {
					end = Some(End::Done);
					break;
				}
				said.push(id);
				r.tokens += 1;
				if said.len() >= most {
					end = Some(End::Full);
					break;
				}
			}
			if end.is_none() {
				if let Some(n) = self.looped(said) {
					said.truncate(n);
					end = Some(End::Loop);
				}
			}
			if let Some(end) = end {
				let (w, s) = r.active.swap_remove(i);
				t.end(s);
				self.done(&mut r.pages, &w.unit, &w.said, end);
			}
		}
		Ok(())
	}

	/// An image says `said`; the last one of a page makes the page's reply.
	fn done(&self, pages: &mut [Page], u: &Unit, said: &[u32], end: End) {
		let page = &mut pages[u.page];
		if page.done.is_some() {
			return;
		}
		let mut one = self.reply(said, end);
		if let Task::Form(_) = u.task {
			one.text = unfenced(&one.text).to_string();
		}
		page.replies[u.part][u.piece].reply = Some(one);
		page.left -= 1;
		if page.left > 0 {
			return;
		}
		let (regions, replies) = (std::mem::take(&mut page.regions), &page.replies);
		let some = || replies.iter().flatten().filter_map(|s| s.reply.as_ref());
		let text = |all: &Vec<Said>| {
			let mut pieces = Vec::with_capacity(all.len());
			for s in all {
				pieces.extend(s.reply.iter().map(|r| (&r.text[..], s.goes_on)));
			}
			markdown::rejoined(&pieces)
		};
		let part = |(&region, all): (&Region, &Vec<Said>)| Part {
			region,
			text: text(all),
		};
		// (that of a page with regions is made of these in the end)
		let whole = match regions.is_empty() {
			true => replies.iter().map(text).collect(),
			false => String::new(),
		};
		page.parts = regions.iter().zip(replies).map(part).collect();
		// (the worst of its parts' ends)
		let ends = [End::Loop, End::Full];
		let end = ends.into_iter().find(|&e| some().any(|r| r.end == e));
		page.done = Some(Ok(Reply {
			text: whole,
			printed: None,
			tokens: some().map(|r| r.tokens).sum(),
			end: end.unwrap_or(End::Done),
		}));
	}

	/// The reply's text.
	fn reply(&self, said: &[u32], end: End) -> Reply {
		Reply {
			text: self.tokenizer.decode(said, true).trim().to_string(),
			tokens: said.len(),
			end,
			printed: None,
		}
	}

	/// How many of the tokens `said` to keep if they have come to a loop.
	fn looped(&self, said: &[u32]) -> Option<usize> {
		let (keep, unit, run) = repeats(said)?;
		let table = || {
			self.tokenizer
				.decode(&said[keep - unit..keep], true)
				.contains("<t")
		};
		(run >= LOOP_TABLE || !table()).then_some(keep)
	}
}

const GIB: f64 = (1u64 << 30) as f64;

/// How much larger the regions of `page` are shown than they are. The model misreads small letters in a
/// region that has nothing around it.
fn zoom(page: &Image) -> f64 {
	(LARGE / page.width.max(page.height) as f64).clamp(1.0, ZOOM)
}

impl Said {
	fn new(goes_on: bool) -> Said {
		Said {
			goes_on,
			reply: None,
		}
	}
}

impl Luck {
	/// That of running text, before anything is known.
	const NEW: Luck = Luck(3.0, 4.0);

	/// Of `k` drafts the first `right` ones were.
	fn add(&mut self, right: usize, k: usize) {
		let seen = right + (right < k) as usize;
		*self = Luck(self.0 * FADE + right as f32, self.1 * FADE + seen as f32);
	}
}

/// How many drafts a call has for each of these texts, `most` at most: as many as give the most tokens for
/// its time. A draft counts if all before it are right.
fn drafts(all: impl Iterator<Item = Luck> + Clone, most: usize) -> usize {
	let tokens = |k: usize| -> f32 {
		let of = |l: Luck| {
			let p = l.0 / l.1.max(1e-3);
			(0..=k as i32).map(|c| p.powi(c)).sum::<f32>()
		};
		all.clone().map(of).sum()
	};
	let rate = |k: usize| tokens(k) / (CALL + k as f32);
	(1..=most)
		.max_by(|&a, &b| rate(a).total_cmp(&rate(b)))
		.unwrap_or(most)
}

/// How much an image of so many tokens may have to say: about as much as it is large, a table more.
fn long(task: &Task, tokens: usize) -> usize {
	match task {
		Task::Table => 3 * tokens,
		_ => tokens,
	}
}

impl Reading {
	/// What it still has to say, about.
	fn long(&self) -> usize {
		let [h, w] = self.prompt.grid;
		long(&self.unit.task, h * w).saturating_sub(self.said.len())
	}
}

/// The pixels of `area` of `img`.
fn part_of(img: &Image, [a, b, c, d]: [usize; 4]) -> Result<Image, String> {
	if (a, b, c, d) == (0, 0, img.width, img.height) {
		return Ok(img.clone());
	}
	let row = |y: usize| &img.rgb[(y * img.width + a) * 3..(y * img.width + c) * 3];
	Image::from_rgb(c - a, d - b, (b..d).flat_map(row).copied().collect())
}

/// Repeat the last row of `img`, or its first one, until the model has it as high as it is: it sees whole
/// tokens, and a low image would be stretched for that, which costs accents.
fn fill(img: &mut Image, zoom: f64, first: bool) {
	let side = image::SIDE as f64 / zoom;
	let high = ((img.height as f64 / side).ceil() * side).round() as usize;
	let row = img.width * 3;
	let at = if first { 0 } else { img.rgb.len() - row };
	let more = img.rgb[at..at + row].repeat(high.saturating_sub(img.height));
	img.height += more.len() / row;
	img.rgb.splice(at..at, more);
}

/// A form's JSON without the marks of a code block, in which the model puts it.
fn unfenced(t: &str) -> &str {
	let inner = t.strip_prefix("```json").or(t.strip_prefix("```"));
	inner.map_or(t, |t| t.strip_suffix("```").unwrap_or(t).trim())
}

/// If the last [`LOOP`] tokens of `said` are one piece again and again: the tokens up to the end of the first
/// one, the piece's length, and the tokens of all of them.
fn repeats(said: &[u32]) -> Option<(usize, usize, usize)> {
	if said.len() < LOOP {
		return None;
	}
	(1..=UNIT).find_map(|p| {
		let same = said.iter().rev().zip(said.iter().rev().skip(p));
		let run = same.take_while(|(a, b)| a == b).count() + p;
		(run >= LOOP).then(|| (said.len() - run + p, p, run))
	})
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_loop_is_cut_behind_its_first_time() {
		let mut said: Vec<u32> = (0..50).collect();
		said.extend((0..LOOP - 7).map(|i| 100 + (i % 7) as u32));
		assert_eq!(repeats(&said), None);
		said.extend((0..7).map(|i| 100 + ((LOOP - 7 + i) % 7) as u32));
		assert_eq!(repeats(&said), Some((57, 7, LOOP)));
		// (a piece may begin anywhere)
		said.push(100 + (LOOP % 7) as u32);
		assert_eq!(repeats(&said), Some((57, 7, LOOP + 1)));
		said.push(1);
		assert_eq!(repeats(&said), None);
	}

	#[test]
	fn a_form_is_json_alone() {
		for t in ["{\"a\": 1}", "```json\n{\"a\": 1}\n```", "```\n{\"a\": 1}"] {
			assert_eq!(unfenced(t), "{\"a\": 1}");
		}
	}

	#[test]
	fn a_lucky_text_has_more_drafts() {
		let mut l = Luck::NEW;
		assert_eq!(drafts([l].into_iter(), 7), 3);
		(0..60).for_each(|_| l.add(5, 5));
		assert_eq!(drafts([l].into_iter(), 7), 7);
		assert_eq!(drafts([l; 60].into_iter(), 3), 3);
		(0..60).for_each(|_| l.add(0, 5));
		assert_eq!(drafts([l].into_iter(), 7), 1);
	}

	#[test]
	fn the_tower_has_the_longest_images_first() {
		let image = |part: usize, side: usize, task: Task| Prepared {
			unit: Unit {
				page: 0,
				part,
				piece: 0,
				task,
			},
			prompt: Prompt {
				ids: Vec::new(),
				grid: [0; 2],
				from: 0,
			},
			grid: image::grid(side, side, image::MOST).unwrap(),
			patches: Vec::new(),
		};
		let shop = Shop {
			state: Mutex::default(),
			changed: Condvar::new(),
		};
		let parts = |g: Vec<Prepared>| g.iter().map(|p| p.unit.part).collect::<Vec<_>>();
		assert!(shop.lock().group(1, 1).is_none());
		let some = [
			image(0, 280, Task::Text),
			image(1, 560, Task::Text),
			image(2, 420, Task::Table),
		];
		shop.show(some.into_iter());
		// (page 0 may have more, and there are texts enough; then nobody has room for more)
		shop.tell(0, BUSY);
		assert!(shop.lock().group(1, 1).is_none());
		shop.tell(1, 0);
		assert!(shop.lock().group(1, 1).is_none());
		std::thread::scope(|s| {
			s.spawn(|| shop.watch(1, &|g| Err(format!("{:?}", parts(g)))));
			shop.tell(0, 0);
			let made = shop.take(0, true).unwrap();
			assert!(matches!(&made[0], Made::Seen(Err(e)) if e == "[2, 1, 0]"));
			shop.end();
		});
		// more than go through together
		let n = tower::ROWS / image(0, 1400, Task::Text).grid.patches();
		shop.show((0..n + 2).map(|i| image(i, 1400, Task::Text)));
		assert_eq!(shop.lock().group(0, 1).map(parts), Some((0..n).collect()));
		assert_eq!(shop.lock().group(0, 1).map(parts), Some(vec![n, n + 1]));
	}

	#[test]
	fn all_pages_and_their_regions_are_made() {
		let shop = Shop {
			state: Mutex::default(),
			changed: Condvar::new(),
		};
		let img = Arc::new(Image::from_rgb(2, 2, (0..12).collect()).unwrap());
		let does = |w: Work| {
			std::thread::sleep(std::time::Duration::from_millis(1));
			match w {
				Work::Open(page) => Made::Page(Opened {
					page,
					image: img.clone(),
					small: Vec::new(),
				}),
				Work::Cut(c) => Made::Failed(c.unit.page, c.unit.part.to_string()),
			}
		};
		const ALL: usize = 150;
		let mut seen = vec![0; ALL];
		std::thread::scope(|s| {
			for _ in 0..4 {
				s.spawn(|| shop.work(ALL, &does));
			}
			while seen.iter().any(|&n| n < 3) {
				for m in shop.take(ALL, true).into_iter().flatten() {
					match m {
						Made::Page(p) => {
							let cut = |part| Cut {
								unit: Unit {
									page: p.page,
									part,
									piece: 0,
									task: Task::Text,
								},
								image: p.image.clone(),
								area: [0; 4],
								runs: false,
							};
							shop.cut((0..3).map(cut).collect());
						}
						Made::Failed(page, _) => seen[page] += 1,
						_ => unreachable!(),
					}
				}
			}
			// (nothing is on its way: no wait)
			assert!(shop.take(ALL, true).unwrap().is_empty());
			shop.end();
		});
		assert_eq!(seen, [3; ALL]);
		let p = part_of(&img, [1, 0, 2, 2]).unwrap();
		assert_eq!((p.width, p.height, p.rgb), (1, 2, vec![3, 4, 5, 9, 10, 11]));
	}
}
