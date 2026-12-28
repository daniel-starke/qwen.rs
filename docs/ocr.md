# Text recognition (GLM-OCR)

What PDFs and images of documents say, from the command line or as an MCP tool beside a chat model. Two models work
together on the discrete GPU, both from their checkpoints as downloaded:
[PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors) (33M parameters, Apache-2.0
license) finds the regions of a page, and [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) (0.9B, MIT license)
reads them.

## Use

```
qcli GLM_OCR_DIR --layout-model PP_DOCLAYOUT_DIR --ocr paper.pdf -o text.md
qcli GLM_OCR_DIR --layout-model PP_DOCLAYOUT_DIR --ocr page1.png page2.png -o text.md
qcli GLM_OCR_DIR --ocr table.png --task table
qcli GLM_OCR_DIR --ocr card.jpg --fields '{"name": "", "address": {"city": ""}}'
```

| Option | Effect |
|---|---|
| `--ocr FILE...` | PDFs and images in the order of their texts: PDF, PNG, JPEG, BMP, Netpbm |
| `--pages LIST` | the pages to read of a PDF, such as `3`, `5-9,12` or `20-`; all by default. A range may end behind the last page |
| `--layout-model DIR` | the checkpoint of PP-DocLayoutV3, which the task `page` needs |
| `--task page` | everything on a page as Markdown, in reading order (default with `--layout-model`) |
| `--task text` | the running text of an image, with formulas in LaTeX (default without it) |
| `--task table` | a table, in HTML |
| `--task formula` | a formula, in LaTeX |
| `--fields FILE` or `JSON` | a JSON object with empty strings as values, which the model fills in |
| `--prompt TEXT` | another instruction, as it is; the model knows few |
| `-o FILE` | the text goes there instead of the standard output |
| `--page-numbers` | a comment before the text of each image says its number (see "Page numbers") |
| `--first-page N` | the number of the first image or of a PDF's first page, 1 by default; turns `--page-numbers` on |
| `--image-max-tokens N` | tokens of an image at most, 6144 by default, one for 28 x 28 pixels |
| `--max-new N` | tokens of the text of an image or a region at most, 8192 by default |

**Images of pages** are best at about 200 dpi. The pages of a PDF are drawn that way (see "PDF files").

**Without the layout model a page's tables and pictures are left out**, without a word about it: GLM-OCR
does so when it is asked for text. `--task table` reads a table without the text around it.

**Small letters**: for all tasks but `page`, an image whose letters are lower than those of 10 points at 200 dpi is
shown to the model enlarged, up to four times; it misreads them else, digits too. Larger ones stay as they are.
Images at 200 dpi are still read better than small ones that are enlarged (see "Accuracy").

A text that comes to a loop is cut behind its first repetition, with a note on the standard error. What is
transparent in an image is white.

### Pages

- Titles have `#` and `##`, tables are HTML, formulas stand in `$$` with their numbers as `\tag`. A word that
  is parted between two regions is joined.
- A picture or chart is a comment with its page (the number of the image) and its pixels, such as
  `<!-- image on page 4: 311,204 to 1387,806 -->`, and behind it the text in the picture, if there is any.
- Running titles and footers, notes in the margin and pictures in them are left out, page numbers too unless they
  are asked for. Footnotes are read.
- The layout model takes some titles at the top of a page for running ones. The pages of a call tell them apart: a
  running title is at the top of several pages, or stands in the text as well. Any other one is a title if it has
  a section's number such as `A.6` or stands where the text of the other pages begins (from four pages on). A
  footer is left out if another page of the call has it too.
- An image without any region, such as a cut out line, is read as a whole.
- Where the layout model is sure of nothing but the page has ink, its less sure regions are read, as running text
  if they are titles. What it does not see at all is missing.
- Pages of fewer than 2200 pixels on the longer side are shown to GLM-OCR enlarged, up to three times: it
  misreads small letters in a region that has nothing around it.

### PDF files

The pages are drawn by [pdfium](https://pdfium.googlesource.com/pdfium/), the renderer of Chrome, and read like images:
what counts is what a page shows, also of a scan, a filled in form or a note, not the text that the file may hold besides.
pdfium is a library of its own beside `qcli`: `pdfium.dll`, on Linux `libpdfium.so`, on macOS `libpdfium.dylib`. The
release bundle has it, with its licenses in `pdfium-licenses`. In a source tree `scripts/pdfium.sh` fetches both for Windows, Linux or macOS into
`target/release`, and checks it by its SHA-256. On Linux and macOS the system's own is taken if there is none beside
`qcli`; `QWEN_PDFIUM=FILE` names another one. Without it a PDF is refused with a note that says so, images are read as ever.

- A page is drawn with 200 dots an inch. A small one has more, up to 600, until its longer side has 2200 pixels, and a
  very large one fewer, so that it has 24 million pixels at most (24 x 16 inches still have 200 an inch). A page of
  nothing but scans has the scans' own resolution if that is lower, but 72 dots an inch at least.
- Fonts that a file does not contain are replaced by the system's.
- A file that needs a password is refused, and so is a damaged one that cannot be mended; the other files are read.
- pdfium runs in a process of its own with 30 s for a page and 4 GB of memory (macOS does not hold it to that). A page
  that it crashes or hangs on is reported as not read, the others are read; after three such pages in a row the rest of
  the file is given up. Scripts in a PDF do not run.
- Curves of a very long line, such as an hour of a heartbeat, may be missing at 200 dots an inch.

### Page numbers

With `--page-numbers` the text of each image has a comment before it, for texts that are searched and cited later:

```
<!-- page 12, printed iv -->
```

In a call with one PDF the first number is the page's in the file, also if `--pages` picks some of them. Else it is
the place of the image or page in the call. Both count from `--first-page` on: give 201 for the images of a
document's second 200 pages. The second number is what is printed on the page, if the task is `page` and there is one. An image without text has its comment too, and one that could not be read says `not read`. The comments of
pictures count in the same way. To find the page of a hit, look for the last such comment before it.

### Server

`--ocr-model GLM_OCR_DIR` beside a chat model, or the checkpoint's directory as the model path for OCR alone:

```
qcli path/to/model.card --serve 8080 --ocr-model GLM_OCR_DIR --layout-model PP_DOCLAYOUT_DIR --image-out-dir path/to/files
qcli GLM_OCR_DIR --serve 8080 --layout-model PP_DOCLAYOUT_DIR --image-out-dir path/to/files
```

MCP (`POST /mcp`) then has the tool `read_images` with the arguments `images` (absolute paths or `data:` URLs of images
and PDFs, up to 200 images and pages a call), `pages` (as `--pages`: `201-400` for the next part of a long PDF), `task`, `fields` or `prompt`, `page_numbers`, `first_page`, `output_path` and `return`. The texts
are returned, or with an `output_path`, which has to lie inside the client's roots or an `--image-out-dir`, saved
there; `return` = `both` does both. An image that cannot be read is named in the answer, the others are read. Progress is
reported by image and page.

The first job reads the checkpoints into RAM (2.4 GB), where they stay. The models have VRAM only during a job.
A chat request waits while a job runs, and a job for running chat requests. The chat model gives up VRAM for
it: Qwen4-35B-A3B goes on at once afterwards, Qwen3.8-27B leaves the card and needs about 3 s to come back.

## The engine

### Regions

The page is resized to 800 x 800 pixels as OpenCV's cubic filter does. A convolutional network (HGNetV2-L)
makes maps of it, an encoder mixes them, and a decoder moves 300 queries to the regions, each with one of 25
classes and a box. A convolution is a matrix over the pixels it sees and goes through the same product as the
rest; its batch norm is part of the matrix. The maps are f16 with sums in f32, the decoder is f32 and takes seven
pages at once.

Regions that are nearly the same or within another one are merged by the rules of the makers' SDK. For the
order the model says of each pair which one comes first; a region's place is the number of the others before it.
(The reference counts the votes of all 300 queries, most of which stand for nothing.) Regions count from a
probability of 0.3 on, and from 0.05 where no such region is and at least 3 % of the pixels are ink.

### Reading

- **Preparation** (host): an image is resized to multiples of 28 pixels with Pillow's bicubic filter and cut
  into patches of 14 x 14, by threads ahead of the card.
- **Long texts**: a region of running text with more than 54 lines is cut between two lines into pieces of about 36,
  which are written at the same time and joined: a job waits for its longest text.
- **Tower**: 24 blocks in which every patch sees all others, a matrix over the four patches of a token and a
  SwiGLU. The two frames that a still image has for the model are the same, so their weights are added up.
  It works at the same time as the language model, on a queue of its own: the one waits for arithmetic, the other
  for the VRAM. Where VRAM is short they take turns.
- **Language model**: 16 layers, 1536 wide, 16 query heads and 8 key / value heads of 128. An image's tokens
  have positions by time, row and column, the text goes on behind the longer side.
- **Numbers**: weights, activations, keys and values are f16, residual and norms f32. A product's sums are f16 over
  64 elements and f32 over these. Nothing is quantized.
- **Tiles**: matrices, keys and values lie in tiles of 16 x 16 in one piece each. A product for a few positions
  waits for the weights, and whole tiles come from VRAM twice as fast as pieces of rows.
- **Many images**: up to 64 texts are written together, so that a call reads the weights once for all; those
  that promise to be long start first. Keys and values take pages of 256 positions; a text that finds no VRAM
  for its next page starts again later behind what it has said.
- **Drafts**: the model's MTP layer guesses up to seven tokens a call for each text, in the same submission that
  checks them. How many depends on how the last ones turned out: more in tables than in prose. A draft's token is
  looked for in a head with a quarter of the columns, and the best 32 are weighed with the whole one.

What an image's text is depends neither on the other images nor on the drafts nor on the VRAM.

## Accuracy

**GLM-OCR** against `transformers` in f32 on six images (print, handwriting, code, a table, a seal, a page of
formulas): the same token ids and positions, a KL divergence of 1e-6, and the same text where the image is
resized alike. The tower's embeddings are as far from the f32 tower's as PyTorch's f16 ones, and 5 to 10 times
nearer than its bf16 ones.

**PP-DocLayoutV3** against `transformers` on 47 pages: the maps are within 0.5 %, all pages have as many regions of
the same classes, and 43 have them in the same order and at most 2 pixels apart. The other four differ by 4 pixels
at a seal, in the box around a list of references, which is not read as such, and in the order of a formula and its
number and of a picture and a part of it.

**Pages**: the 41 pages of a paper against the PDF's own text (the bag of its words, and of its numbers):

| | words: recall | precision | numbers: recall | precision |
|---|---|---|---|---|
| `page` | 0.995 | 0.960 | 0.987 | 0.869 |
| `page` without the text in pictures | 0.922 | 0.992 | 0.874 | 0.997 |
| `text` (no layout model) | 0.937 | 0.989 | 0.620 | 0.996 |
| the makers' published result | 0.898 | 0.982 | 0.876 | 0.967 |

Read from the PDF itself instead of images that another renderer (MuPDF) has made of it at 200 dpi, this paper and four
others (274 pages) have 0 to 0.6 points more of their words and 0 to 1.2 more of their numbers. The precision of words
is the same to within 0.1 points, but for one paper, of whose pictures more text is read. Shrunk to 35 % of their size, pages
have 1.9 to 3.6 points more of their numbers right in three of four papers, since they are drawn larger, and 0.8 fewer in
one. On 400 random PDFs of the web and the 1134 hard cases of pdf.js the renderer did not crash; two of the latter take it
more than 30 s.

The PDF's text does not have the words and numbers in its bitmaps, which `page` reads too: they count against
its precision. Cutting long texts changes 2 of the 19,215 words, accents in a list of names.

On 91 pages of four other papers, one of them set as a book, all 69 running titles are left out, the numbers of the
chapters are kept, and the printed page numbers are right. So are those of 23 of these pages made to look like bad
scans (askew, noisy, 150 dpi).

**Tables, texts and formulas** cut out of the pages of OmniDocBench 1.6 (papers, reports, books, exams, newspapers and
notes in English and Chinese), at their size and as at 72 dpi. TEDS compares cells, their places and their text;
a structure is right if every cell is where it belongs:

| | at its size | 72 dpi |
|---|---|---|
| tables: TEDS | 95.1 | 91.4 |
| tables with the right structure | 73 % | 75 % |
| tables: numbers found | 99.1 % | 93.7 % |
| texts: right characters | 98.0 % | 95.0 % |
| formulas: right characters of the LaTeX | 96.6 % | 94.6 % |

Merged cells are the weak place: of all 665 tables 93 % without them have the right structure, and 55 % with them.

**Published benchmarks**: all pages of [OmniDocBench](https://github.com/opendatalab/OmniDocBench) by the task `page`, each as if
it were alone in its call, scored by the benchmark's own programs without our comments. The published figures are those of the
benchmark's list (1.6) and of the makers' [report](https://arxiv.org/abs/2603.10910) (1.5):

| | overall | text: edit distance | formulas: CDM | tables: TEDS | structure only | order: edit distance |
|---|---|---|---|---|---|---|
| 1.6, 1651 pages | 95.87 | 0.035 | 97.43 | 93.66 | 96.20 | 0.132 |
| published | 95.22 | 0.044 | 97.18 | 92.83 | 95.39 | 0.133 |
| 1.5, 1355 pages | 94.33 | 0.039 | 92.41 | 94.51 | 97.01 | 0.049 |
| the same without the numbers of formulas | 94.80 | 0.040 | 93.87 | 94.51 | 97.01 | 0.049 |
| published | 94.62 | 0.040 | 93.90 | 93.96 | 96.39 | 0.044 |

Less is better for the edit distances, more for the others. Version 1.5 takes the number of a formula (`\tag`) for wrong signs,
1.6 does not. The order of 1.5 is behind the published one, mostly on newspapers and magazines. Of the 300 images of text in
OCRBench 94.3 % are right (published: 94.0 %).

## Speed

RTX 5070 Ti, with the checkpoints in RAM:

| | `page` | `text` |
|---|---|---|
| a page of print, 1700 x 2200 pixels | 0.7 s | 3.1 s |
| 41 pages of a paper | 10 s, 15 tokens/J | 34 s, 3.5 tokens/J |

The pages of a PDF take no longer than images of them: one is usually drawn in less than 50 ms, while others are read.

A page as a whole takes longer because every patch looks at all others, which grows with the square of their
number. The layout model takes 13 ms a page. During a long job the card is at its power limit.

| Texts written together | Tokens/s | Tokens/J of the GPU |
|---|---|---|
| 1, without drafts | 530 | 3.0 |
| 1, three drafts | 1050 | 5.9 |
| 16 | 9550 | 42.5 |
| 32 | 11200 | 48.9 |
| 64 | 12400 | 50.2 |

The checkpoints are read in 1.5 s from an NVMe drive, which a slow external one takes ten times as long for.
Weights and work buffers take about 3.8 GiB of VRAM at least; more is used for more texts at a time.

## Checks

`cargo run --release -p ocr --features vulkan --example ocrcheck -- CHECKPOINT DUMPS CHECK NAME=IMAGE=TASK...`
compares preparation (`prep`), tower (`tower`), logits (`text`), texts (`read`, `job`), calls with several texts
and drafts (`batch`) and the layout model (`layout`, its folder in `LAYOUT`) with dumps of `transformers`; its
source says what a dump holds.
