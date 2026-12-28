# Calibration texts (frozen)

The builds for the discrete GPU (`qcli BF16_DIR --card-build OUT`) calibrate
on these texts, whole, in pieces of 4096 tokens: `base.txt` to `mixed.txt` and
the chats in the model's own format. For the models with routed experts they
also count how often each expert is used.

**Never edit, reformat or regenerate these files.** Every byte is part of the
calibration. A change moves every weight a build derives from it and needs a
new accuracy measurement. They are copies, not links, so that changes to the
code or the docs they once came from do not reach them. `.gitattributes`
keeps git from converting their line endings. A deliberate recalibration
adds a new file (and a measurement) instead of editing one.

| file | content | source |
|---|---|---|
| `base.txt` | Rust source (context drafts) and project prose | this project, frozen copy |
| `code.txt` | Rust source of the server's tool use and OpenAI routes | this project, frozen copy |
| `poetry.txt` | 30 poems in English, German and French | public domain, below |
| `mixed.txt` | documentation in Markdown, a Python script, two GLSL shaders | this project, frozen copy |
| `chat.txt` | four chats in Qwen4's format: a coding session with tools, German, mathematics with SQL and JavaScript, Chinese and French; efforts `high`, `off`, `xhigh`, `low` | written for this project, rendered by the checkpoint's `encoding_qwen4.py` |
| `assist.txt` | 33 conversations in English, a third with code, in Qwen4's format without thinking | OpenAssistant, below |
| `multi.txt` | 73 conversations in 16 other languages, the languages in turn, in the same format: Arabic, Chinese, Dutch, French, German, Hindi, Italian, Japanese, Korean, Polish, Portuguese, Russian, Spanish, Turkish, Ukrainian, Vietnamese | OpenAssistant, below; the Arabic, Hindi and Korean ones and two of the three Turkish ones written for this project |
| `muse_chat.txt`, `muse_assist.txt`, `muse_multi.txt` | the conversations of the three files above in Muse-Glimmer-1.5-30B's format, the efforts by name (`off`: `low`, without thinking), the date 2026-12-23; in the last two only every eighth conversation keeps the system turn that the format puts before each | rendered by the checkpoint's `chat_template.jinja` |

The texts that accuracy is measured on are not here and share no passage
with these files, apart from a few lines of boilerplate.

The OpenAssistant conversations come from the OpenAssistant Conversations
Dataset Release 2 (`OpenAssistant/oasst2` on Hugging Face,
`2023-11-05_oasst2_ready.trees.jsonl.gz`), written by volunteers and licensed
under the Apache License 2.0. Changes: a selection was made (the best-ranked
reply at each turn, none that the dataset's reviewers marked as spam, personal
or inappropriate), and the messages were rendered in Qwen4's chat format.

`poetry.txt` holds only works in the public domain worldwide (every author
died before 1915), taken from Project Gutenberg transcriptions with the
Gutenberg header, license and trademark, editors' notes, footnote marks and
line numbers removed. The authors are Shakespeare (Sonnets XVIII, XXIX, LXXIII, CXVI, CXXX),
Blake, Goethe (*Faust*, "Zueignung"), Keats, Baudelaire, Dickinson, Poe
("The Raven"), Burns, Trakl ("Die junge Magd"), Whitman, Wordsworth
("Tintern Abbey"), Shelley, Tennyson ("The Lady of Shalott", Part I) and
Coleridge (*The Rime of the Ancyent Marinere*, Part I, 1798 text).
