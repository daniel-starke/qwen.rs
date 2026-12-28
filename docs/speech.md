# Speech recognition (Cohere Transcribe 2)

What is said in recordings, from the command line, as an MCP tool beside a chat model or by OpenAI's route for
transcriptions: as text, as subtitles, or as JSON with the time of every word. The model is
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B parameters, Apache-2.0 license). It
runs on the discrete GPU from its checkpoint as downloaded: an hour of sound takes 1.4 s, 2.3 s with the program's start.

## Use

```
qcli COHERE_TRANSCRIBE_DIR --transcribe talk.flac -o talk.txt
qcli COHERE_TRANSCRIBE_DIR --transcribe talk.flac --language de -o talk.srt
qcli COHERE_TRANSCRIBE_DIR --transcribe recordings/ --format vtt -o subtitles/
qcli COHERE_TRANSCRIBE_DIR --transcribe talk.flac --align script.txt -o talk.json
```

| Option | Effect |
|---|---|
| `--transcribe FILE...` | the recordings; a directory stands for all WAV and FLAC files in it, with ffmpeg for all sound files and videos |
| `--language CODE` | what is spoken: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`, or `auto` (default) |
| `--clean` | leaves out fillers such as "uh" and repeated words; by default every word is written as it is said |
| `--format F` | `text` (default), `srt`, `vtt` or `json`; else the ending of `-o` tells |
| `--align FILE` | the recording's text, in UTF-8: nothing is recognized, only the times of its words are looked for, as `json` (default), `srt` or `vtt` |
| `-o FILE` or `DIR` | where the result goes instead of the standard output; a directory gets a file for each recording |

**WAV and FLAC files** (PCM of 8 to 32 bits and floating point, any rate and number of channels, which are averaged)
are read by `qcli` itself. **All others, videos too, are converted by [ffmpeg](https://ffmpeg.org)**, if there is one: an
`ffmpeg.exe` (on Linux an executable `ffmpeg`) in the directory of `qcli`, else the first one in `PATH`. It is not part of
`qcli`, and without it such files are refused with a note that says so.

- MP3, M4A, Opus, WebM, MP4, Matroska, telephone codecs in WAV and so on are told by their contents, not by their
  names. No converted file is left on the disk.
- Of a video with several sound tracks the one marked as default is taken. Subtitles fit the video also if its sound
  begins later than the picture or has gaps, both of which get lost when it is converted to a sound file by hand.
- A damaged file is transcribed as far as ffmpeg can read it, with its complaint on the standard error, or in the
  answer of the MCP tool.
- Playlists are refused, since they name other files.

**Name the language of recordings shorter than 4 s.** The model finds it by itself, but errs more often on those. It
does not say which language it found, so the JSON has `unknown` then. A recording may go from one language to
another.

**Parts that the model leaves out are heard again.** By itself it sometimes skips whole sentences without a sign of it, mostly where speakers
or languages take turns or a sentence is said twice, and now and then it repeats one word without end. Both are noticed and mended ([The engine](#the-engine)).

The model does not tell speakers apart, does not translate, and takes no list of words to expect. It writes nothing where nobody
speaks. A text that comes to no end is cut at the model's limit of 512 tokens for 35 s, with a note on the standard error.

Several texts on the standard output or in one file have a line `==> FILE <==` before each, and as JSON they are a
list of objects with `file`.

### JSON

```json
{"text": "Congress began ...", "language": "english", "duration": 10.02,
 "segments": [{"id": 0, "start": 0.46, "end": 5.5, "text": "Congress began ..."}],
 "words": [{"word": "Congress", "start": 0.46, "end": 0.89}]}
```

Times are in seconds, exact to 10 ms. The segments are the subtitles, each on one line. Chinese and Japanese, which
have no spaces, are timed by the model's tokens, a character or a few; a token stands there as the text has it, also if a known text
has full-width signs, half-width kana or rare forms of characters. A sign that stands alone, such as a dash,
has no time and is in `text` and `segments` only.

### Subtitles

A subtitle has at most two lines of 42 columns (36 where most characters are Chinese, Japanese or Korean, which take
two) and 7 s. They are parted where sentences end and where the speaker pauses, then at commas, and seldom behind a
short word that belongs to the next one. In Chinese and Japanese no line begins with a sign that closes something, a small kana or a `ー`, nor
ends with an opening bracket. None goes across a pause of 1.5 s. One shorter than a second stays for
a second if the next one leaves it the time.

### A known text

`--align` wants the text that is said, all of it and in its order. Every word gets a time, a word that nobody says
too: it is put where it fits least badly. Words that the sound has no room for are not among the `words`, and their number is
said on the standard error.

### Server

`--asr-model COHERE_TRANSCRIBE_DIR` beside a chat model, or the checkpoint's directory as the model path for speech alone:

```
qcli path/to/model.card --serve 8080 --asr-model COHERE_TRANSCRIBE_DIR --image-out-dir path/to/files
qcli COHERE_TRANSCRIBE_DIR --serve 8080 --image-out-dir path/to/files
```

**MCP** (`POST /mcp`) then has the tool `transcribe_audio` with the arguments `audio` (up to 200 absolute paths or
`data:` URLs), `language`, `clean`, `format`, `text` (a known text, whose words' times are wanted), `output_path` and
`return`. The text is returned, or with an `output_path`, which has to lie inside the client's roots or an
`--image-out-dir`, saved there; `return` = `both` does both. The format is that of the path's ending unless it is
said. Subtitles are for one recording a call. A recording that cannot be read is named in the answer, the others are
transcribed.

**OpenAI's route** `POST /v1/audio/transcriptions` serves dictation and subtitle programs:

```
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@talk.flac -F model=any -F response_format=srt
```

| Field | Effect |
|---|---|
| `file` | the recording, WAV or FLAC, with ffmpeg any other sound file or video; what cannot be read is a 400 that says why |
| `language` | a code as above; without it the model finds out |
| `response_format` | `json` (default), `text`, `srt`, `vtt` or `verbose_json` |
| `timestamp_granularities[]` | `word`, `segment` (default) or both, for `verbose_json` |
| `transcript_mode` | `verbatim` (default) or `clean`; not OpenAI's |
| `stream` | `true`: the answer comes as events, but all of the text in one |
| `model`, `prompt`, `temperature` | taken, without effect |

The first job reads the checkpoint into RAM (2.2 GB), where it stays. A job takes 2.5 GiB of VRAM at least and up to 5.4.

- **With speech recognition alone** on the server the model stays in VRAM for five minutes after a job, ready for the next one: 10 s of dictation take 0.04 s
  then, and 0.25 s once it has left. The GPU draws no more power meanwhile.
- **Beside any other model** it has VRAM only during a job, and 10 s of sound take 0.3 s, nearly all of it to open the GPU and to copy the weights.

A chat request waits
while a job runs, and a job for running chat requests. The chat model gives up VRAM for it: Qwen4-35B-A3B goes on at
once afterwards, Qwen3.8-27B leaves the card and needs about 3 s to come back.

## The engine

- **Sound** (host): ffmpeg only decodes, into a pipe; uploads that it has to read are in a temporary file meanwhile.
  Other rates than 16 kHz go through a filter with linear phase that keeps 91 % of the band and is 120 dB down at its
  end, as `soxr` at its high quality. FLAC files of more than 4 MB are read in parts at the same time.
- **Pieces**: a recording of more than 35 s is cut in the quietest tenth of a second of the last five of each 35 s.
  The pieces are written down independently of each other and their texts joined.
- **Second hearing**: one of the decoder's heads tells which part of the sound each token is written from. Where somebody speaks for
  1.6 s or more and no token looked, the text lacks something: the piece is cut in quiet places at both ends of that gap, its parts are heard
  each by itself, and what their texts have more goes into the first one, which stays as it is otherwise. It stays all the same if
  the parts bring too little for the gap's length, and so do numbers in digits, which take few looks and long to say. A text that goes round in circles or comes to no end is replaced by those of the piece's halves, unless they do too. Parts are parted once more at most.
- **Features** (host): the logarithms of 128 mel bands every 10 ms, each band with a mean of 0 and a deviation of 1
  over the piece. Like the reference the engine adds a faint noise first, by the same generator from the same seed, so
  that the features are the same. Recordings are opened and their features made while the checkpoint is still being read, and always some pieces ahead of the GPU.
- **Encoder**: three convolutions make a row of eight frames, then come 48 blocks, 1280 wide: a SwiGLU, attention over
  the whole piece (8 heads of 160), a convolution over nine rows, another SwiGLU. 16 pieces of 35 s go through together, or up to 64 shorter ones.
  The batch norms' statistics are fixed, so they are part of the convolutions' weights.
- **Decoder**: 8 layers, 1024 wide: attention over the text so far, attention over what is heard, a SwiGLU. Up to 192
  pieces are written together, a token each a call, always the likeliest one. A call takes the tokens of the one before on the GPU, so it is under way before the host has
  read these. A piece has a slot of 16 MB for its keys and values; with less VRAM there are fewer slots.
- **Times**: a head behind block 8 says how likely each of 14,964 labels is at each row (80 ms), another behind block
  24 whether a word begins or ends at each frame (10 ms). The likeliest way of the text's labels through the rows
  places the words, and then their starts and ends move by up to 48 frames to where the second head sees them, no word
  shorter than 6 frames. For a known text of a long recording the labels are laid over three pieces at a time.
- **Numbers**: the weights of the encoder's blocks and of the decoder are rounded to 8 bits as they are read, with a scale for each row, which takes no build and no calibration. What
  they are multiplied with has 8 bits too, with a scale for each row in the encoder and for each 128 elements in the decoder. Queries and keys of the encoder's attention and keys and values of what is heard have 8 bits as well. The sums of such products are exact.
  The encoder's values and residual are f16, the decoder's residual and all norms f32. The convolutions before the blocks and the timing heads stay in 16 bits.
- **Characters**: the vocabulary has 1299 Chinese characters and most kana. The model writes all others as their
  bytes, which are put together here for text, times and subtitles.

What a recording's text and times are depends neither on the other recordings nor on the VRAM, to the last bit.

## Accuracy

Against `transformers` in f32:

| | |
|---|---|
| the decoder's logits on four recordings (273 tokens) | KL divergence 4e-6 to 5e-4, 271 tokens the same |
| the 28 recordings in the checkpoint, 14 languages, and two of 109 and 212 s, `verbatim` | 26 of 30 texts the same, 99 % of 1415 times within 10 ms |
| those of them that are not Chinese or Japanese, `clean` | 21 of 24 texts the same |
| 750 recordings of LibriSpeech and FLEURS (English, German) | 726 texts the same |
| 217 recordings of FLEURS (Chinese, Japanese) | 209 texts the same, 96 % of 8141 tokens' times |

The texts that differ do so in a word or a sign between which the model wavers, such as a comma or the spelling of a name, because the engine calculates in 8 bits. That changes the text of 3 in 100 recordings, but not
how much is right: on 80,602 recordings in 14 languages the engine makes 0.02 % fewer errors than in 16 bits, with a range of chance from -0.12 to +0.08 %; 407 texts got better and 387 worse.
Calculated in 16 bits, all texts of this table are the reference's.

Word error rates, texts normalized as Whisper's authors do, and those of characters for Chinese and Japanese, whose signs do not count:

| Set | Recordings | Error rate |
|---|---|---|
| LibriSpeech, test-clean | 2620 | 1.40 % |
| FLEURS, English | 647 | 4.44 % |
| FLEURS, German | 862 | 4.46 % |
| FLEURS, Chinese | 945 | 6.84 % of the characters |
| FLEURS, Japanese | 650 | 2.33 % of the characters |

Of the characters that the vocabulary lacks, 14 % of the Chinese and 3 % of the Japanese texts, 95 and 92 % are right, of the others 98 and 99.

Those recordings are single sentences, in which nothing is left out. Longer ones, whose pieces hold several, with the model's first text alone and with the second hearing:

| Set | Sound | First text | Second hearing |
|---|---|---|---|
| speaker and language change with every sentence (six languages, detected) | 3.1 h | 31.7 % | 9.6 % |
| the speaker changes with every sentence, Japanese | 13 h | 2.93 % | 2.42 % |
| two or three speakers say the same sentence, one after the other: German | 2.3 h | 12.5 % | 4.7 % |
| French | 1.6 h | 17.7 % | 5.6 % |
| Japanese | 2.1 h | 17.8 % | 4.0 % |
| meetings (AMI, headsets and far microphones) | 4.8 h | 20.1 % | 19.7 % |
| earnings calls (21 of Earnings-21 and Earnings-22) | 14.8 h | 8.99 % | 9.01 % |

The first five are made of recordings of FLEURS and, for Portuguese, MLS. Of 525 texts that changed in 57 hours of such sets 524 got better and one worse, by three words. In meetings most of what is missing is said while somebody else speaks, which the model does not write down.

**Published benchmark**: whole test sets of the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard), scored by its own
program, with the makers' settings (the language is detected but for Polish and Korean, SPGISpeech in `clean` mode). The published figures are the leaderboard's of 23 December 2026;
the makers' settings there run most of the encoder in 8 bits:

| English | Recordings | Published | Here |
|---|---|---|---|
| AMI, meetings in single sentences | 7715 | 6.52 % | 6.62 % |
| Earnings-22, 6 calls in pieces | 341 | 4.27 % | 4.16 % |
| GigaSpeech | 18757 | 7.11 % | 7.12 % |
| SPGISpeech | 39341 | 1.98 % | 1.98 % |
| URGENT 2024, noise and echo | 1000 | 6.77 % | 6.72 % |
| Voice Arena Monsoon, Indian English | 2102 | 2.75 % | 2.72 % |
| VoxPopuli | 628 | 1.34 % | 1.33 % |
| **mean of these seven** | | **4.39 %** | **4.38 %** |
| Earnings-21, 44 whole calls | 44 | 6.38 % | 6.37 % |

| Other languages | Published | Here |
|---|---|---|
| FLEURS, German | 1.90 % | 1.92 % |
| FLEURS, French | 2.81 % | 2.81 % |
| FLEURS, Italian | 1.07 % | 1.06 % |
| FLEURS, Spanish | 1.96 % | 1.94 % |
| FLEURS, Portuguese | 2.59 % | 2.62 % |
| FLEURS, Dutch | 2.88 % | 2.83 % |
| FLEURS, Vietnamese | 2.83 % | 2.82 % |
| FLEURS, Polish | 2.60 % | 2.43 % |
| FLEURS, Chinese | 3.37 % of the characters | 3.38 % |
| FLEURS, Korean | 3.93 % of the characters | 3.96 % |
| MLS, Polish | 2.52 % | 2.53 % |
| MLS, Portuguese | 3.04 % | 2.97 % |
| MLS, Dutch | 5.28 % | 5.20 % |

French is scored by the leaderboard's rules before 18 December, as the published figure is (2.54 % by the later ones). For Korean both figures are of one count, the published
texts being public; the leaderboard shows 3.79 %. For FLEURS in English and Japanese only the model card has figures, 2.98 and 2.28 %; here they are 3.02 and 2.30 %. For Arabic and Greek (3.23 and
4.05 %) the makers' rules for the text are not public. Not measured: the leaderboard's hidden sets, Common Voice, and
Earnings-22 and CORAAL as whole recordings.

The second hearing changes 26 of the 80,899 short texts in these sets and makes a third of them better. Two sentences that were left out make the difference in Polish. What gets worse is mostly really said, but not in
the test's text: in AMI eight remarks by others in the background (without it the error rate there is 0.08 points lower, the mean of the seven 0.01), in Portuguese and Italian two sentences that the speaker
begins twice. Now and then a noise becomes a few words.

## Speed

RTX 5070 Ti; "whole command" is a start of `qcli` with the checkpoint in Windows' file cache, "without loading" what a server needs that has the model in VRAM already:

| | Whole command | Without loading | Sound per second | Energy |
|---|---|---|---|---|
| 10 s, one recording | 1.0 s | 0.04 s | | 0.08 kJ |
| an hour of a telephone conference in one file, text | 2.3 s | 1.4 s | 2500 s | 0.48 kJ |
| the same with the words' times | 2.6 s | 1.7 s | 2150 s | 0.52 kJ |
| three hours, subtitles | 6.0 s | 4.6 s | 2300 s | 1.4 kJ |
| an hour in which the language changes every ten seconds, text | 3.4 s | 2.6 s | 1400 s | 0.77 kJ |
| 5.4 hours in 2620 files | 7.7 s | 6.6 s | 2900 s | 2.2 kJ |

Of an hour's 1.4 s the encoder takes 1 s, at the power limit of the card, and the decoder a quarter of a second, more where more has to be heard again. From an M4A file an hour takes as long, from MP3 0.1 s longer and
from Opus in WebM 3 s, which is ffmpeg's time; several files are converted at the same time. The
checkpoint is read in 0.7 s from an NVMe drive if Windows still has it in memory; a slow external drive takes half a
minute the first time.

## Checks

`cargo run --release -p asr --features vulkan --example asrcheck -- CHECKPOINT DUMPS CHECK NAME...` compares the
residual, the logits and the timing heads (`model`), texts and times (`job`, with `ALIGN` those of a known text) and
the samples of sound files (`sound`) with dumps of `transformers`; its source says what a dump holds. `alone` tells whether a recording has the same bits by itself and among
others, `speed` how long encoder and decoder take.
