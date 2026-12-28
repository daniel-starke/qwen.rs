# Music generation (ACE Music v1 Flash)

Songs with vocals and instrumentals from a description and lyrics, as 48 kHz stereo files up to
ten minutes long, from the command line or as an MCP tool beside a chat model. The model is
[ACE Music](https://acemusic.ai) v1 Flash (acemusic.ai); everything runs on the discrete GPU.

## Use

```
qcli ACE_MUSIC_DIR --card-build OUT                    # once, 85 s: OUT/music.card
qcli OUT/music.card --txt2music "warm acoustic folk, fingerpicked guitar, soft female vocal" \
     --lyrics words.txt -o song.flac
```

| Option | Effect |
|---|---|
| `--txt2music TEXT` | the music in a sentence or two of English: genre, mood, instruments, tempo, voice |
| `--lyrics FILE` or `TEXT` | the words, each part under a mark such as `[Verse 1]`, `[Chorus]`, `[Guitar Solo]`, `[Outro]`; without words the piece is instrumental |
| `-o FILE` | `.flac` or `.wav` (24 bits); `.abc`: the score alone; `.mid`: that and the score as a [MIDI file](#midi) |
| `--duration S` | seconds, up to 600; else the model chooses |
| `--bpm N`, `--key K`, `--metre N`, `--language CODE` | given values; the model chooses the others |
| `--score FILE.abc` | a score in ABC notation to follow; its tempo, key and metre count unless given |
| `--no-score` | no score is written before the music |
| `--midi` | what is played as a [MIDI file](#midi) too, `song.mid`: melodies, chords, bass and drums |
| `--print-text` | what is written before the music on the standard output, as soon as it is there: the plan, the score, and the description and lyrics as the transformer is told them |
| `--seed N` | the same seed and request give the same song |
| `--retake FILE.song --from S` | keep S seconds of a song and go on from there with another seed |
| `--steps N` | evaluations of the transformer, 14 by default |
| `--noise-filter L` | `balanced` (default), `strong` for a voice that still sounds noisy, or `off` ([Noise filter](#noise-filter)) |

Beside `song.flac` lie `song.abc`, the score (not with `--no-score`), and `song.song`, which has what a retake needs: the
texts, the music tokens and the latent.

**Score first.** `-o song.abc` stops after the score. Edited or not, `--score song.abc` makes the
song that follows it.

**A score alone** becomes a MIDI file without the model: `qcli OUT/music.card --score song.abc -o song.mid`.

**Description and lyrics** together may have 4096 characters. English descriptions work best; lyrics
may be in any language the model knows. A `--duration` that is too short for the lyrics makes the voice hurry or
leaves the score without a sung note; without it the model chooses a length that fits them.

### Server

`--music-model OUT/music.card` beside a chat model, or the card file as the model path for music
alone:

```
qcli path/to/model.card --serve 8080 --music-model OUT/music.card --image-out-dir path/to/files
qcli OUT/music.card --serve 8080 --image-out-dir path/to/files
```

MCP (`POST /mcp`) then has the tool `generate_music` with the arguments `description`, `lyrics`,
`duration`, `bpm`, `key`, `beats`, `language`, `score`, `seed`, `retake_song`, `retake_from`,
`noise_filter`, `midi`, `return_text` and `output_path`, which has to lie inside the client's roots or an `--image-out-dir`, as for images
([image.md](image.md)). The answer has the plan, with `return_text` all that `--print-text` prints. Progress is reported by stage. The model is loaded for each job and leaves the
VRAM after it. A chat request waits while a job runs, and a job for running chat requests; a chat
model gives the job the room it needs and takes it back.

## MIDI

`--midi` (MCP: `midi`) writes what is played in the song as a Standard MIDI File of format 1 with 480 ticks a quarter. The file and
the sound start together and stay together, so that both can be laid side by side in a sequencer.

| Track | Has |
|---|---|
| first | tempo, metre, key, and the sections (verse, chorus) as markers |
| Vocal Melody, Ins Melody | the notes of the score's melodies, at the times when they are heard |
| Chords | the chords as they are struck, and their names in the score as text |
| Bass | the bass line as it is played, if the plan names a bass; else the low notes stand among the chords |
| Drums | kick, snare and hi-hat, if there are drums |

- **From the score** come the melodies' notes, the chords' names, the key and the bars; **from the sound** the times, how loud each note and
  each track is, the chords' rhythm, the bass and the drums. The instruments are those that the plan's caption names.
- It is made by filtering, not by a model that knows instruments: chords can have a wrong note, a kick may be missed or be a bass note, cymbals are all a
  closed hi-hat, and instruments that play neither melody, chords nor bass are not told apart. It takes 0.3 s for 75 s of music.
- **Volumes** are set for the loudness that General MIDI instruments have in Windows' synthesizer; others may need another balance.
- The song shortens the nearly empty bar that most scores begin with, so the file takes its first bar faster. After that it has
  the score's tempo, or follows the song's where that drifts, as it does without drums.
- The words are not in it, since the score does not say which syllable falls on which note.

**The score alone** (`-o song.mid`, or `--score song.abc -o song.mid` without the model) has the melodies on a rigid grid, the chords held in the octave
from E3 and their lowest notes as bass. Scores of other origin may have more voices, tuplets, broken rhythm and notes in brackets. Repeats
are played once; grace notes, decorations and words are left out.

**The vocal melody stands an octave lower than in the `.abc` file**: the model writes voices an octave above what it sings. Instruments are left as they
are written.

## The model

1. The **language model** (Qwen3.5-2B, a vocabulary with 32768 music tokens) writes a plan
   (tempo, caption, length, key, language, metre), a score in ABC notation, then 25 music tokens
   a second. Its layers 8 to 15 run twice: 32 visits of 24 layers, each with keys, values and
   recurrent states of its own. Before visits 8 and 16 the residual is made anew from what the first
   eight layers wrote.
2. The **transformer** (24 layers of the same family, 2048 wide) turns the tokens into a latent of 25 rows
   a second, conditioned on the caption with the plan's values and on the lyrics through two text
   encoders. It sees the whole song at once: its attention has no mask and every other
   delta-net runs from the end to the start. The last six layers read 16 learned keys and values a head.
   14 evaluations ([Sampler](#sampler)).
3. The **decoder**, a convolutional network, predicts the complex spectra of both channels in pieces of
   5 seconds; an inverse transform makes the sound. It goes through the [noise filter](#noise-filter), which is
   not part of the original. The song is brought to -16 LUFS, its peaks bent below full scale.

Each stage of the language model samples in its own way (temperature, top-k, top-p): plan 1.0 / 30 / 0.9,
score 0.7 / 30 / 0.9 with a repetition penalty of 1.005 over 100 tokens, music 1.0 / 100 / 0.95 with 1.2 over 50. Values
that are given are written into the plan as the model writes it, so that what follows depends on
them; a score's tempo, key and metre correct the plan. 16 equal music tokens in a row are taken
back and written again with other random numbers.

## Sampler

The transformer gives the velocity of a flow from noise to the latent. The original integrates it with the midpoint method
over 16 equal intervals, 32 evaluations. Here a multistep method of second order takes 14, at the times of a cosine: small steps
at the start, where the song's shape is decided and errors grow, and at the end, where the velocity turns fastest. Against a
solution with 96 evaluations, the sound of four songs, as the mean distance of log mel spectra:

| | Evaluations | Off |
|---|---|---|
| midpoint method, equal intervals | 32 | 0.21 dB |
| **this one** | **14** | **0.19 dB** |
| | 12 | 0.25 dB |
| | 16 | 0.14 dB |

## Noise filter

The decoder's weights have a fault that every program with this model shares
([upstream issue 111](https://github.com/ACE-Music/ACE-Music-V1-Flash/issues/111)): breath, consonants and cymbals should be
noise that never repeats, but over some kHz the decoder makes the same waveform again after one, two or three rows of the
latent, 40, 80 or 120 ms. It sounds like synthetic interference on a voice, most of all a soft or breathy one.

`musicgen::filter` looks for such stretches in spectra of 21 ms and puts new noise in their place, of the same power by
frequency and time and the same covariance of the channels, from 3 to 5 kHz on upwards. Attacks stay as they are. `balanced`
takes the partials out before, told from repeating noise by their phase, which moves on from row to row; `strong` does not,
exchanges more and dulls overtones. The likeness of the sound over 5 kHz to itself a row or more before
(95th percentile, chance is about 0.1), and what becomes of the partials over 4 kHz:

| Song | `off` | `balanced` | `strong` | partials, `balanced` / `strong` |
|---|---|---|---|---|
| Japanese | 0.52 | 0.27 | 0.14 | -2.6 / -5.4 dB |
| German | 0.44 | 0.21 | 0.11 | -1.6 / -3.7 dB |
| English, dense synth rock | 0.43 | 0.20 | 0.13 | -2.2 / -4.5 dB |

In blind listening `strong` was preferred on voices with much noise and `balanced`, over the unfiltered sound too, on a dense
song without. The power still pulses a little with the decoder's frames, 100 times a second. A minute of music takes
0.03 s on the card; with `off` the sound is the decoder's.

## On the card

| Part | Format | Engine |
|---|---|---|
| language model | trellis code, 4 bits (the delta-nets' two small projections int8) | the one of Qwen3.8-27B ([qwen38-27b.md](qwen38-27b.md)), with `loop` in `model.card` |
| text encoders | f16 | `cardbuild`'s, layer by layer from the checkpoint |
| transformer | int8 weights, made at load, and activations; the recurrence in blocks of 16 rows as the chat models' prefill has it, in both directions, f16 with f32 sums | `musicgen::tower`: all rows of the song in each dispatch |
| decoder | f16, sums and the transform f32 | `musicgen::decoder` |
| noise filter | f32 | `musicgen::filter` |

- **Build.** The language model is calibrated on 31 songs (96160 tokens) that a first build wrote
  from descriptions and lyrics made for this project (`crates/musicgen/calib`). The transformer and
  the decoder are read from the checkpoint, which has to stay where it was.
- **Drafts.** While it writes the plan and the score the model checks up to 7 guesses a call at what follows,
  from what followed the same tokens before in this text and in the scores that the build is calibrated on (`musicgen::guess`).
  They change the time only: the song is the same bit by bit. Music tokens do not repeat, and the model's own drafter, right for
  one token in five there by its authors' measurements, would not pay for itself.
- **Music tokens** are drawn by the card itself, 32 at a time, with the sampler's rules and its random numbers.
- **Order of work.** Each part is loaded while the one before it works, if there is room for both, and the text encoders run
  while the music tokens are written.
- **The decoder** takes pieces of 256 rows that share 20, all that a row's sound depends on: the pieces do not
  show. It needs 2.5 GB of VRAM.

## Accuracy

The language model against its bf16 original, KL per token over songs that the original wrote:

| Song | Music tokens | Score |
|---|---|---|
| English | 0.007 | 0.002 |
| Chinese | 0.014 | 0.002 |
| Japanese | 0.008 | 0.002 |
| instrumental | 0.010 | - |

Plans are between 0.002 and 0.016. In 8 bits it would be 0.0005 on music tokens, at about twice the
bytes read for each of them.

The sound of the same music tokens and the same noise, with the original's sampler and without the noise filter, as the mean distance of log mel
spectra:

| | dB |
|---|---|
| this transformer and decoder against the original in f32 | 0.185 |
| the original in bf16 against itself in f32 | 0.111 |
| this one against the original as it runs by default, seven songs | 0.19 to 0.27 |

The decoder alone reproduces the original's f32 sound at 55.3 dB (the original's own f16: 51.9 dB).
Prompts have the original's tokens, the noise of a seed is torch's, and loudness and limiter change
the samples as the original's do, to 3 of 2^23.

## Speed and energy

From start to end with the files in the system's cache, energy of the processor package and the GPU:

| Music | Time | Language model with the encoders / transformer / decoder | Energy |
|---|---|---|---|
| 60 s | 6.7 s | 4.6 / 0.6 / 0.9 s | 1.5 kJ |
| 230 s | 20.9 s | 15.1 / 2.1 / 3.0 s | 4.9 kJ |
| 600 s | 53.0 s | 37.2 / 7.3 / 7.6 s | 13.3 kJ |
| 479 s with `--no-score` and 6 GiB of VRAM | 37.7 s | 25.3 / 5.4 / 6.0 s | 9.5 kJ |

The language model writes about 495 music tokens a second, 20 seconds of music; the original writes
31 on the same GPU. The rest of its time in the table goes to the plan, the score and the text encoders. The first start of a new `qcli.exe` takes 8 s more, while the driver compiles the
kernels.

## Checks

`cargo run --release -p musicgen --features vulkan --example acecheck` compares every part with dumps of
the original program (its head lists the commands) and runs the noise filter alone; `dit-song` compares the transformer with itself in f16 on
any `.song` file, for which no dump is needed. And `q35check` (`crates/chat/examples`) the language
model's engine with reference points.

## License

The weights are under the *ACE Music v1 Flash Community License Agreement*: commercial use is free
below a yearly revenue of USD 500,000; a service whose main purpose is generating music needs
a license of its own; outputs may not train other models; a product that uses the model shows "ACE Music" and
https://acemusic.ai. Read the `LICENSE` that comes with them. A build is a derivative of ACE Music
v1 Flash under the same agreement.
