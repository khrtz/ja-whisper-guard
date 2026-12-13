<h1 align="center">ja-whisper-guard</h1>

<h3 align="center">Post-processing for Japanese Whisper output: remove hallucinations, fix word times, split into readable lines.</h3>

<p align="center">
  <a href="README.md">日本語</a> ・ English
</p>

<p align="center">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-257de0?style=flat-square">
  <img alt="Python 3.10-3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-257de0?style=flat-square">
  <img alt="faster-whisper / openai-whisper" src="https://img.shields.io/badge/input-faster--whisper%20%7C%20openai--whisper-666666?style=flat-square">
</p>

<p align="center">
  <img src="docs/images/hero.png" alt="Text Whisper produced over breathing and silence (ええええ, ご視聴ありがとうございました, アーメン) is dropped; the real speech is kept and split into bunsetsu" width="900">
</p>

---

**ja-whisper-guard** is a library for what comes after Whisper on Japanese audio.
It removes the sentences Whisper invents over silence or over voiced non-speech sounds such as breathing, laughter and
sighs (ご視聴ありがとうございました "thanks for watching", ええええええ), corrects word times that come out early using the
loudness of the audio, regroups token-level words into bunsetsu and 8-20 character lines, and lists person and place
name candidates.

All post-processing is **pure functions that need no model**. Pass faster-whisper or openai-whisper output (or dicts of
the same shape). The parts that run audio end to end (engines, Silero VAD, an HTTP server) are optional extras.

## What it solves

| Problem | Whisper alone | ja-whisper-guard |
| --- | --- | --- |
| Invented sentences over silence and non-speech sound | `no_speech_threshold` etc. stop some, but ご視聴ありがとうございました or ええええ often come with high confidence | Drops by stock phrases (two tiers), no-speech, confidence, repetition, gzip ratio, characters per second and non-speech character runs, with a reason for each |
| Speech missed after long non-speech sound | Running Silero VAD continuously, its RNN state locks into "no speech" (speech-time recall 0.470 on the hard mix) | Reset the state every 8 s window and take the max over overlaps (0.745 at the same threshold) |
| Whisper goes silent for a whole 30 s window after non-speech sound | Passing the whole file lost 20 s of speech on the hard mix | hybrid: one pass over the whole file, a second pass only over VAD speech regions left without text (accepted only if no_speech_prob < 0.6) |
| Word starts placed at the end of the previous word | median timing error 0.309 s | 10 ms RMS correction of starts and ends: 0.079 s |
| Japanese "words" are mostly 1-2 character tokens | word-by-word highlighting looks fragmented | SudachiPy bunsetsu (今日は / いい / 天気ですね。), lines split by pauses and punctuation |

Numbers are measured on test mixes built from TTS speech and synthesized non-speech sound ([Measured numbers](#measured-numbers)).

## Install

Not on PyPI; install from GitHub. Python 3.10-3.13.

```bash
pip install "ja-whisper-guard[ja] @ git+https://github.com/khrtz/ja-whisper-guard"          # post-processing only
pip install "ja-whisper-guard[all] @ git+https://github.com/khrtz/ja-whisper-guard"         # plus engines, VAD, server
```

| extra | adds | for |
| --- | --- | --- |
| (none) | numpy | `filter_segments`, `check_segment`, `snap_words`, `windowed_probs` |
| `ja` | SudachiPy, sudachidict-core | `postprocess`, `group_words`, `extract_entities` |
| `whisper` | faster-whisper, soundfile | `FasterWhisperEngine` (large-v3 int8 / fp16, a converted kotoba model) |
| `transformers` | transformers 5, torch | `HFWhisperEngine` (kotoba-whisper-v2.0) |
| `vad` | silero-vad, torch | `SileroVad` (state reset per window) |
| `server` | FastAPI, uvicorn | `ja-whisper-guard-server` |
| `all` | ja, whisper, vad, server | |

Put `ffmpeg` on PATH to read audio files (without it, only wav/flac via soundfile). faster-whisper on GPU needs CUDA 12 and
cuDNN 9 for CTranslate2 ([faster-whisper README](https://github.com/SYSTRAN/faster-whisper#gpu)).

## Usage

### Post-process Whisper output (no model)

```python
from ja_whisper_guard import filter_segments, postprocess

# faster-whisper / openai-whisper segments, or dicts of the same shape
segments = [
    {"start": 1.0, "end": 2.2, "text": "おやすみ、ゆいちゃん。", "avg_logprob": -0.21, "no_speech_prob": 0.04,
     "words": [{"start": 1.0 + 0.1 * i, "end": 1.1 + 0.1 * i, "word": c, "probability": 0.93}
               for i, c in enumerate("おやすみ、ゆいちゃん。")]},
    {"start": 30.0, "end": 33.0, "text": "ご視聴ありがとうございました", "avg_logprob": -0.35, "no_speech_prob": 0.41},
]

kept, dropped = filter_segments(segments)          # no model, no SudachiPy
print([s.text for s in kept], [d.reason for d in dropped])
# ['おやすみ、ゆいちゃん。'] ['phrase']

result = postprocess(segments)                     # needs the [ja] extra (SudachiPy)
for line in result.lines:
    print(line.start, line.end, [w.text for w in line.words])
# 1.0 2.1 ['おやすみ、', 'ゆいちゃん。']
print([(e.text, e.kind) for e in result.entities])
# [('ゆい', 'person')]
```

### With faster-whisper

```python
from faster_whisper import WhisperModel
from ja_whisper_guard import load_audio, postprocess

model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
audio = load_audio("talk.m4a")                    # 16 kHz mono float32 (ffmpeg)
segments, _ = model.transcribe(audio, language="ja", word_timestamps=True,
                               condition_on_previous_text=False, vad_filter=False)
result = postprocess(segments, audio=audio)       # with audio, word times are corrected
print(result.text)
```

Use `word_timestamps=True`. A segment without word times is treated as one word, so word-level filtering and timing
correction cannot work on it.

### End to end (hybrid)

```python
from ja_whisper_guard import Config, Transcriber

t = Transcriber(Config(engine="fw-large-v3-int8", mode="hybrid"))   # [whisper,vad,ja]; the model downloads on first use
r = t.transcribe("talk.m4a")
print(r.text, r.rtf)
r.to_dict(debug=True)   # segments (lines and words), entities, stats, debug.dropped (reasons)
```

## API

| Name | What it does |
| --- | --- |
| `to_segments(objs)` | faster-whisper `Segment` / openai-whisper dicts to `Segment` |
| `filter_segments(segs, params, speech=None)` -> `(kept, dropped)` | Drop hallucinated segments; with `speech` (VAD regions) also words outside them |
| `drop_nonverbal_words(words)` | Remove runs like あっ, はぁ, んっ from display words (keeps うん, はい, あっ、そうだ) |
| `snap_words(words, audio, sr)` | Correct word starts and ends with 10 ms RMS |
| `group_words(words)` / `split_lines(words)` | Tokens to bunsetsu / bunsetsu to lines |
| `extract_entities(lines)` | Person and place candidates (`Entity(start, end, text, kind)`) |
| `postprocess(segs, audio=None, regions=None, config=None)` -> `Result` | All of the above. `Result.lines`, `entities`, `dropped`, `to_dict()` |
| `Transcriber(Config(...)).transcribe(path_or_array)` -> `Result` | Engine + VAD + post-processing. `mode`: `hybrid`, `full`, `vad` |
| `SileroVad(VadParams())` / `windowed_probs(x, step, reset)` | VAD with per-window state reset |
| `make_engine(name, model=None)` | `fw-large-v3-int8`, `fw-large-v3-fp16`, `kotoba-v2-hf-fp16`, `kotoba-v2-ct2-fp16`, `kotoba-v2-ct2-int8` |

Tuning values are the defaults of `FilterParams`, `VadParams`, `SnapParams`, `LineParams` and `Config`; the evidence is
in code comments and [docs/evaluation.md](docs/evaluation.md) (Japanese). Drop reasons (`Dropped.reason`): `empty`,
`phrase`, `phrase_weak`, `no_speech`, `low_logprob`, `compression`, `repetition`, `outside_vad`, `no_words`,
`low_word_prob`, `cps`, `nonverbal`.

## How it works

<p align="center"><img src="docs/images/pipeline.png" alt="Audio, windowed VAD, Whisper pass 1, filters, uncovered VAD regions, Whisper pass 2, then five post-processing steps" width="900"></p>

### Hallucination filters (`filters.py`)

| Kind | Rule |
| --- | --- |
| Stock hallucinations | A segment containing ご視聴ありがとうございました, チャンネル登録, 字幕, 次回もお楽しみに ... (`STRONG_PHRASES`) is always dropped |
| Phrases people also say | A segment that is only ありがとうございました, おやすみなさい ... (`WEAK_PHRASES`) is dropped when avg_logprob < -0.6 or no_speech_prob > 0.3 |
| No speech | no_speech_prob > 0.6 and avg_logprob < -0.7 |
| Low confidence | avg_logprob < -1.2, or mean word probability < 0.35 |
| Repetition | A 1-8 character unit repeated 4+ times covers over 60 %, or gzip ratio > 2.4. Shorter repetition is collapsed to 3 words |
| Too fast | more than 18 characters per second |
| Voiced non-speech | Runs of words made only of vowels, ん, っ, the は row and long-vowel marks that are not interjections. Always when 3+ characters; shorter ones unless words follow within 0.4 s with probability >= 0.5 |
| Annotations | only （笑）, [音楽], ♪ |

### VAD with per-window state reset (`vad.py`)

<p align="center"><img src="docs/images/vad_reset.png" alt="After 16 s of non-speech sound the continuous run stays near 0 while the windowed reset returns to 0.9 on speech (schematic)" width="900"></p>

Run from the start of the file, Silero VAD's RNN state locked into "no speech" after long non-speech sound and missed
the following speech for seconds to tens of seconds (one sentence had mean probability 0.05 in a continuous run and 0.56
when the state was reset just before it). The audio is cut into 8 s windows with a 4 s hop, the state is reset per
window, and the maximum over overlaps is taken. All windows run as one batch, so 4.5 minutes of audio took 1.2 s
instead of 4.5-5.5 s on CPU.

### hybrid (`pipeline.transcribe_raw`)

The whole file goes to Whisper once. Then only the VAD speech regions not covered by words that survived the filters
(less than 30 % covered, at least 0.5 s) are cut out and transcribed again. Second-pass output contains both real speech
and hallucinations, so it is accepted only when no_speech_prob < 0.6 (over 48 second-pass segments in the evaluation,
real speech had 0.23-0.52 and hallucinations 0.74-0.92). Text already present within 2 s in the first pass is discarded
as a duplicate.

### Timing and lines (`timing.py`, `lines.py`)

- Start: moved later to where the 10 ms RMS comes within 14 dB of the word's peak (at least 0.06 s of the word is kept).
- End: moved later while the sound stays that loud, up to the next word's start and at most 0.4 s.
- Lines break on a pause of 1.2 s or more / exceeding 20 characters / a sentence end or 0.5 s pause once 8 characters
  are reached / a comma once 12 characters are reached. Lines under 4 characters join a neighbor across a pause under
  0.5 s. Punctuation is not counted.

## Measured numbers

<p align="center"><img src="docs/images/results.png" alt="CER and hallucinated characters with and without the filters, timing error, CER per input mode, VAD recall" width="900"></p>

**Conditions**: a 40-line script of everyday conversation between two people, read by a public Japanese TTS model
(Irodori-TTS v4.1-Small) with two voices created from text descriptions (a female and a male voice), mixed with
formula-synthesized non-speech sound (breathing, voiced non-speech vocalizations, rustling, noise swells) and room
noise. Three mixes of 4.5 minutes each with 125 s of speech: clean (speech only), easy (non-speech 6 dB below speech,
room noise -30 dB), hard (non-speech as loud as speech, room noise -15 dB). RTX 3080 10 GB, faster-whisper 1.2.1.
Construction and metric definitions: [docs/evaluation.md](docs/evaluation.md).

| Engine | Input | CER clean / easy / hard | Hallucinated chars (3 mixes) | Timing error, median | Person recall (precision) | RTF | Peak VRAM |
|---|---|---|---|---|---|---|---|
| **large-v3 int8_float16** | **hybrid** | **0.053 / 0.066 / 0.136** | **3** | **0.079 s** | **0.84 (0.90)** | 0.13 | **3.4 GB** |
| large-v3 int8_float16 | whole file | 0.053 / 0.071 / 0.226 | 3 | 0.083 s | 0.82 (0.90) | 0.08 | 3.4 GB |
| large-v3 int8_float16 | VAD chunks | 0.065 / 0.104 / 0.153 | 3 | 0.084 s | 0.82 (0.93) | 0.16 | 3.4 GB |
| large-v3 float16 | hybrid | 0.053 / 0.063 / 0.109 | 4 | 0.079 s | 0.89 (0.91) | 0.15 | 5.4 GB |
| kotoba-whisper-v2.0 (transformers fp16) | VAD chunks | 0.059 / 0.259 / 0.315 | 6 | 0.050 s | 0.71 (0.86) | 0.04 | 2.4 GB |

| Effect of post-processing (large-v3 int8, hybrid) | off | on |
|---|---|---|
| CER easy / hard | 0.230 / 0.327 | 0.066 / 0.136 |
| Hallucinated characters easy / hard | 95 / 95 | 0 / 3 |
| Word timing error, median (3 mixes) | 0.309 s | 0.079 s |
| Silero VAD speech-time recall easy / hard (threshold 0.5) | 0.693 / 0.470 | 0.838 / 0.745 |

- CER is the character edit distance without punctuation / reference length (588 characters per mix). Hallucinated
  characters are characters outside every reference line (with 0.5 s margins).
- TTS misreadings count as errors. Even on clean audio every engine stops near CER 0.05, mostly spelling variants such
  as 江ノ島 / 江の島.
- RTF is Whisper + VAD time / audio length; another job was using the same GPU, so it varies. All rows are in
  [docs/evaluation.md](docs/evaluation.md).

## Design decisions and what was tried and dropped

- **Default: large-v3 int8_float16 + hybrid.** float16 is slightly more accurate (hard CER 0.109 vs 0.136) but needs
  5.4 GB of VRAM; int8 fits in 3.4 GB.
- **VAD chunks only (`mode="vad"`) is not the default.** Speech the VAD misses never comes back, and the VAD marked 20-50 %
  of the synthetic voiced non-speech sound as speech, so it does not stop hallucinations either.
- **Whole file only (`mode="full"`)** is best on quiet audio but dropped 20 s of speech on the hard mix.
- **hybrid without the second-pass condition** picked up ご視聴ありがとうございました and アーメン in non-speech regions (17
  characters with fp16); no_speech_prob < 0.6 brought it to 4.
- **Two tiers of stock phrases.** ありがとうございました and おやすみなさい are also said for real, so they are dropped only when
  the decoder was unsure.
- **kotoba-whisper-v2.0** is fast (RTF 0.04) with the best word times (0.05 s), but with non-speech sound its CER rose to
  0.21-0.34 and on long audio it skipped sentences. Kept as an engine, not the default.
- **kotoba alignment heads from the last layer only** put words 10+ s off in the second half of a 30 s window; all heads
  of both decoder layers are used.
- **Formal nouns excluded from name candidates.** こと in 私のことちゃんと was taken as a name (precision 0.83 -> 0.90).
- `condition_on_previous_text=False` keeps a repeated or invented sentence from carrying over to the next window.

## Limitations

- The evaluation is one script read by two TTS voices with synthetic non-speech sound. It was not measured on real
  recordings (real breathing, laughter, whispers, overlapping speakers).
- Overlapping speakers and audio longer than 30 minutes (time, VRAM) were not measured.
- With the same int8 model, the first whole-file pass sometimes produced different output between runs (presumably GPU
  contention).
- Names and places are candidates with misses and false positives (person recall 0.84, precision 0.90). Use them as
  material for a person to review, not for automatic redaction.
- The stock phrase list targets Japanese hallucinations that come from video subtitles. It does not apply to other
  languages.
- The transformers kotoba engine decodes greedily without temperature fallback.

## HTTP server

```bash
pip install "ja-whisper-guard[all] @ git+https://github.com/khrtz/ja-whisper-guard"
JWG_ROOT=/data/audio ja-whisper-guard-server            # 127.0.0.1:8790
curl -s localhost:8790/transcribe -H 'content-type: application/json' -d '{"path": "/data/audio/talk.m4a"}'
```

`GET /health`, `POST /transcribe {"path", "debug"}`; the response is `Result.to_dict()`. Environment: `JWG_HOST`,
`JWG_PORT`, `JWG_ENGINE`, `JWG_MODEL`, `JWG_MODE`, `JWG_DEVICE`, `JWG_ROOT` (only files under this folder are accepted).
One file at a time.

## kotoba-whisper as CTranslate2

```bash
ct2-transformers-converter --model kotoba-tech/kotoba-whisper-v2.0 --output_dir models/kotoba-whisper-v2.0-ct2 \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16
# the converted config.json has large-v3's alignment_heads (layers 7-31); point them at the last of the 2 decoder layers
python -c "import json;p='models/kotoba-whisper-v2.0-ct2/config.json';c=json.load(open(p));c['alignment_heads']=[[1,h] for h in range(20)];json.dump(c,open(p,'w'),indent=1)"
```

```python
Transcriber(Config(engine="kotoba-v2-ct2-fp16", model="models/kotoba-whisper-v2.0-ct2"))
```

## Tests

```bash
pip install -e ".[ja,server]" pytest httpx soundfile
pytest                 # no model (fake engine and fake VAD), a few seconds
pytest -m model        # real model and GPU; needs the evaluation audio
```

Rebuilding the evaluation: [docs/evaluation.md](docs/evaluation.md). Rebuilding the figures:
`python scripts/make_figures.py` (matplotlib and Noto Sans CJK JP).

## License

MIT ([LICENSE](LICENSE)). No model weights are included (they are downloaded from the Hugging Face Hub on first use).

| Dependency / model | License | Used by |
| --- | --- | --- |
| numpy | BSD-3-Clause | core |
| SudachiPy / SudachiDict (core) | Apache-2.0 | `[ja]` |
| faster-whisper / CTranslate2 | MIT | `[whisper]` |
| Systran/faster-whisper-large-v3 (converted from openai/whisper-large-v3) | MIT (original weights Apache-2.0) | default engine |
| kotoba-tech/kotoba-whisper-v2.0 | Apache-2.0 | `kotoba-v2-*` |
| transformers | Apache-2.0 | `[transformers]` |
| PyTorch | BSD-3-Clause | `[transformers]`, `[vad]` |
| silero-vad (bundled weights) | MIT | `[vad]` |
| FastAPI / uvicorn | MIT / BSD-3-Clause | `[server]` |
| soundfile (libsndfile) | BSD-3-Clause (libsndfile LGPL-2.1) | fallback audio reader |
| Noto Sans CJK JP | SIL OFL 1.1 | figures only (not included) |

The TTS used for the evaluation and its voices are not included. The evaluation voices were created from text
descriptions and do not copy any real person's voice. If you evaluate with a TTS that imitates a reference voice, use
only voices you have the speaker's permission for.
