<h1 align="center">ja-whisper-guard</h1>

<h3 align="center">日本語の Whisper の出力から、でっち上げを落とし、時刻を合わせ、読める行に区切る後処理。</h3>

<p align="center">
  日本語 ・ <a href="README.en.md">English</a>
</p>

<p align="center">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-257de0?style=flat-square">
  <img alt="Python 3.10-3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-257de0?style=flat-square">
  <img alt="faster-whisper / openai-whisper" src="https://img.shields.io/badge/input-faster--whisper%20%7C%20openai--whisper-666666?style=flat-square">
</p>

<p align="center">
  <img src="docs/images/hero.png" alt="息やため息の上に Whisper が出した「ええええ」「ご視聴ありがとうございました」「アーメン」を落とし、本物の発話だけを文節に区切って残す" width="900">
</p>

---

**ja-whisper-guard** は、日本語の音声を Whisper で文字にしたあとの後処理のライブラリです。
声のない所や、息・笑い・ため息のような有声の非言語音の上に Whisper が出す文（「ご視聴ありがとうございました」「ええええええ」）を落とし、
早めにずれる語の時刻を音の大きさで直し、トークン単位の語を文節にまとめて 8〜20 文字の行に区切り、人名・地名の候補を出します。

後処理はすべて**モデルなしで動く純粋関数**です。faster-whisper・openai-whisper の出力（または同じ形の dict）をそのまま渡せます。
音声から文字までを通しで回す部分（エンジン、Silero VAD、HTTP サーバー）は extras に分けています。

## 何が解けるのか

| 起きること | Whisper だけのとき | ja-whisper-guard |
| --- | --- | --- |
| 声のない所・非言語音の上に、無い文を出す | `no_speech_threshold` などで一部は止まるが、「ご視聴ありがとうございました」「ええええ」は確信度が高いまま出る | 決まり文句（2 段）・声なし・確信度・繰り返し・gzip 比・1 秒あたりの文字数・非言語音の字の並びで落とす。理由つきで返す |
| 長い非言語音のあとの声を取りこぼす | Silero VAD を頭から続けて回すと、RNN の状態が「声なし」に張り付く（発話の時間の再現率 hard 0.470） | 8 秒の窓ごとに状態を戻し、重なりの最大を取る（同じ閾値で 0.745） |
| 非言語音のあとで 30 秒の窓ごと黙る | 全体を渡すと hard で 20 秒の声が丸ごと消えた | hybrid：全体を 1 回、文字の残らなかった VAD の区間だけもう 1 回（2 回目は no_speech_prob < 0.6 のときだけ採用） |
| 語の始まりが前の語の終わりに置かれる | 時刻のずれの中央値 0.309 秒 | 10 ms の RMS で始まりと終わりを直して 0.079 秒 |
| 日本語の「語」がほぼ 1〜2 文字のトークン | 歌詞のように語ごとに光らせると細切れになる | SudachiPy で文節（今日は／いい／天気ですね。）にまとめ、間と句読点で行に区切る |

数値は、TTS の声と合成の非言語音で作った評価の音声での実測です（[実測の数値](#実測の数値)）。

## インストール

PyPI には登録していません。GitHub から入れます。Python 3.10〜3.13。

```bash
pip install "ja-whisper-guard[ja] @ git+https://github.com/khrtz/ja-whisper-guard"          # 後処理だけ
pip install "ja-whisper-guard[all] @ git+https://github.com/khrtz/ja-whisper-guard"         # エンジン・VAD・サーバーも
```

| extra | 入るもの | 使う所 |
| --- | --- | --- |
| （なし） | numpy | `filter_segments`、`check_segment`、`snap_words`、`windowed_probs` |
| `ja` | SudachiPy、sudachidict-core | `postprocess`、`group_words`、`extract_entities` |
| `whisper` | faster-whisper、soundfile | `FasterWhisperEngine`（large-v3 int8 / fp16、変換した kotoba） |
| `transformers` | transformers 5、torch | `HFWhisperEngine`（kotoba-whisper-v2.0） |
| `vad` | silero-vad、torch | `SileroVad`（窓ごとに状態を戻す） |
| `server` | FastAPI、uvicorn | `ja-whisper-guard-server` |
| `all` | ja・whisper・vad・server | |

音声ファイルの読み込みには `ffmpeg` を PATH に置きます（なければ soundfile で wav・flac だけ読みます）。
GPU で faster-whisper を使うときは、CTranslate2 が CUDA 12 と cuDNN 9 を必要とします（[faster-whisper の README](https://github.com/SYSTRAN/faster-whisper#gpu)）。

## 使い方

### Whisper の出力を後処理する（モデル不要）

```python
from ja_whisper_guard import filter_segments, postprocess

# faster-whisper / openai-whisper のセグメント、または同じ形の dict
segments = [
    {"start": 1.0, "end": 2.2, "text": "おやすみ、ゆいちゃん。", "avg_logprob": -0.21, "no_speech_prob": 0.04,
     "words": [{"start": 1.0 + 0.1 * i, "end": 1.1 + 0.1 * i, "word": c, "probability": 0.93}
               for i, c in enumerate("おやすみ、ゆいちゃん。")]},
    {"start": 30.0, "end": 33.0, "text": "ご視聴ありがとうございました", "avg_logprob": -0.35, "no_speech_prob": 0.41},
]

kept, dropped = filter_segments(segments)          # モデルも SudachiPy も不要
print([s.text for s in kept], [d.reason for d in dropped])
# ['おやすみ、ゆいちゃん。'] ['phrase']

result = postprocess(segments)                     # [ja] extra（SudachiPy）が要る
for line in result.lines:
    print(line.start, line.end, [w.text for w in line.words])
# 1.0 2.1 ['おやすみ、', 'ゆいちゃん。']
print([(e.text, e.kind) for e in result.entities])
# [('ゆい', 'person')]
```

### faster-whisper と組み合わせる

```python
from faster_whisper import WhisperModel
from ja_whisper_guard import load_audio, postprocess

model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
audio = load_audio("talk.m4a")                    # 16 kHz モノラル float32（ffmpeg）
segments, _ = model.transcribe(audio, language="ja", word_timestamps=True,
                               condition_on_previous_text=False, vad_filter=False)
result = postprocess(segments, audio=audio)       # audio を渡すと語の時刻を音で直す
print(result.text)
```

`word_timestamps=True` を推奨します。語の時刻がないセグメントは 1 語として扱うので、語の単位の除去と時刻の補正が効きません。

### 音声から通しで回す（hybrid）

```python
from ja_whisper_guard import Config, Transcriber

t = Transcriber(Config(engine="fw-large-v3-int8", mode="hybrid"))   # [whisper,vad,ja]。モデルは初回に取得
r = t.transcribe("talk.m4a")
print(r.text, r.rtf)
r.to_dict(debug=True)   # segments（行と語）、entities、stats、debug.dropped（落とした理由）
```

## API の要点

| 名前 | 役割 |
| --- | --- |
| `to_segments(objs)` | faster-whisper の `Segment`・openai-whisper の dict を `Segment` にする |
| `filter_segments(segs, params, speech=None)` → `(kept, dropped)` | でっち上げの区間を落とす。`speech` に VAD の区間を渡すと外の語も落とす |
| `drop_nonverbal_words(words)` | 表示用の語から「あっ」「はぁ」「んっ」の並びを落とす（「うん」「はい」「あっ、そうだ」は残す） |
| `snap_words(words, audio, sr)` | 語の始まりと終わりを 10 ms の RMS で直す |
| `group_words(words)` / `split_lines(words)` | トークンを文節にまとめる／行に区切る |
| `extract_entities(lines)` | 人名・地名の候補（`Entity(start, end, text, kind)`） |
| `postprocess(segs, audio=None, regions=None, config=None)` → `Result` | 上の全部。`Result.lines`・`entities`・`dropped`・`to_dict()` |
| `Transcriber(Config(...)).transcribe(path_or_array)` → `Result` | エンジン＋VAD＋後処理。`mode` は `hybrid`・`full`・`vad` |
| `SileroVad(VadParams())` / `windowed_probs(x, step, reset)` | 窓ごとに状態を戻す VAD |
| `make_engine(name, model=None)` | `fw-large-v3-int8`・`fw-large-v3-fp16`・`kotoba-v2-hf-fp16`・`kotoba-v2-ct2-fp16`・`kotoba-v2-ct2-int8` |

チューニング値は `FilterParams`・`VadParams`・`SnapParams`・`LineParams`・`Config` の既定値にまとめ、根拠をコメントと
[docs/evaluation.md](docs/evaluation.md) に書いています。落とした理由（`Dropped.reason`）は `empty`・`phrase`・`phrase_weak`・
`no_speech`・`low_logprob`・`compression`・`repetition`・`outside_vad`・`no_words`・`low_word_prob`・`cps`・`nonverbal` です。

## しくみ

<p align="center"><img src="docs/images/pipeline.png" alt="音声、窓つき VAD、Whisper の 1 回目、フィルタ、文字の残らなかった VAD 区間、Whisper の 2 回目、そのあと後処理の 5 段" width="900"></p>

### でっち上げの除去（`filters.py`）

| 種類 | 基準 |
| --- | --- |
| 典型的なでっち上げ文 | 「ご視聴ありがとうございました」「チャンネル登録」「字幕」「次回もお楽しみに」など（`STRONG_PHRASES`）を含む区間は必ず |
| 普通にも言う決まり文句 | 「ありがとうございました」「おやすみなさい」など（`WEAK_PHRASES`）だけの区間は、avg_logprob < −0.6 か no_speech_prob > 0.3 のとき |
| 声なし | no_speech_prob > 0.6 かつ avg_logprob < −0.7 |
| 自信のない区間 | avg_logprob < −1.2、または語の確率の平均 < 0.35 |
| 繰り返し | 1〜8 文字の並びが 4 回以上続く部分が 6 割を超える、または gzip の圧縮率 > 2.4。超えない繰り返しは語の単位で 3 回にまとめる |
| 速すぎる文字 | 1 秒あたり 18 文字を超える |
| 有声の非言語音 | 母音・ん・っ・は行・伸ばしだけの語の並びで、相づちでないもの。3 文字以上は必ず、2 文字以下でも 0.4 秒以内に言葉が続かないか確率 0.5 未満なら |
| 注釈 | （笑）・[音楽]・♪ だけ |

### 窓ごとに状態を戻す VAD（`vad.py`）

<p align="center"><img src="docs/images/vad_reset.png" alt="16 秒の非言語音のあと、続けて回した確率は 0 近くに張り付き、窓ごとに状態を戻すと発話で 0.9 に戻る（模式図）" width="900"></p>

Silero VAD を音声の頭から続けて回すと、長い非言語音のあとで RNN の状態が「声なし」に張り付き、その後の声を数秒〜数十秒取りこぼしました
（ある 1 文の確率の平均が、続けて回すと 0.05、直前で状態を戻すと 0.56）。8 秒の窓を 4 秒ずつずらして窓ごとに状態を戻し、
重なりの最大を取ります。窓をまとめて batch で回すので、4 分半の音声で 4.5〜5.5 秒が 1.2 秒（CPU）になりました。

### hybrid（`pipeline.transcribe_raw`）

音声の全体を Whisper に 1 回渡し、フィルタを通ったあとの語で覆われていない VAD の声の区間（覆われた時間が 3 割未満、0.5 秒以上）だけを
切り出してもう 1 回渡します。2 回目の区間には本物の声もでっち上げも出るので、no_speech_prob < 0.6 のときだけ採用します
（評価の 2 回目の 48 区間で、本物の声は 0.23〜0.52、でっち上げは 0.74〜0.92 に分かれました）。1 回目の前後 2 秒に同じ文字列があれば
二重として捨てます。

### 時刻の補正と行の区切り（`timing.py`・`lines.py`）

- 始まり：語の区間で 10 ms の RMS が語の中の最大から 14 dB 以内に入った所まで後ろへ（最低 0.06 秒は残す）。
- 終わり：その大きさが続く所まで、次の語の始まりと 0.4 秒を超えない範囲で前へ伸ばす。
- 行：1.2 秒以上の間／次の語で 20 文字を超える／8 文字以上で文末か 0.5 秒以上の間／12 文字以上で読点、で改行。4 文字未満の行は、
  間が 0.5 秒未満なら隣とつなぐ。文字数は句読点を数えない。

## 実測の数値

<p align="center"><img src="docs/images/results.png" alt="除去の有無での CER とでっち上げの文字数、時刻のずれ、入力の作り方ごとの CER、VAD の再現率" width="900"></p>

**条件**：二人の日常会話の台本 40 文を、公開の日本語 TTS（Irodori-TTS v4.1-Small）で 2 つの声（声の説明文から作った女性・男性の声）に
読ませ、数式で合成した非言語音（息、有声の非言語音、衣擦れ、雑音のうねり）と部屋の雑音を混ぜた 3 本（各 4 分半、声 125 秒）。
clean は声だけ、easy は非言語音が声より 6 dB 小さく部屋の雑音 −30 dB、hard は非言語音が声と同じ大きさで部屋の雑音 −15 dB。
RTX 3080 10 GB、faster-whisper 1.2.1。作り方と指標の定義は [docs/evaluation.md](docs/evaluation.md)。

| エンジン | 入力 | CER clean / easy / hard | でっち上げ（字、3 本の計） | 時刻のずれ 中央値 | 人名 再現率（適合率） | RTF | VRAM 最大 |
|---|---|---|---|---|---|---|---|
| **large-v3 int8_float16** | **hybrid** | **0.053 / 0.066 / 0.136** | **3** | **0.079 秒** | **0.84（0.90）** | 0.13 | **3.4 GB** |
| large-v3 int8_float16 | 全体 | 0.053 / 0.071 / 0.226 | 3 | 0.083 秒 | 0.82（0.90） | 0.08 | 3.4 GB |
| large-v3 int8_float16 | VAD で切り出し | 0.065 / 0.104 / 0.153 | 3 | 0.084 秒 | 0.82（0.93） | 0.16 | 3.4 GB |
| large-v3 float16 | hybrid | 0.053 / 0.063 / 0.109 | 4 | 0.079 秒 | 0.89（0.91） | 0.15 | 5.4 GB |
| kotoba-whisper-v2.0（transformers fp16） | VAD で切り出し | 0.059 / 0.259 / 0.315 | 6 | 0.050 秒 | 0.71（0.86） | 0.04 | 2.4 GB |

| 後処理の効果（large-v3 int8、hybrid） | なし | あり |
|---|---|---|
| CER easy / hard | 0.230 / 0.327 | 0.066 / 0.136 |
| でっち上げ easy / hard（字） | 95 / 95 | 0 / 3 |
| 語の時刻のずれ 中央値（3 本） | 0.309 秒 | 0.079 秒 |
| Silero VAD の発話の時間の再現率 easy / hard（閾値 0.5） | 0.693 / 0.470 | 0.838 / 0.745 |

- CER は句読点を除いた文字の編集距離 ÷ 正解の文字数（1 本 588 字）。でっち上げは正解の発話の前後 0.5 秒の外に出た文字の数。
- TTS の読み違いも誤りに数えています。clean でもどのエンジンも CER 0.05 前後で止まり、多くは「江ノ島／江の島」のような表記のゆれです。
- RTF は Whisper と VAD の時間 ÷ 音声の長さ。同じ GPU でほかの作業が動いていたので揺れます。全行は [docs/evaluation.md](docs/evaluation.md)。

## 設計の判断と試して捨てたもの

- **既定は large-v3 int8_float16 ＋ hybrid**。float16 は精度がわずかに上（hard の CER 0.109 対 0.136）だが VRAM が 5.4 GB。
  int8 は 3.4 GB に収まる。
- **VAD で切り出すだけ（`mode="vad"`）は既定にしない**。VAD が取りこぼした声は戻らず、合成の有声の非言語音を VAD は 2〜5 割声と判定するので、
  でっち上げ対策としても決め手にならなかった。
- **全体を渡すだけ（`mode="full"`）** は静かな音声では最も良いが、hard で 20 秒の声を丸ごと落とした。
- **2 回目の条件なしの hybrid** は、非言語音の区間で「ご視聴ありがとうございました」「アーメン」を拾った（fp16 で 17 字）。no_speech_prob < 0.6
  を足して 4 字。
- **決まり文句は 2 段にした**。「ありがとうございました」「おやすみなさい」は普通にも言うので、確信度が低いときだけ落とす。
- **kotoba-whisper-v2.0** は速く（RTF 0.04）語の時刻も最も合う（0.05 秒）が、非言語音が混ざると CER 0.21〜0.34 に上がり、
  長い音声を続けて読むと文を飛ばした。エンジンとしては残し、既定にはしない。
- **kotoba の alignment_heads を最後の層だけにする**と、30 秒の窓の後半で語が 10 秒以上ずれた。2 層の全ヘッドを使う。
- **人名の候補に形式名詞を除く語を足した**。「私のことちゃんと」の「こと」が人名になっていた（適合率 0.83 → 0.90）。
- `condition_on_previous_text=False`：前の文に引きずられた繰り返しとでっち上げを防ぐ。

## 制限・既知の課題

- 評価は TTS の 2 つの声と合成の非言語音で作った 1 種類の台本だけです。実際の録音（本物の息・笑い・ささやき・2 人の声の重なり）では
  測っていません。
- 話者の重なり、30 分を超える長い音声の時間と VRAM は測っていません。
- 同じ int8 でも、実行ごとに全体を渡した 1 回目の出力が変わることがありました（GPU の取り合いと推測）。
- 人名・地名は候補です。漏れも誤検出もあります（人名の再現率 0.84・適合率 0.90）。自動で伏せる用途には使わず、人が確かめる材料にしてください。
- 決まり文句の一覧は日本語の動画字幕由来のでっち上げに合わせています。ほかの言語には使えません。
- kotoba の transformers 版は貪欲デコードだけで、温度のフォールバックはありません。

## HTTP サーバー

```bash
pip install "ja-whisper-guard[all] @ git+https://github.com/khrtz/ja-whisper-guard"
JWG_ROOT=/data/audio ja-whisper-guard-server            # 127.0.0.1:8790
curl -s localhost:8790/transcribe -H 'content-type: application/json' -d '{"path": "/data/audio/talk.m4a"}'
```

`GET /health`、`POST /transcribe {"path", "debug"}`。応答は `Result.to_dict()`。環境変数は `JWG_HOST`・`JWG_PORT`・`JWG_ENGINE`・
`JWG_MODEL`・`JWG_MODE`・`JWG_DEVICE`・`JWG_ROOT`（指定すると、そのフォルダの下のファイルだけを受け付ける）。処理は 1 本ずつです。

## kotoba-whisper を CTranslate2 で使う

```bash
ct2-transformers-converter --model kotoba-tech/kotoba-whisper-v2.0 --output_dir models/kotoba-whisper-v2.0-ct2 \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16
# 変換後の config.json の alignment_heads は large-v3 のもの（層 7〜31）なので、2 層のデコーダの最後の層に直す
python -c "import json;p='models/kotoba-whisper-v2.0-ct2/config.json';c=json.load(open(p));c['alignment_heads']=[[1,h] for h in range(20)];json.dump(c,open(p,'w'),indent=1)"
```

```python
Transcriber(Config(engine="kotoba-v2-ct2-fp16", model="models/kotoba-whisper-v2.0-ct2"))
```

## テスト

```bash
pip install -e ".[ja,server]" pytest httpx soundfile
pytest                 # モデルなし（偽のエンジンと偽の VAD）、数秒
pytest -m model        # 実際のモデルと GPU、評価の音声が要る
```

評価の作り直しは [docs/evaluation.md](docs/evaluation.md)、図の作り直しは `python scripts/make_figures.py`（matplotlib と Noto Sans CJK JP）。

## ライセンス

MIT（[LICENSE](LICENSE)）。モデルの重みは含みません（初回の利用時に Hugging Face Hub から取得します）。

| 依存・モデル | ライセンス | 使う所 |
| --- | --- | --- |
| numpy | BSD-3-Clause | 本体 |
| SudachiPy / SudachiDict（core） | Apache-2.0 | `[ja]` |
| faster-whisper / CTranslate2 | MIT | `[whisper]` |
| Systran/faster-whisper-large-v3（openai/whisper-large-v3 の変換） | MIT（元の重みは Apache-2.0） | 既定のエンジン |
| kotoba-tech/kotoba-whisper-v2.0 | Apache-2.0 | `kotoba-v2-*` |
| transformers | Apache-2.0 | `[transformers]` |
| PyTorch | BSD-3-Clause | `[transformers]`・`[vad]` |
| silero-vad（同梱の重み） | MIT | `[vad]` |
| FastAPI / uvicorn | MIT / BSD-3-Clause | `[server]` |
| soundfile（libsndfile） | BSD-3-Clause（libsndfile は LGPL-2.1） | 読み込みの予備 |
| Noto Sans CJK JP | SIL OFL 1.1 | 図の作成だけ（同梱しない） |

評価に使った TTS とその声は同梱していません。評価の声は声の説明文から作ったもので、実在の人の声を複製していません。
参照音声で声をまねる TTS を評価に使うときは、本人の許諾がある声だけを使ってください。
