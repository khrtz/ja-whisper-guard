"""The three modes (hybrid, full, vad) with a fake engine and a fake VAD, and model-free postprocess()."""

import numpy as np
from helpers import seg

from ja_whisper_guard import Config, Transcriber, postprocess
from ja_whisper_guard.types import Region


class FakeVad:
    def __init__(self, regions):
        self._r = regions

    def regions(self, x, sr=16000):
        return list(self._r)


class ByOffsetEngine:
    """Returns ``first`` for the whole-file pass (offset 0) and ``second`` for re-run chunks."""

    name = "fake"

    def __init__(self, first, second):
        self.first, self.second, self.calls = first, second, []

    def transcribe(self, x, offset=0.0):
        self.calls.append((round(offset, 2), round(len(x) / 16000, 2)))
        if offset == 0.0:
            return list(self.first)
        return [seg(t, offset + 0.1, step=0.1) for t in self.second]


def _run(mode, first, second, regions):
    eng = ByOffsetEngine(first, second)
    t = Transcriber(Config(engine="fake", mode=mode, snap_params=None), engine=eng, vad=FakeVad(regions))
    d = t.transcribe(np.zeros(16000 * 30, np.float32)).to_dict(debug=True)
    return d, eng


def test_hybrid_retranscribes_speech_where_first_pass_was_empty_or_hallucinated():
    first = [seg("たくみくん、もう寝た？", 1.0, step=0.1), seg("ご視聴ありがとうございました", 20.0)]
    d, eng = _run("hybrid", first, ["あ、ばれた？ごめん。"], [Region(0.8, 2.3), Region(19.8, 22.0)])
    text = "".join(s["text"] for s in d["segments"])
    assert "たくみくん" in text and "ばれた" in text and "視聴" not in text
    assert eng.calls[0] == (0.0, 30.0)
    assert len(eng.calls) == 2 and eng.calls[1][0] == 19.8  # only one region is re-run
    assert d["debug"]["gaps"] == [[19.8, 22.0]]
    assert d["model"] == "fake+silero-vad:hybrid"


def test_hybrid_does_not_duplicate_covered_speech():
    first = [seg("ゆいちゃん、こっちおいで。", 1.0, step=0.1)]
    d, eng = _run("hybrid", first, ["ゆいちゃん"], [Region(0.8, 2.5)])
    assert len(eng.calls) == 1
    assert "".join(s["text"] for s in d["segments"]) == "ゆいちゃん、こっちおいで。"


def test_hybrid_second_pass_requires_low_no_speech_prob():
    class HighNoSpeech(ByOffsetEngine):
        def transcribe(self, x, offset=0.0):
            out = super().transcribe(x, offset)
            if offset:
                for s in out:
                    s.no_speech_prob = 0.8
            return out

    eng = HighNoSpeech([seg("たくみくん、もう寝た？", 1.0, step=0.1)], ["おめでとうございます"])
    t = Transcriber(Config(engine="fake", mode="hybrid", snap_params=None), engine=eng,
                    vad=FakeVad([Region(0.8, 2.3), Region(10.0, 13.0)]))
    r = t.transcribe(np.zeros(16000 * 20, np.float32))
    assert len(eng.calls) == 2 and "おめでとう" not in r.text


def test_full_mode_does_not_use_vad():
    d, eng = _run("full", [seg("おやすみ。", 1.0)], [], [])
    assert eng.calls == [(0.0, 30.0)] and d["model"] == "fake"


def test_vad_mode_transcribes_chunks_and_gates_words():
    d, eng = _run("vad", [], ["京都のお寺、また行きたいな。"], [Region(5.0, 8.0)])
    assert eng.calls == [(5.0, 3.0)]
    assert d["segments"][0]["text"] == "京都のお寺、また行きたいな。"
    assert d["entities"][0]["text"] == "京都"


def test_postprocess_accepts_faster_whisper_like_dicts():
    segs = [
        {"start": 1.0, "end": 2.0, "text": "おやすみ、ゆいちゃん。", "avg_logprob": -0.2, "no_speech_prob": 0.05,
         "words": [{"start": 1.0 + i * 0.1, "end": 1.1 + i * 0.1, "word": c, "probability": 0.9}
                   for i, c in enumerate("おやすみ、ゆいちゃん。")]},
        {"start": 30.0, "end": 33.0, "text": "ご視聴ありがとうございました", "avg_logprob": -0.3, "no_speech_prob": 0.4},
    ]
    r = postprocess(segs)
    assert r.text == "おやすみ、ゆいちゃん。"
    assert r.dropped_segments == 1 and r.dropped[0].reason == "phrase"
    assert [(e.text, e.kind) for e in r.entities] == [("ゆい", "person")]
    assert r.duration_sec == 33.0


def test_postprocess_snaps_word_times_to_audio():
    sr = 16000
    x = np.zeros(sr * 3, np.float32)
    x[int(1.0 * sr): int(1.8 * sr)] = 0.3 * np.sin(np.arange(int(0.8 * sr)) * 0.2)
    x += 1e-4 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    s = seg("ねえ", 0.6, step=0.4)  # Whisper put the start 0.4 s early
    r = postprocess([s], audio=x, sr=sr)
    assert abs(r.lines[0].start - 1.0) <= 0.02
