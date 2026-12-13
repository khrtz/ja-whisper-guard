"""Tests with a real model (`pytest -m model`). Need the [whisper,vad,ja] extras, a GPU, and the evaluation audio."""

import json
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"
pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def transcriber():
    from ja_whisper_guard import Config, Transcriber

    return Transcriber(Config())


def test_clip_is_transcribed_with_words(transcriber):
    clip = EVAL / "data" / "clips" / "F00.wav"
    if not clip.exists():
        pytest.skip("make the evaluation clips first (eval/make_clips.py)")
    r = transcriber.transcribe(clip)
    assert "寝" in r.text
    assert any(e.kind == "person" for e in r.entities)
    assert r.rtf < 1.0


def test_hard_mix_quality(transcriber):
    wav = EVAL / "data" / "mix_hard.wav"
    if not wav.exists():
        pytest.skip("build the evaluation audio first (docs/evaluation.md)")
    import sys

    sys.path.insert(0, str(EVAL))
    from metrics import evaluate

    gt = json.loads((EVAL / "data" / "gt_hard.json").read_text(encoding="utf-8"))
    m = evaluate(transcriber.transcribe(wav).to_dict(), gt)
    assert m["cer"] < 0.15
    assert m["fab_chars"] < 30
    assert m["person"]["recall"] >= 0.7
