"""Conversion from faster-whisper objects and openai-whisper style dicts."""

from dataclasses import dataclass

import numpy as np

from ja_whisper_guard import filter_segments, to_segment, to_segments
from ja_whisper_guard.audio import resample
from ja_whisper_guard.types import Segment, Word


@dataclass
class FwWord:  # same attributes as faster_whisper.transcribe.Word
    start: float
    end: float
    word: str
    probability: float


@dataclass
class FwSegment:  # same attributes as faster_whisper.transcribe.Segment (subset)
    start: float
    end: float
    text: str
    words: list
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    temperature: float


def test_faster_whisper_objects():
    s = FwSegment(1.0, 1.4, "うん", [FwWord(1.0, 1.2, "う", 0.9), FwWord(1.2, 1.4, "ん", 0.8)], -0.3, 0.1, 1.1, 0.0)
    out = to_segment(s, offset=10.0)
    assert out == Segment(11.0, 11.4, "うん", [Word(11.0, 11.2, "う", 0.9), Word(11.2, 11.4, "ん", 0.8)],
                          -0.3, 0.1, 1.1, 0.0)


def test_dicts_without_words_become_one_word():
    out = to_segments([{"start": 0.0, "end": 1.0, "text": "こんにちは", "avg_logprob": 0.0}])
    assert len(out[0].words) == 1 and out[0].words[0].text == "こんにちは" and out[0].words[0].prob == 1.0
    assert out[0].compression_ratio > 0


def test_filter_segments_returns_kept_and_dropped():
    segs = [
        {"start": 5.0, "end": 7.0, "text": "チャンネル登録お願いします", "avg_logprob": -0.1},
        {"start": 0.0, "end": 1.0, "text": "こんにちは", "avg_logprob": -0.2,
         "words": [{"start": 0.1 * i, "end": 0.1 * i + 0.1, "text": c, "prob": 0.9} for i, c in enumerate("こんにちは")]},
    ]
    kept, dropped = filter_segments(segs)
    assert [s.text for s in kept] == ["こんにちは"]
    assert [d.reason for d in dropped] == ["phrase"]


def test_resample_keeps_length_and_tone():
    sr = 48000
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = resample(x, sr, 16000)
    assert len(y) == 16000
    ref = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    assert np.abs(y[100:-100] - ref[100:-100]).max() < 1e-3
