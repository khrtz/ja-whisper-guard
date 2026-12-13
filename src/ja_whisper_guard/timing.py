"""Correct word times with the loudness of the audio.

Whisper tends to put the start of a word at the end of the previous word (the start of the pause between them),
and the end of a word slightly early. On our evaluation (faster-whisper large-v3, clean audio) the median signed
error was -0.35 s at sentence starts, -0.68 s after a comma and -0.16 s at sentence ends.

- :func:`snap_starts` moves a word's start later, to the first 10 ms frame whose RMS is within ``rise_db`` (14 dB)
  of the loudest frame inside that word.
- :func:`snap_ends` moves a word's end later while the sound stays within ``rise_db`` of the word's peak, up to the
  next word's start and at most ``max_extend_sec`` (0.4 s).

Together they took the median absolute timing error from 0.309 s to 0.079 s (int8 hybrid, three test mixes).
Text is never changed. Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Word


@dataclass
class SnapParams:
    rise_db: float = 14.0
    hop_sec: float = 0.01
    min_word_sec: float = 0.06  # a word keeps at least this length after moving its start
    min_shift_sec: float = 0.04  # smaller moves are ignored
    max_extend_sec: float = 0.4  # how far an end may move


def frame_db(x: np.ndarray, sr: int, hop_sec: float = 0.01) -> np.ndarray:
    """RMS in dB per ``hop_sec`` frame."""
    hop = int(hop_sec * sr)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    r = np.sqrt((x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(r)


def snap_starts(words: list[Word], db: np.ndarray, p: SnapParams | None = None) -> list[Word]:
    p = p or SnapParams()
    out = []
    for w in words:
        a, b = max(0, int(w.start / p.hop_sec)), min(len(db), int(w.end / p.hop_sec))
        if b - a < 3:
            out.append(w)
            continue
        seg = db[a:b]
        thr = seg.max() - p.rise_db
        k = int(np.argmax(seg >= thr))
        t = min((a + k) * p.hop_sec, w.end - p.min_word_sec)
        out.append(Word(round(t, 3), w.end, w.text, w.prob) if t - w.start >= p.min_shift_sec else w)
    return out


def snap_ends(words: list[Word], db: np.ndarray, p: SnapParams | None = None) -> list[Word]:
    p = p or SnapParams()
    out = []
    for i, w in enumerate(words):
        a, b = max(0, int(w.start / p.hop_sec)), min(len(db), int(w.end / p.hop_sec))
        if b - a < 3:
            out.append(w)
            continue
        thr = db[a:b].max() - p.rise_db
        limit = w.end + p.max_extend_sec
        if i + 1 < len(words):
            limit = min(limit, words[i + 1].start)
        k = b
        kmax = min(len(db), int(limit / p.hop_sec))
        while k < kmax and db[k] >= thr:
            k += 1
        t = k * p.hop_sec
        out.append(Word(w.start, round(t, 3), w.text, w.prob) if t - w.end >= p.min_shift_sec else w)
    return out


def snap_words(words: list[Word], audio: np.ndarray, sr: int = 16000, p: SnapParams | None = None) -> list[Word]:
    """Correct starts, then ends, of display words against mono audio."""
    p = p or SnapParams()
    db = frame_db(audio, sr, p.hop_sec)
    return snap_ends(snap_starts(words, db, p), db, p)
