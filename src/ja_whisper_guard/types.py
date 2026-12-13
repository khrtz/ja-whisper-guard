"""Data shapes shared by every stage, and conversion from Whisper outputs.

All times are seconds from the start of the audio.
"""

from __future__ import annotations

import gzip
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Word:
    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Segment:
    """One Whisper segment (what an engine returns), with its decoder statistics."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0
    temperature: float = 0.0


@dataclass
class Dropped:
    """Something a filter removed, with the reason (see ``filters.REASONS``)."""

    start: float
    end: float
    text: str
    reason: str


@dataclass
class Region:
    start: float
    end: float


@dataclass
class Line:
    """A display line (8-20 characters by default) made of display words."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


def _getter(obj: Any):
    if isinstance(obj, Mapping):
        return lambda k, d=None: obj.get(k, d)
    return lambda k, d=None: getattr(obj, k, d)


def _ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / max(1, len(gzip.compress(b)))


def to_word(obj: Any, offset: float = 0.0) -> Word:
    """A word from faster-whisper (``.word``, ``.probability``), openai-whisper (dict) or a dict with ``text``/``prob``."""
    if isinstance(obj, Word):
        return Word(obj.start + offset, obj.end + offset, obj.text, obj.prob) if offset else obj
    get = _getter(obj)
    text = get("word")
    if text is None:
        text = get("text", "")
    prob = get("probability")
    if prob is None:
        prob = get("prob", 1.0)
    return Word(round(float(get("start")) + offset, 3), round(float(get("end")) + offset, 3), str(text), float(prob))


def to_segment(obj: Any, offset: float = 0.0) -> Segment:
    """A segment from faster-whisper, openai-whisper (dict) or a dict of the same shape.

    Without word timestamps the whole segment becomes one word (its probability is ``exp(avg_logprob)``); pass
    ``word_timestamps=True`` to Whisper for word-level filtering and timing.
    """
    if isinstance(obj, Segment) and not offset:
        return obj
    get = _getter(obj)
    text = str(get("text", "") or "")
    raw_start = float(get("start", 0.0) or 0.0)
    raw_end = get("end")
    start = raw_start + offset
    end = (float(raw_end) if raw_end is not None else raw_start) + offset
    avg_logprob = float(get("avg_logprob", 0.0) or 0.0)
    words = [to_word(w, offset) for w in (get("words") or [])]
    if not words and text.strip():
        words = [Word(round(start, 3), round(end, 3), text, float(min(1.0, math.exp(avg_logprob))))]
    cr = get("compression_ratio")
    return Segment(round(start, 3), round(end, 3), text, words, avg_logprob, float(get("no_speech_prob", 0.0) or 0.0),
                   float(cr) if cr is not None else _ratio(text), float(get("temperature", 0.0) or 0.0))


def to_segments(objs: Iterable[Any], offset: float = 0.0) -> list[Segment]:
    """Convert an iterable of segments (for example the generator faster-whisper returns)."""
    return [to_segment(o, offset) for o in objs]
