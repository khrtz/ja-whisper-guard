from __future__ import annotations

from ja_whisper_guard.types import Segment, Word


def words_from(text: str, start: float, step: float = 0.12, prob: float = 0.95, gaps: dict[int, float] | None = None):
    """One word per character (faster-whisper's Japanese words are mostly single tokens).
    ``gaps`` maps a character index to seconds of silence inserted before it."""
    out = []
    t = start
    for i, ch in enumerate(text):
        if gaps and i in gaps:
            t += gaps[i]
        out.append(Word(round(t, 3), round(t + step, 3), ch, prob))
        t += step
    return out


def seg(text: str, start: float, step: float = 0.12, prob: float = 0.95, **kw) -> Segment:
    gaps = kw.pop("gaps", None)
    ws = words_from(text, start, step, prob, gaps)
    return Segment(ws[0].start, ws[-1].end, text, ws, kw.pop("avg_logprob", -0.2), kw.pop("no_speech_prob", 0.05),
                   kw.pop("compression_ratio", 1.0))


class FakeEngine:
    name = "fake-engine"

    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def transcribe(self, x, offset=0.0):
        self.calls.append((len(x), offset))
        return list(self.segments)
