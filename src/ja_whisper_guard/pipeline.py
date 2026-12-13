"""The whole flow: audio -> VAD -> Whisper -> hallucination filters -> display words and lines -> name candidates.

- :func:`postprocess` is everything after Whisper. It needs no model: give it Whisper segments (and optionally the
  audio for timing correction, and VAD regions).
- :func:`transcribe_raw` runs an engine and a VAD in one of three modes (``hybrid``, ``full``, ``vad``).
- :class:`Transcriber` loads the models once and does both.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import audio as _audio
from .entities import Entity, extract_entities
from .filters import FilterParams, check_segment, drop_nonverbal_words, normalize
from .lines import LineParams, group_words, split_lines
from .timing import SnapParams, frame_db, snap_ends, snap_starts
from .types import Dropped, Line, Region, Segment, Word, to_segments
from .vad import VadParams, make_chunks, speech_sec

MODES = ("hybrid", "full", "vad")


@dataclass
class Config:
    engine: str = "fw-large-v3-int8"
    model: str | None = None  # overrides the engine's model id or path
    device: str = "cuda"
    # hybrid: pass the whole file to Whisper, then re-run only the VAD speech regions that got no text (default)
    # full:   pass the whole file to Whisper, no VAD
    # vad:    pass only VAD speech chunks to Whisper and drop words outside them
    mode: str = "hybrid"
    vad_params: VadParams = field(default_factory=VadParams)
    filter_params: FilterParams = field(default_factory=FilterParams)
    line_params: LineParams = field(default_factory=LineParams)
    snap_params: SnapParams | None = field(default_factory=SnapParams)  # None: keep Whisper's word times
    vad_gate: bool = True  # mode=vad: drop words outside VAD regions
    # hybrid: a VAD region is re-run when kept words cover less than this share of it ...
    gap_cover: float = 0.3
    gap_min_sec: float = 0.5  # ... and it is at least this long
    # hybrid second pass: only regions where the first pass kept nothing are re-run, so demand strong evidence.
    # In the evaluation real speech in those regions had no_speech_prob 0.23-0.52 and hallucinations
    # (ご視聴ありがとうございました, アーメン, ええええ ...) 0.74-0.92 (48 second-pass segments, int8 and fp16).
    second_max_no_speech: float = 0.6

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}: {self.mode}")


@dataclass
class Result:
    lines: list[Line]
    entities: list[Entity]
    dropped: list[Dropped]
    dropped_segments: int
    duration_sec: float
    speech_sec: float
    model: str = ""
    rtf: float = 0.0
    regions: list[Region] | None = None
    raw: list[Segment] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(ln.text for ln in self.lines)

    @property
    def words(self) -> list[Word]:
        return [w for ln in self.lines for w in ln.words]

    def to_dict(self, debug: bool = False) -> dict[str, Any]:
        """JSON-ready dict (the HTTP server's response)."""
        out: dict[str, Any] = {
            "model": self.model,
            "language": "ja",
            "duration_sec": round(self.duration_sec, 3),
            "segments": [
                {"start": ln.start, "end": ln.end, "text": ln.text,
                 "words": [{"start": w.start, "end": w.end, "text": w.text, "prob": w.prob} for w in ln.words]}
                for ln in self.lines
            ],
            "entities": [e.to_dict() for e in self.entities],
            "stats": {"speech_sec": round(self.speech_sec, 3), "dropped_segments": self.dropped_segments,
                      "rtf": self.rtf},
        }
        if debug:
            out["debug"] = {
                "dropped": [{"start": d.start, "end": d.end, "text": d.text, "reason": d.reason} for d in self.dropped],
                "vad": [[round(r.start, 3), round(r.end, 3)] for r in self.regions] if self.regions is not None else None,
                "raw": [{"start": s.start, "end": s.end, "text": s.text, "avg_logprob": round(s.avg_logprob, 3),
                         "no_speech_prob": round(s.no_speech_prob, 3), "compression_ratio": round(s.compression_ratio, 3)}
                        for s in self.raw],
                **self.info,
            }
        return out


def postprocess(segments, *, audio: np.ndarray | None = None, sr: int = 16000, duration: float | None = None,
                regions: list[Region] | None = None, gate: bool = False, config: Config | None = None,
                model: str = "") -> Result:
    """Everything after Whisper (needs the ``[ja]`` extra, no model).

    ``segments``: ``Segment``, faster-whisper segments or dicts of the same shape (with word timestamps).
    ``audio``: mono float32 at ``sr``; when given, word times are corrected (``config.snap_params``).
    ``regions``: VAD speech regions (reported in ``speech_sec``); with ``gate=True`` words outside them are dropped.
    """
    cfg = config or Config()
    raw = to_segments(segments)
    fp = cfg.filter_params
    db = frame_db(audio, sr) if (audio is not None and cfg.snap_params is not None) else None
    if duration is None:
        duration = len(audio) / sr if audio is not None else max((s.end for s in raw), default=0.0)
    dropped: list[Dropped] = []
    dropped_segments = 0
    words: list[Word] = []
    for s in sorted(raw, key=lambda s: s.start):
        kept, drops = check_segment(s, fp, regions if gate else None)
        dropped += drops
        if kept is None:
            dropped_segments += 1
            continue
        g = group_words(kept.words)
        if db is not None:
            g = snap_ends(snap_starts(g, db, cfg.snap_params), db, cfg.snap_params)
        g, nv = drop_nonverbal_words(g, fp)
        if nv:
            dropped.append(Dropped(nv[0].start, nv[-1].end, "".join(w.text for w in nv), "nonverbal"))
        if not g:
            dropped_segments += 1
            continue
        words += g
    words = _dedupe_overlaps(sorted(words, key=lambda w: w.start))
    lines = split_lines(words, cfg.line_params)
    sp = speech_sec(regions) if regions is not None else float(sum(ln.end - ln.start for ln in lines))
    return Result(lines, extract_entities(lines), dropped, dropped_segments, float(duration), sp, model=model,
                  regions=regions, raw=raw)


def _dedupe_overlaps(words: list[Word]) -> list[Word]:
    """Drop the later copy when the same word appears twice with overlapping times (at chunk borders)."""
    out: list[Word] = []
    for w in words:
        if out and w.text == out[-1].text and w.start < out[-1].end - 0.05:
            continue
        out.append(w)
    return out


def _covered(words: list[Word], margin: float = 0.3) -> list[tuple[float, float]]:
    iv = sorted((w.start - margin, w.end + margin) for w in words)
    out: list[list[float]] = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlap(r: Region, iv: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(r.end, b) - max(r.start, a)) for a, b in iv)


def transcribe_raw(engine, vad, x: np.ndarray, cfg: Config,
                   sr: int = 16000) -> tuple[list[Segment], list[Region] | None, dict[str, Any]]:
    """Run the engine (and the VAD) and return raw segments, VAD regions and info, before post-processing."""
    vp = cfg.vad_params
    if cfg.mode == "full":
        return engine.transcribe(x, offset=0.0), None, {}
    regions = vad.regions(x, sr)
    if cfg.mode == "vad":
        raw: list[Segment] = []
        for c in make_chunks(regions, vp.chunk_max_sec, vp.chunk_max_gap):
            raw += engine.transcribe(x[int(c.start * sr): int(c.end * sr)], offset=c.start)
        return raw, regions, {}
    # hybrid. After a long non-speech stretch Whisper may emit nothing for a whole 30 s window (20 s of speech lost
    # in our hard mix), or put ご視聴ありがとうございました over speech. Re-run only the VAD speech regions that are
    # not covered by words that survive the filters.
    first = engine.transcribe(x, offset=0.0)
    kept_words: list[Word] = []
    for s in first:
        k, _ = check_segment(s, cfg.filter_params, None)
        if k is not None:
            kept_words += k.words
    cov = _covered(kept_words)
    gaps = [r for r in regions
            if r.end - r.start >= cfg.gap_min_sec and _overlap(r, cov) / (r.end - r.start) < cfg.gap_cover]
    second: list[Segment] = []
    for c in make_chunks(gaps, vp.chunk_max_sec, 0.3):
        for s in engine.transcribe(x[int(c.start * sr): int(c.end * sr)], offset=c.start):
            # words over time already covered by the first pass are discarded
            ws = [w for w in s.words if not any(a <= (w.start + w.end) / 2 <= b for a, b in cov)]
            # the same text within 2 s of the first pass is a time-shifted duplicate
            near = "".join(w.text for w in kept_words if s.start - 2.0 <= w.start <= s.end + 2.0)
            t = normalize("".join(w.text for w in ws))
            if ws and t and t in normalize(near):
                continue
            if s.no_speech_prob >= cfg.second_max_no_speech:
                continue
            if ws:
                second.append(Segment(ws[0].start, ws[-1].end, "".join(w.text for w in ws), ws, s.avg_logprob,
                                      s.no_speech_prob, s.compression_ratio, s.temperature))
    return first + second, regions, {"gaps": [[round(g.start, 3), round(g.end, 3)] for g in gaps],
                                     "second_segments": len(second)}


class Transcriber:
    """Loads the engine and the VAD once; transcribes any number of files. Model calls are serialized (a lock)."""

    def __init__(self, config: Config | None = None, engine=None, vad=None):
        self.config = config or Config()
        if engine is None:
            from .engines import make_engine

            engine = make_engine(self.config.engine, model=self.config.model, device=self.config.device)
        self.engine = engine
        if vad is None and self.config.mode != "full":
            from .vad import SileroVad

            vad = SileroVad(self.config.vad_params)
        self.vad = vad
        self.lock = threading.Lock()

    @property
    def model_name(self) -> str:
        name = getattr(self.engine, "name", self.config.engine)
        return name if self.config.mode == "full" else f"{name}+silero-vad:{self.config.mode}"

    def transcribe(self, source: str | Path | np.ndarray, sr: int = 16000) -> Result:
        """Transcribe a file path (decoded with ffmpeg) or a 16 kHz mono float32 array."""
        t0 = time.perf_counter()
        x = _audio.load(source) if isinstance(source, (str, Path)) else np.asarray(source, dtype=np.float32)
        if not isinstance(source, (str, Path)) and sr != _audio.SR:
            x, sr = _audio.resample(x, sr, _audio.SR), _audio.SR
        with self.lock:
            raw, regions, info = transcribe_raw(self.engine, self.vad, x, self.config, sr)
        gate = self.config.vad_gate and self.config.mode == "vad"
        res = postprocess(raw, audio=x, sr=sr, regions=regions, gate=gate, config=self.config, model=self.model_name)
        res.info.update(info)
        res.rtf = round((time.perf_counter() - t0) / max(res.duration_sec, 1e-6), 4)
        return res
