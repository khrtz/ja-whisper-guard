"""Speech regions from Silero VAD, with the RNN state reset every window.

Run over a whole file, Silero VAD's recurrent state can lock into "no speech" after a long stretch of voiced
non-speech sound (breathing, laughter, sighs, rustling) and then miss the speech that follows for seconds to tens of
seconds. In our evaluation (docs/evaluation.md) the plain ``get_speech_timestamps`` at threshold 0.5 covered only
69.3 % (easy) / 47.0 % (hard) of the speech time; one sentence right after a 16 s non-speech stretch had a mean
probability of 0.05 when run continuously and 0.56 when the state was reset just before it.

The fix: cut the audio into 8 s windows with a 4 s hop, reset the state at the start of each window, and take the
maximum over overlapping windows. All windows run as one batch, so it is also faster (4.5-5.5 s -> 1.2 s for 4.5
minutes of audio on CPU). Speech-time recall at the same threshold 0.5: easy 0.693 -> 0.838, hard 0.470 -> 0.745.

Only :class:`SileroVad` needs ``torch`` and ``silero-vad`` (the ``[vad]`` extra); everything else here is numpy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .types import Region

FRAME = 512  # samples per Silero frame at 16 kHz (32 ms)


@dataclass
class VadParams:
    threshold: float = 0.35  # speech starts at or above this probability
    neg_threshold: float = 0.2  # ...and ends below this one (hysteresis)
    min_speech_ms: int = 200
    min_silence_ms: int = 400
    pad_ms: int = 250
    window_sec: float = 8.0  # the state is reset at the start of every window
    hop_sec: float = 4.0
    # grouping regions into chunks for Whisper (its window is 30 s)
    chunk_max_sec: float = 28.0
    chunk_max_gap: float = 1.5


def windowed_probs(x: np.ndarray, step: Callable[[np.ndarray], np.ndarray], reset: Callable[[], None],
                   window_sec: float = 8.0, hop_sec: float = 4.0, sr: int = 16000, frame: int = FRAME) -> np.ndarray:
    """Frame probabilities with the model state reset per window; overlapping windows are combined by max.

    ``step(batch)`` takes a float32 array of shape ``(n_windows, frame)`` and returns ``(n_windows,)`` probabilities,
    keeping one recurrent state per row. ``reset()`` clears the state before the first step.
    """
    n = len(x) // frame
    if n == 0:
        return np.zeros(0, np.float32)
    w = max(1, min(n, int(window_sec * sr / frame)))  # a window longer than the audio is the whole audio
    h = max(1, int(hop_sec * sr / frame))
    starts = list(range(0, max(1, n - w + h), h)) or [0]
    buf = np.zeros((len(starts), w * frame), np.float32)
    for k, s in enumerate(starts):
        seg = x[s * frame: (s + w) * frame]
        buf[k, : len(seg)] = seg
    out = np.zeros((len(starts), w), np.float32)
    reset()
    for i in range(w):
        out[:, i] = step(buf[:, i * frame: (i + 1) * frame])
    probs = np.zeros(n, np.float32)
    for k, s in enumerate(starts):
        m = min(w, n - s)
        if m > 0:
            probs[s: s + m] = np.maximum(probs[s: s + m], out[k, :m])
    return probs


class SileroVad:
    """Silero VAD (weights bundled with the ``silero-vad`` package, runs on CPU) with per-window state reset."""

    def __init__(self, params: VadParams | None = None, model=None):
        self.params = params or VadParams()
        if model is None:
            from silero_vad import load_silero_vad

            model = load_silero_vad(onnx=False)
        self.model = model

    def frame_probs(self, x: np.ndarray, sr: int = 16000) -> np.ndarray:
        import torch

        def step(batch: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return self.model(torch.from_numpy(np.ascontiguousarray(batch)), sr)[:, 0].numpy()

        # reset_states() makes the next call rebuild the state for the batch size
        return windowed_probs(x, step, self.model.reset_states, self.params.window_sec, self.params.hop_sec, sr)

    def regions(self, x: np.ndarray, sr: int = 16000) -> list[Region]:
        return probs_to_regions(self.frame_probs(x, sr), self.params, len(x) / sr, sr)


def probs_to_regions(probs: np.ndarray, p: VadParams, dur: float, sr: int = 16000) -> list[Region]:
    """Frame probabilities to speech regions (hysteresis, minimum lengths, padding, merging)."""
    fr = FRAME / sr
    regs: list[list[float]] = []
    on = False
    start = 0.0
    last_hi = 0.0
    for i, v in enumerate(probs):
        t = i * fr
        if not on and v >= p.threshold:
            on, start, last_hi = True, t, t + fr
        elif on:
            if v >= p.neg_threshold:
                last_hi = t + fr
            elif t - last_hi >= p.min_silence_ms / 1000:
                regs.append([start, last_hi])
                on = False
    if on:
        regs.append([start, last_hi])
    regs = [r for r in regs if r[1] - r[0] >= p.min_speech_ms / 1000]
    pad = p.pad_ms / 1000
    out: list[Region] = []
    for s, e in regs:
        s, e = max(0.0, s - pad), min(dur, e + pad)
        if out and s <= out[-1].end:
            out[-1].end = max(out[-1].end, e)
        else:
            out.append(Region(s, e))
    return out


def make_chunks(regions: list[Region], max_sec: float = 28.0, max_gap: float = 1.5) -> list[Region]:
    """Join nearby regions into chunks of at most ``max_sec``; a gap longer than ``max_gap`` starts a new chunk."""
    chunks: list[Region] = []
    for r in regions:
        s = r.start
        while r.end - s > max_sec:  # a single region longer than the Whisper window is cut
            chunks.append(Region(s, s + max_sec))
            s += max_sec
        r = Region(s, r.end)
        if chunks and r.start - chunks[-1].end <= max_gap and r.end - chunks[-1].start <= max_sec:
            chunks[-1].end = r.end
        else:
            chunks.append(Region(r.start, r.end))
    return chunks


def speech_sec(regions: list[Region]) -> float:
    return float(sum(r.end - r.start for r in regions))


def in_regions(t0: float, t1: float, regions: list[Region], margin: float = 0.3) -> bool:
    """Whether the midpoint of ``[t0, t1]`` falls in a region widened by ``margin`` on both sides."""
    m = (t0 + t1) / 2
    return any(r.start - margin <= m <= r.end + margin for r in regions)
