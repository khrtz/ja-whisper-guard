"""Load audio as 16 kHz mono float32.

Uses the ``ffmpeg`` command line when it is on PATH (any format ffmpeg reads). Without ffmpeg, falls back to
``soundfile`` (wav, flac, ogg) and an FFT resampler.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 16000
# Do not open a console window for the ffmpeg child process on Windows
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class AudioError(Exception):
    """The file exists but could not be decoded as audio (or is empty)."""


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
        r = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
        if r.returncode != 0:
            raise AudioError(r.stderr.decode("utf-8", "replace").strip()[-500:] or "ffmpeg failed")
        x = np.frombuffer(r.stdout, dtype=np.float32).copy()
    else:
        try:
            import soundfile as sf
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise AudioError("neither ffmpeg nor soundfile is available") from e
        try:
            x, srr = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception as e:  # soundfile raises its own error types for undecodable files
            raise AudioError(str(e)) from e
        x = x.mean(1)
        x = resample(x, srr, sr)
    if x.size == 0:
        raise AudioError("audio is empty")
    return x


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Band-limited resampling by zero-padding / truncating the spectrum (whole signal at once)."""
    x = np.asarray(x, dtype=np.float32)
    if sr_from == sr_to or x.size == 0:
        return x
    n_out = int(round(len(x) * sr_to / sr_from))
    spec = np.fft.rfft(x.astype(np.float64))
    k = n_out // 2 + 1
    out = np.zeros(k, dtype=complex)
    m = min(k, len(spec))
    out[:m] = spec[:m]
    return (np.fft.irfft(out, n=n_out) * (n_out / len(x))).astype(np.float32)
