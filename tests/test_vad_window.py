"""Per-window state reset (windowed_probs) with a toy recurrent model, no torch."""

import numpy as np

from ja_whisper_guard.vad import FRAME, windowed_probs


class StickyModel:
    """Toy model: after 100 frames (3.2 s) of input it locks into 'no speech' until reset."""

    def __init__(self):
        self.count = None

    def reset(self):
        self.count = None

    def step(self, batch):
        if self.count is None:
            self.count = np.zeros(len(batch), int)
        loud = np.sqrt((batch ** 2).mean(1)) > 0.01
        self.count += 1
        return np.where(loud & (self.count < 100), 0.9, 0.0).astype(np.float32)


def test_reset_recovers_speech_after_a_long_stretch():
    sr = 16000
    x = np.zeros(sr * 30, np.float32)
    x[sr * 20: sr * 22] = 0.1  # "speech" at 20-22 s
    m = StickyModel()
    plain = windowed_probs(x, m.step, m.reset, window_sec=1000, hop_sec=1000, sr=sr)
    win = windowed_probs(x, m.step, m.reset, window_sec=8, hop_sec=4, sr=sr)
    a, b = 20 * sr // FRAME, 22 * sr // FRAME
    assert plain[a:b].max() == 0.0  # one long window: locked
    assert (win[a:b] > 0.5).mean() > 0.9  # reset every 4 s: found
    assert len(win) == len(x) // FRAME
