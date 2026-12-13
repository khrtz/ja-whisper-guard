import numpy as np

from ja_whisper_guard.timing import frame_db, snap_starts
from ja_whisper_guard.types import Region, Word
from ja_whisper_guard.vad import VadParams, make_chunks, probs_to_regions


def test_snap_moves_start_to_sound_onset():
    sr = 16000
    x = np.zeros(sr * 2, np.float32)
    x[int(1.0 * sr): int(1.5 * sr)] = 0.3 * np.sin(np.arange(int(0.5 * sr)) * 0.2)
    x += 1e-4 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    db = frame_db(x, sr)
    w = snap_starts([Word(0.6, 1.5, "今日は", 0.9)], db)[0]
    assert abs(w.start - 1.0) <= 0.02 and w.end == 1.5
    # no move when sound starts at the word start
    w2 = snap_starts([Word(1.0, 1.5, "ね", 0.9)], db)[0]
    assert w2.start == 1.0


def test_snap_ends_extends_to_sound_offset_but_not_past_next_word():
    from ja_whisper_guard.timing import snap_ends

    sr = 16000
    x = np.zeros(sr * 3, np.float32)
    x[int(1.0 * sr): int(1.8 * sr)] = 0.3 * np.sin(np.arange(int(0.8 * sr)) * 0.2)
    x += 1e-4 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    db = frame_db(x, sr)
    w = snap_ends([Word(1.0, 1.5, "ね", 0.9)], db)[0]
    assert abs(w.end - 1.8) <= 0.02
    ws = snap_ends([Word(1.0, 1.5, "ね", 0.9), Word(1.6, 1.8, "え", 0.9)], db)
    assert ws[0].end <= 1.6


def test_probs_to_regions_hysteresis_and_padding():
    fr = 512 / 16000
    probs = np.zeros(200, np.float32)
    probs[50:100] = 0.9
    probs[100:105] = 0.25  # above the end threshold (0.2), so the region continues
    probs[150:152] = 0.9  # too short (64 ms < 200 ms)
    regs = probs_to_regions(probs, VadParams(), dur=200 * fr)
    assert len(regs) == 1
    assert abs(regs[0].start - (50 * fr - 0.25)) < 1e-6
    assert abs(regs[0].end - (105 * fr + 0.25)) < 1e-6


def test_make_chunks_merges_and_limits():
    regs = [Region(0, 5), Region(5.5, 10), Region(14, 20), Region(20.5, 50)]
    ch = make_chunks(regs, max_sec=28, max_gap=1.5)
    assert ch[0].start == 0 and ch[0].end == 10
    assert all(c.end - c.start <= 28 + 1e-9 for c in ch)
    assert abs(sum(c.end - c.start for c in ch) - 45.5) < 1e-6  # 45 s of regions + one 0.5 s joined gap
