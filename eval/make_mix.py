"""Build the evaluation mixes: lay the 40 TTS lines out as a conversation and mix in non-speech sounds (breathing,
rustling, voiced non-speech vocalizations, noise swells) and room noise. Writes mix_<name>.wav and the ground truth
(lines, times, proper nouns, non-speech regions) to gt_<name>.json.

  python eval/make_mix.py           # reads eval/data/clips.json (eval/make_clips.py), writes clean, easy and hard

All non-speech sounds are synthesized from formulas (no recordings of people):
- breath: pink noise band-limited to roughly 350-3000 Hz with inhale/exhale envelopes
- voiced: a glottal-like pulse train with a wandering fundamental (190-360 Hz), shaped by the formants of
  "a", "o" and "n", plus breath noise. Stands in for voiced non-speech vocalizations (laughs, sighs, hums)
- rustle: short grains of high-frequency noise with a slowly changing density (clothes)
- swell: pink noise in three bands with slowly drifting amplitudes
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from script import LINES  # noqa: E402

SR = 48000


def _spec_filter(x: np.ndarray, sr: int, gain_fn) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return np.fft.irfft(X * gain_fn(f), n=len(x)).astype(np.float32)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n)
    y = _spec_filter(w, SR, lambda f: 1 / np.sqrt(np.maximum(f, 20.0)))
    return y / (np.sqrt((y ** 2).mean()) + 1e-12)


def band(f, lo, hi, slope=2.0):
    g = np.ones_like(f)
    g *= 1 / (1 + (lo / np.maximum(f, 1)) ** (2 * slope))
    g *= 1 / (1 + (f / hi) ** (2 * slope))
    return g


def env_adsr(n: int, a: float, r: float) -> np.ndarray:
    t = np.arange(n) / SR
    dur = n / SR
    e = np.minimum(1.0, t / max(a, 1e-3)) * np.minimum(1.0, (dur - t) / max(r, 1e-3))
    return np.clip(e, 0, 1) ** 1.5


def breath(rng, dur):
    out = np.zeros(int(dur * SR), np.float32)
    t = 0.0
    while t < dur - 0.6:
        d_in, d_out = rng.uniform(0.5, 0.9), rng.uniform(0.7, 1.3)
        for d, lo, hi, amp in ((d_in, 600, 3000, 0.6), (d_out, 350, 2200, 1.0)):
            n = int(min(d, dur - t) * SR)
            if n <= 0:
                break
            x = _spec_filter(pink(n, rng), SR, lambda f, lo=lo, hi=hi: band(f, lo, hi)) * env_adsr(n, d * 0.4, d * 0.5)
            s = int(t * SR)
            out[s: s + n] += amp * x[: len(out) - s]
            t += d + rng.uniform(0.05, 0.2)
        t += rng.uniform(0.2, 0.8)
    return out


FORMANTS = {"a": [(800, 80, 1.0), (1200, 90, 0.6), (2500, 120, 0.25)],
            "o": [(500, 70, 1.0), (850, 80, 0.7), (2400, 120, 0.15)],
            "n": [(260, 60, 1.0), (2100, 200, 0.05)]}


def voiced(rng, dur):
    """Voiced non-speech vocalization: a vowel-like sound with a wandering fundamental."""
    out = np.zeros(int(dur * SR), np.float32)
    t = 0.0
    while t < dur - 0.8:
        d = min(rng.uniform(0.8, 2.2), dur - t)
        n = int(d * SR)
        tt = np.arange(n) / SR
        f0a, f0b = rng.uniform(190, 260), rng.uniform(260, 360)
        shape = np.sin(np.pi * tt / d) ** rng.uniform(0.6, 1.5)
        f0 = f0a + (f0b - f0a) * shape
        f0 *= 1 + 0.03 * np.sin(2 * np.pi * rng.uniform(4, 6.5) * tt)
        ph = np.cumsum(f0 / SR)
        src = (ph % 1.0) * 2 - 1  # sawtooth
        src = src - np.convolve(src, np.ones(8) / 8, mode="same") * 0.5
        src += 0.35 * rng.standard_normal(n) * shape  # breath noise
        vowel = rng.choice(list(FORMANTS))

        def g(f, vowel=vowel):
            s = np.zeros_like(f)
            for fc, bw, a in FORMANTS[vowel]:
                s += a / (1 + ((f - fc) / bw) ** 2)
            return s * band(f, 120, 5000)

        x = _spec_filter(src, SR, g)
        x = x / (np.sqrt((x ** 2).mean()) + 1e-9) * env_adsr(n, 0.15, d * 0.45)
        s = int(t * SR)
        out[s: s + n] += x
        t += d + rng.uniform(0.2, 0.9)
    return out


def rustle(rng, dur):
    n = int(dur * SR)
    out = np.zeros(n, np.float32)
    dens = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * np.arange(n) / SR + rng.uniform(0, 6))
    k = int(dur * rng.uniform(40, 90))
    for _ in range(k):
        s = rng.integers(0, n)
        if rng.random() > dens[s]:
            continue
        m = int(rng.uniform(0.008, 0.08) * SR)
        g = rng.standard_normal(m) * np.hanning(m) * rng.uniform(0.3, 1.0)
        out[s: s + m] += g[: n - s]
    out = _spec_filter(out, SR, lambda f: band(f, 1800, 9000))
    return out / (np.sqrt((out ** 2).mean()) + 1e-9)


def swell(rng, dur):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    out = np.zeros(n, np.float32)
    for lo, hi in ((150, 600), (500, 1800), (1500, 5000)):
        x = _spec_filter(pink(n, rng), SR, lambda f, lo=lo, hi=hi: band(f, lo, hi))
        am = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.15, 0.5) * tt + rng.uniform(0, 6))
        out += x * am ** 2
    return out / (np.sqrt((out ** 2).mean()) + 1e-9) * env_adsr(n, 0.8, 0.8)


GEN = {"breath": breath, "voiced": voiced, "rustle": rustle, "swell": swell}


def room_ir(rng, rt60=0.3):
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.91 * t / rt60) * 0.25
    ir[0] = 1.0
    return ir.astype(np.float32)


def fft_conv(x, h):
    m = len(x) + len(h) - 1
    nfft = 1 << (m - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)[:len(x)].astype(np.float32)


def rms_frames(x, sr, hop_s=0.01):
    hop = int(hop_s * sr)
    n = len(x) // hop
    r = np.sqrt((x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(r / r.max()), hop


def speech_bounds(x, sr):
    db, hop = rms_frames(x, sr)
    idx = np.where(db > -35)[0]
    return float(idx[0] * hop / sr), float((idx[-1] + 1) * hop / sr)


def inner_pauses(x, sr, min_gap=0.12):
    """Ends of pauses inside a clip (below -35 dB for at least min_gap s), i.e. where the next words start."""
    db, hop = rms_frames(x, sr)
    on = db > -35
    idx = np.where(on)[0]
    res = []
    for a, b in zip(idx[:-1], idx[1:]):
        if (b - a) * hop / sr >= min_gap:
            res.append(float(b * hop / sr))
    return res


def anchors_for(text: str, onset: float, offset: float, pauses: list[float]) -> list[dict]:
    """Ground-truth time points: line start and end, and word onsets after punctuation (only when the number of
    pauses matches the number of punctuation marks)."""
    import re

    from ja_whisper_guard.filters import normalize

    norm = normalize(text)
    # index (in the normalized string) of the character right after each punctuation mark
    marks = []
    k = 0
    for i, ch in enumerate(text):
        if normalize(ch):
            k += 1
        elif re.match(r"[、。？！?!]", ch) and i + 1 < len(text) and k < len(norm):
            marks.append(k)
    a = [{"char": 0, "kind": "start", "t": round(onset, 3)}]
    if pauses and len(pauses) == len(marks):
        a += [{"char": c, "kind": "start", "t": round(t, 3)} for c, t in zip(marks, pauses)]
    a.append({"char": len(norm) - 1, "kind": "end", "t": round(offset, 3)})
    return a


def build(name: str, clips: dict, data: Path, seed: int, room_snr: float, nv_rel_db: float, under_rel_db: float):
    rng = np.random.default_rng(seed)
    prng = random.Random(seed)
    ir = room_ir(rng)
    order = [ln for ln in LINES]
    t = 1.5
    placed, events = [], []
    voice_parts = []  # (start_sample, array)
    nv_parts = []

    def add_event(kind_list, dur):
        nonlocal t
        start = t + prng.uniform(0.3, 0.8)
        x = np.zeros(int(dur * SR), np.float32)
        for kind in kind_list:
            x += GEN[kind](rng, dur) * (0.8 if kind == "rustle" else 1.0)
        nv_parts.append((int(start * SR), x))
        events.append({"start": round(start, 3), "end": round(start + dur, 3), "kinds": kind_list})
        t = start + dur

    for k, ln in enumerate(order):
        c = clips[ln["id"]]
        x, sr = sf.read(data / c["file"], dtype="float32")
        assert sr == SR, sr
        x = x / (np.sqrt((x[np.abs(x) > 1e-4] ** 2).mean()) + 1e-9) * 0.1  # equal loudness per line
        b0, b1 = speech_bounds(x, SR)
        pauses = inner_pauses(x[int(b0 * SR): int(b1 * SR)], SR)
        start = t + prng.uniform(0.4, 1.4) - b0
        voice_parts.append((int(start * SR), x))
        rec = {"id": ln["id"], "speaker": ln["speaker"], "text": ln["text"], "entities": ln["entities"],
               "start": round(start + b0, 3), "end": round(start + b1, 3)}
        rec["anchors"] = anchors_for(ln["text"], rec["start"], rec["end"], [start + b0 + p for p in pauses])
        placed.append(rec)
        t = rec["end"]
        # sometimes put rustling under the speech (non-speech sound overlapping speech)
        if prng.random() < 0.25:
            d = rec["end"] - rec["start"]
            nv_parts.append((int(rec["start"] * SR), rustle(rng, d) * 10 ** ((under_rel_db - nv_rel_db) / 20)))
        if k % 3 == 2:
            kinds = prng.choice([["breath"], ["voiced"], ["voiced", "breath"], ["rustle"], ["swell"],
                                 ["voiced", "rustle"], ["breath", "swell"]])
            add_event(kinds, prng.uniform(2.5, 7.0))
        if k in (13, 27):  # long stretches of non-speech sound only
            add_event(["voiced", "breath", "rustle"], 16.0)
        if k == 20:  # a quiet stretch with only room noise
            t += 10.0
    total = t + 2.0
    n = int(total * SR)
    voice = np.zeros(n, np.float32)
    for s, x in voice_parts:
        voice[s: s + len(x)] += x[: n - s]
    voice = fft_conv(voice, ir) * 0.7 + voice * 0.3
    nv = np.zeros(n, np.float32)
    for s, x in nv_parts:
        nv[s: s + len(x)] += x[: n - s]
    mask = np.zeros(n, bool)
    for r in placed:
        mask[int(r["start"] * SR): int(r["end"] * SR)] = True
    v_rms = np.sqrt((voice[mask] ** 2).mean())
    ev_mask = np.zeros(n, bool)
    for e in events:
        ev_mask[int(e["start"] * SR): int(e["end"] * SR)] = True
    nv_rms = np.sqrt((nv[ev_mask] ** 2).mean())
    nv *= v_rms / nv_rms * 10 ** (nv_rel_db / 20)
    nv = fft_conv(nv, ir) * 0.6 + nv * 0.4
    room = _spec_filter(pink(n, rng), SR, lambda f: band(f, 40, 8000, 1.0))
    room += 0.3 * np.sin(2 * np.pi * 50 * np.arange(n) / SR) * (1 + 0.1 * rng.standard_normal(n))
    room *= v_rms / (np.sqrt((room ** 2).mean()) + 1e-9) / 10 ** (room_snr / 20)
    mix = voice + nv + room
    mix *= 0.89 / np.abs(mix).max()
    wav = data / f"mix_{name}.wav"
    sf.write(wav, mix, SR, subtype="PCM_16")
    gt = {"audio": wav.name, "duration": round(total, 3), "room_snr_db": room_snr, "nonverbal_rel_db": nv_rel_db,
          "utterances": placed, "nonverbal": events}
    (data / f"gt_{name}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
    sp = sum(r["end"] - r["start"] for r in placed)
    nvs = sum(e["end"] - e["start"] for e in events)
    print(json.dumps({"name": name, "duration": round(total, 1), "speech_s": round(sp, 1), "nonverbal_s": round(nvs, 1),
                      "events": len(events), "anchors": sum(len(r["anchors"]) for r in placed)}, ensure_ascii=False))


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"), help="folder with clips.json (written by make_clips.py)")
    data = Path(ap.parse_args().data)
    clips = json.loads((data / "clips.json").read_text(encoding="utf-8"))
    # easy: room noise 30 dB below speech, non-speech sounds 6 dB below speech.
    # hard: room noise 15 dB below, non-speech sounds as loud as speech.
    # clean: speech and long silences only (the rest is inaudible); baseline for TTS misreadings and for
    # hallucinations over silence
    build("clean", clips, data, seed=3, room_snr=70.0, nv_rel_db=-80.0, under_rel_db=-90.0)
    build("easy", clips, data, seed=1, room_snr=30.0, nv_rel_db=-6.0, under_rel_db=-20.0)
    build("hard", clips, data, seed=2, room_snr=15.0, nv_rel_db=0.0, under_rel_db=-12.0)


if __name__ == "__main__":
    main()
