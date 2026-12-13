"""VAD only (no Whisper): recall of ground-truth speech time, and the share of non-speech sound marked as speech.
Compares plain get_speech_timestamps (state never reset) with the windowed reset at three thresholds.

  python eval/eval_vad.py
"""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ja_whisper_guard import audio
from ja_whisper_guard.types import Region
from ja_whisper_guard.vad import SileroVad, VadParams, probs_to_regions

HERE = Path(__file__).resolve().parent


def score(regs, gt, dur, step=0.01):
    n = int(dur / step) + 1
    sp = np.zeros(n, bool)
    nv = np.zeros(n, bool)
    det = np.zeros(n, bool)
    for u in gt["utterances"]:
        sp[int(u["start"] / step): int(u["end"] / step)] = True
    for e in gt["nonverbal"]:
        nv[int(e["start"] / step): int(e["end"] / step)] = True
    for r in regs:
        det[int(r.start / step): int(r.end / step)] = True
    missed = [u["id"] for u in gt["utterances"]
              if det[int(u["start"] / step): int(u["end"] / step)].mean() < 0.5]
    return {"speech_recall": round(float(det[sp].mean()), 3), "nonverbal_as_speech": round(float(det[nv & ~sp].mean()), 3),
            "detected_sec": round(float(det.sum() * step), 1), "missed_utts": missed}


def main():
    res = {}
    for mix in ("clean", "easy", "hard"):
        gt = json.loads((HERE / "data" / f"gt_{mix}.json").read_text(encoding="utf-8"))
        x = audio.load(HERE / "data" / f"mix_{mix}.wav")
        dur = len(x) / 16000
        # plain get_speech_timestamps (state never reset, threshold 0.5)
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        m = load_silero_vad()
        t0 = time.perf_counter()
        ts = get_speech_timestamps(torch.from_numpy(x), m, threshold=0.5, sampling_rate=16000,
                                   min_speech_duration_ms=250, min_silence_duration_ms=400, speech_pad_ms=200)
        base = [Region(t["start"] / 16000, t["end"] / 16000) for t in ts]
        res[f"{mix}/plain-0.5"] = {**score(base, gt, dur), "sec": round(time.perf_counter() - t0, 1)}
        v = SileroVad()
        t0 = time.perf_counter()
        probs = v.frame_probs(x)
        sec = round(time.perf_counter() - t0, 1)
        for th in (0.5, 0.35, 0.25):
            p = replace(VadParams(), threshold=th, neg_threshold=max(0.1, th - 0.15))
            res[f"{mix}/window-{th}"] = {**score(probs_to_regions(probs, p, dur), gt, dur), "sec": sec}
    for k, r in res.items():
        print(k, json.dumps(r, ensure_ascii=False))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "vad_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
