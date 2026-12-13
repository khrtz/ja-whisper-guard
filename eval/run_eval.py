"""Run engines x input modes x mixes and build the metrics table.

  python eval/run_eval.py                                  # all engines x default inputs x three mixes
  python eval/run_eval.py --engines fw-large-v3-int8 --mixes hard
  python eval/run_eval.py --report-only                    # redo post-processing and tables from eval/out

Two stages:
1. Each engine runs in a child process (so VRAM can be read per engine) and stores raw segments with word times and
   the VAD regions in eval/out/<engine>/raw_<input>_<mix>.json. The input modes are ``INPUTS``.
2. Post-processing variants (``POSTS``) are applied to the raw output and scored. Changing only post-processing
   does not re-run Whisper.

RTF here is Whisper + VAD time / audio length (no decoding of the file, no post-processing). VRAM is the NVML
whole-GPU increase since before loading (other processes on the GPU are included; needs ``nvidia-ml-py``) and, for
torch engines, ``torch.cuda.max_memory_reserved``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ENGINES = ["fw-large-v3-int8", "fw-large-v3-fp16", "kotoba-v2-hf-fp16", "kotoba-v2-ct2-fp16"]
MIXES = ["clean", "easy", "hard"]
# input modes: (pipeline mode, windowed Silero VAD threshold)
INPUTS = {"novad": ("full", None), "vad35": ("vad", 0.35), "vad25": ("vad", 0.25), "vad50": ("vad", 0.5),
          "hybrid35": ("hybrid", 0.35), "hybrid25": ("hybrid", 0.25)}
DEFAULT_INPUTS = ["novad", "vad25", "hybrid35"]
# post-processing: snap = timing correction, gate = drop words outside VAD (only for mode=vad),
# nofilter = every hallucination filter disabled
POSTS = {"full": {"snap": True, "gate": True}, "nosnap": {"snap": False, "gate": True},
         "nogate": {"snap": True, "gate": False}, "nofilter": {"snap": True, "gate": False, "nofilter": True}}
NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class VramSampler:
    def __init__(self):
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # no NVIDIA GPU or no nvidia-ml-py: VRAM is not reported
            self.nv = None
        self.base = self.used()
        self.peak = self.base
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def used(self) -> int:
        return self.nv.nvmlDeviceGetMemoryInfo(self.h).used // 2**20 if self.nv else 0

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.used())
            time.sleep(0.05)

    def stop(self) -> dict:
        self._stop = True
        self.t.join()
        return {"base_mb": self.base, "peak_mb": self.peak, "delta_mb": self.peak - self.base}


def run_engine(engine: str, mixes: list[str], inputs: list[str], out: Path, model: str | None):
    from ja_whisper_guard import audio
    from ja_whisper_guard.engines import make_engine
    from ja_whisper_guard.pipeline import Config, transcribe_raw
    from ja_whisper_guard.vad import SileroVad, VadParams

    samp = VramSampler()
    t0 = time.perf_counter()
    eng = make_engine(engine, model=model)
    load_s = time.perf_counter() - t0
    vram_after_load = samp.used() - samp.base
    vad = SileroVad()
    runs = {}
    for inp in inputs:
        mode, th = INPUTS[inp]
        cfg = Config(engine=engine, mode=mode)
        if th is not None:
            cfg.vad_params = replace(VadParams(), threshold=th, neg_threshold=max(0.1, th - 0.15))
            vad.params = cfg.vad_params
        for mix in mixes:
            x = audio.load(HERE / "data" / f"mix_{mix}.wav")
            t1 = time.perf_counter()
            raw, regions, info = transcribe_raw(eng, vad, x, cfg)
            sec = time.perf_counter() - t1
            key = f"{inp}_{mix}"
            dump = {"engine": engine, "model": eng.name, "input": inp, "mode": mode, "mix": mix,
                    "durationSec": len(x) / 16000, "sec": round(sec, 2), "rtf": round(sec / (len(x) / 16000), 4),
                    "regions": [[r.start, r.end] for r in regions] if regions is not None else None,
                    "info": info, "raw": [asdict(s) for s in raw]}
            (out / f"raw_{key}.json").write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
            runs[key] = {"rtf": dump["rtf"], "sec": dump["sec"]}
            print(f"[{engine}] {key} rtf={dump['rtf']} raw={len(raw)} {info.get('second_segments', '')}", flush=True)
    vram = samp.stop()
    vram["after_load_mb"] = vram_after_load
    try:
        import torch

        if torch.cuda.is_initialized():
            vram["torch_reserved_mb"] = torch.cuda.max_memory_reserved() // 2**20
    except Exception:
        pass
    prev = json.loads((out / "run.json").read_text(encoding="utf-8")) if (out / "run.json").exists() else {}
    runs = {**prev.get("runs", {}), **runs}
    (out / "run.json").write_text(json.dumps({"engine": engine, "model": eng.name, "load_sec": round(load_s, 1),
                                              "vram": vram, "runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")


def postprocess_dump(dump: dict, post: str, x=None) -> dict:
    from ja_whisper_guard.filters import FilterParams
    from ja_whisper_guard.pipeline import Config, postprocess
    from ja_whisper_guard.types import Region, Segment, Word

    pc = POSTS[post]
    mode = dump.get("mode", "vad" if dump["regions"] is not None else "full")
    c = Config(engine=dump["engine"], mode=mode)
    if not pc["snap"]:
        c.snap_params = None
    c.vad_gate = pc["gate"]
    if pc.get("nofilter"):
        c.filter_params = FilterParams(no_speech_prob=1.1, min_avg_logprob=-99, max_compression_ratio=99, min_word_prob=0,
                                       max_cps=999, repeat_drop_ratio=1.1, repeat_keep=999, nv_min_chars=999,
                                       nv_min_prob=0, nv_follow_gap=999, strong_phrases=(), weak_phrases=())
    raw = [Segment(**{**s, "words": [Word(**w) for w in s["words"]]}) for s in dump["raw"]]
    n2 = (dump.get("info") or {}).get("second_segments") or 0
    if n2 and mode == "hybrid" and not pc.get("nofilter"):
        # the second-pass segments are the last n2; apply the same no_speech condition as the pipeline
        raw = raw[:-n2] + [s for s in raw[-n2:] if s.no_speech_prob < c.second_max_no_speech]
    regions = [Region(a, b) for a, b in dump["regions"]] if dump["regions"] is not None else None
    model = dump["model"] if mode == "full" else f"{dump['model']}+silero-vad:{mode}"
    res = postprocess(raw, audio=x if pc["snap"] else None, duration=dump["durationSec"], regions=regions,
                      gate=c.vad_gate and mode == "vad", config=c, model=model)
    res.info.update(dump.get("info") or {})
    res.rtf = dump["rtf"]
    return res.to_dict(debug=True)


def report(engines: list[str], mixes: list[str], posts: list[str]) -> list[dict]:
    from metrics import evaluate

    from ja_whisper_guard import audio

    audio_cache = {m: audio.load(HERE / "data" / f"mix_{m}.wav") for m in mixes}
    rows = []
    for engine in engines:
        d = HERE / "out" / engine
        if not (d / "run.json").exists():
            continue
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        for inp in INPUTS:
            for mix in mixes:
                p = d / f"raw_{inp}_{mix}.json"
                if not p.exists():
                    continue
                dump = json.loads(p.read_text(encoding="utf-8"))
                gt = json.loads((HERE / "data" / f"gt_{mix}.json").read_text(encoding="utf-8"))
                for post in posts:
                    if post == "nogate" and dump.get("mode", "vad") != "vad":
                        continue
                    res = postprocess_dump(dump, post, audio_cache[mix])
                    (d / f"res_{inp}_{mix}_{post}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                                    encoding="utf-8")
                    m = evaluate(res, gt)
                    rows.append({"engine": engine, "input": inp, "post": post, "mix": mix, **m,
                                 "rtf": dump["rtf"], "dropped": res["stats"]["dropped_segments"],
                                 "vram_delta_mb": run["vram"]["delta_mb"],
                                 "vram_torch_mb": run["vram"].get("torch_reserved_mb")})
    (HERE / "out" / "report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    hdr = ("| engine | input | post | mix | CER | reading CER | hallucinated chars (in non-speech sound) | "
           "timing median / p90 (points) | person recall (precision) | place recall | RTF | VRAM delta |")
    lines = [hdr, "|" + "---|" * 12]
    for r in rows:
        lines.append(
            f"| {r['engine']} | {r['input']} | {r['post']} | {r['mix']} | {r['cer']:.3f} | {r['reading_cer']:.3f} | "
            f"{r['fab_chars']} ({r['fab_chars_nonverbal']}) | {r['timing_median']} / {r['timing_p90']} ({r['timing_points']}) | "
            f"{r['person']['recall']:.2f} ({r['person']['precision']:.2f}) | {r['place']['recall']:.2f} | {r['rtf']:.3f} | "
            f"{r['vram_delta_mb']} MB |")
    md = "\n".join(lines)
    (HERE / "out" / "report.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="*", default=ENGINES)
    ap.add_argument("--model", default=None, help="model id or path override (needed for kotoba-v2-ct2-*)")
    ap.add_argument("--mixes", nargs="*", default=MIXES)
    ap.add_argument("--inputs", nargs="*", default=DEFAULT_INPUTS)
    ap.add_argument("--posts", nargs="*", default=["full", "nosnap"])
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        out = HERE / "out" / a.child
        out.mkdir(parents=True, exist_ok=True)
        run_engine(a.child, a.mixes, a.inputs, out, a.model)
        return
    if not a.report_only:
        for engine in a.engines:
            env = dict(os.environ, PYTHONIOENCODING="utf-8", TRANSFORMERS_VERBOSITY="error")
            cmd = [sys.executable, __file__, "--child", engine, "--mixes", *a.mixes, "--inputs", *a.inputs]
            if a.model:
                cmd += ["--model", a.model]
            r = subprocess.run(cmd, env=env, creationflags=NO_WINDOW)
            if r.returncode != 0:
                print(f"[{engine}] failed (exit code {r.returncode})", flush=True)
    report(a.engines, a.mixes, a.posts)


if __name__ == "__main__":
    main()
