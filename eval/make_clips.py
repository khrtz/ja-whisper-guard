"""Make the speech clips for the evaluation with any TTS (or recordings you have the rights to).

Read the 40 lines of ``eval/script.py`` aloud with two voices (F and M) and store them as
``<out>/clips/<id>.wav`` plus ``<out>/clips.json``, which ``make_mix.py`` reads. Three ways:

1. Export the script, synthesize it with your TTS, then import the folder of WAVs:

     python eval/make_clips.py export --out eval/data/script.tsv      # id, speaker, text, voice description
     (make F00.wav ... M19.wav with your TTS)
     python eval/make_clips.py import --dir path/to/wavs --out eval/data

2. Let this script call a command-line TTS once per line. ``{text}``, ``{out}``, ``{speaker}``, ``{caption}`` and
   ``{id}`` are replaced (each argument is passed separately, no shell):

     python eval/make_clips.py cmd --out eval/data -- my-tts --voice {speaker} --text {text} --wav {out}

3. Import from Python: ``store_clip(out_dir, line_id, audio, sr)`` for each line, from your own code.

Clips are resampled to 48 kHz mono float WAV. Use the same voice for all lines of a speaker. The published
numbers used a public Japanese TTS model with two voices created from the text descriptions in
``script.SPEAKERS`` (no real person's voice); see docs/evaluation.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from script import LINES, SPEAKERS  # noqa: E402

from ja_whisper_guard.audio import resample  # noqa: E402

SR = 48000


def store_clip(out: Path, line_id: str, x: np.ndarray, sr: int) -> dict:
    """Write one clip (mono, 48 kHz float) and update clips.json."""
    import soundfile as sf

    line = next(ln for ln in LINES if ln["id"] == line_id)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(1)
    x = resample(x, sr, SR)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    sf.write(out / "clips" / f"{line_id}.wav", x, SR, subtype="FLOAT")
    meta_path = out / "clips.json"
    clips = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    clips[line_id] = {"speaker": line["speaker"], "text": line["text"], "file": f"clips/{line_id}.wav", "sr": SR,
                      "dur": len(x) / SR}
    meta_path.write_text(json.dumps(dict(sorted(clips.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    return clips[line_id]


def cmd_export(a) -> None:
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = ["id\tspeaker\ttext\tvoice"] + [f"{ln['id']}\t{ln['speaker']}\t{ln['text']}\t{SPEAKERS[ln['speaker']]}"
                                           for ln in LINES]
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{len(LINES)} lines -> {out}")


def cmd_import(a) -> None:
    import soundfile as sf

    src, out = Path(a.dir), Path(a.out)
    missing = []
    for ln in LINES:
        p = src / f"{ln['id']}.wav"
        if not p.exists():
            missing.append(ln["id"])
            continue
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        store_clip(out, ln["id"], x, sr)
    print(f"imported {len(LINES) - len(missing)} clips into {out}" + (f"; missing: {missing}" if missing else ""))


def cmd_tts(a) -> None:
    import soundfile as sf

    out = Path(a.out)
    template = [t for t in a.command if t != "--"]
    if not template:
        sys.exit("give the TTS command after --")
    with tempfile.TemporaryDirectory() as tmp:
        for ln in LINES:
            wav = Path(tmp) / f"{ln['id']}.wav"
            fields = {"text": ln["text"], "out": str(wav), "speaker": ln["speaker"],
                      "caption": SPEAKERS[ln["speaker"]], "id": ln["id"]}
            subprocess.run([t.format(**fields) for t in template], check=True)
            x, sr = sf.read(wav, dtype="float32", always_2d=True)
            store_clip(out, ln["id"], x, sr)
            print(f"[tts] {ln['id']} {ln['text']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write the script as TSV")
    e.add_argument("--out", default=str(HERE / "data" / "script.tsv"))
    i = sub.add_parser("import", help="import <id>.wav files from a folder")
    i.add_argument("--dir", required=True)
    i.add_argument("--out", default=str(HERE / "data"))
    c = sub.add_parser("cmd", help="run a command-line TTS per line")
    c.add_argument("--out", default=str(HERE / "data"))
    c.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    {"export": cmd_export, "import": cmd_import, "cmd": cmd_tts}[a.cmd](a)


if __name__ == "__main__":
    main()
