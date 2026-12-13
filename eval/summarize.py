"""Summarize eval/out/report.json per engine x input x post-processing over the three mixes.

  python eval/summarize.py [--post full]
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", nargs="*", default=None)
    a = ap.parse_args()
    rows = json.loads((HERE / "out" / "report.json").read_text(encoding="utf-8"))
    g = defaultdict(dict)
    for r in rows:
        if a.post and r["post"] not in a.post:
            continue
        g[(r["engine"], r["input"], r["post"])][r["mix"]] = r
    print("| engine | input | post | CER clean / easy / hard | reading CER hard | hallucinated chars | timing median | "
          "person recall (precision) | place recall | mean RTF | VRAM delta |")
    print("|" + "---|" * 11)
    for (eng, inp, post), m in g.items():
        mixes = [m[k] for k in ("clean", "easy", "hard") if k in m]
        if len(mixes) < 3:
            continue
        pf = sum(x["person"]["found"] for x in mixes)
        pt = sum(x["person"]["total"] for x in mixes)
        pp = sum(x["person"]["predicted"] for x in mixes)
        ptp = sum(round(x["person"]["precision"] * x["person"]["predicted"]) for x in mixes)
        lf = sum(x["place"]["found"] for x in mixes)
        lt = sum(x["place"]["total"] for x in mixes)
        tm = statistics.median([x["timing_median"] for x in mixes if x["timing_median"] is not None])
        print(f"| {eng} | {inp} | {post} | {' / '.join(format(x['cer'], '.3f') for x in mixes)} | {m['hard']['reading_cer']:.3f} | "
              f"{sum(x['fab_chars'] for x in mixes)} | {tm:.3f} | {pf}/{pt}={pf / pt:.2f} ({ptp / max(1, pp):.2f}) | "
              f"{lf}/{lt}={lf / lt:.2f} | {statistics.mean(x['rtf'] for x in mixes):.3f} | {mixes[0]['vram_delta_mb']} MB |")


if __name__ == "__main__":
    main()
