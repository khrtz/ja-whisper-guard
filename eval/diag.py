"""Print one result next to the ground truth, line by line (for debugging).

  python eval/diag.py eval/out/fw-large-v3-int8/res_hybrid35_easy_full.json easy
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import align, pred_chars  # noqa: E402

from ja_whisper_guard.filters import normalize  # noqa: E402

res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
gt = json.loads((HERE / "data" / f"gt_{sys.argv[2]}.json").read_text(encoding="utf-8"))
pc = pred_chars(res)
vad = res.get("debug", {}).get("vad") or []
for u in gt["utterances"]:
    txt = "".join(c for c, s, e in pc if u["start"] - 0.5 <= (s + e) / 2 <= u["end"] + 0.5)
    g = normalize(u["text"])
    d, _ = align(g, txt)
    cov = sum(max(0, min(b, u["end"]) - max(a, u["start"])) for a, b in vad) / (u["end"] - u["start"]) if vad else None
    flag = "  " if d == 0 else "!!"
    print(f"{flag} {u['id']} {u['start']:7.2f}-{u['end']:7.2f} vad={cov if cov is None else round(cov, 2)} d={d} GT={g} | PR={txt}")
fab = [(c, s) for c, s, e in pc if not any(u["start"] - 0.5 <= (s + e) / 2 <= u["end"] + 0.5 for u in gt["utterances"])]
print("fab:", "".join(c for c, _ in fab), [round(s, 1) for _, s in fab][:20])
for d in res.get("debug", {}).get("dropped", []):
    print("drop", d["reason"], round(d["start"], 1), d["text"][:30])
