"""Evaluation metrics: CER (surface and reading), hallucinated characters, word timing error, name recall/precision."""

from __future__ import annotations

import statistics

from ja_whisper_guard.filters import normalize
from ja_whisper_guard.lines import char_timeline
from ja_whisper_guard.morph import reading
from ja_whisper_guard.types import Word


def kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def to_reading(s: str) -> str:
    s = normalize(s)
    if all("ぁ" <= c <= "ヿ" or c == "ー" for c in s):
        return kata(s)
    return kata(normalize(reading(s)))


def align(a: str, b: str) -> tuple[int, list[tuple[int | None, int | None]]]:
    """Edit distance and the character alignment (index in a, index in b; None on one side for ins/del)."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 0: match/substitute, 1: delete from a, 2: insert from b
    for j in range(1, m + 1):
        back[0][j] = 2
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        back[i][0] = 1
        ai = a[i - 1]
        for j in range(1, m + 1):
            sub = prev[j - 1] + (ai != b[j - 1])
            dele = prev[j] + 1
            ins = cur[j - 1] + 1
            if sub <= dele and sub <= ins:
                cur[j], back[i][j] = sub, 0
            elif dele <= ins:
                cur[j], back[i][j] = dele, 1
            else:
                cur[j], back[i][j] = ins, 2
        prev = cur
    dist = prev[m]
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        k = back[i][j]
        if i > 0 and j > 0 and k == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and (k == 1 or j == 0):
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return dist, pairs


def pred_chars(result: dict) -> list[tuple[str, float, float]]:
    """(char, start, end) for each normalized character of a result dict (Result.to_dict())."""
    out = []
    for seg in result["segments"]:
        words = [Word(w["start"], w["end"], w["text"], w["prob"]) for w in seg["words"]]
        text, cs, ce, _ = char_timeline(words)
        for ch, s, e in zip(text, cs, ce):
            nch = normalize(ch)
            for c in nch:
                out.append((c, s, e))
    return out


def evaluate(result: dict, gt: dict) -> dict:
    utts = sorted(gt["utterances"], key=lambda u: u["start"])
    gt_norm = [normalize(u["text"]) for u in utts]
    gt_text = "".join(gt_norm)
    pc = pred_chars(result)
    pred_text = "".join(c for c, _, _ in pc)
    dist, pairs = align(gt_text, pred_text)
    cer = dist / max(1, len(gt_text))
    # reading CER: errors without spelling variants (ゆい / 唯, 江ノ島 / 江の島)
    gt_read = "".join(to_reading(u["text"]) for u in utts)
    pred_read = "".join(to_reading(seg["text"]) for seg in result["segments"])
    rdist, _ = align(gt_read, pred_read)
    rcer = rdist / max(1, len(gt_read))

    # hallucination: characters outside every ground-truth line (with 0.5 s margins)
    margin = 0.5

    def in_speech(t):
        return any(u["start"] - margin <= t <= u["end"] + margin for u in utts)

    def in_nv(t):
        return any(e["start"] <= t <= e["end"] for e in gt["nonverbal"])

    fab = [(c, s, e) for c, s, e in pc if not in_speech((s + e) / 2)]
    fab_nv = sum(1 for c, s, e in fab if in_nv((s + e) / 2))

    # timing: ground-truth points (line start, onset after punctuation, line end) vs the aligned character times
    gpos = []
    off = 0
    for u, nrm in zip(utts, gt_norm):
        for a in u["anchors"]:
            gpos.append((off + a["char"], a["kind"], a["t"]))
        off += len(nrm)
    g2p = {gi: pj for gi, pj in pairs if gi is not None and pj is not None and gt_text[gi] == pred_text[pj]}
    errs_start, errs_end = [], []
    for gi, kind, t in gpos:
        pj = g2p.get(gi)
        if pj is None:
            continue
        _, s, e = pc[pj]
        (errs_start if kind == "start" else errs_end).append(abs((s if kind == "start" else e) - t))
    errs = errs_start + errs_end

    # proper noun recall and precision (matched by reading, within 1 s of the line)
    ents = [dict(e, reading=to_reading(e["text"])) for e in result["entities"]]

    def match(ent, occ_reading, u):
        r = ent["reading"]
        ok_text = r == occ_reading or (len(r) >= 2 and (r in occ_reading or occ_reading in r))
        return ok_text and u["start"] - 1.0 <= ent["start"] <= u["end"] + 1.0

    rec = {}
    for kind in ("person", "place"):
        occ = [(u, e["reading"]) for u in utts for e in u["entities"] if e["kind"] == kind]
        found = sum(1 for u, r in occ if any(match(en, r, u) for en in ents if en["kind"] == kind))
        preds = [en for en in ents if en["kind"] == kind]
        tp = sum(1 for en in preds if any(match(en, r, u) for u, r in occ))
        rec[kind] = {"recall": found / max(1, len(occ)), "found": found, "total": len(occ),
                     "precision": tp / max(1, len(preds)), "predicted": len(preds)}
    return {
        "cer": round(cer, 4), "reading_cer": round(rcer, 4), "gt_chars": len(gt_text), "pred_chars": len(pred_text),
        "fab_chars": len(fab), "fab_chars_nonverbal": fab_nv, "fab_text": "".join(c for c, _, _ in fab)[:200],
        "timing_median": round(statistics.median(errs), 3) if errs else None,
        "timing_p90": round(sorted(errs)[int(0.9 * (len(errs) - 1))], 3) if errs else None,
        "timing_start_median": round(statistics.median(errs_start), 3) if errs_start else None,
        "timing_end_median": round(statistics.median(errs_end), 3) if errs_end else None,
        "timing_points": f"{len(errs)}/{len(gpos)}",
        "person": rec["person"], "place": rec["place"],
        "lines": len(result["segments"]),
        "line_len_median": statistics.median([len(normalize(s["text"])) for s in result["segments"]]) if result["segments"] else 0,
    }
