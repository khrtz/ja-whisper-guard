"""Turn Whisper's Japanese "words" (mostly 1-2 character tokens) into display words and lines.

1. :func:`group_words` splits the text with SudachiPy and attaches particles, auxiliary verbs, suffixes and symbols
   to the previous morpheme and prefixes (the お of お茶) to the next, giving bunsetsu-like units
   (今日は / いい / 天気ですね。). Times come from the token times, split evenly over characters.
2. :func:`split_lines` breaks lines on a long pause, a length limit, a sentence end or a comma.

:func:`char_timeline`, :func:`visible_len` and :func:`split_lines` do not need SudachiPy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .types import Line, Word

_ATTACH_POS = {"助詞", "助動詞", "補助記号", "接尾辞", "空白"}  # attached to the previous word
_SENT_END = re.compile(r"[。！？!?…]$")
_COMMA_END = re.compile(r"[、，,]$")
_VISIBLE_SKIP = re.compile(r"[\s、。，．,.!?！？・…‥「」『』]")


@dataclass
class LineParams:
    min_chars: int = 8
    max_chars: int = 20
    comma_chars: int = 12  # a comma may end a line once it is this long
    pause_break: float = 0.5  # once min_chars is reached, a pause this long ends a line
    hard_pause: float = 1.2  # a pause this long always ends a line
    merge_short: int = 4  # a line shorter than this is joined to a neighbor across a short pause


def visible_len(text: str) -> int:
    """Characters without punctuation and spaces."""
    return len(_VISIBLE_SKIP.sub("", text))


def char_timeline(words: list[Word]) -> tuple[str, list[float], list[float], list[float]]:
    """Join words into one string with per-character start, end and probability (each word's time split evenly)."""
    text, cs, ce, cp = [], [], [], []
    for w in words:
        t = w.text
        n = len(t)
        if n == 0:
            continue
        d = max(0.0, w.end - w.start) / n
        for k, ch in enumerate(t):
            text.append(ch)
            cs.append(w.start + k * d)
            ce.append(w.start + (k + 1) * d)
            cp.append(w.prob)
    return "".join(text), cs, ce, cp


def group_words(words: list[Word]) -> list[Word]:
    """Regroup token-level words into bunsetsu-like display words (needs the ``[ja]`` extra)."""
    from .morph import tokenize

    words = [Word(w.start, w.end, w.text.replace("　", " "), w.prob) for w in words]
    text, cs, ce, cp = char_timeline(words)
    if not text.strip():
        return []
    spans: list[list[int]] = []
    prev_prefix = False
    for m in tokenize(text):
        if spans and (m.pos[0] in _ATTACH_POS or not m.surface.strip() or prev_prefix):
            spans[-1][1] = m.end
        else:
            spans.append([m.begin, m.end])
        prev_prefix = m.pos[0] == "接頭辞"
    out: list[Word] = []
    for b, e in spans:
        while b < e and text[b].isspace():
            b += 1
        while e > b and text[e - 1].isspace():
            e -= 1
        if b >= e:
            continue
        seg = text[b:e]
        if not visible_len(seg) and out:  # symbols only: attach to the previous word
            last = out[-1]
            out[-1] = Word(last.start, max(last.end, ce[e - 1]), last.text + seg, last.prob)
            continue
        probs = cp[b:e]
        out.append(Word(round(cs[b], 3), round(ce[e - 1], 3), seg, round(sum(probs) / len(probs), 4)))
    return out


def split_lines(words: list[Word], p: LineParams | None = None) -> list[Line]:
    """Break display words into lines by punctuation, pauses and length."""
    p = p or LineParams()
    lines: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            n = visible_len("".join(x.text for x in cur))
            last = cur[-1].text
            if (gap >= p.hard_pause
                    or n + visible_len(w.text) > p.max_chars
                    or (n >= p.min_chars and (_SENT_END.search(last) or gap >= p.pause_break))
                    or (n >= p.comma_chars and _COMMA_END.search(last))):
                lines.append(cur)
                cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    lines = _merge_short(lines, p)
    return [Line(ws[0].start, ws[-1].end, "".join(w.text for w in ws), ws) for ws in lines if ws]


def _merge_short(lines: list[list[Word]], p: LineParams) -> list[list[Word]]:
    """Join too-short lines to a neighbor when the pause is short and the length fits (previous line first)."""
    out: list[list[Word]] = []
    for ws in lines:
        n = visible_len("".join(w.text for w in ws))
        if out and n < p.merge_short:
            prev = out[-1]
            pn = visible_len("".join(w.text for w in prev))
            if ws[0].start - prev[-1].end < p.pause_break and pn + n <= p.max_chars and not _SENT_END.search(prev[-1].text):
                prev.extend(ws)
                continue
        out.append(list(ws))
    res: list[list[Word]] = []
    i = 0
    while i < len(out):  # a short first line is joined to the next one
        ws = out[i]
        n = visible_len("".join(w.text for w in ws))
        if n < p.merge_short and i + 1 < len(out):
            nxt = out[i + 1]
            nn = visible_len("".join(w.text for w in nxt))
            if nxt[0].start - ws[-1].end < p.pause_break and n + nn <= p.max_chars and not _SENT_END.search(ws[-1].text):
                res.append(ws + nxt)
                i += 2
                continue
        res.append(ws)
        i += 1
    return res
