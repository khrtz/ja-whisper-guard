"""Person and place name candidates in transcript lines (needs the ``[ja]`` extra).

Meant as material for a human to review (for example before publishing a recording that may contain personal
names), not for automatic redaction: there are misses and false positives (person recall 0.84, precision 0.90 in
our evaluation; most remaining errors are ASR mishearings).

1. SudachiPy (sudachidict_core, split mode C) ``名詞-固有名詞-人名`` (family + given names are joined) and
   ``名詞-固有名詞-地名``.
2. The word just before an honorific (ちゃん, くん, さん, 君, 様, 先輩 ...) becomes a person candidate, unless it is a
   family or generic address (お母, お姉, 赤, みんな, 先生 ...) or a formal noun (こと, もの, ところ ...: 私のことちゃんと
   splits into こと / ちゃん / と). Nicknames such as たっくん, みっちゃん keep the honorific.
3. A person name of 2+ characters found by 1 or 2 is also found in other lines without an honorific
   (食べたの、たくみでしょ).

Times come from the word times, by character position.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .lines import char_timeline
from .morph import Morph, tokenize
from .types import Line

HONORIFICS = frozenset({"ちゃん", "くん", "君", "さん", "様", "さま", "ちゃま", "たん", "っち", "殿", "先輩", "せんぱい", "氏"})
# Words that take an honorific but are not names (family, generic addresses, formal nouns)
NOT_NAMES = frozenset({
    "お母", "お父", "母", "父", "お姉", "お兄", "姉", "兄", "妹", "弟", "お婆", "お爺", "おばあ", "おじい", "おば", "おじ",
    "ばあ", "じい", "かあ", "とう", "ねえ", "にい", "赤", "あか", "皆", "みな", "みんな", "お客", "奥", "旦那", "お嬢",
    "坊", "坊っ", "お坊", "店員", "先生", "運転手", "お隣", "大家", "お巡り", "おまわり", "社長", "部長", "課長", "係長",
    "店長", "彼氏", "彼女", "お前", "あなた", "あんた", "自分", "私", "僕", "俺", "ママ", "パパ", "お嫁", "嫁", "婿",
    "お医者", "看護師", "お手伝い", "王子", "お姫", "姫", "神", "仏", "皆様", "各位", "お疲れ", "ご苦労", "お世話",
    "おかあ", "おとう", "おねえ", "おにい", "ちび", "お子", "息子", "娘", "孫", "叔母", "叔父", "伯母", "伯父",
    # formal nouns etc. (adding these raised person precision from 0.83 to 0.90 in the evaluation)
    "こと", "もの", "とこ", "ところ", "とき", "ほう", "ため", "わけ", "はず", "まま", "よう", "そう", "これ", "それ",
    "あれ", "どれ", "ここ", "そこ", "あそこ", "いま", "今", "あと", "後", "前", "まえ", "うち", "家", "お家", "おうち",
})
_NAME_POS_SKIP = {"助詞", "助動詞", "補助記号", "記号", "代名詞", "連体詞", "接続詞", "感動詞", "空白", "動詞", "副詞"}
_KANA_KANJI = re.compile(r"^[ぁ-ゟ゠-ヿ一-鿿ー々]+$")


@dataclass
class Entity:
    start: float
    end: float
    text: str
    kind: str  # "person" | "place"

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text, "kind": self.kind}


def _is_person(m: Morph) -> bool:
    return len(m.pos) >= 3 and m.pos[0] == "名詞" and m.pos[1] == "固有名詞" and m.pos[2] == "人名"


def _is_place(m: Morph) -> bool:
    return len(m.pos) >= 3 and m.pos[0] == "名詞" and m.pos[1] == "固有名詞" and m.pos[2] == "地名"


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def find_spans(text: str) -> list[tuple[int, int, str]]:
    """Name candidates in a string: (start char, end char, kind)."""
    ms = tokenize(text)
    spans: list[tuple[int, int, str]] = []
    i = 0
    while i < len(ms):
        m = ms[i]
        if _is_person(m) or _is_place(m):
            kind = "person" if _is_person(m) else "place"
            j = i + 1
            while j < len(ms) and ((_is_person(ms[j]) and kind == "person") or (_is_place(ms[j]) and kind == "place")):
                j += 1  # family + given name, prefecture + city
            spans.append((m.begin, ms[j - 1].end, kind))
            i = j
            continue
        i += 1
    for k, m in enumerate(ms):  # the word before an honorific
        if m.surface not in HONORIFICS or k == 0:
            continue
        if m.pos[0] not in ("接尾辞", "名詞") and m.surface not in ("ちゃん", "くん", "さん"):
            continue
        j = k
        n = 0
        while j > 0:
            prev = ms[j - 1]
            if prev.pos[0] in _NAME_POS_SKIP or prev.pos[1] == "数詞" or not _KANA_KANJI.match(prev.surface):
                break
            if n + len(prev.surface) > 6:
                break
            j -= 1
            n += len(prev.surface)
            if _is_person(prev) or prev.pos[0] in ("名詞", "形状詞") and len(prev.surface) >= 2:
                break  # one name-like word is enough
        if j == k:
            continue
        b, e = ms[j].begin, ms[k - 1].end
        if text[e - 1] == "っ":  # nicknames (たっくん, みっちゃん) keep the honorific
            e = m.end
        cand = text[b:e]
        if cand in NOT_NAMES or _norm(cand) in NOT_NAMES or len(cand) < 1:
            continue
        if any(s <= b and e <= t for s, t, _ in spans):
            continue
        spans = [sp for sp in spans if not (b <= sp[0] and sp[1] <= e)]
        spans.append((b, e, "person"))
    return sorted(spans)


def extract_entities(lines: list[Line]) -> list[Entity]:
    """Person and place candidates in lines, one per occurrence, with times."""
    found: list[tuple[int, int, int, str]] = []  # (line, start, end, kind)
    texts = []
    for li, ln in enumerate(lines):
        text, _cs, _ce, _cp = char_timeline(ln.words)
        texts.append(text)
        for b, e, kind in find_spans(text):
            found.append((li, b, e, kind))
    names = {texts[li][b:e] for li, b, e, kind in found if kind == "person" and e - b >= 2}
    for li, text in enumerate(texts):  # known names without an honorific in other lines
        for name in names:
            for mt in re.finditer(re.escape(name), text):
                b, e = mt.span()
                if any(fl == li and fb <= b < fe for fl, fb, fe, _ in found):
                    continue
                found.append((li, b, e, "person"))
    out: list[Entity] = []
    for li, b, e, kind in sorted(found):
        _text, cs, ce, _ = char_timeline(lines[li].words)
        out.append(Entity(round(cs[b], 3), round(ce[e - 1], 3), texts[li][b:e], kind))
    return out
