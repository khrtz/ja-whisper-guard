"""Remove Whisper hallucinations and voiced non-speech sounds from Japanese transcripts.

Every function here is pure (no model, no audio). Inputs are :class:`~ja_whisper_guard.types.Segment` /
:class:`~ja_whisper_guard.types.Word`; use :func:`ja_whisper_guard.to_segments` to convert faster-whisper or
openai-whisper output.

Reasons reported in :class:`~ja_whisper_guard.types.Dropped`:

========================  ====================================================================================
``empty``                 only annotations such as （笑）, [音楽], ♪
``phrase``                contains a stock hallucination (``STRONG_PHRASES``: ご視聴ありがとうございました, 字幕 ...)
``phrase_weak``           only a common closing phrase (``WEAK_PHRASES``) while the decoder was unsure
``no_speech``             ``no_speech_prob`` high and ``avg_logprob`` low
``low_logprob``           ``avg_logprob`` very low
``compression``           gzip compression ratio too high (repetition)
``repetition``            a 1-8 character unit repeated 4+ times covers most of the text
``outside_vad``           words whose midpoint is outside the given speech regions
``no_words``              nothing left after removing annotations and out-of-region words
``low_word_prob``         mean word probability too low
``cps``                   more characters per second than a person can say
``nonverbal``             runs of vowel/ん/っ/は-row characters (あっ, はぁ, んっ, ふぅ ...) that are not interjections
========================  ====================================================================================
"""

from __future__ import annotations

import gzip
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from .types import Dropped, Region, Segment, Word, to_segments
from .vad import in_regions

# Sentences Whisper produces over silence or noise (a leftover of training on video subtitles).
# A segment that contains one of these is always dropped.
STRONG_PHRASES: tuple[str, ...] = (
    "ご視聴ありがとうございました", "ご視聴ありがとうございます", "ご清聴ありがとうございました", "視聴ありがとう",
    "チャンネル登録", "高評価", "グッドボタン", "字幕", "提供", "おやすみなさいませ", "最後までご覧",
    "次回もお楽しみに", "お楽しみに", "それではまた", "ではまた次回", "thankyouforwatching", "subtitles",
    "amaraorg", "ご覧いただき",
)
# People also say these, but Whisper invents them too. Dropped only when the decoder was unsure.
WEAK_PHRASES: tuple[str, ...] = ("ありがとうございました", "お疲れ様でした", "おやすみなさい", "さようなら", "よろしくお願いします")

# Characters that voiced non-speech sounds come out as (vowels, ん, っ, the は row, long-vowel marks)
_NV_CHARS = set("あいうえおぁぃぅぇぉんっはひふへほアイウエオァィゥェォンッハヒフヘホー〜～ぁ")
# Made of those characters but meaningful: backchannels, answers, calls. Kept.
KEEP_INTERJECTIONS = frozenset({
    "うん", "ううん", "はい", "ええ", "いいえ", "ほう", "へえ", "ふうん", "ふーん", "いや", "おい", "はいはい",
    "うんうん", "おお", "ああ", "あ", "え", "お", "ほら", "あい", "うう",
})
_SHORT_INTERJ = {"あ", "え", "お", "ん", "は", "ふ", "う", "ああ", "うう", "おお"}
_PUNCT_RE = re.compile(r"[\s、。，．,.!?！？・…‥「」『』（）()\[\]【】〔〕♪♡♥☆★※〜～ー\-]+")
_ANNOT_RE = re.compile(r"[（(\[【〔][^）)\]】〕]{0,12}[）)\]】〕]|[♪♡♥☆★※]+")


@dataclass
class FilterParams:
    """Thresholds. Defaults are what the evaluation in docs/evaluation.md was run with."""

    no_speech_prob: float = 0.6  # above this AND avg_logprob below no_speech_logprob -> no_speech
    no_speech_logprob: float = -0.7
    min_avg_logprob: float = -1.2
    max_compression_ratio: float = 2.4  # same value Whisper uses for its temperature fallback
    min_word_prob: float = 0.35  # mean word probability of a segment
    max_cps: float = 18.0  # characters per second (over the span of the words)
    repeat_drop_ratio: float = 0.6  # drop when repeated units cover more than this share of the text
    repeat_keep: int = 3  # shorter repetitions are collapsed to this many
    vad_margin: float = 0.3  # seconds added around speech regions for ``outside_vad``
    nv_min_chars: int = 3  # a non-speech run this long is always dropped
    nv_follow_gap: float = 0.4  # a short interjection is kept only if words follow within this many seconds
    nv_min_prob: float = 0.5
    weak_phrase_logprob: float = -0.6  # WEAK_PHRASES are dropped when avg_logprob < this ...
    weak_phrase_no_speech: float = 0.3  # ... or no_speech_prob > this
    strong_phrases: Sequence[str] = field(default_factory=lambda: STRONG_PHRASES)
    weak_phrases: Sequence[str] = field(default_factory=lambda: WEAK_PHRASES)


class FilterResult(NamedTuple):
    kept: list[Segment]
    dropped: list[Dropped]


def normalize(s: str) -> str:
    """For comparison: NFKC, without punctuation, symbols and spaces, lower-case Latin."""
    return _PUNCT_RE.sub("", unicodedata.normalize("NFKC", s)).lower()


def compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / max(1, len(gzip.compress(b)))


def strip_annotations(text: str) -> str:
    """Remove annotations such as （笑）, [音楽], ♪."""
    return _ANNOT_RE.sub("", text)


def repeat_coverage(s: str, max_unit: int = 8, min_reps: int = 4) -> float:
    """Share of characters covered by a unit of 1..max_unit characters repeated at least ``min_reps`` times in a row."""
    n = len(s)
    if n == 0:
        return 0.0
    covered = [False] * n
    for u in range(1, max_unit + 1):
        i = 0
        while i + u * min_reps <= n:
            unit = s[i: i + u]
            k = 1
            while s[i + k * u: i + (k + 1) * u] == unit:
                k += 1
            if k >= min_reps:
                for j in range(i, i + k * u):
                    covered[j] = True
                i += k * u
            else:
                i += 1
    return sum(covered) / n


def collapse_repeats(words: list[Word], keep: int = 3, max_unit: int = 4) -> list[Word]:
    """Collapse a run of the same 1..max_unit words repeated more than ``keep`` times down to ``keep``."""
    out = list(words)
    changed = True
    while changed:
        changed = False
        for u in range(1, max_unit + 1):
            i = 0
            while i + u * (keep + 1) <= len(out):
                unit = [normalize(w.text) for w in out[i: i + u]]
                k = 1
                while [normalize(w.text) for w in out[i + k * u: i + (k + 1) * u]] == unit:
                    k += 1
                if k > keep and any(unit):
                    del out[i + keep * u: i + k * u]
                    changed = True
                i += 1
    return out


def _bare(text: str) -> str:
    return re.sub(r"[\s、。,.!?！？…‥]", "", unicodedata.normalize("NFKC", text))


def is_nonverbal_text(text: str) -> bool:
    """Whether the text is only a voiced non-speech sound (あっ, はぁ, んっ, ふぅ ...), excluding interjections."""
    raw = _bare(text)
    if not raw or not all(c in _NV_CHARS for c in raw):
        return False
    return raw not in KEEP_INTERJECTIONS and normalize(raw) not in KEEP_INTERJECTIONS


def _nv_kind(text: str) -> str | None:
    if is_nonverbal_text(text):
        return "nv"
    if _bare(text) in _SHORT_INTERJ:
        return "short"
    return None


def nonverbal_run_drop(run: list[Word], next_word: Word | None, p: FilterParams) -> bool:
    """Whether to drop a run of non-speech-like words."""
    chars = len(_bare("".join(w.text for w in run)))
    if chars >= p.nv_min_chars:
        return True
    if min(w.prob for w in run) < p.nv_min_prob:
        return True
    # keep a short interjection that leads straight into words (あっ、そうだ)
    return next_word is None or next_word.start - run[-1].end > p.nv_follow_gap


def drop_nonverbal_words(words: list[Word], p: FilterParams | None = None) -> tuple[list[Word], list[Word]]:
    """Remove voiced non-speech sounds from display words. Returns (kept, dropped).

    Works best on bunsetsu-like words (:func:`ja_whisper_guard.lines.group_words`), where あっ、 is one word.
    """
    p = p or FilterParams()
    kept: list[Word] = []
    dropped: list[Word] = []
    i = 0
    while i < len(words):
        if _nv_kind(words[i].text) is None:
            kept.append(words[i])
            i += 1
            continue
        j = i
        while j < len(words) and _nv_kind(words[j].text) is not None:
            j += 1
        run = words[i:j]
        nxt = words[j] if j < len(words) else None
        (dropped if nonverbal_run_drop(run, nxt, p) else kept).extend(run)
        i = j
    return kept, dropped


def check_segment(seg: Segment, p: FilterParams | None = None,
                  speech: list[Region] | None = None) -> tuple[Segment | None, list[Dropped]]:
    """Check one segment. Returns ``(None, reasons)`` to drop it, or a cleaned segment (some words may be removed).

    ``speech``: speech regions; words outside them (with ``p.vad_margin``) are removed. ``None`` disables this.
    """
    p = p or FilterParams()
    drops: list[Dropped] = []

    def drop(reason: str) -> tuple[None, list[Dropped]]:
        drops.append(Dropped(seg.start, seg.end, seg.text, reason))
        return None, drops

    norm = normalize(strip_annotations(seg.text))
    if not norm:
        return drop("empty")
    if any(ph in norm for ph in p.strong_phrases):
        return drop("phrase")
    unsure = seg.avg_logprob < p.weak_phrase_logprob or seg.no_speech_prob > p.weak_phrase_no_speech
    if unsure and any(norm == ph or (ph in norm and len(norm) <= len(ph) + 2) for ph in p.weak_phrases):
        return drop("phrase_weak")
    if seg.no_speech_prob > p.no_speech_prob and seg.avg_logprob < p.no_speech_logprob:
        return drop("no_speech")
    if seg.avg_logprob < p.min_avg_logprob:
        return drop("low_logprob")
    if compression_ratio(norm) > p.max_compression_ratio and len(norm) > 12:
        return drop("compression")
    if repeat_coverage(norm) > p.repeat_drop_ratio:
        return drop("repetition")

    words = [w for w in seg.words if normalize(strip_annotations(w.text)) or re.search(r"[、。？！?!]", w.text)]
    if speech is not None:
        inside = [w for w in words if in_regions(w.start, w.end, speech, p.vad_margin)]
        if len(inside) < len(words):
            out = [w for w in words if w not in inside]
            drops.append(Dropped(out[0].start, out[-1].end, "".join(w.text for w in out), "outside_vad"))
        words = inside
    if not words:
        return drop("no_words")
    probs = [w.prob for w in words if normalize(w.text)]
    if probs and sum(probs) / len(probs) < p.min_word_prob:
        return drop("low_word_prob")
    chars = sum(len(normalize(w.text)) for w in words)
    dur = max(0.3, words[-1].end - words[0].start)
    if chars / dur > p.max_cps and chars > 6:
        return drop("cps")
    words = collapse_repeats(words, keep=p.repeat_keep)
    out_seg = Segment(words[0].start, words[-1].end, "".join(w.text for w in words), words,
                      seg.avg_logprob, seg.no_speech_prob, seg.compression_ratio, seg.temperature)
    return out_seg, drops


def filter_segments(segments, params: FilterParams | None = None,
                    speech: list[Region] | None = None) -> FilterResult:
    """Run :func:`check_segment` over segments (``Segment``, faster-whisper segments or dicts).

    Returns ``FilterResult(kept, dropped)``. Non-speech words inside kept segments are not removed here; that
    needs display words (see :func:`ja_whisper_guard.postprocess`).
    """
    p = params or FilterParams()
    kept: list[Segment] = []
    dropped: list[Dropped] = []
    for s in sorted(to_segments(segments), key=lambda s: s.start):
        k, d = check_segment(s, p, speech)
        dropped += d
        if k is not None:
            kept.append(k)
    return FilterResult(kept, dropped)
