"""Shared entry to the morphological analyzer (SudachiPy + sudachidict_core, split mode C). Needs the ``[ja]`` extra."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass
class Morph:
    surface: str
    begin: int
    end: int
    pos: tuple[str, ...]
    reading: str
    oov: bool


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from sudachipy import Dictionary, SplitMode
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("SudachiPy is required: pip install 'ja-whisper-guard[ja]'") from e
    return Dictionary(dict="core").tokenizer(mode=SplitMode.C)


def tokenize(text: str) -> list[Morph]:
    if not text:
        return []
    return [Morph(m.surface(), m.begin(), m.end(), tuple(m.part_of_speech()), m.reading_form(), m.is_oov())
            for m in _tokenizer().tokenize(text)]


def reading(text: str) -> str:
    """Katakana reading (used to match names regardless of spelling)."""
    return "".join(m.reading if m.reading else m.surface for m in tokenize(text))
