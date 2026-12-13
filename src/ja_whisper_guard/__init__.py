"""Post-processing for Japanese Whisper output.

Model-free (pure functions):
    to_segments, filter_segments, check_segment, drop_nonverbal_words, snap_words,
    group_words / split_lines / extract_entities (need the ``[ja]`` extra), postprocess (``[ja]``)
With models:
    load_audio (ffmpeg), Transcriber, make_engine (``[whisper]`` / ``[transformers]``), SileroVad (``[vad]``)
"""

from .audio import AudioError
from .audio import load as load_audio
from .entities import Entity, extract_entities
from .filters import (
    STRONG_PHRASES,
    WEAK_PHRASES,
    FilterParams,
    FilterResult,
    check_segment,
    drop_nonverbal_words,
    filter_segments,
    is_nonverbal_text,
    normalize,
)
from .lines import LineParams, char_timeline, group_words, split_lines, visible_len
from .pipeline import Config, Result, Transcriber, postprocess, transcribe_raw
from .timing import SnapParams, frame_db, snap_ends, snap_starts, snap_words
from .types import Dropped, Line, Region, Segment, Word, to_segment, to_segments, to_word
from .vad import SileroVad, VadParams, make_chunks, probs_to_regions, windowed_probs

__version__ = "0.1.0"


def make_engine(name: str, model: str | None = None, **kw):
    """Create a Whisper engine by name (see :data:`ja_whisper_guard.engines.ENGINES`)."""
    from .engines import make_engine as _make

    return _make(name, model=model, **kw)


__all__ = [
    "AudioError", "Config", "Dropped", "Entity", "FilterParams", "FilterResult", "Line", "LineParams", "Region",
    "Result", "STRONG_PHRASES", "Segment", "SileroVad", "SnapParams", "Transcriber", "VadParams", "WEAK_PHRASES", "Word", "char_timeline",
    "check_segment", "drop_nonverbal_words", "extract_entities", "filter_segments", "frame_db", "group_words",
    "is_nonverbal_text", "load_audio", "make_chunks", "make_engine", "normalize", "postprocess", "probs_to_regions", "snap_ends",
    "snap_starts", "snap_words", "split_lines", "to_segment", "to_segments", "to_word", "transcribe_raw",
    "visible_len", "windowed_probs",
]
