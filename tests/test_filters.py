from helpers import seg, words_from

from ja_whisper_guard.filters import (
    FilterParams,
    check_segment,
    collapse_repeats,
    drop_nonverbal_words,
    is_nonverbal_text,
    repeat_coverage,
)
from ja_whisper_guard.lines import group_words
from ja_whisper_guard.types import Region

P = FilterParams()


def test_strong_phrase_is_dropped_even_with_high_confidence():
    s = seg("ご視聴ありがとうございました", 10.0, avg_logprob=-0.1)
    kept, drops = check_segment(s, P, None)
    assert kept is None and drops[0].reason == "phrase"


def test_weak_phrase_dropped_only_when_unsure():
    s = seg("おやすみなさい", 10.0, avg_logprob=-0.1, no_speech_prob=0.05)
    assert check_segment(s, P, None)[0] is not None
    s = seg("おやすみなさい", 10.0, avg_logprob=-0.9, no_speech_prob=0.05)
    assert check_segment(s, P, None)[0] is None


def test_no_speech_and_low_logprob():
    assert check_segment(seg("あのね", 0, no_speech_prob=0.8, avg_logprob=-0.9), P, None)[1][0].reason == "no_speech"
    assert check_segment(seg("あのね", 0, avg_logprob=-1.5), P, None)[1][0].reason == "low_logprob"


def test_repetition_is_dropped_or_collapsed():
    assert repeat_coverage("あああああああああ") == 1.0
    kept, drops = check_segment(seg("好き好き好き好き好き好き好き好き", 0.0), P, None)
    assert kept is None and drops[0].reason in ("repetition", "compression")
    ws = words_from("ねえねえねえねえねえ聞いて", 0.0)
    # word-level repetition is collapsed to 3
    from ja_whisper_guard.types import Word

    w2 = [Word(i * 0.2, i * 0.2 + 0.2, t, 0.9) for i, t in enumerate(["ねえ"] * 6 + ["聞いて"])]
    assert [w.text for w in collapse_repeats(w2)] == ["ねえ"] * 3 + ["聞いて"]
    assert ws  # character-level repetition is judged per segment


def test_words_outside_vad_are_dropped():
    s = seg("たくみくんもう寝た", 1.0, step=0.1)
    speech = [Region(0.9, 1.5)]  # only about the first 5 characters are inside speech
    kept, drops = check_segment(s, FilterParams(vad_margin=0.0), speech)
    assert kept is not None
    assert kept.text == "たくみくん"
    assert drops[0].reason == "outside_vad"


def test_cps_drops_impossibly_fast_text():
    s = seg("今日はとても楽しかったですねまた行きましょう", 0.0, step=0.02)
    kept, drops = check_segment(s, P, None)
    assert kept is None and drops[0].reason == "cps"


def test_nonverbal_text_detection():
    for t in ["あっ", "はぁ", "んっ", "あぁ", "ふぅ…", "はぁ…ふぅ", "んんっ"]:
        assert is_nonverbal_text(t), t
    for t in ["うん", "はい", "ええ", "ううん", "あのね", "好き", "ねえ"]:
        assert not is_nonverbal_text(t), t


def test_nonverbal_runs_are_dropped_but_short_interjections_before_words_kept():
    g = group_words(words_from("はぁ、ふぅ、んっ", 0.0, step=0.15))
    kept, dropped = drop_nonverbal_words(g, P)
    assert kept == [] and dropped
    g = group_words(words_from("あっ、そうだ", 0.0, step=0.1))
    kept, dropped = drop_nonverbal_words(g, P)
    assert "".join(w.text for w in kept) == "あっ、そうだ"
    # a lone あ far from the next words is dropped
    g = group_words(words_from("あ", 0.0)) + group_words(words_from("ばれた？", 2.0))
    kept, dropped = drop_nonverbal_words(g, P)
    assert "".join(w.text for w in kept) == "ばれた？"


def test_annotations_only_segment_is_dropped():
    kept, drops = check_segment(seg("（笑）", 0.0), P, None)
    assert kept is None
