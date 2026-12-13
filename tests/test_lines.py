from helpers import words_from

from ja_whisper_guard.lines import LineParams, group_words, split_lines, visible_len
from ja_whisper_guard.types import Word


def test_group_words_makes_bunsetsu_like_units_with_char_times():
    ws = words_from("今日はいい天気ですね。", 1.0, step=0.1)
    g = group_words(ws)
    texts = [w.text for w in g]
    assert "".join(texts) == "今日はいい天気ですね。"
    assert texts[0] == "今日は"  # particles attach to the previous word
    assert texts[-1].endswith("。")  # so do symbols
    assert g[0].start == 1.0
    assert abs(g[-1].end - 2.1) < 1e-6
    for a, b in zip(g, g[1:]):
        assert a.end <= b.start + 1e-6


def test_prefix_attaches_to_next_word():
    g = group_words(words_from("さきちゃんと渋谷でお茶してたの", 0.0))
    assert "お茶" in [w.text for w in g]
    assert "お" not in [w.text for w in g]


def test_group_words_splits_multi_char_tokens_by_time():
    # a 2-character token across a bunsetsu border is split evenly by characters
    ws = [Word(0.0, 0.4, "鎌倉", 0.9), Word(0.4, 0.8, "いい", 0.9), Word(0.8, 1.0, "ね", 0.9)]
    g = group_words(ws)
    assert [w.text for w in g] == ["鎌倉", "いいね"]
    assert g[1].start == 0.4 and g[1].end == 1.0


def test_split_lines_respects_length_bounds():
    text = "昨日ね、さきちゃんと渋谷でお茶してたの。そのあと二人で駅前の新しいパン屋さんにも寄ってみたんだけど、すごく混んでて入れなかったんだ。"
    g = group_words(words_from(text, 0.0, step=0.1))
    lines = split_lines(g)
    assert "".join(ln.text for ln in lines) == text
    for ln in lines:
        assert visible_len(ln.text) <= 20, ln.text
    # every line but the last has at least 8 characters
    for ln in lines[:-1]:
        assert visible_len(ln.text) >= 8, ln.text


def test_split_lines_breaks_on_sentence_end_and_pause():
    a = words_from("たくみくん、もう寝ちゃった？", 0.0, step=0.1)
    b = words_from("ううん、まだ起きてるよ。", 3.0, step=0.1)  # 1.6 s pause
    lines = split_lines(group_words(a) + group_words(b))
    assert [ln.text for ln in lines] == ["たくみくん、もう寝ちゃった？", "ううん、まだ起きてるよ。"]
    assert lines[1].start == 3.0


def test_split_lines_breaks_on_hard_pause_even_if_short():
    a = words_from("ねえ", 0.0)
    b = words_from("聞いてる？", 2.0)
    lines = split_lines(group_words(a) + group_words(b), LineParams())
    assert [ln.text for ln in lines] == ["ねえ", "聞いてる？"]


def test_split_lines_merges_tiny_line_with_neighbor():
    a = words_from("うん。", 0.0, step=0.1)
    b = words_from("わかった、明日にしよう。", 0.4, step=0.1)
    lines = split_lines(group_words(a) + group_words(b))
    assert len(lines) == 1


def test_words_in_lines_keep_times():
    g = group_words(words_from("おやすみ、ゆいちゃん。", 5.0, step=0.1))
    ln = split_lines(g)[0]
    assert ln.start == ln.words[0].start == 5.0
    assert ln.end == ln.words[-1].end
