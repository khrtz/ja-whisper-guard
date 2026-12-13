from helpers import words_from

from ja_whisper_guard.entities import extract_entities as extract
from ja_whisper_guard.entities import find_spans
from ja_whisper_guard.lines import group_words, split_lines


def spans(text):
    return [(text[b:e], k) for b, e, k in find_spans(text)]


def test_proper_nouns_from_morphology():
    assert spans("昨日ね、さきちゃんと渋谷でお茶してたの。") == [("さき", "person"), ("渋谷", "place")]
    assert ("江ノ島", "place") in spans("鎌倉いいね、江ノ島まで足を伸ばそうか。")
    assert spans("田中さんと山田くん") == [("田中", "person"), ("山田", "person")]


def test_name_before_honorific():
    assert spans("たくみくん、もう寝ちゃった？") == [("たくみ", "person")]
    assert spans("ゆいちゃん、こっちおいで。") == [("ゆい", "person")]
    assert spans("たっくん大好き") == [("たっくん", "person")]


def test_family_and_generic_words_are_not_names():
    assert spans("お母さんとお姉ちゃんが来た") == []
    assert spans("赤ちゃんかわいいね") == []
    assert spans("みなさん、こんにちは") == []
    assert spans("ねえ私のことちゃんと好き？") == []  # splits into こと + ちゃん + と


def _lines(*parts):
    words = []
    for text, start in parts:
        words += group_words(words_from(text, start, step=0.1))
    return split_lines(words)


def test_known_name_is_found_without_honorific_in_other_lines():
    lines = _lines(("たくみくん、もう寝た？", 0.0), ("冷蔵庫のプリン、食べたのたくみでしょ。", 5.0))
    ents = extract(lines)
    people = [(e.text, e.start) for e in ents if e.kind == "person"]
    assert people[0] == ("たくみ", 0.0)
    assert len(people) == 2 and people[1][1] > 5.0


def test_entity_times_come_from_word_times():
    lines = _lines(("おやすみ、ゆいちゃん。", 10.0))
    e = [x for x in extract(lines) if x.kind == "person"][0]
    # after the 5 characters of おやすみ、
    assert abs(e.start - 10.5) < 1e-6 and abs(e.end - 10.7) < 1e-6
    assert e.to_dict() == {"start": e.start, "end": e.end, "text": "ゆい", "kind": "person"}
