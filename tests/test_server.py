"""HTTP contract with a fake engine (needs fastapi, httpx, soundfile)."""

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
sf = pytest.importorskip("soundfile")

from fastapi.testclient import TestClient  # noqa: E402
from helpers import FakeEngine, seg  # noqa: E402

from ja_whisper_guard import Config, Transcriber  # noqa: E402
from ja_whisper_guard.server import create_app  # noqa: E402


@pytest.fixture()
def wav(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros(16000 * 12, np.float32), 16000)
    return p


@pytest.fixture()
def client(tmp_path):
    eng = FakeEngine([
        seg("たくみくん、もう寝ちゃった？", 1.0, step=0.1),
        seg("ご視聴ありがとうございました", 5.0),
        seg("ゆいちゃん、こっちおいで。鎌倉に行こうか。", 7.0, step=0.1),
    ])
    t = Transcriber(Config(engine="fake", mode="full"), engine=eng, vad=None)
    with TestClient(create_app(transcriber=t, root=str(tmp_path))) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "model": "fake-engine"}


def test_transcribe_shape(client, wav):
    r = client.post("/transcribe", json={"path": str(wav)})
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d) == {"model", "language", "duration_sec", "segments", "entities", "stats"}
    assert d["model"] == "fake-engine" and d["language"] == "ja"
    assert abs(d["duration_sec"] - 12.0) < 0.01
    assert set(d["stats"]) == {"speech_sec", "dropped_segments", "rtf"}
    assert d["stats"]["dropped_segments"] == 1
    assert d["segments"]
    for s in d["segments"]:
        assert set(s) == {"start", "end", "text", "words"}
        assert s["start"] <= s["end"]
        assert s["text"] == "".join(w["text"] for w in s["words"])
        for w in s["words"]:
            assert set(w) == {"start", "end", "text", "prob"}
            assert s["start"] <= w["start"] <= w["end"] <= s["end"]
            assert 0.0 <= w["prob"] <= 1.0
    assert all("視聴" not in s["text"] for s in d["segments"])
    kinds = {(e["text"], e["kind"]) for e in d["entities"]}
    assert {("たくみ", "person"), ("ゆい", "person"), ("鎌倉", "place")} <= kinds


def test_debug_adds_dropped_reasons(client, wav):
    d = client.post("/transcribe", json={"path": str(wav), "debug": True}).json()
    assert d["debug"]["dropped"][0]["reason"] == "phrase"


def test_errors(client, tmp_path, wav):
    assert client.post("/transcribe", json={"path": "relative.wav"}).status_code == 400
    assert client.post("/transcribe", json={"path": str(tmp_path / "none.wav")}).status_code == 404
    r = client.post("/transcribe", json={"nope": 1})
    assert r.status_code == 400 and "error" in r.json()
    outside = tmp_path.parent / "outside.wav"
    assert client.post("/transcribe", json={"path": str(outside)}).status_code == 403
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    r = client.post("/transcribe", json={"path": str(bad)})
    assert r.status_code == 422 and "error" in r.json()
