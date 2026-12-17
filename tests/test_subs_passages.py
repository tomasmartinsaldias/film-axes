from pathlib import Path

import numpy as np

from ml.engine import subs_passages as sp

FIX = Path(__file__).parent / "fixtures" / "subs"


def _fake_encode(texts, max_chunks=None):
    # deterministic: 3-d vector from keyword counts
    keys = ("mirror", "lighthouse", "ferryman")
    v = np.array([[t.lower().count(k) for k in keys] for t in texts], dtype=np.float32) + 1e-3
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _patch(monkeypatch):
    sp._cache.clear()
    monkeypatch.setattr("ml.engine.text_encoder_onnx.encode_texts", _fake_encode)


def test_load_sentences_dedupes_and_times():
    s = sp.load_sentences("tt0000001", FIX)
    texts = [x["text"] for x in s]
    assert texts.count("Nobody goes to the lighthouse anymore.") == 1
    assert len(s) == 15 and [x["i"] for x in s] == list(range(15))
    assert s[0]["t"] == "00:01:00"


def test_missing_file(monkeypatch):
    _patch(monkeypatch)
    assert sp.load_sentences("tt9999999", FIX) == []
    assert sp.top_passages("tt9999999", ["x"], subs_dir=FIX) == []


def test_windows_overlap():
    w = sp._windows(sp.load_sentences("tt0000001", FIX))
    assert w[0] == (0, 2) and w[1] == (2, 4)


def test_top_passages_no_shared_sentences_and_merge(monkeypatch):
    _patch(monkeypatch)
    r = sp.top_passages("tt0000001", ["the man in the mirror"], k=4, subs_dir=FIX)
    assert r and "mirror" in r[0]["text"].lower()
    spans = sorted((p["first"], p["last"]) for p in r)
    for (a1, b1), (a2, b2) in zip(spans, spans[1:]):
        assert b1 < a2
    assert all(len(p["text"]) <= sp.MAX_CHARS and p["query"] for p in r)
    assert r == sorted(r, key=lambda p: -p["score"])


def test_two_queries_and_cache(monkeypatch):
    _patch(monkeypatch)
    r = sp.top_passages("tt0000001", ["mirror", "ferryman"], k=1, subs_dir=FIX)
    assert [p["query"] for p in r] == ["mirror", "ferryman"]
    assert "ferryman" in r[1]["text"].lower()
    assert len(sp._cache) == 1


def test_cut_repeated_film():
    base = [{"i": i, "text": f"line number {i} here", "t": None} for i in range(30)]
    doubled = base + [dict(s, i=30 + s["i"]) for s in base]
    assert len(sp._cut_repeated_film(doubled)) == 30
    assert sp._cut_repeated_film(base) == base
