from datetime import date

import numpy as np

from contracts.schemas import HistoryItem
from ml.eval import review_sentences as rs
from ml.offline.label_review_sentences import split_sentences


def _item(idx: int, rating: float | None, review: str | None, liked: bool = False) -> HistoryItem:
    return HistoryItem(tconst=f"tt{idx:07d}", rating=rating, watched_date=date(2025, 1, 1), review=review, liked=liked)


def test_split_sentences_splits_and_drops_short():
    text = (
        "<p>Ok.</p> La fotografía en blanco y negro sostiene la tensión del relato. "
        "Me encantó. The pacing builds an unbearable sense of dread across the final act."
    )
    sents = split_sentences(text)
    assert sents == [
        "La fotografía en blanco y negro sostiene la tensión del relato.",
        "The pacing builds an unbearable sense of dread across the final act.",
    ]


def test_filtered_history_preserves_non_loved_without_embedding(monkeypatch):
    loved_long = (
        "La puesta en escena construye un ritmo hipnótico desde el primer plano. "
        "Fui al cine con amigos y comimos pochoclo."
    )
    non_loved_long = (
        "Esta película tiene una fotografía aburrida, un ritmo muy lento y un guion completamente predecible de principio a fin."
    )
    loved_short = "Muy buena."
    non_loved_short = "Mala."

    # 8 items rated 5.0/liked + 4 items rated 2.0 -> 80th percentile = 5.0, so 2.0 is clearly not loved
    hist = [
        _item(1, 5.0, loved_long, liked=True),
        _item(2, 2.0, non_loved_long, liked=False),
        _item(3, 5.0, loved_short, liked=True),
        _item(4, 2.0, non_loved_short, liked=False),
    ] + [_item(10 + i, 5.0, None, liked=True) for i in range(6)]

    embedded_calls: list[list[str]] = []

    def fake_embed(texts: list[str]) -> np.ndarray:
        embedded_calls.append(list(texts))
        return np.zeros((len(texts), 4), dtype=np.float32)

    class DummyModel:
        def predict(self, X: np.ndarray) -> np.ndarray:
            assert len(X) == 2
            return np.array(["form", "other"])

    monkeypatch.setattr(rs, "embed", fake_embed)
    out = rs.filtered_history(hist, DummyModel())

    assert len(embedded_calls) == 1
    assert embedded_calls[0] == [
        "La puesta en escena construye un ritmo hipnótico desde el primer plano.",
        "Fui al cine con amigos y comimos pochoclo.",
    ]
    assert out[0].review == "La puesta en escena construye un ritmo hipnótico desde el primer plano."
    assert out[1].review == non_loved_long
    assert out[2].review is None
    assert out[3].review is None


def test_step1_passes_thresholds():
    assert rs.step1_passes({"f1_binary": 0.70, "f1_keep_all": 0.65}) is True
    assert rs.step1_passes({"f1_binary": 0.699, "f1_keep_all": 0.50}) is False
    assert rs.step1_passes({"f1_binary": 0.803, "f1_keep_all": 0.768}) is False
    assert rs.step1_passes({"f1_binary": 0.818, "f1_keep_all": 0.768}) is True


def test_filtered_history_with_minilm_tfidf(monkeypatch):
    from scipy.sparse import csr_matrix

    from ml.engine import review_words as rw

    loved_long = (
        "El conflicto moral sostiene toda la tensión dramática del tercer acto. "
        "Un personaje entra en una habitación vacía al final."
    )
    non_loved_long = (
        "Esta película tiene una fotografía aburrida, un ritmo muy lento y un guion completamente predecible de principio a fin."
    )
    hist = [
        _item(1, 5.0, loved_long, liked=True),
        _item(2, 2.0, non_loved_long, liked=False),
    ] + [_item(10 + i, 5.0, None, liked=True) for i in range(6)]

    def fake_embed(texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), 4), dtype=np.float32)

    class DummyTfidf:
        def transform(self, texts: list[str]):
            return csr_matrix(np.ones((len(texts), 2), dtype=np.float32))

    class DummyClf:
        def predict(self, X) -> np.ndarray:
            assert X.shape == (2, 6)
            return np.array(["themes", "plot"])

    monkeypatch.setattr(rs, "embed", fake_embed)
    out = rs.filtered_history(hist, rs._MiniLmTfidf(DummyTfidf(), DummyClf()))
    assert out[0].review == "El conflicto moral sostiene toda la tensión dramática del tercer acto."
    assert out[1].review == non_loved_long


def test_background_without_author_excludes_raw_fingerprint():
    from ml.engine import review_words as rw

    hist = [_item(1, 5.0, "Una reseña larga sobre el sentido oculto de la puesta en escena y la memoria.")]
    fp = rw.reviews_fingerprint(h.review for h in hist)
    bg = rw.ReviewBackground(sources={fp: {"lang": {"es": {"memoria": 3}}}, "other_fp": {"lang": {"es": {"cine": 5}}}})
    out_bg = rs.background_without_author(bg, hist)
    assert fp not in out_bg.sources
    assert "other_fp" in out_bg.sources


def test_sample_sentences_incremental_preserves_existing():
    from ml.offline.label_review_sentences import sample_sentences

    s0 = "La puesta en escena construye un clima opresivo desde el inicio."
    s1 = "Los planos largos dejan respirar cada silencio de la casa."
    s2 = "El montaje final cierra con precisión todas las líneas abiertas."
    hist = [_item(1, 5.0, f"{s0} {s1} {s2}", liked=True)]
    existing_rows = [{"author": "a1", "tconst": "tt0000001", "context": "", "sentence": s0, "id": 10}]
    new_rows = sample_sentences([("a1", hist)], per_author=2, existing_rows=existing_rows)
    assert len(new_rows) == 1
    assert new_rows[0]["sentence"] != s0
    assert new_rows[0]["id"] == 11
