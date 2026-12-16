from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from contracts.schemas import HistoryItem
from ml.engine import review_words as rw
from ml.eval import review_bridge as rb
from ml.eval.review_bridge import (
    background_without_critic,
    bridge_scores,
    build_loo_corpus,
    evaluate_review_bridge,
    mean_percentile,
    passes_d160,
)


def _item(tconst: str, review: str | None) -> HistoryItem:
    return HistoryItem(tconst=tconst, rating=4.0, watched_date=date(2024, 1, 1), review=review)


def test_mean_percentile_top_bottom_and_ties() -> None:
    scores = np.array([10.0, 20.0, 30.0, 40.0])
    mask = np.array([True, True, True, True])
    n = 4
    assert mean_percentile(scores, mask, [3]) == pytest.approx(1.0 - 0.5 / n)
    assert mean_percentile(scores, mask, [0]) == pytest.approx(0.5 / n)

    all_tied = np.array([5.0, 5.0, 5.0, 5.0])
    assert mean_percentile(all_tied, mask, [0, 2]) == pytest.approx(0.5)

    partial_ties = np.array([1.0, 2.0, 2.0, 4.0])
    # For index 1 (value 2.0): 1 strictly less (0.25) + 2 equal (0.5 * 0.5 = 0.25) -> 0.5
    assert mean_percentile(partial_ties, mask, [1]) == pytest.approx(0.5)

    assert np.isnan(mean_percentile(scores, mask, []))
    assert np.isnan(mean_percentile(scores, np.zeros(4, dtype=bool), [0]))


def test_build_loo_corpus_excludes_target_and_folds() -> None:
    histories = {
        "target": [_item("tt0001", "masterpiece hauntingly"), _item("tt0002", "luminous")],
        "other1": [_item("tt0001", "Hauntingly brilliant!"), _item("tt0003", "   ")],
        "other2": [_item("tt0001", "brilliant pacing"), _item("tt0004", "unmatched film")],
    }
    valid = {"tt0001", "tt0002", "tt0003"}
    corpus = build_loo_corpus(histories, "target", valid)

    assert set(corpus.keys()) == {"tt0001"}
    assert "tt0002" not in corpus  # only target reviewed tt0002
    assert "tt0003" not in corpus  # whitespace-only review
    assert "tt0004" not in corpus  # not in valid_tconsts

    expected = [
        rw.fold(w, "en")
        for rev in ("Hauntingly brilliant!", "brilliant pacing")
        for w in rw.tokenize(rev)
    ]
    assert corpus["tt0001"] == expected
    assert "haunt" in corpus["tt0001"] or "haunting" in corpus["tt0001"]
    assert rw.fold("hauntingly", "en") in corpus["tt0001"]


def test_passes_d160_boundary() -> None:
    # 3/4 positive and mean >= 0 -> True
    assert passes_d160(
        {
            "c1": {"delta_covered": 0.01},
            "c2": {"delta_covered": 0.02},
            "c3": {"delta_covered": 0.01},
            "c4": {"delta_covered": -0.04},
        }
    )
    # 2/4 positive and positive mean -> False
    assert not passes_d160(
        {
            "c1": {"delta_covered": 0.10},
            "c2": {"delta_covered": 0.10},
            "c3": {"delta_covered": -0.01},
            "c4": {"delta_covered": -0.01},
        }
    )
    # 3/4 positive and negative mean -> False
    assert not passes_d160(
        {
            "c1": {"delta_covered": 0.001},
            "c2": {"delta_covered": 0.001},
            "c3": {"delta_covered": 0.001},
            "c4": {"delta_covered": -0.05},
        }
    )


def test_bridge_scores_cosine_and_no_double_tokenize() -> None:
    pytest.importorskip("sklearn")

    idx = {"tt1": 0, "tt2": 1, "tt3": 2, "tt4": 3}
    loo_corpus = {
        "tt1": ["slow", "vivid", "raw"],
        "tt2": ["chaotic", "loud", "action"],
        "tt3": ["slow", "quiet"],
        # tt4 intentionally uncovered
    }
    query_words = ["slowly", "vivid", "raw"]
    scores, has_other, n_words, n_in_vocab = bridge_scores(query_words, loo_corpus, idx)

    assert n_words == 3
    assert n_in_vocab == 3  # "raw" (<4 chars) kept without re-tokenizing, "slowly" folded once to "slow"
    assert list(has_other) == [True, True, True, False]
    assert scores[0] > scores[2] > scores[1]
    assert scores[1] == pytest.approx(0.0)
    assert scores[3] == pytest.approx(0.0)


def test_background_without_critic_subtracts_without_mutating() -> None:
    bg = rw.ReviewBackground(
        sources={
            "critics": {"lang": {"en": {"luminous": 3, "vivid": 1, "shared": 2}}},
            "other": {"lang": {"en": {"luminous": 5}}},
        }
    )
    hist = [
        _item("tt1", "luminous luminous vivid"),
        _item("tt2", "luminous unknown"),
        _item("tt3", None),
        _item("tt4", "   "),
    ]

    cleaned = background_without_critic(bg, hist)

    # Original bg is untouched
    assert bg.sources["critics"]["lang"]["en"] == {"luminous": 3, "vivid": 1, "shared": 2}
    assert bg.sources["other"]["lang"]["en"] == {"luminous": 5}

    # Cleaned bg subtracts doc-frequencies (1 per review), removes zeros, never goes negative
    assert cleaned.sources["critics"]["lang"]["en"] == {"luminous": 1, "shared": 2}
    assert "vivid" not in cleaned.sources["critics"]["lang"]["en"]
    assert "unknown" not in cleaned.sources["critics"]["lang"]["en"]
    assert cleaned.sources["other"]["lang"]["en"] == {"luminous": 5}


def test_evaluate_review_bridge_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sklearn")

    # Minimal 2-critic synthetic setup in tmp_path
    for slug in ("critic_a", "critic_b"):
        cdir = tmp_path / slug
        cdir.mkdir()
        (cdir / "favorites.csv").write_text("tconst\ntt0003\n", encoding="utf-8")
        (cdir / "letterboxd.zip").write_bytes(b"")

    histories_by_zip = {
        str(tmp_path / "critic_a" / "letterboxd.zip"): [
            _item("tt0001", "hauntingly luminous masterpiece"),
            _item("tt0002", "vividly raw cinema"),
        ],
        str(tmp_path / "critic_b" / "letterboxd.zip"): [
            _item("tt0003", "hauntingly luminous"),
            _item("tt0004", "loud action"),
        ],
    }

    monkeypatch.setattr(rb, "_zip_critic", lambda pdir: pdir / "letterboxd.zip")
    monkeypatch.setattr(rb, "parse_letterboxd_zip", lambda p, cat: (histories_by_zip[str(p)], None, None))
    monkeypatch.setattr(
        rb,
        "user_from_history",
        lambda hist, *_: SimpleNamespace(seen=[h.tconst for h in hist]),
    )
    monkeypatch.setattr(rb, "score", lambda user, cat: np.linspace(0.1, 0.4, len(cat.df)))

    df = pl.DataFrame(
        {
            "tconst": ["tt0001", "tt0002", "tt0003", "tt0004"],
            "num_votes": [10000, 10000, 10000, 10000],
        }
    )
    cat = SimpleNamespace(
        df=df,
        idx={"tt0001": 0, "tt0002": 1, "tt0003": 2, "tt0004": 3},
    )
    bg = rw.ReviewBackground(
        sources={"critics": {"lang": {"en": {"hauntingly": 2, "luminous": 2, "loud": 1}}}}
    )

    out = evaluate_review_bridge(cat, bg, critics_dir=tmp_path)

    assert "passes_d160" in out
    assert out["passes_d160"] is False  # only 2 critics, < 3 required
    assert set(out["critics"].keys()) == {"critic_a", "critic_b"}
    assert "mean_delta_covered" in out
    assert "n_improved" in out
    for metrics in out["critics"].values():
        assert "delta_covered" in metrics
        assert "pct_motor_covered" in metrics
        assert "pct_combined_covered" in metrics
