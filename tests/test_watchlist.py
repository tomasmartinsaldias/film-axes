"""Tests for watchlist control evaluation (issue #63, step 3)."""

import io
import zipfile

import numpy as np
import pytest

from ml.eval.watchlist import evaluate_watchlists, watchlist_metrics
from tests.test_ranking import make_catalog, vec


def _make_zip(history_rows: list[tuple[str, int, float]], watchlist_rows: list[tuple[str, int]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        ratings = "Date,Name,Year,Letterboxd URI,Rating\n" + "".join(
            f"2024-01-0{i % 9 + 1},{name},{year},,{rating}\n" for i, (name, year, rating) in enumerate(history_rows)
        )
        wl = "Date,Name,Year,Letterboxd URI\n" + "".join(
            f"2024-02-01,{name},{year},\n" for name, year in watchlist_rows
        )
        zf.writestr("ratings.csv", ratings)
        zf.writestr("watchlist.csv", wl)
    return buf.getvalue()


def test_watchlist_metrics_counts_hits_and_long_tail():
    cat = make_catalog([vec(0.5)] * 120, num_votes=[10_000 + i * 100 for i in range(120)])
    candidates = np.ones(120, dtype=bool)
    # Give high scores to low-vote films 0..4 (in watchlist)
    scores = np.zeros(120, dtype=np.float64)
    scores[:5] = 10.0
    wl_rows = {0, 1, 2}
    median_rec = float(np.median(cat.df["num_votes"].to_numpy()))
    metrics = watchlist_metrics(cat, scores, candidates, wl_rows, median_rec)
    assert metrics["hits_12"] == 3
    assert metrics["hits_100"] == 3
    assert metrics["hits_100_long_tail"] == 3


def test_evaluate_watchlists_anonymizes_and_filters_by_min_watchlist(tmp_path):
    import polars as pl

    n = 30
    cat = make_catalog(
        np.random.default_rng(0).uniform(-1, 1, (n, 7)),
        year=[2000 + i for i in range(n)],
        num_votes=[10_000 + i * 500 for i in range(n)],
        imdb_z=np.linspace(-1, 1, n).tolist(),
    )
    cat.lookup = pl.DataFrame({
        "title_norm": [f"film {i}" for i in range(n)],
        "year": [2000 + i for i in range(n)],
        "tconst": [f"t{i}" for i in range(n)],
        "source": ["primary"] * n,
    })

    hist = [(f"Film {i}", 2000 + i, 2.0 + (i % 4)) for i in range(12)]
    wl_big = [(f"Film {i}", 2000 + i) for i in range(12, 22)]
    wl_small = [(f"Film {i}", 2000 + i) for i in range(12, 15)]

    (tmp_path / "letterboxd-secretuser-1.zip").write_bytes(_make_zip(hist, wl_big))
    (tmp_path / "letterboxd-otheruser-2.zip").write_bytes(_make_zip(hist, wl_small))

    report = evaluate_watchlists(cat, tmp_path, min_watchlist=5)
    assert report["n_exports_total"] == 2
    assert report["n_exports_evaluated"] == 1
    assert list(report["exports"]) == ["export_1"]
    assert report["exports"]["export_1"]["n_watchlist_candidates"] == 10
    assert set(report["summary"]) == {"A", "A_w1_0.3", "popularity"}
    serialized = str(report)
    assert "secretuser" not in serialized and "otheruser" not in serialized
    assert set(report["exports"]["export_1"]["models"]) == {"A", "A_w1_0.3", "popularity"}
