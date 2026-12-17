from datetime import date, timedelta
from itertools import combinations

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.viewer_evidence.cut import _cost, _cumsums, cut_fact, detect_cut, pelt

N_CATALOG = 2400
START = date(2015, 1, 1)


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    path = tmp_path_factory.mktemp("catalog")
    rng = np.random.default_rng(123)
    pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(N_CATALOG)],
        "year": rng.integers(1950, 2021, N_CATALOG).astype(np.int16),
        "average_rating": [7.0] * N_CATALOG,
        "num_votes": rng.integers(100, 2_000_000, N_CATALOG),
        **{f"ax_{axis}": np.zeros(N_CATALOG, dtype=np.float32) for axis in AXES},
    }).write_parquet(path / "catalog_7axes.parquet")
    return load_catalog(path)


def make_history(cat, rng, n, *, cut=None, year_drop=0, rating_shift=0.0, review_shift=False, stop_logging=False):
    """Films drawn without replacement; after `cut`, the release year drops and ratings shift."""
    years = cat.df["year"].to_numpy()
    pool = rng.permutation(N_CATALOG)
    chosen = []
    for i in range(n):
        late = cut is not None and i >= cut
        mask = (years <= 1990) if (late and year_drop) else ((years >= 2000) if (cut is not None and year_drop) else np.ones(N_CATALOG, bool))
        j = next(j for j in pool if mask[j] and j not in chosen)
        chosen.append(int(j))
    items = []
    for i, j in enumerate(chosen):
        late = cut is not None and i >= cut
        rating = float(np.clip(np.round((3.2 + (rating_shift if late else 0) + rng.normal(0, 0.8)) * 2) / 2, 0.5, 5))
        review = "x" * int(rng.integers(20, 400)) if (review_shift and late) or (not review_shift and rng.random() < 0.3) else None
        if stop_logging and late:  # stops rating and writing; taste unchanged
            rating, review = None, None
        items.append(HistoryItem(f"tt{j:07d}", rating, START + timedelta(days=i), review, rewatch=bool(rng.random() < 0.1)))
    return items


# ----------------------------------------------------------------------------- PELT


def brute_force(X, penalty, m):
    n = len(X)
    S, Q = _cumsums(X)
    best = (np.inf, [])
    for r in range(0, n // m):
        for cuts in combinations(range(m, n - m + 1), r):
            b = [0, *cuts, n]
            if any(b[i + 1] - b[i] < m for i in range(len(b) - 1)):
                continue
            total = sum(float(_cost(S, Q, b[i], b[i + 1])) + penalty for i in range(len(b) - 1))
            if total < best[0] - 1e-9:
                best = (total, list(cuts))
    return best[1]


@pytest.mark.parametrize("seed", range(8))
def test_pelt_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 36
    X = rng.normal(size=(n, 2))
    X[rng.integers(8, 28):] += rng.normal(0, 1.5, size=2)  # a planted shift so the optimum is non-trivial
    for penalty in (4.0, 12.0):
        assert pelt(X, penalty, 5) == brute_force(X, penalty, 5)


# ----------------------------------------------------------------------------- detector


def test_planted_cut_is_accepted_at_the_right_film(cat):
    history = make_history(cat, np.random.default_rng(1), 300, cut=150, year_drop=1, rating_shift=0.7)
    result = detect_cut(history, cat)
    assert result.accepted and result.reason == "accepted"
    assert abs(result.cut_index - 150) <= 10
    assert result.cut_date == START + timedelta(days=result.cut_index)
    cand = [c for c in result.candidates if c["accepted"] and c["type"] == "taste"][-1]
    assert {"release_year", "rating"} <= set(cand["indicators_agreeing"])
    assert cand["before"]["release_year"] > cand["after"]["release_year"] + 15


def test_no_cut_series_are_rarely_accepted(cat):
    accepted = sum(
        detect_cut(make_history(cat, np.random.default_rng(100 + s), 300), cat).accepted for s in range(20)
    )
    print(f"false acceptances: {accepted}/20")
    assert accepted <= 2


def test_cut_in_one_indicator_is_rejected_for_lack_of_agreement(cat):
    history = make_history(cat, np.random.default_rng(3), 300, cut=150, review_shift=True)
    result = detect_cut(history, cat)
    assert not result.accepted and result.reason == "no_agreement"
    assert result.candidates and all(len(c["indicators_agreeing"]) < 2 for c in result.candidates)


def test_short_series_has_no_cut(cat):
    result = detect_cut(make_history(cat, np.random.default_rng(4), 79), cat)
    assert (result.accepted, result.reason, result.cut_index) == (False, "too_short", None)


def test_undated_and_unknown_films_are_ignored(cat):
    history = make_history(cat, np.random.default_rng(5), 300, cut=150, year_drop=1, rating_shift=0.7)
    noisy = [*history, HistoryItem("tt9999999", 3.0, date(2020, 1, 1), None), HistoryItem(history[0].tconst, 3.0, None, None)]
    a, b = detect_cut(history, cat), detect_cut(noisy, cat)
    assert b.n_films == 300 and a.cut_index == b.cut_index


def test_films_with_only_logged_date_are_ignored(cat):
    history = make_history(cat, np.random.default_rng(6), 90)
    only_logged = [HistoryItem(h.tconst, h.rating, None, h.review, logged_date=h.watched_date) for h in history]
    assert detect_cut(only_logged, cat).n_films == 0
    assert detect_cut([*history[:80], *only_logged[80:]], cat).n_films == 80


def test_deterministic_with_seed(cat):
    history = make_history(cat, np.random.default_rng(7), 300, cut=150, year_drop=1, rating_shift=0.7)
    a, b = detect_cut(history, cat, seed=5), detect_cut(history, cat, seed=5)
    assert a.candidates == b.candidates


def test_cut_fact_validates_and_respects_bounds(cat):
    history = make_history(cat, np.random.default_rng(1), 300, cut=150, year_drop=1, rating_shift=0.7)
    for h in history[148:152]:
        h.review = "y" * 600
    result = detect_cut(history, cat)
    fact = cut_fact(result, history)
    assert fact.id == "E2.cut" and fact.kind == "cut" and fact.n == 300
    assert fact.values["accepted"] is True and fact.values["cut_date"] == result.cut_date.isoformat()
    assert len(fact.films) == 10 and all(len(f.quote or "") <= 280 for f in fact.films)
    assert "mean release year" in fact.values["candidates"][0]["changes"]["release_year"]
    empty = cut_fact(detect_cut(history[:50], cat), history[:50])
    assert empty.values["reason"] == "too_short" and empty.films == []


@pytest.mark.parametrize("seed", [41, 105, 110, 117, 3, 7])
def test_pelt_equals_brute_force_with_varying_min_size(seed):
    # regression: pruning a candidate is only valid from t + min_size on (these seeds broke the naive rule)
    rng = np.random.default_rng(1000 + seed)
    m = int(rng.integers(3, 7))
    n = int(rng.integers(3 * m, min(6 * m, 30) + 1))
    X = rng.normal(size=(n, int(rng.integers(1, 4))))
    for _ in range(rng.integers(0, 3)):
        X[rng.integers(0, n):] += rng.normal(0, 1.5, size=X.shape[1])
    for penalty in (0.5, 3.0, 10.0):
        assert pelt(X, penalty, m) == brute_force(X, penalty, m)


def test_stopping_to_rate_and_write_is_a_habit_cut_that_does_not_move_the_stage(cat):
    history = make_history(cat, np.random.default_rng(5), 300, cut=150, stop_logging=True)
    result = detect_cut(history, cat)
    assert not result.accepted and result.reason == "habit_only" and result.cut_index is None
    habit = [c for c in result.candidates if c["accepted"]]
    assert habit and all(c["type"] == "habit" for c in habit)
    assert {"rated", "review_length"} <= set(habit[-1]["indicators_agreeing"])
    fact = cut_fact(result, history)
    assert fact.values["habit_cuts"] and fact.values["candidates"][0]["type"] == "habit"


def test_planted_taste_cut_is_typed_taste(cat):
    result = detect_cut(make_history(cat, np.random.default_rng(1), 300, cut=150, year_drop=1, rating_shift=0.7), cat)
    assert [c for c in result.candidates if c["accepted"]][-1]["type"] == "taste"


def test_block_placebo_is_not_fooled_by_autocorrelated_noise():
    from ml.engine.viewer_evidence.cut import _placebo_p
    rejections = 0
    for s in range(40):
        rng = np.random.default_rng(500 + s)
        e = rng.normal(size=(300, 2))
        X = np.zeros_like(e)
        for t in range(1, 300):  # AR(1), phi = 0.5: runs, no change point
            X[t] = 0.5 * X[t - 1] + e[t]
        S = np.cumsum(X, axis=0)
        gains = [((S[k - 1] ** 2).sum() / k + ((S[-1] - S[k - 1]) ** 2).sum() / (300 - k)) for k in range(40, 261)]
        k = 40 + int(np.argmax(gains))  # best split, as PELT would propose
        rejections += _placebo_p(X, k, 40, 200, rng) < 0.05
    assert rejections <= 10  # a film-level permutation rejects most of these
