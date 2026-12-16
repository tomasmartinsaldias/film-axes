from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ml.engine.catalog import load_catalog
from ml.engine.cold_start_bayes import (
    DRAW_MARGIN,
    MAX_DUELS,
    MIN_DUELS,
    NOISE_STD,
    _posterior,
    cold_start_init,
    cold_start_next,
    cold_start_update,
)

MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"


@pytest.fixture(scope="module")
def cat():
    return load_catalog(MOCKS_DIR)


def difference(cat, pair_id):
    row = cat.bank.row(by_predicate=pl.col("pair_id") == pair_id, named=True)
    return cat.M[cat.idx[row["tconst_a"]]] - cat.M[cat.idx[row["tconst_b"]]]


@pytest.mark.parametrize("draw", [False, True])
@pytest.mark.parametrize("shift", [-0.4, 0.5])
def test_update_matches_sampled_posterior(draw, shift):
    rng = np.random.default_rng(1)
    mu = np.array([shift, 0.1, -0.2])
    root = np.array([[0.6, 0, 0], [0.2, 0.5, 0], [-0.1, 0.1, 0.4]])
    sigma, d = root @ root.T, np.array([1.2, -0.3, 0.4])
    u = mu + rng.standard_normal((2_000_000, 3)) @ root.T
    preference = u @ d + NOISE_STD * rng.standard_normal(len(u))
    kept = u[np.abs(preference) < DRAW_MARGIN] if draw else u[preference > DRAW_MARGIN]

    new_mu, new_sigma = _posterior(mu, sigma, d, draw)
    assert new_mu == pytest.approx(kept.mean(axis=0), abs=5e-3)
    assert new_sigma == pytest.approx(np.cov(kept.T), abs=5e-3)


@pytest.mark.parametrize("draw", [False, True])
@pytest.mark.parametrize("mean", [-40.0, 40.0])
def test_very_surprising_answers_stay_finite(draw, mean):
    mu, sigma = _posterior(np.full(7, mean), np.eye(7) * 0.1, np.ones(7), draw)
    assert np.isfinite(mu).all() and np.isfinite(sigma).all()
    assert np.linalg.eigvalsh(sigma).min() > 0


def test_b_mirrors_a_and_draws_move_towards_indifference(cat):
    start = cold_start_init(cat)
    pair = cold_start_next(start, cat)
    a, b = (cold_start_update(start, pair, c, [], cat) for c in "ab")
    assert np.array(a.mu) == pytest.approx(-np.array(b.mu))

    d = difference(cat, pair)
    both = cold_start_update(a, cold_start_next(a, cat), "both", [], cat)
    second = difference(cat, both.asked[-1])
    assert abs(second @ np.array(both.mu)) <= abs(second @ np.array(a.mu)) + 1e-9
    assert np.trace(both.sigma) < np.trace(a.sigma) < np.trace(start.sigma)
    assert d @ np.array(a.mu) > 0


def test_next_pair_has_the_most_uncertainty_and_skips_are_free(cat):
    state = cold_start_init(cat)
    first = cold_start_next(state, cat)
    variances = {p: difference(cat, p) @ cat.sigma0 @ difference(cat, p) for p in cat.bank["pair_id"]}
    assert variances[first] == pytest.approx(max(variances.values()))

    skipped = cold_start_update(state, first, "skip", ["tt1"], cat)
    assert skipped.mu == state.mu and skipped.sigma == state.sigma and skipped.asked == []
    assert skipped.seen == ["tt1"] and cold_start_next(skipped, cat) != first


def test_stops_early_only_after_the_minimum(cat):
    state = cold_start_init(cat)
    state.sigma = (np.eye(7) * 1e-3).tolist()
    assert cold_start_next(state, cat) is not None
    state.asked = [f"x{i}" for i in range(MIN_DUELS)]
    assert cold_start_next(state, cat) is None
    state.sigma = cat.sigma0.tolist()
    assert cold_start_next(state, cat) is not None
    state.asked = [f"x{i}" for i in range(MAX_DUELS)]
    assert cold_start_next(state, cat) is None
    # Explicit refinement past MAX_DUELS ignores early trace stop and continues up to max_duels=20
    state.sigma = (np.eye(7) * 1e-3).tolist()
    assert cold_start_next(state, cat, max_duels=20) is not None
    state.asked = [f"x{i}" for i in range(20)]
    assert cold_start_next(state, cat, max_duels=20) is None


def test_ends_when_no_pairs_are_left(cat):
    state = cold_start_init(cat)
    state.skipped = cat.bank["pair_id"].to_list()
    assert cold_start_next(state, cat) is None


def test_first_seven_duels_cover_all_seven_axes(cat):
    state = cold_start_init(cat)
    axis_of = dict(cat.bank.select("pair_id", "target_axis").iter_rows())
    seen_axes = []
    for _ in range(7):
        pair_id = cold_start_next(state, cat)
        assert pair_id is not None
        seen_axes.append(axis_of[pair_id])
        state = cold_start_update(state, pair_id, "a", [], cat)
    assert len(set(seen_axes)) == 7


def test_build_bank_prefers_high_votes_and_falls_back_on_small_catalogs():
    from contracts.schemas import AXES
    from ml.offline.build_cold_start_bank import MIN_RATING, MIN_VOTES_PREFERRED, build_bank

    # Build a synthetic catalog with both preferred (>=300k, >=6.8) and fallback (150k, 6.2) pairs.
    rows = []
    idx = 0
    for k, axis in enumerate(AXES):
        # Preferred pair on this axis
        for sign, rating in ((0.9, 7.5), (-0.9, 7.5)):
            m = [0.0] * 7
            m[k] = sign
            rows.append({
                "tconst": f"tt_pref_{idx}",
                "poster_path": "/p.jpg",
                "num_votes": MIN_VOTES_PREFERRED + 50_000,
                "average_rating": MIN_RATING + 0.5,
                "director_ids": [f"nm_pref_{idx}"],
                **{f"ax_{a}": m[i] for i, a in enumerate(AXES)},
            })
            idx += 1
        # Fallback pair only (150k votes, 6.2 rating) on this axis
        for sign in (0.9, -0.9):
            m = [0.0] * 7
            m[k] = sign
            rows.append({
                "tconst": f"tt_fb_{idx}",
                "poster_path": "/p.jpg",
                "num_votes": 150_000,
                "average_rating": 6.2,
                "director_ids": [f"nm_fb_{idx}"],
                **{f"ax_{a}": m[i] for i, a in enumerate(AXES)},
            })
            idx += 1
    df = pl.DataFrame(rows)
    bank_one = build_bank(df, pairs_per_axis=1)
    assert bank_one.height == 7
    assert all(t.startswith("tt_pref_") for t in bank_one["tconst_a"].to_list() + bank_one["tconst_b"].to_list())

    bank_two = build_bank(df, pairs_per_axis=2)
    assert bank_two.height == 14  # falls back cleanly to fill the second pair per axis
