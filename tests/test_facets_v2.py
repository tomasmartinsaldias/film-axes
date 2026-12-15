"""Tests for second-round faceted profiles, K-pop and AN-suma (issue #63, D-128)."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from contracts.schemas import HistoryItem
from ml.engine.hybrid_scorer import collaborative, score
from ml.eval.facets import FIXED_WEIGHTS
from ml.eval.facets_v2 import (
    _prepare_base_from_signals,
    _score_from_prepared,
    an_suma_anchors,
    evaluate_v2,
    f_cupos_top_k,
    fit_facets_v2,
    impute_knn_signal,
    kpop_signal,
    passes_bar_ansuma,
    quota_allocation,
    rescale_affinity,
    select_winner_v2,
)
from ml.eval.harness import EvalUser, build_vectors
from tests.test_ranking import make_catalog, set_knn, user, vec


def _item(tconst: str, rating: float | None, day: date | None = None, liked: bool = False) -> HistoryItem:
    return HistoryItem(tconst=tconst, rating=rating, watched_date=day, review=None, liked=liked, logged_date=day)


def test_rescale_affinity_matches_mean_and_std_on_candidates():
    rng = np.random.default_rng(11)
    raw = rng.uniform(-1.0, 1.0, 60)
    ref = rng.normal(0.02, 0.04, 60)
    candidates = np.zeros(60, dtype=bool)
    candidates[10:50] = True

    scaled = rescale_affinity(raw, ref, candidates)
    assert np.all((scaled >= -1.0) & (scaled <= 1.0))
    assert float(scaled[candidates].mean()) == pytest.approx(float(ref[candidates].mean()), abs=1e-10)
    assert float(scaled[candidates].std()) == pytest.approx(float(ref[candidates].std()), abs=1e-10)


def test_imputar_gives_no_extra_axis_weight_and_matches_mover_against_engine():
    cat = make_catalog(
        [[0.5] * 7, [0.2] * 7, [-0.1] * 7, [0.3] * 7],
        movie_id=[1, 2, 3, None],
        imdb_z=[0.5, -0.5, 0.0, 0.2],
    )
    cat.svd[0, 0] = 1.0
    cat.svd[1, 0] = 0.8
    cat.svd[2, 0] = 0.4
    uvec = user([0.4] * 7, anchors=["t0"], seen=["t0"])
    candidates = np.array([False, True, True, True])
    eu = EvalUser(user_id=1, items=[], ratings=(np.array([0]), np.array([4.0])), relevant=np.array([]), liked=np.array([]), vector=uvec, candidates=candidates)

    sig = collaborative(uvec, cat)
    assert sig is not None
    sig_imp = impute_knn_signal(sig, cat, candidates)
    # Median among candidates with history (t1=1.0, t2=0.5 after max-abs normalization) is 0.75
    assert sig_imp[3] == pytest.approx(0.75, abs=1e-6)

    br_imp, mw_imp = _prepare_base_from_signals([eu], cat, {1: sig}, lambda _: uvec, impute=True)
    aff_0 = np.zeros(4)
    aff_delta = np.ones(4) * 0.5
    s0 = _score_from_prepared(0.3, aff_0, br_imp[1], mw_imp[1], impute=True)
    s1 = _score_from_prepared(0.3, aff_delta, br_imp[1], mw_imp[1], impute=True)
    # Under imputar, every film (including movie_id=None at index 3) has axis weight exactly w1=0.3
    assert (s1 - s0) == pytest.approx(0.3 * 0.5)

    # Under mover, _score_from_prepared must match hybrid_scorer.score for both w1=0.0 and w1=0.3
    br_mov, mw_mov = _prepare_base_from_signals([eu], cat, {1: sig}, lambda _: uvec, impute=False)
    for w1 in (0.0, 0.3):
        fast = _score_from_prepared(w1, aff_delta, br_mov[1], mw_mov[1], impute=False)
        exact = score(uvec, cat, weights={"w1": w1, **FIXED_WEIGHTS}, affinity=aff_delta)
        assert fast == pytest.approx(exact, abs=1e-12)


def test_fit_facets_v2_normal_gives_k1_and_separated_groups_give_k2():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    normal_pts = rng.normal(0.0, 0.3, (40, 7))
    c_norm, cnt_norm = fit_facets_v2(normal_pts)
    assert c_norm.shape == (1, 7)
    assert cnt_norm.tolist() == [40]

    g1 = rng.normal(0.7, 0.05, (14, 7))
    g2 = rng.normal(-0.7, 0.05, (6, 7))
    c_sep, cnt_sep = fit_facets_v2(np.vstack([g1, g2]))
    assert c_sep.shape == (2, 7)
    assert cnt_sep.tolist() == [14, 6]


def test_f_cupos_returns_10_distinct_films_with_expected_quotas_and_interleave():
    cat = make_catalog([vec(0.1 * i) for i in range(25)], num_votes=[10_000] * 25)
    assert quota_allocation([50, 35, 15], 10) == [5, 4, 1]
    assert quota_allocation([90, 5, 5], 10) == [8, 1, 1]
    assert quota_allocation([50, 30, 20], 2) == [1, 1, 0]

    candidates = np.ones(25, dtype=bool)
    # Facet 0 prefers low indices (24..0 inverted), Facet 1 prefers high indices
    s0 = -np.arange(25, dtype=np.float64)
    s1 = np.arange(25, dtype=np.float64)
    picked = f_cupos_top_k(cat, [s0, s1], np.array([14, 6]), candidates, k=10)
    assert len(picked) == 10
    assert len(set(picked)) == 10
    # Largest facet (14 -> quota 7) starts at index 0, second facet (6 -> quota 3) at index 1
    assert picked[0] == 0
    assert picked[1] == 24


def test_kpop_alpha_zero_returns_original_signal():
    cat = make_catalog(
        [vec() for _ in range(4)],
        num_votes=[5_000, 10_000, 40_000, 100_000],
    )
    sig = np.array([0.2, -0.4, 0.6, 0.9], dtype=np.float64)
    assert kpop_signal(sig, cat, 0.0) == pytest.approx(sig)
    discounted = kpop_signal(sig, cat, 0.5)
    assert np.all((discounted >= -1.0) & (discounted <= 1.0))
    assert discounted[3] < sig[3]
    assert discounted[0] > sig[0]


def test_an_suma_contains_all_current_anchors_first_then_extra_by_z_desc():
    base = date(2024, 1, 1)
    ratings = [3.0, 4.0, 5.0] * 5
    items = [_item(f"t{i}", r, base + timedelta(days=i), liked=(i == 1)) for i, r in enumerate(ratings)]
    cat = make_catalog([vec()] * len(items))
    # Suppose current anchors are only ["t14", "t11"]
    uvec = user([0.1] * 7, anchors=["t14", "t11"])
    eu = EvalUser(user_id=1, items=items, ratings=(np.arange(len(items)), np.ones(len(items))), relevant=np.array([]), liked=np.array([]), vector=uvec)

    pool = an_suma_anchors(eu, cat)
    assert pool[:2] == ["t14", "t11"]
    assert set(["t14", "t11"]).issubset(pool)
    # Hearted film t1 and other 5-star films (z_local > 1.0) were added
    assert "t1" in pool
    assert "t2" in pool
    assert len(pool) == len(dict.fromkeys(pool))


def test_passes_bar_ansuma_and_simplicity_tiebreak():
    ref = {
        "ndcg10_highres": np.full(50, 0.05),
        "ndcg10_liked": np.full(50, 0.12),
        "novelty10": np.full(50, 0.02),
        "low_rated10": np.full(50, 0.05),
    }
    ok_an = {
        "ndcg10_highres": np.full(50, 0.048),  # -4% >= -10%
        "ndcg10_liked": np.full(50, 0.1205),   # ci_low >= -3% of 0.12
        "novelty10": np.full(50, 0.02),
        "low_rated10": np.full(50, 0.05),
    }
    v_an = passes_bar_ansuma(ok_an, ref)
    assert v_an["adopted"]

    # Too large highres drop (-12% < -10%) fails
    bad_hr = {**ok_an, "ndcg10_highres": np.full(50, 0.044)}
    assert not passes_bar_ansuma(bad_hr, ref)["adopted"]

    # Simplicity tiebreak: AN-suma < F-max when indistinguishable
    v_fmax = {"adopted": True}
    assert select_winner_v2({"A": ref, "AN-suma": ok_an, "F-max": ok_an}, {"AN-suma": v_an, "F-max": v_fmax}) == "AN-suma"


def test_smoke_evaluate_v2(tmp_path):
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    n = 30
    cat = make_catalog(
        rng.uniform(-1, 1, (n, 7)),
        movie_id=[i if i < 20 else None for i in range(n)],
        num_votes=[10_000] * n,
        imdb_z=rng.normal(0, 1, n).tolist(),
    )
    set_knn(cat, {(0, 1): 0.6, (2, 3): 0.5})
    pl.DataFrame({"user_id": [1, 2]}).write_parquet(tmp_path / "holdout_users.parquet")
    prof = [(uid, f"t{i}", float(1 + (i + uid) % 5), 1_700_000_000 + i * 86_400) for uid in (1, 2) for i in range(12)]
    fut = [(uid, f"t{12 + i}", 5.0 if i == 0 else 2.0, 1_705_000_000 + i * 86_400) for uid in (1, 2) for i in range(4)]
    schema = ["user_id", "tconst", "rating", "timestamp"]
    pl.DataFrame(prof, schema=schema, orient="row").write_parquet(tmp_path / "profile.parquet")
    pl.DataFrame(fut, schema=schema, orient="row").write_parquet(tmp_path / "future.parquet")

    report = evaluate_v2(cat, tmp_path)
    assert {"A", "F-max", "F-cupos", "K-pop", "AN-suma", "AN-suma + K-pop"}.issubset(report["variants"])
    assert "clusters_current_anchors_v2" in report["diagnostics"]
