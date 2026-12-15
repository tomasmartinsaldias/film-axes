"""Tests for faceted user profiles and own-rating anchors (issue #63)."""

from datetime import date, timedelta

import numpy as np
import pytest

from contracts.schemas import HistoryItem
from ml.engine.hybrid_scorer import score
from ml.eval.facets import (
    center_similarity,
    facet_affinity,
    fit_facets,
    local_rating_z,
    own_rating_anchors,
    passes_bar,
    select_winner,
)
from tests.test_ranking import make_catalog, set_knn, user, vec


def _item(tconst: str, rating: float | None, day: date | None = None, liked: bool = False) -> HistoryItem:
    return HistoryItem(tconst=tconst, rating=rating, watched_date=day, review=None, liked=liked, logged_date=day)


def test_facet_affinity_bounds():
    rng = np.random.default_rng(7)
    M = rng.uniform(-1, 1, (50, 7)).astype(np.float32)
    pos = rng.uniform(-1, 1, (3, 7))
    neg = rng.uniform(-1, 1, (2, 7))
    for sigma in (0.5, 1.0):
        aff_pos = center_similarity(M, pos, sigma)
        assert aff_pos.shape == (50,)
        assert np.all((aff_pos >= -1.0) & (aff_pos <= 1.0))
        for lam in (0.5, 1.0):
            aff_e = facet_affinity(M, pos, sigma, neg, lam)
            assert np.all((aff_e >= -1.0) & (aff_e <= 1.0))
    # Empty negative centers leaves positive affinity untouched
    assert np.array_equal(
        facet_affinity(M, pos, 0.5, np.empty((0, 7)), 1.0),
        center_similarity(M, pos, 0.5),
    )


def test_fit_facets_fewer_than_10_returns_k1():
    rng = np.random.default_rng(1)
    pts = np.vstack([rng.normal(-0.8, 0.05, (4, 7)), rng.normal(0.8, 0.05, (5, 7))])
    centers = fit_facets(pts)
    assert centers.shape == (1, 7)
    assert centers[0] == pytest.approx(pts.mean(axis=0))


def test_fit_facets_inseparable_anchors_return_k1():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(42)
    # Dense unimodal cloud in 7D has silhouette < 0.15
    pts = rng.normal(0.0, 0.05, (100, 7))
    centers = fit_facets(pts)
    assert centers.shape == (1, 7)


def test_fit_facets_two_well_separated_groups_return_k2_deterministically():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(123)
    g1 = rng.normal(0.7, 0.05, (10, 7))
    g2 = rng.normal(-0.7, 0.05, (10, 7))
    pts = np.vstack([g1, g2])

    c1 = fit_facets(pts)
    c2 = fit_facets(pts)
    assert c1.shape == (2, 7)
    assert np.allclose(c1, c2)
    # One center near +0.7 and one near -0.7
    sorted_c = c1[np.argsort(c1[:, 0])]
    assert sorted_c[0] == pytest.approx(g2.mean(axis=0), abs=0.05)
    assert sorted_c[1] == pytest.approx(g1.mean(axis=0), abs=0.05)


def test_z_local_keeps_5_star_positive_in_mean_4_history():
    base = date(2024, 1, 1)
    # History with mean 4.0 (mixed 3.0, 4.0, 5.0 -> 8.0 mean on 10-pt scale)
    ratings = [3.0, 4.0, 5.0] * 10
    items = [_item(f"t{i}", r, base + timedelta(days=i)) for i, r in enumerate(ratings)]
    z = local_rating_z(items)
    five_star_idx = [i for i, r in enumerate(ratings) if r == 5.0]
    three_star_idx = [i for i, r in enumerate(ratings) if r == 3.0]
    assert np.all(z[five_star_idx] > 0.5)
    assert np.all(z[three_star_idx] < -0.5)

    # Even if a 5-star film has high IMDb (9.3), own_rating_anchors still picks it without subtracting IMDb
    cat = make_catalog([vec()] * len(items), average_rating=[9.3 if r == 5.0 else 6.0 for r in ratings])
    pos, neg = own_rating_anchors(items, cat, vec())
    assert set(pos) == {f"t{i}" for i in five_star_idx}
    assert set(neg) == {f"t{i}" for i in three_star_idx}


def test_z_local_tie_handling_and_unrated():
    base = date(2024, 1, 1)
    # 50 items rated 3.0 on day 0, plus 1 item rated 5.0 on day 10 and 1 unrated item
    items = [_item(f"t{i}", 3.0, base) for i in range(50)]
    items.append(_item("t50", 5.0, base + timedelta(days=10)))
    items.append(_item("t51", None, base + timedelta(days=10)))
    z = local_rating_z(items)
    assert z[51] == 0.0
    assert z[50] > 0.5


def test_own_rating_anchors_completes_up_to_min_anchors():
    base = date(2024, 1, 1)
    cat = make_catalog([vec(0.1 * i) for i in range(5)])
    # Flat 4.0 ratings -> z_local == 0 for all -> falls back to liked + closest to u
    items = [_item(f"t{i}", 4.0, base + timedelta(days=i), liked=(i == 4)) for i in range(5)]
    pos, neg = own_rating_anchors(items, cat, vec(0.0))
    assert len(pos) == 3
    assert pos[0] == "t4"  # hearted film comes first in fallback
    assert neg == []


def test_hybrid_score_optional_affinity_preserves_rest():
    cat = make_catalog([[1.0] * 7, [1.0] * 7], movie_id=[1, 2], imdb_z=[1.0, -1.0])
    set_knn(cat, {(1, 0): 0.5})
    u = user([0.2] * 7, anchors=["t1"])
    custom_aff = np.array([0.9, -0.4], dtype=np.float64)
    w = {"w1": 0.8, "w2": 0.4, "w3": 0.12, "w4": 0.0, "w5": 0.0}
    s_custom = score(u, cat, weights=w, affinity=custom_aff)
    s_default = score(u, cat, weights=w)
    # Difference must equal w1 * (custom_aff - axis_affinity)
    expected_diff = 0.8 * (custom_aff - np.array([0.2, 0.2]))
    assert (s_custom - s_default) == pytest.approx(expected_diff, abs=1e-6)


def test_d126_verdict_and_simplicity_tiebreak():
    ref = {
        "ndcg10_highres": np.full(50, 0.10),
        "ndcg10_liked": np.full(50, 0.10),
        "novelty10": np.full(50, 0.20),
        "low_rated10": np.full(50, 0.05),
    }
    rng = np.random.default_rng(0)
    # C and D both pass with identical tiny difference; C wins by simplicity (C < D)
    c_run = {
        "ndcg10_highres": 0.12 + rng.normal(0, 0.005, 50),
        "ndcg10_liked": 0.105 + rng.normal(0, 0.005, 50),
        "novelty10": np.full(50, 0.20),
        "low_rated10": np.full(50, 0.05),
    }
    d_run = {k: v.copy() for k, v in c_run.items()}
    d_run["ndcg10_highres"] = d_run["ndcg10_highres"] + rng.normal(0.0001, 0.01, 50)

    v_c = passes_bar(c_run, ref)
    v_d = passes_bar(d_run, ref)
    assert v_c["adopted"] and v_d["adopted"]
    winner = select_winner({"A": ref, "C": c_run, "D": d_run}, {"C": v_c, "D": v_d})
    assert winner == "C"
