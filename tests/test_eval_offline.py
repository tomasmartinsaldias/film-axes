"""Metrics and person affinity of ml/eval (doc 7 §7.2)."""

import math

import numpy as np
import polars as pl
import pytest

from contracts.schemas import HistoryItem
from ml.eval.harness import ild, ndcg, relevant_rows, split_users, top_k
from ml.eval.person import PersonAffinity
from tests.test_ranking import make_catalog, user, vec


def test_split_is_disjoint_and_reproducible():
    tuning, report = split_users(list(range(2000)))
    assert len(tuning) == 500 and len(report) == 1500
    assert not set(tuning) & set(report)
    assert split_users(list(reversed(range(2000)))) == (tuning, report)


def test_ndcg_and_ild():
    assert ndcg([3, 1, 2], np.array([3])) == 1
    assert ndcg([1, 3], np.array([3])) == pytest.approx(1 / math.log2(3))
    assert math.isnan(ndcg([1], np.array([], dtype=int)))
    assert ild(np.array([vec(), vec(1.0), vec(-1.0)], dtype=np.float32), [0, 1, 2]) == pytest.approx(4 / 3)


def test_top_k_matches_the_apps_first_lane():
    from ml.engine.hybrid_scorer import score
    from ml.engine.reranker_explainer import rank_candidates

    cat = make_catalog(np.random.default_rng(0).uniform(-1, 1, (60, 7)))
    person = user(vec(0.8, -0.5), seen=["t0"])
    candidates = np.arange(60) != 0
    picked = [cat.df["tconst"][i] for i in top_k(cat, score(person, cat), candidates)]
    assert picked == [c.film.tconst for c in rank_candidates(person, cat).optimal]


def test_relevance_uses_the_residual_against_imdb():
    cat = make_catalog([vec()] * 4, average_rating=[8.0, 6.0, 8.0, 6.0])
    item = lambda t, rating: HistoryItem(tconst=t, rating=rating, watched_date=None, review=None)
    rows = relevant_rows([item("t0", 2.0), item("t1", 3.0)], [item("t2", 2.0), item("t3", 5.0)], cat)
    assert rows.tolist() == [3]


def test_person_affinity_is_a_shrunk_lift_over_the_users_own_rate():
    base = make_catalog([vec()] * 5)
    base.df = base.df.with_columns(
        director_ids=pl.Series([["a"], ["a"], ["b"], ["a"], ["b"]]),
        writer_ids=pl.Series([["w"], [], ["w"], [], []], dtype=pl.List(pl.String)),
    )
    affinity = PersonAffinity(base)
    person = user(vec(), anchors=["t0", "t1"], seen=["t0", "t1", "t2"])
    signal = affinity.signal(person, ("director",), tau=2.0)
    # a: 2 anchors of 2 seen; b: 0 of 1; the user's rate is 2/3
    a, b = (2 - 2 * 2 / 3) / 4, (0 - 2 / 3) / 3
    assert signal == pytest.approx([a, a, b, a, b])
    assert affinity.signal(user(vec()), ("director", "writer"), tau=2.0) == pytest.approx(np.zeros(5))


def test_engine_person_term_matches_the_experiment():
    from ml.engine.hybrid_scorer import PERSON_TAU, person_affinity, score

    cat = make_catalog([vec()] * 4)
    cat.df = cat.df.with_columns(
        director_ids=pl.Series([["a"], ["a", "b"], ["b"], ["a"]]),
        writer_ids=pl.Series([["w"], ["w"], ["x"], ["w"]]),
    )
    person = user(vec(), anchors=["t0"], seen=["t0", "t2"])
    expected = PersonAffinity(cat).signal(person, ("director", "writer"), PERSON_TAU)
    assert person_affinity(person, cat) == pytest.approx(expected)
    weights = {"w1": 0.0, "w2": 0.0, "w3": 0.0, "w4": 0.0, "w5": 2.0}
    assert score(person, cat, weights=weights) == pytest.approx(2 * expected)
