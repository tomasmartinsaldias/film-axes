"""Metrics and person affinity of ml/eval (doc 7 §7.2)."""

import math

import numpy as np
import polars as pl
import pytest

from contracts.schemas import HistoryItem
from ml.eval.harness import ild, ndcg, relevant_rows, split_users, top_k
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


def test_familiarity_takes_max_per_role_shrunk_by_tau_and_averages_five_roles():
    from ml.engine.hybrid_scorer import FAMILIARITY_TAU, WEIGHTS, familiarity, score

    assert FAMILIARITY_TAU == 2.0
    assert WEIGHTS["w5"] == 0.10

    cat = make_catalog([vec()] * 4)
    cat.df = cat.df.with_columns(
        director_ids=pl.Series([["d1"], ["d1", "d2"], ["d1", "d2"], ["d3"]]),
        writer_ids=pl.Series([["w1"], [], ["w1"], []], dtype=pl.List(pl.String)),
    )
    cat.crew_roles = pl.DataFrame({
        "tconst": ["t0", "t1", "t2", "t0", "t2", "t0", "t1", "t2"],
        "person": ["c1", "c1", "c1", "e1", "e1", "m1", "m2", "m1"],
        "role": [
            "cinematographer", "cinematographer", "cinematographer",
            "editor", "editor",
            "composer", "composer", "composer",
        ],
    })
    person = user(vec(), seen=["t0", "t1"])
    # For t2: director max(2/4, 1/3)=0.5, writer 1/3, cinematographer 2/4=0.5, editor 1/3, composer 1/3
    expected_t2 = (0.5 + 1 / 3 + 0.5 + 1 / 3 + 1 / 3) / 5
    # For t3: nobody seen -> 0
    fam = familiarity(person, cat)
    assert fam[2] == pytest.approx(expected_t2)
    assert fam[3] == 0.0
    assert np.all((0.0 <= fam) & (fam <= 1.0))
    assert familiarity(user(vec()), cat) == pytest.approx(np.zeros(4))

    weights = {"w1": 0.0, "w2": 0.0, "w3": 0.0, "w4": 0.0, "w5": 0.10}
    assert score(person, cat, weights=weights) == pytest.approx(0.10 * fam)


def test_familiarity_without_crew_artifact_or_empty_roles():
    from ml.engine.hybrid_scorer import familiarity

    cat = make_catalog([vec()] * 3)
    cat.df = cat.df.with_columns(
        director_ids=pl.Series([["d1"], ["d1"], ["d2"]]),
        writer_ids=pl.Series([[], [], []], dtype=pl.List(pl.String)),
    )
    person = user(vec(), seen=["t0"])
    fam = familiarity(person, cat)
    # Only director has data (d1 seen=1 -> 1/3); writer + 3 crew roles are empty (0)
    assert fam == pytest.approx([1 / 3 / 5, 1 / 3 / 5, 0.0])
