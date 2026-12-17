"""Tests for the automatic channel evaluation (synthetic data, no real artifacts)."""

import numpy as np

from ml.eval import eval_auto_channels as ev


def test_mentions_any_full_name_and_surname_whole_words():
    names = ev.person_names(["Nicolas Cage", "Jo Li"])
    assert ev.mentions_any("Cage is wild here", names)
    assert ev.mentions_any("with Nicolas Cage", names)
    assert not ev.mentions_any("a cage of birds is not his name", ["Nicolas Cage"])  # full name only
    assert not ev.mentions_any("lily", names)  # "Li" is too short for a surname match
    assert ev.mentions_any("Amélie returns", ["Amelie"])  # accents folded
    assert not ev.mentions_any("whereabouts", ["her"])  # whole words only


def test_is_descriptive():
    assert ev.is_descriptive("A widower travels across Spain to scatter his wife's ashes, great views")
    assert not ev.is_descriptive("A great, brilliant masterpiece")


def test_rank_matrix_ignores_invalid():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    v = np.array([[True, True, True, False]])
    assert ev.rank_matrix(s, v).tolist() == [[3, 1, 2, 0]]


def test_rrf_weights_and_zero_rank():
    ranks = {"a": np.array([[1, 2, 0]]), "b": np.array([[2, 1, 1]])}
    s = ev.rrf_scores(ranks, {"a": 1.0, "b": 0.0})
    assert s[0, 0] > s[0, 1] > 0 and s[0, 2] == 0  # b ignored, rank 0 contributes nothing
    s2 = ev.rrf_scores(ranks, {"a": 0.0, "b": 1.0})
    assert s2[0, 1] > s2[0, 0]
    assert ev.rrf_scores(ranks, {"a": 0.0, "b": 0.0}).sum() == 0


def test_target_ranks_ties_and_no_score():
    sc = np.array([[0.5, 0.5, 0.9, 0.0], [0.0, 0.0, 0.0, 0.0]])
    r = ev.target_ranks(sc, np.array([0, 3]))
    assert r[0] == 2.5 and np.isinf(r[1])


def test_known_item_metrics():
    m = ev.known_item_metrics(np.array([1.0, 5.0, 60.0, np.inf]))
    assert m["hit@1"] == 0.25 and m["hit@10"] == 0.5 and m["hit@50"] == 0.5
    assert abs(m["mrr"] - (1 + 0.2 + 1 / 60) / 4) < 1e-9


def test_set_metrics_perfect_and_empty():
    m = 40
    truth = [np.arange(30)]
    perfect = (np.arange(m, 0, -1, dtype=float))[None, :]
    r = ev.set_metrics(perfect, np.ones((1, m), bool), truth)
    assert r["p@10"] == 1.0 and abs(r["ndcg@30"] - 1.0) < 1e-9 and r["mrr"] == 1.0
    r0 = ev.set_metrics(np.zeros((1, m)), np.ones((1, m), bool), truth)
    assert r0["p@10"] == 0.0 and r0["mrr"] == 0.0


def test_weight_grid_size_and_pick():
    g = ev.weight_grid()
    assert len(g) == 26 and all(sum(w.values()) > 0 for w in g)
    rows = [
        {"label": "a", "eval1": {"mrr": 0.5}, "eval2": {"ndcg@30": 0.10}},
        {"label": "b", "eval1": {"mrr": 0.4}, "eval2": {"ndcg@30": 0.20}},
    ]
    assert ev.pick_recommended(rows, best_single_ndcg=0.2)["label"] == "b"
    assert ev.pick_recommended(rows, best_single_ndcg=0.1)["label"] == "a"
    assert ev.pick_recommended(rows, best_single_ndcg=0.5) is None


def test_sample_reviews_filters_one_per_film():
    import polars as pl
    from types import SimpleNamespace

    n = 4
    df = pl.DataFrame({"tconst": [f"tt{i}" for i in range(n)], "title": ["Vertigo", "Up", "Zed", "Alpha"],
                       "director_names": [["Alfred Hitchcock"], ["Alfred Hitchcock"], [], []]})
    cat = SimpleNamespace(df=df, idx={t: i for i, t in enumerate(df["tconst"])}, cast_by_tconst={})
    body = "a retired detective is hired to follow a woman and slowly falls into an obsession that unravels his sanity " * 1
    reviews = pl.DataFrame({
        "tconst": ["tt0", "tt0", "tt1", "tt2", "tt3", "tt9"],
        "review_content": [body, body + " again", "Hitchcock " + body, body, "too short", body],
    })
    rows, stats = ev.sample_reviews(cat, reviews, {"tt0", "tt1", "tt2", "tt3"}, np.random.default_rng(1), n=10)
    got = sorted(r["tconst"] for r in rows)
    assert got == ["tt0", "tt2"]
    assert stats["names"] >= 1 and stats["bad_length"] >= 1 and stats["not_in_pool"] == 1
