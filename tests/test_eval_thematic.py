"""Tests for the thematic evaluation harness (stubbed search; no real data)."""

from types import SimpleNamespace

import numpy as np
import polars as pl

from ml.eval import eval_genome_imputation as gi
from ml.eval import eval_thematic as ev


def make_cat(n: int = 12):
    df = pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(n)],
        "year": list(range(2000, 2000 + n)),
        "num_votes": [1000 * (i + 1) for i in range(n)],
        "average_rating": [6.0 + 0.1 * i for i in range(n)],
        "genres": [["Drama"] if i % 2 else ["Comedy"] for i in range(n)],
        "director_names": [["Ann Lee"] if i < 3 else ["Bob"] for i in range(n)],
    })
    cast = {"tt0000001": (["Nicolas Cage"], None), "tt0000004": (["Nicolas Cage", "X"], None)}
    return SimpleNamespace(df=df, idx={t: i for i, t in enumerate(df["tconst"])}, cast_by_tconst=cast)


def stub_search(cat, ix, *, candidates=None, limit=10, **call):
    """Ranks candidate rows by descending index unless the call asks for seeds (then ascending)."""
    rows = np.arange(cat.df.height) if candidates is None else np.asarray(candidates)
    rows = np.sort(rows)
    rows = rows if call.get("seed_tconsts") else rows[::-1]
    used = [c for c, a in (("plot", "plot_text"), ("themes", "tags"), ("tone", "tone_text"),
                           ("audience", "seed_tconsts")) if call.get(a)]
    return {"channels_used": used, "results": [{"tconst": cat.df["tconst"][int(r)]} for r in rows[:limit]]}


def test_hits_and_mrr():
    ranked = ["a", "b", "c", "d"]
    assert ev.hits_at_k(ranked, {"b", "d", "z"}, 3) == 1
    assert ev.hits_at_k(ranked, {"b", "d"}) == 2
    assert ev.reciprocal_rank(ranked, {"c"}) == 1 / 3
    assert ev.reciprocal_rank(ranked, {"zz"}) == 0.0


def test_validate_queries_flags_problems():
    spec = {"queries": [
        {"id": "ok", "type": "literal", "blind": True, "kind": "search", "text_es": "x", "query_en": "x", "call": {"plot_text": "p"},
         "expected": [f"t{i}" for i in range(5)]},
        {"id": "bad", "type": "weird", "text_es": "x", "query_en": "x",
         "call": {"tags": ["nope"], "seed_tconsts": ["t0"]},
         "expected": ["t0", "missing"]},
    ]}
    problems = ev.validate_queries(spec, {f"t{i}" for i in range(5)}, {"yes"})
    text = " | ".join(problems)
    assert not any(p.startswith("ok:") for p in problems)
    assert "type must be" in text and "'nope'" in text and "missing is not in the catalog" in text
    assert "seed t0 is also expected" in text and "has 2 tconsts" in text


def test_shipped_yaml_is_wellformed():
    spec = ev.load_queries()
    assert spec["status"] in {"draft", "approved"}
    assert spec["status"] != "approved" or (spec["approved_by"] and spec["approved_on"])
    assert all(isinstance(q["blind"], bool) and q["kind"] in ev.QUERY_KINDS for q in spec["queries"])
    vocab = ev.curated_tags()
    for q in spec["queries"]:
        assert 5 <= len(q["expected"]) <= 10
        for t in (q["call"].get("tags") or []):
            assert t in vocab, (q["id"], t)


def test_filters(tmp_path):
    cat = make_cat()
    rows, why = ev.resolve_candidates(cat, tmp_path, {"director": "ann lee"})
    assert why is None and rows.tolist() == [0, 1, 2]
    rows, _ = ev.resolve_candidates(cat, tmp_path, {"actor": "nicolas cage", "year_min": 2003})
    assert rows.tolist() == [4]
    rows, why = ev.resolve_candidates(cat, tmp_path, {"collection": "Star Wars"})
    assert rows is None and "film_extras" in why
    assert ev.resolve_candidates(cat, tmp_path, None) == (None, None)
    cat.cast_by_tconst = {}
    assert "cast_top" in ev.resolve_candidates(cat, tmp_path, {"actor": "x"})[1]
    pl.DataFrame({"tconst": ["tt0000002", "tt0000003"], "collection": ["Star Wars", None],
                  "companies": [["Marvel Studios"], []]}).write_parquet(tmp_path / "film_extras.parquet")
    assert ev.resolve_candidates(cat, tmp_path, {"collection": "star wars"})[0].tolist() == [2]
    assert ev.resolve_candidates(cat, tmp_path, {"company": "Marvel Studios"})[0].tolist() == [2]


def test_evaluate_query_channels_placebo_and_skip(tmp_path):
    cat = make_cat()
    q = {"id": "q", "type": "thematic", "text_es": "x", "query_en": "x",
         "call": {"plot_text": "p", "tags": ["a", "b"]},
         "expected": ["tt0000011", "tt0000010", "tt0000000"]}
    scores = lambda c, text: np.linspace(0, 1, c.df.height)  # noqa: E731
    r = ev.evaluate_query(q, cat, None, tmp_path, stub_search, [f"t{i}" for i in range(20)], scores, reps=5)
    assert r["status"] == "ok" and set(r["channels"]) == {"plot", "themes"}
    assert r["combined"]["hits"] == 2 and r["combined"]["mrr"] == 1.0
    assert r["current_path"]["top10"][0] == "tt0000011"
    assert r["placebo"]["reps"] == 5 and r["placebo"]["hits"] == 2.0

    skipped = ev.evaluate_query({**q, "filters": {"collection": "Star Wars"}}, cat, None, tmp_path, stub_search,
                                [], scores)
    assert skipped["status"] == "skipped"


def test_seeds_are_not_hits(tmp_path):
    cat = make_cat()
    q = {"id": "s", "type": "thematic", "text_es": "x", "query_en": "x", "call": {"seed_tconsts": ["tt0000000"]},
         "expected": ["tt0000000", "tt0000001"]}
    r = ev.evaluate_query(q, cat, None, tmp_path, stub_search, [], None)
    assert r["n_expected"] == 1 and r["combined"]["top10"][0] == "tt0000001"
    assert r["combined"]["mrr"] == 1.0 and r["current_path"] is None and r["placebo"] is None


def test_markdown_renders():
    res = [{"id": "a", "type": "literal", "n_expected": 5, "status": "skipped", "reason": "r", "kind": "search",
            "blind": True},
           {"id": "b", "type": "filter_theme", "n_expected": 5, "status": "skipped", "reason": "r", "kind": "filter_check",
            "blind": True}]
    md = ev.render_markdown(res, "approved")
    assert "skipped: r" in md and md.count("## ") == 3
    parts = ev.split_results(res)
    assert [r["id"] for r in parts["blind"]] == ["a"] and [r["id"] for r in parts["filter_check"]] == ["b"]


def test_genome_reliability_and_retention():
    oof = np.array([0.46, 0.5, 0.6, 0.75, np.nan])
    s = gi.reliability_summary(oof)
    assert s["n"] == 4 and s["below"]["0.5"] == 1
    assert gi.suggest_threshold(np.array([0.7] * 95 + [0.4] * 5)) == 0.5
    ramp = gi.tag_reliability(oof)
    assert ramp[0] < 0.1 and ramp[3] == 1.0 and ramp.min() >= 0 and ramp.max() <= 1
    assert gi.retention(np.zeros((3, 2)), None, np.ones(3, bool), ["a", "b"], [["a"]])["available"] is False
    vals = np.arange(40, dtype=np.float32).reshape(20, 2)
    out = gi.retention(vals, vals.copy(), np.ones(20, bool), ["a", "b"], [["a", "b"]], k=5)
    assert out["available"] and out["mean_jaccard"] == 1.0


def test_zscore_by_group_separates_real_and_imputed():
    v = np.array([[0.0], [1.0], [10.0], [11.0]], dtype=np.float32)
    z = gi.zscore_by_group(v, np.array([True, True, False, False]))
    assert np.allclose(z[:, 0], [-1, 1, -1, 1])


def test_channel_off_aborts_and_placebo_for_plot_and_seed(tmp_path):
    import pytest
    cat = make_cat()

    def off(cat, ix, *, candidates=None, limit=10, **call):
        return {"channels_used": ["themes"], "results": []}
    q = {"id": "p", "type": "literal", "blind": True, "kind": "search", "text_es": "x", "query_en": "x",
         "call": {"plot_text": "a train"}, "expected": ["tt0000001"]}
    with pytest.raises(ev.ChannelOffError):
        ev.evaluate_query(q, cat, None, tmp_path, off, [], None)

    r = ev.evaluate_query(q, cat, None, tmp_path, stub_search, [], None, reps=3, other_plots=["a train", "b", "c"])
    assert r["placebo_kind"] == "plot_text of another query" and r["placebo"]["reps"] == 3
    qs = {**q, "call": {"seed_tconsts": ["tt0000000"]}}
    r = ev.evaluate_query(qs, cat, None, tmp_path, stub_search, [], None, reps=3,
                          seed_pool=["tt0000000", "tt0000005", "tt0000006"])
    assert r["placebo_kind"].startswith("random seed") and r["placebo"]["reps"] == 3
