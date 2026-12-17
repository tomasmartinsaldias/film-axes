"""Keywords as a ranking signal, narrow-filter notes and find_tags examples (synthetic)."""

from __future__ import annotations

import json

import numpy as np

from backend import copilot_tools as ct
from ml.engine import keyword_bridge as kb
from ml.engine import thematic as th
from tests.test_keyword_bridge import N, _cat, _ix, _no_encoder


def _setup(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    monkeypatch.setattr(ct, "_thematic_index", lambda c: ix)
    monkeypatch.setattr(ct, "_plots", lambda c: {})
    monkeypatch.setattr(ct, "top_passages", lambda tc, qs, k=2: [])
    return cat, ix


def test_keyword_scores_count_or_and_idf_tiebreak():
    kx = kb.keyword_index(_cat())
    s = kb.keyword_scores(kx, N, ["mirror", "doppelganger", "unique", "nothing here"])
    assert s[0] > 2 and 1.0 < s[30] < 1.1  # 0-11: two keywords; 30: one
    assert s[38] > 1.0 and s[5] > s[30] and s[20] == 0.0  # 38 has the rarest keyword only


def test_keywords_are_a_channel_not_a_filter_with_thematic_input(monkeypatch):
    cat, ix = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["doppelganger", "does not exist"], tags=["heist"], limit=15)
    assert res["count"] > 0 and "keywords" in res["channels_used"]  # an unknown keyword removes nothing
    res = th.thematic_search(cat, ix, tags=["mistaken identity"], keywords=["doppelganger"], limit=40)
    assert "keywords" in res["channels_used"] and res["results"][0]["channel_ranks"]["keywords"] is not None
    only = th.thematic_search(cat, ix, keywords=["doppelganger", "mirror"], limit=40)
    assert only["channels_used"] == ["keywords"] and len(only["results"]) == 13


def test_keywords_alone_filter_with_or(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["mirror", "unique"], limit=15)
    assert {f["tconst"] for f in res["films"]} == {f"tt{i}" for i in range(12)} | {"tt38"}  # any one is enough


def test_narrow_and_empty_filter_notes(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["mirror"], year_min=1990)
    assert "only 12 films" not in res.get("note", "")  # 12 >= 10: no warning
    res = ct.search_catalog_tool(cat, keywords=["unique"], year_min=1990)
    assert "only 1 films match the filters (year, keywords)" in res["note"] and "relaxing keywords" in res["note"]
    res = ct.search_catalog_tool(cat, keywords=["unique"], year_min=2030)
    assert res["count"] == 0 and "year filter leaves none" in res["note"]


def test_find_tags_examples_tags_and_keywords(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    res = th.find_tags(cat, ix, ["doppelganger", "heist"])
    kw = res[0]["keywords"][0]
    assert len(kw["examples"]) == 3 and all(e.startswith("F") and e.endswith("(2000)") for e in kw["examples"])
    heist = res[1]["candidates"][0]
    assert heist["tag"] == "heist" and 1 <= len(heist["examples"]) <= 3
    assert all(int(e[1:].split(" ")[0]) < 30 for e in heist["examples"])  # real-genome films only
    bridged = [c for c in res[0]["candidates"] if c["match"] == "tmdb"]
    assert bridged and all(c["examples"] for c in bridged)


def test_compact_payload_keeps_three_examples_and_stays_small(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    full = {"concepts": th.find_tags(cat, ix, ["doppelganger", "heist", "loneliness"])}
    full["concepts"][0]["candidates"][0]["examples"] = ["A (1)", "B (2)", "C (3)", "D (4)"]
    compact = ct.compact_tool_result("find_tags", full)
    assert all(len(t["examples"]) <= 3 for c in compact["concepts"] for t in c["candidates"])
    assert all(len(k["examples"]) <= 3 for c in compact["concepts"] for k in c.get("keywords", []))
    assert len(json.dumps(compact)) < 3000
    props = ct.gemini_tool_declarations()[0]["functionDeclarations"][0]["parameters"]["properties"]
    assert "rank" in props["keywords"]["description"] and "filter" in props["keywords"]["description"]


def test_text_match_needs_whole_words_and_plural_insensitive():
    assert th._text_match("journey", "journalism", {}) == 0.0
    assert th._text_match("existential", "existentialism", {}) > 0
    assert th._text_match("superhero", "superheroes", {}) > 0
    assert th._text_match("art", "party", {}) == 0.0
    assert th._text_match("games", "video game", {}) > 0
    assert th._text_match("time", "time travel", {}) == 0.6


def test_keyword_filter_matches_whole_words(monkeypatch):
    cat, _ = _setup(monkeypatch)
    assert ct.search_catalog_tool(cat, keywords=["mirr"])["count"] == 0  # no substring hits
    assert ct.search_catalog_tool(cat, keywords=["mirrors"])["count"] > 0  # stemmed: plural finds the singular
    assert ct.search_catalog_tool(cat, keywords=["art"])["count"] == 0  # "art" is not "party"/"article"
    assert ct.search_catalog_tool(cat, keywords=["mirror"])["count"] > 0


def test_keywords_ignored_with_thematic_params_are_reported(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["mirror"], tags=["heist"], sort_by="rating")
    assert "keywords only rank" in res["note"]
    monkeypatch.setattr(ct, "_thematic_index", lambda c: None)
    res = ct.search_catalog_tool(cat, keywords=["mirror"], tags=["heist"])
    assert "index unavailable" in res["note"] and "keywords only rank" in res["note"]
    monkeypatch.setattr(ct, "resolve_titles", lambda titles, c: [])  # unresolved seeds are not thematic input: keywords filter
    res = ct.search_catalog_tool(cat, keywords=["mirror"], seed_titles=["Nonexistent Film"], limit=15)
    assert res["count"] == 12 and res["unresolved_seeds"]


def test_narrow_note_lists_only_applied_filters(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["unique"], genres=[" "])
    assert "(keywords)" in res["note"] and "genres" not in res["note"]


def test_find_tags_payload_five_concepts_is_small(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    full = {"concepts": th.find_tags(cat, ix, ["doppelganger", "heist", "loneliness", "mistaken identity", "mirror"])}
    compact = ct.compact_tool_result("find_tags", full)
    assert len(json.dumps(compact)) < 4000
    assert all(len(c["candidates"]) <= 5 and len(c.get("keywords", [])) <= 2 for c in compact["concepts"])
    assert all("(" not in e for c in compact["concepts"] for t in c["candidates"] for e in t["examples"])


def _readings_fixture():
    import polars as pl
    import scipy.sparse as sp

    from ml.engine.catalog import Catalog

    n = 200
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=n), rng.normal(size=n)  # two independent latent meanings
    tags = ("gold ring", "gold coin", "gold bar", "gold rush", "gold fever", "gold digger", "silver cup", "silver plate", "silver spoon")
    lat = [a, a, a, b, b, b, a, a, a]
    g = np.stack([x + rng.normal(0, 0.3, n) for x in lat], axis=1).astype(np.float16)
    df = pl.DataFrame({
        "tconst": [f"tt{i}" for i in range(n)], "title": [f"F{i}" for i in range(n)], "year": [2000] * n, "genres": [["Drama"]] * n,
        "director_names": [["D"]] * n, "average_rating": [7.0] * n, "num_votes": list(range(1000, 1000 + n)),
        "original_title": [f"F{i}" for i in range(n)], "original_language": ["en"] * n, "overview": ["o"] * n,
    }, schema_overrides={"average_rating": pl.Float32})
    cat = Catalog(df=df, M=np.zeros((n, 7), np.float32), idx={f"tt{i}": i for i in range(n)},
                  knn=__import__("scipy.sparse", fromlist=["x"]).csr_matrix((n, n), dtype=np.float32), lookup=pl.DataFrame(), D=np.zeros((n, 384), np.float16))
    cat.cast_by_tconst, cat.data_dir = {}, None
    ix = th.ThematicIndex(
        tags=tags, G=g, genome_real=np.ones(n, bool), tag_reliability=np.ones(len(tags), np.float32),
        P=np.zeros((n, 384), np.float32), P_mean=np.zeros(384, np.float32), plot_source="doc_minilm", R=None, R_mean=None,
        has_review=np.zeros(n, bool), S=np.zeros((n, 64), np.float32), has_svd=np.zeros(n, bool),
        reliable_on_imputed=np.ones(len(tags), bool), n_real=np.full(len(tags), 50, np.int32),
        tag_kinds=("theme",) * len(tags), aliases={th._norm_tag(t): t for t in tags},
    )
    return cat, ix


def test_readings_split_unrelated_tag_groups_and_leave_univocal_concepts_alone(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _readings_fixture()
    gold, silver = th.find_tags(cat, ix, ["gold", "silver"])
    assert len(gold["readings"]) == 2
    assert {frozenset(r["tags"]) for r in gold["readings"]} == {
        frozenset({"gold ring", "gold coin", "gold bar"}), frozenset({"gold rush", "gold fever", "gold digger"})}
    assert all(len(r["examples"]) == 3 for r in gold["readings"])
    assert "readings" not in silver  # one meaning: output unchanged
    compact = ct.compact_tool_result("find_tags", {"concepts": [gold, silver]})
    assert "readings" in compact["concepts"][0] and len(json.dumps(compact)) < 4000


def test_find_tags_fuses_sources_by_rank_so_none_hides_the_others():
    pool = th._rrf_merge([(th.FIND_SRC_W["text"], [{"tag": f"t{i}"} for i in range(5)]), (th.FIND_SRC_W["tmdb"], [{"tag": f"m{i}"} for i in range(5)]),
                          (th.FIND_SRC_W["embedding"], [{"tag": f"e{i}"} for i in range(5)])])
    tags = [x["tag"] for x in pool]
    assert tags[:2] == ["t0", "e0"] and tags.index("m0") > tags.index("e1")  # text and embedding interleave; the bridge comes after


def test_readings_on_real_artifacts_ambiguous_vs_univocal():
    import os
    from pathlib import Path

    import pytest

    d = Path(os.getenv("DATA_DIR", "data/artifacts"))
    if not (d / "genome_full.npz").exists() and not any(d.glob("genome*")):
        pytest.skip("no real artifacts")
    from ml.engine.catalog import load_catalog

    cat = load_catalog(d)
    ix = ct._thematic_index(cat)
    if ix is None:
        pytest.skip("no thematic index")
    res = {r["concept"]: r for r in th.find_tags(cat, ix, ["identity", "war"])}
    assert len(res["identity"].get("readings", [])) >= 2 and "readings" not in res["war"]


def test_stems_thread_safe():
    """Concurrent tool calls share the stemmer cache: a shared snowball instance raised IndexError."""
    import random
    import string
    import threading

    from ml.engine.keyword_bridge import _stem

    rng = random.Random(0)
    words = ["".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 12))) for _ in range(20000)]
    errors: list[Exception] = []

    def run():
        for w in words:
            try:
                _stem(w)
            except Exception as e:  # noqa: BLE001
                errors.append(e)
                return

    _stem.cache_clear()
    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_single_tag_reading_needs_a_non_embedding_source():
    cat, ix = _readings_fixture()
    mk = lambda tag, m: {"tag": tag, "kind": "theme", "match": m}
    pool = [mk("gold ring", "text"), mk("gold rush", "embedding"), mk("gold coin", "text"), mk("gold bar", "text")]
    assert tag_readings_names(cat, ix, pool) is None  # the lone embedding-only group is not a reading
    pool[1] = mk("gold rush", "tmdb")
    assert tag_readings_names(cat, ix, pool) is not None


def tag_readings_names(cat, ix, pool):
    r = th.tag_readings(cat, ix, pool)
    return None if r is None else [x["tags"] for x in r]


def test_opinion_tags_are_receptions_and_studio_tags_need_exclusive_films():
    cat, ix = _readings_fixture()
    rating = np.linspace(1, 9, 200)
    import polars as pl
    cat.df = cat.df.with_columns(pl.Series("average_rating", rating).cast(pl.Float32))
    G = np.stack([-rating + np.random.default_rng(0).normal(0, 0.5, 200), np.random.default_rng(1).normal(size=200)], axis=1)
    assert list(th._quality_negative(cat, G, np.ones(200, bool))) == [True, False]
    rows = np.arange(10)
    only = ix.G.copy()
    only[:, 0] = -1.0
    only[rows, 0] = 3.0  # the tag marks exactly those films
    ix.G = only
    assert th._marks_group(ix, 0, rows, 5)
    assert not th._marks_group(ix, 0, np.arange(10, 20), 5)  # other films mark it as much: an ordinary word, not a studio
    assert not th._marks_group(ix, 0, rows[:3], 5)  # too few films to trust


def test_tag_embedding_text_adds_the_tmdb_keywords_with_most_lift(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    texts = th._tag_texts(cat, ix)
    assert texts[0].startswith("mistaken identity: ") and "Doppelg" in texts[0]
    assert texts[1] == "heist"  # no keyword enriched: name only
    assert list(ix.tags)[0] == "mistaken identity"  # the displayed name is untouched


def test_illusion_keeps_semantic_candidates_on_real_artifacts():
    import os
    from pathlib import Path

    import pytest

    d = Path(os.getenv("DATA_DIR", "data/artifacts"))
    if not any(d.glob("genome*")):
        pytest.skip("no real artifacts")
    from ml.engine.catalog import load_catalog

    cat = load_catalog(d)
    ix = ct._thematic_index(cat)
    if ix is None:
        pytest.skip("no thematic index")
    res = th.find_tags(cat, ix, ["illusion", "time travel"])
    assert len(res[0]["candidates"]) >= 3
    assert "waste of time" not in [c["tag"] for c in res[1]["candidates"]]
