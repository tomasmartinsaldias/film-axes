"""search_catalog wiring to the thematic engine: saga/studio filters, aliases, passages, degradation (synthetic, no data)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import scipy.sparse as sp

from backend import copilot_tools as ct
from ml.engine.catalog import Catalog

N = 6


def _cat() -> Catalog:
    tconsts = [f"tt{i}" for i in range(N)]
    df = pl.DataFrame({
        "tconst": tconsts, "title": [f"Film {i}" for i in range(N)], "year": [2000 + i for i in range(N)],
        "genres": [["Drama"]] * N, "director_names": [["D"]] * N, "average_rating": [7.0] * N,
        "num_votes": [1000 * (N - i) for i in range(N)], "original_language": ["en"] * N, "overview": ["x"] * N,
    }, schema_overrides={"average_rating": pl.Float32})
    cat = Catalog(df=df, M=np.zeros((N, 7), np.float32), idx={t: i for i, t in enumerate(tconsts)},
                  knn=sp.csr_matrix((N, N), dtype=np.float32), lookup=pl.DataFrame(), D=np.zeros((N, 384), np.float16))
    cat._agent_extras = pl.DataFrame({
        "tconst": tconsts, "collection": ["Star Wars Collection", None, "Star Wars Collection", None, None, None],
        "companies": [["Lucasfilm Ltd."], ["A24"], ["Lucasfilm Ltd.", "20th Century Fox"], [], ["a24"], []],
    })
    return cat


def _ids(res):
    return [f["tconst"] for f in res["films"]]


def test_collection_and_company_filters():
    cat = _cat()
    assert set(_ids(ct.search_catalog_tool(cat, collection="star wars"))) == {"tt0", "tt2"}
    assert set(_ids(ct.search_catalog_tool(cat, company="A24"))) == {"tt1", "tt4"}
    assert _ids(ct.search_catalog_tool(cat, collection="star wars", company="fox")) == ["tt2"]
    assert ct.search_catalog_tool(cat, collection="nope")["count"] == 0


def _stub_search(monkeypatch, calls):
    monkeypatch.setattr(ct, "_thematic_index", lambda cat: SimpleNamespace(genome_real=np.ones(100, bool)))
    monkeypatch.setattr(ct, "tag_info", lambda ix, t: {"kind": "reception" if t == "oscar" else "theme"})

    def fake(cat, ix, **kw):
        calls.append(kw)
        rows = [int(i) for i in kw["candidates"]][: kw["limit"]]
        return {"channels_used": ["themes"], "unknown_tags": ["glbt"], "results": [
            {"tconst": f"tt{i}", "score": 1.0, "channel_ranks": {},
             "evidence": {"matched_tags": [{"tag": "oscar", "z": 2.0, "real": True}], "seed_links": []}} for i in rows]}

    monkeypatch.setattr(ct, "thematic_search", fake)


def test_theme_query_alias_candidates_and_passages_top3_only(monkeypatch):
    calls, asked = [], []
    _stub_search(monkeypatch, calls)
    monkeypatch.setattr(ct, "top_passages", lambda tc, qs, k=2: asked.append((tc, qs)) or [{"text": "p", "score": 0.5}])
    res = ct.search_catalog_tool(_cat(), theme_query="a man loops time", collection="star wars", limit=5)
    assert calls[0]["plot_text"] == "a man loops time"
    assert sorted(calls[0]["candidates"].tolist()) == [0, 2]  # deterministic filters first
    assert res["unknown_tags"] == ["glbt"] and res["channels_used"] == ["themes"]
    assert res["films"][0]["evidence"]["matched_tags"][0]["kind"] == "reception"

    calls.clear(); asked.clear()
    res = ct.search_catalog_tool(_cat(), plot_description="x", tags=["oscar"], limit=6)
    assert [bool(f["passages"]) for f in res["films"]] == [True] * 3 + [False] * 3
    assert asked[0][1] == ["x", "a story about oscar"]


def test_passages_failure_is_empty(monkeypatch):
    _stub_search(monkeypatch, [])
    monkeypatch.setattr(ct, "top_passages", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no subs")))
    res = ct.search_catalog_tool(_cat(), tags=["oscar"], limit=2)
    assert all(f["passages"] == [] for f in res["films"])


def test_passages_threshold_and_dedup(monkeypatch):
    found = [{"text": "same", "score": 0.6}, {"text": "same", "score": 0.5}, {"text": "weak", "score": 0.3},
             {"text": "other", "score": 0.47}]
    monkeypatch.setattr(ct, "top_passages", lambda *a, **k: found)
    assert [p["text"] for p in ct._passages("tt0", ["q"])] == ["same", "other"]
    monkeypatch.setattr(ct, "top_passages", lambda *a, **k: [{"text": "weak", "score": 0.3}])
    assert ct._passages("tt0", ["q"]) == []


def test_ignored_thematic_params_are_reported(monkeypatch):
    res = ct.search_catalog_tool(_cat(), tags=["oscar"], sort_by="popularity")
    assert "ignored" in res["note"] and res["count"] > 0
    monkeypatch.setattr(ct, "_thematic_index", lambda cat: None)
    assert "index unavailable" in ct.search_catalog_tool(_cat(), tone="dark")["note"]


def test_degrades_when_index_fails(monkeypatch):
    def boom(cat, d):
        raise RuntimeError("bad artifact")

    monkeypatch.setattr(ct, "build_thematic_index", boom)
    cat = _cat()
    cat.data_dir = "somewhere"
    res = ct.execute_copilot_tool(cat, "search_catalog", {"tags": ["paranoia"], "limit": 3})
    assert _ids(res) == ["tt0", "tt1", "tt2"]  # metadata path: by votes
    assert ct._thematic_index(cat) is None  # failure is cached, not retried


def test_declaration_has_new_params():
    props = ct.gemini_tool_declarations()[0]["functionDeclarations"][0]["parameters"]["properties"]
    for k in ("collection", "company", "plot_description", "tags", "exclude_tags", "tone", "seed_titles", "allow_obscure"):
        assert k in props


def test_thematic_path_marks_watchlist_without_reordering(monkeypatch):
    _stub_search(monkeypatch, [])
    monkeypatch.setattr(ct, "top_passages", lambda *a, **k: [])
    plain = ct.search_catalog_tool(_cat(), tags=["oscar"], limit=4)
    res = ct.search_catalog_tool(_cat(), tags=["oscar"], limit=4, watchlist_tconsts=["tt2"])
    assert _ids(res) == _ids(plain)
    compact = ct.compact_tool_result("search_catalog", res)
    assert [f["tconst"] for f in compact["films"] if f.get("in_watchlist")] == ["tt2"]
