"""find_tags and film_dossier (synthetic: no artifacts, no encoder, no subtitles)."""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from backend import copilot_tools as ct
from ml.engine import thematic as th
from ml.engine.catalog import Catalog

TAGS = ("time loop", "time travel", "robots", "c.s. lewis", "glbt", "loneliness")
N = 4


def _cat() -> Catalog:
    tconsts = [f"tt{i}" for i in range(N)]
    df = pl.DataFrame({
        "tconst": tconsts, "title": ["Loop", "Loop", "Robot", "Imputed"], "year": [2000, 1990, 2010, 2020],
        "genres": [["Drama"]] * N, "director_names": [["D"]] * N, "average_rating": [7.0] * N,
        "num_votes": [5000, 100, 3000, 2000], "original_title": ["Loop", "Loop", "Robot", "Imputed"], "original_language": ["en"] * N, "overview": ["short overview"] * N,
    }, schema_overrides={"average_rating": pl.Float32})
    cat = Catalog(df=df, M=np.zeros((N, 7), np.float32), idx={t: i for i, t in enumerate(tconsts)},
                  knn=sp.csr_matrix((N, N), dtype=np.float32), lookup=pl.DataFrame(), D=np.zeros((N, 384), np.float16))
    cat.cast_by_tconst = {}
    return cat


def _ix() -> th.ThematicIndex:
    g = np.zeros((N, len(TAGS)), np.float16)
    g[0, 0], g[0, 2], g[0, 3] = 3.0, 2.0, 5.0  # tt0 is real: loops, robots and a person tag
    g[1, 0] = 2.0
    g[2, 2] = 3.0
    S = np.eye(N, 64, dtype=np.float32)
    S[1] = S[0] + 0.1
    return th.ThematicIndex(
        tags=TAGS, G=g, genome_real=np.array([True, True, True, False]), tag_reliability=np.ones(len(TAGS), np.float32),
        P=np.zeros((N, 384), np.float32), P_mean=np.zeros(384, np.float32), plot_source="doc_minilm", R=None, R_mean=None,
        has_review=np.zeros(N, bool), S=S / np.linalg.norm(S, axis=1, keepdims=True), has_svd=np.ones(N, bool),
        reliable_on_imputed=np.ones(len(TAGS), bool), n_real=np.array([10, 20, 30, 5, 8, 9], np.int32),
        tag_kinds=("theme",) * len(TAGS), aliases={th._norm_tag(t): t for t in TAGS},
    )


def _fake_encode(monkeypatch):
    # tags and concepts live on disjoint one-hot axes: the embedding contributes nothing, only text matches pass
    def enc(texts):
        out = np.zeros((len(texts), 384), np.float32)
        off = 0 if len(texts) == len(TAGS) and texts[0] in TAGS else 300
        out[np.arange(len(texts)), off + np.arange(len(texts))] = 1.0
        return out

    monkeypatch.setattr(th, "encode_texts", enc)


def test_find_tags_text_match_shape_and_person_exclusion(monkeypatch):
    _fake_encode(monkeypatch)
    cat, ix = _cat(), _ix()
    res = th.find_tags(cat, ix, ["time loop", "nothing related", "lewis"])
    assert [r["concept"] for r in res] == ["time loop", "nothing related", "lewis"]
    cands = res[0]["candidates"]
    assert cands[0]["tag"] == "time loop" and {"tag", "n_real", "kind", "reliable_on_imputed", "score"} <= set(cands[0])
    assert cands[0]["n_real"] == 10 and "time travel" in [c["tag"] for c in cands]  # shared word "time"
    assert res[1]["candidates"] == []  # nothing is forced
    assert all(c["tag"] != "c.s. lewis" for r in res for c in r["candidates"])  # persons are never offered


def test_find_tags_tool_limits_and_empty(monkeypatch):
    _fake_encode(monkeypatch)
    cat, ix = _cat(), _ix()
    monkeypatch.setattr(ct, "_thematic_index", lambda c: ix)
    monkeypatch.setattr(ct, "find_tags", lambda c, i, concepts: th.find_tags(c, i, concepts))
    assert ct.execute_copilot_tool(cat, "find_tags", {"concepts": ["robots"]})["concepts"][0]["candidates"][0]["tag"] == "robots"
    assert ct.execute_copilot_tool(cat, "find_tags", {"concepts": []})["concepts"] == []


def _dossier_setup(monkeypatch, asked):
    monkeypatch.setattr(th, "EVIDENCE_MIN_PCT", 0.3)  # only 3 real films here, p95 is unreachable
    cat, ix = _cat(), _ix()
    monkeypatch.setattr(ct, "_thematic_index", lambda c: ix)
    monkeypatch.setattr(ct, "_plots", lambda c: {"tt0": {"plot": "p" * 2000, "plot_source": "wiki", "themes_text": "tt"}})
    monkeypatch.setattr(ct, "top_passages", lambda tc, qs, k=2: asked.append((tc, qs)) or [{"text": "line", "score": 0.6, "query": qs[0]}])
    monkeypatch.setattr(ct, "thematic_search", lambda c, i, **kw: {"results": [{"tconst": "tt0"}, {"tconst": "tt2"}]})
    return cat


def test_dossier_signature_neighbors_alternatives_and_default_queries(monkeypatch):
    asked = []
    cat = _dossier_setup(monkeypatch, asked)
    res = ct.execute_copilot_tool(cat, "film_dossier", {"title": "Loop"})
    assert res["film"]["tconst"] == "tt0"  # most votes wins
    assert [a["tconst"] for a in res["alternatives"]] == ["tt1"]
    tags = [s["tag"] for s in res["signature"]]
    assert tags[:2] == ["time loop", "robots"] and "c.s. lewis" not in tags
    assert len(res["plot"]) == ct.DOSSIER_PLOT_CHARS and res["themes_text"] == "tt"
    assert asked[0][1] == ["a story about time loop", "a story about robots"]
    assert [n["tconst"] for n in res["neighbors"]["themes"]] == ["tt2"]  # the film itself is dropped
    assert res["neighbors"]["audience"][0]["tconst"] == "tt1" and "tt0" not in [n["tconst"] for n in res["neighbors"]["audience"]]


def test_dossier_focus_is_the_query_and_imputed_has_no_signature(monkeypatch):
    asked = []
    cat = _dossier_setup(monkeypatch, asked)
    res = ct.film_dossier_tool(cat, title="Imputed", focus="what makes a human")
    assert res["signature"] == [] and res["neighbors"]["themes"] == []
    assert res["plot"] == "short overview"  # no plot artifact: falls back to the catalog overview
    assert asked == [("tt3", ["what makes a human"])]


def test_dossier_title_not_found(monkeypatch):
    cat = _dossier_setup(monkeypatch, [])
    assert "error" in ct.film_dossier_tool(cat, title="Zzzzzz Qqqqq")
    assert "error" in ct.film_dossier_tool(cat, title=None)
