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
        "num_votes": [90000, 80000, 70000, 60000], "original_title": ["Loop", "Loop", "Robot", "Imputed"], "original_language": ["en"] * N, "overview": ["short overview"] * N,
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
    assert cands[0]["n_real"] == 10 and "time travel" not in [c["tag"] for c in cands]  # one shared word is not a match
    assert res[1]["candidates"] == [] and res[1]["hint"].startswith("no matching tag")  # nothing is forced
    assert cands[0]["match"] == "text"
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


def test_dossier_payload_for_the_llm_is_compact(monkeypatch):
    cat = _dossier_setup(monkeypatch, [])
    res = ct.execute_copilot_tool(cat, "film_dossier", {"title": "Loop"})
    assert res["themes"][:2] == ["time loop", "robots"] and "themes_text" not in res
    assert len(res["plot"]) <= 800 and all(isinstance(p, str) and len(p) <= 200 for p in res["passages"]) and len(res["passages"]) <= 2


def test_dossier_signature_neighbors_alternatives_and_default_queries(monkeypatch):
    asked = []
    cat = _dossier_setup(monkeypatch, asked)
    res = ct._run_tool(cat, "film_dossier", {"title": "Loop"})
    assert res["film"]["tconst"] == "tt0"  # most votes wins
    assert [a["tconst"] for a in res["alternatives"]] == ["tt1"]
    tags = [s["tag"] for s in res["themes"]]
    assert [m["tag"] for m in res["meta"]] == ["c.s. lewis"]
    assert tags[:2] == ["time loop", "robots"] and "c.s. lewis" not in tags
    assert len(res["plot"]) == ct.DOSSIER_PLOT_CHARS and res["themes_text"] == "tt"
    assert asked[0][1] == ["a story about time loop", "a story about robots"]
    assert [n["tconst"] for n in res["neighbors"]["themes"]] == ["tt2"]  # the film itself is dropped
    assert res["neighbors"]["audience"][0]["tconst"] == "tt1" and "tt0" not in [n["tconst"] for n in res["neighbors"]["audience"]]


def test_dossier_focus_is_the_query_and_imputed_has_no_signature(monkeypatch):
    asked = []
    cat = _dossier_setup(monkeypatch, asked)
    res = ct.film_dossier_tool(cat, title="Imputed", focus="what makes a human")
    assert res["themes"] == [] and res["neighbors"]["themes"] == []
    assert res["plot"] == "short overview"  # no plot artifact: falls back to the catalog overview
    assert asked == [("tt3", ["what makes a human"])]


def test_dossier_title_not_found(monkeypatch):
    cat = _dossier_setup(monkeypatch, [])
    assert "error" in ct.film_dossier_tool(cat, title="Zzzzzz Qqqqq")
    assert "error" in ct.film_dossier_tool(cat, title=None)


def test_tag_category_rules():
    cat, ix = _cat(), _ix()
    ix.tags = ix.tags + ("oscar (best sound)", "prequel", "based on a book", "kubrick", "star wars")
    ix.tag_kinds = ix.tag_kinds + ("theme",) * 5
    ix.tag_kinds = tuple("reception" if t == "glbt" else k for t, k in zip(ix.tags, ix.tag_kinds))
    cat.df = cat.df.with_columns(pl.Series("director_names", [["Stanley Kubrick"]] * N))
    cat.data_dir = None
    cat_ = th.tag_category
    assert cat_(ix, "time loop", cat) == "theme"
    assert cat_(ix, "glbt", cat) == "meta"  # reception
    assert all(cat_(ix, t, cat) == "meta" for t in ("oscar (best sound)", "prequel", "based on a book", "c.s. lewis", "kubrick"))
    assert cat_(ix, "star wars", cat) == "theme" and cat_(ix, "star wars", cat, title="Star Wars: A New Hope") == "meta"
    ix.meta_tags = frozenset({"starwars"})  # collection names come from film_extras
    assert cat_(ix, "star wars", cat) == "meta"


def test_find_tags_embedding_window(monkeypatch):
    cat, ix = _cat(), _ix()
    emb = np.zeros((len(TAGS), 384), np.float32)
    emb[1, 0] = 0.9; emb[2, 0] = 0.5; emb[2, 1] = 0.87; emb[4, 0] = 0.6; emb[4, 2] = 0.8  # cos to the concept (axis 0)
    ix.tag_emb = th._l2(emb)
    q = np.zeros((1, 384), np.float32); q[0, 0] = 1.0
    monkeypatch.setattr(th, "encode_texts", lambda texts: q)
    res = th.find_tags(cat, ix, ["zzzz"])[0]["candidates"]
    assert [c["tag"] for c in res] == ["time travel"] and res[0]["match"] == "embedding"  # robots/glbt are > 0.1 below the best


def test_audience_neighbors_popularity_floor():
    ix = _ix()
    votes = np.array([90000, 100, 70000, 60000])
    assert th.audience_neighbors(ix, 0, 5, votes) == [2, 3]  # tt1 is closest but under the floor


def test_dossier_match_exact_vs_approximate_and_missing_args(monkeypatch):
    cat = _dossier_setup(monkeypatch, [])
    assert ct.film_dossier_tool(cat, title="Robot")["match"] == "exact"
    assert ct.film_dossier_tool(cat, title="Robo")["match"] == "approximate"  # substring fallback
    assert ct.film_dossier_tool(cat, tconst="tt2")["match"] == "exact"
    assert ct.film_dossier_tool(cat)["error"] == "title or tconst required"


def test_execute_still_accepts_undeclared_recommend_for_user():
    names = {d["name"] for d in ct.gemini_tool_declarations()[0]["functionDeclarations"]}
    assert "recommend_for_user" not in names
    assert ct.execute_copilot_tool(_cat(), "recommend_for_user", {}, user=None) == {"error": "No user profile available."}


def test_find_tags_without_encoder_falls_back_to_text(monkeypatch):
    cat, ix = _cat(), _ix()
    ix.tag_emb = np.zeros((len(TAGS), 384), np.float32)  # tag embeddings already cached

    def broken(texts):
        raise OSError("no onnx model")

    monkeypatch.setattr(th, "encode_texts", broken)
    res = th.find_tags(cat, ix, ["time loop", "zzz"])
    assert res[0]["candidates"][0]["tag"] == "time loop" and res[0]["candidates"][0]["match"] == "text"
    assert res[1]["candidates"] == [] and "hint" in res[1]
