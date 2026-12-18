"""TMDB keywords as a bridge to genome tags and as evidence for imputed films (synthetic)."""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from backend import copilot_tools as ct
from ml.engine import keyword_bridge as kb
from ml.engine import thematic as th
from ml.engine.catalog import Catalog

TAGS = ("mistaken identity", "heist", "c.s. lewis", "loneliness", "oscar (best sound)")
N = 40  # 0-11 doppelgänger, 12-19 other keywords; 30-39 imputed
REAL = np.arange(N) < 30


def _cat(n_dopp: int = 12) -> Catalog:
    kws = []
    for i in range(N):
        k = ["rare thing", "based on novel or book"] if i == 38 else ["x"]
        if i < n_dopp:
            k = ["Doppelgänger", "mirror"]
        elif i == 30:
            k = ["Doppelgänger", "one-off", "paris", "paris-ish"]  # imputed film with the keyword
        elif i in (31, 32, 33):
            k = ["shared by three", "based on novel or book"]
        elif i == 38:
            k = ["unique", "based on novel or book", "alone"]
        kws.append(k)
    df = pl.DataFrame({
        "tconst": [f"tt{i}" for i in range(N)], "title": [f"F{i}" for i in range(N)], "year": [2000] * N,
        "genres": [["Drama"]] * N, "director_names": [["D"]] * N, "average_rating": [7.0] * N, "num_votes": [9000] * N,
        "original_title": [f"F{i}" for i in range(N)], "original_language": ["en"] * N, "overview": ["o"] * N, "tmdb_keywords": kws,
    }, schema_overrides={"average_rating": pl.Float32})
    cat = Catalog(df=df, M=np.zeros((N, 7), np.float32), idx={f"tt{i}": i for i in range(N)},
                  knn=sp.csr_matrix((N, N), dtype=np.float32), lookup=pl.DataFrame(), D=np.zeros((N, 384), np.float16))
    cat.cast_by_tconst, cat.data_dir = {}, None
    return cat


def _ix(n_dopp: int = 12) -> th.ThematicIndex:
    rng = np.random.default_rng(1)
    g = rng.normal(0, 0.2, size=(N, len(TAGS))).astype(np.float16)
    g[:n_dopp, 0] += 2.0  # doppelgänger films carry "mistaken identity"
    g[:n_dopp, 2] += 3.0  # and a person tag, which must never be offered
    g[:n_dopp, 4] += 3.0  # and a reception tag
    return th.ThematicIndex(
        tags=TAGS, G=g, genome_real=REAL.copy(), tag_reliability=np.ones(len(TAGS), np.float32),
        P=np.zeros((N, 384), np.float32), P_mean=np.zeros(384, np.float32), plot_source="doc_minilm", R=None, R_mean=None,
        has_review=np.zeros(N, bool), S=np.zeros((N, 64), np.float32), has_svd=np.zeros(N, bool),
        reliable_on_imputed=np.ones(len(TAGS), bool), n_real=np.full(len(TAGS), 20, np.int32),
        tag_kinds=("theme", "theme", "theme", "theme", "reception"), aliases={th._norm_tag(t): t for t in TAGS},
    )


def _no_encoder(monkeypatch):
    monkeypatch.setattr(th, "encode_texts", lambda texts: np.zeros((len(texts), 384), np.float32))


def test_bridge_returns_enriched_theme_tags_only(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    res = th.find_tags(cat, ix, ["doppelganger"])[0]  # no accent, no genome tag with that name
    assert [{k: v for k, v in x.items() if k != "examples"} for x in res["keywords"]] == [{"keyword": "Doppelgänger", "n_films": 13}]
    tm = [c for c in res["candidates"] if c["match"] == "tmdb"]
    assert [c["tag"] for c in tm] == ["mistaken identity"]  # person (c.s. lewis) and reception tags are not themes
    assert tm[0]["score"] > 1.0 and "hint" not in res


def test_bridge_needs_enough_real_films(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(n_dopp=7), _ix(n_dopp=7)  # 7 real films + the imputed one: below BRIDGE_MIN_FILMS real
    res = th.find_tags(cat, ix, ["doppelganger"])[0]
    assert res["keywords"] and res["candidates"] == [] and "hint" in res  # keyword still offered for the filter


def test_exact_text_candidates_stay_first(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    ix.tags = ("doppelganger",) + TAGS[1:]  # now the genome does have a tag with the name
    ix.aliases = {th._norm_tag(t): t for t in ix.tags}
    cands = th.find_tags(cat, ix, ["doppelganger"])[0]["candidates"]
    assert cands[0]["match"] == "text" and cands[0]["tag"] == "doppelganger"


def test_tag_keyword_map_is_stateless_and_skips_places(monkeypatch):
    cat, ix = _cat(), _ix()
    kx = kb.keyword_index(cat)
    theme = lambda t: th.tag_category(ix, t, cat) == "theme" and not kb.is_place(t)
    m = kb.tag_keyword_map(kx, ix, cat, theme)
    assert m["mistaken identity"] == frozenset({"doppelganger", "mirror"}) and kb.tag_keyword_map(kx, ix, cat, theme) is m
    assert kb.wanted_for(m, ["mistaken identity"], ["x y"]) == ["x y", "doppelganger", "mirror"]
    assert kb.wanted_for(m, ["heist"], None) == []  # nothing carries over from other searches
    assert kb.is_place("Texas") and kb.is_place("minnesota") and not kb.is_place("heist")


def test_embedding_cache_is_validated_and_written_atomically(tmp_path):
    cat = _cat()
    cat.data_dir = tmp_path
    kx = kb.keyword_index(cat)
    calls = []
    enc = lambda texts: calls.append(1) or np.ones((len(texts), 4), np.float32)
    kb._vocab_embeddings(kx, cat, enc)
    assert (tmp_path / kb.EMB_CACHE).exists() and not list(tmp_path.glob("*.tmp"))
    kx2 = kb.KeywordIndex(kx.films, kx.rows, kx.display)
    kb._vocab_embeddings(kx2, cat, enc)
    assert len(calls) == 1  # second index read the cache
    kx3 = kb.KeywordIndex(kx.films, {**kx.rows, "new": np.arange(6)}, {**kx.display, "new": "new"})
    kb._vocab_embeddings(kx3, cat, enc)
    assert len(calls) == 2  # vocabulary changed: cache invalidated


def test_embedding_match_when_text_finds_nothing(monkeypatch):
    cat = _cat()
    kx = kb.keyword_index(cat)
    enc = lambda texts: np.array([[1.0, 0.0] if t in ("Doppelgänger",) else [0.0, 1.0] for t in texts], np.float32)
    assert kb.match_keywords(kx, cat, "lookalike twin", np.array([1.0, 0.0], np.float32), enc) == ["doppelganger"]
    assert kb.match_keywords(kx, cat, "lookalike twin", np.array([0.0, 0.0], np.float32), enc) == []  # nothing close enough
    assert kb.match_keywords(kx, cat, "lookalike twin") == []  # no encoder: text only


def test_film_keywords_wanted_then_specific_with_min_films():
    cat = _cat()
    kx = kb.keyword_index(cat)
    assert kb.film_keywords(kx, 0, ["doppelganger"]) == ["Doppelgänger"]  # accent-insensitive; real film: only what was asked
    assert kb.film_keywords(kx, 0, ["nothing"]) == []
    # imputed film: asked ones first, then the most specific; keywords on < 3 films ("unique", "alone") are noise
    assert kb.film_keywords(kx, 38, fill=True) == ["based on novel or book"]
    assert kb.film_keywords(kx, 31, ["shared by three"], fill=True) == ["shared by three", "based on novel or book"]
    assert len(kb.film_keywords(kx, 0, fill=True, k=1)) == 1


def test_search_evidence_has_keywords_for_imputed_films(monkeypatch):
    monkeypatch.setattr(ct, "_passages", lambda tc, qs: [])
    cat, ix = _cat(), _ix()
    res = {"results": [{"tconst": t, "evidence": {"matched_tags": []}, "channel_ranks": {}} for t in ("tt0", "tt31", "tt30")]}
    films = ct._thematic_films(cat, ix, res, plot=None, requested_tags=[], keywords=["doppelganger"])
    by = {f["tconst"]: f["evidence"]["keywords"] for f in films}
    assert by["tt0"] == ["Doppelgänger"]  # real film: only the requested keyword
    assert by["tt31"] == ["shared by three", "based on novel or book"]  # imputed, nothing requested: most specific (>= 3 films)
    assert by["tt30"][0] == "Doppelgänger" and len(by["tt30"]) <= 4
    compact = ct._compact_film({**films[0], "overview_short": "o"})
    assert compact["evidence"]["keywords"] == ["Doppelgänger"]


def test_enriched_keywords_become_evidence_for_the_asked_tag(monkeypatch):
    monkeypatch.setattr(ct, "_passages", lambda tc, qs: [])
    cat, ix = _cat(), _ix()
    res = {"results": [{"tconst": "tt30", "evidence": {"matched_tags": []}, "channel_ranks": {}}]}
    f = ct._thematic_films(cat, ix, res, plot=None, requested_tags=["mistaken identity"])[0]
    assert f["evidence"]["keywords"][0] == "Doppelgänger"


def test_dossier_keywords_capped_and_find_tags_payload(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    monkeypatch.setattr(ct, "_thematic_index", lambda c: ix)
    monkeypatch.setattr(ct, "_plots", lambda c: {})
    monkeypatch.setattr(ct, "top_passages", lambda tc, qs, k=2: [])
    monkeypatch.setattr(ct, "thematic_search", lambda c, i, **kw: {"results": []})
    d = ct.film_dossier_tool(cat, tconst="tt31")
    assert d["keywords"] == ["shared by three", "based on novel or book"] and len(d["keywords"]) <= ct.DOSSIER_KEYWORDS
    compact = ct.compact_tool_result("find_tags", {"concepts": th.find_tags(cat, ix, ["doppelganger"])})
    c = compact["concepts"][0]
    assert c["keywords"][0]["keyword"] == "Doppelgänger" and set(c["candidates"][0]) <= {"tag", "match", "examples", "clues"}
    assert {"tag", "match", "examples"} <= set(c["candidates"][0])
