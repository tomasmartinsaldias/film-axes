"""Tests for D-169: language/country/director filters, copilot session fix, and hybrid TF-IDF + MiniLM theme search."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from backend.copilot import _build_delta_prompt, merge_filters, sanitize_filters
from backend.models import AxisMeta
from contracts.schemas import AXES, Filters, UserVector
from ml.engine import reranker_explainer
from ml.engine.catalog import Catalog, expand_countries
from ml.engine.copilot_session import COPILOT_DELTA_OVERRIDE, copilot_session_user
from ml.engine.reranker_explainer import _mask, rank_candidates


def _make_catalog(n: int = 6, **columns) -> Catalog:
    M = np.zeros((n, 7), dtype=np.float32)
    M[:, 0] = 0.5
    data = {
        "tconst": [f"t{i}" for i in range(n)],
        "movie_id": list(range(1, n + 1)),
        "title": [f"Film {i}" for i in range(n)],
        "year": [2015] * n,
        "runtime_minutes": [105] * n,
        "genres": [["Drama"]] * n,
        "director_names": [[f"Director {i}"] for i in range(n)],
        "poster_path": [None] * n,
        "providers": [["Netflix"]] * n,
        "average_rating": [7.2] * n,
        "num_votes": [20_000] * n,
        "imdb_z": [0.2] * n,
    } | columns
    return Catalog(
        df=pl.DataFrame(data, schema_overrides={"average_rating": pl.Float32, "movie_id": pl.Int32}),
        M=M,
        idx={t: i for i, t in enumerate(data["tconst"])},
        knn=sp.csr_matrix((n, n), dtype=np.float32),
        lookup=pl.DataFrame(),
        D=np.zeros((n, 384), dtype=np.float16),
    )


def _user(**kwargs) -> UserVector:
    defaults = {
        "u": [0.4, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
        "source": "import",
        "anchors_pool": ["t0"],
        "seen": [],
        "watchlist": [],
        "ratings": {"t0": 5.0},
    }
    return UserVector(**(defaults | kwargs))


def test_mask_languages_countries_and_directors() -> None:
    cat = _make_catalog(
        5,
        original_language=["ko", "es", "fr", "en", "es"],
        countries=[["KR"], ["AR", "ES"], ["FR"], ["US"], ["MX"]],
        director_names=[
            ["Bong Joon-ho"],
            ["Lucrecia Martel"],
            ["Céline Sciamma"],
            ["Christopher Nolan"],
            ["Alfonso Cuarón"],
        ],
    )
    u = _user()

    assert _mask(u, cat, Filters(languages=["KO"])).tolist() == [True, False, False, False, False]
    assert _mask(u, cat, Filters(countries=["AR"])).tolist() == [False, True, False, False, False]
    assert _mask(u, cat, Filters(countries=["LATAM"])).tolist() == [False, True, False, False, True]
    assert _mask(u, cat, Filters(countries=["EUROPE"])).tolist() == [False, True, True, False, False]

    # Director matching: full name, last name only, and accents stripped
    assert _mask(u, cat, Filters(directors=["Christopher Nolan"])).tolist() == [False, False, False, True, False]
    assert _mask(u, cat, Filters(directors=["Nolan"])).tolist() == [False, False, False, True, False]
    assert _mask(u, cat, Filters(directors=["Celine Sciamma"])).tolist() == [False, False, True, False, False]
    assert _mask(u, cat, Filters(directors=["Cuaron"])).tolist() == [False, False, False, False, True]

    # Fallback compatibility when catalog lacks `countries` column
    cat_no_countries = _make_catalog(3, original_language=["en", "ko", "es"])
    assert "countries" not in cat_no_countries.df.columns
    assert _mask(u, cat_no_countries, Filters(countries=["LATAM"])).tolist() == [True, True, True]


def test_copilot_session_user_four_branches() -> None:
    cat = _make_catalog(4)
    cat.M[1] = np.array([0.8, 0.1, 0.6, 0.0, 0.0, 0.0, -0.2], dtype=np.float32)
    base_user = _user(seen=["t0"], anchors_pool=["t0"], ratings={"t0": 5.0})

    # 1. refs + strong delta (>= 0.25): coldstart override, no old ratings, anchors_pool = refs
    strong_delta = [0.0, 0.0, -COPILOT_DELTA_OVERRIDE, 0.0, 0.0, 0.0, 0.0]
    u_ref_delta = copilot_session_user(base_user, strong_delta, ["t1"], cat)
    assert u_ref_delta.source == "coldstart"
    assert u_ref_delta.ratings == {}
    assert u_ref_delta.anchors_pool == ["t1"]
    assert u_ref_delta.seen == ["t0", "t1"]
    assert u_ref_delta.u[2] == pytest.approx(0.6 - COPILOT_DELTA_OVERRIDE)

    # 2. refs without strong delta: SVD shifts to refs with 5.0 rating
    mild_delta = [0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0]
    u_ref_only = copilot_session_user(base_user, mild_delta, ["t1"], cat)
    assert u_ref_only.source == "import"
    assert u_ref_only.ratings == {"t1": 5.0}
    assert u_ref_only.anchors_pool == ["t1"]
    assert u_ref_only.seen == ["t0", "t1"]

    # 3. strong delta without refs: coldstart override, keeps anchors_pool and seen
    u_delta_only = copilot_session_user(base_user, strong_delta, [], cat)
    assert u_delta_only.source == "coldstart"
    assert u_delta_only.ratings == {}
    assert u_delta_only.anchors_pool == ["t0"]
    assert u_delta_only.seen == ["t0"]

    # 4. neither refs nor strong delta (filters only): keeps user source and ratings intact
    u_filters_only = copilot_session_user(base_user, [0.0] * 7, [], cat)
    assert u_filters_only.source == "import"
    assert u_filters_only.ratings == {"t0": 5.0}
    assert u_filters_only.anchors_pool == ["t0"]
    assert u_filters_only.seen == ["t0"]


def test_theme_hybrid_and_pure_tfidf_fallback(monkeypatch) -> None:
    # Build 22 films so TF-IDF df >= 2 filtering is active; t0..t1 are time-travel films, t2..t21 are popular off-theme
    n = 22
    titles = ["Time Machine", "Back to the Past"] + [f"Popular Drama {i}" for i in range(2, n)]
    overviews = [
        "A scientist builds a car vehicle machine to travel into the past.",
        "Using a flying car time machine to go back into the past.",
    ] + ["A family drama about everyday life in a quiet town." for _ in range(2, n)]
    keywords = [
        ["time travel", "time machine", "car"],
        ["time travel", "flying car", "past"],
    ] + [["family", "drama"] for _ in range(2, n)]
    votes = [6_000, 7_000] + [900_000] * (n - 2)
    imdb_z = [0.0, 0.0] + [2.5] * (n - 2)

    cat = _make_catalog(
        n,
        title=titles,
        overview=overviews,
        tmdb_keywords=keywords,
        num_votes=votes,
        imdb_z=imdb_z,
    )
    # Give user >= 10 seen films so _target_mix is not None and would trigger _calibrated if not bypassed
    seen_history = [f"t{i}" for i in range(12, 22)]
    u = _user(seen=seen_history, ratings={t: 5.0 for t in seen_history})

    # 1. Pure TF-IDF fallback when doc_minilm (cat.D) is all zeros: encode_texts must NOT be called
    called = []
    monkeypatch.setattr(reranker_explainer, "encode_texts", lambda texts: called.extend(texts) or np.zeros((1, 384)))
    monkeypatch.setattr(reranker_explainer, "_calibrated", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should bypass _calibrated")))

    lanes_lex = rank_candidates(u, cat, Filters(theme="time travel vehicle car machine past"), k=5)
    assert called == []
    top2 = [c.film.tconst for c in lanes_lex.optimal[:2]]
    assert set(top2) == {"t0", "t1"}

    # 2. Hybrid dense + TF-IDF: both signals active and combined
    cat.D[:, 0] = 0.2
    cat.D[0, 1] = 1.0
    cat.D[1, 1] = 0.9
    monkeypatch.setattr(reranker_explainer, "encode_texts", lambda texts: np.eye(384, dtype=np.float32)[[1]])
    lanes_hyb = rank_candidates(u, cat, Filters(theme="time travel vehicle car machine past"), k=5)
    assert [c.film.tconst for c in lanes_hyb.optimal[:2]] == ["t0", "t1"]

    # 3. Spanish stopwords / false friends (e.g. "solo" in "no solo te cambia") produce no false match
    es_cat = _make_catalog(4, title=["Goodbye Solo", "Cine Noir", "Otra Historia", "Solo Viaje"])
    assert np.all(es_cat.theme_lexical_similarity("solo como para una pelicula con cine") == 0)


def test_sanitize_merge_filters_and_delta_prompt() -> None:
    assert expand_countries(["latam", "uk", "ar", "LATAM"])[:2] == ["AR", "BO"]
    assert "GB" in expand_countries(["latam", "uk", "ar"])

    sanitized = sanitize_filters(
        Filters(
            genres_include=["drama", "Unknown"],
            languages=["KO", "zz"],
            countries=["latam", "XX"],
            directors=["  Bong Joon-ho  ", "Bong Joon-ho"],
        ),
        valid_genres=["Drama", "Comedy"],
        valid_providers=["Netflix"],
        valid_languages=["ko", "es", "en"],
        valid_countries=["AR", "MX", "US"],
    )
    assert sanitized.genres_include == ["Drama"]
    assert sanitized.languages == ["ko"]
    assert sanitized.countries == ["AR", "MX"]
    assert sanitized.directors == ["Bong Joon-ho"]

    merged = merge_filters(
        Filters(genres_include=["Drama", "Horror"], genres_exclude=["Comedy"], languages=["en"], directors=["Nolan"]),
        Filters(genres_include=["Comedy"], genres_exclude=["Horror"], countries=["AR"], directors=["Nolan", "Cuarón"]),
        valid_genres=["Drama", "Horror", "Comedy"],
        valid_providers=["Netflix"],
        valid_languages=["en", "es"],
        valid_countries=["AR", "US"],
    )
    assert merged.genres_include == ["Drama", "Comedy"]
    assert merged.genres_exclude == ["Horror"]
    assert merged.languages == ["en"]
    assert merged.countries == ["AR"]
    assert merged.directors == ["Nolan", "Cuarón"]

    axes_meta = [AxisMeta(key=ax, pos_label=f"{ax}+", neg_label=f"{ax}-") for ax in AXES]
    prompt = _build_delta_prompt("viajes en el tiempo", axes_meta, ["Sci-Fi"], ["Netflix"])
    assert "doppelganger double identity" in prompt
    assert "road movie journey" in prompt
    assert "`languages`" in prompt
    assert "`countries`" in prompt
    assert "`directors`" in prompt
