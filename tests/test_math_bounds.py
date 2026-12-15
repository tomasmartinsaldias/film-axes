import io
import zipfile

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, Filters
from ml.engine.archetypes import profile_view
from ml.engine.catalog import load_catalog
from ml.engine.cold_start_bayes import cold_start_init, cold_start_next, cold_start_result, cold_start_update
from ml.engine.copilot_session import normalize_title, resolve_titles, session_vector
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history
from ml.engine.reranker_explainer import rank_candidates, surprise

N = 40


@pytest.fixture
def cat(tmp_path):
    rng = np.random.default_rng(0)
    tconsts = [f"tt{i:07d}" for i in range(N)]
    pl.DataFrame({
        "tconst": tconsts,
        "title": [f"Film {i}" for i in range(N)],
        "year": [1980 + i for i in range(N)],
        "runtime_minutes": [90 + i for i in range(N)],
        "genres": [["Drama"] if i % 2 else ["Comedy"] for i in range(N)],
        "director_names": [["Someone"]] * N,
        "poster_path": [None] * N,
        "providers": [["netflix"]] * N,
        "average_rating": [6.0] * N,
        "num_votes": [5000 + i for i in range(N)],
        "movie_id": [i for i in range(N)],
        "num_votes_quartile": [1 + i % 4 for i in range(N)],
        **{f"ax_{a}": rng.uniform(-1, 1, N) for a in AXES},
        "imdb_z": rng.normal(size=N),
    }).write_parquet(tmp_path / "catalog_7axes.parquet")
    pl.DataFrame({
        "title_norm": [f"film {i}" for i in range(N)], "year": [1980 + i for i in range(N)],
        "tconst": tconsts, "source": ["primary"] * N,
    }).write_parquet(tmp_path / "title_lookup.parquet")
    pl.DataFrame({
        "pair_id": [f"p{i}" for i in range(12)],
        "target_axis": ["artifice"] * 12,
        "tconst_a": tconsts[:12],
        "tconst_b": tconsts[12:24],
    }).write_parquet(tmp_path / "cold_start_bank.parquet")
    return load_catalog(tmp_path)


def in_bounds(vector):
    return np.all(np.abs(np.array(vector)) <= 1)


def test_cold_start_flow(cat):
    state = cold_start_init(cat)
    state = cold_start_update(state, cold_start_next(state, cat), "skip", [], cat)
    while (pair := cold_start_next(state, cat)) is not None:
        state = cold_start_update(state, pair, "a", [], cat)
    user = cold_start_result(state)
    assert len(state.asked) == 10 and in_bounds(user.u)
    assert profile_view(user, cat).archetype.membership
    assert rank_candidates(user, cat).watchlist == []


def test_import_flow(cat, make_export):
    history, watchlist, _ = parse_letterboxd_zip(make_export(cat), cat)
    user = user_from_history(history, watchlist, cat)
    lanes = rank_candidates(user, cat, Filters(genres_include=["Drama"]))
    cards = lanes.optimal + lanes.new_releases + lanes.off_radar + lanes.stretch + lanes.watchlist
    assert lanes.watchlist
    assert in_bounds(user.u) and cards
    assert len({c.film.tconst for c in cards}) == len(cards)
    assert all("Drama" in c.film.genres and c.film.tconst not in user.seen for c in cards)
    assert all(c.film.year >= 2023 and c.film.num_votes >= 1000 for c in lanes.new_releases)
    assert surprise(user, cat, seed=1) == surprise(user, cat, seed=1)
    assert surprise(user, cat, Filters(year_min=3000)) is None


def test_session_vector_is_clipped(cat):
    user = cold_start_result(cold_start_init(cat))
    refs = resolve_titles(["Film 3 (1984)", "Unknown"], cat)
    assert refs == ["tt0000003"]
    assert normalize_title("Schindler's List: Amélie") == "schindlers list amelie"
    for delta in ([1.0] * 7, [-1.0] * 7):
        assert in_bounds(session_vector(user, delta, refs, cat))
