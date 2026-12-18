import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, Filters, ViewerContext, ViewerHistoryView
from ml.engine.archetypes import profile_view
from ml.engine.catalog import AXIS_COLUMNS, load_catalog
from ml.engine.cold_start_bayes import cold_start_init, cold_start_next, cold_start_result, cold_start_update
from ml.engine.copilot_session import resolve_titles, session_vector
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history
from ml.engine.reranker_explainer import rank_candidates, surprise

MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"


@pytest.fixture(scope="module")
def mock_cat():
    return load_catalog(MOCKS_DIR)


def test_mock_files_exist():
    expected = {
        "catalog_7axes.parquet",
        "title_lookup.parquet",
        "cold_start_bank.parquet",
        "archetypes_gmm.json",
        "sigma0.npy",
        "pop_mean.npy",
        "minilm_calibrator.json",
    }
    present = {p.name for p in MOCKS_DIR.iterdir()}
    assert expected <= present


def test_mock_catalog_schema_and_bounds(mock_cat):
    df = mock_cat.df
    assert df.height >= 250
    assert df["tconst"].n_unique() == df.height
    assert set(AXIS_COLUMNS) <= set(df.columns)
    assert df.select(AXIS_COLUMNS).null_count().row(0) == (0,) * len(AXES)
    assert np.all(np.abs(mock_cat.M) <= 1.0)
    assert df["polarization"].min() >= 0.0
    assert df["polarization"].max() <= 1.0
    assert set(df["num_votes_quartile"].to_list()) == {1, 2, 3, 4}
    assert df.filter(pl.col("movie_id").is_null()).height > 0
    assert df.filter(pl.col("overview").str.strip_chars() == "").height == 0

    post2023 = df.filter(pl.col("movie_id").is_null())["tconst"].to_list()
    assert mock_cat.card(post2023[0]).tconst == post2023[0]


def test_mock_cold_start_bank(mock_cat):
    bank = mock_cat.bank
    counts = bank.group_by("target_axis").len()
    assert counts.height == len(AXES)
    assert counts["len"].min() >= 4
    assert bank["separation"].min() > 1.2
    votes_by_tconst = dict(zip(mock_cat.df["tconst"], mock_cat.df["num_votes"]))
    for row in bank.iter_rows(named=True):
        assert row["tconst_a"] in mock_cat.idx
        assert row["tconst_b"] in mock_cat.idx
        assert votes_by_tconst[row["tconst_a"]] >= 100_000
        assert votes_by_tconst[row["tconst_b"]] >= 100_000


def test_mock_statistical_and_calibrator_artifacts(mock_cat):
    assert mock_cat.sigma0.shape == (7, 7)
    assert mock_cat.sigma0.dtype == np.float64
    assert np.allclose(mock_cat.sigma0, mock_cat.sigma0.T)
    assert np.all(np.linalg.eigvalsh(mock_cat.sigma0) > 0)

    assert mock_cat.pop_mean is not None
    assert mock_cat.pop_mean.shape == (7,)
    assert mock_cat.pop_mean.dtype == np.float32
    assert np.all(mock_cat.pop_mean == 0.0)

    assert mock_cat.archetypes is not None
    archetypes = mock_cat.archetypes["archetypes"]
    assert len(archetypes) >= 8
    assert np.isclose(sum(a["weight"] for a in archetypes), 1.0)
    for arch in archetypes:
        cov = np.array(arch["cov"], dtype=np.float64)
        assert cov.shape == (7, 7)
        assert np.all(np.linalg.eigvalsh(cov) > 0)
        assert all(not t.startswith("tt99") for t in arch["exemplar_tconsts"])
    assert len(mock_cat.archetypes["critics"]) >= 4

    cal = json.loads((MOCKS_DIR / "minilm_calibrator.json").read_text("utf-8"))
    assert set(cal["axes"]) == set(AXES)
    for axis in AXES:
        assert cal["axes"][axis]["coef"] == [0.0] * 384
        assert cal["axes"][axis]["intercept"] == 0.0


def test_engine_smoke_on_mocks(mock_cat, make_export):
    state = cold_start_init(mock_cat)
    for step_idx in range(10):
        pair_id = cold_start_next(state, mock_cat)
        assert pair_id is not None
        choice = "a" if step_idx % 2 == 0 else "b"
        state = cold_start_update(state, pair_id, choice, [], mock_cat)
    assert cold_start_next(state, mock_cat) is None

    user = cold_start_result(state)
    assert np.all(np.abs(user.u) <= 1.0)
    assert user.ratings == {}

    profile = profile_view(user, mock_cat)
    assert profile.archetype.id
    assert len(profile.critics) >= 4

    lanes = rank_candidates(user, mock_cat, Filters(genres_include=["Drama"]), k=5)
    cards = lanes.optimal + lanes.new_releases + lanes.off_radar + lanes.stretch + lanes.watchlist
    assert cards
    assert len({c.film.tconst for c in cards}) == len(cards)
    assert all(c.film.year >= 2023 and c.film.num_votes >= 1000 for c in lanes.new_releases)
    assert surprise(user, mock_cat, seed=42) is not None

    refs = resolve_titles(["Daisies (1966)", "Monty Python and the Holy Grail"], mock_cat)
    assert len(refs) == 2
    assert np.all(np.abs(session_vector(user, [0.5] * 7, refs, mock_cat)) <= 1.0)

    history, watchlist, stats = parse_letterboxd_zip(make_export(mock_cat), mock_cat)
    imported = user_from_history(history, watchlist, mock_cat)
    assert stats.matched > 0
    assert np.all(np.abs(imported.u) <= 1.0)
    assert imported.ratings == {h.tconst: h.rating for h in history if h.rating is not None}
    assert rank_candidates(imported, mock_cat, k=5).watchlist


def test_viewer_context_mock_validates(mock_cat):
    ctx = ViewerContext.model_validate_json((MOCKS_DIR / "viewer_context.json").read_text(encoding="utf-8"))
    assert len(ctx.portrait.facets) == 2 and len(ctx.portrait.repels) == 1
    known = set(mock_cat.df["tconst"].to_list())
    tconsts = {f.tconst for fact in ctx.evidence.facts for f in fact.films}
    tconsts |= {t for item in (ctx.portrait.facets + ctx.portrait.repels + ctx.portrait.blind_spots
                                 + ctx.portrait.drift.toward + ctx.portrait.drift.away) for t in item.films}
    assert tconsts <= known


def test_viewer_history_view_mock_validates(mock_cat):
    view = ViewerHistoryView.model_validate_json((MOCKS_DIR / "viewer_history_view.json").read_text(encoding="utf-8"))
    assert [e.key for e in view.epochs] == ["before", "since"] and view.cut_date is not None
    assert set(view.films) <= set(mock_cat.df["tconst"].to_list())
    used = {t for y in view.timeline for t in y.films}
    for e in view.epochs:
        p = e.portrait
        used |= {t for i in p.facets + p.repels + p.choices + p.blind_spots for t in i.films}
    assert used <= set(view.films)
