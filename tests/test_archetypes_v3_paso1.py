"""Unit tests for ml/offline/archetypes_v3_paso1.py."""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import polars as pl
import pytest
from scipy import sparse

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

from contracts.schemas import AXES, HistoryItem
from ml.engine.catalog import Catalog
from ml.engine.taste_profile import GenomeBank
from ml.offline.archetypes_v3_paso1 import (
    compute_contrast_only_batch,
    compute_user_medians,
    contrast_only_person_vectors,
    residualize_genome_against_year,
    variance_decomposition,
)


def _make_synthetic_catalog(n_films: int = 40, seed: int = 7) -> tuple[Catalog, GenomeBank]:
    rng = np.random.default_rng(seed)
    tconsts = [f"tt{i:07d}" for i in range(n_films)]
    years = rng.integers(1950, 2025, size=n_films, dtype=np.int16)
    avg_ratings = rng.uniform(5.5, 8.5, size=n_films).astype(np.float32)
    num_votes = rng.integers(5000, 500000, size=n_films, dtype=np.int32)
    imdb_z = ((avg_ratings - avg_ratings.mean()) / avg_ratings.std()).astype(np.float32)

    data: dict = {
        "tconst": tconsts,
        "title": [f"Film {i}" for i in range(n_films)],
        "year": years,
        "average_rating": avg_ratings,
        "num_votes": num_votes,
        "imdb_z": imdb_z,
        "genres": [["Drama"] for _ in range(n_films)],
        "original_language": ["en" for _ in range(n_films)],
        "director_ids": [[f"nm{i:07d}"] for i in range(n_films)],
        "writer_ids": [[] for _ in range(n_films)],
    }
    for ax in AXES:
        data[f"ax_{ax}"] = rng.uniform(-0.8, 0.8, size=n_films).astype(np.float32)

    df = pl.DataFrame(data)
    M = np.column_stack([df[f"ax_{ax}"].to_numpy() for ax in AXES]).astype(np.float32)
    svd = rng.normal(0.0, 0.2, size=(n_films, 16)).astype(np.float32)
    cat = Catalog(
        df=df,
        M=M,
        idx={t: i for i, t in enumerate(tconsts)},
        knn=sparse.csr_matrix((n_films, n_films), dtype=np.float32),
        lookup=pl.DataFrame(),
        D=np.zeros((n_films, 384), dtype=np.float16),
        sigma0=np.eye(len(AXES), dtype=np.float32),
        pop_mean=np.zeros(len(AXES), dtype=np.float32),
        svd=svd,
    )

    # Create GenomeBank with deliberate year correlation in tag 0 and tag 1
    Z_raw = rng.normal(0.0, 1.0, size=(n_films, 6)).astype(np.float64)
    y_norm = (years.astype(np.float64) - years.mean()) / years.std()
    Z_raw[:, 0] = 0.8 * y_norm + 0.2 * Z_raw[:, 0]
    Z_raw[:, 1] = -0.7 * y_norm + 0.3 * Z_raw[:, 1]
    has_real = np.zeros(n_films, dtype=bool)
    has_real[: n_films // 2] = True
    Z = Z_raw.astype(np.float32)
    bank = GenomeBank(
        tags=tuple(f"tag_{j}" for j in range(6)),
        Z=Z,
        pop_mean=Z.mean(axis=0).astype(np.float32),
        r2_imdb=np.zeros(6, dtype=np.float32),
        synonym_adj=np.eye(6, dtype=bool),
        has_real=has_real,
    )
    return cat, bank


def test_residualize_genome_against_year_removes_linear_trend():
    cat, bank = _make_synthetic_catalog()
    res_bank = residualize_genome_against_year(cat, bank)
    assert res_bank.tags == bank.tags
    assert res_bank.Z.shape == bank.Z.shape

    years = cat.df["year"].to_numpy().astype(np.float64)
    for j in range(len(res_bank.tags)):
        r = np.corrcoef(res_bank.Z[:, j], years)[0, 1]
        assert abs(r) < 0.15, f"Expected near-zero year correlation after residualization, got {r}"

    # Per-regime standardization check
    assert np.allclose(res_bank.Z[res_bank.has_real].mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(res_bank.Z[~res_bank.has_real].mean(axis=0), 0.0, atol=1e-5)


def test_contrast_only_batch_matches_person_vectors():
    cat, bank = _make_synthetic_catalog(n_films=20)
    items_u1 = [
        HistoryItem(tconst=f"tt{i:07d}", rating=float((i % 5) + 1), watched_date=date(2020, 1, i + 1), review=None)
        for i in range(6)
    ]
    items_u2 = [
        HistoryItem(tconst=f"tt{i:07d}", rating=float(((i + 2) % 5) + 1), watched_date=date(2021, 5, i + 1), review=None)
        for i in range(6, 12)
    ]

    m1_p, c1_p = contrast_only_person_vectors(items_u1, cat, bank)
    m2_p, c2_p = contrast_only_person_vectors(items_u2, cat, bank)

    all_items = [(1, h) for h in items_u1] + [(2, h) for h in items_u2]
    user_ids = np.array([u for u, _ in all_items], dtype=np.int64)
    row_idx = np.array([cat.idx[h.tconst] for _, h in all_items], dtype=np.int32)
    ratings = np.array([h.rating for _, h in all_items], dtype=np.float32)
    days = np.array([h.watched_date.toordinal() for _, h in all_items], dtype=np.int64)

    m_batch, c_batch = compute_contrast_only_batch(user_ids, row_idx, ratings, days, cat, bank)
    assert np.allclose(m_batch[0], m1_p, atol=1e-5)
    assert np.allclose(c_batch[0], c1_p, atol=1e-5)
    assert np.allclose(m_batch[1], m2_p, atol=1e-5)
    assert np.allclose(c_batch[1], c2_p, atol=1e-5)


def test_variance_decomposition_recovers_exact_r2():
    rng = np.random.default_rng(123)
    n = 500
    ry = rng.normal(2010.0, 5.0, size=n)
    ly = rng.normal(1995.0, 10.0, size=n)
    z1 = (ry - ry.mean()) / ry.std()
    z2 = (ly - ly.mean()) / ly.std()
    # Column 0 depends purely on ry, column 1 purely on ly, column 2 is independent noise
    X = np.column_stack([z1, z2, rng.normal(0.0, 1.0, size=n)])
    res = variance_decomposition(X, ry, ly)
    assert res["weighted_r2_rating_year"] == pytest.approx(1.0 / 3.0, abs=0.02)
    assert res["weighted_r2_liked_year"] == pytest.approx(1.0 / 3.0, abs=0.02)
    assert res["weighted_r2_joint"] == pytest.approx(2.0 / 3.0, abs=0.02)


def test_compute_user_medians_handles_liked_fallback():
    cat, _ = _make_synthetic_catalog(n_films=10)
    ts_2015 = int(datetime(2015, 6, 1, tzinfo=timezone.utc).timestamp())
    ts_2020 = int(datetime(2020, 6, 1, tzinfo=timezone.utc).timestamp())
    ratings = pl.DataFrame({
        "user_id": [1, 1, 2, 2],
        "tconst": ["tt0000000", "tt0000001", "tt0000002", "tt0000003"],
        "rating": [4.5, 2.0, 2.5, 3.0],
        "timestamp": [ts_2015, ts_2020, ts_2015, ts_2015],
    })
    ry, ly = compute_user_medians(ratings, cat, np.array([1, 2], dtype=np.int64))
    assert ry[0] == pytest.approx(2017.5)
    assert ry[1] == pytest.approx(2015.0)
    # User 1 has liked film tt0000000; user 2 has no >= 4.0 so falls back to median of all
    expected_u1_ly = float(cat.df.filter(pl.col("tconst") == "tt0000000")["year"][0])
    expected_u2_ly = float(cat.df.filter(pl.col("tconst").is_in(["tt0000002", "tt0000003"]))["year"].median())
    assert ly[0] == pytest.approx(expected_u1_ly)
    assert ly[1] == pytest.approx(expected_u2_ly)
