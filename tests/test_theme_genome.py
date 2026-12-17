"""Tests for curated Genome tags in theme search (D-183, #119)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse

from contracts.schemas import Filters, UserVector
from ml.engine.catalog import AXIS_COLUMNS, Catalog, load_catalog
from ml.engine.reranker_explainer import THEME_GENOME_WEIGHT, _theme_retrieval, rank_candidates
from ml.offline.curate_genome_tags import curate_tags


def test_theme_genome_weight_default_is_d184() -> None:
    assert THEME_GENOME_WEIGHT == 0.20


def test_curate_tags_applies_all_data_rules() -> None:
    n_real = 40
    n_imp = 20
    n = n_real + n_imp
    has_real = np.array([True] * n_real + [False] * n_imp)
    rng = np.random.default_rng(7)
    imdb_z = np.tile([-1.0, 1.0], n // 2).astype(np.float32)

    tags = np.array(["valid_tone", "low_oof", "praise_tag", "kurosawa", "rare_tag"])
    values = rng.uniform(0.05, 0.25, size=(n, len(tags))).astype(np.float16)

    # valid_tone: 30 real films >= 0.5, balanced across imdb_z = -1 and +1
    values[:30, 0] = 0.80

    # low_oof: fails oof_pearson_short < 0.45
    values[:30, 1] = 0.80
    # praise_tag: strongly correlated with imdb_z
    values[:, 2] = np.clip((imdb_z + 2.0) / 4.0, 0.0, 1.0).astype(np.float16)
    # kurosawa: 30 real films >= 0.5, top-10 all directed by "Akira Kurosawa"
    values[:30, 3] = 0.70
    values[:10, 3] = 0.99
    # rare_tag: only 5 real films >= 0.5
    values[:5, 4] = 0.90

    oof_short = np.array([0.60, 0.30, 0.60, 0.60, 0.60], dtype=np.float32)
    directors = [["Akira Kurosawa"] if i < 10 else ["Someone Else"] for i in range(n)]

    res = curate_tags(tags, values, has_real, oof_short, imdb_z, directors)
    assert res["tags"] == ["valid_tone"]
    assert res["counts"]["dropped_a"] == 1
    assert res["counts"]["dropped_b"] == 1
    assert res["counts"]["dropped_c1"] == 1
    assert res["counts"]["dropped_c2"] == 1


def test_load_catalog_without_genome_full_falls_back_gracefully() -> None:
    cat = load_catalog(Path("data/mocks"))
    assert cat.genome_z is None
    assert cat.genome_tags == ()
    user = UserVector(u=[0.1] * 7, source="coldstart", anchors_pool=[], seen=[])
    lanes = rank_candidates(user, cat, Filters(theme="claustrophobic"), k=5)
    assert len(lanes.optimal) <= 5


def test_load_catalog_with_genome_full_standardizes_separately(tmp_path: Path) -> None:
    n = 10
    df = pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(n)],
        "movie_id": list(range(1, n + 1)),
        "title": [f"Film {i}" for i in range(n)],
        "original_title": [f"Film {i}" for i in range(n)],
        "year": [2000] * 5 + [2022] * 5,
        "runtime_minutes": [100] * n,
        "genres": [["Drama"]] * n,
        "director_ids": [["nm0000001"]] * n,
        "director_names": [["Jane Doe"]] * n,
        "writer_ids": [["nm0000002"]] * n,
        "average_rating": [7.0] * n,
        "num_votes": [10_000] * n,
        "imdb_z": [0.0] * n,
        "num_votes_quartile": [2] * n,
        "original_language": ["en"] * n,
        "budget_usd_adj": [1e6] * n,
        "cast_size": [10] * n,
        "overview": ["A quiet tense room."] * n,
        "tmdb_keywords": [["claustrophobic"]] * n,
        "poster_path": [None] * n,
        "providers": [["Netflix"]] * n,
        "has_genome": [True] * 5 + [False] * 5,
        "has_wiki": [True] * n,
        "polarization": [0.2] * n,
        "axes_source": ["genome"] * 5 + ["imputed"] * 5,
        **{col: [0.0] * n for col in AXIS_COLUMNS},
    })
    df.write_parquet(tmp_path / "catalog_7axes.parquet")

    # Imputed rows (last 5) have smaller variance around 0.2, real rows (first 5) around 0.5
    vals = np.zeros((n, 2), dtype=np.float16)
    vals[:5, 0] = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float16)
    vals[5:, 0] = np.array([0.16, 0.18, 0.20, 0.22, 0.24], dtype=np.float16)
    vals[:, 1] = 0.5
    np.savez(
        tmp_path / "genome_full.npz",
        tconst=np.array([f"tt{i:07d}" for i in range(n)]),
        tags=np.array(["claustrophobic", "meditative"]),
        values=vals,
        has_real=np.array([True] * 5 + [False] * 5),
        oof_pearson=np.array([0.7, 0.7], dtype=np.float32),
        oof_pearson_short=np.array([0.6, 0.6], dtype=np.float32),
    )

    cat = load_catalog(tmp_path)
    assert cat.genome_z is not None
    assert cat.genome_z.dtype == np.float16
    assert cat.genome_z.shape[0] == n
    # In column 0 ("claustrophobic"), both the max real film (row 4) and max imputed film (row 9)
    # should get the same standardized z-score (~1.414) despite shrinkage!
    c0 = list(cat.genome_tags).index("claustrophobic")
    assert np.isclose(float(cat.genome_z[4, c0]), float(cat.genome_z[9, c0]), atol=0.05)


def test_zero_genome_weight_reproduces_baseline_exactly(monkeypatch) -> None:
    cat_base = load_catalog(Path("data/mocks"))
    n = cat_base.df.height
    cat_with_genome = Catalog(
        df=cat_base.df,
        M=cat_base.M,
        idx=cat_base.idx,
        knn=scipy.sparse.csr_matrix(cat_base.knn),
        lookup=cat_base.lookup,
        D=cat_base.D,
        bank=cat_base.bank,
        sigma0=cat_base.sigma0,
        archetypes=cat_base.archetypes,
        pop_mean=cat_base.pop_mean,
        crew_roles=cat_base.crew_roles,
        svd=cat_base.svd,
        subs=cat_base.subs,
        genome_tags=("claustrophobic", "meditative"),
        genome_z=np.ones((n, 2), dtype=np.float16),
    )
    monkeypatch.setattr(
        "ml.engine.reranker_explainer.encode_texts",
        lambda texts, max_chunks=None: np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384.0),
    )

    mask = np.ones(n, dtype=bool)
    f = Filters(theme="claustrophobic")
    n0, w0, r0 = _theme_retrieval(cat_base, f, mask, genome_weight=0.0)
    n1, w1, r1 = _theme_retrieval(cat_with_genome, f, mask, genome_weight=0.0)
    assert np.array_equal(n0, n1)
    assert np.array_equal(w0, w1)
    assert (r0 is None and r1 is None) or np.array_equal(r0, r1)


def test_positive_genome_weight_boosts_matching_tag_film(monkeypatch) -> None:
    cat = load_catalog(Path("data/mocks"))
    n = cat.df.height
    cat.D = np.zeros((n, 384), dtype=np.float16)
    cat.genome_tags = ("claustrophobic", "meditative")
    z = np.zeros((n, 2), dtype=np.float16)
    z[0, 0] = 3.0  # row 0 strongly matches "claustrophobic"
    cat.genome_z = z

    def _fake_encode(texts, max_chunks=None):
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for i, t in enumerate(texts):
            if "claustrophobic" in t.lower():
                out[i, 0] = 1.0
            else:
                out[i, 1] = 1.0
        return out

    monkeypatch.setattr("ml.engine.reranker_explainer.encode_texts", _fake_encode)
    monkeypatch.setattr("ml.engine.catalog.Catalog.genome_tag_embeddings", _fake_encode(list(cat.genome_tags)))

    # Ensure lexical similarity is non-zero for at least one row so retrieval activates
    first_title = str(cat.df["title"][1])
    mask = np.ones(n, dtype=bool)
    f = Filters(theme=f"claustrophobic {first_title}")
    _, _, rel_a = _theme_retrieval(cat, f, mask, genome_weight=0.0)
    _, _, rel_b = _theme_retrieval(cat, f, mask, genome_weight=0.20)
    assert rel_a is not None and rel_b is not None
    assert rel_b[0] > rel_a[0]


def test_load_catalog_handles_reordered_partial_genome(tmp_path: Path) -> None:
    n = 6
    df = pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(n)],
        "movie_id": list(range(1, n + 1)),
        "title": [f"Film {i}" for i in range(n)],
        "original_title": [f"Film {i}" for i in range(n)],
        "year": [2000] * 3 + [2022] * 3,
        "runtime_minutes": [100] * n,
        "genres": [["Drama"]] * n,
        "director_ids": [["nm0000001"]] * n,
        "director_names": [["Jane Doe"]] * n,
        "writer_ids": [["nm0000002"]] * n,
        "average_rating": [7.0] * n,
        "num_votes": [10_000] * n,
        "imdb_z": [0.0] * n,
        "num_votes_quartile": [2] * n,
        "original_language": ["en"] * n,
        "budget_usd_adj": [1e6] * n,
        "cast_size": [10] * n,
        "overview": ["A quiet tense room."] * n,
        "tmdb_keywords": [["claustrophobic"]] * n,
        "poster_path": [None] * n,
        "providers": [["Netflix"]] * n,
        "has_genome": [True] * 3 + [False] * 3,
        "has_wiki": [True] * n,
        "polarization": [0.2] * n,
        "axes_source": ["genome"] * 3 + ["imputed"] * 3,
        **{col: [0.0] * n for col in AXIS_COLUMNS},
    })
    df.write_parquet(tmp_path / "catalog_7axes.parquet")

    # Partial (4 of 6) and reversed order
    np.savez(
        tmp_path / "genome_full.npz",
        tconst=np.array(["tt0000004", "tt0000003", "tt0000001", "tt0000000"]),
        tags=np.array(["claustrophobic"]),
        values=np.array([[0.8], [0.2], [0.9], [0.1]], dtype=np.float16),
        has_real=np.array([False, False, True, True]),
        oof_pearson=np.array([0.7], dtype=np.float32),
        oof_pearson_short=np.array([0.6], dtype=np.float32),
    )

    cat = load_catalog(tmp_path)
    assert cat.genome_z is not None
    # Missing rows (2 and 5) stay 0.0; row 1 (> row 0) > 0 and row 4 (> row 3) > 0
    assert float(cat.genome_z[2, 0]) == 0.0
    assert float(cat.genome_z[5, 0]) == 0.0
    assert float(cat.genome_z[1, 0]) > 0.0 > float(cat.genome_z[0, 0])
    assert float(cat.genome_z[4, 0]) > 0.0 > float(cat.genome_z[3, 0])
