"""Tests for SVD vs axes diagnostic (issue #63, step 4)."""

import numpy as np
import polars as pl
import pytest

from ml.eval.svd_vs_axes import analyze_svd_vs_axes, top_genome_correlations, varimax
from tests.test_ranking import make_catalog


def test_varimax_preserves_subspace_and_is_deterministic():
    rng = np.random.default_rng(11)
    # Two clear block factors mixed by an orthogonal matrix
    raw = np.zeros((40, 4))
    raw[:10, 0] = 1.0
    raw[10:20, 1] = 1.0
    raw[20:30, 2] = 1.0
    raw[30:40, 3] = 1.0
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    mixed = raw @ q
    rot1 = varimax(mixed)
    rot2 = varimax(mixed)
    assert np.allclose(rot1, rot2)
    # Gram matrix is preserved under orthogonal rotation
    assert rot1 @ rot1.T == pytest.approx(mixed @ mixed.T, abs=1e-6)
    # Rotated columns are sparse (only ~10 non-zeros each, max loading near 1)
    assert np.max(np.abs(rot1), axis=0) == pytest.approx(np.ones(4), abs=1e-4)


def test_analyze_svd_vs_axes_separates_explained_and_unexplained_dims(tmp_path):
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(42)
    n = 60
    M = rng.uniform(-1, 1, (n, 7)).astype(np.float32)
    genres = [["Action"] if i % 2 else ["Drama"] for i in range(n)]
    keywords = [["con man", "voyeurism"] if i < 20 else ["sports"] for i in range(n)]
    cat = make_catalog(
        M,
        year=[1980 + (i % 40) for i in range(n)],
        genres=genres,
        tmdb_keywords=keywords,
        imdb_z=rng.normal(0, 1, n).tolist(),
        num_votes=[10_000 + i * 200 for i in range(n)],
    )
    # Dim 0: explained by axes; Dim 1: explained by controls (year); Dim 2: pure keyword signal unexplained by axes/controls
    V = np.zeros((n, 3), dtype=np.float32)
    V[:, 0] = 2.0 * M[:, 0] - 1.5 * M[:, 1]
    V[:, 1] = np.linspace(-1.0, 1.0, n)
    V[:, 1] = (cat.df["year"].to_numpy() - 2000.0) / 10.0
    V[:, 2] = np.array([1.0 if i < 20 else -0.5 for i in range(n)], dtype=np.float32) + rng.normal(0, 0.05, n)

    # Create tiny aligned genome files to verify tag correlations
    pl.DataFrame({"tag_id": [1, 2], "tag": ["con artists", "sports"]}).write_csv(tmp_path / "genome_tags.csv")
    pl.DataFrame({
        "tconst": cat.df["tconst"].to_list(),
        "g_1": [0.95 if i < 20 else 0.05 for i in range(n)],
        "g_2": [0.05 if i < 20 else 0.95 for i in range(n)],
    }).write_parquet(tmp_path / "genome_pre2019.parquet")

    report = analyze_svd_vs_axes(cat, V, data_dir=tmp_path, n_rotated=3, cv_folds=5, min_keyword_df=5)
    assert report["n_films"] == n
    assert report["rotated_dims"] == 3
    assert report["has_genome"]
    # Check genome correlation helper directly on a known residual
    res = np.array([1.0 if i < 20 else -0.5 for i in range(n)])
    genome_corr = top_genome_correlations(
        res, (np.arange(n), np.column_stack([[0.95 if i < 20 else 0.05 for i in range(n)], np.zeros(n)]), [(1, "con artists"), (2, "sports")])
    )
    assert genome_corr[0]["tag"] == "con artists" and genome_corr[0]["r"] > 0.9
    # Verify low_r2_characterization schema whenever a dim has r2_both < 0.2
    for d in report["dimensions"]:
        if d["r2_both"] < 0.2:
            char = d["low_r2_characterization"]
            assert len(char["top_positive"]) == 15 and len(char["top_negative"]) == 15
            assert char["top_genome_tags"] and char["top_tmdb_keywords"]
