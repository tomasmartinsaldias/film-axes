"""Unit tests for pipeline/04_build_item_knn.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "04_build_item_knn.py"
_SPEC = importlib.util.spec_from_file_location("build_item_knn", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_build_item_knn_bounds_and_neighbors() -> None:
    # Users 1..4 agree strongly on tt1 and tt2, and disagree with tt3.
    rows = [
        {"user_id": 1, "tconst": "tt0000001", "rating": 5.0},
        {"user_id": 1, "tconst": "tt0000002", "rating": 5.0},
        {"user_id": 1, "tconst": "tt0000003", "rating": 1.0},
        {"user_id": 2, "tconst": "tt0000001", "rating": 4.5},
        {"user_id": 2, "tconst": "tt0000002", "rating": 4.5},
        {"user_id": 2, "tconst": "tt0000003", "rating": 1.5},
        {"user_id": 3, "tconst": "tt0000001", "rating": 1.0},
        {"user_id": 3, "tconst": "tt0000002", "rating": 1.0},
        {"user_id": 3, "tconst": "tt0000003", "rating": 5.0},
        {"user_id": 4, "tconst": "tt0000001", "rating": 2.0},
        {"user_id": 4, "tconst": "tt0000002", "rating": 2.0},
        {"user_id": 4, "tconst": "tt0000003", "rating": 4.5},
    ]
    df = pl.DataFrame(rows)

    knn, index = mod.build_item_knn(df, top_k=2, shrinkage=0.0, tanh_gain=2.0, batch_size=2)

    assert index == ["tt0000001", "tt0000002", "tt0000003"]
    assert knn.shape == (3, 3)
    assert knn.dtype == np.float32
    # Self-similarity must be 0.
    assert np.allclose(knn.diagonal(), 0.0)
    # Bounded in [-1, 1].
    assert knn.nnz > 0
    assert np.all((knn.data >= -1.0) & (knn.data <= 1.0))
    # tt1 and tt2 must be positive neighbors; tt3 must not be a positive neighbor of tt1.
    assert knn[0, 1] > 0.5
    assert knn[0, 2] == 0.0
    # Max neighbors per row <= top_k.
    assert np.diff(knn.indptr).max() <= 2


def test_build_item_knn_shrinkage_truncation_and_edge_cases() -> None:
    empty_knn, empty_idx = mod.build_item_knn(
        pl.DataFrame(schema={"user_id": pl.Int32, "tconst": pl.String, "rating": pl.Float32})
    )
    assert empty_knn.shape == (0, 0) and empty_idx == []

    # 4 items positively correlated for users 1..3 + zero-variance user 4; top_k=1 truncates to 1.
    rows = []
    for uid, base in ((1, 5.0), (2, 4.5), (3, 1.0)):
        for i, t in enumerate(("tt1", "tt2", "tt3", "tt4")):
            rows.append({"user_id": uid, "tconst": t, "rating": base if i < 3 else (6.0 - base)})
    rows.append({"user_id": 4, "tconst": "tt1", "rating": 3.0})
    df = pl.DataFrame(rows)

    knn_no_shrink, _ = mod.build_item_knn(df, top_k=1, shrinkage=0.0, tanh_gain=2.0)
    knn_shrunk, _ = mod.build_item_knn(df, top_k=1, shrinkage=15.0, tanh_gain=2.0)

    assert np.diff(knn_shrunk.indptr).max() <= 1
    assert knn_shrunk.max() < knn_no_shrink.max()
    assert np.all((knn_shrunk.data >= -1.0) & (knn_shrunk.data <= 1.0))
