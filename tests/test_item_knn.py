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
