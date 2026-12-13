"""Build item_knn_top50.npz and item_knn_index.json from ml_ratings_train.parquet.

Computes user-centered cosine similarity between items (with co-occurrence
shrinkage), keeps at most the top-50 positive neighbors per item, and applies
tanh to bound similarities in [-1, 1] (contracts.md §4.1).

Usage:
    python pipeline/04_build_item_knn.py [--top-k 50] [--shrinkage 15.0] [--tanh-gain 2.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "eval" / "ml_ratings_train.parquet"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"


def build_item_knn(
    ratings: pl.DataFrame,
    top_k: int = 50,
    shrinkage: float = 15.0,
    tanh_gain: float = 2.0,
    batch_size: int = 512,
) -> tuple[sp.csr_matrix, list[str]]:
    """Build top-K item-item similarity CSR matrix in [-1, 1] and aligned tconst index."""
    if ratings.is_empty():
        return sp.csr_matrix((0, 0), dtype=np.float32), []

    centered = ratings.select(
        pl.col("user_id"),
        pl.col("tconst"),
        (pl.col("rating") - pl.col("rating").mean().over("user_id"))
        .cast(pl.Float32)
        .alias("val"),
    )

    tconsts = centered["tconst"].unique().sort().to_list()
    tconst_to_idx = {t: i for i, t in enumerate(tconsts)}
    n_items = len(tconsts)

    user_ids = centered["user_id"].unique().sort().to_list()
    user_to_idx = {u: i for i, u in enumerate(user_ids)}
    n_users = len(user_ids)

    item_idx = centered["tconst"].replace_strict(tconst_to_idx, return_dtype=pl.Int32).to_numpy()
    user_idx = centered["user_id"].replace_strict(user_to_idx, return_dtype=pl.Int32).to_numpy()
    vals = centered["val"].to_numpy().astype(np.float32, copy=False)

    R = sp.csr_matrix((vals, (item_idx, user_idx)), shape=(n_items, n_users), dtype=np.float32)

    # Binary indicator matrix for co-occurrence counts (shrinkage against 1-user coincidences).
    ones = np.ones_like(vals, dtype=np.float32)
    R_bin = sp.csr_matrix((ones, (item_idx, user_idx)), shape=(n_items, n_users), dtype=np.float32)

    # L2-normalize each item row.
    norms = np.sqrt(R.multiply(R).sum(axis=1)).A1
    inv_norms = np.divide(
        1.0, norms, out=np.zeros_like(norms, dtype=np.float32), where=norms > 0
    ).astype(np.float32)
    R_norm = sp.diags(inv_norms) @ R

    k = min(top_k, max(0, n_items - 1))
    rows_out: list[np.ndarray] = []
    cols_out: list[np.ndarray] = []
    data_out: list[np.ndarray] = []

    if k > 0:
        RT = R_norm.T.tocsr()
        R_bin_T = R_bin.T.tocsr()
        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            b = end - start
            sim_block = (R_norm[start:end] @ RT).toarray()
            if shrinkage > 0:
                co_block = (R_bin[start:end] @ R_bin_T).toarray()
                sim_block *= co_block / (co_block + shrinkage)

            # Exclude self-similarity.
            sim_block[np.arange(b), np.arange(start, end)] = -np.inf

            # Pick top-k largest positive similarities per row.
            top_cols = np.argpartition(sim_block, -k, axis=1)[:, -k:]
            top_sims = np.take_along_axis(sim_block, top_cols, axis=1)

            for i in range(b):
                c_i = top_cols[i]
                s_i = top_sims[i]
                pos = s_i > 0
                if not np.any(pos):
                    continue
                c_pos = c_i[pos]
                s_pos = np.tanh(tanh_gain * s_i[pos]).astype(np.float32)
                order = np.argsort(-s_pos)
                rows_out.append(np.full(len(c_pos), start + i, dtype=np.int32))
                cols_out.append(c_pos[order].astype(np.int32))
                data_out.append(s_pos[order])

    if rows_out:
        knn = sp.csr_matrix(
            (np.concatenate(data_out), (np.concatenate(rows_out), np.concatenate(cols_out))),
            shape=(n_items, n_items),
            dtype=np.float32,
        )
    else:
        knn = sp.csr_matrix((n_items, n_items), dtype=np.float32)

    return knn, tconsts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build item_knn_top50.npz and item_knn_index.json.")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--shrinkage", type=float, default=15.0)
    parser.add_argument("--tanh-gain", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    ratings = pl.read_parquet(TRAIN_PATH, columns=["user_id", "tconst", "rating"])
    knn, index = build_item_knn(
        ratings,
        top_k=args.top_k,
        shrinkage=args.shrinkage,
        tanh_gain=args.tanh_gain,
        batch_size=args.batch_size,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = ARTIFACTS_DIR / "item_knn_top50.npz"
    idx_path = ARTIFACTS_DIR / "item_knn_index.json"

    sp.save_npz(npz_path, knn, compressed=True)
    idx_path.write_text(json.dumps(index), encoding="utf-8")

    size_mb = npz_path.stat().st_size / (1024 * 1024)
    max_nnz = int(np.diff(knn.indptr).max()) if knn.shape[0] > 0 else 0
    print(
        f"Wrote {npz_path} (shape={knn.shape}, nnz={knn.nnz:,}, max_row_nnz={max_nnz}, "
        f"{size_mb:.2f} MB)"
    )
    print(f"Wrote {idx_path} ({len(index):,} tconsts)")


if __name__ == "__main__":
    main()
