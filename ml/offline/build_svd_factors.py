"""Build 64-factor PureSVD item embeddings from MovieLens training ratings (D-144).

Reads ``ml_ratings_train.parquet`` (user_id, tconst, rating), builds the raw
user x item rating matrix (same convention as ``ml.eval.baselines.train_matrix``),
runs ``randomized_svd(n_components=64, n_iter=4, random_state=42)``, and writes:
  - ``svd_item_factors.npz`` (key ``V``, shape (n_rated_films, 64), float32)
  - ``svd_item_index.json`` (aligned list of tconsts)

    python -m ml.offline.build_svd_factors
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

SVD_FACTORS = 64
SVD_N_ITER = 4
SVD_SEED = 42

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "eval"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"


def build_svd_factors(
    eval_dir: Path = EVAL_DIR,
    out_dir: Path = ARTIFACTS_DIR,
    n_components: int = SVD_FACTORS,
) -> tuple[np.ndarray, list[str]]:
    """Compute item SVD factors from ``ml_ratings_train.parquet`` and write artifacts."""
    train = pl.read_parquet(eval_dir / "ml_ratings_train.parquet", columns=["user_id", "tconst", "rating"])
    if train.is_empty():
        raise ValueError("ml_ratings_train.parquet is empty")

    _, users = np.unique(train["user_id"].to_numpy(), return_inverse=True)
    tconsts, items = np.unique(train["tconst"].to_numpy(), return_inverse=True)
    data = train["rating"].to_numpy().astype(np.float32)
    ratings = sp.csr_matrix((data, (users, items)), shape=(int(users.max()) + 1, len(tconsts)))

    _, _, vt = randomized_svd(ratings, n_components=n_components, n_iter=SVD_N_ITER, random_state=SVD_SEED)
    factors = vt.T.astype(np.float32)
    index = tconsts.tolist()

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "svd_item_factors.npz", V=factors)
    (out_dir / "svd_item_index.json").write_text(json.dumps(index), encoding="utf-8")
    return factors, index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build svd_item_factors.npz and svd_item_index.json.")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--factors", type=int, default=SVD_FACTORS)
    args = parser.parse_args()
    factors, index = build_svd_factors(args.eval_dir, args.out_dir, args.factors)
    print(f"saved svd_item_factors: shape={factors.shape}, index={len(index)}")


if __name__ == "__main__":
    main()
