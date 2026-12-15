"""Build 64-factor PureSVD item embeddings from MovieLens training ratings (D-144).

Reads ``ml_ratings_train.parquet`` (user_id, tconst, rating), builds the raw
user x item rating matrix (same convention as ``ml.eval.baselines.train_matrix``),
runs ``ml.eval.baselines.item_factors`` (the procedure evaluated in D-143), and writes:
  - ``svd_item_factors.npz`` (key ``V``, shape (n_rated_films, 64), float32)
  - ``svd_item_index.json`` (aligned list of tconsts)

    python -m ml.offline.build_svd_factors
"""

import argparse
import json
from pathlib import Path

import numpy as np

SVD_FACTORS = 64

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "eval"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"


def build_svd_factors(
    eval_dir: Path = EVAL_DIR,
    out_dir: Path = ARTIFACTS_DIR,
    data_dir: Path = ARTIFACTS_DIR,
    n_components: int = SVD_FACTORS,
) -> tuple[np.ndarray, list[str]]:
    """Compute item SVD factors from ``ml_ratings_train.parquet`` and write artifacts."""
    # the exact procedure evaluated in D-143 (ml.eval.baselines): catalog-ordered columns, same seed and iterations
    from ml.engine.catalog import load_catalog
    from ml.eval import baselines

    cat = load_catalog(data_dir)
    ratings = baselines.train_matrix(cat, eval_dir)
    if not ratings.nnz:
        raise ValueError("ml_ratings_train.parquet has no ratings of catalog films")
    V = baselines.item_factors(ratings, n_components)
    rated = np.flatnonzero(np.diff(ratings.tocsc().indptr) > 0)
    factors = V[rated].astype(np.float32)
    tconsts = cat.df["tconst"].to_list()
    index = [tconsts[i] for i in rated]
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
    factors, index = build_svd_factors(args.eval_dir, args.out_dir, args.out_dir, args.factors)
    print(f"saved svd_item_factors: shape={factors.shape}, index={len(index)}")


if __name__ == "__main__":
    main()
