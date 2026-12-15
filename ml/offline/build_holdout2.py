"""Second MovieLens hold-out for D-143: 2,000 users never used before, and item-KNN rebuilt without them.

Reuses the original split (pipeline/01_split_eval.py) on the ratings minus the first hold-out, so the new
training set excludes both hold-outs. Nothing of the app's artifacts is touched.

    python -m ml.offline.build_holdout2
"""

import importlib.util
import json
from pathlib import Path

import polars as pl
import scipy.sparse as sp

SEED = 2026
ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "eval"
OUT_EVAL = EVAL_DIR / "holdout2"
OUT_KNN = ROOT / "data" / "artifacts" / "probes" / "holdout2"


def _pipeline(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    split, knn_mod = _pipeline("01_split_eval"), _pipeline("04_build_item_knn")
    used = pl.read_parquet(EVAL_DIR / "holdout_users.parquet")["user_id"].cast(pl.Int32)
    ratings = pl.scan_csv(split.RATINGS_PATH).filter(~pl.col("userId").cast(pl.Int32).is_in(used.to_list()))
    catalog = pl.read_parquet(split.CATALOG_PATH)
    holdout, train, profile, future = split.build_eval_splits(ratings, catalog, seed=SEED)
    split.audit_eval_splits(holdout, train, profile, future, catalog)
    assert not set(holdout["user_id"].to_list()) & set(used.to_list())
    OUT_EVAL.mkdir(parents=True, exist_ok=True)
    for name, df in (("holdout_users", holdout), ("ml_ratings_train", train), ("profile", profile), ("future", future)):
        df.write_parquet(OUT_EVAL / f"{name}.parquet")
    knn, index = knn_mod.build_item_knn(train.select("user_id", "tconst", "rating"))
    OUT_KNN.mkdir(parents=True, exist_ok=True)
    sp.save_npz(OUT_KNN / "item_knn_top50.npz", knn, compressed=True)
    (OUT_KNN / "item_knn_index.json").write_text(json.dumps(index), encoding="utf-8")
    print(f"hold-out 2: {holdout.height} users, train {train.height:,} ratings, knn nnz {knn.nnz:,}")


if __name__ == "__main__":
    main()
