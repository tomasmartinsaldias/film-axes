"""Split MovieLens 32M ratings into train and temporal hold-out evaluation sets.

Reads data/artifacts/catalog_base.parquet and data/raw/ml-32m/ratings.csv,
keeps only ratings for films in the catalog, samples 2,000 hold-out users with
at least 80 catalog ratings, and splits each hold-out user's history 80/20
chronologically into profile and future.

Usage:
    python pipeline/01_split_eval.py [--n-holdout 2000] [--min-ratings 80] [--seed 42]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "artifacts" / "catalog_base.parquet"
RATINGS_PATH = ROOT / "data" / "raw" / "ml-32m" / "ratings.csv"
EVAL_DIR = ROOT / "data" / "eval"

RATING_COLS = ("user_id", "movie_id", "tconst", "rating", "timestamp")


def build_eval_splits(
    ratings: pl.LazyFrame | pl.DataFrame,
    catalog: pl.DataFrame,
    n_holdout: int = 2000,
    min_ratings: int = 80,
    train_frac: float = 0.8,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build holdout_users, ml_ratings_train, profile, and future DataFrames."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")

    catalog_links = (
        catalog.select("tconst", pl.col("movie_id").cast(pl.Int32))
        .drop_nulls("movie_id")
        .unique("movie_id", keep="first")
    )

    ratings_lf = ratings.lazy() if isinstance(ratings, pl.DataFrame) else ratings
    catalog_ratings = (
        ratings_lf.select(
            pl.col("userId").cast(pl.Int32).alias("user_id"),
            pl.col("movieId").cast(pl.Int32).alias("movie_id"),
            pl.col("rating").cast(pl.Float32),
            pl.col("timestamp").cast(pl.Int64),
        )
        .join(catalog_links.lazy(), on="movie_id", how="inner")
        .select(*RATING_COLS)
    )

    eligible = (
        catalog_ratings.group_by("user_id")
        .len()
        .filter(pl.col("len") >= min_ratings)
        .sort("user_id")
        .collect()
    )
    if eligible.height < n_holdout:
        raise ValueError(
            f"Only {eligible.height} eligible users with >= {min_ratings} ratings; "
            f"need {n_holdout}."
        )

    holdout_users = (
        eligible.select("user_id")
        .sample(n=n_holdout, seed=seed)
        .sort("user_id")
    )

    holdout_lf = holdout_users.lazy()
    ml_ratings_train = catalog_ratings.join(holdout_lf, on="user_id", how="anti").collect()

    holdout_ranked = (
        catalog_ratings.join(holdout_lf, on="user_id", how="semi")
        .sort("user_id", "timestamp", "movie_id")
        .with_columns(
            _idx=pl.int_range(pl.len()).over("user_id"),
            _cutoff=(pl.len().over("user_id") * train_frac + 1e-9).floor().cast(pl.Int64),
        )
        .collect()
    )

    profile = holdout_ranked.filter(pl.col("_idx") < pl.col("_cutoff")).select(*RATING_COLS)
    future = holdout_ranked.filter(pl.col("_idx") >= pl.col("_cutoff")).select(*RATING_COLS)

    return holdout_users, ml_ratings_train, profile, future


def audit_eval_splits(
    holdout_users: pl.DataFrame,
    ml_ratings_train: pl.DataFrame,
    profile: pl.DataFrame,
    future: pl.DataFrame,
    catalog: pl.DataFrame,
) -> dict[str, int | float]:
    """Verify invariants on the generated splits and return summary metrics."""
    holdout_set = set(holdout_users["user_id"].to_list())
    train_overlap = ml_ratings_train.filter(pl.col("user_id").is_in(holdout_set)).height
    if train_overlap > 0:
        raise AssertionError(f"User leakage: {train_overlap} hold-out rows in train.")

    prof_max = profile.group_by("user_id").agg(pl.col("timestamp").max().alias("max_ts"))
    fut_min = future.group_by("user_id").agg(pl.col("timestamp").min().alias("min_ts"))
    temporal_violations = (
        prof_max.join(fut_min, on="user_id", how="inner")
        .filter(pl.col("max_ts") > pl.col("min_ts"))
        .height
    )
    if temporal_violations > 0:
        raise AssertionError(f"Temporal leakage in {temporal_violations} hold-out users.")

    if profile.select("user_id").n_unique() != holdout_users.height:
        raise AssertionError("Missing hold-out users in profile.")
    if future.select("user_id").n_unique() != holdout_users.height:
        raise AssertionError("Missing hold-out users in future.")

    catalog_tconsts = set(catalog["tconst"].to_list())
    for name, df in (("train", ml_ratings_train), ("profile", profile), ("future", future)):
        if df.null_count().sum_horizontal().item() > 0:
            raise AssertionError(f"Null values found in {name}.")
        outside = df.filter(~pl.col("tconst").is_in(catalog_tconsts)).height
        if outside > 0:
            raise AssertionError(f"{outside} ratings in {name} outside catalog.")

    counts = (
        pl.concat([profile.select("user_id"), future.select("user_id")])
        .group_by("user_id")
        .len()["len"]
    )
    return {
        "holdout_users": holdout_users.height,
        "train_rows": ml_ratings_train.height,
        "profile_rows": profile.height,
        "future_rows": future.height,
        "holdout_min_ratings": int(counts.min()),
        "holdout_median_ratings": float(counts.median()),
        "holdout_max_ratings": int(counts.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/eval hold-out and train splits.")
    parser.add_argument("--n-holdout", type=int, default=2000)
    parser.add_argument("--min-ratings", type=int, default=80)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    catalog = pl.read_parquet(CATALOG_PATH, columns=["tconst", "movie_id"])
    ratings_lf = pl.scan_csv(RATINGS_PATH)

    holdout_users, ml_ratings_train, profile, future = build_eval_splits(
        ratings=ratings_lf,
        catalog=catalog,
        n_holdout=args.n_holdout,
        min_ratings=args.min_ratings,
        train_frac=args.train_frac,
        seed=args.seed,
    )
    stats = audit_eval_splits(holdout_users, ml_ratings_train, profile, future, catalog)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "holdout_users.parquet": holdout_users,
        "ml_ratings_train.parquet": ml_ratings_train,
        "profile.parquet": profile,
        "future.parquet": future,
    }
    for filename, df in outputs.items():
        out_path = EVAL_DIR / filename
        df.write_parquet(out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Wrote {out_path} ({df.height:,} rows, {size_mb:.2f} MB)")

    print("Audit summary:", stats)


if __name__ == "__main__":
    main()
