"""Unit tests for pipeline/01_split_eval.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import polars as pl
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "01_split_eval.py"
_SPEC = importlib.util.spec_from_file_location("split_eval", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
split_eval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(split_eval)


def _make_synthetic_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    catalog = pl.DataFrame(
        {
            "tconst": [f"tt00000{i:02d}" for i in range(1, 13)],
            "movie_id": pl.Series(list(range(1, 13)), dtype=pl.Int32),
        }
    )
    rows: list[dict[str, object]] = []
    # Users 1, 2, 3 have 10 catalog ratings each (+ 1 non-catalog rating movieId=999).
    for uid in (1, 2, 3):
        for step in range(10):
            rows.append(
                {
                    "userId": uid,
                    "movieId": step + 1,
                    "rating": 3.5 + (step % 3) * 0.5,
                    "timestamp": 1_000_000 + (9 - step) * 100,  # intentionally unsorted
                }
            )
        rows.append({"userId": uid, "movieId": 999, "rating": 5.0, "timestamp": 2_000_000})

    # User 4 has only 5 catalog ratings -> ineligible for hold-out, goes to train.
    for step in range(5):
        rows.append(
            {
                "userId": 4,
                "movieId": step + 1,
                "rating": 4.0,
                "timestamp": 1_000_000 + step * 100,
            }
        )

    return pl.DataFrame(rows), catalog


def test_build_eval_splits_temporal_and_no_leakage() -> None:
    ratings, catalog = _make_synthetic_data()
    holdout, train, profile, future = split_eval.build_eval_splits(
        ratings=ratings,
        catalog=catalog,
        n_holdout=2,
        min_ratings=10,
        train_frac=0.8,
        seed=42,
    )

    assert holdout.height == 2
    assert set(holdout["user_id"].to_list()).issubset({1, 2, 3})

    # Non-catalog movieId=999 must be excluded everywhere.
    assert 999 not in train["movie_id"].to_list()
    assert 999 not in profile["movie_id"].to_list()
    assert 999 not in future["movie_id"].to_list()

    # 80/20 split of 10 ratings per hold-out user => 8 profile + 2 future each.
    assert profile.height == 16
    assert future.height == 4
    # 1 eligible user left (10 rows) + user 4 (5 rows) = 15 train rows.
    assert train.height == 15

    stats = split_eval.audit_eval_splits(holdout, train, profile, future, catalog)
    assert stats["holdout_min_ratings"] == 10
    assert stats["holdout_max_ratings"] == 10


def test_build_eval_splits_raises_when_not_enough_eligible() -> None:
    ratings, catalog = _make_synthetic_data()
    with pytest.raises(ValueError, match="Only 3 eligible users"):
        split_eval.build_eval_splits(
            ratings=ratings,
            catalog=catalog,
            n_holdout=4,
            min_ratings=10,
        )
