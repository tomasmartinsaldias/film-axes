"""Explore and clean Kaggle Rotten Tomatoes critic reviews for Sanity Profile Check.

Reads:
- data/raw/rt_critics/rotten_tomatoes_movies.csv
- data/raw/rt_critics/rotten_tomatoes_critic_reviews.csv
- data/artifacts/catalog_base.parquet
- data/artifacts/title_lookup.parquet

Writes:
- data/cache/rt_critics_clean.parquet

Usage:
    python pipeline/06_explore_rt_critics.py
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_sanitize = importlib.import_module("pipeline.05_sanitize_public_profiles")
CatalogMatcher = _sanitize.CatalogMatcher

RAW_RT_DIR = ROOT / "data" / "raw" / "rt_critics"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"
CACHE_DIR = ROOT / "data" / "cache"

LETTER_SCALE = [
    "F-", "F", "F+",
    "E-", "E", "E+",
    "D-", "D", "D+",
    "C-", "C", "C+",
    "B-", "B", "B+",
    "A-", "A", "A+",
]
LETTER_MAP = {
    grade: round((0.5 + 4.5 * (idx / (len(LETTER_SCALE) - 1))) * 2) / 2
    for idx, grade in enumerate(LETTER_SCALE)
}
_FRAC_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)$")


def normalize_rt_score(raw: str | None) -> float | None:
    """Map RT review_score (fractions or letter grades) onto Letterboxd [0.5, 5.0] in 0.5 steps."""
    if not raw:
        return None
    s = re.sub(r"\s+", "", raw.strip().upper())
    if s in LETTER_MAP:
        return LETTER_MAP[s]
    m = _FRAC_RE.match(s)
    if not m:
        return None
    num, denom = float(m.group(1)), float(m.group(2))
    if denom <= 0 or num < 0 or num > denom:
        return None
    if denom == 5.0:
        val = max(0.5, min(5.0, num))
    else:
        val = 0.5 + 4.5 * (num / denom)
    return max(0.5, min(5.0, round(val * 2) / 2))


def extract_year(date_str: str | None) -> int | None:
    if not date_str:
        return None
    m = re.match(r"^(\d{4})", date_str.strip())
    return int(m.group(1)) if m else None


def match_rt_movies(matcher: CatalogMatcher) -> pl.DataFrame:
    movies = pl.read_csv(RAW_RT_DIR / "rotten_tomatoes_movies.csv")
    rows = []
    stage_counts: dict[str, int] = {}
    for row in movies.iter_rows(named=True):
        year = extract_year(row["original_release_date"]) or extract_year(row["streaming_release_date"])
        tc, stage = matcher.match_title_strict(row["movie_title"], year)
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        if tc is None:
            continue
        info = matcher.cat_info[tc]
        rows.append({
            "rotten_tomatoes_link": row["rotten_tomatoes_link"],
            "tconst": tc,
            "cat_title": info["title"],
            "cat_year": int(info["year"]),
            "rt_genres": row["genres"] or "",
            "match_stage": stage,
        })
    print("Movie matching summary:", stage_counts)
    print(f"Matched {len(rows)} / {movies.height} RT movies ({len(rows)/movies.height:.1%})")
    return pl.DataFrame(rows)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    matcher = CatalogMatcher(
        ARTIFACTS_DIR / "catalog_base.parquet",
        ARTIFACTS_DIR / "title_lookup.parquet",
    )
    matched_movies = match_rt_movies(matcher)

    cat_meta = pl.read_parquet(
        ARTIFACTS_DIR / "catalog_base.parquet",
        columns=["tconst", "average_rating", "num_votes", "genres", "original_language"],
    )

    reviews = pl.read_csv(RAW_RT_DIR / "rotten_tomatoes_critic_reviews.csv")
    clean = (
        reviews
        .filter(
            pl.col("critic_name").is_not_null()
            & pl.col("review_score").is_not_null()
            & pl.col("review_content").is_not_null()
            & (pl.col("review_content").str.strip_chars().str.len_chars() > 15)
        )
        .with_columns(
            pl.col("review_score")
            .map_elements(normalize_rt_score, return_dtype=pl.Float64)
            .alias("rating_5")
        )
        .filter(pl.col("rating_5").is_not_null())
        .join(matched_movies, on="rotten_tomatoes_link", how="inner")
        .join(cat_meta, on="tconst", how="left")
        .with_columns(
            (pl.col("rating_5") * 2.0 - pl.col("average_rating")).alias("residual_10")
        )
    )

    # Deduplicate same critic + same tconst (keep latest review_date)
    clean = (
        clean.sort("review_date", descending=True, nulls_last=True)
        .unique(subset=["critic_name", "tconst"], keep="first")
    )

    out_path = CACHE_DIR / "rt_critics_clean.parquet"
    clean.write_parquet(out_path)
    print(f"Saved {clean.height} clean matched reviews to {out_path}")

    # Critic summary: enough reviews + rating variance
    critics = (
        clean.group_by("critic_name")
        .agg([
            pl.len().alias("n_reviews"),
            pl.col("rating_5").mean().alias("mean_r"),
            pl.col("rating_5").std().alias("std_r"),
            pl.col("residual_10").mean().alias("mean_res"),
            pl.col("residual_10").std().alias("std_res"),
            pl.col("num_votes").median().alias("med_votes"),
            pl.col("cat_year").median().alias("med_year"),
            (pl.col("original_language") != "en").mean().alias("frac_non_en"),
            pl.col("publisher_name").first().alias("publisher"),
            pl.col("top_critic").any().alias("top_critic"),
        ])
        .filter((pl.col("n_reviews") >= 250) & (pl.col("std_r") >= 0.85))
        .sort("n_reviews", descending=True)
    )
    print(f"\nCandidate critics (>=250 reviews, std>=0.85): {critics.height}")
    print(critics.head(35))


if __name__ == "__main__":
    main()
