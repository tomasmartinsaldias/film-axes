"""Build the 4 Sanity Profile Check critic profiles from cleaned RT reviews.

Reads:
- data/cache/rt_critics_clean.parquet
- data/artifacts/catalog_base.parquet
- data/artifacts/title_lookup.parquet

Writes:
- data/curated/critics_profiles/<slug>/{ratings.csv, reviews.csv, favorites.csv, meta.json}

Usage:
    python pipeline/07_build_critics_profiles.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.engine.copilot_session import normalize_title

CACHE_PATH = ROOT / "data" / "cache" / "rt_critics_clean.parquet"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"
OUT_DIR = ROOT / "data" / "curated" / "critics_profiles"

N_FAVORITES = 15
MIN_FAVORITE_VOTES = 5000  # D-72: recommender only serves films with >= 5000 votes
FAVORITES_SEED = 42

CRITICS_SPEC = [
    {
        "slug": "brussat",
        "critic_name": "Frederic and Mary Ann Brussat",
        "sensibility": (
            "Humanist, spiritual, and documentary-oriented critics (Spirituality & Practice); "
            "reward contemplative/empathetic cinema (soul, hope, documentary) and strongly penalize "
            "graphic violence and horror (Kill Bill Vol. 2, Dawn of the Dead)."
        ),
        "source_urls": [
            "https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset",
            "https://www.rottentomatoes.com/critics/frederic-and-mary-ann-brussat",
        ],
    },
    {
        "slug": "rob_gonsalves",
        "critic_name": "Rob Gonsalves",
        "sensibility": (
            "Auteurist and eccentric formalist/camp critic (eFilmCritic.com); "
            "rewards stylized filmmaking and audacious cult/pop experiments (Southland Tales, Spring Breakers) "
            "and rejects earnest/dark mainstream thrillers (American History X, Gone Girl)."
        ),
        "source_urls": [
            "https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset",
            "https://www.rottentomatoes.com/critics/rob-gonsalves",
        ],
    },
    {
        "slug": "tony_medley",
        "critic_name": "Tony Medley",
        "sensibility": (
            "Classical linear-narrative critic (tonymedley.com); "
            "values traditional performances and realism, and rejects ironic/meta action "
            "and stylized genre violence (Deadpool, Hot Fuzz, John Wick: Chapter 2)."
        ),
        "source_urls": [
            "https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset",
            "https://www.rottentomatoes.com/critics/tony-medley",
        ],
    },
    {
        "slug": "eric_lurio",
        "critic_name": "Eric Lurio",
        "sensibility": (
            "Mainstream adventure/comedy entertainment critic (Entertainment Insiders); "
            "favors accessible studio crowd-pleasers (Superman Returns, The Mummy, Shanghai Noon) "
            "and rejects bleak/provocative auteur cinema (Manderlay, Tideland, The Devil's Rejects)."
        ),
        "source_urls": [
            "https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset",
            "https://www.rottentomatoes.com/critics/eric-lurio",
        ],
    },
]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _verify_lookup_match(
    rows: list[dict],
    lookup_set: set[tuple[str, int]],
) -> int:
    """Count how many (Name, Year) rows match title_lookup directly (same rule as letterboxd_parser)."""
    matched = 0
    for r in rows:
        tn = normalize_title(r["Name"])
        y = int(r["Year"])
        if (tn, y) in lookup_set or (tn, y - 1) in lookup_set or (tn, y + 1) in lookup_set:
            matched += 1
    return matched


def build_profile(
    df: pl.DataFrame,
    spec: dict,
    lookup_set: set[tuple[str, int]],
    seed: int = FAVORITES_SEED,
) -> dict:
    slug = spec["slug"]
    cname = spec["critic_name"]
    cdf = df.filter(pl.col("critic_name") == cname)
    if cdf.is_empty():
        raise ValueError(f"No rows found for critic {cname!r}")

    # Select hold-out favorites: random sample (fixed seed) among 5.0-star films with >= 5000 votes.
    # Sort by tconst before sampling so the draw is deterministic regardless of input row order.
    fav_pool = cdf.filter((pl.col("rating_5") == 5.0) & (pl.col("num_votes") >= MIN_FAVORITE_VOTES)).sort("tconst")
    if fav_pool.height >= N_FAVORITES:
        fav_candidates = fav_pool.sample(n=N_FAVORITES, seed=seed)
    else:
        # Fallback to >= 4.5 if fewer than N_FAVORITES at 5.0
        fav_pool = cdf.filter((pl.col("rating_5") >= 4.5) & (pl.col("num_votes") >= MIN_FAVORITE_VOTES)).sort("tconst")
        fav_candidates = fav_pool.sample(n=min(N_FAVORITES, fav_pool.height), seed=seed)

    fav_tconsts = set(fav_candidates["tconst"].to_list())
    hist_df = cdf.filter(~pl.col("tconst").is_in(list(fav_tconsts))).sort("review_date", descending=False)

    # Assert strict hold-out separation
    assert fav_tconsts.isdisjoint(set(hist_df["tconst"].to_list())), f"Hold-out leak in {slug}"

    prof_dir = OUT_DIR / slug
    prof_dir.mkdir(parents=True, exist_ok=True)

    ratings_rows = []
    reviews_rows = []
    for row in hist_df.iter_rows(named=True):
        dt = row["review_date"] or "2020-10-31"
        name = row["cat_title"]
        year = str(int(row["cat_year"]))
        uri = f"https://www.rottentomatoes.com/{row['rotten_tomatoes_link']}"
        rating_str = f"{row['rating_5']:.1f}"
        ratings_rows.append({
            "Date": dt,
            "Name": name,
            "Year": year,
            "Letterboxd URI": uri,
            "Rating": rating_str,
        })
        reviews_rows.append({
            "Date": dt,
            "Name": name,
            "Year": year,
            "Letterboxd URI": uri,
            "Rating": rating_str,
            "Review": row["review_content"].strip(),
        })

    fav_rows = [
        {
            "Name": row["cat_title"],
            "Year": str(int(row["cat_year"])),
            "tconst": row["tconst"],
        }
        for row in fav_candidates.iter_rows(named=True)
    ]

    _write_csv(
        prof_dir / "ratings.csv",
        ["Date", "Name", "Year", "Letterboxd URI", "Rating"],
        ratings_rows,
    )
    _write_csv(
        prof_dir / "reviews.csv",
        ["Date", "Name", "Year", "Letterboxd URI", "Rating", "Review"],
        reviews_rows,
    )
    _write_csv(
        prof_dir / "favorites.csv",
        ["Name", "Year", "tconst"],
        fav_rows,
    )

    meta = {
        "slug": slug,
        "name": cname,
        "sensibility": spec["sensibility"],
        "source_urls": spec["source_urls"],
    }
    (prof_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    n_matched = _verify_lookup_match(ratings_rows, lookup_set)
    return {
        "slug": slug,
        "name": cname,
        "history_n": len(ratings_rows),
        "lookup_matched": n_matched,
        "favorites_n": len(fav_rows),
        "mean_rating": round(float(hist_df["rating_5"].mean()), 3),
        "std_rating": round(float(hist_df["rating_5"].std()), 3),
        "favorites_sample": [r["Name"] for r in fav_rows[:5]],
    }


def main() -> None:
    df = pl.read_parquet(CACHE_PATH)
    lookup = pl.read_parquet(ARTIFACTS_DIR / "title_lookup.parquet", columns=["title_norm", "year"])
    lookup_set = {(r[0], int(r[1])) for r in lookup.iter_rows()}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = [build_profile(df, spec, lookup_set) for spec in CRITICS_SPEC]
    for s in summaries:
        print(
            f"[{s['slug']}] {s['name']}: {s['history_n']} ratings/reviews "
            f"(lookup matched {s['lookup_matched']}/{s['history_n']}), "
            f"{s['favorites_n']} favorites | mean={s['mean_rating']}, std={s['std_rating']} | "
            f"favs={s['favorites_sample']}"
        )


if __name__ == "__main__":
    main()
