"""Build genome_pre2019.parquet, genome_tags.csv, and title_lookup.parquet.

Reads:
- data/artifacts/catalog_base.parquet
- data/raw/ml-25m/genome-scores.csv, genome-tags.csv, links.csv
- data/raw/imdb/title.akas.tsv.gz

Writes (contracts.md §4.1):
- data/artifacts/genome_pre2019.parquet
- data/artifacts/genome_tags.csv
- data/artifacts/title_lookup.parquet

Usage:
    python pipeline/03b_build_genome_and_titles.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.engine.copilot_session import normalize_title

CATALOG_PATH = ROOT / "data" / "artifacts" / "catalog_base.parquet"
ML25_DIR = ROOT / "data" / "raw" / "ml-25m"
AKAS_PATH = ROOT / "data" / "raw" / "imdb" / "title.akas.tsv.gz"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"

_SOURCE_PRIORITY = {"primary": 0, "original": 1, "aka": 2}


def build_genome_tables(
    catalog: pl.DataFrame,
    links_25m: pl.DataFrame,
    genome_scores: pl.LazyFrame | pl.DataFrame,
    genome_tags: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build wide genome_pre2019 (tconst + g_<tagId>) and genome_tags (tag_id, tag)."""
    genome_catalog = (
        catalog.filter(pl.col("has_genome"))
        .select("tconst")
        .unique("tconst")
    )
    links_clean = (
        links_25m.select(
            pl.col("movieId").cast(pl.Int32),
            tconst="tt" + pl.col("imdbId").cast(pl.String).str.zfill(7),
        )
        .join(genome_catalog, on="tconst", how="inner")
        .unique("tconst", keep="first")
    )

    scores_lf = genome_scores.lazy() if isinstance(genome_scores, pl.DataFrame) else genome_scores
    filtered = (
        scores_lf.select(
            pl.col("movieId").cast(pl.Int32),
            pl.col("tagId").cast(pl.Int32),
            pl.col("relevance").cast(pl.Float32),
        )
        .join(links_clean.lazy(), on="movieId", how="inner")
        .select("tconst", "tagId", "relevance")
        .collect()
    )

    tag_ids = sorted(genome_tags["tagId"].cast(pl.Int32).to_list())
    wide = filtered.pivot(on="tagId", index="tconst", values="relevance")

    tag_cols = [f"g_{tid}" for tid in tag_ids]
    rename_map = {str(tid): f"g_{tid}" for tid in tag_ids if str(tid) in wide.columns}
    wide = wide.rename(rename_map)

    missing_cols = [pl.lit(None, dtype=pl.Float32).alias(c) for c in tag_cols if c not in wide.columns]
    if missing_cols:
        wide = wide.with_columns(missing_cols)

    wide = (
        wide.select("tconst", *[pl.col(c).cast(pl.Float32) for c in tag_cols])
        .sort("tconst")
    )

    tags_out = (
        genome_tags.select(
            pl.col("tagId").cast(pl.Int32).alias("tag_id"),
            pl.col("tag").cast(pl.String),
        )
        .sort("tag_id")
    )
    return wide, tags_out


def build_title_lookup(
    catalog: pl.DataFrame,
    akas: pl.LazyFrame | pl.DataFrame,
) -> pl.DataFrame:
    """Build title_lookup (title_norm, year, tconst, source) using normalize_title."""
    base = catalog.select(
        pl.col("tconst").cast(pl.String),
        pl.col("year").cast(pl.Int16),
        pl.col("title").cast(pl.String),
        pl.col("original_title").cast(pl.String),
    )

    primary_df = base.select(
        pl.col("title").alias("raw_title"),
        "year",
        "tconst",
        pl.lit("primary").alias("source"),
    )
    original_df = base.select(
        pl.col("original_title").alias("raw_title"),
        "year",
        "tconst",
        pl.lit("original").alias("source"),
    )

    akas_lf = akas.lazy() if isinstance(akas, pl.DataFrame) else akas
    akas_df = (
        akas_lf.select(
            pl.col("titleId").cast(pl.String).alias("tconst"),
            pl.col("title").cast(pl.String).alias("raw_title"),
        )
        .join(base.select("tconst", "year").lazy(), on="tconst", how="inner")
        .select("raw_title", "year", "tconst", pl.lit("aka").alias("source"))
        .collect()
    )

    combined = (
        pl.concat([primary_df, original_df, akas_df])
        .drop_nulls("raw_title")
        .with_columns(
            title_norm=pl.col("raw_title").map_elements(normalize_title, return_dtype=pl.String),
            _prio=pl.col("source").replace_strict(_SOURCE_PRIORITY, default=3, return_dtype=pl.Int8),
        )
        .filter(pl.col("title_norm") != "")
        .sort("_prio", "title_norm", "year", "tconst")
        .unique(subset=["title_norm", "year", "tconst"], keep="first", maintain_order=True)
        .select(
            pl.col("title_norm").cast(pl.String),
            pl.col("year").cast(pl.Int16),
            pl.col("tconst").cast(pl.String),
            pl.col("source").cast(pl.String),
        )
        .sort("title_norm", "year", "tconst")
    )
    return combined


def main() -> None:
    catalog = pl.read_parquet(
        CATALOG_PATH,
        columns=["tconst", "title", "original_title", "year", "has_genome"],
    )
    links_25m = pl.read_csv(ML25_DIR / "links.csv", infer_schema=False)
    genome_scores = pl.scan_csv(ML25_DIR / "genome-scores.csv")
    genome_tags = pl.read_csv(ML25_DIR / "genome-tags.csv")

    genome_wide, tags_out = build_genome_tables(catalog, links_25m, genome_scores, genome_tags)

    akas_lf = pl.scan_csv(
        AKAS_PATH,
        separator="\t",
        quote_char=None,
        null_values="\\N",
        infer_schema=False,
    )
    title_lookup = build_title_lookup(catalog, akas_lf)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    genome_path = ARTIFACTS_DIR / "genome_pre2019.parquet"
    tags_path = ARTIFACTS_DIR / "genome_tags.csv"
    lookup_path = ARTIFACTS_DIR / "title_lookup.parquet"

    genome_wide.write_parquet(genome_path)
    tags_out.write_csv(tags_path)
    title_lookup.write_parquet(lookup_path)

    print(
        f"Wrote {genome_path} ({genome_wide.height:,} rows, {genome_wide.width - 1} tags, "
        f"{genome_path.stat().st_size / (1024 * 1024):.2f} MB)"
    )
    print(f"Wrote {tags_path} ({tags_out.height:,} rows)")
    print(
        f"Wrote {lookup_path} ({title_lookup.height:,} rows, "
        f"{lookup_path.stat().st_size / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
