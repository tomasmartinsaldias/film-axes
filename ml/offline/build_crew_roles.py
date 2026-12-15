"""Build the offline crew_roles.parquet artifact (D-135).

Filters principals_crew.csv to the films in catalog_7axes.parquet and the three extra crew roles
(cinematographer, editor, composer). Directors and writers already live on the catalog itself.

Usage: python -m ml.offline.build_crew_roles [--artifacts data/artifacts] [--crew data/cache/principals_crew.csv]
"""

import argparse
from pathlib import Path

import polars as pl

EXTRA_CREW_ROLES = ("cinematographer", "editor", "composer")


def build_crew_roles(crew: pl.DataFrame, catalog: pl.DataFrame) -> pl.DataFrame:
    """Filter `crew` to catalog tconsts and the 3 extra roles, deduplicating (tconst, person, role)."""
    return (
        crew.select(
            pl.col("tconst").cast(pl.String),
            pl.col("person").cast(pl.String),
            pl.col("role").cast(pl.String),
        )
        .filter(pl.col("role").is_in(EXTRA_CREW_ROLES))
        .join(catalog.select(pl.col("tconst").cast(pl.String)), on="tconst", how="semi")
        .drop_nulls()
        .unique()
        .sort(["tconst", "role", "person"])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--crew", type=Path, default=Path("data/cache/principals_crew.csv"))
    args = parser.parse_args()

    catalog = pl.read_parquet(args.artifacts / "catalog_7axes.parquet", columns=["tconst"])
    crew = pl.read_csv(args.crew)
    out_df = build_crew_roles(crew, catalog)
    out_path = args.artifacts / "crew_roles.parquet"
    out_df.write_parquet(out_path)
    counts = dict(out_df.group_by("role").len().iter_rows())
    print(f"wrote {out_path} ({out_df.height} rows): {counts}")


if __name__ == "__main__":
    main()
