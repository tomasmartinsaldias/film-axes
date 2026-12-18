"""Build the offline person_names.parquet artifact (D-254).

Reads IMDb name.basics.tsv.gz (nconst, primaryName) and keeps the people who appear in the catalog's crew:
directors and writers (catalog_7axes.parquet) plus the extra roles in crew_roles.parquet. Local artifact, not versioned.

Usage: python -m ml.offline.build_person_names [--artifacts data/artifacts] [--names data/raw/imdb/name.basics.tsv.gz]
"""

import argparse
from pathlib import Path

import polars as pl


def catalog_people(catalog: pl.DataFrame, crew_roles: pl.DataFrame) -> pl.DataFrame:
    """Unique person ids (column `person`) across director_ids, writer_ids and crew_roles."""
    parts = [crew_roles.select(pl.col("person").cast(pl.String))]
    for col in ("director_ids", "writer_ids"):
        if col in catalog.columns:
            parts.append(catalog.select(pl.col(col).explode().alias("person")).drop_nulls())
    return pl.concat(parts).unique()


def build_person_names(names: pl.LazyFrame, people: pl.DataFrame) -> pl.DataFrame:
    """`names` has nconst, primaryName; returns (person, name) for the people present, one row each."""
    return (
        names.select(pl.col("nconst").alias("person"), pl.col("primaryName").alias("name"))
        .join(people.lazy(), on="person", how="semi")
        .filter(pl.col("name").is_not_null() & (pl.col("name") != "\\N"))
        .unique(subset="person", keep="first")
        .sort("person")
        .collect(engine="streaming")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--names", type=Path, default=Path("data/raw/imdb/name.basics.tsv.gz"))
    args = parser.parse_args()

    catalog = pl.read_parquet(args.artifacts / "catalog_7axes.parquet")
    crew_path = args.artifacts / "crew_roles.parquet"
    crew_roles = pl.read_parquet(crew_path) if crew_path.exists() else pl.DataFrame(schema={"person": pl.String})
    people = catalog_people(catalog, crew_roles)
    names = pl.scan_csv(args.names, separator="\t", quote_char=None, infer_schema=False, null_values=["\\N"])
    out = build_person_names(names, people)
    out_path = args.artifacts / "person_names.parquet"
    out.write_parquet(out_path)
    print(f"wrote {out_path} ({out.height} of {people.height} people)")


if __name__ == "__main__":
    main()
