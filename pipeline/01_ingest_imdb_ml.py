"""Build catalog_base v0 (IMDb + MovieLens 32M links) into data/artifacts/catalog_base.parquet.

Usage: python pipeline/01_ingest_imdb_ml.py
TMDB/Wikipedia columns and doc_text are added by the next steps (contracts.md §4.1).
"""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
IMDB = ROOT / "data" / "raw" / "imdb"
LINKS = ROOT / "data" / "raw" / "ml-32m" / "links.csv"
EXTRA = ROOT / "data" / "curated" / "catalog_extra.csv"
OUT = ROOT / "data" / "artifacts" / "catalog_base.parquet"
MIN_VOTES = 5000  # popularity door; also the prior weight of the bayesian rating
# Director door: a lower threshold for directors with enough popular films.
DIRECTOR_MIN_VOTES = 100
DIRECTOR_MIN_HITS = 3
# Rating door: fewer votes are enough for well rated films.
RATED_MIN_VOTES = 2500
RATED_MIN_RATING = 7.0
TITLE_TYPES = ("movie", "tvMovie")  # Letterboxd lists TV movies too


def read_tsv(name: str, columns: list[str]) -> pl.DataFrame:
    return pl.read_csv(
        IMDB / f"{name}.tsv.gz",
        separator="\t",
        quote_char=None,
        null_values="\\N",
        columns=columns,
        infer_schema=False,
    )


def build_catalog(
    basics: pl.DataFrame,
    ratings: pl.DataFrame,
    crew: pl.DataFrame,
    names: pl.DataFrame,
    links: pl.DataFrame,
    extra: list[str] | tuple = (),
    min_votes: int = MIN_VOTES,
) -> pl.DataFrame:
    """Join the raw tables (all IMDb columns as strings) into one row per eligible movie.

    A film is eligible through any of four doors: popularity, director, rating, or the manual `extra` list.
    Listed films still need a rating, a year and an accepted title type.
    """
    rated = (
        ratings.with_columns(
            average_rating=pl.col("averageRating").cast(pl.Float32),
            num_votes=pl.col("numVotes").cast(pl.Int32),
        )
        .join(basics.filter(pl.col("titleType").is_in(TITLE_TYPES) & (pl.col("isAdult") != "1")), on="tconst")
        .filter(pl.col("startYear").is_not_null())
        .join(crew, on="tconst", how="left")
    )

    popular = pl.col("num_votes") >= min_votes
    known_directors = (
        rated.filter(popular)
        .select(nconst=pl.col("directors").str.split(","))
        .explode("nconst")
        .drop_nulls()
        .group_by("nconst")
        .len()
        .filter(pl.col("len") >= DIRECTOR_MIN_HITS)["nconst"]
    )
    by_director = (pl.col("num_votes") >= DIRECTOR_MIN_VOTES) & (
        pl.col("directors").str.split(",").list.eval(pl.element().is_in(known_directors.implode())).list.any()
    )
    by_rating = (pl.col("num_votes") >= RATED_MIN_VOTES) & (pl.col("average_rating") >= RATED_MIN_RATING)
    films = rated.filter(popular | by_director.fill_null(False) | by_rating | pl.col("tconst").is_in(list(extra)))

    # Director ids and names must keep the same order; ids without a name are dropped from both.
    directors = (
        films.select("tconst", nconst=pl.col("directors").str.split(","))
        .explode("nconst")
        .with_row_index("pos")
        .join(names.select("nconst", "primaryName"), on="nconst")
        .sort("pos")
        .group_by("tconst")
        .agg(director_ids="nconst", director_names="primaryName")
    )

    links = links.select(
        tconst="tt" + pl.col("imdbId").cast(pl.String).str.zfill(7),
        movie_id=pl.col("movieId").cast(pl.Int32),
        tmdb_id=pl.col("tmdbId").cast(pl.Int32),
    ).unique("tconst", keep="first", maintain_order=True)

    # Weighted rating: shrinks low-vote films towards the catalog mean.
    weight = pl.col("num_votes") / (pl.col("num_votes") + min_votes)
    bayes = weight * pl.col("average_rating") + (1 - weight) * pl.col("average_rating").mean()
    quartile = (pl.col("num_votes").rank("ordinal") - 1) * 4 // pl.len() + 1

    empty = pl.lit([], dtype=pl.List(pl.String))
    return (
        films.join(directors, on="tconst", how="left")
        .join(links, on="tconst", how="left")
        .with_columns(bayes=bayes)
        .select(
            "tconst",
            "movie_id",
            "tmdb_id",
            title="primaryTitle",
            original_title="originalTitle",
            year=pl.col("startYear").cast(pl.Int16),
            runtime_minutes=pl.col("runtimeMinutes").cast(pl.Int16, strict=False),
            genres=pl.col("genres").str.split(",").fill_null(empty),
            director_ids=pl.col("director_ids").fill_null(empty),
            director_names=pl.col("director_names").fill_null(empty),
            writer_ids=pl.col("writers").str.split(",").fill_null(empty),
            average_rating="average_rating",
            num_votes="num_votes",
            imdb_z=((pl.col("bayes") - pl.col("bayes").mean()) / pl.col("bayes").std()).cast(pl.Float32),
            num_votes_quartile=quartile.cast(pl.Int8),
        )
        .sort("tconst")
    )


def main() -> None:
    extra = pl.read_csv(EXTRA)["tconst"].to_list()
    catalog = build_catalog(
        read_tsv("title.basics", ["tconst", "titleType", "primaryTitle", "originalTitle",
                                  "startYear", "runtimeMinutes", "genres", "isAdult"]),
        read_tsv("title.ratings", ["tconst", "averageRating", "numVotes"]),
        read_tsv("title.crew", ["tconst", "directors", "writers"]),
        read_tsv("name.basics", ["nconst", "primaryName"]),
        pl.read_csv(LINKS, infer_schema=False),
        extra,
    )
    missing = sorted(set(extra) - set(catalog["tconst"]))
    if missing:
        print(f"not eligible from catalog_extra.csv: {missing}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_parquet(OUT)
    linked = catalog["movie_id"].drop_nulls().len()
    print(f"{catalog.height} films, {linked} with movie_id -> {OUT}")


if __name__ == "__main__":
    main()
