import importlib.util
from pathlib import Path

import polars as pl

spec = importlib.util.spec_from_file_location(
    "ingest", Path(__file__).resolve().parents[1] / "pipeline" / "01_ingest_imdb_ml.py"
)
ingest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingest)


def test_build_catalog():
    basics = pl.DataFrame({
        "tconst": ["tt0000001", "tt0000002", "tt0000003", "tt0000004", "tt0000005"],
        "titleType": ["movie", "tvMovie", "tvSeries", "movie", "movie"],
        "primaryTitle": ["A", "B", "C", "D", "E"],
        "originalTitle": ["A", "Be", "C", "D", "E"],
        "startYear": ["1999", "2021", "2000", "2000", "2000"],
        "runtimeMinutes": ["100", None, "50", "90", "80"],
        "genres": ["Drama,Crime", None, "Drama", "Drama", "Drama"],
        "isAdult": ["0", "0", "0", "0", "1"],
    })
    ratings = pl.DataFrame({
        "tconst": basics["tconst"],
        "averageRating": ["8.0", "5.0", "9.0", "7.0", "7.0"],
        "numVotes": ["90000", "6000", "90000", "10", "90000"],
    })
    crew = pl.DataFrame({
        "tconst": ["tt0000001"], "directors": ["nm2,nm9,nm1"], "writers": [None],
    }, schema_overrides={"writers": pl.String})
    names = pl.DataFrame({"nconst": ["nm1", "nm2"], "primaryName": ["One", "Two"]})
    links = pl.DataFrame({"movieId": ["7"], "imdbId": ["0000001"], "tmdbId": [None]},
                         schema_overrides={"tmdbId": pl.String})

    out = ingest.build_catalog(basics, ratings, crew, names, links)

    assert out["tconst"].to_list() == ["tt0000001", "tt0000002"]
    first, second = out.to_dicts()
    assert first["director_ids"] == ["nm2", "nm1"]
    assert first["director_names"] == ["Two", "One"]
    assert first["movie_id"] == 7 and first["tmdb_id"] is None
    assert second["director_ids"] == [] and second["genres"] == [] and second["writer_ids"] == []
    assert first["imdb_z"] > second["imdb_z"]
    assert (second["num_votes_quartile"], first["num_votes_quartile"]) == (1, 3)


def test_director_and_extra_doors():
    ids = [f"tt000000{i}" for i in range(1, 8)]
    basics = pl.DataFrame({
        "tconst": ids,
        "titleType": ["movie"] * 7,
        "primaryTitle": ids,
        "originalTitle": ids,
        "startYear": ["2000"] * 7,
        "runtimeMinutes": ["90"] * 7,
        "genres": ["Drama"] * 7,
        "isAdult": ["0"] * 7,
    })
    # 1-3 make nm1 a known director; 4 enters by director, 5 is below the floor,
    # 6 has an unknown director, 7 is only in the manual list.
    ratings = pl.DataFrame({
        "tconst": ids,
        "averageRating": ["7.0"] * 5 + ["6.0", "7.0"],
        "numVotes": ["9000", "9000", "9000", "100", "99", "4000", "5"],
    })
    crew = pl.DataFrame({
        "tconst": ids,
        "directors": ["nm1", "nm1", "nm1,nm2", "nm2,nm1", "nm1", "nm2", None],
        "writers": [None] * 7,
    }, schema_overrides={"writers": pl.String})
    names = pl.DataFrame({"nconst": ["nm1"], "primaryName": ["One"]})
    links = pl.DataFrame({"movieId": ["1"], "imdbId": ["0000001"], "tmdbId": ["1"]})

    out = ingest.build_catalog(basics, ratings, crew, names, links, extra=[ids[6]])

    assert out["tconst"].to_list() == [ids[0], ids[1], ids[2], ids[3], ids[6]]


def test_rating_door():
    ids = [f"tt000000{i}" for i in range(1, 4)]
    basics = pl.DataFrame({
        "tconst": ids,
        "titleType": ["movie"] * 3,
        "primaryTitle": ids,
        "originalTitle": ids,
        "startYear": ["2000"] * 3,
        "runtimeMinutes": ["90"] * 3,
        "genres": ["Drama"] * 3,
        "isAdult": ["0"] * 3,
    })
    ratings = pl.DataFrame({"tconst": ids, "averageRating": ["7.0", "6.9", "9.0"], "numVotes": ["2500", "2500", "2499"]})
    crew = pl.DataFrame({"tconst": ids, "directors": [None] * 3, "writers": [None] * 3},
                        schema_overrides={"directors": pl.String, "writers": pl.String})
    names = pl.DataFrame({"nconst": ["nm1"], "primaryName": ["One"]})
    links = pl.DataFrame({"movieId": ["1"], "imdbId": ["0000001"], "tmdbId": ["1"]})

    out = ingest.build_catalog(basics, ratings, crew, names, links)

    assert out["tconst"].to_list() == [ids[0]]
