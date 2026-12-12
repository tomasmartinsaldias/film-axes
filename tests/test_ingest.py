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
