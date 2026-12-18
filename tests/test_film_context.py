from types import SimpleNamespace

import polars as pl

from ml.engine.review_words import build_film_context, tokenize


def test_build_film_context_collection_names_and_akas(tmp_path):
    pl.DataFrame({"tconst": ["tt1", "tt2"], "collection": ["Apes", None], "companies": [[], []]}).write_parquet(
        tmp_path / "film_extras.parquet")
    df = pl.DataFrame({"tconst": ["tt1", "tt2"], "title": ["Planet of the Apes", "Other"],
                       "overview": ["Astronauts land.", None], "tmdb_keywords": [["ape"], None],
                       "director_names": [["Franklin Schaffner"], None]})
    lookup = pl.DataFrame({"title_norm": ["el planeta de los simios"], "year": [1968], "tconst": ["tt1"], "source": ["aka"]})
    cat = SimpleNamespace(df=df, data_dir=tmp_path, lookup=lookup, cast_by_tconst={"tt1": (["Charlton Heston"], None)})
    film_text, names, collection = build_film_context(cat)
    assert collection == {"tt1": "Apes"}
    assert {"franklin", "schaffner", "charlton", "heston"} <= names
    assert {"planet", "apes"} <= names and set(tokenize("simios")) <= set(tokenize(film_text["tt1"]))
    assert "Astronauts" in film_text["tt1"] and "ape" in film_text["tt1"] and "simios" not in film_text["tt2"]
