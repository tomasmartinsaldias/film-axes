import polars as pl

from ml.engine.film_extras import EXTRAS_SCHEMA, load_extras, load_plots


def test_missing_files_give_empty(tmp_path):
    assert load_plots(tmp_path) == {}
    extras = load_extras(tmp_path)
    assert extras.height == 0 and dict(extras.schema) == EXTRAS_SCHEMA


def test_roundtrip(tmp_path):
    pl.DataFrame({"tconst": ["tt1", "tt2"], "plot": ["a", "b"], "plot_source": ["wiki", "tmdb"],
                  "themes_text": ["t", None]}).write_parquet(tmp_path / "film_plots.parquet")
    pl.DataFrame({"tconst": ["tt1"], "collection": ["Star Wars"], "companies": [["Lucasfilm"]]},
                 schema=EXTRAS_SCHEMA).write_parquet(tmp_path / "film_extras.parquet")
    plots = load_plots(tmp_path)
    assert plots["tt2"] == {"plot": "b", "plot_source": "tmdb", "themes_text": None}
    assert load_extras(tmp_path)["collection"].to_list() == ["Star Wars"]
