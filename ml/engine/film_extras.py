"""Per-film plot text, franchise and production companies for the agent (offline artifacts, never required).

film_plots.parquet:  tconst, plot, plot_source ("wiki" | "tmdb"), themes_text (nullable)
film_extras.parquet: tconst, collection (nullable), companies (list[str])
Missing files give empty results, so importing and calling this never breaks the engine.
"""

from pathlib import Path

import polars as pl

PLOTS_FILE = "film_plots.parquet"
EXTRAS_FILE = "film_extras.parquet"
EXTRAS_SCHEMA = {"tconst": pl.Utf8, "collection": pl.Utf8, "companies": pl.List(pl.Utf8)}


def load_plots(data_dir: Path) -> dict[str, dict]:
    """tconst -> {"plot", "plot_source", "themes_text"}; {} if the artifact is missing."""
    path = Path(data_dir) / PLOTS_FILE
    if not path.is_file():
        return {}
    df = pl.read_parquet(path)
    return {row["tconst"]: {"plot": row["plot"], "plot_source": row["plot_source"],
                            "themes_text": row["themes_text"]} for row in df.iter_rows(named=True)}


def load_extras(data_dir: Path) -> pl.DataFrame:
    """film_extras table; an empty frame with the schema if the artifact is missing."""
    path = Path(data_dir) / EXTRAS_FILE
    if not path.is_file():
        return pl.DataFrame(schema=EXTRAS_SCHEMA)
    return pl.read_parquet(path)
