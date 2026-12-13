"""Unit tests for pipeline/03b_build_genome_and_titles.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import polars as pl
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "03b_build_genome_and_titles.py"
_SPEC = importlib.util.spec_from_file_location("genome_and_titles", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_build_genome_tables_filters_and_pivots() -> None:
    catalog = pl.DataFrame(
        {
            "tconst": ["tt0000001", "tt0000002"],
            "has_genome": [True, False],
        }
    )
    links_25m = pl.DataFrame(
        {
            "movieId": ["10", "20"],
            "imdbId": ["0000001", "0000002"],
        }
    )
    genome_scores = pl.DataFrame(
        {
            "movieId": [10, 10, 20, 20],
            "tagId": [1, 2, 1, 2],
            "relevance": [0.75, 0.25, 0.9, 0.1],
        }
    )
    genome_tags = pl.DataFrame({"tagId": [1, 2], "tag": ["dark", "comedy"]})

    wide, tags_out = mod.build_genome_tables(catalog, links_25m, genome_scores, genome_tags)

    assert wide.columns == ["tconst", "g_1", "g_2"]
    assert wide.height == 1
    assert wide["tconst"].to_list() == ["tt0000001"]
    assert wide["g_1"][0] == pytest.approx(0.75)
    assert wide["g_2"][0] == pytest.approx(0.25)
    assert wide.schema["g_1"] == pl.Float32

    assert tags_out.columns == ["tag_id", "tag"]
    assert tags_out["tag"].to_list() == ["dark", "comedy"]


def test_build_title_lookup_normalizes_and_prioritizes_source() -> None:
    catalog = pl.DataFrame(
        {
            "tconst": ["tt0000001", "tt0000002"],
            "title": ["Amélie", "Drive"],
            "original_title": ["Le Fabuleux Destin d'Amélie Poulain", "Drive"],
            "year": pl.Series([2001, 2011], dtype=pl.Int16),
        }
    )
    akas = pl.DataFrame(
        {
            "titleId": ["tt0000001", "tt0000001", "tt9999999"],
            "title": ["Amélie", "El fabuloso destino de Amélie Poulain", "Not In Catalog"],
        }
    )

    lookup = mod.build_title_lookup(catalog, akas)

    assert lookup.schema == {
        "title_norm": pl.String,
        "year": pl.Int16,
        "tconst": pl.String,
        "source": pl.String,
    }
    rows = {(r["title_norm"], r["tconst"]): r["source"] for r in lookup.to_dicts()}
    # Duplicate "Amélie" from primary and aka must keep "primary".
    assert rows[("amelie", "tt0000001")] == "primary"
    assert rows[("le fabuleux destin damelie poulain", "tt0000001")] == "original"
    assert rows[("el fabuloso destino de amelie poulain", "tt0000001")] == "aka"
    assert rows[("drive", "tt0000002")] == "primary"
    # Non-catalog film must be excluded.
    assert ("not in catalog", "tt9999999") not in rows
