"""Unit tests for pipeline/02_enrich_tmdb.py (no network calls)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sqlite3

import polars as pl
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "02_enrich_tmdb.py"
_SPEC = importlib.util.spec_from_file_location("enrich_tmdb", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
enrich_tmdb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(enrich_tmdb)


def test_adjust_budget_to_2026() -> None:
    assert enrich_tmdb.adjust_budget_to_2026(0, 2000) is None
    assert enrich_tmdb.adjust_budget_to_2026(None, 2000) is None
    assert enrich_tmdb.adjust_budget_to_2026(1000, None) is None

    adj_2000 = enrich_tmdb.adjust_budget_to_2026(1_000_000, 2000)
    adj_2026 = enrich_tmdb.adjust_budget_to_2026(1_000_000, 2026)
    assert adj_2000 is not None and adj_2000 > 1_800_000
    assert adj_2026 == pytest.approx(1_000_000.0)


def test_extract_tmdb_fields_ar_providers_and_dedup() -> None:
    payload = {
        "id": 550,
        "original_language": "en",
        "origin_country": ["US", " de "],
        "production_countries": [{"iso_3166_1": "de"}, {"iso_3166_1": "GB"}],
        "overview": "  An insomniac office worker.  ",
        "poster_path": "/pB8BM7pdSp6B6Ih7QZ4DrQ3PmJK.jpg",
        "budget": 63_000_000,
        "credits": {"cast": [{"name": "A"}, {"name": "B"}, {"name": "C"}]},
        "keywords": {"keywords": [{"id": 1, "name": "dual identity"}, {"id": 2, "name": "nihilism"}]},
        "watch/providers": {
            "results": {
                "AR": {
                    "flatrate": [
                        {"provider_name": "Netflix"},
                        {"provider_name": "Disney Plus"},
                    ],
                    "free": [
                        {"provider_name": "Netflix"},
                        {"provider_name": "Pluto TV"},
                    ],
                    "rent": [{"provider_name": "Apple TV"}],
                },
                "US": {"flatrate": [{"provider_name": "Hulu"}]},
            }
        },
    }
    fields = enrich_tmdb.extract_tmdb_fields(payload, year=1999, region="AR")
    assert fields["tmdb_id"] == 550
    assert fields["original_language"] == "en"
    assert fields["countries"] == ["US", "DE", "GB"]
    assert fields["overview"] == "An insomniac office worker."
    assert fields["cast_size"] == 3
    assert fields["tmdb_keywords"] == ["dual identity", "nihilism"]
    assert fields["providers"] == ["Netflix", "Disney Plus", "Pluto TV"]
    assert fields["budget_usd_adj"] is not None and fields["budget_usd_adj"] > 100_000_000


def test_apply_cache_to_catalog_preserves_schema_and_uncached() -> None:
    df = pl.DataFrame(
        {
            "tconst": ["tt0137523", "tt9999999"],
            "tmdb_id": pl.Series([None, 42], dtype=pl.Int32),
            "year": pl.Series([1999, 2024], dtype=pl.Int16),
            "original_language": pl.Series([None, None], dtype=pl.String),
            "budget_usd_adj": pl.Series([None, None], dtype=pl.Float32),
            "cast_size": pl.Series([None, None], dtype=pl.Int16),
            "overview": pl.Series([None, None], dtype=pl.String),
            "tmdb_keywords": pl.Series([[], []], dtype=pl.List(pl.String)),
            "poster_path": pl.Series([None, None], dtype=pl.String),
            "providers": pl.Series([[], []], dtype=pl.List(pl.String)),
        }
    )

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE tmdb_movies (tconst TEXT PRIMARY KEY, tmdb_id INTEGER, status TEXT, payload TEXT, updated_at TEXT)"
    )
    payload = {
        "id": 550,
        "original_language": "en",
        "origin_country": ["US"],
        "production_countries": [{"iso_3166_1": "US"}, {"iso_3166_1": "DE"}],
        "overview": "Soap maker.",
        "poster_path": "/poster.jpg",
        "budget": 0,
        "credits": {"cast": [{"name": "Ed"}]},
        "keywords": {"keywords": [{"name": "satire"}]},
        "watch/providers": {"results": {"AR": {"flatrate": [{"provider_name": "MUBI"}]}}},
    }
    conn.execute(
        "INSERT INTO tmdb_movies VALUES (?, ?, ?, ?, ?)",
        ("tt0137523", 550, "ok", json.dumps(payload), "2026-12-12T00:00:00Z"),
    )

    out = enrich_tmdb.apply_cache_to_catalog(df, conn, region="AR").sort("tconst")
    assert out["tmdb_id"].to_list() == [550, 42]
    assert out["original_language"].to_list() == ["en", None]
    assert out.schema["countries"] == pl.List(pl.String)
    assert out["countries"].to_list() == [["US", "DE"], []]
    assert out["budget_usd_adj"].to_list() == [None, None]
    assert out["cast_size"].to_list() == [1, None]
    assert out["providers"].to_list() == [["MUBI"], []]
    conn.close()
