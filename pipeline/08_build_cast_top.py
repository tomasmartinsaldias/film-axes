"""Build data/artifacts/cast_top.parquet from cached TMDB credits (with IMDb fallback).

Extracts top-billed cast names and optional tagline for every film in
catalog_7axes.parquet so the conversational copilot can filter by actor
in RAM without querying SQLite or raw files at runtime.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import polars as pl

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "data" / "artifacts"
CACHE_DIR = ROOT_DIR / "data" / "cache"
RAW_IMDB_DIR = ROOT_DIR / "data" / "raw" / "imdb"

TOP_CAST_LIMIT = 8


def _extract_tmdb_cast(
    tconsts: set[str],
    sqlite_path: Path,
    top_k: int = TOP_CAST_LIMIT,
) -> dict[str, tuple[list[str], str | None]]:
    """Read top_cast and tagline from data/cache/tmdb.sqlite for target tconsts."""
    result: dict[str, tuple[list[str], str | None]] = {}
    if not sqlite_path.exists():
        return result

    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        cur = con.execute("SELECT tconst, payload FROM tmdb_movies WHERE payload IS NOT NULL")
        for tconst, raw_payload in cur:
            if tconst not in tconsts:
                continue
            try:
                data = json.loads(raw_payload)
            except (TypeError, json.JSONDecodeError):
                continue

            cast_raw = (data.get("credits") or {}).get("cast") or []
            cast_sorted = sorted(
                (c for c in cast_raw if isinstance(c, dict) and c.get("name")),
                key=lambda c: c.get("order", 9999),
            )
            names: list[str] = []
            seen: set[str] = set()
            for member in cast_sorted:
                name = str(member["name"]).strip()
                if name and name not in seen:
                    seen.add(name)
                    names.append(name)
                if len(names) >= top_k:
                    break

            raw_tagline = data.get("tagline")
            tagline = str(raw_tagline).strip() if raw_tagline else None
            if tagline == "":
                tagline = None

            result[tconst] = (names, tagline)
    finally:
        con.close()
    return result


def _extract_imdb_fallback(
    missing_tconsts: set[str],
    imdb_dir: Path,
    top_k: int = TOP_CAST_LIMIT,
) -> dict[str, list[str]]:
    """Fallback to IMDb title.principals + name.basics for films missing TMDB cast."""
    if not missing_tconsts:
        return {}
    principals_path = imdb_dir / "title.principals.tsv.gz"
    names_path = imdb_dir / "name.basics.tsv.gz"
    if not principals_path.exists() or not names_path.exists():
        return {}

    per_title: dict[str, list[tuple[int, str]]] = {}
    needed_nconsts: set[str] = set()
    with gzip.open(principals_path, "rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            return {}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            tconst, ordering_s, nconst, category = parts[0], parts[1], parts[2], parts[3]
            if tconst not in missing_tconsts:
                continue
            if category not in ("actor", "actress", "self"):
                continue
            try:
                ordering = int(ordering_s)
            except ValueError:
                ordering = 9999
            per_title.setdefault(tconst, []).append((ordering, nconst))
            needed_nconsts.add(nconst)

    if not needed_nconsts:
        return {}

    nconst_to_name: dict[str, str] = {}
    with gzip.open(names_path, "rt", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            nconst, primary_name = parts[0], parts[1]
            if nconst in needed_nconsts and primary_name and primary_name != r"\N":
                nconst_to_name[nconst] = primary_name

    fallback: dict[str, list[str]] = {}
    for tconst, items in per_title.items():
        items.sort(key=lambda x: x[0])
        names: list[str] = []
        seen: set[str] = set()
        for _, nconst in items:
            name = nconst_to_name.get(nconst)
            if name and name not in seen:
                seen.add(name)
                names.append(name)
            if len(names) >= top_k:
                break
        if names:
            fallback[tconst] = names
    return fallback


def build_cast_top(
    catalog_path: Path = ARTIFACTS_DIR / "catalog_7axes.parquet",
    tmdb_sqlite: Path = CACHE_DIR / "tmdb.sqlite",
    imdb_dir: Path = RAW_IMDB_DIR,
    output_path: Path = ARTIFACTS_DIR / "cast_top.parquet",
    top_k: int = TOP_CAST_LIMIT,
) -> pl.DataFrame:
    """Build cast_top.parquet aligned to catalog_7axes.parquet tconst order."""
    catalog_tconsts = pl.read_parquet(catalog_path, columns=["tconst"])["tconst"].to_list()
    target_set = set(catalog_tconsts)

    tmdb_data = _extract_tmdb_cast(target_set, tmdb_sqlite, top_k=top_k)
    missing_cast = {
        tc for tc in catalog_tconsts if tc not in tmdb_data or not tmdb_data[tc][0]
    }
    imdb_fallback = _extract_imdb_fallback(missing_cast, imdb_dir, top_k=top_k)

    rows_cast: list[list[str]] = []
    rows_tagline: list[str | None] = []
    for tc in catalog_tconsts:
        cast_list, tagline = tmdb_data.get(tc, ([], None))
        if not cast_list and tc in imdb_fallback:
            cast_list = imdb_fallback[tc]
        rows_cast.append(cast_list)
        rows_tagline.append(tagline)

    out_df = pl.DataFrame(
        {
            "tconst": pl.Series("tconst", catalog_tconsts, dtype=pl.Utf8),
            "top_cast": pl.Series("top_cast", rows_cast, dtype=pl.List(pl.Utf8)),
            "tagline": pl.Series("tagline", rows_tagline, dtype=pl.Utf8),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(output_path)
    return out_df


if __name__ == "__main__":
    df = build_cast_top()
    with_cast = df.filter(pl.col("top_cast").list.len() > 0).height
    with_tagline = df.filter(pl.col("tagline").is_not_null()).height
    print(f"Wrote {df.height} rows to {ARTIFACTS_DIR / 'cast_top.parquet'}")
    print(f"Cast coverage: {with_cast}/{df.height} ({with_cast / df.height:.1%})")
    print(f"Tagline coverage: {with_tagline}/{df.height} ({with_tagline / df.height:.1%})")
