"""Asynchronously enrich data/artifacts/catalog_base.parquet with TMDB API data.

Caches raw TMDB JSON responses in data/cache/tmdb.sqlite so interrupted runs
resume cleanly without re-fetching already cached movies.

Usage:
    python pipeline/02_enrich_tmdb.py [--limit 20] [--region AR] [--rebuild-only]
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import httpx
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "artifacts" / "catalog_base.parquet"
CACHE_PATH = ROOT / "data" / "cache" / "tmdb.sqlite"
ENV_PATH = ROOT / ".env"
TMDB_BASE_URL = "https://api.themoviedb.org/3"

# Annual average US CPI-U (1982-84=100) for rough inflation adjustment to 2026 USD.
# Years before 1913 clamp to 1913; years after 2026 clamp to 2026.
_CPI_BY_YEAR: dict[int, float] = {
    1913: 9.9, 1914: 10.0, 1915: 10.1, 1916: 10.9, 1917: 12.8, 1918: 15.1, 1919: 17.3,
    1920: 20.0, 1921: 17.9, 1922: 16.8, 1923: 17.1, 1924: 17.1, 1925: 17.5, 1926: 17.7,
    1927: 17.4, 1928: 17.1, 1929: 17.1, 1930: 16.7, 1931: 15.2, 1932: 13.7, 1933: 13.0,
    1934: 13.4, 1935: 13.7, 1936: 13.9, 1937: 14.4, 1938: 14.1, 1939: 13.9, 1940: 14.0,
    1941: 14.7, 1942: 16.3, 1943: 17.3, 1944: 17.6, 1945: 18.0, 1946: 19.5, 1947: 22.3,
    1948: 24.1, 1949: 23.8, 1950: 24.1, 1951: 26.0, 1952: 26.5, 1953: 26.7, 1954: 26.9,
    1955: 26.8, 1956: 27.2, 1957: 28.1, 1958: 28.9, 1959: 29.1, 1960: 29.6, 1961: 29.9,
    1962: 30.2, 1963: 30.6, 1964: 31.0, 1965: 31.5, 1966: 32.4, 1967: 33.4, 1968: 34.8,
    1969: 36.7, 1970: 38.8, 1971: 40.5, 1972: 41.8, 1973: 44.4, 1974: 49.3, 1975: 53.8,
    1976: 56.9, 1977: 60.6, 1978: 65.2, 1979: 72.6, 1980: 82.4, 1981: 90.9, 1982: 96.5,
    1983: 99.6, 1984: 103.9, 1985: 107.6, 1986: 109.6, 1987: 113.6, 1988: 118.3, 1989: 124.0,
    1990: 130.7, 1991: 136.2, 1992: 140.3, 1993: 144.5, 1994: 148.2, 1995: 152.4, 1996: 156.9,
    1997: 160.5, 1998: 163.0, 1999: 166.6, 2000: 172.2, 2001: 177.1, 2002: 179.9, 2003: 184.0,
    2004: 188.9, 2005: 195.3, 2006: 201.6, 2007: 207.3, 2008: 215.3, 2009: 214.5, 2010: 218.1,
    2011: 224.9, 2012: 229.6, 2013: 233.0, 2014: 236.7, 2015: 237.0, 2016: 240.0, 2017: 245.1,
    2018: 251.1, 2019: 255.7, 2020: 258.8, 2021: 271.0, 2022: 292.7, 2023: 304.7, 2024: 313.7,
    2025: 321.5, 2026: 329.0,
}
_CPI_TARGET = _CPI_BY_YEAR[2026]


def load_tmdb_api_key(env_path: Path = ENV_PATH) -> str:
    """Load TMDB_API_KEY from environment or .env file."""
    key = os.environ.get("TMDB_API_KEY", "").strip()
    if not key and env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "TMDB_API_KEY":
                key = v.strip().strip('"').strip("'")
                break
    if not key:
        raise RuntimeError(
            "TMDB_API_KEY is missing. Copy .env.example to .env and set TMDB_API_KEY."
        )
    return key


def adjust_budget_to_2026(budget: int | float | None, year: int | None) -> float | None:
    """Adjust a nominal USD budget to 2026 USD using US CPI-U. Returns None for 0/missing."""
    if budget is None or budget <= 0 or year is None:
        return None
    clamped = max(1913, min(2026, int(year)))
    cpi = _CPI_BY_YEAR[clamped]
    return float(budget) * (_CPI_TARGET / cpi)


def extract_tmdb_fields(
    payload: dict[str, Any],
    year: int | None,
    region: str = "AR",
) -> dict[str, Any]:
    """Extract contract columns from a TMDB /movie/{id} payload."""
    raw_lang = payload.get("original_language")
    original_language = raw_lang.strip() if isinstance(raw_lang, str) and raw_lang.strip() else None

    raw_overview = payload.get("overview")
    overview = raw_overview.strip() if isinstance(raw_overview, str) and raw_overview.strip() else None

    raw_poster = payload.get("poster_path")
    poster_path = raw_poster.strip() if isinstance(raw_poster, str) and raw_poster.strip() else None

    budget_adj = adjust_budget_to_2026(payload.get("budget"), year)

    cast_list = (payload.get("credits") or {}).get("cast")
    cast_size = len(cast_list) if isinstance(cast_list, list) else None

    kw_items = (payload.get("keywords") or {}).get("keywords") or []
    tmdb_keywords = [
        kw["name"].strip()
        for kw in kw_items
        if isinstance(kw, dict) and isinstance(kw.get("name"), str) and kw["name"].strip()
    ]

    region_data = ((payload.get("watch/providers") or {}).get("results") or {}).get(region) or {}
    providers: list[str] = []
    seen_providers: set[str] = set()
    for bucket in ("flatrate", "free"):
        for item in region_data.get(bucket) or []:
            name = item.get("provider_name") if isinstance(item, dict) else None
            if isinstance(name, str) and name.strip() and name not in seen_providers:
                seen_providers.add(name)
                providers.append(name.strip())

    raw_countries = list(payload.get("origin_country") or []) + [
        c["iso_3166_1"]
        for c in (payload.get("production_countries") or [])
        if isinstance(c, dict) and isinstance(c.get("iso_3166_1"), str)
    ]
    countries = list(
        dict.fromkeys(
            c.strip().upper()
            for c in raw_countries
            if isinstance(c, str) and c.strip()
        )
    )

    return {
        "tmdb_id": int(payload["id"]) if payload.get("id") is not None else None,
        "original_language": original_language,
        "countries": countries,
        "budget_usd_adj": budget_adj,
        "cast_size": cast_size,
        "overview": overview,
        "tmdb_keywords": tmdb_keywords,
        "poster_path": poster_path,
        "providers": providers,
    }


def _init_cache(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tmdb_movies (
            tconst TEXT PRIMARY KEY,
            tmdb_id INTEGER,
            status TEXT NOT NULL,
            payload TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


class _RateLimiter:
    """Simple async spacing rate limiter."""

    def __init__(self, rate_per_sec: float) -> None:
        self._interval = 1.0 / max(rate_per_sec, 1.0)
        self._lock = asyncio.Lock()
        self._next_time = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                await asyncio.sleep(self._next_time - now)
                now = self._next_time
            self._next_time = now + self._interval


async def _get_json_with_retry(
    client: httpx.AsyncClient,
    limiter: _RateLimiter,
    url: str,
    params: dict[str, Any],
    max_retries: int = 5,
) -> tuple[int, dict[str, Any] | None]:
    for attempt in range(max_retries):
        await limiter.wait()
        try:
            resp = await client.get(url, params=params, timeout=20.0)
        except httpx.HTTPError:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(min(2.0**attempt, 16.0))
            continue

        if resp.status_code == 200:
            return 200, resp.json()
        if resp.status_code == 404:
            return 404, None
        if resp.status_code == 429 or resp.status_code >= 500:
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2.0**attempt, 20.0)
            if attempt == max_retries - 1:
                resp.raise_for_status()
            await asyncio.sleep(delay)
            continue

        resp.raise_for_status()

    return 500, None


async def _fetch_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    limiter: _RateLimiter,
    api_key: str,
    tconst: str,
    tmdb_id: int | None,
) -> tuple[str, int | None, str, str | None]:
    async with sem:
        resolved_id = tmdb_id
        if resolved_id is None:
            status, find_data = await _get_json_with_retry(
                client,
                limiter,
                f"{TMDB_BASE_URL}/find/{tconst}",
                {"api_key": api_key, "external_source": "imdb_id"},
            )
            if status != 200 or not find_data:
                return tconst, None, "not_found", None
            results = find_data.get("movie_results") or []
            if not results:
                return tconst, None, "not_found", None
            resolved_id = int(results[0]["id"])

        status, movie_data = await _get_json_with_retry(
            client,
            limiter,
            f"{TMDB_BASE_URL}/movie/{resolved_id}",
            {
                "api_key": api_key,
                "append_to_response": "keywords,credits,watch/providers",
            },
        )
        if status == 404 or movie_data is None:
            return tconst, resolved_id, "not_found", None

        return tconst, resolved_id, "ok", json.dumps(movie_data, ensure_ascii=False)


async def _enrich_missing(
    rows: list[tuple[str, int | None]],
    conn: sqlite3.Connection,
    api_key: str,
    concurrency: int,
    rate: float,
) -> None:
    if not rows:
        print("all target rows already cached in SQLite.")
        return

    sem = asyncio.Semaphore(concurrency)
    limiter = _RateLimiter(rate)
    total = len(rows)
    completed = 0
    ok_count = 0
    not_found_count = 0
    err_count = 0
    t0 = time.monotonic()

    async with httpx.AsyncClient(http2=False) as client:
        tasks = [
            asyncio.create_task(_fetch_one(client, sem, limiter, api_key, tconst, tmdb_id))
            for tconst, tmdb_id in rows
        ]
        batch: list[tuple[str, int | None, str, str | None, str]] = []
        for coro in asyncio.as_completed(tasks):
            try:
                tconst, resolved_id, status, payload_json = await coro
                now_iso = datetime.now(timezone.utc).isoformat()
                batch.append((tconst, resolved_id, status, payload_json, now_iso))
                if status == "ok":
                    ok_count += 1
                else:
                    not_found_count += 1
            except Exception as exc:
                err_count += 1
                print(f"warning: request failed ({exc!r})")

            completed += 1
            if len(batch) >= 100 or completed == total:
                if batch:
                    conn.executemany(
                        """
                        INSERT INTO tmdb_movies (tconst, tmdb_id, status, payload, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(tconst) DO UPDATE SET
                            tmdb_id=excluded.tmdb_id,
                            status=excluded.status,
                            payload=excluded.payload,
                            updated_at=excluded.updated_at
                        """,
                        batch,
                    )
                    conn.commit()
                    batch.clear()

            if completed % 250 == 0 or completed == total:
                elapsed = max(time.monotonic() - t0, 0.001)
                rps = completed / elapsed
                print(
                    f"progress: {completed}/{total} ({rps:.1f} movies/s) "
                    f"| ok={ok_count} not_found={not_found_count} errors={err_count}"
                )


def apply_cache_to_catalog(
    df: pl.DataFrame,
    conn: sqlite3.Connection,
    region: str = "AR",
) -> pl.DataFrame:
    """Merge cached TMDB payloads onto catalog_base DataFrame."""
    cached_rows = conn.execute(
        "SELECT tconst, tmdb_id, status, payload FROM tmdb_movies"
    ).fetchall()
    cache_map: dict[str, tuple[int | None, str, str | None]] = {
        tc: (tid, st, pl_json) for tc, tid, st, pl_json in cached_rows
    }

    target_cols = [
        "tmdb_id",
        "original_language",
        "countries",
        "budget_usd_adj",
        "cast_size",
        "overview",
        "tmdb_keywords",
        "poster_path",
        "providers",
    ]
    select_cols = ["tconst", "year"] + [c for c in target_cols if c in df.columns]

    updates: list[dict[str, Any]] = []
    for row in df.select(select_cols).iter_rows(named=True):
        tc = row["tconst"]
        cached = cache_map.get(tc)
        if cached and cached[1] == "ok" and cached[2]:
            payload = json.loads(cached[2])
            fields = extract_tmdb_fields(payload, row["year"], region=region)
            updates.append(
                {
                    "tconst": tc,
                    "tmdb_id": fields["tmdb_id"] if fields["tmdb_id"] is not None else row.get("tmdb_id"),
                    "original_language": fields["original_language"],
                    "countries": fields["countries"],
                    "budget_usd_adj": fields["budget_usd_adj"],
                    "cast_size": fields["cast_size"],
                    "overview": fields["overview"],
                    "tmdb_keywords": fields["tmdb_keywords"],
                    "poster_path": fields["poster_path"],
                    "providers": fields["providers"],
                }
            )
        else:
            updates.append(
                {
                    "tconst": tc,
                    "tmdb_id": row.get("tmdb_id"),
                    "original_language": row.get("original_language"),
                    "countries": row.get("countries") or [],
                    "budget_usd_adj": row.get("budget_usd_adj"),
                    "cast_size": row.get("cast_size"),
                    "overview": row.get("overview"),
                    "tmdb_keywords": row.get("tmdb_keywords") or [],
                    "poster_path": row.get("poster_path"),
                    "providers": row.get("providers") or [],
                }
            )

    upd_df = pl.DataFrame(
        updates,
        schema={
            "tconst": pl.String,
            "tmdb_id": pl.Int32,
            "original_language": pl.String,
            "countries": pl.List(pl.String),
            "budget_usd_adj": pl.Float32,
            "cast_size": pl.Int16,
            "overview": pl.String,
            "tmdb_keywords": pl.List(pl.String),
            "poster_path": pl.String,
            "providers": pl.List(pl.String),
        },
    )

    drop_cols = [c for c in target_cols if c in df.columns]
    enriched = df.drop(drop_cols).join(upd_df, on="tconst", how="left")
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich catalog_base.parquet with TMDB API.")
    parser.add_argument("--limit", type=int, default=None, help="Max uncached movies to fetch.")
    parser.add_argument("--concurrency", type=int, default=25, help="Max concurrent requests.")
    parser.add_argument("--rate", type=float, default=35.0, help="Target requests per second.")
    parser.add_argument("--region", type=str, default="AR", help="Watch provider region code.")
    parser.add_argument("--rebuild-only", action="store_true", help="Only apply SQLite cache to Parquet.")
    args = parser.parse_args()

    if not CATALOG_PATH.exists():
        raise FileNotFoundError(f"Missing {CATALOG_PATH}. Run pipeline/01_ingest_imdb_ml.py first.")

    df = pl.read_parquet(CATALOG_PATH)
    conn = _init_cache(CACHE_PATH)

    try:
        if not args.rebuild_only:
            api_key = load_tmdb_api_key()
            already_cached = {
                row[0] for row in conn.execute("SELECT tconst FROM tmdb_movies").fetchall()
            }
            pending = [
                (tc, tid)
                for tc, tid in df.select("tconst", "tmdb_id").iter_rows()
                if tc not in already_cached
            ]
            if args.limit is not None:
                pending = pending[: args.limit]
            print(
                f"catalog rows={df.height}, cached={len(already_cached)}, "
                f"fetching={len(pending)} (region={args.region})..."
            )
            asyncio.run(_enrich_missing(pending, conn, api_key, args.concurrency, args.rate))

        enriched = apply_cache_to_catalog(df, conn, region=args.region)
        assert enriched["tconst"].n_unique() == enriched.height, "tconst must remain unique"
        enriched.write_parquet(CATALOG_PATH)

        n_overview = enriched.filter(pl.col("overview").is_not_null()).height
        n_prov = enriched.filter(pl.col("providers").list.len() > 0).height
        n_kw = enriched.filter(pl.col("tmdb_keywords").list.len() > 0).height
        print(
            f"updated {CATALOG_PATH}: {enriched.height} rows | "
            f"overview={n_overview} | keywords={n_kw} | providers({args.region})={n_prov}"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
