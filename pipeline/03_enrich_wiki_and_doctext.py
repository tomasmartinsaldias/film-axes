"""Enrich catalog_base.parquet with Wikipedia sections, has_genome, and doc_text.

Implements Role 1 Gate 2 (contracts §4.1, doc 3 §3.1):
1. Computes ``has_genome`` and top Tag-Genome attributes from MovieLens 25M.
2. Selects up to ``--wiki-limit`` (default 5000) movies using Strategy A:
   60% without Tag Genome (sorted by num_votes desc) + 40% with Tag Genome
   (sorted by num_votes desc), filling any shortfall from the other bucket.
3. Maps ``tconst`` -> English Wikipedia title via Wikidata (P345) in batches,
   caching results in ``data/cache/wiki.sqlite``.
4. Fetches Plot, Style, Cinematography, Themes, and Reception sections via
   MediaWiki ``prop=extracts`` API, caching results in ``data/cache/wiki.sqlite``.
5. Builds ``has_wiki``, ``has_genome``, and ``doc_text`` in
   ``data/artifacts/catalog_base.parquet``.

Usage:
    python pipeline/03_enrich_wiki_and_doctext.py [--wiki-limit 5000] [--limit 20] [--rebuild-only]
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    import httpx

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "artifacts" / "catalog_base.parquet"
CACHE_PATH = ROOT / "data" / "cache" / "wiki.sqlite"
GENOME_SCORES_PATH = ROOT / "data" / "raw" / "ml-25m" / "genome-scores.csv"
GENOME_TAGS_PATH = ROOT / "data" / "raw" / "ml-25m" / "genome-tags.csv"

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "film-axes/0.1 (https://github.com/film-axes; offline-data-pipeline)"

_HEADING_RE = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.MULTILINE)
_TARGET_SECTION_KEYWORDS = (
    "plot",
    "synopsis",
    "premise",
    "style",
    "cinematography",
    "theme",
    "analysis",
    "interpretation",
    "reception",
    "critical response",
)
_EXCLUDED_SUBSECTIONS = (
    "box office",
    "home media",
    "accolades",
    "awards",
    "marketing",
    "release",
    "soundtrack",
    "cast",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_wiki_cache(db_path: Path = CACHE_PATH) -> sqlite3.Connection:
    """Create or open the SQLite cache for Wikidata links and Wikipedia extracts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS wiki_links (
            tconst TEXT PRIMARY KEY,
            wiki_title TEXT,
            status TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS wiki_articles (
            wiki_title TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            sections_json TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def select_wiki_priority_tconsts(
    df: pl.DataFrame,
    wiki_limit: int | None = None,
    no_genome_share: float = 1.0,
) -> list[str]:
    """Select up to ``wiki_limit`` tconsts (or all if ``None``).

    Reserves ``no_genome_share`` of the budget for ``has_genome == False`` movies
    sorted by ``num_votes`` descending, and the remainder for ``has_genome == True``
    movies sorted by ``num_votes`` descending. Any unused quota in one bucket is
    filled from the other bucket.
    """
    if df.is_empty() or (wiki_limit is not None and wiki_limit <= 0):
        return []

    effective_limit = df.height if wiki_limit is None else min(wiki_limit, df.height)
    no_genome_quota = int(round(effective_limit * no_genome_share))
    genome_quota = effective_limit - no_genome_quota

    no_genome_ids = (
        df.filter(~pl.col("has_genome"))
        .sort(["num_votes", "tconst"], descending=[True, False])
        ["tconst"]
        .to_list()
    )
    genome_ids = (
        df.filter(pl.col("has_genome"))
        .sort(["num_votes", "tconst"], descending=[True, False])
        ["tconst"]
        .to_list()
    )

    chosen_no_genome = no_genome_ids[:no_genome_quota]
    chosen_genome = genome_ids[:genome_quota]

    shortfall = effective_limit - (len(chosen_no_genome) + len(chosen_genome))
    if shortfall > 0:
        if len(chosen_no_genome) < no_genome_quota:
            extra = genome_ids[len(chosen_genome) : len(chosen_genome) + shortfall]
            chosen_genome.extend(extra)
        else:
            extra = no_genome_ids[len(chosen_no_genome) : len(chosen_no_genome) + shortfall]
            chosen_no_genome.extend(extra)

    return chosen_no_genome + chosen_genome


def extract_relevant_sections(
    extract_text: str,
    max_chars: int = 3500,
) -> dict[str, str]:
    """Parse MediaWiki plain-text extract and keep Plot/Style/Cinematography/Themes/Reception."""
    if not extract_text or not extract_text.strip():
        return {}

    matches = list(_HEADING_RE.finditer(extract_text))
    if not matches:
        return {}

    sections: dict[str, str] = {}
    keep_parent_level: int | None = None

    for idx, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        heading_lower = heading.lower()

        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(extract_text)
        body = extract_text[start:end].strip()

        if keep_parent_level is not None and level <= keep_parent_level:
            keep_parent_level = None

        is_excluded = any(ex in heading_lower for ex in _EXCLUDED_SUBSECTIONS)
        is_target = any(kw in heading_lower for kw in _TARGET_SECTION_KEYWORDS) and not is_excluded

        if is_target:
            keep_parent_level = level
        elif keep_parent_level is not None and not is_excluded:
            is_target = True

        if is_target and body:
            sections[heading] = body

    if not sections:
        return {}

    trimmed: dict[str, str] = {}
    used = 0
    for heading, body in sections.items():
        if used >= max_chars:
            break
        remaining = max_chars - used
        snippet = body[:remaining].rsplit(" ", 1)[0] if len(body) > remaining else body
        if not snippet:
            snippet = body[:remaining]
        trimmed[heading] = snippet.strip()
        used += len(trimmed[heading])
    return trimmed


def load_genome_summary(
    movie_ids: list[int],
    scores_path: Path = GENOME_SCORES_PATH,
    tags_path: Path = GENOME_TAGS_PATH,
    top_k: int = 12,
    min_relevance: float = 0.4,
) -> tuple[set[int], dict[int, list[str]]]:
    """Return (genome_movie_ids, {movie_id: [top_tag_names]}) from ML-25M."""
    if not movie_ids or not scores_path.exists() or not tags_path.exists():
        return set(), {}

    tags_df = pl.read_csv(tags_path)
    id_series = pl.Series("movieId", movie_ids, dtype=pl.Int64)

    filtered = (
        pl.scan_csv(scores_path)
        .filter(pl.col("movieId").is_in(id_series.implode()))
        .select("movieId", "tagId", "relevance")
        .collect()
    )
    if filtered.is_empty():
        return set(), {}

    present_ids = set(filtered["movieId"].unique().to_list())

    top_tags_df = (
        filtered.filter(pl.col("relevance") >= min_relevance)
        .sort(["movieId", "relevance"], descending=[False, True])
        .group_by("movieId", maintain_order=True)
        .head(top_k)
        .join(tags_df, on="tagId", how="left")
    )

    top_by_movie: dict[int, list[str]] = {}
    for mid, tag_list in (
        top_tags_df.group_by("movieId", maintain_order=True)
        .agg(pl.col("tag"))
        .iter_rows()
    ):
        top_by_movie[int(mid)] = [t for t in tag_list if isinstance(t, str) and t]

    return present_ids, top_by_movie


def build_doc_text(
    *,
    title: str,
    year: int,
    director_names: list[str] | None,
    genres: list[str] | None,
    tmdb_keywords: list[str] | None,
    genome_tags: list[str] | None,
    overview: str | None,
    wiki_sections: dict[str, str] | None,
) -> str:
    """Assemble the Unified Descriptive Document (doc 3 §3.1)."""
    parts: list[str] = [f"{title} ({year})"]

    if director_names:
        parts.append(f"Director: {', '.join(director_names[:4])}")
    if genres:
        parts.append(f"Genres: {', '.join(genres[:3])}")
    if tmdb_keywords:
        parts.append(f"Keywords: {', '.join(tmdb_keywords[:20])}")
    if genome_tags:
        parts.append(f"Tags: {', '.join(genome_tags[:12])}")

    summary_chunks: list[str] = []
    if overview and overview.strip():
        summary_chunks.append(overview.strip())
    if wiki_sections:
        for heading, text in wiki_sections.items():
            if text.strip():
                summary_chunks.append(f"{heading}: {text.strip()}")

    if summary_chunks:
        parts.append(" ".join(summary_chunks))

    return " | ".join(parts)


class _RateLimiter:
    """Simple async spacing rate limiter."""

    def __init__(self, rate_per_sec: float) -> None:
        self._interval = 1.0 / max(rate_per_sec, 0.5)
        self._lock = asyncio.Lock()
        self._next_time = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                await asyncio.sleep(self._next_time - now)
                now = self._next_time
            self._next_time = now + self._interval


async def _fetch_wikidata_batch(
    client: httpx.AsyncClient,
    limiter: _RateLimiter,
    tconsts: list[str],
    max_retries: int = 4,
) -> dict[str, str | None]:
    """Resolve IMDb tconsts -> English Wikipedia titles via Wikidata SPARQL."""
    import httpx

    values = " ".join(f'"{tc}"' for tc in tconsts)
    query = (
        "SELECT ?imdb ?title WHERE { "
        f"VALUES ?imdb {{ {values} }} . "
        "?item wdt:P345 ?imdb . "
        "?article schema:about ?item ; "
        "schema:isPartOf <https://en.wikipedia.org/> ; "
        "schema:name ?title . }"
    )
    resolved: dict[str, str | None] = {tc: None for tc in tconsts}

    for attempt in range(max_retries):
        await limiter.wait()
        try:
            resp = await client.post(
                WIKIDATA_SPARQL_URL,
                data={"query": query},
                headers={"Accept": "application/sparql-results+json"},
                timeout=30.0,
            )
        except httpx.HTTPError:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(min(2.0**attempt, 16.0))
            continue

        if resp.status_code == 200:
            bindings = resp.json().get("results", {}).get("bindings", [])
            for row in bindings:
                imdb_val = row.get("imdb", {}).get("value")
                title_val = row.get("title", {}).get("value")
                if imdb_val in resolved and title_val and resolved[imdb_val] is None:
                    resolved[imdb_val] = title_val
            return resolved

        if resp.status_code in (429, 502, 503, 504):
            await asyncio.sleep(min(2.0 ** (attempt + 1), 30.0))
            continue

        resp.raise_for_status()

    return resolved


async def _fetch_wikipedia_article(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    limiter: _RateLimiter,
    wiki_title: str,
    max_retries: int = 4,
) -> tuple[str, str, str | None]:
    """Fetch plain-text extract from MediaWiki API and keep relevant sections."""
    import httpx

    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "titles": wiki_title,
        "format": "json",
    }
    async with sem:
        for attempt in range(max_retries):
            await limiter.wait()
            try:
                resp = await client.get(WIKIPEDIA_API_URL, params=params, timeout=20.0)
            except httpx.HTTPError:
                if attempt == max_retries - 1:
                    return wiki_title, "error", None
                await asyncio.sleep(min(2.0**attempt, 16.0))
                continue

            if resp.status_code == 200:
                pages = (resp.json().get("query") or {}).get("pages") or {}
                for page_id, page_data in pages.items():
                    if str(page_id) == "-1" or "missing" in page_data:
                        return wiki_title, "not_found", None
                    extract = page_data.get("extract") or ""
                    sections = extract_relevant_sections(extract)
                    if not sections:
                        return wiki_title, "no_sections", None
                    return wiki_title, "ok", json.dumps(sections, ensure_ascii=False)
                return wiki_title, "not_found", None

            if resp.status_code == 429 or resp.status_code >= 500:
                await asyncio.sleep(min(2.0 ** (attempt + 1), 20.0))
                continue

            return wiki_title, "error", None

    return wiki_title, "error", None


async def _run_wiki_fetch(
    target_tconsts: list[str],
    conn: sqlite3.Connection,
    batch_size: int = 80,
    concurrency: int = 12,
    wiki_rate: float = 15.0,
) -> None:
    import httpx

    cached_links = {
        row[0]: (row[1], row[2])
        for row in conn.execute("SELECT tconst, wiki_title, status FROM wiki_links").fetchall()
    }
    pending_links = [tc for tc in target_tconsts if tc not in cached_links]

    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(headers=headers) as client:
        if pending_links:
            wd_limiter = _RateLimiter(1.5)
            print(f"Resolving {len(pending_links)} tconsts via Wikidata SPARQL...", flush=True)
            for start in range(0, len(pending_links), batch_size):
                batch = pending_links[start : start + batch_size]
                resolved = await _fetch_wikidata_batch(client, wd_limiter, batch)
                now = _utc_now()
                rows = [
                    (tc, title, "ok" if title else "not_found", now)
                    for tc, title in resolved.items()
                ]
                conn.executemany(
                    "INSERT OR REPLACE INTO wiki_links (tconst, wiki_title, status, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    rows,
                )
                conn.commit()
                for tc, title in resolved.items():
                    cached_links[tc] = (title, "ok" if title else "not_found")
                done = min(start + batch_size, len(pending_links))
                if done % (batch_size * 5) == 0 or done == len(pending_links):
                    pct = 100.0 * done / len(pending_links)
                    print(f"  wikidata {done}/{len(pending_links)} ({pct:.1f}%)", flush=True)

        titles_needed: list[str] = []
        seen_titles: set[str] = set()
        for tc in target_tconsts:
            title, status = cached_links.get(tc, (None, "not_found"))
            if status == "ok" and title and title not in seen_titles:
                seen_titles.add(title)
                titles_needed.append(title)

        cached_articles = {
            row[0]
            for row in conn.execute(
                "SELECT wiki_title FROM wiki_articles WHERE status != 'error'"
            ).fetchall()
        }
        pending_articles = [t for t in titles_needed if t not in cached_articles]

        if pending_articles:
            sem = asyncio.Semaphore(concurrency)
            mw_limiter = _RateLimiter(wiki_rate)
            print(f"Fetching {len(pending_articles)} Wikipedia articles...", flush=True)
            tasks = [
                asyncio.create_task(_fetch_wikipedia_article(client, sem, mw_limiter, title))
                for title in pending_articles
            ]
            buffer: list[tuple[str, str, str | None, str]] = []
            for idx, coro in enumerate(asyncio.as_completed(tasks), start=1):
                wiki_title, status, sections_json = await coro
                buffer.append((wiki_title, status, sections_json, _utc_now()))
                if len(buffer) >= 100:
                    conn.executemany(
                        "INSERT OR REPLACE INTO wiki_articles "
                        "(wiki_title, status, sections_json, updated_at) VALUES (?, ?, ?, ?)",
                        buffer,
                    )
                    conn.commit()
                    buffer.clear()
                if idx % 250 == 0 or idx == len(pending_articles):
                    pct = 100.0 * idx / len(pending_articles)
                    print(f"  wikipedia {idx}/{len(pending_articles)} ({pct:.1f}%)", flush=True)

            if buffer:
                conn.executemany(
                    "INSERT OR REPLACE INTO wiki_articles "
                    "(wiki_title, status, sections_json, updated_at) VALUES (?, ?, ?, ?)",
                    buffer,
                )
                conn.commit()


def apply_wiki_and_doctext(
    df: pl.DataFrame,
    conn: sqlite3.Connection,
    genome_movie_ids: set[int],
    top_tags_by_movie: dict[int, list[str]],
) -> pl.DataFrame:
    """Attach has_genome, has_wiki, and doc_text columns to catalog_base."""
    link_map = {
        row[0]: row[1]
        for row in conn.execute(
            "SELECT tconst, wiki_title FROM wiki_links WHERE status = 'ok' AND wiki_title IS NOT NULL"
        ).fetchall()
    }
    article_map: dict[str, dict[str, str]] = {}
    for title, sections_json in conn.execute(
        "SELECT wiki_title, sections_json FROM wiki_articles WHERE status = 'ok' AND sections_json IS NOT NULL"
    ).fetchall():
        article_map[title] = json.loads(sections_json)

    has_genome_col: list[bool] = []
    has_wiki_col: list[bool] = []
    doc_text_col: list[str] = []

    cols = [
        "tconst",
        "movie_id",
        "title",
        "year",
        "director_names",
        "genres",
        "tmdb_keywords",
        "overview",
    ]
    for tc, mid, title, year, directors, genres, keywords, overview in df.select(cols).iter_rows():
        has_g = mid is not None and int(mid) in genome_movie_ids
        g_tags = top_tags_by_movie.get(int(mid), []) if has_g else []

        wiki_title = link_map.get(tc)
        wiki_sections = article_map.get(wiki_title) if wiki_title else None
        has_w = bool(wiki_sections)

        doc = build_doc_text(
            title=title,
            year=int(year),
            director_names=directors,
            genres=genres,
            tmdb_keywords=keywords,
            genome_tags=g_tags,
            overview=overview,
            wiki_sections=wiki_sections,
        )

        has_genome_col.append(has_g)
        has_wiki_col.append(has_w)
        doc_text_col.append(doc)

    drop_cols = [c for c in ("has_genome", "has_wiki", "doc_text") if c in df.columns]
    base = df.drop(drop_cols) if drop_cols else df
    return base.with_columns(
        pl.Series("has_genome", has_genome_col, dtype=pl.Boolean),
        pl.Series("has_wiki", has_wiki_col, dtype=pl.Boolean),
        pl.Series("doc_text", doc_text_col, dtype=pl.String),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich catalog_base.parquet with Wikipedia sections and Unified doc_text."
    )
    parser.add_argument(
        "--wiki-limit",
        type=int,
        default=None,
        help="Target Wikipedia pool size (default: entire catalog).",
    )
    parser.add_argument(
        "--no-genome-share",
        type=float,
        default=1.0,
        help="Share of --wiki-limit reserved for movies without Tag Genome (default: 1.0, all no-genome first).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on target movies to fetch this run (for smoke testing).",
    )
    parser.add_argument("--batch-size", type=int, default=80, help="Wikidata SPARQL batch size.")
    parser.add_argument("--concurrency", type=int, default=12, help="MediaWiki concurrent requests.")
    parser.add_argument("--rate", type=float, default=15.0, help="MediaWiki requests per second.")
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Skip API calls and rebuild has_genome, has_wiki, doc_text from local cache.",
    )
    args = parser.parse_args()

    if not CATALOG_PATH.exists():
        raise FileNotFoundError(f"Missing {CATALOG_PATH}. Run pipeline/01_ingest_imdb_ml.py first.")

    df = pl.read_parquet(CATALOG_PATH)
    movie_ids = [int(m) for m in df["movie_id"].drop_nulls().to_list()]
    genome_movie_ids, top_tags_by_movie = load_genome_summary(movie_ids)

    df_with_genome_flag = df.with_columns(
        pl.col("movie_id").is_in(list(genome_movie_ids)).fill_null(False).alias("has_genome")
    )
    target_tconsts = select_wiki_priority_tconsts(
        df_with_genome_flag,
        wiki_limit=args.wiki_limit,
        no_genome_share=args.no_genome_share,
    )
    if args.limit is not None:
        target_tconsts = target_tconsts[: args.limit]

    conn = init_wiki_cache(CACHE_PATH)
    try:
        if not args.rebuild_only:
            asyncio.run(
                _run_wiki_fetch(
                    target_tconsts,
                    conn,
                    batch_size=args.batch_size,
                    concurrency=args.concurrency,
                    wiki_rate=args.rate,
                )
            )

        updated = apply_wiki_and_doctext(df, conn, genome_movie_ids, top_tags_by_movie)
        assert updated["tconst"].n_unique() == updated.height, "tconst must remain unique"
        assert updated.filter(pl.col("doc_text").str.len_chars() == 0).height == 0, "doc_text must be non-empty"
        assert (
            updated.filter(pl.col("has_genome") & pl.col("movie_id").is_null()).height == 0
        ), "has_genome requires non-null movie_id"

        updated.write_parquet(CATALOG_PATH)
        n_genome = updated.filter(pl.col("has_genome")).height
        n_wiki = updated.filter(pl.col("has_wiki")).height
        print(
            f"updated {CATALOG_PATH}: {updated.height} rows | "
            f"has_genome={n_genome} | has_wiki={n_wiki} | doc_text=100%"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
