"""Tests for pipeline/03_enrich_wiki_and_doctext.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import polars as pl

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "enrich_wiki_and_doctext",
        ROOT / "pipeline" / "03_enrich_wiki_and_doctext.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["enrich_wiki_and_doctext"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_strategy_a_priority_selection_quota_and_shortfall() -> None:
    mod = _load_module()
    df = pl.DataFrame(
        {
            "tconst": [f"tt{i:07d}" for i in range(10)],
            "has_genome": [False, False, False, False, True, True, True, True, True, True],
            "num_votes": [100, 500, 300, 200, 900, 400, 800, 700, 600, 50],
        }
    )

    selected = mod.select_wiki_priority_tconsts(df, wiki_limit=5, no_genome_share=0.6)
    # 60% of 5 = 3 without genome (top 3: tt0000001=500, tt0000002=300, tt0000003=200)
    # 40% of 5 = 2 with genome (top 2: tt0000004=900, tt0000006=800)
    assert selected == ["tt0000001", "tt0000002", "tt0000003", "tt0000004", "tt0000006"]

    # Shortfall in no_genome bucket (only 4 available, quota 6) fills from genome bucket
    selected_fill = mod.select_wiki_priority_tconsts(df, wiki_limit=10, no_genome_share=0.6)
    assert len(selected_fill) == 10
    assert len(set(selected_fill)) == 10

    # Full catalog with no_genome_share=1.0: all without genome (votes desc), then all with genome (votes desc)
    selected_all = mod.select_wiki_priority_tconsts(df, wiki_limit=None, no_genome_share=1.0)
    assert selected_all == [
        "tt0000001",  # no genome, 500
        "tt0000002",  # no genome, 300
        "tt0000003",  # no genome, 200
        "tt0000000",  # no genome, 100
        "tt0000004",  # genome, 900
        "tt0000006",  # genome, 800
        "tt0000007",  # genome, 700
        "tt0000008",  # genome, 600
        "tt0000005",  # genome, 400
        "tt0000009",  # genome, 50
    ]


def test_extract_relevant_sections_filters_and_keeps_subsections() -> None:
    mod = _load_module()
    sample = (
        "Lead paragraph ignored.\n\n"
        "== Plot ==\nA detective investigates a mystery.\n\n"
        "== Cast ==\nActor A as Detective.\n\n"
        "== Style ==\nLong tracking shots and chiaroscuro lighting.\n\n"
        "=== Cinematography ===\nShot on 35mm film.\n\n"
        "== Reception ==\n=== Critical response ===\nWidely praised for its pacing.\n\n"
        "=== Box office ===\nGrossed $10M.\n\n"
        "== Soundtrack ==\nComposed by Someone.\n"
    )
    sections = mod.extract_relevant_sections(sample)
    assert "Plot" in sections
    assert "Style" in sections
    assert "Cinematography" in sections
    assert "Critical response" in sections
    assert "Cast" not in sections
    assert "Box office" not in sections
    assert "Soundtrack" not in sections


def test_apply_wiki_and_doctext_invariants(tmp_path: Path) -> None:
    mod = _load_module()
    conn = mod.init_wiki_cache(tmp_path / "wiki.sqlite")
    try:
        conn.execute(
            "INSERT INTO wiki_links (tconst, wiki_title, status, updated_at) VALUES (?, ?, ?, ?)",
            ("tt0000001", "Movie One", "ok", "2026-12-13T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO wiki_articles (wiki_title, status, sections_json, updated_at) VALUES (?, ?, ?, ?)",
            ("Movie One", "ok", '{"Plot": "A quiet journey.", "Style": "Minimalist framing."}', "2026-12-13T00:00:00Z"),
        )
        conn.commit()

        df = pl.DataFrame(
            {
                "tconst": ["tt0000001", "tt0000002"],
                "movie_id": pl.Series([10, None], dtype=pl.Int32),
                "title": ["Movie One", "Movie Two"],
                "year": pl.Series([2020, 2024], dtype=pl.Int16),
                "director_names": [["Director A"], []],
                "genres": [["Drama"], ["Sci-Fi"]],
                "tmdb_keywords": [["slow burn"], []],
                "overview": ["Overview one.", None],
            }
        )

        out = mod.apply_wiki_and_doctext(
            df,
            conn,
            genome_movie_ids={10},
            top_tags_by_movie={10: ["atmospheric", "melancholic"]},
        )

        assert out["has_genome"].to_list() == [True, False]
        assert out["has_wiki"].to_list() == [True, False]
        docs = out["doc_text"].to_list()
        assert all(isinstance(d, str) and len(d) > 0 for d in docs)
        assert "atmospheric" in docs[0]
        assert "Minimalist framing." in docs[0]
        assert docs[1].startswith("Movie Two (2024)")
    finally:
        conn.close()


def test_load_genome_summary_filters_and_ranks(tmp_path: Path) -> None:
    mod = _load_module()
    tags_path = tmp_path / "genome-tags.csv"
    scores_path = tmp_path / "genome-scores.csv"

    tags_path.write_text("tagId,tag\n1,surreal\n2,bleak\n3,action\n", encoding="utf-8")
    scores_path.write_text(
        "movieId,tagId,relevance\n"
        "10,1,0.90\n"
        "10,2,0.50\n"
        "10,3,0.10\n"
        "99,1,0.95\n",
        encoding="utf-8",
    )

    present_ids, top_by_movie = mod.load_genome_summary(
        [10, 20],
        scores_path=scores_path,
        tags_path=tags_path,
        top_k=5,
        min_relevance=0.4,
    )
    assert present_ids == {10}
    assert top_by_movie == {10: ["surreal", "bleak"]}


def test_fetch_wikipedia_article_returns_error_on_http_failure() -> None:
    import asyncio
    import httpx

    mod = _load_module()

    class _NoopLimiter:
        async def wait(self) -> None:
            return None

    class _ErrorClient:
        async def get(self, *args: object, **kwargs: object) -> object:
            raise httpx.ReadTimeout("timeout")

    class _BadStatusClient:
        async def get(self, *args: object, **kwargs: object) -> object:
            return httpx.Response(status_code=400, request=httpx.Request("GET", "https://example.org"))

    async def _run() -> tuple[tuple[str, str, str | None], tuple[str, str, str | None]]:
        sem = asyncio.Semaphore(1)
        limiter = _NoopLimiter()
        r1 = await mod._fetch_wikipedia_article(_ErrorClient(), sem, limiter, "Film A", max_retries=1)
        r2 = await mod._fetch_wikipedia_article(_BadStatusClient(), sem, limiter, "Film B", max_retries=1)
        return r1, r2

    res_err, res_400 = asyncio.run(_run())
    assert res_err == ("Film A", "error", None)
    assert res_400 == ("Film B", "error", None)


