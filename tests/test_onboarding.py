import io
import os
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import app as app_mod
from backend.app import create_app
from backend.models import CopilotAgentResponse
from backend.onboarding import consolidate_onboarding_topics
from ml.engine.catalog import load_catalog

ROOT_DIR = Path(__file__).resolve().parents[1]
MOCKS_DIR = ROOT_DIR / "data" / "mocks"


@pytest.fixture(scope="module")
def client():
    prev_prewarm = os.environ.get("COPILOT_PREWARM")
    prev_yt = os.environ.get("YOUTUBE_TRAILER_LOOKUP")
    os.environ["COPILOT_PREWARM"] = "0"
    os.environ["YOUTUBE_TRAILER_LOOKUP"] = "0"
    try:
        with TestClient(create_app(data_dir=MOCKS_DIR)) as test_client:
            yield test_client
    finally:
        if prev_prewarm is None:
            os.environ.pop("COPILOT_PREWARM", None)
        else:
            os.environ["COPILOT_PREWARM"] = prev_prewarm
        if prev_yt is None:
            os.environ.pop("YOUTUBE_TRAILER_LOOKUP", None)
        else:
            os.environ["YOUTUBE_TRAILER_LOOKUP"] = prev_yt


def test_films_search_returns_catalog_matches_and_requires_q(client):
    missing_q = client.get("/films/search")
    assert missing_q.status_code == 422

    short_q = client.get("/films/search", params={"q": "a"})
    assert short_q.status_code == 422

    res = client.get("/films/search", params={"q": "Stalker", "limit": 5})
    assert res.status_code == 200
    items = res.json()
    assert isinstance(items, list) and len(items) >= 1
    assert any(item["film"]["tconst"] == "tt0079944" for item in items)


def test_onboarding_categories_lists_available_genres(client):
    res = client.get("/onboarding/categories")
    assert res.status_code == 200
    cats = res.json()
    featured = [c for c in cats if c.get("featured", True)]
    extra = [c for c in cats if not c.get("featured", True)]
    assert len(featured) >= 10
    assert len(extra) >= 5
    keys = {c["key"] for c in cats}
    assert {"Drama", "Thriller", "Sci-Fi", "Comedy", "Adventure", "Western"}.issubset(keys)
    assert all(c["count"] > 0 and c["label"] and c["description"] for c in cats)


def test_onboarding_candidates_requires_3_categories_and_includes_contrast(client):
    too_few = client.post("/onboarding/candidates", json={"categories": ["Drama", "Thriller"]})
    assert too_few.status_code == 422

    selected = ["Crime", "Thriller", "Sci-Fi"]
    res = client.post("/onboarding/candidates", json={"categories": selected})
    assert res.status_code == 200
    cands = res.json()["candidates"]
    assert len(cands) == 8
    tconsts = [c["film"]["tconst"] for c in cands]
    assert len(set(tconsts)) == 8

    contrast_items = [c for c in cands if c["kind"] == "contrast"]
    category_items = [c for c in cands if c["kind"] == "category"]
    assert len(contrast_items) == 2
    assert len(category_items) == 6
    for c in contrast_items:
        assert not (set(c["film"]["genres"]) & set(selected))
    for c in category_items:
        assert set(c["film"]["genres"]) & set(selected)
        # In-category picks should not leak unrequested tonal invaders when pure candidates exist
        assert not ((set(c["film"]["genres"]) - set(selected)) & {"Animation", "Comedy", "Musical", "Horror"})

    # Refreshing with exclude_tconsts returns a non-overlapping batch
    res2 = client.post(
        "/onboarding/candidates",
        json={"categories": selected, "exclude_tconsts": tconsts},
    )
    assert res2.status_code == 200
    cands2 = res2.json()["candidates"]
    assert len(cands2) > 0
    assert not (set(tconsts) & {c["film"]["tconst"] for c in cands2})


def test_consolidate_onboarding_topics_extracts_genres_and_keywords():
    cat = load_catalog(MOCKS_DIR)
    specs = consolidate_onboarding_topics(
        cat,
        categories=["Crime", "Thriller", "Sci-Fi"],
        anchor_tconsts=["tt0048021", "tt0079944", "tt0060959"],
        contrast_tconsts=["tt0060959"],
    )
    assert 2 <= len(specs) <= 3
    ids = [s.id for s in specs]
    assert len(set(ids)) == len(specs)
    for spec in specs:
        assert spec.title
        assert spec.genres
        assert spec.keywords
        assert spec.anchor_titles
        assert "No repitas" in spec.agent_prompt


def test_post_onboarding_consolidate_calls_agent_per_topic(monkeypatch):
    cat = load_catalog(MOCKS_DIR)
    calls: list[dict] = []

    async def fake_run_copilot_agent(
        *,
        messages,
        catalog=None,
        user=None,
        filters=None,
        lanes=None,
        daily_budget=None,
        semaphore=None,
        on_status=None,
    ):
        calls.append({"messages": messages, "user": user})
        # Include one selected anchor (must be filtered out) and two fresh catalog titles
        return CopilotAgentResponse(
            reply=(
                "Te propongo [[film:tt0048021|Rififi]], "
                "[[film:tt0069947|The Day of the Jackal]] y "
                "[[film:tt0072251|The Taking of Pelham One Two Three]]."
            ),
            fallback=False,
            films={
                "tt0048021": cat.card("tt0048021"),
                "tt0069947": cat.card("tt0069947"),
                "tt0072251": cat.card("tt0072251"),
            },
        )

    monkeypatch.setattr(app_mod, "run_copilot_agent", fake_run_copilot_agent)
    with TestClient(create_app(data_dir=MOCKS_DIR)) as test_client:
        res = test_client.post(
            "/onboarding/consolidate",
            json={
                "categories": ["Crime", "Thriller", "Sci-Fi"],
                "anchor_tconsts": ["tt0048021", "tt0079944", "tt0060959"],
                "contrast_tconsts": ["tt0060959"],
            },
        )

    assert res.status_code == 200
    body = res.json()
    assert body["selected_categories"] == ["Crime", "Thriller", "Sci-Fi"]
    assert [a["tconst"] for a in body["selected_anchors"]] == [
        "tt0048021",
        "tt0079944",
        "tt0060959",
    ]
    topics = body["topics"]
    assert 2 <= len(topics) <= 3
    assert len(calls) == len(topics)
    seen_across_topics: set[str] = set()
    for idx, topic in enumerate(topics):
        assert len(calls[idx]["messages"]) == 1
        assert calls[idx]["messages"][0].content == topic["agent_prompt"]
        assert calls[idx]["user"].anchors_pool == ["tt0048021", "tt0079944", "tt0060959"]
        rec_tconsts = [r["tconst"] for r in topic["recommendations"]]
        assert not ({"tt0048021", "tt0079944", "tt0060959"} & set(rec_tconsts))
        assert len(rec_tconsts) == 12
        assert len(set(rec_tconsts)) == len(rec_tconsts)
        assert not (seen_across_topics & set(rec_tconsts))
        seen_across_topics.update(rec_tconsts)
        if idx == 0:
            assert rec_tconsts[:2] == ["tt0069947", "tt0072251"]


def test_expand_topic_recommendations_zero_tokens_fallback_when_llm_returns_empty():
    from backend.onboarding import expand_topic_recommendations_zero_tokens

    cat = load_catalog(MOCKS_DIR)
    specs = consolidate_onboarding_topics(
        cat,
        categories=["Crime", "Thriller", "Sci-Fi"],
        anchor_tconsts=["tt0048021", "tt0079944", "tt0060959"],
    )
    recs = expand_topic_recommendations_zero_tokens(
        cat,
        specs[0],
        existing_recs=[],
        exclude_tconsts={"tt0048021", "tt0079944", "tt0060959"},
        target_count=12,
    )
    rec_tconsts = [c.tconst for c in recs]
    assert len(rec_tconsts) == 12
    assert len(set(rec_tconsts)) == 12
    assert not ({"tt0048021", "tt0079944", "tt0060959"} & set(rec_tconsts))


def _make_letterboxd_zip(rows: list[tuple[str, int, str]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        lines = ["Date,Name,Year,Letterboxd URI,Rating"]
        for name, year, rating in rows:
            lines.append(f"2026-01-10,{name},{year},https://letterboxd.com/film/x/,{rating}")
        zf.writestr("ratings.csv", "\n".join(lines))
    return buf.getvalue()


def test_post_onboarding_letterboxd_rejects_invalid_zip(client):
    res = client.post(
        "/onboarding/letterboxd",
        files={"file": ("not-a-zip.zip", b"not zip bytes", "application/zip")},
    )
    assert res.status_code == 422
    assert res.json()["error"] == "invalid_zip"


def test_post_onboarding_letterboxd_consolidates_and_excludes_seen(monkeypatch):
    cat = load_catalog(MOCKS_DIR)
    calls: list[dict] = []

    async def fake_run_copilot_agent(
        *,
        messages,
        catalog=None,
        user=None,
        filters=None,
        lanes=None,
        daily_budget=None,
        semaphore=None,
        on_status=None,
    ):
        calls.append({"messages": messages, "user": user})
        return CopilotAgentResponse(
            reply=(
                "Como ya viste [[film:tt0048021|Rififi]], probá con "
                "[[film:tt0069947|The Day of the Jackal]] y "
                "[[film:tt0072251|The Taking of Pelham One Two Three]]."
            ),
            fallback=False,
            films={
                "tt0048021": cat.card("tt0048021"),
                "tt0069947": cat.card("tt0069947"),
                "tt0072251": cat.card("tt0072251"),
            },
        )

    monkeypatch.setattr(app_mod, "run_copilot_agent", fake_run_copilot_agent)
    raw_zip = _make_letterboxd_zip(
        [
            ("Rififi", 1955, "5.0"),
            ("Stalker", 1979, "4.5"),
            ("Daisies", 1966, "4.0"),
            ("Brief Encounter", 1945, "4.5"),
        ]
    )

    with TestClient(create_app(data_dir=MOCKS_DIR)) as test_client:
        res = test_client.post(
            "/onboarding/letterboxd",
            files={"file": ("letterboxd-export.zip", raw_zip, "application/zip")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "letterboxd"
    assert body["matched"] == 4
    assert body["total_seen"] == 4
    assert len(body["selected_categories"]) >= 3
    assert len(body["selected_anchors"]) == 4
    assert 2 <= len(body["topics"]) <= 3
    assert len(calls) == len(body["topics"])
    seen_lbx: set[str] = set()
    for idx, topic in enumerate(body["topics"]):
        assert calls[idx]["user"].source == "import"
        seen_set = {"tt0048021", "tt0079944", "tt0060959", "tt0037558"}
        assert set(calls[idx]["user"].seen) == seen_set
        rec_tconsts = [r["tconst"] for r in topic["recommendations"]]
        assert not (seen_set & set(rec_tconsts))
        assert len(rec_tconsts) == 12
        assert len(set(rec_tconsts)) == len(rec_tconsts)
        assert not (seen_lbx & set(rec_tconsts))
        seen_lbx.update(rec_tconsts)
        if idx == 0:
            assert rec_tconsts[:2] == ["tt0069947", "tt0072251"]


def test_expand_topic_recommendations_zero_tokens_fallback_when_llm_returns_empty():
    from backend.onboarding import expand_topic_recommendations_zero_tokens

    cat = load_catalog(MOCKS_DIR)
    specs = consolidate_onboarding_topics(
        cat,
        categories=["Crime", "Thriller", "Sci-Fi"],
        anchor_tconsts=["tt0048021", "tt0079944", "tt0060959"],
    )
    recs = expand_topic_recommendations_zero_tokens(
        cat,
        specs[0],
        existing_recs=[],
        exclude_tconsts={"tt0048021", "tt0079944", "tt0060959"},
        target_count=12,
    )
    rec_tconsts = [c.tconst for c in recs]
    assert len(rec_tconsts) == 12
    assert len(set(rec_tconsts)) == 12
    assert not ({"tt0048021", "tt0079944", "tt0060959"} & set(rec_tconsts))
