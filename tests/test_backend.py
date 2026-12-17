import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from ml.engine.catalog import load_catalog

ROOT_DIR = Path(__file__).resolve().parents[1]
MOCKS_DIR = ROOT_DIR / "data" / "mocks"
ANCHORS_PATH = ROOT_DIR / "data" / "curated" / "anchors_14.yaml"


@pytest.fixture(scope="module")
def client():
    prev = os.environ.get("YOUTUBE_TRAILER_LOOKUP")
    os.environ["YOUTUBE_TRAILER_LOOKUP"] = "0"
    try:
        app = create_app(data_dir=MOCKS_DIR)
        with TestClient(app) as test_client:
            yield test_client
    finally:
        if prev is None:
            os.environ.pop("YOUTUBE_TRAILER_LOOKUP", None)
        else:
            os.environ["YOUTUBE_TRAILER_LOOKUP"] = prev


def _sample_user(seen: list[str] | None = None) -> dict:
    return {
        "u": [0.4, -0.2, 0.5, 0.1, -0.3, 0.2, 0.0],
        "source": "coldstart",
        "anchors_pool": ["tt0060959", "tt0071853"],
        "seen": seen or [],
        "watchlist": [],
    }


def test_health_and_retired_routes(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["catalog_size"] >= 250
    assert isinstance(health.json().get("boot_id"), str) and len(health.json()["boot_id"]) > 0

    assert client.get("/meta/axes").status_code == 404

    assert client.get("/meta/filters").status_code == 404
    assert client.get("/films/search").status_code in (404, 422)


def test_film_detail_and_not_found(client):
    film = client.get("/films/tt0060959")
    assert film.status_code == 200
    assert film.json()["tconst"] == "tt0060959"
    assert film.json()["overview"]

    missing = client.get("/films/tt0000000")
    assert missing.status_code == 404
    assert missing.json()["error"] == "film_not_found"


def test_validation_and_not_found_error_format(client):
    resp = client.post("/copilot/agent", json={"messages": []})
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"] == "validation_error"
    assert isinstance(body["detail"], str) and body["detail"]

    unknown_route = client.get("/nonexistent-endpoint")
    assert unknown_route.status_code == 404
    assert unknown_route.json()["error"] == "not_found"

    assert client.post("/copilot/chat", json={"message": "hola"}).status_code in (404, 405)


def test_film_detail_media_without_and_with_tmdb(monkeypatch, tmp_path):
    from backend import media as media_mod

    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setenv("YOUTUBE_TRAILER_LOOKUP", "1")
    monkeypatch.setattr(media_mod, "ROOT_DIR", tmp_path)

    async def fake_yt_none(_title, _year):
        return None

    monkeypatch.setattr(media_mod, "fetch_youtube_trailer_key", fake_yt_none)
    with TestClient(create_app(data_dir=MOCKS_DIR)) as client_no_key:
        resp = client_no_key.get("/films/tt0060959")
        assert resp.status_code == 200
        data = resp.json()
        assert data["trailer_key"] is None
        assert data["trailer_search_url"].startswith("https://www.youtube.com/results?search_query=")
        assert isinstance(data["providers"], list) and len(data["providers"]) >= 1
        assert all(p["name"] and p["url"].startswith("https://") for p in data["providers"])

    yt_calls = 0

    async def fake_yt_found(_title, _year):
        nonlocal yt_calls
        yt_calls += 1
        return "5xH0HfJHsaY"

    monkeypatch.setattr(media_mod, "fetch_youtube_trailer_key", fake_yt_found)
    with TestClient(create_app(data_dir=MOCKS_DIR)) as client_yt:
        resp1 = client_yt.get("/films/tt0060959")
        assert resp1.status_code == 200
        assert resp1.json()["trailer_key"] == "5xH0HfJHsaY"
        cache_file = tmp_path / "data" / "cache" / "youtube_trailers.json"
        assert cache_file.is_file()
        assert json.loads(cache_file.read_text(encoding="utf-8"))["tt0060959"] == "5xH0HfJHsaY"
        # Second call hits memory/disk cache without extra network lookup
        resp2 = client_yt.get("/films/tt0060959")
        assert resp2.status_code == 200
        assert resp2.json()["trailer_key"] == "5xH0HfJHsaY"
        assert yt_calls == 1

    monkeypatch.setenv("TMDB_API_KEY", "fake-tmdb-key")

    async def fake_tmdb(_tmdb_id, _api_key):
        return {
            "backdrop_url": "https://image.tmdb.org/t/p/w1280/sample.jpg",
            "image_urls": [
                "https://image.tmdb.org/t/p/w1280/sample.jpg",
                "https://image.tmdb.org/t/p/w1280/sample2.jpg",
            ],
            "trailer_key": "abc123XYZ",
            "watch_link": "https://www.themoviedb.org/movie/123/watch?locale=AR",
            "tmdb_providers": ["Netflix", "MUBI"],
        }

    monkeypatch.setattr(media_mod, "fetch_tmdb_media", fake_tmdb)
    with TestClient(create_app(data_dir=MOCKS_DIR)) as client_with_key:
        resp = client_with_key.get("/films/tt0060959")
        assert resp.status_code == 200
        data = resp.json()
        assert data["backdrop_url"] == "https://image.tmdb.org/t/p/w1280/sample.jpg"
        assert len(data["image_urls"]) == 2
        assert data["trailer_key"] == "abc123XYZ"
        assert data["watch_link"] == "https://www.themoviedb.org/movie/123/watch?locale=AR"
        names = [p["name"] for p in data["providers"]]
        assert "Netflix" in names and "MUBI" in names
        assert isinstance(data["similar_films"], list) and len(data["similar_films"]) >= 1
        assert all(sim["tconst"] != "tt0060959" for sim in data["similar_films"])


def test_similar_films_edge_cases_and_director_cap():
    import numpy as np
    import polars as pl
    from ml.engine.reranker_explainer import MAX_PER_DIRECTOR, similar_films

    cat = load_catalog(MOCKS_DIR)
    assert similar_films("tt_does_not_exist", cat, k=6) == []

    # Director cap: at most MAX_PER_DIRECTOR (2) when enough distinct directors exist
    n = cat.df.height
    cat.df = cat.df.with_columns(pl.Series("director_names", [["Same Director"] if i > 0 else ["Seed Dir"] for i in range(n)]))
    cat.D = np.zeros((n, 384), dtype=np.float16)
    cat.svd = np.zeros((n, 64), dtype=np.float32)
    if hasattr(cat, "_similar_cache"):
        delattr(cat, "_similar_cache")
    if hasattr(cat, "_similar_index"):
        delattr(cat, "_similar_index")

    seed_tc = cat.df["tconst"][0]
    res_zero = similar_films(seed_tc, cat, k=4)
    assert len(res_zero) == 4
    assert all(c.tconst != seed_tc for c in res_zero)

    # Restore varied directors + give first 5 candidates the same director to check cap <= 2
    varied = [["Repeated Dir"] if 1 <= i <= 5 else [f"Dir {i}"] for i in range(n)]
    cat.df = cat.df.with_columns(pl.Series("director_names", varied))
    if hasattr(cat, "_similar_cache"):
        delattr(cat, "_similar_cache")
    if hasattr(cat, "_similar_index"):
        delattr(cat, "_similar_index")

    res_capped = similar_films(seed_tc, cat, k=4)
    assert len(res_capped) == 4
    repeated_count = sum(1 for c in res_capped if "Repeated Dir" in c.director_names)
    assert repeated_count <= MAX_PER_DIRECTOR


def test_extract_candidate_text_handles_empty_candidates():
    from backend.copilot import _extract_candidate_text

    assert _extract_candidate_text({"candidates": []}) == ""
    assert _extract_candidate_text({"candidates": None}) == ""
    assert _extract_candidate_text({"candidates": [{"content": {"parts": [{"text": "  hola "}]}}]}) == "hola"


def test_search_titles_fuzzy_numerals_and_semantic_fallback(monkeypatch):
    import numpy as np
    import polars as pl
    from ml.engine import copilot_session as cs_mod

    cat = load_catalog(MOCKS_DIR)
    sample_tc = cat.df["tconst"][0]
    sample_title = str(cat.df["title"][0])

    # 1. Typo/fuzzy lookup should recover sample_tc cleanly
    if len(sample_title) >= 6:
        typo = sample_title[:-1] + ("z" if sample_title[-1].lower() != "z" else "x")
        fuzzy_hits = cs_mod.search_titles(typo, cat, limit=5)
        assert any(tc == sample_tc for tc, _ in fuzzy_hits)

    # 2. Numeral equivalence (2 <-> ii) across lookup entries
    cat.lookup = pl.DataFrame({
        "title_norm": ["el padrino ii"],
        "year": [1974],
        "tconst": [sample_tc],
        "source": ["aka"],
    })
    if hasattr(cat, "_search_index"):
        delattr(cat, "_search_index")
    if hasattr(cat, "_fuzzy_search_index"):
        delattr(cat, "_fuzzy_search_index")
    num_hits = cs_mod.search_titles("el padrino 2", cat, limit=5)
    assert any(tc == sample_tc for tc, _ in num_hits)

    # 3. Semantic fallback triggers when lexical + fuzzy find fewer than min(limit, 3) matches
    target_idx = cat.df.height - 1
    target_tc = str(cat.df["tconst"][target_idx])
    D = np.zeros_like(cat.D, dtype=np.float32)
    D[target_idx, 0] = 1.0
    cat.D = D.astype(np.float16)

    q_vec = np.zeros(cat.D.shape[1], dtype=np.float32)
    q_vec[0] = 1.0
    monkeypatch.setattr(cs_mod, "_encode_search_query", lambda _text: q_vec)

    sem_hits = cs_mod.search_titles("zzzz qqqq xxxx tema abstracto", cat, limit=5)
    assert len(sem_hits) >= 1
    assert sem_hits[0] == (target_tc, "Por similitud")

    # 4. Missing/failing ONNX encoder degrades gracefully without raising
    def broken_encoder(_text: str):
        raise FileNotFoundError("missing model")

    monkeypatch.setattr(cs_mod, "_encode_search_query", broken_encoder)
    assert cs_mod.search_titles("zzzz qqqq xxxx tema abstracto", cat, limit=5) == []


def test_prewarm_runs_tools_and_swallows_errors(monkeypatch):
    """Startup warming calls find_tags and search_catalog, and a failure never reaches the app."""
    import backend.app as app_module

    calls = []
    monkeypatch.setattr(app_module, "execute_copilot_tool", lambda cat, name, args: calls.append(name))
    app_module._prewarm_copilot_tools(object())
    assert calls == ["find_tags", "search_catalog"]

    def boom(*_a, **_k):
        raise RuntimeError("no artifacts")

    monkeypatch.setattr(app_module, "execute_copilot_tool", boom)
    app_module._prewarm_copilot_tools(object())  # must not raise


def test_prewarm_flag_zero_starts_no_thread(monkeypatch):
    """COPILOT_PREWARM=0 (set for every test in conftest) keeps the warming thread off."""
    import threading

    import backend.app as app_module

    started = []
    monkeypatch.setattr(app_module, "_prewarm_copilot_tools", lambda cat: started.append(cat))
    with TestClient(create_app(data_dir=MOCKS_DIR)):
        pass
    assert started == []
    assert not [t for t in threading.enumerate() if t.name == "copilot-prewarm"]
