import io
import json
import os
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from contracts.schemas import AXES, HistoryItem, ParseStats
from ml.engine.catalog import load_catalog

ROOT_DIR = Path(__file__).resolve().parents[1]
MOCKS_DIR = ROOT_DIR / "data" / "mocks"
ANCHORS_PATH = ROOT_DIR / "data" / "curated" / "anchors_14.yaml"


@pytest.fixture(scope="module")
def client():
    prev = os.environ.get("YOUTUBE_TRAILER_LOOKUP")
    os.environ["YOUTUBE_TRAILER_LOOKUP"] = "0"
    try:
        app = create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)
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


def test_health_and_meta_axes(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["catalog_size"] >= 250
    assert isinstance(health.json().get("boot_id"), str) and len(health.json()["boot_id"]) > 0

    axes_resp = client.get("/meta/axes")
    assert axes_resp.status_code == 200
    items = axes_resp.json()
    assert [item["key"] for item in items] == list(AXES)
    assert all(item["pos_label"] and item["neg_label"] for item in items)

    filters_resp = client.get("/meta/filters")
    assert filters_resp.status_code == 200
    filters_body = filters_resp.json()
    assert len(filters_body["genres"]) > 0
    assert filters_body["genres"] == sorted(filters_body["genres"])
    assert len(filters_body["providers"]) > 0
    assert filters_body["providers"] == sorted(filters_body["providers"])


def test_cold_start_full_flow_and_errors(client):
    bad_init = client.post(
        "/cold-start/step",
        json={"state": None, "answer": {"pair_id": "cs_001", "choice": "a", "seen": []}},
    )
    assert bad_init.status_code == 422
    assert bad_init.json()["error"] == "invalid_request"

    res = client.post("/cold-start/step", json={"state": None, "answer": None})
    assert res.status_code == 200
    payload = res.json()
    assert payload["result"] is None
    assert payload["duel"]["step"] == 1
    assert payload["duel"]["total"] == 10

    state = payload["state"]
    duel = payload["duel"]

    resume = client.post("/cold-start/step", json={"state": state, "answer": None})
    assert resume.status_code == 200
    assert resume.json()["duel"]["pair_id"] == duel["pair_id"]

    bad_pair = client.post(
        "/cold-start/step",
        json={"state": state, "answer": {"pair_id": "nonexistent", "choice": "a", "seen": []}},
    )
    assert bad_pair.status_code == 422
    assert bad_pair.json()["error"] == "invalid_pair"

    # Skip the first duel with a seen film
    seen_tconst = duel["a"]["tconst"]
    res = client.post(
        "/cold-start/step",
        json={"state": state, "answer": {"pair_id": duel["pair_id"], "choice": "skip", "seen": [seen_tconst]}},
    )
    assert res.status_code == 200
    payload = res.json()
    state = payload["state"]
    duel = payload["duel"]

    resume = client.post("/cold-start/step", json={"state": state, "answer": None})
    assert resume.status_code == 200
    assert resume.json()["duel"]["pair_id"] == duel["pair_id"]
    assert seen_tconst in state["seen"]

    choices = ["a", "b", "both", "neither"]
    step_count = 0
    while duel is not None:
        choice = choices[step_count % len(choices)]
        res = client.post(
            "/cold-start/step",
            json={"state": state, "answer": {"pair_id": duel["pair_id"], "choice": choice, "seen": []}},
        )
        assert res.status_code == 200
        payload = res.json()
        state = payload["state"]
        duel = payload["duel"]
        step_count += 1

    assert 6 <= step_count <= 10  # it can end early, doc 4 §4.2
    result = payload["result"]
    assert result is not None
    assert seen_tconst in result["user"]["seen"]
    assert all(-1.0 <= val <= 1.0 for val in result["user"]["u"])
    assert result["archetype"]["id"]
    assert len(result["critics"]) >= 4

    # D-67: "Seguir afinando" continues from finished BayesState up to max_duels=20
    refine = client.post("/cold-start/step", json={"state": state, "answer": None, "max_duels": 20})
    assert refine.status_code == 200
    refine_body = refine.json()
    assert refine_body["duel"] is not None
    assert refine_body["duel"]["total"] == 20
    assert refine_body["duel"]["step"] == len(state["asked"]) + 1


def test_cold_start_open_mode_uncertainty_and_finish(client):
    bad_finish = client.post("/cold-start/step", json={"state": None, "answer": None, "finish": True})
    assert bad_finish.status_code == 422
    assert bad_finish.json()["error"] == "invalid_request"

    init = client.post("/cold-start/step", json={"state": None, "answer": None, "max_duels": None})
    assert init.status_code == 200
    body = init.json()
    assert body["uncertainty"] == pytest.approx(1.0)
    assert body["duel"] is not None

    state = body["state"]
    duel = body["duel"]
    prev_uncertainty = body["uncertainty"]

    # Open mode goes past MAX_DUELS (10) without cutting early
    for idx in range(12):
        step_resp = client.post(
            "/cold-start/step",
            json={
                "state": state,
                "answer": {"pair_id": duel["pair_id"], "choice": "a" if idx % 2 == 0 else "b", "seen": []},
                "max_duels": None,
            },
        )
        assert step_resp.status_code == 200
        body = step_resp.json()
        assert 0.0 <= body["uncertainty"] < prev_uncertainty
        prev_uncertainty = body["uncertainty"]
        assert body["duel"] is not None
        assert body["result"] is None
        state = body["state"]
        duel = body["duel"]

    assert len(state["asked"]) == 12
    assert duel["step"] == 13

    # finish=True closes immediately and returns ProfileView
    finish_resp = client.post(
        "/cold-start/step",
        json={"state": state, "answer": None, "max_duels": None, "finish": True},
    )
    assert finish_resp.status_code == 200
    finished = finish_resp.json()
    assert finished["duel"] is None
    assert finished["result"] is not None
    assert finished["uncertainty"] == pytest.approx(prev_uncertainty)
    assert finished["result"]["user"]["source"] == "coldstart"


def test_import_letterboxd_valid_and_errors(client, monkeypatch, make_export):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ratings.csv", "Date,Name,Year,Letterboxd URI,Rating\n")

    ok_resp = client.post(
        "/import/letterboxd",
        files={"file": ("export.zip", make_export(load_catalog(MOCKS_DIR)), "application/zip")},
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert data["result"]["user"]["source"] == "import"
    assert data["result"]["review_voice"] is None
    assert data["matched"] > 0
    assert isinstance(data["unmatched_watchlist"], list)

    bad_zip = client.post(
        "/import/letterboxd",
        files={"file": ("not_a_zip.zip", b"plain text", "application/zip")},
    )
    assert bad_zip.status_code == 422
    assert bad_zip.json()["error"] == "invalid_zip"

    oversized = client.post(
        "/import/letterboxd",
        files={"file": ("huge.zip", b"0" * (20 * 1024 * 1024 + 1), "application/zip")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error"] == "file_too_large"

    monkeypatch.setattr(
        "backend.app.parse_letterboxd_zip",
        lambda raw, cat: ([HistoryItem("tt0060959", 4.5, None, None)] * 5, [], ParseStats(matched=5, unmatched=0)),
    )
    too_few = client.post(
        "/import/letterboxd",
        files={"file": ("small.zip", buf.getvalue(), "application/zip")},
    )
    assert too_few.status_code == 422
    assert too_few.json()["error"] == "not_enough_signal"

    monkeypatch.setattr(
        "backend.app.parse_letterboxd_zip",
        lambda raw, cat: ([HistoryItem("tt0060959", 3.0, None, None)] * 12, [], ParseStats(matched=12, unmatched=0)),
    )
    monkeypatch.setattr(
        "backend.app.user_from_history",
        lambda history, watchlist, cat: (_ for _ in ()).throw(ValueError("Sin contraste en las calificaciones.")),
    )
    no_contrast = client.post(
        "/import/letterboxd",
        files={"file": ("flat.zip", buf.getvalue(), "application/zip")},
    )
    assert no_contrast.status_code == 422
    assert no_contrast.json()["error"] == "not_enough_signal"


def test_import_letterboxd_review_voice_with_and_without_background(tmp_path, monkeypatch):
    import ml.engine.review_words as rw

    # a 12-film fixture cannot reach the D-153 display gate: switch it off here (it has its own tests)
    for name, value in (("MIN_REVIEW_CHARS", 0), ("MIN_VOICE_REVIEWS", 0), ("MIN_VOICE_WORDS", 1)):
        monkeypatch.setattr(rw, name, value)
    cat = load_catalog(MOCKS_DIR)
    films = [(r["title_norm"], r["year"]) for r in cat.lookup.iter_rows(named=True) if r["source"] == "primary"]
    films = list(dict.fromkeys(films))[:12]

    ratings_rows = ["Date,Name,Year,Letterboxd URI,Rating"]
    reviews_rows = ["Date,Name,Year,Letterboxd URI,Rating,Review"]
    for i, (title, year) in enumerate(films):
        rating = 5.0 if i < 6 else 2.0
        ratings_rows.append(f"2025-01-{i + 1:02d},{title},{year},uri,{rating}")
        if i < 6:
            reviews_rows.append(
                f'2025-01-{i + 1:02d},{title},{year},uri,{rating},"Una mirada llena de esperanza y poesía en cada escena."'
            )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ratings.csv", "\n".join(ratings_rows))
        zf.writestr("reviews.csv", "\n".join(reviews_rows))
    zip_bytes = buf.getvalue()

    # With mocks background (review_background.json present): review_voice is populated
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as client_with_bg:
        resp = client_with_bg.post("/import/letterboxd", files={"file": ("export.zip", zip_bytes, "application/zip")})
        assert resp.status_code == 200
        voice = resp.json()["result"]["review_voice"]
        assert voice is not None
        assert "esperanza" in voice["words"]
        assert 2 <= len(voice["quotes"]) <= 3
        assert len({q["tconst"] for q in voice["quotes"]}) == len(voice["quotes"])
        assert all(len(q["text"]) <= 240 for q in voice["quotes"])

    # If review_voice raises, the import still answers, without the words
    def boom(*_args, **_kwargs):
        raise ValueError("synthetic")

    monkeypatch.setattr("backend.app.review_voice", boom)
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as client_failing:
        resp = client_failing.post("/import/letterboxd", files={"file": ("export.zip", zip_bytes, "application/zip")})
        assert resp.status_code == 200
        assert resp.json()["result"]["review_voice"] is None
    monkeypatch.undo()

    # Without review_background.json: review_voice is None and no error
    no_bg_dir = tmp_path / "mocks_no_bg"
    no_bg_dir.mkdir()
    for p in MOCKS_DIR.iterdir():
        if p.is_file() and p.name != "review_background.json":
            (no_bg_dir / p.name).write_bytes(p.read_bytes())

    with TestClient(create_app(data_dir=no_bg_dir, anchors_path=ANCHORS_PATH)) as client_no_bg:
        resp = client_no_bg.post("/import/letterboxd", files={"file": ("export.zip", zip_bytes, "application/zip")})
        assert resp.status_code == 200
        assert resp.json()["result"]["review_voice"] is None


def test_profile_recommend_surprise_and_film_detail(client):
    user = _sample_user(seen=["tt0060959"])

    prof = client.post("/profile/view", json={"user": user})
    assert prof.status_code == 200
    assert prof.json()["archetype"]["id"]

    rec = client.post(
        "/recommend",
        json={"user": user, "filters": {"genres_include": ["Drama"]}, "k": 5},
    )
    assert rec.status_code == 200
    lanes = rec.json()
    cards = lanes["optimal"] + lanes["off_radar"] + lanes["stretch"] + lanes["watchlist"]
    assert cards
    assert all("Drama" in c["film"]["genres"] for c in cards)
    assert all(c["film"]["tconst"] != "tt0060959" for c in cards)

    surp1 = client.post("/surprise", json={"user": user, "seed": 7, "mode": "affine"})
    surp2 = client.post("/surprise", json={"user": user, "seed": 7, "mode": "affine"})
    assert surp1.status_code == 200
    assert surp1.json() == surp2.json()

    stretch_surp = client.post("/surprise", json={"user": user, "seed": 7, "mode": "stretch"})
    assert stretch_surp.status_code == 200
    assert stretch_surp.json()["film"]["tconst"]

    no_cand = client.post("/surprise", json={"user": user, "filters": {"year_min": 3000}})
    assert no_cand.status_code == 404
    assert no_cand.json()["error"] == "no_candidates"

    film = client.get("/films/tt0060959")
    assert film.status_code == 200
    assert film.json()["tconst"] == "tt0060959"
    assert film.json()["overview"]

    missing = client.get("/films/tt0000000")
    assert missing.status_code == 404
    assert missing.json()["error"] == "film_not_found"


def test_validation_and_not_found_error_format(client):
    invalid_user = _sample_user()
    invalid_user["u"] = [2.0] + [0.0] * 6
    resp = client.post("/profile/view", json={"user": invalid_user})
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"] == "validation_error"
    assert isinstance(body["detail"], str) and body["detail"]

    unknown_route = client.get("/nonexistent-endpoint")
    assert unknown_route.status_code == 404
    assert unknown_route.json()["error"] == "not_found"

    empty_chat = client.post("/copilot/chat", json={"user": _sample_user(), "message": ""})
    assert empty_chat.status_code == 422
    assert empty_chat.json()["error"] == "validation_error"


def test_copilot_chat_mocked_and_fallback(monkeypatch, tmp_path):
    from backend import copilot as copilot_mod

    cat = load_catalog(MOCKS_DIR)
    sample_row = cat.df.row(0, named=True)
    ref_title = f"{sample_row['title']} ({sample_row['year']})"
    ref_tconst = sample_row["tconst"]
    user = _sample_user(seen=[])

    # 1. Fallback when GEMINI_API_KEY is absent
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(copilot_mod, "ROOT_DIR", tmp_path)
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as local_client:
        fb_resp = local_client.post(
            "/copilot/chat",
            json={"user": user, "message": "algo tranquilo para hoy", "filters": {"genres_include": ["Drama"]}},
        )
        assert fb_resp.status_code == 200
        fb_body = fb_resp.json()
        assert fb_body["fallback"] is True
        assert fb_body["copilot"]["delta"] == [0.0] * 7
        assert fb_body["references"] == []
        assert fb_body["u_session"] == pytest.approx(user["u"])
        assert fb_body["narrative"]

    # 2. Mocked Gemini delta + unknown genre stripped + resolved reference excluded from lanes
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    async def fake_json(_prompt, _key, _model, _timeout):
        return {
            "delta": [0.4, 0.0, -2.5, 0.2, 0.0, 0.0, -0.3],
            "filters": {
                "runtime_max": 160,
                "genres_include": ["drama", "InventedGenre"],
                "genres_exclude": ["Horror"],
                "providers": [],
                "theme": None,
            },
            "reference_titles": [ref_title, "Pelicula Totalmente Inexistente 9999"],
        }

    async def fake_text(_prompt, _key, _model, _timeout):
        return "Respuesta grounded sobre películas reales del catálogo."

    monkeypatch.setattr(copilot_mod, "_gemini_generate_json", fake_json)
    monkeypatch.setattr(copilot_mod, "_gemini_generate_text", fake_text)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as live_client:
        ok_resp = live_client.post(
            "/copilot/chat",
            json={"user": user, "message": f"algo como {ref_title} pero menos épico"},
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["fallback"] is False
        assert [r["tconst"] for r in body["references"]] == [ref_tconst]
        assert body["copilot"]["filters"]["genres_include"] == ["Drama"]
        assert all(-1.0 <= v <= 1.0 for v in body["u_session"])
        assert all(-1.0 <= v <= 1.0 for v in body["copilot"]["delta"])
        returned_cards = (
            body["lanes"]["optimal"]
            + body["lanes"]["off_radar"]
            + body["lanes"]["stretch"]
            + body["lanes"]["watchlist"]
            + body["lanes"]["new_releases"]
        )
        assert all(c["film"]["tconst"] != ref_tconst for c in returned_cards)
        assert body["narrative"] == "Respuesta grounded sobre películas reales del catálogo."

        # 3. Fallback when Gemini Step 1 raises an error
        async def broken_json(*_args, **_kwargs):
            raise RuntimeError("network timeout")

        monkeypatch.setattr(copilot_mod, "_gemini_generate_json", broken_json)
        err_resp = live_client.post(
            "/copilot/chat",
            json={"user": user, "message": "otra consulta distinta que falla"},
        )
        assert err_resp.status_code == 200
        assert err_resp.json()["fallback"] is True
        assert err_resp.json()["copilot"]["delta"] == [0.0] * 7
        assert err_resp.json()["references"] == []


def test_copilot_rate_limit_daily_budget_and_caches(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_HOUR", "10")
    monkeypatch.setenv("COPILOT_DAILY_LLM_LIMIT", "2")

    calls = {"json": 0, "text": 0}

    async def fake_json(_prompt, _key, _model, _timeout):
        calls["json"] += 1
        return {
            "delta": [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "filters": {"genres_include": [], "genres_exclude": [], "providers": [], "theme": None},
            "reference_titles": [],
        }

    async def fake_text(_prompt, _key, _model, _timeout):
        calls["text"] += 1
        return "Resumen cacheable."

    monkeypatch.setattr(copilot_mod, "_gemini_generate_json", fake_json)
    monkeypatch.setattr(copilot_mod, "_gemini_generate_text", fake_text)

    user = _sample_user(seen=[])
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as local_client:
        # 1st call consumes 2 daily LLM calls (Step 1 + Step 2)
        r1 = local_client.post(
            "/copilot/chat",
            json={"user": user, "message": "cine contemplativo"},
            headers={"x-forwarded-for": "10.0.0.1"},
        )
        assert r1.status_code == 200
        assert r1.json()["fallback"] is False
        assert calls == {"json": 1, "text": 1}

        # 2nd identical call hits both caches -> 0 extra Gemini calls
        r2 = local_client.post(
            "/copilot/chat",
            json={"user": user, "message": "cine contemplativo"},
            headers={"x-forwarded-for": "10.0.0.1"},
        )
        assert r2.status_code == 200
        assert r2.json()["narrative"] == "Resumen cacheable."
        assert calls == {"json": 1, "text": 1}

        # 3rd call from same IP within 1 minute -> 429 rate_limited
        r3 = local_client.post(
            "/copilot/chat",
            json={"user": user, "message": "otra consulta"},
            headers={"x-forwarded-for": "10.0.0.1"},
        )
        assert r3.status_code == 429
        assert r3.json()["error"] == "rate_limited"
        assert calls == {"json": 1, "text": 1}

        # Different IP with new prompt hits global daily budget (limit=2 already spent) -> deterministic fallback
        r4 = local_client.post(
            "/copilot/chat",
            json={"user": user, "message": "algo completamente distinto"},
            headers={"x-forwarded-for": "10.0.0.2"},
        )
        assert r4.status_code == 200
        assert r4.json()["fallback"] is True
        assert calls == {"json": 1, "text": 1}


def test_copilot_falls_back_to_secondary_model_on_503(monkeypatch):
    import httpx
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "gemini-3.1-flash-lite")
    monkeypatch.setattr(copilot_mod, "_MAX_RETRIES", 0)  # the retry policy has its own tests

    tried_models: list[str] = []

    async def fake_json(_prompt, _key, model, _timeout):
        tried_models.append(model)
        if model == "gemini-3.5-flash-lite":
            req = httpx.Request("POST", "https://generativelanguage.googleapis.com")
            resp = httpx.Response(503, request=req)
            raise httpx.HTTPStatusError("high demand", request=req, response=resp)
        return {
            "delta": [0.2, 0.0, -0.3, 0.1, 0.0, 0.0, 0.0],
            "filters": {"genres_include": [], "genres_exclude": [], "providers": [], "theme": None},
            "reference_titles": [],
        }

    async def fake_text(_prompt, _key, model, _timeout):
        tried_models.append(f"text:{model}")
        return "Respuesta lograda con el modelo de respaldo."

    monkeypatch.setattr(copilot_mod, "_gemini_generate_json", fake_json)
    monkeypatch.setattr(copilot_mod, "_gemini_generate_text", fake_text)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as local_client:
        res = local_client.post(
            "/copilot/chat",
            json={"user": _sample_user(seen=[]), "message": "algo distinto con 503 en primario"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["fallback"] is False
        assert body["narrative"] == "Respuesta lograda con el modelo de respaldo."
        assert tried_models == [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "text:gemini-3.5-flash-lite",
        ]


def test_film_detail_media_without_and_with_tmdb(monkeypatch, tmp_path):
    from backend import media as media_mod

    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setenv("YOUTUBE_TRAILER_LOOKUP", "1")
    monkeypatch.setattr(media_mod, "ROOT_DIR", tmp_path)

    async def fake_yt_none(_title, _year):
        return None

    monkeypatch.setattr(media_mod, "fetch_youtube_trailer_key", fake_yt_none)
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as client_no_key:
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
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as client_yt:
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
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as client_with_key:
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


def test_film_search_endpoint_and_spanish_aka(client):
    import polars as pl
    from ml.engine.copilot_session import search_titles

    # Route /films/search must not collide with /films/{tconst}
    resp = client.get("/films/search", params={"q": "daisies", "limit": 5})
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) >= 1
    assert any(entry["film"]["tconst"] == "tt0060959" for entry in items)

    empty = client.get("/films/search", params={"q": "a", "limit": 5})
    assert empty.status_code == 200
    assert empty.json() == []

    cat = load_catalog(MOCKS_DIR)
    cat.lookup = pl.concat([
        cat.lookup,
        pl.DataFrame({
            "title_norm": ["las margaritas"],
            "year": pl.Series([1966], dtype=pl.Int16),
            "tconst": ["tt0060959"],
            "source": ["aka"],
        }),
    ])
    aka_hits = search_titles("las margaritas", cat, limit=5)
    assert aka_hits
    assert aka_hits[0][0] == "tt0060959"
    assert aka_hits[0][1] == "las margaritas"


def test_copilot_rejects_hallucinated_missing_film_narrative(monkeypatch):
    import asyncio
    from backend import copilot as copilot_mod
    from backend.models import AxisMeta
    from contracts.schemas import UserVector

    cat = load_catalog(MOCKS_DIR)
    axes_meta = [AxisMeta(key=ax, pos_label=ax, neg_label=f"no-{ax}") for ax in AXES]
    user = UserVector(**_sample_user())

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    async def fake_json(_prompt, _api_key, _model, _timeout):
        return {
            "delta": [0.0] * 7,
            "filters": {"genres_include": [], "genres_exclude": [], "providers": [], "theme": None},
            "reference_titles": [],
        }

    async def fake_text(_prompt, _api_key, _model, _timeout):
        return "No disponemos de la película Daisies (1966) en el catálogo actual para recomendarte."

    monkeypatch.setattr(copilot_mod, "_gemini_generate_json", fake_json)
    monkeypatch.setattr(copilot_mod, "_gemini_generate_text", fake_text)

    resp = asyncio.run(
        copilot_mod.run_copilot_chat(
            user=user,
            message="Daisies",
            base_filters=None,
            cat=cat,
            axes_meta=axes_meta,
            valid_genres=["Drama", "Comedy"],
            valid_providers=["MUBI"],
        )
    )
    assert len(resp.references) == 1
    assert resp.references[0].tconst == "tt0060959"
    assert "no disponemos" not in resp.narrative.lower()
    assert "encontramos daisies" in resp.narrative.lower()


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


def test_actors_filter_sanitize_recommend_copilot_and_local_cast(client, monkeypatch):
    import polars as pl
    from backend import actors as actors_mod
    from backend import copilot as copilot_mod
    from contracts.schemas import Filters, UserVector
    from ml.engine.reranker_explainer import rank_candidates

    # 1. sanitize_filters & merge_filters preserve and deduplicate actors
    sanitized = copilot_mod.sanitize_filters(
        Filters(actors=["  Ricardo Darín ", "Ricardo Darín", "  "]),
        valid_genres=["Drama"],
        valid_providers=["MUBI"],
    )
    assert sanitized.actors == ["Ricardo Darín"]
    merged = copilot_mod.merge_filters(
        Filters(actors=["Ricardo Darín"]),
        Filters(actors=["Ricardo Darín", "Emma Stone"]),
        valid_genres=["Drama"],
        valid_providers=["MUBI"],
    )
    assert merged.actors == ["Ricardo Darín", "Emma Stone"]

    # 2. Local cast_names matching in _mask / rank_candidates
    cat = load_catalog(MOCKS_DIR)
    target_tc = str(cat.df["tconst"][0])
    n = cat.df.height
    cat.df = cat.df.with_columns(
        pl.Series("cast_names", [["Ricardo Darín"] if i == 0 else ["Other Actor"] for i in range(n)])
    )
    user = UserVector(**_sample_user(seen=[]))
    local_lanes = rank_candidates(user, cat, Filters(actors=["ricardo darin"]), k=5)
    local_tcs = [
        c.film.tconst
        for c in (local_lanes.optimal + local_lanes.off_radar + local_lanes.stretch + local_lanes.new_releases)
    ]
    assert target_tc in local_tcs
    assert all(tc == target_tc for tc in local_tcs)

    # 3. /recommend resolves actor filmography via backend.actors
    async def fake_resolve_actors(actors, _cat, _cache=None):
        if any("darin" in a.lower() or "darín" in a.lower() for a in actors):
            return {"tt0060959"}
        return set()

    monkeypatch.setattr(actors_mod, "resolve_actors_tconsts", fake_resolve_actors)
    monkeypatch.setattr("backend.app.resolve_actors_tconsts", fake_resolve_actors)
    monkeypatch.setattr("backend.copilot.resolve_actors_tconsts", fake_resolve_actors)

    rec = client.post(
        "/recommend",
        json={"user": _sample_user(seen=[]), "filters": {"actors": ["Ricardo Darín"]}, "k": 5},
    )
    assert rec.status_code == 200
    body = rec.json()
    all_cards = body["optimal"] + body["off_radar"] + body["stretch"] + body["new_releases"]
    assert all(c["film"]["tconst"] == "tt0060959" for c in all_cards)

    # 4. /copilot/chat deterministic fallback honors filters.actors
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    chat = client.post(
        "/copilot/chat",
        json={
            "user": _sample_user(seen=[]),
            "message": "películas de este actor",
            "filters": {"actors": ["Ricardo Darín"]},
        },
    )
    assert chat.status_code == 200
    chat_body = chat.json()
    assert chat_body["copilot"]["filters"]["actors"] == ["Ricardo Darín"]
    chat_cards = (
        chat_body["lanes"]["optimal"]
        + chat_body["lanes"]["off_radar"]
        + chat_body["lanes"]["stretch"]
        + chat_body["lanes"]["new_releases"]
    )
    assert all(c["film"]["tconst"] == "tt0060959" for c in chat_cards)


def test_film_search_actor_fallback_and_wikidata_cache(client, monkeypatch):
    import asyncio
    from collections import OrderedDict
    from backend import actors as actors_mod

    # 1. Mock search_actor_films on /films/search when lexical query has no title matches
    async def fake_search_actor_films(q, _cat, limit=8, _cache=None):
        if "darin" in q.lower():
            return [("tt0060959", "Con Ricardo Darín")][:limit]
        return []

    monkeypatch.setattr("backend.app.search_actor_films", fake_search_actor_films)

    resp = client.get("/films/search", params={"q": "Ricardo Darin", "limit": 5})
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) == 1
    assert items[0]["film"]["tconst"] == "tt0060959"
    assert items[0]["matched_alias"] == "Con Ricardo Darín"

    # 2. Wikidata lookup + LRU cache (no real HTTP calls)
    calls = {"count": 0}

    class FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            calls["count"] += 1
            if "wbsearchentities" in url or "wikidata.org/w/api.php" in url:
                return FakeResp({
                    "search": [
                        {"id": "Q26183505", "label": "Ricardo Darín filmography", "description": "filmography"},
                        {"id": "Q463860", "label": "Ricardo Darín", "description": "Argentine actor"},
                    ]
                })
            return FakeResp({"results": {"bindings": [{"imdb": {"value": "tt0060959"}}]}})

    monkeypatch.setattr(actors_mod, "load_tmdb_api_key", lambda: None)
    monkeypatch.setattr(actors_mod.httpx, "AsyncClient", FakeAsyncClient)

    cat = load_catalog(MOCKS_DIR)
    cache: OrderedDict = OrderedDict()
    label1, tcs1 = asyncio.run(actors_mod.resolve_actor_filmography("Ricardo Darín", cat, cache))
    assert label1 == "Ricardo Darín"
    assert tcs1 == {"tt0060959"}
    assert calls["count"] == 2

    # Second call (even unaccented) hits LRU cache with zero extra HTTP calls
    label2, tcs2 = asyncio.run(actors_mod.resolve_actor_filmography("ricardo darin", cat, cache))
    assert (label2, tcs2) == ("Ricardo Darín", {"tt0060959"})
    assert calls["count"] == 2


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
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)):
        pass
    assert started == []
    assert not [t for t in threading.enumerate() if t.name == "copilot-prewarm"]
