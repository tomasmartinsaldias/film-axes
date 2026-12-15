import io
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
    app = create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)
    with TestClient(app) as test_client:
        yield test_client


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

    axes_resp = client.get("/meta/axes")
    assert axes_resp.status_code == 200
    items = axes_resp.json()
    assert [item["key"] for item in items] == list(AXES)
    assert all(item["pos_label"] and item["neg_label"] for item in items)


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
