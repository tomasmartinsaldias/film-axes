"""TDD tests for the conversational /copilot/agent endpoint."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app

ROOT = Path(__file__).resolve().parents[1]
MOCKS_DIR = ROOT / "data" / "mocks"
ANCHORS_PATH = ROOT / "data" / "curated" / "anchors_14.yaml"


@pytest.fixture()
def client():
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        yield tc


def test_copilot_agent_rejects_invalid_payloads(client):
    empty_msgs = client.post("/copilot/agent", json={"messages": []})
    assert empty_msgs.status_code == 422

    bad_role = client.post(
        "/copilot/agent",
        json={"messages": [{"role": "system", "content": "hola"}]},
    )
    assert bad_role.status_code == 422

    blank_content = client.post(
        "/copilot/agent",
        json={"messages": [{"role": "user", "content": "   "}]},
    )
    assert blank_content.status_code == 422


def test_copilot_agent_returns_fallback_without_api_key(client, monkeypatch, tmp_path):
    from backend import copilot as copilot_mod

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(copilot_mod, "ROOT_DIR", tmp_path)

    resp = client.post(
        "/copilot/agent",
        json={"messages": [{"role": "user", "content": "Quiero ver una película de Star Wars"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is True
    assert isinstance(body["reply"], str)
    assert len(body["reply"]) > 0


def test_copilot_agent_multi_turn_chat_with_role_prompt_only(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "gemini-secondary")

    captured: dict = {}

    async def fake_generate_chat(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        captured["system_prompt"] = system_prompt
        captured["contents"] = list(contents)
        captured["api_key"] = api_key
        captured["model"] = model
        captured["tools"] = tools
        return [{"text": "Si te interesa Star Wars, te recomiendo Star Wars: Episode IV - A New Hope (1977) o The Empire Strikes Back (1980)."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_generate_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={
                "messages": [
                    {"role": "user", "content": "Hola"},
                    {"role": "assistant", "content": "¡Hola! ¿Qué tenés ganas de ver hoy?"},
                    {"role": "user", "content": "Busco una película de Star Wars"},
                ]
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert "Empire Strikes Back" in body["reply"]
    assert captured["model"] == "gemini-primary"
    assert captured["api_key"] == "test-key"
    assert "películas" in captured["system_prompt"].lower()
    # Multi-turn history mapped to Gemini user/model roles
    assert captured["contents"] == [
        {"role": "user", "parts": [{"text": "Hola"}]},
        {"role": "model", "parts": [{"text": "¡Hola! ¿Qué tenés ganas de ver hoy?"}]},
        {"role": "user", "parts": [{"text": "Busco una película de Star Wars"}]},
    ]


def test_copilot_agent_falls_back_to_secondary_model_and_handles_total_failure(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "gemini-secondary")

    calls: list[str] = []

    async def flaky_chat(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        calls.append(model)
        if model == "gemini-primary":
            req = httpx.Request("POST", "https://example.test")
            raise httpx.HTTPStatusError(
                "unavailable",
                request=req,
                response=httpx.Response(503, request=req),
            )
        return [{"text": "Probá con Blade Runner (1982)."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", flaky_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        ok = tc.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": "Algo de ciencia ficción"}]},
        )
        assert ok.status_code == 200
        assert ok.json()["fallback"] is False
        assert "Blade Runner" in ok.json()["reply"]
        assert calls == ["gemini-primary", "gemini-secondary"]

        async def always_down(*_args, **_kwargs):
            req = httpx.Request("POST", "https://example.test")
            raise httpx.HTTPStatusError(
                "down",
                request=req,
                response=httpx.Response(503, request=req),
            )

        monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", always_down)
        down = tc.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": "Algo de ciencia ficción"}]},
        )
        assert down.status_code == 200
        assert down.json()["fallback"] is True
        assert len(down.json()["reply"]) > 0


def test_copilot_agent_respects_rate_limit_and_daily_budget(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_HOUR", "10")
    monkeypatch.setenv("COPILOT_DAILY_LLM_LIMIT", "1")

    async def fake_chat(*_args, **_kwargs) -> list[dict]:
        return [{"text": "Te sugiero Arrival (2016)."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        r1 = tc.post("/copilot/agent", json={"messages": [{"role": "user", "content": "Hola"}]})
        assert r1.status_code == 200
        assert r1.json()["fallback"] is False

        # Daily budget (1) exhausted -> deterministic fallback without 429
        r2 = tc.post("/copilot/agent", json={"messages": [{"role": "user", "content": "Otra"}]})
        assert r2.status_code == 200
        assert r2.json()["fallback"] is True

        # Per-minute rate limit (2) exceeded -> 429
        r3 = tc.post("/copilot/agent", json={"messages": [{"role": "user", "content": "Tercera"}]})
        assert r3.status_code == 429
        assert r3.json()["error"] == "rate_limited"


def test_copilot_tools_search_and_details_with_multiple_matches():
    from backend.copilot_tools import (
        get_film_details_tool,
        search_catalog_tool,
        tool_status_message,
    )
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    sample_row = cat.df.row(0, named=True)
    sample_genre = (sample_row.get("genres") or ["Drama"])[0]
    sample_title = str(sample_row["title"])

    res = search_catalog_tool(cat, genres=[sample_genre], limit=50)
    assert res["count"] <= 15
    assert res["count"] >= 1
    assert all(sample_genre in f["genres"] for f in res["films"])

    details = get_film_details_tool(cat, title=sample_title)
    assert details["count"] >= 1
    assert details["films"][0]["title"] == sample_title
    assert "ax_artifice" not in details["films"][0]

    assert "Hurgando" in tool_status_message("search_catalog", {"genres": ["Fantasy"]})
    assert "Dune" in tool_status_message("get_film_details", {"title": "Dune"})


def test_get_film_details_levenshtein_typo_fallback():
    from backend.copilot_tools import (
        get_film_details_tool,
        levenshtein_distance,
        max_typo_distance,
    )
    from ml.engine.catalog import load_catalog

    assert max_typo_distance(2) == 0
    assert max_typo_distance(5) == 1
    assert max_typo_distance(10) == 2
    assert max_typo_distance(18) == 3
    assert levenshtein_distance("dune", "dunn", max_dist=2) == 1
    assert levenshtein_distance("dune", "interstellar", max_dist=2) > 2

    cat = load_catalog(MOCKS_DIR)
    sample_title = next(
        str(r["title"]) for r in cat.df.iter_rows(named=True) if len(str(r["title"])) >= 6
    )
    # Introduce a subtle 1-character typo in the middle of the title.
    typo_title = sample_title[:3] + sample_title[4:]
    details = get_film_details_tool(cat, title=typo_title)
    assert details["count"] >= 1
    assert any(f["title"] == sample_title for f in details["films"])

    # Completely unrelated gibberish should not match.
    no_match = get_film_details_tool(cat, title="xyzqwertyuiopasdf")
    assert no_match["count"] == 0


def test_copilot_agent_stream_emits_tool_status_and_done(monkeypatch):
    from backend import copilot as copilot_mod
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    sample_title = str(cat.df.row(0, named=True)["title"])

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    step = {"n": 0}

    async def scripted_gemini(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        step["n"] += 1
        if step["n"] == 1:
            return [{"functionCall": {"name": "get_film_details", "args": {"title": sample_title}}}]
        return [{"text": f"{sample_title} es una gran elección."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", scripted_gemini)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        resp = tc.post(
            "/copilot/agent/stream",
            json={"messages": [{"role": "user", "content": f"Contame de qué trata {sample_title}"}]},
        )

    assert resp.status_code == 200
    body = resp.text
    assert "event: status" in body
    assert f"Buscando '{sample_title}' en el catálogo..." in body
    assert "event: done" in body
    assert sample_title in body


def test_hydrate_film_citations_validates_against_catalog():
    from backend.copilot import _hydrate_film_citations
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    row = cat.df.row(0, named=True)
    valid_tc = str(row["tconst"])
    valid_title = str(row["title"])

    raw = (
        f"Mirá [[film:{valid_tc}|{valid_title}]] y también "
        "[[film:tt99999999|Película Inventada]]."
    )
    cleaned, films = _hydrate_film_citations(raw, cat)

    assert f"[[film:{valid_tc}|{valid_title}]]" in cleaned
    assert "tt99999999" not in cleaned
    assert "Película Inventada" in cleaned
    assert valid_tc in films
    assert films[valid_tc].title == valid_title
    assert "tt99999999" not in films


def test_copilot_agent_injects_five_lane_imprint_and_exposes_recommender_tool(monkeypatch):
    from backend import copilot as copilot_mod
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    sample_card = cat.card(str(cat.df.row(0, named=True)["tconst"]))

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("rank_candidates should not re-run automatically without the tool")

    monkeypatch.setattr(copilot_mod, "rank_candidates", fail_if_called)

    captured: dict = {}

    async def fake_chat(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        captured["system_prompt"] = system_prompt
        captured["tools"] = tools
        return [{"text": "Para hoy te sugiero algo tranquilo pero con tensión."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    user_payload = {
        "u": [0.4, -0.2, 0.3, 0.1, 0.5, -0.1, 0.2],
        "source": "coldstart",
        "anchors_pool": [],
        "seen": [],
    }
    lanes_payload = {
        "optimal": [
            {
                "film": sample_card.model_dump(),
                "score": 0.91,
                "explanation": {
                    "contributions": {"artifice": 50.0},
                    "anchors": [],
                    "consensus_deviation": False,
                    "contrasts": [],
                    "shared_motifs": ["atmospheric"],
                },
            }
        ],
        "off_radar": [],
        "stretch": [],
        "watchlist": [],
        "new_releases": [],
    }
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={
                "messages": [{"role": "user", "content": "¿Qué me recomendás para ver hoy?"}],
                "user": user_payload,
                "lanes": lanes_payload,
            },
        )

    assert resp.status_code == 200
    assert resp.json()["fallback"] is False
    prompt = captured["system_prompt"]
    assert "Impronta de gusto del usuario" in prompt
    assert "NO es un formato fijo" in prompt
    assert "Afinidad directa con tu perfil" in prompt
    assert sample_card.title in prompt
    decl_names = {d["name"] for d in captured["tools"][0]["functionDeclarations"]}
    assert {"search_catalog", "get_film_details", "find_tags", "film_dossier"} <= decl_names
    assert "recommend_for_user" not in decl_names


def test_copilot_agent_executes_recommend_for_user_tool(monkeypatch):
    from backend import copilot as copilot_mod
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    sample_row = cat.df.row(0, named=True)
    sample_tc = str(sample_row["tconst"])
    sample_title = str(sample_row["title"])

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    step = {"n": 0}
    seen_tool_response: dict = {}

    async def scripted_gemini(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        step["n"] += 1
        if step["n"] == 1:
            return [
                {
                    "functionCall": {
                        "name": "recommend_for_user",
                        "args": {"genres_exclude": ["Horror"], "k": 3},
                    }
                }
            ]
        tool_parts = contents[-1]["parts"]
        seen_tool_response.update(tool_parts[0]["functionResponse"]["response"])
        return [{"text": f"Podés probar con [[film:{sample_tc}|{sample_title}]]."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", scripted_gemini)

    user_payload = {
        "u": [0.2, 0.1, -0.3, 0.0, 0.4, 0.2, -0.1],
        "source": "coldstart",
        "anchors_pool": [],
        "seen": [],
    }
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={
                "messages": [{"role": "user", "content": "Recomendame algo pero sin terror"}],
                "user": user_payload,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert sample_tc in body["films"]
    assert "lanes" in seen_tool_response
    assert seen_tool_response["total"] >= 1


def test_copilot_agent_does_not_run_hyde_prestep(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")
    captured: dict = {}

    async def fake_hyde(prompt: str, api_key: str, model: str, timeout_s: float) -> dict:
        return {
            "hyde_text": "space rebellion galaxy empire mentor destiny",
            "soft_genres": ["Sci-Fi"],
            "soft_year_min": 1975,
            "soft_year_max": 1985,
            "soft_language": "en",
        }

    async def fake_chat(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        captured["system_prompt"] = system_prompt
        captured["contents"] = list(contents)
        return [{"text": "Te sugiero algo en esa línea."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_hyde_json", fake_hyde)
    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    user_msg = "Quiero algo melancólico de viajes espaciales y destino"
    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": user_msg}]},
        )

    assert resp.status_code == 200
    assert resp.json()["fallback"] is False
    assert "Complemento HyDE del pedido actual" not in captured["system_prompt"]
    assert "space rebellion galaxy empire mentor destiny" not in captured["system_prompt"]
    assert "[[film:tt" in captured["system_prompt"]
    assert captured["contents"] == [{"role": "user", "parts": [{"text": user_msg}]}]


def test_copilot_agent_skips_hyde_gracefully_on_error(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    async def broken_hyde(prompt: str, api_key: str, model: str, timeout_s: float) -> dict:
        raise httpx.TimeoutException("hyde timeout")

    async def ok_chat(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        assert "Complemento HyDE" not in system_prompt
        return [{"text": "Podemos buscar por otro lado."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_hyde_json", broken_hyde)
    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", ok_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": "Busco una historia íntima sobre el paso del tiempo"}]},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert "Podemos buscar" in body["reply"]


def test_hyde_soft_search_scores_without_hard_cutoffs():
    from backend.copilot_tools import hyde_soft_search
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    results = hyde_soft_search(
        cat,
        hyde_text="quiet emotional drama family memory",
        soft_genres=["NonExistentGenre"],
        soft_year_min=2999,
        soft_language="zz",
        limit=5,
    )
    assert len(results) == 5
    assert all("tconst" in r and "title" in r for r in results)


def test_log_watched_film_tool_and_agent_response(monkeypatch):
    from backend import copilot as copilot_mod
    from backend.copilot_tools import log_watched_film_tool
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    sample_row = cat.df.row(0, named=True)
    sample_title = str(sample_row["title"])
    sample_tconst = str(sample_row["tconst"])

    direct = log_watched_film_tool(
        cat,
        title=sample_title,
        rating=4.3,
        review='El usuario dijo: "Me encantó la fotografía".',
    )
    assert direct["logged"] is True
    assert direct["tconst"] == sample_tconst
    assert direct["rating"] == 4.5
    assert "Me encantó" in direct["review"]

    ratio_one = log_watched_film_tool(cat, title=sample_title, rating="1/10")
    assert ratio_one["rating"] == 0.5
    ratio_eight = log_watched_film_tool(cat, title=sample_title, rating="8/10")
    assert ratio_eight["rating"] == 4.0

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    calls = {"n": 0}
    captured = {}

    async def fake_chat(
        system_prompt: str,
        contents: list[dict],
        api_key: str,
        model: str,
        timeout_s: float,
        tools: list[dict] | None = None,
    ) -> list[dict]:
        calls["n"] += 1
        captured["system_prompt"] = system_prompt
        if calls["n"] == 1:
            return [
                {
                    "functionCall": {
                        "name": "log_watched_film",
                        "args": {
                            "title": sample_title,
                            "rating": 4.0,
                            "review": 'El usuario comentó: "Muy buena".',
                        },
                    }
                }
            ]
        return [{"text": f"Anotado, guardé {sample_title} con 4 estrellas."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR, anchors_path=ANCHORS_PATH)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={
                "messages": [
                    {"role": "user", "content": f"Vi {sample_title} y me pareció muy buena"},
                    {"role": "assistant", "content": "¿Cuántas estrellas le pondrías a esa película?"},
                    {"role": "user", "content": "4 estrellas"},
                ]
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert len(body["logged_films"]) == 1
    assert body["logged_films"][0]["tconst"] == sample_tconst
    assert body["logged_films"][0]["rating"] == 4.0
    assert body["logged_films"][0]["review"] == 'El usuario comentó: "Muy buena".'
    assert "¿Cuántas estrellas le pondrías a esa película?" in captured["system_prompt"]
