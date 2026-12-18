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
    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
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

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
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
    monkeypatch.setattr(copilot_mod, "_retry_delay", lambda exc, attempt: 0.0)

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

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
        ok = tc.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": "Algo de ciencia ficción"}]},
        )
        assert ok.status_code == 200
        assert ok.json()["fallback"] is False
        assert "Blade Runner" in ok.json()["reply"]
        assert calls == ["gemini-primary"] * (1 + copilot_mod._MAX_RETRIES) + ["gemini-secondary"]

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

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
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

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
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


def test_copilot_agent_has_no_imprint_and_exposes_thematic_tools(monkeypatch):
    from backend import copilot as copilot_mod
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    sample_card = cat.card(str(cat.df.row(0, named=True)["tconst"]))

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("rank_candidates should not re-run automatically without the tool")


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
    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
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
    assert "Impronta de gusto" not in prompt
    assert sample_card.title not in prompt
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
    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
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


def test_copilot_agent_prompt_has_no_hyde_and_no_recommender_hint(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")
    captured: dict = {}

    async def fake_chat(system_prompt, contents, api_key, model, timeout_s, tools=None) -> list[dict]:
        captured["system_prompt"] = system_prompt
        captured["contents"] = list(contents)
        return [{"text": "Te sugiero algo en esa línea."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    user_msg = "Quiero algo melancólico de viajes espaciales y destino"
    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
        resp = tc.post("/copilot/agent", json={"messages": [{"role": "user", "content": user_msg}]})

    assert resp.status_code == 200
    assert resp.json()["fallback"] is False
    assert "HyDE" not in captured["system_prompt"]
    assert "recommend_for_user" not in captured["system_prompt"]
    assert captured["contents"] == [{"role": "user", "parts": [{"text": user_msg}]}]


def test_agent_prompt_is_short_general_and_has_no_test_cases():
    from backend.copilot import AGENT_ROLE_PROMPT as p

    assert len(p) < 3550
    for needle in ("find_tags", "film_dossier", "plot_description", "unknown_tags", "approximate", "[[film:", "reception_tags"):
        assert needle in p
    assert "atribuirle al usuario" in p and "pasaje" in p
    low = p.lower()
    for case in ("blade runner", "doppelganger", "amante", "grief", "las vegas", "star wars", "things we lost", "prestige", "ilusi"):
        assert case not in low
    for gone in ("recommend_for_user", "Letterboxd", "duelo", "zona óptima", "HyDE"):
        assert gone not in p


def test_tool_declarations_are_compact_and_carry_tool_specific_guidance():
    import json

    from backend.copilot_tools import gemini_tool_declarations

    decls = gemini_tool_declarations()
    assert len(json.dumps(decls, ensure_ascii=False)) < 6000
    by_name = {d["name"]: d for d in decls[0]["functionDeclarations"]}
    props = by_name["search_catalog"]["parameters"]["properties"]
    assert "adding no motives" in props["plot_description"]["description"]
    assert "find_tags" in props["tags"]["description"]
    assert "1 to 3 words" in by_name["find_tags"]["parameters"]["properties"]["concepts"]["description"]
    assert "motor de recomendación" not in json.dumps(decls, ensure_ascii=False)


def test_search_payload_for_the_llm_is_compact():
    import json

    from backend.copilot_tools import compact_tool_result

    films = [
        {
            "tconst": f"tt{i:07d}", "title": f"Film {i}", "year": 2000 + i, "genres": ["Drama"] * 3, "director_names": ["Dir"],
            "top_cast": ["A", "B", "C", "D", "E"], "average_rating": 7.1, "original_language": "en", "overview_short": "x" * 190,
            "evidence": {
                "matched_tags": [{"tag": f"tag {j}", "pct": 99 - j, "z": 2.0, "real": True, "kind": "reception" if j == 5 else "theme"} for j in range(8)],
                "seed_links": [{"seed": "tt1", "shared_tags": ["a", "b", "c", "d", "e"], "shared_people": ["P"]}],
                "plot_similarity": 0.5, "tone_similarity": 0.4, "lexical_similarity": None, "genome_imputed": False,
            },
            "channel_ranks": {"themes": 1, "plot": 2, "tone": None, "audience": 3, "lexical": 4},
            "passages": [{"text": "p" * 400, "score": 0.9, "start": 1.0}, {"text": "q", "score": 0.5}] if i < 3 else [],
        }
        for i in range(6)
    ]
    out = compact_tool_result("search_catalog", {"count": 6, "channels_used": ["themes"], "films": films, "note": "n"})
    assert len(json.dumps(out, ensure_ascii=False)) < 5000
    f0 = out["films"][0]
    assert f0["evidence"]["tags"] == ["tag 0", "tag 1", "tag 2", "tag 3", "tag 4"]
    assert f0["evidence"]["reception_tags"] == ["tag 5"] and f0["evidence"]["shared_with_seed"] == ["a", "b", "c", "d"]
    assert len(f0["passage"]) <= 200 and "passage" not in out["films"][3]
    assert not {"channel_ranks", "genres", "top_cast", "average_rating", "original_language"} & set(f0)
    assert out["note"] == "n" and "channels_used" not in out


def test_agent_tool_rounds_cover_tags_search_retry_and_dossier():
    from backend import copilot as copilot_mod

    assert copilot_mod._MAX_TOOL_ROUNDS == 3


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
        review="Le encantó la fotografía.",
    )
    assert direct["logged"] is True
    assert direct["tconst"] == sample_tconst
    assert direct["rating"] is None
    assert "Le encantó" in direct["review"]

    seen_only = log_watched_film_tool(cat, title=sample_title)
    assert seen_only["logged"] is True
    assert seen_only["rating"] is None
    assert seen_only["review"] is None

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
                            "review": "Le pareció muy buena.",
                        },
                    }
                }
            ]
        return [{"text": f"Anotado, registré que viste {sample_title}."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={
                "messages": [
                    {"role": "user", "content": f"Vi {sample_title} y me pareció muy buena"},
                ]
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert len(body["logged_films"]) == 1
    assert body["logged_films"][0]["tconst"] == sample_tconst
    assert body["logged_films"][0]["rating"] is None
    assert body["logged_films"][0]["review"] == "Le pareció muy buena."
    assert "sin pedir puntaje" in captured["system_prompt"]

    # Watched films in seen / user.seen must be excluded from search_catalog recommendations
    from backend.copilot_tools import execute_copilot_tool

    all_res = execute_copilot_tool(cat, "search_catalog", {"limit": 5})
    top_tconst = all_res["films"][0]["tconst"]
    filtered_res = execute_copilot_tool(
        cat,
        "search_catalog",
        {"limit": 5},
        seen=[top_tconst],
    )
    assert all(f["tconst"] != top_tconst for f in filtered_res["films"])


def test_copilot_agent_rate_limit_and_daily_budget(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_HOUR", "10")
    monkeypatch.setenv("COPILOT_DAILY_LLM_LIMIT", "1")

    calls = {"n": 0}

    async def fake_generate_chat(system_prompt, contents, api_key, model, timeout_s, tools=None):
        calls["n"] += 1
        return [{"text": "Te sugiero algo contemplativo."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_generate_chat)

    def ask(local_client, text, ip):
        return local_client.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": text}]},
            headers={"x-forwarded-for": ip},
        )

    with TestClient(create_app(data_dir=MOCKS_DIR)) as local_client:
        r1 = ask(local_client, "cine contemplativo", "10.0.0.1")
        assert r1.status_code == 200
        assert r1.json()["fallback"] is False
        assert calls["n"] == 1

        # same IP, 2nd call within the minute is still allowed but the daily LLM budget (1) is spent -> fallback, no LLM call
        r2 = ask(local_client, "otra consulta", "10.0.0.1")
        assert r2.status_code == 200
        assert r2.json()["fallback"] is True
        assert calls["n"] == 1

        # 3rd call from the same IP exceeds 2/min -> 429
        r3 = ask(local_client, "una más", "10.0.0.1")
        assert r3.status_code == 429
        assert r3.json()["error"] == "rate_limited"

        # a different IP is not rate limited (budget fallback applies, still no extra LLM call)
        r4 = ask(local_client, "desde otra ip", "10.0.0.2")
        assert r4.status_code == 200
        assert r4.json()["fallback"] is True
        assert calls["n"] == 1


def test_quota_tracker_and_endpoint():
    from backend.copilot import _QuotaTracker

    tracker = _QuotaTracker()
    assert tracker.snapshot("gemini-test", now=100.0)["state"] == "green"
    for i in range(4):
        tracker.record("gemini-test", 200, now=100.0 + i)
    assert tracker.snapshot("gemini-test", now=105.0)["state"] == "yellow"
    tracker.record("gemini-test", 429, now=106.0)
    assert tracker.snapshot("gemini-test", now=110.0)["state"] == "red"
    assert tracker.snapshot("gemini-test", now=140.0)["state"] == "yellow"
    assert tracker.snapshot("gemini-test", now=200.0)["state"] == "green"

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
        resp = tc.get("/copilot/quota-status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] in {"green", "yellow", "red"}
    assert "reason" in body and "model" in body


def test_search_catalog_exclude_and_actor_role():
    from backend.copilot_tools import search_catalog_tool
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    rows = cat.df.head(3).to_dicts()
    t0, t1, t2 = str(rows[0]["tconst"]), str(rows[1]["tconst"]), str(rows[2]["tconst"])
    cat.cast_by_tconst = {
        t0: (["Matt Damon", "Actor B", "Actor C"], None),
        t1: (["Actor A", "Actor B", "Matt Damon"], None),
        t2: (["Brad Pitt", "Actor D"], None),
    }

    lead_res = search_catalog_tool(cat, actor="Matt Damon", actor_role="lead")
    assert [f["tconst"] for f in lead_res["films"]] == [t0]

    supp_res = search_catalog_tool(cat, actor="Matt Damon", actor_role="supporting")
    assert [f["tconst"] for f in supp_res["films"]] == [t1]

    excl_actor_res = search_catalog_tool(cat, exclude_actor=["Brad Pitt"])
    excl_tconsts = {f["tconst"] for f in excl_actor_res["films"]}
    assert t2 not in excl_tconsts

    first_dir = (rows[0].get("director_names") or [None])[0]
    if first_dir:
        excl_dir_res = search_catalog_tool(cat, exclude_director=[first_dir])
        assert all(first_dir not in (f.get("director_names") or []) for f in excl_dir_res["films"])


def test_sanitize_search_args_blocks_unmentioned_person_filters():
    from backend.copilot import _sanitize_search_args
    from backend.copilot_tools import _fold_text

    user_q = _fold_text("Desigualdad o lucha de clases con humor negro")
    cleaned, notes = _sanitize_search_args(
        {"director": "Bong Joon Ho", "actor": "Song Kang-ho", "actor_role": "lead", "genres": ["Comedy"]},
        user_q,
    )
    assert "director" not in cleaned
    assert "actor" not in cleaned
    assert "actor_role" not in cleaned
    assert cleaned["genres"] == ["Comedy"]
    assert len(notes) == 2

    user_fincher = _fold_text("Thriller de Fincher sin Brad Pitt")
    cleaned2, notes2 = _sanitize_search_args(
        {"director": "David Fincher", "exclude_actor": ["Brad Pitt", "Morgan Freeman"]},
        user_fincher,
    )
    assert cleaned2["director"] == "David Fincher"
    assert cleaned2["exclude_actor"] == ["Brad Pitt"]
    assert len(notes2) == 1
    assert "Morgan Freeman" in notes2[0]


def test_agent_blocks_memory_citations_from_get_film_details(monkeypatch):
    from backend import copilot as copilot_mod
    from ml.engine.catalog import load_catalog

    cat = load_catalog(MOCKS_DIR)
    rows = cat.df.sort(["num_votes", "average_rating"], descending=[True, True]).head(3).to_dicts()
    searched_tc = str(rows[0]["tconst"])
    searched_title = str(rows[0]["title"])
    smuggled_tc = str(rows[1]["tconst"])
    smuggled_title = str(rows[1]["title"])

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    calls = {"n": 0}

    async def fake_chat(system_prompt, contents, api_key, model, timeout_s, tools=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return [
                {"functionCall": {"name": "search_catalog", "args": {"limit": 1}}},
                {"functionCall": {"name": "get_film_details", "args": {"title": smuggled_title}}},
            ]
        return [
            {
                "text": (
                    f"Te recomiendo [[film:{searched_tc}|{searched_title}]] "
                    f"y también [[film:{smuggled_tc}|{smuggled_title}]]."
                )
            }
        ]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": "Buscame algo de suspenso"}]},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert searched_tc in body["films"]
    assert smuggled_tc not in body["films"]
    assert f"[[film:{searched_tc}|" in body["reply"]
    assert f"[[film:{smuggled_tc}|" not in body["reply"]
    assert smuggled_title in body["reply"]


def test_agent_convergence_stops_redundant_search_rounds(monkeypatch):
    from backend import copilot as copilot_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-primary")

    tools_seen: list[bool] = []

    async def fake_chat(system_prompt, contents, api_key, model, timeout_s, tools=None):
        tools_seen.append(tools is not None)
        if len(tools_seen) <= 2:
            return [{"functionCall": {"name": "search_catalog", "args": {"limit": 4}}}]
        return [{"text": "Listo, acá tenés las opciones."}]

    monkeypatch.setattr(copilot_mod, "_gemini_generate_chat_step", fake_chat)

    with TestClient(create_app(data_dir=MOCKS_DIR)) as tc:
        resp = tc.post(
            "/copilot/agent",
            json={"messages": [{"role": "user", "content": "Recomendame dramas"}]},
        )

    assert resp.status_code == 200
    # Round 1 & 2 had tools; Round 3 forced synthesis (tools=None) because search_catalog converged
    assert tools_seen == [True, True, False]


def test_generation_config_omits_thinking_budget_for_gemini_3():
    from backend.copilot import _generation_config_for_model

    cfg_3 = _generation_config_for_model("gemini-3.5-flash-lite")
    assert "thinkingConfig" not in cfg_3
    assert cfg_3["maxOutputTokens"] == 1024

    cfg_25 = _generation_config_for_model("gemini-2.5-flash")
    assert cfg_25["thinkingConfig"] == {"thinkingBudget": 0}
