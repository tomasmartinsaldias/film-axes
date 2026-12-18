"""Agent robustness: transient retries, degraded reply, argument normalisation, runtime filter and payload."""

from __future__ import annotations

import asyncio
import json

import httpx
import numpy as np
import polars as pl
import scipy.sparse as sp

from backend import copilot as cp
from backend import copilot_tools as ct
from backend.models import CopilotAgentMessage
from ml.engine.catalog import Catalog


def _http_error(status: int, headers: dict | None = None) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://example.test")
    return httpx.HTTPStatusError("x", request=req, response=httpx.Response(status, request=req, headers=headers))


def _cat(n: int = 4) -> Catalog:
    tconsts = [f"tt{i:07d}" for i in range(n)]
    df = pl.DataFrame({
        "tconst": tconsts, "title": [f"Film {i}" for i in range(n)], "year": [2000 + i for i in range(n)],
        "genres": [["Drama"]] * n, "director_names": [["D"]] * n, "average_rating": [7.0] * n,
        "num_votes": [1000 * (n - i) for i in range(n)], "original_language": ["en"] * n, "overview": ["x"] * n,
        "runtime_minutes": [80, 100, 130, None][:n],
    }, schema_overrides={"average_rating": pl.Float32})
    return Catalog(df=df, M=np.zeros((n, 7), np.float32), idx={t: i for i, t in enumerate(tconsts)},
                   knn=sp.csr_matrix((n, n), dtype=np.float32), lookup=pl.DataFrame(), D=np.zeros((n, 384), np.float16))


def _step(monkeypatch, outcomes):
    """Script _gemini_generate_chat_step: each item is an exception to raise or parts to return."""
    calls: list[str] = []

    async def fake(system_prompt, contents, api_key, model, timeout_s, tools=None):
        calls.append(model)
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(cp, "_gemini_generate_chat_step", fake)
    monkeypatch.setattr(cp, "_retry_delay", lambda exc, attempt: 0.0)
    return calls


def test_retries_same_model_before_falling_to_the_next(monkeypatch):
    calls = _step(monkeypatch, [_http_error(503), _http_error(429), [{"text": "ok"}]])
    parts = asyncio.run(cp._call_gemini_step("s", [], "k", ["a", "b"], 5.0, None, None))
    assert parts == [{"text": "ok"}] and calls == ["a", "a", "a"]


def test_non_transient_error_is_not_retried(monkeypatch):
    calls = _step(monkeypatch, [_http_error(400), [{"text": "ok"}]])
    assert asyncio.run(cp._call_gemini_step("s", [], "k", ["a"], 5.0, None, None)) is None
    assert calls == ["a"]


def test_retry_stops_when_the_budget_is_spent(monkeypatch):
    monkeypatch.setenv("COPILOT_RETRY_BUDGET_S", "0")
    calls = _step(monkeypatch, [_http_error(503)] * 8)
    assert asyncio.run(cp._call_gemini_step("s", [], "k", ["a"], 5.0, None, None)) is None
    assert calls == ["a"]


def test_retry_delay_honours_retry_after_with_cap():
    assert cp._retry_delay(_http_error(429, {"retry-after": "3"}), 0) == 3.0
    assert cp._retry_delay(_http_error(429, {"retry-after": "60"}), 0) == cp._RETRY_CAP_S
    assert 0.7 <= cp._retry_delay(_http_error(503), 0) <= 1.3
    assert 3.0 <= cp._retry_delay(_http_error(503), 2) <= 5.0


def test_retries_do_not_consume_extra_daily_budget(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("COPILOT_MODEL", "a")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "")
    _step(monkeypatch, [_http_error(503), _http_error(503), [{"text": "hola"}]])
    budget = cp.CopilotDailyBudget(daily_limit=1)
    res = asyncio.run(cp.run_copilot_agent([CopilotAgentMessage(role="user", content="hola")], daily_budget=budget))
    assert res.reply == "hola" and not res.fallback


def test_failed_step_after_a_search_returns_the_found_films(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("COPILOT_MODEL", "a")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "")
    cat = _cat()
    monkeypatch.setattr(cp, "catalog_filter_options", lambda c: (["Drama"], []))
    _step(monkeypatch, [[{"functionCall": {"name": "search_catalog", "args": {"genres": ["Drama"], "limit": 2}}}]]
          + [_http_error(503)] * 4)
    res = asyncio.run(cp.run_copilot_agent([CopilotAgentMessage(role="user", content="drama")], catalog=cat))
    assert res.reply.startswith("No pude terminar de redactar la respuesta; estas son las películas que encontré:")
    assert "[[film:tt0000000|Film 0]]" in res.reply and "tt0000000" in res.films and res.fallback


def test_failure_without_results_keeps_the_generic_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "")
    _step(monkeypatch, [_http_error(503)] * 4)
    res = asyncio.run(cp.run_copilot_agent([CopilotAgentMessage(role="user", content="hola")]))
    assert res.reply == cp._AGENT_FALLBACK_REPLY and res.fallback


def test_argument_names_are_normalised_and_unknown_ones_reported():
    cat = _cat()
    res = ct.execute_copilot_tool(cat, "search_catalog", {"Genres": ["Drama"], "Limit": 1, "bogus": 1, "other": 2})
    assert res["count"] == 1 and res["note"].endswith("unknown parameters ignored: bogus, other")
    clean = ct.execute_copilot_tool(cat, "search_catalog", {"genres": ["Drama"]})
    assert "unknown" not in clean.get("note", "")  # a plain call reports no ignored parameters


def test_runtime_filter_and_payload():
    cat = _cat()
    both = ct.execute_copilot_tool(cat, "search_catalog", {"runtime_min": 90, "runtime_max": 120})
    assert [f["tconst"] for f in both["films"]] == ["tt0000001"] and both["films"][0]["runtime"] == 100
    assert [f["runtime"] for f in ct.execute_copilot_tool(cat, "search_catalog", {})["films"]] == [80, 100, 130, None]
    only_max = ct.execute_copilot_tool(cat, "search_catalog", {"runtime_max": 90})
    assert [f["tconst"] for f in only_max["films"]] == ["tt0000000"]
    decl = {d["name"]: d for d in ct.gemini_tool_declarations()[0]["functionDeclarations"]}
    props = decl["search_catalog"]["parameters"]["properties"]
    assert "runtime_min" in props and "runtime_max" in props
    assert len(json.dumps(both, ensure_ascii=False)) < 5000


def test_dossier_includes_runtime():
    cat = _cat()
    assert ct.film_dossier_tool(cat, tconst="tt0000002")["film"]["runtime"] == 130


def test_exact_argument_wins_over_a_misspelled_duplicate():
    cat = _cat()
    res = ct.execute_copilot_tool(cat, "search_catalog", {"Limit": 3, "limit": 1})
    assert res["count"] == 1
    res = ct.execute_copilot_tool(cat, "search_catalog", {"limit": 1, "Limit": 3})
    assert res["count"] == 1


def test_runtime_filter_notes_missing_data_and_column():
    cat = _cat()
    res = ct.execute_copilot_tool(cat, "search_catalog", {"runtime_max": 200})
    assert res["note"].startswith("runtime filter: 1 films without runtime excluded") and res["count"] == 3
    assert "note" not in ct.execute_copilot_tool(cat, "search_catalog", {})
    cat.df = cat.df.drop("runtime_minutes")
    res = ct.execute_copilot_tool(cat, "search_catalog", {"runtime_min": 90})
    assert res["note"].startswith("runtime filter unavailable") and res["count"] == 4


def test_retry_after_not_finite_is_ignored():
    for bad in ("nan", "inf", "-inf"):
        assert cp._retry_delay(_http_error(429, {"retry-after": bad}), 0) <= 1.3 + (cp._RETRY_CAP_S if bad == "-inf" else 0)
    assert 0.7 <= cp._retry_delay(_http_error(429, {"retry-after": "nan"}), 0) <= 1.3


def test_empty_later_search_clears_previous_results(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("COPILOT_MODEL", "a")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "")
    cat = _cat()
    monkeypatch.setattr(cp, "catalog_filter_options", lambda c: (["Drama"], []))
    call = lambda args: [{"functionCall": {"name": "search_catalog", "args": args}}]  # noqa: E731
    _step(monkeypatch, [call({"limit": 2}), call({"year_min": 2999})] + [_http_error(503)] * 4)
    res = asyncio.run(cp.run_copilot_agent([CopilotAgentMessage(role="user", content="x")], catalog=cat))
    assert res.reply == cp._AGENT_FALLBACK_REPLY


def test_citations_wrapped_in_inline_code_are_unwrapped():
    cat = _cat()
    text = "Mirá `[[film:tt0000001|Film 1]]` y ``[[film:tt0000002|Film 2]]``, no `código`."
    out, films = cp._hydrate_film_citations(text, cat)
    assert out == "Mirá [[film:tt0000001|Film 1]] y [[film:tt0000002|Film 2]], no `código`."
    assert set(films) == {"tt0000001", "tt0000002"}


def test_non_film_marks_become_plain_text():
    """The model sometimes copies the film mark for tags or keywords; the UI only knows [[film:...]]."""
    from backend.copilot import _hydrate_film_citations

    text, films = _hydrate_film_citations("Cae en la [[tag:corruption|corrupción]] y el [[keyword:corrupt politician|poder]].", None)
    assert text == "Cae en la corrupción y el poder."
    assert films == {}


def test_quota_exhausted_model_deprioritized_and_health_reports_fallback(monkeypatch):
    tracker = cp._QuotaTracker()
    tracker.record_quota_exhausted("primary-m", cooldown_s=120.0, now=100.0)
    assert tracker.is_quota_blocked("primary-m", now=150.0)
    assert tracker.prioritize(["primary-m", "fallback-m"], now=150.0) == ["fallback-m", "primary-m"]
    assert not tracker.is_quota_blocked("primary-m", now=250.0)
    assert tracker.prioritize(["primary-m", "fallback-m"], now=250.0) == ["primary-m", "fallback-m"]

    tracker.record_quota_exhausted("primary-m", cooldown_s=120.0)
    monkeypatch.setattr(cp, "_QUOTA_TRACKER", tracker)
    monkeypatch.setenv("COPILOT_MODEL", "primary-m")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "fallback-m")
    health = cp.get_quota_health()
    assert health["model"] == "fallback-m"
    assert health["state"] == "green"
    assert "fallback-m" in health["reason"]


def test_extract_quota_cooldown_s_parses_retry_delay():
    req = httpx.Request("POST", "https://example.test")
    exc_big = httpx.HTTPStatusError(
        "x",
        request=req,
        response=httpx.Response(429, request=req, text='{"error": {"details": [{"retryDelay": "18866s"}]}}'),
    )
    exc_small = httpx.HTTPStatusError(
        "x",
        request=req,
        response=httpx.Response(429, request=req, text='{"error": {"details": [{"retryDelay": "5s"}]}}'),
    )
    assert cp._extract_quota_cooldown_s(exc_big) == 1800.0
    assert cp._extract_quota_cooldown_s(exc_small) == 60.0


def test_final_round_function_call_triggers_clean_synthesis(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("COPILOT_MODEL", "a")
    monkeypatch.setenv("COPILOT_FALLBACK_MODELS", "")
    cat = _cat()
    monkeypatch.setattr(cp, "catalog_filter_options", lambda c: (["Drama"], []))

    seen_calls: list[tuple[bool, bool]] = []
    call_search = [{"functionCall": {"name": "search_catalog", "args": {"limit": 2}}}]

    async def fake_step(system_prompt, contents, api_key, model, timeout_s, tools=None):
        has_fn_history = any(
            isinstance(p, dict) and ("functionCall" in p or "functionResponse" in p)
            for turn in contents
            for p in turn.get("parts", [])
        )
        seen_calls.append((tools is not None, has_fn_history))
        if len(seen_calls) <= cp._MAX_TOOL_ROUNDS + 1:
            return call_search
        return [{"text": "Te recomiendo [[film:tt0000000|Film 0]]."}]

    monkeypatch.setattr(cp, "_gemini_generate_chat_step", fake_step)
    res = asyncio.run(cp.run_copilot_agent([CopilotAgentMessage(role="user", content="Drama")], catalog=cat))
    assert not res.fallback
    assert "Film 0" in res.reply
    assert "tt0000000" in res.films
    # Final synthesis call must have tools=None and no functionCall/functionResponse history
    assert seen_calls[-1] == (False, False)
