"""Tests for Letterboxd ViewerContext integration in the copilot agent and tools."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import numpy as np

from backend import copilot as cp
from backend.copilot_tools import (
    execute_copilot_tool,
    gemini_tool_declarations,
    tool_status_message,
)
from backend.models import CopilotAgentMessage
from contracts.schemas import EvidenceFact, EvidenceFilm, ViewerContext, ViewerEvidence
from ml.engine.catalog import load_catalog

MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"


def _sample_viewer(cat) -> tuple[ViewerContext, str, str]:
    rows = cat.df.head(4).to_dicts()
    fav_tc = str(rows[0]["tconst"])
    rej_tc = str(rows[1]["tconst"])
    wl_tc = str(rows[2]["tconst"])
    evidence = ViewerEvidence(
        n_history=42,
        cut_date=date(2024, 6, 1),
        facts=[
            EvidenceFact(
                id="E0.summary",
                kind="summary",
                n=42,
                values={"n_rated": 35, "mean_rating": 3.7},
            ),
            EvidenceFact(
                id="E3.favorites",
                kind="extremes",
                n=1,
                values={"stage_median": 3.5},
                films=[EvidenceFilm(tconst=fav_tc, rating=5.0, quote="Obra maestra")],
            ),
            EvidenceFact(
                id="E3.rejections",
                kind="extremes",
                n=1,
                values={"stage_median": 3.5},
                films=[EvidenceFilm(tconst=rej_tc, rating=1.5)],
            ),
            EvidenceFact(
                id="E5.taste.c0",
                kind="taste",
                n=35,
                values={
                    "sign": "likes",
                    "tags_positive": ["atmospheric", "slow burn"],
                    "tags_negative": ["slapstick"],
                },
                films=[EvidenceFilm(tconst=fav_tc, rating=5.0)],
            ),
            EvidenceFact(
                id="E5.choice.c1",
                kind="choice",
                n=42,
                values={
                    "direction": "toward_positive",
                    "terms_toward": ["neo-noir"],
                    "terms_away": ["musical"],
                },
            ),
        ],
    )
    ctx = ViewerContext(evidence=evidence, corrections=["La Chimera sí entra"])
    return ctx, fav_tc, wl_tc


def test_viewer_status_messages_and_declarations():
    assert tool_status_message("viewer_profile", {"section": "taste"}) == "Consultando tu historial de Letterboxd..."
    assert tool_status_message("fit_check", {"title": "Blade Runner"}) == "Evaluando qué tanto encaja 'Blade Runner' con tu perfil..."
    assert tool_status_message("fit_check", {}) == "Evaluando qué tanto encaja con tu perfil..."

    no_viewer_names = {d["name"] for d in gemini_tool_declarations(has_viewer=False)[0]["functionDeclarations"]}
    assert "viewer_profile" not in no_viewer_names
    assert "fit_check" not in no_viewer_names

    with_viewer_names = {d["name"] for d in gemini_tool_declarations(has_viewer=True)[0]["functionDeclarations"]}
    assert {"viewer_profile", "fit_check"} <= with_viewer_names


def test_viewer_prompt_summary_is_compact_and_under_800_chars():
    cat = load_catalog(MOCKS_DIR)
    viewer, fav_tc, _ = _sample_viewer(cat)
    summary = cp._build_viewer_prompt_summary(viewer, cat)
    assert len(summary) <= 800
    assert "42 películas" in summary
    assert "2024-06-01" in summary
    assert cat.card(fav_tc).title in summary
    assert "La Chimera sí entra" in summary

    prompt = cp._build_agent_system_prompt(cat, None, viewer=viewer)
    assert "Retrato del espectador" in prompt


def test_viewer_profile_fit_check_and_watchlist_mark():
    cat = load_catalog(MOCKS_DIR)
    viewer, fav_tc, wl_tc = _sample_viewer(cat)

    prof = execute_copilot_tool(cat, "viewer_profile", {"section": "extremes"}, viewer=viewer)
    assert prof["n_history"] == 42
    assert any(f["id"] == "E3.favorites" for f in prof["facts"])
    assert prof["corrections"] == ["La Chimera sí entra"]

    wl_card = cat.card(wl_tc)
    fit = execute_copilot_tool(
        cat,
        "fit_check",
        {"title": wl_card.title},
        viewer=viewer,
        seen=[fav_tc],
        watchlist=[wl_tc],
    )
    assert fit["tconst"] == wl_tc
    assert fit["in_watchlist"] is True
    assert fit["already_seen"] is False

    fit_seen = execute_copilot_tool(cat, "fit_check", {"tconst": fav_tc}, viewer=viewer, seen=[fav_tc])
    assert fit_seen["already_seen"] is True
    assert fit_seen["user_rating"] == 5.0

    search_res = execute_copilot_tool(
        cat,
        "search_catalog",
        {"limit": 12},
        seen=[fav_tc],
        watchlist=[wl_tc],
    )
    assert all(f["tconst"] != fav_tc for f in search_res["films"])
    wl_hits = [f for f in search_res["films"] if f["tconst"] == wl_tc]
    if wl_hits:
        assert wl_hits[0]["in_watchlist"] is True


def test_run_copilot_agent_exposes_viewer_tools(monkeypatch):
    cat = load_catalog(MOCKS_DIR)
    viewer, _, wl_tc = _sample_viewer(cat)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("COPILOT_MODEL", "gemini-test")

    calls = {"n": 0}

    async def fake_step(system_prompt, contents, api_key, model, timeout_s, tools=None):
        calls["n"] += 1
        if calls["n"] == 1:
            names = {d["name"] for d in tools[0]["functionDeclarations"]}
            assert {"viewer_profile", "fit_check"} <= names
            return [{"functionCall": {"name": "viewer_profile", "args": {"section": "taste"}}}]
        return [{"text": "Según tu historial de Letterboxd, buscás atmósferas densas."}]

    monkeypatch.setattr(cp, "_gemini_generate_chat_step", fake_step)
    res = asyncio.run(
        cp.run_copilot_agent(
            [CopilotAgentMessage(role="user", content="¿Qué suelo buscar?")],
            catalog=cat,
            viewer=viewer,
            watchlist=[wl_tc],
        )
    )
    assert not res.fallback
    assert "atmósferas densas" in res.reply


def test_fit_check_film_tags_come_from_the_genome_matrix():
    cat = load_catalog(MOCKS_DIR)
    viewer, fav_tc, wl_tc = _sample_viewer(cat)
    n = cat.df.height
    cat.genome_tags = ["neo-noir", "musical"]
    cat.genome_z = np.tile(np.array([2.0, -1.0], np.float16), (n, 1))
    cat.genome_real = np.ones(n, dtype=bool)

    fit = execute_copilot_tool(cat, "fit_check", {"tconst": wl_tc}, viewer=viewer)
    assert fit["film_tags"] == ["neo-noir"]
    assert fit["matching_likes"] == ["neo-noir"]
    assert "note" not in fit

    cat.genome_real[cat.idx[wl_tc]] = False  # imputed genome: no tags are claimed for the film
    imputed = execute_copilot_tool(cat, "fit_check", {"tconst": wl_tc}, viewer=viewer)
    assert imputed["film_tags"] == []
    assert "sin etiquetas medidas" in imputed["note"]
