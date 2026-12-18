"""Tests for conversational copilot session memory (chat + voice)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from backend.copilot import AGENT_ROLE_PROMPT, _build_agent_system_prompt, run_copilot_agent
from backend.copilot_live import GeminiLiveSession
from backend.copilot_tools import save_user_memory_tool, tool_status_message
from backend.models import MEMORY_MAX_CHARS, CopilotAgentMessage, MemoryItem, MemoryOp
from ml.engine.catalog import load_catalog

MOCKS_DIR = Path(__file__).resolve().parent.parent / "data" / "mocks"


@pytest.fixture(scope="module")
def mock_catalog():
    return load_catalog(MOCKS_DIR)


def test_memory_item_sanitizes_whitespace_and_truncates():
    item = MemoryItem(id=" m1 ", text="  Le\tgusta\nel   cine  coreano  ")
    assert item.id == "m1"
    assert item.text == "Le gusta el cine coreano"

    long_item = MemoryItem(id="m2", text="x" * (MEMORY_MAX_CHARS + 50))
    assert len(long_item.text) == MEMORY_MAX_CHARS


def test_save_user_memory_tool_add_overwrite_and_fifo():
    working: list[MemoryItem] = []
    ops: list[MemoryOp] = []

    res1 = save_user_memory_tool({"action": "add", "text": "Evita el gore extremo"}, working, ops, max_items=3)
    res2 = save_user_memory_tool({"action": "add", "text": "Ama la ciencia ficción lenta"}, working, ops, max_items=3)
    assert res1 == {"saved": True, "op": "add", "id": "m1", "text": "Evita el gore extremo"}
    assert res2 == {"saved": True, "op": "add", "id": "m2", "text": "Ama la ciencia ficción lenta"}

    # Overwrite preserves FIFO position and does not duplicate
    res_up = save_user_memory_tool(
        {"action": "overwrite", "target_id": "m1", "text": "Evita el gore extremo y los jump scares"},
        working,
        ops,
        max_items=3,
    )
    assert res_up["saved"] is True
    assert [m.id for m in working] == ["m1", "m2"]
    assert working[0].text == "Evita el gore extremo y los jump scares"

    # Unknown target_id fails cleanly without mutating working memory
    res_bad = save_user_memory_tool(
        {"action": "overwrite", "target_id": "m99", "text": "Algo"},
        working,
        ops,
        max_items=3,
    )
    assert res_bad["saved"] is False
    assert len(working) == 2

    # Exact duplicate add is ignored without mutating working memory
    res_dup = save_user_memory_tool(
        {"action": "add", "text": "  ama la ciencia ficción lenta  "},
        working,
        ops,
        max_items=3,
    )
    assert res_dup["saved"] is False
    assert len(working) == 2

    # Adding past max_items evicts oldest (m1) and never reuses old IDs
    save_user_memory_tool({"action": "add", "text": "Prefiere cine asiático"}, working, ops, max_items=3)
    res4 = save_user_memory_tool({"action": "add", "text": "Mira pelis los viernes"}, working, ops, max_items=3)
    assert res4["id"] == "m4"
    assert [m.id for m in working] == ["m2", "m3", "m4"]
    assert tool_status_message("save_user_memory", {"action": "add"}) == "Recordando tu preferencia..."


def test_build_agent_system_prompt_injects_soft_memory():
    assert _build_agent_system_prompt(None, None, []) == AGENT_ROLE_PROMPT
    prompt = _build_agent_system_prompt(
        None,
        None,
        [MemoryItem(id="m1", text="Le gustan los thrillers psicológicos")],
    )
    assert "contexto blando de fondo" in prompt
    assert "- [m1] Le gustan los thrillers psicológicos" in prompt


def test_run_copilot_agent_records_memory_ops_silently_and_preserves_on_failure(monkeypatch, mock_catalog):
    monkeypatch.setattr("backend.copilot.load_gemini_api_key", lambda: "test-key")
    captured_prompts: list[str] = []
    statuses: list[str] = []

    async def fake_step(system_prompt, contents, api_key, model_chain, timeout_s, tools, semaphore):
        captured_prompts.append(system_prompt)
        if len(captured_prompts) == 1:
            return [
                {
                    "functionCall": {
                        "name": "save_user_memory",
                        "args": {"action": "add", "text": "Fanático del cine coreano de los 2000"},
                    }
                }
            ]
        return [{"text": "Anotado mentalmente, te recomiendo algo en esa línea."}]

    async def on_status(msg: str) -> None:
        statuses.append(msg)

    monkeypatch.setattr("backend.copilot._call_gemini_step", fake_step)

    res = asyncio.run(
        run_copilot_agent(
            messages=[CopilotAgentMessage(role="user", content="Soy fanático del cine coreano de los 2000")],
            catalog=mock_catalog,
            memory=[MemoryItem(id="m1", text="Evita musicales")],
            on_status=on_status,
        )
    )
    assert "[m1] Evita musicales" in captured_prompts[0]
    assert statuses == ["Recordando tu preferencia..."]
    assert len(res.memory_ops) == 1
    assert res.memory_ops[0] == MemoryOp(op="add", id="m2", text="Fanático del cine coreano de los 2000")

    # Failure in round 2 still preserves memory_ops from round 1
    call_count = 0

    async def failing_second_step(system_prompt, contents, api_key, model_chain, timeout_s, tools, semaphore):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return [
                {
                    "functionCall": {
                        "name": "save_user_memory",
                        "args": {"action": "overwrite", "target_id": "m1", "text": "Evita musicales y comedias románticas"},
                    }
                }
            ]
        return None

    monkeypatch.setattr("backend.copilot._call_gemini_step", failing_second_step)
    res_fail = asyncio.run(
        run_copilot_agent(
            messages=[CopilotAgentMessage(role="user", content="Tampoco me van las comedias románticas")],
            catalog=mock_catalog,
            memory=[MemoryItem(id="m1", text="Evita musicales")],
        )
    )
    assert res_fail.fallback is True
    assert res_fail.memory_ops == [MemoryOp(op="overwrite", id="m1", text="Evita musicales y comedias románticas")]


def test_live_session_handles_memory_and_fallback(monkeypatch, mock_catalog):
    monkeypatch.setattr("backend.copilot_live.load_gemini_api_key", lambda: "test-key")
    session = GeminiLiveSession(
        catalog=mock_catalog,
        memory=[MemoryItem(id="m1", text="Prefiere películas cortas")],
        transcribe_only=False,
    )
    assert session._working_memory == [MemoryItem(id="m1", text="Prefiere películas cortas")]

    # Simulate fallback when live WS didn't produce a reply
    session._pcm_buffer.extend(b"\x00\x00" * 100)
    mock_fallback = AsyncMock(
        return_value=(
            "[Mensaje de voz]",
            type(
                "Resp",
                (),
                {
                    "reply": "Listo",
                    "fallback": False,
                    "films": {},
                    "logged_films": [],
                    "memory_ops": [MemoryOp(op="add", id="m2", text="Le gusta el noir")],
                },
            )(),
        )
    )
    monkeypatch.setattr("backend.copilot_live._fallback_audio_generate_content", mock_fallback)
    transcript, res = asyncio.run(session.finish_turn())
    assert transcript == "[Mensaje de voz]"
    assert res is not None
    assert res.memory_ops == [MemoryOp(op="add", id="m2", text="Le gusta el noir")]
