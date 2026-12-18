"""Tests for Gemini Live voice bridge (/copilot/live)."""

import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.copilot_live import (
    COPILOT_LIVE_MODEL,
    COPILOT_LIVE_TRANSLATE_MODEL,
    build_live_setup_payload,
    pcm16_to_wav_bytes,
    resolve_live_model,
)


def test_resolve_live_model_defaults():
    assert resolve_live_model("live") == COPILOT_LIVE_MODEL
    assert resolve_live_model("translate") == COPILOT_LIVE_TRANSLATE_MODEL


def test_build_live_setup_payload_includes_tools_and_transcription():
    payload = build_live_setup_payload(
        model="gemini-4-live",
        system_prompt="Sos un copiloto de cine.",
        tools=[{"functionDeclarations": [{"name": "search_catalog", "description": "Search", "parameters": {"type": "OBJECT"}}]}],
        mode="live",
    )
    setup = payload["setup"]
    assert setup["model"] == "models/gemini-4-live"
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert "inputAudioTranscription" in setup
    assert setup["tools"][0]["functionDeclarations"][0]["name"] == "search_catalog"


def test_build_live_setup_payload_translate_mode_adds_instruction():
    payload = build_live_setup_payload(
        model="gemini-4-live-translate",
        system_prompt="Base prompt.",
        tools=None,
        mode="translate",
    )
    text = payload["setup"]["systemInstruction"]["parts"][0]["text"]
    assert "Modo traducción en vivo activo" in text
    assert "tools" not in payload["setup"]


def test_pcm16_to_wav_bytes_header():
    wav = pcm16_to_wav_bytes(b"\x00\x00" * 160, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"


def test_ws_copilot_live_roundtrip(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "data/mocks")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    app = create_app()

    class FakeGeminiWS:
        def __init__(self):
            self.sent: list[dict] = []
            self._responses = iter([
                json.dumps({"setupComplete": {}}),
                json.dumps({
                    "serverContent": {
                        "inputTranscription": {"text": "Recomendame un thriller"},
                    }
                }),
                json.dumps({
                    "serverContent": {
                        "modelTurn": {"parts": [{"text": "Te sugiero probar con un buen clásico de suspenso."}]},
                        "turnComplete": True,
                    }
                }),
            ])

        async def send(self, raw: str) -> None:
            self.sent.append(json.loads(raw))

        async def recv(self) -> str:
            return next(self._responses)

        async def close(self) -> None:
            return None

    fake_ws = FakeGeminiWS()

    with patch("backend.copilot_live.websockets.connect", new=AsyncMock(return_value=fake_ws)):
        with TestClient(app) as client:
            with client.websocket_connect("/copilot/live") as ws:
                ws.send_json({
                    "type": "start",
                    "mode": "live",
                    "sample_rate": 16000,
                    "transcribe_only": False,
                    "messages": [],
                })
                ready = ws.receive_json()
                assert ready == {"type": "ready", "model": "gemini-4-live"}

                ws.send_bytes(b"\x01\x00" * 320)
                ws.send_json({"type": "stop"})

                events = []
                while True:
                    ev = ws.receive_json()
                    events.append(ev)
                    if ev["type"] == "done":
                        break

                done = events[-1]
                assert done["transcript"] == "Recomendame un thriller"
                assert done["response"]["fallback"] is False
                assert "suspenso" in done["response"]["reply"]
