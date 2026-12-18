"""Gemini Live API (BidiGenerateContent) voice bridge for the Copilot."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import struct
import wave
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

import httpx
import websockets
from fastapi.concurrency import run_in_threadpool

from backend.copilot import (
    _AGENT_FALLBACK_REPLY,
    _QUOTA_TRACKER,
    COPILOT_FALLBACK_MODELS,
    COPILOT_MODEL,
    COPILOT_TIMEOUT_S,
    CopilotDailyBudget,
    _agent_failure,
    _build_agent_system_prompt,
    _copilot_model_chain,
    _extract_candidate_text,
    _extract_quota_cooldown_s,
    _hydrate_film_citations,
    _is_quota_429,
    _read_env_value,
    catalog_filter_options,
    load_gemini_api_key,
)
from backend.copilot_tools import (
    execute_copilot_tool,
    gemini_tool_declarations,
    tool_status_message,
)
from backend.models import (
    CopilotAgentMessage,
    CopilotAgentResponse,
    LoggedFilmEntry,
    MemoryItem,
    MemoryOp,
)
from contracts.schemas import Filters, Lanes, UserVector
from ml.engine.catalog import Catalog

logger = logging.getLogger(__name__)

COPILOT_LIVE_MODEL = "gemini-4-live"
COPILOT_LIVE_TRANSLATE_MODEL = "gemini-4-live-translate"
_LIVE_WS_BASE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
_LIVE_TURN_TIMEOUT_S = 30.0
_MAX_PCM_BUFFER_BYTES = 16000 * 2 * 120  # 120s max of 16kHz PCM16 mono


LiveMode = Literal["live", "translate"]


def resolve_live_model(mode: LiveMode = "live") -> str:
    """Return the configured Gemini Live model name for the requested mode."""
    if mode == "translate":
        return (
            _read_env_value("COPILOT_LIVE_TRANSLATE_MODEL", COPILOT_LIVE_TRANSLATE_MODEL).strip()
            or COPILOT_LIVE_TRANSLATE_MODEL
        )
    return (
        _read_env_value("COPILOT_LIVE_MODEL", COPILOT_LIVE_MODEL).strip()
        or COPILOT_LIVE_MODEL
    )


def build_live_setup_payload(
    model: str,
    system_prompt: str,
    tools: list[dict] | None,
    mode: LiveMode = "live",
) -> dict:
    """Build the BidiGenerateContent setup payload for Gemini Live."""
    instruction = system_prompt
    if mode == "translate":
        instruction = (
            f"{system_prompt}\n\n"
            "Modo traducción en vivo activo: si el usuario habla en otro idioma, "
            "entendelo naturalmente y respondé en español claro, respetuoso y sin lunfardo ni jerga informal, "
            "manteniendo todas las citas [[film:tconst|Título]]."
        )
    setup: dict = {
        "model": f"models/{model}",
        "generationConfig": {
            "responseModalities": ["AUDIO"],
        },
        "systemInstruction": {
            "parts": [{"text": instruction}],
        },
        "inputAudioTranscription": {},
    }
    if tools:
        setup["tools"] = tools
    return {"setup": setup}


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw 16-bit little-endian PCM bytes in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _record_logged_film(
    result: dict,
    catalog: Catalog,
    logged_films_by_tconst: dict[str, LoggedFilmEntry],
    working_user: UserVector | None,
) -> None:
    if not result.get("logged"):
        return
    tc = str(result["tconst"])
    raw_rating = result.get("rating")
    rating_val = float(raw_rating) if raw_rating is not None else None
    card = catalog.card(tc)
    logged_films_by_tconst[tc] = LoggedFilmEntry(
        tconst=tc,
        title=str(result.get("title") or card.title),
        year=result.get("year", card.year),
        rating=rating_val,
        review=result.get("review"),
        logged_at=result.get("logged_at"),
        film=card,
    )
    if working_user is not None:
        if tc not in working_user.seen:
            working_user.seen.append(tc)
        if rating_val is not None:
            working_user.ratings[tc] = rating_val


async def _fallback_transcribe_audio(
    pcm_bytes: bytes,
    sample_rate: int,
    api_key: str,
    mode: LiveMode,
    daily_budget: CopilotDailyBudget | None,
) -> str:
    """Fallback transcription via generateContent when Live WS yields no transcript."""
    if not pcm_bytes:
        return ""
    if daily_budget is not None and not daily_budget.consume(1):
        return ""

    wav_b64 = base64.b64encode(pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)).decode("ascii")
    primary = _read_env_value("COPILOT_MODEL", COPILOT_MODEL).strip() or "gemini-3.5-flash-lite"
    model_chain = _copilot_model_chain(primary)
    timeout_s = float(_read_env_value("COPILOT_TIMEOUT_S", str(COPILOT_TIMEOUT_S)))

    prompt = (
        "Transcribí exactamente lo que dice el usuario en este audio, sin agregar comentarios ni comillas. "
        "Si el audio está en otro idioma, traducilo de forma natural al castellano."
        if mode == "translate"
        else "Transcribí exactamente lo que dice el usuario en este audio, sin agregar comentarios ni comillas."
    )

    body = {
        "contents": [{
            "role": "user",
            "parts": [
                {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
                {"text": prompt},
            ],
        }],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 400},
    }

    for model in _QUOTA_TRACKER.prioritize(model_chain):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(url, params={"key": api_key}, json=body)
                _QUOTA_TRACKER.record(model, resp.status_code)
                resp.raise_for_status()
                text = _extract_candidate_text(resp.json())
                if text:
                    return text
        except Exception as exc:
            if _is_quota_429(exc):
                _QUOTA_TRACKER.record_quota_exhausted(model, cooldown_s=_extract_quota_cooldown_s(exc))
            logger.warning("Audio transcription fallback failed on %s: %s", model, exc)
    return ""


async def _fallback_audio_generate_content(
    pcm_bytes: bytes,
    sample_rate: int,
    messages: list[CopilotAgentMessage],
    catalog: Catalog | None,
    user: UserVector | None,
    filters: Filters | None,
    lanes: Lanes | None,
    api_key: str,
    daily_budget: CopilotDailyBudget | None,
    on_status: Callable[[str], Awaitable[None]] | None,
    memory: Sequence[MemoryItem] | None = None,
) -> tuple[str, CopilotAgentResponse]:
    """Fallback when the Live WebSocket is unavailable: transcribe/answer via generateContent."""
    if not pcm_bytes:
        return "", CopilotAgentResponse(reply=_AGENT_FALLBACK_REPLY, fallback=True)

    wav_b64 = base64.b64encode(pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)).decode("ascii")
    primary = _read_env_value("COPILOT_MODEL", COPILOT_MODEL).strip() or "gemini-3.5-flash-lite"
    model_chain = _copilot_model_chain(primary)
    timeout_s = float(_read_env_value("COPILOT_TIMEOUT_S", str(COPILOT_TIMEOUT_S)))

    working_memory: list[MemoryItem] = [m.model_copy() for m in (memory or [])]
    memory_ops: list[MemoryOp] = []
    system_prompt = _build_agent_system_prompt(catalog, lanes, working_memory)
    tools: list[dict] | None = None
    if catalog is not None:
        available_genres, _ = catalog_filter_options(catalog)
        tools = gemini_tool_declarations(available_genres)

    contents: list[dict] = [
        {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
        for m in messages
    ]
    contents.append({
        "role": "user",
        "parts": [
            {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
            {"text": "Escuchá el audio del usuario y respondé según tus instrucciones."},
        ],
    })

    logged_films_by_tconst: dict[str, LoggedFilmEntry] = {}
    working_user = user.model_copy(deep=True) if user is not None else None
    last_found: list[dict] = []

    for model in _QUOTA_TRACKER.prioritize(model_chain):
        if daily_budget is not None and not daily_budget.consume(1):
            return "[Mensaje de voz]", _agent_failure(last_found, catalog, list(logged_films_by_tconst.values()), memory_ops)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for round_idx in range(4):
            body: dict = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 900},
            }
            if tools and round_idx < 3:
                body["tools"] = tools
            try:
                async with httpx.AsyncClient(timeout=timeout_s) as client:
                    resp = await client.post(url, params={"key": api_key}, json=body)
                    _QUOTA_TRACKER.record(model, resp.status_code)
                    resp.raise_for_status()
                    payload = resp.json()
            except Exception as exc:
                if _is_quota_429(exc):
                    _QUOTA_TRACKER.record_quota_exhausted(model, cooldown_s=_extract_quota_cooldown_s(exc))
                logger.warning("Audio fallback failed on %s: %s", model, exc)
                break

            parts = (payload.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            fn_calls = [p["functionCall"] for p in parts if isinstance(p.get("functionCall"), dict)]
            if fn_calls and catalog is not None and round_idx < 3:
                contents.append({"role": "model", "parts": parts})
                resp_parts: list[dict] = []
                for call in fn_calls:
                    fn_name = str(call.get("name") or "")
                    fn_args = dict(call.get("args") or {})
                    if on_status is not None and (status_msg := tool_status_message(fn_name, fn_args)):
                        await on_status(status_msg)
                    result = await run_in_threadpool(
                        execute_copilot_tool,
                        catalog,
                        fn_name,
                        fn_args,
                        user=working_user,
                        base_filters=filters,
                        memory=working_memory,
                        memory_ops=memory_ops,
                    )
                    if fn_name == "search_catalog":
                        last_found = result.get("films") or []
                    if fn_name == "log_watched_film":
                        _record_logged_film(result, catalog, logged_films_by_tconst, working_user)
                    resp_parts.append({"functionResponse": {"name": fn_name, "response": result}})
                contents.append({"role": "user", "parts": resp_parts})
                continue

            reply = _extract_candidate_text(payload)
            if reply:
                clean_reply, cited_films = _hydrate_film_citations(reply, catalog)
                return "[Mensaje de voz]", CopilotAgentResponse(
                    reply=clean_reply,
                    fallback=False,
                    films=cited_films,
                    logged_films=list(logged_films_by_tconst.values()),
                    memory_ops=memory_ops,
                )
            break

    return "[Mensaje de voz]", _agent_failure(last_found, catalog, list(logged_films_by_tconst.values()), memory_ops)


class GeminiLiveSession:
    """Streams user PCM16 audio to Gemini Live API and returns a CopilotAgentResponse."""

    def __init__(
        self,
        *,
        mode: LiveMode = "live",
        sample_rate: int = 16000,
        messages: list[CopilotAgentMessage] | None = None,
        catalog: Catalog | None = None,
        user: UserVector | None = None,
        filters: Filters | None = None,
        lanes: Lanes | None = None,
        memory: Sequence[MemoryItem] | None = None,
        daily_budget: CopilotDailyBudget | None = None,
        on_status: Callable[[str], Awaitable[None]] | None = None,
        on_transcript: Callable[[str], Awaitable[None]] | None = None,
        transcribe_only: bool = False,
    ) -> None:
        self.mode = mode
        self.sample_rate = sample_rate
        self.messages = messages or []
        self.catalog = catalog
        self.user = user
        self.filters = filters
        self.lanes = lanes
        self.daily_budget = daily_budget
        self.on_status = on_status
        self.on_transcript = on_transcript
        self.transcribe_only = transcribe_only
        self._pcm_buffer = bytearray()
        self._ws = None
        self._ws_failed = False
        self._transcript_chunks: list[str] = []
        self._reply_chunks: list[str] = []
        self._logged_films: dict[str, LoggedFilmEntry] = {}
        self._working_user = user.model_copy(deep=True) if user is not None else None
        self._working_memory: list[MemoryItem] = [m.model_copy() for m in (memory or [])]
        self._memory_ops: list[MemoryOp] = []
        self._last_found: list[dict] = []
        self._api_key = load_gemini_api_key()
        self._recv_task: asyncio.Task[None] | None = None
        self._turn_done = asyncio.Event()
        self._stopping = False

    async def start(self) -> None:
        if not self._api_key:
            self._ws_failed = True
            return
        if self.daily_budget is not None and not self.daily_budget.consume(1):
            self._ws_failed = True
            return

        model = resolve_live_model(self.mode)
        if self.transcribe_only:
            system_prompt = (
                "Tu única función es escuchar el audio del usuario para transcribirlo. "
                "Respondé de forma mínima."
            )
            tools = None
        else:
            system_prompt = _build_agent_system_prompt(self.catalog, self.lanes, self._working_memory)
            tools = None
            if self.catalog is not None:
                available_genres, _ = catalog_filter_options(self.catalog)
                tools = gemini_tool_declarations(available_genres)

        setup_msg = build_live_setup_payload(model, system_prompt, tools, mode=self.mode)
        ws_url = f"{_LIVE_WS_BASE}?key={self._api_key}"

        try:
            self._ws = await asyncio.wait_for(
                websockets.connect(ws_url, max_size=4 * 1024 * 1024),
                timeout=10.0,
            )
            await self._ws.send(json.dumps(setup_msg))
            raw_ack = await asyncio.wait_for(self._ws.recv(), timeout=10.0)
            ack = json.loads(raw_ack)
            if "error" in ack:
                logger.warning("Gemini Live setup error: %s", ack["error"])
                await self._close_ws()
                self._ws_failed = True
                return

            if self.messages and not self.transcribe_only:
                turns = [
                    {
                        "role": "model" if m.role == "assistant" else "user",
                        "parts": [{"text": m.content}],
                    }
                    for m in self.messages[-12:]
                ]
                await self._ws.send(json.dumps({
                    "clientContent": {"turns": turns, "turnComplete": False},
                }))

            self._recv_task = asyncio.create_task(self._consume_turn_events())
        except Exception as exc:
            logger.warning("Gemini Live WebSocket connect/setup failed (%s): %s", model, exc)
            await self._close_ws()
            self._ws_failed = True

    async def send_audio_chunk(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        if len(self._pcm_buffer) < _MAX_PCM_BUFFER_BYTES:
            remaining = _MAX_PCM_BUFFER_BYTES - len(self._pcm_buffer)
            self._pcm_buffer.extend(pcm_bytes[:remaining])
        if self._ws is None or self._ws_failed:
            return
        try:
            payload = {
                "realtimeInput": {
                    "audio": {
                        "mimeType": f"audio/pcm;rate={self.sample_rate}",
                        "data": base64.b64encode(pcm_bytes).decode("ascii"),
                    }
                }
            }
            await self._ws.send(json.dumps(payload))
        except Exception as exc:
            logger.warning("Gemini Live send_audio_chunk failed: %s", exc)
            self._ws_failed = True
            await self._close_ws()

    async def finish_turn(self) -> tuple[str, CopilotAgentResponse | None]:
        if not self._api_key:
            if self.transcribe_only:
                return "", None
            return "", CopilotAgentResponse(reply=_AGENT_FALLBACK_REPLY, fallback=True)

        if self._ws is not None and not self._ws_failed:
            self._stopping = True
            try:
                await self._ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
                timeout_s = 2.5 if self.transcribe_only else _LIVE_TURN_TIMEOUT_S
                if self._recv_task is not None:
                    await asyncio.wait_for(self._recv_task, timeout=timeout_s)
            except asyncio.TimeoutError:
                pass
            except Exception as exc:
                logger.warning("Gemini Live receive loop failed: %s", exc)
            finally:
                await self._close_ws()

        transcript = "".join(self._transcript_chunks).strip()
        if self.transcribe_only:
            if not transcript:
                if self.on_status is not None:
                    await self.on_status("Transcribiendo audio...")
                transcript = await _fallback_transcribe_audio(
                    pcm_bytes=bytes(self._pcm_buffer),
                    sample_rate=self.sample_rate,
                    api_key=self._api_key,
                    mode=self.mode,
                    daily_budget=self.daily_budget,
                )
            return transcript, None

        reply = "".join(self._reply_chunks).strip()
        if reply:
            clean_reply, cited_films = _hydrate_film_citations(reply, self.catalog)
            return transcript or "[Mensaje de voz]", CopilotAgentResponse(
                reply=clean_reply,
                fallback=False,
                films=cited_films,
                logged_films=list(self._logged_films.values()),
                memory_ops=self._memory_ops,
            )

        # Graceful fallback to generateContent with captured WAV audio
        if self.on_status is not None:
            await self.on_status("Procesando audio...")
        fallback_transcript, fallback_res = await _fallback_audio_generate_content(
            pcm_bytes=bytes(self._pcm_buffer),
            sample_rate=self.sample_rate,
            messages=self.messages,
            catalog=self.catalog,
            user=self.user,
            filters=self.filters,
            lanes=self.lanes,
            api_key=self._api_key,
            daily_budget=self.daily_budget,
            on_status=self.on_status,
            memory=self._working_memory,
        )
        if self._memory_ops:
            fallback_res.memory_ops = [*self._memory_ops, *fallback_res.memory_ops]
        return fallback_transcript, fallback_res

    async def _consume_turn_events(self) -> None:
        assert self._ws is not None
        try:
            while True:
                raw = await self._ws.recv()
                msg = json.loads(raw)
                if "error" in msg:
                    logger.warning("Gemini Live server error: %s", msg["error"])
                    break

                server_content = msg.get("serverContent")
                if isinstance(server_content, dict):
                    input_tx = server_content.get("inputTranscription")
                    if isinstance(input_tx, dict) and input_tx.get("text"):
                        piece = str(input_tx["text"])
                        self._transcript_chunks.append(piece)
                        if self.on_transcript is not None:
                            await self.on_transcript("".join(self._transcript_chunks).strip())

                    if not self.transcribe_only:
                        model_turn = server_content.get("modelTurn")
                        if isinstance(model_turn, dict):
                            for part in model_turn.get("parts") or []:
                                if isinstance(part, dict) and part.get("text") and not part.get("thought"):
                                    self._reply_chunks.append(str(part["text"]))

                    if server_content.get("turnComplete"):
                        if not self.transcribe_only or self._stopping:
                            break

                tool_call = msg.get("toolCall")
                if isinstance(tool_call, dict) and self.catalog is not None and not self.transcribe_only:
                    fn_responses: list[dict] = []
                    for call in tool_call.get("functionCalls") or []:
                        call_id = str(call.get("id") or "")
                        fn_name = str(call.get("name") or "")
                        fn_args = dict(call.get("args") or {})
                        if self.on_status is not None and (status_msg := tool_status_message(fn_name, fn_args)):
                            await self.on_status(status_msg)
                        result = await run_in_threadpool(
                            execute_copilot_tool,
                            self.catalog,
                            fn_name,
                            fn_args,
                            user=self._working_user,
                            base_filters=self.filters,
                            memory=self._working_memory,
                            memory_ops=self._memory_ops,
                        )
                        if fn_name == "search_catalog":
                            self._last_found = result.get("films") or []
                        if fn_name == "log_watched_film":
                            _record_logged_film(result, self.catalog, self._logged_films, self._working_user)
                        fn_responses.append({
                            "id": call_id,
                            "name": fn_name,
                            "response": result,
                        })
                    if fn_responses:
                        await self._ws.send(json.dumps({
                            "toolResponse": {"functionResponses": fn_responses},
                        }))
        except websockets.ConnectionClosed:
            pass
        finally:
            self._turn_done.set()

    async def _close_ws(self) -> None:
        if self._recv_task is not None and not self._recv_task.done():
            self._recv_task.cancel()
        self._recv_task = None
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
