"""FastAPI stateless app delegating all scoring and modeling to ml.engine."""

import asyncio
import json
import logging
import os
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.config import CORS_ORIGINS, DEFAULT_DATA_DIR
from backend.copilot import (
    CopilotDailyBudget,
    CopilotRateLimiter,
    _env_int,
    get_quota_health,
    run_copilot_agent,
)
from backend.copilot_live import GeminiLiveSession, LiveMode, resolve_live_model
from backend.copilot_tools import execute_copilot_tool
from backend.errors import APIError, register_exception_handlers
from backend.media import enrich_film_media
from backend.models import (
    MEMORY_MAX_ITEMS,
    CopilotAgentMessage,
    CopilotAgentRequest,
    CopilotAgentResponse,
    FilmDetail,
    MemoryItem,
)
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.reranker_explainer import similar_films

logger = logging.getLogger(__name__)


def _catalog(request: Request) -> Catalog:
    return request.app.state.catalog


def _prewarm_copilot_tools(cat: Catalog) -> None:
    """Build the copilot's lazy caches (thematic index, encoders, tag and keyword embeddings) in the background,
    so the first user does not wait 7-10 s on find_tags and the first search."""
    try:
        execute_copilot_tool(cat, "find_tags", {"concepts": ["loneliness"]})
        execute_copilot_tool(
            cat,
            "search_catalog",
            {"tags": ["loneliness"], "plot_description": "loneliness in a big city", "limit": 1},
        )
        logger.info("copilot tools prewarmed")
    except Exception:  # noqa: BLE001 - warming is best effort; the first request builds what is missing
        logger.warning("copilot prewarm failed", exc_info=True)


def create_app(
    data_dir: Path | None = None,
) -> FastAPI:
    """Build the FastAPI application loading catalog and axis metadata on startup."""
    resolved_data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    if data_dir is None:
        os.environ.setdefault("DATA_DIR", str(resolved_data_dir))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        cat = load_catalog(resolved_data_dir)
        application.state.catalog = cat
        if _env_int("COPILOT_PREWARM", 1, minimum=0):  # off in tests (conftest): it loads encoders and builds the thematic caches
            threading.Thread(target=_prewarm_copilot_tools, args=(cat,), name="copilot-prewarm", daemon=True).start()
        application.state.copilot_limiter = CopilotRateLimiter.from_env()
        application.state.copilot_budget = CopilotDailyBudget.from_env()
        application.state.copilot_semaphore = asyncio.Semaphore(
            _env_int("COPILOT_MAX_CONCURRENT", 3)
        )
        application.state.media_cache = OrderedDict()
        application.state.boot_id = uuid.uuid4().hex
        yield

    application = FastAPI(title="film-axes API", version="0.1.0", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(application)

    @application.get("/health")
    def health(request: Request) -> dict[str, object]:
        return {
            "status": "ok",
            "catalog_size": _catalog(request).df.height,
            "boot_id": request.app.state.boot_id,
        }

    def _enforce_copilot_rate_limit(request: Request) -> None:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        client_ip = forwarded or (request.client.host if request.client else "unknown")
        allowed, retry_after = request.app.state.copilot_limiter.check(client_ip)
        if not allowed:
            raise APIError(
                429,
                "rate_limited",
                f"Hiciste demasiadas consultas al copiloto. Esperá {retry_after} segundos y probá de nuevo.",
            )

    @application.get("/copilot/quota-status")
    async def get_copilot_quota_status(request: Request) -> dict:
        return get_quota_health(daily_budget=request.app.state.copilot_budget)

    @application.post("/copilot/agent", response_model=CopilotAgentResponse)
    async def post_copilot_agent(req: CopilotAgentRequest, request: Request) -> CopilotAgentResponse:
        _enforce_copilot_rate_limit(request)
        return await run_copilot_agent(
            messages=req.messages,
            catalog=_catalog(request),
            user=req.user,
            filters=req.filters,
            lanes=req.lanes,
            memory=req.memory,
            daily_budget=request.app.state.copilot_budget,
            semaphore=request.app.state.copilot_semaphore,
        )

    @application.post("/copilot/agent/stream")
    async def post_copilot_agent_stream(req: CopilotAgentRequest, request: Request) -> StreamingResponse:
        _enforce_copilot_rate_limit(request)
        cat = _catalog(request)
        budget = request.app.state.copilot_budget
        sem = request.app.state.copilot_semaphore

        async def _event_stream():
            queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()

            async def _on_status(message: str) -> None:
                await queue.put(("status", json.dumps({"message": message}, ensure_ascii=False)))

            async def _runner() -> None:
                try:
                    res = await run_copilot_agent(
                        messages=req.messages,
                        catalog=cat,
                        user=req.user,
                        filters=req.filters,
                        lanes=req.lanes,
                        memory=req.memory,
                        daily_budget=budget,
                        semaphore=sem,
                        on_status=_on_status,
                    )
                    await queue.put(("done", res.model_dump_json()))
                except Exception as exc:
                    logger.exception("Copilot agent stream failed: %s", exc)
                    fallback = CopilotAgentResponse(
                        reply="En este momento no puedo conectarme al modelo de lenguaje del Copiloto. Probá de nuevo en unos instantes.",
                        fallback=True,
                    )
                    await queue.put(("done", fallback.model_dump_json()))
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_runner())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    event_name, payload = item
                    yield f"event: {event_name}\ndata: {payload}\n\n"
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.websocket("/copilot/live")
    async def ws_copilot_live(websocket: WebSocket) -> None:
        await websocket.accept()
        client_ip = websocket.client.host if websocket.client else "unknown"
        allowed, retry_after = websocket.app.state.copilot_limiter.check(client_ip)
        if not allowed:
            await websocket.send_json({
                "type": "error",
                "detail": f"Hiciste demasiadas consultas al copiloto. Esperá {retry_after} segundos y probá de nuevo.",
            })
            await websocket.close(code=1008)
            return

        session: GeminiLiveSession | None = None
        try:
            start_raw = await websocket.receive_text()
            start_msg = json.loads(start_raw)
            if not isinstance(start_msg, dict) or start_msg.get("type") != "start":
                await websocket.send_json({"type": "error", "detail": "Se esperaba el evento inicial 'start'."})
                await websocket.close(code=1003)
                return

            raw_mode = start_msg.get("mode", "live")
            mode: LiveMode = "translate" if raw_mode == "translate" else "live"
            raw_rate = int(start_msg.get("sample_rate") or 16000)
            sample_rate = max(8000, min(48000, raw_rate))
            transcribe_only = bool(start_msg.get("transcribe_only", True))
            raw_messages = start_msg.get("messages") or []
            parsed_messages = [CopilotAgentMessage.model_validate(m) for m in raw_messages[-40:]]
            raw_memory = start_msg.get("memory") or []
            parsed_memory = [MemoryItem.model_validate(m) for m in raw_memory[-MEMORY_MAX_ITEMS:]]

            async def _on_status(message: str) -> None:
                await websocket.send_json({"type": "status", "message": message})

            async def _on_transcript(text: str) -> None:
                await websocket.send_json({"type": "transcript", "text": text})

            session = GeminiLiveSession(
                mode=mode,
                sample_rate=sample_rate,
                messages=parsed_messages,
                catalog=websocket.app.state.catalog,
                memory=parsed_memory,
                daily_budget=websocket.app.state.copilot_budget,
                on_status=_on_status,
                on_transcript=_on_transcript,
                transcribe_only=transcribe_only,
            )
            await session.start()
            await websocket.send_json({"type": "ready", "model": resolve_live_model(mode)})

            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await session.send_audio_chunk(msg["bytes"])
                elif msg.get("text") is not None:
                    ctrl = json.loads(msg["text"])
                    if isinstance(ctrl, dict) and ctrl.get("type") == "stop":
                        break

            transcript, res = await session.finish_turn()
            await websocket.send_json({
                "type": "done",
                "transcript": transcript,
                "response": res.model_dump() if res is not None else None,
            })
        except WebSocketDisconnect:
            logger.info("Copilot live client disconnected")
        except Exception as exc:
            logger.exception("Copilot live session failed: %s", exc)
            try:
                await websocket.send_json({
                    "type": "error",
                    "detail": "No pudimos procesar el audio con el Copiloto en este momento.",
                })
            except Exception:
                pass
        finally:
            if session is not None:
                await session._close_ws()
            try:
                await websocket.close()
            except Exception:
                pass

    @application.get("/films/{tconst}", response_model=FilmDetail)
    async def get_film(tconst: str, request: Request) -> FilmDetail:
        cat = _catalog(request)
        if tconst not in cat.idx:
            raise APIError(404, "film_not_found", f"Película {tconst} no encontrada.")
        card = cat.card(tconst)
        media = await enrich_film_media(tconst, cat, request.app.state.media_cache)
        similar = await run_in_threadpool(similar_films, tconst, cat, 6)
        return FilmDetail(**card.model_dump(), **media, similar_films=similar)

    return application


app = create_app()
