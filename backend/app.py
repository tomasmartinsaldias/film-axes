"""FastAPI stateless app delegating all scoring and modeling to ml.engine."""

import asyncio
import functools
import json
import logging
import os
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.actors import search_actor_films
from backend.config import CORS_ORIGINS, DEFAULT_ANCHORS_PATH, DEFAULT_DATA_DIR
from backend.copilot import (
    CopilotDailyBudget,
    CopilotRateLimiter,
    _env_int,
    catalog_filter_options,
    run_copilot_agent,
    run_copilot_chat,
)
from backend.copilot_tools import execute_copilot_tool
from backend.errors import APIError, register_exception_handlers
from backend.media import enrich_film_media
from backend.models import (
    AxisMeta,
    CopilotAgentRequest,
    CopilotAgentResponse,
    CopilotChatRequest,
    CopilotChatResponse,
    FilmDetail,
    FilmSearchResult,
    FilterOptionsResponse,
)
from contracts.schemas import AXES
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.copilot_session import search_titles
from ml.engine.reranker_explainer import similar_films

logger = logging.getLogger(__name__)


def _load_axes_meta(anchors_path: Path) -> list[AxisMeta]:
    payload = yaml.safe_load(anchors_path.read_text(encoding="utf-8"))
    axes = payload["axes"]
    return [
        AxisMeta(
            key=axis,
            pos_label=axes[axis]["pos"]["label"],
            neg_label=axes[axis]["neg"]["label"],
        )
        for axis in AXES
    ]


def _catalog(request: Request) -> Catalog:
    return request.app.state.catalog


def _prewarm_copilot_tools(cat: Catalog) -> None:
    """Build the copilot's lazy caches (thematic index, encoders, tag and keyword embeddings) in the background,
    so the first user does not wait 7-10 s on find_tags and the first search."""
    try:
        execute_copilot_tool(cat, "find_tags", {"concepts": ["loneliness"]})
        execute_copilot_tool(cat, "search_catalog", {"tags": ["loneliness"], "limit": 1})
        logger.info("copilot tools prewarmed")
    except Exception:  # noqa: BLE001 - warming is best effort; the first request builds what is missing
        logger.warning("copilot prewarm failed", exc_info=True)


def create_app(
    data_dir: Path | None = None,
    anchors_path: Path | None = None,
) -> FastAPI:
    """Build the FastAPI application loading catalog and axis metadata on startup."""
    resolved_data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    resolved_anchors_path = Path(anchors_path) if anchors_path is not None else DEFAULT_ANCHORS_PATH
    if data_dir is None:
        os.environ.setdefault("DATA_DIR", str(resolved_data_dir))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        cat = load_catalog(resolved_data_dir)
        application.state.catalog = cat
        if _env_int("COPILOT_PREWARM", 1, minimum=0):  # off in tests (conftest): it loads encoders and builds the thematic caches
            threading.Thread(target=_prewarm_copilot_tools, args=(cat,), name="copilot-prewarm", daemon=True).start()
        application.state.axes_meta = _load_axes_meta(resolved_anchors_path)
        genres, providers = catalog_filter_options(cat)
        application.state.filter_options = FilterOptionsResponse(genres=genres, providers=providers)
        application.state.copilot_cache = OrderedDict()
        application.state.copilot_narrative_cache = OrderedDict()
        application.state.copilot_limiter = CopilotRateLimiter.from_env()
        application.state.copilot_budget = CopilotDailyBudget.from_env()
        application.state.copilot_semaphore = asyncio.Semaphore(
            _env_int("COPILOT_MAX_CONCURRENT", 3)
        )
        application.state.media_cache = OrderedDict()
        application.state.boot_id = uuid.uuid4().hex
        application.state.actor_cache = OrderedDict()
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

    @application.get("/meta/filters", response_model=FilterOptionsResponse)
    def get_filter_options(request: Request) -> FilterOptionsResponse:
        return request.app.state.filter_options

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

    @application.post("/copilot/chat", response_model=CopilotChatResponse, deprecated=True)
    async def post_copilot_chat(req: CopilotChatRequest, request: Request) -> CopilotChatResponse:
        _enforce_copilot_rate_limit(request)
        opts: FilterOptionsResponse = request.app.state.filter_options
        return await run_copilot_chat(
            user=req.user,
            message=req.message,
            base_filters=req.filters,
            cat=_catalog(request),
            axes_meta=request.app.state.axes_meta,
            valid_genres=opts.genres,
            valid_providers=opts.providers,
            delta_cache=request.app.state.copilot_cache,
            narrative_cache=request.app.state.copilot_narrative_cache,
            daily_budget=request.app.state.copilot_budget,
            semaphore=request.app.state.copilot_semaphore,
            actor_cache=request.app.state.actor_cache,
        )

    @application.post("/copilot/agent", response_model=CopilotAgentResponse)
    async def post_copilot_agent(req: CopilotAgentRequest, request: Request) -> CopilotAgentResponse:
        _enforce_copilot_rate_limit(request)
        return await run_copilot_agent(
            messages=req.messages,
            catalog=_catalog(request),
            user=req.user,
            filters=req.filters,
            lanes=req.lanes,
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

    @application.get("/films/search", response_model=list[FilmSearchResult])
    async def search_films(request: Request, q: str = "", limit: int = 8) -> list[FilmSearchResult]:
        cat = _catalog(request)
        capped = max(1, min(20, limit))
        lexical = await run_in_threadpool(
            functools.partial(search_titles, q, cat, capped, allow_fuzzy=False, allow_semantic=False)
        )
        if lexical:
            matches = (
                await run_in_threadpool(search_titles, q, cat, capped)
                if len(lexical) < capped
                else lexical
            )
        else:
            actor_matches = (
                await search_actor_films(q, cat, capped, request.app.state.actor_cache)
                if len(q.strip()) >= 4
                else []
            )
            matches = actor_matches or await run_in_threadpool(search_titles, q, cat, capped)
        return [FilmSearchResult(film=cat.card(tc), matched_alias=alias) for tc, alias in matches]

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
