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

import polars as pl
import yaml
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.actors import resolve_actors_tconsts, search_actor_films
from backend.config import CORS_ORIGINS, DEFAULT_ANCHORS_PATH, DEFAULT_DATA_DIR, MAX_ZIP_BYTES, MIN_IMPORT_SIGNAL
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
    AuthLoginRequest,
    AuthMeResponse,
    AuthRegisterRequest,
    AuthResponse,
    AuthStateUpdateRequest,
    AuthStateUpdateResponse,
    AxisMeta,
    ColdStartStepRequest,
    ColdStartStepResponse,
    CopilotAgentRequest,
    CopilotAgentResponse,
    CopilotChatRequest,
    CopilotChatResponse,
    FilmDetail,
    FilmSearchResult,
    FilterOptionsResponse,
    ImportLetterboxdResponse,
    ProfileViewRequest,
    RecommendRequest,
    SurpriseRequest,
)
from backend.users import (
    StateTooLargeError,
    UsernameTakenError,
    build_user_store,
    create_token,
    hash_password,
    load_auth_secret,
    normalize_username,
    validate_password,
    verify_password,
    verify_token,
)
from contracts.schemas import AXES, DuelPair, Lanes, ProfileView, RecommendationCard
from ml.engine.archetypes import profile_view
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.cold_start_bayes import (
    cold_start_init,
    cold_start_next,
    cold_start_result,
    cold_start_uncertainty,
    cold_start_update,
)
from ml.engine.copilot_session import search_titles
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history
from ml.engine.reranker_explainer import rank_candidates, similar_films, surprise
from ml.engine.review_words import load_background, review_voice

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


def _require_auth_username(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        raise APIError(401, "unauthorized", "Iniciá sesión para acceder a tu cuenta.")
    token = header[7:].strip()
    username = verify_token(token, request.app.state.auth_secret)
    if not username:
        raise APIError(401, "unauthorized", "Tu sesión venció o es inválida. Volvé a iniciar sesión.")
    return username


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
    users_db_path: Path | None = None,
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
        application.state.review_background = load_background(resolved_data_dir)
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
        user_store = build_user_store(users_db_path)
        await user_store.init()
        application.state.user_store = user_store
        application.state.auth_secret = load_auth_secret()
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

    @application.post("/auth/register", response_model=AuthResponse)
    async def auth_register(req: AuthRegisterRequest, request: Request) -> AuthResponse:
        try:
            username = normalize_username(req.username)
            password = validate_password(req.password)
            record = await request.app.state.user_store.create_user(
                username, hash_password(password), req.state
            )
        except UsernameTakenError as exc:
            raise APIError(409, "username_taken", str(exc)) from exc
        except StateTooLargeError as exc:
            raise APIError(413, "state_too_large", str(exc)) from exc
        except ValueError as exc:
            raise APIError(422, "invalid_input", str(exc)) from exc
        token = create_token(record.username, request.app.state.auth_secret)
        return AuthResponse(
            token=token,
            username=record.username,
            state=record.state,
            updated_at=record.updated_at,
        )

    @application.post("/auth/login", response_model=AuthResponse)
    async def auth_login(req: AuthLoginRequest, request: Request) -> AuthResponse:
        try:
            username = normalize_username(req.username)
        except ValueError as exc:
            raise APIError(401, "invalid_credentials", "Usuario o contraseña incorrectos.") from exc
        record = await request.app.state.user_store.get_user(username)
        if record is None or not verify_password(req.password, record.password_hash):
            raise APIError(401, "invalid_credentials", "Usuario o contraseña incorrectos.")
        token = create_token(record.username, request.app.state.auth_secret)
        return AuthResponse(
            token=token,
            username=record.username,
            state=record.state,
            updated_at=record.updated_at,
        )

    @application.get("/auth/me", response_model=AuthMeResponse)
    async def auth_me(request: Request) -> AuthMeResponse:
        username = _require_auth_username(request)
        record = await request.app.state.user_store.get_user(username)
        if record is None:
            raise APIError(401, "unauthorized", "Tu sesión venció o la cuenta ya no existe.")
        return AuthMeResponse(
            username=record.username,
            state=record.state,
            updated_at=record.updated_at,
        )

    @application.put("/auth/state", response_model=AuthStateUpdateResponse)
    async def auth_put_state(req: AuthStateUpdateRequest, request: Request) -> AuthStateUpdateResponse:
        username = _require_auth_username(request)
        try:
            record = await request.app.state.user_store.update_state(username, req.state)
        except StateTooLargeError as exc:
            raise APIError(413, "state_too_large", str(exc)) from exc
        except ValueError as exc:
            raise APIError(422, "invalid_input", str(exc)) from exc
        if record is None:
            raise APIError(401, "unauthorized", "Tu sesión venció o la cuenta ya no existe.")
        return AuthStateUpdateResponse(username=record.username, updated_at=record.updated_at)

    @application.get("/meta/axes", response_model=list[AxisMeta])
    def get_axes_meta(request: Request) -> list[AxisMeta]:
        return request.app.state.axes_meta

    @application.get("/meta/filters", response_model=FilterOptionsResponse)
    def get_filter_options(request: Request) -> FilterOptionsResponse:
        return request.app.state.filter_options

    @application.post("/cold-start/step", response_model=ColdStartStepResponse)
    def cold_start_step(req: ColdStartStepRequest, request: Request) -> ColdStartStepResponse:
        cat = _catalog(request)
        if req.state is None and (req.answer is not None or req.finish):
            raise APIError(422, "invalid_request", "No se puede enviar una respuesta sin estado previo.")
        if req.state is None:
            state = cold_start_init(cat)
        elif req.answer is not None:
            try:
                state = cold_start_update(req.state, req.answer.pair_id, req.answer.choice, req.answer.seen, cat)
            except ValueError as exc:
                raise APIError(422, "invalid_pair", str(exc)) from exc
        else:
            state = req.state

        uncertainty = round(cold_start_uncertainty(state, cat), 4)
        if req.finish:
            result = profile_view(cold_start_result(state), cat)
            return ColdStartStepResponse(state=state, duel=None, result=result, uncertainty=uncertainty)

        next_pair_id = cold_start_next(state, cat, max_duels=req.max_duels)
        if next_pair_id is None:
            result = profile_view(cold_start_result(state), cat)
            return ColdStartStepResponse(state=state, duel=None, result=result, uncertainty=uncertainty)

        row = cat.bank.row(by_predicate=pl.col("pair_id") == next_pair_id, named=True)
        total = req.max_duels if req.max_duels is not None else max(cat.bank.height, len(state.asked) + 1)
        duel = DuelPair(
            pair_id=next_pair_id,
            target_axis=row["target_axis"],
            a=cat.card(row["tconst_a"]),
            b=cat.card(row["tconst_b"]),
            step=len(state.asked) + 1,
            total=total,
        )
        return ColdStartStepResponse(state=state, duel=duel, result=None, uncertainty=uncertainty)

    @application.post("/import/letterboxd", response_model=ImportLetterboxdResponse)
    async def import_letterboxd(request: Request, file: UploadFile = File(...)) -> ImportLetterboxdResponse:
        cat = _catalog(request)
        chunks: list[bytes] = []
        total_size = 0
        chunk_size = 1024 * 1024
        while chunk := await file.read(chunk_size):
            total_size += len(chunk)
            if total_size > MAX_ZIP_BYTES:
                raise APIError(413, "file_too_large", "El archivo supera el límite de 20 MB.")
            chunks.append(chunk)
        raw = b"".join(chunks)

        try:
            history, watchlist, stats = parse_letterboxd_zip(raw, cat)
        except ValueError as exc:
            raise APIError(422, "invalid_zip", str(exc)) from exc

        if len(history) < MIN_IMPORT_SIGNAL:
            raise APIError(422, "not_enough_signal", "Se necesitan al menos 10 películas vistas reconocidas.")

        try:
            # encoding the reviews takes seconds: off the event loop
            user = await run_in_threadpool(user_from_history, history, watchlist, cat)
        except ValueError as exc:
            raise APIError(422, "not_enough_signal", str(exc)) from exc
        result = profile_view(user, cat, history=history)
        bg = request.app.state.review_background
        if bg:
            try:
                result.review_voice = await run_in_threadpool(review_voice, history, bg)
            except Exception as exc:  # the words are optional: never fail the import, never log review text
                logger.warning("review_voice failed: %s", type(exc).__name__)
        return ImportLetterboxdResponse(
            result=result,
            matched=stats.matched,
            unmatched=stats.unmatched,
            unmatched_sample=stats.unmatched_sample,
            unmatched_watchlist=stats.unmatched_watchlist,
        )

    @application.post("/profile/view", response_model=ProfileView)
    def post_profile_view(req: ProfileViewRequest, request: Request) -> ProfileView:
        return profile_view(req.user, _catalog(request))

    @application.post("/recommend", response_model=Lanes)
    async def recommend(req: RecommendRequest, request: Request) -> Lanes:
        cat = _catalog(request)
        actor_tconsts = (
            await resolve_actors_tconsts(req.filters.actors, cat, request.app.state.actor_cache)
            if req.filters and req.filters.actors
            else None
        )
        return await run_in_threadpool(
            functools.partial(rank_candidates, req.user, cat, req.filters, k=req.k, actor_tconsts=actor_tconsts)
        )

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

    @application.post("/surprise", response_model=RecommendationCard)
    async def post_surprise(req: SurpriseRequest, request: Request) -> RecommendationCard:
        cat = _catalog(request)
        actor_tconsts = (
            await resolve_actors_tconsts(req.filters.actors, cat, request.app.state.actor_cache)
            if req.filters and req.filters.actors
            else None
        )
        card = await run_in_threadpool(
            functools.partial(
                surprise,
                req.user,
                cat,
                req.filters,
                seed=req.seed,
                mode=req.mode,
                actor_tconsts=actor_tconsts,
            )
        )
        if card is None:
            raise APIError(404, "no_candidates", "No hay películas candidatas para los filtros actuales.")
        return card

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
