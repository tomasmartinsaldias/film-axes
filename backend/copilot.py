"""Bounded conversational copilot over deterministic engine ranking (doc 5 §5.2)."""

import asyncio
import json
import logging
import math
import os
import random
import re
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from weakref import WeakKeyDictionary

import httpx
from fastapi.concurrency import run_in_threadpool

from backend.config import ROOT_DIR
from backend.copilot_tools import (
    execute_copilot_tool,
    gemini_tool_declarations,
    tool_status_message,
)
from backend.models import (
    AxisMeta,
    CopilotAgentMessage,
    CopilotAgentResponse,
    LoggedFilmEntry,
)
from contracts.schemas import FilmCard, Filters, Lanes, UserVector
from ml.engine.catalog import Catalog, expand_countries

logger = logging.getLogger(__name__)

COPILOT_MODEL = os.getenv("COPILOT_MODEL", "gemini-3.5-flash-lite")
COPILOT_FALLBACK_MODELS = os.getenv("COPILOT_FALLBACK_MODELS", "gemini-3.1-flash-lite")
COPILOT_TIMEOUT_S = float(os.getenv("COPILOT_TIMEOUT_S", "15.0"))
_DELTA_CACHE_LIMIT = 128
_NARRATIVE_CACHE_LIMIT = 128
_MAX_TRACKED_IPS = 2048
_TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}
COPILOT_RETRY_BUDGET_S = float(os.getenv("COPILOT_RETRY_BUDGET_S", "20.0"))
_MAX_RETRIES = 3  # retries per model, after the first attempt
_RETRY_BASE_S = 1.0  # backoff 1s, 2s, 4s (+-25% jitter)
_RETRY_CAP_S = 8.0  # also caps a server-provided Retry-After


def _copilot_model_chain(primary: str) -> list[str]:
    """Return deduplicated [primary, *fallback_models] chain."""
    raw_fallbacks = _read_env_value("COPILOT_FALLBACK_MODELS", COPILOT_FALLBACK_MODELS)
    extra = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    return list(dict.fromkeys([primary, *extra]))


def _is_transient_llm_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, json.JSONDecodeError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code if exc.response is not None else None
        return status in _TRANSIENT_HTTP_STATUSES
    return False


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Seconds to wait before retry number `attempt` (0-based): Retry-After if sent, else jittered exponential."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        try:
            retry_after = float(exc.response.headers.get("retry-after", ""))
        except ValueError:
            retry_after = float("nan")
        if math.isfinite(retry_after):
            return min(max(retry_after, 0.0), _RETRY_CAP_S)
    return min(_RETRY_BASE_S * 2**attempt, _RETRY_CAP_S) * random.uniform(0.75, 1.25)


async def _retry_transient(call: Callable[[], Awaitable], deadline: float):
    """Await call(); on a transient error retry the same call with backoff while the deadline allows. Re-raises otherwise.

    Retries do not touch the daily budget: it is charged once per step by the caller, and a failed attempt generated nothing.
    """
    attempt = 0
    while True:
        try:
            return await call()
        except Exception as exc:
            if not _is_transient_llm_error(exc) or attempt >= _MAX_RETRIES:
                raise
            delay = _retry_delay(exc, attempt)
            if time.monotonic() + delay >= deadline:
                raise
            logger.warning("Transient LLM error (%s), retry %d in %.1fs", type(exc).__name__, attempt + 1, delay)
            await asyncio.sleep(delay)
            attempt += 1


def _retry_deadline() -> float:
    budget = float(_read_env_value("COPILOT_RETRY_BUDGET_S", str(COPILOT_RETRY_BUDGET_S)))
    return time.monotonic() + budget


def _extract_candidate_text(payload: dict) -> str:
    parts = (payload.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    chunks = [str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")]
    if not chunks and parts:
        chunks = [str(p.get("text", "")) for p in parts if p.get("text")]
    return "".join(chunks).strip()


def _read_env_value(key: str, default: str = "", env_file: Path | None = None) -> str:
    """Read a variable from process env or ROOT_DIR/.env."""
    if env_val := os.environ.get(key, "").strip():
        return env_val
    candidates = [env_file] if env_file is not None else []
    candidates.append(ROOT_DIR / ".env")
    for path in candidates:
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                name, _, value = stripped.partition("=")
                if name.strip() == key and value.strip():
                    return value.strip().strip("\"'")
    return default


def _env_int(key: str, default: int, minimum: int = 1) -> int:
    raw = _read_env_value(key, "")
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


class CopilotRateLimiter:
    """Per-IP sliding-window rate limiter (per minute + per hour)."""

    def __init__(self, per_minute: int = 6, per_hour: int = 30) -> None:
        self.per_minute = max(1, per_minute)
        self.per_hour = max(self.per_minute, per_hour)
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    @classmethod
    def from_env(cls) -> "CopilotRateLimiter":
        return cls(
            per_minute=_env_int("COPILOT_RATE_LIMIT_PER_MIN", 6),
            per_hour=_env_int("COPILOT_RATE_LIMIT_PER_HOUR", 30),
        )

    def check(self, client_key: str, now: float | None = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else now
        bucket = self._hits.get(client_key)
        if bucket is None:
            bucket = deque()
            self._hits[client_key] = bucket
        else:
            self._hits.move_to_end(client_key)

        hour_cutoff = ts - 3600.0
        while bucket and bucket[0] <= hour_cutoff:
            bucket.popleft()

        if len(bucket) >= self.per_hour:
            retry_s = max(1, int(3600.0 - (ts - bucket[0])) + 1)
            return False, retry_s

        min_cutoff = ts - 60.0
        recent_min = [t for t in bucket if t > min_cutoff]
        if len(recent_min) >= self.per_minute:
            retry_s = max(1, int(60.0 - (ts - recent_min[0])) + 1)
            return False, retry_s

        bucket.append(ts)
        while len(self._hits) > _MAX_TRACKED_IPS:
            self._hits.popitem(last=False)
        return True, 0


class CopilotDailyBudget:
    """Global UTC-daily cap on outbound Gemini calls across all users."""

    def __init__(self, daily_limit: int = 300) -> None:
        self.daily_limit = max(0, daily_limit)
        self._day = datetime.now(timezone.utc).date()
        self._used = 0

    @classmethod
    def from_env(cls) -> "CopilotDailyBudget":
        return cls(daily_limit=_env_int("COPILOT_DAILY_LLM_LIMIT", 300, minimum=0))

    def _roll_if_needed(self) -> None:
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self._day = today
            self._used = 0

    def consume(self, calls: int = 1) -> bool:
        self._roll_if_needed()
        if self._used + calls > self.daily_limit:
            return False
        self._used += calls
        return True

    @property
    def remaining(self) -> int:
        self._roll_if_needed()
        return max(0, self.daily_limit - self._used)

_DELTA_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "delta": {
            "type": "ARRAY",
            "items": {"type": "NUMBER"},
        },
        "filters": {
            "type": "OBJECT",
            "properties": {
                "runtime_min": {"type": "INTEGER", "nullable": True},
                "runtime_max": {"type": "INTEGER", "nullable": True},
                "year_min": {"type": "INTEGER", "nullable": True},
                "year_max": {"type": "INTEGER", "nullable": True},
                "genres_include": {"type": "ARRAY", "items": {"type": "STRING"}},
                "genres_exclude": {"type": "ARRAY", "items": {"type": "STRING"}},
                "providers": {"type": "ARRAY", "items": {"type": "STRING"}},
                "languages": {"type": "ARRAY", "items": {"type": "STRING"}},
                "countries": {"type": "ARRAY", "items": {"type": "STRING"}},
                "directors": {"type": "ARRAY", "items": {"type": "STRING"}},
                "actors": {"type": "ARRAY", "items": {"type": "STRING"}},
                "theme": {"type": "STRING", "nullable": True},
            },
            "required": ["genres_include", "genres_exclude", "providers"],
        },
        "reference_titles": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
    },
    "required": ["delta", "filters", "reference_titles"],
}


def load_gemini_api_key(env_file: Path | None = None) -> str | None:
    """Read GEMINI_API_KEY from environment or ROOT_DIR/.env, returning None when absent."""
    val = _read_env_value("GEMINI_API_KEY", "", env_file=env_file)
    return val or None


def catalog_filter_options(cat: Catalog) -> tuple[list[str], list[str]]:
    """Return sorted unique genres and streaming providers present in the catalog."""
    genres: set[str] = set()
    if "genres" in cat.df.columns:
        for row in cat.df["genres"].to_list():
            genres.update(g.strip() for g in (row or []) if g and g.strip())

    providers: set[str] = set()
    if "providers" in cat.df.columns:
        for row in cat.df["providers"].to_list():
            providers.update(p.strip() for p in (row or []) if p and p.strip())

    return sorted(genres), sorted(providers)


def sanitize_filters(
    filters: Filters | None,
    valid_genres: list[str],
    valid_providers: list[str],
    valid_languages: list[str] | None = None,
    valid_countries: list[str] | None = None,
) -> Filters:
    """Normalize filter vocabularies and drop unknown values."""
    if filters is None:
        return Filters()
    genre_map = {g.lower(): g for g in valid_genres}
    provider_map = {p.lower(): p for p in valid_providers}
    lang_set = {lang.strip().lower() for lang in (valid_languages or []) if lang.strip()}
    country_set = {c.strip().upper() for c in (valid_countries or []) if c.strip()}

    genres_include = list(dict.fromkeys(
        genre_map[g.strip().lower()] for g in filters.genres_include if g.strip().lower() in genre_map
    ))
    genres_exclude = list(dict.fromkeys(
        genre_map[g.strip().lower()] for g in filters.genres_exclude if g.strip().lower() in genre_map
    ))
    providers = list(dict.fromkeys(
        provider_map[p.strip().lower()] for p in filters.providers if p.strip().lower() in provider_map
    ))
    languages = list(dict.fromkeys(
        lang.strip().lower()
        for lang in filters.languages
        if isinstance(lang, str) and lang.strip() and (not lang_set or lang.strip().lower() in lang_set)
    ))
    countries = [
        c
        for c in expand_countries(filters.countries)
        if not country_set or c in country_set
    ]
    directors = list(dict.fromkeys(
        d.strip() for d in filters.directors if isinstance(d, str) and d.strip()
    ))
    actors = list(dict.fromkeys(
        a.strip() for a in filters.actors if isinstance(a, str) and a.strip()
    ))
    theme = filters.theme.strip() if isinstance(filters.theme, str) and filters.theme.strip() else None

    return Filters(
        runtime_min=filters.runtime_min,
        runtime_max=filters.runtime_max,
        year_min=filters.year_min,
        year_max=filters.year_max,
        genres_include=genres_include,
        genres_exclude=genres_exclude,
        providers=providers,
        languages=languages,
        countries=countries,
        directors=directors,
        actors=actors,
        theme=theme,
    )


def merge_filters(
    base: Filters | None,
    incoming: Filters | None,
    valid_genres: list[str],
    valid_providers: list[str],
    valid_languages: list[str] | None = None,
    valid_countries: list[str] | None = None,
) -> Filters:
    """Merge existing UI filters with copilot-extracted filters, validating vocabulary."""
    b = sanitize_filters(base, valid_genres, valid_providers, valid_languages, valid_countries)
    inc = sanitize_filters(incoming, valid_genres, valid_providers, valid_languages, valid_countries)
    inc_excl = set(inc.genres_exclude)
    inc_incl = set(inc.genres_include)
    return Filters(
        runtime_min=inc.runtime_min if inc.runtime_min is not None else b.runtime_min,
        runtime_max=inc.runtime_max if inc.runtime_max is not None else b.runtime_max,
        year_min=inc.year_min if inc.year_min is not None else b.year_min,
        year_max=inc.year_max if inc.year_max is not None else b.year_max,
        genres_include=[g for g in dict.fromkeys(b.genres_include + inc.genres_include) if g not in inc_excl],
        genres_exclude=[g for g in dict.fromkeys(b.genres_exclude + inc.genres_exclude) if g not in inc_incl],
        providers=list(dict.fromkeys(b.providers + inc.providers)),
        languages=list(dict.fromkeys(b.languages + inc.languages)),
        countries=list(dict.fromkeys(b.countries + inc.countries)),
        directors=list(dict.fromkeys(b.directors + inc.directors)),
        actors=list(dict.fromkeys(b.actors + inc.actors)),
        theme=inc.theme if inc.theme is not None else b.theme,
    )


def _build_delta_prompt(
    message: str,
    axes_meta: list[AxisMeta],
    valid_genres: list[str],
    valid_providers: list[str],
) -> str:
    axes_lines = "\n".join(
        f"- [{i}] {m.key}: +1 = {m.pos_label} | -1 = {m.neg_label}"
        for i, m in enumerate(axes_meta)
    )
    return (
        "You translate a user's film request into structured parameters for a deterministic recommender.\n"
        "NEVER recommend film titles or invent IMDb IDs (tconst).\n"
        "Return JSON matching the schema with:\n"
        "1) `delta`: 7 floats in [-1, 1] in the exact axis order below (0.0 when neutral/unspecified).\n"
        f"{axes_lines}\n"
        "2) `filters`:\n"
        f"- `genres_include`: IMDb English genre names (ALL required), ONLY from: {valid_genres}\n"
        f"- `genres_exclude`: IMDb English genre names to exclude, ONLY from: {valid_genres}\n"
        f"- `providers`: streaming providers (ANY match), ONLY from: {valid_providers}\n"
        "- `languages`: ISO 639-1 lowercase language codes when requested (e.g. \"es\", \"ko\", \"ja\"), else [].\n"
        "- `countries`: ISO 3166-1 alpha-2 uppercase country codes (e.g. \"AR\", \"KR\", \"FR\") or macro-regions "
        "(\"LATAM\", \"EUROPE\", \"ASIA\", \"NORDIC\", \"NORTH_AMERICA\", \"AFRICA\", \"OCEANIA\") when requested, else [].\n"
        "- `directors`: director names explicitly requested by the user, else [].\n"
        "- `actors`: actor or actress names explicitly requested by the user (e.g. \"Ricardo Darín\", \"Emma Stone\"), else [].\n"
        "- `runtime_min`, `runtime_max`, `year_min`, `year_max`: integer bounds or null.\n"
        "- `theme`: expand the underlying theme or metaphor into 5-12 concrete English film/plot motifs and "
        "synopsis vocabulary (HyDE-style, never just literal translation), or null.\n"
        "  Examples:\n"
        "  * 'una película con temática de dobles, de perseguir lo ilusorio, ficción y realidad' -> "
        "'doppelganger double identity obsession illusion blurring fiction reality dream psychological'\n"
        "  * 'el transporte como vehículo que no solo te cambia de espacio, sino que transforma' -> "
        "'road movie journey car train inner transformation self-discovery existential travel'\n"
        "3) `reference_titles`: exact film titles named by the user as references (including Spanish or original titles as written, plus the English title if known).\n\n"
        f"USER REQUEST:\n{message.strip()}"
    )


async def _gemini_generate_json(prompt: str, api_key: str, model: str, timeout_s: float) -> dict:
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
            "responseSchema": _DELTA_RESPONSE_SCHEMA,
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.post(url, json=body, headers={"x-goog-api-key": api_key})
        resp.raise_for_status()
        payload = resp.json()
    return json.loads(_extract_candidate_text(payload))


async def _gemini_generate_text(prompt: str, api_key: str, model: str, timeout_s: float) -> str:
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 768},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.post(url, json=body, headers={"x-goog-api-key": api_key})
        resp.raise_for_status()
        payload = resp.json()
    return _extract_candidate_text(payload)


AGENT_ROLE_PROMPT = (
    "Sos el Copiloto cinéfilo de film-axes: conversás en español rioplatense, de forma cercana y concisa, y ayudás a encontrar "
    "y entender películas de un catálogo real. Usás las herramientas cuando el usuario pide películas, quiere desarmar una o "
    "guarda una que vio; para saludos o charla general respondés directo.\n\n"
    "Cómo buscar: distinguí tema/trama, tono/ánimo y contexto (con quién/cuándo va en tono, no en tema). "
    "Combiná canales de `search_catalog`. Para temas, buscá conceptos cortos siempre en inglés (no español) con `find_tags` "
    "sin desambiguar de antemano. Los tags son subgéneros, conflictos o climas, no sustantivos abstractos: "
    "mirá `examples` y `clues`. No fuerces tags: usá `tags` (centrales) o `soft_tags` (dudosos) "
    "solo si hay vínculo claro; si `find_tags` da vacío o sin match claro, no reintentes con sinónimos: pasá directo a `plot_description` (y `keywords` si aporta), "
    "parafraseando fiel al usuario sin sumar motivos ni películas que no mencionó. Si `find_tags` devuelve varias `readings`, buscá con la más "
    "coherente con el resto del pedido y ofrecé las otras en una línea al final.\n\n"
    "Cómo explicar: intentá recomendar 3 o 4 películas (hasta 5 si da; si quedan menos, explicá por qué). "
    "En 1 o 2 oraciones (~35-45 palabras) por película, explicá por qué la elegiste en vez de resumir la sinopsis: "
    "tejé qué situación de la trama, clima o diálogo real (del fragmento de trama, pasaje o lo compartido con la referencia) la "
    "conecta al pedido. Traducí todo a lenguaje cinéfilo natural, sin tecnicismos (tags, keywords, filtros, puntajes, modelo) ni "
    "listas de etiquetas. Si algo no está en los datos, decilo corto ('no tengo datos de que trate de X') en vez de inventarlo; "
    "nunca cuentes giros ni el final ni elogies genérico, sin atribuirle al usuario algo que no dijo. "
    "Año, duración y director salen de las herramientas. `reception_tags` son opiniones de usuarios, no hechos; `keywords` son "
    "etiquetas de TMDB (sirven como filtro y dato real). "
    "Si los datos indican contenido sexual explícito o violencia extrema, avisalo brevemente. "
    "Si la trama o los datos de un resultado contradicen el pedido, no lo recomiendes: mejor pocas buenas que una forzada. "
    "Si no hay coincidencias, decilo y proponé ajustar el criterio.\n\n"
    "Para desarmar una película usá `film_dossier` y leé sus `themes`, su trama y sus pasajes; `neighbors` sirve como "
    "'si te interesa ese costado'. Si `match` es 'approximate', confirmá cuál película quiso decir.\n\n"
    "Si una respuesta trae `note` o `unknown_tags`, ajustá y reintentá una vez. Nunca digas que guardaste una película sin "
    "`logged: true`. Si el usuario opina sin dar la nota, preguntale '¿Cuántas estrellas le pondrías a esa película?' "
    "antes de guardarla (el /10 se divide por 2).\n\n"
    "Formato: al nombrar una película que vino de las herramientas, citala como `[[film:<tconst>|<Título>]]` "
    "(ej. `[[film:tt0000000|Título]]`): la interfaz usa esa marca para mostrar el póster. Si no tenés su `tconst`, "
    "escribí el título normal. No menciones nombres de herramientas ni de campos."
)

_FILM_REF_PATTERN = re.compile(r"\[\[film:(tt\d{5,10})\|([^\[\]|]+?)\]\]", re.IGNORECASE)


_CODE_WRAPPED_REF = re.compile(r"`+\s*(\[\[film:[^\[\]]+?\]\])\s*`+")


_OTHER_REF = re.compile(r"\[\[(?!film:)[a-z_]+:[^|\]]*\|([^\]]*)\]\]", re.IGNORECASE)


def _hydrate_film_citations(reply: str, catalog: Catalog | None) -> tuple[str, dict[str, FilmCard]]:
    """Validate [[film:tconst|title]] tokens against catalog and return hydrated FilmCard map."""
    films: dict[str, FilmCard] = {}

    def _replace(match: re.Match[str]) -> str:
        tconst = match.group(1).lower()
        label = match.group(2).strip()
        if catalog is None:
            return label
        try:
            card = catalog.card(tconst)
        except KeyError:
            return label
        films[tconst] = card
        return f"[[film:{tconst}|{label or card.title}]]"

    reply = _CODE_WRAPPED_REF.sub(r"\1", reply)  # the model sometimes wraps citations in inline code
    cleaned = _FILM_REF_PATTERN.sub(_replace, reply)
    cleaned = _OTHER_REF.sub(lambda m: m.group(1).strip(), cleaned)  # the model imitates the film mark for tags/keywords
    return cleaned, films

_AGENT_FALLBACK_REPLY = (
    "En este momento no puedo conectarme al modelo de lenguaje del Copiloto. "
    "Probá de nuevo en unos instantes."
)
_MAX_TOOL_ROUNDS = 5
_DEGRADED_INTRO = "No pude terminar de redactar la respuesta; estas son las películas que encontré:"


def _degraded_reply(found: list[dict]) -> str | None:
    """Deterministic answer from the last successful search, so a failed step does not throw the work away."""
    lines = [f"- [[film:{f['tconst']}|{str(f['title']).replace('|', ' ').replace(']', ')').replace('[', '(')}]]"
             + (f" ({f['year']})" if f.get("year") else "") for f in found if f.get("tconst") and f.get("title")]
    return f"{_DEGRADED_INTRO}\n" + "\n".join(lines) if lines else None


def _agent_failure(found: list[dict], catalog: Catalog | None, logged: list[LoggedFilmEntry]) -> CopilotAgentResponse:
    degraded = _degraded_reply(found)
    if degraded is None:
        return CopilotAgentResponse(reply=_AGENT_FALLBACK_REPLY, fallback=True)
    reply, films = _hydrate_film_citations(degraded, catalog)
    return CopilotAgentResponse(reply=reply, fallback=True, films=films, logged_films=logged)


def _build_agent_system_prompt(
    catalog: Catalog | None,
    lanes: Lanes | None,
) -> str:
    """Return the agent system prompt (catalog/lanes kept in the signature for callers; no taste imprint)."""
    return AGENT_ROLE_PROMPT


_HTTP_CLIENTS: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


def _get_http_client() -> httpx.AsyncClient:
    """Return a loop-scoped persistent httpx.AsyncClient with keep-alive pooling."""
    loop = asyncio.get_running_loop()
    client = _HTTP_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        _HTTP_CLIENTS[loop] = client
    return client


def _extract_candidate_parts(payload: dict) -> list[dict]:
    return list((payload.get("candidates") or [{}])[0].get("content", {}).get("parts", []))


async def _gemini_generate_chat_step(
    system_prompt: str,
    contents: list[dict],
    api_key: str,
    model: str,
    timeout_s: float,
    tools: list[dict] | None = None,
) -> list[dict]:
    body: dict = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.6, "maxOutputTokens": 1024},
    }
    if tools:
        body["tools"] = tools
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    client = _get_http_client()
    resp = await client.post(url, json=body, headers={"x-goog-api-key": api_key}, timeout=timeout_s)
    resp.raise_for_status()
    payload = resp.json()
    return _extract_candidate_parts(payload)


async def _gemini_generate_chat(
    system_prompt: str,
    contents: list[dict],
    api_key: str,
    model: str,
    timeout_s: float,
) -> str:
    parts = await _gemini_generate_chat_step(system_prompt, contents, api_key, model, timeout_s)
    chunks = [str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")]
    if not chunks and parts:
        chunks = [str(p.get("text", "")) for p in parts if p.get("text")]
    return "".join(chunks).strip()


async def _call_gemini_step(
    system_prompt: str,
    contents: list[dict],
    api_key: str,
    model_chain: list[str],
    timeout_s: float,
    tools: list[dict] | None,
    semaphore: asyncio.Semaphore | None,
) -> list[dict] | None:
    deadline = _retry_deadline()
    for idx, candidate_model in enumerate(model_chain):

        async def attempt(model: str = candidate_model) -> list[dict]:
            if semaphore is None:
                return await _gemini_generate_chat_step(system_prompt, contents, api_key, model, timeout_s, tools=tools)
            async with semaphore:  # released while backing off
                return await _gemini_generate_chat_step(system_prompt, contents, api_key, model, timeout_s, tools=tools)

        try:
            parts = await _retry_transient(attempt, deadline)
            if parts:
                return parts
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", "")
            logger.warning("Copilot agent failed on %s (%s %s)", candidate_model, type(exc).__name__, status)
            if not _is_transient_llm_error(exc) or idx == len(model_chain) - 1:
                break
            await asyncio.sleep(0.3)
    return None


async def run_copilot_agent(
    messages: list[CopilotAgentMessage],
    catalog: Catalog | None = None,
    user: UserVector | None = None,
    filters: Filters | None = None,
    lanes: Lanes | None = None,
    daily_budget: CopilotDailyBudget | None = None,
    semaphore: asyncio.Semaphore | None = None,
    on_status: Callable[[str], Awaitable[None]] | None = None,
) -> CopilotAgentResponse:
    """Run a conversational turn with optional in-memory catalog & recommender function calling."""
    model = _read_env_value("COPILOT_MODEL", COPILOT_MODEL).strip() or "gemini-3.5-flash-lite"
    timeout_s = float(_read_env_value("COPILOT_TIMEOUT_S", str(COPILOT_TIMEOUT_S)))
    api_key = load_gemini_api_key()
    if not api_key:
        return CopilotAgentResponse(reply=_AGENT_FALLBACK_REPLY, fallback=True)

    model_chain = _copilot_model_chain(model)
    system_prompt = _build_agent_system_prompt(catalog, lanes)

    contents: list[dict] = [
        {
            "role": "model" if msg.role == "assistant" else "user",
            "parts": [{"text": msg.content}],
        }
        for msg in messages
    ]

    tools: list[dict] | None = None
    if catalog is not None:
        available_genres, _ = catalog_filter_options(catalog)
        tools = gemini_tool_declarations(available_genres)
    logged_films_by_tconst: dict[str, LoggedFilmEntry] = {}
    working_user = user.model_copy(deep=True) if user is not None else None
    last_found: list[dict] = []  # films of the last successful search_catalog

    for round_idx in range(_MAX_TOOL_ROUNDS + 1):
        if daily_budget is not None and not daily_budget.consume(1):
            logger.warning("Copilot agent daily LLM budget reached, returning fallback")
            return _agent_failure(last_found, catalog, list(logged_films_by_tconst.values()))

        active_tools = tools if (tools is not None and round_idx < _MAX_TOOL_ROUNDS) else None
        parts = await _call_gemini_step(
            system_prompt, contents, api_key, model_chain, timeout_s, active_tools, semaphore
        )
        if not parts:
            break

        fn_calls = [p["functionCall"] for p in parts if isinstance(p.get("functionCall"), dict)]
        if fn_calls and catalog is not None and round_idx < _MAX_TOOL_ROUNDS:
            contents.append({"role": "model", "parts": parts})
            response_parts: list[dict] = []
            for call in fn_calls:
                fn_name = str(call.get("name") or "")
                fn_args = dict(call.get("args") or {})
                if on_status is not None:
                    await on_status(tool_status_message(fn_name, fn_args))
                result = await run_in_threadpool(
                    execute_copilot_tool,
                    catalog,
                    fn_name,
                    fn_args,
                    user=working_user,
                    base_filters=filters,
                )
                if fn_name == "search_catalog":
                    last_found = result.get("films") or []  # an empty later search must not resurrect old results
                if fn_name == "log_watched_film" and result.get("logged"):
                    tc = str(result["tconst"])
                    rating_val = float(result["rating"])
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
                        working_user.ratings[tc] = rating_val
                response_parts.append(
                    {
                        "functionResponse": {
                            "name": fn_name,
                            "response": result,
                        }
                    }
                )
            contents.append({"role": "user", "parts": response_parts})
            continue

        chunks = [str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")]
        if not chunks:
            chunks = [str(p.get("text", "")) for p in parts if p.get("text")]
        reply = "".join(chunks).strip()
        if reply:
            clean_reply, cited_films = _hydrate_film_citations(reply, catalog)
            return CopilotAgentResponse(
                reply=clean_reply,
                fallback=False,
                films=cited_films,
                logged_films=list(logged_films_by_tconst.values()),
            )
        break

    return _agent_failure(last_found, catalog, list(logged_films_by_tconst.values()))


_FALSE_MISSING_PATTERNS = (
    "no disponemos",
    "no tenemos",
    "no está en el catálogo",
    "no esta en el catalogo",
    "no se encuentra en el catálogo",
    "no se encuentra en el catalogo",
    "no figura en el catálogo",
    "no figura en el catalogo",
    "no contamos con",
)
