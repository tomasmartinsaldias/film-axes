"""Bounded conversational copilot over deterministic engine ranking (doc 5 §5.2)."""

import asyncio
import functools
import json
import logging
import os
import re
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from weakref import WeakKeyDictionary

import httpx
import numpy as np
from fastapi.concurrency import run_in_threadpool

from backend.actors import resolve_actors_tconsts
from backend.config import ROOT_DIR
from backend.copilot_tools import (
    execute_copilot_tool,
    gemini_tool_declarations,
    hyde_soft_search,
    serialize_lanes_for_agent,
    tool_status_message,
)
from backend.models import (
    AxisMeta,
    CopilotAgentMessage,
    CopilotAgentResponse,
    CopilotChatResponse,
    LoggedFilmEntry,
)
from contracts.schemas import AXES, CopilotDelta, FilmCard, Filters, Lanes, UserVector
from ml.engine.catalog import Catalog, expand_countries
from ml.engine.copilot_session import (
    copilot_session_user,
    normalize_title,
    resolve_titles,
    search_titles,
    session_vector,
)
from ml.engine.reranker_explainer import rank_candidates

logger = logging.getLogger(__name__)

COPILOT_MODEL = os.getenv("COPILOT_MODEL", "gemini-3.5-flash-lite")
COPILOT_FALLBACK_MODELS = os.getenv("COPILOT_FALLBACK_MODELS", "gemini-3.1-flash-lite")
COPILOT_TIMEOUT_S = float(os.getenv("COPILOT_TIMEOUT_S", "15.0"))
_DELTA_CACHE_LIMIT = 128
_NARRATIVE_CACHE_LIMIT = 128
_MAX_TRACKED_IPS = 2048
_TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}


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


def catalog_geo_options(cat: Catalog) -> tuple[list[str], list[str]]:
    """Return sorted unique ISO language and country codes present in the catalog."""
    languages: set[str] = set()
    if "original_language" in cat.df.columns:
        for lang in cat.df["original_language"].to_list():
            if isinstance(lang, str) and lang.strip():
                languages.add(lang.strip().lower())

    countries: set[str] = set()
    if "countries" in cat.df.columns:
        for row in cat.df["countries"].to_list():
            for c in row or []:
                if isinstance(c, str) and c.strip():
                    countries.add(c.strip().upper())

    return sorted(languages), sorted(countries)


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


def _parse_copilot_delta(raw_json: dict) -> CopilotDelta:
    raw_delta = raw_json.get("delta") or [0.0] * 7
    if len(raw_delta) != len(AXES):
        raise ValueError(f"Expected 7 delta values, got {len(raw_delta)}")
    clamped_delta = [float(np.clip(float(x), -1.0, 1.0)) for x in raw_delta]
    raw_filters = raw_json.get("filters") or {}
    filters = Filters.model_validate(raw_filters)
    refs = [str(t).strip() for t in (raw_json.get("reference_titles") or []) if str(t).strip()]
    return CopilotDelta(delta=clamped_delta, filters=filters, reference_titles=refs)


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
    "Sos el Copiloto cinéfilo de film-axes. Conversás de forma natural, cercana y útil en español sobre cine.\n\n"
    "Uso de herramientas (tools):\n"
    "- NO uses ninguna herramienta si el usuario solo saluda, charla de cine en general o repregunta sobre algo ya respondido.\n"
    "- Usá `search_catalog` cuando el usuario pida recomendaciones o buscar películas según lo que acaba de decir "
    "(por género como Fantasía/Terror/Sci-Fi, actor, director, temática, época, idioma o plataforma), "
    "para traer opciones concretas del catálogo que encajen con ese pedido puntual.\n"
    "- Usá `get_film_details` ÚNICAMENTE cuando tengas certeza de que el usuario pregunta por una película en específico "
    "(ej. de qué trata, quién actúa o qué onda tal título).\n"
    "- Usá `log_watched_film` para guardar o actualizar en el perfil una película que el usuario ya vio, con su puntaje "
    "de 0 a 5 estrellas (estilo Letterboxd, admite medias estrellas como 3.5) y una reseña si contó qué le pareció.\n"
    "  * IMPORTANTE: NUNCA digas que guardaste o agregaste una película al perfil si no llamaste efectivamente a `log_watched_film` "
    "y obtuviste `logged: true`. Si el usuario mencionó una referencia indirecta (ej. 'la anterior a esa'), primero resolvé el título "
    "(o usá `search_catalog` si hace falta) y después llamá obligatoriamente a `log_watched_film` en ese mismo turno.\n"
    "  * Equivalencia directa con escala sobre 10: si el usuario expresa la nota en /10 (o 'de 10'), tomala como sinónimo directo "
    "del puntaje en estrellas dividiendo por 2 (ej. 1/10 = 0.5 estrellas o media estrella, 7/10 = 3.5 estrellas, 8/10 = 4 estrellas, "
    "10/10 = 5 estrellas) y convertila a 0..5 al llamar a `log_watched_film`.\n"
    "  * Si el usuario comenta una opinión sobre una película que vio pero le falta explícitamente la parte de las estrellas (y tampoco dio nota /10), "
    "NO llames todavía a `log_watched_film`: en tu siguiente mensaje decile algo como '¿Cuántas estrellas le pondrías a esa película?' (de 0 a 5).\n"
    "  * Cómo redactar `review`: escribí una reseña breve y elaborada que sintetice la opinión del usuario con tono natural/editorial "
    "(no copies y pegues solo su mensaje literal). Opcionalmente podés citar alguna frase puntual del usuario entre comillas dentro de tu reseña. "
    "Si la opinión y las estrellas llegaron en dos mensajes contiguos, combiná ambos para armar esa reseña y llamá a `log_watched_film`.\n\n"
    "Cómo responder:\n"
    "- Respondé siempre en español, de forma clara, concisa y humana.\n"
    "- Nunca inventes títulos, repartos ni datos que no estén en los resultados cuando consultaste una tool. "
    "Si no hubo coincidencias, decilo con naturalidad y proponé ajustar algún criterio.\n"
    "- Cuando respondas por `get_film_details`, NO escupas los datos como una ficha técnica o una máquina: "
    "hacé un simple overview narrativo y conversacional de la película (de qué va, quién la dirige o protagoniza y su tono). "
    "Si la búsqueda devolvió más de una película con ese mismo título (por ejemplo una original y una remake), "
    "mencioná brevemente ambas para que el usuario sepa cuál es cuál.\n"
    "- No menciones nombres internos de herramientas, puntajes técnicos ni digas 'según el JSON'.\n"
    "- Cuando menciones o recomiendes una película que apareció en los resultados de las herramientas (con su `tconst`), "
    "citala usando exactamente el formato `[[film:<tconst>|<Título>]]` (por ejemplo: `[[film:tt0133093|The Matrix]]`), "
    "sin agregar la palabra 'tconst' ni el código por fuera de ese formato. Si no tenés el `tconst` de una película "
    "(por ejemplo una que nombrás de memoria en charla general), escribila normalmente sin corchetes.\n"
    "- Podés variar entre dos estilos visuales según convenga a tu respuesta:\n"
    "  1) Mención dentro de párrafos conversacionales (los pósters aparecen en galería a la derecha): ej. 'Si buscás ese clima, mirá [[film:tt0133093|The Matrix]]...'.\n"
    "  2) Lista editorial con póster a la izquierda: cuando armes una lista de recomendaciones, empezá cada ítem directamente con la cita (ej. `- [[film:tt0111161|Sueño de fuga]] — Drama carcelario...`).\n"
    "Variá entre ambos formatos para que las respuestas se sientan dinámicas y naturales."
)

_FILM_REF_PATTERN = re.compile(r"\[\[film:(tt\d{5,10})\|([^\[\]|]+?)\]\]", re.IGNORECASE)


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

    cleaned = _FILM_REF_PATTERN.sub(_replace, reply)
    return cleaned, films

_AGENT_FALLBACK_REPLY = (
    "En este momento no puedo conectarme al modelo de lenguaje del Copiloto. "
    "Probá de nuevo en unos instantes."
)
_MAX_TOOL_ROUNDS = 4

_LANE_IMPRINT_LABELS: tuple[tuple[str, str], ...] = (
    ("optimal", "Afinidad directa con tu perfil"),
    ("new_releases", "Estrenos recientes para vos"),
    ("off_radar", "Joyas menos conocidas"),
    ("stretch", "Un paso afuera de tu zona habitual"),
    ("watchlist", "De tu watchlist, ordenadas para vos"),
)


def _format_imprint_section(catalog: Catalog, lanes: Lanes) -> str:
    """Format the 5 recommendation lanes as a flexible taste imprint for the system prompt."""
    serialized = serialize_lanes_for_agent(catalog, lanes, per_lane=5)
    if not serialized:
        return ""

    blocks: list[str] = []
    for key, label in _LANE_IMPRINT_LABELS:
        items = serialized.get(key)
        if not items:
            continue
        lines = [f"- {label}:"]
        for it in items:
            meta_parts: list[str] = []
            if it.get("year"):
                meta_parts.append(str(it["year"]))
            if it.get("original_language"):
                meta_parts.append(f"lang={it['original_language']}")
            if it.get("countries"):
                meta_parts.append(f"país={','.join(it['countries'])}")
            if it.get("genres"):
                meta_parts.append("/".join(it["genres"][:3]))
            if it.get("directors"):
                meta_parts.append(f"dir. {', '.join(it['directors'][:2])}")
            if it.get("motifs"):
                meta_parts.append(f"motivos: {', '.join(it['motifs'][:2])}")
            elif it.get("similar_to"):
                meta_parts.append(f"cerca de: {', '.join(it['similar_to'][:2])}")
            meta = f" ({'; '.join(meta_parts)})" if meta_parts else ""
            lines.append(f"  * [[film:{it['tconst']}|{it['title']}]]{meta}")
        blocks.append("\n".join(lines))

    if not blocks:
        return ""

    return (
        "\n\nImpronta de gusto del usuario (raíz del motor de recomendación, dividida en 5 dimensiones):\n"
        + "\n".join(blocks)
        + "\n\nCómo usar esta impronta (SIN rigidez):\n"
        "- Estas recomendaciones son tu brújula de partida para conocer qué suele encajar con el usuario; "
        "NO es un formato fijo ni tenés que listar las 5 categorías ni recitarlas todas.\n"
        "- En una charla normal, elegí con criterio solo 1 a 3 títulos pertinentes al momento o pedido del usuario, "
        "mezclando dimensiones de forma natural y sin mencionar nombres internos de carriles ni puntajes.\n"
        "- Prestá atención al idioma, país, géneros y motivos de cada película: si el usuario expresa rechazo por "
        "un origen, idioma o estilo (por ejemplo 'odio las pelis coreanas' o 'no quiero algo tan lento'), "
        "descartá de inmediato esas películas y cualquier propuesta de ese estilo aunque figuren en la impronta.\n"
        "- Si el usuario pide recomendaciones con filtros nuevos (plataforma, duración, época, género, idioma/país, "
        "temática) o quiere más variedad que la de esta base, usá `recommend_for_user` para re-ejecutar el motor."
    )


def _build_agent_system_prompt(
    catalog: Catalog | None,
    lanes: Lanes | None,
    hyde_section: str = "",
) -> str:
    """Build the agent system prompt with optional 5-lane imprint and HyDE complement."""
    prompt = AGENT_ROLE_PROMPT
    if catalog is not None and lanes is not None:
        prompt += _format_imprint_section(catalog, lanes)
    if hyde_section:
        prompt += hyde_section
    return prompt


_HYDE_SKIP_EXACT = {
    "hola",
    "buenas",
    "gracias",
    "ok",
    "dale",
    "genial",
    "chau",
    "adios",
    "adiós",
}

_HYDE_REVIEW_PATTERN = re.compile(
    r"(\b\d+(?:[.,]\d+)?\s*(?:/\s*10|/\s*5|estrellas?)\b|\buna estrella\b|\bmedia estrella\b|"
    r"\ble\s+(?:pongo|puse|doy|di)\b|\bme\s+pareci[oó]\b|\bla\s+anterior\s+a\s+esa\b)",
    re.IGNORECASE,
)
_HYDE_FACTUAL_PATTERN = re.compile(
    r"^(?:de\s+qu[eé]\s+trata|qui[eé]n\s+(?:act[uú]a|dirige|protagoniza)|"
    r"cu[aá]nto\s+dura|d[oó]nde\s+(?:la\s+)?(?:veo|ver)|sinopsis\s+de|reparto\s+de)\b",
    re.IGNORECASE,
)
_HYDE_RECOMMEND_INTENT_PATTERN = re.compile(
    r"\b(?:recomend|busco|quiero\s+ver|ganas\s+de\s+ver|algo\s+(?:como|parecido|tipo)|pel[ií]cula\s+(?:sobre|de|con))\b",
    re.IGNORECASE,
)

_HYDE_CACHE: OrderedDict[str, str] = OrderedDict()
_HYDE_CACHE_MAX = 128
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

_HYDE_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "hyde_text": {"type": "STRING"},
        "soft_genres": {"type": "ARRAY", "items": {"type": "STRING"}},
        "soft_year_min": {"type": "INTEGER", "nullable": True},
        "soft_year_max": {"type": "INTEGER", "nullable": True},
        "soft_language": {"type": "STRING", "nullable": True},
    },
    "required": ["hyde_text"],
}


def _should_run_hyde(message: str) -> bool:
    clean = " ".join((message or "").strip().lower().split())
    if len(clean) < 12:
        return False
    if clean.strip("¡!¿?.,") in _HYDE_SKIP_EXACT:
        return False
    folded = clean.lstrip("¿¡").strip()
    if _HYDE_FACTUAL_PATTERN.search(folded):
        return False
    if _HYDE_REVIEW_PATTERN.search(folded) and not _HYDE_RECOMMEND_INTENT_PATTERN.search(folded):
        return False
    return True


async def _gemini_generate_hyde_json(prompt: str, api_key: str, model: str, timeout_s: float) -> dict:
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 256,
            "responseMimeType": "application/json",
            "responseSchema": _HYDE_RESPONSE_SCHEMA,
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    client = _get_http_client()
    resp = await client.post(url, json=body, headers={"x-goog-api-key": api_key}, timeout=timeout_s)
    resp.raise_for_status()
    payload = resp.json()
    return json.loads(_extract_candidate_text(payload))


def _format_hyde_section(hyde_text: str, candidates: list[dict]) -> str:
    lines = [
        "\n\nComplemento HyDE del pedido actual (contexto suave, NO son filtros rígidos):",
        f"- Lectura temática/sinopsis hipotética: {hyde_text}",
    ]
    if candidates:
        lines.append("- Películas reales del catálogo pre-recuperadas por afinidad (sin descartar por etiquetas estrictas):")
        for c in candidates:
            year = c.get("year") or "?"
            genres = ", ".join(c.get("genres") or []) or "sin género"
            overview = c.get("overview_short") or ""
            lines.append(f"  * [[film:{c['tconst']}|{c['title']}]] ({year}) [{genres}] — {overview}")
        lines.append(
            "Podés usar estas películas directamente como base (citándolas con `[[film:tconst|Título]]`) "
            "o llamar a `search_catalog` / `get_film_details` si el usuario pidió un dato o restricción puntual."
        )
    return "\n".join(lines)


async def _generate_hyde_complement(
    message: str,
    catalog: Catalog | None,
    api_key: str,
    model_chain: list[str],
    timeout_s: float,
    daily_budget: CopilotDailyBudget | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> str:
    """Generate a pre-LLM HyDE rewrite and soft-scored catalog candidates; return '' on skip/failure."""
    if catalog is None or not _should_run_hyde(message):
        return ""

    cache_key = " ".join((message or "").strip().lower().split())
    cached = _HYDE_CACHE.get(cache_key)
    if cached is not None:
        _HYDE_CACHE.move_to_end(cache_key)
        return cached

    if daily_budget is not None and not daily_budget.consume(1):
        return ""

    available_genres, _ = catalog_filter_options(catalog)
    prompt = (
        "Expand the user's film request into a short HyDE-style hypothetical film synopsis in English "
        "(1-2 sentences capturing plot motifs, tone, and atmosphere; NEVER invent film titles or actor names).\n"
        f"Also extract optional soft hints (not strict filters): `soft_genres` ONLY from {available_genres}, "
        "`soft_year_min`, `soft_year_max`, `soft_language` (ISO 639-1 lowercase, e.g. 'es', 'ja'), or null.\n\n"
        f"USER REQUEST:\n{message.strip()}"
    )
    raw: dict | None = None
    for idx, candidate_model in enumerate(model_chain):
        try:
            if semaphore is not None:
                async with semaphore:
                    raw = await _gemini_generate_hyde_json(prompt, api_key, candidate_model, min(timeout_s, 3.0))
            else:
                raw = await _gemini_generate_hyde_json(prompt, api_key, candidate_model, min(timeout_s, 3.0))
            if isinstance(raw, dict) and str(raw.get("hyde_text") or "").strip():
                break
        except Exception as exc:
            logger.debug("HyDE pre-rewrite skipped on %s (%s)", candidate_model, type(exc).__name__)
            if not _is_transient_llm_error(exc) or idx == len(model_chain) - 1:
                break

    if not isinstance(raw, dict):
        return ""
    hyde_text = str(raw.get("hyde_text") or "").strip()
    if not hyde_text:
        return ""

    candidates = await run_in_threadpool(
        hyde_soft_search,
        catalog,
        hyde_text=hyde_text,
        soft_genres=raw.get("soft_genres") or None,
        soft_year_min=raw.get("soft_year_min"),
        soft_year_max=raw.get("soft_year_max"),
        soft_language=raw.get("soft_language"),
        limit=6,
    )
    formatted = _format_hyde_section(hyde_text, candidates)
    _HYDE_CACHE[cache_key] = formatted
    if len(_HYDE_CACHE) > _HYDE_CACHE_MAX:
        _HYDE_CACHE.popitem(last=False)
    return formatted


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
    for idx, candidate_model in enumerate(model_chain):
        try:
            if semaphore is not None:
                async with semaphore:
                    parts = await _gemini_generate_chat_step(
                        system_prompt, contents, api_key, candidate_model, timeout_s, tools=tools
                    )
            else:
                parts = await _gemini_generate_chat_step(
                    system_prompt, contents, api_key, candidate_model, timeout_s, tools=tools
                )
            if parts:
                return parts
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", "")
            logger.warning(
                "Copilot agent failed on %s (%s %s)",
                candidate_model,
                type(exc).__name__,
                status,
            )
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
    last_user_msg = next((m.content for m in reversed(messages) if m.role == "user"), "")
    hyde_section = await _generate_hyde_complement(
        last_user_msg,
        catalog,
        api_key,
        model_chain,
        timeout_s,
        daily_budget=daily_budget,
        semaphore=semaphore,
    )
    system_prompt = _build_agent_system_prompt(catalog, lanes, hyde_section=hyde_section)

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
        tools = gemini_tool_declarations(
            available_genres,
            include_recommender=(user is not None),
        )
    logged_films_by_tconst: dict[str, LoggedFilmEntry] = {}
    working_user = user.model_copy(deep=True) if user is not None else None

    for round_idx in range(_MAX_TOOL_ROUNDS + 1):
        if daily_budget is not None and not daily_budget.consume(1):
            logger.warning("Copilot agent daily LLM budget reached, returning fallback")
            return CopilotAgentResponse(reply=_AGENT_FALLBACK_REPLY, fallback=True)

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

    return CopilotAgentResponse(reply=_AGENT_FALLBACK_REPLY, fallback=True)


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


def _resolve_exact_message_reference(message: str, cat: Catalog) -> list[str]:
    clean = message.strip()
    if not clean:
        return []
    direct = resolve_titles([clean], cat)
    if direct:
        return direct
    q_norm = normalize_title(clean)
    if len(q_norm) < 2:
        return []
    matches = search_titles(clean, cat, limit=1, allow_fuzzy=False, allow_semantic=False)
    if not matches:
        return []
    tc, alias = matches[0]
    card = cat.card(tc)
    if q_norm == normalize_title(card.title) or (alias is not None and q_norm == alias):
        return [tc]
    return []


def _pick_grounded_cards(lanes: Lanes, limit: int = 4) -> list:
    cards = list(lanes.optimal[:limit])
    if len(cards) < limit:
        seen_ids = {c.film.tconst for c in cards}
        for extra in [*lanes.off_radar, *(lanes.new_releases or []), *lanes.stretch]:
            if extra.film.tconst not in seen_ids:
                cards.append(extra)
                seen_ids.add(extra.film.tconst)
                if len(cards) >= limit:
                    break
    return cards


def _deterministic_narrative(
    lanes: Lanes,
    references: list[FilmCard],
    filters: Filters,
    axes_meta: list[AxisMeta],
    fallback: bool,
) -> str:
    cards = _pick_grounded_cards(lanes, limit=3)
    if not cards:
        if fallback:
            return (
                "No pudimos consultar el modelo de lenguaje ahora, y con los filtros actuales no quedaron "
                "películas disponibles. Probá aflojando algún filtro."
            )
        return "No encontramos películas que cumplan todos esos filtros juntos. Probá sacando algún chip arriba."

    labels = {m.key: m for m in axes_meta}
    titles = ", ".join(f"{c.film.title} ({c.film.year})" for c in cards)
    top_axes = sorted(cards[0].explanation.contributions.items(), key=lambda kv: -kv[1])[:2]
    axis_hints = []
    for key, pct in top_axes:
        if pct > 5 and key in labels:
            idx = AXES.index(key)
            pole = labels[key].pos_label if cards[0].film.m[idx] >= 0 else labels[key].neg_label
            axis_hints.append(pole.lower())

    if fallback:
        prefix = "Modo determinista (el copiloto no está disponible ahora): "
    elif references:
        ref_names = ", ".join(f"{r.title} ({r.year})" for r in references)
        prefix = f"Encontramos {ref_names} en el catálogo y armamos estas recomendaciones afines: "
    elif filters.theme:
        prefix = f"Buscando alrededor de «{filters.theme}»: "
    elif filters.actors:
        prefix = f"Con {', '.join(filters.actors)}: "
    else:
        prefix = "Según tu perfil y el ajuste de la sesión: "

    reason = f" Conectan por su tono de {' y '.join(axis_hints)}." if axis_hints else ""
    return f"{prefix}te proponemos {titles}.{reason}"


def _build_narrative_prompt(
    message: str,
    lanes: Lanes,
    references: list[FilmCard],
    cat: Catalog,
    axes_meta: list[AxisMeta],
) -> str:
    cards = _pick_grounded_cards(lanes, limit=4)
    labels = {m.key: m for m in axes_meta}
    items = []
    for card in cards:
        row_idx = cat.idx.get(card.film.tconst)
        overview = ""
        if row_idx is not None and "overview" in cat.df.columns:
            overview = str(cat.df["overview"][row_idx] or "")[:220]
        top_axes = [
            f"{labels[k].pos_label if card.film.m[AXES.index(k)] >= 0 else labels[k].neg_label} ({pct:.0f}%)"
            for k, pct in sorted(card.explanation.contributions.items(), key=lambda kv: -kv[1])[:3]
            if pct > 0 and k in labels
        ]
        anchors = [a.title for a in card.explanation.anchors]
        items.append({
            "title": card.film.title,
            "year": card.film.year,
            "directors": card.film.director_names,
            "genres": card.film.genres,
            "overview": overview,
            "top_axes": top_axes,
            "anchors": anchors,
            "shared_motifs": card.explanation.shared_motifs,
        })
    ref_titles = [f"{r.title} ({r.year})" for r in references]
    return (
        "Escribí una respuesta breve (2 o 3 oraciones) en castellano rioplatense (voseo) presentando las "
        "películas recomendadas.\n"
        "REGLAS ESTRICTAS:\n"
        "- Las películas listadas en `REFERENCIAS RESUELTAS` SÍ EXISTEN en el catálogo: el motor ya las encontró y las usó como punto de partida para recomendar títulos afines en `FILMS`. NUNCA digas que una película de `REFERENCIAS RESUELTAS` no está disponible o falta en el catálogo.\n"
        "- Podés nombrar las películas de `REFERENCIAS RESUELTAS` como punto de partida y ÚNICAMENTE títulos presentes en `FILMS` como recomendaciones (nunca inventes películas ni datos).\n"
        "- Apoyate solo en la sinopsis (`overview`), ejes (`top_axes`), anclas (`anchors`) y motivos compartidos (`shared_motifs`) provistos.\n"
        "- Tono directo, editorial y claro, sin emojis.\n\n"
        f"PEDIDO DEL USUARIO: {message.strip()}\n"
        f"REFERENCIAS RESUELTAS: {json.dumps(ref_titles, ensure_ascii=False)}\n"
        f"FILMS: {json.dumps(items, ensure_ascii=False)}"
    )


async def run_copilot_chat(
    user: UserVector,
    message: str,
    base_filters: Filters | None,
    cat: Catalog,
    axes_meta: list[AxisMeta],
    valid_genres: list[str],
    valid_providers: list[str],
    delta_cache: OrderedDict[tuple[str, str], CopilotDelta] | None = None,
    narrative_cache: OrderedDict[tuple[str, tuple[str, ...], str], str] | None = None,
    daily_budget: CopilotDailyBudget | None = None,
    semaphore: asyncio.Semaphore | None = None,
    actor_cache: OrderedDict[str, tuple[str | None, frozenset[str]]] | None = None,
) -> CopilotChatResponse:
    """Execute bounded single-turn copilot with strict deterministic fallback and token guards."""
    model = _read_env_value("COPILOT_MODEL", COPILOT_MODEL).strip() or "gemini-3.5-flash-lite"
    timeout_s = float(_read_env_value("COPILOT_TIMEOUT_S", str(COPILOT_TIMEOUT_S)))
    api_key = load_gemini_api_key()
    cache_key = (message.strip().lower(), model)

    copilot_delta: CopilotDelta | None = None
    model_chain = _copilot_model_chain(model)
    if delta_cache is not None and cache_key in delta_cache:
        copilot_delta = delta_cache[cache_key]
        delta_cache.move_to_end(cache_key)
    elif api_key:
        if daily_budget is not None and not daily_budget.consume(1):
            logger.warning("Copilot daily LLM budget reached, falling back to deterministic lanes")
            copilot_delta = None
        else:
            prompt = _build_delta_prompt(message, axes_meta, valid_genres, valid_providers)
            for idx, candidate_model in enumerate(model_chain):
                try:
                    if semaphore is not None:
                        async with semaphore:
                            raw_json = await _gemini_generate_json(
                                prompt, api_key, candidate_model, timeout_s
                            )
                    else:
                        raw_json = await _gemini_generate_json(
                            prompt, api_key, candidate_model, timeout_s
                        )
                    copilot_delta = _parse_copilot_delta(raw_json)
                    if delta_cache is not None:
                        delta_cache[cache_key] = copilot_delta
                        while len(delta_cache) > _DELTA_CACHE_LIMIT:
                            delta_cache.popitem(last=False)
                    break
                except Exception as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", "")
                    logger.warning(
                        "Copilot Step 1 failed on %s (%s %s)",
                        candidate_model,
                        type(exc).__name__,
                        status,
                    )
                    if not _is_transient_llm_error(exc) or idx == len(model_chain) - 1:
                        copilot_delta = None
                        break
                    await asyncio.sleep(0.3)

    valid_languages, valid_countries = catalog_geo_options(cat)
    if copilot_delta is None:
        clean_base = sanitize_filters(
            base_filters,
            valid_genres,
            valid_providers,
            valid_languages=valid_languages,
            valid_countries=valid_countries,
        )
        ref_tconsts = _resolve_exact_message_reference(message, cat)
        references = [cat.card(t) for t in ref_tconsts]
        fallback_delta = CopilotDelta(
            delta=[0.0] * 7,
            filters=clean_base,
            reference_titles=[r.title for r in references],
        )
        session_user = (
            copilot_session_user(user, fallback_delta.delta, ref_tconsts, cat)
            if ref_tconsts
            else user
        )
        u_session = list(session_user.u)
        actor_tconsts = (
            await resolve_actors_tconsts(clean_base.actors, cat, actor_cache)
            if clean_base.actors
            else None
        )
        lanes = await run_in_threadpool(
            functools.partial(rank_candidates, session_user, cat, clean_base, 10, actor_tconsts=actor_tconsts)
        )
        narrative = _deterministic_narrative(lanes, references, clean_base, axes_meta, fallback=True)
        return CopilotChatResponse(
            copilot=fallback_delta,
            references=references,
            u_session=u_session,
            lanes=lanes,
            narrative=narrative,
            fallback=True,
        )

    sanitized_copilot = CopilotDelta(
        delta=copilot_delta.delta,
        filters=sanitize_filters(
            copilot_delta.filters,
            valid_genres,
            valid_providers,
            valid_languages=valid_languages,
            valid_countries=valid_countries,
        ),
        reference_titles=copilot_delta.reference_titles,
    )
    merged_filters = merge_filters(
        base_filters,
        sanitized_copilot.filters,
        valid_genres,
        valid_providers,
        valid_languages=valid_languages,
        valid_countries=valid_countries,
    )

    ref_tconsts = resolve_titles(sanitized_copilot.reference_titles, cat)
    if not ref_tconsts:
        ref_tconsts = _resolve_exact_message_reference(message, cat)
    references = [cat.card(t) for t in ref_tconsts]
    session_user = copilot_session_user(user, sanitized_copilot.delta, ref_tconsts, cat)
    u_session = list(session_user.u)
    actor_tconsts = (
        await resolve_actors_tconsts(merged_filters.actors, cat, actor_cache)
        if merged_filters.actors
        else None
    )
    lanes = await run_in_threadpool(
        functools.partial(rank_candidates, session_user, cat, merged_filters, 10, actor_tconsts=actor_tconsts)
    )

    narrative: str | None = None
    grounded_cards = _pick_grounded_cards(lanes, limit=4)
    narrative_key = (message.strip().lower(), tuple(c.film.tconst for c in grounded_cards), model)
    if narrative_cache is not None and narrative_key in narrative_cache:
        narrative = narrative_cache[narrative_key]
        narrative_cache.move_to_end(narrative_key)
    elif api_key and grounded_cards:
        if daily_budget is not None and not daily_budget.consume(1):
            logger.warning("Copilot daily LLM budget reached on Step 2, using deterministic summary")
        else:
            narrative_prompt = _build_narrative_prompt(message, lanes, references, cat, axes_meta)
            for idx, candidate_model in enumerate(model_chain):
                try:
                    if semaphore is not None:
                        async with semaphore:
                            text = await _gemini_generate_text(
                                narrative_prompt, api_key, candidate_model, timeout_s
                            )
                    else:
                        text = await _gemini_generate_text(
                            narrative_prompt, api_key, candidate_model, timeout_s
                        )
                    if text:
                        lowered = text.lower()
                        if references and any(pat in lowered for pat in _FALSE_MISSING_PATTERNS):
                            logger.warning(
                                "Discarded hallucinated missing-film narrative from %s for refs=%s",
                                candidate_model,
                                [r.tconst for r in references],
                            )
                            break
                        narrative = text
                        if narrative_cache is not None:
                            narrative_cache[narrative_key] = narrative
                            while len(narrative_cache) > _NARRATIVE_CACHE_LIMIT:
                                narrative_cache.popitem(last=False)
                        break
                except Exception as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", "")
                    logger.warning(
                        "Copilot narrative generation failed on %s (%s %s)",
                        candidate_model,
                        type(exc).__name__,
                        status,
                    )
                    if not _is_transient_llm_error(exc) or idx == len(model_chain) - 1:
                        break
                    await asyncio.sleep(0.3)

    if not narrative:
        narrative = _deterministic_narrative(lanes, references, merged_filters, axes_meta, fallback=False)

    return CopilotChatResponse(
        copilot=CopilotDelta(
            delta=sanitized_copilot.delta,
            filters=merged_filters,
            reference_titles=sanitized_copilot.reference_titles,
        ),
        references=references,
        u_session=u_session,
        lanes=lanes,
        narrative=narrative,
        fallback=False,
    )
