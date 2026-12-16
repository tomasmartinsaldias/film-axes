"""On-demand film media enrichment: YouTube trailer, TMDB backdrop, and watch provider links."""

import json
import logging
import os
import re
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote_plus

import httpx

from backend.config import ROOT_DIR, TMDB_REGION
from backend.models import WatchProviderLink
from ml.engine.catalog import Catalog

logger = logging.getLogger(__name__)

TMDB_BACKDROP_BASE = "https://image.tmdb.org/t/p/w1280"
_MEDIA_CACHE_LIMIT = 512

_PROVIDER_SEARCH_TEMPLATES: dict[str, str] = {
    "netflix": "https://www.netflix.com/search?q={q}",
    "amazon prime video": "https://www.primevideo.com/search/ref=atv_nb_sr?phrase={q}",
    "prime video": "https://www.primevideo.com/search/ref=atv_nb_sr?phrase={q}",
    "max": "https://play.max.com/search?q={q}",
    "hbo max": "https://play.max.com/search?q={q}",
    "mubi": "https://mubi.com/es/search/films?query={q}",
    "disney plus": "https://www.disneyplus.com/search?q={q}",
    "disney+": "https://www.disneyplus.com/search?q={q}",
    "apple tv": "https://tv.apple.com/search?term={q}",
    "apple tv+": "https://tv.apple.com/search?term={q}",
    "claro video": "https://www.clarovideo.com/argentina/search?q={q}",
    "flow": "https://portal.app.flow.com.ar/buscar?q={q}",
    "qubit": "https://www.qubit.tv/buscar?q={q}",
    "filmin": "https://www.filmin.es/buscar?q={q}",
    "paramount plus": "https://www.paramountplus.com/search/?q={q}",
    "paramount+": "https://www.paramountplus.com/search/?q={q}",
    "crunchyroll": "https://www.crunchyroll.com/search?q={q}",
    "movistar play": "https://www.justwatch.com/ar/buscar?q={q}",
    "directv go": "https://www.directvgo.com/ar/search?q={q}",
    "mercado play": "https://play.mercadolibre.com.ar/buscar?q={q}",
}


def load_tmdb_api_key(env_file: Path | None = None) -> str | None:
    """Read TMDB_API_KEY from environment or ROOT_DIR/.env, returning None when absent."""
    if env_key := os.environ.get("TMDB_API_KEY", "").strip():
        return env_key
    candidates = [env_file] if env_file is not None else []
    candidates.append(ROOT_DIR / ".env")
    for path in candidates:
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name, _, value = line.partition("=")
                if name.strip() == "TMDB_API_KEY" and value.strip():
                    return value.strip().strip("\"'")
    return None


def build_provider_url(provider_name: str, title: str, year: int) -> str:
    """Return a direct platform search link (or JustWatch Argentina fallback) for a film."""
    normalized = provider_name.strip().lower()
    encoded_title = quote_plus(title)
    for key, template in _PROVIDER_SEARCH_TEMPLATES.items():
        if key in normalized:
            return template.format(q=encoded_title)
    return f"https://www.justwatch.com/ar/buscar?q={quote_plus(f'{title} {year}')}"


def build_trailer_search_url(title: str, year: int) -> str:
    """Return a clean YouTube trailer search URL when no embedded video key is available."""
    return f"https://www.youtube.com/results?search_query={quote_plus(f'{title} {year} official trailer')}"


_YOUTUBE_VIDEO_ID_RE = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')


def _youtube_lookup_enabled() -> bool:
    return os.environ.get("YOUTUBE_TRAILER_LOOKUP", "1").strip() != "0"


_YOUTUBE_DISK_CACHE: tuple[Path, int, dict[str, str]] | None = None


def _youtube_cache_path() -> Path:
    return ROOT_DIR / "data" / "cache" / "youtube_trailers.json"


def _read_youtube_cache() -> dict[str, str]:
    global _YOUTUBE_DISK_CACHE
    path = _youtube_cache_path()
    if not path.is_file():
        _YOUTUBE_DISK_CACHE = None
        return {}
    try:
        resolved = path.resolve()
        mtime_ns = path.stat().st_mtime_ns
        if (
            _YOUTUBE_DISK_CACHE is not None
            and _YOUTUBE_DISK_CACHE[0] == resolved
            and _YOUTUBE_DISK_CACHE[1] == mtime_ns
        ):
            return dict(_YOUTUBE_DISK_CACHE[2])
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            parsed = {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v}
            _YOUTUBE_DISK_CACHE = (resolved, mtime_ns, parsed)
            return dict(parsed)
    except Exception:
        return {}
    return {}


def _write_youtube_cache_entry(tconst: str, video_id: str) -> None:
    global _YOUTUBE_DISK_CACHE
    path = _youtube_cache_path()
    try:
        cache_data = _read_youtube_cache()
        cache_data[tconst] = video_id
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2), encoding="utf-8")
        _YOUTUBE_DISK_CACHE = (path.resolve(), path.stat().st_mtime_ns, dict(cache_data))
    except Exception:
        pass


async def fetch_youtube_trailer_key(title: str, year: int, timeout_s: float = 5.0) -> str | None:
    """Resolve the top YouTube trailer videoId for a film without requiring an API key."""
    try:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            resp = await client.get(
                "https://www.youtube.com/results",
                params={"search_query": f"{title} {year} official trailer"},
                headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "es-AR,es;q=0.9,en;q=0.8"},
            )
            resp.raise_for_status()
            match = _YOUTUBE_VIDEO_ID_RE.search(resp.text)
            return match.group(1) if match else None
    except Exception as exc:
        logger.warning("YouTube trailer lookup failed for %s (%s): %s", title, year, type(exc).__name__)
        return None


def _pick_best_trailer_key(videos: list[dict]) -> str | None:
    """Select the highest-priority YouTube trailer/teaser key from TMDB video entries."""
    candidates: list[tuple[tuple[int, int, int], str]] = []
    for video in videos:
        if video.get("site") != "YouTube" or not video.get("key"):
            continue
        vtype = video.get("type")
        if vtype not in ("Trailer", "Teaser"):
            continue
        type_score = 2 if vtype == "Trailer" else 1
        official_score = 1 if video.get("official") else 0
        lang = video.get("iso_639_1") or ""
        lang_score = 2 if lang == "es" else (1 if lang == "en" else 0)
        candidates.append(((type_score, official_score, lang_score), str(video["key"])))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


async def fetch_tmdb_media(
    tmdb_id: int,
    api_key: str,
    region: str = TMDB_REGION,
    timeout_s: float = 6.0,
) -> dict:
    """Fetch backdrop, extra landscape images, YouTube trailer key, and regional watch providers in one TMDB call."""
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    params = {"api_key": api_key, "append_to_response": "videos,watch/providers,images"}
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        payload = resp.json()

    backdrop_path = payload.get("backdrop_path")
    backdrop_url = f"{TMDB_BACKDROP_BASE}{backdrop_path}" if backdrop_path else None

    image_urls: list[str] = []
    seen_paths: set[str] = set()
    if backdrop_path:
        seen_paths.add(str(backdrop_path))
        image_urls.append(f"{TMDB_BACKDROP_BASE}{backdrop_path}")
    for img in (payload.get("images") or {}).get("backdrops") or []:
        path = img.get("file_path")
        if not path or str(path) in seen_paths:
            continue
        if (img.get("width") or 0) < (img.get("height") or 0):
            continue
        seen_paths.add(str(path))
        image_urls.append(f"{TMDB_BACKDROP_BASE}{path}")
        if len(image_urls) >= 3:
            break

    trailer_key = _pick_best_trailer_key((payload.get("videos") or {}).get("results") or [])

    wp_results = (payload.get("watch/providers") or {}).get("results") or {}
    region_data = wp_results.get(region) or wp_results.get("US") or {}
    watch_link = region_data.get("link")
    tmdb_providers: list[str] = []
    seen_names: set[str] = set()
    for bucket in ("flatrate", "free", "ads", "rent", "buy"):
        for entry in region_data.get(bucket) or []:
            name = (entry.get("provider_name") or "").strip()
            if name and name.lower() not in seen_names:
                seen_names.add(name.lower())
                tmdb_providers.append(name)

    return {
        "backdrop_url": backdrop_url,
        "image_urls": image_urls,
        "trailer_key": trailer_key,
        "watch_link": watch_link,
        "tmdb_providers": tmdb_providers,
    }


async def enrich_film_media(
    tconst: str,
    cat: Catalog,
    cache: OrderedDict[int, dict] | None = None,
) -> dict:
    """Return overview, backdrop, trailer key/url, watch link, and clickable provider links."""
    row_idx = cat.idx[tconst]
    row = cat.df.row(row_idx, named=True)
    title = str(row["title"])
    year = int(row["year"])
    tmdb_id = row.get("tmdb_id")
    overview = row.get("overview")
    catalog_providers = [str(p).strip() for p in (row.get("providers") or []) if p and str(p).strip()]

    tmdb_data: dict = {}
    api_key = load_tmdb_api_key()
    if tmdb_id is not None and api_key:
        tid_int = int(tmdb_id)
        if cache is not None and tid_int in cache:
            tmdb_data = cache[tid_int]
            cache.move_to_end(tid_int)
        else:
            try:
                tmdb_data = await fetch_tmdb_media(tid_int, api_key)
                if cache is not None:
                    cache[tid_int] = tmdb_data
                    while len(cache) > _MEDIA_CACHE_LIMIT:
                        cache.popitem(last=False)
            except Exception as exc:
                logger.warning("TMDB media lookup failed for tmdb_id=%s (%s)", tid_int, type(exc).__name__)
                tmdb_data = {}

    merged_names: list[str] = []
    seen_lower: set[str] = set()
    for name in [*(tmdb_data.get("tmdb_providers") or []), *catalog_providers]:
        if name.lower() not in seen_lower:
            seen_lower.add(name.lower())
            merged_names.append(name)

    trailer_key = tmdb_data.get("trailer_key")
    if trailer_key is None and _youtube_lookup_enabled():
        mem_key = f"yt:{tconst}"
        if cache is not None and mem_key in cache:
            trailer_key = cache[mem_key].get("trailer_key")
            cache.move_to_end(mem_key)
        else:
            disk_cache = _read_youtube_cache()
            trailer_key = disk_cache.get(tconst)
            if trailer_key is None:
                trailer_key = await fetch_youtube_trailer_key(title, year)
                if trailer_key:
                    _write_youtube_cache_entry(tconst, trailer_key)
            if cache is not None and trailer_key:
                cache[mem_key] = {"trailer_key": trailer_key}
                while len(cache) > _MEDIA_CACHE_LIMIT:
                    cache.popitem(last=False)

    provider_links = [
        WatchProviderLink(name=name, url=build_provider_url(name, title, year))
        for name in merged_names
    ]

    return {
        "overview": overview,
        "backdrop_url": tmdb_data.get("backdrop_url"),
        "image_urls": tmdb_data.get("image_urls") or [],
        "trailer_key": trailer_key,
        "trailer_search_url": build_trailer_search_url(title, year),
        "watch_link": tmdb_data.get("watch_link"),
        "providers": provider_links,
    }
