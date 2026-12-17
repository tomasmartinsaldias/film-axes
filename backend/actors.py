"""Actor filmography resolution against the local catalog (TMDB -> Wikidata fallback)."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import OrderedDict

import httpx

from backend.media import load_tmdb_api_key
from ml.engine.catalog import Catalog
from ml.engine.copilot_session import normalize_title

logger = logging.getLogger(__name__)

_ACTOR_CACHE_LIMIT = 256
_WIKIDATA_HEADERS = {
    "User-Agent": "FilmAxesBot/1.0 (https://github.com/tomasmartinsaldias/film-axes)",
    "Accept": "application/json",
}
_ACTOR_DESC_HINTS = (
    "actor",
    "actress",
    "actriz",
    "performer",
    "comedian",
    "film",
    "cinema",
    "cine",
    "television",
    "stage",
    "voice",
)
_NON_PERSON_HINTS = ("filmography", "discography", "awards")
_QID_RE = re.compile(r"Q\d+")


def _tmdb_to_tconst(cat: Catalog) -> dict[int, str]:
    """Return a cached mapping from integer `tmdb_id` to catalog `tconst`."""
    cached = getattr(cat, "_tmdb_to_tconst_map", None)
    if cached is not None:
        return cached
    mapping: dict[int, str] = {}
    if "tmdb_id" in cat.df.columns and "tconst" in cat.df.columns:
        for tid, tc in zip(cat.df["tmdb_id"].to_list(), cat.df["tconst"].to_list()):
            if tid is not None and tc:
                try:
                    mapping[int(tid)] = str(tc)
                except (TypeError, ValueError):
                    continue
    setattr(cat, "_tmdb_to_tconst_map", mapping)
    return mapping


def _local_cast_tconsts(name: str, cat: Catalog) -> set[str]:
    """Match actor name against `cast_names` column when present in the catalog."""
    if "cast_names" not in cat.df.columns:
        return set()
    q_toks = set(normalize_title(name).split())
    if not q_toks:
        return set()
    matched: set[str] = set()
    for tc, names in zip(cat.df["tconst"].to_list(), cat.df["cast_names"].to_list()):
        if any(q_toks <= set(normalize_title(n).split()) for n in (names or []) if isinstance(n, str)):
            matched.add(str(tc))
    return matched


def _pick_wikidata_person(items: list[dict]) -> tuple[str, str] | None:
    """Pick the best Wikidata item representing a film actor/actress."""
    fallback: tuple[str, str] | None = None
    for item in items:
        qid = str(item.get("id") or "")
        if not _QID_RE.fullmatch(qid):
            continue
        label = str(item.get("label") or "").strip()
        desc = str(item.get("description") or "").strip()
        haystack = f"{label} {desc}".lower()
        if any(bad in haystack for bad in _NON_PERSON_HINTS):
            continue
        if any(hint in desc.lower() for hint in _ACTOR_DESC_HINTS):
            return qid, label or qid
        if fallback is None:
            fallback = (qid, label or qid)
    return fallback


async def _lookup_actor_tmdb(
    name: str,
    api_key: str,
    cat: Catalog,
    timeout_s: float = 4.0,
) -> tuple[str | None, set[str]]:
    tmdb_map = _tmdb_to_tconst(cat)
    if not tmdb_map:
        return None, set()
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        search_resp = await client.get(
            "https://api.themoviedb.org/3/search/person",
            params={"api_key": api_key, "query": name},
        )
        search_resp.raise_for_status()
        results = (search_resp.json() or {}).get("results") or []
        if not results:
            return None, set()
        person = next(
            (r for r in results if r.get("known_for_department") == "Acting"),
            results[0],
        )
        person_id = person.get("id")
        if person_id is None:
            return None, set()
        label = str(person.get("name") or name).strip() or None
        credits_resp = await client.get(
            f"https://api.themoviedb.org/3/person/{person_id}/movie_credits",
            params={"api_key": api_key},
        )
        credits_resp.raise_for_status()
        cast = (credits_resp.json() or {}).get("cast") or []

    tconsts = {
        tmdb_map[int(entry["id"])]
        for entry in cast
        if entry.get("id") is not None and int(entry["id"]) in tmdb_map
    }
    return label, tconsts


async def _lookup_actor_wikidata(
    name: str,
    cat: Catalog,
    timeout_s: float = 4.5,
) -> tuple[str | None, set[str]]:
    async with httpx.AsyncClient(timeout=timeout_s, headers=_WIKIDATA_HEADERS) as client:
        search_resp = await client.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbsearchentities",
                "search": name,
                "language": "en",
                "type": "item",
                "limit": 6,
                "format": "json",
            },
        )
        search_resp.raise_for_status()
        items = (search_resp.json() or {}).get("search") or []
        picked = _pick_wikidata_person(items)
        if picked is None:
            return None, set()
        qid, label = picked
        if not _QID_RE.fullmatch(qid):
            return None, set()
        sparql = f"SELECT ?imdb WHERE {{ ?film wdt:P161 wd:{qid} ; wdt:P345 ?imdb . }}"
        sparql_resp = await client.get(
            "https://query.wikidata.org/sparql",
            params={"query": sparql, "format": "json"},
        )
        sparql_resp.raise_for_status()
        bindings = ((sparql_resp.json() or {}).get("results") or {}).get("bindings") or []

    tconsts: set[str] = set()
    for row in bindings:
        val = str(((row.get("imdb") or {}).get("value")) or "").strip()
        if val.startswith("tt") and val in cat.idx:
            tconsts.add(val)
    return label, tconsts


async def resolve_actor_filmography(
    actor_name: str,
    cat: Catalog,
    cache: OrderedDict[str, tuple[str | None, frozenset[str]]] | None = None,
) -> tuple[str | None, set[str]]:
    """Resolve an actor name to `(canonical_label, matching_catalog_tconsts)` with LRU cache."""
    clean = actor_name.strip()
    key = normalize_title(clean)
    if len(key) < 2:
        return None, set()

    if cache is not None and key in cache:
        label, frozen = cache[key]
        cache.move_to_end(key)
        return label, set(frozen)

    local = _local_cast_tconsts(clean, cat)
    if local:
        if cache is not None:
            cache[key] = (clean, frozenset(local))
            while len(cache) > _ACTOR_CACHE_LIMIT:
                cache.popitem(last=False)
        return clean, local

    label: str | None = None
    tconsts: set[str] = set()
    network_ok = False

    api_key = load_tmdb_api_key()
    if api_key:
        try:
            label, tconsts = await _lookup_actor_tmdb(clean, api_key, cat)
            network_ok = True
        except Exception as exc:
            logger.warning("TMDB actor lookup failed for %r (%s)", clean, type(exc).__name__)

    if not tconsts:
        try:
            wd_label, wd_tconsts = await _lookup_actor_wikidata(clean, cat)
            network_ok = True
            if wd_label and not label:
                label = wd_label
            if wd_tconsts:
                tconsts = wd_tconsts
        except Exception as exc:
            logger.warning("Wikidata actor lookup failed for %r (%s)", clean, type(exc).__name__)

    if cache is not None and network_ok:
        cache[key] = (label, frozenset(tconsts))
        while len(cache) > _ACTOR_CACHE_LIMIT:
            cache.popitem(last=False)
    return label, tconsts


async def resolve_actors_tconsts(
    actors: list[str],
    cat: Catalog,
    cache: OrderedDict[str, tuple[str | None, frozenset[str]]] | None = None,
) -> set[str]:
    """Resolve a list of actor names in parallel and return the union of catalog `tconst`s."""
    names = [a.strip() for a in actors if isinstance(a, str) and a.strip()]
    if not names:
        return set()
    results = await asyncio.gather(*(resolve_actor_filmography(name, cat, cache) for name in names))
    out: set[str] = set()
    for _, tconsts in results:
        out |= tconsts
    return out


async def search_actor_films(
    query: str,
    cat: Catalog,
    limit: int = 8,
    cache: OrderedDict[str, tuple[str | None, frozenset[str]]] | None = None,
) -> list[tuple[str, str]]:
    """Return top catalog films (by `num_votes`) featuring `query` as `(tconst, 'Con <Actor>')`."""
    if limit <= 0:
        return []
    label, tconsts = await resolve_actor_filmography(query, cat, cache)
    if not tconsts:
        return []
    votes_col = cat.df["num_votes"].to_list() if "num_votes" in cat.df.columns else []
    ranked = sorted(
        (tc for tc in tconsts if tc in cat.idx),
        key=lambda tc: int(votes_col[cat.idx[tc]]) if votes_col else 0,
        reverse=True,
    )[:limit]
    badge = f"Con {label or query.strip()}"
    return [(tc, badge) for tc in ranked]
