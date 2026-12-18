"""In-memory catalog tools for the conversational copilot agent."""

from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
import polars as pl

from backend.models import MEMORY_MAX_CHARS, MEMORY_MAX_ITEMS, MemoryItem, MemoryOp
from contracts.schemas import Filters, Lanes, RecommendationCard, UserVector, ViewerContext
from ml.engine.catalog import Catalog
from ml.engine.copilot_session import normalize_title, resolve_titles, search_titles
from ml.engine.film_extras import load_extras, load_plots
from ml.engine.keyword_bridge import film_keywords, is_place, keyword_index, stems, tag_keyword_map, wanted_for
from ml.engine.plot_evidence import top_plot_evidence
from ml.engine.text_encoder_onnx import encode_texts
from ml.engine.similar_seen import closest_seen
from ml.engine.viewer_portrait import drop_rejected
from ml.engine.retrato_picks import TAG_KEYS, facet_names, profile_picks, safe_name
from ml.engine.reranker_explainer import rank_candidates
from ml.engine.subs_passages import top_passages
from ml.engine.thematic import (
    ThematicIndex,
    audience_neighbors,
    build_thematic_index,
    film_signature,
    find_tags,
    tag_category,
    tag_info,
    thematic_search,
    two_stage_search,
)

log = logging.getLogger(__name__)

_LOCK = threading.Lock()  # guards the lazy per-catalog caches below
_SUBS_LOCK = threading.Lock()  # subs_passages keeps a module cache that is not thread-safe
MAX_PASSAGE_QUERIES = 4  # plot_description + a few matched tags
PASSAGE_MIN_SCORE = 0.45  # below this the best window is usually random lines
MAX_PASSAGES = 4  # best passages kept per film
DOSSIER_SIGNATURE_K = 12
DOSSIER_PLOT_CHARS = 1200
DOSSIER_NEIGHBORS = 5
DOSSIER_KEYWORDS = 8
PASSAGE_FILMS = 3  # only the first films of a result get subtitle passages (each costs an encode)
PLOT_EVIDENCE_FILMS = 5  # top films enriched with spoiler-safe plot sentence evidence


def _fold_text(text: str) -> str:
    """Lowercase and strip diacritics for accent-insensitive matching."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.lower().split())


def _truncate(text: str | None, max_chars: int = 190) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def max_typo_distance(query_len: int) -> int:
    """Scale allowed Levenshtein edit distance to title length for subtle typos."""
    if query_len <= 3:
        return 0
    if query_len <= 7:
        return 1
    if query_len <= 14:
        return 2
    return 3


def levenshtein_distance(a: str, b: str, max_dist: int | None = None) -> int:
    """Compute Levenshtein edit distance with optional early exit above max_dist."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if max_dist is not None and abs(la - lb) > max_dist:
        return max_dist + 1
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    if lb == 0:
        return la

    prev = list(range(lb + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        row_min = i
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            val = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,
            )
            curr.append(val)
            if val < row_min:
                row_min = val
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[-1]


def _row_cast(cat: Catalog, tconst: str, limit: int = 8) -> tuple[list[str], str | None]:
    cast_list, tagline = cat.cast_by_tconst.get(tconst, ([], None))
    return cast_list[:limit], tagline


def tool_status_message(tool_name: str, args: dict[str, Any]) -> str | None:
    """Return the user-facing status cue while a tool is running, or None if silent."""
    if tool_name == "save_user_memory":
        return "Recordando tu preferencia..."
    if tool_name == "get_film_details":
        title = str(args.get("title") or "").strip()
        if title:
            return f"Buscando '{title}' en el catálogo..."
        return "Buscando la película en el catálogo..."
    if tool_name == "search_catalog":
        return "Hurgando en la base de datos..."
    if tool_name == "find_tags":
        return "Buscando los temas más cercanos..."
    if tool_name == "film_dossier":
        title = str(args.get("title") or "").strip()
        if title:
            return f"Armando el dossier de '{title}'..."
        return "Armando el dossier de la película..."
    if tool_name == "recommend_for_user":
        return "Recalculando recomendaciones según tu perfil..."
    if tool_name == "log_watched_film":
        title = str(args.get("title") or "").strip()
        if title:
            return f"Guardando '{title}' en tu perfil..."
        return "Guardando película en tu perfil..."
    if tool_name == "viewer_profile":
        return "Consultando tu historial de Letterboxd..."
    if tool_name == "fit_check":
        title = str(args.get("title") or "").strip()
        if title:
            return f"Evaluando qué tanto encaja '{title}' con tu perfil..."
        return "Evaluando qué tanto encaja con tu perfil..."
    return "Consultando el catálogo..."


def _hybrid_theme_scores(cat: Catalog, query: str) -> np.ndarray:
    """Compute hybrid dense + lexical similarity scores in [0, 1] across the catalog."""
    q = (query or "").strip()
    if not q or cat.df.is_empty():
        return np.zeros(cat.df.height, dtype=np.float32)

    sl = cat.theme_lexical_similarity(q).astype(np.float32)
    l_max = float(sl.max()) if sl.size else 0.0

    sd = np.zeros(cat.df.height, dtype=np.float32)
    d_max = 0.0
    if bool(cat.D.any()):
        try:
            q_emb = encode_texts([q])[0]
            sd = np.clip(cat.D.astype(np.float32) @ q_emb, 0.0, None)
            d_max = float(sd.max()) if sd.size else 0.0
        except Exception:
            d_max = 0.0

    if d_max > 0.0 and l_max > 0.0:
        return (0.55 * (sd / d_max) + 0.45 * (sl / l_max)).astype(np.float32)
    if d_max > 0.0:
        return (sd / d_max).astype(np.float32)
    if l_max > 0.0:
        return (sl / l_max).astype(np.float32)
    return np.zeros(cat.df.height, dtype=np.float32)


def _thematic_index(cat: Catalog) -> ThematicIndex | None:
    """ThematicIndex built once per catalog (lazy). None when it cannot be built: search degrades to the metadata path."""
    with _LOCK:
        cached = getattr(cat, "_agent_thematic_ix", None)
        if cached is None:
            try:
                if cat.data_dir is None:
                    raise ValueError("catalog has no data_dir")
                cached = build_thematic_index(cat, cat.data_dir)
            except Exception:
                log.warning("thematic index unavailable: search falls back to the metadata path", exc_info=True)
                cached = False
            cat._agent_thematic_ix = cached
        return cached or None


def _extras(cat: Catalog) -> pl.DataFrame:
    with _LOCK:
        cached = getattr(cat, "_agent_extras", None)
        if cached is None:
            cached = load_extras(cat.data_dir) if cat.data_dir is not None else pl.DataFrame()
            cat._agent_extras = cached
        return cached


def _extras_tconsts(cat: Catalog, *, collection: str | None, company: str | None) -> list[str]:
    """tconsts whose collection / production companies contain the needles (case-insensitive substring)."""
    ex = _extras(cat)
    if ex.is_empty():
        return []
    col_n = _fold_text(collection) if collection and collection.strip() else None
    com_n = _fold_text(company) if company and company.strip() else None
    out = []
    for tc, coll, comps in zip(ex["tconst"], ex["collection"], ex["companies"]):
        if col_n and col_n not in _fold_text(str(coll or "")):
            continue
        if com_n and not any(com_n in _fold_text(str(c)) for c in (comps.to_list() if comps is not None else [])):
            continue
        out.append(str(tc))
    return out


def _join_notes(prev: str | None, new: str) -> str:
    return f"{prev}; {new}" if prev else new


def _runtime(row: dict[str, Any]) -> int | None:
    """Minutes, or None when the catalog has no runtime for the film."""
    rt = row.get("runtime_minutes")
    return int(rt) if rt is not None else None


def _film_dict(cat: Catalog, row: dict[str, Any]) -> dict[str, Any]:
    tc = str(row["tconst"])
    cast_list, _ = _row_cast(cat, tc, limit=5)
    return {
        "tconst": tc,
        "title": row["title"],
        "year": int(row["year"]) if row["year"] is not None else None,
        "genres": list(row.get("genres") or []),
        "director_names": list(row.get("director_names") or []),
        "top_cast": cast_list,
        "runtime": _runtime(row),
        "average_rating": round(float(row["average_rating"]), 1) if row.get("average_rating") is not None else None,
        "original_language": row.get("original_language"),
        "overview_short": _truncate(row.get("overview"), 190),
    }


def _passages(tconst: str, queries: list[str]) -> list[dict[str, Any]]:
    if not queries:
        return []
    try:
        with _SUBS_LOCK:
            found = top_passages(tconst, queries[:MAX_PASSAGE_QUERIES], k=2)
    except Exception:
        log.warning("passages unavailable for %s", tconst, exc_info=True)
        return []
    out, seen = [], set()
    for p in sorted(found, key=lambda p: -p["score"]):
        if p["score"] >= PASSAGE_MIN_SCORE and p["text"] not in seen:  # the same window often wins for several queries
            seen.add(p["text"])
            out.append(p)
    return out[:MAX_PASSAGES]


def _thematic_films(
    cat: Catalog, ix: ThematicIndex, res: dict[str, Any], *, plot: str | None, requested_tags: list[str],
    keywords: list[str] | None = None,
) -> list[dict[str, Any]]:
    films = []
    kx = keyword_index(cat)
    tag_map = tag_keyword_map(kx, ix, cat, lambda t: tag_category(ix, t, cat) == "theme" and not is_place(t)) if kx is not None and requested_tags else None
    wanted = wanted_for(tag_map, requested_tags, keywords)
    for rank, r in enumerate(res["results"]):
        i = cat.idx[r["tconst"]]
        film = _film_dict(cat, cat.df.row(i, named=True))
        ev = dict(r["evidence"])
        ev["matched_tags"] = [
            {**m, "kind": (tag_info(ix, m["tag"]) or {}).get("kind", "theme")} for m in ev["matched_tags"]
        ]
        ev["keywords"] = film_keywords(kx, i, wanted, fill=not ix.genome_real[i])  # imputed: the real data we have
        film["evidence"] = ev
        film["channel_ranks"] = r["channel_ranks"]
        if rank < PASSAGE_FILMS:
            tag_qs = [f"a story about {t}" for t in ([m["tag"] for m in ev["matched_tags"]] or requested_tags)]
            film["passages"] = _passages(r["tconst"], ([plot] if plot else []) + tag_qs)
        else:
            film["passages"] = []
        films.append(film)
    ev_queries = ([plot] if plot else []) + [f"a story about {t}" for t in requested_tags[:3]]
    if not ev_queries and keywords:
        ev_queries = [f"a story about {k}" for k in keywords[:3]]
    _attach_plot_evidence(cat, films, ev_queries)
    return films


def _attach_plot_evidence(cat: Catalog, films: list[dict[str, Any]], queries: list[str]) -> None:
    """Attach a single spoiler-safe plot sentence matching `queries` to the top films."""
    clean_qs = [q for q in queries if q and str(q).strip()][:MAX_PASSAGE_QUERIES]
    if not clean_qs or not films:
        return
    plots = _plots(cat)
    try:
        from ml.engine.text_encoder_onnx import encode_texts as _encode_texts

        query_vecs = _encode_texts(clean_qs)
    except Exception:
        query_vecs = None
    for f in films[:PLOT_EVIDENCE_FILMS]:
        plot_text = (plots.get(f["tconst"]) or {}).get("plot") or f.get("overview_short")
        if not plot_text:
            continue
        try:
            ev = top_plot_evidence(plot_text, clean_qs, query_vecs=query_vecs)
        except Exception:
            log.warning("plot_evidence unavailable for %s", f["tconst"], exc_info=True)
            ev = None
        if ev is not None:
            f["plot_evidence"] = ev


def _plots(cat: Catalog) -> dict[str, dict]:
    with _LOCK:
        cached = getattr(cat, "_agent_plots", None)
        if cached is None:
            cached = load_plots(cat.data_dir) if cat.data_dir is not None else {}
            cat._agent_plots = cached
        return cached


def find_tags_tool(cat: Catalog, *, concepts: list[str] | None) -> dict[str, Any]:
    """Real genome tags that could express each concept; the agent picks, nothing is forced."""
    ix = _thematic_index(cat)
    clean = [str(c) for c in (concepts or []) if str(c).strip()][:8]
    if ix is None or not clean:
        return {"concepts": [{"concept": c, "candidates": []} for c in clean], "error": None if clean else "no concepts"}
    return {"concepts": find_tags(cat, ix, clean)}


def _votes(cat: Catalog) -> np.ndarray:
    return cat.df["num_votes"].fill_null(0).to_numpy() if "num_votes" in cat.df.columns else np.zeros(cat.df.height)


def _neighbor(cat: Catalog, i: int) -> dict[str, Any]:
    row = cat.df.row(i, named=True)
    return {"tconst": str(row["tconst"]), "title": row["title"], "year": int(row["year"]) if row["year"] is not None else None}


def film_dossier_tool(
    cat: Catalog, *, title: str | None = None, tconst: str | None = None, focus: str | None = None
) -> dict[str, Any]:
    """What a film is about, from real data: genome signature, plot, subtitle passages, thematic and audience neighbours."""
    alternatives: list[dict[str, Any]] = []
    match = "exact"
    if tconst and tconst in cat.idx:
        tc = tconst
    else:
        if not (title or "").strip():
            return {"error": "title or tconst required"}
        found = get_film_details_tool(cat, title=title)["films"]
        if not found:
            return {"error": f"film not found: {title or tconst}"}
        tc = found[0]["tconst"]  # sorted by votes: the best-known film with that title
        q = normalize_title(title)
        names = {normalize_title(str(found[0].get("title") or "")), normalize_title(str(found[0].get("original_title") or ""))}
        aka = not cat.lookup.is_empty() and not cat.lookup.filter((pl.col("title_norm") == q) & (pl.col("tconst") == tc)).is_empty()
        if q not in names and not aka:
            match = "approximate"  # resolved by substring or typo tolerance: the LLM may want to confirm
        alternatives = [_neighbor(cat, cat.idx[f["tconst"]]) for f in found[1:4]]
    i = cat.idx[tc]
    row = cat.df.row(i, named=True)
    ix = _thematic_index(cat)
    signature: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    themes: list[dict[str, Any]] = []
    audience: list[dict[str, Any]] = []
    if ix is not None:
        sig = film_signature(cat, ix, tc, k=DOSSIER_SIGNATURE_K * 3)
        signature = [{"tag": s["tag"], "pct": s["pct"]} for s in sig if tag_category(ix, s["tag"], cat, row["title"]) == "theme"][:DOSSIER_SIGNATURE_K]
        meta = [{"tag": s["tag"], "pct": s["pct"]} for s in sig if tag_category(ix, s["tag"], cat, row["title"]) == "meta"]
        if signature:  # imputed films have no real signature, so no thematic neighbours either
            res = thematic_search(cat, ix, tags=[s["tag"] for s in signature[:8]], limit=DOSSIER_NEIGHBORS + 1)
            themes = [_neighbor(cat, cat.idx[r["tconst"]]) for r in res["results"] if r["tconst"] != tc][:DOSSIER_NEIGHBORS]
        audience = [_neighbor(cat, j) for j in audience_neighbors(ix, i, DOSSIER_NEIGHBORS, _votes(cat))]
    extra = _plots(cat).get(tc) or {}
    plot = str(extra.get("plot") or row.get("overview") or "")[:DOSSIER_PLOT_CHARS]
    focus = (focus or "").strip()
    queries = [focus] if focus else [f"a story about {s['tag']}" for s in signature[:3]]
    return {
        "film": {"tconst": tc, "title": row["title"], "year": int(row["year"]) if row["year"] is not None else None,
                 "director_names": list(row.get("director_names") or []), "genres": list(row.get("genres") or []),
                 "runtime": _runtime(row)},
        "themes": signature,
        "keywords": film_keywords(keyword_index(cat), i, fill=True, k=DOSSIER_KEYWORDS),
        "meta": meta,
        "plot": plot,
        "themes_text": extra.get("themes_text"),
        "passages": _passages(tc, queries),
        "neighbors": {"themes": themes, "audience": audience},
        "match": match,
        "alternatives": alternatives,
    }


NARROW_FILMS = 10  # fewer films than this after the deterministic filters: warn the agent


def _narrow_note(total: int, steps: list[tuple[str, int]]) -> str | None:
    """Warn when the filters leave fewer than NARROW_FILMS films; names the filter that empties the set or cuts most."""
    if not steps or steps[-1][1] >= NARROW_FILMS:
        return None
    left, names = steps[-1][1], ", ".join(n for n, _ in steps)
    prev, drops = total, []
    for name, h in steps:
        drops.append((prev - h, name, h))
        prev = h
    if left == 0:
        culprit = next(name for _, name, h in drops if h == 0)
        return f"no film matches the filters ({names}); the {culprit} filter leaves none: relax it"
    return f"only {left} films match the filters ({names}); consider relaxing {max(drops)[1]}"


def search_catalog_tool(
    cat: Catalog,
    *,
    genres: list[str] | None = None,
    actor: str | None = None,
    actor_role: str | None = None,
    exclude_actor: list[str] | str | None = None,
    director: str | None = None,
    exclude_director: list[str] | str | None = None,
    keywords: list[str] | None = None,
    theme_query: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    language: str | None = None,
    provider: str | None = None,
    sort_by: str = "relevance",
    limit: int = 8,
    collection: str | None = None,
    company: str | None = None,
    plot_description: str | None = None,
    concepts: list[str] | None = None,
    tags: list[str] | None = None,
    soft_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
    tone: str | None = None,
    seed_titles: list[str] | None = None,
    allow_obscure: bool = False,
    refine_tags: list[str] | None = None,
    runtime_min: int | None = None,
    runtime_max: int | None = None,
    exclude_tconsts: Sequence[str] | set[str] | None = None,
    watchlist_tconsts: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Filter films (metadata, saga, studio), then rank by thematic channels when any thematic input is given."""
    plot = (plot_description or theme_query or "").strip() or None
    theme_query = plot
    capped_limit = max(1, min(15, int(limit or 8)))
    df = cat.df

    if df.is_empty():
        return {"count": 0, "films": []}

    # Track original row indices for theme_lexical_similarity alignment.
    work = df.with_row_index("_row_idx")
    if exclude_tconsts:
        seen_ids = [str(tc) for tc in exclude_tconsts if tc]
        if seen_ids:
            work = work.filter(~pl.col("tconst").is_in(seen_ids))
    steps: list[tuple[str, int]] = []  # (filter, films left after it): to warn when the filters leave too few

    if year_min is not None:
        work = work.filter(pl.col("year") >= int(year_min))
    if year_max is not None:
        work = work.filter(pl.col("year") <= int(year_max))
    if year_min is not None or year_max is not None:
        steps.append(("year", work.height))
    runtime_note: str | None = None
    if runtime_min is not None or runtime_max is not None:
        if "runtime_minutes" not in work.columns:
            runtime_note = "runtime filter unavailable: catalog has no runtime data"
        else:
            missing = int(work["runtime_minutes"].null_count())
            if missing:
                runtime_note = f"runtime filter: {missing} films without runtime excluded"
            if runtime_min is not None:
                work = work.filter(pl.col("runtime_minutes") >= int(runtime_min))
            if runtime_max is not None:
                work = work.filter(pl.col("runtime_minutes") <= int(runtime_max))
            steps.append(("runtime", work.height))
    if language:
        lang_clean = language.strip().lower()
        work = work.filter(pl.col("original_language").str.to_lowercase() == lang_clean)
        steps.append(("language", work.height))
    if genres:
        wanted_genres = {_fold_text(g) for g in genres if g and g.strip()}
        if wanted_genres:
            work = work.filter(
                pl.col("genres").map_elements(
                    lambda gs: bool(
                        wanted_genres & {_fold_text(str(x)) for x in (gs if gs is not None else [])}
                    ),
                    return_dtype=pl.Boolean,
                )
            )
            steps.append(("genres", work.height))
    if director and director.strip():
        dir_needle = _fold_text(director)
        work = work.filter(
            pl.col("director_names").map_elements(
                lambda ds: any(
                    dir_needle in _fold_text(str(d)) for d in (ds if ds is not None else [])
                ),
                return_dtype=pl.Boolean,
            )
        )
        steps.append(("director", work.height))
    excl_dirs = [
        _fold_text(d)
        for d in ([exclude_director] if isinstance(exclude_director, str) else (exclude_director or []))
        if d and str(d).strip()
    ]
    if excl_dirs:
        work = work.filter(
            pl.col("director_names").map_elements(
                lambda ds: not any(
                    needle in _fold_text(str(d))
                    for d in (ds if ds is not None else [])
                    for needle in excl_dirs
                ),
                return_dtype=pl.Boolean,
            )
        )
        steps.append(("exclude_director", work.height))
    if provider and provider.strip():
        prov_needle = _fold_text(provider)
        work = work.filter(
            pl.col("providers").map_elements(
                lambda ps: any(
                    prov_needle in _fold_text(str(p)) for p in (ps if ps is not None else [])
                ),
                return_dtype=pl.Boolean,
            )
        )
        steps.append(("provider", work.height))
    tone = (tone or "").strip() or None
    seeds = resolve_titles([t for t in (seed_titles or []) if t and t.strip()], cat)
    resolved_tags: list[str] = []
    if concepts and not tags:
        clean_concepts = [str(c).strip() for c in concepts if str(c).strip()][:6]
        if clean_concepts and (ix := _thematic_index(cat)) is not None:
            ft_res = find_tags(cat, ix, clean_concepts)
            auto_hard: list[str] = []
            auto_soft: list[str] = []
            for item in ft_res:
                cands = item.get("candidates") or []
                if not cands and item.get("readings"):
                    cands = (item["readings"][0].get("candidates") or [])[:1]
                for c in cands[:2]:
                    t_name = c.get("tag")
                    if not t_name:
                        continue
                    if c.get("match") == "exact" or float(c.get("score") or 0.0) >= 0.52:
                        auto_hard.append(t_name)
                    elif float(c.get("score") or 0.0) >= 0.40:
                        auto_soft.append(t_name)
            if auto_hard:
                tags = list(dict.fromkeys(auto_hard))
                resolved_tags.extend(tags)
            if auto_soft:
                soft_tags = list(dict.fromkeys([*(soft_tags or []), *auto_soft]))
                resolved_tags.extend(auto_soft)
    thematic_asked = bool(plot or tags or soft_tags or exclude_tags or tone or seeds or refine_tags)
    if keywords and not thematic_asked:  # with thematic input keywords are a ranking signal instead (see thematic_search)
        kw_needles = [set(s) for s in (stems(k) for k in keywords if k and k.strip()) if s]  # a film matches when it has all the stems
        if kw_needles:
            work = work.filter(
                pl.struct(["tmdb_keywords", "overview", "title"]).map_elements(
                    lambda s: any(
                        any(n <= set(stems(str(k))) for k in (s["tmdb_keywords"] or []))
                        or n <= set(stems(str(s["overview"] or "")))
                        or n <= set(stems(str(s["title"] or "")))
                        for n in kw_needles
                    ),
                    return_dtype=pl.Boolean,
                )
            )
            steps.append(("keywords", work.height))
    role_note: str | None = None
    norm_role = (actor_role or "").strip().lower() or None
    if norm_role in ("any", "all"):
        norm_role = None
    if norm_role is not None and norm_role not in ("lead", "supporting"):
        role_note = f"actor_role '{actor_role}' ignored (use 'lead' or 'supporting')."
        norm_role = None
    if actor and actor.strip():
        actor_needle = _fold_text(actor)
        cast_map = cat.cast_by_tconst
        if cast_map:
            matching_tconsts = [
                tc
                for tc, (names, _) in cast_map.items()
                if any(
                    actor_needle in _fold_text(n)
                    and (
                        norm_role is None
                        or (norm_role == "lead" and idx < 2)
                        or (norm_role == "supporting" and idx >= 2)
                    )
                    for idx, n in enumerate(names)
                )
            ]
            work = work.filter(pl.col("tconst").is_in(matching_tconsts))
            steps.append(("actor_role" if norm_role else "actor", work.height))
        else:
            return {"count": 0, "films": [], "note": "No cast index loaded."}
    elif norm_role is not None:
        role_note = "actor_role ignored: requires actor."

    excl_actors = [
        _fold_text(a)
        for a in ([exclude_actor] if isinstance(exclude_actor, str) else (exclude_actor or []))
        if a and str(a).strip()
    ]
    if excl_actors:
        cast_map = cat.cast_by_tconst
        if cast_map:
            excluded_tconsts = [
                tc
                for tc, (names, _) in cast_map.items()
                if any(needle in _fold_text(n) for n in names for needle in excl_actors)
            ]
            if excluded_tconsts:
                work = work.filter(~pl.col("tconst").is_in(excluded_tconsts))
            steps.append(("exclude_actor", work.height))
        else:
            role_note = _join_notes(role_note, "exclude_actor ignored: no cast index loaded.")

    if (collection and collection.strip()) or (company and company.strip()):
        extra_ids = _extras_tconsts(cat, collection=collection, company=company)
        if not extra_ids:
            return {"count": 0, "films": [], "note": "No film matches that collection/company (or film_extras is missing)."}
        work = work.filter(pl.col("tconst").is_in(extra_ids))
        steps.append(("collection/company", work.height))

    narrow = _narrow_note(df.height, steps)
    if work.is_empty():
        return {"count": 0, "films": [], **({"note": narrow} if narrow else {})}

    # Score / sort in RAM.
    row_indices = work["_row_idx"].to_numpy()

    extra: dict[str, Any] = {}
    if runtime_note:
        extra["note"] = _join_notes(extra.get("note"), runtime_note)
    if role_note:
        extra["note"] = _join_notes(extra.get("note"), role_note)
    if narrow:
        extra["note"] = _join_notes(extra.get("note"), narrow)
    if seed_titles and not seeds:
        extra["unresolved_seeds"] = list(seed_titles)
    kw_lost = " (keywords only rank with thematic input, so they were ignored too)" if keywords and thematic_asked else ""
    if thematic_asked and sort_by != "relevance":
        extra["note"] = _join_notes(extra.get("note"), f"thematic params ignored: sort_by={sort_by} (use relevance){kw_lost}")
    if thematic_asked and sort_by == "relevance":
        ix = _thematic_index(cat)
        if ix is None:
            extra["note"] = _join_notes(extra.get("note"), f"thematic params ignored: index unavailable{kw_lost}")
        else:
            if (seeds or tags) and (refine_tags or tone):  # "like X but more Y": themes of X first, modifiers inside
                res = two_stage_search(
                    cat, ix, seed_tconsts=seeds, base_tags=tags, refine_tags=refine_tags, soft_tags=soft_tags, tone_text=tone, plot_text=plot,
                    exclude_tags=exclude_tags, candidates=row_indices, keywords=keywords, limit=capped_limit,
                )
                if res.get("base_tags"):
                    extra["base_tags"] = res["base_tags"]
            else:
                res = thematic_search(
                    cat, ix, candidates=row_indices, plot_text=plot, tags=([*(tags or []), *(refine_tags or [])] or None),
                    soft_tags=soft_tags, exclude_tags=exclude_tags, tone_text=tone, seed_tconsts=seeds, keywords=keywords, allow_obscure=allow_obscure, limit=capped_limit,
                )
            if res["unknown_tags"]:
                extra["unknown_tags"] = res["unknown_tags"]
            if res["results"]:
                films = _thematic_films(cat, ix, res, plot=plot, requested_tags=[*(tags or []), *(soft_tags or []), *(refine_tags or [])], keywords=keywords)
                _mark_watchlist(films, watchlist_tconsts)
                return {"count": len(films), "channels_used": res["channels_used"], "films": films, **extra}
            extra["note"] = _join_notes(extra.get("note"), "thematic search matched nothing: results are in metadata order")
    theme_scores: np.ndarray | None = None
    if theme_query and theme_query.strip():
        all_scores = _hybrid_theme_scores(cat, theme_query.strip())
        if all_scores.size == df.height:
            theme_scores = all_scores[row_indices]
            # Keep positive theme matches when there are enough; otherwise keep top rows.
            pos_mask = theme_scores > 0.05
            if int(pos_mask.sum()) >= 3:
                work = work.filter(pl.Series(pos_mask))
                theme_scores = theme_scores[pos_mask]

    if sort_by == "year_desc":
        work = work.sort(["year", "num_votes"], descending=[True, True])
    elif sort_by == "rating":
        work = work.filter(pl.col("num_votes") >= 10_000).sort(
            ["average_rating", "num_votes"], descending=[True, True]
        )
        if work.is_empty():
            work = df.with_row_index("_row_idx").filter(pl.col("_row_idx").is_in(row_indices)).sort(
                ["average_rating", "num_votes"], descending=[True, True]
            )
    elif sort_by == "popularity":
        work = work.sort(["num_votes", "average_rating"], descending=[True, True])
    else:
        # "relevance": combine theme similarity (if present) with log popularity + rating.
        if theme_scores is not None and len(theme_scores) == work.height:
            votes = np.log1p(np.maximum(0, work["num_votes"].to_numpy().astype(np.float32)))
            combined = theme_scores * 3.0 + votes * 0.08 + work["average_rating"].to_numpy() * 0.05
            order = np.argsort(-combined)
            work = work[order.tolist()]
        else:
            work = work.sort(["num_votes", "average_rating"], descending=[True, True])

    films = [_film_dict(cat, row) for row in work.head(capped_limit).iter_rows(named=True)]
    if keywords and (kx := keyword_index(cat)) is not None:
        for f in films:
            if kws := film_keywords(kx, cat.idx[f["tconst"]], keywords):
                f["evidence"] = {"keywords": kws}
    ev_queries = ([plot] if plot else []) + [f"a story about {k}" for k in (keywords or [])[:3]]
    if ev_queries:
        _attach_plot_evidence(cat, films, ev_queries)
    _mark_watchlist(films, watchlist_tconsts)

    return {"count": len(films), "films": films, **extra}


def _mark_watchlist(films: list[dict[str, Any]], watchlist_tconsts: Sequence[str] | None) -> None:
    """Flag the films already on the user's watchlist. Marks only: never reorders."""
    wl_set = {str(tc) for tc in watchlist_tconsts or () if tc}
    for f in films:
        if f["tconst"] in wl_set:
            f["in_watchlist"] = True


def get_film_details_tool(
    cat: Catalog,
    *,
    title: str,
    year: int | None = None,
) -> dict[str, Any]:
    """Look up a specific film by title (returning all close matches if multiple exist)."""
    clean_title = (title or "").strip()
    if not clean_title:
        return {"count": 0, "films": []}

    norm_query = normalize_title(clean_title)
    candidate_tconsts: list[str] = []

    # 1. Exact normalized match in title_lookup (handles primary, original, and AKAs).
    if norm_query and not cat.lookup.is_empty():
        exact = cat.lookup.filter(pl.col("title_norm") == norm_query)
        if year is not None and not exact.is_empty():
            by_year = exact.filter(pl.col("year") == int(year))
            if not by_year.is_empty():
                exact = by_year
        candidate_tconsts.extend(exact["tconst"].to_list())

    # 2. Direct exact match against catalog title / original_title.
    if not candidate_tconsts:
        fold_q = _fold_text(clean_title)
        direct = cat.df.filter(
            pl.struct(["title", "original_title"]).map_elements(
                lambda s: _fold_text(str(s["title"] or "")) == fold_q
                or _fold_text(str(s["original_title"] or "")) == fold_q,
                return_dtype=pl.Boolean,
            )
        )
        if year is not None and not direct.is_empty():
            by_year = direct.filter(pl.col("year") == int(year))
            if not by_year.is_empty():
                direct = by_year
        candidate_tconsts.extend(direct["tconst"].to_list())

    # 3. Substring / prefix fallback on title_lookup or catalog titles if still empty.
    if not candidate_tconsts and norm_query:
        if not cat.lookup.is_empty():
            partial = cat.lookup.filter(pl.col("title_norm").str.contains(norm_query, literal=True))
            candidate_tconsts.extend(partial["tconst"].to_list())
        if not candidate_tconsts:
            fold_q = _fold_text(clean_title)
            partial_df = cat.df.filter(
                pl.struct(["title", "original_title"]).map_elements(
                    lambda s: fold_q in _fold_text(str(s["title"] or ""))
                    or fold_q in _fold_text(str(s["original_title"] or "")),
                    return_dtype=pl.Boolean,
                )
            )
            candidate_tconsts.extend(partial_df["tconst"].to_list())

    # 4. Levenshtein typo fallback for subtle misspellings (e.g. "Interstelar", "Dunn").
    if not candidate_tconsts and norm_query:
        max_dist = max_typo_distance(len(norm_query))
        if max_dist > 0:
            q_len = len(norm_query)
            best_dist = max_dist + 1
            best_tconsts: list[str] = []

            if not cat.lookup.is_empty():
                len_filtered = cat.lookup.filter(
                    (pl.col("title_norm").str.len_chars() - q_len).abs() <= max_dist
                )
                for row in len_filtered.iter_rows(named=True):
                    cand = str(row["title_norm"] or "")
                    d = levenshtein_distance(norm_query, cand, max_dist=best_dist)
                    if d < best_dist:
                        best_dist = d
                        best_tconsts = [str(row["tconst"])]
                    elif d == best_dist:
                        best_tconsts.append(str(row["tconst"]))

            if not best_tconsts:
                for row in cat.df.select(["tconst", "title", "original_title"]).iter_rows(named=True):
                    for raw_t in (row["title"], row["original_title"]):
                        cand = normalize_title(str(raw_t or ""))
                        if not cand or abs(len(cand) - q_len) > max_dist:
                            continue
                        d = levenshtein_distance(norm_query, cand, max_dist=best_dist)
                        if d < best_dist:
                            best_dist = d
                            best_tconsts = [str(row["tconst"])]
                        elif d == best_dist:
                            best_tconsts.append(str(row["tconst"]))

            candidate_tconsts.extend(best_tconsts)

    unique_tconsts = list(dict.fromkeys(tc for tc in candidate_tconsts if tc in cat.idx))
    if not unique_tconsts:
        return {"count": 0, "films": []}

    matched = cat.df.filter(pl.col("tconst").is_in(unique_tconsts))
    if year is not None:
        by_year = matched.filter(pl.col("year") == int(year))
        if not by_year.is_empty():
            matched = by_year

    # Sort by popularity so the main versions / remakes appear first, cap at 4.
    matched = matched.sort(["num_votes", "average_rating"], descending=[True, True]).head(4)

    films: list[dict[str, Any]] = []
    for row in matched.iter_rows(named=True):
        tc = str(row["tconst"])
        cast_list, tagline = _row_cast(cat, tc, limit=8)
        films.append(
            {
                "tconst": tc,
                "title": row["title"],
                "original_title": row.get("original_title"),
                "year": int(row["year"]) if row["year"] is not None else None,
                "runtime_minutes": int(row["runtime_minutes"])
                if row.get("runtime_minutes") is not None
                else None,
                "genres": list(row.get("genres") or []),
                "director_names": list(row.get("director_names") or []),
                "top_cast": cast_list,
                "tagline": tagline,
                "overview": row.get("overview") or "",
                "original_language": row.get("original_language"),
                "providers": list(row.get("providers") or []),
            }
        )

    return {"count": len(films), "films": films}


def _card_summary(cat: Catalog, rec: RecommendationCard) -> dict[str, Any]:
    """Serialize a RecommendationCard into a compact dict with origin/style metadata for the agent."""
    film = rec.film
    idx = cat.idx.get(film.tconst)
    row = cat.df.row(idx, named=True) if idx is not None else {}
    orig_lang = row.get("original_language")
    countries = [str(c) for c in (row.get("countries") or [])[:3] if c]

    item: dict[str, Any] = {
        "tconst": film.tconst,
        "title": film.title,
        "year": film.year,
        "genres": list(film.genres[:4]),
        "directors": list(film.director_names[:2]),
    }
    if orig_lang:
        item["original_language"] = str(orig_lang)
    if countries:
        item["countries"] = countries
    if rec.explanation.anchors:
        item["similar_to"] = [a.title for a in rec.explanation.anchors[:2]]
    if rec.explanation.shared_motifs:
        item["motifs"] = list(rec.explanation.shared_motifs[:3])
    if rec.explanation.release and rec.explanation.release.via is not None:
        rel = rec.explanation.release
        item["release_note"] = f"Estreno {rel.year} · del {rel.role or 'equipo'} de {rel.via.title}"
    return item


def serialize_lanes_for_agent(
    cat: Catalog,
    lanes: Lanes,
    *,
    per_lane: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Serialize the 5 recommendation lanes into compact, agent-readable summaries."""
    lane_map = (
        ("optimal", lanes.optimal),
        ("new_releases", lanes.new_releases),
        ("off_radar", lanes.off_radar),
        ("stretch", lanes.stretch),
        ("watchlist", lanes.watchlist),
    )
    out: dict[str, list[dict[str, Any]]] = {}
    for key, cards in lane_map:
        if cards:
            out[key] = [_card_summary(cat, rec) for rec in cards[:per_lane]]
    return out


def recommend_for_user_tool(
    cat: Catalog,
    user: UserVector,
    *,
    base_filters: Filters | None = None,
    genres_include: list[str] | None = None,
    genres_exclude: list[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    runtime_min: int | None = None,
    runtime_max: int | None = None,
    providers: list[str] | None = None,
    languages: list[str] | None = None,
    countries: list[str] | None = None,
    directors: list[str] | None = None,
    theme: str | None = None,
    k: int = 6,
) -> dict[str, Any]:
    """Re-run the deterministic recommendation engine with optional conversational filters."""
    capped_k = max(1, min(12, int(k or 6)))
    base_data = base_filters.model_dump() if base_filters is not None else {}
    overrides: dict[str, Any] = {}
    if genres_include is not None:
        overrides["genres_include"] = [str(g).strip() for g in genres_include if str(g).strip()]
    if genres_exclude is not None:
        overrides["genres_exclude"] = [str(g).strip() for g in genres_exclude if str(g).strip()]
    if year_min is not None:
        overrides["year_min"] = int(year_min)
    if year_max is not None:
        overrides["year_max"] = int(year_max)
    if runtime_min is not None:
        overrides["runtime_min"] = int(runtime_min)
    if runtime_max is not None:
        overrides["runtime_max"] = int(runtime_max)
    if providers is not None:
        overrides["providers"] = [str(p).strip() for p in providers if str(p).strip()]
    if languages is not None:
        overrides["languages"] = [str(l).strip().lower() for l in languages if str(l).strip()]
    if countries is not None:
        overrides["countries"] = [str(c).strip() for c in countries if str(c).strip()]
    if directors is not None:
        overrides["directors"] = [str(d).strip() for d in directors if str(d).strip()]
    if theme is not None and str(theme).strip():
        overrides["theme"] = str(theme).strip()

    merged_filters = Filters(**{**base_data, **overrides})
    lanes = rank_candidates(user, cat, merged_filters, k=capped_k)
    serialized = serialize_lanes_for_agent(cat, lanes, per_lane=capped_k)
    return {
        "lanes": serialized,
        "total": sum(len(items) for items in serialized.values()),
    }


def _clamp_star_rating(rating: Any) -> float | None:
    """Parse and clamp a 0..5 star rating rounded to 0.5 increments (accepts 'x/10' strings)."""
    if isinstance(rating, str):
        clean = rating.strip().replace(",", ".")
        if "/" in clean:
            parts = clean.split("/", 1)
            try:
                num = float(parts[0].strip())
                den = float(parts[1].strip())
            except ValueError:
                return None
            if den <= 0 or not np.isfinite(num) or not np.isfinite(den):
                return None
            numeric = (num / den) * 5.0
            clamped = max(0.0, min(5.0, numeric))
            return round(clamped * 2.0) / 2.0
        rating = clean
    try:
        numeric = float(rating)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric):
        return None
    clamped = max(0.0, min(5.0, numeric))
    return round(clamped * 2.0) / 2.0


def log_watched_film_tool(
    cat: Catalog,
    *,
    title: str,
    rating: Any = None,
    tconst: str | None = None,
    year: int | None = None,
    review: str | None = None,
) -> dict[str, Any]:
    """Resolve a watched film in the catalog and record it as seen with an optional paraphrased opinion."""
    parsed_rating = _clamp_star_rating(rating) if rating is not None else None

    selected_tconst: str | None = None
    clean_tconst = (tconst or "").strip().lower()
    if clean_tconst and clean_tconst in cat.idx:
        selected_tconst = clean_tconst

    if selected_tconst is None:
        clean_title = (title or "").strip()
        if not clean_title:
            return {"error": "Falta el título de la película."}
        matches = search_titles(clean_title, cat, limit=6, allow_fuzzy=True, allow_semantic=False)
        if not matches:
            return {"error": f"No encontramos '{clean_title}' en el catálogo."}
        if year is not None:
            for tc, _alias in matches:
                if cat.card(tc).year == int(year):
                    selected_tconst = tc
                    break
        if selected_tconst is None:
            selected_tconst = matches[0][0]

    card = cat.card(selected_tconst)
    clean_review = " ".join((review or "").split()).strip() or None
    return {
        "logged": True,
        "tconst": card.tconst,
        "title": card.title,
        "year": card.year,
        "rating": parsed_rating,
        "review": clean_review,
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _str(desc: str) -> dict[str, Any]:
    return {"type": "STRING", "description": desc}


def _strs(desc: str) -> dict[str, Any]:
    return {"type": "ARRAY", "items": {"type": "STRING"}, "description": desc}


_VIEWER_SECTION_KINDS: dict[str, set[str]] = {
    "summary": {"summary", "cut"},
    "taste": {"taste", "surprise"},
    "choice": {"choice"},
    "extremes": {"extremes"},
    "drift": {"drift", "cut"},
    "obsessions": {"obsession"},
    "watchlist": {"watchlist"},
    "calibration": {"calibration", "consensus"},
    "crew": {"crew"},
    "words": {"words"},
    "portrait": set(),  # the portrait items, not raw facts
}
_TENTATIVE_TIERS = {"probable", "hint"}


# Names used when a portrait item is only a list of genome tags: the model never sees profile tags (D-263).
_GENERIC = {"E5.choice": "un rasgo de lo que elegís ver", "E5.taste": "un rasgo de lo que te gusta",
            "E10.type": "un tipo de película que sumás a tu watchlist"}
GENERIC_NAMES = frozenset(_GENERIC.values())


def model_portrait(viewer: ViewerContext):
    """The portrait as the model may read it: no genome tags in names nor descriptions."""
    p = viewer.portrait
    if p is None:
        return None
    facts = {f.id: f for f in viewer.evidence.facts}

    def clean(item):
        fid = item.evidence_ids[0] if item.evidence_ids else ""
        kind = next((k for k in _GENERIC if fid.startswith(k)), None)
        if kind is None:
            return item
        fact = facts.get(fid)
        name = safe_name(item.name, fact) if p.source == "llm" and fact is not None else None
        return item.model_copy(update={"name": name or _GENERIC[kind], "description": ""})

    fix = lambda xs: [clean(i) for i in xs]  # noqa: E731
    return p.model_copy(update={"facets": fix(p.facets), "repels": fix(p.repels), "choices": fix(p.choices),
                                "blind_spots": fix(p.blind_spots), "summary": "",
                                "drift": p.drift.model_copy(update={"toward": fix(p.drift.toward), "away": fix(p.drift.away)})})


def viewer_profile_tool(
    cat: Catalog,
    viewer: ViewerContext | None,
    *,
    section: str = "summary",
) -> dict[str, Any]:
    """Return compact Letterboxd evidence facts for the requested viewer profile section."""
    if viewer is None:
        return {"error": "El usuario no tiene un historial de Letterboxd cargado."}
    viewer = drop_rejected(viewer)
    sec = (section or "summary").strip().lower()
    if sec not in _VIEWER_SECTION_KINDS:
        sec = "summary"
    wanted_kinds = _VIEWER_SECTION_KINDS[sec]
    ev = viewer.evidence
    if sec == "portrait":
        return _portrait_section(cat, viewer)
    facts_out: list[dict[str, Any]] = []
    names = facet_names(ev, viewer.portrait)
    for fact in ev.facts:
        if fact.kind not in wanted_kinds:
            continue
        films_out: list[dict[str, Any]] = []
        for ef in fact.films[:6]:
            title = ef.tconst
            year: int | None = None
            if ef.tconst in cat.idx:
                card = cat.card(ef.tconst)
                title = card.title
                year = card.year
            item: dict[str, Any] = {"tconst": ef.tconst, "title": title, "year": year}
            if ef.rating is not None:
                item["rating"] = ef.rating
            if ef.quote:
                item["quote"] = _truncate(ef.quote, 140)
            films_out.append(item)
        facet = names.get(fact.id)
        facts_out.append(
            {
                "id": fact.id,
                "kind": fact.kind,
                "n": fact.n,
                "values": {k: v for k, v in fact.values.items() if k not in TAG_KEYS},
                **({"facet": facet} if facet else {}),
                **({"tentative": True} if fact.values.get("tier") in _TENTATIVE_TIERS else {}),
                **({"films": films_out} if films_out else {}),
            }
        )
    return {
        "section": sec,
        "n_history": ev.n_history,
        "cut_date": ev.cut_date.isoformat() if ev.cut_date else None,
        "facts": facts_out,
        **({"corrections": list(viewer.corrections)} if viewer.corrections else {}),
    }


def _portrait_section(cat: Catalog, viewer: ViewerContext) -> dict[str, Any]:
    p = model_portrait(viewer)
    if p is None:
        return {"error": "No hay retrato armado; usá las otras secciones."}

    def item(i) -> dict[str, Any]:
        films = [cat.card(t).title for t in i.films[:4] if t in cat.idx]
        return {"name": i.name, **({"description": i.description} if i.description else {}), **({"films": films} if films else {}),
                **({"tentative": True} if i.tentative else {})}

    lists = {"facets": p.facets, "repels": p.repels, "choices": p.choices,
             "drift_toward": p.drift.toward, "drift_away": p.drift.away}
    return {
        "section": "portrait",
        **({"archetype": item(p.archetype)} if p.archetype else {}),
        **{k: [item(i) for i in v[:6]] for k, v in lists.items() if v},
        **({"corrections": list(viewer.corrections)} if viewer.corrections else {}),
    }


def _film_crew(cat: Catalog, tconst: str) -> set[str]:
    row = cat.idx[tconst]
    return {cat.credit_people[role][j] for role, m in cat.credits.items() for j in m[row].indices}


def _film_top_tags(cat: Catalog, tconst: str, limit: int = 12) -> list[str]:
    if not cat.genome_tags or tconst not in cat.idx:
        return []
    row_i = cat.idx[tconst]
    # genome_real is a bool mask (N,), genome_z the (N, K) matrix; imputed rows are never shown as film tags
    if cat.genome_z is None or (cat.genome_real is not None and not cat.genome_real[row_i]):
        return []
    arr = np.asarray(cat.genome_z[row_i], dtype=np.float32)
    top_idx = np.argsort(-arr)[:limit]
    return [cat.genome_tags[int(j)] for j in top_idx if arr[int(j)] > 0]


def split_fact_tags(fact_values: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract (liked_tags, repelled_tags) from E5.taste / E5.choice EvidenceFact.values."""
    def _names(raw: Any) -> list[str]:
        if not isinstance(raw, list):
            return []
        return [str(item["tag"] if isinstance(item, dict) else item) for item in raw if item]

    # E5.taste (ml/engine/viewer_evidence/taste.py): tags_positive / tags_negative + sign ('likes'|'repels')
    pos_tags = _names(fact_values.get("tags_positive"))
    neg_tags = _names(fact_values.get("tags_negative"))
    if pos_tags or neg_tags:
        sign_str = str(fact_values.get("sign") or "")
        if sign_str == "repels":
            return neg_tags, pos_tags
        return pos_tags, neg_tags

    # E5.choice (ml/engine/viewer_evidence/choice.py): terms_toward / terms_away
    toward = _names(fact_values.get("terms_toward"))
    away = _names(fact_values.get("terms_away"))
    if toward or away:
        return toward, away

    # Generic fallback
    for key in ("top_tags", "tags", "positive_tags", "negative_tags"):
        tags = _names(fact_values.get(key))
        if tags:
            direction = str(fact_values.get("direction") or "")
            sign = fact_values.get("sign") or fact_values.get("slope") or fact_values.get("d")
            is_neg = direction == "negative" or (isinstance(sign, (int, float)) and sign < 0)
            return ([], tags) if is_neg else (tags, [])
    return [], []


def fit_check_tool(
    cat: Catalog,
    viewer: ViewerContext | None,
    *,
    title: str | None = None,
    tconst: str | None = None,
    seen: Sequence[str] | set[str] | None = None,
    watchlist: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Which seen films look most like this one, plus (with a Letterboxd viewer) how it fits their evidence."""
    seen_set = {str(t).lower() for t in (seen or ())}
    if viewer is None and not seen_set:
        return {"error": "El usuario no tiene un historial de Letterboxd cargado ni películas vistas."}
    if viewer is not None:
        viewer = drop_rejected(viewer)
    resolved_tc: str | None = None
    clean_tc = (tconst or "").strip().lower()
    if clean_tc and clean_tc in cat.idx:
        resolved_tc = clean_tc
    elif title and title.strip():
        matches = search_titles(title.strip(), cat, limit=4, allow_fuzzy=True, allow_semantic=False)
        if matches:
            resolved_tc = matches[0][0]
    if resolved_tc is None:
        return {"error": f"No encontramos '{title or tconst or ''}' en el catálogo."}

    card = cat.card(resolved_tc)
    film_tags = _film_top_tags(cat, resolved_tc, limit=15)
    film_tag_set = {_fold_text(t) for t in film_tags}
    wl_set = {str(t).lower() for t in (watchlist or ())}

    evidence_rating: float | None = None
    facts = viewer.evidence.facts if viewer is not None else []
    ratings = viewer.ratings if viewer is not None else {}
    for fact in facts:
        for ef in fact.films:
            if ef.tconst.lower() == resolved_tc.lower():
                seen_set.add(resolved_tc.lower())
                if ef.rating is not None:
                    evidence_rating = ef.rating

    names = facet_names(viewer.evidence, viewer.portrait) if viewer is not None else {}
    matching_likes: list[str] = []
    matching_repels: list[str] = []
    for fact in facts:
        if fact.kind not in {"taste", "choice"}:
            continue
        liked_tags, repelled_tags = split_fact_tags(fact.values)
        label = names.get(fact.id) or _GENERIC.get(fact.id.rsplit(".", 1)[0], "un rasgo de tu perfil")
        if any(_fold_text(t) in film_tag_set for t in liked_tags):
            matching_likes.append(label)
        if any(_fold_text(t) in film_tag_set for t in repelled_tags):
            matching_repels.append(label)

    crew_ids = _film_crew(cat, resolved_tc) if cat.credits else set()
    extras = load_extras(cat.data_dir) if cat.data_dir else None
    collection = None
    if extras is not None and "collection" in extras.columns:
        collection = next(iter(extras.filter(pl.col("tconst") == resolved_tc)["collection"].drop_nulls().to_list()), None)
    matching_crew: list[dict[str, Any]] = []
    franchise_links: list[dict[str, Any]] = []
    for fact in facts:
        v = fact.values
        if not fact.id.startswith("E11.crew."):
            continue
        who = {"name": v.get("name") or v.get("person_id"), "rates": v.get("direction"),
               **({"tentative": True} if v.get("tier") in _TENTATIVE_TIERS else {})}
        if v.get("person_id") in crew_ids:
            matching_crew.append({**who, "roles": v.get("roles")})
        if collection and v.get("top_franchise") == collection:
            franchise_links.append(who)

    card_genres = set(card.genres or [])
    fav_refs: list[dict[str, Any]] = []
    rej_refs: list[dict[str, Any]] = []
    for fact in facts:
        if fact.id == "E3.favorites":
            for ef in fact.films:
                if ef.tconst in cat.idx and (not card_genres or set(cat.card(ef.tconst).genres) & card_genres):
                    c = cat.card(ef.tconst)
                    fav_refs.append({"tconst": c.tconst, "title": c.title, "year": c.year, "rating": ef.rating})
        elif fact.id == "E3.rejections":
            for ef in fact.films:
                if ef.tconst in cat.idx and (not card_genres or set(cat.card(ef.tconst).genres) & card_genres):
                    c = cat.card(ef.tconst)
                    rej_refs.append({"tconst": c.tconst, "title": c.title, "year": c.year, "rating": ef.rating})

    closest = [
        {"title": c.title, "year": c.year, **({"user_rating": ratings[t]} if t in ratings else {})}
        for t, _ in closest_seen(cat, resolved_tc, seen_set)
        for c in (cat.card(t),)
    ]

    return {
        "tconst": card.tconst,
        "title": card.title,
        "year": card.year,
        "genres": list(card.genres),
        "already_seen": resolved_tc.lower() in seen_set,
        "user_rating": ratings.get(resolved_tc, evidence_rating),
        "closest_seen": closest,  # most similar among everything they have seen, closest first
        "in_watchlist": resolved_tc.lower() in wl_set,
        "film_tags": film_tags[:8],
        "matching_likes": list(dict.fromkeys(matching_likes))[:6],
        "matching_repels": list(dict.fromkeys(matching_repels))[:6],
        **({"matching_crew": matching_crew[:6]} if matching_crew else {}),
        **({"franchise": {"name": collection, "people_in_your_history": franchise_links[:4]}} if collection else {}),
        "similar_favorites": fav_refs[:3],
        "similar_rejections": rej_refs[:3],
        # empty matches without tags mean "unknown", not "does not fit"
        **({} if film_tags else {"note": "sin etiquetas medidas para esta película: no permite decir si coincide o no"}),
    }


def gemini_tool_declarations(
    available_genres: list[str] | None = None,
    has_viewer: bool = False,
    has_seen: bool = False,
) -> list[dict[str, Any]]:
    """Build Gemini functionDeclarations for the catalog tools (recommend_for_user is no longer offered to the agent)."""
    genres = f"English genres. Valid: {', '.join(available_genres)}." if available_genres else "English genres (Drama, Sci-Fi...)."
    profile_prop = {"use_profile": {"type": "BOOLEAN", "description":
                    "True ONLY for an open request naming no genre, theme, tone, person or film: the server picks from the user's profile. Send it alone."}}
    search_props = {
        "plot_description": _str("English plot paraphrase, adding no motives/films."),
        "concepts": _strs("1-5 short English theme concepts (auto-resolves tags in 1 step)."),
        "tags": _strs("Genome tags (from find_tags)."),
        "soft_tags": _strs("Secondary/uncertain tags from find_tags (lower weight)."),
        "exclude_tags": _strs("Genome tags to avoid (from find_tags)."),
        "tone": _str("Mood or tone in English. Use it for viewing context (who with, when) instead of theme."),
        "seed_titles": _strs("Films the user wants something like."),
        "refine_tags": _strs("Tags (from find_tags) for the 'but more...' part; with seed_titles or tags."),
        "actor": _str("Actor name."),
        "actor_role": {"type": "STRING", "enum": ["lead", "supporting"], "description": "Billing with actor: 'lead' (top 2) or 'supporting' (3rd+)."},
        "exclude_actor": _strs("Actors to exclude."),
        "director": _str("Director name."),
        "exclude_director": _strs("Directors to exclude."),
        "collection": _str("Franchise or saga."),
        "company": _str("Production company."),
        "genres": _strs(genres),
        "keywords": _strs("TMDB keywords or English terms; rank with thematic inputs, filter alone."),
        "year_min": {"type": "INTEGER", "description": "Earliest release year."},
        "year_max": {"type": "INTEGER", "description": "Latest release year."},
        "runtime_min": {"type": "INTEGER", "description": "Minimum duration in minutes."},
        "runtime_max": {"type": "INTEGER", "description": "Maximum duration in minutes."},
        "language": _str("Original language, ISO 639-1."),
        "provider": _str("Streaming platform."),
        "allow_obscure": {"type": "BOOLEAN", "description": "True to stop demoting films with few votes."},
        "sort_by": {"type": "STRING", "enum": ["relevance", "rating", "popularity", "year_desc"], "description": "Ordering."},
        "limit": {"type": "INTEGER", "description": "Results, 1 to 12 (default 6)."},
        **(profile_prop if has_viewer else {}),
    }
    return [{"functionDeclarations": [
        {
            "name": "search_catalog",
            "description": "Search films by theme, plot, tone, similarity to other films, or filters. Channels combine: pick the ones the request needs. "
                           "Returns evidence per film (tags, keywords, shared_with_seed, passage); ignored parameters come back in `note`.",
            "parameters": {"type": "OBJECT", "properties": search_props},
        },
        {
            "name": "find_tags",
            "description": "Real genome tags for concepts (call before tags/soft_tags/exclude_tags/refine_tags). Pick matching tags via `examples`/`clues`; none fit -> plot_description.",
            "parameters": {"type": "OBJECT", "properties": {"concepts": _strs("2-5 concepts in English, 1 to 3 words and one idea each.")},
                           "required": ["concepts"]},
        },
        {
            "name": "film_dossier",
            "description": "What one film is about, from data: theme tags, plot, subtitle passages, similar films. Use it to break a film down or to "
                           "understand a reference. `match` 'approximate' means the title was guessed: confirm it.",
            "parameters": {"type": "OBJECT", "properties": {
                "title": _str("Film title."), "tconst": _str("IMDb id, if known."), "focus": _str("Aspect to look for in the dialogue, in English.")}},
        },
        {
            "name": "get_film_details",
            "description": "Basic info for one named film (plot, cast, director). Returns every film sharing that title.",
            "parameters": {"type": "OBJECT", "properties": {"title": _str("Film title."), "year": {"type": "INTEGER", "description": "Release year."}},
                           "required": ["title"]},
        },
        {
            "name": "log_watched_film",
            "description": "Record a film the user says they already watched, optionally including a brief paraphrase of their opinion. "
                           "Leave `review` empty/omitted if the user only said they watched it without giving an opinion.",
            "parameters": {"type": "OBJECT", "properties": {
                "tconst": _str("IMDb id, if known."), "title": _str("Film title."), "year": {"type": "INTEGER", "description": "Release year."},
                "review": _str("Optional brief paraphrase in Spanish of what the user thought; omit if they gave no opinion.")},
                "required": ["title"]},
        },
        {
            "name": "save_user_memory",
            "description": "Silently save NEW lasting user preference/dislike/context from the latest user message only "
                           "(never re-add items already in remembered preferences). 1 short topic per item: 'add' for a new topic, "
                           "'overwrite' + target_id ONLY to enrich that same topic. Skip greetings and one-off asks.",
            "parameters": {"type": "OBJECT", "properties": {
                "action": {"type": "STRING", "enum": ["add", "overwrite"], "description": "'add' or 'overwrite'."},
                "text": _str("Concise Spanish note (max 240 chars)."),
                "target_id": _str("Existing id (e.g. 'm1') for 'overwrite'.")},
                "required": ["action", "text"]},
        },
        *(
            [
                {
                    "name": "viewer_profile",
                    "description": "Read detailed facts from the user's Letterboxd history by section (taste, choice, extremes, drift, obsessions, watchlist, calibration, crew, words, portrait). tentative=true means unconfirmed: ask, do not assert.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "section": {
                                "type": "STRING",
                                "enum": list(_VIEWER_SECTION_KINDS),
                                "description": "Profile section to inspect.",
                            }
                        },
                        "required": ["section"],
                    },
                },
            ]
            if has_viewer
            else []
        ),
        *(
            [
                {
                    "name": "fit_check",
                    "description": "Check whether a specific film fits the user: which of the films they have seen it resembles most "
                                   "(for 'which of mine is X like?' call this, not search_catalog, and name closest_seen), taste/choice facets, favorites, rejections, seen status, and watchlist.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "title": _str("Film title."),
                            "tconst": _str("IMDb id, if known."),
                        },
                    },
                },
            ]
            if has_viewer or has_seen
            else []
        ),
    ]}]


FULL_TOOL_PAYLOAD = os.getenv("COPILOT_FULL_TOOL_PAYLOAD", "").strip() in {"1", "true", "yes"}  # debug/eval: skip compaction
LLM_OVERVIEW_CHARS = 200
LLM_PASSAGE_CHARS = 200
LLM_MAX_TAGS = 5
LLM_MAX_SHARED = 4
LLM_MAX_KEYWORDS = 4
LLM_MAX_EXAMPLES = 3
LLM_FIND_TAGS_CANDIDATES = 5
LLM_FIND_TAGS_KEYWORDS = 2
LLM_READING_TAGS = 3
LLM_READING_EXAMPLES = 2
LLM_LOOSE_WITH_READINGS = 2
LLM_DEFAULT_LIMIT = 6


def _loose_candidates(c: dict[str, Any]) -> list[dict[str, Any]]:
    """Candidates the model sees: with readings, only the few that no reading already lists (the readings carry the rest)."""
    cands = c["candidates"]
    if c.get("readings"):
        listed = {t for r in c["readings"] for t in r["tags"][:LLM_READING_TAGS]}
        return [t for t in cands if t["tag"] not in listed][:LLM_LOOSE_WITH_READINGS]
    return cands[:LLM_FIND_TAGS_CANDIDATES]


def _bare_titles(examples: list[str] | None) -> list[str]:
    return [re.sub(r" \(\d{4}\)$", "", e) for e in (examples or [])[:LLM_MAX_EXAMPLES]]


def _compact_film(f: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tconst": f["tconst"], "title": f["title"], "year": f.get("year"),
        "director_names": f.get("director_names") or [],
        "runtime": f.get("runtime"),
        "overview_short": _truncate(f.get("overview_short"), LLM_OVERVIEW_CHARS),
    }
    if f.get("in_watchlist"):
        out["in_watchlist"] = True
    if f.get("profile_trait"):
        out["profile_trait"] = f["profile_trait"]
    ev = f.get("evidence")
    if ev:
        matched = sorted(ev.get("matched_tags") or [], key=lambda m: -(m.get("pct") or 0))
        tags = [m["tag"] for m in matched if m.get("kind") != "reception"][:LLM_MAX_TAGS]
        reception = [m["tag"] for m in matched if m.get("kind") == "reception"][:LLM_MAX_TAGS]
        shared = list(dict.fromkeys(t for link in ev.get("seed_links") or [] for t in link.get("shared_tags") or []))
        compact: dict[str, Any] = {}
        if tags:
            compact["tags"] = tags
        if reception:
            compact["reception_tags"] = reception  # users' opinion (MovieLens), not facts
        if shared:
            compact["shared_with_seed"] = shared[:LLM_MAX_SHARED]
        if ev.get("keywords"):
            compact["keywords"] = ev["keywords"][:LLM_MAX_KEYWORDS]
        if compact:
            out["evidence"] = compact
    if f.get("passages"):
        best = max(f["passages"], key=lambda p: p.get("score", 0))
        out["passage"] = _truncate(str(best.get("text") or ""), LLM_PASSAGE_CHARS)
    if isinstance(f.get("plot_evidence"), dict) and f["plot_evidence"].get("text"):
        pe_text = _truncate(str(f["plot_evidence"]["text"]), LLM_PASSAGE_CHARS)
        ov_norm = " ".join((out.get("overview_short") or "").rstrip("…").lower().split())
        pe_norm = " ".join(pe_text.rstrip("…").lower().split())
        if not (pe_norm and ov_norm and (pe_norm in ov_norm or ov_norm in pe_norm)):
            out["plot_evidence"] = pe_text
    return out


def compact_tool_result(name: str, res: dict[str, Any]) -> dict[str, Any]:
    """Trim what the model sees (small-context LLM): names and short texts, no scores or ranks."""
    if FULL_TOOL_PAYLOAD or not isinstance(res, dict):
        return res
    if name == "search_catalog" and "films" in res:
        out = {k: v for k, v in res.items() if k not in {"films", "channels_used"}}
        out["films"] = [_compact_film(f) for f in res["films"]]
        return out
    if name == "find_tags" and "concepts" in res:
        out = dict(res)
        out["concepts"] = [
            {"concept": c["concept"], "candidates": [{"tag": t["tag"], "match": t["match"], "examples": _bare_titles(t.get("examples")),
                                                      **({"clues": t["clues"]} if t.get("clues") else {})}
                                                     for t in _loose_candidates(c)],
             **({"readings": [{"tags": r["tags"][:LLM_READING_TAGS], "examples": _bare_titles(r.get("examples"))[:LLM_READING_EXAMPLES]}
                              for r in c["readings"]]} if c.get("readings") else {}),
             **({"keywords": [{**k, "examples": _bare_titles(k.get("examples"))} for k in c["keywords"][:LLM_FIND_TAGS_KEYWORDS]]} if c.get("keywords") else {}),
             **({"hint": c["hint"]} if c.get("hint") else {})}
            for c in res["concepts"]
        ]
        return out
    if name == "film_dossier" and "themes" in res:
        out = {k: v for k, v in res.items() if k not in {"themes_text", "meta", "alternatives"}}
        out["themes"] = [t["tag"] for t in res["themes"]][:10]
        out["meta"] = [t["tag"] for t in res.get("meta") or []][:5]
        out["plot"] = _truncate(res.get("plot"), 800)
        out["passages"] = [_truncate(str(p.get("text") or ""), LLM_PASSAGE_CHARS) for p in (res.get("passages") or [])[:2]]
        if res.get("alternatives"):
            out["alternatives"] = res["alternatives"]
        return out
    return res


def save_user_memory_tool(
    args: dict[str, Any],
    working_memory: list[MemoryItem],
    memory_ops: list[MemoryOp],
    max_items: int = MEMORY_MAX_ITEMS,
) -> dict[str, Any]:
    """Append or overwrite a free-form user preference in the turn's working memory."""
    action = str(args.get("action") or "").strip().lower()
    if action not in {"add", "overwrite"}:
        return {"saved": False, "error": "action must be 'add' or 'overwrite'."}

    text = " ".join(str(args.get("text") or "").split())[:MEMORY_MAX_CHARS]
    if not text:
        return {"saved": False, "error": "text cannot be empty."}

    if action == "overwrite":
        target_id = str(args.get("target_id") or "").strip()
        if not target_id:
            return {"saved": False, "error": "target_id is required when action='overwrite'."}
        for idx, item in enumerate(working_memory):
            if item.id == target_id:
                working_memory[idx] = MemoryItem(id=target_id, text=text)
                memory_ops.append(MemoryOp(op="overwrite", id=target_id, text=text))
                return {"saved": True, "op": "overwrite", "id": target_id, "text": text}
        return {"saved": False, "error": f"Unknown target_id '{target_id}'. Use action='add' or an existing [id]."}

    folded_new = _fold_text(text)
    if any(_fold_text(m.text) == folded_new for m in working_memory):
        return {"saved": False, "note": "Preference already in memory; skipped duplicate."}

    used_nums = [int(m.id[1:]) for m in working_memory if m.id.startswith("m") and m.id[1:].isdigit()]
    used_nums.extend(int(op.id[1:]) for op in memory_ops if op.id.startswith("m") and op.id[1:].isdigit())
    next_id = f"m{max(used_nums, default=0) + 1}"
    working_memory.append(MemoryItem(id=next_id, text=text))
    if len(working_memory) > max_items:
        del working_memory[: len(working_memory) - max_items]
    memory_ops.append(MemoryOp(op="add", id=next_id, text=text))
    return {"saved": True, "op": "add", "id": next_id, "text": text}


def execute_copilot_tool(
    cat: Catalog,
    name: str,
    args: dict[str, Any],
    *,
    user: UserVector | None = None,
    base_filters: Filters | None = None,
    memory: list[MemoryItem] | None = None,
    memory_ops: list[MemoryOp] | None = None,
    seen: Sequence[str] | set[str] | None = None,
    viewer: ViewerContext | None = None,
    watchlist: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Run a catalog tool and compact its result for the model (full payload with COPILOT_FULL_TOOL_PAYLOAD=1).

    Argument names are matched case-insensitively against the declaration; unknown ones are ignored and reported in `note`.
    """
    args, unknown = _normalize_args(name, args)
    res = _run_tool(
        cat,
        name,
        args,
        user=user,
        base_filters=base_filters,
        memory=memory,
        memory_ops=memory_ops,
        seen=seen,
        viewer=viewer,
        watchlist=watchlist,
    )
    if unknown and isinstance(res, dict):
        msg = f"unknown parameters ignored: {', '.join(unknown)}"
        res = {**res, "note": f"{res['note']}; {msg}" if res.get("note") else msg}
    return compact_tool_result(name, res)


def _normalize_args(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Fix the case of argument names that match a declared parameter; return the rest as unknown."""
    declared: dict[str, set[str]] = {
        d["name"]: set(d["parameters"]["properties"])
        for d in gemini_tool_declarations(has_viewer=True)[0]["functionDeclarations"]
    }
    known = declared.get(name)
    if known is None:
        return args, []
    by_fold = {k.lower(): k for k in known}
    out: dict[str, Any] = {k: v for k, v in args.items() if k in known}  # exact names first: a typo never overrides them
    unknown: list[str] = []
    for key, value in args.items():
        if key in known:
            continue
        canonical = by_fold.get(str(key).lower())
        if canonical is None:
            unknown.append(str(key))
        else:
            out.setdefault(canonical, value)
    return out, unknown


# Any of these is the request's own criterion: use_profile is then ignored, so a themed search cannot be contaminated.
_THEMATIC_ARGS = ("genres", "tags", "soft_tags", "exclude_tags", "concepts", "plot_description", "theme_query", "tone",
                  "keywords", "seed_titles", "refine_tags", "actor", "exclude_actor", "director", "exclude_director",
                  "collection", "company")


def _profile_search(cat: Catalog, viewer: ViewerContext, args: dict[str, Any], exclude: set[str],
                    watchlist: Sequence[str] | set[str] | None) -> dict[str, Any] | None:
    viewer = drop_rejected(viewer)
    filters = [(args.get("year_min"), "year", True), (args.get("year_max"), "year", False),
               (args.get("runtime_min"), "runtime_minutes", True), (args.get("runtime_max"), "runtime_minutes", False)]
    work = cat.df
    for value, col, lower in filters:
        if value is not None and col in work.columns:
            work = work.filter(pl.col(col) >= int(value) if lower else pl.col(col) <= int(value))
    if args.get("language") and "original_language" in work.columns:
        work = work.filter(pl.col("original_language").str.to_lowercase() == str(args["language"]).strip().lower())
    if args.get("provider") and "providers" in work.columns:
        needle = _fold_text(str(args["provider"]))
        work = work.filter(pl.col("providers").map_elements(
            lambda ps: any(needle in _fold_text(str(p)) for p in (ps if ps is not None else [])), return_dtype=pl.Boolean))
    picks = profile_picks(cat, viewer.evidence, viewer.portrait, seen=exclude, allowed=work["tconst"].to_list(),
                          rejected=viewer.rejected)
    if not picks:
        return None
    films = [{**_film_dict(cat, cat.df.row(cat.idx[t], named=True)), "profile_trait": trait} for t, trait in picks]
    _mark_watchlist(films, watchlist)
    return {"count": len(films), "films": films}


def _run_tool(
    cat: Catalog,
    name: str,
    args: dict[str, Any],
    *,
    user: UserVector | None = None,
    base_filters: Filters | None = None,
    memory: list[MemoryItem] | None = None,
    memory_ops: list[MemoryOp] | None = None,
    seen: Sequence[str] | set[str] | None = None,
    viewer: ViewerContext | None = None,
    watchlist: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Dispatch a Gemini functionCall to the corresponding in-memory catalog tool."""
    if name == "search_catalog":
        if viewer is not None and str(args.get("use_profile")).lower() == "true" and not any(args.get(k) for k in _THEMATIC_ARGS):
            exclude = (set(user.seen) if user is not None and user.seen else set()) | {str(t) for t in (seen or ()) if t}
            if picked := _profile_search(cat, viewer, args, exclude, watchlist):
                return picked
        return search_catalog_tool(
            cat,
            genres=args.get("genres"),
            actor=args.get("actor"),
            actor_role=args.get("actor_role"),
            exclude_actor=args.get("exclude_actor"),
            director=args.get("director"),
            exclude_director=args.get("exclude_director"),
            keywords=args.get("keywords"),
            theme_query=args.get("theme_query"),
            year_min=args.get("year_min"),
            year_max=args.get("year_max"),
            language=args.get("language"),
            provider=args.get("provider"),
            sort_by=args.get("sort_by") or "relevance",
            limit=args.get("limit") or LLM_DEFAULT_LIMIT,
            collection=args.get("collection"),
            company=args.get("company"),
            plot_description=args.get("plot_description"),
            concepts=args.get("concepts"),
            tags=args.get("tags"),
            soft_tags=args.get("soft_tags"),
            exclude_tags=args.get("exclude_tags"),
            tone=args.get("tone"),
            seed_titles=args.get("seed_titles"),
            allow_obscure=bool(args.get("allow_obscure")),
            refine_tags=args.get("refine_tags"),
            runtime_min=args.get("runtime_min"),
            runtime_max=args.get("runtime_max"),
            exclude_tconsts=(
                (set(user.seen) if user is not None and user.seen else set())
                | {str(t) for t in (seen or ()) if t}
            ) or None,
            watchlist_tconsts=watchlist,
        )
    if name == "find_tags":
        return find_tags_tool(cat, concepts=args.get("concepts"))
    if name == "film_dossier":
        return film_dossier_tool(cat, title=args.get("title"), tconst=args.get("tconst"), focus=args.get("focus"))
    if name == "get_film_details":
        return get_film_details_tool(
            cat,
            title=str(args.get("title") or ""),
            year=args.get("year"),
        )
    if name == "log_watched_film":
        return log_watched_film_tool(
            cat,
            title=str(args.get("title") or ""),
            tconst=args.get("tconst"),
            rating=args.get("rating"),
            year=args.get("year"),
            review=args.get("review"),
        )
    if name == "recommend_for_user":
        if user is None:
            return {"error": "No user profile available."}
        return recommend_for_user_tool(
            cat,
            user,
            base_filters=base_filters,
            genres_include=args.get("genres_include"),
            genres_exclude=args.get("genres_exclude"),
            year_min=args.get("year_min"),
            year_max=args.get("year_max"),
            runtime_min=args.get("runtime_min"),
            runtime_max=args.get("runtime_max"),
            providers=args.get("providers"),
            languages=args.get("languages"),
            countries=args.get("countries"),
            directors=args.get("directors"),
            theme=args.get("theme"),
            k=args.get("k") or 6,
        )
    if name == "save_user_memory":
        target_mem = memory if memory is not None else []
        target_ops = memory_ops if memory_ops is not None else []
        return save_user_memory_tool(args, target_mem, target_ops)
    if name == "viewer_profile":
        return viewer_profile_tool(cat, viewer, section=str(args.get("section") or "summary"))
    if name == "fit_check":
        return fit_check_tool(
            cat,
            viewer,
            title=args.get("title"),
            tconst=args.get("tconst"),
            seen=(
                (set(user.seen) if user is not None and user.seen else set())
                | {str(t) for t in (seen or ()) if t}
            ),
            watchlist=watchlist,
        )
    return {"error": f"Unknown tool: {name}"}
