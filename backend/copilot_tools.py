"""In-memory catalog tools for the conversational copilot agent."""

from __future__ import annotations

import logging
import threading
import unicodedata
from datetime import datetime, timezone
from typing import Any

import numpy as np
import polars as pl

from contracts.schemas import Filters, Lanes, RecommendationCard, UserVector
from ml.engine.catalog import Catalog
from ml.engine.copilot_session import normalize_title, resolve_titles, search_titles
from ml.engine.film_extras import load_extras, load_plots
from ml.engine.text_encoder_onnx import encode_texts
from ml.engine.reranker_explainer import rank_candidates
from ml.engine.subs_passages import top_passages
from ml.engine.thematic import (
    ThematicIndex,
    audience_neighbors,
    build_thematic_index,
    film_signature,
    find_tags,
    is_person_tag,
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
PASSAGE_FILMS = 3  # only the first films of a result get subtitle passages (each costs an encode)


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


def tool_status_message(tool_name: str, args: dict[str, Any]) -> str:
    """Return the user-facing status cue while a tool is running."""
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
        return "Armando el dossier de la película..."
    if tool_name == "recommend_for_user":
        return "Recalculando recomendaciones según tu perfil..."
    if tool_name == "log_watched_film":
        title = str(args.get("title") or "").strip()
        if title:
            return f"Guardando '{title}' en tu perfil..."
        return "Guardando película en tu perfil..."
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


def hyde_soft_search(
    cat: Catalog,
    *,
    hyde_text: str,
    soft_genres: list[str] | None = None,
    soft_year_min: int | None = None,
    soft_year_max: int | None = None,
    soft_language: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Retrieve top films via hybrid HyDE similarity using soft metadata bonuses instead of hard filters."""
    df = cat.df
    q = (hyde_text or "").strip()
    if df.is_empty() or not q:
        return []

    base_rel = _hybrid_theme_scores(cat, q)
    bonus = np.zeros(df.height, dtype=np.float32)

    wanted_genres = {_fold_text(g) for g in (soft_genres or []) if g and g.strip()}
    if wanted_genres and "genres" in df.columns:
        genre_hits = df["genres"].map_elements(
            lambda gs: bool(wanted_genres & {_fold_text(str(x)) for x in (gs if gs is not None else [])}),
            return_dtype=pl.Boolean,
        ).to_numpy()
        bonus += genre_hits.astype(np.float32) * 0.12

    if soft_language and soft_language.strip() and "original_language" in df.columns:
        lang_clean = soft_language.strip().lower()
        lang_hits = (df["original_language"].str.to_lowercase() == lang_clean).fill_null(False).to_numpy()
        bonus += lang_hits.astype(np.float32) * 0.08

    if (soft_year_min is not None or soft_year_max is not None) and "year" in df.columns:
        years = df["year"].to_numpy()
        valid = np.ones(df.height, dtype=bool)
        if soft_year_min is not None:
            valid &= years >= int(soft_year_min)
        if soft_year_max is not None:
            valid &= years <= int(soft_year_max)
        bonus += valid.astype(np.float32) * 0.08

    votes = np.log1p(np.maximum(0, df["num_votes"].to_numpy().astype(np.float32)))
    ratings = df["average_rating"].fill_null(0.0).to_numpy().astype(np.float32)
    combined = base_rel + bonus + votes * 0.02 + ratings * 0.015

    capped = max(1, min(12, int(limit or 8)))
    top_idx = np.argsort(-combined)[:capped]
    top = df[top_idx.tolist()]
    films: list[dict[str, Any]] = []
    for row in top.iter_rows(named=True):
        tc = str(row["tconst"])
        cast_list, _ = _row_cast(cat, tc, limit=5)
        films.append(
            {
                "tconst": tc,
                "title": row["title"],
                "year": int(row["year"]) if row["year"] is not None else None,
                "genres": list(row.get("genres") or []),
                "director_names": list(row.get("director_names") or []),
                "top_cast": cast_list,
                "average_rating": round(float(row["average_rating"]), 1)
                if row.get("average_rating") is not None
                else None,
                "original_language": row.get("original_language"),
                "overview_short": _truncate(row.get("overview"), 190),
            }
        )
    return films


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
    cat: Catalog, ix: ThematicIndex, res: dict[str, Any], *, plot: str | None, requested_tags: list[str]
) -> list[dict[str, Any]]:
    films = []
    for rank, r in enumerate(res["results"]):
        i = cat.idx[r["tconst"]]
        film = _film_dict(cat, cat.df.row(i, named=True))
        ev = dict(r["evidence"])
        ev["matched_tags"] = [
            {**m, "kind": (tag_info(ix, m["tag"]) or {}).get("kind", "theme")} for m in ev["matched_tags"]
        ]
        film["evidence"] = ev
        film["channel_ranks"] = r["channel_ranks"]
        if rank < PASSAGE_FILMS:
            tag_qs = [f"a story about {t}" for t in ([m["tag"] for m in ev["matched_tags"]] or requested_tags)]
            film["passages"] = _passages(r["tconst"], ([plot] if plot else []) + tag_qs)
        else:
            film["passages"] = []
        films.append(film)
    return films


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


def _neighbor(cat: Catalog, i: int) -> dict[str, Any]:
    row = cat.df.row(i, named=True)
    return {"tconst": str(row["tconst"]), "title": row["title"], "year": int(row["year"]) if row["year"] is not None else None}


def film_dossier_tool(
    cat: Catalog, *, title: str | None = None, tconst: str | None = None, focus: str | None = None
) -> dict[str, Any]:
    """What a film is about, from real data: genome signature, plot, subtitle passages, thematic and audience neighbours."""
    alternatives: list[dict[str, Any]] = []
    if tconst and tconst in cat.idx:
        tc = tconst
    else:
        found = get_film_details_tool(cat, title=title or "")["films"] if (title or "").strip() else []
        if not found:
            return {"error": f"film not found: {title or tconst}"}
        tc = found[0]["tconst"]  # sorted by votes: the best-known film with that title
        alternatives = [_neighbor(cat, cat.idx[f["tconst"]]) for f in found[1:4]]
    i = cat.idx[tc]
    row = cat.df.row(i, named=True)
    ix = _thematic_index(cat)
    signature: list[dict[str, Any]] = []
    themes: list[dict[str, Any]] = []
    audience: list[dict[str, Any]] = []
    if ix is not None:
        sig = [s for s in film_signature(cat, ix, tc, k=DOSSIER_SIGNATURE_K * 2) if not is_person_tag(cat, s["tag"])]
        signature = [{"tag": s["tag"], "pct": s["pct"]} for s in sig[:DOSSIER_SIGNATURE_K]]
        if signature:  # imputed films have no real signature, so no thematic neighbours either
            res = thematic_search(cat, ix, tags=[s["tag"] for s in signature[:8]], limit=DOSSIER_NEIGHBORS + 1)
            themes = [_neighbor(cat, cat.idx[r["tconst"]]) for r in res["results"] if r["tconst"] != tc][:DOSSIER_NEIGHBORS]
        audience = [_neighbor(cat, j) for j in audience_neighbors(ix, i, DOSSIER_NEIGHBORS)]
    extra = _plots(cat).get(tc) or {}
    plot = str(extra.get("plot") or row.get("overview") or "")[:DOSSIER_PLOT_CHARS]
    focus = (focus or "").strip()
    queries = [focus] if focus else [f"a story about {s['tag']}" for s in signature[:3]]
    return {
        "film": {"tconst": tc, "title": row["title"], "year": int(row["year"]) if row["year"] is not None else None,
                 "director_names": list(row.get("director_names") or []), "genres": list(row.get("genres") or [])},
        "signature": signature,
        "plot": plot,
        "themes_text": extra.get("themes_text"),
        "passages": _passages(tc, queries),
        "neighbors": {"themes": themes, "audience": audience},
        "alternatives": alternatives,
    }


def search_catalog_tool(
    cat: Catalog,
    *,
    genres: list[str] | None = None,
    actor: str | None = None,
    director: str | None = None,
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
    tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
    tone: str | None = None,
    seed_titles: list[str] | None = None,
    allow_obscure: bool = False,
    refine_tags: list[str] | None = None,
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

    if year_min is not None:
        work = work.filter(pl.col("year") >= int(year_min))
    if year_max is not None:
        work = work.filter(pl.col("year") <= int(year_max))
    if language:
        lang_clean = language.strip().lower()
        work = work.filter(pl.col("original_language").str.to_lowercase() == lang_clean)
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
    if keywords:
        kw_needles = [_fold_text(k) for k in keywords if k and k.strip()]
        if kw_needles:
            work = work.filter(
                pl.struct(["tmdb_keywords", "overview", "title"]).map_elements(
                    lambda s: all(
                        any(n in _fold_text(str(k)) for k in (s["tmdb_keywords"] or []))
                        or n in _fold_text(str(s["overview"] or ""))
                        or n in _fold_text(str(s["title"] or ""))
                        for n in kw_needles
                    ),
                    return_dtype=pl.Boolean,
                )
            )
    if actor and actor.strip():
        actor_needle = _fold_text(actor)
        cast_map = cat.cast_by_tconst
        if cast_map:
            matching_tconsts = [
                tc
                for tc, (names, _) in cast_map.items()
                if any(actor_needle in _fold_text(n) for n in names)
            ]
            work = work.filter(pl.col("tconst").is_in(matching_tconsts))
        else:
            return {"count": 0, "films": [], "note": "No cast index loaded."}

    if (collection and collection.strip()) or (company and company.strip()):
        extra_ids = _extras_tconsts(cat, collection=collection, company=company)
        if not extra_ids:
            return {"count": 0, "films": [], "note": "No film matches that collection/company (or film_extras is missing)."}
        work = work.filter(pl.col("tconst").is_in(extra_ids))

    if work.is_empty():
        return {"count": 0, "films": []}

    # Score / sort in RAM.
    row_indices = work["_row_idx"].to_numpy()

    tone = (tone or "").strip() or None
    seeds = resolve_titles([t for t in (seed_titles or []) if t and t.strip()], cat)
    extra: dict[str, Any] = {}
    if seed_titles and not seeds:
        extra["unresolved_seeds"] = list(seed_titles)
    thematic_asked = bool(plot or tags or exclude_tags or tone or seeds or refine_tags)
    if thematic_asked and sort_by != "relevance":
        extra["note"] = f"thematic params ignored: sort_by={sort_by} (use relevance)"
    if thematic_asked and sort_by == "relevance":
        ix = _thematic_index(cat)
        if ix is None:
            extra["note"] = "thematic params ignored: index unavailable"
        else:
            if (seeds or tags) and (refine_tags or tone):  # "like X but more Y": themes of X first, modifiers inside
                res = two_stage_search(
                    cat, ix, seed_tconsts=seeds, base_tags=tags, refine_tags=refine_tags, tone_text=tone, plot_text=plot,
                    exclude_tags=exclude_tags, candidates=row_indices, limit=capped_limit,
                )
                if res.get("base_tags"):
                    extra["base_tags"] = res["base_tags"]
            else:
                res = thematic_search(
                    cat, ix, candidates=row_indices, plot_text=plot, tags=([*(tags or []), *(refine_tags or [])] or None),
                    exclude_tags=exclude_tags, tone_text=tone, seed_tconsts=seeds, allow_obscure=allow_obscure, limit=capped_limit,
                )
            if res["unknown_tags"]:
                extra["unknown_tags"] = res["unknown_tags"]
            if res["results"]:
                films = _thematic_films(cat, ix, res, plot=plot, requested_tags=[*(tags or []), *(refine_tags or [])])
                return {"count": len(films), "channels_used": res["channels_used"], "films": films, **extra}
            extra["note"] = "thematic search matched nothing: results are in metadata order"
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

    return {"count": len(films), "films": films, **extra}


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
    rating: Any,
    tconst: str | None = None,
    year: int | None = None,
    review: str | None = None,
) -> dict[str, Any]:
    """Resolve a watched film in the catalog and return its 0..5 star log & review."""
    parsed_rating = _clamp_star_rating(rating)
    if parsed_rating is None:
        return {"error": "Falta una calificación numérica válida entre 0 y 5 estrellas."}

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


def gemini_tool_declarations(
    available_genres: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build Gemini functionDeclarations for the catalog tools (recommend_for_user is no longer offered to the agent)."""
    genre_hint = (
        f" Géneros válidos en el catálogo: {', '.join(available_genres)}."
        if available_genres
        else " Ejemplos: Action, Adventure, Animation, Comedy, Crime, Documentary, Drama, Fantasy, Horror, Mystery, Romance, Sci-Fi, Thriller."
    )
    declarations: list[dict[str, Any]] = [
                {
                    "name": "search_catalog",
                    "description": (
                        "Busca películas en el catálogo en memoria usando convenciones reales "
                        "(género, actor, director, temática, año, idioma o plataforma). "
                        "Usala cuando el usuario pide recomendaciones o buscar películas según lo que "
                        "acaba de pedir, especialmente para traer opciones que el motor de recomendación "
                        "general podría pasar por alto."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "genres": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "Lista de géneros en inglés." + genre_hint,
                            },
                            "actor": {
                                "type": "STRING",
                                "description": "Nombre del actor o actriz principal.",
                            },
                            "director": {
                                "type": "STRING",
                                "description": "Nombre del director o directora.",
                            },
                            "keywords": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "Palabras clave o motivos en inglés (ej. 'time travel', 'cyberpunk').",
                            },
                            "theme_query": {
                                "type": "STRING",
                                "description": "Alias of plot_description (kept for compatibility).",
                            },
                            "plot_description": {
                                "type": "STRING",
                                "description": "A rich, concrete synopsis of the film wanted (plot, setting, characters), written by you in English. Matched against plots, keywords and subtitle passages.",
                            },
                            "tags": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "MovieLens genome tag names (e.g. 'time loop', 'paranoia'). Unknown names come back in unknown_tags.",
                            },
                            "exclude_tags": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "MovieLens genome tag names to avoid.",
                            },
                            "tone": {
                                "type": "STRING",
                                "description": "Mood or tone wanted, in English (e.g. 'dark, violent', 'warm and melancholic'). Matched against critic reviews.",
                            },
                            "seed_titles": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "Films the user wants 'something like' (e.g. 'Enemy'). Excluded from results.",
                            },
                            "refine_tags": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "Modifiers for 'like X but more Y' (with seed_titles or tags): genome tags of the Y part. Results keep X's themes and are re-ranked by these and by tone.",
                            },
                            "collection": {
                                "type": "STRING",
                                "description": "Franchise or saga name filter (e.g. 'Star Wars').",
                            },
                            "company": {
                                "type": "STRING",
                                "description": "Production company filter (e.g. 'A24', 'Studio Ghibli').",
                            },
                            "allow_obscure": {
                                "type": "BOOLEAN",
                                "description": "True to stop demoting films with few votes (hidden gems).",
                            },
                            "year_min": {
                                "type": "INTEGER",
                                "description": "Año mínimo de estreno.",
                            },
                            "year_max": {
                                "type": "INTEGER",
                                "description": "Año máximo de estreno.",
                            },
                            "language": {
                                "type": "STRING",
                                "description": "Código ISO 639-1 del idioma original (ej. 'es', 'ja', 'ko', 'en', 'fr').",
                            },
                            "provider": {
                                "type": "STRING",
                                "description": "Plataforma de streaming (ej. 'Netflix', 'Max', 'Prime Video').",
                            },
                            "sort_by": {
                                "type": "STRING",
                                "enum": ["relevance", "rating", "popularity", "year_desc"],
                                "description": "Criterio de ordenamiento.",
                            },
                            "limit": {
                                "type": "INTEGER",
                                "description": "Cantidad máxima de resultados (entre 1 y 12).",
                            },
                        },
                    },
                },
                {
                    "name": "get_film_details",
                    "description": (
                        "Obtiene la información de una película en específico por su título. "
                        "Usala ÚNICAMENTE cuando tengas certeza de que el usuario está preguntando "
                        "por una película puntual (ej. de qué trata, quién actúa, quién la dirige). "
                        "Si hay más de una película con ese título, devuelve todas las coincidencias."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "title": {
                                "type": "STRING",
                                "description": "Título de la película buscada.",
                            },
                            "year": {
                                "type": "INTEGER",
                                "description": "Año de estreno si el usuario lo aclaró.",
                            },
                        },
                "required": ["title"],
            },
        },
        {
            "name": "log_watched_film",
            "description": (
                "Guarda o actualiza una película que el usuario ya vio en su perfil, con puntaje de 0 a 5 estrellas "
                "(admite medias estrellas como 3.5; si el usuario dio nota /10, convertila dividiendo por 2: ej. 1/10 = 0.5, 8/10 = 4) "
                "y una reseña opcional basada en su opinión. "
                "NO la llames si el usuario dio una opinión pero todavía no dijo cuántas estrellas ni nota /10 le pone."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "tconst": {
                        "type": "STRING",
                        "description": "ID de IMDb (ej. 'tt6320628') si ya lo obtuviste de una búsqueda previa.",
                    },
                    "title": {
                        "type": "STRING",
                        "description": "Título de la película vista.",
                    },
                    "year": {
                        "type": "INTEGER",
                        "description": "Año de estreno si el usuario lo mencionó.",
                    },
                    "rating": {
                        "type": "NUMBER",
                        "description": "Calificación de 0 a 5 estrellas (ej. 4, 4.5, 3, 0.5).",
                    },
                    "review": {
                        "type": "STRING",
                        "description": (
                            "Reseña breve redactada por vos sintetizando qué le pareció la película al usuario; "
                            "podés citar alguna frase del usuario entre comillas, pero no copies y pegues su mensaje tal cual."
                        ),
                    },
                },
                "required": ["title", "rating"],
            },
        },
    ]

    declarations.append(
        {
            "name": "find_tags",
            "description": (
                "Maps free-text concepts (e.g. 'doppelganger', 'loneliness in the city') to the real MovieLens Genome tags "
                "of the catalog. Call it BEFORE using `tags`, `refine_tags` or `exclude_tags` in search_catalog: those only "
                "accept exact tag names. Returns about 8 candidate tags per concept with n_real (films that really have the "
                "tag), kind ('reception' = users' opinion, not a fact) and reliable_on_imputed. The candidates are only "
                "suggestions: pick the ones that truly mean what the user wants, and if none fits, do not force one; "
                "describe the idea with plot_description or tone instead."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "concepts": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                        "description": "Up to 8 short concepts or themes in English.",
                    },
                },
                "required": ["concepts"],
            },
        }
    )
    declarations.append(
        {
            "name": "film_dossier",
            "description": (
                "Real data about ONE film to explain what it is really about or to break it down: its Genome tag signature "
                "(top 5% only), plot, subtitle passages, and similar films by theme and by audience. Use it for 'what is X "
                "really about', 'break down X', 'why does X feel like Y', or to understand a reference film before searching "
                "for similar ones. If the title is ambiguous it picks the best-known film and lists `alternatives`."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING", "description": "Film title (original or Spanish)."},
                    "tconst": {"type": "STRING", "description": "IMDb id, if you already have it (tt...)."},
                    "focus": {
                        "type": "STRING",
                        "description": "Optional aspect to look for in the dialogue, in English (e.g. 'what makes a human').",
                    },
                },
            },
        }
    )

    return [{"functionDeclarations": declarations}]


def execute_copilot_tool(
    cat: Catalog,
    name: str,
    args: dict[str, Any],
    *,
    user: UserVector | None = None,
    base_filters: Filters | None = None,
) -> dict[str, Any]:
    """Dispatch a Gemini functionCall to the corresponding in-memory catalog tool."""
    if name == "search_catalog":
        return search_catalog_tool(
            cat,
            genres=args.get("genres"),
            actor=args.get("actor"),
            director=args.get("director"),
            keywords=args.get("keywords"),
            theme_query=args.get("theme_query"),
            year_min=args.get("year_min"),
            year_max=args.get("year_max"),
            language=args.get("language"),
            provider=args.get("provider"),
            sort_by=args.get("sort_by") or "relevance",
            limit=args.get("limit") or 8,
            collection=args.get("collection"),
            company=args.get("company"),
            plot_description=args.get("plot_description"),
            tags=args.get("tags"),
            exclude_tags=args.get("exclude_tags"),
            tone=args.get("tone"),
            seed_titles=args.get("seed_titles"),
            allow_obscure=bool(args.get("allow_obscure")),
            refine_tags=args.get("refine_tags"),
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
    return {"error": f"Unknown tool: {name}"}
