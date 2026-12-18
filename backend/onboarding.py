"""Anti-cold-start onboarding candidate selection and deterministic topic consolidation."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import date
from dataclasses import dataclass

import numpy as np

from backend.models import ConsolidatedTopicResult, OnboardingCandidate, OnboardingCategory
from contracts.schemas import FilmCard, HistoryItem, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import Catalog, is_motif_keyword
from ml.engine.retrato_lanes import build_lanes

ONBOARDING_CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("Drama", "Drama", "Conflictos humanos, vínculos y peso emocional"),
    ("Thriller", "Thriller", "Tensión sostenida, suspenso y pulso nervioso"),
    ("Sci-Fi", "Ciencia ficción", "Futuros, tecnología y preguntas especulativas"),
    ("Comedy", "Comedia", "Ironía, humor físico, sátira o comedia dramática"),
    ("Crime", "Policial y crimen", "Robos, investigación, bajos fondos y dilemas morales"),
    ("Horror", "Terror", "Inquietud, lo sobrenatural y miedo psicológico"),
    ("Romance", "Romance", "Deseo, encuentros, rupturas y sensibilidad afectiva"),
    ("Mystery", "Misterio", "Enigmas, pistas ocultas y giros narrativos"),
    ("Action", "Acción", "Ritmo físico, persecuciones y puesta en escena kinética"),
    ("Animation", "Animación", "Mundos ilustrados, fantasía visual y cine animado"),
    ("Fantasy", "Fantasía", "Mitos, magia y universos fuera de lo realista"),
    ("Documentary", "Documental", "Miradas de no ficción, archivo y mundo real"),
)

CATEGORY_LABELS_ES: dict[str, str] = {
    key: label for key, label, _desc in ONBOARDING_CATEGORIES
}
CATEGORY_LABELS_ES.update(
    {
        "Adventure": "Aventura",
        "Biography": "Biografía",
        "Family": "Familiar",
        "Film-Noir": "Cine negro",
        "History": "Historia",
        "Music": "Música",
        "Musical": "Musical",
        "News": "Noticias",
        "Sport": "Deporte",
        "War": "Bélico",
        "Western": "Western",
    }
)

_EXTRA_CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "Adventure": "Viajes, búsquedas, expediciones y mundos por descubrir",
    "Biography": "Vidas reales, retratos íntimos y trayectorias históricas",
    "Family": "Relatos compartidos, calidez y aventuras para todo público",
    "Film-Noir": "Sombras urbanas, fatalismo y detectives en claroscuro",
    "History": "Épocas, reconstrucción histórica y memoria colectiva",
    "Music": "Músicos, escenas sonoras y pulso musical",
    "Musical": "Números cantados, coreografía y emoción escénica",
    "News": "Periodismo, crónica real y detrás de escena",
    "Sport": "Competencia, esfuerzo físico y épica deportiva",
    "War": "Frentes, supervivencia y heridas de la guerra",
    "Western": "Fronteras, duelos, desiertos y códigos de honor",
}

_TONAL_INVADER_GENRES = frozenset(
    {"Animation", "Comedy", "Musical", "Horror", "War", "Western", "Documentary", "Family"}
)


@dataclass(frozen=True)
class ConsolidatedTopicSpec:
    id: str
    title: str
    genres: list[str]
    keywords: list[str]
    anchor_titles: list[str]
    agent_prompt: str


def _normalize_categories(cat: Catalog, categories: list[str]) -> list[str]:
    valid_map: dict[str, str] = {}
    for key, _label, _desc in ONBOARDING_CATEGORIES:
        valid_map[key.lower()] = key
    if "genres" in cat.df.columns:
        for gs in cat.df["genres"].to_list():
            for g in gs or []:
                if isinstance(g, str) and g.strip():
                    valid_map.setdefault(g.strip().lower(), g.strip())

    normalized: list[str] = []
    seen: set[str] = set()
    for raw in categories:
        if not isinstance(raw, str):
            continue
        matched = valid_map.get(raw.strip().lower())
        if matched and matched not in seen:
            seen.add(matched)
            normalized.append(matched)
    return normalized


def list_onboarding_categories(cat: Catalog) -> list[OnboardingCategory]:
    """Return curated featured categories plus searchable extra genres present in the catalog."""
    counts: Counter[str] = Counter()
    if "genres" in cat.df.columns:
        for gs in cat.df["genres"].to_list():
            for g in gs or []:
                if isinstance(g, str) and g.strip():
                    counts[g.strip()] += 1

    out: list[OnboardingCategory] = []
    seen: set[str] = set()
    for key, label, desc in ONBOARDING_CATEGORIES:
        cnt = counts.get(key, 0)
        if cnt > 0:
            out.append(
                OnboardingCategory(
                    key=key, label=label, description=desc, count=cnt, featured=True
                )
            )
            seen.add(key)

    extra_keys = sorted(k for k, cnt in counts.items() if k not in seen and cnt > 0)
    for key in extra_keys:
        out.append(
            OnboardingCategory(
                key=key,
                label=_genre_label_es(key),
                description=_EXTRA_CATEGORY_DESCRIPTIONS.get(
                    key, "Exploración de género del catálogo"
                ),
                count=counts[key],
                featured=False,
            )
        )
    return out


def _catalog_row_snapshot(cat: Catalog) -> list[dict]:
    cached = getattr(cat, "_onboarding_rows", None)
    n = cat.df.height
    if cached is not None and len(cached) == n:
        return cached

    tconsts = cat.df["tconst"].to_list()
    titles = cat.df["title"].to_list()
    years = cat.df["year"].to_list()
    genres_col = cat.df["genres"].to_list() if "genres" in cat.df.columns else [[] for _ in range(n)]
    dirs_col = (
        cat.df["director_names"].to_list()
        if "director_names" in cat.df.columns
        else [[] for _ in range(n)]
    )
    votes_col = cat.df["num_votes"].to_list() if "num_votes" in cat.df.columns else [0] * n
    rating_col = (
        cat.df["average_rating"].to_list() if "average_rating" in cat.df.columns else [0.0] * n
    )
    posters = cat.df["poster_path"].to_list() if "poster_path" in cat.df.columns else [None] * n

    rows: list[dict] = []
    for i in range(n):
        votes = int(votes_col[i] or 0)
        rating = float(rating_col[i] or 0.0)
        dirs = [str(d) for d in (dirs_col[i] or []) if d]
        rows.append(
            {
                "row": i,
                "tconst": str(tconsts[i]),
                "title": str(titles[i]),
                "year": int(years[i] or 0),
                "genres": [str(g) for g in (genres_col[i] or []) if g],
                "genre_set": {str(g) for g in (genres_col[i] or []) if g},
                "primary_director": dirs[0] if dirs else None,
                "votes": votes,
                "rating": rating,
                "has_poster": bool(posters[i]),
                "iconic_score": math.log10(max(votes, 10)) * rating,
            }
        )
    cat._onboarding_rows = rows
    return rows


def _pick_diverse_row(
    pool: list[dict],
    cat: Catalog,
    chosen_rows: list[int],
    used_tconsts: set[str],
    used_directors: set[str],
    *,
    selected_set: set[str] | None = None,
    prefer_centroid: np.ndarray | None = None,
) -> dict | None:
    best_item: dict | None = None
    best_score = -1e9

    chosen_vecs = cat.M[chosen_rows] if chosen_rows else None
    max_iconic = max((item["iconic_score"] for item in pool), default=1.0) or 1.0

    for item in pool:
        if item["tconst"] in used_tconsts:
            continue
        director = item["primary_director"]
        if director and director in used_directors:
            continue

        vec = cat.M[item["row"]]
        iconic_norm = item["iconic_score"] / max_iconic
        poster_bonus = 0.25 if item["has_poster"] else 0.0

        if chosen_vecs is not None and len(chosen_vecs) > 0:
            dists = np.linalg.norm(chosen_vecs - vec, axis=1)
            min_dist = float(dists.min())
            div_norm = min(min_dist / 2.2, 1.5)
        else:
            div_norm = 0.0

        if selected_set:
            gset = item["genre_set"]
            overlap_ratio = len(gset & selected_set) / max(len(gset), 1)
            invader_count = len((gset - selected_set) & _TONAL_INVADER_GENRES)
        else:
            overlap_ratio = 0.0
            invader_count = 0

        centroid_bonus = 0.0
        if prefer_centroid is not None:
            centroid_bonus = min(float(np.linalg.norm(vec - prefer_centroid)) / 2.2, 1.4)

        if prefer_centroid is not None:
            score = 0.45 * iconic_norm + 0.35 * div_norm + 0.35 * centroid_bonus + poster_bonus
        else:
            score = (
                0.50 * iconic_norm
                + 0.30 * overlap_ratio
                + 0.22 * div_norm
                - 0.35 * invader_count
                + poster_bonus
            )
        if score > best_score:
            best_score = score
            best_item = item

    return best_item


def _filter_pool(
    rows: list[dict],
    exclude_set: set[str],
    *,
    min_votes: int,
    min_rating: float,
    require_poster: bool,
) -> list[dict]:
    return [
        item
        for item in rows
        if item["tconst"] not in exclude_set
        and item["votes"] >= min_votes
        and item["rating"] >= min_rating
        and (not require_poster or item["has_poster"])
    ]


def select_onboarding_candidates(
    cat: Catalog,
    categories: list[str],
    exclude_tconsts: list[str] | tuple[str, ...] = (),
    limit: int = 8,
) -> list[OnboardingCandidate]:
    """Select recognizable films across chosen categories plus contrasting out-of-category picks."""
    selected_cats = _normalize_categories(cat, categories)
    if len(selected_cats) < 3:
        raise ValueError("Elegí al menos 3 categorías válidas para armar las opciones.")

    rows = _catalog_row_snapshot(cat)
    exclude_set = {tc.strip() for tc in exclude_tconsts if isinstance(tc, str) and tc.strip()}
    is_full_catalog = cat.df.height > 500

    # Progressive pool relaxation ensures both full 36k artifacts and 300-row mocks succeed
    tiers = (
        (100_000 if is_full_catalog else 0, 7.0 if is_full_catalog else 0.0, is_full_catalog),
        (50_000 if is_full_catalog else 0, 6.6 if is_full_catalog else 0.0, is_full_catalog),
        (10_000 if is_full_catalog else 0, 6.2 if is_full_catalog else 0.0, is_full_catalog),
        (0, 0.0, False),
    )

    pool: list[dict] = []
    for min_votes, min_rating, req_poster in tiers:
        cand = _filter_pool(
            rows,
            exclude_set,
            min_votes=min_votes,
            min_rating=min_rating,
            require_poster=req_poster,
        )
        if len(cand) >= limit:
            pool = cand
            break
        if len(cand) > len(pool):
            pool = cand

    if not pool:
        return []

    contrast_target = 2 if limit <= 10 else 3
    in_cat_target = max(1, limit - contrast_target)
    selected_set = set(selected_cats)

    used_tconsts: set[str] = set()
    used_directors: set[str] = set()
    chosen_in_cat: list[tuple[dict, str]] = []
    chosen_rows: list[int] = []

    def _category_candidates(target_cat: str) -> list[dict]:
        raw = [item for item in pool if target_cat in item["genre_set"]]
        pure = [
            item
            for item in raw
            if len((item["genre_set"] - selected_set) & _TONAL_INVADER_GENRES) == 0
            and (
                len(item["genre_set"] & selected_set) / max(len(item["genre_set"]), 1) >= 0.5
                or (item["genres"] and item["genres"][0] == target_cat)
            )
        ]
        if len(pure) >= 4:
            return sorted(pure, key=lambda x: x["iconic_score"], reverse=True)[:120]
        no_invaders = [
            item
            for item in raw
            if len((item["genre_set"] - selected_set) & _TONAL_INVADER_GENRES) == 0
        ]
        if len(no_invaders) >= 3:
            return sorted(no_invaders, key=lambda x: x["iconic_score"], reverse=True)[:120]
        return sorted(raw, key=lambda x: x["iconic_score"], reverse=True)[:120]

    # Round-robin across selected categories to cover every chosen genre faithfully
    max_rounds = in_cat_target * 2
    for step in range(max_rounds):
        if len(chosen_in_cat) >= in_cat_target:
            break
        target_cat = selected_cats[step % len(selected_cats)]
        cat_pool_sorted = _category_candidates(target_cat)
        if not cat_pool_sorted:
            continue
        picked = _pick_diverse_row(
            cat_pool_sorted,
            cat,
            chosen_rows,
            used_tconsts,
            used_directors,
            selected_set=selected_set,
        )
        if picked is None:
            picked = _pick_diverse_row(
                cat_pool_sorted,
                cat,
                chosen_rows,
                used_tconsts,
                set(),
                selected_set=selected_set,
            )
        if picked is not None:
            used_tconsts.add(picked["tconst"])
            if picked["primary_director"]:
                used_directors.add(picked["primary_director"])
            chosen_rows.append(picked["row"])
            chosen_in_cat.append((picked, target_cat))

    # Fill any remaining in-category slots from the union of selected categories
    if len(chosen_in_cat) < in_cat_target:
        union_raw = [item for item in pool if item["genre_set"] & selected_set]
        union_pure = [
            item
            for item in union_raw
            if len((item["genre_set"] - selected_set) & _TONAL_INVADER_GENRES) == 0
        ]
        union_pool = sorted(
            union_pure if len(union_pure) >= in_cat_target else union_raw,
            key=lambda x: x["iconic_score"],
            reverse=True,
        )[:180]
        while len(chosen_in_cat) < in_cat_target:
            picked = _pick_diverse_row(
                union_pool,
                cat,
                chosen_rows,
                used_tconsts,
                used_directors,
                selected_set=selected_set,
            )
            if picked is None:
                picked = _pick_diverse_row(
                    union_pool,
                    cat,
                    chosen_rows,
                    used_tconsts,
                    set(),
                    selected_set=selected_set,
                )
            if picked is None:
                break
            used_tconsts.add(picked["tconst"])
            if picked["primary_director"]:
                used_directors.add(picked["primary_director"])
            chosen_rows.append(picked["row"])
            matched = next((g for g in selected_cats if g in picked["genre_set"]), selected_cats[0])
            chosen_in_cat.append((picked, matched))

    # Contrast picks: zero overlap with selected categories (fallback: at least one outside genre)
    in_cat_centroid = cat.M[chosen_rows].mean(axis=0) if chosen_rows else None
    strict_contrast_pool = [
        item for item in pool if item["tconst"] not in used_tconsts and not (item["genre_set"] & selected_set)
    ]
    if len(strict_contrast_pool) < contrast_target:
        # Relax vote threshold across the full catalog before relaxing zero-overlap
        strict_contrast_pool = [
            item
            for item in rows
            if item["tconst"] not in exclude_set
            and item["tconst"] not in used_tconsts
            and not (item["genre_set"] & selected_set)
        ]
    if len(strict_contrast_pool) < contrast_target:
        strict_contrast_pool = [
            item
            for item in pool
            if item["tconst"] not in used_tconsts and bool(item["genre_set"] - selected_set)
        ]

    strict_contrast_sorted = sorted(
        strict_contrast_pool, key=lambda x: x["iconic_score"], reverse=True
    )[:150]

    chosen_contrast: list[dict] = []
    for _ in range(contrast_target):
        picked = _pick_diverse_row(
            strict_contrast_sorted,
            cat,
            chosen_rows,
            used_tconsts,
            used_directors,
            prefer_centroid=in_cat_centroid,
        )
        if picked is None:
            picked = _pick_diverse_row(
                strict_contrast_sorted,
                cat,
                chosen_rows,
                used_tconsts,
                set(),
                prefer_centroid=in_cat_centroid,
            )
        if picked is None:
            break
        used_tconsts.add(picked["tconst"])
        if picked["primary_director"]:
            used_directors.add(picked["primary_director"])
        chosen_rows.append(picked["row"])
        chosen_contrast.append(picked)

    # Interleave contrast picks cleanly across the grid (roughly every 4th slot)
    in_cat_cards = [
        OnboardingCandidate(film=cat.card(item["tconst"]), kind="category", matched_category=matched_cat)
        for item, matched_cat in chosen_in_cat
    ]
    contrast_cards = [
        OnboardingCandidate(film=cat.card(item["tconst"]), kind="contrast", matched_category=None)
        for item in chosen_contrast
    ]

    merged: list[OnboardingCandidate] = []
    c_idx = 0
    for idx, card in enumerate(in_cat_cards):
        merged.append(card)
        if (idx + 1) % 3 == 0 and c_idx < len(contrast_cards):
            merged.append(contrast_cards[c_idx])
            c_idx += 1
    while c_idx < len(contrast_cards):
        merged.append(contrast_cards[c_idx])
        c_idx += 1

    return merged[:limit]


def _genre_label_es(genre: str) -> str:
    return CATEGORY_LABELS_ES.get(genre, genre)


def _format_topic_title(genres: list[str], keywords: list[str]) -> str:
    genre_text = " y ".join(_genre_label_es(g) for g in genres[:2]) if genres else "Exploración temática"
    if keywords:
        return f"{genre_text} · {', '.join(keywords[:2])}"
    return genre_text


def _build_topic_prompt(
    *,
    genres: list[str],
    keywords: list[str],
    anchor_titles: list[str],
    exclude_titles: list[str],
    is_contrast: bool = False,
) -> str:
    genres_es = ", ".join(_genre_label_es(g) for g in genres) or "varios géneros"
    genres_en = ", ".join(genres) or "general"
    kw_text = ", ".join(keywords) if keywords else "atmósfera y tono de las referencias"
    anchors_text = ", ".join(anchor_titles) if anchor_titles else "las referencias iniciales"
    exclude_text = ", ".join(exclude_titles)

    angle = (
        "Explorando un cruce de contraste que amplíe el horizonte del usuario sin perder coherencia."
        if is_contrast
        else "Consolidando una línea temática central del gusto inicial del usuario."
    )

    return (
        f"{angle} "
        f"Buscá 5 películas reales del catálogo para este tópico concreto:\n"
        f"- Géneros principales: {genres_es} (nombres de filtro en inglés: {genres_en})\n"
        f"- Etiquetas y motivos clave del catálogo: {kw_text}\n"
        f"- Películas ancla de referencia para este tópico: {anchors_text}\n"
        f"- No repitas ninguna de las películas ya elegidas por el usuario: {exclude_text}\n"
        f"Respondé en castellano rioplatense con 5 recomendaciones concretas y explicá en una línea por qué cada una encaja con este tópico usando datos verificables."
    )


def consolidate_onboarding_topics(
    cat: Catalog,
    categories: list[str],
    anchor_tconsts: list[str],
    contrast_tconsts: list[str] = (),
) -> list[ConsolidatedTopicSpec]:
    """Extract genres and tmdb_keywords from chosen anchors and consolidate 2-3 concrete topics."""
    selected_cats = _normalize_categories(cat, categories)
    if len(selected_cats) < 3:
        raise ValueError("Elegí al menos 3 categorías válidas.")

    valid_anchors: list[str] = []
    seen_anchors: set[str] = set()
    for raw_tc in anchor_tconsts:
        if not isinstance(raw_tc, str):
            continue
        tc = raw_tc.strip()
        if tc and tc in cat.idx and tc not in seen_anchors:
            seen_anchors.add(tc)
            valid_anchors.append(tc)

    if not valid_anchors:
        raise ValueError("Elegí al menos una película ancla válida del catálogo.")

    contrast_set = {
        tc.strip()
        for tc in contrast_tconsts
        if isinstance(tc, str) and tc.strip() in seen_anchors
    }

    has_kw_col = "tmdb_keywords" in cat.df.columns
    kw_idf = cat.keyword_idf
    selected_set = set(selected_cats)

    anchor_records: list[dict] = []
    all_titles: list[str] = []
    genre_scores: Counter[str] = Counter()
    genre_cooccur: dict[str, Counter[str]] = defaultdict(Counter)
    kw_freq: Counter[str] = Counter()
    kw_display: dict[str, str] = {}
    kw_by_genre: dict[str, Counter[str]] = defaultdict(Counter)

    for tc in valid_anchors:
        row_idx = cat.idx[tc]
        row = cat.df.row(row_idx, named=True)
        title = str(row["title"])
        year = int(row.get("year") or 0)
        label = f"{title} ({year})" if year else title
        all_titles.append(label)

        genres = [str(g) for g in (row.get("genres") or []) if isinstance(g, str) and g.strip()]
        raw_kws = row.get("tmdb_keywords") if has_kw_col else []
        motifs: list[str] = []
        seen_local_kw: set[str] = set()
        for kw in raw_kws or []:
            if not isinstance(kw, str):
                continue
            cleaned = kw.strip()
            low = cleaned.lower()
            if not low or low in seen_local_kw or not is_motif_keyword(low):
                continue
            seen_local_kw.add(low)
            motifs.append(low)
            kw_display.setdefault(low, cleaned.lower())

        is_contrast_anchor = tc in contrast_set or (bool(genres) and not (set(genres) & selected_set))

        for g in genres:
            weight = 1.8 if g in selected_set else 1.0
            genre_scores[g] += weight
            for other in genres:
                if other != g:
                    genre_cooccur[g][other] += 1.0
            for kw in motifs:
                kw_by_genre[g][kw] += 1.0

        for kw in motifs:
            kw_freq[kw] += 1

        anchor_records.append(
            {
                "tconst": tc,
                "label": label,
                "genres": genres,
                "genre_set": set(genres),
                "motifs": motifs,
                "is_contrast": is_contrast_anchor,
            }
        )

    def _kw_weight(kw: str, local_count: float) -> float:
        global_c = kw_freq[kw]
        repeat_bonus = 0.6 if global_c >= 2 else 0.0
        idf = kw_idf.get(kw, 1.8)
        return (local_count + repeat_bonus) * idf

    def _top_keywords_for_genres(
        target_genres: list[str],
        avoid: set[str],
        limit: int = 5,
        prefer_records: list[dict] | None = None,
    ) -> list[str]:
        scores: dict[str, float] = {}
        if prefer_records:
            local_counts: Counter[str] = Counter()
            for rec in prefer_records:
                for kw in rec["motifs"]:
                    local_counts[kw] += 1
            for kw, cnt in local_counts.items():
                scores[kw] = _kw_weight(kw, float(cnt))
        for g in target_genres:
            for kw, cnt in kw_by_genre.get(g, {}).items():
                scores[kw] = max(scores.get(kw, 0.0), _kw_weight(kw, float(cnt)))
        if not scores:
            for kw, cnt in kw_freq.items():
                scores[kw] = _kw_weight(kw, float(cnt))

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        fresh = [kw_display[kw] for kw, _s in ordered if kw not in avoid]
        if len(fresh) >= min(limit, 3):
            return fresh[:limit]
        combined = fresh + [
            kw_display[kw] for kw, _s in ordered if kw_display[kw] not in fresh
        ]
        return combined[:limit]

    def _anchors_for_genres(target_genres: list[str]) -> list[str]:
        tset = set(target_genres)
        matched = [rec["label"] for rec in anchor_records if rec["genre_set"] & tset]
        return (matched or all_titles)[:4]

    # Sort genres found in anchors, falling back to selected categories if needed
    ranked_genres = [g for g, _s in genre_scores.most_common()]
    for g in selected_cats:
        if g not in ranked_genres:
            ranked_genres.append(g)

    topics: list[ConsolidatedTopicSpec] = []
    used_keywords: set[str] = set()

    # Topic 1: Core dominant genre + strongest co-occurring genre + representative motifs
    g1 = ranked_genres[0]
    co1 = [g for g, _c in genre_cooccur[g1].most_common() if g != g1]
    t1_genres = [g1] + (co1[:1] if co1 else [])
    t1_records = [rec for rec in anchor_records if g1 in rec["genre_set"]]
    t1_keywords = _top_keywords_for_genres(t1_genres, used_keywords, limit=5, prefer_records=t1_records)
    used_keywords.update(t1_keywords)
    t1_anchors = _anchors_for_genres(t1_genres)
    topics.append(
        ConsolidatedTopicSpec(
            id="topic-1",
            title=_format_topic_title(t1_genres, t1_keywords),
            genres=t1_genres,
            keywords=t1_keywords,
            anchor_titles=t1_anchors,
            agent_prompt=_build_topic_prompt(
                genres=t1_genres,
                keywords=t1_keywords,
                anchor_titles=t1_anchors,
                exclude_titles=all_titles,
                is_contrast=False,
            ),
        )
    )

    # Topic 2: Secondary axis from remaining anchor/selected genres
    g2 = next((g for g in ranked_genres[1:] if g != g1), None)
    if g2 is None:
        g2 = next((g for g in selected_cats if g != g1), g1)
    co2 = [g for g, _c in genre_cooccur[g2].most_common() if g not in {g2, g1}]
    t2_genres = [g2] + (co2[:1] if co2 else [])
    t2_records = [rec for rec in anchor_records if g2 in rec["genre_set"]]
    t2_keywords = _top_keywords_for_genres(t2_genres, used_keywords, limit=5, prefer_records=t2_records)
    used_keywords.update(t2_keywords)
    t2_anchors = _anchors_for_genres(t2_genres)
    topics.append(
        ConsolidatedTopicSpec(
            id="topic-2",
            title=_format_topic_title(t2_genres, t2_keywords),
            genres=t2_genres,
            keywords=t2_keywords,
            anchor_titles=t2_anchors,
            agent_prompt=_build_topic_prompt(
                genres=t2_genres,
                keywords=t2_keywords,
                anchor_titles=t2_anchors,
                exclude_titles=all_titles,
                is_contrast=False,
            ),
        )
    )

    # Topic 3: Contrast anchor(s) or a 3rd distinct genre + unspent motifs (only if genuinely distinct)
    contrast_records = [rec for rec in anchor_records if rec["is_contrast"]]
    used_primary_genres = {g1, g2}
    if contrast_records:
        c_genres_counter: Counter[str] = Counter()
        for rec in contrast_records:
            for g in rec["genres"]:
                c_genres_counter[g] += 1.5 if g not in selected_set else 0.8
        t3_genres = [g for g, _c in c_genres_counter.most_common(2)] or [selected_cats[2]]
        t3_keywords = _top_keywords_for_genres(
            t3_genres, used_keywords, limit=5, prefer_records=contrast_records
        )
        t3_anchors = [rec["label"] for rec in contrast_records][:4]
        topics.append(
            ConsolidatedTopicSpec(
                id="topic-3",
                title=_format_topic_title(t3_genres, t3_keywords),
                genres=t3_genres,
                keywords=t3_keywords,
                anchor_titles=t3_anchors,
                agent_prompt=_build_topic_prompt(
                    genres=t3_genres,
                    keywords=t3_keywords,
                    anchor_titles=t3_anchors,
                    exclude_titles=all_titles,
                    is_contrast=True,
                ),
            )
        )
    else:
        g3 = next((g for g in ranked_genres if g not in used_primary_genres), None)
        if g3 is not None and (len(anchor_records) >= 2 or g3 in genre_scores):
            t3_genres = [g3]
            t3_records = [rec for rec in anchor_records if g3 in rec["genre_set"]]
            t3_keywords = _top_keywords_for_genres(
                t3_genres, used_keywords, limit=5, prefer_records=t3_records
            )
            t3_anchors = _anchors_for_genres(t3_genres)
            # Only emit the 3rd topic if it adds a fresh genre or fresh motifs
            if t3_keywords and (
                set(t3_genres) != set(t1_genres)
                and set(t3_genres) != set(t2_genres)
            ):
                topics.append(
                    ConsolidatedTopicSpec(
                        id="topic-3",
                        title=_format_topic_title(t3_genres, t3_keywords),
                        genres=t3_genres,
                        keywords=t3_keywords,
                        anchor_titles=t3_anchors,
                        agent_prompt=_build_topic_prompt(
                            genres=t3_genres,
                            keywords=t3_keywords,
                            anchor_titles=t3_anchors,
                            exclude_titles=all_titles,
                            is_contrast=False,
                        ),
                    )
                )

    return topics


def topic_lane_phrase(spec: ConsolidatedTopicSpec) -> str:
    """One short line saying why a lane is there."""
    anchors = " y ".join(spec.anchor_titles[:2])
    if not spec.keywords:
        return f"A partir de {anchors}."
    return f"Por {', '.join(spec.keywords[:3])}, a partir de {anchors}."


def retrato_lane_topics(
    cat: Catalog,
    evidence: ViewerEvidence,
    portrait: ViewerPortrait | None,
    history: list[HistoryItem],
    watchlist_tconsts: list[str],
) -> list[ConsolidatedTopicResult]:
    """Portrait lanes (D-266) in the shape Explorar already draws. [] or a single lane: the caller keeps the old path."""
    from backend.copilot_tools import _thematic_index

    ix = _thematic_index(cat)
    if ix is None:
        return []
    stage = [h.tconst for h in history if evidence.cut_date is None or (h.watched_date and h.watched_date >= evidence.cut_date)]
    lanes = build_lanes(cat, ix, evidence, seen=[h.tconst for h in history], watchlist=watchlist_tconsts,
                        portrait=portrait, stage_history=stage, genre_label=_genre_label_es)
    out: list[ConsolidatedTopicResult] = []
    for lane in lanes:
        cards = [cat.card(t) for t in lane.tconsts]
        out.append(ConsolidatedTopicResult(
            id=lane.id, title=lane.title, genres=[], keywords=lane.tags,
            anchor_titles=[cat.card(t).title for t in lane.anchors],
            agent_prompt=f"Contame por qué me proponés «{lane.title}» y qué mirar primero.",
            reply=lane.why, recommendations=cards,
        ))
    return out


def expand_topic_recommendations_zero_tokens(
    cat: Catalog,
    spec: ConsolidatedTopicSpec,
    existing_recs: list[FilmCard],
    exclude_tconsts: set[str],
    *,
    target_count: int = 12,
) -> list[FilmCard]:
    """Expand a topic's lane recommendations locally without any extra LLM calls."""
    out: list[FilmCard] = []
    seen: set[str] = {tc.lower() for tc in exclude_tconsts} | set(exclude_tconsts)

    def _try_add(card: FilmCard) -> None:
        tc_low = card.tconst.lower()
        if tc_low in seen or card.tconst in seen:
            return
        seen.add(tc_low)
        seen.add(card.tconst)
        out.append(card)

    for card in existing_recs:
        _try_add(card)
        if len(out) >= target_count:
            return out[:target_count]

    clean_anchors = [
        re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()
        for title in spec.anchor_titles
        if title and title.strip()
    ]

    # Stage A: Local hybrid/thematic search using catalog embeddings and keywords (0 LLM tokens).
    try:
        from backend.copilot_tools import search_catalog_tool

        res = search_catalog_tool(
            cat,
            genres=spec.genres or None,
            keywords=spec.keywords[:4] or None,
            seed_titles=clean_anchors[:3] or None,
            limit=min(15, max(target_count + 4, 12)),
        )
        for item in res.get("films") or []:
            tc = str(item.get("tconst") or "")
            if tc and tc in cat.idx:
                _try_add(cat.card(tc))
                if len(out) >= target_count:
                    return out[:target_count]
    except Exception:
        pass

    # Stage B: Local neighborhood similarity from already matched recommendations (0 LLM tokens).
    if len(out) < target_count:
        try:
            from ml.engine.reranker_explainer import similar_films

            spec_genres = set(spec.genres)
            seeds = [card.tconst for card in out[:3]]
            for seed_tc in seeds:
                neighbors = similar_films(seed_tc, cat, k=6)
                if spec_genres:
                    neighbors = sorted(
                        neighbors,
                        key=lambda c: len(set(c.genres) & spec_genres),
                        reverse=True,
                    )
                for neighbor in neighbors:
                    _try_add(neighbor)
                    if len(out) >= target_count:
                        return out[:target_count]
        except Exception:
            pass

    # Stage C: Deterministic iconic genre ranking fallback across the catalog (0 LLM tokens).
    if len(out) < target_count:
        rows = _catalog_row_snapshot(cat)
        spec_genres = set(spec.genres)
        genre_matches = [
            item
            for item in rows
            if not spec_genres or (item["genre_set"] & spec_genres)
        ]
        genre_matches.sort(
            key=lambda item: (
                0 if len((item["genre_set"] - spec_genres) & _TONAL_INVADER_GENRES) == 0 else 1,
                -len(item["genre_set"] & spec_genres),
                -item["iconic_score"],
            )
        )
        for item in genre_matches:
            tc = item["tconst"]
            if tc in cat.idx:
                _try_add(cat.card(tc))
                if len(out) >= target_count:
                    return out[:target_count]

    return out[:target_count]


def extract_letterboxd_onboarding_inputs(
    history: list[HistoryItem],
    cat: Catalog,
    max_anchors: int = 12,
) -> tuple[list[str], list[str], list[str]]:
    """Derive (>=3 categories, anchor_tconsts, all_seen_tconsts) from a parsed Letterboxd export."""
    best_by_tc: dict[str, tuple[float, date, HistoryItem]] = {}
    for item in history:
        if item.tconst not in cat.idx:
            continue
        score = (
            (item.rating if item.rating is not None else 3.2)
            + (1.2 if item.liked else 0.0)
            + (0.6 if item.rewatch else 0.0)
            + (0.25 if item.review else 0.0)
        )
        d_val = item.watched_date or item.logged_date or date.min
        prev = best_by_tc.get(item.tconst)
        if prev is None or (score, d_val) > (prev[0], prev[1]):
            best_by_tc[item.tconst] = (score, d_val, item)

    if len(best_by_tc) < 3:
        raise ValueError(
            "Se necesitan al menos 3 películas reconocidas en tu exportación de Letterboxd."
        )

    ranked_items = sorted(
        best_by_tc.values(),
        key=lambda entry: (entry[0], entry[1]),
        reverse=True,
    )
    all_seen_tconsts = [entry[2].tconst for entry in ranked_items]

    favorites = [
        entry[2].tconst
        for entry in ranked_items
        if (entry[2].rating is not None and entry[2].rating >= 4.0) or entry[2].liked
    ]
    anchor_tconsts = (
        favorites[:max_anchors]
        if len(favorites) >= 3
        else all_seen_tconsts[:max_anchors]
    )

    curated_keys = {key for key, _label, _desc in ONBOARDING_CATEGORIES}
    cat_weights: Counter[str] = Counter()
    for rank_idx, tc in enumerate(anchor_tconsts):
        row = cat.df.row(cat.idx[tc], named=True)
        w = max(1.0, 2.0 - rank_idx * 0.1)
        for g in row.get("genres") or []:
            if isinstance(g, str) and g in curated_keys:
                cat_weights[g] += w

    if len(cat_weights) < 3:
        for tc in all_seen_tconsts:
            row = cat.df.row(cat.idx[tc], named=True)
            for g in row.get("genres") or []:
                if isinstance(g, str) and g in curated_keys:
                    cat_weights[g] += 0.5

    selected_categories = [g for g, _w in cat_weights.most_common(4)]
    if len(selected_categories) < 3:
        for key, _label, _desc in ONBOARDING_CATEGORIES:
            if key not in selected_categories:
                selected_categories.append(key)
            if len(selected_categories) >= 3:
                break

    return selected_categories, anchor_tconsts, all_seen_tconsts
