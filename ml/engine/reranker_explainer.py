"""Lanes, MMR diversity, "Sorprendeme" and explanations (doc 4 §4.4, doc 5 §5.1)."""

import re
from collections import Counter, OrderedDict
from collections.abc import Mapping
from typing import Literal

import numpy as np
import polars as pl
from scipy.stats import rankdata

from contracts.schemas import AXES, Explanation, FilmCard, Filters, HistoryItem, Lanes, RecommendationCard, ReleaseNote, UserVector
from ml.engine.catalog import CREW_ROLES, Catalog, expand_countries
from ml.engine.copilot_session import normalize_title
from ml.engine.taste_profile import get_genome_bank, motif_similarity, motif_vector
from ml.engine.hybrid_scorer import (
    ALIGNED,
    MIN_VOTES,
    POSITIVE_RATING_FLOOR,
    WARM_RATINGS_THRESHOLD,
    axis_affinity,
    collaborative,
    effective_weights,
    familiarity,
    score,
    svd_inputs,
    user_weights,
)
from ml.engine.text_encoder_onnx import encode_texts

THEME_FILMS = 150  # closest films to the theme: optimal and stretch
THEME_FILMS_OFF_RADAR = 500
THEME_MIN_POOL = 25
THEME_MIN_POOL_OFF_RADAR = 80
THEME_LEX_MIN = 0.05
THEME_BLEND_OPTIMAL = 0.65
THEME_BLEND_SECONDARY = 0.55
THEME_GENOME_WEIGHT = 0.20  # D-184: blind judgment 11/12 tone, 7-2-3 plot (D-183 rule)
THEME_GENOME_TOP_K = 5
THEME_GENOME_TEMP = 0.05
THEME_GENOME_MIN_SIM = 0.35

EXPLAIN_MIN_STARS = 3.5  # rated films below this never explain a recommendation
MAX_SHARED_MOTIFS = 3
MAX_SHARED_CREDIT_MOTIFS = 2
_IMDB_NAME_ID_RE = re.compile(r"^nm\d+$")
_SHARED_CREW_LABELS = (
    ("writer", "Mismo guionista"),
    ("cinematographer", "Misma fotografía"),
    ("composer", "Misma música"),
    ("editor", "Mismo montaje"),
)
MIN_HISTORY = 10  # recognized seen films needed to define a personal radar
OFF_RADAR_QUALITY_QUANTILE = 0.25  # imdb_z floor, over the recommendable films
OFF_RADAR_VOTES_QUANTILE = 0.25  # lowest votes threshold, so the lane does not empty for niche histories
NOVELTY_WEIGHT = 0.05  # bonus for decades and genres the person barely watched
OFF_RADAR_BINS = 10  # log(num_votes) quantile bins for symmetric percentile scaling (D-166)
OFF_RADAR_MIN_BIN = 5  # minimum films per bin to compute within-bin percentile
OFF_RADAR_WEIGHTS = {"base": 0.20, "svd": 0.55, "subs": 0.25}  # D-165, D-166
OFF_RADAR_MOTIFS_WEIGHT = 0.05  # D-191, D-192 (#120)
NEW_RELEASES_MOTIFS_WEIGHT = 0.0  # D-191, D-192: did not pass double gate on hits_nr
COLDSTART_OFF_RADAR_MIN_VOTES = 20_000  # D-167

MMR_LAMBDA = 0.7  # relevance against similarity to the films already picked
MMR_POOL = 200
SIMILARITY = {"director": 0.5, "decade": 0.2, "tone": 0.3}
LANGUAGE_PENALTY = 0.25  # D-167: soft penalty for repeating unseen non-English languages
TONE_RADIUS = 2.0  # distance in the 7D space at which two films no longer share any tone

SUPPORT = 0.15  # u_k * m_k of an axis that backs a "one step out" film
BREAK = -0.20  # u_k * m_k of an axis it contradicts on purpose
STRONG = 0.3  # |u_k| and |m_k| for a clash (doc 5 §5.1)
MIN_STRETCH = 20  # below this the "one step out" rule is relaxed
MARKED = 0.5  # profiles whose strongest axis is weaker than this are read relative to it (D-105)
FLAT = 0.12  # no axis above this: nothing to step out of

SURPRISE_POOL = 200
SURPRISE_TEMPERATURE = 0.1
MAX_PER_DIRECTOR = 2  # cap per director in the surprise pool (not in the calibrated lane: it costs, D-136)
MAX_PER_DECADE = 50

WATCHLIST_BONUS = 0.15

CALIBRATION_BINS = 20  # log(num_votes) quantile bins over recommendable films (D-136, D-137)
CALIBRATION_LAMBDA = 0.7  # relevance vs KL calibration penalty in Steck 2018 (D-136)
CALIBRATION_POOL_PER_BIN = 100  # top-scored candidates per bin entering the calibration pool (D-136)
CALIBRATION_SMOOTH = 0.01  # smoothing weight toward target in KL(target || q~) (D-136)
WATCHLIST_TARGET_SHARE = 0.5  # weight of the watchlist mix in the calibration target (D-137)
MIN_WATCHLIST_FOR_TARGET = 10  # in-catalog watchlist films needed to blend into the target (D-137)

NEW_RELEASES_MIN_YEAR = 2023  # D-145
NEW_RELEASES_MIN_VOTES = 1000  # D-145
OPTIMAL_EXCLUDES_NEW_RELEASES = True  # D-181: 2023+ films live only in new_releases
NEW_RELEASES_WEIGHTS = {  # D-145: percentiles within user's release candidates
    "votes": 0.30,
    "familiarity": 0.30,
    "quality": 0.15,
    "svd": 0.20,
    "axes": 0.05,
}


def _match_people_column(names_col: list, raw_queries: list[str]) -> np.ndarray:
    """Return boolean mask matching any normalized query token set against a list-of-names column."""
    queries = [
        set(toks)
        for q in raw_queries
        if isinstance(q, str) and (toks := normalize_title(q).split())
    ]
    if not queries:
        return np.ones(len(names_col), dtype=bool)
    return np.array(
        [
            any(
                q_toks <= set(normalize_title(person).split())
                for person in (names or [])
                if isinstance(person, str)
                for q_toks in queries
            )
            for names in names_col
        ],
        dtype=bool,
    )


def _mask(
    user: UserVector,
    cat: Catalog,
    filters: Filters,
    *,
    actor_tconsts: set[str] | None = None,
) -> np.ndarray:
    """Unseen films that pass the hard filters."""
    expr = ~pl.col("tconst").is_in(user.seen)
    if filters.runtime_min is not None:
        expr &= pl.col("runtime_minutes") >= filters.runtime_min
    if filters.runtime_max is not None:
        expr &= pl.col("runtime_minutes") <= filters.runtime_max
    if filters.year_min is not None:
        expr &= pl.col("year") >= filters.year_min
    if filters.year_max is not None:
        expr &= pl.col("year") <= filters.year_max
    for genre in filters.genres_include:
        expr &= pl.col("genres").list.contains(genre)
    for genre in filters.genres_exclude:
        expr &= ~pl.col("genres").list.contains(genre)
    if filters.providers:
        expr &= pl.col("providers").list.eval(pl.element().is_in(filters.providers)).list.any()
    if filters.languages and "original_language" in cat.df.columns:
        langs = [lang.strip().lower() for lang in filters.languages if isinstance(lang, str) and lang.strip()]
        if langs:
            expr &= pl.col("original_language").str.to_lowercase().is_in(langs)
    if filters.countries and "countries" in cat.df.columns:
        codes = expand_countries(filters.countries)
        if codes:
            expr &= pl.col("countries").list.eval(pl.element().is_in(codes)).list.any()

    out = cat.df.select(expr.fill_null(False)).to_series().to_numpy()

    if filters.directors and "director_names" in cat.df.columns:
        out &= _match_people_column(cat.df["director_names"].to_list(), filters.directors)

    if filters.actors:
        has_actor_query = any(
            isinstance(q, str) and normalize_title(q).split()
            for q in filters.actors
        )
        if has_actor_query or actor_tconsts:
            actor_mask = np.zeros(cat.df.height, dtype=bool)
            if actor_tconsts:
                actor_mask |= cat.df["tconst"].is_in(list(actor_tconsts)).to_numpy()
            if has_actor_query and "cast_names" in cat.df.columns:
                actor_mask |= _match_people_column(cat.df["cast_names"].to_list(), filters.actors)
            out &= actor_mask
    return out


def _select_theme_pool(
    rows: np.ndarray,
    rel: np.ndarray,
    floor: float,
    min_pool: int,
    max_pool: int,
) -> np.ndarray:
    keep = rows[rel[rows] >= floor]
    target_min = min(min_pool, max_pool, len(rows))
    if len(keep) < target_min:
        return rows[np.argsort(-rel[rows], kind="stable")[:target_min]]
    if len(keep) > max_pool:
        return keep[np.argsort(-rel[keep], kind="stable")[:max_pool]]
    return keep


def _theme_genome_similarity(cat: Catalog, query_emb: np.ndarray) -> np.ndarray | None:
    """Compute non-negative weighted Genome tag z-score similarity for a query embedding."""
    if cat.genome_z is None or not cat.genome_tags:
        return None
    tag_emb = cat.genome_tag_embeddings
    if tag_emb.shape[0] == 0:
        return None
    sims = tag_emb @ query_emb
    k = min(THEME_GENOME_TOP_K, len(sims))
    top_k = np.argsort(-sims)[:k]
    if float(sims[top_k[0]]) < THEME_GENOME_MIN_SIM:
        return None
    s_k = sims[top_k]
    w = np.exp((s_k - s_k.max()) / THEME_GENOME_TEMP)
    w = (w / w.sum()).astype(np.float32)
    return np.clip(cat.genome_z[:, top_k].astype(np.float32) @ w, 0.0, None)


def _theme_retrieval(
    cat: Catalog,
    filters: Filters,
    mask: np.ndarray,
    *,
    genome_weight: float = THEME_GENOME_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Narrow `mask` to films matching `filters.theme` via hybrid dense + TF-IDF (+ Genome tags) relevance."""
    theme = (filters.theme or "").strip()
    if not theme:
        return mask, mask, None
    rows = np.flatnonzero(mask)
    if not len(rows):
        return mask, mask, None

    has_dense = bool(cat.D.any())
    use_genome = genome_weight > 0.0 and cat.genome_z is not None and bool(cat.genome_tags)
    query_emb = encode_texts([theme])[0] if (has_dense or use_genome) else None
    sd = (
        np.clip(cat.D.astype(np.float32) @ query_emb, 0.0, None)
        if has_dense and query_emb is not None
        else np.zeros(cat.df.height, dtype=np.float32)
    )
    sl = cat.theme_lexical_similarity(theme)

    d_max = float(sd[rows].max()) if has_dense else 0.0
    l_max = float(sl[rows].max())
    if d_max <= 0.0 and l_max <= THEME_LEX_MIN:
        return mask, mask, None

    if d_max > 0.0 and l_max > THEME_LEX_MIN:
        rel = 0.55 * (sd / d_max) + 0.45 * (sl / l_max)
    elif d_max > 0.0:
        rel = sd / d_max
    else:
        rel = sl / l_max

    if use_genome and query_emb is not None:
        sg = _theme_genome_similarity(cat, query_emb)
        if sg is not None:
            g_max = float(sg[rows].max())
            if g_max > 0.0:
                rel = (1.0 - genome_weight) * rel + genome_weight * (sg / g_max)

    top_rel = float(rel[rows].max())
    narrow_rows = _select_theme_pool(rows, rel, max(0.35, 0.55 * top_rel), THEME_MIN_POOL, THEME_FILMS)
    wide_rows = _select_theme_pool(
        rows, rel, max(0.25, 0.40 * top_rel), THEME_MIN_POOL_OFF_RADAR, THEME_FILMS_OFF_RADAR
    )
    narrow, wide = np.zeros_like(mask), np.zeros_like(mask)
    narrow[narrow_rows] = True
    wide[wide_rows] = True
    return narrow, wide, rel


def _theme_masks(cat: Catalog, filters: Filters, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Narrow `mask` to the films closest to the theme: (for optimal and stretch, for off_radar)."""
    narrow, wide, _ = _theme_retrieval(cat, filters, mask)
    return narrow, wide


def _blend_theme_scores(
    base: np.ndarray,
    theme_rel: np.ndarray,
    cand_mask: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Blend min-max normalized `theme_rel` and `base` over `cand_mask`."""
    out = np.full(len(base), -np.inf, dtype=np.float64)
    if not cand_mask.any():
        return out
    r = theme_rel[cand_mask].astype(np.float64)
    r_span = float(r.max() - r.min())
    r_norm = (r - r.min()) / r_span if r_span > 0 else np.ones(len(r), dtype=np.float64)
    b = base[cand_mask].astype(np.float64)
    b_span = float(b.max() - b.min())
    b_norm = (b - b.min()) / b_span if b_span > 0 else np.ones(len(b), dtype=np.float64)
    out[cand_mask] = alpha * r_norm + (1.0 - alpha) * b_norm
    return out


def _recommendable(cat: Catalog) -> np.ndarray:
    return cat.df["num_votes"].to_numpy() >= MIN_VOTES


def _ranked(key: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rows in `mask`, best key first; ties keep catalog order."""
    rows = np.flatnonzero(mask)
    return rows[np.argsort(-key[rows], kind="stable")]


def _rarity(cat: Catalog, history: list[int]) -> np.ndarray:
    """(N,) in [0, 1]: how little the film's decade and genres show up in the history."""
    seen = cat.df[history]

    decades = cat.df["year"].to_numpy() // 10
    seen_decades = seen["year"].to_numpy() // 10
    values, counts = np.unique(seen_decades, return_counts=True)
    frequency = np.zeros(cat.df.height)
    for value, count in zip(values, counts):
        frequency[decades == value] = count / counts.max()

    genre_counts = Counter(g for genres in seen["genres"].to_list() for g in genres or [])
    top = max(genre_counts.values(), default=1)
    genres = cat.df.select(
        pl.col("genres").list.eval(
            pl.element().replace_strict(
                {g: c / top for g, c in genre_counts.items()}, default=0.0, return_dtype=pl.Float64
            )
        ).list.mean()
    ).to_series().fill_null(0.0).to_numpy()
    return 1 - (frequency + genres) / 2


def _bin_percentile(
    values: np.ndarray,
    pool: np.ndarray,
    log_votes: np.ndarray,
    *,
    sub_pool: np.ndarray | None = None,
    n_bins: int = OFF_RADAR_BINS,
    min_bin: int = OFF_RADAR_MIN_BIN,
) -> np.ndarray:
    """Within-popularity-bin percentile in (0, 1] over `target` (falls back to global `target` on small/flat bins)."""
    out = np.zeros(len(values), dtype=np.float64)
    if not pool.any():
        return out
    target = pool if sub_pool is None else (pool & sub_pool)
    if not target.any():
        return out

    k_bins = min(n_bins, max(1, int(pool.sum()) // min_bin))
    ranks = rankdata(log_votes[pool], method="ordinal") - 1
    pool_bins = np.full(len(values), -1, dtype=int)
    pool_bins[pool] = (ranks * k_bins // len(ranks)).astype(int)

    out[target] = _percentile(values[target])
    for b in range(k_bins):
        in_bin = target & (pool_bins == b)
        if in_bin.sum() >= min_bin and float(values[in_bin].std()) > 0:
            out[in_bin] = _percentile(values[in_bin])
    return out


def _loved_sub_rows(user: UserVector, cat: Catalog) -> np.ndarray:
    """Catalog row indices of loved films with subtitles for the off_radar subtitle profile (D-165)."""
    in_cat_ratings = [(cat.idx[t], r) for t, r in user.ratings.items() if t in cat.idx]
    if in_cat_ratings:
        thr = max(4.5, float(np.quantile([r for _, r in in_cat_ratings], 0.8)))
        loved = np.array([i for i, r in in_cat_ratings if cat.has_sub[i] and r >= thr], dtype=int)
        if len(loved) < 5:
            fallback = np.array([i for i, r in in_cat_ratings if cat.has_sub[i] and r >= 4.0], dtype=int)
            if len(fallback):
                loved = fallback
        if len(loved):
            return loved
    return np.array(
        [cat.idx[t] for t in dict.fromkeys(user.anchors_pool) if t in cat.idx and cat.has_sub[cat.idx[t]]],
        dtype=int,
    )


def _off_radar(user: UserVector, cat: Catalog, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(candidates, order key): films less voted than what the person usually watches (D-71, D-165, D-166)."""
    votes = cat.df["num_votes"].to_numpy()
    recommendable = _recommendable(cat)
    history = [cat.idx[t] for t in dict.fromkeys(user.seen) if t in cat.idx]
    key_base = axis_affinity(user, cat).astype(np.float64)
    imdb_z = cat.df["imdb_z"].to_numpy()
    floor = np.quantile(imdb_z[recommendable], OFF_RADAR_QUALITY_QUANTILE) if recommendable.any() else 0
    if len(history) >= MIN_HISTORY:
        lowest = np.quantile(votes[recommendable], OFF_RADAR_VOTES_QUANTILE) if recommendable.any() else 0
        threshold = max(np.median(votes[history]), lowest)
        key_base += NOVELTY_WEIGHT * _rarity(cat, history)
        candidates = mask & recommendable & (votes < threshold) & (imdb_z >= floor)
    else:
        threshold = np.median(votes[recommendable]) if recommendable.any() else 0
        threshold_upper = (
            max(float(np.quantile(votes[recommendable], 0.75)), COLDSTART_OFF_RADAR_MIN_VOTES * 2)
            if recommendable.any()
            else COLDSTART_OFF_RADAR_MIN_VOTES * 2
        )
        candidates = (
            mask
            & recommendable
            & (votes >= COLDSTART_OFF_RADAR_MIN_VOTES)
            & (votes < threshold_upper)
            & (imdb_z >= floor)
        )
        if not candidates.any():
            candidates = mask & recommendable & (votes < threshold) & (imdb_z >= floor)

    # D-166 / D-176: cold-start users unlock SVD+subs in off_radar once they have >= WARM_RATINGS_THRESHOLD positive likes and >= MIN_HISTORY seen films
    positive_ratings = sum(1 for v in user.ratings.values() if v >= POSITIVE_RATING_FLOOR)
    use_svd_subs = (
        user.source == "import" or positive_ratings >= WARM_RATINGS_THRESHOLD
    ) and len(history) >= MIN_HISTORY
    if not use_svd_subs or not candidates.any():
        return candidates, key_base

    log_votes = np.log(np.maximum(votes, 1))
    p_base = _bin_percentile(key_base, candidates, log_votes)

    avail_svd = np.zeros(len(votes), dtype=bool)
    p_svd = np.zeros(len(votes), dtype=np.float64)
    rows, vals = svd_inputs(user, cat)
    if len(rows) and cat.svd.any():
        u_vec = vals @ cat.svd[rows]
        if float(np.linalg.norm(u_vec)) > 1e-12:
            raw_svd = (cat.svd @ u_vec).astype(np.float64)
            raw_svd[rows] = 0.0
            avail_svd = (
                candidates
                & (np.linalg.norm(cat.svd, axis=1) > 0)
                & cat.df["movie_id"].is_not_null().to_numpy()
            )
            p_svd = _bin_percentile(raw_svd, candidates, log_votes, sub_pool=avail_svd)

    avail_sub = np.zeros(len(votes), dtype=bool)
    p_sub = np.zeros(len(votes), dtype=np.float64)
    if cat.has_sub.any():
        loved = _loved_sub_rows(user, cat)
        if len(loved):
            u_sub = (cat.subs[loved] - cat.subs_mean).mean(axis=0)
            norm_sub = float(np.linalg.norm(u_sub))
            if norm_sub > 1e-12:
                raw_sub = (cat.subs @ (u_sub / norm_sub)).astype(np.float64)
                avail_sub = candidates & cat.has_sub
                p_sub = _bin_percentile(raw_sub, candidates, log_votes, sub_pool=avail_sub)

    p_motifs = np.zeros(len(votes), dtype=np.float64)
    has_motifs = False
    if OFF_RADAR_MOTIFS_WEIGHT > 0.0:
        bank = get_genome_bank(cat)
        if bank is not None and len(bank.tags) > 0:
            seen_items = [
                HistoryItem(
                    tconst=t,
                    rating=user.ratings.get(t),
                    watched_date=None,
                    review=None,
                    logged_date=None,
                )
                for t in dict.fromkeys(user.seen)
                if t in cat.idx
            ]
            if seen_items:
                u_motifs = motif_vector(seen_items, cat, genome=bank)
                if float(np.linalg.norm(u_motifs)) > 1e-12:
                    raw_motifs = motif_similarity(u_motifs, bank).astype(np.float64)
                    p_motifs = _bin_percentile(raw_motifs, candidates, log_votes)
                    has_motifs = True

    w = OFF_RADAR_WEIGHTS
    w_m = OFF_RADAR_MOTIFS_WEIGHT if has_motifs else 0.0
    scale = 1.0 - w_m
    num = (
        scale * w["base"] * p_base
        + scale * w["svd"] * np.where(avail_svd, p_svd, 0.0)
        + scale * w["subs"] * np.where(avail_sub, p_sub, 0.0)
        + w_m * p_motifs
    )
    den = (
        scale * w["base"]
        + scale * w["svd"] * avail_svd.astype(np.float64)
        + scale * w["subs"] * avail_sub.astype(np.float64)
        + w_m
    )
    key = np.where(candidates, num / den, 0.0)
    return candidates, key


def _one_step_out(
    user: UserVector, cat: Catalog, mask: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(candidates, order key): two things of yours, one or two changes, well rated (doc 4 §4.4).

    No candidates if no film contradicts the profile (e.g. an almost flat one): affine films are never used instead.
    """
    u = _marked(user.u)
    product = cat.M * u
    broken = (product < BREAK) & (np.abs(u) >= STRONG) & (np.abs(cat.M) >= STRONG)
    changes = broken.sum(axis=1)
    supports = (product > SUPPORT).sum(axis=1)
    imdb_z = cat.df["imdb_z"].to_numpy()
    well_rated = imdb_z >= np.median(imdb_z)

    base = mask & (changes >= 1) & (changes <= 2)
    for min_supports, floor in ((2, well_rated), (1, well_rated), (1, True)):
        candidates = base & (supports >= min_supports) & floor
        if candidates.sum() >= MIN_STRETCH:
            break
    # the score without the contradicted axes in the dot product
    w = user_weights(user)
    axis_weight, _ = effective_weights(cat, collaborative(user, cat), w)
    real = cat.M * np.array(user.u, dtype=np.float32)
    return candidates, scores - axis_weight * np.where(broken, real, 0).sum(axis=1) / 7


def _mmr(
    cat: Catalog,
    ranked: np.ndarray,
    key: np.ndarray,
    k: int,
    seen_languages: set[str] | None = None,
) -> list[int]:
    """Pick k of the best rows, penalizing shared director, decade, tone and unseen non-English language."""
    pool = ranked[: max(MMR_POOL, k)]
    if not len(pool):
        return []
    relevance = key[pool] - key[pool].min()
    relevance = relevance / relevance.max() if relevance.max() > 0 else np.ones(len(pool))
    directors = [set(names or []) for names in cat.df["director_names"].gather(pool).to_list()]
    decades = cat.df["year"].to_numpy()[pool] // 10
    has_lang = "original_language" in cat.df.columns
    langs = cat.df["original_language"].gather(pool).to_list() if has_lang else [None] * len(pool)
    seen_langs = seen_languages or set()
    M = cat.M[pool]

    closest = np.zeros(len(pool))  # highest similarity to any picked film
    free = np.ones(len(pool), dtype=bool)
    picked: list[int] = []
    while free.any() and len(picked) < k:
        value = MMR_LAMBDA * relevance - (1 - MMR_LAMBDA) * closest
        i = int(np.argmax(np.where(free, value, -np.inf)))
        free[i] = False
        picked.append(int(pool[i]))
        tone = np.clip(1 - np.linalg.norm(M - M[i], axis=1) / TONE_RADIUS, 0, 1)
        same_director = np.array([bool(directors[i] & other) for other in directors])
        similarity = (SIMILARITY["director"] * same_director + SIMILARITY["decade"] * (decades == decades[i])
                      + SIMILARITY["tone"] * tone)
        lang_i = langs[i]
        if lang_i and lang_i != "en" and lang_i not in seen_langs:
            same_lang = np.array([lang == lang_i for lang in langs])
            similarity = np.clip(similarity + LANGUAGE_PENALTY * same_lang, 0.0, 1.0)
        closest = np.maximum(closest, similarity)
    return picked


def _popularity_bins(cat: Catalog) -> np.ndarray:
    """(N,) popularity bin in [0, CALIBRATION_BINS) by log(num_votes) quantiles of recommendable films."""
    cached = cat.__dict__.get("_popularity_bins")
    if cached is not None:
        return cached
    recommendable = _recommendable(cat)
    if not recommendable.any():
        bins = np.zeros(cat.df.height, dtype=int)
    else:
        lv = np.log(np.maximum(cat.df["num_votes"].to_numpy(), 1))
        edges = np.quantile(lv[recommendable], np.linspace(0, 1, CALIBRATION_BINS + 1)[1:-1])
        bins = np.digitize(lv, edges)
    cat.__dict__["_popularity_bins"] = bins
    return bins


def _target_mix(user: UserVector, cat: Catalog, bins: np.ndarray) -> np.ndarray | None:
    """(CALIBRATION_BINS,) target popularity mix from seen films and (when >= 10) watchlist (D-136, D-137)."""
    history = [cat.idx[t] for t in dict.fromkeys(user.seen) if t in cat.idx]
    if len(history) < MIN_HISTORY:
        return None
    seen_mix = np.bincount(bins[history], minlength=CALIBRATION_BINS).astype(np.float64)
    seen_mix /= seen_mix.sum()

    wl_rows = list(dict.fromkeys(cat.idx[w.tconst] for w in user.watchlist if w.tconst in cat.idx))
    if len(wl_rows) >= MIN_WATCHLIST_FOR_TARGET:
        wl_mix = np.bincount(bins[wl_rows], minlength=CALIBRATION_BINS).astype(np.float64)
        wl_mix /= wl_mix.sum()
        return (1 - WATCHLIST_TARGET_SHARE) * seen_mix + WATCHLIST_TARGET_SHARE * wl_mix
    return seen_mix


def _calibrated(
    cat: Catalog,
    scores: np.ndarray,
    candidates: np.ndarray,
    target: np.ndarray,
    bins: np.ndarray,
    k: int,
    lam: float = CALIBRATION_LAMBDA,
) -> list[int]:
    """Greedy calibrated list (Steck 2018, D-136); no per-director cap (measured: it costs hits)."""
    n_bins = len(target)
    pool_parts = []
    for b in range(n_bins):
        rows = np.flatnonzero(candidates & (bins == b))
        if len(rows):
            pool_parts.append(rows[np.argsort(-scores[rows], kind="stable")[:CALIBRATION_POOL_PER_BIN]])
    if not pool_parts or k <= 0:
        return []
    pool = np.concatenate(pool_parts)

    s = scores[pool].astype(np.float64)
    span = float(s.max() - s.min())
    rel = (s - s.min()) / span if span > 0 else np.ones(len(pool), dtype=np.float64)

    pool_bins = bins[pool]

    counts = np.zeros(n_bins, dtype=np.float64)
    taken = np.zeros(len(pool), dtype=bool)
    nz = target > 0
    picked: list[int] = []

    for _ in range(min(k, len(pool))):
        if taken.all():
            break
        kl = np.empty(n_bins, dtype=np.float64)
        for b in range(n_bins):
            q = counts.copy()
            q[b] += 1
            q = (1 - CALIBRATION_SMOOTH) * q / q.sum() + CALIBRATION_SMOOTH * target
            kl[b] = (target[nz] * np.log(target[nz] / q[nz])).sum()
        obj = np.where(~taken, (1 - lam) * rel - lam * kl[pool_bins], -np.inf)
        i = int(np.argmax(obj))
        if taken[i]:
            break
        taken[i] = True
        counts[pool_bins[i]] += 1
        picked.append(int(pool[i]))
    return picked


def _nearest_anchors(user: UserVector, cat: Catalog, tconst: str) -> list[str]:
    i = cat.idx[tconst]
    rows, values = svd_inputs(user, cat)
    if len(rows) and cat.svd[i].any():
        # only films the user liked can be the "because of X": raw stars are always positive, so 1★ would count
        keep = rows != i
        if user.ratings:  # without ratings the inputs are the anchors themselves
            anchors = [cat.idx[t] for t in user.anchors_pool if t in cat.idx]
            keep &= (values >= EXPLAIN_MIN_STARS) | np.isin(rows, anchors)
        rows, values = rows[keep], values[keep]
        if len(rows):
            contrib = values * (cat.svd[rows] @ cat.svd[i])
            pos = np.flatnonzero(contrib > 0)
            if len(pos):
                top = pos[np.argsort(-contrib[pos], kind="stable")[:3]]
                return [cat.df["tconst"][int(rows[k])] for k in top]
    pool = [t for t in dict.fromkeys(user.anchors_pool) if t in cat.idx and t != tconst]
    if not pool:
        return []
    distance = np.linalg.norm(cat.M[[cat.idx[t] for t in pool]] - cat.M[i], axis=1)
    return [pool[k] for k in np.argsort(distance, kind="stable")[:3]]


def _recency(user: UserVector) -> dict[str, float]:
    """r = 2^(-months / 12), counted from the newest watchlist entry (contracts §5)."""
    newest = max((w.added for w in user.watchlist if w.added), default=None)
    return {w.tconst: 2 ** (-(newest - w.added).days / 30.44 / 12) if w.added else 0.0 for w in user.watchlist}


def _marked(u: list[float]) -> np.ndarray:
    """u stretched so its strongest axis is MARKED. Only to decide which axes a film supports or breaks: real
    profiles average many films and rarely reach the thresholds (D-105). Scores use u as it is."""
    u = np.array(u, dtype=np.float32)
    top = np.abs(u).max()
    return u * (MARKED / top) if FLAT <= top < MARKED else u


def _shared_motifs(
    cat: Catalog,
    tconst: str,
    anchor_tconsts: list[str],
    max_motifs: int = MAX_SHARED_MOTIFS,
) -> list[str]:
    """Return up to `max_motifs` shared credits and rare TMDB keywords vs `anchor_tconsts` (D-168)."""
    if not anchor_tconsts or tconst not in cat.idx:
        return []
    anchor_rows = [cat.idx[t] for t in anchor_tconsts if t in cat.idx and t != tconst]
    if not anchor_rows:
        return []

    i = cat.idx[tconst]
    credit_motifs: list[str] = []
    seen_credits: set[str] = set()

    def _add_director(name: str) -> None:
        clean = name.strip()
        if not clean or _IMDB_NAME_ID_RE.match(clean):
            return
        label = f"Dirección de {clean}"
        if label not in seen_credits:
            seen_credits.add(label)
            credit_motifs.append(label)

    dir_names_i = (
        (cat.df["director_names"].gather([i]).to_list()[0] or [])
        if "director_names" in cat.df.columns
        else []
    )
    matched_director = False
    if (
        "director_ids" in cat.df.columns
        and cat.credits["director"].shape[1] > 0
        and len(cat.credits["director"][i].indices) > 0
    ):
        cand_cols = cat.credits["director"][i].indices
        anchor_cols = {int(c) for r in anchor_rows for c in cat.credits["director"][r].indices}
        shared_cols = set(int(c) for c in cand_cols) & anchor_cols
        if shared_cols:
            shared_ids = {cat.credit_people["director"][c] for c in shared_cols}
            dir_ids_i = cat.df["director_ids"].gather([i]).to_list()[0] or []
            id_to_name = dict(zip(dir_ids_i, dir_names_i))
            for did in dir_ids_i:
                if did in shared_ids and did in id_to_name:
                    before = len(credit_motifs)
                    _add_director(id_to_name[did])
                    if len(credit_motifs) > before:
                        matched_director = True

    if not matched_director and dir_names_i and "director_names" in cat.df.columns:
        anchor_dir_names = {
            n.strip()
            for r in anchor_rows
            for n in (cat.df["director_names"].gather([r]).to_list()[0] or [])
            if isinstance(n, str) and n.strip() and not _IMDB_NAME_ID_RE.match(n.strip())
        }
        for name in dir_names_i:
            if isinstance(name, str) and name.strip() in anchor_dir_names:
                _add_director(name)

    for role, label in _SHARED_CREW_LABELS:
        mat = cat.credits[role]
        if mat.shape[1] == 0:
            continue
        cand_cols = {int(c) for c in mat[i].indices}
        if cand_cols and any(cand_cols.intersection(int(c) for c in mat[r].indices) for r in anchor_rows):
            if label not in seen_credits:
                seen_credits.add(label)
                credit_motifs.append(label)

    keyword_motifs: list[str] = []
    if "tmdb_keywords" in cat.df.columns and cat.keyword_idf:
        own_genres: set[str] = set()
        if "genres" in cat.df.columns:
            for g in cat.df["genres"].gather([i]).to_list()[0] or []:
                if isinstance(g, str) and g.strip():
                    gl = g.strip().lower()
                    own_genres.update((gl, gl.replace("-", " "), gl.replace(" ", "-")))
        cand_kws = {
            kw.strip().lower()
            for kw in (cat.df["tmdb_keywords"].gather([i]).to_list()[0] or [])
            if isinstance(kw, str) and kw.strip()
        }
        cand_kws = {kw for kw in cand_kws if kw in cat.keyword_idf and kw not in own_genres}
        if cand_kws:
            anchor_kw_sets = [
                {
                    kw.strip().lower()
                    for kw in (cat.df["tmdb_keywords"].gather([r]).to_list()[0] or [])
                    if isinstance(kw, str) and kw.strip()
                }
                for r in anchor_rows
            ]
            scored: list[tuple[str, int]] = []
            for kw in cand_kws:
                hits = sum(1 for aset in anchor_kw_sets if kw in aset)
                if hits > 0:
                    scored.append((kw, hits))
            scored.sort(key=lambda item: (-cat.keyword_idf[item[0]], -item[1], item[0]))
            keyword_motifs = [kw for kw, _ in scored]

    motifs = credit_motifs[:MAX_SHARED_CREDIT_MOTIFS]
    for kw in keyword_motifs:
        if len(motifs) >= max_motifs:
            break
        motifs.append(kw)
    for extra_credit in credit_motifs[MAX_SHARED_CREDIT_MOTIFS:]:
        if len(motifs) >= max_motifs:
            break
        motifs.append(extra_credit)
    return motifs[:max_motifs]


def explain(user: UserVector, tconst: str, cat: Catalog) -> Explanation:
    m = cat.M[cat.idx[tconst]]
    u = np.array(user.u)
    product = u * m
    match = np.maximum(product, 0)
    share = match / match.sum() if match.sum() > 0 else np.zeros(7)
    marked = _marked(user.u)
    clashes = (marked * m < 0) & (np.abs(marked) >= STRONG) & (np.abs(m) >= np.float32(STRONG))
    # in proportion to the profile: mild profiles never reach u·m/7 > ALIGNED (D-106)
    aligned = np.abs(u).max() >= FLAT and float(product.sum()) / float(np.abs(u).sum()) > ALIGNED
    rating = round(cat.df["average_rating"][cat.idx[tconst]], 1)  # float32 7.2 reads as 7.1999998
    anchor_tconsts = _nearest_anchors(user, cat, tconst)
    return Explanation(
        contributions={axis: float(100 * s) for axis, s in zip(AXES, share)},
        anchors=[cat.card(t) for t in anchor_tconsts],
        consensus_deviation=aligned and rating < 7.2,
        contrasts=[AXES[k] for k in np.argsort(product, kind="stable") if clashes[k]],
        shared_motifs=_shared_motifs(cat, tconst, anchor_tconsts),
    )


def _card(
    user: UserVector,
    cat: Catalog,
    i: int,
    scores: np.ndarray,
    release: ReleaseNote | None = None,
) -> RecommendationCard:
    tconst = cat.df["tconst"][i]
    exp = explain(user, tconst, cat)
    if release is not None:
        exp = exp.model_copy(update={"release": release})
    return RecommendationCard(film=cat.card(tconst), score=float(scores[i]), explanation=exp)


def _percentile(values: np.ndarray) -> np.ndarray:
    """Average-tie percentile rank in (0, 1] over a non-empty 1D array."""
    return rankdata(values, method="average") / len(values)


def _new_releases_scores(
    user: UserVector,
    cat: Catalog,
    rows: np.ndarray,
    *,
    weights: Mapping[str, float] = NEW_RELEASES_WEIGHTS,
    fam: np.ndarray | None = None,
    signal: np.ndarray | None = None,
    use_default_signal: bool = True,
    affinity: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted sum of five percentile-ranked signals over `rows` (D-145)."""
    years = cat.df["year"].to_numpy()[rows]
    log_votes = np.log(np.maximum(cat.df["num_votes"].to_numpy()[rows], 1))
    p_votes = np.empty(len(rows), dtype=np.float64)
    for yr in np.unique(years):
        in_yr = years == yr
        p_votes[in_yr] = _percentile(log_votes[in_yr])

    fam_all = familiarity(user, cat) if fam is None else fam
    p_fam = _percentile(fam_all[rows])
    p_qual = _percentile(cat.df["imdb_z"].to_numpy().astype(np.float64)[rows])
    aff_all = axis_affinity(user, cat) if affinity is None else affinity
    p_axes = _percentile(aff_all[rows])

    sig = collaborative(user, cat) if use_default_signal else signal
    has_svd = (sig is not None) & cat.df["movie_id"].is_not_null().to_numpy()[rows]
    # percentile only among the candidates that use SVD: films without MovieLens have signal 0 and would push the
    # rest up (they get the 0.20 spread over the other four instead, D-150)
    p_svd = np.zeros(len(rows), dtype=np.float64)
    if has_svd.any():
        p_svd[has_svd] = _percentile(sig[rows][has_svd])

    base = (
        weights["votes"] * p_votes
        + weights["familiarity"] * p_fam
        + weights["quality"] * p_qual
        + weights["axes"] * p_axes
    )
    other_sum = 1.0 - weights["svd"]
    no_svd = base / other_sum if other_sum > 0 else base
    return np.where(has_svd, base + weights["svd"] * p_svd, no_svd)


def _new_releases(
    user: UserVector,
    cat: Catalog,
    mask: np.ndarray,
    k: int,
    *,
    weights: Mapping[str, float] = NEW_RELEASES_WEIGHTS,
    fam: np.ndarray | None = None,
    signal: np.ndarray | None = None,
    use_default_signal: bool = True,
    affinity: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    """(picked rows, full-catalog score array) for the 2023+ releases lane (D-145)."""
    years = cat.df["year"].to_numpy()
    votes = cat.df["num_votes"].to_numpy()
    cand = mask & (years >= NEW_RELEASES_MIN_YEAR) & (votes >= NEW_RELEASES_MIN_VOTES)
    rows = np.flatnonzero(cand)
    full_scores = np.full(cat.df.height, -np.inf, dtype=np.float64)
    if not len(rows) or k <= 0:
        return [], full_scores
    rel_scores = _new_releases_scores(
        user, cat, rows, weights=weights, fam=fam, signal=signal,
        use_default_signal=use_default_signal, affinity=affinity,
    )
    full_scores[rows] = rel_scores
    picked = rows[np.argsort(-rel_scores, kind="stable")[:k]]
    return [int(i) for i in picked], full_scores


def _release_note(user: UserVector, cat: Catalog, i: int) -> ReleaseNote:
    """Build 'Estreno {year} · del {role} de {X}, que viste' from Catalog.credits (D-145)."""
    year = int(cat.df["year"][i])
    seen_rows = np.array([cat.idx[t] for t in dict.fromkeys(user.seen) if t in cat.idx], dtype=int)
    if not len(seen_rows):
        return ReleaseNote(year=year)

    best_count = 0
    best: tuple[str, int, np.ndarray] | None = None
    for role in CREW_ROLES:
        films = cat.credits[role]
        if films.shape[1] == 0:
            continue
        for col in films[i].nonzero()[1]:
            in_seen = films[seen_rows, col].toarray().ravel() > 0
            count = int(in_seen.sum())
            if count > best_count:
                best_count = count
                best = (role, int(col), seen_rows[in_seen])

    if best is None:
        return ReleaseNote(year=year)
    role, col, matches = best
    via_row = max(
        matches.tolist(),
        key=lambda r: (user.ratings.get(cat.df["tconst"][r], 0.0), -r),
    )
    person = cat.credit_people[role][col]
    if role == "director":  # the catalog only carries names for directors; other roles stay as IMDb ids
        ids, names = (cat.df[c].gather([i]).to_list()[0] or [] for c in ("director_ids", "director_names"))
        names = dict(zip(ids, names))
        person = names.get(person, person)
    return ReleaseNote(
        year=year,
        role=role,
        person=person,
        via=cat.card(cat.df["tconst"][via_row]),
    )


def _optimal_eligible(cat: Catalog, exclude_new_releases: bool | None = None) -> np.ndarray:
    """Eligibility mask for `optimal`: MovieLens films pre-2023, or also 2023+ when OPTIMAL_EXCLUDES_NEW_RELEASES is False."""
    exclude = OPTIMAL_EXCLUDES_NEW_RELEASES if exclude_new_releases is None else exclude_new_releases
    has_ml = cat.df["movie_id"].is_not_null().to_numpy()
    years = cat.df["year"].to_numpy()
    if exclude:
        return has_ml & (years < NEW_RELEASES_MIN_YEAR)
    return has_ml | (years >= NEW_RELEASES_MIN_YEAR)


def rank_candidates(
    user: UserVector,
    cat: Catalog,
    filters: Filters | None = None,
    k: int = 10,
    *,
    actor_tconsts: set[str] | None = None,
) -> Lanes:
    filters = filters or Filters()
    mask = _mask(user, cat, filters, actor_tconsts=actor_tconsts)
    scores = score(user, cat)
    recommendable = _recommendable(cat)
    themed, themed_wide, theme_rel = _theme_retrieval(cat, filters, mask & recommendable)

    # sequential exclusion: watchlist, optimal, new_releases, off_radar, stretch; no film shows up twice
    free = np.ones(len(cat.idx), dtype=bool)

    bonus = np.zeros(len(cat.idx))
    listed = np.zeros(len(cat.idx), dtype=bool)
    for tconst, recency in _recency(user).items():
        if tconst in cat.idx:
            listed[cat.idx[tconst]] = True
            bonus[cat.idx[tconst]] = WATCHLIST_BONUS * recency
    watchlist = [int(i) for i in _ranked(scores + bonus, mask & listed)[:k]]
    free[watchlist] = False

    seen_languages: set[str] = set()
    if "original_language" in cat.df.columns and user.seen:
        seen_rows = [cat.idx[t] for t in dict.fromkeys(user.seen) if t in cat.idx]
        if seen_rows:
            seen_languages = {lang for lang in cat.df["original_language"].gather(seen_rows).to_list() if lang}

    # D-145 / D-181: optimal drops pre-2023 films without MovieLens, and 2023+ films when OPTIMAL_EXCLUDES_NEW_RELEASES is True.
    # Kept when the session narrows to themes (new_releases ignores filters.theme) or to 2023+ years (optimal would be empty).
    narrowed = theme_rel is not None or (filters.year_min is not None and filters.year_min >= NEW_RELEASES_MIN_YEAR)
    optimal_eligible = _optimal_eligible(cat, exclude_new_releases=False if narrowed else None)
    if theme_rel is not None:
        opt_mask = themed & optimal_eligible & free
        opt_key = _blend_theme_scores(scores, theme_rel, opt_mask, THEME_BLEND_OPTIMAL)
        optimal = _mmr(cat, _ranked(opt_key, opt_mask), opt_key, k, seen_languages=seen_languages)
    else:
        bins = _popularity_bins(cat)
        target = _target_mix(user, cat, bins)
        if target is not None:
            optimal = _calibrated(cat, scores, themed & optimal_eligible & free, target, bins, k)
        else:
            optimal = _mmr(cat, _ranked(scores, themed & optimal_eligible & free), scores, k, seen_languages=seen_languages)
    free[optimal] = False

    new_releases, release_scores = _new_releases(user, cat, mask & free, k)
    free[new_releases] = False

    candidates, key = _off_radar(user, cat, themed_wide)
    off_key = _blend_theme_scores(key, theme_rel, candidates & free, THEME_BLEND_SECONDARY) if theme_rel is not None else key
    off_radar = _mmr(cat, _ranked(off_key, candidates & free), off_key, k, seen_languages=seen_languages)
    free[off_radar] = False

    candidates, key = _one_step_out(user, cat, themed & free, scores)
    stretch_key = _blend_theme_scores(key, theme_rel, candidates, THEME_BLEND_SECONDARY) if theme_rel is not None else key
    stretch = _mmr(cat, _ranked(stretch_key, candidates), stretch_key, k, seen_languages=seen_languages)

    return Lanes(
        optimal=[_card(user, cat, i, scores) for i in optimal],
        off_radar=[_card(user, cat, i, scores) for i in off_radar],
        stretch=[_card(user, cat, i, scores) for i in stretch],
        watchlist=[_card(user, cat, i, scores) for i in watchlist],
        new_releases=[_card(user, cat, i, release_scores, release=_release_note(user, cat, i)) for i in new_releases],
    )


def _capped(cat: Catalog, ranked: np.ndarray) -> list[int]:
    """The best SURPRISE_POOL rows with at most MAX_PER_DIRECTOR per director and MAX_PER_DECADE per decade."""
    directors = cat.df["director_names"].gather(ranked).to_list()
    decades = cat.df["year"].to_numpy()[ranked] // 10
    per_director: dict[str, int] = {}
    per_decade: dict[int, int] = {}
    pool: list[int] = []
    for i, names, decade in zip(ranked.tolist(), directors, decades.tolist()):
        if per_decade.get(decade, 0) >= MAX_PER_DECADE:
            continue
        if any(per_director.get(n, 0) >= MAX_PER_DIRECTOR for n in names or []):
            continue
        per_decade[decade] = per_decade.get(decade, 0) + 1
        for name in names or []:
            per_director[name] = per_director.get(name, 0) + 1
        pool.append(i)
        if len(pool) == SURPRISE_POOL:
            break
    return pool


def surprise(
    user: UserVector,
    cat: Catalog,
    filters: Filters | None = None,
    seed: int | None = None,
    mode: Literal["affine", "stretch"] = "affine",
    *,
    actor_tconsts: set[str] | None = None,
) -> RecommendationCard | None:
    filters = filters or Filters()
    mask = _mask(user, cat, filters, actor_tconsts=actor_tconsts) & _recommendable(cat)
    themed, themed_wide = _theme_masks(cat, filters, mask)
    scores = score(user, cat)
    if mode == "stretch":
        candidates, key = _one_step_out(user, cat, themed, scores)
    else:
        candidates, key = _off_radar(user, cat, themed_wide)
        if not candidates.any():
            candidates, key = themed, scores
    if not candidates.any():
        return None
    pool = _capped(cat, _ranked(key, candidates))
    weights = np.exp((key[pool] - key[pool].max()) / SURPRISE_TEMPERATURE)
    pick = np.random.default_rng(seed).choice(len(pool), p=weights / weights.sum())
    return _card(user, cat, pool[pick], scores)


_SIMILAR_CACHE_LIMIT = 512
_SIMILAR_DOC_CHUNK = 8192


def _get_similar_index(cat: Catalog) -> dict:
    cached = getattr(cat, "_similar_index", None)
    n = cat.df.height
    if cached is not None and cached["n"] == n:
        return cached
    M32 = cat.M.astype(np.float32)
    m_norms = np.linalg.norm(M32, axis=1)
    svd_norms = np.linalg.norm(cat.svd, axis=1)
    d_norms = np.zeros(n, dtype=np.float32)
    if cat.D.shape[0] == n and cat.D.any():
        for start in range(0, n, _SIMILAR_DOC_CHUNK):
            end = min(n, start + _SIMILAR_DOC_CHUNK)
            chunk = cat.D[start:end].astype(np.float32)
            d_norms[start:end] = np.linalg.norm(chunk, axis=1)
    genre_sets = [set(g or []) for g in cat.df["genres"].to_list()]
    cached = {
        "n": n,
        "M32": M32,
        "m_norms": m_norms,
        "svd_norms": svd_norms,
        "d_norms": d_norms,
        "genre_sets": genre_sets,
        "directors_col": cat.df["director_names"].to_list(),
        "tconsts_col": cat.df["tconst"].to_list(),
        "votes": cat.df["num_votes"].to_numpy(),
    }
    setattr(cat, "_similar_index", cached)
    return cached


def similar_films(tconst: str, cat: Catalog, k: int = 6) -> list[FilmCard]:
    """Return top-k films similar to `tconst` blending SVD, 7-axis tone, MiniLM doc, and genres."""
    if tconst not in cat.idx or k <= 0:
        return []

    cache: OrderedDict[tuple[str, int, int], list[FilmCard]] | None = getattr(cat, "_similar_cache", None)
    if cache is None:
        cache = OrderedDict()
        setattr(cat, "_similar_cache", cache)
    cache_key = (tconst, k, cat.df.height)
    if cache_key in cache:
        cache.move_to_end(cache_key)
        return list(cache[cache_key])

    idx_data = _get_similar_index(cat)
    i = cat.idx[tconst]
    n = idx_data["n"]
    votes = idx_data["votes"]

    cand_mask = np.ones(n, dtype=bool)
    cand_mask[i] = False
    rec_mask = cand_mask & (votes >= MIN_VOTES)
    if int(rec_mask.sum()) >= k:
        cand_mask = rec_mask

    M32 = idx_data["M32"]
    m_norms = idx_data["m_norms"]
    m_i_norm = float(m_norms[i])
    if m_i_norm > 0:
        axis_sim = (M32 @ M32[i]) / (np.where(m_norms > 0, m_norms, 1.0) * m_i_norm)
    else:
        axis_sim = np.zeros(n, dtype=np.float32)

    svd_norms = idx_data["svd_norms"]
    svd_i_norm = float(svd_norms[i])
    has_svd_i = svd_i_norm > 0
    if has_svd_i:
        svd_sim = (cat.svd @ cat.svd[i]) / (np.where(svd_norms > 0, svd_norms, 1.0) * svd_i_norm)
    else:
        svd_sim = np.zeros(n, dtype=np.float32)

    d_norms = idx_data["d_norms"]
    d_i_norm = float(d_norms[i]) if i < len(d_norms) else 0.0
    if d_i_norm > 0 and cat.D.shape[0] == n:
        q_doc = cat.D[i].astype(np.float32)
        doc_dots = np.zeros(n, dtype=np.float32)
        for start in range(0, n, _SIMILAR_DOC_CHUNK):
            end = min(n, start + _SIMILAR_DOC_CHUNK)
            doc_dots[start:end] = cat.D[start:end].astype(np.float32) @ q_doc
        doc_sim = doc_dots / (np.where(d_norms > 0, d_norms, 1.0) * d_i_norm)
    else:
        doc_sim = np.zeros(n, dtype=np.float32)

    genre_sets = idx_data["genre_sets"]
    g_i = genre_sets[i]
    if g_i:
        genre_sim = np.array(
            [len(g_i & g_j) / len(g_i | g_j) if g_j else 0.0 for g_j in genre_sets],
            dtype=np.float32,
        )
    else:
        genre_sim = np.zeros(n, dtype=np.float32)

    fallback_blend = 0.45 * axis_sim + 0.35 * doc_sim + 0.20 * genre_sim
    if has_svd_i:
        svd_blend = 0.50 * svd_sim + 0.25 * axis_sim + 0.15 * doc_sim + 0.10 * genre_sim
        sim = np.where(svd_norms > 0, svd_blend, fallback_blend)
    else:
        sim = fallback_blend

    rows = np.flatnonzero(cand_mask)
    rows = rows[np.argsort(-sim[rows], kind="stable")]

    directors_col = idx_data["directors_col"]
    tconsts_col = idx_data["tconsts_col"]
    per_director: dict[str, int] = {}
    picked: list[int] = []
    picked_set: set[int] = set()

    for r in rows.tolist():
        names = directors_col[r] or []
        if any(per_director.get(name, 0) >= MAX_PER_DIRECTOR for name in names):
            continue
        for name in names:
            per_director[name] = per_director.get(name, 0) + 1
        picked.append(r)
        picked_set.add(r)
        if len(picked) >= k:
            break

    if len(picked) < k:
        for r in rows.tolist():
            if r not in picked_set:
                picked.append(r)
                if len(picked) >= k:
                    break

    result = [cat.card(tconsts_col[r]) for r in picked]
    cache[cache_key] = result
    while len(cache) > _SIMILAR_CACHE_LIMIT:
        cache.popitem(last=False)
    return list(result)
