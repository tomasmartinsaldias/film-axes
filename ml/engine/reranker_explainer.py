"""Lanes, MMR diversity, "Sorprendeme" and explanations (doc 4 §4.4, doc 5 §5.1)."""

from collections import Counter
from collections.abc import Mapping
from typing import Literal

import numpy as np
import polars as pl
from scipy.stats import rankdata

from contracts.schemas import AXES, Explanation, FilmCard, Filters, Lanes, RecommendationCard, ReleaseNote, UserVector
from ml.engine.catalog import CREW_ROLES, Catalog
from ml.engine.hybrid_scorer import ALIGNED, MIN_VOTES, axis_affinity, collaborative, effective_weights, familiarity, score, svd_inputs
from ml.engine.text_encoder_onnx import encode_texts

THEME_FILMS = 300  # closest films to the theme: optimal and stretch
THEME_FILMS_OFF_RADAR = 1000

EXPLAIN_MIN_STARS = 3.5  # rated films below this never explain a recommendation
MIN_HISTORY = 10  # recognized seen films needed to define a personal radar
OFF_RADAR_QUALITY_QUANTILE = 0.25  # imdb_z floor, over the recommendable films
OFF_RADAR_VOTES_QUANTILE = 0.25  # lowest votes threshold, so the lane does not empty for niche histories
NOVELTY_WEIGHT = 0.05  # bonus for decades and genres the person barely watched

MMR_LAMBDA = 0.7  # relevance against similarity to the films already picked
MMR_POOL = 200
SIMILARITY = {"director": 0.5, "decade": 0.2, "tone": 0.3}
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
NEW_RELEASES_WEIGHTS = {  # D-145: percentiles within user's release candidates
    "votes": 0.30,
    "familiarity": 0.30,
    "quality": 0.15,
    "svd": 0.20,
    "axes": 0.05,
}


def _mask(user: UserVector, cat: Catalog, filters: Filters) -> np.ndarray:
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
    return cat.df.select(expr.fill_null(False)).to_series().to_numpy()


def _theme_masks(cat: Catalog, filters: Filters, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Narrow `mask` to the films closest to the theme: (for optimal and stretch, for off_radar).

    Without doc_minilm.npy (D all zeros) there is nothing to compare against, so the theme is ignored.
    """
    theme = (filters.theme or "").strip()
    if not theme or not cat.D.any():
        return mask, mask
    similarity = cat.D.astype(np.float32) @ encode_texts([theme])[0]
    rows = np.flatnonzero(mask)
    rows = rows[np.argsort(-similarity[rows], kind="stable")]
    narrow, wide = np.zeros_like(mask), np.zeros_like(mask)
    narrow[rows[:THEME_FILMS]] = True
    wide[rows[:THEME_FILMS_OFF_RADAR]] = True
    return narrow, wide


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


def _off_radar(user: UserVector, cat: Catalog, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(candidates, order key): films less voted than what the person usually watches (D-71)."""
    votes = cat.df["num_votes"].to_numpy()
    recommendable = _recommendable(cat)
    history = [cat.idx[t] for t in dict.fromkeys(user.seen) if t in cat.idx]
    key = axis_affinity(user, cat).astype(np.float64)
    if len(history) >= MIN_HISTORY:
        lowest = np.quantile(votes[recommendable], OFF_RADAR_VOTES_QUANTILE) if recommendable.any() else 0
        threshold = max(np.median(votes[history]), lowest)
        key += NOVELTY_WEIGHT * _rarity(cat, history)
    else:
        threshold = np.median(votes[recommendable]) if recommendable.any() else 0
    imdb_z = cat.df["imdb_z"].to_numpy()
    floor = np.quantile(imdb_z[recommendable], OFF_RADAR_QUALITY_QUANTILE) if recommendable.any() else 0
    return mask & recommendable & (votes < threshold) & (imdb_z >= floor), key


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
    axis_weight, _ = effective_weights(cat, collaborative(user, cat))
    real = cat.M * np.array(user.u, dtype=np.float32)
    return candidates, scores - axis_weight * np.where(broken, real, 0).sum(axis=1) / 7


def _mmr(cat: Catalog, ranked: np.ndarray, key: np.ndarray, k: int) -> list[int]:
    """Pick k of the best rows, penalizing shared director, decade and tone with the ones already picked."""
    pool = ranked[: max(MMR_POOL, k)]
    if not len(pool):
        return []
    relevance = key[pool] - key[pool].min()
    relevance = relevance / relevance.max() if relevance.max() > 0 else np.ones(len(pool))
    directors = [set(names or []) for names in cat.df["director_names"].gather(pool).to_list()]
    decades = cat.df["year"].to_numpy()[pool] // 10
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
    return Explanation(
        contributions={axis: float(100 * s) for axis, s in zip(AXES, share)},
        anchors=[cat.card(t) for t in _nearest_anchors(user, cat, tconst)],
        consensus_deviation=aligned and rating < 7.2,
        contrasts=[AXES[k] for k in np.argsort(product, kind="stable") if clashes[k]],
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


def rank_candidates(user: UserVector, cat: Catalog, filters: Filters | None = None, k: int = 10) -> Lanes:
    filters = filters or Filters()
    mask = _mask(user, cat, filters)
    scores = score(user, cat)
    recommendable = _recommendable(cat)
    themed, themed_wide = _theme_masks(cat, filters, mask & recommendable)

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

    # D-145: optimal drops pre-2023 films without MovieLens
    optimal_eligible = cat.df["movie_id"].is_not_null().to_numpy() | (cat.df["year"].to_numpy() >= NEW_RELEASES_MIN_YEAR)
    bins = _popularity_bins(cat)
    target = _target_mix(user, cat, bins)
    if target is not None:
        optimal = _calibrated(cat, scores, themed & optimal_eligible & free, target, bins, k)
    else:
        optimal = _mmr(cat, _ranked(scores, themed & optimal_eligible & free), scores, k)
    free[optimal] = False

    new_releases, release_scores = _new_releases(user, cat, mask & free, k)
    free[new_releases] = False

    candidates, key = _off_radar(user, cat, themed_wide)
    off_radar = _mmr(cat, _ranked(key, candidates & free), key, k)
    free[off_radar] = False

    candidates, key = _one_step_out(user, cat, themed & free, scores)
    stretch = _mmr(cat, _ranked(key, candidates), key, k)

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
) -> RecommendationCard | None:
    filters = filters or Filters()
    mask = _mask(user, cat, filters) & _recommendable(cat)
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


def similar_films(tconst: str, cat: Catalog, k: int = 6) -> list[FilmCard]:
    """Return top-k films similar to `tconst` blending SVD, 7-axis tone, MiniLM doc, and genres."""
    if tconst not in cat.idx or k <= 0:
        return []
    i = cat.idx[tconst]
    n = cat.df.height
    votes = cat.df["num_votes"].to_numpy()

    cand_mask = np.ones(n, dtype=bool)
    cand_mask[i] = False
    rec_mask = cand_mask & (votes >= MIN_VOTES)
    if int(rec_mask.sum()) >= k:
        cand_mask = rec_mask

    M32 = cat.M.astype(np.float32)
    m_norms = np.linalg.norm(M32, axis=1)
    m_i_norm = float(m_norms[i])
    if m_i_norm > 0:
        axis_sim = (M32 @ M32[i]) / (np.where(m_norms > 0, m_norms, 1.0) * m_i_norm)
    else:
        axis_sim = np.zeros(n, dtype=np.float32)

    svd_norms = np.linalg.norm(cat.svd, axis=1)
    svd_i_norm = float(svd_norms[i])
    has_svd_i = svd_i_norm > 0
    if has_svd_i:
        svd_sim = (cat.svd @ cat.svd[i]) / (np.where(svd_norms > 0, svd_norms, 1.0) * svd_i_norm)
    else:
        svd_sim = np.zeros(n, dtype=np.float32)

    if cat.D.any():
        D32 = cat.D.astype(np.float32)
        d_norms = np.linalg.norm(D32, axis=1)
        d_i_norm = float(d_norms[i])
        if d_i_norm > 0:
            doc_sim = (D32 @ D32[i]) / (np.where(d_norms > 0, d_norms, 1.0) * d_i_norm)
        else:
            doc_sim = np.zeros(n, dtype=np.float32)
    else:
        doc_sim = np.zeros(n, dtype=np.float32)

    all_genres = cat.df["genres"].to_list()
    g_i = set(all_genres[i] or [])
    if g_i:
        genre_sim = np.array(
            [
                len(g_i & set(g_j or [])) / len(g_i | set(g_j or []))
                if g_j
                else 0.0
                for g_j in all_genres
            ],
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

    directors_col = cat.df["director_names"].to_list()
    tconsts_col = cat.df["tconst"].to_list()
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

    return [cat.card(tconsts_col[r]) for r in picked]
