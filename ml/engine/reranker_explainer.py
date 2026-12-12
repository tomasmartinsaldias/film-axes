"""STUB (doc 4 §4.4, doc 5 §5.1): real hard filters and lanes; no MMR and no theme filter yet."""

import numpy as np
import polars as pl

from contracts.schemas import AXES, Explanation, Filters, Lanes, RecommendationCard, UserVector
from ml.engine.catalog import Catalog
from ml.engine.hybrid_scorer import score


def _mask(user: UserVector, cat: Catalog, filters: Filters) -> np.ndarray:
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


def explain(user: UserVector, tconst: str, cat: Catalog) -> Explanation:
    m = cat.M[cat.idx[tconst]]
    match = np.abs(np.array(user.u) * m)
    share = match / match.sum() if match.sum() > 0 else np.full(7, 1 / 7)
    aligned = float(np.dot(user.u, m)) / 7 > 0.25
    return Explanation(
        contributions={axis: float(100 * s) for axis, s in zip(AXES, share)},
        anchors=[cat.card(t) for t in user.anchors_pool if t in cat.idx and t != tconst][:3],
        consensus_deviation=aligned and cat.df["average_rating"][cat.idx[tconst]] < 7.2,
    )


def _card(user: UserVector, cat: Catalog, i: int, scores: np.ndarray) -> RecommendationCard:
    tconst = cat.df["tconst"][i]
    return RecommendationCard(film=cat.card(tconst), score=float(scores[i]), explanation=explain(user, tconst, cat))


def rank_candidates(user: UserVector, cat: Catalog, filters: Filters | None = None, k: int = 10) -> Lanes:
    mask = _mask(user, cat, filters or Filters())
    scores = score(user, cat, mask)
    order = [int(i) for i in np.argsort(-scores, kind="stable") if mask[i]]
    quartile = cat.df["num_votes_quartile"].to_numpy()
    optimal = order[:k]
    off_radar = [i for i in order if quartile[i] <= 2 and i not in optimal][:k]
    if user.source == "import":
        mode = "watchlist"
        wanted = {cat.idx[w.tconst] for w in user.watchlist if w.tconst in cat.idx}
        third = [i for i in order if i in wanted][:k]
    else:
        mode = "explore"
        used = set(optimal) | set(off_radar)
        third = [i for i in order if i not in used][:k]
    lanes = {name: [_card(user, cat, i, scores) for i in rows]
             for name, rows in (("optimal", optimal), ("off_radar", off_radar), ("third", third))}
    return Lanes(third_mode=mode, **lanes)


def surprise(
    user: UserVector, cat: Catalog, filters: Filters | None = None, seed: int | None = None
) -> RecommendationCard | None:
    lanes = rank_candidates(user, cat, filters, k=20)
    pool = lanes.off_radar or lanes.optimal
    if not pool:
        return None
    weights = np.exp(np.array([c.score for c in pool]) / 0.1)
    return pool[np.random.default_rng(seed).choice(len(pool), p=weights / weights.sum())]
