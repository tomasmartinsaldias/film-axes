"""STUB (doc 4 §4.4, doc 5 §5.1): real hard filters and lanes; no MMR and no theme filter yet."""

from typing import Literal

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


def _nearest_anchors(user: UserVector, cat: Catalog, tconst: str) -> list[str]:
    pool = [t for t in dict.fromkeys(user.anchors_pool) if t in cat.idx and t != tconst]
    distance = np.linalg.norm(cat.M[[cat.idx[t] for t in pool]] - cat.M[cat.idx[tconst]], axis=1)
    return [pool[i] for i in np.argsort(distance, kind="stable")[:3]]


def _recency(user: UserVector) -> dict[str, float]:
    """r = 2^(-months / 12), counted from the newest watchlist entry (contracts §5)."""
    newest = max((w.added for w in user.watchlist if w.added), default=None)
    return {w.tconst: 2 ** (-(newest - w.added).days / 30.44 / 12) if w.added else 0.0 for w in user.watchlist}


def explain(user: UserVector, tconst: str, cat: Catalog) -> Explanation:
    m = cat.M[cat.idx[tconst]]
    match = np.maximum(np.array(user.u) * m, 0)
    share = match / match.sum() if match.sum() > 0 else np.zeros(7)
    u = np.array(user.u)
    product = u * m
    clashes = (product < 0) & (np.abs(u) >= 0.3) & (np.abs(m) >= 0.3)
    aligned = float(np.dot(user.u, m)) / 7 > 0.25
    return Explanation(
        contributions={axis: float(100 * s) for axis, s in zip(AXES, share)},
        anchors=[cat.card(t) for t in _nearest_anchors(user, cat, tconst)],
        consensus_deviation=aligned and cat.df["average_rating"][cat.idx[tconst]] < 7.2,
        contrasts=[AXES[k] for k in np.argsort(product, kind="stable") if clashes[k]],
    )


def _card(user: UserVector, cat: Catalog, i: int, scores: np.ndarray) -> RecommendationCard:
    tconst = cat.df["tconst"][i]
    return RecommendationCard(film=cat.card(tconst), score=float(scores[i]), explanation=explain(user, tconst, cat))


def rank_candidates(user: UserVector, cat: Catalog, filters: Filters | None = None, k: int = 10) -> Lanes:
    mask = _mask(user, cat, filters or Filters())
    scores = score(user, cat, mask)
    order = [int(i) for i in np.argsort(-scores, kind="stable") if mask[i]]
    quartile = cat.df["num_votes_quartile"].to_numpy()
    # sequential exclusion: watchlist, then optimal, off_radar and stretch; no film shows up twice
    bonus = {cat.idx[t]: 0.15 * r for t, r in _recency(user).items() if t in cat.idx}
    watchlist = sorted((i for i in order if i in bonus), key=lambda i: -(scores[i] + bonus[i]))[:k]
    shown = set(watchlist)
    optimal = [i for i in order if i not in shown][:k]
    shown.update(optimal)
    off_radar = [i for i in order if quartile[i] <= 2 and i not in shown][:k]
    shown.update(off_radar)
    # stub: next best; the real engine applies the "one step out" rule (doc 4 §4.4)
    stretch = [i for i in order if i not in shown][:k]
    lanes = {name: [_card(user, cat, i, scores) for i in rows]
             for name, rows in (("optimal", optimal), ("off_radar", off_radar),
                                ("stretch", stretch), ("watchlist", watchlist))}
    return Lanes(**lanes)


def surprise(
    user: UserVector,
    cat: Catalog,
    filters: Filters | None = None,
    seed: int | None = None,
    mode: Literal["affine", "stretch"] = "affine",
) -> RecommendationCard | None:
    # stub: top 20 without director/decade caps, and "stretch" behaves as "affine" (doc 4 §4.4)
    lanes = rank_candidates(user, cat, filters, k=20)
    pool = lanes.off_radar or lanes.optimal
    if not pool:
        return None
    weights = np.exp(np.array([c.score for c in pool]) / 0.1)
    return pool[np.random.default_rng(seed).choice(len(pool), p=weights / weights.sum())]
