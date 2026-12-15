"""Hybrid score (doc 4 §4.3): axis affinity, item-KNN, IMDb quality floor, polarization bonus and crew
familiarity across five roles.

The weights are module constants read on every call: ml/eval can run ablations or tune them by updating `WEIGHTS`
(which also reaches `rank_candidates`, whose signature is fixed) or by passing `weights` to `score`.
"""

from collections.abc import Mapping

import numpy as np

from contracts.schemas import UserVector
from ml.engine.catalog import CREW_ROLES, Catalog

WEIGHTS = {"w1": 0.30, "w2": 0.40, "w3": 0.12, "w4": 0.0, "w5": 0.10}  # D-122, D-123, D-135, D-138
NEIGHBORS = 5  # best-matching anchors that make up the collaborative signal of a film
ALIGNED = 0.25  # u·m/7 above this is real alignment: polarization bonus and consensus deviation
FAMILIARITY_TAU = 2.0  # shrinkage of crew familiarity, in films (D-135)


def axis_affinity(user: UserVector, cat: Catalog) -> np.ndarray:
    """(N,) u·m/7, in [-1, 1]."""
    return cat.M @ np.array(user.u, dtype=np.float32) / 7


def collaborative(user: UserVector, cat: Catalog) -> np.ndarray | None:
    """(N,) item-KNN signal in [-1, 1]; None when the user's anchors have no neighbors at all.

    For each film, the mean of its NEIGHBORS highest similarities in the neighbor lists of the anchors (fewer if there
    are fewer anchors; a missing neighbor counts as 0). A large anchor pool therefore does not dilute the signal.
    """
    anchors = [cat.idx[t] for t in dict.fromkeys(user.anchors_pool) if t in cat.idx]
    if not anchors:
        return None
    rows = cat.knn[anchors].tocoo()
    if not rows.nnz:
        return None
    order = np.lexsort((-rows.data, rows.col))  # by film, best similarity first
    films, values = rows.col[order], rows.data[order]
    rank = np.arange(len(films)) - np.searchsorted(films, films)
    best = rank < NEIGHBORS
    total = np.bincount(films[best], weights=values[best], minlength=len(cat.idx))
    return np.clip(total / min(NEIGHBORS, len(anchors)), -1, 1)


def familiarity(user: UserVector, cat: Catalog, tau: float = FAMILIARITY_TAU) -> np.ndarray:
    """(N,) in [0, 1]: mean over the 5 crew roles of each film's max person familiarity seen/(seen+tau)."""
    n = len(cat.idx)
    seen = list(dict.fromkeys(cat.idx[t] for t in user.seen if t in cat.idx))
    if not seen:
        return np.zeros(n, dtype=np.float64)
    total = np.zeros(n, dtype=np.float64)
    for role in CREW_ROLES:
        films = cat.credits[role]
        if films.shape[1] == 0:
            continue
        seen_count = np.asarray(films[seen].sum(axis=0)).ravel()
        fam = seen_count / (seen_count + tau)
        total += np.asarray(films.multiply(fam[None, :]).max(axis=1).toarray()).ravel()
    return total / len(CREW_ROLES)


def effective_weights(
    cat: Catalog, signal: np.ndarray | None, weights: Mapping[str, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(N,) axis and collaborative weights: w2 goes to w1 where there is no collaborative history.

    That is every film without `movie_id`, or the whole catalog when the user has no signal. With w1 = 0 (the
    "no axes" ablation) nothing is moved, so the axes stay out.
    """
    w = WEIGHTS if weights is None else weights
    has_history = np.zeros(len(cat.idx), dtype=bool)
    if signal is not None:
        has_history = cat.df["movie_id"].is_not_null().to_numpy()
    moved = w["w2"] if w["w1"] else 0.0
    return np.where(has_history, w["w1"], w["w1"] + moved), np.where(has_history, w["w2"], 0.0)


def score(
    user: UserVector,
    cat: Catalog,
    mask: np.ndarray | None = None,
    *,
    weights: Mapping[str, float] | None = None,
    affinity: np.ndarray | None = None,
) -> np.ndarray:
    """(N,) scores; rows outside the hard-filter mask get -inf."""
    w = WEIGHTS if weights is None else weights
    affinity = axis_affinity(user, cat) if affinity is None else np.asarray(affinity, dtype=np.float64)
    signal = collaborative(user, cat)
    axis_weight, knn_weight = effective_weights(cat, signal, w)
    quality = 1 / (1 + np.exp(-cat.df["imdb_z"].to_numpy().astype(np.float64)))
    niche = np.linalg.norm(cat.M, axis=1) / np.sqrt(7) * (affinity > ALIGNED)
    scores = axis_weight * affinity + w["w3"] * quality + w["w4"] * niche
    if signal is not None:
        scores += knn_weight * signal
    if w.get("w5"):
        scores += w["w5"] * familiarity(user, cat)
    return scores if mask is None else np.where(mask, scores, -np.inf)
