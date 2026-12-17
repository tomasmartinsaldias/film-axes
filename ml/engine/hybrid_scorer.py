"""Hybrid score (doc 4 §4.3): axis affinity, 64-factor SVD collaborative signal, IMDb quality floor,
polarization bonus and crew familiarity across five roles.

The weights are module constants read on every call: ml/eval can run ablations or tune them by updating `WEIGHTS`
(which also reaches `rank_candidates`, whose signature is fixed) or by passing `weights` to `score`.
"""

from collections.abc import Mapping

import numpy as np

from contracts.schemas import UserVector
from ml.engine.catalog import CREW_ROLES, Catalog

WEIGHTS = {"w1": 0.30, "w2": 0.80, "w3": 0.12, "w4": 0.0, "w5": 0.10}  # D-122, D-135, D-138, D-144
COLDSTART_WEIGHTS = {"w1": 0.95, "w2": 0.15, "w3": 0.12, "w4": 0.0, "w5": 0.10}  # D-167
WARM_RATINGS_THRESHOLD = 10  # D-176: positive likes needed to reach full WEIGHTS in coldstart
POSITIVE_RATING_FLOOR = 3.0  # D-176: ratings below this (e.g. 0.5* dislikes) do not count as positive signal
MIN_VOTES = 5000  # recommendable floor (D-72), also used to normalize the collaborative signal
ALIGNED = 0.25  # u·m/7 above this is real alignment: polarization bonus and consensus deviation
FAMILIARITY_TAU = 2.0  # shrinkage of crew familiarity, in films (D-135)
_UNSET = object()


def axis_affinity(user: UserVector, cat: Catalog) -> np.ndarray:
    """(N,) u·m/7, in [-1, 1]."""
    return cat.M @ np.array(user.u, dtype=np.float32) / 7


def user_weights(user: UserVector) -> dict[str, float]:
    """Effective hybrid weights, linearly interpolating COLDSTART_WEIGHTS -> WEIGHTS over 0..10 positive likes (D-176)."""
    if user.source != "coldstart":
        return dict(WEIGHTS)
    n_pos = sum(1 for v in user.ratings.values() if v >= POSITIVE_RATING_FLOOR)
    if n_pos <= 0:
        return dict(COLDSTART_WEIGHTS)
    if n_pos >= WARM_RATINGS_THRESHOLD:
        return dict(WEIGHTS)
    t = n_pos / WARM_RATINGS_THRESHOLD
    return {k: (1.0 - t) * COLDSTART_WEIGHTS[k] + t * WEIGHTS[k] for k in WEIGHTS}


def svd_inputs(user: UserVector, cat: Catalog) -> tuple[np.ndarray, np.ndarray]:
    """(rows, values) fed to the SVD signal: positive ratings in coldstart (fallback to anchors_pool), or user.ratings/anchors_pool."""
    if user.ratings:
        if user.source == "coldstart":
            pairs = [
                (cat.idx[t], v)
                for t, v in user.ratings.items()
                if t in cat.idx and v >= POSITIVE_RATING_FLOOR
            ]
        else:
            pairs = [(cat.idx[t], v) for t, v in user.ratings.items() if t in cat.idx]
    else:
        pairs = []
    if not pairs and (user.source == "coldstart" or not user.ratings):
        pairs = [(cat.idx[t], 1.0) for t in dict.fromkeys(user.anchors_pool) if t in cat.idx]
    if not pairs:
        return np.empty(0, dtype=int), np.empty(0, dtype=np.float32)
    rows, values = zip(*pairs)
    return np.array(rows, dtype=int), np.array(values, dtype=np.float32)


def svd_user_vector(user: UserVector, cat: Catalog) -> np.ndarray | None:
    """(64,) SVD64 latent user vector via fold-in; None when there are no inputs."""
    rows, values = svd_inputs(user, cat)
    if not len(rows):
        return None
    return (values @ cat.svd[rows]).astype(np.float32)


def collaborative(user: UserVector, cat: Catalog) -> np.ndarray | None:
    """(N,) SVD collaborative signal in [-1, 1]; None when there are no inputs or no recommendable signal."""
    rows, values = svd_inputs(user, cat)
    if not len(rows):
        return None
    u_svd = (values @ cat.svd[rows]).astype(np.float64)
    s = (cat.svd @ u_svd).astype(np.float64)
    cand = cat.df["num_votes"].to_numpy() >= MIN_VOTES
    cand[rows] = False  # the input films themselves are never recommended by their own signal (as item-KNN)
    s[rows] = 0.0
    for t in user.seen:
        if (i := cat.idx.get(t)) is not None:
            cand[i] = False
    top = float(np.abs(s[cand]).max()) if cand.any() else 0.0
    return np.clip(s / top, -1, 1) if top > 0 else None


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
    signal: np.ndarray | None = _UNSET,  # type: ignore[assignment]
) -> np.ndarray:
    """(N,) scores; rows outside the hard-filter mask get -inf."""
    w = user_weights(user) if weights is None else weights
    affinity = axis_affinity(user, cat) if affinity is None else np.asarray(affinity, dtype=np.float64)
    if signal is _UNSET:
        signal = collaborative(user, cat)
    axis_weight, collab_weight = effective_weights(cat, signal, w)
    quality = 1 / (1 + np.exp(-cat.df["imdb_z"].to_numpy().astype(np.float64)))
    niche = np.linalg.norm(cat.M, axis=1) / np.sqrt(7) * (affinity > ALIGNED)
    scores = axis_weight * affinity + w["w3"] * quality + w["w4"] * niche
    if signal is not None:
        scores += collab_weight * signal
    if w.get("w5"):
        scores += w["w5"] * familiarity(user, cat)
    return scores if mask is None else np.where(mask, scores, -np.inf)
