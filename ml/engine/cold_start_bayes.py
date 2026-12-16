"""Adaptive duels with a Bayesian update (doc 4 §4.2).

Each duel is a TrueSkill-like match between two films: the latent preference is d·u + noise, with d = m_a − m_b.
Picking one film is a win; "both" or "neither" is a draw. The posterior is kept normal (assumed density filtering).
"""

from typing import Literal

import numpy as np
import polars as pl
from scipy.special import log_ndtr

from contracts.schemas import BayesState, UserVector
from ml.engine.catalog import Catalog

MIN_DUELS = 6  # the test cannot end early before this many answers
MAX_DUELS = 10
MAX_REFINE_DUELS = 20  # D-67: optional refinement cap when the user chooses "Seguir afinando"
NOISE_STD = 0.5  # sigma of the preference noise
DRAW_MARGIN = 0.3  # epsilon_0
TRACE_RATIO = 0.35  # tau: stop once trace(Sigma) falls to this share of the prior's


def cold_start_init(cat: Catalog) -> BayesState:
    return BayesState(mu=[0.0] * 7, sigma=cat.sigma0.tolist(), asked=[], liked=[])


def _difference(cat: Catalog, tconst_a: str, tconst_b: str) -> np.ndarray:
    return (cat.M[cat.idx[tconst_a]] - cat.M[cat.idx[tconst_b]]).astype(np.float64)


def cold_start_next(state: BayesState, cat: Catalog, max_duels: int = MAX_DUELS) -> str | None:
    """Unused pair pointing where the uncertainty is largest (max dᵀΣd); None when the test is over."""
    sigma = np.array(state.sigma)
    if len(state.asked) >= max_duels:
        return None
    # Early uncertainty stop only applies to the initial test; explicit refinement keeps asking up to max_duels.
    if max_duels <= MAX_DUELS and len(state.asked) >= MIN_DUELS and np.trace(sigma) <= TRACE_RATIO * np.trace(cat.sigma0):
        return None
    shown = set(state.asked) | set(state.skipped)
    asked_set = set(state.asked)
    bank_rows = list(cat.bank.select("pair_id", "target_axis", "tconst_a", "tconst_b").iter_rows())
    asked_axes = {axis for pair_id, axis, _, _ in bank_rows if pair_id in asked_set}
    unshown = [(pair_id, axis, a, b) for pair_id, axis, a, b in bank_rows if pair_id not in shown]
    if not unshown:
        return None
    unasked_axis_pairs = [row for row in unshown if row[1] not in asked_axes]
    pool = unasked_axis_pairs if unasked_axis_pairs else unshown

    best, best_variance = None, -np.inf
    for pair_id, _, a, b in pool:
        d = _difference(cat, a, b)
        variance = d @ sigma @ d
        if variance > best_variance:  # ties keep bank order
            best, best_variance = pair_id, variance
    return best


def _log_pdf(x: float) -> float:
    return -0.5 * x * x - 0.5 * np.log(2 * np.pi)


def _win_moments(mean: float, std: float) -> tuple[float, float]:
    """(v, w) for a preference truncated above the draw margin."""
    t = (mean - DRAW_MARGIN) / std
    v = np.exp(_log_pdf(t) - log_ndtr(t))  # log space: Φ(t) underflows for very surprising answers
    return v, v * (v + t)


def _draw_moments(mean: float, std: float) -> tuple[float, float]:
    """(v, w) for a preference truncated inside the margin. Expects mean >= 0 (both bounds in the accurate tail)."""
    low, high = (-DRAW_MARGIN - mean) / std, (DRAW_MARGIN - mean) / std
    log_z = log_ndtr(high) + np.log1p(-np.exp(log_ndtr(low) - log_ndtr(high)))
    pdf_low, pdf_high = np.exp(_log_pdf(low) - log_z), np.exp(_log_pdf(high) - log_z)
    v = pdf_low - pdf_high
    return v, v * v + high * pdf_high - low * pdf_low


def _posterior(mu: np.ndarray, sigma: np.ndarray, d: np.ndarray, draw: bool) -> tuple[np.ndarray, np.ndarray]:
    """Moment-matched normal after seeing that d·u + noise is above the margin (win) or inside it (draw)."""
    if draw and d @ mu < 0:
        d = -d  # a draw is symmetric in d
    direction = sigma @ d
    variance = max(d @ direction, 0.0) + NOISE_STD**2
    std = np.sqrt(variance)
    v, w = (_draw_moments if draw else _win_moments)(d @ mu, std)
    new_sigma = sigma - np.outer(direction, direction) * w / variance
    return mu + direction * v / std, (new_sigma + new_sigma.T) / 2


def cold_start_update(
    state: BayesState,
    pair_id: str,
    choice: Literal["a", "b", "both", "neither", "skip"],
    seen: list[str],
    cat: Catalog,
) -> BayesState:
    if pair_id not in cat.bank["pair_id"]:
        raise ValueError(f"unknown pair_id: {pair_id}")
    new = state.model_copy(deep=True)
    new.seen = list(dict.fromkeys(state.seen + seen))
    if pair_id in state.asked or pair_id in state.skipped:
        return new
    if choice == "skip":  # no information: not having seen a film is not modelled
        new.skipped.append(pair_id)
        return new
    pair = cat.bank.row(by_predicate=pl.col("pair_id") == pair_id, named=True)
    a, b = pair["tconst_a"], pair["tconst_b"]
    new.asked.append(pair_id)
    new.liked += {"a": [a], "b": [b], "both": [a, b], "neither": []}[choice]
    d = _difference(cat, a, b)
    mu, sigma = _posterior(
        np.array(state.mu), np.array(state.sigma), -d if choice == "b" else d, draw=choice in ("both", "neither")
    )
    new.mu, new.sigma = mu.tolist(), sigma.tolist()
    return new


def cold_start_result(state: BayesState) -> UserVector:
    return UserVector(
        u=np.clip(state.mu, -1, 1).tolist(),
        source="coldstart",
        anchors_pool=state.liked,
        seen=state.seen,
    )
