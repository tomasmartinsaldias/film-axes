"""Simulated cold start (doc 7 §7.2): RMSE of u after each duel, adaptive selection against a fixed order.

The simulated person answers with the noise model of doc 4 §4.2 around their "real" vector, which is the one the app
builds from their whole MovieLens history.
"""

import numpy as np

from ml.engine import cold_start_bayes as bayes
from ml.engine.catalog import Catalog

from .harness import SEED

STEPS = bayes.MAX_DUELS


def fixed_order(cat: Catalog) -> list[str]:
    """One pair per axis in turn, in bank order."""
    by_axis: dict[str, list[str]] = {}
    for pair_id, axis in cat.bank.select("pair_id", "target_axis").iter_rows():
        by_axis.setdefault(axis, []).append(pair_id)
    longest = max(map(len, by_axis.values()))
    return [pairs[i] for i in range(longest) for pairs in by_axis.values() if i < len(pairs)]


def simulate(cat: Catalog, true_vectors: list[np.ndarray], seed: int = SEED) -> dict:
    """RMSE by step (1 to 10) for both selections, with common random answers per user and pair."""
    pairs = {p: (a, b) for p, a, b in cat.bank.select("pair_id", "tconst_a", "tconst_b").iter_rows()}
    position = {p: i for i, p in enumerate(pairs)}
    order = fixed_order(cat)
    errors = {"adaptive": np.zeros((len(true_vectors), STEPS)), "fixed": np.zeros((len(true_vectors), STEPS))}
    duels = []
    for n, truth in enumerate(true_vectors):
        noise = np.random.default_rng([seed, n]).normal(0, bayes.NOISE_STD, len(pairs))
        for name in errors:
            state = bayes.cold_start_init(cat)
            for step in range(STEPS):
                pair_id = bayes.cold_start_next(state, cat) if name == "adaptive" else order[step]
                if pair_id is not None:  # once the adaptive test ends, the estimate stays
                    a, b = pairs[pair_id]
                    d = (cat.M[cat.idx[a]] - cat.M[cat.idx[b]]).astype(np.float64)
                    preference = d @ truth + noise[position[pair_id]]
                    choice = ("a" if preference > bayes.DRAW_MARGIN
                              else "b" if preference < -bayes.DRAW_MARGIN else "both")
                    state = bayes.cold_start_update(state, pair_id, choice, [], cat)
                error = np.array(bayes.cold_start_result(state).u) - truth
                errors[name][n, step] = np.sqrt(np.mean(error**2))
            if name == "adaptive":
                duels.append(len(state.asked))
    return {
        "rmse_by_step": {name: [round(float(x), 4) for x in e.mean(axis=0)] for name, e in errors.items()},
        "rmse_prior": round(float(np.mean([np.sqrt(np.mean(t**2)) for t in true_vectors])), 4),
        "median_duels_adaptive": float(np.median(duels)),
    }
