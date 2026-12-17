"""Stage cut of the viewer's diary, detected from the data (D-234).

The series is indexed by films logged, not by calendar months: taste evolves with experience
(McAuley & Leskovec 2013), and the logging volume varies by period. Change points come from PELT
(Killick, Fearnhead & Eckley 2012) with a Gaussian mean-change cost, implemented in numpy. A candidate
is accepted when at least two indicators agree on it independently and it survives a permutation placebo.
"""

from dataclasses import dataclass, field
from datetime import date
from math import log

import numpy as np

from contracts.schemas import EvidenceFact, EvidenceFilm, HistoryItem
from ml.engine.catalog import Catalog

INDICATORS = ("rating", "release_year", "review_length", "rewatch", "vote_percentile", "rated")
# A cut voted by a taste indicator moves the current stage. Logging-habit cuts (starting or stopping to write,
# rate or rewatch) are reported as facts of their own: they speak of the relation with cinema, and of personal
# times, but comparing ratings across them says nothing about taste (D-234).
TASTE = frozenset({"rating", "release_year", "vote_percentile"})
HABIT = frozenset({"review_length", "rewatch", "rated"})
_LABELS = {
    "rating": "mean rating",
    "release_year": "mean release year",
    "review_length": "mean log review length",
    "rewatch": "rewatch rate",
    "vote_percentile": "mean vote percentile",
    "rated": "share of entries rated",
}
_MIN_COVERAGE = 0.5
_TOP_CANDIDATES = 4


@dataclass
class CutResult:
    accepted: bool
    cut_index: int | None  # index in the ordered series of the first film of the current stage
    cut_date: date | None
    candidates: list[dict]
    indicators_used: list[str]
    n_films: int
    reason: str  # accepted, habit_only, no_candidates, no_agreement, placebo, too_short
    order: list[int] = field(default_factory=list, repr=False)  # positions in `history`, in series order


# --------------------------------------------------------------------------- PELT


def _cumsums(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    S = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
    Q = np.concatenate([[0.0], np.cumsum((X**2).sum(axis=1))])
    return S, Q


def _cost(S: np.ndarray, Q: np.ndarray, a, b) -> np.ndarray:
    """Sum of squared deviations from the segment mean, summed over columns; a may be an array."""
    a = np.asarray(a)
    seg = S[b] - S[a]
    return (Q[b] - Q[a]) - (seg**2).sum(axis=-1) / (b - a)


def pelt(X: np.ndarray, penalty: float, min_size: int) -> list[int]:
    """Optimal segmentation under cost + penalty per segment; returns the change points (sorted)."""
    n = len(X)
    if n < 2 * min_size:
        return []
    S, Q = _cumsums(X)
    F = np.full(n + 1, np.inf)
    F[0] = 0.0
    last = np.zeros(n + 1, dtype=int)
    live = {0}  # candidate last change points still worth considering
    pruned: dict[int, list[int]] = {}  # time from which each pruned candidate is dropped
    for t in range(min_size, n + 1):
        live.difference_update(pruned.pop(t, ()))
        cand = np.array(sorted(s for s in live if t - s >= min_size))
        if cand.size == 0:
            continue
        vals = F[cand] + _cost(S, Q, cand, t)
        k = int(np.argmin(vals))
        F[t], last[t] = vals[k] + penalty, cand[k]
        # PELT pruning (K = 0 for this cost): s is dominated by t as last change point, but only for
        # T >= t + min_size, where (t, T) is a valid segment; before that s must stay a candidate
        pruned.setdefault(t + min_size, []).extend(int(s) for s, v in zip(cand, vals) if v > F[t])
        live.add(t)
    cuts, t = [], n
    while t > 0:
        t = int(last[t])
        if t > 0:
            cuts.append(t)
    return sorted(cuts)


def _gain(S: np.ndarray, Q: np.ndarray, a: int, k: int, b: int) -> float:
    return float(_cost(S, Q, a, b) - _cost(S, Q, a, k) - _cost(S, Q, k, b))


PLACEBO_BLOCK = 10  # films per block: diaries have runs (marathons, festivals), so single films are not exchangeable


def _block_orders(L: int, n_perm: int, rng: np.random.Generator, block: int) -> np.ndarray:
    starts = np.arange(0, L, block)
    out = np.empty((n_perm, L), dtype=int)
    for i in range(n_perm):
        out[i] = np.concatenate([np.arange(s, min(s + block, L)) for s in rng.permutation(starts)])
    return out


def _placebo_p(X: np.ndarray, k: int, min_size: int, n_perm: int, rng: np.random.Generator,
               block: int = PLACEBO_BLOCK) -> float:
    """Block-permutation p-value for the gain of splitting the span X at k (local index)."""
    L = len(X)
    S, Q = _cumsums(X)
    observed = _gain(S, Q, 0, k, L)
    order = _block_orders(L, n_perm, rng, block)
    Sp = np.concatenate([np.zeros((n_perm, 1, X.shape[1])), np.cumsum(X[order], axis=1)], axis=1)
    ks = np.arange(min_size, L - min_size + 1)
    left = Sp[:, ks, :]
    right = Sp[:, [L], :] - left
    split = ((left**2).sum(-1) / ks + (right**2).sum(-1) / (L - ks)).max(axis=1)
    total = (Sp[:, L, :] ** 2).sum(-1) / L
    perm_max = split - total  # = max over splits of cost(0, L) - cost(0, k) - cost(k, L)
    return (1 + int((perm_max >= observed - 1e-9).sum())) / (1 + n_perm)


# --------------------------------------------------------------------------- series


def _film_date(h: HistoryItem) -> date | None:
    # logged_date is a bulk back-fill day for many films (joined Letterboxd), so it is not a viewing date
    return h.watched_date


def _raw_series(history: list[HistoryItem], cat: Catalog) -> tuple[list[int], dict[str, np.ndarray]]:
    rows = []
    for pos, h in enumerate(history):
        d = _film_date(h)
        if d is None or h.tconst not in cat.idx:
            continue
        rows.append((d, pos))
    rows.sort(key=lambda r: r[0])  # stable: ties keep the diary order
    order = [pos for _, pos in rows]
    if not order:
        return [], {}
    ci = np.array([cat.idx[history[p].tconst] for p in order])
    votes = np.log(np.maximum(cat.df["num_votes"].to_numpy()[ci].astype(float), 1.0))
    ranks = (np.searchsorted(np.sort(votes), votes, "left") + np.searchsorted(np.sort(votes), votes, "right") - 1) / 2
    raw = {
        "rating": np.array([np.nan if history[p].rating is None else history[p].rating for p in order], float),
        "release_year": cat.df["year"].to_numpy()[ci].astype(float),
        "review_length": np.array([np.log1p(len(history[p].review or "")) for p in order], float),
        # one point per film at its latest diary date: "rewatch" = share of those last viewings that were rewatches
        "rewatch": np.array([float(history[p].rewatch) for p in order]),
        "vote_percentile": ranks / max(len(order) - 1, 1),
        "rated": np.array([float(history[p].rating is not None) for p in order]),
    }
    return order, raw


def _standardize(raw: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    used, cols = [], []
    for name in INDICATORS:
        v = raw[name]
        present = ~np.isnan(v)
        if present.mean() < _MIN_COVERAGE:
            continue
        sd = np.std(v[present])
        if sd == 0:
            continue
        z = np.where(present, (v - np.mean(v[present])) / sd, 0.0)
        used.append(name)
        cols.append(z)
    return used, (np.column_stack(cols) if cols else np.zeros((len(raw["rating"]), 0)))


def _rated_both_sides(rating: np.ndarray, a: int, k: int, b: int) -> bool:
    """Missing ratings are imputed with the mean: a long unrated run must not vote as a taste change."""
    return bool((~np.isnan(rating[a:k])).mean() >= _MIN_COVERAGE and (~np.isnan(rating[k:b])).mean() >= _MIN_COVERAGE)


def _means(v: np.ndarray) -> float | None:
    return None if np.isnan(v).all() else round(float(np.nanmean(v)), 3)


def detect_cut(
    history: list[HistoryItem],
    cat: Catalog,
    *,
    min_size: int = 40,
    agree_window: int = 20,
    n_perm: int = 200,
    alpha: float = 0.05,
    penalty_scale: float = 2.0,
    seed: int = 0,
) -> CutResult:
    order, raw = _raw_series(history, cat)
    n = len(order)
    if n < 2 * min_size:
        return CutResult(False, None, None, [], [], n, "too_short", order)
    used, X = _standardize(raw)
    if not used:
        return CutResult(False, None, None, [], [], n, "no_candidates", order)

    # Taste and logging habit are segmented separately: mixed in one detector, the per-change penalty grows
    # with every indicator and habit columns dilute taste changes (and vice versa)
    rng = np.random.default_rng(seed)
    dates = [_film_date(history[p]) for p in order]
    candidates = []
    for group, members in (("taste", TASTE), ("habit", HABIT)):
        cols = [j for j, name in enumerate(used) if name in members]
        if len(cols) < 2:  # agreement needs two indicators of the group
            continue
        names = [used[j] for j in cols]
        Xg = X[:, cols]
        cuts = pelt(Xg, penalty_scale * len(cols) * log(n), min_size)
        univariate = {used[j]: pelt(X[:, [j]], penalty_scale * log(n), min_size) for j in cols}
        bounds = [0, *cuts, n]
        for i, k in enumerate(cuts):
            a, b = bounds[i], bounds[i + 2]
            agreeing = [name for name in names if any(abs(c - k) <= agree_window for c in univariate[name])
                        and (name != "rating" or _rated_both_sides(raw["rating"], a, k, b))]
            p = _placebo_p(Xg[a:b], k - a, min_size, n_perm, rng)
            candidates.append({
                "type": group,
                "index": k,
                "date": dates[k],
                "indicators_agreeing": agreeing,
                "p_value": round(p, 4),
                "accepted": len(agreeing) >= 2 and p < alpha,
                "before": {name: _means(raw[name][a:k]) for name in INDICATORS},
                "after": {name: _means(raw[name][k:b]) for name in INDICATORS},
            })
    if not candidates:
        return CutResult(False, None, None, [], used, n, "no_candidates", order)
    candidates.sort(key=lambda c: (c["index"], c["type"]))

    taste_cuts = [c for c in candidates if c["accepted"] and c["type"] == "taste"]
    if taste_cuts:
        cut = taste_cuts[-1]  # the current stage starts at the last accepted taste cut
        return CutResult(True, cut["index"], cut["date"], candidates, used, n, "accepted", order)
    if any(c["accepted"] for c in candidates):
        return CutResult(False, None, None, candidates, used, n, "habit_only", order)
    if all(len(c["indicators_agreeing"]) < 2 for c in candidates):
        reason = "no_agreement"
    else:
        reason = "placebo"
    return CutResult(False, None, None, candidates, used, n, reason, order)


# --------------------------------------------------------------------------- evidence


def _summary(c: dict) -> dict:
    changes = {}
    for name in INDICATORS:
        b, a = c["before"][name], c["after"][name]
        if b is not None and a is not None:
            changes[name] = f"{_LABELS[name]} {b:g} → {a:g}"
    return {
        "index": c["index"],
        "date": c["date"].isoformat() if c["date"] else None,
        "accepted": c["accepted"],
        "type": c["type"],
        "p_value": c["p_value"],
        "indicators_agreeing": c["indicators_agreeing"],
        "changes": changes,
    }


def cut_fact(result: CutResult, history: list[HistoryItem]) -> EvidenceFact:
    ranked = sorted(result.candidates, key=lambda c: (not c["accepted"], c["p_value"]))
    values = {
        "accepted": result.accepted,
        "cut_date": result.cut_date.isoformat() if result.cut_date else None,
        "reason": result.reason,
        "indicators_used": result.indicators_used,
        "candidates": [_summary(c) for c in ranked[:_TOP_CANDIDATES]],
        "habit_cuts": [c["date"].isoformat() for c in result.candidates
                       if c["accepted"] and c["type"] == "habit" and c["date"]],
    }
    films = []
    if result.accepted and result.cut_index is not None:
        k = result.cut_index
        for i in range(max(k - 5, 0), min(k + 5, len(result.order))):
            h = history[result.order[i]]
            films.append(EvidenceFilm(
                tconst=h.tconst, rating=h.rating, watched_date=_film_date(h),
                quote=h.review[:280] if h.review else None,
            ))
    return EvidenceFact(id="E2.cut", kind="cut", values=values, n=result.n_films, films=films)
