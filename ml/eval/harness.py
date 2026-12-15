"""Offline evaluation on the MovieLens hold-out (doc 7 §7.2): users, metrics and the ranking loop.

Every model only produces an (N,) score vector; the candidates (unseen and recommendable) and the MMR re-ranking are
the ones of the app's first lane, taken from ml/engine/.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import HistoryItem, UserVector
from ml.engine import letterboxd_parser
from ml.engine.catalog import Catalog
from ml.engine.reranker_explainer import MIN_VOTES, _mmr, _ranked

K = 10
HIGH_RESIDUAL = 0.5  # delta above which a future film counts as relevant
SEED = 42
TUNING_USERS = 500
LIKED = 4.0  # stars: second definition of relevance, that does not depend on IMDb (D-123)
LOW_RATED = 6.5  # IMDb rating under which a recommendation is counted as low rated
METRICS = ("ndcg10_highres", "novelty10", "ild10")  # the ones of benchmarks.json (contracts §4.2)
EXTRA_METRICS = ("ndcg10_liked", "low_rated10")


@dataclass
class EvalUser:
    user_id: int
    items: list[HistoryItem]  # profile: the oldest 80 %
    ratings: tuple[np.ndarray, np.ndarray]  # catalog rows and ratings of the profile (SVD baseline)
    relevant: np.ndarray  # catalog rows of the future 20 % with a high residual
    liked: np.ndarray  # catalog rows of the future 20 % rated LIKED or more
    vector: UserVector | None = None
    candidates: np.ndarray | None = None  # (N,) bool: unseen and recommendable


def split_users(user_ids: list[int], tuning: int = TUNING_USERS, seed: int = SEED) -> tuple[list[int], list[int]]:
    order = np.random.default_rng(seed).permutation(np.sort(np.array(user_ids)))
    return order[:tuning].tolist(), order[tuning:].tolist()


def history(rows: pl.DataFrame) -> list[HistoryItem]:
    """MovieLens ratings as the app's history: the rating date plays the diary date; no hearts or reviews."""
    items = []
    for tconst, rating, timestamp in rows.select("tconst", "rating", "timestamp").iter_rows():
        day = datetime.fromtimestamp(timestamp, timezone.utc).date()
        items.append(HistoryItem(tconst=tconst, rating=float(rating), watched_date=day, review=None, logged_date=day))
    return items


def relevant_rows(profile: list[HistoryItem], future: list[HistoryItem], cat: Catalog) -> np.ndarray:
    """Future films whose residual against IMDb (the engine's, over the whole history) is high.

    This is the ground truth only: nothing of the future reaches the profile.
    """
    items = profile + future
    imdb = cat.df["average_rating"].to_numpy()[[cat.idx[h.tconst] for h in items]].astype(np.float64)
    delta = letterboxd_parser._residuals(items, imdb)
    return np.array([cat.idx[h.tconst] for h, d in zip(future, delta[len(profile):]) if d > HIGH_RESIDUAL], dtype=int)


def load_users(cat: Catalog, eval_dir: Path, user_ids: list[int]) -> list[EvalUser]:
    wanted = pl.col("user_id").is_in(user_ids)
    parts = {}
    for name in ("profile", "future"):
        table = pl.read_parquet(eval_dir / f"{name}.parquet").filter(wanted & pl.col("tconst").is_in(list(cat.idx)))
        parts[name] = {key[0]: group for key, group in table.group_by("user_id")}
    users = []
    for user_id in user_ids:
        if user_id not in parts["profile"]:
            continue
        items = history(parts["profile"][user_id])
        future = history(parts["future"][user_id]) if user_id in parts["future"] else []
        rows = np.array([cat.idx[h.tconst] for h in items])
        users.append(EvalUser(
            user_id=user_id,
            items=items,
            ratings=(rows, np.array([h.rating for h in items], dtype=np.float32)),
            relevant=relevant_rows(items, future, cat),
            liked=np.array([cat.idx[h.tconst] for h in future if h.rating >= LIKED], dtype=int),
        ))
    return users


def build_vectors(users: list[EvalUser], cat: Catalog, beta: float) -> None:
    """The app's own user_from_history, with the choice weight under test (doc 4 §4.1)."""
    previous = letterboxd_parser.CHOICE_WEIGHT
    letterboxd_parser.CHOICE_WEIGHT = beta
    try:
        recommendable = cat.df["num_votes"].to_numpy() >= MIN_VOTES
        for user in users:
            user.vector = letterboxd_parser.user_from_history(user.items, [], cat)
            user.candidates = recommendable.copy()
            user.candidates[user.ratings[0]] = False
            user.relevant = user.relevant[user.candidates[user.relevant]]
            user.liked = user.liked[user.candidates[user.liked]]
    finally:
        letterboxd_parser.CHOICE_WEIGHT = previous


def top_k(cat: Catalog, scores: np.ndarray, candidates: np.ndarray, k: int = K) -> list[int]:
    """The app's "optimal" lane: best scores, then MMR."""
    return _mmr(cat, _ranked(scores, candidates), scores, k)


def ndcg(picked: list[int], relevant: np.ndarray, k: int = K) -> float:
    """Binary NDCG@k; NaN without relevant films."""
    if not len(relevant):
        return float("nan")
    discount = 1 / np.log2(np.arange(2, k + 2))
    hits = np.isin(picked[:k], relevant)
    return float(discount[: len(hits)][hits].sum() / discount[: min(k, len(relevant))].sum())


def ild(M: np.ndarray, picked: list[int]) -> float:
    """Mean pairwise distance in the 7D space."""
    if len(picked) < 2:
        return float("nan")
    points = M[picked]
    distance = np.linalg.norm(points[:, None] - points[None], axis=2)
    return float(distance[np.triu_indices(len(points), 1)].mean())


class Evaluator:
    def __init__(self, cat: Catalog):
        self.cat = cat
        votes = cat.df["num_votes"].to_numpy()
        # two lowest vote quartiles of the recommendable films
        self.long_tail = votes < np.median(votes[votes >= MIN_VOTES])
        self.low_rated = cat.df["average_rating"].to_numpy() < LOW_RATED

    def run(self, users: list[EvalUser], scorer) -> dict[str, np.ndarray]:
        """Per-user metrics of `scorer(user) -> (N,) scores`."""
        out = {name: np.full(len(users), np.nan) for name in METRICS + EXTRA_METRICS}
        for i, user in enumerate(users):
            picked = top_k(self.cat, scorer(user), user.candidates)
            out["ndcg10_highres"][i] = ndcg(picked, user.relevant)
            out["novelty10"][i] = self.long_tail[picked].mean()
            out["ild10"][i] = ild(self.cat.M, picked)
            out["ndcg10_liked"][i] = ndcg(picked, user.liked)
            out["low_rated10"][i] = self.low_rated[picked].mean()
        return out


def summary(result: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: round(float(np.nanmean(values)), 5) for name, values in result.items()}


def paired(new: np.ndarray, old: np.ndarray, resamples: int = 10_000, seed: int = SEED) -> dict[str, float]:
    """Mean paired difference with a bootstrap 95 % interval over users."""
    diff = new - old
    diff = diff[~np.isnan(diff)]
    rng = np.random.default_rng(seed)
    means = np.concatenate([diff[rng.integers(len(diff), size=(1000, len(diff)))].mean(axis=1)
                            for _ in range(resamples // 1000)])
    low, high = np.quantile(means, [0.025, 0.975])
    return {"diff": round(float(diff.mean()), 5), "ci_low": round(float(low), 5), "ci_high": round(float(high), 5)}
