"""Second-round evaluation of faceted profiles, K-pop KNN and AN-suma anchors (issue #63, D-128).

    python -m ml.eval.facets_v2 --data-dir <artifacts> --eval-dir <eval>

Evaluates A, F-max, F-cupos, K-pop, AN-suma, AN-suma + K-pop (and final combination if eligible)
on the 500 tuning users (never the 1,500 report users) and writes reports/facets_v2.json.
"""

import argparse
import itertools
import json
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import UserVector
from ml.engine import letterboxd_parser
from ml.engine.catalog import Catalog
from ml.engine.hybrid_scorer import axis_affinity, collaborative, effective_weights, familiarity as person_affinity
from ml.engine.reranker_explainer import MIN_VOTES, _ranked

from .facets import (
    FIXED_WEIGHTS,
    LOW_RATED_MARGIN,
    MIN_ANCHORS_FOR_SPLIT,
    MIN_CLUSTER_SIZE,
    NOVELTY_MARGIN,
    SIGMAS,
    _anchor_points,
    center_similarity,
    local_rating_z,
    passes_bar,
)
from .harness import SEED, EvalUser, Evaluator, build_vectors, ild, load_users, ndcg, paired, split_users, summary, top_k

W1_GRID = (0.0, 0.1, 0.2, 0.3, 0.55)
KPOP_ALPHAS = (0.1, 0.25, 0.5)
NO_HISTORY_MODES = ("mover", "imputar")
MAX_K = 3
NULL_SAMPLES = 20
NULL_PERCENTILE = 95
ANSUMA_Z_THRESHOLD = 1.0
ANSUMA_LIKED_CI_FLOOR = -0.03
ANSUMA_HIGHRES_REL_FLOOR = -0.10
SIMPLICITY_ORDER = ("A", "K-pop", "AN-suma", "AN-suma + K-pop", "F-max", "F-cupos")


def fit_facets_v2(points: np.ndarray, max_k: int = MAX_K) -> tuple[np.ndarray, np.ndarray]:
    """Cluster anchor points into 1..max_k facets only if silhouette beats the 95th percentile of 20 normal samples.

    Each facet must contain at least MIN_CLUSTER_SIZE anchors; fewer than MIN_ANCHORS_FOR_SPLIT always yields k=1.
    Returned centers and counts are sorted by cluster size descending.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        cols = pts.shape[1] if pts.ndim == 2 else 7
        return np.empty((0, cols), dtype=np.float64), np.empty(0, dtype=int)
    if len(pts) < MIN_ANCHORS_FOR_SPLIT or max_k < 2:
        return pts.mean(axis=0, keepdims=True), np.array([len(pts)], dtype=int)

    n_unique = len(np.unique(pts, axis=0))
    if n_unique < 2:
        return pts.mean(axis=0, keepdims=True), np.array([len(pts)], dtype=int)

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    null_samples: list[np.ndarray] | None = None
    candidates: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for k in range(2, min(max_k, n_unique) + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(pts)
        labels = km.labels_
        counts = np.bincount(labels, minlength=k)
        if len(np.unique(labels)) < k or counts.min() < MIN_CLUSTER_SIZE:
            continue

        if null_samples is None:
            rng = np.random.default_rng(SEED)
            mean = pts.mean(axis=0)
            cov = np.cov(pts, rowvar=False, ddof=1)
            null_samples = [
                rng.multivariate_normal(mean, cov, size=len(pts), check_valid="ignore", method="svd")
                for _ in range(NULL_SAMPLES)
            ]

        sil = float(silhouette_score(pts, labels))
        null_sils = []
        for sample in null_samples:
            km_null = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(sample)
            if len(np.unique(km_null.labels_)) < k:
                null_sils.append(0.0)
            else:
                null_sils.append(float(silhouette_score(sample, km_null.labels_)))

        if sil > float(np.percentile(null_sils, NULL_PERCENTILE)):
            order = np.argsort(-counts, kind="stable")
            candidates.append((sil, -k, km.cluster_centers_[order], counts[order]))

    if candidates:
        _, _, best_centers, best_counts = max(candidates)
        return best_centers, best_counts
    return pts.mean(axis=0, keepdims=True), np.array([len(pts)], dtype=int)


def rescale_affinity(raw: np.ndarray, ref: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Rescale `raw` to match mean and std of `ref` over `candidates`, then clip to [-1, 1]."""
    raw_f = np.asarray(raw, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    mask = np.asarray(candidates, dtype=bool)
    if not mask.any():
        return np.clip(raw_f, -1.0, 1.0)
    raw_m = raw_f[mask]
    ref_m = ref_f[mask]
    raw_mean, raw_std = float(raw_m.mean()), float(raw_m.std())
    ref_mean, ref_std = float(ref_m.mean()), float(ref_m.std())
    if raw_std > 1e-12:
        scaled = (raw_f - raw_mean) / raw_std * ref_std + ref_mean
    else:
        scaled = np.full_like(raw_f, ref_mean)
    return np.clip(scaled, -1.0, 1.0)


def quota_allocation(counts: np.ndarray | list[int], k_total: int = 10) -> list[int]:
    """Apportion `k_total` slots across facets by anchor count (largest remainder, min 1 per facet)."""
    cnt = np.asarray(counts, dtype=np.float64)
    if len(cnt) == 0:
        return []
    if len(cnt) == 1:
        return [k_total]
    if k_total <= len(cnt):
        order = sorted(range(len(cnt)), key=lambda i: (-cnt[i], i))
        q = [0] * len(cnt)
        for i in order[:k_total]:
            q[i] = 1
        return q
    exact = k_total * cnt / cnt.sum()
    q = np.maximum(1, np.floor(exact).astype(int))
    while q.sum() > k_total:
        eligible = [i for i in range(len(q)) if q[i] > 1]
        drop = min(eligible, key=lambda i: (exact[i] - q[i], cnt[i], -i))
        q[drop] -= 1
    while q.sum() < k_total:
        add = max(range(len(q)), key=lambda i: (exact[i] - q[i], cnt[i], -i))
        q[add] += 1
    return q.tolist()


def f_cupos_top_k(
    cat: Catalog,
    facet_scores: list[np.ndarray],
    counts: np.ndarray,
    candidates: np.ndarray,
    k: int = 10,
) -> list[int]:
    """Pick `q_f` films per facet via `harness.top_k` without repeats, then interleave round-robin."""
    quotas = quota_allocation(counts, k)
    avail = candidates.copy()
    per_facet: list[list[int]] = []
    for scores_f, q_f in zip(facet_scores, quotas):
        if q_f <= 0 or not avail.any():
            per_facet.append([])
            continue
        picks = top_k(cat, scores_f, avail, k=q_f)
        avail[picks] = False
        per_facet.append(picks)

    out: list[int] = []
    max_len = max((len(p) for p in per_facet), default=0)
    for pos in range(max_len):
        for picks in per_facet:
            if pos < len(picks):
                out.append(picks[pos])
    return out[:k]


def kpop_signal(sig: np.ndarray | None, cat: Catalog, alpha: float) -> np.ndarray | None:
    """Popularity-discounted item-KNN signal clipped to [-1, 1]."""
    if sig is None:
        return None
    votes = cat.df["num_votes"].to_numpy().astype(np.float64)
    rec = votes >= MIN_VOTES
    median_votes = float(np.median(votes[rec])) if rec.any() else float(np.median(votes))
    median_votes = max(median_votes, 1.0)
    denom = np.maximum(votes / median_votes, 1e-12) ** alpha
    return np.clip(sig / denom, -1.0, 1.0)


def impute_knn_signal(sig: np.ndarray | None, cat: Catalog, candidates: np.ndarray) -> np.ndarray:
    """Fill missing collaborative history with the median signal among the user's candidates that have history."""
    has_history = cat.df["movie_id"].is_not_null().to_numpy()
    if sig is None:
        return np.zeros(cat.df.height, dtype=np.float64)
    known_cand = candidates & has_history
    fill = float(np.median(sig[known_cand])) if known_cand.any() else 0.0
    return np.where(has_history, sig, fill)


def an_suma_pool(items: list, current_anchors: list[str], cat: Catalog) -> list[str]:
    """Current anchors followed by extra films with local_rating_z > 1.0 or hearted, ordered by z_local desc."""
    current = list(dict.fromkeys(current_anchors))
    known = [h for h in items if h.tconst in cat.idx]
    if not known:
        return current
    z = local_rating_z(known)
    current_set = set(current)
    order = np.argsort(-z, kind="stable")
    extra = [
        known[i].tconst
        for i in order
        if (z[i] > ANSUMA_Z_THRESHOLD or known[i].liked) and known[i].tconst not in current_set
    ]
    return current + list(dict.fromkeys(extra))


def an_suma_anchors(user: EvalUser, cat: Catalog) -> list[str]:
    """`an_suma_pool` for an EvalUser."""
    return an_suma_pool(user.items, user.vector.anchors_pool, cat)


def passes_bar_ansuma(cand: Mapping[str, np.ndarray], ref: Mapping[str, np.ndarray]) -> dict:
    """Evaluate D-128 adoption criteria for AN-suma and AN-suma + K-pop against A."""
    highres = paired(cand["ndcg10_highres"], ref["ndcg10_highres"])
    liked = paired(cand["ndcg10_liked"], ref["ndcg10_liked"])
    ref_high = float(np.nanmean(ref["ndcg10_highres"]))
    ref_liked = float(np.nanmean(ref["ndcg10_liked"]))
    gain_high = highres["diff"] / ref_high if ref_high else 0.0
    gain_liked = liked["diff"] / ref_liked if ref_liked else 0.0

    novelty_diff = float(np.nanmean(cand["novelty10"] - ref["novelty10"]))
    low_rated_diff = float(np.nanmean(cand["low_rated10"] - ref["low_rated10"]))
    adopted = bool(
        liked["ci_low"] >= ANSUMA_LIKED_CI_FLOOR * ref_liked
        and gain_high >= ANSUMA_HIGHRES_REL_FLOOR
        and novelty_diff >= -NOVELTY_MARGIN
        and low_rated_diff <= LOW_RATED_MARGIN
    )
    return {
        "adopted": adopted,
        "ndcg10_highres": {**highres, "relative_gain": round(float(gain_high), 5)},
        "ndcg10_liked": {**liked, "relative_gain": round(float(gain_liked), 5)},
        "novelty_diff": round(novelty_diff, 5),
        "low_rated_diff": round(low_rated_diff, 5),
    }


def select_winner_v2(
    runs: Mapping[str, Mapping[str, np.ndarray]],
    verdicts: Mapping[str, Mapping],
    order: tuple[str, ...] = SIMPLICITY_ORDER,
) -> str:
    """D-128 tiebreak: simplest passing variant indistinguishable from the best passing one."""
    passing = [name for name in order if name != "A" and verdicts.get(name, {}).get("adopted")]
    if not passing:
        return "A"
    best = max(
        passing,
        key=lambda n: (
            float(np.nanmean(runs[n]["ndcg10_highres"])),
            float(np.nanmean(runs[n]["ndcg10_liked"])),
        ),
    )
    for candidate in passing:
        if candidate == best:
            return candidate
        diff_high = paired(runs[candidate]["ndcg10_highres"], runs[best]["ndcg10_highres"])
        diff_liked = paired(runs[candidate]["ndcg10_liked"], runs[best]["ndcg10_liked"])
        if diff_high["ci_low"] <= 0 <= diff_high["ci_high"] and diff_liked["ci_low"] <= 0 <= diff_liked["ci_high"]:
            return candidate
    return best


def _prepare_base_from_signals(
    eval_users: list[EvalUser],
    cat: Catalog,
    signals: Mapping[int, np.ndarray | None],
    uvec_fn: Callable[[EvalUser], UserVector],
    *,
    impute: bool = False,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Precompute non-axial terms and axis weights for either `mover` or `imputar`."""
    quality = 1.0 / (1.0 + np.exp(-cat.df["imdb_z"].to_numpy().astype(np.float64)))
    base_rest: dict[int, np.ndarray] = {}
    ax_base_w: dict[int, np.ndarray] = {}
    probe_weights = {"w1": 1.0, **FIXED_WEIGHTS}

    for user in eval_users:
        uid = user.user_id
        uvec = uvec_fn(user)
        sig = signals[uid]
        if impute:
            ax_base_w[uid] = np.zeros(cat.df.height, dtype=np.float64)
            sig_used = impute_knn_signal(sig, cat, user.candidates) if sig is not None else None
            knn_w = FIXED_WEIGHTS["w2"] if sig_used is not None else 0.0
        else:
            ax_w, knn_w = effective_weights(cat, sig, probe_weights)
            ax_base_w[uid] = ax_w - 1.0
            sig_used = sig

        rest = FIXED_WEIGHTS["w3"] * quality
        if sig_used is not None:
            rest = rest + knn_w * sig_used
        if FIXED_WEIGHTS.get("w5"):
            rest = rest + FIXED_WEIGHTS["w5"] * person_affinity(uvec, cat)
        base_rest[uid] = rest
    return base_rest, ax_base_w


def _score_from_prepared(
    w1: float,
    aff: np.ndarray,
    base_rest: np.ndarray,
    moved_w2: np.ndarray,
    *,
    impute: bool = False,
) -> np.ndarray:
    if w1 == 0.0:
        return base_rest.copy()
    ax_weight = w1 if impute else (w1 + moved_w2)
    return ax_weight * aff + base_rest


def _run_picker(
    evaluator: Evaluator,
    users: list[EvalUser],
    picker: Callable[[EvalUser], list[int]],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Run metrics on arbitrary top-k picks and compute Top-10 IMDb vote medians."""
    out = {name: np.full(len(users), np.nan) for name in ("ndcg10_highres", "novelty10", "ild10", "ndcg10_liked", "low_rated10")}
    votes = evaluator.cat.df["num_votes"].to_numpy()
    all_votes: list[np.ndarray] = []
    user_medians: list[float] = []
    for i, user in enumerate(users):
        picked = picker(user)
        out["ndcg10_highres"][i] = ndcg(picked, user.relevant)
        out["novelty10"][i] = evaluator.long_tail[picked].mean()
        out["ild10"][i] = ild(evaluator.cat.M, picked)
        out["ndcg10_liked"][i] = ndcg(picked, user.liked)
        out["low_rated10"][i] = evaluator.low_rated[picked].mean()
        if picked:
            v = votes[picked]
            all_votes.append(v)
            user_medians.append(float(np.median(v)))
    vote_stats = {
        "median_top10_votes": round(float(np.median(np.concatenate(all_votes))), 1) if all_votes else 0.0,
        "median_user_top10_votes": round(float(np.median(user_medians)), 1) if user_medians else 0.0,
    }
    return out, vote_stats


def _term_influence_v2(
    users: list[EvalUser],
    cat: Catalog,
    weights: Mapping[str, float],
    aff_fn: Callable[[EvalUser], np.ndarray],
    sig_fn: Callable[[EvalUser], np.ndarray | None],
    uvec_fn: Callable[[EvalUser], UserVector],
    *,
    impute: bool = False,
    top_n: int = 100,
) -> dict[str, float]:
    quality = 1.0 / (1.0 + np.exp(-cat.df["imdb_z"].to_numpy().astype(np.float64)))
    stds = {k: [] for k in ("axes", "knn", "imdb", "person")}
    for user in users:
        uvec = uvec_fn(user)
        aff = aff_fn(user)
        sig = sig_fn(user)
        if impute:
            ax_w = np.full(cat.df.height, weights["w1"], dtype=np.float64)
            sig_used = impute_knn_signal(sig, cat, user.candidates) if sig is not None else None
            knn_w = np.full(cat.df.height, weights["w2"] if sig_used is not None else 0.0, dtype=np.float64)
        else:
            ax_w, knn_w = effective_weights(cat, sig, weights)
            sig_used = sig
        pers = person_affinity(uvec, cat) if weights.get("w5") else np.zeros(cat.df.height)
        total = ax_w * aff + weights["w3"] * quality + weights.get("w5", 0.0) * pers
        if sig_used is not None:
            total = total + knn_w * sig_used
        top = _ranked(total, user.candidates)[:top_n]
        stds["axes"].append(float(np.std(ax_w[top] * aff[top])))
        stds["knn"].append(float(np.std(knn_w[top] * sig_used[top])) if sig_used is not None else 0.0)
        stds["imdb"].append(float(np.std(weights["w3"] * quality[top])))
        stds["person"].append(float(np.std(weights.get("w5", 0.0) * pers[top])))
    return {k: round(float(np.mean(v)), 5) for k, v in stds.items()}


def _k_distribution(centers_list: list[np.ndarray]) -> dict:
    ks = [len(c) for c in centers_list]
    n = len(ks)
    return {
        "n_users": n,
        "k_share": {str(k): round(sum(x == k for x in ks) / n, 4) for k in (1, 2, 3)} if n else {},
    }


def evaluate_v2(cat: Catalog, eval_dir: Path) -> dict:
    """Run all D-128 second-round variants on the 500 tuning users."""
    holdout = pl.read_parquet(eval_dir / "holdout_users.parquet")["user_id"].to_list()
    tuning_ids = split_users(holdout)[0]
    users = load_users(cat, eval_dir, tuning_ids)
    build_vectors(users, cat, letterboxd_parser.CHOICE_WEIGHT)
    evaluator = Evaluator(cat)

    # Precompute user vectors, signals, facets and rescaled affinities
    uvec_curr = {u.user_id: u.vector for u in users}
    uvec_ansuma = {
        u.user_id: u.vector.model_copy(update={"anchors_pool": an_suma_anchors(u, cat)}) for u in users
    }
    axis_a = {u.user_id: axis_affinity(u.vector, cat).astype(np.float64) for u in users}

    sig_curr = {u.user_id: collaborative(uvec_curr[u.user_id], cat) for u in users}
    sig_ansuma = {u.user_id: collaborative(uvec_ansuma[u.user_id], cat) for u in users}

    base_curr = {
        "mover": _prepare_base_from_signals(users, cat, sig_curr, lambda u: uvec_curr[u.user_id], impute=False),
        "imputar": _prepare_base_from_signals(users, cat, sig_curr, lambda u: uvec_curr[u.user_id], impute=True),
    }
    base_an = {
        "mover": _prepare_base_from_signals(users, cat, sig_ansuma, lambda u: uvec_ansuma[u.user_id], impute=False),
        "imputar": _prepare_base_from_signals(users, cat, sig_ansuma, lambda u: uvec_ansuma[u.user_id], impute=True),
    }

    facets_curr = {u.user_id: fit_facets_v2(_anchor_points(uvec_curr[u.user_id].anchors_pool, cat)) for u in users}

    def run_configs(
        cfgs: list[dict],
        picker_factory: Callable[[dict], Callable[[EvalUser], list[int]]],
        bar_fn: Callable[[Mapping[str, np.ndarray], Mapping[str, np.ndarray]], dict] | None,
        ref_run: Mapping[str, np.ndarray] | None,
    ) -> tuple[dict, dict[str, np.ndarray], dict[str, float], list[dict]]:
        grid = []
        best_cfg, best_run, best_votes, best_val = None, None, None, -np.inf
        for cfg in cfgs:
            run, vote_stats = _run_picker(evaluator, users, picker_factory(cfg))
            row = {**cfg, **summary(run), **vote_stats}
            if bar_fn is not None and ref_run is not None:
                row["verdict"] = bar_fn(run, ref_run)
            grid.append(row)
            val = float(np.nanmean(run["ndcg10_highres"]))
            if val > best_val:
                best_val = val
                best_cfg, best_run, best_votes = cfg, run, vote_stats
        return best_cfg, best_run, best_votes, grid

    results: dict[str, dict] = {}
    best_runs: dict[str, dict[str, np.ndarray]] = {}
    best_cfgs: dict[str, dict] = {}
    verdicts: dict[str, dict] = {}

    cfgs_w1 = [{"w1": w1} for w1 in W1_GRID]
    cfgs_facet = [
        {"sigma": s, "mode": mode, "w1": w1}
        for s, mode, w1 in itertools.product(SIGMAS, NO_HISTORY_MODES, W1_GRID)
    ]
    cfgs_kpop = [{"alpha": a, "w1": w1} for a, w1 in itertools.product(KPOP_ALPHAS, W1_GRID)]

    # 1. Baseline A
    def a_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
        br, mw = base_curr["mover"]
        return lambda u: top_k(
            cat,
            _score_from_prepared(cfg["w1"], axis_a[u.user_id], br[u.user_id], mw[u.user_id], impute=False),
            u.candidates,
        )

    best_cfg, best_run, best_votes, grid = run_configs(cfgs_w1, a_picker, None, None)
    best_runs["A"], best_cfgs["A"] = best_run, best_cfg
    results["A"] = {"best_config": best_cfg, "summary": summary(best_run), **best_votes, "grid": grid}
    ref_a = best_run
    print("A", best_cfg, results["A"]["summary"], best_votes, flush=True)

    # 2. F-max and F-cupos
    fmax_aff: dict[float, dict[int, np.ndarray]] = {}
    fcupos_aff: dict[float, dict[int, list[np.ndarray]]] = {}
    for s in SIGMAS:
        fmax_aff[s] = {}
        fcupos_aff[s] = {}
        for u in users:
            uid = u.user_id
            centers = facets_curr[uid][0]
            raw_max = center_similarity(cat.M, centers, s)
            fmax_aff[s][uid] = rescale_affinity(raw_max, axis_a[uid], u.candidates)
            fcupos_aff[s][uid] = [
                rescale_affinity(center_similarity(cat.M, centers[k : k + 1], s), axis_a[uid], u.candidates)
                for k in range(len(centers))
            ]

    def fmax_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
        mode = cfg["mode"]
        br, mw = base_curr[mode]
        affs = fmax_aff[cfg["sigma"]]
        imp = mode == "imputar"
        return lambda u: top_k(
            cat,
            _score_from_prepared(cfg["w1"], affs[u.user_id], br[u.user_id], mw[u.user_id], impute=imp),
            u.candidates,
        )

    def fcupos_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
        mode = cfg["mode"]
        br, mw = base_curr[mode]
        affs_list = fcupos_aff[cfg["sigma"]]
        imp = mode == "imputar"

        def pick(u: EvalUser) -> list[int]:
            uid = u.user_id
            facet_scores = [
                _score_from_prepared(cfg["w1"], aff_k, br[uid], mw[uid], impute=imp)
                for aff_k in affs_list[uid]
            ]
            return f_cupos_top_k(cat, facet_scores, facets_curr[uid][1], u.candidates, k=10)

        return pick

    for name, factory in (("F-max", fmax_picker), ("F-cupos", fcupos_picker)):
        b_cfg, b_run, b_votes, g = run_configs(cfgs_facet, factory, passes_bar, ref_a)
        best_runs[name], best_cfgs[name] = b_run, b_cfg
        verdicts[name] = passes_bar(b_run, ref_a)
        results[name] = {
            "best_config": b_cfg,
            "summary": summary(b_run),
            **b_votes,
            "verdict": verdicts[name],
            "grid": g,
        }
        print(name, b_cfg, results[name]["summary"], b_votes, verdicts[name]["adopted"], flush=True)

    # 3. K-pop
    kpop_bases = {}
    kpop_sigs = {}
    for alpha in KPOP_ALPHAS:
        kpop_sigs[alpha] = {u.user_id: kpop_signal(sig_curr[u.user_id], cat, alpha) for u in users}
        kpop_bases[alpha] = _prepare_base_from_signals(
            users, cat, kpop_sigs[alpha], lambda u: uvec_curr[u.user_id], impute=False
        )

    def kpop_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
        br, mw = kpop_bases[cfg["alpha"]]
        return lambda u: top_k(
            cat,
            _score_from_prepared(cfg["w1"], axis_a[u.user_id], br[u.user_id], mw[u.user_id], impute=False),
            u.candidates,
        )

    b_cfg, b_run, b_votes, g = run_configs(cfgs_kpop, kpop_picker, passes_bar, ref_a)
    best_runs["K-pop"], best_cfgs["K-pop"] = b_run, b_cfg
    verdicts["K-pop"] = passes_bar(b_run, ref_a)
    results["K-pop"] = {
        "best_config": b_cfg,
        "summary": summary(b_run),
        **b_votes,
        "verdict": verdicts["K-pop"],
        "grid": g,
    }
    print("K-pop", b_cfg, results["K-pop"]["summary"], b_votes, verdicts["K-pop"]["adopted"], flush=True)

    # 4. AN-suma and AN-suma + K-pop (with best alpha from K-pop)
    def ansuma_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
        br, mw = base_an["mover"]
        return lambda u: top_k(
            cat,
            _score_from_prepared(cfg["w1"], axis_a[u.user_id], br[u.user_id], mw[u.user_id], impute=False),
            u.candidates,
        )

    b_cfg, b_run, b_votes, g = run_configs(cfgs_w1, ansuma_picker, passes_bar_ansuma, ref_a)
    best_runs["AN-suma"], best_cfgs["AN-suma"] = b_run, b_cfg
    verdicts["AN-suma"] = passes_bar_ansuma(b_run, ref_a)
    results["AN-suma"] = {
        "best_config": b_cfg,
        "summary": summary(b_run),
        **b_votes,
        "verdict": verdicts["AN-suma"],
        "grid": g,
    }
    print("AN-suma", b_cfg, results["AN-suma"]["summary"], b_votes, verdicts["AN-suma"]["adopted"], flush=True)

    best_alpha = best_cfgs["K-pop"]["alpha"]
    an_kpop_sigs = {u.user_id: kpop_signal(sig_ansuma[u.user_id], cat, best_alpha) for u in users}
    an_kpop_base = _prepare_base_from_signals(
        users, cat, an_kpop_sigs, lambda u: uvec_ansuma[u.user_id], impute=False
    )
    cfgs_an_kpop = [{"alpha": best_alpha, "w1": w1} for w1 in W1_GRID]

    def an_kpop_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
        br, mw = an_kpop_base
        return lambda u: top_k(
            cat,
            _score_from_prepared(cfg["w1"], axis_a[u.user_id], br[u.user_id], mw[u.user_id], impute=False),
            u.candidates,
        )

    b_cfg, b_run, b_votes, g = run_configs(cfgs_an_kpop, an_kpop_picker, passes_bar_ansuma, ref_a)
    best_runs["AN-suma + K-pop"], best_cfgs["AN-suma + K-pop"] = b_run, b_cfg
    verdicts["AN-suma + K-pop"] = passes_bar_ansuma(b_run, ref_a)
    results["AN-suma + K-pop"] = {
        "best_config": b_cfg,
        "summary": summary(b_run),
        **b_votes,
        "verdict": verdicts["AN-suma + K-pop"],
        "grid": g,
    }
    print("AN-suma + K-pop", b_cfg, results["AN-suma + K-pop"]["summary"], b_votes, verdicts["AN-suma + K-pop"]["adopted"], flush=True)

    # 5. Final combination if a facet variant AND an anchor/knn variant pass
    passing_facets = [n for n in ("F-max", "F-cupos") if verdicts[n]["adopted"]]
    passing_knn = [n for n in ("K-pop", "AN-suma", "AN-suma + K-pop") if verdicts[n]["adopted"]]
    simplicity_order = SIMPLICITY_ORDER
    facets_an = None
    combo_name = None
    combo_info: tuple[dict[int, np.ndarray], dict[int, np.ndarray | None], dict[int, UserVector]] | None = None

    if passing_facets and passing_knn:
        best_facet = max(
            passing_facets,
            key=lambda n: (float(np.nanmean(best_runs[n]["ndcg10_highres"])), float(np.nanmean(best_runs[n]["ndcg10_liked"]))),
        )
        best_knn = max(
            passing_knn,
            key=lambda n: (float(np.nanmean(best_runs[n]["ndcg10_highres"])), float(np.nanmean(best_runs[n]["ndcg10_liked"]))),
        )
        combo_name = f"{best_facet} + {best_knn}"
        f_cfg = best_cfgs[best_facet]
        use_an = "AN-suma" in best_knn
        use_kpop = "K-pop" in best_knn
        combo_uvec = uvec_ansuma if use_an else uvec_curr
        combo_facets = (
            {u.user_id: fit_facets_v2(_anchor_points(uvec_ansuma[u.user_id].anchors_pool, cat)) for u in users}
            if use_an
            else facets_curr
        )
        if use_an:
            facets_an = combo_facets
        raw_combo_sig = sig_ansuma if use_an else sig_curr
        combo_sig = (
            {u.user_id: kpop_signal(raw_combo_sig[u.user_id], cat, best_cfgs[best_knn]["alpha"]) for u in users}
            if use_kpop
            else raw_combo_sig
        )
        combo_impute = f_cfg["mode"] == "imputar"
        combo_base = _prepare_base_from_signals(
            users, cat, combo_sig, lambda u: combo_uvec[u.user_id], impute=combo_impute
        )
        sigma = f_cfg["sigma"]
        if best_facet == "F-max":
            combo_aff = {
                u.user_id: rescale_affinity(
                    center_similarity(cat.M, combo_facets[u.user_id][0], sigma), axis_a[u.user_id], u.candidates
                )
                for u in users
            }
            combo_aff_rep = combo_aff

            def combo_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
                br, mw = combo_base
                return lambda u: top_k(
                    cat,
                    _score_from_prepared(cfg["w1"], combo_aff[u.user_id], br[u.user_id], mw[u.user_id], impute=combo_impute),
                    u.candidates,
                )
        else:
            combo_aff_list = {
                u.user_id: [
                    rescale_affinity(
                        center_similarity(cat.M, combo_facets[u.user_id][0][k : k + 1], sigma),
                        axis_a[u.user_id],
                        u.candidates,
                    )
                    for k in range(len(combo_facets[u.user_id][0]))
                ]
                for u in users
            }
            combo_aff_rep = {u.user_id: combo_aff_list[u.user_id][0] for u in users}

            def combo_picker(cfg: dict) -> Callable[[EvalUser], list[int]]:
                br, mw = combo_base

                def pick(u: EvalUser) -> list[int]:
                    uid = u.user_id
                    f_scores = [
                        _score_from_prepared(cfg["w1"], ak, br[uid], mw[uid], impute=combo_impute)
                        for ak in combo_aff_list[uid]
                    ]
                    return f_cupos_top_k(cat, f_scores, combo_facets[uid][1], u.candidates, k=10)

                return pick

        combo_info = (combo_aff_rep, combo_sig, combo_uvec)

        cfgs_combo = [{**f_cfg, "w1": w1} for w1 in W1_GRID]
        b_cfg, b_run, b_votes, g = run_configs(cfgs_combo, combo_picker, passes_bar, ref_a)
        best_single = max(
            (best_facet, best_knn),
            key=lambda n: (float(np.nanmean(best_runs[n]["ndcg10_highres"])), float(np.nanmean(best_runs[n]["ndcg10_liked"]))),
        )
        vs_single = passes_bar(b_run, best_runs[best_single])
        v_vs_a = passes_bar(b_run, ref_a)
        v_combo = {**v_vs_a, "vs_best_single": vs_single, "best_single": best_single}
        v_combo["adopted"] = bool(v_vs_a["adopted"] and vs_single["adopted"])
        best_runs[combo_name], best_cfgs[combo_name] = b_run, b_cfg
        verdicts[combo_name] = v_combo
        results[combo_name] = {
            "best_config": b_cfg,
            "summary": summary(b_run),
            **b_votes,
            "verdict": v_combo,
            "grid": g,
        }
        simplicity_order = (*SIMPLICITY_ORDER, combo_name)

    winner = select_winner_v2(best_runs, verdicts, simplicity_order)

    # Diagnostics: term influence for A and winner
    def _influence_for(variant: str) -> dict[str, float]:
        cfg = best_cfgs[variant]
        w = {"w1": cfg["w1"], **FIXED_WEIGHTS}
        if variant == "A":
            return _term_influence_v2(
                users, cat, w, lambda u: axis_a[u.user_id], lambda u: sig_curr[u.user_id], lambda u: uvec_curr[u.user_id]
            )
        if variant == "K-pop":
            a = cfg["alpha"]
            return _term_influence_v2(
                users, cat, w, lambda u: axis_a[u.user_id], lambda u: kpop_sigs[a][u.user_id], lambda u: uvec_curr[u.user_id]
            )
        if variant == "AN-suma":
            return _term_influence_v2(
                users, cat, w, lambda u: axis_a[u.user_id], lambda u: sig_ansuma[u.user_id], lambda u: uvec_ansuma[u.user_id]
            )
        if variant == "AN-suma + K-pop":
            return _term_influence_v2(
                users, cat, w, lambda u: axis_a[u.user_id], lambda u: an_kpop_sigs[u.user_id], lambda u: uvec_ansuma[u.user_id]
            )
        if variant == "F-max":
            return _term_influence_v2(
                users,
                cat,
                w,
                lambda u: fmax_aff[cfg["sigma"]][u.user_id],
                lambda u: sig_curr[u.user_id],
                lambda u: uvec_curr[u.user_id],
                impute=(cfg["mode"] == "imputar"),
            )
        if variant == "F-cupos":
            return _term_influence_v2(
                users,
                cat,
                w,
                lambda u: fcupos_aff[cfg["sigma"]][u.user_id][0],
                lambda u: sig_curr[u.user_id],
                lambda u: uvec_curr[u.user_id],
                impute=(cfg["mode"] == "imputar"),
            )
        # Combination winner
        assert combo_info is not None
        c_aff, c_sig, c_uvec = combo_info
        return _term_influence_v2(
            users,
            cat,
            w,
            lambda u: c_aff[u.user_id],
            lambda u: c_sig[u.user_id],
            lambda u: c_uvec[u.user_id],
            impute=(cfg.get("mode") == "imputar"),
        )

    influence = {"A": _influence_for("A")}
    if winner != "A":
        influence[winner] = _influence_for(winner)

    diagnostics = {
        "clusters_current_anchors_v2": _k_distribution([facets_curr[u.user_id][0] for u in users]),
        "term_influence_top100": influence,
    }
    if facets_an is not None:
        diagnostics["clusters_an_suma_v2"] = _k_distribution([facets_an[u.user_id][0] for u in users])

    return {
        "users": len(users),
        "fixed_weights": FIXED_WEIGHTS,
        "w1_grid": list(W1_GRID),
        "sigmas": list(SIGMAS),
        "kpop_alphas": list(KPOP_ALPHAS),
        "no_history_modes": list(NO_HISTORY_MODES),
        "winner": winner,
        "variants": results,
        "diagnostics": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--out", type=Path, default=Path("reports/facets_v2.json"))
    args = parser.parse_args()

    from ml.engine.catalog import load_catalog

    cat = load_catalog(args.data_dir)
    report = evaluate_v2(cat, args.eval_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), "utf-8")
    print("winner:", report["winner"], flush=True)


if __name__ == "__main__":
    main()
