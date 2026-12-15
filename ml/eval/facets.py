"""Faceted user profiles and own-rating anchors evaluation (issue #63, D-126).

    python -m ml.eval.facets --data-dir <artifacts> --eval-dir <eval>

Evaluates variants A, B, C1, C, D0, D and E on the 500 tuning users (never the 1,500 report users) and writes
reports/facets.json with metrics, D-126 verdicts and diagnostics.
"""

import argparse
import itertools
import json
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from contracts.schemas import HistoryItem, UserVector
from ml.engine import letterboxd_parser
from ml.engine.catalog import Catalog
from ml.engine.hybrid_scorer import axis_affinity, collaborative, effective_weights, familiarity as person_affinity
from ml.engine.reranker_explainer import _ranked

from .harness import SEED, EvalUser, Evaluator, build_vectors, load_users, paired, split_users, summary

W1_GRID = (0.3, 0.55, 0.8, 1.1)
FIXED_WEIGHTS = {"w2": 0.40, "w3": 0.12, "w4": 0.0, "w5": 0.20}
SIGMAS = (0.5, 1.0)
LAMBDAS = (0.5, 1.0)
KAPPA_CONTROL = 5.0
MIN_ANCHORS_FOR_SPLIT = 10
MIN_CLUSTER_SIZE = 5
MIN_SILHOUETTE = 0.15
MIN_GAIN = 0.03
NOVELTY_MARGIN = 0.02
LOW_RATED_MARGIN = 0.02
SIMPLICITY_ORDER = ("A", "B", "C1", "C", "D", "E")


def local_rating_z(items: list[HistoryItem]) -> np.ndarray:
    """Z-score of each rated film against the user's HEART_WINDOW closest rated films in time.

    Uses the same window and boundary tie handling as `letterboxd_parser._heart_habit`. Unrated films get 0.0.
    """
    z = np.zeros(len(items), dtype=np.float64)
    rated_idx = [i for i, h in enumerate(items) if h.rating is not None]
    if not rated_idx:
        return z

    own = np.array([2.0 * items[i].rating for i in rated_idx], dtype=np.float64)
    days = np.array(
        [
            d.toordinal() if (d := (items[i].logged_date or items[i].watched_date)) is not None else np.nan
            for i in rated_idx
        ],
        dtype=np.float64,
    )
    overall_mean = float(own.mean())
    overall_std = float(own.std())
    means = np.full(len(rated_idx), overall_mean, dtype=np.float64)
    stds = np.full(len(rated_idx), overall_std, dtype=np.float64)

    dated = ~np.isnan(days)
    if dated.any():
        window = min(letterboxd_parser.HEART_WINDOW, int(dated.sum()))
        dated_days = days[dated]
        dated_own = own[dated]
        for day in np.unique(dated_days):
            distance = np.abs(dated_days - day)
            edge = np.partition(distance, window - 1)[window - 1]
            inside = dated_own[distance < edge]
            tied = dated_own[distance == edge]
            rem = window - len(inside)
            mean = (inside.sum() + rem * tied.mean()) / window
            mean2 = ((inside**2).sum() + rem * (tied**2).mean()) / window
            std = float(np.sqrt(max(0.0, mean2 - mean**2)))
            mask = days == day
            means[mask] = mean
            stds[mask] = std

    denom = np.maximum(stds, letterboxd_parser.SIGMA_FLOOR)
    z[rated_idx] = (own - means) / denom
    return z


def own_rating_anchors(
    items: list[HistoryItem], cat: Catalog, u: list[float] | np.ndarray
) -> tuple[list[str], list[str]]:
    """(positive anchors, rejection films) from local rating z-scores without subtracting IMDb."""
    known = [h for h in items if h.tconst in cat.idx]
    if not known:
        return [], []
    z = local_rating_z(known)
    anchors = [
        i
        for i in np.argsort(-z, kind="stable")
        if z[i] > letterboxd_parser.ANCHOR_DELTA or (known[i].liked and z[i] > 0)
    ]
    if len(anchors) < letterboxd_parser.MIN_ANCHORS:
        rows = [cat.idx[h.tconst] for h in known]
        M = cat.M[rows].astype(np.float64)
        hearted = [i for i, h in enumerate(known) if h.liked]
        closest = np.argsort(np.linalg.norm(M - np.asarray(u, dtype=np.float64), axis=1), kind="stable")
        anchors = list(dict.fromkeys([*anchors, *hearted, *closest]))[: letterboxd_parser.MIN_ANCHORS]

    rejections = [
        i
        for i in np.argsort(z, kind="stable")
        if known[i].rating is not None and z[i] < -letterboxd_parser.ANCHOR_DELTA
    ]
    return [known[i].tconst for i in anchors], [known[i].tconst for i in rejections]


def fit_facets(points: np.ndarray, max_k: int = 3) -> np.ndarray:
    """Cluster anchor vectors into 1 to `max_k` facet centers using KMeans + silhouette."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        cols = pts.shape[1] if pts.ndim == 2 else 7
        return np.empty((0, cols), dtype=np.float64)
    if len(pts) < MIN_ANCHORS_FOR_SPLIT or max_k < 2:
        return pts.mean(axis=0, keepdims=True)

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n_unique = len(np.unique(pts, axis=0))
    candidates: list[tuple[float, int, np.ndarray]] = []
    for k in range(2, min(max_k, n_unique) + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(pts)
        labels = km.labels_
        counts = np.bincount(labels, minlength=k)
        if len(np.unique(labels)) < k or counts.min() < MIN_CLUSTER_SIZE:
            continue
        sil = float(silhouette_score(pts, labels))
        if sil >= MIN_SILHOUETTE:
            candidates.append((sil, -k, km.cluster_centers_))
    if candidates:
        return max(candidates)[2]
    return pts.mean(axis=0, keepdims=True)


def center_similarity(M: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    """(N,) max_k (2 * exp(-||m - c_k||^2 / (2 * sigma^2)) - 1) in [-1, 1]; zeros if no centers."""
    if len(centers) == 0:
        return np.zeros(len(M), dtype=np.float64)
    diff = M.astype(np.float64)[:, None, :] - centers[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    sims = 2.0 * np.exp(-dist2 / (2.0 * sigma * sigma)) - 1.0
    return np.clip(sims.max(axis=1), -1.0, 1.0)


def facet_affinity(
    M: np.ndarray,
    pos_centers: np.ndarray,
    sigma: float,
    neg_centers: np.ndarray | None = None,
    lam: float = 0.0,
) -> np.ndarray:
    """Axis affinity from positive (and optional rejection) facet centers, clipped to [-1, 1]."""
    aff = center_similarity(M, pos_centers, sigma)
    if neg_centers is not None and len(neg_centers) > 0 and lam:
        aff = np.clip(aff - lam * center_similarity(M, neg_centers, sigma), -1.0, 1.0)
    return aff


def _anchor_points(tconsts: list[str], cat: Catalog) -> np.ndarray:
    rows = [cat.idx[t] for t in dict.fromkeys(tconsts) if t in cat.idx]
    return cat.M[rows].astype(np.float64) if rows else np.empty((0, cat.M.shape[1]), dtype=np.float64)


def passes_bar(cand: Mapping[str, np.ndarray], ref: Mapping[str, np.ndarray]) -> dict:
    """Evaluate D-126 adoption criteria of `cand` against `ref`."""
    highres = paired(cand["ndcg10_highres"], ref["ndcg10_highres"])
    liked = paired(cand["ndcg10_liked"], ref["ndcg10_liked"])
    ref_high = float(np.nanmean(ref["ndcg10_highres"]))
    ref_liked = float(np.nanmean(ref["ndcg10_liked"]))
    gain_high = highres["diff"] / ref_high if ref_high else 0.0
    gain_liked = liked["diff"] / ref_liked if ref_liked else 0.0

    win_high = gain_high >= MIN_GAIN and highres["ci_low"] > 0
    win_liked = gain_liked >= MIN_GAIN and liked["ci_low"] > 0
    other_ok = (win_high and liked["ci_high"] >= 0) or (win_liked and highres["ci_high"] >= 0)
    novelty_diff = float(np.nanmean(cand["novelty10"] - ref["novelty10"]))
    low_rated_diff = float(np.nanmean(cand["low_rated10"] - ref["low_rated10"]))
    adopted = bool((win_high or win_liked) and other_ok and novelty_diff >= -NOVELTY_MARGIN and low_rated_diff <= LOW_RATED_MARGIN)
    return {
        "adopted": adopted,
        "ndcg10_highres": {**highres, "relative_gain": round(float(gain_high), 5)},
        "ndcg10_liked": {**liked, "relative_gain": round(float(gain_liked), 5)},
        "novelty_diff": round(novelty_diff, 5),
        "low_rated_diff": round(low_rated_diff, 5),
    }


def select_winner(
    runs: Mapping[str, Mapping[str, np.ndarray]], verdicts: Mapping[str, Mapping]
) -> str:
    """Choose winner under D-126: simplest passing variant indistinguishable from the best passing one."""
    # D0 is a diagnostic control for D (own-rating anchors without facets), not in D-126's simplicity order
    passing = [name for name in SIMPLICITY_ORDER if name != "A" and verdicts.get(name, {}).get("adopted")]
    if not passing:
        return "A"
    # Pick the top performer among passing variants by primary headline NDCG, then liked NDCG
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
        indistinguishable = (
            diff_high["ci_low"] <= 0 <= diff_high["ci_high"]
            and diff_liked["ci_low"] <= 0 <= diff_liked["ci_high"]
        )
        if indistinguishable:
            return candidate
    return best


def _build_kappa_users(users: list[EvalUser], cat: Catalog, kappa: float) -> list[EvalUser]:
    """Rebuild EvalUser copies using a different `letterboxd_parser.KAPPA`."""
    cloned = [
        EvalUser(
            user_id=u.user_id,
            items=u.items,
            ratings=u.ratings,
            relevant=u.relevant.copy(),
            liked=u.liked.copy(),
        )
        for u in users
    ]
    prev_kappa = letterboxd_parser.KAPPA
    letterboxd_parser.KAPPA = kappa
    try:
        build_vectors(cloned, cat, letterboxd_parser.CHOICE_WEIGHT)
    finally:
        letterboxd_parser.KAPPA = prev_kappa
    return cloned


def _user_copy_with_anchors(user: EvalUser, anchors_pool: list[str]) -> UserVector:
    return user.vector.model_copy(update={"anchors_pool": anchors_pool})


def _cluster_diagnostics(centers_list: list[np.ndarray]) -> dict:
    ks = [len(c) for c in centers_list]
    n = len(ks)
    dists = []
    for c in centers_list:
        if len(c) >= 2:
            pair = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
            dists.append(float(pair[np.triu_indices(len(c), 1)].mean()))
    return {
        "n_users": n,
        "k_share": {str(k): round(sum(x == k for x in ks) / n, 4) for k in (1, 2, 3)},
        "mean_interfacet_dist": round(float(np.mean(dists)), 5) if dists else 0.0,
    }


def _stability_diagnostics(users: list[EvalUser], cat: Catalog, *, own_anchors: bool = False) -> dict:
    """Split each user's history into interleaved halves by date and measure facet and u stability."""
    facet_dists = []
    cosines = []
    u_dists = []
    for user in users:
        ordered = sorted(
            user.items,
            key=lambda h: (h.watched_date or h.logged_date or date.min, h.tconst),
        )
        half_a, half_b = ordered[0::2], ordered[1::2]
        if not half_a or not half_b:
            continue
        vec_a = letterboxd_parser.user_from_history(half_a, [], cat)
        vec_b = letterboxd_parser.user_from_history(half_b, [], cat)
        ua, ub = np.array(vec_a.u, dtype=np.float64), np.array(vec_b.u, dtype=np.float64)
        denom = float(np.linalg.norm(ua) * np.linalg.norm(ub))
        if denom:
            cosines.append(float(ua @ ub / denom))
        u_dists.append(float(np.linalg.norm(ua - ub)))

        anc_a = own_rating_anchors(half_a, cat, ua)[0] if own_anchors else vec_a.anchors_pool
        anc_b = own_rating_anchors(half_b, cat, ub)[0] if own_anchors else vec_b.anchors_pool
        ca = fit_facets(_anchor_points(anc_a, cat), max_k=3)
        cb = fit_facets(_anchor_points(anc_b, cat), max_k=3)
        if len(ca) and len(cb):
            cost = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
            r_idx, c_idx = linear_sum_assignment(cost)
            facet_dists.append(float(cost[r_idx, c_idx].mean()))
    return {
        "n_users": len(facet_dists),
        "mean_matched_facet_dist": round(float(np.mean(facet_dists)), 5) if facet_dists else 0.0,
        "median_matched_facet_dist": round(float(np.median(facet_dists)), 5) if facet_dists else 0.0,
        "mean_u_cosine": round(float(np.mean(cosines)), 5) if cosines else 0.0,
        "mean_u_dist": round(float(np.mean(u_dists)), 5) if u_dists else 0.0,
    }


def _anchor_diff_diagnostics(users: list[EvalUser], own_pos: dict[int, list[str]], own_neg: dict[int, list[str]]) -> dict:
    changed, dropped, added, jaccards, n_curr, n_own, n_rej = [], [], [], [], [], [], []
    for u in users:
        curr = set(u.vector.anchors_pool)
        zloc = set(own_pos[u.user_id])
        changed.append(len(curr ^ zloc))
        dropped.append(len(curr - zloc))
        added.append(len(zloc - curr))
        union = len(curr | zloc)
        jaccards.append(len(curr & zloc) / union if union else 1.0)
        n_curr.append(len(curr))
        n_own.append(len(zloc))
        n_rej.append(len(own_neg[u.user_id]))
    return {
        "median_changed": float(np.median(changed)),
        "mean_changed": round(float(np.mean(changed)), 2),
        "median_dropped": float(np.median(dropped)),
        "median_added": float(np.median(added)),
        "median_jaccard": round(float(np.median(jaccards)), 4),
        "median_n_current": float(np.median(n_curr)),
        "median_n_own": float(np.median(n_own)),
        "median_n_rejections": float(np.median(n_rej)),
    }


def _term_influence(
    users: list[EvalUser],
    cat: Catalog,
    weights: Mapping[str, float],
    affinity_fn: Callable[[EvalUser], np.ndarray],
    user_vec_fn: Callable[[EvalUser], UserVector],
    top_n: int = 100,
) -> dict[str, float]:
    """Mean std of each weighted score term across the top-100 candidates (point 5 of issue #63)."""
    quality = 1.0 / (1.0 + np.exp(-cat.df["imdb_z"].to_numpy().astype(np.float64)))
    stds = {k: [] for k in ("axes", "knn", "imdb", "person")}
    for user in users:
        uvec = user_vec_fn(user)
        aff = affinity_fn(user)
        sig = collaborative(uvec, cat)
        ax_w, knn_w = effective_weights(cat, sig, weights)
        pers = person_affinity(uvec, cat) if weights.get("w5") else np.zeros(cat.df.height)
        total = ax_w * aff + weights["w3"] * quality + weights.get("w5", 0.0) * pers
        if sig is not None:
            total = total + knn_w * sig
        top = _ranked(total, user.candidates)[:top_n]
        stds["axes"].append(float(np.std(ax_w[top] * aff[top])))
        stds["knn"].append(float(np.std(knn_w[top] * sig[top])) if sig is not None else 0.0)
        stds["imdb"].append(float(np.std(weights["w3"] * quality[top])))
        stds["person"].append(float(np.std(weights.get("w5", 0.0) * pers[top])))
    return {k: round(float(np.mean(v)), 5) for k, v in stds.items()}


def _prepare_base(
    eval_users: list[EvalUser],
    cat: Catalog,
    uvec_fn: Callable[[EvalUser], UserVector],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Precompute the non-axial score terms and axis-weight redistribution using engine primitives."""
    quality = 1.0 / (1.0 + np.exp(-cat.df["imdb_z"].to_numpy().astype(np.float64)))
    base_rest: dict[int, np.ndarray] = {}
    moved_w2: dict[int, np.ndarray] = {}
    probe_weights = {"w1": 1.0, **FIXED_WEIGHTS}
    for user in eval_users:
        uvec = uvec_fn(user)
        sig = collaborative(uvec, cat)
        ax_w, knn_w = effective_weights(cat, sig, probe_weights)
        moved_w2[user.user_id] = ax_w - 1.0
        rest = FIXED_WEIGHTS["w3"] * quality
        if sig is not None:
            rest = rest + knn_w * sig
        if FIXED_WEIGHTS.get("w5"):
            rest = rest + FIXED_WEIGHTS["w5"] * person_affinity(uvec, cat)
        base_rest[user.user_id] = rest
    return base_rest, moved_w2


def _make_scorer(
    w1: float,
    base_rest: Mapping[int, np.ndarray],
    moved_w2: Mapping[int, np.ndarray],
    affinities: Mapping[int, np.ndarray],
) -> Callable[[EvalUser], np.ndarray]:
    return lambda user: (w1 + moved_w2[user.user_id]) * affinities[user.user_id] + base_rest[user.user_id]


def evaluate_variants(cat: Catalog, eval_dir: Path) -> dict:
    """Run all variants (A, B, C1, C, D0, D, E) on the 500 tuning users."""
    holdout = pl.read_parquet(eval_dir / "holdout_users.parquet")["user_id"].to_list()
    tuning_ids = split_users(holdout)[0]
    users = load_users(cat, eval_dir, tuning_ids)
    build_vectors(users, cat, letterboxd_parser.CHOICE_WEIGHT)
    users_b = _build_kappa_users(users, cat, KAPPA_CONTROL)
    evaluator = Evaluator(cat)

    # Precompute anchors and facet centers per user once
    curr_k1, curr_k3 = {}, {}
    own_pos, own_neg = {}, {}
    own_k3, own_neg_k3 = {}, {}
    uvec_own = {}
    for user in users:
        uid = user.user_id
        pts_curr = _anchor_points(user.vector.anchors_pool, cat)
        curr_k1[uid] = fit_facets(pts_curr, max_k=1)
        curr_k3[uid] = fit_facets(pts_curr, max_k=3)

        pos_anc, neg_anc = own_rating_anchors(user.items, cat, user.vector.u)
        own_pos[uid] = pos_anc
        own_neg[uid] = neg_anc
        uvec_own[uid] = _user_copy_with_anchors(user, pos_anc)
        own_k3[uid] = fit_facets(_anchor_points(pos_anc, cat), max_k=3)
        own_neg_k3[uid] = fit_facets(_anchor_points(neg_anc, cat), max_k=3)

    # Precompute non-axial terms per user-group (A/C1/C, B, D0/D/E)
    base_a, moved_a = _prepare_base(users, cat, lambda u: u.vector)
    base_b, moved_b = _prepare_base(users_b, cat, lambda u: u.vector)
    base_own, moved_own = _prepare_base(users, cat, lambda u: uvec_own[u.user_id])

    axis_a = {u.user_id: axis_affinity(u.vector, cat).astype(np.float64) for u in users}
    axis_b = {u.user_id: axis_affinity(u.vector, cat).astype(np.float64) for u in users_b}

    def run_variant(
        eval_users: list[EvalUser],
        configs: list[dict],
        scorer_factory: Callable[[dict], Callable[[EvalUser], np.ndarray]],
    ) -> tuple[dict, dict[str, np.ndarray], list[dict]]:
        grid = []
        best_cfg, best_run, best_score = None, None, -np.inf
        for cfg in configs:
            run = evaluator.run(eval_users, scorer_factory(cfg))
            row = {**cfg, **summary(run)}
            grid.append(row)
            val = float(np.nanmean(run["ndcg10_highres"]))
            if val > best_score:
                best_score = val
                best_cfg, best_run = cfg, run
        return best_cfg, best_run, grid

    configs_w1 = [{"w1": w1} for w1 in W1_GRID]
    configs_sigma = [{"sigma": s, "w1": w1} for s, w1 in itertools.product(SIGMAS, W1_GRID)]
    configs_e = [{"sigma": s, "lam": lam, "w1": w1} for s, lam, w1 in itertools.product(SIGMAS, LAMBDAS, W1_GRID)]

    results: dict[str, dict] = {}
    best_runs: dict[str, dict[str, np.ndarray]] = {}
    best_cfgs: dict[str, dict] = {}

    def record(name: str, eval_users: list[EvalUser], cfgs: list[dict], factory) -> None:
        best_cfg, best_run, grid = run_variant(eval_users, cfgs, factory)
        best_runs[name] = best_run
        best_cfgs[name] = best_cfg
        results[name] = {"best_config": best_cfg, "summary": summary(best_run), "grid": grid}
        print(name, best_cfg, results[name]["summary"], flush=True)

    record("A", users, configs_w1, lambda c: _make_scorer(c["w1"], base_a, moved_a, axis_a))
    record("B", users_b, configs_w1, lambda c: _make_scorer(c["w1"], base_b, moved_b, axis_b))
    record("D0", users, configs_w1, lambda c: _make_scorer(c["w1"], base_own, moved_own, axis_a))

    # Compute faceted affinities one sigma/variant at a time to bound peak memory
    c1_aff = {s: {u.user_id: facet_affinity(cat.M, curr_k1[u.user_id], s) for u in users} for s in SIGMAS}
    record("C1", users, configs_sigma, lambda c: _make_scorer(c["w1"], base_a, moved_a, c1_aff[c["sigma"]]))
    del c1_aff

    c_aff = {s: {u.user_id: facet_affinity(cat.M, curr_k3[u.user_id], s) for u in users} for s in SIGMAS}
    record("C", users, configs_sigma, lambda c: _make_scorer(c["w1"], base_a, moved_a, c_aff[c["sigma"]]))
    del c_aff

    d_aff = {s: {u.user_id: facet_affinity(cat.M, own_k3[u.user_id], s) for u in users} for s in SIGMAS}
    record("D", users, configs_sigma, lambda c: _make_scorer(c["w1"], base_own, moved_own, d_aff[c["sigma"]]))

    neg_aff = {s: {u.user_id: center_similarity(cat.M, own_neg_k3[u.user_id], s) for u in users} for s in SIGMAS}
    e_aff = {
        (s, lam): {
            u.user_id: (
                np.clip(d_aff[s][u.user_id] - lam * neg_aff[s][u.user_id], -1.0, 1.0)
                if len(own_neg_k3[u.user_id])
                else d_aff[s][u.user_id]
            )
            for u in users
        }
        for s, lam in itertools.product(SIGMAS, LAMBDAS)
    }
    del d_aff, neg_aff
    record("E", users, configs_e, lambda c: _make_scorer(c["w1"], base_own, moved_own, e_aff[(c["sigma"], c["lam"])]))
    del e_aff

    ref_a = best_runs["A"]
    verdicts: dict[str, dict] = {}
    for name in ("B", "C1", "C", "D0", "D", "E"):
        v = passes_bar(best_runs[name], ref_a)
        if name == "E":
            vs_d = passes_bar(best_runs["E"], best_runs["D"])
            v = {**v, "vs_D": vs_d, "adopted": bool(v["adopted"] and vs_d["adopted"])}
        verdicts[name] = v
        results[name]["verdict"] = v

    winner = select_winner(best_runs, verdicts)

    def aff_fn_for(variant: str) -> Callable[[EvalUser], np.ndarray]:
        cfg = best_cfgs[variant]
        if variant in ("A", "B", "D0"):
            return lambda u: axis_affinity(u.vector, cat)
        if variant == "C1":
            return lambda u: facet_affinity(cat.M, curr_k1[u.user_id], cfg["sigma"])
        if variant == "C":
            return lambda u: facet_affinity(cat.M, curr_k3[u.user_id], cfg["sigma"])
        if variant == "D":
            return lambda u: facet_affinity(cat.M, own_k3[u.user_id], cfg["sigma"])
        return lambda u: facet_affinity(
            cat.M, own_k3[u.user_id], cfg["sigma"], own_neg_k3[u.user_id], cfg["lam"]
        )

    def uvec_fn_for(variant: str) -> Callable[[EvalUser], UserVector]:
        if variant in ("D0", "D", "E"):
            return lambda u: uvec_own[u.user_id]
        return lambda u: u.vector

    influence = {
        "A": _term_influence(
            users, cat, {"w1": best_cfgs["A"]["w1"], **FIXED_WEIGHTS}, aff_fn_for("A"), uvec_fn_for("A")
        )
    }
    if winner != "A":
        eval_users_w = users_b if winner == "B" else users
        influence[winner] = _term_influence(
            eval_users_w,
            cat,
            {"w1": best_cfgs[winner]["w1"], **FIXED_WEIGHTS},
            aff_fn_for(winner),
            uvec_fn_for(winner),
        )

    diagnostics = {
        "clusters_current_anchors": _cluster_diagnostics([curr_k3[u.user_id] for u in users]),
        "clusters_own_anchors": _cluster_diagnostics([own_k3[u.user_id] for u in users]),
        "stability_current_anchors": _stability_diagnostics(users, cat, own_anchors=False),
        "stability_own_anchors": _stability_diagnostics(users, cat, own_anchors=True),
        "anchor_diff": _anchor_diff_diagnostics(users, own_pos, own_neg),
        "term_influence_top100": influence,
    }

    return {
        "users": len(users),
        "fixed_weights": FIXED_WEIGHTS,
        "w1_grid": list(W1_GRID),
        "sigmas": list(SIGMAS),
        "lambdas": list(LAMBDAS),
        "winner": winner,
        "variants": results,
        "diagnostics": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--out", type=Path, default=Path("reports/facets.json"))
    args = parser.parse_args()

    from ml.engine.catalog import load_catalog

    cat = load_catalog(args.data_dir)
    report = evaluate_variants(cat, args.eval_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), "utf-8")
    print("winner:", report["winner"], flush=True)


if __name__ == "__main__":
    main()
