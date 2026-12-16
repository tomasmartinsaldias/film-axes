"""Offline clustering and definition package for taste-profile archetypes v2 (D-188, D-189).

Clusters MovieLens train users (no hold-out, >= 10 ratings) in `motifs + collab` (0.40 / 0.60)
with 32-dim PCA on motifs, selects k in [8, 14] by stability (ARI across 5 subsamples)
subject to min cluster share >= 3%, calibrates softmax(-d^2/T) on twin halves, evaluates
cold-start prediction from axes and axes + 5 favorites, and exports archetypes_v2.json + review.html.

Usage:
    python -m ml.offline.cluster_archetypes_v2 --data-dir C:/dev/austral/film-axes/data/artifacts --eval C:/dev/austral/film-axes/data/eval --out C:/dev/austral/film-axes/data/artifacts/probes/archetypes_v2
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from scipy import sparse
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score

from backend.copilot import COPILOT_FALLBACK_MODELS, COPILOT_MODEL, load_gemini_api_key
from contracts.schemas import HistoryItem
from ml.engine import cold_start_bayes as duels
from ml.engine.catalog import POSTER_BASE_URL, Catalog, load_catalog
from ml.engine.taste_profile import (
    BatchTasteProfiles,
    ContextIndex,
    GenomeBank,
    batch_taste_profiles,
    get_context_index,
    get_genome_bank,
    taste_profile,
)
from ml.eval.twin_profile import _build_halves, _normalize_rows, load_population

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
MIN_HISTORY = 10
FIT_SAMPLE_SIZE = 50_000
STABILITY_REPS = 5
K_RANGE = range(8, 15)
MIN_CLUSTER_SHARE = 0.03
PCA_DIMS = 32
WEIGHT_MOTIFS = 0.40
WEIGHT_COLLAB = 0.60
ALL_WEIGHTS = {"axes": 0.30, "motifs": 0.0, "collab": 0.50, "context": 0.20}

# Describable motif criteria
MOTIF_MIN_OOF_PEARSON = 0.60
MOTIF_MAX_R2_IMDB = 0.10
TOP_MOTIFS_PER_ARCHETYPE = 12

# Exemplar criteria
EXEMPLAR_MIN_VOTES = 100_000
EXEMPLAR_MIN_SHARE = 0.03
VARIED_MIN_SHARE = 0.02
LIKED_RATING = 4.0
TYPICAL_FILMS = 10
VARIED_FILMS = 8

# Cold-start evaluation
COLDSTART_TRAIN_N = 40_000
COLDSTART_TEST_N = 10_000
COLDSTART_DUEL_N = 2_000
FAVORITES_K = 5

SUSPECT_TAGS = (
    "pornography",
    "pointless",
    "stupid as hell",
    "nudity (full frontal - notable)",
)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    normed, _ = _normalize_rows(mat)
    return normed


def _combine_motifs_collab(motifs_pca: np.ndarray, collab: np.ndarray) -> np.ndarray:
    m_n = _l2_normalize(motifs_pca)
    c_n = _l2_normalize(collab)
    return _l2_normalize(np.hstack([WEIGHT_MOTIFS * m_n, WEIGHT_COLLAB * c_n]))


def _combine_all(
    axes: np.ndarray,
    motifs_pca: np.ndarray,
    collab: np.ndarray,
    context: np.ndarray,
) -> np.ndarray:
    parts = [
        ALL_WEIGHTS["axes"] * _l2_normalize(axes),
        ALL_WEIGHTS["motifs"] * _l2_normalize(motifs_pca),
        ALL_WEIGHTS["collab"] * _l2_normalize(collab),
        ALL_WEIGHTS["context"] * _l2_normalize(context),
    ]
    return _l2_normalize(np.hstack(parts))


def _load_movielens_arrays(
    eval_dir: Path,
    cat: Catalog,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ml_ratings_train (verified hold-out free), filter to catalog & >= MIN_HISTORY."""
    ratings = pl.read_parquet(
        eval_dir / "ml_ratings_train.parquet",
        columns=["user_id", "tconst", "rating", "timestamp"],
    )
    holdout = pl.read_parquet(eval_dir / "holdout_users.parquet")["user_id"]
    if ratings["user_id"].is_in(holdout.implode()).any():
        raise ValueError("hold-out users found in ml_ratings_train")

    tconst_map = pl.DataFrame({
        "tconst": cat.df["tconst"],
        "row_idx": np.arange(cat.df.height, dtype=np.int32),
    })
    ratings = ratings.join(tconst_map, on="tconst", how="inner")

    counts = ratings.group_by("user_id").len().filter(pl.col("len") >= MIN_HISTORY)
    ratings = ratings.join(counts.select("user_id"), on="user_id", how="inner")
    ratings = ratings.sort(["user_id", "timestamp", "tconst"])

    user_ids = ratings["user_id"].to_numpy()
    row_idx = ratings["row_idx"].to_numpy()
    rating_vals = ratings["rating"].to_numpy()
    days = (ratings["timestamp"].to_numpy() // 86_400) + date(1970, 1, 1).toordinal()
    return ratings, user_ids, row_idx, rating_vals, days


def _select_k_and_fit(
    X_all: np.ndarray,
    fit_idx: np.ndarray,
    rng: np.random.Generator,
) -> tuple[KMeans, np.ndarray, dict]:
    """Select k in K_RANGE by mean pairwise ARI across 5 subsamples, subject to min share >= 3%."""
    n_total = X_all.shape[0]
    X_fit = X_all[fit_idx]

    subsamples = [
        rng.choice(n_total, size=min(FIT_SAMPLE_SIZE, n_total), replace=False)
        for _ in range(STABILITY_REPS)
    ]

    table: dict[int, dict] = {}
    models: dict[int, KMeans] = {}
    labels_by_k: dict[int, np.ndarray] = {}

    for k in K_RANGE:
        sub_labels = []
        for rep in range(STABILITY_REPS):
            km_sub = KMeans(n_clusters=k, n_init=10, random_state=SEED + 100 + rep)
            km_sub.fit(X_all[subsamples[rep]])
            sub_labels.append(km_sub.predict(X_fit))

        aris = [
            float(adjusted_rand_score(sub_labels[i], sub_labels[j]))
            for i in range(STABILITY_REPS)
            for j in range(i + 1, STABILITY_REPS)
        ]
        mean_ari = float(np.mean(aris))
        std_ari = float(np.std(aris))

        km_main = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        km_main.fit(X_fit)
        all_labels = km_main.predict(X_all)
        counts = np.bincount(all_labels, minlength=k)
        shares = counts / n_total
        min_share = float(shares.min())
        max_share = float(shares.max())

        models[k] = km_main
        labels_by_k[k] = all_labels
        table[k] = {
            "k": k,
            "mean_ari": round(mean_ari, 5),
            "std_ari": round(std_ari, 5),
            "min_share": round(min_share, 5),
            "max_share": round(max_share, 5),
            "eligible": bool(min_share >= MIN_CLUSTER_SHARE),
            "inertia": round(float(km_main.inertia_), 2),
        }
        print(
            f"k={k:2d} | ARI={mean_ari:.4f}±{std_ari:.4f} | "
            f"min_share={min_share:.4f} | eligible={table[k]['eligible']}",
            flush=True,
        )

    eligible = [k for k in K_RANGE if table[k]["eligible"]]
    if not eligible:
        eligible = list(K_RANGE)
    best_k = max(eligible, key=lambda k: (table[k]["mean_ari"], -k))
    return models[best_k], labels_by_k[best_k], {"chosen_k": best_k, "by_k": table}


def _softmax_membership(X: np.ndarray, centroids: np.ndarray, T: float) -> np.ndarray:
    d2 = 2.0 - 2.0 * (X @ centroids.T)
    d2 = np.maximum(d2, 0.0)
    logits = -d2 / T
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def _calibrate_temperature(
    cat: Catalog,
    bank: GenomeBank,
    pca: PCA,
    centroids: np.ndarray,
) -> tuple[float, dict, list[dict]]:
    """Calibrate softmax(-d^2/T) on twin halves so predicted prob matches observed frequency."""
    people = load_population(cat)
    kept, prof_a, prof_b, _, _ = _build_halves(people, cat, bank, seed=SEED)

    def project(profs) -> np.ndarray:
        m = np.stack([p.motifs for p in profs]).astype(np.float64)
        c = np.stack([p.collab for p in profs]).astype(np.float64)
        return _combine_motifs_collab(pca.transform(m), c)

    Xa = project(prof_a)
    Xb = project(prof_b)

    d2_a = np.maximum(2.0 - 2.0 * (Xa @ centroids.T), 0.0)
    d2_b = np.maximum(2.0 - 2.0 * (Xb @ centroids.T), 0.0)
    top_a = np.argmin(d2_a, axis=1)
    top_b = np.argmin(d2_b, axis=1)

    top1_agree = float(np.mean(top_a == top_b))
    top3_a = np.argsort(d2_a, axis=1)[:, :3]
    top3_agree = float(np.mean([top_b[i] in top3_a[i] for i in range(len(kept))]))

    # Minimize NLL of A predicting B's hard cluster (properly calibrated multiclass probabilities)
    def nll(T: float) -> float:
        p_a = _softmax_membership(Xa, centroids, T)
        p_target = np.clip(p_a[np.arange(len(kept)), top_b], 1e-12, 1.0)
        return float(-np.mean(np.log(p_target)))

    res = minimize_scalar(nll, bounds=(0.01, 2.0), method="bounded")
    T_opt = float(res.x)
    p_a = _softmax_membership(Xa, centroids, T_opt)
    p_target = p_a[np.arange(len(kept)), top_b]

    # Decile calibration curve over all (person, cluster) pairs: p_a[i, k] vs 1[top_b[i] == k]
    n_people, n_k = p_a.shape
    y_one_hot = np.zeros_like(p_a)
    y_one_hot[np.arange(n_people), top_b] = 1.0
    p_flat = p_a.ravel()
    y_flat = y_one_hot.ravel()
    qs = np.quantile(p_flat, np.linspace(0.0, 1.0, 11))
    deciles = []
    for i in range(10):
        lo, hi = qs[i], qs[i + 1]
        mask = (p_flat >= lo) & (p_flat <= hi if i == 9 else p_flat < hi)
        if mask.any():
            deciles.append({
                "decile": i + 1,
                "n": int(mask.sum()),
                "mean_pred": round(float(p_flat[mask].mean()), 4),
                "obs_freq": round(float(y_flat[mask].mean()), 4),
            })

    top1_prob = p_a.max(axis=1)
    top1_dist = {
        "mean": round(float(top1_prob.mean()), 4),
        "p10": round(float(np.quantile(top1_prob, 0.10)), 4),
        "p25": round(float(np.quantile(top1_prob, 0.25)), 4),
        "p50": round(float(np.quantile(top1_prob, 0.50)), 4),
        "p75": round(float(np.quantile(top1_prob, 0.75)), 4),
        "p90": round(float(np.quantile(top1_prob, 0.90)), 4),
    }

    # Full-history membership for all people in twin_profile
    full_profiles = [taste_profile(p.items, cat, genome=bank) for p in kept]
    X_full = project(full_profiles)
    p_full = _softmax_membership(X_full, centroids, T_opt)
    people_records = [
        {
            "slug": p.slug,
            "source": p.source,
            "n_films": len(p.items),
            "probs": p_full[i].tolist(),
        }
        for i, p in enumerate(kept)
    ]

    cal_report = {
        "n_people": len(kept),
        "T": round(T_opt, 5),
        "nll": round(float(res.fun), 5),
        "top1_agreement": round(top1_agree, 4),
        "top3_agreement": round(top3_agree, 4),
        "mean_pA_on_topB": round(float(p_target.mean()), 4),
        "top1_prob_distribution": top1_dist,
        "decile_calibration": deciles,
    }
    return T_opt, cal_report, people_records


def _simulate_duels_batch(U: np.ndarray, cat: Catalog, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    difference = {
        pair: cat.M[cat.idx[a]].astype(np.float64) - cat.M[cat.idx[b]]
        for pair, a, b in cat.bank.select("pair_id", "tconst_a", "tconst_b").iter_rows()
    }
    out = np.empty((len(U), 7), dtype=np.float32)
    for i, u in enumerate(U):
        state = duels.cold_start_init(cat)
        while (pair := duels.cold_start_next(state, cat)) is not None:
            x = difference[pair] @ u + rng.normal(0, duels.NOISE_STD)
            choice = "a" if x > duels.DRAW_MARGIN else "b" if x < -duels.DRAW_MARGIN else "both"
            state = duels.cold_start_update(state, pair, choice, [], cat)
        out[i] = duels.cold_start_result(state).u
    return out


def _sample_favorites_features(
    ratings: pl.DataFrame,
    target_user_ids: np.ndarray,
    cat: Catalog,
    bank: GenomeBank,
    ctx: ContextIndex,
    pca: PCA,
    seed: int = SEED,
) -> np.ndarray:
    """Sample up to FAVORITES_K loved (>= 4.0) films per user and return [motifs_pca_norm*0.4, collab_norm*0.6]."""
    sub = ratings.filter(
        pl.col("user_id").is_in(target_user_ids.tolist()) & (pl.col("rating") >= LIKED_RATING)
    )
    # Deterministic random shuffle per user using hash/seed
    rng = np.random.default_rng(seed)
    sub = sub.with_columns(pl.Series("_rnd", rng.random(sub.height)))
    favs = (
        sub.sort(["user_id", "_rnd"])
        .group_by("user_id", maintain_order=True)
        .head(FAVORITES_K)
        .sort(["user_id", "timestamp", "tconst"])
    )
    days = (favs["timestamp"].to_numpy() // 86_400) + date(1970, 1, 1).toordinal()
    bp = batch_taste_profiles(
        favs["user_id"].to_numpy(),
        favs["row_idx"].to_numpy(),
        favs["rating"].to_numpy(),
        days,
        cat,
        genome=bank,
        context_index=ctx,
    )
    feats = _combine_motifs_collab(pca.transform(bp.motifs.astype(np.float64)), bp.collab.astype(np.float64))
    uid_to_row = {int(u): i for i, u in enumerate(bp.user_ids)}
    out = np.zeros((len(target_user_ids), feats.shape[1]), dtype=np.float32)
    for i, u in enumerate(target_user_ids):
        if (r := uid_to_row.get(int(u))) is not None:
            out[i] = feats[r]
    return out


def _eval_coldstart(
    ratings: pl.DataFrame,
    profiles: BatchTasteProfiles,
    labels: np.ndarray,
    fit_idx: np.ndarray,
    cat: Catalog,
    bank: GenomeBank,
    ctx: ContextIndex,
    pca: PCA,
) -> dict:
    """Train multinomial P(archetype | axes) and P(archetype | axes + 5 favs) and evaluate top-1/top-3."""
    n_total = len(profiles.user_ids)
    in_fit = np.zeros(n_total, dtype=bool)
    in_fit[fit_idx] = True
    non_fit = np.where(~in_fit)[0]

    rng = np.random.default_rng(SEED)
    train_idx = rng.choice(fit_idx, size=min(COLDSTART_TRAIN_N, len(fit_idx)), replace=False)
    test_idx = rng.choice(non_fit, size=min(COLDSTART_TEST_N, len(non_fit)), replace=False)

    def topk_acc(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        top1 = float(np.mean(np.argmax(probs, axis=1) == y_true))
        top3_idx = np.argsort(-probs, axis=1)[:, :3]
        top3 = float(np.mean([y_true[i] in top3_idx[i] for i in range(len(y_true))]))
        return {"top1": round(top1, 4), "top3": round(top3, 4)}

    X_ax_tr = profiles.axes[train_idx]
    X_ax_te = profiles.axes[test_idx]
    y_tr = labels[train_idx]
    y_te = labels[test_idx]

    clf_ax = LogisticRegression(max_iter=500, random_state=SEED)
    clf_ax.fit(X_ax_tr, y_tr)
    res_ax_hist = topk_acc(clf_ax.predict_proba(X_ax_te), y_te)

    # Post-duel simulated axes
    duel_u_te = _simulate_duels_batch(X_ax_te[:COLDSTART_DUEL_N], cat, seed=SEED)
    res_ax_duels = topk_acc(clf_ax.predict_proba(duel_u_te), y_te[:COLDSTART_DUEL_N])

    # Axes + 5 favorites
    fav_tr = _sample_favorites_features(ratings, profiles.user_ids[train_idx], cat, bank, ctx, pca, seed=SEED)
    fav_te = _sample_favorites_features(ratings, profiles.user_ids[test_idx], cat, bank, ctx, pca, seed=SEED + 1)

    X_both_tr = np.hstack([X_ax_tr, fav_tr])
    X_both_te = np.hstack([X_ax_te, fav_te])
    clf_both = LogisticRegression(max_iter=500, random_state=SEED)
    clf_both.fit(X_both_tr, y_tr)
    res_both_hist = topk_acc(clf_both.predict_proba(X_both_te), y_te)

    X_both_duels = np.hstack([duel_u_te, fav_te[:COLDSTART_DUEL_N]])
    res_both_duels = topk_acc(clf_both.predict_proba(X_both_duels), y_te[:COLDSTART_DUEL_N])

    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "n_duels_test": COLDSTART_DUEL_N,
        "axes_only_history": res_ax_hist,
        "axes_only_post_duels": res_ax_duels,
        "axes_plus_5favs_history": res_both_hist,
        "axes_plus_5favs_post_duels": res_both_duels,
    }


def _check_suspect_tags(
    cat: Catalog,
    bank: GenomeBank,
    people_records: list[dict] | None = None,
) -> dict:
    """Check whether D-187 suspect tags are imputation artifacts (has_real vs imputed)."""
    tag_idx = {t: i for i, t in enumerate(bank.tags)}
    has_real = bank.has_real if bank.has_real is not None else np.ones(cat.df.height, dtype=bool)
    out = {}
    for tag in SUSPECT_TAGS:
        if tag not in tag_idx:
            out[tag] = {"in_bank": False}
            continue
        j = tag_idx[tag]
        z_col = bank.Z[:, j].astype(np.float64)
        out[tag] = {
            "in_bank": True,
            "oof_pearson": round(float(bank.oof_pearson[j]), 4) if bank.oof_pearson is not None else None,
            "oof_pearson_short": round(float(bank.oof_pearson_short[j]), 4) if bank.oof_pearson_short is not None else None,
            "r2_imdb": round(float(bank.r2_imdb[j]), 4),
            "passes_describable_filter": bool(
                (bank.oof_pearson[j] >= MOTIF_MIN_OOF_PEARSON if bank.oof_pearson is not None else True)
                and bank.r2_imdb[j] < MOTIF_MAX_R2_IMDB
            ),
            "mean_z_real": round(float(z_col[has_real].mean()), 4),
            "mean_z_imputed": round(float(z_col[~has_real].mean()), 4),
            "std_z_real": round(float(z_col[has_real].std()), 4),
            "std_z_imputed": round(float(z_col[~has_real].std()), 4),
        }

    # Check the 5 sample people from D-187 if available
    sample_slugs = {"amandathejedi", "fashionista69", "flanaganfilm", "tedsmovies", "weardjupiter"}
    people = [p for p in load_population(cat) if p.slug in sample_slugs]
    per_person = {}
    for person in people:
        known = [h for h in person.items if h.tconst in cat.idx]
        rows = np.array([cat.idx[h.tconst] for h in known], dtype=int)
        real_mask = has_real[rows]
        person_tags = {}
        for tag in SUSPECT_TAGS:
            if tag not in tag_idx:
                continue
            j = tag_idx[tag]
            z_vals = bank.Z[rows, j].astype(np.float64)
            person_tags[tag] = {
                "mean_all": round(float(z_vals.mean()), 4),
                "mean_real_only": round(float(z_vals[real_mask].mean()), 4) if real_mask.any() else None,
                "mean_imputed_only": round(float(z_vals[~real_mask].mean()), 4) if (~real_mask).any() else None,
                "n_real": int(real_mask.sum()),
                "n_imputed": int((~real_mask).sum()),
            }
        per_person[person.slug] = person_tags
    return {"tags": out, "sample_people": per_person}


def _real_only_motif_means(
    user_ids: np.ndarray,
    row_idx: np.ndarray,
    labels_by_uid: np.ndarray,
    n_clusters: int,
    cat: Catalog,
    bank: GenomeBank,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean z of each tag per cluster and overall computed strictly on has_real films."""
    has_real = bank.has_real
    if has_real is None:
        return np.zeros((n_clusters, len(bank.tags))), np.zeros(len(bank.tags))

    real_mask = has_real[row_idx]
    r_rows = row_idx[real_mask]
    r_clusters = labels_by_uid[real_mask]

    # Sum Z over real ratings per cluster
    ind = sparse.csr_matrix(
        (np.ones(len(r_rows), dtype=np.float64), (r_clusters, r_rows)),
        shape=(n_clusters, cat.df.height),
    )
    cluster_sums = ind @ bank.Z.astype(np.float64)
    cluster_counts = np.bincount(r_clusters, minlength=n_clusters).astype(np.float64)[:, None]
    cluster_means = np.divide(cluster_sums, np.maximum(cluster_counts, 1.0))

    pop_sums = cluster_sums.sum(axis=0)
    pop_mean_real = pop_sums / max(float(cluster_counts.sum()), 1.0)
    return cluster_means, pop_mean_real


def _build_film_meta(cat: Catalog) -> dict[str, dict]:
    meta = {}
    for row in cat.df.select(
        "tconst", "title", "year", "original_language", "director_names", "poster_path", "num_votes"
    ).iter_rows(named=True):
        poster = row["poster_path"]
        meta[row["tconst"]] = {
            "tconst": row["tconst"],
            "title": row["title"],
            "year": int(row["year"]),
            "decade": int((row["year"] // 10) * 10),
            "language": row["original_language"] or "other",
            "directors": list(row["director_names"] or []),
            "poster_url": (POSTER_BASE_URL + poster) if poster else None,
            "num_votes": int(row["num_votes"]),
        }
    return meta


def _compute_archetype_packages(
    order: np.ndarray,
    labels: np.ndarray,
    ratings: pl.DataFrame,
    user_ids: np.ndarray,
    row_idx: np.ndarray,
    profiles: BatchTasteProfiles,
    cat: Catalog,
    bank: GenomeBank,
    ctx: ContextIndex,
    people_records: list[dict],
) -> list[dict]:
    k = len(order)
    inv_order = {int(old_k): new_pos for new_pos, old_k in enumerate(order)}
    ordered_labels = np.array([inv_order[int(c)] for c in labels], dtype=np.int32)

    # Map rating rows to cluster
    starts = np.flatnonzero(np.r_[True, user_ids[1:] != user_ids[:-1], True])
    rating_clusters = np.repeat(ordered_labels, np.diff(starts)).astype(np.int32)

    # Real-only motif means for imputation consistency check
    real_cluster_means, real_pop_mean = _real_only_motif_means(
        user_ids, row_idx, rating_clusters, k, cat, bank
    )

    # Describable motif mask
    oof_arr = bank.oof_pearson if bank.oof_pearson is not None else np.ones(len(bank.tags))
    describable_mask = (oof_arr >= MOTIF_MIN_OOF_PEARSON) & (bank.r2_imdb < MOTIF_MAX_R2_IMDB)
    pop_motifs_mean = profiles.motifs.mean(axis=0).astype(np.float64)
    pop_ctx_mean = profiles.context.mean(axis=0).astype(np.float64)

    # Exemplar table (>= 4.0*, >= 100k votes)
    known = cat.df.filter(pl.col("num_votes") >= EXEMPLAR_MIN_VOTES)["tconst"]
    cluster_df = pl.DataFrame(
        {"user_id": profiles.user_ids, "cluster": ordered_labels},
        schema_overrides={"user_id": ratings["user_id"].dtype},
    )
    liked = ratings.filter(
        (pl.col("rating") >= LIKED_RATING) & pl.col("tconst").is_in(known.implode())
    ).join(cluster_df, on="user_id")
    n_users = len(profiles.user_ids)
    film_table = (
        liked.group_by("cluster", "tconst")
        .len()
        .join(cluster_df.group_by("cluster").len(name="size"), on="cluster")
        .join(liked.group_by("tconst").len(name="all"), on="tconst")
        .filter(pl.col("len") >= VARIED_MIN_SHARE * pl.col("size"))
        .with_columns(
            share=pl.col("len") / pl.col("size"),
            lift=(pl.col("len") / pl.col("size")) / (pl.col("all") / n_users),
        )
        .sort(["cluster", "lift", "tconst"], descending=[False, True, False])
    )
    film_meta = _build_film_meta(cat)

    # `people_records` probabilities are already ordered as `a1..ak` by `_calibrate_temperature`.
    packages = []
    for c in range(k):
        mask = ordered_labels == c
        size = int(mask.sum())
        share_pop = size / n_users

        # 1. Motivos distintivos (top 12, one per synonym group, describable + real-only sign match)
        c_motifs_mean = profiles.motifs[mask].mean(axis=0).astype(np.float64)
        lift_all = c_motifs_mean - pop_motifs_mean
        lift_real = real_cluster_means[c] - real_pop_mean

        picked_idx: list[int] = []
        for j in np.argsort(-lift_all, kind="stable"):
            idx = int(j)
            if not describable_mask[idx]:
                continue
            if lift_all[idx] <= 0 or lift_real[idx] <= 0:
                continue
            if bank.synonym_adj is not None and any(bool(bank.synonym_adj[idx, p]) for p in picked_idx):
                continue
            picked_idx.append(idx)
            if len(picked_idx) >= TOP_MOTIFS_PER_ARCHETYPE:
                break

        motifs_list = [
            {
                "tag": bank.tags[idx],
                "lift": round(float(lift_all[idx]), 4),
                "lift_real_only": round(float(lift_real[idx]), 4),
                "oof_pearson": round(float(oof_arr[idx]), 4),
                "r2_imdb": round(float(bank.r2_imdb[idx]), 4),
            }
            for idx in picked_idx
        ]

        # 2. Películas típicas (10, share >= 3%, 1 per director)
        c_films = film_table.filter(pl.col("cluster") == c)
        typical: list[dict] = []
        used_dirs: set[str] = set()
        used_tconsts: set[str] = set()
        for row in c_films.filter(pl.col("share") >= EXEMPLAR_MIN_SHARE).iter_rows(named=True):
            tc = row["tconst"]
            m = film_meta[tc]
            dirs = set(m["directors"])
            if used_dirs.isdisjoint(dirs):
                typical.append({**m, "lift": round(float(row["lift"]), 3), "cluster_share": round(float(row["share"]), 4)})
                used_dirs.update(dirs)
                used_tconsts.add(tc)
            if len(typical) >= TYPICAL_FILMS:
                break

        # 3. Películas variadas (8, diverse decades/languages, disjoint from typical, 1 per director)
        varied: list[dict] = []
        used_dec_lang: set[tuple[int, str]] = set()
        used_decades: set[int] = set()
        used_langs: set[str] = set()
        candidates = [
            {**film_meta[row["tconst"]], "lift": round(float(row["lift"]), 3), "cluster_share": round(float(row["share"]), 4)}
            for row in c_films.iter_rows(named=True)
            if row["tconst"] not in used_tconsts
        ]
        # Pass 1: maximize new (decade, language), preferring new decade or new language
        for cand in candidates:
            if not used_dirs.isdisjoint(cand["directors"]):
                continue
            dl = (cand["decade"], cand["language"])
            if dl in used_dec_lang:
                continue
            if cand["decade"] in used_decades and cand["language"] in used_langs and len(varied) < 5:
                continue
            varied.append(cand)
            used_dirs.update(cand["directors"])
            used_dec_lang.add(dl)
            used_decades.add(cand["decade"])
            used_langs.add(cand["language"])
            if len(varied) >= VARIED_FILMS:
                break
        # Pass 2: fill up to VARIED_FILMS if needed
        if len(varied) < VARIED_FILMS:
            for cand in candidates:
                if cand["tconst"] in {v["tconst"] for v in varied}:
                    continue
                if not used_dirs.isdisjoint(cand["directors"]):
                    continue
                dl = (cand["decade"], cand["language"])
                if dl in used_dec_lang:
                    continue
                varied.append(cand)
                used_dirs.update(cand["directors"])
                used_dec_lang.add(dl)
                if len(varied) >= VARIED_FILMS:
                    break

        # 4. Contexto (dominant decades & languages vs population)
        c_ctx_mean = profiles.context[mask].mean(axis=0).astype(np.float64)
        ctx_delta = c_ctx_mean - pop_ctx_mean
        decades_ctx = []
        langs_ctx = []
        for idx, lbl in enumerate(ctx.labels):
            d_val = float(ctx_delta[idx])
            if lbl.startswith("decade:"):
                decades_ctx.append({"label": lbl.split(":", 1)[1], "delta": round(d_val, 4)})
            elif lbl.startswith("lang:"):
                langs_ctx.append({"label": lbl.split(":", 1)[1], "delta": round(d_val, 4)})
        decades_ctx.sort(key=lambda x: -x["delta"])
        langs_ctx.sort(key=lambda x: -x["delta"])

        # 5. Personas (top 5 by soft membership)
        ranked_people = sorted(
            people_records,
            key=lambda r: -r["probs"][c],
        )[:5]
        personas = [
            {
                "slug": p["slug"],
                "source": p["source"],
                "n_films": p["n_films"],
                "membership": round(float(p["probs"][c]), 4),
            }
            for p in ranked_people
        ]

        packages.append({
            "id": f"a{c + 1}",
            "size": size,
            "share": round(share_pop, 4),
            "axes_mean": [round(float(x), 4) for x in profiles.axes[mask].mean(axis=0)],
            "motifs": motifs_list,
            "typical_films": typical,
            "varied_films": varied,
            "context": {
                "top_decades": decades_ctx[:4],
                "top_languages": langs_ctx[:4],
            },
            "personas": personas,
            "name": "",
            "description": "",
            "llm_prompt": "",
        })

    return packages


def _build_llm_prompt(pkg: dict) -> str:
    motifs_str = ", ".join(m["tag"] for m in pkg["motifs"][:10])
    typical_str = ", ".join(f"{f['title']} ({f['year']})" for f in pkg["typical_films"][:6])
    varied_str = ", ".join(f"{f['title']} ({f['year']}, {f['language']})" for f in pkg["varied_films"][:4])
    decades_str = ", ".join(f"{d['label']} ({d['delta']:+.3f})" for d in pkg["context"]["top_decades"][:3])
    langs_str = ", ".join(f"{l['label']} ({l['delta']:+.3f})" for l in pkg["context"]["top_languages"][:3])
    return (
        "Sos un editor de cine que redacta arquetipos de espectadores para una app en castellano rioplatense/neutro.\n"
        "Estilo de referencia (segunda persona o descripción directa, sin jerga técnica, sin mencionar ejes ni algoritmos):\n"
        '- Nombre: "Cinéfilo de Mirada Irónica"\n'
        '  Descripción: "Te atrae que la forma y el tono se noten: humor seco, distancia y escala chica antes que épica o lágrima."\n'
        '- Nombre: "Habitante de la Ambigüedad"\n'
        '  Descripción: "Cine de autor exigente: atmósfera antes que trama, sentido abierto y mirada distante."\n\n'
        f"Datos del arquetipo {pkg['id']} ({pkg['share']*100:.1f}% del público):\n"
        f"- Motivos distintivos: {motifs_str}\n"
        f"- Películas típicas: {typical_str}\n"
        f"- Películas variadas: {varied_str}\n"
        f"- Décadas dominantes vs población: {decades_str}\n"
        f"- Idiomas dominantes vs población: {langs_str}\n\n"
        "Devolvé únicamente un JSON válido con dos claves: \"name\" (2 a 5 palabras, evocador y específico) "
        "y \"description\" (exactamente 2 frases en castellano, en segunda persona, sin jerga técnica)."
    )


async def _generate_llm_drafts_async(packages: list[dict], cache_path: Path) -> bool:
    cache: dict[str, dict] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    for pkg in packages:
        pkg["llm_prompt"] = _build_llm_prompt(pkg)
        aid = pkg["id"]
        if aid in cache and cache[aid].get("name") and cache[aid].get("description"):
            pkg["name"] = cache[aid]["name"]
            pkg["description"] = cache[aid]["description"]

    if all(pkg.get("name") and pkg.get("description") for pkg in packages):
        return True

    api_key = load_gemini_api_key() or load_gemini_api_key(ROOT / ".env")
    if not api_key:
        return False

    models = [COPILOT_MODEL, *[m for m in COPILOT_FALLBACK_MODELS.split(",") if m.strip()]]
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "description": {"type": "string"},
        },
        "required": ["name", "description"],
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        for pkg in packages:
            aid = pkg["id"]
            if aid in cache and cache[aid].get("name") and cache[aid].get("description"):
                pkg["name"] = cache[aid]["name"]
                pkg["description"] = cache[aid]["description"]
                continue

            body = {
                "contents": [{"parts": [{"text": pkg["llm_prompt"]}]}],
                "generationConfig": {
                    "temperature": 0.3,
                    "maxOutputTokens": 512,
                    "responseMimeType": "application/json",
                    "responseSchema": schema,
                },
            }
            for model in models:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                try:
                    resp = await client.post(url, json=body, headers={"x-goog-api-key": api_key})
                    resp.raise_for_status()
                    parts = resp.json()["candidates"][0]["content"]["parts"]
                    raw_text = "".join(p.get("text", "") for p in parts)
                    parsed = json.loads(raw_text)
                    pkg["name"] = str(parsed["name"]).strip()
                    pkg["description"] = str(parsed["description"]).strip()
                    cache[aid] = {"name": pkg["name"], "description": pkg["description"], "model": model}
                    break
                except Exception as exc:
                    print(f"LLM draft failed for {aid} on {model}: {exc}", flush=True)

    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def build_review_html(artifact: dict) -> str:
    """Build self-contained dark-mode review.html (responsive down to 390px)."""
    archetypes = artifact["archetypes"]
    initial_json = json.dumps(
        [
            {
                "id": a["id"],
                "name": a["name"] or f"Arquetipo {a['id']}",
                "description": a["description"] or "",
                "status": "pending",
            }
            for a in archetypes
        ],
        ensure_ascii=False,
    )

    cards_html = []
    for a in archetypes:
        aid = html.escape(a["id"])
        pct = f"{a['share'] * 100:.1f}%"
        motifs_html = "".join(
            f'<span class="chip">{html.escape(m["tag"])} <em>+{m["lift"]:.2f}</em></span>'
            for m in a["motifs"]
        )
        def film_grid(films: list[dict]) -> str:
            items = []
            for f in films:
                poster = (
                    f'<img src="{html.escape(f["poster_url"])}" alt="{html.escape(f["title"])}" loading="lazy" />'
                    if f.get("poster_url")
                    else '<div class="no-poster">Sin póster</div>'
                )
                items.append(
                    f'<div class="film">'
                    f'{poster}'
                    f'<div class="film-title">{html.escape(f["title"])}</div>'
                    f'<div class="film-meta">{f["year"]} · {html.escape(f["language"])} · ×{f["lift"]:.1f}</div>'
                    f'</div>'
                )
            return "".join(items)

        decades_str = ", ".join(f"{html.escape(d['label'])} ({d['delta']:+.3f})" for d in a["context"]["top_decades"])
        langs_str = ", ".join(f"{html.escape(l['label'])} ({l['delta']:+.3f})" for l in a["context"]["top_languages"])
        personas_str = ", ".join(
            f"{html.escape(p['slug'])} ({p['membership']*100:.1f}%)" for p in a["personas"]
        )

        cards_html.append(f"""
        <article class="card" data-id="{aid}">
          <header class="card-head">
            <div class="badge-row">
              <span class="badge">{aid}</span>
              <span class="size">{pct} ({a['size']:,} usuarios)</span>
            </div>
            <div class="status-btns">
              <button type="button" class="btn-status" data-set="ok">OK</button>
              <button type="button" class="btn-status" data-set="fix">Corregir</button>
            </div>
          </header>
          <label class="field">
            <span>Nombre</span>
            <input type="text" class="inp-name" value="{html.escape(a['name'] or '')}" placeholder="Nombre del arquetipo" />
          </label>
          <label class="field">
            <span>Descripción (2 frases, segunda persona)</span>
            <textarea class="inp-desc" rows="3" placeholder="Descripción...">{html.escape(a['description'] or '')}</textarea>
          </label>
          <section class="sec">
            <h3>Motivos distintivos (top 12)</h3>
            <div class="chips">{motifs_html}</div>
          </section>
          <section class="sec">
            <h3>Contexto y personas</h3>
            <p class="meta-line"><strong>Décadas:</strong> {decades_str}</p>
            <p class="meta-line"><strong>Idiomas:</strong> {langs_str}</p>
            <p class="meta-line"><strong>Personas top 5:</strong> {personas_str}</p>
          </section>
          <section class="sec">
            <h3>Películas típicas ({len(a['typical_films'])})</h3>
            <div class="films">{film_grid(a['typical_films'])}</div>
          </section>
          <section class="sec">
            <h3>Películas variadas ({len(a['varied_films'])})</h3>
            <div class="films">{film_grid(a['varied_films'])}</div>
          </section>
        </article>
        """)

    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Revisión Arquetipos v2 (k={len(archetypes)})</title>
  <style>
    :root {{
      --bg: #0f1115;
      --card: #171a21;
      --border: #2a2f3a;
      --text: #eef1f6;
      --muted: #9aa3b2;
      --accent: #e5a93c;
      --ok: #2ea043;
      --fix: #d9534f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 16px;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      line-height: 1.45;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    .topbar {{
      position: sticky; top: 0; z-index: 10;
      background: rgba(15, 17, 21, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 0; margin-bottom: 16px;
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    }}
    .topbar h1 {{ font-size: 1.1rem; margin: 0; }}
    .btn-copy {{
      background: var(--accent); color: #111; border: none; border-radius: 8px;
      padding: 9px 14px; font-weight: 700; cursor: pointer; font-size: 0.9rem;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 14px; margin-bottom: 16px;
    }}
    .card.is-ok {{ border-color: var(--ok); }}
    .card.is-fix {{ border-color: var(--fix); }}
    .card-head {{
      display: flex; flex-wrap: wrap; gap: 8px; justify-content: space-between; align-items: center;
      margin-bottom: 10px;
    }}
    .badge-row {{ display: flex; gap: 8px; align-items: center; }}
    .badge {{
      background: #252a36; color: var(--accent); font-weight: 700;
      padding: 3px 9px; border-radius: 6px; font-size: 0.85rem;
    }}
    .size {{ color: var(--muted); font-size: 0.85rem; }}
    .status-btns {{ display: flex; gap: 6px; }}
    .btn-status {{
      background: #232834; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 6px 11px; cursor: pointer; font-size: 0.85rem;
    }}
    .btn-status.active[data-set="ok"] {{ background: var(--ok); border-color: var(--ok); color: #fff; }}
    .btn-status.active[data-set="fix"] {{ background: var(--fix); border-color: var(--fix); color: #fff; }}
    .field {{ display: block; margin-bottom: 10px; }}
    .field span {{ display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 4px; }}
    .inp-name, .inp-desc {{
      width: 100%; background: #0f1218; color: var(--text);
      border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
      font: inherit; font-size: 0.95rem;
    }}
    .sec {{ margin-top: 12px; }}
    .sec h3 {{ font-size: 0.85rem; color: var(--muted); margin: 0 0 6px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .chip {{
      background: #222733; border: 1px solid var(--border); border-radius: 999px;
      padding: 3px 9px; font-size: 0.8rem;
    }}
    .chip em {{ font-style: normal; color: var(--accent); }}
    .meta-line {{ margin: 4px 0; font-size: 0.85rem; color: var(--text); }}
    .films {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); gap: 8px;
    }}
    .film {{ font-size: 0.75rem; }}
    .film img, .no-poster {{
      width: 100%; aspect-ratio: 2/3; object-fit: cover; border-radius: 6px;
      background: #101319; display: block;
    }}
    .no-poster {{ display: flex; align-items: center; justify-content: center; color: var(--muted); }}
    .film-title {{ font-weight: 600; margin-top: 4px; }}
    .film-meta {{ color: var(--muted); }}
    @media (max-width: 420px) {{
      body {{ padding: 10px; }}
      .films {{ grid-template-columns: repeat(3, 1fr); }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="topbar">
      <h1>Revisión Arquetipos v2 (k={len(archetypes)})</h1>
      <button type="button" class="btn-copy" id="copyBtn">Copiar respuestas</button>
    </div>
    {''.join(cards_html)}
  </div>
  <script>
    const STORAGE_KEY = "film_axes_archetypes_v2_review";
    const DEFAULTS = {initial_json};
    let state = Object.fromEntries(DEFAULTS.map(d => [d.id, d]));
    try {{
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {{
        const saved = JSON.parse(raw);
        for (const [id, val] of Object.entries(saved)) {{
          if (state[id]) state[id] = {{ ...state[id], ...val }};
        }}
      }}
    }} catch (_) {{}}

    function save() {{
      try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (_) {{}}
    }}

    document.querySelectorAll(".card").forEach(card => {{
      const id = card.dataset.id;
      const nameEl = card.querySelector(".inp-name");
      const descEl = card.querySelector(".inp-desc");
      const btns = card.querySelectorAll(".btn-status");

      function renderStatus() {{
        const st = state[id].status;
        card.classList.toggle("is-ok", st === "ok");
        card.classList.toggle("is-fix", st === "fix");
        btns.forEach(b => b.classList.toggle("active", b.dataset.set === st));
      }}

      nameEl.value = state[id].name;
      descEl.value = state[id].description;
      renderStatus();

      nameEl.addEventListener("input", () => {{ state[id].name = nameEl.value; save(); }});
      descEl.addEventListener("input", () => {{ state[id].description = descEl.value; save(); }});
      btns.forEach(b => b.addEventListener("click", () => {{
        state[id].status = state[id].status === b.dataset.set ? "pending" : b.dataset.set;
        renderStatus();
        save();
      }}));
    }});

    document.getElementById("copyBtn").addEventListener("click", async () => {{
      const out = DEFAULTS.map(d => state[d.id]);
      const text = JSON.stringify(out, null, 2);
      try {{
        await navigator.clipboard.writeText(text);
        document.getElementById("copyBtn").textContent = "Copiado ✓";
        setTimeout(() => document.getElementById("copyBtn").textContent = "Copiar respuestas", 1800);
      }} catch (_) {{
        prompt("Copiá el JSON:", text);
      }}
    }});
  </script>
</body>
</html>
"""


def run_pipeline(data_dir: Path, eval_dir: Path, out_dir: Path, *, skip_llm: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DATA_DIR"] = str(data_dir)

    cat = load_catalog(data_dir)
    bank = get_genome_bank(cat)
    if bank is None:
        raise RuntimeError(f"genome_full.npz not found in {data_dir}")
    ctx = get_context_index(cat)

    print("Loading MovieLens train ratings...", flush=True)
    ratings, user_ids, row_idx, rating_vals, days = _load_movielens_arrays(eval_dir, cat)
    print("Computing vectorized taste profiles...", flush=True)
    profiles = batch_taste_profiles(
        user_ids, row_idx, rating_vals, days, cat, genome=bank, context_index=ctx
    )
    n_users = len(profiles.user_ids)
    print(f"Computed profiles for {n_users:,} users.", flush=True)

    rng = np.random.default_rng(SEED)
    fit_idx = rng.choice(n_users, size=min(FIT_SAMPLE_SIZE, n_users), replace=False)

    print(f"Fitting {PCA_DIMS}-dim PCA on motifs...", flush=True)
    pca = PCA(n_components=PCA_DIMS, random_state=SEED)
    pca.fit(profiles.motifs[fit_idx].astype(np.float64))
    motifs_pca = pca.transform(profiles.motifs.astype(np.float64))

    X_mc = _combine_motifs_collab(motifs_pca, profiles.collab.astype(np.float64))
    model, labels, selection = _select_k_and_fit(X_mc, fit_idx, rng)
    best_k = selection["chosen_k"]

    # Compare against `all` space at best_k
    X_all = _combine_all(
        profiles.axes.astype(np.float64),
        motifs_pca,
        profiles.collab.astype(np.float64),
        profiles.context.astype(np.float64),
    )
    km_all = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X_all[fit_idx])
    labels_all = km_all.predict(X_all)
    ari_vs_all = float(adjusted_rand_score(labels, labels_all))
    all_shares = np.bincount(labels_all, minlength=best_k) / n_users

    # Order clusters largest to smallest
    counts = np.bincount(labels, minlength=best_k)
    order = np.argsort(-counts, kind="stable")
    centroids_ordered = _l2_normalize(model.cluster_centers_[order])

    print("Calibrating softmax temperature T on twin halves...", flush=True)
    T_opt, cal_report, people_records = _calibrate_temperature(cat, bank, pca, centroids_ordered)

    print("Evaluating cold-start predictors...", flush=True)
    coldstart_report = _eval_coldstart(ratings, profiles, labels, fit_idx, cat, bank, ctx, pca)

    print("Checking suspect tags & building archetype packages...", flush=True)
    suspect_report = _check_suspect_tags(cat, bank)
    packages = _compute_archetype_packages(
        order, labels, ratings, user_ids, row_idx, profiles, cat, bank, ctx, people_records
    )

    llm_used = False
    if not skip_llm:
        llm_used = asyncio.run(
            _generate_llm_drafts_async(packages, out_dir / "archetypes_v2_llm_cache.json")
        )
    else:
        for pkg in packages:
            pkg["llm_prompt"] = _build_llm_prompt(pkg)

    artifact = {
        "version": "2.0.0",
        "space": {
            "name": "motifs+collab",
            "weights": {"motifs": WEIGHT_MOTIFS, "collab": WEIGHT_COLLAB},
            "pca_dims": PCA_DIMS,
            "pca_explained_variance_sum": round(float(pca.explained_variance_ratio_.sum()), 4),
        },
        "population": {
            "n_users": n_users,
            "fit_sample": len(fit_idx),
            "seed": SEED,
        },
        "k": best_k,
        "selection": selection,
        "comparison_vs_all": {
            "ari_vs_all": round(ari_vs_all, 4),
            "all_min_share": round(float(all_shares.min()), 4),
            "all_max_share": round(float(all_shares.max()), 4),
        },
        "calibration": cal_report,
        "coldstart": coldstart_report,
        "suspect_tags_check": suspect_report,
        "llm_drafts_generated": llm_used,
        "archetypes": packages,
    }

    (out_dir / "archetypes_v2.json").write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "review.html").write_text(build_review_html(artifact), encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "artifacts")
    parser.add_argument("--eval", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "artifacts" / "probes" / "archetypes_v2",
    )
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.eval, args.out, skip_llm=args.skip_llm)


if __name__ == "__main__":
    main()
