"""Diagnostic and single-factor ablation for archetypes v3 (Step 1, D-200).

Part A (Diagnostic on v2, k=8):
  A1. Per-cluster rating-year distribution (MovieLens timestamp) and release-decade distribution.
  A2. Variance decomposition (R^2 per component & variance-weighted total R^2) of
      `motifs_PCA32` and `collab` explained by user median rating year and median liked release year.

Part B (Single-factor ablations, k=8 fixed, SEED=42, no user reweighting):
  B0: v2 baseline (control reproducing D-189).
  B1: Recent cohort only (timestamp >= 2012-01-01 UTC, >= 10 ratings; relax to 2010 if < 20,000 users).
  B2: Contrast-only user profiles (share=1.0, W_contrast @ Z and W_contrast @ svd64, no choice component).
  B3: Linearly residualize all 844 Genome tags against catalog release `year` (keep all 844 tags).
  B4: B1 + B2 + B3 combined.

Part C (Prepare Step 2):
  Save the cleanest `users x motifs` matrix (.npz + metadata) to out_dir for AA/NMF in Step 2.

Usage:
    python -m ml.offline.archetypes_v3_paso1 \
        --data-dir C:/dev/austral/film-axes/data/artifacts \
        --eval C:/dev/austral/film-axes/data/eval \
        --out C:/dev/austral/film-axes/data/artifacts/probes/archetypes_v3_paso1
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from contracts.schemas import HistoryItem
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.taste_profile import (
    HALF_LIFE_DAYS,
    SIGMA_FLOOR,
    BatchTasteProfiles,
    ContextIndex,
    GenomeBank,
    _blended_layer,
    _population_weights,
    _recency_weights,
    _residuals,
    batch_taste_profiles,
    get_context_index,
    get_genome_bank,
    taste_profile,
)
from ml.eval.twin_profile import PersonEntry, _build_halves, load_population
from ml.offline.cluster_archetypes_v2 import (
    FIT_SAMPLE_SIZE,
    LIKED_RATING,
    MIN_HISTORY,
    PCA_DIMS,
    SEED,
    STABILITY_REPS,
    WEIGHT_COLLAB,
    WEIGHT_MOTIFS,
    _build_film_meta,
    _calibrate_temperature,
    _combine_motifs_collab,
    _compute_archetype_packages,
    _l2_normalize,
    _load_movielens_arrays,
    _softmax_membership,
    build_review_html,
)

FIXED_K = 8
COHORT_YEAR_PRIMARY = 2012
COHORT_YEAR_FALLBACK = 2010
MIN_COHORT_USERS = 20_000
COLDSTART_SAMPLE_K = 5
COLDSTART_BOOTSTRAPS = 200
MAX_DECADE_PP_TARGET = 10.0
MIN_STABILITY_ARI = 0.80
MAX_TOP1_DROP_PP = 5.0


def residualize_genome_against_year(cat: Catalog, bank: GenomeBank) -> GenomeBank:
    """Linearly residualize each Genome tag against catalog `year` and re-standardize per regime."""
    if len(bank.tags) == 0 or bank.Z.shape[1] == 0:
        return bank

    year = cat.df["year"].to_numpy().astype(np.float64)
    yc = year - year.mean()
    y_var = float(yc @ yc)
    vals = bank.Z.astype(np.float64).copy()
    if y_var > 0:
        vc = vals - vals.mean(axis=0, keepdims=True)
        slopes = (yc @ vc) / y_var
        vals = vals - np.outer(yc, slopes)

    if bank.has_real is not None:
        masks = (bank.has_real, ~bank.has_real)
    else:
        masks = (np.ones(cat.df.height, dtype=bool),)

    for mask in masks:
        if not mask.any():
            continue
        sub = vals[mask]
        mean = sub.mean(axis=0, keepdims=True)
        std = sub.std(axis=0, keepdims=True)
        vals[mask] = np.where(std > 0, (sub - mean) / np.where(std > 0, std, 1.0), 0.0)

    Z_res = vals.astype(np.float32, copy=False)
    pop_mean = (_population_weights(cat) @ Z_res.astype(np.float64)).astype(np.float32)
    return GenomeBank(
        tags=bank.tags,
        Z=Z_res,
        pop_mean=pop_mean,
        r2_imdb=bank.r2_imdb,
        synonym_adj=bank.synonym_adj,
        discarded_by_corr=bank.discarded_by_corr,
        oof_pearson=bank.oof_pearson,
        oof_pearson_short=bank.oof_pearson_short,
        has_real=bank.has_real,
    )


def compute_contrast_only_batch(
    user_ids: np.ndarray,
    row_idx: np.ndarray,
    ratings: np.ndarray,
    days: np.ndarray,
    cat: Catalog,
    bank: GenomeBank,
    *,
    chunk_size: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute contrast-only (share=1.0, no choice component) motifs and collab matrices."""
    from scipy import sparse

    n_ratings = len(user_ids)
    n_motifs = len(bank.tags)
    n_svd = cat.svd.shape[1]
    if n_ratings == 0:
        return np.empty((0, n_motifs), dtype=np.float32), np.empty((0, n_svd), dtype=np.float32)

    starts = np.flatnonzero(np.r_[True, user_ids[1:] != user_ids[:-1], True])
    n_users = len(starts) - 1
    motifs_out = np.empty((n_users, n_motifs), dtype=np.float32)
    collab_out = np.empty((n_users, n_svd), dtype=np.float32)

    cat_imdb = cat.df["average_rating"].to_numpy().astype(np.float64)
    n_cat = cat.df.height
    Z64 = bank.Z.astype(np.float64)
    svd64 = cat.svd.astype(np.float64)

    for c_start in range(0, n_users, chunk_size):
        c_end = min(c_start + chunk_size, n_users)
        u_count = c_end - c_start
        r_start = int(starts[c_start])
        r_end = int(starts[c_end])
        nnz = r_end - r_start

        indptr = starts[c_start : c_end + 1] - r_start
        cols = row_idx[r_start:r_end].astype(np.int32)
        w_contrast = np.zeros(nnz, dtype=np.float64)

        for i in range(u_count):
            s = int(starts[c_start + i])
            e = int(starts[c_start + i + 1])
            ls = s - r_start
            le = e - r_start

            d = days[s:e]
            weights = 0.5 ** ((int(d.max()) - d) / HALF_LIFE_DAYS)
            own = 2.0 * ratings[s:e].astype(np.float64)
            imdb = cat_imdb[row_idx[s:e]]
            own_z = (own - own.mean()) / max(float(own.std()), SIGMA_FLOOR)
            public_z = (imdb - imdb.mean()) / max(float(imdb.std()), SIGMA_FLOOR)
            delta = own_z - public_z
            delta[np.abs(delta) < 1e-9] = 0.0

            signed = delta * weights
            denom = float(np.abs(signed).sum())
            if denom > 0:
                w_contrast[ls:le] = signed / (denom + 1e-9)

        W_con = sparse.csr_matrix((w_contrast, cols, indptr), shape=(u_count, n_cat))
        motifs_out[c_start:c_end] = (W_con @ Z64).astype(np.float32)
        collab_out[c_start:c_end] = (W_con @ svd64).astype(np.float32)

    return motifs_out, collab_out


def contrast_only_person_vectors(
    items: list[HistoryItem],
    cat: Catalog,
    bank: GenomeBank,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute contrast-only (motifs, collab) vectors for a HistoryItem list using taste_profile primitives."""
    known = [h for h in items if h.tconst in cat.idx]
    if not known:
        return np.zeros(len(bank.tags), dtype=np.float32), np.zeros(cat.svd.shape[1], dtype=np.float32)
    rows = [cat.idx[h.tconst] for h in known]
    imdb = cat.df["average_rating"].to_numpy()[rows].astype(np.float64)
    weights = _recency_weights(known)
    delta = _residuals(known, imdb)
    signed = delta * weights
    denom = float(np.abs(signed).sum())
    if denom <= 0:
        return np.zeros(len(bank.tags), dtype=np.float32), np.zeros(cat.svd.shape[1], dtype=np.float32)
    motifs = _blended_layer(bank.Z[rows], bank.pop_mean, weights, signed, denom, 1.0)
    collab = ((signed @ cat.svd[rows].astype(np.float64)) / (denom + 1e-9)).astype(np.float32)
    return motifs, collab


def compute_user_medians(
    ratings: pl.DataFrame,
    cat: Catalog,
    ordered_user_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (median_rating_year, median_liked_release_year) aligned with `ordered_user_ids`."""
    cat_years = cat.df.select(["tconst", "year"])
    r_aug = ratings.join(cat_years, on="tconst", how="inner").with_columns(
        pl.from_epoch("timestamp", time_unit="s").dt.year().cast(pl.Float64).alias("rating_year"),
        pl.col("year").cast(pl.Float64).alias("release_year"),
    )

    med_rate = r_aug.group_by("user_id").agg(
        pl.col("rating_year").median().alias("med_rating_year"),
        pl.col("release_year").median().alias("med_all_release_year"),
    )
    med_liked = (
        r_aug.filter(pl.col("rating") >= LIKED_RATING)
        .group_by("user_id")
        .agg(pl.col("release_year").median().alias("med_liked_release_year"))
    )

    base = pl.DataFrame({"user_id": ordered_user_ids})
    joined = (
        base.join(med_rate, on="user_id", how="left")
        .join(med_liked, on="user_id", how="left")
        .with_columns(
            pl.coalesce(["med_liked_release_year", "med_all_release_year"]).alias("med_liked_year")
        )
    )
    return (
        joined["med_rating_year"].to_numpy().astype(np.float64),
        joined["med_liked_year"].to_numpy().astype(np.float64),
    )


def variance_decomposition(
    X: np.ndarray,
    rating_year: np.ndarray,
    liked_year: np.ndarray,
    *,
    top_n_components: int = 10,
) -> dict:
    """Compute per-component and variance-weighted total R^2 of `X` explained by cohort & content."""
    X64 = np.asarray(X, dtype=np.float64)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    comp_var = np.mean(Xc**2, axis=0)
    total_var = float(comp_var.sum())
    if total_var <= 0:
        return {"total_var": 0.0, "weighted_r2_rating_year": 0.0, "weighted_r2_liked_year": 0.0, "weighted_r2_joint": 0.0}

    z1 = rating_year - rating_year.mean()
    z2 = liked_year - liked_year.mean()
    Z = np.column_stack([z1, z2])

    # Single predictors
    z1_ss = float(z1 @ z1)
    z2_ss = float(z2 @ z2)
    n = float(len(z1))
    var_x = comp_var * n

    r2_1 = np.where(var_x > 0, ((z1 @ Xc) ** 2) / (z1_ss * np.where(var_x > 0, var_x, 1.0)), 0.0)
    r2_2 = np.where(var_x > 0, ((z2 @ Xc) ** 2) / (z2_ss * np.where(var_x > 0, var_x, 1.0)), 0.0)

    # Joint OLS: beta = (Z^T Z)^-1 Z^T Xc
    ztz = Z.T @ Z
    beta = np.linalg.solve(ztz, Z.T @ Xc)
    X_hat = Z @ beta
    ss_hat = np.sum(X_hat**2, axis=0)
    r2_joint = np.where(var_x > 0, ss_hat / np.where(var_x > 0, var_x, 1.0), 0.0)

    w_r2_1 = float(np.sum(comp_var * r2_1) / total_var)
    w_r2_2 = float(np.sum(comp_var * r2_2) / total_var)
    w_r2_joint = float(np.sum(comp_var * r2_joint) / total_var)

    order = np.argsort(-comp_var)[:top_n_components]
    per_comp = [
        {
            "component": int(j),
            "var_share": round(float(comp_var[j] / total_var), 5),
            "r2_rating_year": round(float(r2_1[j]), 5),
            "r2_liked_year": round(float(r2_2[j]), 5),
            "r2_joint": round(float(r2_joint[j]), 5),
        }
        for j in order
    ]
    return {
        "n_users": int(X64.shape[0]),
        "n_dims": int(X64.shape[1]),
        "corr_rating_year_vs_liked_year": round(float(np.corrcoef(z1, z2)[0, 1]), 4),
        "weighted_r2_rating_year": round(w_r2_1, 5),
        "weighted_r2_liked_year": round(w_r2_2, 5),
        "weighted_r2_joint": round(w_r2_joint, 5),
        "unique_r2_rating_year": round(max(0.0, w_r2_joint - w_r2_2), 5),
        "unique_r2_liked_year": round(max(0.0, w_r2_joint - w_r2_1), 5),
        "shared_r2": round(max(0.0, w_r2_1 + w_r2_2 - w_r2_joint), 5),
        "top_components": per_comp,
    }


def run_part_a_diagnostic(
    ratings: pl.DataFrame,
    profiles: BatchTasteProfiles,
    motifs_pca: np.ndarray,
    labels_ordered: np.ndarray,
    cat: Catalog,
    ctx: ContextIndex,
    med_rating_year: np.ndarray,
    med_liked_year: np.ndarray,
) -> dict:
    """Run Part A diagnostic on v2 (k=8): per-cluster rating/release distributions + variance decomposition."""
    pop_ctx_mean = profiles.context.astype(np.float64).mean(axis=0)
    decade_indices = [(idx, lbl.split(":", 1)[1]) for idx, lbl in enumerate(ctx.labels) if lbl.startswith("decade:")]

    clusters_diag = []
    n_users = len(labels_ordered)
    for c in range(FIXED_K):
        mask = labels_ordered == c
        size = int(mask.sum())
        ry = med_rating_year[mask]
        ly = med_liked_year[mask]

        c_ctx_mean = profiles.context[mask].astype(np.float64).mean(axis=0)
        deltas = {dec: round(float(c_ctx_mean[idx] - pop_ctx_mean[idx]) * 100.0, 2) for idx, dec in decade_indices}
        top_dec = max(deltas.items(), key=lambda kv: abs(kv[1]))

        clusters_diag.append({
            "id": f"a{c + 1}",
            "size": size,
            "share_pct": round(100.0 * size / n_users, 2),
            "rating_year": {
                "mean": round(float(ry.mean()), 2),
                "median": round(float(np.median(ry)), 2),
                "p10": round(float(np.quantile(ry, 0.10)), 2),
                "p25": round(float(np.quantile(ry, 0.25)), 2),
                "p75": round(float(np.quantile(ry, 0.75)), 2),
                "p90": round(float(np.quantile(ry, 0.90)), 2),
                "pct_lt_2005": round(float(np.mean(ry < 2005) * 100.0), 2),
                "pct_2005_2011": round(float(np.mean((ry >= 2005) & (ry < 2012)) * 100.0), 2),
                "pct_ge_2012": round(float(np.mean(ry >= 2012) * 100.0), 2),
            },
            "liked_release_year": {
                "mean": round(float(ly.mean()), 2),
                "median": round(float(np.median(ly)), 2),
                "p10": round(float(np.quantile(ly, 0.10)), 2),
                "p90": round(float(np.quantile(ly, 0.90)), 2),
            },
            "max_abs_decade_delta_pp": abs(top_dec[1]),
            "dominant_decade_delta": {"decade": top_dec[0], "delta_pp": top_dec[1]},
            "decade_deltas_pp": deltas,
        })

    var_motifs_raw = variance_decomposition(motifs_pca, med_rating_year, med_liked_year)
    var_motifs_l2 = variance_decomposition(_l2_normalize(motifs_pca), med_rating_year, med_liked_year)
    var_collab_raw = variance_decomposition(profiles.collab, med_rating_year, med_liked_year)
    var_collab_l2 = variance_decomposition(_l2_normalize(profiles.collab.astype(np.float64)), med_rating_year, med_liked_year)
    X_mc = _combine_motifs_collab(motifs_pca, profiles.collab.astype(np.float64))
    var_combined = variance_decomposition(X_mc, med_rating_year, med_liked_year)

    return {
        "clusters": clusters_diag,
        "variance_decomposition": {
            "motifs_pca32_raw": var_motifs_raw,
            "motifs_pca32_l2": var_motifs_l2,
            "collab_raw": var_collab_raw,
            "collab_l2": var_collab_l2,
            "combined_X_mc": var_combined,
        },
    }


def _compute_max_decade_delta_pp(
    context_mat: np.ndarray,
    labels_ordered: np.ndarray,
    ctx: ContextIndex,
) -> tuple[float, list[dict]]:
    pop_mean = context_mat.astype(np.float64).mean(axis=0)
    decade_indices = [(idx, lbl.split(":", 1)[1]) for idx, lbl in enumerate(ctx.labels) if lbl.startswith("decade:")]
    per_cluster = []
    overall_max = 0.0
    for c in range(FIXED_K):
        mask = labels_ordered == c
        c_mean = context_mat[mask].astype(np.float64).mean(axis=0) if mask.any() else np.zeros_like(pop_mean)
        best_dec, best_val = max(
            ((dec, float(c_mean[idx] - pop_mean[idx]) * 100.0) for idx, dec in decade_indices),
            key=lambda kv: abs(kv[1]),
        )
        overall_max = max(overall_max, abs(best_val))
        per_cluster.append({"id": f"a{c + 1}", "decade": best_dec, "delta_pp": round(best_val, 2)})
    return round(overall_max, 2), per_cluster


def _stability_ari_k8(X_all: np.ndarray, fit_idx: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    n_total = X_all.shape[0]
    X_fit = X_all[fit_idx]
    pool = np.arange(n_total)
    sub_labels = []
    for rep in range(STABILITY_REPS):
        sub_idx = rng.choice(pool, size=min(FIT_SAMPLE_SIZE, n_total), replace=False)
        km_sub = KMeans(n_clusters=FIXED_K, n_init=10, random_state=SEED + 100 + rep)
        km_sub.fit(X_all[sub_idx])
        sub_labels.append(km_sub.predict(X_fit))
    aris = [
        float(adjusted_rand_score(sub_labels[i], sub_labels[j]))
        for i in range(STABILITY_REPS)
        for j in range(i + 1, STABILITY_REPS)
    ]
    return float(np.mean(aris)), float(np.std(aris))


def _eval_people_and_coldstart(
    people: list[PersonEntry],
    cat: Catalog,
    bank: GenomeBank,
    pca: PCA,
    centroids_ordered: np.ndarray,
    *,
    contrast_only: bool,
) -> dict:
    """Evaluate N=111 twin halves agreement, coverage, T calibration, and 5-film x 200-rep bootstrap."""
    # Twin halves with standard or contrast-only projection
    kept, prof_a, prof_b, _, _ = _build_halves(people, cat, bank, seed=SEED)

    def project_items(items: list[HistoryItem]) -> np.ndarray:
        if contrast_only:
            m, c = contrast_only_person_vectors(items, cat, bank)
        else:
            p = taste_profile(items, cat, genome=bank)
            m, c = p.motifs, p.collab
        m_pca = pca.transform(m[None, :].astype(np.float64))
        return _combine_motifs_collab(m_pca, c[None, :].astype(np.float64))[0]

    # For halves, we need the exact half-item lists if contrast_only=True
    if contrast_only:
        rng_split = np.random.default_rng(SEED)
        Xa_list, Xb_list = [], []
        for p in people:
            known = [h for h in p.items if h.tconst in cat.idx]
            if len(known) < 20:
                continue
            perm = rng_split.permutation(len(known))
            mid = len(known) // 2
            Xa_list.append(project_items([known[i] for i in perm[:mid]]))
            Xb_list.append(project_items([known[i] for i in perm[mid:]]))
        Xa = np.vstack(Xa_list)
        Xb = np.vstack(Xb_list)
    else:
        ma = np.stack([p.motifs for p in prof_a]).astype(np.float64)
        mb = np.stack([p.motifs for p in prof_b]).astype(np.float64)
        ca = np.stack([p.collab for p in prof_a]).astype(np.float64)
        cb = np.stack([p.collab for p in prof_b]).astype(np.float64)
        Xa = _combine_motifs_collab(pca.transform(ma), ca)
        Xb = _combine_motifs_collab(pca.transform(mb), cb)

    from scipy.optimize import minimize_scalar

    d2_a = np.maximum(2.0 - 2.0 * (Xa @ centroids_ordered.T), 0.0)
    d2_b = np.maximum(2.0 - 2.0 * (Xb @ centroids_ordered.T), 0.0)
    top_a = np.argmin(d2_a, axis=1)
    top_b = np.argmin(d2_b, axis=1)
    top1_agree = float(np.mean(top_a == top_b))
    top3_a = np.argsort(d2_a, axis=1)[:, :3]
    top3_agree = float(np.mean([top_b[i] in top3_a[i] for i in range(len(kept))]))

    def nll(T: float) -> float:
        p_a = _softmax_membership(Xa, centroids_ordered, T)
        p_target = np.clip(p_a[np.arange(len(kept)), top_b], 1e-12, 1.0)
        return float(-np.mean(np.log(p_target)))

    res = minimize_scalar(nll, bounds=(0.01, 2.0), method="bounded")
    T_opt = float(res.x)

    # Full-history vectors and coverage
    X_full = np.vstack([project_items(p.items) for p in kept])
    p_full = _softmax_membership(X_full, centroids_ordered, T_opt)
    top1_full = np.argmax(X_full @ centroids_ordered.T, axis=1)
    p_counts = np.bincount(top1_full, minlength=FIXED_K)
    n_covered = int(np.sum(p_counts >= 1))
    max_person_share = float(p_counts.max() / len(kept))

    # Cold-start bootstrap: 5 films x 200 replicates per person
    rng_boot = np.random.default_rng(SEED)
    top1_hits = []
    top3_hits = []
    jsds = []
    for idx_p, person in enumerate(kept):
        known = [h for h in person.items if h.tconst in cat.idx]
        n_known = len(known)
        target_top1 = int(top1_full[idx_p])
        target_dist = p_full[idx_p]
        for _ in range(COLDSTART_BOOTSTRAPS):
            pick = rng_boot.choice(n_known, size=min(COLDSTART_SAMPLE_K, n_known), replace=False)
            sub_items = [known[i] for i in pick]
            x_sub = project_items(sub_items)[None, :]
            sims = (x_sub @ centroids_ordered.T)[0]
            top1_hits.append(int(np.argmax(sims)) == target_top1)
            top3_hits.append(target_top1 in np.argsort(-sims)[:3])
            p_sub = _softmax_membership(x_sub, centroids_ordered, T_opt)[0]
            js_dist = float(jensenshannon(p_sub, target_dist, base=2))
            jsds.append(js_dist * js_dist if np.isfinite(js_dist) else 0.0)

    people_records = [
        {
            "slug": p.slug,
            "source": p.source,
            "n_films": len(p.items),
            "probs": p_full[i].tolist(),
        }
        for i, p in enumerate(kept)
    ]

    return {
        "n_people": len(kept),
        "T": round(T_opt, 5),
        "top1_agreement_pct": round(top1_agree * 100.0, 2),
        "top3_agreement_pct": round(top3_agree * 100.0, 2),
        "clusters_with_ge1_person": n_covered,
        "people_top1_counts": [int(x) for x in p_counts],
        "max_person_share_pct": round(max_person_share * 100.0, 2),
        "coldstart_5films_200reps": {
            "note": "Measures model self-consistency against full-history assignment, not external ground truth.",
            "top1_vs_full_pct": round(float(np.mean(top1_hits)) * 100.0, 2),
            "top3_vs_full_pct": round(float(np.mean(top3_hits)) * 100.0, 2),
            "mean_jsd_bits": round(float(np.mean(jsds)), 5),
        },
        "people_records": people_records,
    }


def _run_arm(
    arm_id: str,
    description: str,
    ratings: pl.DataFrame,
    user_ids: np.ndarray,
    row_idx: np.ndarray,
    rating_vals: np.ndarray,
    days: np.ndarray,
    cat: Catalog,
    bank: GenomeBank,
    ctx: ContextIndex,
    people: list[PersonEntry],
    *,
    contrast_only: bool,
    b0_user_ids: np.ndarray | None = None,
    b0_labels: np.ndarray | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, BatchTasteProfiles, np.ndarray, PCA, np.ndarray]:
    """Run one ablation arm with k=8 fixed and SEED=42."""
    print(f"\n=== Running {arm_id}: {description} ===", flush=True)
    profiles = batch_taste_profiles(
        user_ids, row_idx, rating_vals, days, cat, genome=bank, context_index=ctx
    )
    if contrast_only:
        motifs_mat, collab_mat = compute_contrast_only_batch(
            user_ids, row_idx, rating_vals, days, cat, bank
        )
    else:
        motifs_mat = profiles.motifs
        collab_mat = profiles.collab

    n_users = len(profiles.user_ids)
    rng = np.random.default_rng(SEED)
    fit_idx = rng.choice(n_users, size=min(FIT_SAMPLE_SIZE, n_users), replace=False)

    pca = PCA(n_components=PCA_DIMS, random_state=SEED)
    pca.fit(motifs_mat[fit_idx].astype(np.float64))
    motifs_pca = pca.transform(motifs_mat.astype(np.float64))
    X_mc = _combine_motifs_collab(motifs_pca, collab_mat.astype(np.float64))

    km = KMeans(n_clusters=FIXED_K, n_init=10, random_state=SEED)
    km.fit(X_mc[fit_idx])
    raw_labels = km.predict(X_mc)

    counts = np.bincount(raw_labels, minlength=FIXED_K)
    order = np.argsort(-counts, kind="stable")
    inv_order = np.empty(FIXED_K, dtype=int)
    inv_order[order] = np.arange(FIXED_K)
    labels_ordered = inv_order[raw_labels]
    centroids_ordered = _l2_normalize(km.cluster_centers_[order])
    shares = counts[order] / n_users

    max_dec_pp, dec_per_cluster = _compute_max_decade_delta_pp(profiles.context, labels_ordered, ctx)
    ari_mean, ari_std = _stability_ari_k8(X_mc, fit_idx, rng)

    med_rating_year, med_liked_year = compute_user_medians(ratings, cat, profiles.user_ids)
    var_space = variance_decomposition(X_mc, med_rating_year, med_liked_year)

    if b0_user_ids is not None and b0_labels is not None:
        if len(b0_user_ids) == len(profiles.user_ids) and np.array_equal(b0_user_ids, profiles.user_ids):
            ari_vs_b0 = float(adjusted_rand_score(b0_labels, labels_ordered))
        else:
            b0_map = dict(zip(b0_user_ids.tolist(), b0_labels.tolist()))
            common_mask = np.array([uid in b0_map for uid in profiles.user_ids.tolist()], dtype=bool)
            b0_sub = np.array([b0_map[uid] for uid in profiles.user_ids[common_mask].tolist()])
            ari_vs_b0 = float(adjusted_rand_score(b0_sub, labels_ordered[common_mask]))
    else:
        ari_vs_b0 = 1.0

    people_eval = _eval_people_and_coldstart(
        people, cat, bank, pca, centroids_ordered, contrast_only=contrast_only
    )
    people_records = people_eval.pop("people_records")

    summary = {
        "arm": arm_id,
        "description": description,
        "n_users": n_users,
        "pca_explained_variance_sum": round(float(pca.explained_variance_ratio_.sum()), 4),
        "max_abs_decade_delta_pp": max_dec_pp,
        "decade_delta_by_cluster": dec_per_cluster,
        "cluster_shares_pct": [round(float(s * 100.0), 2) for s in shares],
        "stability_ari_mean": round(ari_mean, 4),
        "stability_ari_std": round(ari_std, 4),
        "r2_rating_year_on_space": var_space["weighted_r2_rating_year"],
        "r2_liked_year_on_space": var_space["weighted_r2_liked_year"],
        "ari_vs_b0": round(ari_vs_b0, 4),
        "people": people_eval,
    }
    print(
        f"[{arm_id}] n={n_users:,} | max|Δdec|={max_dec_pp:.2f} pp | ARI={ari_mean:.4f} | "
        f"R2_yr={var_space['weighted_r2_rating_year']:.4f} | ARI_B0={ari_vs_b0:.4f} | "
        f"top1={people_eval['top1_agreement_pct']:.2f}% | boot5={people_eval['coldstart_5films_200reps']['top1_vs_full_pct']:.2f}% "
        f"(JSD={people_eval['coldstart_5films_200reps']['mean_jsd_bits']:.4f})",
        flush=True,
    )
    return summary, profiles.user_ids, labels_ordered, profiles, motifs_pca, pca, centroids_ordered, motifs_mat, order, raw_labels, people_records


def run_paso1(data_dir: Path, eval_dir: Path, out_dir: Path) -> dict:
    """Execute Part A diagnostic, Part B single-factor ablations, and Part C export."""
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DATA_DIR"] = str(data_dir)

    cat = load_catalog(data_dir)
    bank_base = get_genome_bank(cat)
    if bank_base is None:
        raise RuntimeError(f"genome_full.npz not found in {data_dir}")
    ctx = get_context_index(cat)
    people = load_population(cat)

    print("Loading full ml_ratings_train...", flush=True)
    ratings_all, uids_all, ridx_all, rvals_all, days_all = _load_movielens_arrays(eval_dir, cat)

    # B0: exact v2 baseline
    b0_sum, b0_uids, b0_labels, b0_prof, b0_mpca, b0_pca, b0_cent, b0_motifs, b0_order, b0_raw_labels, _ = _run_arm(
        "B0", "v2 baseline (D-189 reproduction)",
        ratings_all, uids_all, ridx_all, rvals_all, days_all,
        cat, bank_base, ctx, people, contrast_only=False,
    )

    # Part A Diagnostic on B0
    med_ry_b0, med_ly_b0 = compute_user_medians(ratings_all, cat, b0_uids)
    part_a = run_part_a_diagnostic(
        ratings_all, b0_prof, b0_mpca, b0_labels, cat, ctx, med_ry_b0, med_ly_b0
    )

    # B1: Cohort filter (>= 2012, relax to >= 2010 if < 20,000)
    cutoff_year = COHORT_YEAR_PRIMARY
    ts_cutoff = int(datetime(cutoff_year, 1, 1, tzinfo=timezone.utc).timestamp())
    r_cohort = ratings_all.filter(pl.col("timestamp") >= ts_cutoff)
    counts_c = r_cohort.group_by("user_id").len().filter(pl.col("len") >= MIN_HISTORY)
    if counts_c.height < MIN_COHORT_USERS:
        cutoff_year = COHORT_YEAR_FALLBACK
        ts_cutoff = int(datetime(cutoff_year, 1, 1, tzinfo=timezone.utc).timestamp())
        r_cohort = ratings_all.filter(pl.col("timestamp") >= ts_cutoff)
        counts_c = r_cohort.group_by("user_id").len().filter(pl.col("len") >= MIN_HISTORY)

    r_cohort = r_cohort.join(counts_c.select("user_id"), on="user_id", how="inner").sort(
        ["user_id", "timestamp", "tconst"]
    )
    uids_c = r_cohort["user_id"].to_numpy()
    ridx_c = r_cohort["row_idx"].to_numpy()
    rvals_c = r_cohort["rating"].to_numpy()
    days_c = (r_cohort["timestamp"].to_numpy() // 86_400) + 719163  # date(1970,1,1).toordinal()

    b1_sum, b1_uids, b1_labels, b1_prof, _, _, _, b1_motifs, b1_order, b1_raw_labels, b1_people_rec = _run_arm(
        "B1", f"Cohort timestamp >= {cutoff_year}-01-01 (>= {MIN_HISTORY} ratings)",
        r_cohort, uids_c, ridx_c, rvals_c, days_c,
        cat, bank_base, ctx, people, contrast_only=False,
        b0_user_ids=b0_uids, b0_labels=b0_labels,
    )

    # B2: Contrast-only
    b2_sum, b2_uids, _, b2_prof, _, _, _, b2_motifs, b2_order, b2_raw_labels, b2_people_rec = _run_arm(
        "B2", "Contrast-only user profiles (share=1.0, no choice component)",
        ratings_all, uids_all, ridx_all, rvals_all, days_all,
        cat, bank_base, ctx, people, contrast_only=True,
        b0_user_ids=b0_uids, b0_labels=b0_labels,
    )

    # B3: Residualize 844 Genome tags vs release year
    bank_year_res = residualize_genome_against_year(cat, bank_base)
    b3_sum, b3_uids, _, b3_prof, _, _, _, b3_motifs, b3_order, b3_raw_labels, b3_people_rec = _run_arm(
        "B3", "All 844 Genome tags linearly residualized vs catalog release year",
        ratings_all, uids_all, ridx_all, rvals_all, days_all,
        cat, bank_year_res, ctx, people, contrast_only=False,
        b0_user_ids=b0_uids, b0_labels=b0_labels,
    )

    # B4: B1 + B2 + B3 combined
    b4_sum, b4_uids, b4_labels, b4_prof, _, b4_pca, b4_cent, b4_motifs, b4_order, b4_raw_labels, b4_people_rec = _run_arm(
        "B4", f"B1 (>= {cutoff_year}) + B2 (contrast-only) + B3 (year-residualized Genome)",
        r_cohort, uids_c, ridx_c, rvals_c, days_c,
        cat, bank_year_res, ctx, people, contrast_only=True,
        b0_user_ids=b0_uids, b0_labels=b0_labels,
    )

    arms = [b0_sum, b1_sum, b2_sum, b3_sum, b4_sum]
    b0_top1 = b0_sum["people"]["top1_agreement_pct"]
    passing = []
    for a in arms[1:]:
        ok_dec = a["max_abs_decade_delta_pp"] < MAX_DECADE_PP_TARGET
        ok_ari = a["stability_ari_mean"] >= MIN_STABILITY_ARI
        ok_top1 = a["people"]["top1_agreement_pct"] >= (b0_top1 - MAX_TOP1_DROP_PP)
        a["decontaminates"] = bool(ok_dec and ok_ari and ok_top1)
        if a["decontaminates"]:
            passing.append(a["arm"])

    # If any arm passes, export review.html for the best passing arm
    review_generated_for = None
    if passing:
        best_arm_id = min(
            passing,
            key=lambda aid: next(x["max_abs_decade_delta_pp"] for x in arms if x["arm"] == aid),
        )
        arm_artifacts = {
            "B1": (b1_order, b1_raw_labels, r_cohort, uids_c, ridx_c, b1_prof, bank_base, b1_people_rec, b1_sum),
            "B2": (b2_order, b2_raw_labels, ratings_all, uids_all, ridx_all, b2_prof, bank_base, b2_people_rec, b2_sum),
            "B3": (b3_order, b3_raw_labels, ratings_all, uids_all, ridx_all, b3_prof, bank_year_res, b3_people_rec, b3_sum),
            "B4": (b4_order, b4_raw_labels, r_cohort, uids_c, ridx_c, b4_prof, bank_year_res, b4_people_rec, b4_sum),
        }
        ord_a, raw_a, rat_a, uid_a, rix_a, prof_a, bank_a, prec_a, sum_a = arm_artifacts[best_arm_id]
        pkgs = _compute_archetype_packages(
            ord_a, raw_a, rat_a, uid_a, rix_a, prof_a, cat, bank_a, ctx, prec_a
        )
        art_review = {
            "version": "3.0-paso1",
            "k": FIXED_K,
            "population": {"n_users": sum_a["n_users"]},
            "calibration": {"T": sum_a["people"]["T"]},
            "archetypes": pkgs,
        }
        (out_dir / "review.html").write_text(
            build_review_html(art_review, version_label=f"v3-paso1 ({best_arm_id})"),
            encoding="utf-8",
        )
        review_generated_for = best_arm_id

    # Part C: save cleanest users x motifs matrix (B4: cohort >= 2012 + contrast-only + year-residualized 844 tags)
    clean_npz_path = out_dir / "clean_users_motifs_b4.npz"
    np.savez(
        clean_npz_path,
        motifs=b4_motifs.astype(np.float32),
        user_ids=b4_uids.astype(np.int64),
        motif_tags=np.asarray(bank_year_res.tags),
        cutoff_year=np.array(cutoff_year, dtype=np.int32),
        min_history=np.array(MIN_HISTORY, dtype=np.int32),
        seed=np.array(SEED, dtype=np.int32),
    )

    report = {
        "decision": "D-200 / D-201",
        "seed": SEED,
        "k": FIXED_K,
        "cohort_cutoff_year": cutoff_year,
        "min_history": MIN_HISTORY,
        "part_a_diagnostic": part_a,
        "part_b_ablations": arms,
        "passing_arms": passing,
        "conclusion": (
            f"Decontaminating arms: {passing}"
            if passing
            else "la contaminación no sale del espacio de features"
        ),
        "review_html_arm": review_generated_for,
        "part_c_clean_matrix": {
            "path": str(clean_npz_path),
            "arm": "B4",
            "shape": [int(b4_motifs.shape[0]), int(b4_motifs.shape[1])],
            "filters": {
                "timestamp_gte_year": cutoff_year,
                "min_ratings": MIN_HISTORY,
                "profile_mode": "contrast_only (share=1.0)",
                "genome_tags": "844 tags residualized vs imdb_z and release year, standardized per regime",
            },
            "seed": SEED,
        },
    }
    (out_dir / "paso1_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Archetypes v3 Step 1 diagnostic & ablations (D-200)")
    parser.add_argument("--data-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/artifacts"))
    parser.add_argument("--eval", type=Path, default=Path("C:/dev/austral/film-axes/data/eval"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("C:/dev/austral/film-axes/data/artifacts/probes/archetypes_v3_paso1"),
    )
    args = parser.parse_args()
    run_paso1(args.data_dir, args.eval, args.out)


if __name__ == "__main__":
    main()
