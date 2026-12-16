"""Chance-corrected evaluation (Cohen's kappa) and gate for archetypes v3 (Step 1b, D-204).

Evaluates k=8 fixed, SEED=42, no user reweighting, same 111 people and 55/56 halves
(seed=42) as Step 1 across:
  - B0: v2 baseline control
  - B1: cohort timestamp >= 2012-01-01 (>= 10 ratings)
  - B1+B3: cohort >= 2012 + Genome residualized against catalog release year
  - B1+B2: cohort >= 2012 + contrast-only user profiles (share=1.0)
  - B4: B1 + B2 + B3
  - B1r15: cohort timestamp >= 2015-01-01 (>= 10 ratings; excluded if < 20,000 users)

Usage:
    python -m ml.offline.archetypes_v3_paso1b \
        --data-dir C:/dev/austral/film-axes/data/artifacts \
        --eval C:/dev/austral/film-axes/data/eval \
        --out C:/dev/austral/film-axes/data/artifacts/probes/archetypes_v3_paso1b
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import jensenshannon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from contracts.schemas import HistoryItem
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.taste_profile import (
    BatchTasteProfiles,
    ContextIndex,
    GenomeBank,
    batch_taste_profiles,
    get_context_index,
    get_genome_bank,
    taste_profile,
)
from ml.eval.twin_profile import PersonEntry, _build_halves, load_population
from ml.offline.archetypes_v3_paso1 import (
    COHORT_YEAR_PRIMARY,
    COLDSTART_BOOTSTRAPS,
    COLDSTART_SAMPLE_K,
    FIXED_K,
    MIN_COHORT_USERS,
    _compute_max_decade_delta_pp,
    _stability_ari_k8,
    compute_contrast_only_batch,
    compute_user_medians,
    contrast_only_person_vectors,
    residualize_genome_against_year,
    variance_decomposition,
)
from ml.offline.cluster_archetypes_v2 import (
    FIT_SAMPLE_SIZE,
    MIN_HISTORY,
    PCA_DIMS,
    SEED,
    _combine_motifs_collab,
    _l2_normalize,
    _load_movielens_arrays,
    _softmax_membership,
)

KAPPA_BOOTSTRAPS = 10_000
GATE_MAX_DECADE_PP = 5.0
GATE_MIN_ARI = 0.90
GATE_MIN_CLUSTERS_GE1 = 7
COHORT_YEAR_2015 = 2015

PROCESSING_STEPS = {
    "B0": 0,
    "B1": 1,
    "B1r15": 1,
    "B1+B2": 2,
    "B1+B3": 2,
    "B4": 3,
}


def cohen_kappa_stats(y1: np.ndarray, y2: np.ndarray, k: int) -> tuple[float, float, float]:
    """Compute Cohen's kappa, observed agreement p_o, and chance agreement p_e from real marginals."""
    a = np.asarray(y1, dtype=np.int64)
    b = np.asarray(y2, dtype=np.int64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("y1 and y2 must be non-empty 1D arrays of equal length.")
    n = float(a.size)
    p_o = float(np.mean(a == b))
    marg_a = np.bincount(a, minlength=k) / n
    marg_b = np.bincount(b, minlength=k) / n
    p_e = float(np.sum(marg_a * marg_b))
    denom = 1.0 - p_e
    if denom <= 1e-12:
        return 0.0, p_o, p_e
    kappa = (p_o - p_e) / denom
    return float(kappa), p_o, p_e


def bootstrap_kappa_ci(
    y1: np.ndarray,
    y2: np.ndarray,
    k: int,
    *,
    n_boot: int = KAPPA_BOOTSTRAPS,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Return (point_kappa, ci_low_95, ci_high_95) via person-level bootstrap."""
    a = np.asarray(y1, dtype=np.int64)
    b = np.asarray(y2, dtype=np.int64)
    point_kappa, _, _ = cohen_kappa_stats(a, b, k)
    n = a.size
    rng = np.random.default_rng(seed)

    # One-hot encode labels for fast vectorized bootstrap across n_boot replicates.
    eye = np.eye(k, dtype=np.float64)
    A = eye[a]  # (n, k)
    B = eye[b]  # (n, k)
    eq = (a == b).astype(np.float64)

    kappas = np.empty(n_boot, dtype=np.float64)
    batch_size = 1_000
    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        bs = end - start
        idx = rng.integers(0, n, size=(bs, n))
        p_o = eq[idx].mean(axis=1)
        marg_a = A[idx].mean(axis=1)  # (bs, k)
        marg_b = B[idx].mean(axis=1)  # (bs, k)
        p_e = np.sum(marg_a * marg_b, axis=1)
        denom = 1.0 - p_e
        kappas[start:end] = np.where(denom > 1e-12, (p_o - p_e) / np.where(denom > 1e-12, denom, 1.0), 0.0)

    ci_low = float(np.quantile(kappas, 0.025))
    ci_high = float(np.quantile(kappas, 0.975))
    return point_kappa, ci_low, ci_high


def _eval_people_and_coldstart_v1b(
    people: list[PersonEntry],
    cat: Catalog,
    bank: GenomeBank,
    pca: PCA,
    centroids_ordered: np.ndarray,
    *,
    contrast_only: bool,
) -> dict:
    """Evaluate N=111 twin halves with Cohen's kappa + 10k bootstrap CI and 5-film x 200 bootstrap."""
    kept, prof_a, prof_b, items_a, items_b = _build_halves(people, cat, bank, seed=SEED)

    def project_items(items: list[HistoryItem]) -> np.ndarray:
        if contrast_only:
            m, c = contrast_only_person_vectors(items, cat, bank)
        else:
            p = taste_profile(items, cat, genome=bank)
            m, c = p.motifs, p.collab
        m_pca = pca.transform(m[None, :].astype(np.float64))
        return _combine_motifs_collab(m_pca, c[None, :].astype(np.float64))[0]

    if contrast_only:
        Xa = np.vstack([project_items(it) for it in items_a])
        Xb = np.vstack([project_items(it) for it in items_b])
    else:
        ma = np.stack([p.motifs for p in prof_a]).astype(np.float64)
        mb = np.stack([p.motifs for p in prof_b]).astype(np.float64)
        ca = np.stack([p.collab for p in prof_a]).astype(np.float64)
        cb = np.stack([p.collab for p in prof_b]).astype(np.float64)
        Xa = _combine_motifs_collab(pca.transform(ma), ca)
        Xb = _combine_motifs_collab(pca.transform(mb), cb)

    d2_a = np.maximum(2.0 - 2.0 * (Xa @ centroids_ordered.T), 0.0)
    d2_b = np.maximum(2.0 - 2.0 * (Xb @ centroids_ordered.T), 0.0)
    top_a = np.argmin(d2_a, axis=1)
    top_b = np.argmin(d2_b, axis=1)
    top1_agree = float(np.mean(top_a == top_b))
    top3_a = np.argsort(d2_a, axis=1)[:, :3]
    top3_agree = float(np.mean([top_b[i] in top3_a[i] for i in range(len(kept))]))

    kappa_pt, kappa_ci_low, kappa_ci_high = bootstrap_kappa_ci(
        top_a, top_b, FIXED_K, n_boot=KAPPA_BOOTSTRAPS, seed=SEED
    )
    _, _, expected_chance = cohen_kappa_stats(top_a, top_b, FIXED_K)

    def nll(T: float) -> float:
        p_a = _softmax_membership(Xa, centroids_ordered, T)
        p_target = np.clip(p_a[np.arange(len(kept)), top_b], 1e-12, 1.0)
        return float(-np.mean(np.log(p_target)))

    res = minimize_scalar(nll, bounds=(0.01, 2.0), method="bounded")
    T_opt = float(res.x)

    X_full = np.vstack([project_items(p.items) for p in kept])
    p_full = _softmax_membership(X_full, centroids_ordered, T_opt)
    top1_full = np.argmax(X_full @ centroids_ordered.T, axis=1)
    p_counts = np.bincount(top1_full, minlength=FIXED_K)
    n_covered_ge1 = int(np.sum(p_counts >= 1))
    n_covered_ge2 = int(np.sum(p_counts >= 2))
    max_person_share = float(p_counts.max() / len(kept))

    # Cold-start bootstrap: 5 films x 200 replicates per person
    rng_boot = np.random.default_rng(SEED)
    sub_top1_all = []
    target_top1_all = []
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
            sub_top = int(np.argmax(sims))
            sub_top1_all.append(sub_top)
            target_top1_all.append(target_top1)
            top3_hits.append(target_top1 in np.argsort(-sims)[:3])
            p_sub = _softmax_membership(x_sub, centroids_ordered, T_opt)[0]
            js_dist = float(jensenshannon(p_sub, target_dist, base=2))
            jsds.append(js_dist * js_dist if np.isfinite(js_dist) else 0.0)

    sub_arr = np.asarray(sub_top1_all, dtype=np.int64)
    tgt_arr = np.asarray(target_top1_all, dtype=np.int64)
    boot_kappa, _, _ = cohen_kappa_stats(sub_arr, tgt_arr, FIXED_K)

    return {
        "n_people": len(kept),
        "T": round(T_opt, 5),
        "top1_agreement_pct": round(top1_agree * 100.0, 2),
        "top3_agreement_pct": round(top3_agree * 100.0, 2),
        "expected_chance_pct": round(expected_chance * 100.0, 2),
        "kappa": round(kappa_pt, 4),
        "kappa_ci_low": round(kappa_ci_low, 4),
        "kappa_ci_high": round(kappa_ci_high, 4),
        "clusters_with_ge1_person": n_covered_ge1,
        "clusters_with_ge2_people": n_covered_ge2,
        "people_top1_counts": [int(x) for x in p_counts],
        "max_person_share_pct": round(max_person_share * 100.0, 2),
        "coldstart_5films_200reps": {
            "top1_vs_full_pct": round(float(np.mean(sub_arr == tgt_arr)) * 100.0, 2),
            "top3_vs_full_pct": round(float(np.mean(top3_hits)) * 100.0, 2),
            "kappa_vs_full": round(boot_kappa, 4),
            "mean_jsd_bits": round(float(np.mean(jsds)), 5),
        },
    }


def _filter_cohort(ratings_all: pl.DataFrame, cutoff_year: int) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    ts_cutoff = int(datetime(cutoff_year, 1, 1, tzinfo=timezone.utc).timestamp())
    r_cohort = ratings_all.filter(pl.col("timestamp") >= ts_cutoff)
    counts_c = r_cohort.group_by("user_id").len().filter(pl.col("len") >= MIN_HISTORY)
    n_surviving = counts_c.height
    r_cohort = r_cohort.join(counts_c.select("user_id"), on="user_id", how="inner").sort(
        ["user_id", "timestamp", "tconst"]
    )
    uids_c = r_cohort["user_id"].to_numpy()
    ridx_c = r_cohort["row_idx"].to_numpy()
    rvals_c = r_cohort["rating"].to_numpy()
    days_c = (r_cohort["timestamp"].to_numpy() // 86_400) + 719163
    return r_cohort, uids_c, ridx_c, rvals_c, days_c, n_surviving


def _run_arm_v1b(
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
) -> dict:
    """Run one arm with k=8 fixed and SEED=42 and return full Paso 1b summary."""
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

    people_eval = _eval_people_and_coldstart_v1b(
        people, cat, bank, pca, centroids_ordered, contrast_only=contrast_only
    )

    summary = {
        "arm": arm_id,
        "description": description,
        "excluded": False,
        "processing_steps": PROCESSING_STEPS[arm_id],
        "n_users": n_users,
        "pca_explained_variance_sum": round(float(pca.explained_variance_ratio_.sum()), 4),
        "max_abs_decade_delta_pp": max_dec_pp,
        "decade_delta_by_cluster": dec_per_cluster,
        "cluster_shares_pct": [round(float(s * 100.0), 2) for s in shares],
        "stability_ari_mean": round(ari_mean, 4),
        "stability_ari_std": round(ari_std, 4),
        "r2_rating_year_on_space": var_space["weighted_r2_rating_year"],
        "people": people_eval,
    }
    print(
        f"[{arm_id}] n={n_users:,} | max|Δdec|={max_dec_pp:.2f} pp | ARI={ari_mean:.4f} | "
        f"R2_yr={var_space['weighted_r2_rating_year']:.4f} | "
        f"top1={people_eval['top1_agreement_pct']:.2f}% (p_e={people_eval['expected_chance_pct']:.2f}%) | "
        f"kappa={people_eval['kappa']:.4f} [{people_eval['kappa_ci_low']:.4f}, {people_eval['kappa_ci_high']:.4f}] | "
        f"cov={people_eval['clusters_with_ge1_person']}/8 (>=2: {people_eval['clusters_with_ge2_people']}/8) | "
        f"boot5_kappa={people_eval['coldstart_5films_200reps']['kappa_vs_full']:.4f}",
        flush=True,
    )
    return summary


def evaluate_gate_and_select_winner(arms: list[dict]) -> tuple[list[str], str | None, dict]:
    """Evaluate preregistered D-204 gate and tie-breaking rules across arms."""
    b0 = next(a for a in arms if a["arm"] == "B0")
    b0_kappa = float(b0["people"]["kappa"])

    passing_arms: list[str] = []
    for a in arms:
        if a["arm"] == "B0" or a.get("excluded", False):
            a["gate"] = {"passes": False, "reason": "control" if a["arm"] == "B0" else "excluded"}
            continue
        p = a["people"]
        checks = {
            "max_decade_lt_5pp": bool(a["max_abs_decade_delta_pp"] < GATE_MAX_DECADE_PP),
            "ari_ge_090": bool(a["stability_ari_mean"] >= GATE_MIN_ARI),
            "clusters_ge1_ge_7": bool(p["clusters_with_ge1_person"] >= GATE_MIN_CLUSTERS_GE1),
            "kappa_ci_low_gt_b0": bool(p["kappa_ci_low"] > b0_kappa),
        }
        passes = all(checks.values())
        a["gate"] = {"passes": passes, "checks": checks}
        if passes:
            passing_arms.append(a["arm"])

    if not passing_arms:
        return [], None, {"b0_kappa": b0_kappa, "reason": "No arm passed all 4 gate criteria."}

    passing_objs = [a for a in arms if a["arm"] in passing_arms]
    top_kappa_arm = max(passing_objs, key=lambda a: a["people"]["kappa"])
    top_lo = top_kappa_arm["people"]["kappa_ci_low"]
    top_hi = top_kappa_arm["people"]["kappa_ci_high"]

    # Arms whose 95% CI overlaps with the highest-kappa arm form the tie group.
    tied = [
        a for a in passing_objs
        if a["people"]["kappa_ci_low"] <= top_hi and top_lo <= a["people"]["kappa_ci_high"]
    ]
    winner = max(
        tied,
        key=lambda a: (
            a["people"]["coldstart_5films_200reps"]["kappa_vs_full"],
            -a["processing_steps"],
            a["people"]["kappa"],
        ),
    )
    return passing_arms, winner["arm"], {
        "b0_kappa": b0_kappa,
        "top_kappa_arm": top_kappa_arm["arm"],
        "overlapping_ci_tie_group": [a["arm"] for a in tied],
        "winner": winner["arm"],
    }


def format_markdown_table(arms: list[dict]) -> str:
    """Format full Paso 1b comparison table in Markdown."""
    header = (
        "| Brazo | n | max \\|Δdéc\\| (pp) | ARI | R² año | T | Top-1 (%) | Top-3 (%) | "
        "p_e azar (%) | Kappa [IC 95%] | >=1p | >=2p | Max share (%) | "
        "Boot5 Top-1 (%) | Boot5 Top-3 (%) | Boot5 Kappa | Boot5 JSD | Gate |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    rows = [header, sep]
    for a in arms:
        if a.get("excluded"):
            rows.append(
                f"| {a['arm']} | {a['n_users']:,} | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | Excluido (<20k) |"
            )
            continue
        p = a["people"]
        cs = p["coldstart_5films_200reps"]
        gate_str = "Control" if a["arm"] == "B0" else ("PASA" if a["gate"]["passes"] else "NO")
        rows.append(
            f"| {a['arm']} | {a['n_users']:,} | {a['max_abs_decade_delta_pp']:.2f} | "
            f"{a['stability_ari_mean']:.4f} | {a['r2_rating_year_on_space']:.5f} | {p['T']:.5f} | "
            f"{p['top1_agreement_pct']:.2f} | {p['top3_agreement_pct']:.2f} | "
            f"{p['expected_chance_pct']:.2f} | "
            f"{p['kappa']:.4f} [{p['kappa_ci_low']:.4f}; {p['kappa_ci_high']:.4f}] | "
            f"{p['clusters_with_ge1_person']}/8 | {p['clusters_with_ge2_people']}/8 | "
            f"{p['max_person_share_pct']:.2f} | "
            f"{cs['top1_vs_full_pct']:.2f} | {cs['top3_vs_full_pct']:.2f} | "
            f"{cs['kappa_vs_full']:.4f} | {cs['mean_jsd_bits']:.4f} | {gate_str} |"
        )
    return "\n".join(rows)


def run_paso1b(data_dir: Path, eval_dir: Path, out_dir: Path) -> dict:
    """Execute Paso 1b measurement and gate evaluation."""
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

    b0_sum = _run_arm_v1b(
        "B0", "v2 baseline (D-189 control)",
        ratings_all, uids_all, ridx_all, rvals_all, days_all,
        cat, bank_base, ctx, people, contrast_only=False,
    )

    r_2012, uids_12, ridx_12, rvals_12, days_12, n_12 = _filter_cohort(ratings_all, COHORT_YEAR_PRIMARY)
    print(f"Cohort >= {COHORT_YEAR_PRIMARY}-01-01 surviving users: {n_12:,}", flush=True)

    b1_sum = _run_arm_v1b(
        "B1", f"Cohort >= {COHORT_YEAR_PRIMARY}-01-01 (>= {MIN_HISTORY} ratings)",
        r_2012, uids_12, ridx_12, rvals_12, days_12,
        cat, bank_base, ctx, people, contrast_only=False,
    )

    bank_year_res = residualize_genome_against_year(cat, bank_base)
    b1_b3_sum = _run_arm_v1b(
        "B1+B3", f"Cohort >= {COHORT_YEAR_PRIMARY} + year-residualized Genome",
        r_2012, uids_12, ridx_12, rvals_12, days_12,
        cat, bank_year_res, ctx, people, contrast_only=False,
    )

    b1_b2_sum = _run_arm_v1b(
        "B1+B2", f"Cohort >= {COHORT_YEAR_PRIMARY} + contrast-only (share=1.0)",
        r_2012, uids_12, ridx_12, rvals_12, days_12,
        cat, bank_base, ctx, people, contrast_only=True,
    )

    b4_sum = _run_arm_v1b(
        "B4", f"B1 (>= {COHORT_YEAR_PRIMARY}) + B2 (contrast-only) + B3 (year-residualized Genome)",
        r_2012, uids_12, ridx_12, rvals_12, days_12,
        cat, bank_year_res, ctx, people, contrast_only=True,
    )

    r_2015, uids_15, ridx_15, rvals_15, days_15, n_15 = _filter_cohort(ratings_all, COHORT_YEAR_2015)
    print(f"Cohort >= {COHORT_YEAR_2015}-01-01 surviving users: {n_15:,}", flush=True)
    if n_15 < MIN_COHORT_USERS:
        b1r15_sum = {
            "arm": "B1r15",
            "description": f"Cohort >= {COHORT_YEAR_2015}-01-01 (>= {MIN_HISTORY} ratings)",
            "excluded": True,
            "exclusion_reason": f"Only {n_15} users survive (< {MIN_COHORT_USERS})",
            "processing_steps": PROCESSING_STEPS["B1r15"],
            "n_users": n_15,
        }
    else:
        b1r15_sum = _run_arm_v1b(
            "B1r15", f"Cohort >= {COHORT_YEAR_2015}-01-01 (>= {MIN_HISTORY} ratings)",
            r_2015, uids_15, ridx_15, rvals_15, days_15,
            cat, bank_base, ctx, people, contrast_only=False,
        )

    arms = [b0_sum, b1_sum, b1_b3_sum, b1_b2_sum, b4_sum, b1r15_sum]
    passing_arms, winner_arm, selection_info = evaluate_gate_and_select_winner(arms)
    table_md = format_markdown_table(arms)
    print("\n" + table_md, flush=True)
    print(f"\nPassing arms: {passing_arms} | Winner: {winner_arm}", flush=True)

    report = {
        "decision": "D-204 / D-205",
        "seed": SEED,
        "k": FIXED_K,
        "kappa_bootstraps": KAPPA_BOOTSTRAPS,
        "gate_thresholds": {
            "max_abs_decade_delta_pp_lt": GATE_MAX_DECADE_PP,
            "stability_ari_ge": GATE_MIN_ARI,
            "clusters_with_ge1_person_ge": GATE_MIN_CLUSTERS_GE1,
            "kappa_ci_low_gt_b0_kappa": True,
        },
        "arms": arms,
        "passing_arms": passing_arms,
        "winner_arm": winner_arm,
        "selection_info": selection_info,
        "markdown_table": table_md,
    }
    (out_dir / "paso1b_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "paso1b_table.md").write_text(table_md + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Archetypes v3 Step 1b kappa evaluation & gate (D-204)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--eval", type=Path, default=Path("data/eval"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/artifacts/probes/archetypes_v3_paso1b"),
    )
    args = parser.parse_args()
    run_paso1b(args.data_dir, args.eval, args.out)


if __name__ == "__main__":
    main()
