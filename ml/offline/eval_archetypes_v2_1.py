"""Evaluation suite for archetypes v2.1 (B1+B2, D-206): ARI stability, UI T simulation, and cold-start."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score

from contracts.schemas import HistoryItem
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.letterboxd_parser import _recency_weights, _residuals
from ml.engine.taste_profile import (
    BatchTasteProfiles,
    ContextIndex,
    GenomeBank,
    batch_taste_profiles,
    get_context_index,
    get_genome_bank,
    taste_profile,
)
from ml.eval.twin_profile import PersonEntry, load_population
from ml.offline.archetypes_v3_paso1 import (
    COHORT_YEAR_PRIMARY,
    FIXED_K,
    _stability_ari_k8,
    compute_contrast_only_batch,
    contrast_only_person_vectors,
)
from ml.offline.archetypes_v3_paso1b import _eval_people_and_coldstart_v1b, _filter_cohort
from ml.offline.cluster_archetypes_v2 import (
    COLDSTART_DUEL_N,
    COLDSTART_TRAIN_N,
    FAVORITES_K,
    FIT_SAMPLE_SIZE,
    LIKED_RATING,
    PCA_DIMS,
    SEED,
    _combine_motifs_collab,
    _l2_normalize,
    _load_movielens_arrays,
    _simulate_duels_batch,
    _softmax_membership,
)

ML_RECENT_TEST_N = 2_000


def _fit_arm(
    motifs_mat: np.ndarray,
    collab_mat: np.ndarray,
    *,
    seed: int = SEED,
    fit_idx: np.ndarray | None = None,
) -> tuple[PCA, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_users = motifs_mat.shape[0]
    if fit_idx is None:
        rng = np.random.default_rng(seed)
        fit_idx = rng.choice(n_users, size=min(FIT_SAMPLE_SIZE, n_users), replace=False)

    pca = PCA(n_components=PCA_DIMS, random_state=seed)
    pca.fit(motifs_mat[fit_idx].astype(np.float64))
    motifs_pca = pca.transform(motifs_mat.astype(np.float64))
    X_mc = _combine_motifs_collab(motifs_pca, collab_mat.astype(np.float64))

    km = KMeans(n_clusters=FIXED_K, n_init=10, random_state=seed)
    km.fit(X_mc[fit_idx])
    raw_labels = km.predict(X_mc)

    counts = np.bincount(raw_labels, minlength=FIXED_K)
    order = np.argsort(-counts, kind="stable")
    inv_order = np.empty(FIXED_K, dtype=int)
    inv_order[order] = np.arange(FIXED_K)
    labels_ordered = inv_order[raw_labels]
    centroids_ordered = _l2_normalize(km.cluster_centers_[order])
    return pca, centroids_ordered, labels_ordered, X_mc, fit_idx


def _hungarian_centroid_match(c1: np.ndarray, c2: np.ndarray) -> tuple[float, np.ndarray]:
    sim = c1 @ c2.T
    row_ind, col_ind = linear_sum_assignment(-sim)
    return float(sim[row_ind, col_ind].mean()), col_ind


def _eval_ari_extended(
    motifs_mat: np.ndarray,
    collab_mat: np.ndarray,
    X_mc_42: np.ndarray,
    labels_42: np.ndarray,
    centroids_42: np.ndarray,
    fit_idx_42: np.ndarray,
) -> dict:
    # 1. Resampling ARI (same protocol as Paso 1 / 1b)
    ari_mean, ari_std = _stability_ari_k8(X_mc_42, fit_idx_42, np.random.default_rng(SEED))

    # 2. Seed 42 vs Seed 7
    _, centroids_7, labels_7, _, _ = _fit_arm(motifs_mat, collab_mat, seed=7)
    ari_seed_42_vs_7 = float(adjusted_rand_score(labels_42, labels_7))
    mean_cos_sim, col_ind = _hungarian_centroid_match(centroids_42, centroids_7)
    mapped_7 = np.empty_like(labels_7)
    for r_i, c_i in enumerate(col_ind):
        mapped_7[labels_7 == c_i] = r_i
    hungarian_agree = float(np.mean(labels_42 == mapped_7))

    # 3. 50/50 user split ARI (fit on half A vs half B, predict on all users)
    n_users = motifs_mat.shape[0]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_users)
    half_a = perm[: n_users // 2]
    half_b = perm[n_users // 2 :]
    _, _, labels_a, _, _ = _fit_arm(motifs_mat, collab_mat, seed=SEED, fit_idx=half_a)
    _, _, labels_b, _, _ = _fit_arm(motifs_mat, collab_mat, seed=SEED, fit_idx=half_b)
    ari_split_halves = float(adjusted_rand_score(labels_a, labels_b))

    return {
        "resample_ari_mean": round(ari_mean, 4),
        "resample_ari_std": round(ari_std, 4),
        "seed42_vs_seed7_ari": round(ari_seed_42_vs_7, 4),
        "seed42_vs_seed7_hungarian_cos": round(mean_cos_sim, 4),
        "seed42_vs_seed7_hungarian_agree_pct": round(hungarian_agree * 100.0, 2),
        "split_halves_ari": round(ari_split_halves, 4),
    }


def _ui_simulation(
    X_people: np.ndarray,
    centroids: np.ndarray,
    T: float,
) -> dict:
    probs = _softmax_membership(X_people, centroids, T) * 100.0  # in %
    sorted_probs = -np.sort(-probs, axis=1)
    top1 = sorted_probs[:, 0]
    top2 = sorted_probs[:, 1]
    top3 = sorted_probs[:, 2]
    margin = top1 - top2

    return {
        "T": round(T, 5),
        "n_people": int(X_people.shape[0]),
        "top1_mean_pct": round(float(np.mean(top1)), 2),
        "top1_std_pct": round(float(np.std(top1)), 2),
        "top2_mean_pct": round(float(np.mean(top2)), 2),
        "top2_std_pct": round(float(np.std(top2)), 2),
        "top3_mean_pct": round(float(np.mean(top3)), 2),
        "top3_std_pct": round(float(np.std(top3)), 2),
        "margin_top1_top2_median_pp": round(float(np.median(margin)), 2),
        "margin_top1_top2_p10_pp": round(float(np.quantile(margin, 0.10)), 2),
        "margin_top1_top2_p90_pp": round(float(np.quantile(margin, 0.90)), 2),
        "pct_margin_lt_5pp": round(float(np.mean(margin < 5.0)) * 100.0, 2),
        "pct_top1_gt_25": round(float(np.mean(top1 > 25.0)) * 100.0, 2),
        "pct_top1_gt_30": round(float(np.mean(top1 > 30.0)) * 100.0, 2),
        "pct_top1_gt_50": round(float(np.mean(top1 > 50.0)) * 100.0, 2),
    }


def _pop_mean_choice_person_vectors(
    items: list[HistoryItem],
    cat: Catalog,
    bank: GenomeBank,
) -> tuple[np.ndarray, np.ndarray]:
    """Center 5 favorites against expected population mean of motifs (bank.pop_mean) + choice collab."""
    known = [h for h in items if h.tconst in cat.idx]
    if not known:
        return np.zeros(len(bank.tags), dtype=np.float32), np.zeros(cat.svd.shape[1], dtype=np.float32)
    rows = [cat.idx[h.tconst] for h in known]
    weights = _recency_weights(known)
    w_sum = float(weights.sum())
    if w_sum <= 0:
        return np.zeros(len(bank.tags), dtype=np.float32), np.zeros(cat.svd.shape[1], dtype=np.float32)
    motifs = ((weights @ bank.Z[rows].astype(np.float64)) / (w_sum + 1e-9) - bank.pop_mean.astype(np.float64)).astype(np.float32)
    collab = ((weights @ cat.svd[rows].astype(np.float64)) / (w_sum + 1e-9)).astype(np.float32)
    return motifs, collab


def _sample_ml_favorites_feats(
    ratings: pl.DataFrame,
    target_user_ids: np.ndarray,
    cat: Catalog,
    bank: GenomeBank,
    ctx: ContextIndex,
    pca: PCA,
    *,
    mode: str,  # "v2_blended" | "contrast_only" | "pop_mean_choice"
    all_equal_positive: bool,
    seed: int,
) -> np.ndarray:
    sub = ratings.filter(
        pl.col("user_id").is_in(target_user_ids.tolist()) & (pl.col("rating") >= LIKED_RATING)
    )
    rng = np.random.default_rng(seed)
    sub = sub.with_columns(pl.Series("_rnd", rng.random(sub.height)))
    favs = (
        sub.sort(["user_id", "_rnd"])
        .group_by("user_id", maintain_order=True)
        .head(FAVORITES_K)
        .sort(["user_id", "timestamp", "tconst"])
    )
    days = (favs["timestamp"].to_numpy() // 86_400) + date(1970, 1, 1).toordinal()
    r_vals = np.full(favs.height, 5.0, dtype=np.float32) if all_equal_positive else favs["rating"].to_numpy()
    u_ids = favs["user_id"].to_numpy()
    r_idx = favs["row_idx"].to_numpy()

    if mode == "v2_blended":
        bp = batch_taste_profiles(u_ids, r_idx, r_vals, days, cat, genome=bank, context_index=ctx)
        bp_uids, m_mat, c_mat = bp.user_ids, bp.motifs, bp.collab
    elif mode == "contrast_only":
        starts = np.flatnonzero(np.r_[True, u_ids[1:] != u_ids[:-1], True])
        bp_uids = u_ids[starts[:-1]]
        m_mat, c_mat = compute_contrast_only_batch(u_ids, r_idx, r_vals, days, cat, bank)
    elif mode == "pop_mean_choice":
        starts = np.flatnonzero(np.r_[True, u_ids[1:] != u_ids[:-1], True])
        bp_uids = u_ids[starts[:-1]]
        n_u = len(bp_uids)
        m_mat = np.zeros((n_u, len(bank.tags)), dtype=np.float32)
        c_mat = np.zeros((n_u, cat.svd.shape[1]), dtype=np.float32)
        Z64 = bank.Z.astype(np.float64)
        svd64 = cat.svd.astype(np.float64)
        pop64 = bank.pop_mean.astype(np.float64)
        for i in range(n_u):
            s, e = int(starts[i]), int(starts[i + 1])
            d = days[s:e]
            w = 0.5 ** ((int(d.max()) - d) / 180.0)
            w_sum = float(w.sum())
            if w_sum > 0:
                rows = r_idx[s:e]
                m_mat[i] = ((w @ Z64[rows]) / (w_sum + 1e-9) - pop64).astype(np.float32)
                c_mat[i] = ((w @ svd64[rows]) / (w_sum + 1e-9)).astype(np.float32)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    feats = _combine_motifs_collab(pca.transform(m_mat.astype(np.float64)), c_mat.astype(np.float64))
    uid_to_row = {int(u): i for i, u in enumerate(bp_uids)}
    out = np.zeros((len(target_user_ids), feats.shape[1]), dtype=np.float32)
    for i, u in enumerate(target_user_ids):
        if (r := uid_to_row.get(int(u))) is not None:
            out[i] = feats[r]
    return out


def _sample_people_favorites_feats(
    people: list[PersonEntry],
    cat: Catalog,
    bank: GenomeBank,
    pca: PCA,
    *,
    mode: str,
    all_equal_positive: bool,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    feats_list = []
    for person in people:
        known = [h for h in person.items if h.tconst in cat.idx]
        loved = [h for h in known if (h.rating is not None and h.rating >= LIKED_RATING) or h.liked]
        if len(loved) < FAVORITES_K:
            # Fallback to highest rated / liked films if fewer than 5 >= 4.0
            loved = sorted(known, key=lambda h: (h.rating or 0.0, 1 if h.liked else 0), reverse=True)
        pick_idx = rng.choice(len(loved), size=min(FAVORITES_K, len(loved)), replace=False)
        sub = [loved[int(i)] for i in pick_idx]
        if all_equal_positive:
            sub = [HistoryItem(tconst=h.tconst, rating=None, liked=True, watched_date=h.watched_date, review=None) for h in sub]
        if mode == "v2_blended":
            p = taste_profile(sub, cat, genome=bank)
            m, c = p.motifs, p.collab
        elif mode == "contrast_only":
            m, c = contrast_only_person_vectors(sub, cat, bank)
        elif mode == "pop_mean_choice":
            m, c = _pop_mean_choice_person_vectors(sub, cat, bank)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        f = _combine_motifs_collab(pca.transform(m[None, :].astype(np.float64)), c[None, :].astype(np.float64))[0]
        feats_list.append(f)
    return np.vstack(feats_list).astype(np.float32)


def _topk_acc(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    t1 = float(np.mean(np.argmax(probs, axis=1) == y_true))
    top3_idx = np.argsort(-probs, axis=1)[:, :3]
    t3 = float(np.mean([y_true[i] in top3_idx[i] for i in range(len(y_true))]))
    return {"top1": round(t1, 4), "top3": round(t3, 4)}


def _eval_coldstart_arm(
    arm_name: str,
    ratings_train: pl.DataFrame,
    profiles_train: BatchTasteProfiles,
    labels_train: np.ndarray,
    fit_idx: np.ndarray,
    pca: PCA,
    centroids: np.ndarray,
    ml_test_user_ids: np.ndarray,
    ml_test_axes: np.ndarray,
    ml_test_duel_u: np.ndarray,
    ml_test_labels: np.ndarray,
    ratings_ml_test: pl.DataFrame,
    people: list[PersonEntry],
    people_axes: np.ndarray,
    people_duel_u: np.ndarray,
    people_labels: np.ndarray,
    cat: Catalog,
    bank: GenomeBank,
    ctx: ContextIndex,
    *,
    mode: str,
    all_equal_positive: bool,
) -> dict:
    rng = np.random.default_rng(SEED)
    train_idx = rng.choice(fit_idx, size=min(COLDSTART_TRAIN_N, len(fit_idx)), replace=False)
    X_ax_tr = profiles_train.axes[train_idx]
    y_tr = labels_train[train_idx]

    clf_ax = LogisticRegression(max_iter=500, random_state=SEED)
    clf_ax.fit(X_ax_tr, y_tr)

    fav_tr = _sample_ml_favorites_feats(
        ratings_train,
        profiles_train.user_ids[train_idx],
        cat,
        bank,
        ctx,
        pca,
        mode=mode,
        all_equal_positive=all_equal_positive,
        seed=SEED,
    )
    clf_both = LogisticRegression(max_iter=500, random_state=SEED)
    clf_both.fit(np.hstack([X_ax_tr, fav_tr]), y_tr)

    # Evaluate on 2,000 recent ML users
    fav_ml_te = _sample_ml_favorites_feats(
        ratings_ml_test,
        ml_test_user_ids,
        cat,
        bank,
        ctx,
        pca,
        mode=mode,
        all_equal_positive=all_equal_positive,
        seed=SEED + 1,
    )
    # Evaluate on 111 real people
    fav_ppl_te = _sample_people_favorites_feats(
        people,
        cat,
        bank,
        pca,
        mode=mode,
        all_equal_positive=all_equal_positive,
        seed=SEED + 2,
    )

    return {
        "arm": arm_name,
        "mode": mode,
        "all_equal_positive": all_equal_positive,
        "n_train": int(len(train_idx)),
        "ml_recent_2000": {
            "n": int(len(ml_test_user_ids)),
            "axes_only_history": _topk_acc(clf_ax.predict_proba(ml_test_axes), ml_test_labels),
            "axes_only_post_duels": _topk_acc(clf_ax.predict_proba(ml_test_duel_u), ml_test_labels),
            "axes_plus_5favs_history": _topk_acc(clf_both.predict_proba(np.hstack([ml_test_axes, fav_ml_te])), ml_test_labels),
            "axes_plus_5favs_post_duels": _topk_acc(clf_both.predict_proba(np.hstack([ml_test_duel_u, fav_ml_te])), ml_test_labels),
        },
        "people_111": {
            "n": int(len(people)),
            "axes_only_history": _topk_acc(clf_ax.predict_proba(people_axes), people_labels),
            "axes_only_post_duels": _topk_acc(clf_ax.predict_proba(people_duel_u), people_labels),
            "axes_plus_5favs_history": _topk_acc(clf_both.predict_proba(np.hstack([people_axes, fav_ppl_te])), people_labels),
            "axes_plus_5favs_post_duels": _topk_acc(clf_both.predict_proba(np.hstack([people_duel_u, fav_ppl_te])), people_labels),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v2.1 (B1+B2) ARI, UI T simulation, and cold-start.")
    parser.add_argument("--data-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/eval"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/artifacts/probes/archetypes_v2_1"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DATA_DIR"] = str(args.data_dir)
    cat = load_catalog(args.data_dir)
    bank = get_genome_bank(cat)
    assert bank is not None
    ctx = get_context_index(cat)
    people = load_population(cat)

    # Load full ML ratings and fit B0 (v2)
    ratings_all, uids_all, ridx_all, rvals_all, days_all = _load_movielens_arrays(args.eval_dir, cat)
    prof_b0 = batch_taste_profiles(uids_all, ridx_all, rvals_all, days_all, cat, genome=bank, context_index=ctx)
    pca_b0, cent_b0, labels_b0, _, fit_idx_b0 = _fit_arm(prof_b0.motifs, prof_b0.collab, seed=SEED)

    # Cohort >= 2012 (B1+B2)
    ratings_c, uids_c, ridx_c, rvals_c, days_c, n_c = _filter_cohort(ratings_all, COHORT_YEAR_PRIMARY)
    prof_c = batch_taste_profiles(uids_c, ridx_c, rvals_c, days_c, cat, genome=bank, context_index=ctx)
    motifs_c, collab_c = compute_contrast_only_batch(uids_c, ridx_c, rvals_c, days_c, cat, bank)
    pca_b12, cent_b12, labels_b12, X_mc_b12, fit_idx_b12 = _fit_arm(motifs_c, collab_c, seed=SEED)

    print(f"B0 n={len(prof_b0.user_ids)}, B1+B2 n={n_c}", flush=True)

    # 1. Extended ARI stability on B1+B2
    ari_ext = _eval_ari_extended(motifs_c, collab_c, X_mc_b12, labels_b12, cent_b12, fit_idx_b12)
    print("ARI extended:", json.dumps(ari_ext), flush=True)

    # 2. People projections & UI simulation
    people_axes = []
    X_ppl_b0 = []
    X_ppl_b12 = []
    for p in people:
        tp = taste_profile(p.items, cat, genome=bank)
        people_axes.append(tp.axes)
        X_ppl_b0.append(_combine_motifs_collab(pca_b0.transform(tp.motifs[None, :].astype(np.float64)), tp.collab[None, :].astype(np.float64))[0])
        m_c, c_c = contrast_only_person_vectors(p.items, cat, bank)
        X_ppl_b12.append(_combine_motifs_collab(pca_b12.transform(m_c[None, :].astype(np.float64)), c_c[None, :].astype(np.float64))[0])

    people_axes_arr = np.vstack(people_axes).astype(np.float32)
    X_ppl_b0_arr = np.vstack(X_ppl_b0)
    X_ppl_b12_arr = np.vstack(X_ppl_b12)
    people_labels_b0 = np.argmax(X_ppl_b0_arr @ cent_b0.T, axis=1)
    people_labels_b12 = np.argmax(X_ppl_b12_arr @ cent_b12.T, axis=1)

    res_p1b_b0 = _eval_people_and_coldstart_v1b(people, cat, bank, pca_b0, cent_b0, contrast_only=False)
    res_p1b_b12 = _eval_people_and_coldstart_v1b(people, cat, bank, pca_b12, cent_b12, contrast_only=True)
    T_b0 = float(res_p1b_b0["T"])
    T_b12 = float(res_p1b_b12["T"])

    ui_sim = {
        "v2_T_cal": _ui_simulation(X_ppl_b0_arr, cent_b0, T_b0),
        "v2_1_T_cal": _ui_simulation(X_ppl_b12_arr, cent_b12, T_b12),
        "v2_1_with_v2_T": _ui_simulation(X_ppl_b12_arr, cent_b12, T_b0),
    }
    print("UI simulation:", json.dumps(ui_sim), flush=True)

    # 3. Cold-start (D-189 protocol) on 111 people + 2,000 fixed recent ML users (>= 2012, non-fit in B1+B2)
    in_fit_b12 = np.zeros(n_c, dtype=bool)
    in_fit_b12[fit_idx_b12] = True
    non_fit_b12 = np.where(~in_fit_b12)[0]
    rng_te = np.random.default_rng(SEED)
    ml_te_idx_c = rng_te.choice(non_fit_b12, size=min(ML_RECENT_TEST_N, len(non_fit_b12)), replace=False)
    ml_te_uids = prof_c.user_ids[ml_te_idx_c]
    ml_te_axes = prof_c.axes[ml_te_idx_c]
    ml_te_labels_b12 = labels_b12[ml_te_idx_c]

    b0_uid_map = {int(u): i for i, u in enumerate(prof_b0.user_ids)}
    ml_te_labels_b0 = np.array([labels_b0[b0_uid_map[int(u)]] for u in ml_te_uids], dtype=np.int64)
    ratings_ml_test = ratings_c.filter(pl.col("user_id").is_in(ml_te_uids.tolist()))

    ml_te_duel_u = _simulate_duels_batch(ml_te_axes, cat, seed=SEED)
    people_duel_u = _simulate_duels_batch(people_axes_arr, cat, seed=SEED)

    coldstart_results = [
        _eval_coldstart_arm(
            "B0_v2_D189",
            ratings_all, prof_b0, labels_b0, fit_idx_b0, pca_b0, cent_b0,
            ml_te_uids, ml_te_axes, ml_te_duel_u, ml_te_labels_b0, ratings_ml_test,
            people, people_axes_arr, people_duel_u, people_labels_b0, cat, bank, ctx,
            mode="v2_blended", all_equal_positive=False,
        ),
        _eval_coldstart_arm(
            "B0_v2_allpos",
            ratings_all, prof_b0, labels_b0, fit_idx_b0, pca_b0, cent_b0,
            ml_te_uids, ml_te_axes, ml_te_duel_u, ml_te_labels_b0, ratings_ml_test,
            people, people_axes_arr, people_duel_u, people_labels_b0, cat, bank, ctx,
            mode="v2_blended", all_equal_positive=True,
        ),
        _eval_coldstart_arm(
            "B1+B2_contrast_D189",
            ratings_c, prof_c, labels_b12, fit_idx_b12, pca_b12, cent_b12,
            ml_te_uids, ml_te_axes, ml_te_duel_u, ml_te_labels_b12, ratings_ml_test,
            people, people_axes_arr, people_duel_u, people_labels_b12, cat, bank, ctx,
            mode="contrast_only", all_equal_positive=False,
        ),
        _eval_coldstart_arm(
            "B1+B2_contrast_allpos",
            ratings_c, prof_c, labels_b12, fit_idx_b12, pca_b12, cent_b12,
            ml_te_uids, ml_te_axes, ml_te_duel_u, ml_te_labels_b12, ratings_ml_test,
            people, people_axes_arr, people_duel_u, people_labels_b12, cat, bank, ctx,
            mode="contrast_only", all_equal_positive=True,
        ),
        _eval_coldstart_arm(
            "B1+B2_popmean_D189",
            ratings_c, prof_c, labels_b12, fit_idx_b12, pca_b12, cent_b12,
            ml_te_uids, ml_te_axes, ml_te_duel_u, ml_te_labels_b12, ratings_ml_test,
            people, people_axes_arr, people_duel_u, people_labels_b12, cat, bank, ctx,
            mode="pop_mean_choice", all_equal_positive=False,
        ),
        _eval_coldstart_arm(
            "B1+B2_popmean_allpos",
            ratings_c, prof_c, labels_b12, fit_idx_b12, pca_b12, cent_b12,
            ml_te_uids, ml_te_axes, ml_te_duel_u, ml_te_labels_b12, ratings_ml_test,
            people, people_axes_arr, people_duel_u, people_labels_b12, cat, bank, ctx,
            mode="pop_mean_choice", all_equal_positive=True,
        ),
    ]

    report = {
        "ari_extended_b1_b2": ari_ext,
        "ui_simulation": ui_sim,
        "coldstart": coldstart_results,
    }
    out_path = args.out_dir / "eval_v2_1_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
