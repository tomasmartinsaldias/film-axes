"""Fair comparison of v2 (B0), v2.1 (B1+B2), and v2.2 (B1) under D-210."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from contracts.schemas import HistoryItem
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.taste_profile import (
    GenomeBank,
    batch_taste_profiles,
    contrast_taste_profile,
    get_context_index,
    get_genome_bank,
    taste_profile,
)
from ml.eval.twin_profile import PersonEntry, load_population
from ml.offline.archetypes_v3_paso1 import (
    COHORT_YEAR_PRIMARY,
    FIXED_K,
    _compute_max_decade_delta_pp,
    _stability_ari_k8,
    compute_contrast_only_batch,
    contrast_only_person_vectors,
)
from ml.offline.archetypes_v3_paso1b import _eval_people_and_coldstart_v1b, _filter_cohort
from ml.offline.cluster_archetypes_v2 import (
    COLDSTART_TRAIN_N,
    LIKED_RATING,
    SEED,
    _combine_motifs_collab,
    _load_movielens_arrays,
    _softmax_membership,
)
from ml.offline.eval_archetypes_v2_1 import (
    ML_RECENT_TEST_N,
    _fit_arm,
    _pop_mean_choice_person_vectors,
    _sample_ml_favorites_feats,
)
from ml.offline.eval_coldstart_negatives import (
    _evaluate_predictions,
    _sample_ml_favorites_tconsts,
    _sample_people_favorites_tconsts,
    _simulate_duels_batch_with_outcomes,
)


def _select_varied_films(
    rows: np.ndarray,
    sims: np.ndarray,
    cat: Catalog,
    *,
    pool_size: int = 30,
    k: int = 3,
) -> list[int]:
    """Select `k` varied films from the top `pool_size` aligned films, preferring distinct decades."""
    order = np.argsort(-sims, kind="stable")[: min(pool_size, len(sims))]
    picked: list[int] = []
    used_decades: set[int] = set()
    for idx in order:
        row = int(rows[idx])
        yr = int(cat.df["year"][row])
        dec = (yr // 10) * 10
        if dec not in used_decades:
            picked.append(int(idx))
            used_decades.add(dec)
            if len(picked) == k:
                return picked
    for idx in order:
        if int(idx) not in picked:
            picked.append(int(idx))
            if len(picked) == k:
                break
    return picked


def _trener_face_validity(
    name: str,
    items: list[HistoryItem],
    cat: Catalog,
    bank: GenomeBank,
    pca,
    centroids: np.ndarray,
    T: float,
    *,
    contrast_only: bool,
) -> dict:
    """Compute top-3, aligned/varied >=4 films, and imputed % in top-20 aligned for trener2603."""
    if contrast_only:
        tp = contrast_taste_profile(items, cat, genome=bank, coldstart_fallback="pop_mean")
    else:
        tp = taste_profile(items, cat, genome=bank)

    x_user = _combine_motifs_collab(
        pca.transform(tp.motifs[None, :].astype(np.float64)),
        tp.collab[None, :].astype(np.float64),
    )
    probs = _softmax_membership(x_user, centroids, T)[0]
    order = np.argsort(-probs, kind="stable")
    arch_ids = [f"a{i + 1}" for i in range(FIXED_K)]

    top3 = [{"id": arch_ids[int(i)], "pct": round(float(probs[i] * 100.0), 2)} for i in order[:3]]
    all_probs = [{"id": arch_ids[int(i)], "pct": round(float(probs[i] * 100.0), 2)} for i in order]

    # Deduplicated watched films and >= 4.0 rated films
    watched: list[tuple[str, int, float | None, bool]] = []
    seen: set[str] = set()
    for h in items:
        if h.tconst in cat.idx and h.tconst not in seen:
            seen.add(h.tconst)
            watched.append((h.tconst, cat.idx[h.tconst], h.rating, h.liked))

    rated4 = [w for w in watched if w[2] is not None and w[2] >= LIKED_RATING]
    r4_rows = np.array([w[1] for w in rated4], dtype=np.int32)
    r4_vecs = _combine_motifs_collab(pca.transform(bank.Z[r4_rows].astype(np.float64)), cat.svd[r4_rows].astype(np.float64))
    r4_sims = r4_vecs @ centroids.T  # (n_rated4, 8)

    w_rows = np.array([w[1] for w in watched], dtype=np.int32)
    w_vecs = _combine_motifs_collab(pca.transform(bank.Z[w_rows].astype(np.float64)), cat.svd[w_rows].astype(np.float64))
    w_sims = w_vecs @ centroids.T

    # Full catalog film vectors for regime artifact check
    all_rows = np.arange(cat.df.height, dtype=np.int32)
    cat_vecs = _combine_motifs_collab(pca.transform(bank.Z.astype(np.float64)), cat.svd.astype(np.float64))
    cat_sims = cat_vecs @ centroids.T

    has_real = bank.has_real if bank.has_real is not None else np.ones(cat.df.height, dtype=bool)

    per_arch: dict[str, dict] = {}
    imp_pcts_watched: list[float] = []
    imp_pcts_rated4: list[float] = []
    imp_pcts_catalog: list[float] = []

    for c_idx, aid in enumerate(arch_ids):
        top20_r4 = np.argsort(-r4_sims[:, c_idx], kind="stable")[:20]
        top20_w = np.argsort(-w_sims[:, c_idx], kind="stable")[:20]
        top20_cat = np.argsort(-cat_sims[:, c_idx], kind="stable")[:20]

        imp_r4 = float(np.mean(~has_real[r4_rows[top20_r4]])) * 100.0
        imp_w = float(np.mean(~has_real[w_rows[top20_w]])) * 100.0
        imp_cat = float(np.mean(~has_real[all_rows[top20_cat]])) * 100.0
        imp_pcts_rated4.append(imp_r4)
        imp_pcts_watched.append(imp_w)
        imp_pcts_catalog.append(imp_cat)

        varied_idx = _select_varied_films(r4_rows, r4_sims[:, c_idx], cat, pool_size=30, k=3)

        def _fmt_r4(i: int) -> dict:
            tc, row, rat, lk = rated4[i]
            return {
                "tconst": tc,
                "title": str(cat.df["title"][row]),
                "year": int(cat.df["year"][row]),
                "rating": rat,
                "cosine_sim": round(float(r4_sims[i, c_idx]), 4),
                "has_real_genome": bool(has_real[row]),
            }

        per_arch[aid] = {
            "most_aligned_3": [_fmt_r4(int(i)) for i in top20_r4[:3]],
            "varied_3": [_fmt_r4(i) for i in varied_idx],
            "top20_imputed_pct_rated4": round(imp_r4, 1),
            "top20_imputed_pct_watched": round(imp_w, 1),
            "top20_imputed_pct_catalog": round(imp_cat, 1),
        }

    return {
        "model": name,
        "top3": top3,
        "all": all_probs,
        "mean_top20_imputed_pct_rated4": round(float(np.mean(imp_pcts_rated4)), 1),
        "mean_top20_imputed_pct_watched": round(float(np.mean(imp_pcts_watched)), 1),
        "mean_top20_imputed_pct_catalog": round(float(np.mean(imp_pcts_catalog)), 1),
        "per_archetype": per_arch,
    }


def _eval_model(
    name: str,
    *,
    ratings_fit_df: pl.DataFrame,
    prof_fit,
    motifs_fit: np.ndarray,
    collab_fit: np.ndarray,
    contrast_only: bool,
    cat: Catalog,
    bank: GenomeBank,
    ctx,
    people: list[PersonEntry],
    people_axes_arr: np.ndarray,
    ppl_duel_u: np.ndarray,
    ppl_favs: list[list[str]],
    ml_te_uids: np.ndarray,
    ml_te_axes: np.ndarray,
    ml_te_duel_u: np.ndarray,
    ml_favs: list[list[str]],
    ml_te_feats_all: dict[str, np.ndarray],
    trener_items: list[HistoryItem] | None,
) -> dict:
    """Fit one model arm and evaluate stability, decade bias, people/critics, cold-start, and trener."""
    print(f"\n=== Evaluating {name} (n_users={motifs_fit.shape[0]}, contrast_only={contrast_only}) ===", flush=True)
    pca, centroids, labels, X_mc, fit_idx = _fit_arm(motifs_fit, collab_fit, seed=SEED)
    counts = np.bincount(labels, minlength=FIXED_K)
    shares = [round(float(c / len(labels)), 4) for c in counts]

    max_dec_pp, dec_per_cluster = _compute_max_decade_delta_pp(prof_fit.context, labels, ctx)
    ari_mean, ari_std = _stability_ari_k8(X_mc, fit_idx, np.random.default_rng(SEED))
    res_p1b = _eval_people_and_coldstart_v1b(people, cat, bank, pca, centroids, contrast_only=contrast_only)
    T_opt = float(res_p1b["T"])

    # People & critics top-1 distribution
    X_ppl = []
    for p in people:
        if contrast_only:
            m_p, c_p = contrast_only_person_vectors(p.items, cat, bank)
        else:
            tp = taste_profile(p.items, cat, genome=bank)
            m_p, c_p = tp.motifs, tp.collab
        X_ppl.append(
            _combine_motifs_collab(pca.transform(m_p[None, :].astype(np.float64)), c_p[None, :].astype(np.float64))[0]
        )
    X_ppl_arr = np.vstack(X_ppl)
    ppl_labels = np.argmax(X_ppl_arr @ centroids.T, axis=1)
    p_true_ppl = _softmax_membership(X_ppl_arr, centroids, T_opt)

    ppl_counts = np.bincount(ppl_labels, minlength=FIXED_K)
    critic_indices = [i for i, p in enumerate(people) if p.source == "critic"]
    critic_assignments = [
        {"slug": people[i].slug, "archetype": f"a{int(ppl_labels[i]) + 1}"}
        for i in critic_indices
    ]
    n_distinct_critics = len({int(ppl_labels[i]) for i in critic_indices})

    # ML test ground truth in this model's cluster space
    X_ml_te = ml_te_feats_all[name]  # raw (motifs, collab) tuple? No, we project below
    m_ml_te, c_ml_te = X_ml_te
    X_mc_ml_te = _combine_motifs_collab(pca.transform(m_ml_te.astype(np.float64)), c_ml_te.astype(np.float64))
    ml_te_labels = np.argmax(X_mc_ml_te @ centroids.T, axis=1)
    p_true_ml = _softmax_membership(X_mc_ml_te, centroids, T_opt)

    # Cold-start A0 classifier trained on 20,000 fit users of this model
    rng_tr = np.random.default_rng(SEED)
    train_idx = rng_tr.choice(fit_idx, size=min(COLDSTART_TRAIN_N, len(fit_idx)), replace=False)
    X_ax_tr = prof_fit.axes[train_idx]
    y_tr = labels[train_idx]

    fav_mode = "pop_mean_choice" if contrast_only else "v2_blended"
    fav_tr = _sample_ml_favorites_feats(
        ratings_fit_df,
        prof_fit.user_ids[train_idx],
        cat,
        bank,
        ctx,
        pca,
        mode=fav_mode,
        all_equal_positive=True,
        seed=SEED,
    )
    clf = LogisticRegression(max_iter=500, random_state=SEED).fit(np.hstack([X_ax_tr, fav_tr]), y_tr)

    # ML >= 2012 A0 features (5 unrated favorites)
    f_ml_list = []
    # Use batch for ML test favorites (same as v2_blended / pop_mean_choice with all_equal_positive=True)
    # Build directly from ml_favs to guarantee identical 5 favorites across all 3 models
    feat_dim = pca.n_components_ + cat.svd.shape[1]
    for favs in ml_favs:
        items = [HistoryItem(tconst=t, rating=None, liked=True, watched_date=None, review=None) for t in favs if t in cat.idx]
        if not items:
            f_ml_list.append(np.zeros(feat_dim, dtype=np.float64))
            continue
        if contrast_only:
            m_f, c_f = _pop_mean_choice_person_vectors(items, cat, bank)
        else:
            tp_f = taste_profile(items, cat, genome=bank)
            m_f, c_f = tp_f.motifs, tp_f.collab
        f_ml_list.append(
            _combine_motifs_collab(pca.transform(m_f[None, :].astype(np.float64)), c_f[None, :].astype(np.float64))[0]
        )
    f_ml = np.vstack(f_ml_list).astype(np.float32)

    f_ppl_list = []
    for favs in ppl_favs:
        items = [HistoryItem(tconst=t, rating=None, liked=True, watched_date=None, review=None) for t in favs if t in cat.idx]
        if not items:
            f_ppl_list.append(np.zeros(feat_dim, dtype=np.float64))
            continue
        if contrast_only:
            m_f, c_f = _pop_mean_choice_person_vectors(items, cat, bank)
        else:
            tp_f = taste_profile(items, cat, genome=bank)
            m_f, c_f = tp_f.motifs, tp_f.collab
        f_ppl_list.append(
            _combine_motifs_collab(pca.transform(m_f[None, :].astype(np.float64)), c_f[None, :].astype(np.float64))[0]
        )
    f_ppl = np.vstack(f_ppl_list).astype(np.float32)

    probs_ml_post = clf.predict_proba(np.hstack([ml_te_duel_u, f_ml]))
    probs_ml_hist = clf.predict_proba(np.hstack([ml_te_axes, f_ml]))
    probs_ppl_post = clf.predict_proba(np.hstack([ppl_duel_u, f_ppl]))
    probs_ppl_hist = clf.predict_proba(np.hstack([people_axes_arr, f_ppl]))

    ml_post_eval = _evaluate_predictions(probs_ml_post, ml_te_labels, p_true_ml)
    ml_hist_eval = _evaluate_predictions(probs_ml_hist, ml_te_labels, p_true_ml)
    ppl_post_eval = _evaluate_predictions(probs_ppl_post, ppl_labels, p_true_ppl)
    ppl_hist_eval = _evaluate_predictions(probs_ppl_hist, ppl_labels, p_true_ppl)

    trener_res = (
        _trener_face_validity(name, trener_items, cat, bank, pca, centroids, T_opt, contrast_only=contrast_only)
        if trener_items is not None
        else None
    )

    out = {
        "model": name,
        "n_users": int(motifs_fit.shape[0]),
        "contrast_only": contrast_only,
        "max_decade_delta_pp": round(float(max_dec_pp), 2),
        "decade_per_cluster": dec_per_cluster,
        "ari_mean": round(float(ari_mean), 4),
        "ari_std": round(float(ari_std), 4),
        "T": round(T_opt, 5),
        "cluster_shares": shares,
        "people_halves": {
            "agree_top1_pct": round(float(res_p1b["top1_agreement_pct"]), 2),
            "agree_top3_pct": round(float(res_p1b["top3_agreement_pct"]), 2),
            "kappa_top1": round(float(res_p1b["kappa"]), 4),
            "kappa_ci_low": round(float(res_p1b["kappa_ci_low"]), 4),
            "kappa_ci_high": round(float(res_p1b["kappa_ci_high"]), 4),
            "people_top1_counts": [int(x) for x in ppl_counts],
            "distinct_archetypes_in_111": int(np.sum(ppl_counts > 0)),
            "max_people_share": round(float(ppl_counts.max() / len(people)), 4),
        },
        "critics_4": {
            "assignments": critic_assignments,
            "distinct_archetypes": n_distinct_critics,
        },
        "coldstart_a0": {
            "ml_recent_2000": {
                "post_duels": ml_post_eval,
                "history_axes": ml_hist_eval,
            },
            "people_111": {
                "post_duels": ppl_post_eval,
                "history_axes": ppl_hist_eval,
            },
        },
        "trener2603": trener_res,
    }
    print(
        f"[{name}] maxΔ={out['max_decade_delta_pp']}pp ARI={out['ari_mean']} | "
        f"ML post: top1={ml_post_eval['top1']} top3={ml_post_eval['top3']} kappa={ml_post_eval['kappa']} lift={ml_post_eval['lift']} | "
        f"PPL post: top1={ppl_post_eval['top1']} top3={ppl_post_eval['top3']} kappa={ppl_post_eval['kappa']} "
        f"[{ppl_post_eval['kappa_ci_low']}, {ppl_post_eval['kappa_ci_high']}]",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair evaluation of v2, v2.1, and v2.2 (D-210).")
    parser.add_argument("--data-dir", type=Path, default=Path(r"C:\dev\austral\film-axes\data\artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path(r"C:\dev\austral\film-axes\data\eval"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\dev\austral\film-axes\data\artifacts\probes\archetypes_v2_2"),
    )
    parser.add_argument(
        "--trener-zip",
        type=Path,
        default=Path(r"C:\dev\austral\film-axes\data\raw\letterboxd\letterboxd-trener2603-2026-12-12-16-04-utc.zip"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DATA_DIR"] = str(args.data_dir)
    cat = load_catalog(args.data_dir)
    bank = get_genome_bank(cat)
    assert bank is not None
    ctx = get_context_index(cat)
    people = load_population(cat)

    ratings_all, uids_all, ridx_all, rvals_all, days_all = _load_movielens_arrays(args.eval_dir, cat)
    prof_all = batch_taste_profiles(uids_all, ridx_all, rvals_all, days_all, cat, genome=bank, context_index=ctx)

    ratings_c, uids_c, ridx_c, rvals_c, days_c, n_c = _filter_cohort(ratings_all, COHORT_YEAR_PRIMARY)
    prof_c = batch_taste_profiles(uids_c, ridx_c, rvals_c, days_c, cat, genome=bank, context_index=ctx)
    motifs_c_con, collab_c_con = compute_contrast_only_batch(uids_c, ridx_c, rvals_c, days_c, cat, bank)

    # Fixed 2,000 recent ML test users (>= 2012, non-fit of cohort)
    rng_fit_c = np.random.default_rng(SEED)
    fit_idx_c = rng_fit_c.choice(n_c, size=min(50_000, n_c), replace=False)
    in_fit_c = np.zeros(n_c, dtype=bool)
    in_fit_c[fit_idx_c] = True
    non_fit_c = np.where(~in_fit_c)[0]
    rng_te = np.random.default_rng(SEED)
    ml_te_idx_c = rng_te.choice(non_fit_c, size=min(ML_RECENT_TEST_N, len(non_fit_c)), replace=False)
    ml_te_uids = prof_c.user_ids[ml_te_idx_c]
    ml_te_axes = prof_c.axes[ml_te_idx_c]
    ratings_ml_test = ratings_c.filter(pl.col("user_id").is_in(ml_te_uids.tolist()))

    # People full-history axes
    people_axes_arr = np.vstack([taste_profile(p.items, cat, genome=bank).axes for p in people]).astype(np.float32)

    # Simulate duels & sample 5 favorites once (shared across all 3 models)
    print("Simulating duels for ML-2000 and People-111...", flush=True)
    ml_te_duel_u, _, _, _ = _simulate_duels_batch_with_outcomes(ml_te_axes, cat, seed=SEED)
    ppl_duel_u, _, _, _ = _simulate_duels_batch_with_outcomes(people_axes_arr, cat, seed=SEED)
    ml_favs = _sample_ml_favorites_tconsts(ratings_ml_test, ml_te_uids, seed=SEED + 1)
    ppl_favs = _sample_people_favorites_tconsts(people, cat, seed=SEED + 2)

    ml_te_feats_all = {
        "v2": (prof_c.motifs[ml_te_idx_c], prof_c.collab[ml_te_idx_c]),
        "v2.1": (motifs_c_con[ml_te_idx_c], collab_c_con[ml_te_idx_c]),
        "v2.2": (prof_c.motifs[ml_te_idx_c], prof_c.collab[ml_te_idx_c]),
    }

    trener_items = None
    if args.trener_zip.exists():
        trener_items, _, _ = parse_letterboxd_zip(args.trener_zip.read_bytes(), cat)

    res_v2 = _eval_model(
        "v2",
        ratings_fit_df=ratings_all,
        prof_fit=prof_all,
        motifs_fit=prof_all.motifs,
        collab_fit=prof_all.collab,
        contrast_only=False,
        cat=cat,
        bank=bank,
        ctx=ctx,
        people=people,
        people_axes_arr=people_axes_arr,
        ppl_duel_u=ppl_duel_u,
        ppl_favs=ppl_favs,
        ml_te_uids=ml_te_uids,
        ml_te_axes=ml_te_axes,
        ml_te_duel_u=ml_te_duel_u,
        ml_favs=ml_favs,
        ml_te_feats_all=ml_te_feats_all,
        trener_items=trener_items,
    )
    res_v21 = _eval_model(
        "v2.1",
        ratings_fit_df=ratings_c,
        prof_fit=prof_c,
        motifs_fit=motifs_c_con,
        collab_fit=collab_c_con,
        contrast_only=True,
        cat=cat,
        bank=bank,
        ctx=ctx,
        people=people,
        people_axes_arr=people_axes_arr,
        ppl_duel_u=ppl_duel_u,
        ppl_favs=ppl_favs,
        ml_te_uids=ml_te_uids,
        ml_te_axes=ml_te_axes,
        ml_te_duel_u=ml_te_duel_u,
        ml_favs=ml_favs,
        ml_te_feats_all=ml_te_feats_all,
        trener_items=trener_items,
    )
    res_v22 = _eval_model(
        "v2.2",
        ratings_fit_df=ratings_c,
        prof_fit=prof_c,
        motifs_fit=prof_c.motifs,
        collab_fit=prof_c.collab,
        contrast_only=False,
        cat=cat,
        bank=bank,
        ctx=ctx,
        people=people,
        people_axes_arr=people_axes_arr,
        ppl_duel_u=ppl_duel_u,
        ppl_favs=ppl_favs,
        ml_te_uids=ml_te_uids,
        ml_te_axes=ml_te_axes,
        ml_te_duel_u=ml_te_duel_u,
        ml_favs=ml_favs,
        ml_te_feats_all=ml_te_feats_all,
        trener_items=trener_items,
    )

    # Check numeric adoption criteria for v2.2 (D-210)
    ml22 = res_v22["coldstart_a0"]["ml_recent_2000"]["post_duels"]
    ppl22 = res_v22["coldstart_a0"]["people_111"]["post_duels"]
    criteria = {
        "max_decade_delta_le_7": res_v22["max_decade_delta_pp"] <= 7.0,
        "ari_ge_0_90": res_v22["ari_mean"] >= 0.90,
        "ml_post_top1_ge_0_55": ml22["top1"] >= 0.55,
        "ml_post_top3_ge_0_85": ml22["top3"] >= 0.85,
        "ppl_post_kappa_ci_low_gt_0": ppl22["kappa_ci_low"] > 0.0,
        "ppl_halves_kappa_ci_low_gt_0": res_v22["people_halves"]["kappa_ci_low"] > 0.0,
        "trener_top3_franchises_or_mindbenders": "pendiente de revisión humana",
    }
    numeric_passed = (
        criteria["max_decade_delta_le_7"]
        and criteria["ari_ge_0_90"]
        and criteria["ml_post_top1_ge_0_55"]
        and criteria["ml_post_top3_ge_0_85"]
        and criteria["ppl_post_kappa_ci_low_gt_0"]
    )

    # Separate trener personal data into gitignored probe file, keep summary in eval_report
    trener_full = {
        "v2": res_v2.pop("trener2603"),
        "v2.1": res_v21.pop("trener2603"),
        "v2.2": res_v22.pop("trener2603"),
    }
    (args.out_dir / "trener_comparison.json").write_text(
        json.dumps(trener_full, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = {
        "decision": "D-210 / D-211",
        "seed": SEED,
        "models": {"v2": res_v2, "v2.1": res_v21, "v2.2": res_v22},
        "v2_2_adoption_criteria": criteria,
        "v2_2_numeric_passed": numeric_passed,
    }
    (args.out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nNumeric criteria passed: {numeric_passed} -> {criteria}", flush=True)
    print(f"Saved reports to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
