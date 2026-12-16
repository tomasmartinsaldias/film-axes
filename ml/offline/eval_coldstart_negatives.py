"""Evaluate natural duel negatives as cold-start baselines for archetypes v2.1 (D-208)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression

from contracts.schemas import HistoryItem
from ml.engine import cold_start_bayes as duels
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.taste_profile import (
    BatchTasteProfiles,
    ContextIndex,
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
    compute_contrast_only_batch,
    contrast_only_person_vectors,
)
from ml.offline.archetypes_v3_paso1b import (
    _eval_people_and_coldstart_v1b,
    _filter_cohort,
    bootstrap_kappa_ci,
)
from ml.offline.cluster_archetypes_v2 import (
    COLDSTART_TRAIN_N,
    FAVORITES_K,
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

KAPPA_BOOTSTRAPS = 10_000


def _simulate_duels_batch_with_outcomes(
    U: np.ndarray,
    cat: Catalog,
    seed: int = SEED,
) -> tuple[np.ndarray, list[list[str]], list[list[str]], list[int]]:
    """Simulate Bayesian cold-start duels identically to `_simulate_duels_batch` and record outcomes.

    Returns `(duel_u, winners_per_user, losers_per_user, n_draws_per_user)`.
    """
    rng = np.random.default_rng(seed)
    pair_rows = cat.bank.select("pair_id", "tconst_a", "tconst_b").iter_rows()
    pair_films: dict[str, tuple[str, str]] = {}
    difference: dict[str, np.ndarray] = {}
    for pair, a, b in pair_rows:
        pair_films[pair] = (a, b)
        difference[pair] = cat.M[cat.idx[a]].astype(np.float64) - cat.M[cat.idx[b]]

    out = np.empty((len(U), 7), dtype=np.float32)
    winners_all: list[list[str]] = []
    losers_all: list[list[str]] = []
    draws_all: list[int] = []

    for i, u in enumerate(U):
        state = duels.cold_start_init(cat)
        w_list: list[str] = []
        l_list: list[str] = []
        n_draws = 0
        while (pair := duels.cold_start_next(state, cat)) is not None:
            x = difference[pair] @ u + rng.normal(0, duels.NOISE_STD)
            choice = "a" if x > duels.DRAW_MARGIN else "b" if x < -duels.DRAW_MARGIN else "both"
            a, b = pair_films[pair]
            if choice == "a":
                w_list.append(a)
                l_list.append(b)
            elif choice == "b":
                w_list.append(b)
                l_list.append(a)
            else:
                # "both" has no loser; "neither" would be ignored.
                w_list.extend([a, b])
                n_draws += 1
            state = duels.cold_start_update(state, pair, choice, [], cat)
        out[i] = duels.cold_start_result(state).u
        winners_all.append(w_list)
        losers_all.append(l_list)
        draws_all.append(n_draws)
    return out, winners_all, losers_all, draws_all


def _sample_ml_favorites_tconsts(
    ratings: pl.DataFrame,
    target_user_ids: np.ndarray,
    seed: int,
) -> list[list[str]]:
    """Sample up to FAVORITES_K loved (>= 4.0) tconsts per ML user, matching `_sample_ml_favorites_feats`."""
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
    by_uid: dict[int, list[str]] = {}
    for uid, tconst in favs.select("user_id", "tconst").iter_rows():
        by_uid.setdefault(int(uid), []).append(str(tconst))
    return [by_uid.get(int(u), []) for u in target_user_ids]


def _sample_people_favorites_tconsts(
    people: list[PersonEntry],
    cat: Catalog,
    seed: int,
) -> list[list[str]]:
    """Sample up to FAVORITES_K loved tconsts per real person, matching `_sample_people_favorites_feats`."""
    rng = np.random.default_rng(seed)
    out: list[list[str]] = []
    for person in people:
        known = [h for h in person.items if h.tconst in cat.idx]
        loved = [h for h in known if (h.rating is not None and h.rating >= LIKED_RATING) or h.liked]
        if len(loved) < FAVORITES_K:
            loved = sorted(known, key=lambda h: (h.rating or 0.0, 1 if h.liked else 0), reverse=True)
        pick_idx = rng.choice(len(loved), size=min(FAVORITES_K, len(loved)), replace=False)
        out.append([loved[int(i)].tconst for i in pick_idx])
    return out


def _build_arm_items(
    fav_tconsts: list[str],
    winners: list[str],
    losers: list[str],
) -> tuple[list[HistoryItem], list[str], list[str], list[str]]:
    """Build deduplicated HistoryItems with 5.0 favs, 4.0 winners, 2.0 losers."""
    fav_set = list(dict.fromkeys(fav_tconsts))
    fav_lookup = set(fav_set)
    win_set = [t for t in dict.fromkeys(winners) if t not in fav_lookup]
    win_lookup = set(win_set)
    lose_set = [t for t in dict.fromkeys(losers) if t not in fav_lookup and t not in win_lookup]

    items: list[HistoryItem] = []
    for t in fav_set:
        items.append(HistoryItem(tconst=t, rating=5.0, liked=True, watched_date=None, review=None))
    for t in win_set:
        items.append(HistoryItem(tconst=t, rating=4.0, liked=True, watched_date=None, review=None))
    for t in lose_set:
        items.append(HistoryItem(tconst=t, rating=2.0, liked=False, watched_date=None, review=None))
    return items, fav_set, win_set, lose_set


def _compute_arm_features(
    arm: str,
    favs_list: list[list[str]],
    winners_list: list[list[str]],
    losers_list: list[list[str]],
    cat: Catalog,
    bank: GenomeBank,
    pca,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute 96-dim combined (motifs_pca32 + collab64) features for an arm."""
    feats = []
    stats = {"n_total": len(favs_list), "n_lt_10": 0, "n_lt_5": 0, "n_no_losers": 0}
    for favs, wins, loses in zip(favs_list, winners_list, losers_list):
        if arm == "A0":
            items = [HistoryItem(tconst=t, rating=None, liked=True, watched_date=None, review=None) for t in favs]
            m, c = _pop_mean_choice_person_vectors(items, cat, bank)
        elif arm in ("A1", "A1b"):
            items, _, _, _ = _build_arm_items(favs, wins, loses)
            n_known = sum(1 for h in items if h.tconst in cat.idx)
            if n_known < 10:
                stats["n_lt_10"] += 1
            if n_known < 5:
                stats["n_lt_5"] += 1
            min_films = 10 if arm == "A1" else 5
            prof = contrast_taste_profile(
                items,
                cat,
                genome=bank,
                coldstart_fallback="pop_mean",
                min_contrast_films=min_films,
            )
            m, c = prof.motifs, prof.collab
        elif arm == "A2":
            _, fav_set, win_set, lose_set = _build_arm_items(favs, wins, loses)
            pos_pairs = [(t, 5.0) for t in fav_set if t in cat.idx] + [(t, 4.0) for t in win_set if t in cat.idx]
            neg_rows = [cat.idx[t] for t in lose_set if t in cat.idx]
            if pos_pairs and neg_rows:
                pos_rows = [cat.idx[t] for t, _ in pos_pairs]
                pos_w = np.array([w for _, w in pos_pairs], dtype=np.float64)
                pos_w /= pos_w.sum()
                m_pos = pos_w @ bank.Z[pos_rows].astype(np.float64)
                m_neg = bank.Z[neg_rows].astype(np.float64).mean(axis=0)
                c_pos = pos_w @ cat.svd[pos_rows].astype(np.float64)
                c_neg = cat.svd[neg_rows].astype(np.float64).mean(axis=0)
                m = (m_pos - m_neg).astype(np.float32)
                c = (c_pos - c_neg).astype(np.float32)
            else:
                stats["n_no_losers"] += 1
                items = [HistoryItem(tconst=t, rating=None, liked=True, watched_date=None, review=None) for t in favs]
                m, c = _pop_mean_choice_person_vectors(items, cat, bank)
        else:
            raise ValueError(f"Unknown arm: {arm}")

        f = _combine_motifs_collab(pca.transform(m[None, :].astype(np.float64)), c[None, :].astype(np.float64))[0]
        feats.append(f)
    return np.vstack(feats).astype(np.float32), stats


def _evaluate_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    p_true: np.ndarray,
    k: int = FIXED_K,
) -> dict:
    """Compute top-1, top-3, kappa + 95% bootstrap CI, majority baseline, lift, and mean JSD."""
    y_pred = np.argmax(probs, axis=1)
    top1 = float(np.mean(y_pred == y_true))
    top3_idx = np.argsort(-probs, axis=1)[:, :3]
    top3 = float(np.mean([y_true[i] in top3_idx[i] for i in range(len(y_true))]))

    kappa_pt, ci_low, ci_high = bootstrap_kappa_ci(y_pred, y_true, k, n_boot=KAPPA_BOOTSTRAPS, seed=SEED)
    counts = np.bincount(y_true, minlength=k)
    maj_acc = float(counts.max() / len(y_true))
    lift = float(top1 / maj_acc) if maj_acc > 0 else 0.0

    jsds = []
    for i in range(len(y_true)):
        js = float(jensenshannon(probs[i], p_true[i], base=2))
        jsds.append(js * js if np.isfinite(js) else 0.0)

    return {
        "n": int(len(y_true)),
        "top1": round(top1, 4),
        "top3": round(top3, 4),
        "kappa": round(kappa_pt, 4),
        "kappa_ci_low": round(ci_low, 4),
        "kappa_ci_high": round(ci_high, 4),
        "majority_acc": round(maj_acc, 4),
        "lift": round(lift, 4),
        "mean_jsd_bits": round(float(np.mean(jsds)), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate D-208 cold-start negative baselines for v2.1.")
    parser.add_argument("--data-dir", type=Path, default=Path(r"C:\dev\austral\film-axes\data\artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path(r"C:\dev\austral\film-axes\data\eval"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\dev\austral\film-axes\data\artifacts\probes\archetypes_v2_1\coldstart_negatives"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DATA_DIR"] = str(args.data_dir)
    cat = load_catalog(args.data_dir)
    bank = get_genome_bank(cat)
    assert bank is not None
    ctx = get_context_index(cat)
    people = load_population(cat)

    ratings_all, _, _, _, _ = _load_movielens_arrays(args.eval_dir, cat)
    ratings_c, uids_c, ridx_c, rvals_c, days_c, n_c = _filter_cohort(ratings_all, COHORT_YEAR_PRIMARY)
    prof_c = batch_taste_profiles(uids_c, ridx_c, rvals_c, days_c, cat, genome=bank, context_index=ctx)
    motifs_c, collab_c = compute_contrast_only_batch(uids_c, ridx_c, rvals_c, days_c, cat, bank)
    pca_b12, cent_b12, labels_b12, X_mc_b12, fit_idx_b12 = _fit_arm(motifs_c, collab_c, seed=SEED)

    # People full-history ground truth & T
    people_axes = []
    X_ppl_b12 = []
    for p in people:
        tp = taste_profile(p.items, cat, genome=bank)
        people_axes.append(tp.axes)
        m_c, c_c = contrast_only_person_vectors(p.items, cat, bank)
        X_ppl_b12.append(
            _combine_motifs_collab(pca_b12.transform(m_c[None, :].astype(np.float64)), c_c[None, :].astype(np.float64))[0]
        )
    people_axes_arr = np.vstack(people_axes).astype(np.float32)
    X_ppl_b12_arr = np.vstack(X_ppl_b12)
    people_labels_b12 = np.argmax(X_ppl_b12_arr @ cent_b12.T, axis=1)

    res_p1b_b12 = _eval_people_and_coldstart_v1b(people, cat, bank, pca_b12, cent_b12, contrast_only=True)
    T_b12 = float(res_p1b_b12["T"])
    p_true_ppl = _softmax_membership(X_ppl_b12_arr, cent_b12, T_b12)

    # Fixed 2,000 recent ML test users (>= 2012, non-fit)
    in_fit_b12 = np.zeros(n_c, dtype=bool)
    in_fit_b12[fit_idx_b12] = True
    non_fit_b12 = np.where(~in_fit_b12)[0]
    rng_te = np.random.default_rng(SEED)
    ml_te_idx_c = rng_te.choice(non_fit_b12, size=min(ML_RECENT_TEST_N, len(non_fit_b12)), replace=False)
    ml_te_uids = prof_c.user_ids[ml_te_idx_c]
    ml_te_axes = prof_c.axes[ml_te_idx_c]
    ml_te_labels_b12 = labels_b12[ml_te_idx_c]
    p_true_ml = _softmax_membership(X_mc_b12[ml_te_idx_c], cent_b12, T_b12)
    ratings_ml_test = ratings_c.filter(pl.col("user_id").is_in(ml_te_uids.tolist()))

    # Simulate duels with winner/loser tracking
    print("Simulating duels for ML-2000 and People-111...", flush=True)
    ml_te_duel_u, ml_wins, ml_loses, ml_draws = _simulate_duels_batch_with_outcomes(ml_te_axes, cat, seed=SEED)
    ppl_duel_u, ppl_wins, ppl_loses, ppl_draws = _simulate_duels_batch_with_outcomes(people_axes_arr, cat, seed=SEED)

    # Sample 5 favorites (identical seeds to D-207)
    ml_favs = _sample_ml_favorites_tconsts(ratings_ml_test, ml_te_uids, seed=SEED + 1)
    ppl_favs = _sample_people_favorites_tconsts(people, cat, seed=SEED + 2)

    # Train LogisticRegression classifiers on 20,000 fit users (D-207 protocol)
    rng_tr = np.random.default_rng(SEED)
    train_idx = rng_tr.choice(fit_idx_b12, size=min(COLDSTART_TRAIN_N, len(fit_idx_b12)), replace=False)
    X_ax_tr = prof_c.axes[train_idx]
    y_tr = labels_b12[train_idx]

    fav_tr_pop = _sample_ml_favorites_feats(
        ratings_c, prof_c.user_ids[train_idx], cat, bank, ctx, pca_b12,
        mode="pop_mean_choice", all_equal_positive=True, seed=SEED,
    )
    clf_pop = LogisticRegression(max_iter=500, random_state=SEED).fit(np.hstack([X_ax_tr, fav_tr_pop]), y_tr)

    fav_tr_con = _sample_ml_favorites_feats(
        ratings_c, prof_c.user_ids[train_idx], cat, bank, ctx, pca_b12,
        mode="contrast_only", all_equal_positive=False, seed=SEED,
    )
    clf_con = LogisticRegression(max_iter=500, random_state=SEED).fit(np.hstack([X_ax_tr, fav_tr_con]), y_tr)

    arms_out = []
    for arm in ("A0", "A1", "A1b", "A2"):
        clf = clf_pop if arm == "A0" else clf_con
        f_ml, st_ml = _compute_arm_features(arm, ml_favs, ml_wins, ml_loses, cat, bank, pca_b12)
        f_ppl, st_ppl = _compute_arm_features(arm, ppl_favs, ppl_wins, ppl_loses, cat, bank, pca_b12)

        probs_ml_post = clf.predict_proba(np.hstack([ml_te_duel_u, f_ml]))
        probs_ppl_post = clf.predict_proba(np.hstack([ppl_duel_u, f_ppl]))
        probs_ml_hist = clf.predict_proba(np.hstack([ml_te_axes, f_ml]))
        probs_ppl_hist = clf.predict_proba(np.hstack([people_axes_arr, f_ppl]))

        res = {
            "arm": arm,
            "ml_recent_2000": {
                "post_duels": _evaluate_predictions(probs_ml_post, ml_te_labels_b12, p_true_ml),
                "history_axes": _evaluate_predictions(probs_ml_hist, ml_te_labels_b12, p_true_ml),
                "stats": st_ml,
            },
            "people_111": {
                "post_duels": _evaluate_predictions(probs_ppl_post, people_labels_b12, p_true_ppl),
                "history_axes": _evaluate_predictions(probs_ppl_hist, people_labels_b12, p_true_ppl),
                "stats": st_ppl,
            },
        }
        arms_out.append(res)
        print(f"[{arm}] ML post: {res['ml_recent_2000']['post_duels']} | PPL post: {res['people_111']['post_duels']}", flush=True)

    # Check adoption rule (D-208)
    a0_ppl = next(a["people_111"]["post_duels"] for a in arms_out if a["arm"] == "A0")
    qualifying = []
    for a in arms_out:
        ml_p = a["ml_recent_2000"]["post_duels"]
        ppl_p = a["people_111"]["post_duels"]
        passes = (
            ml_p["top1"] >= 0.47
            and ml_p["top3"] >= 0.80
            and ppl_p["kappa"] >= a0_ppl["kappa"]
            and ppl_p["top3"] >= a0_ppl["top3"]
        )
        a["passes_adoption_rule"] = passes
        if passes:
            qualifying.append(a["arm"])

    report = {
        "decision": "D-208 / D-209",
        "seed": SEED,
        "T_b12": round(T_b12, 5),
        "duel_summary": {
            "ml_mean_winners": round(float(np.mean([len(w) for w in ml_wins])), 2),
            "ml_mean_losers": round(float(np.mean([len(l) for l in ml_loses])), 2),
            "ml_mean_draws": round(float(np.mean(ml_draws)), 2),
            "ppl_mean_winners": round(float(np.mean([len(w) for w in ppl_wins])), 2),
            "ppl_mean_losers": round(float(np.mean([len(l) for l in ppl_loses])), 2),
            "ppl_mean_draws": round(float(np.mean(ppl_draws)), 2),
        },
        "arms": arms_out,
        "qualifying_arms": qualifying,
        "conclusion": qualifying[0] if qualifying else "v2.1 se entrega con top-3 marcado como estimado",
    }
    out_path = args.out_dir / "coldstart_negatives_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
