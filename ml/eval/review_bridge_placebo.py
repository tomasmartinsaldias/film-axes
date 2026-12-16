"""Placebo & sentiment-confounder check for D-161 review bridges on full RT corpus.

Reuses cached artifacts in `data/cache/rt_full/` (`rt_matched.parquet`,
`rt_matched_stats.json`, `minilm_agg.npz`, `minilm_critics.npz`) without
re-downloading or re-encoding, and caches `motor_scores.npz` for fast re-runs.

Usage:
    python -m ml.eval.review_bridge_placebo --data-dir data/artifacts --cache-dir data/cache/rt_full --out data/cache/rt_full/placebo_d161.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import HistoryItem
from ml.engine import review_words as rw
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.hybrid_scorer import MIN_VOTES, score
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.eval.review_bridge_full import (
    BRIDGE_WEIGHT,
    CURATED_CRITICS_MAP,
    MIN_CRITIC_FAVS,
    MIN_CRITIC_REVIEWS,
    MIN_CRITIC_STD,
    MIN_MOVIE_REVIEWS,
    N_FAVORITES,
    PANEL_SIZE,
    SEED,
    TOP_K_WORDS,
    _load_curated_panel,
    _prepare_tfidf_structures,
    _select_rt_panel,
    _unpack_critic_cache,
    _zip_critic,
    bootstrap_ci,
    build_contrastive_user_vector,
    combine_scores,
    loo_centered_movie_vectors,
    mean_percentile,
)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat, dtype=np.float32), where=norms > 1e-12).astype(
        np.float32
    )


def _rankdata_avg_ties(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy average-tie ranking (1-based)."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    xd = x.astype(np.float64) - float(np.mean(x))
    yd = y.astype(np.float64) - float(np.mean(y))
    denom = float(np.sqrt(np.sum(xd * xd) * np.sum(yd * yd)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(xd * yd) / denom)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return _pearson(_rankdata_avg_ties(np.asarray(x)), _rankdata_avg_ties(np.asarray(y)))


def _select_rt_metadata(
    rt_df: pl.DataFrame,
    cat: Catalog,
    exclude_norms: set[str],
) -> tuple[list[str], dict[str, list[str]], dict[str, list[tuple[str, float, str]]]]:
    """Deterministic RT panel selection matching `_select_rt_panel` without scoring."""
    votes = cat.df["num_votes"].to_numpy()
    tconsts_cat = cat.df["tconst"].to_list()
    recommendable_set = {t for t, v in zip(tconsts_cat, votes) if v >= MIN_VOTES}

    movie_totals: dict[str, int] = dict(rt_df.group_by("tconst").len().iter_rows())

    by_critic: dict[str, list[tuple[str, float, str]]] = {}
    for tc, c_norm, r5, rev in rt_df.select(
        ["tconst", "critic_name_norm", "rating_5", "review_content"]
    ).iter_rows():
        if c_norm in exclude_norms:
            continue
        by_critic.setdefault(c_norm, []).append((tc, float(r5), rev))

    eligible: list[str] = []
    eligible_favs: dict[str, list[str]] = {}
    for c_norm, items in by_critic.items():
        if len(items) < MIN_CRITIC_REVIEWS:
            continue
        ratings = np.array([x[1] for x in items], dtype=np.float64)
        if float(np.std(ratings)) < MIN_CRITIC_STD:
            continue
        fav_cands = sorted(
            {
                tc
                for tc, r5, _ in items
                if r5 == 5.0
                and tc in recommendable_set
                and (movie_totals.get(tc, 0) - 1) >= MIN_MOVIE_REVIEWS
            }
        )
        if len(fav_cands) >= MIN_CRITIC_FAVS:
            eligible.append(c_norm)
            eligible_favs[c_norm] = fav_cands

    eligible.sort()
    rng = random.Random(SEED)
    chosen = rng.sample(eligible, min(PANEL_SIZE, len(eligible)))
    favs_by_critic = {c_norm: rng.sample(eligible_favs[c_norm], N_FAVORITES) for c_norm in chosen}
    return chosen, favs_by_critic, by_critic


def _load_or_build_motor_cache(
    cat: Catalog,
    rt_df: pl.DataFrame,
    cache_dir: Path,
    critics_dir: Path,
    movie_cnt_global: np.ndarray,
) -> dict:
    """Load or compute motor scores, masks, and critic histories without exposing names."""
    curated_slugs = [
        p.name
        for p in sorted(critics_dir.iterdir())
        if p.is_dir() and p.name in CURATED_CRITICS_MAP
    ]
    exclude_norms = {CURATED_CRITICS_MAP[s] for s in curated_slugs}
    chosen_rt, favs_rt, by_critic_rt = _select_rt_metadata(rt_df, cat, exclude_norms)

    expected_ids = curated_slugs + [f"critic_{i:02d}" for i in range(len(chosen_rt))]
    expected_norms = [CURATED_CRITICS_MAP[s] for s in curated_slugs] + chosen_rt
    n_critics = len(expected_ids)
    n_cat = cat.df.height

    motor_cache_path = cache_dir / "motor_scores.npz"
    cache_valid = False
    if motor_cache_path.is_file():
        npz = np.load(motor_cache_path, allow_pickle=False)
        if (
            "__n_cat__" in npz
            and "__ids__" in npz
            and "__norms__" in npz
            and int(npz["__n_cat__"]) == n_cat
            and [str(x) for x in npz["__ids__"]] == expected_ids
            and [str(x) for x in npz["__norms__"]] == expected_norms
        ):
            cache_valid = True
        else:
            npz.close()

    if cache_valid:
        print(f"[placebo] Reusing cached motor scores from {motor_cache_path}")
        motor = npz["motor"]
        cand_mask = npz["cand_mask"]
        covered_mask = npz["covered_mask"]
        fav_rows_list = [npz[f"fav_rows_{i}"].tolist() for i in range(n_critics)]
        cov_fav_rows_list = [npz[f"covered_fav_rows_{i}"].tolist() for i in range(n_critics)]
        npz.close()

        panel_entries = []
        for slug in curated_slugs:
            pdir = critics_dir / slug
            hist, _, _ = parse_letterboxd_zip(_zip_critic(pdir), cat)
            with (pdir / "favorites.csv").open(encoding="utf-8") as f:
                fav_tconsts = [r["tconst"] for r in csv.DictReader(f)]
            panel_entries.append(
                {
                    "id": slug,
                    "critic_name_norm": CURATED_CRITICS_MAP[slug],
                    "hist": hist,
                    "fav_tconsts": fav_tconsts,
                    "is_curated": True,
                }
            )
        for idx, c_norm in enumerate(chosen_rt):
            fav_tconsts = favs_rt[c_norm]
            fav_set = set(fav_tconsts)
            hist = [
                HistoryItem(tconst=tc, rating=r5, watched_date=None, review=rev, liked=False)
                for tc, r5, rev in by_critic_rt[c_norm]
                if tc not in fav_set
            ]
            panel_entries.append(
                {
                    "id": f"critic_{idx:02d}",
                    "critic_name_norm": c_norm,
                    "hist": hist,
                    "fav_tconsts": fav_tconsts,
                    "is_curated": False,
                }
            )
        return {
            "entries": panel_entries,
            "motor": motor,
            "cand_mask": cand_mask,
            "covered_mask": covered_mask,
            "fav_rows": fav_rows_list,
            "covered_fav_rows": cov_fav_rows_list,
            "n_curated": len(curated_slugs),
        }

    print("[placebo] Building motor_scores.npz cache...")
    curated_panel = _load_curated_panel(cat, critics_dir)
    rt_panel = _select_rt_panel(rt_df, cat, exclude_norms)
    panel_entries = curated_panel + rt_panel

    tconst_to_row = {tc: idx for idx, tc in enumerate(cat.df["tconst"].to_list())}
    votes = cat.df["num_votes"].to_numpy()
    recommendable = votes >= MIN_VOTES

    critic_movie_counts: dict[str, Counter[int]] = {}
    for tc, c_norm in rt_df.select(["tconst", "critic_name_norm"]).iter_rows():
        r_idx = tconst_to_row.get(tc)
        if r_idx is not None:
            critic_movie_counts.setdefault(c_norm, Counter())[r_idx] += 1

    motor = np.zeros((n_critics, n_cat), dtype=np.float64)
    cand_mask = np.zeros((n_critics, n_cat), dtype=bool)
    covered_mask = np.zeros((n_critics, n_cat), dtype=bool)
    fav_rows_list: list[list[int]] = []
    cov_fav_rows_list: list[list[int]] = []

    save_dict: dict[str, np.ndarray] = {
        "__n_cat__": np.array(n_cat, dtype=np.int64),
        "__ids__": np.array(expected_ids),
        "__norms__": np.array(expected_norms),
    }

    for i, entry in enumerate(panel_entries):
        if i % 5 == 0:
            print(f"[placebo] Scoring motor {i}/{n_critics}...")
        motor[i] = score(entry["user"], cat)

        watched_rows = {tconst_to_row[h.tconst] for h in entry["hist"] if h.tconst in tconst_to_row}
        cm = recommendable.copy()
        for r in watched_rows:
            cm[r] = False
        cand_mask[i] = cm

        c_counts = critic_movie_counts.get(entry["critic_name_norm"], Counter())
        loo_cnt = movie_cnt_global.copy()
        for r_idx, c in c_counts.items():
            loo_cnt[r_idx] -= c
        cov_m = cm & (loo_cnt >= MIN_MOVIE_REVIEWS)
        covered_mask[i] = cov_m

        f_rows = [tconst_to_row[tc] for tc in entry["fav_tconsts"] if tc in tconst_to_row]
        f_rows = [r for r in f_rows if cm[r]]
        cf_rows = [r for r in f_rows if cov_m[r]]
        fav_rows_list.append(f_rows)
        cov_fav_rows_list.append(cf_rows)
        save_dict[f"fav_rows_{i}"] = np.array(f_rows, dtype=np.int32)
        save_dict[f"covered_fav_rows_{i}"] = np.array(cf_rows, dtype=np.int32)

    save_dict["motor"] = motor
    save_dict["cand_mask"] = cand_mask
    save_dict["covered_mask"] = covered_mask
    np.savez_compressed(motor_cache_path, **save_dict)
    print(f"[placebo] Saved {motor_cache_path}")

    return {
        "entries": panel_entries,
        "motor": motor,
        "cand_mask": cand_mask,
        "covered_mask": covered_mask,
        "fav_rows": fav_rows_list,
        "covered_fav_rows": cov_fav_rows_list,
        "n_curated": len(curated_slugs),
    }


def _evaluate_arm(
    motor_mat: np.ndarray,
    bridge_mat: np.ndarray,
    covered_mask: np.ndarray,
    cov_fav_rows: list[list[int]],
    ids: list[str],
    w: float = BRIDGE_WEIGHT,
    base_mat: np.ndarray | None = None,
) -> dict:
    """Evaluate a bridge arm over covered_mask at weight w."""
    n_critics = len(ids)
    per_critic: list[dict] = []
    deltas_vs_base: list[float] = []
    deltas_vs_motor: list[float] = []
    pct_base_list: list[float] = []
    pct_comb_list: list[float] = []
    bridge_means: list[float] = []

    for i in range(n_critics):
        mask = covered_mask[i]
        f_rows = cov_fav_rows[i]
        base = motor_mat[i] if base_mat is None else base_mat[i]
        comb = combine_scores(base, bridge_mat[i], mask, w)
        pct_motor = mean_percentile(motor_mat[i], mask, f_rows)
        pct_base = pct_motor if base_mat is None else mean_percentile(base, mask, f_rows)
        pct_comb = mean_percentile(comb, mask, f_rows)
        delta_base = pct_comb - pct_base
        delta_motor = pct_comb - pct_motor
        pct_bridge_only = mean_percentile(bridge_mat[i], mask, f_rows)

        deltas_vs_base.append(delta_base)
        deltas_vs_motor.append(delta_motor)
        pct_base_list.append(pct_base)
        pct_comb_list.append(pct_comb)
        bridge_means.append(pct_bridge_only)
        per_critic.append(
            {
                "id": ids[i],
                "delta_covered": round(delta_base, 6),
                "delta_vs_motor": round(delta_motor, 6),
                "pct_base": round(pct_base, 6),
                "pct_combined": round(pct_comb, 6),
                "mean_bridge_only": round(pct_bridge_only, 6),
            }
        )

    ci_lo, ci_hi = bootstrap_ci(deltas_vs_base, n_boot=10_000, seed=42)
    out = {
        "n_critics": n_critics,
        "mean_delta_covered": round(float(np.mean(deltas_vs_base)), 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "n_improved": int(sum(1 for d in deltas_vs_base if d > 0)),
        "mean_bridge_only": round(float(np.mean(bridge_means)), 6),
        "mean_pct_motor_covered": round(float(np.mean(pct_base_list)), 6),
        "mean_pct_combined_covered": round(float(np.mean(pct_comb_list)), 6),
        "per_critic": per_critic,
    }
    if base_mat is not None:
        ci_m_lo, ci_m_hi = bootstrap_ci(deltas_vs_motor, n_boot=10_000, seed=42)
        out["mean_delta_vs_motor"] = round(float(np.mean(deltas_vs_motor)), 6)
        out["ci95_vs_motor"] = [round(ci_m_lo, 6), round(ci_m_hi, 6)]
        out["n_improved_vs_motor"] = int(sum(1 for d in deltas_vs_motor if d > 0))
    return out


def _paired_contrast(deltas_a: list[float], deltas_b: list[float]) -> dict:
    diff = [a - b for a, b in zip(deltas_a, deltas_b)]
    ci_lo, ci_hi = bootstrap_ci(diff, n_boot=10_000, seed=42)
    return {
        "n_critics": len(diff),
        "mean_diff": round(float(np.mean(diff)), 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "n_positive": int(sum(1 for d in diff if d > 0)),
    }


def run_placebo(
    data_dir: Path,
    cache_dir: Path,
    critics_dir: Path,
    out_path: Path,
) -> dict:
    os.environ["DATA_DIR"] = str(data_dir)
    required_files = [
        "rt_matched.parquet",
        "rt_matched_stats.json",
        "minilm_agg.npz",
        "minilm_critics.npz",
    ]
    for fname in required_files:
        fpath = cache_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required cache file: {fpath}")

    cat = load_catalog(data_dir)
    n_cat = cat.df.height
    rt_df = pl.read_parquet(cache_dir / "rt_matched.parquet")
    agg_data = np.load(cache_dir / "minilm_agg.npz")
    sum_emb = agg_data["sum_emb"]
    cnt = agg_data["cnt"]
    agg_data.close()

    crit_data = np.load(cache_dir / "minilm_critics.npz", allow_pickle=False)

    motor_bundle = _load_or_build_motor_cache(cat, rt_df, cache_dir, critics_dir, cnt)
    entries = motor_bundle["entries"]
    motor = motor_bundle["motor"]
    covered_mask = motor_bundle["covered_mask"]
    cov_fav_rows = motor_bundle["covered_fav_rows"]
    n_cur = motor_bundle["n_curated"]
    n_total = len(entries)

    target_norms = {e["critic_name_norm"] for e in entries}
    target_reviews = _unpack_critic_cache(crit_data, target_norms)
    curated_embs: dict[str, np.ndarray] = {}
    for e in entries[:n_cur]:
        key = f"curated__{e['id']}"
        if key not in crit_data:
            crit_data.close()
            raise ValueError(f"Missing curated embedding key '{key}' in minilm_critics.npz")
        curated_embs[e["id"]] = crit_data[key]
    crit_data.close()

    for e in entries[n_cur:]:
        if e["critic_name_norm"] not in target_reviews:
            raise ValueError(
                f"Missing RT critic embeddings for {e['id']} in minilm_critics.npz"
            )

    # Global and per-critic rating sums for LOO Tomatometer
    tconst_to_row = {tc: idx for idx, tc in enumerate(cat.df["tconst"].to_list())}
    global_rating_sum = np.zeros(n_cat, dtype=np.float64)
    critic_rating_sum: dict[str, dict[int, float]] = {}
    critic_movie_cnt: dict[str, dict[int, int]] = {}
    for tc, c_norm, r5 in rt_df.select(["tconst", "critic_name_norm", "rating_5"]).iter_rows():
        ri = tconst_to_row.get(tc)
        if ri is None:
            continue
        val = float(r5)
        global_rating_sum[ri] += val
        if c_norm in target_norms:
            d_sum = critic_rating_sum.setdefault(c_norm, {})
            d_sum[ri] = d_sum.get(ri, 0.0) + val
            d_cnt = critic_movie_cnt.setdefault(c_norm, {})
            d_cnt[ri] = d_cnt.get(ri, 0) + 1

    # Precompute LOO movie vectors, user vectors, and LOO Tomatometer
    v_movie_loo_list: list[np.ndarray] = []
    v_user_list: list[np.ndarray] = []
    b_rt_mean = np.zeros((n_total, n_cat), dtype=np.float64)
    critic_consensus_r: list[float] = []

    for i, entry in enumerate(entries):
        t_norm = entry["critic_name_norm"]
        tr = target_reviews.get(t_norm)
        c_row_idx = tr["row_idx"] if tr is not None else np.empty(0, dtype=np.int32)
        c_embs_rt = tr["emb"] if tr is not None else np.empty((0, sum_emb.shape[1]), dtype=np.float32)

        v_m_loo, mu_movies = loo_centered_movie_vectors(
            sum_emb, cnt, c_row_idx, c_embs_rt, covered_mask[i]
        )
        v_movie_loo_list.append(v_m_loo)

        hist: list[HistoryItem] = entry["hist"]
        loved_full = rw._loved_mask(hist)
        review_flags = [bool(h.review and h.review.strip()) for h in hist]
        loved_for_revs = [lv for lv, has_rev in zip(loved_full, review_flags) if has_rev]

        if entry["is_curated"]:
            user_embs = curated_embs[entry["id"]]
        else:
            fav_set = set(entry["fav_tconsts"])
            emb_by_tc = {str(tc): emb for tc, emb in zip(tr["tconst"], tr["emb"])}
            matched_embs = [
                emb_by_tc[h.tconst]
                for h, has_rev in zip(hist, review_flags)
                if has_rev and h.tconst not in fav_set and h.tconst in emb_by_tc
            ]
            loved_for_revs = [
                lv
                for h, lv, has_rev in zip(hist, loved_full, review_flags)
                if has_rev and h.tconst not in fav_set and h.tconst in emb_by_tc
            ]
            user_embs = np.vstack(matched_embs).astype(np.float32)

        v_u = build_contrastive_user_vector(user_embs, loved_for_revs, mu_movies)
        if v_u is None:
            v_u = np.zeros(sum_emb.shape[1], dtype=np.float32)
        v_user_list.append(v_u)

        # LOO Tomatometer over covered_mask
        cov_idx = np.flatnonzero(covered_mask[i])
        c_rsum = critic_rating_sum.get(t_norm, {})
        c_rcnt = critic_movie_cnt.get(t_norm, {})
        if len(cov_idx) > 0:
            sub_sum = np.array([c_rsum.get(int(r), 0.0) for r in cov_idx], dtype=np.float64)
            sub_cnt = np.array([c_rcnt.get(int(r), 0) for r in cov_idx], dtype=np.int64)
            loo_c = np.maximum(cnt[cov_idx] - sub_cnt, 1)
            b_rt_mean[i, cov_idx] = (global_rating_sum[cov_idx] - sub_sum) / loo_c

        # Critic consensus agreement on RT-rated movies with loo_cnt >= 5
        if not entry["is_curated"]:
            c_rows = np.array(list(c_rsum.keys()), dtype=np.int64)
            c_vals = np.array([c_rsum[int(r)] / c_rcnt[int(r)] for r in c_rows], dtype=np.float64)
            loo_c_all = cnt[c_rows] - np.array([c_rcnt[int(r)] for r in c_rows], dtype=np.int64)
            valid = loo_c_all >= MIN_MOVIE_REVIEWS
            if int(valid.sum()) >= 2:
                rt_loo_vals = (
                    global_rating_sum[c_rows[valid]]
                    - np.array([c_rsum[int(r)] for r in c_rows[valid]], dtype=np.float64)
                ) / loo_c_all[valid]
                critic_consensus_r.append(_pearson(c_vals[valid], rt_loo_vals))
            else:
                critic_consensus_r.append(float("nan"))

    # u_generic (strictly LOO)
    rt_v_users = np.stack(v_user_list[n_cur:], axis=0)  # (30, dim)
    u_generic_rt_all = _normalize(rt_v_users.mean(axis=0))
    u_generic_list: list[np.ndarray] = []
    for i in range(n_cur):
        u_generic_list.append(u_generic_rt_all)
    for j in range(n_total - n_cur):
        others = np.delete(rt_v_users, j, axis=0)
        u_generic_list.append(_normalize(others.mean(axis=0)))

    # Within-panel u_generic for curated_4
    cur_v_users = np.stack(v_user_list[:n_cur], axis=0)
    u_generic_cur_within = [
        _normalize(np.delete(cur_v_users, i, axis=0).mean(axis=0)) for i in range(n_cur)
    ]

    # Build MiniLM bridge matrices
    n_rt = n_total - n_cur
    b_minilm_own = np.zeros((n_total, n_cat), dtype=np.float64)
    b_minilm_generic = np.zeros((n_total, n_cat), dtype=np.float64)
    b_minilm_shuffled = np.zeros((n_total, n_cat), dtype=np.float64)
    b_minilm_perp = np.zeros((n_total, n_cat), dtype=np.float64)
    b_minilm_perp_shuf = np.zeros((n_total, n_cat), dtype=np.float64)
    b_cur_generic_within = np.zeros((n_cur, n_cat), dtype=np.float64)
    b_cur_perp_within = np.zeros((n_cur, n_cat), dtype=np.float64)

    for i in range(n_total):
        cov_idx = np.flatnonzero(covered_mask[i])
        if len(cov_idx) == 0:
            continue
        v_m = v_movie_loo_list[i]
        v_u = v_user_list[i]
        u_g = u_generic_list[i]
        if i < n_cur:
            shuf_idx = (i + 1) % n_cur
        else:
            shuf_idx = n_cur + ((i - n_cur + 1) % n_rt)
        v_s = v_user_list[shuf_idx]

        b_minilm_own[i, cov_idx] = (v_m @ v_u).astype(np.float64)
        b_minilm_generic[i, cov_idx] = (v_m @ u_g).astype(np.float64)
        b_minilm_shuffled[i, cov_idx] = (v_m @ v_s).astype(np.float64)

        v_m_perp = _normalize_rows(v_m - np.outer(v_m @ u_g, u_g))
        v_u_perp = _normalize(v_u - float(v_u @ u_g) * u_g)
        v_s_perp = _normalize(v_s - float(v_s @ u_g) * u_g)
        b_minilm_perp[i, cov_idx] = (v_m_perp @ v_u_perp).astype(np.float64)
        b_minilm_perp_shuf[i, cov_idx] = (v_m_perp @ v_s_perp).astype(np.float64)

        if i < n_cur:
            u_w = u_generic_cur_within[i]
            b_cur_generic_within[i, cov_idx] = (v_m @ u_w).astype(np.float64)
            v_m_pw = _normalize_rows(v_m - np.outer(v_m @ u_w, u_w))
            v_u_pw = _normalize(v_u - float(v_u @ u_w) * u_w)
            b_cur_perp_within[i, cov_idx] = (v_m_pw @ v_u_pw).astype(np.float64)

    # TF-IDF own & shuffled (fit DictVectorizer + TfidfTransformer ONCE per critic)
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfTransformer

    global_df, critic_df, global_movie_tf, critic_movie_tf = _prepare_tfidf_structures(
        rt_df, cat, target_norms
    )
    query_tokens: list[dict[str, float]] = []
    for entry in entries:
        t_norm = entry["critic_name_norm"]
        c_df = critic_df.get(t_norm)
        loo_df = global_df - c_df if c_df else global_df
        bg_loo = rw.ReviewBackground(sources={"rt_loo": {"lang": {"en": loo_df}}})
        words = rw.distinctive_words(entry["hist"], bg_loo, k=TOP_K_WORDS)
        q_folded: dict[str, float] = {}
        for w in words:
            fw = rw.fold(w, "en")
            if fw:
                q_folded[fw] = 1.0
        query_tokens.append(q_folded)

    b_tfidf_own = np.zeros((n_total, n_cat), dtype=np.float64)
    b_tfidf_shuffled = np.zeros((n_total, n_cat), dtype=np.float64)

    for i, entry in enumerate(entries):
        cov_idx = np.flatnonzero(covered_mask[i])
        if len(cov_idx) == 0:
            continue
        t_norm = entry["critic_name_norm"]
        c_toks = critic_movie_tf.get(t_norm, {})
        movie_dicts = [
            dict(global_movie_tf.get(int(r), Counter()) - c_toks.get(int(r), Counter()))
            for r in cov_idx
        ]

        vec = DictVectorizer(dtype=np.float64, sparse=True)
        X_counts = vec.fit_transform(movie_dicts)
        df_arr = np.asarray((X_counts > 0).sum(axis=0)).ravel()
        keep = df_arr >= 2
        if not keep.any():
            continue
        X_counts = X_counts[:, keep]
        tfidf = TfidfTransformer(sublinear_tf=True, norm="l2")
        X_tfidf = tfidf.fit_transform(X_counts)

        def _score_q(q_dict: dict[str, float]) -> np.ndarray:
            if not q_dict:
                return np.zeros(len(cov_idx), dtype=np.float64)
            q_counts = vec.transform([q_dict])[:, keep]
            q_vec = tfidf.transform(q_counts)
            return np.asarray((X_tfidf @ q_vec.T).toarray()).ravel()

        shuf_idx = (i + 1) % n_cur if i < n_cur else n_cur + ((i - n_cur + 1) % n_rt)
        b_tfidf_own[i, cov_idx] = _score_q(query_tokens[i])
        b_tfidf_shuffled[i, cov_idx] = _score_q(query_tokens[shuf_idx])

    # Sequential base: motor + 0.10 * z(rt_mean_rating)
    base_rt = np.zeros((n_total, n_cat), dtype=np.float64)
    for i in range(n_total):
        base_rt[i] = combine_scores(motor[i], b_rt_mean[i], covered_mask[i], BRIDGE_WEIGHT)

    def _eval_panel(sl: slice, panel_ids: list[str]) -> dict:
        m_sub = motor[sl]
        c_sub = covered_mask[sl]
        f_sub = cov_fav_rows[sl]
        brt_sub = base_rt[sl]

        arms = {
            "minilm_own": _evaluate_arm(m_sub, b_minilm_own[sl], c_sub, f_sub, panel_ids),
            "minilm_generic": _evaluate_arm(m_sub, b_minilm_generic[sl], c_sub, f_sub, panel_ids),
            "minilm_shuffled": _evaluate_arm(m_sub, b_minilm_shuffled[sl], c_sub, f_sub, panel_ids),
            "rt_mean_rating": _evaluate_arm(m_sub, b_rt_mean[sl], c_sub, f_sub, panel_ids),
            "minilm_perp": _evaluate_arm(m_sub, b_minilm_perp[sl], c_sub, f_sub, panel_ids),
            "minilm_perp_shuffled": _evaluate_arm(m_sub, b_minilm_perp_shuf[sl], c_sub, f_sub, panel_ids),
            "motor_plus_rt_then_perp": _evaluate_arm(
                m_sub, b_minilm_perp[sl], c_sub, f_sub, panel_ids, base_mat=brt_sub
            ),
            "motor_plus_rt_then_own": _evaluate_arm(
                m_sub, b_minilm_own[sl], c_sub, f_sub, panel_ids, base_mat=brt_sub
            ),
            "tfidf_own": _evaluate_arm(m_sub, b_tfidf_own[sl], c_sub, f_sub, panel_ids),
            "tfidf_shuffled": _evaluate_arm(m_sub, b_tfidf_shuffled[sl], c_sub, f_sub, panel_ids),
        }

        def _d(arm_name: str) -> list[float]:
            return [r["delta_covered"] for r in arms[arm_name]["per_critic"]]

        contrasts = {
            "minilm_own_minus_generic": _paired_contrast(_d("minilm_own"), _d("minilm_generic")),
            "minilm_own_minus_shuffled": _paired_contrast(_d("minilm_own"), _d("minilm_shuffled")),
            "minilm_own_minus_rt_mean": _paired_contrast(_d("minilm_own"), _d("rt_mean_rating")),
            "minilm_perp_minus_perp_shuffled": _paired_contrast(
                _d("minilm_perp"), _d("minilm_perp_shuffled")
            ),
            "motor_plus_rt_then_perp_minus_motor_plus_rt": _paired_contrast(
                _d("motor_plus_rt_then_perp"), [0.0] * len(panel_ids)
            ),
            "motor_plus_rt_then_own_minus_motor_plus_rt": _paired_contrast(
                _d("motor_plus_rt_then_own"), [0.0] * len(panel_ids)
            ),
            "tfidf_own_minus_shuffled": _paired_contrast(_d("tfidf_own"), _d("tfidf_shuffled")),
        }
        return {"arms": arms, "contrasts": contrasts}

    cur_ids = [e["id"] for e in entries[:n_cur]]
    rt_ids = [e["id"] for e in entries[n_cur:]]

    curated_res = _eval_panel(slice(0, n_cur), cur_ids)
    curated_res["arms"]["minilm_generic_within_panel"] = _evaluate_arm(
        motor[:n_cur], b_cur_generic_within, covered_mask[:n_cur], cov_fav_rows[:n_cur], cur_ids
    )
    curated_res["arms"]["minilm_perp_within_panel"] = _evaluate_arm(
        motor[:n_cur], b_cur_perp_within, covered_mask[:n_cur], cov_fav_rows[:n_cur], cur_ids
    )
    rt_res = _eval_panel(slice(n_cur, n_total), rt_ids)

    # Mandatory regression assertions
    assert abs(rt_res["arms"]["minilm_own"]["mean_delta_covered"] - 0.006833) < 1e-5
    assert abs(rt_res["arms"]["tfidf_own"]["mean_delta_covered"] - 0.004000) < 1e-5
    assert abs(curated_res["arms"]["minilm_own"]["mean_delta_covered"] - 0.005951) < 1e-5
    assert abs(curated_res["arms"]["tfidf_own"]["mean_delta_covered"] - 0.006286) < 1e-5

    # Diagnostics (Item 8)
    cos_cur_vs_rt_all = {
        cur_ids[i]: round(float(v_user_list[i] @ u_generic_rt_all), 6) for i in range(n_cur)
    }
    cos_cur_within_vs_rt_all = {
        cur_ids[i]: round(float(u_generic_cur_within[i] @ u_generic_rt_all), 6)
        for i in range(n_cur)
    }
    cos_rt_vs_generic = np.array(
        [float(v_user_list[n_cur + j] @ u_generic_list[n_cur + j]) for j in range(n_rt)],
        dtype=np.float64,
    )
    pairwise_mat = rt_v_users @ rt_v_users.T
    tri_idx = np.triu_indices(n_rt, k=1)
    mean_pairwise_cos = float(np.mean(pairwise_mat[tri_idx]))

    rt_d_own = np.array([r["delta_covered"] for r in rt_res["arms"]["minilm_own"]["per_critic"]])
    rt_d_perp = np.array([r["delta_covered"] for r in rt_res["arms"]["minilm_perp"]["per_critic"]])
    rt_d_mean = np.array([r["delta_covered"] for r in rt_res["arms"]["rt_mean_rating"]["per_critic"]])
    cons_arr = np.array(critic_consensus_r, dtype=np.float64)

    imdb_z = cat.df["imdb_z"].to_numpy().astype(np.float64)
    signal_mats = {
        "minilm_own": b_minilm_own,
        "minilm_generic": b_minilm_generic,
        "minilm_shuffled": b_minilm_shuffled,
        "minilm_perp": b_minilm_perp,
        "tfidf_own": b_tfidf_own,
        "tfidf_shuffled": b_tfidf_shuffled,
        "rt_mean_rating": b_rt_mean,
        "motor": motor,
    }

    def _signal_corrs(sl: slice) -> dict:
        out_c: dict[str, dict] = {}
        for name, mat in signal_mats.items():
            r_rt, rho_rt, r_im, rho_im, r_mot = [], [], [], [], []
            for i in range(*sl.indices(n_total)):
                m = covered_mask[i]
                if int(m.sum()) < 2:
                    continue
                s = mat[i, m]
                rt_m = b_rt_mean[i, m]
                im_m = imdb_z[m]
                mot_m = motor[i, m]
                r_rt.append(_pearson(s, rt_m))
                rho_rt.append(_spearman(s, rt_m))
                r_im.append(_pearson(s, im_m))
                rho_im.append(_spearman(s, im_m))
                r_mot.append(_pearson(s, mot_m))
            out_c[name] = {
                "mean_pearson_rt_mean": round(float(np.nanmean(r_rt)), 6),
                "mean_spearman_rt_mean": round(float(np.nanmean(rho_rt)), 6),
                "mean_pearson_imdb_z": round(float(np.nanmean(r_im)), 6),
                "mean_spearman_imdb_z": round(float(np.nanmean(rho_im)), 6),
                "mean_pearson_motor": round(float(np.nanmean(r_mot)), 6),
            }
        return out_c

    diagnostics = {
        "alignment": {
            "rt_panel_30_cos_v_user_u_generic": {
                "mean": round(float(np.mean(cos_rt_vs_generic)), 6),
                "median": round(float(np.median(cos_rt_vs_generic)), 6),
                "std": round(float(np.std(cos_rt_vs_generic)), 6),
                "min": round(float(np.min(cos_rt_vs_generic)), 6),
                "max": round(float(np.max(cos_rt_vs_generic)), 6),
            },
            "rt_panel_30_mean_pairwise_cos_v_user": round(mean_pairwise_cos, 6),
            "curated_4_cos_v_user_u_generic_rt_all": cos_cur_vs_rt_all,
            "curated_4_cos_u_generic_within_vs_rt_all": cos_cur_within_vs_rt_all,
        },
        "rt_panel_30_critic_level_correlations": {
            "cos_generic_vs_delta_minilm_own": {
                "pearson_r": round(_pearson(cos_rt_vs_generic, rt_d_own), 6),
                "spearman_rho": round(_spearman(cos_rt_vs_generic, rt_d_own), 6),
            },
            "cos_generic_vs_delta_minilm_perp": {
                "pearson_r": round(_pearson(cos_rt_vs_generic, rt_d_perp), 6),
                "spearman_rho": round(_spearman(cos_rt_vs_generic, rt_d_perp), 6),
            },
            "consensus_agreement_vs_delta_minilm_own": {
                "pearson_r": round(_pearson(cons_arr, rt_d_own), 6),
                "spearman_rho": round(_spearman(cons_arr, rt_d_own), 6),
            },
            "consensus_agreement_vs_delta_rt_mean": {
                "pearson_r": round(_pearson(cons_arr, rt_d_mean), 6),
                "spearman_rho": round(_spearman(cons_arr, rt_d_mean), 6),
            },
            "consensus_agreement_vs_delta_minilm_perp": {
                "pearson_r": round(_pearson(cons_arr, rt_d_perp), 6),
                "spearman_rho": round(_spearman(cons_arr, rt_d_perp), 6),
            },
        },
        "signal_correlations": {
            "rt_panel_30": _signal_corrs(slice(n_cur, n_total)),
            "curated_4": _signal_corrs(slice(0, n_cur)),
        },
    }

    report = {
        "bridge_weight": BRIDGE_WEIGHT,
        "rt_panel_30": rt_res,
        "curated_4": curated_res,
        "diagnostics": diagnostics,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[placebo] Report written to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="D-161 placebo & sentiment confounder check")
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/rt_full"))
    parser.add_argument("--critics-dir", type=Path, default=Path("data/curated/critics_profiles"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/cache/rt_full/placebo_d161.json")
    )
    args = parser.parse_args()
    run_placebo(args.data_dir, args.cache_dir, args.critics_dir, args.out)


if __name__ == "__main__":
    main()
