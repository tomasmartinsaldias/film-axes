"""Diagnostic probe for #125: 2023+ films in `optimal` and scale of axis vs SVD terms in top-50."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from contracts.schemas import Filters, UserVector
from ml.engine import cold_start_bayes as bayes
from ml.engine import hybrid_scorer as hs
from ml.engine import reranker_explainer as re
from ml.engine.catalog import Catalog, load_catalog
from ml.eval.stratified import _U
from ml.eval.themes import celebrities


def _dist(arr: np.ndarray) -> dict[str, float | int]:
    if not len(arr):
        return {"n": 0, "mean": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0}
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def _coldstart_profiles(cat: Catalog, n_profiles: int = 20, seed: int = 42) -> list[UserVector]:
    """Generate deterministic simulated cold-start UserVectors via Bayesian duels."""
    pairs = {p: (a, b) for p, a, b in cat.bank.select("pair_id", "tconst_a", "tconst_b").iter_rows()}
    pos = {p: i for i, p in enumerate(pairs)}
    rng = np.random.default_rng(seed)
    profiles: list[UserVector] = []
    for n in range(n_profiles):
        truth = rng.normal(0.0, 0.5, size=7)
        truth = np.clip(truth, -1.0, 1.0)
        noise = np.random.default_rng([seed, n]).normal(0.0, bayes.NOISE_STD, len(pairs))
        state = bayes.cold_start_init(cat)
        for _ in range(bayes.MAX_DUELS):
            pid = bayes.cold_start_next(state, cat)
            if pid is None:
                break
            a, b = pairs[pid]
            d = (cat.M[cat.idx[a]] - cat.M[cat.idx[b]]).astype(np.float64)
            pref = float(d @ truth + noise[pos[pid]])
            choice = "a" if pref > bayes.DRAW_MARGIN else "b" if pref < -bayes.DRAW_MARGIN else "both"
            state = bayes.cold_start_update(state, pid, choice, [], cat)
        profiles.append(bayes.cold_start_result(state))
    return profiles


def _measure_cohort(cat: Catalog, users: list[UserVector]) -> dict:
    years = cat.df["year"].to_numpy()
    has_ml = cat.df["movie_id"].is_not_null().to_numpy()
    rec = re._recommendable(cat)
    opt_eligible = has_ml | (years >= re.NEW_RELEASES_MIN_YEAR)

    pct_opt_2023 = []
    pct_cand_2023 = []
    pct_opt_noml = []
    top50_ml_count = []
    top50_noml_count = []

    ax_ml, svd_ml, tot_ml, raw_ax_ml, raw_svd_ml = [], [], [], [], []
    ax_noml, svd_noml, tot_noml, raw_ax_noml, raw_svd_noml = [], [], [], [], []

    for u in users:
        mask = re._mask(u, cat, Filters())
        cand = mask & rec & opt_eligible
        cand_rows = np.flatnonzero(cand)
        pct_cand_2023.append(float((years[cand_rows] >= re.NEW_RELEASES_MIN_YEAR).mean()) if len(cand_rows) else 0.0)

        lanes = re.rank_candidates(u, cat, k=10)
        opt_rows = [cat.idx[c.film.tconst] for c in lanes.optimal]
        pct_opt_2023.append(float(np.mean([years[r] >= re.NEW_RELEASES_MIN_YEAR for r in opt_rows])) if opt_rows else 0.0)
        pct_opt_noml.append(float(np.mean([not has_ml[r] for r in opt_rows])) if opt_rows else 0.0)

        w = hs.user_weights(u)
        aff = hs.axis_affinity(u, cat)
        sig = hs.collaborative(u, cat)
        ax_w, col_w = hs.effective_weights(cat, sig, w)
        scores = hs.score(u, cat, mask=cand, weights=w, affinity=aff, signal=sig)

        top50 = np.argsort(-scores, kind="stable")[:50]
        top50 = top50[np.isfinite(scores[top50])]

        is_ml = has_ml[top50]
        top50_ml_count.append(int(is_ml.sum()))
        top50_noml_count.append(int((~is_ml).sum()))

        ax_term = ax_w[top50] * aff[top50]
        svd_term = (col_w[top50] * sig[top50]) if sig is not None else np.zeros(len(top50), dtype=np.float64)
        tot_term = scores[top50]
        raw_sig = sig[top50] if sig is not None else np.zeros(len(top50), dtype=np.float64)

        if is_ml.any():
            ax_ml.append(ax_term[is_ml])
            svd_ml.append(svd_term[is_ml])
            tot_ml.append(tot_term[is_ml])
            raw_ax_ml.append(aff[top50][is_ml])
            raw_svd_ml.append(raw_sig[is_ml])
        if (~is_ml).any():
            ax_noml.append(ax_term[~is_ml])
            svd_noml.append(svd_term[~is_ml])
            tot_noml.append(tot_term[~is_ml])
            raw_ax_noml.append(aff[top50][~is_ml])
            raw_svd_noml.append(raw_sig[~is_ml])

    cat_array = lambda chunks: np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    return {
        "n_users": len(users),
        "optimal_pct_2023plus": round(float(np.mean(pct_opt_2023)) * 100, 2),
        "candidates_pct_2023plus": round(float(np.mean(pct_cand_2023)) * 100, 2),
        "optimal_pct_no_movie_id": round(float(np.mean(pct_opt_noml)) * 100, 2),
        "top50_mean_count_with_ml": round(float(np.mean(top50_ml_count)), 2),
        "top50_mean_count_no_ml": round(float(np.mean(top50_noml_count)), 2),
        "top50_with_movie_id": {
            "axis_weight_x_affinity": _dist(cat_array(ax_ml)),
            "collab_weight_x_signal": _dist(cat_array(svd_ml)),
            "total_score": _dist(cat_array(tot_ml)),
            "raw_affinity": _dist(cat_array(raw_ax_ml)),
            "raw_signal": _dist(cat_array(raw_svd_ml)),
        },
        "top50_without_movie_id": {
            "axis_weight_x_affinity": _dist(cat_array(ax_noml)),
            "collab_weight_x_signal": _dist(cat_array(svd_noml)),
            "total_score": _dist(cat_array(tot_noml)),
            "raw_affinity": _dist(cat_array(raw_ax_noml)),
            "raw_signal": _dist(cat_array(raw_svd_noml)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(r"C:\dev\austral\film-axes\data\artifacts"))
    ap.add_argument("--out", type=Path, default=Path(r"C:\dev\austral\film-axes\data\artifacts\probes\optimal_releases_diag.json"))
    args = ap.parse_args()

    parquet_path = args.data_dir / "catalog_7axes.parquet"
    mtime = datetime.fromtimestamp(parquet_path.stat().st_mtime).isoformat(timespec="seconds")

    cat = load_catalog(args.data_dir)
    years = cat.df["year"].to_numpy()
    votes = cat.df["num_votes"].to_numpy()
    base_celeb = (votes >= hs.MIN_VOTES) | ((years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES))
    celebs = celebrities(cat, base_celeb)
    celeb_users = [_U(p, cat).vector for p in celebs]
    cold_users = _coldstart_profiles(cat, n_profiles=20, seed=42)

    out = {
        "data_dir": str(args.data_dir),
        "catalog_7axes_mtime": mtime,
        "celebrities": _measure_cohort(cat, celeb_users),
        "coldstart_20": _measure_cohort(cat, cold_users),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
