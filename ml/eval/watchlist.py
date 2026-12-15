"""Watchlist and loved-films controls on local Letterboxd exports (issue #63, step 3 / step 3').

    python -m ml.eval.watchlist --data-dir <artifacts> --exports-dir <letterboxd>

Builds each user's profile without their watchlist, ranks unseen recommendable films with `harness.top_k`, and
counts watchlist hits in the top 12 and top 100 (plus long-tail hits and median IMDb votes). Also checks how many
films rated >= 4.5 get delta <= 0, delta <= 0.5, or miss anchors under current anchors vs AN-suma.
Writes only anonymized aggregates (`export_1`, `export_2`...) to reports/watchlist.json; no usernames or titles ever
leave local disk.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from contracts.schemas import HistoryItem, UserVector
from ml.engine import letterboxd_parser
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.hybrid_scorer import WEIGHTS, axis_affinity, collaborative, score
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history
from ml.engine.reranker_explainer import MIN_VOTES

from .facets import FIXED_WEIGHTS, _anchor_points, center_similarity
from .facets_v2 import (
    _prepare_base_from_signals,
    _score_from_prepared,
    an_suma_pool,
    f_cupos_top_k,
    fit_facets_v2,
    kpop_signal,
    rescale_affinity,
)
from .harness import EvalUser, top_k

MIN_WATCHLIST = 50


def _metrics_from_picks(
    cat: Catalog,
    picked_12: list[int],
    picked_100: list[int],
    watchlist_rows: set[int],
    median_rec_votes: float,
) -> dict[str, float | int]:
    votes = cat.df["num_votes"].to_numpy()
    hits_12 = sum(row in watchlist_rows for row in picked_12)
    hits_100 = sum(row in watchlist_rows for row in picked_100)
    hits_100_long_tail = sum(row in watchlist_rows and votes[row] < median_rec_votes for row in picked_100)
    return {
        "hits_12": int(hits_12),
        "hits_100": int(hits_100),
        "median_votes_top100": round(float(np.median(votes[picked_100])), 1) if picked_100 else 0.0,
        "hits_100_long_tail": int(hits_100_long_tail),
    }


def watchlist_metrics(
    cat: Catalog,
    scores: np.ndarray,
    candidates: np.ndarray,
    watchlist_rows: set[int],
    median_rec_votes: float,
) -> dict[str, float | int]:
    """Hits at 12 and 100, median IMDb votes in top 100, and long-tail hits in top 100."""
    picked_100 = top_k(cat, scores, candidates, k=100)
    return _metrics_from_picks(cat, picked_100[:12], picked_100, watchlist_rows, median_rec_votes)


def loved_films_check(items: list[HistoryItem], user: UserVector, cat: Catalog) -> dict[str, int]:
    """Count films rated >= 4.5 with delta <= 0, delta <= 0.5, or missing from current vs AN-suma anchors."""
    known = [h for h in items if h.tconst in cat.idx]
    if not known:
        return {
            "n_loved_45_plus": 0,
            "n_delta_le_0": 0,
            "n_delta_le_05": 0,
            "n_not_anchor_current": 0,
            "n_not_anchor_an_suma": 0,
        }
    rows = [cat.idx[h.tconst] for h in known]
    imdb = cat.df["average_rating"].to_numpy()[rows].astype(np.float64)
    delta = letterboxd_parser._residuals(known, imdb)
    current_set = set(user.anchors_pool)
    an_suma_set = set(an_suma_pool(known, user.anchors_pool, cat))

    loved = [i for i, h in enumerate(known) if h.rating is not None and h.rating >= 4.5]
    return {
        "n_loved_45_plus": len(loved),
        "n_delta_le_0": sum(1 for i in loved if delta[i] <= 0.0),
        "n_delta_le_05": sum(1 for i in loved if delta[i] <= 0.5),
        "n_not_anchor_current": sum(1 for i in loved if known[i].tconst not in current_set),
        "n_not_anchor_an_suma": sum(1 for i in loved if known[i].tconst not in an_suma_set),
    }


def evaluate_watchlists(
    cat: Catalog,
    exports_dir: Path,
    min_watchlist: int = MIN_WATCHLIST,
) -> dict:
    """Evaluate A, top second-round runners-up (K-pop, F-cupos, AN-suma) and popularity + loved-films check."""
    from . import baselines

    zips = sorted(exports_dir.glob("*.zip"))
    votes = cat.df["num_votes"].to_numpy()
    tconsts = cat.df["tconst"].to_list()
    recommendable = votes >= MIN_VOTES
    median_rec_votes = float(np.median(votes[recommendable])) if recommendable.any() else 0.0

    pop_scorer = baselines.popularity(cat)
    w_a03 = {**WEIGHTS, "w1": 0.3}
    w_ansuma = {**WEIGHTS, "w1": 0.3}

    exports_out: dict[str, dict] = {}
    loved_out: dict[str, dict] = {}
    for idx_all, zpath in enumerate(zips, start=1):
        anon_id = f"export_{idx_all}"
        items, watchlist, _ = parse_letterboxd_zip(zpath.read_bytes(), cat)
        user = user_from_history(items, [], cat)
        loved_out[anon_id] = {
            "n_history": len(items),
            "watchlist_evaluated": len(watchlist) >= min_watchlist,
            **loved_films_check(items, user, cat),
        }

        if len(watchlist) < min_watchlist:
            continue
        seen_set = set(user.seen)
        candidates = recommendable & np.array([t not in seen_set for t in tconsts])
        wl_rows = {cat.idx[w.tconst] for w in watchlist if w.tconst in cat.idx}
        wl_in_cand = sum(bool(candidates[r]) for r in wl_rows)

        eu = EvalUser(
            user_id=idx_all,
            items=items,
            ratings=(np.empty(0, dtype=int), np.empty(0, dtype=np.float32)),
            relevant=np.empty(0, dtype=int),
            liked=np.empty(0, dtype=int),
            vector=user,
            candidates=candidates,
        )
        ref_aff = axis_affinity(user, cat).astype(np.float64)
        sig_curr = collaborative(user, cat)

        # K-pop (alpha=0.1, w1=0.2) reusing facets_v2 scoring primitives
        sig_kpop = kpop_signal(sig_curr, cat, 0.1)
        br_kp, mw_kp = _prepare_base_from_signals([eu], cat, {idx_all: sig_kpop}, lambda _: user, impute=False)
        scores_kpop = _score_from_prepared(0.2, ref_aff, br_kp[idx_all], mw_kp[idx_all], impute=False)

        # F-cupos (sigma=0.5, mode=imputar, w1=0.3) using exact quotas at k=12 and k=100
        centers, counts = fit_facets_v2(_anchor_points(user.anchors_pool, cat))
        br_imp, mw_imp = _prepare_base_from_signals([eu], cat, {idx_all: sig_curr}, lambda _: user, impute=True)
        f_scores = [
            _score_from_prepared(
                0.3,
                rescale_affinity(center_similarity(cat.M, centers[k : k + 1], 0.5), ref_aff, candidates),
                br_imp[idx_all],
                mw_imp[idx_all],
                impute=True,
            )
            for k in range(len(centers))
        ]
        picks_f12 = f_cupos_top_k(cat, f_scores, counts, candidates, k=12)
        picks_f100 = f_cupos_top_k(cat, f_scores, counts, candidates, k=100)

        # AN-suma (w1=0.3, best ndcg10_liked)
        uvec_an = user.model_copy(update={"anchors_pool": an_suma_pool(items, user.anchors_pool, cat)})
        scores_ansuma = score(uvec_an, cat, weights=w_ansuma)

        models = {
            "A": watchlist_metrics(cat, score(user, cat), candidates, wl_rows, median_rec_votes),
            "A_w1_0.3": watchlist_metrics(cat, score(user, cat, weights=w_a03), candidates, wl_rows, median_rec_votes),
            "K-pop": watchlist_metrics(cat, scores_kpop, candidates, wl_rows, median_rec_votes),
            "F-cupos": _metrics_from_picks(cat, picks_f12, picks_f100, wl_rows, median_rec_votes),
            "AN-suma": watchlist_metrics(cat, scores_ansuma, candidates, wl_rows, median_rec_votes),
            "popularity": watchlist_metrics(cat, pop_scorer(None), candidates, wl_rows, median_rec_votes),
        }
        exports_out[anon_id] = {
            "n_history": len(items),
            "n_watchlist_matched": len(wl_rows),
            "n_watchlist_candidates": int(wl_in_cand),
            "models": models,
        }
        print(anon_id, exports_out[anon_id], flush=True)

    model_names = ("A", "A_w1_0.3", "K-pop", "F-cupos", "AN-suma", "popularity")
    aggregates = {}
    if exports_out:
        for name in model_names:
            rows = [e["models"][name] for e in exports_out.values()]
            aggregates[name] = {
                "mean_hits_12": round(float(np.mean([r["hits_12"] for r in rows])), 3),
                "mean_hits_100": round(float(np.mean([r["hits_100"] for r in rows])), 3),
                "median_votes_top100": round(float(np.median([r["median_votes_top100"] for r in rows])), 1),
                "mean_hits_100_long_tail": round(float(np.mean([r["hits_100_long_tail"] for r in rows])), 3),
            }

    loved_summary = {}
    if loved_out:
        loved_summary = {
            "n_exports": len(loved_out),
            "total_loved_45_plus": sum(v["n_loved_45_plus"] for v in loved_out.values()),
            "total_delta_le_0": sum(v["n_delta_le_0"] for v in loved_out.values()),
            "total_delta_le_05": sum(v["n_delta_le_05"] for v in loved_out.values()),
            "total_not_anchor_current": sum(v["n_not_anchor_current"] for v in loved_out.values()),
            "total_not_anchor_an_suma": sum(v["n_not_anchor_an_suma"] for v in loved_out.values()),
        }

    return {
        "winner_paso2_v2": "A",
        "note": (
            "No variant beat A under D-128 in step 2'. K-pop (alpha=0.1, w1=0.2) and F-cupos "
            "(sigma=0.5, imputar, w1=0.3) are the top 2 by ndcg10_highres; AN-suma (w1=0.3) is top by ndcg10_liked. "
            "Fixed weights match facets.FIXED_WEIGHTS == hybrid_scorer.WEIGHTS (w4=0)."
        ),
        "fixed_weights": FIXED_WEIGHTS,
        "min_watchlist": min_watchlist,
        "median_recommendable_votes": round(median_rec_votes, 1),
        "n_exports_total": len(zips),
        "n_exports_evaluated": len(exports_out),
        "summary": aggregates,
        "exports": exports_out,
        "loved_films_check": {"summary": loved_summary, "exports": loved_out},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--exports-dir", type=Path, default=Path("data/raw/letterboxd"))
    parser.add_argument("--out", type=Path, default=Path("reports/watchlist.json"))
    args = parser.parse_args()

    os.environ["DATA_DIR"] = str(args.data_dir)
    cat = load_catalog(args.data_dir)
    report = evaluate_watchlists(cat, args.exports_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), "utf-8")


if __name__ == "__main__":
    main()
