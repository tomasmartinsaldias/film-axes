"""Watchlist control on local Letterboxd exports (issue #63, step 3).

    python -m ml.eval.watchlist --data-dir <artifacts> --exports-dir <letterboxd>

Builds each user's profile without their watchlist, ranks unseen recommendable films with `harness.top_k`, and
counts watchlist hits in the top 12 and top 100 (plus long-tail hits and median IMDb votes). Writes only anonymized
aggregates (`export_1`, `export_2`...) to reports/watchlist.json; no usernames or titles ever leave local disk.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ml.engine.catalog import Catalog, load_catalog
from ml.engine.hybrid_scorer import WEIGHTS, score
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history
from ml.engine.reranker_explainer import MIN_VOTES

from .harness import top_k

MIN_WATCHLIST = 50


def watchlist_metrics(
    cat: Catalog,
    scores: np.ndarray,
    candidates: np.ndarray,
    watchlist_rows: set[int],
    median_rec_votes: float,
) -> dict[str, float | int]:
    """Hits at 12 and 100, median IMDb votes in top 100, and long-tail hits in top 100."""
    picked_100 = top_k(cat, scores, candidates, k=100)
    picked_12 = picked_100[:12]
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


def evaluate_watchlists(
    cat: Catalog,
    exports_dir: Path,
    min_watchlist: int = MIN_WATCHLIST,
) -> dict:
    """Evaluate A (engine), A (w1=0.3 from step 2) and popularity across qualifying local exports."""
    from . import baselines

    zips = sorted(exports_dir.glob("*.zip"))
    votes = cat.df["num_votes"].to_numpy()
    tconsts = cat.df["tconst"].to_list()
    recommendable = votes >= MIN_VOTES
    median_rec_votes = float(np.median(votes[recommendable])) if recommendable.any() else 0.0

    pop_scorer = baselines.popularity(cat)
    w1_03_weights = {**WEIGHTS, "w1": 0.3}

    exports_out: dict[str, dict] = {}
    idx_out = 0
    for zpath in zips:
        items, watchlist, _ = parse_letterboxd_zip(zpath.read_bytes(), cat)
        if len(watchlist) < min_watchlist:
            continue
        idx_out += 1
        anon_id = f"export_{idx_out}"
        user = user_from_history(items, [], cat)
        seen_set = set(user.seen)
        candidates = recommendable & np.array([t not in seen_set for t in tconsts])
        wl_rows = {cat.idx[w.tconst] for w in watchlist if w.tconst in cat.idx}
        wl_in_cand = sum(bool(candidates[r]) for r in wl_rows)

        models = {
            "A": watchlist_metrics(cat, score(user, cat), candidates, wl_rows, median_rec_votes),
            "A_w1_0.3": watchlist_metrics(
                cat, score(user, cat, weights=w1_03_weights), candidates, wl_rows, median_rec_votes
            ),
            "popularity": watchlist_metrics(cat, pop_scorer(None), candidates, wl_rows, median_rec_votes),
        }
        exports_out[anon_id] = {
            "n_history": len(items),
            "n_watchlist_matched": len(wl_rows),
            "n_watchlist_candidates": int(wl_in_cand),
            "models": models,
        }
        print(anon_id, exports_out[anon_id], flush=True)

    model_names = ("A", "A_w1_0.3", "popularity")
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

    return {
        "winner_paso2": "A",
        "note": "No variant beat A under D-126 in step 2; A uses engine WEIGHTS and A_w1_0.3 uses step 2 best w1=0.3.",
        "min_watchlist": min_watchlist,
        "median_recommendable_votes": round(median_rec_votes, 1),
        "n_exports_total": len(zips),
        "n_exports_evaluated": len(exports_out),
        "summary": aggregates,
        "exports": exports_out,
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
