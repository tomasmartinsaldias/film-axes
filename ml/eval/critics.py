"""Sanity Profile Check on the 4 reference critics (doc 7 §7.3, D-82, D-125).

    python -m ml.eval.critics --data-dir data/artifacts --update-reports
"""

import argparse
import csv
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from ml.engine.archetypes import profile_view
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.hybrid_scorer import score
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history
from ml.engine.reranker_explainer import MIN_VOTES

CRITICS_NOTE = (
    "Sanity Profile Check on 4 Rotten Tomatoes critics (D-82, D-125): favorites.csv is a fixed-seed "
    "random sample (n=15) of each critic's 5-star reviews with >=5000 votes, held out from ratings.csv/reviews.csv."
)


def _zip_critic(critic_dir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(critic_dir / "ratings.csv", "ratings.csv")
        zf.write(critic_dir / "reviews.csv", "reviews.csv")
    return buf.getvalue()


def _rank_metrics(scores: np.ndarray, cand_mask: np.ndarray, fav_rows: list[int]) -> dict[str, float]:
    n_cand = int(cand_mask.sum())
    if not fav_rows or n_cand == 0:
        return {"recall50": 0.0, "mean_rank_pct": 1.0}
    masked = np.where(cand_mask, scores, -np.inf)
    order = np.argsort(-masked, kind="mergesort")
    rank_of = np.empty(len(scores), dtype=int)
    rank_of[order] = np.arange(1, len(scores) + 1)
    ranks = [int(rank_of[r]) for r in fav_rows]
    return {
        "recall50": round(sum(r <= 50 for r in ranks) / len(ranks), 5),
        "mean_rank_pct": round(float(np.mean(ranks) / n_cand), 5),
    }


def evaluate_critics(
    cat: Catalog,
    critics_dir: Path = Path("data/curated/critics_profiles"),
) -> tuple[dict[str, dict[str, float]], dict]:
    """Run the online pipeline + hybrid scorer on each critic's held-out favorites."""
    votes = cat.df["num_votes"].to_numpy()
    imdb = cat.df["average_rating"].to_numpy()
    tconsts = cat.df["tconst"].to_list()
    recommendable = votes >= MIN_VOTES

    summary: dict[str, dict[str, float]] = {}
    per_critic: dict[str, dict] = {}
    vectors: dict[str, np.ndarray] = {}

    for pdir in sorted(critics_dir.iterdir()):
        if not pdir.is_dir():
            continue
        slug = pdir.name
        hist, _, stats = parse_letterboxd_zip(_zip_critic(pdir), cat)
        user = user_from_history(hist, [], cat)
        pv = profile_view(user, cat)
        vectors[slug] = np.array(user.u, dtype=np.float64)

        seen_set = set(user.seen)
        cand_mask = recommendable & np.array([t not in seen_set for t in tconsts])
        with (pdir / "favorites.csv").open(encoding="utf-8") as f:
            fav_tconsts = [r["tconst"] for r in csv.DictReader(f)]
        fav_rows = [cat.idx[t] for t in fav_tconsts if t in cat.idx and cand_mask[cat.idx[t]]]

        hybrid_m = _rank_metrics(score(user, cat), cand_mask, fav_rows)
        imdb_m = _rank_metrics(imdb, cand_mask, fav_rows)
        pop_m = _rank_metrics(votes.astype(np.float64), cand_mask, fav_rows)

        summary[slug] = hybrid_m
        per_critic[slug] = {
            "n_matched": stats.matched,
            "n_favorites": len(fav_rows),
            "archetype": {"id": pv.archetype.id, "name": pv.archetype.name},
            "u": [round(float(x), 4) for x in user.u],
            "hybrid": hybrid_m,
            "imdb": imdb_m,
            "popularity": pop_m,
        }

    slugs = sorted(vectors)
    pairwise_cosine = {}
    for i, a in enumerate(slugs):
        for b in slugs[i + 1 :]:
            va, vb = vectors[a], vectors[b]
            denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
            pairwise_cosine[f"{a}_vs_{b}"] = round(float(va @ vb / denom), 4) if denom else 0.0

    detail = {"critics": per_critic, "pairwise_cosine": pairwise_cosine}
    return summary, detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--critics-dir", type=Path, default=Path("data/curated/critics_profiles"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--update-reports", action="store_true")
    args = parser.parse_args()

    os.environ["DATA_DIR"] = str(args.data_dir)
    cat = load_catalog(args.data_dir)
    summary, detail = evaluate_critics(cat, args.critics_dir)
    print(json.dumps(detail, indent=2, ensure_ascii=False))

    if args.update_reports:
        bench_path = args.out / "benchmarks.json"
        detail_path = args.out / "benchmarks_detail.json"
        if bench_path.is_file():
            bench = json.loads(bench_path.read_text("utf-8"))
            bench["critics"] = summary
            bench_path.write_text(json.dumps(bench, indent=1), "utf-8")
        if detail_path.is_file():
            bdetail = json.loads(detail_path.read_text("utf-8"))
            bdetail["critics_note"] = CRITICS_NOTE
            bdetail["critics"] = detail
            detail_path.write_text(json.dumps(bdetail, indent=1), "utf-8")


if __name__ == "__main__":
    main()
