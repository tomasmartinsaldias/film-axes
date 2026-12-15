"""Final numbers on the 1,500 report users (doc 7 §7.2). Nothing is tuned here: run ml.eval.tune first.

    python -m ml.eval.benchmark --data-dir <artifacts> --eval-dir <eval>

Writes reports/benchmarks.json (schema of contracts.md §4.2) and reports/benchmarks_detail.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ml.engine.catalog import load_catalog
from ml.engine.hybrid_scorer import WEIGHTS, score
from ml.engine.letterboxd_parser import CHOICE_WEIGHT, user_from_history

from . import baselines
from .coldstart import simulate
from .harness import METRICS, Evaluator, build_vectors, history, load_users, paired, split_users, summary
from .tune import BASE, hybrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--tuning", type=Path, default=Path("reports/tuning.json"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    tuning = json.loads(args.tuning.read_text("utf-8"))

    cat = load_catalog(args.data_dir)
    holdout = pl.read_parquet(args.eval_dir / "holdout_users.parquet")["user_id"].to_list()
    report_ids = split_users(holdout)[1]
    users = load_users(cat, args.eval_dir, report_ids)
    build_vectors(users, cat, CHOICE_WEIGHT)  # the beta the app serves
    evaluator = Evaluator(cat)

    total = sum(WEIGHTS.values()) - WEIGHTS["w1"]
    train = baselines.train_matrix(cat, args.eval_dir)
    scorers = {
        "hybrid": lambda user: score(user.vector, cat),  # exactly what the app serves
        "popularity": baselines.popularity(cat),
        "tfidf": baselines.content(cat),
        "svd": baselines.svd(baselines.item_factors(train, int(tuning["svd"]["chosen"]))),
        # same proportions among the rest
        "hybrid_no_axes": hybrid_engine(cat, {k: (0.0 if k == "w1" else v / total) for k, v in WEIGHTS.items()}),
        "axes_only": hybrid_engine(cat, {k: (1.0 if k == "w1" else 0.0) for k in WEIGHTS}),
        "svd7": baselines.svd(baselines.item_factors(train, 7)),
        "genres": baselines.content(cat, ("genres",)),
    }
    runs = {}
    for name, scorer in scorers.items():
        runs[name] = evaluator.run(users, scorer)
        print(name, summary(runs[name]), flush=True)
    # other configurations of the hybrid, decided on the 500: none is chosen by looking at these numbers
    keys = ("w1", "w2", "w3", "w4", "w5")
    variants = {
        "previous_weights": (hybrid(cat, BASE), CHOICE_WEIGHT),
        "grid_winner": (hybrid_engine(cat, {k: tuning["weights"]["best"][k] for k in keys}), CHOICE_WEIGHT),
        "no_person": (hybrid_engine(cat, {**WEIGHTS, "w5": 0.0}), CHOICE_WEIGHT),
        "tuned_beta": (scorers["hybrid"], tuning["beta"]["chosen"]),
    }
    # the SVD size that is best under the second relevance (the headline one is tuned on the first)
    sizes = tuning["svd"]["grid"]
    liked_factors = int(max(sizes, key=lambda k: sizes[k]["ndcg10_liked"]))
    variants["svd_tuned_for_liked"] = (baselines.svd(baselines.item_factors(train, liked_factors)), CHOICE_WEIGHT)
    others = {}
    for name, (scorer, beta) in variants.items():
        build_vectors(users, cat, beta)
        others[name] = evaluator.run(users, scorer)
        print(name, summary(others[name]), flush=True)
    build_vectors(users, cat, CHOICE_WEIGHT)

    truth = []
    ratings = pl.concat([pl.read_parquet(args.eval_dir / f"{n}.parquet") for n in ("profile", "future")])
    ratings = ratings.filter(pl.col("user_id").is_in(report_ids) & pl.col("tconst").is_in(list(cat.idx)))
    for _, rows in ratings.group_by("user_id", maintain_order=True):
        truth.append(np.array(user_from_history(history(rows), [], cat).u))
    coldstart = simulate(cat, truth)
    print("coldstart", coldstart, flush=True)

    args.out.mkdir(exist_ok=True)
    (args.out / "benchmarks.json").write_text(json.dumps({
        "models": {name: {metric: summary(run)[metric] for metric in METRICS} for name, run in runs.items()},
        "coldstart_rmse_by_step": coldstart["rmse_by_step"],
        "coldstart_pilot": None,  # needs the pilot (doc 7 §7.4)
        "critics": None,  # Sanity Profile Check not run yet (doc 7 §7.3)
    }, indent=1), "utf-8")
    (args.out / "benchmarks_detail.json").write_text(json.dumps({
        "users": len(users),
        "relevance": {
            "ndcg10_highres": "future rating high against the user's own scale AND against IMDb (delta > 0.5): by "
                              "construction it penalizes popularity and IMDb consensus",
            "ndcg10_liked": "future rating of 4 stars or more, without IMDb",
        },
        "critics_note": "Sanity Profile Check not run. Its favorites.csv are not favorite lists: pipeline/07 takes "
                        "5-star films with the highest residual against IMDb, which biases any comparison with "
                        "popularity in favor of the hybrid.",
        "users_with_relevant": int((~np.isnan(runs["hybrid"]["ndcg10_highres"])).sum()),
        "beta": CHOICE_WEIGHT,
        "tuned_beta": tuning["beta"]["chosen"],
        "weights": WEIGHTS,
        "svd_factors": int(tuning["svd"]["chosen"]),
        "svd_factors_liked": liked_factors,
        "models": {name: summary(run) for name, run in runs.items()},
        "hybrid_minus_model": {
            name: {metric: paired(runs["hybrid"][metric], run[metric]) for metric in run}
            for name, run in runs.items() if name != "hybrid"
        },
        "variants": {
            name: {**summary(run), "hybrid_minus_variant": {
                metric: paired(runs["hybrid"][metric], run[metric]) for metric in run}}
            for name, run in others.items()
        },
        "coldstart": coldstart,
    }, indent=1), "utf-8")


def hybrid_engine(cat, weights):
    return lambda user: score(user.vector, cat, weights=weights)


if __name__ == "__main__":
    main()
