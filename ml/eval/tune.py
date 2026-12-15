"""Tuning on the 500 validation users (D-120): beta, person affinity, hybrid weights and SVD size.

    python -m ml.eval.tune --data-dir <artifacts> --eval-dir <eval>

Writes reports/tuning.json. The 1,500 report users are not loaded here.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from ml.engine.catalog import load_catalog
from ml.engine.hybrid_scorer import WEIGHTS, score

from . import baselines
from .harness import Evaluator, build_vectors, load_users, paired, split_users, summary
from .person import PersonAffinity

BASE = {"w1": 0.55, "w2": 0.25, "w3": 0.12, "w4": 0.08}  # weights before this tuning
BETAS = (0.0, 0.25, 0.5)
ROLE_SETS = {"director": ("director",), "writer": ("writer",), "both": ("director", "writer")}
TAUS = (1.0, 3.0, 10.0)
PERSON_WEIGHTS = (0.1, 0.2, 0.4, 0.8)
SPREADS = (0.25, 0.5)
MIN_AXIS_SHARE = 0.40
NOVELTY_MARGIN = 0.02
MIN_GAIN = 0.03  # relative NDCG gain required to adopt the person affinity
GRID = {"w2": (0.0, 0.1, 0.25, 0.4, 0.55, 0.8), "w3": (0.0, 0.06, 0.12, 0.25), "w4": (0.0, 0.08)}
SVD_FACTORS = (16, 32, 64, 128, 256, 512, 768, 1024)


def hybrid(cat, weights, person=None, **options):
    """The engine's score, plus the experimental person term when `person` is given."""
    def scorer(user):
        scores = score(user.vector, cat, weights={**weights, "w5": 0.0})
        if person is not None and weights.get("w5"):
            scores = scores + weights["w5"] * person.signal(user.vector, **options)
        return scores

    return scorer


def passes(new, old) -> dict:
    """The D-120 bar: relative NDCG gain, interval above 0 and no novelty loss."""
    ndcg = paired(new["ndcg10_highres"], old["ndcg10_highres"])
    gain = ndcg["diff"] / np.nanmean(old["ndcg10_highres"])
    novelty = float(np.nanmean(new["novelty10"] - old["novelty10"]))
    ok = gain >= MIN_GAIN and ndcg["ci_low"] > 0 and novelty >= -NOVELTY_MARGIN
    return {"adopted": bool(ok), "relative_gain": round(float(gain), 4), "novelty_diff": round(novelty, 5), **ndcg}


def best(rows: list[tuple[dict, dict]]) -> tuple[dict, dict]:
    return max(rows, key=lambda row: np.nanmean(row[1]["ndcg10_highres"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--out", type=Path, default=Path("reports/tuning.json"))
    args = parser.parse_args()

    cat = load_catalog(args.data_dir)
    holdout = pl.read_parquet(args.eval_dir / "holdout_users.parquet")["user_id"].to_list()
    users = load_users(cat, args.eval_dir, split_users(holdout)[0])
    evaluator = Evaluator(cat)
    report = {"users": len(users)}

    def log(section, value):
        report[section] = value
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1), "utf-8")
        print(section, json.dumps(value), flush=True)

    runs = {}
    for beta in BETAS:
        build_vectors(users, cat, beta)
        runs[beta] = evaluator.run(users, hybrid(cat, BASE))
        print(beta, summary(runs[beta]), flush=True)
    beta = max(runs, key=lambda b: np.nanmean(runs[b]["ndcg10_highres"]))
    log("beta", {"chosen": beta, "users_with_relevant": int((~np.isnan(runs[beta]["ndcg10_highres"])).sum()),
                 "grid": {str(b): summary(r) for b, r in runs.items()}})
    build_vectors(users, cat, beta)
    base = runs[beta]

    person = PersonAffinity(cat)
    rows = []
    for roles, tau, w5 in itertools.product(ROLE_SETS, TAUS, PERSON_WEIGHTS):
        config = {"roles": roles, "tau": tau, "w5": w5}
        result = evaluator.run(users, hybrid(cat, {**BASE, "w5": w5}, person, roles=ROLE_SETS[roles], tau=tau))
        rows.append((config, result))
        print(config, summary(result), flush=True)
    chosen, result = best(rows)
    verdict = passes(result, base)
    by_role = {}
    for roles in ROLE_SETS:
        config, r = best([row for row in rows if row[0]["roles"] == roles])
        by_role[roles] = {**config, **summary(r), **passes(r, base)}
    log("person", {"base": summary(base), "best": {**chosen, **summary(result)}, "verdict": verdict,
                   "by_role": by_role, "grid": [{**c, **summary(r)} for c, r in rows]})

    if verdict["adopted"]:
        spread_rows = []
        for spread in SPREADS:
            r = evaluator.run(users, hybrid(cat, {**BASE, "w5": chosen["w5"]}, person,
                                            roles=ROLE_SETS[chosen["roles"]], tau=chosen["tau"], spread=spread))
            spread_rows.append(({"spread": spread}, r))
        config, r = best(spread_rows)
        log("propagation", {"best": {**config, **summary(r)}, "verdict_vs_simple": passes(r, result),
                            "grid": [{**c, **summary(x)} for c, x in spread_rows]})

    options = None
    w5_values = (0.0,)
    if verdict["adopted"]:
        options = {"roles": ROLE_SETS[chosen["roles"]], "tau": chosen["tau"]}
        if report["propagation"]["verdict_vs_simple"]["adopted"]:
            options["spread"] = report["propagation"]["best"]["spread"]
        w5_values = tuple(sorted({0.0, chosen["w5"] / 2, chosen["w5"], chosen["w5"] * 2}))

    def run_weights(weights):
        return evaluator.run(users, hybrid(cat, weights, person if options else None, **(options or {})))

    current = run_weights({**BASE, "w5": 0.0})
    rows = []
    for w2, w3, w4, w5 in itertools.product(GRID["w2"], GRID["w3"], GRID["w4"], w5_values):
        weights = {"w1": BASE["w1"], "w2": w2, "w3": w3, "w4": w4, "w5": w5}
        if weights["w1"] / sum(weights.values()) < MIN_AXIS_SHARE:
            continue
        rows.append((weights, run_weights(weights)))
        print(weights, summary(rows[-1][1]), flush=True)
    floor = np.nanmean(current["novelty10"]) - NOVELTY_MARGIN
    allowed = [row for row in rows if np.nanmean(row[1]["novelty10"]) >= floor]
    weights, result = best(allowed)
    ndcg = paired(result["ndcg10_highres"], current["ndcg10_highres"])
    # reference without the floors, to show what they cost
    free = []
    for share in (0.2, 0.3):
        for w2 in (0.25, 0.55, 1.2):
            w = {**weights, "w1": share, "w2": w2}
            free.append((w, run_weights(w)))
    log("weights", {
        "current": {**BASE, **summary(current)},
        "best": {**weights, **summary(result)},
        "vs_current": ndcg,
        "adopted": bool(ndcg["ci_low"] > 0),
        "novelty_floor": round(float(floor), 5),
        "person_options": options and {**options, "roles": list(options["roles"])},
        "grid": [{**w, **summary(r)} for w, r in rows],
        "below_axis_floor": [{**w, **summary(r)} for w, r in free],
    })

    train = baselines.train_matrix(cat, args.eval_dir)
    V = baselines.item_factors(train, max(SVD_FACTORS))  # smaller sizes are its first columns
    sizes = {k: summary(evaluator.run(users, baselines.svd(V[:, :k]))) for k in SVD_FACTORS}
    log("svd", {"chosen": max(sizes, key=lambda k: sizes[k]["ndcg10_highres"]), "grid": sizes})


if __name__ == "__main__":
    main()
