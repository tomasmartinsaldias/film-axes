"""Within-popularity-band evaluation (D-133): does a score order films well inside each popularity band, and does
its top 10 pick the bands the person actually loves?

    python -m ml.eval.stratified --step ablation

Candidates are the ones of D-130 (unseen, >= 5,000 votes, real Genome and MovieLens). Picks on the 500 MovieLens
tuning users; the 1,500 are only for the single final report.
"""

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from ml.engine import hybrid_scorer as hs
from ml.engine.catalog import Catalog, load_catalog

from .harness import EvalUser, build_vectors, load_users, ndcg, paired, split_users, top_k

BANDS, CAL_BINS = 10, 5
MIN_VOTES = 5000
MIN_RELEVANT_CAL = 5
SMOOTH = 0.01
BASE = {"w1": 0.3, "w2": 0.40, "w3": 0.12, "w4": 0.0, "w5": 0.20}  # reference: best w1 of D-129


class Bands:
    """Popularity bands over the base candidates: BANDS for the percentile, CAL_BINS for calibration."""

    def __init__(self, cat: Catalog, base: np.ndarray):
        lv = np.log(np.maximum(cat.df["num_votes"].to_numpy(), 1))
        self.lv = lv
        self.band = np.digitize(lv, np.quantile(lv[base], np.linspace(0, 1, BANDS + 1)[1:-1]))
        self.cal = np.digitize(lv, np.quantile(lv[base], np.linspace(0, 1, CAL_BINS + 1)[1:-1]))


def base_candidates(cat: Catalog) -> np.ndarray:
    g = pl.read_parquet(Path("data/artifacts/genome_pre2019.parquet"), columns=["tconst"])["tconst"]
    has = np.zeros(cat.df.height, bool)
    has[[cat.idx[t] for t in g if t in cat.idx]] = True
    return (cat.df["num_votes"].to_numpy() >= MIN_VOTES) & has & cat.df["movie_id"].is_not_null().to_numpy()


def band_percentile(scores: np.ndarray, cand: np.ndarray, relevant: np.ndarray, bands: Bands) -> float:
    """Mean over relevant films of the share of same-band candidates scored lower (ties count half)."""
    out = []
    for r in relevant:
        s = scores[cand & (bands.band == bands.band[r])]
        out.append(np.mean(s < scores[r]) + 0.5 * np.mean(s == scores[r]))
    return float(np.mean(out)) if out else float("nan")


def calibration(picked: list[int], relevant: np.ndarray, bands: Bands) -> tuple[float, float]:
    """(KL(p || q~), median log votes of the top minus that of the relevant films); NaN with too few relevant."""
    if len(relevant) < MIN_RELEVANT_CAL:
        return float("nan"), float("nan")
    p = np.bincount(bands.cal[relevant], minlength=CAL_BINS) / len(relevant)
    q = np.bincount(bands.cal[picked], minlength=CAL_BINS) / len(picked)
    q = (1 - SMOOTH) * q + SMOOTH * p
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / q[nz])).sum()), float(np.median(bands.lv[picked]) - np.median(bands.lv[relevant]))


def tuning_users(cat: Catalog, eval_dir: Path, base: np.ndarray, report: bool = False) -> list[EvalUser]:
    ids = pl.read_parquet(eval_dir / "holdout_users.parquet")["user_id"].to_list()
    tune, rep = split_users(ids)
    users = load_users(cat, eval_dir, rep if report else tune)
    build_vectors(users, cat, 0.25)
    for u in users:  # D-130 candidates instead of the app's recommendable films
        u.candidates = base.copy()
        u.candidates[u.ratings[0]] = False
        u.liked = u.liked[u.candidates[u.liked]]
    return [u for u in users if len(u.liked)]


def run(users: list[EvalUser], cat: Catalog, bands: Bands, scorers: dict[str, Callable]) -> dict[str, dict]:
    """Per-user metrics of every scorer: percentile, KL, median log-vote gap, ndcg10_liked."""
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    out = {name: {m: np.full(len(users), np.nan) for m in ("pct", "kl", "dlv", "ndcg")} for name in scorers}
    for i, u in enumerate(users):
        for name, f in scorers.items():
            s = np.asarray(f(u), dtype=np.float64) + jitter
            picked = top_k(cat, s, u.candidates)
            o = out[name]
            o["pct"][i] = band_percentile(s, u.candidates, u.liked, bands)
            o["kl"][i], o["dlv"][i] = calibration(picked, u.liked, bands)
            o["ndcg"][i] = ndcg(picked, u.liked)
    return out


def table(res: dict[str, dict], ref: str) -> dict[str, dict]:
    rows = {}
    for name, m in res.items():
        row = {k: round(float(np.nanmean(v)), 4) for k, v in m.items()}
        if name != ref:
            row["pct_vs_ref"] = paired(m["pct"], res[ref]["pct"])
            row["kl_vs_ref"] = paired(m["kl"], res[ref]["kl"])
        rows[name] = row
    return rows


def ablation_scorers(cat: Catalog) -> dict[str, Callable]:
    def motor(**over):
        return lambda u: hs.score(u.vector, cat, weights={**BASE, **over})
    knn = lambda u: (lambda s: np.zeros(cat.df.height) if s is None else s)(hs.collaborative(u.vector, cat))
    return {
        "motor": motor(),
        "sin ejes": motor(w1=0.0),
        "sin item-KNN": motor(w2=0.0),
        "sin calidad": motor(w3=0.0),
        "sin director/guion": motor(w5=0.0),
        "motor w1=0,55 (main)": motor(w1=0.55),
        "solo item-KNN": knn,
        "solo ejes": lambda u: hs.axis_affinity(u.vector, cat),
        "solo calidad": lambda u: cat.df["imdb_z"].to_numpy().astype(float),
        "solo director/guion": lambda u: hs.person_affinity(u.vector, cat),
        "popularidad (votos)": lambda u: cat.df["num_votes"].to_numpy().astype(float),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="ablation", choices=["ablation"])
    ap.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    ap.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--out", type=Path, default=Path("reports/stratified.json"))
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    cat = load_catalog(args.data_dir)
    base = base_candidates(cat)
    bands = Bands(cat, base)
    users = tuning_users(cat, args.eval_dir, base)
    res = run(users, cat, bands, ablation_scorers(cat))
    out = {"step": args.step, "users": len(users), "bar": "D-133", "rows": table(res, "motor")}
    report = json.loads(args.out.read_text("utf-8")) if args.out.exists() else {}
    report[args.step] = out
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"usuarios: {len(users)}   pct = percentil en la franja · kl · dlv = Δ mediana log votos · ndcg10_liked")
    for name, r in out["rows"].items():
        extra = ""
        if "pct_vs_ref" in r:
            d = r["pct_vs_ref"]
            extra = f"  Δpct {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"
        print(f"  {name:24s} pct {r['pct']:.4f}  kl {r['kl']:.3f}  dlv {r['dlv']:+.2f}  ndcg {r['ndcg']:.4f}{extra}")


if __name__ == "__main__":
    main()
