"""D-237 (A): power and false-positive rate of E5 step 1 (top-quartile Cohen's d vs Spearman) under heavy rating ties.

Synthetic histories on the REAL catalog genome PCA: n films with real genome, half-star ratings concentrated in 3.5-4.5,
hearts on 70% of films. Planted: latent = one real component's score + noise (noise calibrated once so the tie-free
quartile d is ~0.5). Null: ratings/hearts independent of genome. Everything is seeded.

Usage: python -m ml.eval.e5_ties_power [--data DIR] [--runs 200] [--perm 1000]
"""

import argparse
import os
from datetime import date, timedelta

import numpy as np
from scipy.stats import norm

from contracts.schemas import HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.viewer_evidence import taste

STAR_VALUES = np.arange(1, 11) / 2  # 0.5 .. 5.0
STAR_PROBS = np.array([.01, .02, .03, .05, .08, .13, .27, .20, .13, .08])  # 3.5, 4.0, 4.5 carry 60%
D0 = date(2024, 1, 1)
NOISE_REF_N = 2000


def _quartile_d(latent: np.ndarray, s: np.ndarray) -> float:
    top = latent >= np.quantile(latent, 0.75)
    return float(taste._d_from_masks(top[None], s[:, None])[0, 0])


def calibrate_noise(scores: np.ndarray, k: int, rng) -> float:
    """Noise sd (relative to the component sd) so that the tie-free top-quartile d is ~0.5 on average."""
    s = scores[:, k]
    lo, hi = 0.0, 20.0
    for _ in range(25):
        mid = (lo + hi) / 2
        ds = []
        for _ in range(40):
            ix = rng.choice(len(s), NOISE_REF_N, replace=False)
            z = (s[ix] - s[ix].mean()) / s[ix].std()
            ds.append(_quartile_d(z + rng.normal(0, mid, NOISE_REF_N), s[ix]))
        lo, hi = (mid, hi) if np.mean(ds) > 0.5 else (lo, mid)
    return (lo + hi) / 2


def to_history(cat, tconsts, latent, rng):
    """Latent (any scale) -> half-star ratings with fixed marginal (quantile mapping) and hearts increasing in latent."""
    n = len(latent)
    r = np.argsort(np.argsort(latent + 1e-9 * rng.random(n))) / (n - 1)  # rank in [0,1]
    cum = np.cumsum(STAR_PROBS) / STAR_PROBS.sum()
    stars = STAR_VALUES[np.searchsorted(cum, np.clip(r, 0, 1 - 1e-12), "right")]
    p_heart = 0.4 + 0.6 * r  # increasing in latent, mean 0.7 as pre-registered (audit #199: was ~35%)
    liked = rng.random(n) < p_heart
    return [HistoryItem(t, float(s), D0 + timedelta(days=i), None, bool(l)) for i, (t, s, l) in enumerate(zip(tconsts, stars, liked))]


def one_run(cat, comp, rows, k, n, noise, planted, rng, method, n_perm, seed):
    pick = rng.choice(rows, n, replace=False)
    s = comp["scores"][pick, k].astype(np.float64)
    z = (s - s.mean()) / s.std()
    latent = z + rng.normal(0, noise, n) if planted else rng.normal(0, 1, n)
    hist = to_history(cat, [cat.df["tconst"][int(i)] for i in pick], latent, rng)
    recs = taste._eligible(hist, cat, D0)
    S = comp["scores"][[r["row"] for r in recs]].astype(np.float64)
    y = taste._target(recs)
    ctrl = taste._standardize(taste._control_matrix(np.array([r["row"] for r in recs]), cat))
    clusters = np.arange(len(recs))
    res = taste._analyse(S, y, ctrl, clusters, np.random.default_rng([seed, 1]), n_perm, 200, with_ci=False, method=method)
    surv = set(int(i) for i in res["s1"]["survive"])
    return {"s1_planted": k in surv, "facet_planted": k in res["facets"], "any_s1": bool(surv), "any_facet": bool(res["facets"]),
            "top_share": float(res["s1"]["top"].mean()), "heart_share": float(np.mean([h.liked for h in hist]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "data/artifacts"))
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--perm", type=int, default=1000)
    a = ap.parse_args()
    cat = load_catalog(a.data)
    comp = taste._components(cat)
    rows = np.flatnonzero(cat.genome_real)
    print(f"real-genome films: {len(rows)}; runs={a.runs}; n_perm={a.perm}; ratings P(3.5-4.5)={STAR_PROBS[6:9].sum() / STAR_PROBS.sum():.2f}")
    table = []
    for k in (0, 5):
        noise = calibrate_noise(comp["scores"][rows], k, np.random.default_rng([7, k]))
        print(f"component {k}: calibrated noise sd = {noise:.3f} x component sd (tie-free quartile d ~ 0.5)")
        for n in (96, 200):
            for cond in ("planted", "null"):
                for method in ("quartile", "spearman"):
                    out = []
                    for run in range(a.runs):  # same films/ratings for both methods: rng depends on run only
                        rng = np.random.default_rng([11, k, n, cond == "planted", run])
                        out.append(one_run(cat, comp, rows, k, n, noise, cond == "planted", rng, method, a.perm, run))
                    m = {key: float(np.mean([o[key] for o in out])) for key in out[0]}
                    table.append((k, n, cond, method, m))
                    print(f"k={k} n={n:3d} {cond:7s} {method:8s} s1_planted={m['s1_planted']:.3f} facet_planted={m['facet_planted']:.3f} "
                          f"any_s1={m['any_s1']:.3f} any_facet={m['any_facet']:.3f} top_share={m['top_share']:.3f} heart_share={m.get('heart_share', 0):.3f}", flush=True)
    print("\nRULE (component 0): Spearman power - quartile power >= 0.05 at both n AND Spearman null any_s1 <= 0.12")
    for k in (0, 5):
        ok = True
        for n in (96, 200):
            g = {(c, m): v for kk, nn, c, m, v in table if kk == k and nn == n}
            dp = g[("planted", "spearman")]["s1_planted"] - g[("planted", "quartile")]["s1_planted"]
            fr = g[("null", "spearman")]["any_s1"]
            ok &= dp >= 0.05 and fr <= 0.12
            print(f"k={k} n={n}: delta power={dp:+.3f}, spearman null any_s1={fr:.3f}")
        print(f"k={k}: rule {'MET' if ok else 'NOT met'}")


if __name__ == "__main__":
    main()
