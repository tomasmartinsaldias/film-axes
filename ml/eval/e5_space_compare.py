"""D-237 (B): genome vs TMDB keywords as the E5 film space, on the real Letterboxd exports.

Pre-registered rule (decisiones.md D-237/D-239), applied literally and never tuned after looking at results:
  reliability = median over 20 franchise-grouped random half splits of the Spearman correlation between the K=25
                step-1 statistic vectors of half A and half B;
  placebo     = the same with y shuffled inside half B;  score = reliability - placebo.
  Only exports with >= 60 films in the scope of EACH space are compared ("comparable").
  keywords wins iff (1) score_kw >= score_genome in the majority of comparable exports AND
                    (2) pooled share of placebo runs with >= 1 facet (full pipeline, shuffled y) <= 0.12 for keywords.
Facet counts are printed for information only.

Usage: python -m ml.eval.e5_space_compare --data-dir data/artifacts --exports-dir data/raw/letterboxd [--method quartile]
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from ml.engine.catalog import load_catalog
from ml.engine.film_extras import load_extras
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.viewer_evidence import taste
from ml.engine.viewer_evidence.base import _months_back
from ml.engine.viewer_evidence.cut import detect_cut

N_SPLITS, N_SHUFFLE, SHARE_MAX = 20, 100, 0.12
SPACES = ("genome", "keywords")


def _stage_start(history, cat) -> date | None:
    res = detect_cut(history, cat, seed=0)
    if res.accepted:
        return res.cut_date
    dates = [h.watched_date for h in history if h.watched_date]
    return _months_back(max(dates), 18) if dates else None


def _prepare(history, cat, comp, space, stage_start, coll):
    recs = taste._eligible(history, cat, stage_start)
    scope, name = taste._scope_records(recs, comp)
    if len(scope) < taste.MIN_N:
        return None
    rows = np.array([r["row"] for r in scope])
    S = comp["scores"][rows].astype(np.float64)
    y = taste._target(scope)
    ctrl = taste._control_matrix(rows, cat)
    if space == "keywords":
        ctrl = np.concatenate([ctrl, np.log1p(comp["n_terms"][rows])[:, None]], 1)
    ctrl = taste._standardize(ctrl)
    cl = np.unique(np.array([coll.get(r["tconst"], r["tconst"]) for r in scope]), return_inverse=True)[1]
    return {"S": S, "y": y, "ctrl": ctrl, "clusters": cl, "scope": name, "n": len(scope), "recs": scope, "rows": rows}


def _stat(S, y, method):
    """Step-1 statistic per component: Cohen's d top quartile vs rest (quartile) or Spearman rank correlation."""
    if method == "spearman":
        r = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)  # noqa: E731
        Rs = np.apply_along_axis(r, 0, S)
        return np.array([np.corrcoef(Rs[:, k], r(y))[0, 1] for k in range(S.shape[1])])
    top = y >= np.quantile(y, 0.75)
    return taste._d_from_masks(top[None], S)[0]


def _sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0]) if ok.sum() > 3 else np.nan


def reliability(P, method, seed=0):
    rel, plc = [], []
    groups = np.unique(P["clusters"])
    for s in range(N_SPLITS):
        rng = np.random.default_rng([seed, 77, s])
        in_a = np.isin(P["clusters"], rng.permutation(groups)[: len(groups) // 2])
        A, B = np.flatnonzero(in_a), np.flatnonzero(~in_a)
        sa = _stat(P["S"][A], P["y"][A], method)
        sb = _stat(P["S"][B], P["y"][B], method)
        sbp = _stat(P["S"][B], rng.permutation(P["y"][B]), method)
        rel.append(_sp(sa, sb))
        plc.append(_sp(sa, sbp))
    return float(np.nanmedian(rel)), float(np.nanmedian(plc))


def placebo_facet_share(P, method, seed=0):
    kw = {"method": method} if "method" in inspect.signature(taste._analyse).parameters else {}
    hits = []
    for s in range(N_SHUFFLE):
        y = np.random.default_rng([seed, 1000 + s]).permutation(P["y"])
        r = taste._analyse(P["S"], y, P["ctrl"], P["clusters"], np.random.default_rng([seed, 2000 + s]),
                           taste.PLACEBO_N_PERM, 100, False, **kw)
        hits.append(len(r["facets"]) > 0)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/artifacts")
    ap.add_argument("--exports-dir", default="data/raw/letterboxd")
    ap.add_argument("--method", default="quartile", choices=["quartile", "spearman"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    method = a.method
    if method != "quartile" and "method" not in inspect.signature(taste._analyse).parameters:
        print(f"warning: taste._analyse has no step-1 switch; full-pipeline placebo uses quartile (method={method} only in reliability)")
    cat = load_catalog(Path(a.data_dir))
    extras = load_extras(cat.data_dir)
    coll = dict(extras.filter(pl.col("collection").is_not_null()).select("tconst", "collection").iter_rows())
    comps = {sp: taste._components(cat, sp) for sp in SPACES}

    rows_out, per_user = [], {}
    for z in sorted(Path(a.exports_dir).glob("*.zip")):
        user = z.stem.split("-")[1] if "-" in z.stem else z.stem
        hist, _, _ = parse_letterboxd_zip(z.read_bytes(), cat)
        start = _stage_start(hist, cat)
        per_user[user] = {}
        for sp in SPACES:
            P = _prepare(hist, cat, comps[sp], sp, start, coll)
            if P is None:
                per_user[user][sp] = None
                continue
            rel, plc = reliability(P, method)
            res = taste._analyse(P["S"], P["y"], P["ctrl"], P["clusters"], np.random.default_rng([0, 5]), 2000, 300, True,
                                 **({"method": method} if "method" in inspect.signature(taste._analyse).parameters else {}))
            terms = np.array(comps[sp]["terms"])
            top = [", ".join(map(str, terms[np.argsort(-comps[sp]["V"][:, k])[:4]])) + (" (+)" if res["s1"]["d"][k] > 0 else " (-)")
                   for k in res["facets"]]
            per_user[user][sp] = {"P": P, "rel": rel, "plc": plc, "score": rel - plc, "facets": len(res["facets"]), "top": top}
    comparable = [u for u, d in per_user.items() if all(d[sp] is not None for sp in SPACES)]

    print(f"method={method}  comparable exports (>=60 films in both spaces): {comparable}\n")
    print(f"{'user':<14}{'space':<10}{'scope':<14}{'n':>5}{'rel':>8}{'plc':>8}{'score':>8}{'facets':>8}  top terms of facets")
    for u, d in per_user.items():
        for sp in SPACES:
            r = d[sp]
            if r is None:
                print(f"{u:<14}{sp:<10}{'<60 films':<14}")
                continue
            print(f"{u:<14}{sp:<10}{r['P']['scope']:<14}{r['P']['n']:>5}{r['rel']:>8.3f}{r['plc']:>8.3f}{r['score']:>8.3f}"
                  f"{r['facets']:>8}  {' | '.join(r['top'])}")
    wins = sum(per_user[u]["keywords"]["score"] >= per_user[u]["genome"]["score"] for u in comparable)
    share = {}
    for sp in SPACES:
        t0 = time.time()
        hits = [h for u in comparable for h in placebo_facet_share(per_user[u][sp]["P"], method)]
        share[sp] = float(np.mean(hits)) if hits else float("nan")
        print(f"pooled placebo share with >=1 facet [{sp}]: {share[sp]:.3f} over {len(hits)} runs ({time.time() - t0:.0f}s)")
    c1 = comparable and wins > len(comparable) / 2
    c2 = share["keywords"] <= SHARE_MAX
    print(f"\ncriterion 1: keywords score >= genome in {wins}/{len(comparable)} comparable exports -> {'ok' if c1 else 'no'}")
    print(f"criterion 2: keywords placebo share {share['keywords']:.3f} <= {SHARE_MAX} -> {'ok' if c2 else 'no'}")
    verdict = "keywords" if (c1 and c2) else "genome"
    print(f"VERDICT: primary space = {verdict}")
    if a.out:
        Path(a.out).write_text(json.dumps({"method": method, "comparable": comparable, "wins": wins, "share": share, "verdict": verdict,
                                           "users": {u: {sp: ({k: v for k, v in r.items() if k != "P"} | {"n": r["P"]["n"], "scope": r["P"]["scope"]} if r else None)
                                                         for sp, r in d.items()} for u, d in per_user.items()}}, indent=1))


if __name__ == "__main__":
    main()
