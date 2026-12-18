"""E5.choice: what the viewer chooses to watch, in the same PCA components as E5 taste (D-240).

Viewer films are compared with a catalog baseline reweighted to match the viewer's joint (popularity decile x period)
distribution, so that "watches what is popular / recent" does not show up as a thematic choice.
d_k = (viewer mean - weighted baseline mean) / weighted baseline sd, with a bootstrap CI by franchise cluster.
"""

from datetime import date

import numpy as np
import polars as pl
from scipy.stats import norm

from contracts.schemas import EvidenceFact, HistoryItem
from ml.engine.catalog import Catalog
from ml.engine.film_extras import load_extras
from ml.engine.viewer_evidence.base import _ci, _excludes_zero, _fact, _r

from ml.engine.viewer_evidence.taste import _bh, _components

MIN_N = 60  # amendment to D-240 (was 40): same floor as E5 taste; random viewers: 0.06 with >=1 false component at n=60
D_MIN = 0.3  # Cohen's convention for a small-to-medium effect; fixed before running on real data (D-240)
MAX_COMPONENTS = 4
BH_Q = 0.10  # amendment to D-240: random viewers of 43 films got >=1 false component half of the time without it
TERMS_TOWARD, TERMS_AWAY, N_FILMS = 7, 3, 6
PERIOD_EDGES = (1960, 1980, 1990, 2000, 2010, 2015, 2020)  # <1960, 60-79, 80-89, 90-99, 00-09, 10-14, 15-19, >=2020
N_DECILES = 10

def _insufficient(n: int, scope: str | None) -> list[EvidenceFact]:
    return [_fact("E5.choice.insufficient", "choice", {"n": n, "min_n": MIN_N, "scope": scope}, n, [])]


def _viewer_records(history: list[HistoryItem], cat: Catalog, stage_start: date | None, real: np.ndarray) -> tuple[list[dict], str]:
    seen, recs = set(), []
    for h in history:
        if h.watched_date is None or h.tconst in seen:
            continue
        row = cat.idx.get(h.tconst)
        if row is None or not real[row]:
            continue
        seen.add(h.tconst)
        recs.append({"tconst": h.tconst, "rating": h.rating, "date": h.watched_date, "review": h.review, "row": row})
    cur = [r for r in recs if stage_start is None or r["date"] >= stage_start]
    return cur, recs


def _cells(cat: Catalog, real: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per catalog row: popularity decile (-1 if unknown) and period bin (-1 if unknown)."""
    df = cat.df
    votes = df["num_votes"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    year = df["year"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    lv = np.log10(np.where(votes > 0, votes, np.nan))
    ok = real & np.isfinite(lv)
    edges = np.quantile(lv[ok], np.linspace(0, 1, N_DECILES + 1)[1:-1])
    dec = np.where(np.isfinite(lv), np.searchsorted(edges, lv, "right"), -1)
    per = np.where(np.isfinite(year), np.searchsorted(PERIOD_EDGES, year, "right"), -1)
    return dec, per


def _boot_d(S: np.ndarray, clusters: np.ndarray, mu: np.ndarray, sd: np.ndarray, rng, n_boot: int) -> np.ndarray:
    groups = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    out = np.empty((n_boot, S.shape[1]))
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out[b] = (S[idx].mean(0) - mu) / sd
    return out


def choice_facts(history: list[HistoryItem], cat: Catalog, *, stage_start: date | None, extras: pl.DataFrame | None = None,
                 seed: int = 0, n_boot: int = 1000, space: str = "genome") -> list[EvidenceFact]:
    comp = _components(cat, space)
    if comp is None or not {"num_votes", "year"} <= set(cat.df.columns):
        return _insufficient(0, None)
    # films usable in this space: every component finite (keywords leave NaN rows; genome rows are the real ones)
    real = np.isfinite(comp["scores"]).all(1)
    cur, every = _viewer_records(history, cat, stage_start, real)

    dec, per = _cells(cat, real)
    cell = np.where((dec >= 0) & (per >= 0), dec * 10 + per, -1)
    n_cells = N_DECILES * 10
    own = np.zeros(len(cell), dtype=bool)
    own[[r["row"] for r in every]] = True  # the viewer's own films never enter the baseline
    base_ok = real & ~own & (cell >= 0)
    m = np.bincount(cell[base_ok], minlength=n_cells)

    def usable(recs):
        vc = cell[np.array([r["row"] for r in recs], dtype=int)] if recs else np.zeros(0, int)
        return (vc >= 0) & (m[np.clip(vc, 0, None)] > 0), vc

    # scope is decided after dropping films without a comparable baseline cell
    keep, vcell = usable(cur)
    recs, scope = cur, "current_stage"
    if keep.sum() < MIN_N:
        keep, vcell = usable(every)
        recs, scope = every, "all_dated"
    n_dropped = int((~keep).sum())
    kept = [r for r, k in zip(recs, keep) if k]
    n = len(kept)
    if n < MIN_N:
        return _insufficient(n, scope)

    v = np.bincount(vcell[keep], minlength=n_cells)
    w_cell = np.where(m > 0, v / np.maximum(m, 1), 0.0)
    bidx = np.flatnonzero(base_ok & (w_cell[np.clip(cell, 0, None)] > 0))
    w = w_cell[cell[bidx]]
    w = w / w.sum()
    n_eff = float(1.0 / (w ** 2).sum())  # effective size of the reweighted baseline
    B = comp["scores"][bidx].astype(np.float64)
    mu = w @ B
    sd = np.sqrt(np.maximum(w @ (B - mu) ** 2, 0))
    sd = np.where(sd > 1e-12, sd, np.inf)

    S = comp["scores"][np.array([r["row"] for r in kept])].astype(np.float64)
    d = (S.mean(0) - mu) / sd

    if extras is None:
        extras = load_extras(cat.data_dir) if cat.data_dir else pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})
    coll = dict(extras.filter(pl.col("collection").is_not_null()).select("tconst", "collection").iter_rows()) \
        if "collection" in extras.columns else {}
    clusters = np.unique(np.array([coll.get(r["tconst"], r["tconst"]) for r in kept]), return_inverse=True)[1]
    boots = _boot_d(S, clusters, mu, sd, np.random.default_rng([seed, 40]), n_boot)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    se = boots.std(0)
    p = np.where(np.isfinite(d) & (se > 0), 2 * norm.sf(np.abs(d) / np.where(se > 0, se, 1.0)), 1.0)
    q = _bh(p)

    cand = [k for k in np.argsort(-np.abs(d), kind="stable")
            if np.isfinite(d[k]) and abs(d[k]) >= D_MIN and q[k] <= BH_Q and _excludes_zero(_ci(boots[:, k]))][:MAX_COMPONENTS]
    terms, V = np.array(comp["terms"]), comp["V"]
    out = []
    for k in cand:
        pos = d[k] > 0
        order = np.argsort(-V[:, k] if pos else V[:, k], kind="stable")
        toward, away = [str(t) for t in terms[order[:TERMS_TOWARD]]], [str(t) for t in terms[order[::-1][:TERMS_AWAY]]]
        pick = np.argsort(-S[:, k] if pos else S[:, k], kind="stable")[:N_FILMS]
        values = {"space": space, "component": int(k), "d": _r(d[k]), "ci": list(_ci(boots[:, k]) or []),
                  "q": _r(q[k]), "direction": "toward_positive" if pos else "toward_negative", "terms_toward": toward, "terms_away": away,
                  "n": n, "n_dropped": n_dropped, "scope": scope, "baseline": "popularity_decile_x_period"}
        out.append(_fact(f"E5.choice.c{k}", "choice", values, n, [kept[i] for i in pick], ci=_ci(boots[:, k])))
    out.append(_fact("E5.choice.summary", "choice", {
        "space": space, "n": n, "scope": scope, "n_reported": len(cand), "n_dropped": n_dropped,
        "components": [int(k) for k in cand], "baseline": "popularity_decile_x_period", "bh_q": BH_Q, "baseline_n_eff": _r(n_eff, 1)}, n, []))
    return out
