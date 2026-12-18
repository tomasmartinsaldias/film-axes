"""E11 (D-250): crew whose work the viewer rates above or below their own average, under a rule fixed before running.

Gate: the crew graph (director, writer, cinematographer, editor, composer) must predict the viewer's own percentile
out of fold, above IMDb consensus; otherwise no person is reported. Then people with >= 3 films from >= 2 franchise
units are tested with a shrunken effect, a permutation p with BH, a size floor and a consistency filter.
The D-250 thresholds are the pre-registered ones and define the "firm" tier. D-253 (amendment made after seeing the
data) adds the lower "probable" and "hint" tiers; gate, candidates, effect, p and BH are unchanged.
"""

from datetime import date

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from contracts.schemas import EvidenceFact
from ml.engine.catalog import Catalog
from ml.engine.film_extras import load_extras
from ml.engine.viewer_evidence import taste
from ml.engine.viewer_evidence.base import _fact, _r

ROLE_WEIGHTS = {"director": 1.0, "writer": 0.7, "cinematographer": 0.5, "editor": 0.4, "composer": 0.3}
MIN_N = taste.MIN_N
N_FOLD, N_REP, GATE_ALPHA = 5, 3, 0.05
MIN_FILMS, MIN_UNITS = 3, 2
SHRINK = 3.0
BH_Q = 0.10
MIN_EFFECT = 0.15
MIN_CONSISTENCY = 2 / 3
PROBABLE_Q = 0.35  # D-253
HINT_P = 0.10  # D-253, uncorrected
HINT_EFFECT = 0.10  # D-253
MAX_HINTS = 8  # D-253: hint facts kept, so they never push taste/choice past the 120-fact cap
TIERS = ("firm", "probable", "hint")


def _adjacency(cat: Catalog, rows: np.ndarray) -> np.ndarray:
    A = np.zeros((len(rows), len(rows)))
    for role, w in ROLE_WEIGHTS.items():
        S = cat.credits[role][rows]
        A += w * (S @ S.T).toarray()
    np.fill_diagonal(A, 0)
    return A


def _folds(clusters: np.ndarray, rep: int) -> np.ndarray:
    groups = np.unique(clusters)
    order = np.random.default_rng([7, rep]).permutation(groups)
    fid = {c: i % N_FOLD for i, c in enumerate(order)}
    return np.array([fid[c] for c in clusters])


def _ridge_pred(Xtr, ytr, Xte) -> np.ndarray:
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    yc = ytr - ytr.mean()
    alpha, _ = taste._ridge_gcv(A, yc)
    return B @ np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ yc) + ytr.mean()


def _oof(A, ctrl, y, folds):
    g, c = np.empty_like(y), np.empty_like(y)
    for k in range(N_FOLD):
        te, tr = folds == k, folds != k
        if not te.any():
            continue
        w = A[np.ix_(te, tr)]
        s = w.sum(1)
        g[te] = np.where(s > 0, (w @ y[tr]) / np.where(s > 0, s, 1), y[tr].mean())
        c[te] = _ridge_pred(ctrl[tr], y[tr], ctrl[te])
    return g, c


def _gate_stat(A, ctrl, y, fold_sets) -> float:
    vals = []
    for f in fold_sets:
        g, c = _oof(A, ctrl, y, f)
        with np.errstate(all="ignore"):
            vals.append(spearmanr(g, y - c)[0])
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")


def _gate(A, ctrl, y, clusters, rng, n_perm: int) -> tuple[float, float]:
    fold_sets = [_folds(clusters, r) for r in range(N_REP)]
    obs = _gate_stat(A, ctrl, y, fold_sets)
    if not np.isfinite(obs):
        return obs, 1.0  # nothing to test (e.g. constant y): the gate fails closed
    null = np.array([_gate_stat(A, ctrl, rng.permutation(y), fold_sets) for _ in range(n_perm)])
    against = (null >= obs) | ~np.isfinite(null)  # an undefined permutation counts against the viewer
    return obs, (1 + int(against.sum())) / (1 + n_perm)


def _candidates(cat: Catalog, rows: np.ndarray, units: np.ndarray) -> list[dict]:
    """People with >= MIN_FILMS scope films from >= MIN_UNITS franchise units; one person across roles counts once."""
    by_person: dict[str, dict] = {}
    for role in ROLE_WEIGHTS:
        S = cat.credits[role][rows].tocsc()
        ids = cat.credit_people[role]
        for j in np.flatnonzero(np.diff(S.indptr)):
            p = by_person.setdefault(ids[j], {"films": set(), "roles": []})
            p["films"].update(S.indices[S.indptr[j]:S.indptr[j + 1]].tolist())
            p["roles"].append(role)
    out = []
    for pid, p in by_person.items():
        ix = np.array(sorted(p["films"]))
        if len(ix) >= MIN_FILMS and len(np.unique(units[ix])) >= MIN_UNITS:
            out.append({"person_id": pid, "roles": p["roles"], "ix": ix})
    return out


def _tier(effect: float, p: float, q: float) -> str | None:
    """Exclusive level of a consistent candidate (D-250 "firm"; D-253 "probable" and "hint")."""
    if q <= BH_Q and abs(effect) >= MIN_EFFECT:
        return "firm"
    if q <= PROBABLE_Q and abs(effect) >= MIN_EFFECT:
        return "probable"
    if p <= HINT_P and abs(effect) >= HINT_EFFECT:
        return "hint"
    return None


def _person_step(cands: list[dict], y: np.ndarray, rng, n_perm: int) -> list[dict]:
    """Effect, permutation p, BH, consistency and tier; returns the candidates that reach a tier (unsorted)."""
    if not cands:
        return []
    P = np.zeros((len(cands), len(y)))
    for i, c in enumerate(cands):
        P[i, c["ix"]] = 1.0
    n = P.sum(1)
    effect = P @ (y - 0.5) / (n + SHRINK)
    null = np.stack([P @ (rng.permutation(y) - 0.5) for _ in range(n_perm)]) / (n + SHRINK)
    p = (1 + (np.abs(null) >= np.abs(effect) - 1e-12).sum(0)) / (1 + n_perm)
    q = taste._bh(p)
    med = np.median(y)
    out = []
    for i, c in enumerate(cands):
        above = effect[i] > 0
        yy = y[c["ix"]]
        side = float(np.mean(yy > med) if above else np.mean(yy < med))
        tier = _tier(effect[i], p[i], q[i])
        if tier and side >= MIN_CONSISTENCY - 1e-12:
            out.append({**c, "effect": float(effect[i]), "p": float(p[i]), "q": float(q[i]), "above": bool(above),
                        "tier": tier})
    return out


def _count_tiers(reported: list[dict]) -> dict[str, int]:
    return {t: sum(c["tier"] == t for c in reported) for t in TIERS}


def _names(cat: Catalog) -> dict[str, str]:
    """IMDb person names (D-254) with the catalog's director_names as fallback."""
    df = cat.df
    out = {}
    if "director_ids" not in df.columns or "director_names" not in df.columns:
        return dict(cat.person_names)
    for ids, names in zip(df["director_ids"].to_list(), df["director_names"].to_list()):
        for i, nm in zip(ids or [], names or []):
            if nm:
                out[i] = nm
    out.update(cat.person_names)
    return out


def crew_facts(history, cat: Catalog, *, stage_start: date | None, extras: pl.DataFrame | None = None, seed: int = 0,
               n_perm_gate: int = 100, n_perm: int = 2000, n_placebo: int = 0) -> list[EvidenceFact]:
    def insufficient(n, reason, scope=None, **more):
        return [_fact("E11.insufficient", "crew", {"reason": reason, "min_n": MIN_N, "scope": scope, **more}, n, [])]

    recs = [r for r in taste._eligible(history, cat, stage_start) if r["row"] is not None]
    cur = [r for r in recs if r["group"] == "cur"]
    scope, name = (cur, "current_stage") if len(cur) >= MIN_N else (recs, "all")
    n = len(scope)
    if n < MIN_N:
        return insufficient(n, "too_few_films", name)

    if extras is None:
        extras = load_extras(cat.data_dir) if cat.data_dir else pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})
    coll = dict(extras.filter(pl.col("collection").is_not_null()).select("tconst", "collection").iter_rows()) \
        if "collection" in extras.columns else {}
    rows = np.array([r["row"] for r in scope])
    y = taste._target(scope)
    unit_keys = [coll.get(r["tconst"], r["tconst"]) for r in scope]
    uniq, units = np.unique(unit_keys, return_inverse=True)
    coll_names = set(coll.values())
    is_collection = np.array([k in coll_names for k in uniq])  # a unit is a franchise iff its key is a collection name
    ctrl = taste._standardize(taste._control_matrix(rows, cat))

    gate_rho, gate_p = _gate(_adjacency(cat, rows), ctrl, y, units, np.random.default_rng([seed, 11]), n_perm_gate)
    if not (gate_p < GATE_ALPHA):
        return insufficient(n, "crew_not_predictive", name, gate_rho=_r(gate_rho), gate_p=_r(gate_p))

    cands = _candidates(cat, rows, units)
    reported = _person_step(cands, y, np.random.default_rng([seed, 12]), n_perm)
    summary = {"gate_rho": _r(gate_rho), "gate_p": _r(gate_p), "n_candidates": len(cands), "n_reported": len(reported),
               "n_by_tier": _count_tiers(reported), "scope": name, "n": n}
    if n_placebo > 0:
        null = [_count_tiers(_person_step(cands, np.random.default_rng([seed, 1000 + s]).permutation(y),
                                          np.random.default_rng([seed, 2000 + s]), n_perm)) for s in range(n_placebo)]
        summary.update(placebo_share=_r(np.mean([c["firm"] > 0 for c in null])),  # D-250 (8): firm only
                       placebo_mean_by_tier={t: _r(np.mean([c[t] for c in null])) for t in TIERS}, n_placebo=n_placebo)

    names = _names(cat)  # person_names.parquet (D-254), director_names as fallback; unnamed ids stay None

    def top_franchise(ix) -> str | None:
        """Collection name of the person's largest unit; None if it is a standalone film or has a single film (a tie)."""
        counts = np.bincount(units[ix])
        u = int(counts.argmax())
        return str(uniq[u]) if is_collection[u] and counts[u] >= 2 else None

    out = []
    ranked = sorted(reported, key=lambda c: (TIERS.index(c["tier"]), -abs(c["effect"])))
    n_firm_probable = sum(c["tier"] != "hint" for c in ranked)
    for c in ranked[:n_firm_probable + MAX_HINTS]:
        order = sorted(c["ix"], key=lambda i: y[i] if not c["above"] else -y[i])  # most telling films first
        values = {"person_id": c["person_id"], "name": names.get(c["person_id"]), "roles": c["roles"], "tier": c["tier"],
                  "effect": _r(c["effect"]), "direction": "above" if c["above"] else "below", "n": len(c["ix"]),
                  "p": _r(c["p"]), "q": _r(c["q"]),
                  # descriptive (not a filter, D-251): share of the person's films from their largest franchise unit
                  "top_franchise_share": _r(float(np.bincount(units[c["ix"]]).max() / len(c["ix"]))),
                  "top_franchise": top_franchise(c["ix"])}
        out.append(_fact(f"E11.crew.{c['person_id']}", "crew", values, len(c["ix"]), [scope[i] for i in order]))
    return [*out, _fact("E11.summary", "crew", summary, n, [])]
