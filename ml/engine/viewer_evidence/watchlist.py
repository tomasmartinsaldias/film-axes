"""E10.type: what KIND of film the viewer adds to the watchlist now versus before (D-257).

Same PCA components of the real Tag Genome as E5 taste/choice (taste._components). Recent adds (last 12 months) are
compared with earlier adds on the residual of each component after controlling decade and log(votes) + its square.
Significance: permutation by add DAY (adds of one day move together), BH across components. A placebo that shuffles
the add dates by day gives the share of runs that would still report something. SVD only measures the total shift.
"""

from collections import defaultdict
from datetime import date

import numpy as np
import polars as pl

from contracts.schemas import EvidenceFact, WatchlistItem
from ml.engine.catalog import Catalog
from ml.engine.viewer_evidence.base import _fact, _months_back, _r
from ml.engine.viewer_evidence.taste import MIN_DECADE, _bh, _components

MIN_RECENT = 30
MIN_GROUP = 5  # permutations / placebo draws with fewer adds on either side are discarded
RECENT_MONTHS = 12
N_PERM = 2000
N_PLACEBO = 200
BH_Q = 0.10  # firm (D-257)
BH_Q_PROBABLE = 0.20  # probable (D-259, amends D-257 after seeing the data)
D_MIN = 0.15
PLACEBO_WEAK = 0.10
MAX_COMPONENTS = 6
TERMS_TOWARD, TERMS_AWAY, N_EXAMPLES = 7, 3, 5
N_LABEL_TAGS, N_FILM_TAGS, MIN_LABEL_HITS = 3, 20, 3


def _insufficient(n_recent: int, n_previous: int, reason: str) -> list[EvidenceFact]:
    return [EvidenceFact(id="E10.type_insufficient", kind="watchlist", n=n_recent,
                         values={"reason": reason, "n_recent": n_recent, "n_previous": n_previous, "min_recent": MIN_RECENT})]


def _controls(rows: np.ndarray, cat: Catalog) -> np.ndarray:
    """Intercept, decade dummies (sparse decades pooled) and log10(votes) with its square, over the adds themselves."""
    df = cat.df
    cols = [np.ones((len(rows), 1))]
    year = df["year"].cast(pl.Float64).fill_null(np.nan).to_numpy()[rows]
    dec = np.where(np.isfinite(year), np.floor(np.nan_to_num(year) / 10), -1).astype(int)
    vals, cnt = np.unique(dec, return_counts=True)
    keep = [v for v, c in zip(vals, cnt) if c >= MIN_DECADE and v >= 0]
    dec = np.where(np.isin(dec, keep), dec, -1)
    levels = sorted(set(dec.tolist()))
    if len(levels) > 1:
        ref = max(levels, key=lambda v: (dec == v).sum())
        cols.append(np.stack([(dec == v).astype(float) for v in levels if v != ref], 1))
    votes = df["num_votes"].cast(pl.Float64).fill_null(np.nan).to_numpy()[rows]
    lv = np.log10(np.where(votes > 0, votes, np.nan))
    lv = np.where(np.isfinite(lv), lv, np.nanmedian(lv) if np.isfinite(lv).any() else 0.0)
    z = (lv - lv.mean()) / (lv.std() or 1.0)
    cols.append(np.stack([z, z ** 2], 1))
    return np.concatenate(cols, 1)


def _perm_test(flag_day: np.ndarray, cnt: np.ndarray, sums: np.ndarray, sd: np.ndarray, rng,
               n_perm: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """d per component for the day flags, and its two-sided permutation p (days are shuffled, not films)."""
    n = cnt.sum()
    tot = sums.sum(0)

    def dstat(F):
        nr = F @ cnt
        ok = (nr >= MIN_GROUP) & (n - nr >= MIN_GROUP)
        mr = (F @ sums) / np.maximum(nr, 1)[:, None]
        mp = (tot - F @ sums) / np.maximum(n - nr, 1)[:, None]
        return np.where(ok[:, None], (mr - mp) / sd, np.nan), nr

    d, nr = dstat(flag_day[None, :].astype(float))
    perms = rng.permuted(np.tile(flag_day.astype(float), (n_perm, 1)), axis=1)
    dp, _ = dstat(perms)
    valid = np.isfinite(dp[:, 0])
    ge = (np.abs(dp[valid]) >= np.abs(d[0])[None, :] - 1e-12).sum(0)
    p = (1 + ge) / (1 + valid.sum())
    p = np.where(np.isfinite(d[0]), p, 1.0)
    return d[0], p, int(nr[0]), int(n - nr[0])


def _report(d: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q and the exclusive tiers: firm q <= BH_Q, probable BH_Q < q <= BH_Q_PROBABLE (both with |d| >= D_MIN)."""
    q = _bh(p)
    ok = np.isfinite(d) & (np.abs(d) >= D_MIN)
    return q, np.flatnonzero(ok & (q <= BH_Q)), np.flatnonzero(ok & (q > BH_Q) & (q <= BH_Q_PROBABLE))


def _ranked(d: np.ndarray, firm: np.ndarray, probable: np.ndarray) -> np.ndarray:
    """Firm first, then probable; each by decreasing |d|. The cap MAX_COMPONENTS is applied by the caller."""
    by_abs = lambda ix: ix[np.argsort(-np.abs(d[ix]), kind="stable")]
    return np.concatenate([by_abs(firm), by_abs(probable)])


def analyse(watchlist: list[WatchlistItem], cat: Catalog, *, ref: date | None, seed: int,
            n_perm: int = N_PERM, n_placebo: int = N_PLACEBO) -> dict:
    """All numbers behind the facts (also used by the real-data report)."""
    comp = _components(cat, "genome")
    if comp is None or not {"num_votes", "year"} <= set(cat.df.columns):
        return {"status": "no_genome", "n_recent": 0, "n_previous": 0}
    real = np.isfinite(comp["scores"]).all(1)
    seen, adds, dropped = set(), [], []
    for w in watchlist:
        row = cat.idx.get(w.tconst)
        if w.added is None or w.tconst in seen:
            continue
        if row is None or not real[row]:
            dropped.append(w.added)  # no measured genome: cannot be placed in the components
            seen.add(w.tconst)
            continue
        seen.add(w.tconst)
        adds.append((w.added, w.tconst, row))
    if not adds:
        return {"status": "insufficient", "n_recent": 0, "n_previous": 0, "reason": "no_dated_adds"}
    ref = ref or max(a[0] for a in adds)  # caller passes the diary anchor (same as E10.recent_adds); adds after it still count
    start = _months_back(ref, RECENT_MONTHS)
    n_recent = sum(a[0] > start for a in adds)  # no upper cap: adds after the last diary entry count
    n_prev = len(adds) - n_recent
    if n_recent < MIN_RECENT:
        return {"status": "insufficient", "n_recent": n_recent, "n_previous": n_prev, "reason": "too_few_recent_adds"}
    if n_prev < MIN_GROUP:
        return {"status": "insufficient", "n_recent": n_recent, "n_previous": n_prev, "reason": "too_few_previous_adds"}

    rows = np.array([a[2] for a in adds])
    S = comp["scores"][rows].astype(np.float64)
    X = _controls(rows, cat)
    R = S - X @ np.linalg.lstsq(X, S, rcond=None)[0]
    sd = R.std(0)
    sd = np.where(sd > 1e-12, sd, np.inf)

    days = sorted({a[0] for a in adds})
    di = {x: i for i, x in enumerate(days)}
    day_of = np.array([di[a[0]] for a in adds])
    cnt = np.bincount(day_of, minlength=len(days)).astype(float)
    sums = np.zeros((len(days), R.shape[1]))
    np.add.at(sums, day_of, R)
    flag = np.array([x > start for x in days])

    rng = np.random.default_rng([seed, 100])
    d, p, _, _ = _perm_test(flag, cnt, sums, sd, rng, n_perm)
    q, firm, probable = _report(d, p)
    cand = _ranked(d, firm, probable)
    tier_of = {int(k): "firm" for k in firm} | {int(k): "probable" for k in probable}

    # placebo: the same procedure with the add dates shuffled by day
    null_firm, null_prob = [], []
    prng = np.random.default_rng([seed, 101])
    for _ in range(n_placebo):
        pf = prng.permuted(flag)
        pd_, pp, _, _ = _perm_test(pf, cnt, sums, sd, prng, n_perm)
        _, pf_, pp_ = _report(pd_, pp)
        null_firm.append(len(pf_))
        null_prob.append(len(pp_))
    nf, npb = np.array(null_firm), np.array(null_prob)
    placebo_share = float((nf > 0).mean()) if n_placebo else 0.0  # firm rule: share of runs with >= 1 component
    placebo_share_any = float(((nf + npb) > 0).mean()) if n_placebo else 0.0  # firm or probable
    placebo_mean = {"firm": float(nf.mean()), "probable": float(npb.mean())} if n_placebo else {"firm": 0.0, "probable": 0.0}

    recent_mask = np.array([a[0] > start for a in adds])
    svd = np.asarray(cat.svd, dtype=np.float64)[rows] if cat.svd is not None else None
    shift = None
    if svd is not None:
        ok = np.abs(svd).sum(1) > 0
        a_, b_ = svd[ok & recent_mask], svd[ok & ~recent_mask]
        if len(a_) and len(b_):
            ma, mb = a_.mean(0), b_.mean(0)
            den = np.linalg.norm(ma) * np.linalg.norm(mb)
            shift = float(1 - ma @ mb / den) if den > 0 else None  # cosine distance between mean SVD64 vectors

    terms, V = np.array(comp["terms"]), comp["V"]
    tag_top = np.argsort(-cat.genome_z[rows].astype(np.float32), axis=1, kind="stable")[:, :N_FILM_TAGS]
    comps = []
    for k in cand:
        pos = d[k] > 0
        sign = 1.0 if pos else -1.0
        order = np.argsort(-sign * V[:, k], kind="stable")
        toward = [str(t) for t in terms[order[:TERMS_TOWARD]]]
        away = [str(t) for t in terms[order[::-1][:TERMS_AWAY]]]
        cand_idx = np.flatnonzero(recent_mask)
        pick = cand_idx[np.argsort(-sign * S[cand_idx, k], kind="stable")[:N_EXAMPLES]]
        label_tags = set(order[:N_LABEL_TAGS].tolist())
        hits_ = sum(bool(label_tags & set(tag_top[i].tolist())) for i in pick)
        comps.append({"component": int(k), "d": float(d[k]), "q": float(q[k]), "tier": tier_of[int(k)], "direction": "toward_positive" if pos else "toward_negative",
                      "terms_toward": toward, "terms_away": away, "label_hits": int(hits_),
                      "label_mismatch": bool(hits_ < MIN_LABEL_HITS), "examples": [(adds[i][1], adds[i][0]) for i in pick]})
    n_no_genome = sum(x > start for x in dropped)
    return {"status": "ok", "n_no_genome": n_no_genome, "n_recent": n_recent, "n_previous": n_prev, "components": comps[:MAX_COMPONENTS],
            "n_found": len(cand), "placebo_share": placebo_share, "placebo_share_any": placebo_share_any,
            "placebo_mean_by_tier": placebo_mean, "n_by_tier": {"firm": len(firm), "probable": len(probable)}, "shift_svd": shift, "as_of": ref, "start": start}


def watchlist_type_facts(watchlist: list[WatchlistItem], cat: Catalog, *, ref: date | None = None, seed: int = 0,
                        n_perm: int = N_PERM, n_placebo: int = N_PLACEBO) -> list[EvidenceFact]:
    a = analyse(watchlist, cat, ref=ref, seed=seed, n_perm=n_perm, n_placebo=n_placebo)
    if a["status"] != "ok":
        return _insufficient(a["n_recent"], a["n_previous"], a.get("reason", a["status"]))
    weak = {"firm": a["placebo_share"] > PLACEBO_WEAK, "probable": a["placebo_share_any"] > PLACEBO_WEAK}  # per tier
    out = []
    for c in a["components"]:
        mism = c["label_mismatch"]  # terms do not describe the examples: name the component only with its films
        values = {"space": "genome", "component": c["component"], "tier": c["tier"], "direction": c["direction"], "d": _r(c["d"]), "q": _r(c["q"]),
                  "terms_toward": [] if mism else c["terms_toward"], "terms_away": [] if mism else c["terms_away"],
                  "label_mismatch": mism, "n_recent": a["n_recent"], "n_previous": a["n_previous"], "evidence_weak": weak[c["tier"]]}
        recs = [{"tconst": t, "rating": None, "date": dt, "review": None} for t, dt in c["examples"]]
        out.append(_fact(f"E10.type.c{c['component']}", "watchlist", values, a["n_recent"], recs))
    out.append(_fact("E10.type_summary", "watchlist", {
        "n_reported": len(a["components"]), "n_found": a["n_found"], "placebo_share": _r(a["placebo_share"]),
        "placebo_share_any": _r(a["placebo_share_any"]), "n_by_tier": a["n_by_tier"],
        "placebo_mean_by_tier": {t: _r(v) for t, v in a["placebo_mean_by_tier"].items()}, "evidence_weak": weak, "shift_svd": _r(a["shift_svd"]) if a["shift_svd"] is not None else None,
        "n_recent": a["n_recent"], "n_previous": a["n_previous"], "n_no_genome": a["n_no_genome"], "recent_since": a["start"].isoformat(),
        "bh_q": BH_Q, "bh_q_probable": BH_Q_PROBABLE, "d_min": D_MIN, "n_perm": n_perm, "n_placebo": n_placebo}, a["n_recent"], []))
    return out
