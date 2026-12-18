"""Deterministic descriptive facts about a viewer, each against themselves (no population comparison).

Separates what the person chooses to watch (vs the catalog) from what they like among what they watched
(ranks inside their own ratings). Every fact carries its supporting films and, when it compares two groups,
a bootstrap 95% CI. All randomness comes from one seeded generator.
"""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl

from contracts.schemas import EvidenceFact, EvidenceFilm, HistoryItem, ViewerEvidence, WatchlistItem
from ml.engine.catalog import Catalog
from ml.engine.film_extras import load_extras

MIN_PREVIOUS = 20  # below this many films the previous stage is not compared
MAX_FILMS = 20
MIN_SIDE = 10  # fewest values per group for a bootstrap comparison
CHOICE_MIN_VOTES = 1000  # same filter on both sides of the catalog contrast
DECADES = ("<1960", "1960-79", "1980-99", "2000-09", "2010-19", ">=2020")
_DECADE_EDGES = [1960, 1980, 2000, 2010, 2020]
SCALAR_FEATURES = {"votes_pct": np.median, "runtime": np.median, "franchise": np.mean}


def _months_back(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 - months, 12)
    day = min(d.day, [31, 29 if y % 4 == 0 and (y % 100 or y % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m])
    return date(y, m + 1, day)


def _r(x, nd: int = 4):
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def _ci(samples: np.ndarray) -> tuple[float, float] | None:
    lo, hi = np.nanpercentile(samples, [2.5, 97.5]) if np.isfinite(samples).any() else (np.nan, np.nan)
    return None if not np.isfinite(lo) else (_r(lo), _r(hi))


def _boot(rng, a: np.ndarray, fn, n_boot: int) -> np.ndarray:
    return fn(a[rng.integers(0, len(a), (n_boot, len(a)))], axis=1)


def _excludes_zero(ci) -> bool:
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


def _ranks(x: np.ndarray) -> np.ndarray:
    s = np.sort(x)
    return (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right") + 1) / 2


def _film(r: dict) -> EvidenceFilm:
    review = (r["review"] or "").strip()
    return EvidenceFilm(tconst=r["tconst"], rating=r["rating"], watched_date=r["date"], quote=review[:280] or None)


def _fact(id_: str, kind: str, values: dict, n: int, recs: list[dict], ci=None) -> EvidenceFact:
    return EvidenceFact(id=id_, kind=kind, values=values, n=n, ci=ci, films=[_film(r) for r in recs[:MAX_FILMS]])


def _recent(recs: list[dict], k: int = 6) -> list[dict]:
    return sorted((r for r in recs if r["date"]), key=lambda r: r["date"], reverse=True)[:k]


def _rank_key(r: dict):  # ties: liked first, then reviewed, then more recent
    return (not r["liked"], not (r["review"] or "").strip(), -(r["date"].toordinal() if r["date"] else 0))


# ---------- catalog features ----------

def _catalog_features(cat: Catalog, extras: pl.DataFrame) -> dict[str, np.ndarray | None]:
    df, n = cat.df, cat.df.height
    num = lambda c: df[c].cast(pl.Float64).fill_null(np.nan).to_numpy() if c in df.columns else None  # noqa: E731
    year, votes, runtime = num("year"), num("num_votes"), num("runtime_minutes")
    feats: dict[str, np.ndarray | None] = {"year": year, "votes": votes, "runtime": runtime, "decade": None,
                                           "english": None, "votes_pct": None, "franchise": None, "lang": None}
    if year is not None:
        feats["decade"] = np.where(np.isnan(year), -1, np.digitize(np.nan_to_num(year), _DECADE_EDGES))
    if "original_language" in df.columns:
        lang = np.array(df["original_language"].to_list(), dtype=object)
        feats["lang"] = lang
        feats["english"] = np.where(lang == None, np.nan, (lang == "en").astype(float))  # noqa: E711
    if votes is not None:
        ok_v = np.isfinite(votes)
        s = np.sort(votes[ok_v])
        pct = (np.searchsorted(s, votes, "left") + np.searchsorted(s, votes, "right")) / 2 / max(len(s), 1)
        feats["votes_pct"] = np.where(ok_v, pct, np.nan)
    if "collection" in extras.columns:
        in_f = set(extras.filter(pl.col("collection").is_not_null())["tconst"].to_list())
        feats["franchise"] = np.array([float(t in in_f) for t in df["tconst"]])
    return feats


def _top_langs(lang: np.ndarray) -> list[list]:
    c = Counter(x for x in lang if x)
    tot = sum(c.values()) or 1
    return [[k, _r(v / tot)] for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]


def _decade_shares(codes: np.ndarray) -> np.ndarray:
    return np.array([(codes == k).mean() if len(codes) else np.nan for k in range(6)])


# ---------- facts ----------

def _calibration(recs: list[dict]) -> dict:
    rated = np.array([r["rating"] for r in recs if r["rating"] is not None])
    counts = {str(k / 2): int((rated == k / 2).sum()) for k in range(1, 11)}
    return {"n_films": len(recs), "n_rated": len(rated), "mean": _r(rated.mean()) if len(rated) else None,
            "median": _r(np.median(rated)) if len(rated) else None, "std": _r(rated.std()) if len(rated) else None,
            "counts": counts, "share_unrated": _r(1 - len(rated) / len(recs)),
            "share_liked": _r(sum(r["liked"] for r in recs) / len(recs))}


def _e1(cur, prev, rng, n_boot) -> list[EvidenceFact]:
    out = []
    for name, recs in (("current", cur), ("previous", prev)):
        if recs:
            v = _calibration(recs)
            out.append(_fact(f"E1.calibration.{name}", "calibration", v, v["n_rated"], _recent(recs)))
    rc = np.array([r["rating"] for r in cur if r["rating"] is not None])
    rp = np.array([r["rating"] for r in prev if r["rating"] is not None])
    if len(rp) >= MIN_PREVIOUS and len(rc) >= MIN_PREVIOUS:
        diff = rc.mean() - rp.mean()
        ci = _ci(_boot(rng, rc, np.mean, n_boot) - _boot(rng, rp, np.mean, n_boot))
        out.append(_fact("E1.calibration.shift", "calibration",
                         {"mean_current": _r(rc.mean()), "mean_previous": _r(rp.mean()), "diff": _r(diff),
                          "significant": _excludes_zero(ci)}, len(rc) + len(rp), _recent(cur), ci))
    return out


def _e3(cur) -> list[EvidenceFact]:
    rated = [r for r in cur if r["rating"] is not None]
    if len(rated) < 10:
        return []
    med = float(np.median([r["rating"] for r in rated]))
    fav = sorted((r for r in rated if r["rating"] > med), key=lambda r: (-r["rating"], *_rank_key(r)))[:8]
    rej = sorted((r for r in rated if r["rating"] < med), key=lambda r: (r["rating"], *_rank_key(r)))[:5]
    out = [_fact("E3.favorites", "extremes", {"stage_median": _r(med)}, len(fav), fav)] if fav else []
    if rej:
        out.append(_fact("E3.rejections", "extremes", {"stage_median": _r(med)}, len(rej), rej))
    return out


def _stage_rows(recs) -> np.ndarray:
    return np.array([r["row"] for r in recs if r["row"] is not None], dtype=int)


def _e4(cur, prev, cat, feats, rng, n_boot) -> list[EvidenceFact]:
    rc, rp = _stage_rows(cur), _stage_rows(prev)
    out = []
    ok = lambda k: feats.get(k) is not None  # noqa: E731
    cur_c = [r for r in cur if r["row"] is not None]
    # (a) drift: current vs previous
    if len(rc) >= MIN_SIDE and len(rp) >= MIN_PREVIOUS:
        if ok("decade"):
            c, p = feats["decade"][rc], feats["decade"][rp]
            c, p = c[c >= 0], p[p >= 0]
            if len(c) >= MIN_SIDE and len(p) >= MIN_SIDE:
                oh = lambda x: np.eye(6)[x]  # noqa: E731
                d = _boot(rng, oh(c), lambda a, axis: a.mean(axis=axis), n_boot) - _boot(rng, oh(p), lambda a, axis: a.mean(axis=axis), n_boot)
                lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
                sig = [DECADES[k] for k in range(6) if lo[k] > 0 or hi[k] < 0]
                out.append(_fact("E4.drift.decade", "drift", {
                    "buckets": list(DECADES), "current": [_r(x) for x in _decade_shares(c)],
                    "previous": [_r(x) for x in _decade_shares(p)],
                    "diff": [_r(x) for x in _decade_shares(c) - _decade_shares(p)],
                    "diff_ci": [[_r(a), _r(b)] for a, b in zip(lo, hi)], "significant": bool(sig),
                    "significant_buckets": sig}, len(c) + len(p), _recent(cur_c)))
        scalars = {"language": ("english", np.mean), **{k: (k, f) for k, f in SCALAR_FEATURES.items()}}
        for name, (key, fn) in scalars.items():
            if not ok(key):
                continue
            c, p = feats[key][rc], feats[key][rp]
            c, p = c[np.isfinite(c)], p[np.isfinite(p)]
            if len(c) < MIN_SIDE or len(p) < MIN_SIDE:
                continue
            ci = _ci(_boot(rng, c, fn, n_boot) - _boot(rng, p, fn, n_boot))
            v = {"stat": "share" if fn is np.mean else "median", "current": _r(fn(c)), "previous": _r(fn(p)),
                 "diff": _r(fn(c) - fn(p)), "significant": _excludes_zero(ci)}
            if name == "language" and ok("lang"):
                v["top_languages_current"], v["top_languages_previous"] = _top_langs(feats["lang"][rc]), _top_langs(feats["lang"][rp])
            out.append(_fact(f"E4.drift.{name}", "drift", v, len(c) + len(p), _recent(cur_c), ci))
    # (b) choice: current stage vs catalog baseline (>= 1000 votes, same year span)
    if ok("year") and ok("votes"):
        rc = rc[np.nan_to_num(feats["votes"][rc]) >= CHOICE_MIN_VOTES]
    if len(rc) >= MIN_SIDE and ok("year") and ok("votes"):
        yrs = feats["year"][rc]
        yrs = yrs[np.isfinite(yrs)]
        lo_y, hi_y = np.percentile(yrs, [5, 95]) if len(yrs) else (np.nan, np.nan)
        base = (feats["votes"] >= CHOICE_MIN_VOTES) & (feats["year"] >= lo_y) & (feats["year"] <= hi_y) if len(yrs) else None
        if base is not None and base.sum() >= 50:
            if ok("decade"):
                c = feats["decade"][rc]
                c = c[c >= 0]
                bs = _decade_shares(feats["decade"][base])
                oh = np.eye(6)[c]
                d = _boot(rng, oh, lambda a, axis: a.mean(axis=axis), n_boot) - bs
                lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
                sig = [DECADES[k] for k in range(6) if lo[k] > 0 or hi[k] < 0]
                out.append(_fact("E4.choice.decade", "choice", {
                    "buckets": list(DECADES), "user": [_r(x) for x in _decade_shares(c)], "catalog": [_r(x) for x in bs],
                    "diff": [_r(x) for x in _decade_shares(c) - bs], "diff_ci": [[_r(a), _r(b)] for a, b in zip(lo, hi)],
                    "significant": bool(sig), "significant_buckets": sig, "baseline_n": int(base.sum())}, len(c), _recent(cur_c)))
            scalars = {"language": ("english", np.mean), **{k: (k, f) for k, f in SCALAR_FEATURES.items()}}
            for name, (key, fn) in scalars.items():
                if not ok(key):
                    continue
                c, b = feats[key][rc], feats[key][base]
                c, b = c[np.isfinite(c)], b[np.isfinite(b)]
                if len(c) < MIN_SIDE or len(b) < 50:
                    continue
                ci = _ci(_boot(rng, c, fn, n_boot) - fn(b))
                v = {"stat": "share" if fn is np.mean else "median", "user": _r(fn(c)), "catalog": _r(fn(b)),
                     "diff": _r(fn(c) - fn(b)), "significant": _excludes_zero(ci), "baseline_n": int(base.sum())}
                if name == "language" and ok("lang"):
                    v["top_languages_user"], v["top_languages_catalog"] = _top_langs(feats["lang"][rc]), _top_langs(feats["lang"][base])
                out.append(_fact(f"E4.choice.{name}", "choice", v, len(c), _recent(cur_c), ci))
    return out


def _e7(cur, cat, rng, n_boot) -> list[EvidenceFact]:
    df = cat.df
    if not {"num_votes", "average_rating"} <= set(df.columns):
        return []
    rows = []
    for r in cur:
        if r["rating"] is None or r["row"] is None:
            continue
        nv, ar = df["num_votes"][r["row"]], df["average_rating"][r["row"]]
        if nv is not None and ar is not None and nv >= 5000:
            rows.append((r, float(ar)))
    if len(rows) < 8:
        return []
    own = np.array([r["rating"] for r, _ in rows])
    imdb = np.array([a for _, a in rows])
    pct = (_ranks(imdb) - 0.5) / len(rows)
    gaps = own - np.quantile(own, pct)
    title = df["title"] if "title" in df.columns else None

    def item(k):
        r = rows[k][0]
        return {"tconst": r["tconst"], "title": str(title[r["row"]])[:60] if title is not None else None,
                "rating": r["rating"], "imdb": _r(imdb[k], 1), "expected": _r(own[k] - gaps[k], 2), "gap": _r(gaps[k], 2)}

    out = []
    for name, mask, sign in (("above", gaps >= 1.0, -1), ("below", gaps <= -1.0, 1)):
        ks = sorted(np.flatnonzero(mask), key=lambda k: (sign * gaps[k], rows[k][0]["tconst"]))[:5]
        if ks:
            out.append(_fact(f"E7.{name}_consensus", "consensus", {"gaps": [item(k) for k in ks], "min_votes": 5000},
                             len(ks), [rows[k][0] for k in ks]))
    rx, ry = _ranks(own), _ranks(imdb)
    pear = lambda x, y: ((x - x.mean(-1, keepdims=True)) * (y - y.mean(-1, keepdims=True))).sum(-1) / np.sqrt(  # noqa: E731
        ((x - x.mean(-1, keepdims=True)) ** 2).sum(-1) * ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1))
    with np.errstate(all="ignore"):
        rho = pear(rx, ry)
        idx = rng.integers(0, len(rows), (n_boot, len(rows)))
        boots = pear(rx[idx], ry[idx])
    if np.isfinite(rho):
        out.append(_fact("E7.agreement", "consensus", {"spearman": _r(rho), "informational": True}, len(rows),
                         _recent([r for r, _ in rows]), _ci(boots)))
    return out


E7_STAGE_MIN = 20  # rated films with >=5000 votes needed per group
E7_CHANGE_MIN = 0.15  # |current - previous| needed (besides a CI excluding 0) to call the change significant


def _pear(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc, yc = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    return (xc * yc).sum(-1) / np.sqrt((xc ** 2).sum(-1) * (yc ** 2).sum(-1))


def _e7_by_stage(groups: dict[str, list[dict]], cat: Catalog, seed: int, n_boot: int) -> list[EvidenceFact]:
    """Spearman vs IMDb average_rating (>=5000 votes) per stage group, with the current-vs-previous change."""
    df = cat.df
    if not {"num_votes", "average_rating"} <= set(df.columns):
        return []
    rng = np.random.default_rng([seed, 7])
    stats: dict[str, dict] = {}
    skipped: dict[str, int] = {}
    rows_by: dict[str, list[tuple[dict, float]]] = {}
    for name, recs in groups.items():
        rows = []
        for r in recs:
            if r["rating"] is None or r["row"] is None:
                continue
            nv, ar = df["num_votes"][r["row"]], df["average_rating"][r["row"]]
            if nv is not None and ar is not None and nv >= 5000:
                rows.append((r, float(ar)))
        if len(rows) < E7_STAGE_MIN:
            skipped[name] = len(rows)
            continue
        rx = _ranks(np.array([r["rating"] for r, _ in rows]))
        ry = _ranks(np.array([a for _, a in rows]))
        with np.errstate(all="ignore"):
            rho = float(_pear(rx, ry))
            idx = rng.integers(0, len(rows), (n_boot, len(rows)))
            boots = _pear(rx[idx], ry[idx])
        if not np.isfinite(rho):
            skipped[name] = len(rows)
            continue
        ci = _ci(boots)
        stats[name] = {"spearman": _r(rho), "ci": list(ci) if ci else None, "n": len(rows)}
        rows_by[name] = rows
    values: dict = {"min_films": E7_STAGE_MIN, "min_votes": 5000, "skipped": skipped, **stats}
    if "current" in stats and "previous" in stats:
        # independent resamples of each group; recomputed from the stored ranks for determinism
        def boot(name):
            rows = rows_by[name]
            rx = _ranks(np.array([r["rating"] for r, _ in rows]))
            ry = _ranks(np.array([a for _, a in rows]))
            idx = rng.integers(0, len(rows), (n_boot, len(rows)))
            with np.errstate(all="ignore"):
                return _pear(rx[idx], ry[idx])
        diff = boot("current") - boot("previous")
        change = _r(stats["current"]["spearman"] - stats["previous"]["spearman"])
        cci = _ci(diff)
        values["change"] = {"value": change, "ci": list(cci) if cci else None,
                            "significant": bool(_excludes_zero(cci) and abs(change) >= E7_CHANGE_MIN)}
    if not stats:
        return []
    recs_all = [r for rows in rows_by.values() for r, _ in rows]
    return [_fact("E7.agreement_by_stage", "consensus", values, sum(s["n"] for s in stats.values()),
                  _recent(recs_all))]


def _bursts(items: list[tuple[date, dict]], window: int = 30) -> list[tuple[list[dict], date, date]]:
    items = sorted(items, key=lambda x: (x[0], x[1]["tconst"]))
    spans: list[list[int]] = []
    for i in range(len(items)):
        j = i
        while j + 1 < len(items) and (items[j + 1][0] - items[i][0]).days <= window:
            j += 1
        if j - i + 1 >= 3 and (not spans or i > spans[-1][1]):  # windows never chain past `window` days
            spans.append([i, j])
    return [([x[1] for x in items[a:b + 1]], items[a][0], items[b][0]) for a, b in spans]


def _credit_lists(df: pl.DataFrame, col: str, row: int) -> list:
    if col not in df.columns:
        return []
    v = df[col][row]
    return [] if v is None else list(v)


def _e8(history, cat, extras, stage_start: date | None = None) -> list[EvidenceFact]:
    out = []
    rew = [r for r in history if r["rewatch"]]
    if rew:
        out.append(_fact("E8.rewatches", "obsession", {"count": len(rew), "tconsts": [r["tconst"] for r in rew[:MAX_FILMS]],
                                                          "count_current_stage": sum(1 for r in rew if r["date"] and (stage_start is None or r["date"] >= stage_start))},
                         len(rew), sorted(rew, key=lambda r: r["date"] or date.min, reverse=True)))
    coll = dict(extras.filter(pl.col("collection").is_not_null()).select("tconst", "collection").iter_rows()) if "collection" in extras.columns else {}
    groups: dict[tuple[str, str], list] = defaultdict(list)
    names: dict[tuple[str, str], str] = {}
    for r in history:
        if not r["date"] or r["row"] is None:
            continue
        if r["tconst"] in coll:
            groups[("collection", coll[r["tconst"]])].append((r["date"], r))
            names[("collection", coll[r["tconst"]])] = coll[r["tconst"]]
        ids, nm = _credit_lists(cat.df, "director_ids", r["row"]), _credit_lists(cat.df, "director_names", r["row"])
        for k, d in enumerate(ids):
            groups[("director", d)].append((r["date"], r))
            names[("director", d)] = nm[k] if k < len(nm) else d
    found, seen = [], set()
    for key, items in groups.items():
        if len(items) < 3:
            continue
        for films, start, end in _bursts(items):
            sig = frozenset(f["tconst"] for f in films)
            if sig not in seen:
                seen.add(sig)
                found.append((key, films, start, end))
    found.sort(key=lambda x: (-len(x[1]), x[2], x[0]))
    found = found[:10]
    if found:
        bursts = [{"type": k[0], "name": names[k][:60], "count": len(f), "start": s.isoformat(), "end": e.isoformat(),
                   "in_current_stage": stage_start is None or s >= stage_start, "tconsts": [x["tconst"] for x in f[:8]]} for k, f, s, e in found]
        out.append(_fact("E8.bursts", "obsession", {"bursts": bursts}, len(found), [x for _, f, _, _ in found for x in f]))
    return out


def _e10(history, watchlist, ref, cat, extras) -> list[EvidenceFact]:
    if ref is None:
        return []
    start = _months_back(ref, 12)
    dated = [w for w in watchlist if w.added]
    recent = [w for w in dated if start < w.added <= ref]
    if len(recent) < 30:
        return []
    older = [w for w in dated if w.added <= start]
    df = cat.df

    def profile(ws):
        rows = [cat.idx[w.tconst] for w in ws if w.tconst in cat.idx]
        yrs = np.array([df["year"][i] for i in rows if df["year"][i] is not None], dtype=float) if "year" in df.columns else np.array([])
        if not len(yrs):
            return {"n": len(ws), "decade_shares": None, "median_year": None}
        return {"n": len(ws), "decade_shares": [_r(x) for x in _decade_shares(np.digitize(yrs, _DECADE_EDGES))],
                "median_year": _r(np.median(yrs), 1)}

    out = [_fact("E10.recent_adds", "watchlist", {"buckets": list(DECADES), "recent": profile(recent), "older": profile(older)},
                 len(recent), [])]
    coll = dict(extras.filter(pl.col("collection").is_not_null()).select("tconst", "collection").iter_rows()) if "collection" in extras.columns else {}

    def links(t):
        i = cat.idx.get(t)
        toks = {f"c:{coll[t]}"} if t in coll else set()
        if i is not None:
            toks |= {f"d:{x}" for x in _credit_lists(df, "director_ids", i)} | {f"w:{x}" for x in _credit_lists(df, "writer_ids", i)}
        return toks

    films = sorted(((r["date"], r) for r in history if r["date"]), key=lambda x: x[0])
    ords = [d.toordinal() for d, _ in films]
    holes: dict[str, list[str]] = defaultdict(list)
    for w in dated:
        lw = links(w.tconst)
        if not lw:
            continue
        for _, r in films[bisect_left(ords, (w.added - timedelta(days=3)).toordinal()):bisect_right(ords, w.added.toordinal())]:
            if r["tconst"] != w.tconst and lw & links(r["tconst"]):
                holes[r["tconst"]].append(w.tconst)
    if holes:
        by_t = {r["tconst"]: r for _, r in films}
        ex = sorted(holes.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:10]
        out.append(_fact("E10.rabbit_holes", "watchlist",
                         {"count": sum(len(v) for v in holes.values()), "n_films": len(holes),
                          "examples": [{"watched": k, "added": v[:5]} for k, v in ex]},
                         len(holes), [by_t[k] for k, _ in ex]))
    return out


def history_as_of(history: list[HistoryItem], as_of: date | None) -> list[HistoryItem]:
    """Time machine: the history as the profile held it at `as_of` (no future diary dates)."""
    if as_of is None:
        return list(history)
    out = []
    for h in history:
        known = min(filter(None, (h.watched_date, h.logged_date)), default=None)
        if known is not None and known > as_of:
            continue
        if h.watched_date is not None and h.watched_date > as_of:  # watched again later: earlier date not kept
            h = replace(h, watched_date=None, rewatch=False)
        out.append(h)
    return out


def build_evidence(history: list[HistoryItem], watchlist: list[WatchlistItem], cat: Catalog, *,
                   cut: date | None = None, as_of: date | None = None,
                   extras: pl.DataFrame | None = None, seed: int = 0, n_boot: int = 1000) -> ViewerEvidence:
    rng = np.random.default_rng(seed)
    if extras is None:
        extras = load_extras(cat.data_dir) if cat.data_dir else pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})
    history = history_as_of(history, as_of)
    # Only diary dates place a film in time: logged_date of a film without a diary entry is usually a bulk
    # back-fill day (measured 17/12: 20-75% of each export, up to ~150 films on one day), not a viewing.
    recs = [{"tconst": h.tconst, "rating": h.rating, "date": h.watched_date,
             "review": h.review, "liked": h.liked, "rewatch": h.rewatch, "row": cat.idx.get(h.tconst)}
            for h in history]
    if as_of is not None:
        watchlist = [w for w in watchlist if w.added is not None and w.added <= as_of]
    dated = [r for r in recs if r["date"]]
    ref = as_of or max((r["date"] for r in dated), default=None)
    if ref is None and as_of is None:
        ref = max((w.added for w in watchlist if w.added), default=None)
    start = cut if cut is not None else (_months_back(ref, 18) if ref else None)
    cur = [r for r in dated if start is not None and r["date"] >= start]
    prev = [r for r in dated if start is not None and r["date"] < start]
    if len(prev) < MIN_PREVIOUS:
        prev_cmp = []
    else:
        prev_cmp = prev
    feats = _catalog_features(cat, extras)

    rule = "cut" if cut is not None else "fallback_18m"
    summary = {"n_history": len(recs), "n_dated": len(dated), "n_without_diary_date": len(recs) - len(dated), "n_rated": sum(r["rating"] is not None for r in recs),
               "n_reviews": sum(len((r["review"] or "").strip()) >= 100 for r in recs), "stage_rule": rule,
               "stage_start": start.isoformat() if start else None, "n_current": len(cur), "n_previous": len(prev),
               "ref_date": ref.isoformat() if ref else None}
    facts = [_fact("E0.summary", "summary", summary, len(recs), [])]
    facts += _e1(cur, prev_cmp, rng, n_boot)
    facts += _e3(cur)
    facts += _e4(cur, prev_cmp, cat, feats, rng, n_boot)
    facts += _e7(cur, cat, rng, n_boot)
    facts += _e7_by_stage({"current": cur, "previous": prev, "undated": [r for r in recs if not r["date"]]},
                          cat, seed, n_boot)
    facts += _e8(recs, cat, extras, start)
    facts += _e10(recs, watchlist, ref, cat, extras)
    return ViewerEvidence(n_history=len(recs), cut_date=cut, cut_confirmed=False, facts=facts[:120])
