"""E5 (taste) and E6 (surprises): what one viewer likes among what they watched, compared only with themselves.

Genome components come from a PCA fitted once over the real-genome part of the catalog (not per user). Per viewer:
step 1 correlates (Spearman) their own rating ranks with each component, with a
permutation p-value and Benjamini-Hochberg control; step 2 refits the survivors in a Ridge with controls
(IMDb consensus, decade, runtime) and keeps only facets whose sign agrees and whose partial CI excludes 0.
Imputed genome rows are never used. All randomness is seeded.
"""

import weakref
from datetime import date

import numpy as np
import polars as pl
import scipy.sparse
import scipy.sparse.linalg

from contracts.schemas import EvidenceFact, HistoryItem
from ml.engine.catalog import Catalog
from ml.engine.film_extras import load_extras
from ml.engine.viewer_evidence.base import MAX_FILMS, _ci, _fact, _r

K_COMPONENTS = 25
MIN_N = 60  # fewest rated/hearted real-genome films for any taste fact
BH_Q = 0.10
MIN_DECADE = 5  # decades with fewer films are merged into "other"
TOP_TAGS, BOTTOM_TAGS = 8, 5
N_PLACEBO = 20
PLACEBO_N_PERM = 1000  # placebo shuffles use fewer permutations to bound cost
SURPRISE_Z = 1.5
ALPHAS = np.logspace(-2, 3, 12)
STEP1_METHOD = "spearman"  # "quartile" (top-quartile Cohen's d) | "spearman" (rank correlation); Spearman won D-237 (A), see D-238

KW_MIN_DF = 5  # keywords seen in fewer catalog films are dropped from the vocabulary
KW_MIN_FILMS_KEYWORDS = 5  # a film needs at least this many keywords to enter the keyword space

_PCA_CACHE: dict[tuple[int, str], tuple[weakref.ref, dict | None]] = {}


# ---------- film feature spaces ----------

SPACES = ("genome", "keywords")


def _components(cat: Catalog, space: str = "genome") -> dict | None:
    """Film feature space -> {"scores": (N, K) with NaN where unavailable, "V": (terms, K) loadings,
    "terms": term names, "explained": variance ratios}. Cached per (catalog object, space)."""
    if space not in SPACES:
        raise ValueError(f"unknown space {space!r}; available: {SPACES}")
    return _genome_components(cat) if space == "genome" else _keyword_components(cat)


def _cached(cat: Catalog, space: str, build) -> dict | None:
    key = (id(cat), space)
    hit = _PCA_CACHE.get(key)
    if hit is not None and hit[0]() is cat:
        return hit[1]
    out = build()
    _PCA_CACHE[key] = (weakref.ref(cat, lambda _r, k=key: _PCA_CACHE.pop(k, None)), out)
    return out


def _keyword_components(cat: Catalog) -> dict | None:
    """TF-IDF (binary presence, idf = log(N/df), df >= KW_MIN_DF) of TMDB keywords -> L2 rows -> truncated SVD of K=25
    fitted on films with >= KW_MIN_FILMS_KEYWORDS keywords. Scores are NaN for the other films. Cached per catalog."""
    if "tmdb_keywords" not in cat.df.columns or cat.df.height == 0:
        return None
    return _cached(cat, "keywords", lambda: _build_keywords(cat))


def _build_keywords(cat: Catalog) -> dict | None:
    docs = [sorted({k.strip().lower() for k in (kws or []) if isinstance(k, str) and k.strip()})
            for kws in cat.df["tmdb_keywords"].to_list()]
    n = len(docs)
    counts = {}
    for d in docs:
        for k in d:
            counts[k] = counts.get(k, 0) + 1
    vocab = sorted(k for k, c in counts.items() if c >= KW_MIN_DF)
    n_kw = np.array([len(d) for d in docs])
    fit = np.flatnonzero(n_kw >= KW_MIN_FILMS_KEYWORDS)
    if not vocab or len(fit) < 2:
        return None
    col = {k: j for j, k in enumerate(vocab)}
    idf = np.array([np.log(n / counts[k]) for k in vocab])
    indptr, indices = [0], []
    for d in docs:
        indices += [col[k] for k in d if k in col]
        indptr.append(len(indices))
    X = scipy.sparse.csr_matrix((np.ones(len(indices)), indices, indptr), shape=(n, len(vocab))) @ scipy.sparse.diags(idf)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    X = scipy.sparse.diags(1 / np.where(norm > 0, norm, 1.0)) @ X
    fit = fit[norm[fit] > 0]
    Xf = X[fit].tocsr()
    k = min(K_COMPONENTS, Xf.shape[1] - 1, Xf.shape[0] - 1)
    if k < 1:
        return None
    U, sv, Vt = scipy.sparse.linalg.svds(Xf, k=k, v0=np.ones(min(Xf.shape)) / np.sqrt(min(Xf.shape)))
    order = np.argsort(sv)[::-1]
    sv, V = sv[order], Vt[order].T
    V = V * np.where(V[np.abs(V).argmax(0), np.arange(k)] < 0, -1.0, 1.0)  # largest-|loading| keyword positive
    scores = np.full((n, k), np.nan, dtype=np.float32)
    scores[fit] = (Xf @ V).astype(np.float32)
    explained = sv ** 2 / float(Xf.multiply(Xf).sum())
    return {"V": V, "explained": explained, "scores": scores, "terms": vocab, "n_terms": n_kw}


def _genome_components(cat: Catalog) -> dict | None:
    """PCA of the real-genome rows (numpy, deterministic sign), cached per catalog object."""
    if cat.genome_z is None or getattr(cat, "genome_real", None) is None or not cat.genome_real.any():
        return None
    return _cached(cat, "genome", lambda: _build_genome(cat))


def _build_genome(cat: Catalog) -> dict:
    real = cat.genome_real
    Z = cat.genome_z[real].astype(np.float32)
    mu = Z.mean(0)
    Zc = Z - mu
    k = min(K_COMPONENTS, Zc.shape[1], max(Zc.shape[0] - 1, 1))
    w, V = np.linalg.eigh((Zc.T @ Zc).astype(np.float64) / max(len(Zc) - 1, 1))
    order = np.argsort(w)[::-1][:k]
    V = V[:, order]
    V = V * np.where(V[np.abs(V).argmax(0), np.arange(k)] < 0, -1.0, 1.0)  # largest-|loading| tag positive
    explained = w[order] / w.clip(0).sum()
    scores = np.full((cat.genome_z.shape[0], k), np.nan, dtype=np.float32)
    scores[real] = Zc @ V.astype(np.float32)
    return {"V": V, "explained": explained, "scores": scores, "terms": list(cat.genome_tags)}


# ---------- target ----------

def _midrank_pct(key: np.ndarray) -> np.ndarray:
    s = np.sort(key)
    return ((np.searchsorted(s, key, "left") + np.searchsorted(s, key, "right")) / 2) / len(key)


def _eligible(history: list[HistoryItem], cat: Catalog, stage_start: date | None) -> list[dict]:
    """Rated or hearted films with an effective rating; a heart without rating takes the group's typical hearted rating."""
    recs = []
    for h in history:
        if h.rating is None and not h.liked:
            continue
        d = h.watched_date  # only the diary date places a film in time
        grp = "undated" if d is None else ("cur" if stage_start is None or d >= stage_start else "prev")
        recs.append({"tconst": h.tconst, "rating": h.rating, "liked": bool(h.liked), "date": d, "review": h.review,
                     "row": cat.idx.get(h.tconst), "group": grp})
    for g in {r["group"] for r in recs}:
        grp = [r for r in recs if r["group"] == g]
        rated = [r["rating"] for r in grp if r["rating"] is not None]
        liked_rated = [r["rating"] for r in grp if r["liked"] and r["rating"] is not None]
        fill = float(np.median(liked_rated)) if liked_rated else (float(np.percentile(rated, 75)) if rated else None)
        for r in grp:
            r["eff"] = r["rating"] if r["rating"] is not None else fill
    return [r for r in recs if r["eff"] is not None]


def _target(recs: list[dict]) -> np.ndarray:
    """y = percentile midrank of (rating, liked) lexicographic, computed inside each group (stage) separately."""
    y = np.zeros(len(recs))
    for g in {r["group"] for r in recs}:
        ix = np.array([i for i, r in enumerate(recs) if r["group"] == g])
        eff = np.array([recs[i]["eff"] for i in ix])
        liked = np.array([recs[i]["liked"] for i in ix], dtype=float)
        # dense rank of the rating, then the heart: lexicographic even when an imputed rating falls between half stars
        key = np.unique(eff, return_inverse=True)[1] * 2 + liked
        y[ix] = _midrank_pct(key)
    return y


# ---------- statistics ----------

def _d_from_masks(masks: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Cohen's d of each column of S for many top/rest splits (masks: (B, n) bool). -> (B, K)."""
    n = S.shape[0]
    m = masks.astype(np.float64)
    nt, nr = m.sum(1)[:, None], n - m.sum(1)[:, None]
    tot, tot2 = S.sum(0), (S ** 2).sum(0)
    st, st2 = m @ S, m @ (S ** 2)
    with np.errstate(all="ignore"):
        mt, mr = st / nt, (tot - st) / nr
        vt = (st2 / nt - mt ** 2) * nt / (nt - 1)
        vr = ((tot2 - st2) / nr - mr ** 2) * nr / (nr - 1)
        sp = np.sqrt(((nt - 1) * vt + (nr - 1) * vr) / (nt + nr - 2))
        d = (mt - mr) / sp
    d[((nt < 2) | (nr < 2))[:, 0]] = np.nan
    return d


def _bh(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.minimum.accumulate((p[order] * m / (np.arange(m) + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def _std_ranks(a: np.ndarray) -> np.ndarray:
    """Average-rank transform per column, then centred and scaled to unit norm * sqrt(n) (so a dot / n is Pearson)."""
    from scipy.stats import rankdata
    r = rankdata(a, axis=0).astype(np.float64)
    r -= r.mean(0)
    sd = r.std(0)
    return r / np.where(sd > 1e-12, sd, np.inf)


def _step1(S: np.ndarray, y: np.ndarray, rng, n_perm: int, n_boot: int = 0, method: str | None = None) -> dict:
    method = method or STEP1_METHOD
    n = len(y)
    top = y >= np.quantile(y, 0.75)
    if method == "spearman":
        Zs, zy = _std_ranks(S), _std_ranks(y)
        eff = zy @ Zs / n
        perm = zy[rng.random((n_perm, n)).argsort(1)]
        rp = perm @ Zs / n
        null_stat = rp
        d = eff
    elif method == "quartile":
        d = _d_from_masks(top[None], S)[0]
        eff = d
        perm = top[rng.random((n_perm, n)).argsort(1)]
        null_stat = _d_from_masks(perm, S)
    else:
        raise ValueError(f"unknown step-1 method {method!r}")
    with np.errstate(invalid="ignore"):
        # Per-component null: skewed components at small n do not share a distribution, so pooling is anti-conservative.
        # Resolution comes from n_perm (p floor 1/(1+n_perm)); with n_perm=200 BH over K=25 could never accept anything.
        p = (1 + (np.abs(null_stat) >= np.abs(eff)).sum(0)) / (1 + n_perm)
    p = np.where(np.isfinite(eff), p, 1.0)
    q = _bh(p)
    out = {"d": d, "eff": eff, "method": method, "p": p, "q": q, "survive": np.flatnonzero(q <= BH_Q), "top": top}
    if n_boot:
        boots = np.empty((n_boot, S.shape[1]))
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boots[b] = _d_from_masks(top[idx][None], S[idx])[0] if method == "quartile" else _std_ranks(y[idx]) @ _std_ranks(S[idx]) / n
        out["boots"] = boots
    return out


def _control_matrix(rows: np.ndarray, cat: Catalog) -> np.ndarray:
    df, n = cat.df, len(rows)
    cols = []
    if "average_rating" in df.columns:  # IMDb consensus as a percentile among this viewer's own films
        a = df["average_rating"].cast(pl.Float64).fill_null(np.nan).to_numpy()[rows]
        a = np.where(np.isfinite(a), a, np.nanmedian(a) if np.isfinite(a).any() else 0.0)
        s = np.sort(a)
        cols.append(((np.searchsorted(s, a, "left") + np.searchsorted(s, a, "right")) / 2 / n)[:, None])
    if "year" in df.columns:
        yr = df["year"].cast(pl.Float64).fill_null(np.nan).to_numpy()[rows]
        dec = np.where(np.isfinite(yr), np.floor(np.nan_to_num(yr) / 10), -1).astype(int)
        vals, cnt = np.unique(dec, return_counts=True)
        keep = [v for v, c in zip(vals, cnt) if c >= MIN_DECADE and v >= 0]
        dec = np.where(np.isin(dec, keep), dec, -1)  # -1 = other / unknown
        levels = sorted(set(dec.tolist()))
        if len(levels) > 1:
            ref = max(levels, key=lambda v: (dec == v).sum())  # most common decade is the dropped reference
            cols.append(np.stack([(dec == v).astype(float) for v in levels if v != ref], 1))
    if "runtime_minutes" in df.columns:
        rt = df["runtime_minutes"].cast(pl.Float64).fill_null(np.nan).to_numpy()[rows]
        rt = np.where(np.isfinite(rt), rt, np.nanmedian(rt) if np.isfinite(rt).any() else 0.0)
        cols.append(rt[:, None])
    return np.concatenate(cols, 1) if cols else np.zeros((n, 0))


def _standardize(X: np.ndarray) -> np.ndarray:
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 1e-9, sd, 1.0) * (sd > 1e-9)


def _ridge_gcv(X: np.ndarray, yc: np.ndarray) -> tuple[float, np.ndarray]:
    """Alpha by closed-form leave-one-out over a grid; returns (alpha, LOO residuals at that alpha)."""
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    uy = U.T @ yc
    best = None
    for a in ALPHAS:
        sh = s ** 2 / (s ** 2 + a)
        h = (U ** 2) @ sh
        e = (yc - U @ (sh * uy)) / (1 - h)
        score = float((e ** 2).mean())
        if best is None or score < best[0]:
            best = (score, a, e)
    return float(best[1]), best[2]


def _ridge_beta(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    Xc, yc = X - X.mean(0), y - y.mean()
    return np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)


def _step2(S: np.ndarray, y: np.ndarray, surv: np.ndarray, ctrl: np.ndarray, clusters: np.ndarray, rng, n_boot: int):
    """Ridge of y on survivor components + controls. Partial CI by cluster bootstrap (cluster = franchise).

    Franchise is controlled through the resampling unit, not through a one-hot: most franchises have one or two
    films in a viewer's history, so franchise dummies would be far too sparse to estimate.
    """
    X = _standardize(np.concatenate([S[:, surv], ctrl], 1))
    alpha, loo = _ridge_gcv(X, y - y.mean())
    beta = _ridge_beta(X, y, alpha)[: len(surv)]
    groups = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    boots = np.empty((n_boot, len(surv)))
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots[b] = _ridge_beta(X[idx], y[idx], alpha)[: len(surv)]
    return alpha, beta, boots, loo


def _analyse(S, y, ctrl, clusters, rng, n_perm: int, n_boot: int, with_ci: bool, method: str | None = None) -> dict:
    s1 = _step1(S, y, rng, n_perm, n_boot if with_ci else 0, method)
    res = {"s1": s1, "facets": [], "alpha": None}
    if len(s1["survive"]):
        alpha, beta, boots, loo = _step2(S, y, s1["survive"], ctrl, clusters, rng, n_boot)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        res.update(alpha=alpha, beta=beta, beta_ci=(lo, hi), loo=loo)
        res["facets"] = [int(k) for j, k in enumerate(s1["survive"])
                         if np.sign(beta[j]) == np.sign(s1["eff"][k]) and (lo[j] > 0 or hi[j] < 0)]
    return res


# ---------- facts ----------

def _insufficient(n: int, reason: str, scope: str | None = None) -> list[EvidenceFact]:
    return [_fact("E5.taste.insufficient", "taste", {"n": n, "reason": reason, "min_n": MIN_N, "scope": scope}, n, [])]


def _scope_records(recs: list[dict], comp: dict) -> tuple[list[dict], str]:
    avail = np.isfinite(comp["scores"][:, 0])  # films that exist in this space (real genome / enough keywords)
    ok = [r for r in recs if r["row"] is not None and avail[r["row"]]]
    cur = [r for r in ok if r["group"] == "cur"]
    return (cur, "current_stage") if len(cur) >= MIN_N else (ok, "all")


def taste_facts(history: list[HistoryItem], cat: Catalog, *, stage_start: date | None, extras: pl.DataFrame | None = None,
                seed: int = 0, n_perm: int = 2000, n_boot: int = 500, space: str = "genome",
                step1_method: str | None = None) -> list[EvidenceFact]:
    comp = _components(cat, space)
    if comp is None:
        return _insufficient(0, "no_real_genome" if space == "genome" else "no_keywords")
    recs = _eligible(history, cat, stage_start)
    scope, name = _scope_records(recs, comp)
    if len(scope) < MIN_N:
        return _insufficient(len(scope), "too_few_films_with_real_genome" if space == "genome" else "too_few_films_with_keywords", name)

    if extras is None:
        extras = load_extras(cat.data_dir) if cat.data_dir else pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})
    coll = dict(extras.filter(pl.col("collection").is_not_null()).select("tconst", "collection").iter_rows()) \
        if "collection" in extras.columns else {}
    rows = np.array([r["row"] for r in scope])
    S = comp["scores"][rows].astype(np.float64)
    y = _target(scope)
    ctrl = _control_matrix(rows, cat)
    if space == "keywords":  # editorial volume of keywords must not be read as taste
        ctrl = np.concatenate([ctrl, np.log1p(comp["n_terms"][rows])[:, None]], 1)
    ctrl = _standardize(ctrl)
    clusters = np.array([coll.get(r["tconst"], r["tconst"]) for r in scope])
    clusters = np.unique(clusters, return_inverse=True)[1]
    n = len(scope)

    rng = np.random.default_rng([seed, 5])
    res = _analyse(S, y, ctrl, clusters, rng, n_perm, n_boot, with_ci=True, method=step1_method)
    placebo = [len(_analyse(S, np.random.default_rng([seed, 1000 + s]).permutation(y), ctrl, clusters,
                            np.random.default_rng([seed, 2000 + s]), min(n_perm, PLACEBO_N_PERM), max(n_boot // 2, 100), with_ci=False, method=step1_method)["facets"])
               for s in range(N_PLACEBO)]
    s1 = res["s1"]
    tags = np.array(comp["terms"])
    V = comp["V"]
    hi_y, lo_y = y >= np.quantile(y, 0.75), y <= np.quantile(y, 0.25)
    out = []
    surv_pos = {int(k): j for j, k in enumerate(s1["survive"])}
    for k in res["facets"]:
        j = surv_pos[k]
        likes = s1["eff"][k] > 0
        pool = np.flatnonzero(hi_y if likes else lo_y)
        pick = pool[np.argsort(-S[pool, k], kind="stable")][:8]
        order = np.argsort(-V[:, k])
        values = {
            "sign": "likes" if likes else "repels", "component": int(k), "step1_method": s1["method"],
            **({"d": _r(s1["d"][k])} if s1["method"] == "quartile" else {"r": _r(s1["eff"][k])}),
            "effect_ci": list(_ci(s1["boots"][:, k]) or []), "p": _r(s1["p"][k]), "q": _r(s1["q"][k]),
            "beta": _r(res["beta"][j]), "beta_ci": [_r(res["beta_ci"][0][j]), _r(res["beta_ci"][1][j])],
            "scope": name, "n": n, "space": space, "explained_variance": _r(comp["explained"][k]),
            "pole_note": "sign refers to the side of the positive-loading tags",
            "tags_positive": [str(t) for t in tags[order[:TOP_TAGS]]],
            "tags_negative": [str(t) for t in tags[order[::-1][:BOTTOM_TAGS]]],
        }
        out.append(_fact(f"E5.taste.c{k}", "taste", values, n, [scope[i] for i in pick], ci=_ci(s1["boots"][:, k])))
    out.append(_fact("E5.taste.summary", "taste", {
        "space": space, "components": int(S.shape[1]), "scope": name, "n": n, "n_survived_step1": int(len(s1["survive"])),
        "n_facets": len(res["facets"]), "alpha": _r(res["alpha"]) if res["alpha"] is not None else None,
        "n_facets_placebo": _r(np.mean(placebo)), "share_placebo_with_facets": _r(np.mean(np.array(placebo) > 0)),
        "step1_method": s1["method"], "n_placebo_shuffles": N_PLACEBO, "bh_q": BH_Q, "top_share": _r(s1["top"].mean()),  # ties can push "top quartile" past 25%
        "explained_variance_total": _r(comp["explained"].sum())}, n, []))
    if res["facets"]:
        out += _surprises(scope, y, res["loo"])
    return out


def _surprises(scope: list[dict], y: np.ndarray, loo: np.ndarray) -> list[EvidenceFact]:
    z = loo / (loo.std() or 1.0)
    pos = [i for i in np.argsort(-loo, kind="stable") if z[i] >= SURPRISE_Z][:5]
    neg = [i for i in np.argsort(loo, kind="stable") if z[i] <= -SURPRISE_Z][:5]
    if not pos and not neg:
        return []
    item = lambda i: {"tconst": scope[i]["tconst"], "y": _r(y[i]), "predicted": _r(y[i] - loo[i]),  # noqa: E731
                      "residual": _r(loo[i]), "z": _r(z[i], 2)}
    picked = pos + neg
    return [_fact("E6.surprises", "surprise", {"more_than_expected": [item(i) for i in pos],
                                               "less_than_expected": [item(i) for i in neg], "z_min": SURPRISE_Z},
                  len(picked), [scope[i] for i in picked][:MAX_FILMS])]
