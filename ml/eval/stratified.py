"""Within-popularity-band evaluation (D-133): does a score order films well inside each popularity band, and does
its top 10 pick the bands the person actually loves?

    python -m ml.eval.stratified --step ablation

Candidates are the ones of D-130 (unseen, >= 5,000 votes, real Genome and MovieLens). Picks on the 500 MovieLens
tuning users; the 1,500 are only for the single final report.
"""

import argparse
import json
import logging
import re as regex
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from ml.engine import hybrid_scorer as hs
from ml.engine.catalog import Catalog, load_catalog

from .harness import EvalUser, build_vectors, load_users, ndcg, paired, split_users, top_k

BANDS, CAL_BINS = 10, 5
SEED = 42
MIN_VOTES = 5000
MIN_RELEVANT_CAL = 5
SMOOTH = 0.01
# Reference: best w1 of D-129, and w5 is the crew familiarity of D-135 (the engine since #88). Steps "ablation" and
# "person" in reports/stratified.json were measured before, when w5 = 0.20 was the person affinity of D-121.
BASE = {"w1": 0.3, "w2": 0.40, "w3": 0.12, "w4": 0.0, "w5": 0.10}


class Bands:
    """Popularity bands over the base candidates: BANDS for the percentile, CAL_BINS for calibration."""

    def __init__(self, cat: Catalog, base: np.ndarray):
        lv = np.log(np.maximum(cat.df["num_votes"].to_numpy(), 1))
        self.lv = lv
        self.band = np.digitize(lv, np.quantile(lv[base], np.linspace(0, 1, BANDS + 1)[1:-1]))
        self.cal = np.digitize(lv, np.quantile(lv[base], np.linspace(0, 1, CAL_BINS + 1)[1:-1]))


def base_candidates(cat: Catalog, data_dir: Path = Path("data/artifacts")) -> np.ndarray:
    g = pl.read_parquet(data_dir / "genome_pre2019.parquet", columns=["tconst"])["tconst"]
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


def calibration_fine(picked: list[int], relevant: np.ndarray, bands: "Bands") -> float:
    """KL of calibration() over whatever bins `bands.cal` holds (here, the 20 fine bins of D-136)."""
    if len(relevant) < MIN_RELEVANT_CAL:
        return float("nan")
    n = int(bands.cal.max()) + 1
    p = np.bincount(bands.cal[relevant], minlength=n) / len(relevant)
    q = np.bincount(bands.cal[picked], minlength=n) / len(picked)
    q = (1 - SMOOTH) * q + SMOOTH * p
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / q[nz])).sum())


def percentile_by_band(scores: np.ndarray, cand: np.ndarray, relevant: np.ndarray, bands: Bands) -> np.ndarray:
    """(BANDS,) sum of within-band percentiles of the relevant films of each band, and their count (two rows)."""
    out = np.zeros((2, BANDS))
    for r in relevant:
        b = bands.band[r]
        s = scores[cand & (bands.band == b)]
        out[0, b] += np.mean(s < scores[r]) + 0.5 * np.mean(s == scores[r])
        out[1, b] += 1
    return out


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
        "solo familiaridad": lambda u: hs.familiarity(u.vector, cat),
        "popularidad (votos)": lambda u: cat.df["num_votes"].to_numpy().astype(float),
    }


ROLES = ("director", "writer", "cinematographer", "editor", "composer")
TAU = 2.0  # shrinkage of the person counts, in films


def role_matrices(cat: Catalog, crew_path: Path = Path("data/cache/principals_crew.csv")) -> dict[str, "scipy.sparse.csr_matrix"]:
    """(N, people) 0/1 film-person matrix per role: directors and writers from the catalog, the rest from crew."""
    import scipy.sparse

    def build(pairs: list[tuple[int, str]]):
        people: dict[str, int] = {}
        rows, cols = [], []
        for r, person in dict.fromkeys(pairs):
            rows.append(r)
            cols.append(people.setdefault(person, len(people)))
        return scipy.sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(cat.df.height, len(people)))

    out = {}
    for role, col in (("director", "director_ids"), ("writer", "writer_ids")):
        out[role] = build([(i, p) for i, ids in enumerate(cat.df[col].to_list()) for p in (ids or [])])
    crew = pl.read_csv(crew_path).filter(pl.col("tconst").is_in(list(cat.idx)))
    for role in ROLES[2:]:
        sub = crew.filter(pl.col("role") == role)
        out[role] = build([(cat.idx[t], p) for t, p in sub.select("tconst", "person").iter_rows()])
    return out


def person_signals(u: EvalUser, films, tau: float = TAU) -> dict[str, np.ndarray]:
    """(N,) per film, max over its credited people: familiarity seen/(seen+tau), taste loved/(loved+tau), and the
    loved share among seen, shrunk: loved/(seen+tau)."""
    from .themes import loved_mask

    rows = u.ratings[0]
    loved = rows[loved_mask(u.items)]
    seen_c = np.asarray(films[rows].sum(0)).ravel()
    loved_c = np.asarray(films[loved].sum(0)).ravel() if len(loved) else np.zeros(films.shape[1])
    per = {"fam": seen_c / (seen_c + tau), "gusto": loved_c / (loved_c + tau), "share": loved_c / (seen_c + tau)}
    return {k: np.asarray(films.multiply(v[None, :]).max(1).todense()).ravel() for k, v in per.items()}


def person_step(users: list[EvalUser], cat: Catalog, bands: Bands) -> dict:
    mats = role_matrices(cat)
    cache: dict[int, dict] = {}

    def sig(u: EvalUser) -> dict:
        if u.user_id not in cache:
            cache[u.user_id] = {role: person_signals(u, m) for role, m in mats.items()}
        return cache[u.user_id]

    def combo(u, kind, roles):
        return sum(sig(u)[r][kind] for r in roles) / len(roles)

    dw = ("director", "writer")
    def motor_with(kind, roles, w):
        return lambda u: hs.score(u.vector, cat, weights={**BASE, "w5": 0.0}) + w * combo(u, kind, roles)

    scorers = {"motor": lambda u: hs.score(u.vector, cat, weights=BASE),
               "motor sin persona": lambda u: hs.score(u.vector, cat, weights={**BASE, "w5": 0.0}),
               "solo familiaridad (motor)": lambda u: hs.familiarity(u.vector, cat)}
    for kind in ("fam", "gusto", "share"):
        scorers[f"solo {kind} dir+guion"] = lambda u, k=kind: combo(u, k, dw)
        for role in ROLES:
            scorers[f"solo {kind} {role}"] = lambda u, k=kind, r=role: sig(u)[r][k]
        scorers[f"solo {kind} 5 roles"] = lambda u, k=kind: combo(u, k, ROLES)
    scorers["solo fam+gusto dir+guion"] = lambda u: combo(u, "fam", dw) + combo(u, "gusto", dw)
    for w in (0.1, 0.2, 0.4):
        for kind in ("fam", "gusto", "share"):
            scorers[f"motor + {w} {kind} dir+guion"] = motor_with(kind, dw, w)
            scorers[f"motor + {w} {kind} 5 roles"] = motor_with(kind, ROLES, w)
        scorers[f"motor + {w} fam+gusto dir+guion"] = (
            lambda u, w=w: hs.score(u.vector, cat, weights={**BASE, "w5": 0.0}) + w * (combo(u, "fam", dw) + combo(u, "gusto", dw)) / 2)
    res = run(users, cat, bands, scorers)
    # coverage by band: share of relevant films with someone of the 5 roles seen before, against candidates
    cov = {"relevant": np.zeros(BANDS), "relevant_n": np.zeros(BANDS), "cand": np.zeros(BANDS), "cand_n": np.zeros(BANDS)}
    for u in users:
        has = combo(u, "fam", ROLES) > 0
        for b in range(BANDS):
            r = u.liked[bands.band[u.liked] == b]
            c = u.candidates & (bands.band == b)
            cov["relevant"][b] += has[r].sum(); cov["relevant_n"][b] += len(r)
            cov["cand"][b] += has[c].sum(); cov["cand_n"][b] += c.sum()
    coverage = {"relevant": (cov["relevant"] / np.maximum(cov["relevant_n"], 1)).round(3).tolist(),
                "candidates": (cov["cand"] / np.maximum(cov["cand_n"], 1)).round(3).tolist(),
                "relevant_n": cov["relevant_n"].astype(int).tolist()}
    return {"rows": table(res, "motor"), "coverage_by_band": coverage}




SCENE_RESOLUTIONS = (5.0, 20.0)
MAX_PERSON_FILMS = 60  # people with more films (prolific composers, studio editors) do not link films


def crew_graph(cat: Catalog, mats: dict):
    """(N, N) symmetric film graph: shared people of the 5 roles, each weighing 1/log2(1 + their film count)."""
    import scipy.sparse as sp

    F = sp.hstack([mats[r] for r in ROLES]).tocsc()
    k = np.asarray(F.sum(0)).ravel()
    keep = (k >= 2) & (k <= MAX_PERSON_FILMS)
    F, k = F[:, keep], k[keep]
    W = (F @ sp.diags(1 / np.log2(1 + k)) @ F.T).tocsr()
    W.setdiag(0)
    W.eliminate_zeros()
    return W


def scenes(W, resolution: float, cache_dir: Path = Path("data/artifacts/probes")) -> np.ndarray:
    """(N,) Louvain community per film (seed 42), cached per resolution."""
    import networkx as nx
    import scipy.sparse as sp

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"scenes_crew_r{resolution:g}_n{W.shape[0]}_e{W.nnz}_max{MAX_PERSON_FILMS}.npy"
    if path.exists():
        return np.load(path)
    U = sp.triu(W, 1).tocoo()
    G = nx.Graph()
    G.add_nodes_from(range(W.shape[0]))
    G.add_weighted_edges_from(zip(U.row.tolist(), U.col.tolist(), U.data.tolist()))
    labels = np.full(W.shape[0], -1)
    for i, c in enumerate(nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=SEED)):
        labels[list(c)] = i
    np.save(path, labels)
    return labels


def scene_affinity(rows: np.ndarray, labels: np.ndarray, tau: float = TAU) -> np.ndarray:
    """(N,) tanh of the excess of the person's films in the film's scene over the catalog share, shrunk by tau."""
    if not len(rows):
        return np.zeros(len(labels))
    size = np.bincount(labels)
    got = np.bincount(labels[rows], minlength=len(size))
    expected = len(rows) * size / len(labels)
    return np.tanh((got - expected) / (expected + tau))[labels]


def propagated(rows: np.ndarray, Wn) -> np.ndarray:
    """(N,) share of a film's crew-graph weight that goes to the person's films (row-normalized graph)."""
    v = np.zeros(Wn.shape[0])
    v[rows] = 1
    return Wn @ v


def scenes_step(users: list[EvalUser], cat: Catalog, bands: Bands) -> dict:
    import scipy.sparse as sp

    from .themes import loved_mask

    mats = role_matrices(cat)
    W = crew_graph(cat, mats)
    deg = np.asarray(W.sum(1)).ravel()
    Wn = (sp.diags(1 / np.maximum(deg, 1e-9)) @ W).tocsr()
    labels = {r: scenes(W, r) for r in SCENE_RESOLUTIONS}
    fam5 = lambda u: sum(person_signals(u, mats[r])["fam"] for r in ROLES) / len(ROLES)
    motor = lambda u: hs.score(u.vector, cat, weights={**BASE, "w5": 0.0})
    seen = lambda u: u.ratings[0]
    loved = lambda u: u.ratings[0][loved_mask(u.items)]
    sc = {"motor": lambda u: hs.score(u.vector, cat, weights=BASE),
          "motor + 0.1 fam 5 roles": lambda u: motor(u) + 0.1 * fam5(u)}
    for r, lab in labels.items():
        for kind, rows in (("vistas", seen), ("amadas", loved)):
            sc[f"solo escena r{r:g} {kind}"] = lambda u, lab=lab, f=rows: scene_affinity(f(u), lab)
            for w in (0.05, 0.1, 0.2):
                sc[f"motor+fam + {w} escena r{r:g} {kind}"] = (
                    lambda u, lab=lab, f=rows, w=w: motor(u) + 0.1 * fam5(u) + w * scene_affinity(f(u), lab))
    for kind, rows in (("vistas", seen), ("amadas", loved)):
        sc[f"solo propagación {kind}"] = lambda u, f=rows: propagated(f(u), Wn)
        for w in (0.1, 0.3, 1.0):
            sc[f"motor+fam + {w} propagación {kind}"] = lambda u, f=rows, w=w: motor(u) + 0.1 * fam5(u) + w * propagated(f(u), Wn)
    res = run(users, cat, bands, sc)
    sizes = {f"r{r:g}": {"scenes": int((np.bincount(l) > 1).sum()), "median_size": float(np.median(np.bincount(l)[np.bincount(l) > 1]))}
             for r, l in labels.items()}
    return {"rows": table(res, "motor"), "rows_vs_fam": table(res, "motor + 0.1 fam 5 roles"), "scenes": sizes}


def famgrid_step(users: list[EvalUser], cat: Catalog, bands: Bands) -> dict:
    mats = role_matrices(cat)
    cache: dict[int, dict] = {}

    def sig(u, kind):
        if u.user_id not in cache:
            per = [person_signals(u, mats[r]) for r in ROLES]
            cache[u.user_id] = {k: sum(p[k] for p in per) / len(ROLES) for k in ("fam", "gusto")}
        return cache[u.user_id][kind]

    m0 = lambda u: hs.score(u.vector, cat, weights={**BASE, "w5": 0.0})
    sc = {"motor": lambda u: hs.score(u.vector, cat, weights=BASE)}
    for w in (0.025, 0.05, 0.1):
        sc[f"motor + {w} fam"] = lambda u, w=w: m0(u) + w * sig(u, "fam")
        sc[f"motor + {w} (fam + 0.5 gusto)"] = lambda u, w=w: m0(u) + w * (sig(u, "fam") + 0.5 * sig(u, "gusto"))
    res = run(users, cat, bands, sc)
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    by_band = {}
    for name in ("motor", "motor + 0.1 fam"):
        acc = np.zeros((2, BANDS))
        for u in users:
            acc += percentile_by_band(np.asarray(sc[name](u)) + jitter, u.candidates, u.liked, bands)
        by_band[name] = (acc[0] / np.maximum(acc[1], 1)).round(4).tolist()
    by_band["relevant_n"] = acc[1].astype(int).tolist()
    return {"rows": table(res, "motor"), "rows_vs_fam": table(res, "motor + 0.1 fam"), "percentile_by_band": by_band}


CAL_POOL_PER_BIN = 100  # best candidates of each popularity bin that the calibrated list can pick from
CAL_LAMBDAS = (0.3, 0.5, 0.7, 0.9)
CAL_HALF_LIVES = (6, 12, 21)


def target_mix(u, bands: Bands, cat: Catalog, which: str, half_life: float, cal: np.ndarray | None = None) -> np.ndarray:
    """(CAL_BINS,) recency-weighted popularity mix of the person's history: every seen film, or only the loved."""
    from .themes import loved_mask, recency

    items = [h for h in u.items if h.tconst in cat.idx]
    w = recency(items, half_life)
    if which == "amadas":
        keep = loved_mask(items)
        if keep.sum() >= 3:
            items, w = [h for h, k in zip(items, keep) if k], w[keep]
    rows = np.array([cat.idx[h.tconst] for h in items])
    cal = bands.cal if cal is None else cal
    mix = np.bincount(cal[rows], weights=w, minlength=int(cal.max()) + 1)
    return mix / mix.sum()


def calibrated(scores: np.ndarray, cand: np.ndarray, target: np.ndarray, bands: Bands, lam: float,
               k: int = 10, cal: np.ndarray | None = None, directors: list | None = None,
               max_per_director: int | None = None, relevance: str = "minmax") -> list[int]:
    """Greedy calibrated list (Steck 2018): each step adds the film maximizing (1 - lam) * rel - lam * KL(target ||
    q~ of the list with it). rel is the min-max score over the pool (the best films of each bin), or with
    relevance="rank" its rank in the pool scaled to [0, 1] (D-146)."""
    cal = bands.cal if cal is None else cal
    n_bins = len(target)
    pool = []
    for b in range(n_bins):
        rows = np.where(cand & (cal == b))[0]
        pool.extend(rows[np.argsort(-scores[rows])[:CAL_POOL_PER_BIN]])
    pool = np.array(pool)
    s = scores[pool]
    if relevance == "rank":
        rel = np.empty(len(s))
        rel[np.argsort(-s, kind="stable")] = 1 - np.arange(len(s)) / max(len(s) - 1, 1)
    else:
        rel = (s - s.min()) / (s.max() - s.min() + 1e-12)
    bins = cal[pool]
    counts = np.zeros(n_bins)
    taken = np.zeros(len(pool), bool)
    picked = []
    nz = target > 0
    per_director: dict[str, int] = {}
    for _ in range(min(k, len(pool))):
        kl = np.empty(n_bins)
        for b in range(n_bins):
            q = counts.copy()
            q[b] += 1
            q = (1 - SMOOTH) * q / q.sum() + SMOOTH * target
            kl[b] = (target[nz] * np.log(target[nz] / q[nz])).sum()
        obj = np.where(taken, -np.inf, (1 - lam) * rel - lam * kl[bins])
        if max_per_director is not None:
            full = {d for d, c in per_director.items() if c >= max_per_director}
            if full:
                obj = np.where([bool(set(directors[r] or []) & full) for r in pool], -np.inf, obj)
            if not np.isfinite(obj).any():
                break
        i = int(np.argmax(obj))
        if max_per_director is not None:
            for d in directors[pool[i]] or []:
                per_director[d] = per_director.get(d, 0) + 1
        taken[i] = True
        counts[bins[i]] += 1
        picked.append(int(pool[i]))
    return picked


class _U:
    """EvalUser-like adapter for celebrities and exports."""

    def __init__(self, person, cat: Catalog):
        from ml.engine import letterboxd_parser as lp

        self.user_id, self.items, self.candidates = person.name, person.items, person.cand
        self.vector = lp.user_from_history(person.items, [], cat)
        rows = np.array([cat.idx[h.tconst] for h in person.items if h.tconst in cat.idx])
        self.ratings = (rows, None)
        self.liked = np.array(sorted(person.relevant), dtype=int)


def calib_step(users: list[EvalUser], cat: Catalog, bands: Bands, exports_dir: Path, show: str | None) -> dict:
    import scipy.sparse as sp

    from .themes import celebrities, exports, loved_mask

    mats = role_matrices(cat)
    W = crew_graph(cat, mats)
    deg = np.asarray(W.sum(1)).ravel()
    Wn = (sp.diags(1 / np.maximum(deg, 1e-9)) @ W).tocsr()
    fam5 = lambda u: sum(person_signals(u, mats[r])["fam"] for r in ROLES) / len(ROLES)
    base = lambda u: hs.score(u.vector, cat, weights=BASE)  # motor + 0.1 familiarity (D-135)
    prop = lambda u: base(u) + 1.0 * propagated(u.ratings[0][loved_mask(u.items)], Wn)
    variants = {"motor+fam": (base, None), "motor+fam + propagación 1.0": (prop, None)}
    for which in ("vistas", "amadas"):
        for hl in CAL_HALF_LIVES:
            for lam in CAL_LAMBDAS:
                variants[f"calibrado {which} hl={hl} λ={lam}"] = (base, (which, hl, lam))
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9

    def lists(u, k):
        out, cache = {}, {}
        for name, (f, cal) in variants.items():
            key = id(f)
            if key not in cache:
                cache[key] = np.asarray(f(u), dtype=np.float64) + jitter
            s = cache[key]
            if cal is None:
                out[name] = (s, top_k(cat, s, u.candidates, k) if k <= 12 else
                             list(np.argsort(-np.where(u.candidates, s, -np.inf))[:k]))
            else:
                out[name] = (s, calibrated(s, u.candidates, target_mix(u, bands, cat, cal[0], cal[1]), bands, cal[2], k))
        return out

    # MovieLens tuning users: percentile, calibration error, ndcg10_liked
    ml = {n: {m: [] for m in ("pct", "kl", "dlv", "ndcg")} for n in variants}
    for u in users:
        for name, (s, picked) in lists(u, 10).items():
            ml[name]["pct"].append(band_percentile(s, u.candidates, u.liked, bands))
            kl, dlv = calibration(picked, u.liked, bands)
            ml[name]["kl"].append(kl)
            ml[name]["dlv"].append(dlv)
            ml[name]["ndcg"].append(ndcg(picked, u.liked))
    ml = {n: {m: np.array(v) for m, v in d.items()} for n, d in ml.items()}

    # celebrities and watchlists: hits in the first 12 and 100, long-tail hits
    def hits(people):
        votes = cat.df["num_votes"].to_numpy()
        res = {n: [] for n in variants}
        for person in people:
            u = _U(person, cat)
            med = np.median(votes[u.candidates])
            rel = set(u.liked.tolist())
            for name, (_, picked) in lists(u, 100).items():
                h = np.array([r in rel for r in picked])
                res[name].append((h[:12].sum(), h.sum(), (h & (votes[picked] < med)).sum(), np.median(votes[picked])))
        return {n: np.array(v, float) for n, v in res.items()}

    cat_base = base_candidates(cat, Path('data/artifacts'))
    celebs = hits(celebrities(cat, cat_base))
    wl = hits([p for p in exports(cat, cat_base, exports_dir) if len(p.relevant) >= 50])

    rows = {}
    for name in variants:
        r = {m: round(float(np.nanmean(v)), 4) for m, v in ml[name].items()}
        if name != "motor+fam":
            for m in ("pct", "kl", "ndcg"):
                r[f"{m}_vs_ref"] = paired(ml[name][m], ml["motor+fam"][m])
        r["famosos"] = [round(float(x), 3) for x in celebs[name].mean(0)]
        r["famosos_hits100_vs_ref"] = paired(celebs[name][:, 1], celebs["motor+fam"][:, 1])
        r["watchlists"] = [round(float(x), 2) for x in wl[name].mean(0)]
        rows[name] = r

    if show:
        titles, votes = cat.df["title"].to_list(), cat.df["num_votes"].to_numpy()
        owner = [p for p in exports(cat, cat_base, exports_dir, show) if p.name == "owner"]
        if owner:
            u = _U(owner[0], cat)
            for name in ("motor+fam", "motor+fam + propagación 1.0", "calibrado amadas hl=12 λ=0.7", "calibrado vistas hl=12 λ=0.7"):
                _, picked = lists(u, 12)[name]
                print(f"\n[{name}] mediana votos {np.median(votes[picked]) / 1e3:.0f}k: "
                      + ", ".join(f"{titles[r]} ({votes[r] // 1000}k)" for r in picked))
            print("\n mezcla objetivo amadas hl=12:", np.round(target_mix(u, bands, cat, "amadas", 12), 2),
                  " vistas hl=12:", np.round(target_mix(u, bands, cat, "vistas", 12), 2))
    return {"rows": rows, "columns_hits": ["hits_12", "hits_100", "long_tail_hits_100", "median_votes_top100"],
            "celebrities": len(next(iter(celebs.values()))), "watchlists": len(next(iter(wl.values())))}


def roles_step(users: list[EvalUser], cat: Catalog, bands: Bands) -> dict:
    """Leave one crew role out of the familiarity average, then role weights proportional to each one's drop."""
    mats = role_matrices(cat)
    cache: dict[int, dict] = {}

    def fam(u):
        if u.user_id not in cache:
            cache[u.user_id] = {r: person_signals(u, mats[r])["fam"] for r in ROLES}
        return cache[u.user_id]

    m0 = lambda u: hs.score(u.vector, cat, weights={**BASE, "w5": 0.0})
    mix = lambda u, w: m0(u) + 0.1 * sum(w[r] * fam(u)[r] for r in ROLES) / sum(w.values())
    equal = {r: 1.0 for r in ROLES}
    sc = {"5 roles iguales": lambda u: mix(u, equal), "sin familiaridad": m0}
    for r in ROLES:
        sc[f"sin {r}"] = lambda u, r=r: mix(u, {**equal, r: 0.0})
    res = run(users, cat, bands, sc)
    drop = {r: float(np.nanmean(res["5 roles iguales"]["pct"] - res[f"sin {r}"]["pct"])) for r in ROLES}
    weights = {r: max(d, 0.0) for r, d in drop.items()}
    out = {"drop_when_removed": {r: round(d, 5) for r, d in drop.items()}}
    if sum(weights.values()) > 0:
        res.update(run(users, cat, bands, {"pesos por aporte": lambda u: mix(u, weights)}))
        out["weights"] = {r: round(w / sum(weights.values()), 3) for r, w in weights.items()}
    out["rows"] = table(res, "5 roles iguales")
    return out


FINE_BINS = 20
CAL_LAMBDA, CAL_HALF_LIFE = 0.7, 12  # lambda adopted in D-136; the engine uses no date weight (also measured here)
NO_DATE = 1e6  # half-life in months that makes every film weigh the same
WATCHLIST_SHARE = 0.5


def fine_bins(bands: Bands, base: np.ndarray, n: int = FINE_BINS) -> np.ndarray:
    """(N,) popularity bin by quantiles of log votes of the base candidates."""
    return np.digitize(bands.lv, np.quantile(bands.lv[base], np.linspace(0, 1, n + 1)[1:-1]))


def watchlist_mix(rows: np.ndarray, cal: np.ndarray, n_bins: int) -> np.ndarray | None:
    """(n_bins,) popularity mix of a watchlist; None when it is empty."""
    if not len(rows):
        return None
    mix = np.bincount(cal[rows], minlength=n_bins).astype(float)
    return mix / mix.sum()


def calib2_step(users: list[EvalUser], cat: Catalog, bands: Bands, exports_dir: Path, show: str | None) -> dict:
    """(a) calibration with FINE_BINS bins against (b) mixing the watchlist into the target, on a split watchlist."""
    from .themes import celebrities, exports

    cat_base = base_candidates(cat)
    fine = fine_bins(bands, cat_base)
    directors = cat.df["director_names"].to_list()
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    score = lambda u: np.asarray(hs.score(u.vector, cat, weights=BASE), dtype=np.float64) + jitter

    def lists(u, k):
        s = score(u)
        plain = top_k(cat, s, u.candidates, k) if k <= 12 else list(np.argsort(-np.where(u.candidates, s, -np.inf))[:k])
        return s, {
            "sin calibrar": plain,
            "calibrado 5 franjas": calibrated(s, u.candidates, target_mix(u, bands, cat, "vistas", CAL_HALF_LIFE),
                                              bands, CAL_LAMBDA, k),
            f"calibrado {FINE_BINS} franjas": calibrated(
                s, u.candidates, target_mix(u, bands, cat, "vistas", CAL_HALF_LIFE, fine), bands, CAL_LAMBDA, k, fine),
            f"calibrado {FINE_BINS} franjas sin fecha": calibrated(
                s, u.candidates, target_mix(u, bands, cat, "vistas", NO_DATE, fine), bands, CAL_LAMBDA, k, fine),
            f"calibrado {FINE_BINS} sin fecha + tope 2 por director": calibrated(
                s, u.candidates, target_mix(u, bands, cat, "vistas", NO_DATE, fine), bands, CAL_LAMBDA, k, fine,
                directors, 2),
        }

    names = ["sin calibrar", "calibrado 5 franjas", f"calibrado {FINE_BINS} franjas", f"calibrado {FINE_BINS} franjas sin fecha",
             f"calibrado {FINE_BINS} sin fecha + tope 2 por director"]
    fine_bands = Bands.__new__(Bands)
    fine_bands.lv, fine_bands.band, fine_bands.cal = bands.lv, bands.band, fine
    from .harness import ild
    ml = {n: {m: [] for m in ("kl", "kl20", "dlv", "ndcg", "directors10", "ild10")} for n in names}
    pct = []
    for u in users:
        s, out = lists(u, 10)
        pct.append(band_percentile(s, u.candidates, u.liked, bands))
        for n, picked in out.items():
            kl, dlv = calibration(picked, u.liked, bands)
            ml[n]["kl"].append(kl)
            ml[n]["kl20"].append(calibration_fine(picked, u.liked, fine_bands))
            ml[n]["dlv"].append(dlv)
            ml[n]["ndcg"].append(ndcg(picked, u.liked))
            ml[n]["directors10"].append(len({d for r in picked for d in (directors[r] or [r])}))
            ml[n]["ild10"].append(ild(cat.M, picked))
    ml = {n: {m: np.array(v) for m, v in d.items()} for n, d in ml.items()}

    votes = cat.df["num_votes"].to_numpy()

    def hits(people):
        res = {n: [] for n in names}
        for person in people:
            u = _U(person, cat)
            med = np.median(votes[u.candidates])
            rel = set(u.liked.tolist())
            for n, picked in lists(u, 100)[1].items():
                h = np.array([r in rel for r in picked])
                res[n].append((h[:12].sum(), h.sum(), (h & (votes[picked] < med)).sum(), np.median(votes[picked])))
        return {n: np.array(v, float) for n, v in res.items()}

    celebs = hits(celebrities(cat, cat_base))
    exp = [p for p in exports(cat, cat_base, exports_dir) if len(p.relevant) >= 50]
    wl = hits(exp)

    rows = {}
    for n in names:
        r = {m: round(float(np.nanmean(v)), 4) for m, v in ml[n].items()}
        if n != "sin calibrar":
            for m in ("kl", "kl20", "ndcg", "directors10"):
                r[f"{m}_vs_plain"] = paired(ml[n][m], ml["sin calibrar"][m])
            r["famosos_hits100_vs_plain"] = paired(celebs[n][:, 1], celebs["sin calibrar"][:, 1])
        r["famosos"] = [round(float(x), 3) for x in celebs[n].mean(0)]
        r["watchlists"] = [round(float(x), 2) for x in wl[n].mean(0)]
        rows[n] = r

    # (b) split each watchlist: popularity mix from half A, hits on half B (product decision, 5 exports: a hint)
    rng = np.random.default_rng(SEED)
    split = {"calibrado 20 solo vistas": [], "calibrado 20 vistas + watchlist": [], "sin calibrar": []}
    n_bins = int(fine.max()) + 1
    for person in exp:
        u = _U(person, cat)
        wl_rows = np.array(sorted(person.relevant))
        perm = rng.permutation(len(wl_rows))
        half_a, half_b = wl_rows[perm[: len(perm) // 2]], set(wl_rows[perm[len(perm) // 2:]].tolist())
        s = score(u)
        seen_mix = target_mix(u, bands, cat, "vistas", CAL_HALF_LIFE, fine)
        mixed = (1 - WATCHLIST_SHARE) * seen_mix + WATCHLIST_SHARE * watchlist_mix(half_a, fine, n_bins)
        lists_b = {"sin calibrar": list(np.argsort(-np.where(u.candidates, s, -np.inf))[:100]),
                   "calibrado 20 solo vistas": calibrated(s, u.candidates, seen_mix, bands, CAL_LAMBDA, 100, fine),
                   "calibrado 20 vistas + watchlist": calibrated(s, u.candidates, mixed, bands, CAL_LAMBDA, 100, fine)}
        for n, picked in lists_b.items():
            h = np.array([r in half_b for r in picked])
            split[n].append((h[:12].sum(), h.sum(), np.median(votes[picked])))
    split = {n: [round(float(x), 2) for x in np.array(v, float).mean(0)] for n, v in split.items()}

    if show:
        titles = cat.df["title"].to_list()
        owner = [p for p in exports(cat, cat_base, exports_dir, show) if p.name == "owner"]
        if owner:
            u = _U(owner[0], cat)
            s = score(u)
            seen_mix = target_mix(u, bands, cat, "vistas", CAL_HALF_LIFE, fine)
            wl_mix = watchlist_mix(np.array(sorted(owner[0].relevant), dtype=int), fine, n_bins)
            mixed = seen_mix if wl_mix is None else (1 - WATCHLIST_SHARE) * seen_mix + WATCHLIST_SHARE * wl_mix
            print(f"\n mediana de votos de lo que viste: {np.median(votes[u.ratings[0]]) / 1e3:.0f}k")
            for n, picked in (("sin calibrar", top_k(cat, s, u.candidates, 12)),
                              ("(a) 20 franjas", calibrated(s, u.candidates, seen_mix, bands, CAL_LAMBDA, 12, fine)),
                              ("(a)+(b) con watchlist", calibrated(s, u.candidates, mixed, bands, CAL_LAMBDA, 12, fine))):
                print(f"\n[{n}] mediana Top 10 {np.median(votes[picked[:10]]) / 1e3:.0f}k: "
                      + ", ".join(f"{titles[r]} ({votes[r] // 1000}k)" for r in picked))
    return {"rows": rows, "within_band_percentile": round(float(np.nanmean(pct)), 4), "watchlist_split": split,
            "fine_bins": FINE_BINS, "lambda": CAL_LAMBDA, "half_life": CAL_HALF_LIFE,
            "columns_hits": ["hits_12", "hits_100", "long_tail_hits_100", "median_votes_top100"],
            "columns_split": ["hits_12", "hits_100", "median_votes_top100"]}


THEME_LAMBDAS = (0.05, 0.1, 0.2)
THEME_PCS, THEME_MAX_LANES, THEME_MIN_LANE, THEME_NMF_K = 20, 3, 5, 100


def genome_idf(cat: Catalog, data_dir: Path = Path("data/artifacts")) -> tuple[np.ndarray, np.ndarray]:
    """(N, tags) Genome relevance x log(n / df), df = summed relevance of the tag, and the (N,) has-Genome mask."""
    g = pl.read_parquet(data_dir / "genome_pre2019.parquet")
    keep = [i for i, t in enumerate(g["tconst"]) if t in cat.idx]
    rows = np.array([cat.idx[t] for t in g["tconst"].gather(keep)])
    G = g.drop("tconst").to_numpy()[keep].astype(np.float64)
    X = np.zeros((cat.df.height, G.shape[1]))
    X[rows] = G * np.log(len(G) / np.maximum(G.sum(0), 1e-9))
    has = np.zeros(cat.df.height, bool)
    has[rows] = True
    return X, has


def _unit(A: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(A, axis=-1, keepdims=True)
    return A / np.where(n > 0, n, 1)


def theme_spaces(X: np.ndarray, has: np.ndarray, cache_dir: Path = Path("data/artifacts/probes")) -> dict:
    """T1 space (centered on the catalog mean), its PCA for the lanes, and the T3 NMF space (centered too)."""
    from sklearn.decomposition import NMF, PCA

    t1 = np.zeros_like(X)
    t1[has] = X[has] - X[has].mean(0)
    pcs = np.zeros((len(X), THEME_PCS))
    pcs[has] = PCA(THEME_PCS, random_state=SEED).fit_transform(t1[has])
    # X is the IDF-weighted Genome, not centered; the name keys every input of the fit
    cache = cache_dir / f"themes_idf_median_nmf_k{THEME_NMF_K}_n{int(has.sum())}_s{SEED}_it400.npy"
    if cache.exists():
        W = np.load(cache)
    else:
        Y = np.maximum(0, X[has] - np.median(X[has], 0))
        W = NMF(THEME_NMF_K, init="nndsvda", random_state=SEED, max_iter=400).fit_transform(Y)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache, W)
    t3 = np.zeros((len(X), THEME_NMF_K))
    t3[has] = W - W.mean(0)
    return {"t1": t1, "pcs": pcs, "t3": t3}


def theme_lanes(loved: np.ndarray, pcs: np.ndarray) -> list[np.ndarray]:
    """Loved rows grouped by a diagonal GMM on the PCs, k in 1..3 by BIC, at least THEME_MIN_LANE per lane."""
    from sklearn.mixture import GaussianMixture

    best, best_bic = [loved], np.inf  # under 2 * THEME_MIN_LANE loved films: one lane, T2 equals T1
    for k in range(1, THEME_MAX_LANES + 1):
        if len(loved) < k * THEME_MIN_LANE:
            break
        gm = GaussianMixture(k, covariance_type="diag", random_state=SEED, reg_covar=1e-4).fit(pcs[loved])
        lab = gm.predict(pcs[loved])
        if np.bincount(lab, minlength=k).min() < THEME_MIN_LANE:
            continue
        bic = gm.bic(pcs[loved])
        if bic < best_bic:
            best, best_bic = [loved[lab == j] for j in range(k)], bic
    return best


def theme_signals(u: EvalUser, cat: Catalog, has: np.ndarray, sp: dict) -> dict[str, np.ndarray]:
    """(N,) cosine of every film against the user's theme profile, per variant (zero without Genome)."""
    from .themes import loved_mask

    items = [h for h in u.items if h.tconst in cat.idx]
    rows = np.array([cat.idx[h.tconst] for h in items], dtype=int)
    lm = loved_mask(items)
    seen, loved = rows[has[rows]], rows[lm & has[rows]]
    out = {}
    if not len(loved):
        return {k: np.zeros(cat.df.height) for k in ("T1", "T2", "T3")}
    for name, key in (("T1", "t1"), ("T3", "t3")):
        V = sp[key]
        out[name] = _unit(V) @ _unit(V[loved].mean(0) - V[seen].mean(0))
    V = _unit(sp["t1"])
    lanes = np.stack([_unit(sp["t1"][lane].mean(0) - sp["t1"][seen].mean(0)) for lane in theme_lanes(loved, sp["pcs"])])
    out["T2"] = (V @ lanes.T).max(1)
    return out


def themes_step(users: list[EvalUser], cat: Catalog, bands: Bands, data_dir: Path) -> dict:
    """D-140: Genome themes as one extra ingredient on top of the main engine, by within-band percentile."""
    X, has = genome_idf(cat, data_dir)
    sp = theme_spaces(X, has)
    fine = fine_bins(bands, base_candidates(cat, data_dir))
    fine_bands = Bands.__new__(Bands)
    fine_bands.lv, fine_bands.band, fine_bands.cal = bands.lv, bands.band, fine
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    names = ["motor"] + [f"{t} λ={lam}" for t in ("T1", "T2", "T3") for lam in THEME_LAMBDAS]
    res = {n: {m: np.full(len(users), np.nan) for m in ("pct", "ndcg", "kl20")} for n in names}
    by_band = {n: np.zeros((2, BANDS)) for n in names}
    n_lanes = []
    for i, u in enumerate(users):
        base = np.asarray(hs.score(u.vector, cat, weights=BASE), dtype=np.float64) + jitter
        sig = theme_signals(u, cat, has, sp)
        target = target_mix(u, bands, cat, "vistas", NO_DATE, fine)
        for n in names:
            s = base if n == "motor" else base + float(n.split("=")[1]) * sig[n[:2]]
            picked = calibrated(s, u.candidates, target, bands, CAL_LAMBDA, 10, fine)
            res[n]["pct"][i] = band_percentile(s, u.candidates, u.liked, bands)
            res[n]["ndcg"][i] = ndcg(picked, u.liked)
            res[n]["kl20"][i] = calibration_fine(picked, u.liked, fine_bands)
            by_band[n] += percentile_by_band(s, u.candidates, u.liked, bands)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(users)}", flush=True)
    rows = {}
    for n in names:
        r = {m: round(float(np.nanmean(v)), 4) for m, v in res[n].items()}
        if n != "motor":
            for m in ("pct", "ndcg", "kl20"):
                r[f"{m}_vs_motor"] = paired(res[n][m], res["motor"][m])
        r["pct_by_band"] = [round(float(a / b), 4) if b else None for a, b in zip(*by_band[n])]
        rows[n] = r
    best = max(names[1:], key=lambda n: rows[n]["pct"])
    b, m = rows[best], rows["motor"]
    ok = (b["pct_vs_motor"]["ci_low"] > 0 and b["ndcg"] >= 0.8 * m["ndcg"] and b["kl20"] <= 1.2 * m["kl20"])
    return {"rows": rows, "best": best, "enters": bool(ok), "band_counts": by_band["motor"][1].astype(int).tolist(),
            "lambdas": list(THEME_LAMBDAS), "nmf_k": THEME_NMF_K, "controls": "ndcg10_liked and kl20 on the calibrated top 10"}


T2_DECLARED = 0.05  # D-141: motor + T2 lanes, measured as a declared comparison, never adopted from this run
OLD_WEIGHTS = {"w1": 0.55, "w2": 0.40, "w3": 0.12, "w4": 0.08, "w5": 0.0}  # D-123 without its person affinity (gone)


def final_step(users: list[EvalUser], cat: Catalog, bands: Bands, data_dir: Path, eval_dir: Path,
               tuning_path: Path = Path("reports/tuning.json")) -> dict:
    """The single run on the 1,500 report users (D-133 bar, D-141 declared comparison) with the frozen engine."""
    from . import baselines

    X, has = genome_idf(cat, data_dir)
    sp = theme_spaces(X, has)
    fine = fine_bins(bands, base_candidates(cat, data_dir))
    fine_bands = Bands.__new__(Bands)
    fine_bands.lv, fine_bands.band, fine_bands.cal = bands.lv, bands.band, fine
    tuning = json.loads(tuning_path.read_text("utf-8"))
    train = baselines.train_matrix(cat, eval_dir)
    svd_f = int(tuning["svd"]["chosen"])
    grid = tuning["svd"]["grid"]
    svd_liked = int(max(grid, key=lambda k: grid[k]["ndcg10_liked"]))
    others = {"popularidad (imdb_z)": baselines.popularity(cat),
              f"SVD {svd_f}": baselines.svd(baselines.item_factors(train, svd_f)),
              f"SVD {svd_liked}": baselines.svd(baselines.item_factors(train, svd_liked)),
              "motor anterior (D-123, sin calibrar)": lambda u: hs.score(u.vector, cat, weights=OLD_WEIGHTS)}
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    names = ["motor", "motor sin calibrar", f"motor + T2 λ={T2_DECLARED}", *others]
    res = {n: {m: np.full(len(users), np.nan) for m in ("pct", "ndcg", "kl20", "dlv")} for n in names}
    by_band = {n: np.zeros((2, BANDS)) for n in names}
    for i, u in enumerate(users):
        motor = np.asarray(hs.score(u.vector, cat, weights=hs.WEIGHTS), dtype=np.float64) + jitter
        t2 = motor + T2_DECLARED * theme_signals(u, cat, has, sp)["T2"]
        target = target_mix(u, bands, cat, "vistas", NO_DATE, fine)
        cal = lambda s: calibrated(s, u.candidates, target, bands, CAL_LAMBDA, 10, fine)
        plain = lambda s: list(np.argsort(-np.where(u.candidates, s, -np.inf))[:10])
        runs = {"motor": (motor, cal(motor)), "motor sin calibrar": (motor, top_k(cat, motor, u.candidates)),
                f"motor + T2 λ={T2_DECLARED}": (t2, cal(t2))}
        for n, f in others.items():
            s = np.asarray(f(u), dtype=np.float64) + jitter
            runs[n] = (s, plain(s))
        for n, (s, picked) in runs.items():
            res[n]["pct"][i] = band_percentile(s, u.candidates, u.liked, bands)
            res[n]["ndcg"][i] = ndcg(picked, u.liked)
            res[n]["kl20"][i] = calibration_fine(picked, u.liked, fine_bands)
            res[n]["dlv"][i] = calibration(picked, u.liked, bands)[1]
            by_band[n] += percentile_by_band(s, u.candidates, u.liked, bands)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(users)}", flush=True)
    rows = {}
    for n in names:
        r = {m: round(float(np.nanmean(v)), 4) for m, v in res[n].items()}
        if n != "motor":
            for m in ("pct", "ndcg", "kl20"):
                r[f"{m}_vs_motor"] = paired(res[n][m], res["motor"][m])
        r["pct_by_band"] = [round(float(a / b), 4) if b else None for a, b in zip(*by_band[n])]
        rows[n] = r
    return {"rows": rows, "band_counts": by_band["motor"][1].astype(int).tolist(), "movielens_rule": movielens_rule(cat),
            "svd_factors": svd_f, "svd_factors_liked": svd_liked, "weights": dict(hs.WEIGHTS)}


def movielens_rule(cat: Catalog, k: int = 100) -> dict:
    """D-141 (b): does the app's main lane earn its films without MovieLens? Celebrities, app candidates."""
    from ml.engine import reranker_explainer as re

    from .themes import celebrities

    rec = re._recommendable(cat)
    has_ml = cat.df["movie_id"].is_not_null().to_numpy()
    votes = cat.df["num_votes"].to_numpy()
    bins = re._popularity_bins(cat)

    def lane(u, s, cand):
        target = re._target_mix(u.vector, cat, bins)
        if target is None:
            return re._mmr(cat, re._ranked(s, cand), s, k)
        return re._calibrated(cat, s, cand, target, bins, k)

    rows = []
    for person in celebrities(cat, rec):
        u = _U(person, cat)
        s = np.asarray(hs.score(u.vector, cat), dtype=np.float64)
        rel = set(u.liked.tolist())
        full = lane(u, s, u.candidates)
        restricted = lane(u, s, u.candidates & has_ml)
        no_ml = [r for r in full if not has_ml[r]]
        pool = np.flatnonzero(u.candidates & ~has_ml)
        pop = pool[np.argsort(-votes[pool], kind="stable")[:len(no_ml)]]
        rows.append((sum(r in rel for r in full), sum(r in rel for r in restricted), len(no_ml),
                     sum(r in rel for r in no_ml), sum(int(r) in rel for r in pop),
                     sum(not has_ml[r] for r in rel), len(rel)))
    a = np.array(rows, float)
    app, pop = a[:, 3], a[:, 4]
    return {"celebrities": len(a), "k": k,
            "hits_full": round(float(a[:, 0].mean()), 3), "hits_restricted": round(float(a[:, 1].mean()), 3),
            "full_vs_restricted": paired(a[:, 0], a[:, 1]),
            "no_ml_in_top": round(float(a[:, 2].mean()), 2),
            "no_ml_hits_app": round(float(app.mean()), 3), "no_ml_hits_popularity": round(float(pop.mean()), 3),
            "app_vs_popularity": paired(app, pop),
            "relevant_no_ml": round(float(a[:, 5].mean()), 2), "relevant": round(float(a[:, 6].mean()), 2),
            "restrict_to_movielens": bool(app.mean() <= pop.mean())}


SVD_FACTORS = 64
SVD_W2_GRID = (0.40, 0.60, 0.80)
HOLDOUT2_EVAL = Path("data/eval/holdout2")
HOLDOUT2_KNN = Path("data/artifacts/probes/holdout2")


def svd_signal(V: np.ndarray, rows: np.ndarray, values: np.ndarray, cand: np.ndarray) -> np.ndarray | None:
    """(N,) SVD collaborative signal `V @ (ratings @ V[rows])`, divided by its max |value| over the candidates."""
    if not len(rows):
        return None
    s = (V @ (values @ V[rows])).astype(np.float64)
    top = np.abs(s[cand]).max() if cand.any() else 0.0
    return np.clip(s / top, -1, 1) if top > 0 else None


def score_with(u, cat: Catalog, w: dict, signal: np.ndarray | None) -> np.ndarray:
    """hs.score with the collaborative signal given (same axis hand-over for films without MovieLens)."""
    return np.asarray(hs.score(u.vector, cat, weights=w, signal=signal), dtype=np.float64)


def svd_step(cat: Catalog, bands: Bands, data_dir: Path) -> dict:
    """D-143: item-KNN (M) against SVD 64 (S) as the collaborative signal, on the second hold-out."""
    from ml.engine.catalog import _load_knn

    from . import baselines

    cat.knn = _load_knn(HOLDOUT2_KNN, cat.idx)  # rebuilt without the second hold-out
    assert cat.knn.nnz, f"missing item-KNN of the second hold-out in {HOLDOUT2_KNN}: run ml.offline.build_holdout2"
    V = baselines.item_factors(baselines.train_matrix(cat, HOLDOUT2_EVAL), SVD_FACTORS)
    base = base_candidates(cat, data_dir)
    fine = fine_bins(bands, base)
    fine_bands = Bands.__new__(Bands)
    fine_bands.lv, fine_bands.band, fine_bands.cal = bands.lv, bands.band, fine
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    W = dict(hs.WEIGHTS)

    def measure(users, variants):
        res = {n: {m: np.full(len(users), np.nan) for m in ("pct", "ndcg", "kl20")} for n in variants}
        by_band = {n: np.zeros((2, BANDS)) for n in variants}
        for i, u in enumerate(users):
            target = target_mix(u, bands, cat, "vistas", NO_DATE, fine)
            sig = svd_signal(V, u.ratings[0], u.ratings[1], u.candidates)
            for n, w2 in variants.items():
                s = (np.asarray(hs.score(u.vector, cat, weights=W), dtype=np.float64) if w2 is None
                     else score_with(u, cat, {**W, "w2": w2}, sig)) + jitter
                picked = calibrated(s, u.candidates, target, bands, CAL_LAMBDA, 10, fine)
                res[n]["pct"][i] = band_percentile(s, u.candidates, u.liked, bands)
                res[n]["ndcg"][i] = ndcg(picked, u.liked)
                res[n]["kl20"][i] = calibration_fine(picked, u.liked, fine_bands)
                by_band[n] += percentile_by_band(s, u.candidates, u.liked, bands)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(users)}", flush=True)
        rows = {}
        for n in variants:
            r = {m: round(float(np.nanmean(v)), 4) for m, v in res[n].items()}
            if n != "M":
                for m in ("pct", "ndcg", "kl20"):
                    r[f"{m}_vs_M"] = paired(res[n][m], res["M"][m])
            r["pct_by_band"] = [round(float(a / b), 4) if b else None for a, b in zip(*by_band[n])]
            rows[n] = r
        return rows

    tune_users = tuning_users(cat, HOLDOUT2_EVAL, base)
    tune = measure(tune_users, {"M": None, **{f"S w2={w}": w for w in SVD_W2_GRID}})
    best = max((n for n in tune if n != "M"), key=lambda n: tune[n]["pct"])
    w2 = float(best.split("=")[1])
    report_users = tuning_users(cat, HOLDOUT2_EVAL, base, report=True)
    report = measure(report_users, {"M": None, "S": w2})
    s, m = report["S"], report["M"]
    enters = bool(s["pct_vs_M"]["ci_low"] > 0 and s["kl20"] <= 1.1 * m["kl20"] and s["ndcg"] >= 0.8 * m["ndcg"])
    return {"rows": report, "tuning": tune, "w2": w2, "enters": enters, "celebrities": svd_celebrities(cat, V, w2),
            "factors": SVD_FACTORS, "users": {"tuning": len(tune_users), "report": len(report_users)}}


def svd_celebrities(cat: Catalog, V: np.ndarray, w2: float, k: int = 100) -> dict:
    """Secondary check (does not decide): hits in the app's top 100 of the main lane, M against S."""
    from ml.engine import reranker_explainer as re

    from .themes import celebrities

    rec, bins, W = re._recommendable(cat), re._popularity_bins(cat), dict(hs.WEIGHTS)
    hits = {"M": [], "S": []}
    for person in celebrities(cat, rec):
        u = _U(person, cat)
        rated = [(cat.idx[h.tconst], h.rating) for h in person.items if h.tconst in cat.idx and h.rating is not None]
        rows = np.array([r for r, _ in rated], dtype=int)
        vals = np.array([v for _, v in rated], dtype=np.float32)
        rel = set(u.liked.tolist())
        target = re._target_mix(u.vector, cat, bins)
        for n, s in (("M", np.asarray(hs.score(u.vector, cat, weights=W), dtype=np.float64)),
                     ("S", score_with(u, cat, {**W, "w2": w2}, svd_signal(V, rows, vals, u.candidates)))):
            lane = (re._calibrated(cat, s, u.candidates, target, bins, k) if target is not None
                    else re._mmr(cat, re._ranked(s, u.candidates), s, k))
            hits[n].append(sum(r in rel for r in lane))
    a = {n: np.array(v, float) for n, v in hits.items()}
    return {"celebrities": len(a["M"]), "hits100_M": round(float(a["M"].mean()), 3),
            "hits100_S": round(float(a["S"].mean()), 3), "S_vs_M": paired(a["S"], a["M"])}


CAL3_LAMBDAS = (0.7, 0.8, 0.9)
CAL3_RELEVANCE = ("minmax", "rank")
CAL3_CURRENT = "λ=0.7 minmax"
CAL3_MAX_NDCG_DROP = 0.02  # D-146


def calib3_step(cat: Catalog, bands: Bands, data_dir: Path, report: bool = False,
                chosen: str | None = None) -> dict:
    """D-146: calibration lambda x relevance normalization of the main lane with the SVD engine, second hold-out."""
    from . import baselines

    V = baselines.item_factors(baselines.train_matrix(cat, HOLDOUT2_EVAL), SVD_FACTORS)
    base = base_candidates(cat, data_dir)
    fine = fine_bins(bands, base)
    fine_bands = Bands.__new__(Bands)
    fine_bands.lv, fine_bands.band, fine_bands.cal = bands.lv, bands.band, fine
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    votes = cat.df["num_votes"].to_numpy()
    variants = {f"λ={lam} {rel}": (lam, rel) for rel in CAL3_RELEVANCE for lam in CAL3_LAMBDAS}
    if report:
        assert chosen in variants, f"calib3-report needs --chosen, one of {list(variants)}"
        variants = {n: v for n, v in variants.items() if n in (CAL3_CURRENT, chosen)}
    users = tuning_users(cat, HOLDOUT2_EVAL, base, report=report)
    res = {n: {m: np.full(len(users), np.nan) for m in ("ndcg", "kl20", "votes")} for n in variants}
    for i, u in enumerate(users):
        target = target_mix(u, bands, cat, "vistas", NO_DATE, fine)
        s = score_with(u, cat, hs.WEIGHTS, svd_signal(V, u.ratings[0], u.ratings[1], u.candidates)) + jitter
        for n, (lam, rel) in variants.items():
            picked = calibrated(s, u.candidates, target, bands, lam, 10, fine, relevance=rel)
            res[n]["ndcg"][i] = ndcg(picked, u.liked)
            res[n]["kl20"][i] = calibration_fine(picked, u.liked, fine_bands)
            res[n]["votes"][i] = np.median(votes[picked])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(users)}", flush=True)
    cur = res[CAL3_CURRENT]
    rows = {}
    for n in variants:
        mean_ndcg = float(np.nanmean(res[n]["ndcg"]))
        r = {"ndcg": round(mean_ndcg, 4), "kl20": round(float(np.nanmean(res[n]["kl20"])), 4),
             "median_votes_top10": int(np.nanmedian(res[n]["votes"]))}
        r["ndcg_change"] = round(mean_ndcg / float(np.nanmean(cur["ndcg"])) - 1, 4)
        if n != CAL3_CURRENT:
            r["ndcg_vs_current"] = paired(res[n]["ndcg"], cur["ndcg"])
            r["kl20_vs_current"] = paired(res[n]["kl20"], cur["kl20"])
        rows[n] = r
    ok = [n for n, r in rows.items() if r["ndcg_change"] >= -CAL3_MAX_NDCG_DROP]
    return {"rows": rows, "chosen": min(ok, key=lambda n: rows[n]["kl20"]) if not report else chosen,
            "split": "report" if report else "tuning", "n_users": len(users)}


def parse_variant(name: str | None) -> tuple[float, str]:
    """"λ=0.8 rank" -> (0.8, "rank"); None -> the current calibration."""
    lam, rel = (name or CAL3_CURRENT).split()
    return float(lam.split("=")[1]), rel


PRE96 = "motor con item-KNN (antes del #96, calibrado)"
PRE96_W2 = 0.40  # w2 of the engine with item-KNN (D-122), the M of D-144
CALIBRATED = ("motor (SVD 64, calibrado)", PRE96)


def baselines2_step(cat: Catalog, bands: Bands, data_dir: Path, chosen: str | None = None) -> dict:
    """D-124 on the 1,490 report users of the second hold-out, plus celebrity hits in the top 100."""
    from ml.engine import reranker_explainer as re
    from ml.engine.catalog import _load_knn

    from . import baselines
    from .themes import celebrities

    cat.knn = _load_knn(HOLDOUT2_KNN, cat.idx)  # rebuilt without the second hold-out
    assert cat.knn.nnz, f"missing item-KNN of the second hold-out in {HOLDOUT2_KNN}: run ml.offline.build_holdout2"
    lam, rel_kind = parse_variant(chosen)
    # the celebrity lane is the engine's own, which only normalizes by min-max
    assert rel_kind == "minmax", "baselines2 with rank relevance needs it in re._calibrated first"
    V = baselines.item_factors(baselines.train_matrix(cat, HOLDOUT2_EVAL), SVD_FACTORS)
    base = base_candidates(cat, data_dir)
    fine = fine_bins(bands, base)
    fine_bands = Bands.__new__(Bands)
    fine_bands.lv, fine_bands.band, fine_bands.cal = bands.lv, bands.band, fine
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    zeros = np.zeros(cat.df.height)
    pop = baselines.popularity(cat)(None)
    W = dict(hs.WEIGHTS)

    def scores(u, rows, values):
        knn = baselines.knn_signal(u.vector, cat)
        return {"popularidad (imdb_z)": pop,
                "item-KNN solo": zeros if knn is None else knn,
                "SVD 64 solo": (V @ (values @ V[rows])).astype(np.float64),
                "motor anterior (D-123, item-KNN, sin calibrar)": score_with(u, cat, OLD_WEIGHTS, knn),
                PRE96: score_with(u, cat, {**W, "w2": PRE96_W2}, knn),
                "motor (SVD 64, calibrado)": score_with(u, cat, W, svd_signal(V, rows, values, u.candidates))}

    users = tuning_users(cat, HOLDOUT2_EVAL, base, report=True)
    res: dict[str, dict] = {}
    votes = cat.df["num_votes"].to_numpy()
    for i, u in enumerate(users):
        target = target_mix(u, bands, cat, "vistas", NO_DATE, fine)
        for n, s in scores(u, u.ratings[0], u.ratings[1]).items():
            s = np.asarray(s, dtype=np.float64) + jitter
            picked = (calibrated(s, u.candidates, target, bands, lam, 10, fine, relevance=rel_kind) if n in CALIBRATED
                      else list(np.argsort(-np.where(u.candidates, s, -np.inf))[:10]))
            r = res.setdefault(n, {m: np.full(len(users), np.nan) for m in ("pct", "ndcg", "kl20", "votes")})
            r["pct"][i] = band_percentile(s, u.candidates, u.liked, bands)
            r["ndcg"][i] = ndcg(picked, u.liked)
            r["kl20"][i] = calibration_fine(picked, u.liked, fine_bands)
            r["votes"][i] = np.median(votes[picked])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(users)}", flush=True)

    rec, bins = re._recommendable(cat), re._popularity_bins(cat)
    hits: dict[str, list] = {n: [] for n in res}
    celeb_votes: dict[str, list] = {n: [] for n in res}
    for person in celebrities(cat, rec):
        u = _U(person, cat)
        rated = [(cat.idx[h.tconst], h.rating) for h in person.items if h.tconst in cat.idx and h.rating is not None]
        rows = np.array([r for r, _ in rated], dtype=int)
        values = np.array([v for _, v in rated], dtype=np.float32)
        relevant = set(u.liked.tolist())
        target = re._target_mix(u.vector, cat, bins)
        for n, s in scores(u, rows, values).items():
            s = np.asarray(s, dtype=np.float64) + jitter
            if n in CALIBRATED:
                lane = (re._calibrated(cat, s, u.candidates, target, bins, 100, lam=lam) if target is not None
                        else re._mmr(cat, re._ranked(s, u.candidates), s, 100))
            else:
                lane = list(np.argsort(-np.where(u.candidates, s, -np.inf))[:100])
            hits[n].append(sum(int(r) in relevant for r in lane))
            celeb_votes[n].append(np.median(votes[lane[:10]]))  # greedy lists: the top 10 is the prefix

    ref = "motor (SVD 64, calibrado)"
    out = {}
    for n, r in res.items():
        row = {m: round(float(np.nanmean(v)), 4) for m, v in r.items() if m != "votes"}
        row["median_votes_top10"] = int(np.nanmedian(r["votes"]))
        row["celebrity_hits100"] = round(float(np.mean(hits[n])), 3)
        row["celebrity_median_votes_top10"] = int(np.median(celeb_votes[n]))
        if n != ref:
            for m in ("pct", "ndcg", "kl20"):
                row[f"{m}_vs_motor"] = paired(r[m], res[ref][m])
            row["celebrity_hits100_vs_motor"] = paired(np.array(hits[n], float), np.array(hits[ref], float))
            row["celebrity_log10_votes_vs_motor"] = paired(np.log10(celeb_votes[n]), np.log10(celeb_votes[ref]))
        out[n] = row
    return {"rows": out, "calibration": {"lambda": lam, "relevance": rel_kind}, "n_users": len(users),
            "celebrities": len(hits[ref])}


def _mean_jaccard(lists: list[list[int]]) -> float:
    """Mean pairwise Jaccard similarity across non-empty recommendation lists."""
    if len(lists) < 2:
        return 0.0
    sets = [set(xs) for xs in lists]
    total, pairs = 0.0, 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = len(sets[i] | sets[j])
            total += len(sets[i] & sets[j]) / union if union else 0.0
            pairs += 1
    return total / pairs


RELEASES_MAX_JACCARD = 0.30  # D-145
RELEASES_MAX_PCT_DROP, RELEASES_MAX_NDCG_DROP = 0.005, 0.02  # D-145 control (a)


def releases_step(
    cat: Catalog,
    bands: Bands,
    data_dir: Path,
    eval_dir: Path,
    limit: int | None = None,
) -> dict:
    """D-145: 'Estrenos para vos' lane (principal on celebrities, MovieLens control, and Jaccard)."""
    from contracts.schemas import Filters
    from ml.engine import reranker_explainer as re

    from . import baselines
    from .themes import celebrities

    years = cat.df["year"].to_numpy()
    votes = cat.df["num_votes"].to_numpy()
    base_celeb = (votes >= hs.MIN_VOTES) | ((years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES))
    celebs = celebrities(cat, base_celeb)
    if limit is not None:
        celebs = celebs[:limit]

    bins = re._popularity_bins(cat)
    rec = re._recommendable(cat)
    variant_weights = {**re.NEW_RELEASES_WEIGHTS, "votes": 0.15, "familiarity": 0.45}

    hits_opt20, hits_union, hits_var = [], [], []
    lists_default, lists_var, lists_votes = [], [], []
    hits_union_a, hits_union_b = [], []
    lists_nr_a, lists_nr_b = [], []
    opt_pct_a, opt_pct_b, opt_ndcg_a, opt_ndcg_b = [], [], [], []
    orig_excl = re.OPTIMAL_EXCLUDES_NEW_RELEASES
    try:
        for person in celebs:
            u = _U(person, cat)
            rel = set(u.liked.tolist())
            mask = re._mask(u.vector, cat, Filters())
            s = np.asarray(hs.score(u.vector, cat), dtype=np.float64)
            cand_rec = mask & rec
            target = re._target_mix(u.vector, cat, bins)
            opt20 = (re._calibrated(cat, s, cand_rec, target, bins, 20) if target is not None
                     else re._mmr(cat, re._ranked(s, cand_rec), s, 20))
            hits_opt20.append(sum(r in rel for r in opt20))

            # Arm A (D-145): optimal includes 2023+
            re.OPTIMAL_EXCLUDES_NEW_RELEASES = False
            lanes_a = re.rank_candidates(u.vector, cat, k=10)
            opt10_a = [cat.idx[c.film.tconst] for c in lanes_a.optimal]
            rel10_a = [cat.idx[c.film.tconst] for c in lanes_a.new_releases]
            hits_union_a.append(sum(r in rel for r in (set(opt10_a) | set(rel10_a))))
            lists_nr_a.append(rel10_a)
            opt_pct_a.append(band_percentile(s, cand_rec & re._optimal_eligible(cat, False), u.liked, bands))
            opt_ndcg_a.append(ndcg(opt10_a, u.liked))

            # Arm B (D-181): optimal excludes 2023+
            re.OPTIMAL_EXCLUDES_NEW_RELEASES = True
            lanes_b = re.rank_candidates(u.vector, cat, k=10)
            opt10_b = [cat.idx[c.film.tconst] for c in lanes_b.optimal]
            rel10_b = [cat.idx[c.film.tconst] for c in lanes_b.new_releases]
            hits_union_b.append(sum(r in rel for r in (set(opt10_b) | set(rel10_b))))
            lists_nr_b.append(rel10_b)
            opt_pct_b.append(band_percentile(s, cand_rec & re._optimal_eligible(cat, True), u.liked, bands))
            opt_ndcg_b.append(ndcg(opt10_b, u.liked))

            # Keep primary D-145 fields evaluated under active setting
            lanes = lanes_b if orig_excl else lanes_a
            opt10 = [cat.idx[c.film.tconst] for c in lanes.optimal]
            rel10 = [cat.idx[c.film.tconst] for c in lanes.new_releases]
            hits_union.append(sum(r in rel for r in (set(opt10) | set(rel10))))
            lists_default.append(rel10)

            free = np.ones(cat.df.height, dtype=bool)
            free[opt10] = False
            rel10_var, _ = re._new_releases(u.vector, cat, mask & free, 10, weights=variant_weights)
            hits_var.append(sum(r in rel for r in (set(opt10) | set(rel10_var))))
            lists_var.append(rel10_var)

            rel_pool = np.flatnonzero(mask & (years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES))
            rel10_votes = rel_pool[np.argsort(-votes[rel_pool], kind="stable")[:10]].tolist()
            lists_votes.append(rel10_votes)
    finally:
        re.OPTIMAL_EXCLUDES_NEW_RELEASES = orig_excl

    a_opt20 = np.array(hits_opt20, dtype=float)
    a_union = np.array(hits_union, dtype=float)
    a_var = np.array(hits_var, dtype=float)
    jac_default = _mean_jaccard(lists_default)
    jac_var = _mean_jaccard(lists_var)
    jac_votes = _mean_jaccard(lists_votes)

    # Control (a): MovieLens report users on holdout2, with and without pre-2023 no-ML restriction
    holdout2 = eval_dir / "holdout2" if (eval_dir / "holdout2").exists() else HOLDOUT2_EVAL
    V = baselines.item_factors(baselines.train_matrix(cat, holdout2), SVD_FACTORS)
    base_ml = base_candidates(cat, data_dir)
    fine = fine_bins(bands, base_ml)
    report_users = tuning_users(cat, holdout2, base_ml, report=True)
    if limit is not None:
        report_users = report_users[:limit]
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9
    opt_eligible = cat.df["movie_id"].is_not_null().to_numpy() | (years >= re.NEW_RELEASES_MIN_YEAR)

    pct_old, pct_new = np.full(len(report_users), np.nan), np.full(len(report_users), np.nan)
    ndcg_old, ndcg_new = np.full(len(report_users), np.nan), np.full(len(report_users), np.nan)
    for i, u in enumerate(report_users):
        target = target_mix(u, bands, cat, "vistas", NO_DATE, fine)
        sig = svd_signal(V, u.ratings[0], u.ratings[1], u.candidates)
        s = score_with(u, cat, hs.WEIGHTS, sig) + jitter
        cand_new = u.candidates & opt_eligible
        pct_old[i] = band_percentile(s, u.candidates, u.liked, bands)
        pct_new[i] = band_percentile(s, cand_new, u.liked, bands)
        ndcg_old[i] = ndcg(calibrated(s, u.candidates, target, bands, CAL_LAMBDA, 10, fine), u.liked)
        ndcg_new[i] = ndcg(calibrated(s, cand_new, target, bands, CAL_LAMBDA, 10, fine), u.liked)

    ml_ctrl = {
        "users": len(report_users),
        "pct_old": round(float(np.nanmean(pct_old)), 4),
        "pct_new": round(float(np.nanmean(pct_new)), 4),
        "pct_vs_old": paired(pct_new, pct_old),
        "ndcg_old": round(float(np.nanmean(ndcg_old)), 4),
        "ndcg_new": round(float(np.nanmean(ndcg_new)), 4),
        "ndcg_vs_old": paired(ndcg_new, ndcg_old),
    }

    # D-145 rule (with D-150): the lane enters if the union does not hit less than opt20, MovieLens does not drop
    # (true by construction: the restriction only removes films without MovieLens), and the mean Jaccard is at most
    # RELEASES_MAX_JACCARD; otherwise the single declared variant is tried under the same rule
    ml_ok = (ml_ctrl["pct_new"] >= ml_ctrl["pct_old"] - RELEASES_MAX_PCT_DROP
             and ml_ctrl["ndcg_new"] >= (1 - RELEASES_MAX_NDCG_DROP) * ml_ctrl["ndcg_old"])
    passes = lambda union, jac: bool(union.mean() >= a_opt20.mean() and ml_ok and jac <= RELEASES_MAX_JACCARD)
    decision = ("default" if passes(a_union, jac_default) else
                "variant" if jac_default > RELEASES_MAX_JACCARD and passes(a_var, jac_var) else "does not enter")

    a_ua = np.array(hits_union_a, dtype=float)
    a_ub = np.array(hits_union_b, dtype=float)
    b_vs_a = paired(a_ub, a_ua)
    d179_enters = bool(b_vs_a["ci_high"] >= 0.0)
    a_opct_a, a_opct_b = np.array(opt_pct_a, dtype=float), np.array(opt_pct_b, dtype=float)
    a_ondcg_a, a_ondcg_b = np.array(opt_ndcg_a, dtype=float), np.array(opt_ndcg_b, dtype=float)

    return {
        "decision": decision,
        "celebrities": len(celebs),
        "hits_opt20": round(float(a_opt20.mean()), 3),
        "hits_union": round(float(a_union.mean()), 3),
        "union_vs_opt20": paired(a_union, a_opt20),
        "jaccard": round(jac_default, 4),
        "jaccard_votes": round(jac_votes, 4),
        "movielens": ml_ctrl,
        "variant": {
            "weights": variant_weights,
            "hits_union": round(float(a_var.mean()), 3),
            "union_vs_opt20": paired(a_var, a_opt20),
            "jaccard": round(jac_var, 4),
        },
        "optimal_excludes_new_releases": {
            "rule": "D-181",
            "decision": "enters" if d179_enters else "does not enter",
            "hits_union_a": round(float(a_ua.mean()), 3),
            "hits_union_b": round(float(a_ub.mean()), 3),
            "b_vs_a": b_vs_a,
            "jaccard_nr_a": round(_mean_jaccard(lists_nr_a), 4),
            "jaccard_nr_b": round(_mean_jaccard(lists_nr_b), 4),
            "optimal_pct_a": round(float(np.nanmean(a_opct_a)), 4),
            "optimal_pct_b": round(float(np.nanmean(a_opct_b)), 4),
            "optimal_pct_b_vs_a": paired(a_opct_b, a_opct_a),
            "optimal_ndcg10_a": round(float(np.nanmean(a_ondcg_a)), 4),
            "optimal_ndcg10_b": round(float(np.nanmean(a_ondcg_b)), 4),
            "optimal_ndcg10_b_vs_a": paired(a_ondcg_b, a_ondcg_a),
        },
    }


def _load_wiki_plots(cat: Catalog, wiki_db: Path) -> list[str]:
    """Extract Plot (case-insensitive, fallback lead, fallback overview) for all catalog rows."""
    import sqlite3

    wiki_text: dict[str, str] = {}
    if wiki_db.exists():
        con = sqlite3.connect(f"file:{wiki_db}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT l.tconst, a.sections_json FROM wiki_links l "
                "JOIN wiki_articles a ON l.wiki_title = a.wiki_title "
                "WHERE a.sections_json IS NOT NULL"
            ).fetchall()
        finally:
            con.close()
        for tconst, sec_json in rows:
            try:
                sec = json.loads(sec_json)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(sec, dict):
                continue
            by_lower = {str(k).strip().lower(): v for k, v in sec.items() if isinstance(v, str) and v.strip()}
            text = by_lower.get("plot") or by_lower.get("lead") or ""
            if text:
                wiki_text[tconst] = text.strip()
    return [
        wiki_text.get(tconst) or (overview or "")
        for tconst, overview in cat.df.select(["tconst", "overview"]).iter_rows()
    ]


def _build_content_reps(
    cat: Catalog,
    fit_mask: np.ndarray,
    wiki_db: Path,
) -> dict[str, tuple[object, np.ndarray]]:
    """Build (matrix, has_vec) for wiki_plot, wiki_plus_kw, and doc_minilm over all catalog rows."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    plots = _load_wiki_plots(cat, wiki_db)
    fit_rows = np.flatnonzero(fit_mask)
    tfidf_kw = dict(
        max_features=20000,
        min_df=5,
        max_df=0.5,
        sublinear_tf=True,
        ngram_range=(1, 2),
        stop_words="english",
    )

    vec_plot = TfidfVectorizer(**tfidf_kw)
    vec_plot.fit([plots[i] for i in fit_rows])
    X_plot = vec_plot.transform(plots)

    plus_texts = [
        f"{plots[i]} {' '.join(kw or [])} {ov or ''}"
        for i, (kw, ov) in enumerate(cat.df.select(["tmdb_keywords", "overview"]).iter_rows())
    ]
    vec_plus = TfidfVectorizer(**tfidf_kw)
    vec_plus.fit([plus_texts[i] for i in fit_rows])
    X_plus = vec_plus.transform(plus_texts)

    D = cat.D.astype(np.float32)
    norms = np.linalg.norm(D, axis=1)
    has_d = norms > 0
    D_norm = np.zeros_like(D)
    D_norm[has_d] = D[has_d] / norms[has_d, None]

    return {
        "wiki_plot": (X_plot, X_plot.getnnz(axis=1) > 0),
        "wiki_plus_kw": (X_plus, X_plus.getnnz(axis=1) > 0),
        "doc_minilm": (D_norm, has_d),
    }


def _content_profile(
    person,
    cat: Catalog,
    vecs,
    has_vec: np.ndarray,
    mode: str,
    bg_mean: np.ndarray | None,
):
    """Build user content profile (loved row indices for maxsim_5, unit vector for all_centered)."""
    if mode == "maxsim_5":
        rated = [h.rating for h in person.items if h.rating is not None]
        bar = min(max(4.5, float(np.quantile(rated, 0.8))), 5.0) if rated else None
        loved = list(dict.fromkeys(
            cat.idx[h.tconst]
            for h in person.items
            if h.tconst in cat.idx
            and has_vec[cat.idx[h.tconst]]
            and ((bar is not None and h.rating is not None and h.rating >= bar) or h.liked)
        ))
        return np.array(loved, dtype=int)

    watched = list(dict.fromkeys(
        cat.idx[h.tconst]
        for h in person.items
        if h.tconst in cat.idx and has_vec[cat.idx[h.tconst]]
    ))
    if not watched:
        return None
    u_mean = np.asarray(vecs[watched].mean(axis=0)).ravel().astype(np.float32)
    v = u_mean - bg_mean
    norm = float(np.linalg.norm(v))
    return (v / norm) if norm > 0 else None


def _score_content_profile(
    vecs,
    has_vec: np.ndarray,
    rows: np.ndarray,
    profile,
    mode: str,
) -> np.ndarray:
    """Raw content similarity over candidate `rows` (NaN when candidate or user lacks a vector)."""
    out = np.full(len(rows), np.nan, dtype=np.float64)
    valid = has_vec[rows]
    if not valid.any() or profile is None or (mode == "maxsim_5" and len(profile) == 0):
        return out
    cand_rows = rows[valid]
    if mode == "maxsim_5":
        sims = vecs[cand_rows] @ vecs[profile].T
        if hasattr(sims, "toarray"):
            sims = sims.toarray()
        k_top = min(5, sims.shape[1])
        out[valid] = np.sort(sims, axis=1)[:, -k_top:].mean(axis=1)
    else:
        out[valid] = np.asarray(vecs[cand_rows] @ profile).ravel()
    return out


def _eval_releases_content_split(
    celeb_states: list[dict],
    indices: np.ndarray,
    w_content: float,
    content_scores: list[np.ndarray] | None,
) -> dict:
    """Evaluate baseline or a content-augmented releases variant on a celebrity index subset."""
    from ml.engine import reranker_explainer as re

    n = len(indices)
    pct_nr = np.full(n, np.nan, dtype=np.float64)
    hits_nr = np.zeros(n, dtype=np.float64)
    hits_union = np.zeros(n, dtype=np.float64)
    lists_nr: list[list[int]] = []

    base_w = {k: (1.0 - w_content) * v for k, v in re.NEW_RELEASES_WEIGHTS.items()}
    always_w = base_w["votes"] + base_w["familiarity"] + base_w["quality"] + base_w["axes"]

    for pos, idx in enumerate(indices):
        st = celeb_states[idx]
        rows = st["rows"]
        base_always = (
            base_w["votes"] * st["p_votes"]
            + base_w["familiarity"] * st["p_fam"]
            + base_w["quality"] * st["p_qual"]
            + base_w["axes"] * st["p_axes"]
        )
        has_svd = st["has_svd"]
        num = base_always + np.where(has_svd, base_w["svd"] * st["p_svd"], 0.0)
        denom = always_w + np.where(has_svd, base_w["svd"], 0.0)

        if content_scores is not None and w_content > 0:
            c_raw = content_scores[pos]
            has_c = np.isfinite(c_raw)
            if has_c.any():
                p_c = np.zeros(len(rows), dtype=np.float64)
                p_c[has_c] = re._percentile(c_raw[has_c])
                num = num + np.where(has_c, w_content * p_c, 0.0)
                denom = denom + np.where(has_c, w_content, 0.0)

        scores = num / denom
        rel10 = rows[np.argsort(-scores, kind="stable")[:10]].tolist()
        lists_nr.append(rel10)
        rel = st["rel"]
        hits_nr[pos] = sum(r in rel for r in rel10)
        hits_union[pos] = sum(r in rel for r in (set(st["opt10"]) | set(rel10)))
        rel_pos = st["rel_pos"]
        if rel_pos:
            pct_nr[pos] = float(np.mean([np.mean(scores < scores[p]) + 0.5 * np.mean(scores == scores[p]) for p in rel_pos]))

    return {
        "pct_nr": pct_nr,
        "hits_nr": hits_nr,
        "hits_union": hits_union,
        "jaccard": _mean_jaccard(lists_nr),
        "n_celebs_with_rel": int(np.isfinite(pct_nr).sum()),
    }


def _summarize_releases_content(res: dict, baseline: dict | None = None) -> dict:
    """Format metrics dict for JSON output."""
    out = {
        "n_celebs": int(len(res["hits_nr"])),
        "n_celebs_with_rel": res["n_celebs_with_rel"],
        "pct_new_releases": round(float(np.nanmean(res["pct_nr"])), 5),
        "hits_new_releases": round(float(res["hits_nr"].mean()), 4),
        "hits_union": round(float(res["hits_union"].mean()), 4),
        "jaccard": round(float(res["jaccard"]), 4),
    }
    if baseline is not None:
        out["pct_vs_baseline"] = paired(res["pct_nr"], baseline["pct_nr"])
        out["hits_nr_vs_baseline"] = paired(res["hits_nr"], baseline["hits_nr"])
        out["hits_union_vs_baseline"] = paired(res["hits_union"], baseline["hits_union"])
    return out


def releases_content_step(
    cat: Catalog,
    limit: int | None = None,
    wiki_db: Path = Path("data/cache/wiki.sqlite"),
) -> dict:
    """D-169: evaluate content-based personalization for the 2023+ 'Estrenos para vos' lane."""
    from contracts.schemas import Filters
    from ml.engine import reranker_explainer as re

    from .themes import celebrities

    years = cat.df["year"].to_numpy()
    votes = cat.df["num_votes"].to_numpy()
    has_movie_id = cat.df["movie_id"].is_not_null().to_numpy()
    imdb_z = cat.df["imdb_z"].to_numpy().astype(np.float64)
    fit_mask = (votes >= hs.MIN_VOTES) | ((years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES))

    celebs = celebrities(cat, fit_mask)
    if limit is not None:
        celebs = celebs[:limit]

    reps = _build_content_reps(cat, fit_mask, wiki_db)
    bg_means = {
        name: np.asarray(vecs[fit_mask & has_vec].mean(axis=0)).ravel().astype(np.float32)
        for name, (vecs, has_vec) in reps.items()
    }

    celeb_states: list[dict] = []
    for person in celebs:
        u = _U(person, cat)
        rel = set(u.liked.tolist())
        lanes = re.rank_candidates(u.vector, cat, k=10)
        opt10 = [cat.idx[c.film.tconst] for c in lanes.optimal]
        mask = re._mask(u.vector, cat, Filters())
        free = np.ones(cat.df.height, dtype=bool)
        free[opt10] = False
        cand = mask & free & (years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES)
        rows = np.flatnonzero(cand)

        row_years = years[rows]
        log_votes = np.log(np.maximum(votes[rows], 1))
        p_votes = np.empty(len(rows), dtype=np.float64)
        for yr in np.unique(row_years):
            in_yr = row_years == yr
            p_votes[in_yr] = re._percentile(log_votes[in_yr])

        p_fam = re._percentile(hs.familiarity(u.vector, cat)[rows])
        p_qual = re._percentile(imdb_z[rows])
        p_axes = re._percentile(hs.axis_affinity(u.vector, cat)[rows])

        sig = hs.collaborative(u.vector, cat)
        has_svd = (sig is not None) & has_movie_id[rows]
        p_svd = np.zeros(len(rows), dtype=np.float64)
        if has_svd.any():
            p_svd[has_svd] = re._percentile(sig[rows][has_svd])

        celeb_states.append({
            "person": person,
            "rows": rows,
            "opt10": opt10,
            "rel": rel,
            "rel_pos": [pos for pos, r in enumerate(rows) if r in rel],
            "p_votes": p_votes,
            "p_fam": p_fam,
            "p_qual": p_qual,
            "p_axes": p_axes,
            "has_svd": has_svd,
            "p_svd": p_svd,
        })

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(celebs))
    tune_idx = perm[: len(celebs) // 2]
    report_idx = perm[len(celebs) // 2 :]

    # Precompute profiles & raw candidate content scores per (source, mode)
    sources = ("wiki_plot", "wiki_plus_kw", "doc_minilm")
    modes = ("maxsim_5", "all_centered")
    weights = (0.15, 0.25)

    profiles: dict[tuple[str, str], list] = {}
    for src in sources:
        vecs, has_vec = reps[src]
        for mode in modes:
            profiles[(src, mode)] = [
                _content_profile(st["person"], cat, vecs, has_vec, mode, bg_means[src] if mode == "all_centered" else None)
                for st in celeb_states
            ]

    tune_base = _eval_releases_content_split(celeb_states, tune_idx, 0.0, None)
    tune_rows: dict[str, dict] = {"baseline": _summarize_releases_content(tune_base)}
    best_cfg: tuple[str, str, float] | None = None
    best_pct = -np.inf

    for src in sources:
        vecs, has_vec = reps[src]
        for mode in modes:
            profs = profiles[(src, mode)]
            c_tune = [
                _score_content_profile(vecs, has_vec, celeb_states[idx]["rows"], profs[idx], mode)
                for idx in tune_idx
            ]
            for w in weights:
                key = f"{src}|{mode}|w={w:.2f}"
                res = _eval_releases_content_split(celeb_states, tune_idx, w, c_tune)
                summary = _summarize_releases_content(res, tune_base)
                tune_rows[key] = summary
                eligible = (
                    res["jaccard"] <= RELEASES_MAX_JACCARD
                    and res["hits_union"].mean() >= tune_base["hits_union"].mean()
                )
                pct_val = float(np.nanmean(res["pct_nr"]))
                if eligible and pct_val > best_pct:
                    best_pct = pct_val
                    best_cfg = (src, mode, w)

    if best_cfg is None:
        # Fallback to highest pct_new_releases if no config met tune constraints
        best_cfg = max(
            ((s, m, w) for s in sources for m in modes for w in weights),
            key=lambda cfg: tune_rows[f"{cfg[0]}|{cfg[1]}|w={cfg[2]:.2f}"]["pct_new_releases"],
        )

    win_src, win_mode, win_w = best_cfg
    win_vecs, win_has_vec = reps[win_src]
    win_profs = profiles[(win_src, win_mode)]

    report_base = _eval_releases_content_split(celeb_states, report_idx, 0.0, None)
    c_report_win = [
        _score_content_profile(win_vecs, win_has_vec, celeb_states[idx]["rows"], win_profs[idx], win_mode)
        for idx in report_idx
    ]
    report_win = _eval_releases_content_split(celeb_states, report_idx, win_w, c_report_win)

    n_rep = len(report_idx)
    c_report_shuf = [
        _score_content_profile(
            win_vecs,
            win_has_vec,
            celeb_states[report_idx[pos]]["rows"],
            win_profs[report_idx[(pos + 1) % n_rep]],
            win_mode,
        )
        for pos in range(n_rep)
    ]
    report_shuf = _eval_releases_content_split(celeb_states, report_idx, win_w, c_report_shuf)

    win_vs_base = paired(report_win["pct_nr"], report_base["pct_nr"])
    win_vs_shuf = paired(report_win["pct_nr"], report_shuf["pct_nr"])
    passes_d169 = bool(
        win_vs_base["ci_low"] > 0
        and win_vs_shuf["ci_low"] > 0
        and report_win["hits_union"].mean() >= report_base["hits_union"].mean()
        and report_win["jaccard"] <= RELEASES_MAX_JACCARD
    )

    win_summary = _summarize_releases_content(report_win, report_base)
    win_summary["pct_vs_shuffled"] = win_vs_shuf

    return {
        "celebrities": len(celebs),
        "split": {"tune": len(tune_idx), "report": len(report_idx)},
        "selected": {"source": win_src, "mode": win_mode, "w_content": win_w, "key": f"{win_src}|{win_mode}|w={win_w:.2f}"},
        "tune": tune_rows,
        "report": {
            "baseline": _summarize_releases_content(report_base),
            "winner": win_summary,
            "shuffled": _summarize_releases_content(report_shuf, report_base),
        },
        "gates_d169": {
            "win_vs_base_ci_low_gt_0": bool(win_vs_base["ci_low"] > 0),
            "win_vs_shuf_ci_low_gt_0": bool(win_vs_shuf["ci_low"] > 0),
            "hits_union_ge_base": bool(report_win["hits_union"].mean() >= report_base["hits_union"].mean()),
            "jaccard_le_0_30": bool(report_win["jaccard"] <= RELEASES_MAX_JACCARD),
        },
        "passes_d169": passes_d169,
    }


_PROPER_NOUN_RE = regex.compile(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-z]{2,}\b")


def _load_wiki_sections_by_tconst(cat: Catalog, wiki_db: Path) -> tuple[list[str], list[str], list[str]]:
    """Extract (plot_unified, reception, plot_clean) aligned with `cat.df` rows."""
    import sqlite3

    plot_by_tc: dict[str, str] = {}
    rec_by_tc: dict[str, str] = {}
    if wiki_db.exists():
        con = sqlite3.connect(f"file:{wiki_db}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT l.tconst, a.sections_json FROM wiki_links l "
                "JOIN wiki_articles a ON l.wiki_title = a.wiki_title "
                "WHERE a.sections_json IS NOT NULL"
            ).fetchall()
        finally:
            con.close()
        plot_keys = ("plot", "premise", "synopsis", "plot summary")
        rec_keys = ("critical response", "reception", "critical reception", "audience response", "reviews")
        for tconst, sec_json in rows:
            try:
                sec = json.loads(sec_json)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(sec, dict):
                continue
            by_lower = {str(k).strip().lower(): v.strip() for k, v in sec.items() if isinstance(v, str) and v.strip()}
            p_parts = [by_lower[k] for k in plot_keys if k in by_lower]
            if p_parts:
                plot_by_tc[tconst] = " ".join(p_parts)
            r_parts = [by_lower[k] for k in rec_keys if k in by_lower]
            if r_parts:
                rec_by_tc[tconst] = " ".join(r_parts)

    plot_unified: list[str] = []
    reception: list[str] = []
    plot_clean: list[str] = []
    for tconst, overview in cat.df.select(["tconst", "overview"]).iter_rows():
        p_txt = plot_by_tc.get(tconst) or (overview or "")
        plot_unified.append(p_txt)
        reception.append(rec_by_tc.get(tconst, ""))
        plot_clean.append(_PROPER_NOUN_RE.sub("", p_txt))
    return plot_unified, reception, plot_clean


def _fit_tfidf_and_lsa(
    texts: list[str],
    fit_rows: np.ndarray,
    n_components: int = 128,
) -> tuple[object, np.ndarray, np.ndarray, np.ndarray]:
    """Fit TF-IDF + TruncatedSVD strictly on `fit_rows`, return (X_tfidf, has_tfidf, Z_norm, has_lsa)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(
        max_features=20000,
        min_df=5,
        max_df=0.5,
        sublinear_tf=True,
        ngram_range=(1, 2),
        stop_words="english",
    )
    vec.fit([texts[i] for i in fit_rows])
    X_tfidf = vec.transform(texts)
    has_tfidf = X_tfidf.getnnz(axis=1) > 0

    k = min(n_components, max(1, X_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=k, random_state=SEED)
    svd.fit(X_tfidf[fit_rows])
    Z = svd.transform(X_tfidf).astype(np.float32)
    norms = np.linalg.norm(Z, axis=1)
    has_lsa = norms > 0
    Z_norm = np.zeros_like(Z)
    Z_norm[has_lsa] = Z[has_lsa] / norms[has_lsa, None]
    return X_tfidf, has_tfidf, Z_norm, has_lsa


def _build_wiki_alts_reps(
    cat: Catalog,
    fit_pre2023: np.ndarray,
    wiki_db: Path,
) -> dict[str, tuple[object, np.ndarray]]:
    """Build out-of-sample (2023+ unseen during fit) representations for D-171."""
    fit_rows = np.flatnonzero(fit_pre2023)
    plot_unified, reception, plot_clean = _load_wiki_sections_by_tconst(cat, wiki_db)

    X_rec, has_rec, Z_rec, has_rec_lsa = _fit_tfidf_and_lsa(reception, fit_rows)
    _, _, Z_plot_clean, has_plot_clean = _fit_tfidf_and_lsa(plot_clean, fit_rows)

    plus_texts = [
        f"{plot_unified[i]} {' '.join(kw or [])} {ov or ''}"
        for i, (kw, ov) in enumerate(cat.df.select(["tmdb_keywords", "overview"]).iter_rows())
    ]
    X_plus, has_plus, Z_plus, has_plus_lsa = _fit_tfidf_and_lsa(plus_texts, fit_rows)

    D = cat.D.astype(np.float32)
    d_norms = np.linalg.norm(D, axis=1)
    has_d = d_norms > 0
    D_norm = np.zeros_like(D)
    D_norm[has_d] = D[has_d] / d_norms[has_d, None]

    return {
        "rec_tfidf": (X_rec, has_rec),
        "rec_lsa128": (Z_rec, has_rec_lsa),
        "plot_clean_lsa128": (Z_plot_clean, has_plot_clean),
        "wiki_plus_kw": (X_plus, has_plus),
        "plot_unified_kw_lsa128": (Z_plus, has_plus_lsa),
        "doc_minilm": (D_norm, has_d),
    }


def _fit_ridge_svd_imputer(
    X: np.ndarray,
    Y: np.ndarray,
    train_mask: np.ndarray,
    alphas: tuple[float, ...] = (10.0, 100.0, 1000.0),
) -> tuple[np.ndarray, float, float, dict[str, float]]:
    """5-fold CV Ridge regression on `train_mask` (year < 2023) picking alpha by mean OOF cosine."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    tr_idx = np.flatnonzero(train_mask)
    X_tr = X[tr_idx]
    Y_tr = Y[tr_idx]
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    oof_by_alpha: dict[str, float] = {}
    best_alpha = alphas[0]
    best_cos = -np.inf
    for alpha in alphas:
        cos_all: list[np.ndarray] = []
        for f_tr, f_val in kf.split(X_tr):
            reg = Ridge(alpha=alpha)
            reg.fit(X_tr[f_tr], Y_tr[f_tr])
            pred = reg.predict(X_tr[f_val])
            num = (pred * Y_tr[f_val]).sum(axis=1)
            denom = np.linalg.norm(pred, axis=1) * np.linalg.norm(Y_tr[f_val], axis=1)
            cos_all.append(np.where(denom > 0, num / denom, 0.0))
        mean_cos = float(np.concatenate(cos_all).mean())
        oof_by_alpha[f"{alpha:.1f}"] = round(mean_cos, 5)
        if mean_cos > best_cos:
            best_cos = mean_cos
            best_alpha = alpha

    final_reg = Ridge(alpha=best_alpha)
    final_reg.fit(X_tr, Y_tr)
    V_imp = final_reg.predict(X).astype(np.float32)
    return V_imp, float(best_alpha), round(best_cos, 5), oof_by_alpha


def _paired_with_p(
    new: np.ndarray,
    old: np.ndarray,
    resamples: int = 10_000,
    seed: int = SEED,
) -> dict[str, float]:
    """Paired bootstrap mean diff, 95% CI, and one-sided p-value (fraction of bootstrap diffs <= 0)."""
    diff = new - old
    diff = diff[~np.isnan(diff)]
    rng = np.random.default_rng(seed)
    means = np.concatenate([
        diff[rng.integers(len(diff), size=(1000, len(diff)))].mean(axis=1)
        for _ in range(resamples // 1000)
    ])
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "diff": round(float(diff.mean()), 5),
        "ci_low": round(float(low), 5),
        "ci_high": round(float(high), 5),
        "p_value": round(float(np.mean(means <= 0.0)), 5),
    }


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[orig_idx])
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 5)
    return adjusted


def _eval_releases_variant(
    celeb_states: list[dict],
    indices: np.ndarray,
    w_content: float = 0.0,
    content_scores: list[np.ndarray] | None = None,
    gate_masks: list[np.ndarray] | None = None,
    fill_svd_scores: list[np.ndarray] | None = None,
) -> dict:
    """Unified evaluator for baseline, global/gated content, B1 fill_svd, and B2 6th_signal."""
    from ml.engine import reranker_explainer as re

    n = len(indices)
    pct_nr = np.full(n, np.nan, dtype=np.float64)
    hits_nr = np.zeros(n, dtype=np.float64)
    hits_union = np.zeros(n, dtype=np.float64)
    lists_nr: list[list[int]] = []

    w = re.NEW_RELEASES_WEIGHTS
    always_w = w["votes"] + w["familiarity"] + w["quality"] + w["axes"]
    w_svd = w["svd"]

    for pos, idx in enumerate(indices):
        st = celeb_states[idx]
        rows = st["rows"]
        base_always = (
            w["votes"] * st["p_votes"]
            + w["familiarity"] * st["p_fam"]
            + w["quality"] * st["p_qual"]
            + w["axes"] * st["p_axes"]
        )
        has_svd_eff = st["has_svd"]
        p_svd_eff = st["p_svd"]

        if fill_svd_scores is not None:
            raw_imp = fill_svd_scores[pos]
            if np.isfinite(raw_imp).any():
                raw_real = st["raw_svd"]
                if has_svd_eff.any() and (~has_svd_eff).any():
                    imp_miss = raw_imp[~has_svd_eff]
                    mu_r, sd_r = float(raw_real[has_svd_eff].mean()), float(raw_real[has_svd_eff].std())
                    mu_i, sd_i = float(imp_miss.mean()), float(imp_miss.std())
                    scaled = ((imp_miss - mu_i) / sd_i * sd_r + mu_r) if sd_i > 0 else np.full_like(imp_miss, mu_r)
                    combined = raw_real.copy()
                    combined[~has_svd_eff] = scaled
                    p_svd_eff = re._percentile(combined)
                    has_svd_eff = np.ones(len(rows), dtype=bool)
                elif not has_svd_eff.any():
                    p_svd_eff = re._percentile(raw_imp)
                    has_svd_eff = np.ones(len(rows), dtype=bool)

        base_num = base_always + np.where(has_svd_eff, w_svd * p_svd_eff, 0.0)
        base_den = always_w + np.where(has_svd_eff, w_svd, 0.0)

        if content_scores is not None and w_content > 0:
            c_raw = content_scores[pos]
            has_c = np.isfinite(c_raw)
            if has_c.any():
                p_c = np.zeros(len(rows), dtype=np.float64)
                p_c[has_c] = re._percentile(c_raw[has_c])
                active = has_c if gate_masks is None else (has_c & gate_masks[pos])
                w_c = np.where(active, w_content, 0.0)
                num = (1.0 - w_c) * base_num + w_c * p_c
                denom = (1.0 - w_c) * base_den + w_c
            else:
                num, denom = base_num, base_den
        else:
            num, denom = base_num, base_den

        scores = num / denom
        rel10 = rows[np.argsort(-scores, kind="stable")[:10]].tolist()
        lists_nr.append(rel10)
        rel = st["rel"]
        hits_nr[pos] = sum(r in rel for r in rel10)
        hits_union[pos] = sum(r in rel for r in (set(st["opt10"]) | set(rel10)))
        rel_pos = st["rel_pos"]
        if rel_pos:
            pct_nr[pos] = float(np.mean([np.mean(scores < scores[p]) + 0.5 * np.mean(scores == scores[p]) for p in rel_pos]))

    return {
        "pct_nr": pct_nr,
        "hits_nr": hits_nr,
        "hits_union": hits_union,
        "jaccard": _mean_jaccard(lists_nr),
        "n_celebs_with_rel": int(np.isfinite(pct_nr).sum()),
    }


def releases_wiki_alts_step(
    cat: Catalog,
    limit: int | None = None,
    wiki_db: Path = Path("data/cache/wiki.sqlite"),
) -> dict:
    """D-171: 4-family out-of-sample (pre-2023 fit) wiki.sqlite evaluation with Holm-Bonferroni."""
    from contracts.schemas import Filters
    from ml.engine import reranker_explainer as re

    from .themes import celebrities

    years = cat.df["year"].to_numpy()
    votes = cat.df["num_votes"].to_numpy()
    has_movie_id = cat.df["movie_id"].is_not_null().to_numpy()
    imdb_z = cat.df["imdb_z"].to_numpy().astype(np.float64)
    fit_mask = (votes >= hs.MIN_VOTES) | ((years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES))
    fit_pre2023 = fit_mask & (years < 2023)

    celebs = celebrities(cat, fit_mask)
    if limit is not None:
        celebs = celebs[:limit]

    reps = _build_wiki_alts_reps(cat, fit_pre2023, wiki_db)
    bg_means = {
        name: np.asarray(vecs[fit_pre2023 & has_vec].mean(axis=0)).ravel().astype(np.float32)
        for name, (vecs, has_vec) in reps.items()
        if (fit_pre2023 & has_vec).any()
    }

    # Family B: Ridge SVD-64 imputer trained strictly on year < 2023
    D_norm, _ = reps["doc_minilm"]
    Z_plus, _ = reps["plot_unified_kw_lsa128"]
    Z_rec, _ = reps["rec_lsa128"]
    X_imp = np.hstack([D_norm, Z_plus, Z_rec]).astype(np.float32)
    has_real_svd = np.linalg.norm(cat.svd, axis=1) > 0
    train_pre2023 = (years < 2023) & has_real_svd
    V_imp, best_alpha, oof_cosine, oof_by_alpha = _fit_ridge_svd_imputer(X_imp, cat.svd, train_pre2023)
    V_seen = np.where(has_real_svd[:, None], cat.svd, V_imp)

    celeb_states: list[dict] = []
    for person in celebs:
        u = _U(person, cat)
        rel = set(u.liked.tolist())
        lanes = re.rank_candidates(u.vector, cat, k=10)
        opt10 = [cat.idx[c.film.tconst] for c in lanes.optimal]
        mask = re._mask(u.vector, cat, Filters())
        free = np.ones(cat.df.height, dtype=bool)
        free[opt10] = False
        cand = mask & free & (years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES)
        rows = np.flatnonzero(cand)

        row_years = years[rows]
        log_votes = np.log(np.maximum(votes[rows], 1))
        p_votes = np.empty(len(rows), dtype=np.float64)
        for yr in np.unique(row_years):
            in_yr = row_years == yr
            p_votes[in_yr] = re._percentile(log_votes[in_yr])

        fam_raw = hs.familiarity(u.vector, cat)[rows]
        p_fam = re._percentile(fam_raw)
        p_qual = re._percentile(imdb_z[rows])
        p_axes = re._percentile(hs.axis_affinity(u.vector, cat)[rows])

        sig = hs.collaborative(u.vector, cat)
        has_svd = (sig is not None) & has_movie_id[rows]
        raw_svd = sig[rows] if sig is not None else np.zeros(len(rows), dtype=np.float64)
        p_svd = np.zeros(len(rows), dtype=np.float64)
        if has_svd.any():
            p_svd[has_svd] = re._percentile(raw_svd[has_svd])

        rows_in, vals_in = hs.svd_inputs(u.vector, cat)
        u_svd = (vals_in @ V_seen[rows_in]).astype(np.float32) if len(rows_in) else None

        celeb_states.append({
            "person": person,
            "rows": rows,
            "opt10": opt10,
            "rel": rel,
            "rel_pos": [pos for pos, r in enumerate(rows) if r in rel],
            "p_votes": p_votes,
            "p_fam": p_fam,
            "p_qual": p_qual,
            "p_axes": p_axes,
            "has_svd": has_svd,
            "raw_svd": raw_svd,
            "p_svd": p_svd,
            "blindspot_mask": (fam_raw == 0) & (~has_svd),
            "u_svd": u_svd,
        })

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(celebs))
    tune_idx = perm[: len(celebs) // 2]
    report_idx = perm[len(celebs) // 2 :]

    # Precompute content profiles for all (src, mode) pairs needed by A, C, D
    content_pairs = [
        ("rec_tfidf", "maxsim_5"), ("rec_tfidf", "all_centered"),
        ("rec_lsa128", "maxsim_5"), ("rec_lsa128", "all_centered"),
        ("plot_clean_lsa128", "maxsim_5"), ("plot_clean_lsa128", "all_centered"),
        ("wiki_plus_kw", "maxsim_5"), ("wiki_plus_kw", "all_centered"),
    ]
    profiles: dict[tuple[str, str], list] = {}
    for src, mode in content_pairs:
        vecs, has_vec = reps[src]
        bg = bg_means.get(src) if mode == "all_centered" else None
        profiles[(src, mode)] = [
            _content_profile(st["person"], cat, vecs, has_vec, mode, bg)
            for st in celeb_states
        ]

    # Define all variants per family
    variants: list[dict] = []
    for src in ("rec_tfidf", "rec_lsa128"):
        for mode in ("maxsim_5", "all_centered"):
            for w in (0.10, 0.15):
                variants.append({"family": "A", "key": f"{src}|{mode}|w={w:.2f}", "kind": "content", "src": src, "mode": mode, "w": w, "gated": False})

    variants.append({"family": "B", "key": "svd_imp|fill_svd|w=0.20", "kind": "fill_svd", "w": 0.0})
    for w in (0.15, 0.25):
        variants.append({"family": "B", "key": f"svd_imp|6th_signal|w={w:.2f}", "kind": "svd_6th", "w": w})

    for mode in ("maxsim_5", "all_centered"):
        for w in (0.10, 0.15):
            variants.append({"family": "C", "key": f"plot_clean_lsa128|{mode}|w={w:.2f}", "kind": "content", "src": "plot_clean_lsa128", "mode": mode, "w": w, "gated": False})

    for src in ("rec_lsa128", "plot_clean_lsa128", "wiki_plus_kw"):
        for mode in ("maxsim_5", "all_centered"):
            variants.append({"family": "D", "key": f"{src}|{mode}|blindspot|w=0.15", "kind": "content", "src": src, "mode": mode, "w": 0.15, "gated": True})
            variants.append({"family": "D", "key": f"{src}|{mode}|tiebreak|w=0.05", "kind": "content", "src": src, "mode": mode, "w": 0.05, "gated": False})

    def _eval_variant(v: dict, idxs: np.ndarray, shuffled: bool = False) -> dict:
        n_sub = len(idxs)
        if v["kind"] == "content":
            vecs, has_vec = reps[v["src"]]
            profs = profiles[(v["src"], v["mode"])]
            c_scores = [
                _score_content_profile(
                    vecs,
                    has_vec,
                    celeb_states[idxs[pos]]["rows"],
                    profs[idxs[(pos + 1) % n_sub] if shuffled else idxs[pos]],
                    v["mode"],
                )
                for pos in range(n_sub)
            ]
            g_masks = [celeb_states[idx]["blindspot_mask"] for idx in idxs] if v["gated"] else None
            return _eval_releases_variant(celeb_states, idxs, w_content=v["w"], content_scores=c_scores, gate_masks=g_masks)

        imp_scores = [
            (
                (V_imp[celeb_states[idxs[pos]]["rows"]] @ celeb_states[idxs[(pos + 1) % n_sub] if shuffled else idxs[pos]]["u_svd"]).astype(np.float64)
                if celeb_states[idxs[(pos + 1) % n_sub] if shuffled else idxs[pos]]["u_svd"] is not None
                else np.full(len(celeb_states[idxs[pos]]["rows"]), np.nan, dtype=np.float64)
            )
            for pos in range(n_sub)
        ]
        if v["kind"] == "fill_svd":
            return _eval_releases_variant(celeb_states, idxs, w_content=0.0, fill_svd_scores=imp_scores)
        return _eval_releases_variant(celeb_states, idxs, w_content=v["w"], content_scores=imp_scores)

    tune_base = _eval_releases_variant(celeb_states, tune_idx)
    tune_rows: dict[str, dict] = {"baseline": _summarize_releases_content(tune_base)}
    tune_res_map: dict[str, dict] = {}
    for v in variants:
        res = _eval_variant(v, tune_idx, shuffled=False)
        tune_res_map[v["key"]] = res
        summary = _summarize_releases_content(res, tune_base)
        summary["family"] = v["family"]
        summary["eligible"] = bool(
            res["jaccard"] <= RELEASES_MAX_JACCARD
            and res["hits_union"].mean() >= tune_base["hits_union"].mean()
        )
        tune_rows[v["key"]] = summary

    # Select best variant per family on tune
    family_winners: dict[str, dict] = {}
    for fam in ("A", "B", "C", "D"):
        fam_vars = [v for v in variants if v["family"] == fam]
        elig = [v for v in fam_vars if tune_rows[v["key"]]["eligible"]]
        if elig:
            win_v = max(elig, key=lambda v: tune_rows[v["key"]]["pct_new_releases"])
            elig_flag = True
        else:
            jac_ok = [v for v in fam_vars if tune_rows[v["key"]]["jaccard"] <= RELEASES_MAX_JACCARD]
            pool = jac_ok if jac_ok else fam_vars
            win_v = max(pool, key=lambda v: tune_rows[v["key"]]["pct_new_releases"])
            elig_flag = False
        family_winners[fam] = {**win_v, "eligible_on_tune": elig_flag}

    all_elig = [v for v in variants if tune_rows[v["key"]]["eligible"]]
    if all_elig:
        overall_win = max(all_elig, key=lambda v: tune_rows[v["key"]]["pct_new_releases"])
        overall_elig = True
    else:
        overall_win = max(variants, key=lambda v: tune_rows[v["key"]]["pct_new_releases"])
        overall_elig = False

    # Evaluate on report
    report_base = _eval_releases_variant(celeb_states, report_idx)
    report_families: dict[str, dict] = {}
    p_base_list: list[float] = []
    p_shuf_list: list[float] = []
    fam_order = ("A", "B", "C", "D")

    for fam in fam_order:
        win_v = family_winners[fam]
        rep_win = _eval_variant(win_v, report_idx, shuffled=False)
        rep_shuf = _eval_variant(win_v, report_idx, shuffled=True)
        vs_base = _paired_with_p(rep_win["pct_nr"], report_base["pct_nr"])
        vs_shuf = _paired_with_p(rep_win["pct_nr"], rep_shuf["pct_nr"])
        p_base_list.append(vs_base["p_value"])
        p_shuf_list.append(vs_shuf["p_value"])

        summary = _summarize_releases_content(rep_win, report_base)
        summary["pct_vs_baseline"] = vs_base
        summary["pct_vs_shuffled"] = vs_shuf
        summary["family"] = fam
        summary["selected_key"] = win_v["key"]
        summary["eligible_on_tune"] = win_v["eligible_on_tune"]
        summary["shuffled"] = _summarize_releases_content(rep_shuf, report_base)
        report_families[fam] = summary

    holm_base = _holm_bonferroni(p_base_list)
    holm_shuf = _holm_bonferroni(p_shuf_list)
    base_hits_union = float(report_base["hits_union"].mean())
    sig_count = 0
    for i, fam in enumerate(fam_order):
        rf = report_families[fam]
        rf["p_holm_vs_baseline"] = holm_base[i]
        rf["p_holm_vs_shuffled"] = holm_shuf[i]
        is_sig = bool(
            holm_base[i] < 0.05
            and holm_shuf[i] < 0.05
            and rf["hits_union"] >= base_hits_union
            and rf["jaccard"] <= RELEASES_MAX_JACCARD
        )
        rf["significant_after_holm"] = is_sig
        if is_sig:
            sig_count += 1

    return {
        "celebrities": len(celebs),
        "split": {"tune": len(tune_idx), "report": len(report_idx)},
        "ridge_imputer": {
            "train_pre2023_count": int(train_pre2023.sum()),
            "best_alpha": best_alpha,
            "oof_cosine": oof_cosine,
            "oof_cosine_by_alpha": oof_by_alpha,
        },
        "selected_by_family": {
            fam: {"key": v["key"], "eligible_on_tune": v["eligible_on_tune"]}
            for fam, v in family_winners.items()
        },
        "overall_selected": {
            "family": overall_win["family"],
            "key": overall_win["key"],
            "eligible_on_tune": overall_elig,
        },
        "tune": tune_rows,
        "report": {
            "baseline": _summarize_releases_content(report_base),
            "families": report_families,
        },
        "significant_families_count": sig_count,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="ablation", choices=["ablation", "person", "scenes", "famgrid", "calib", "calib2", "roles", "themes", "final", "svd", "calib3", "calib3-report", "baselines2", "releases", "releases_content", "releases_wiki_alts"])
    ap.add_argument("--chosen", help="calib3-report: the variant chosen on the tuning users")
    ap.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    ap.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--exports-dir", type=Path, default=Path("data/raw/letterboxd"))
    ap.add_argument("--show", metavar="OWNER", help="print the owner's top 12 per variant (local only)")
    ap.add_argument("--limit", type=int, default=None, help="limit users/celebrities for smoke testing")
    args = ap.parse_args()
    if args.out is None:
        if args.step == "releases_content":
            args.out = Path("reports/releases_content.json")
        elif args.step == "releases_wiki_alts":
            args.out = Path("reports/releases_wiki_alts.json")
        else:
            args.out = Path("reports/stratified.json")
    logging.disable(logging.WARNING)
    cat = load_catalog(args.data_dir)
    base = base_candidates(cat, args.data_dir)
    bands = Bands(cat, base)
    users = [] if args.step in ("svd", "calib3", "calib3-report", "baselines2", "releases", "releases_content", "releases_wiki_alts") else tuning_users(cat, args.eval_dir, base, report=args.step == "final")
    if args.step == "ablation":
        out = {"rows": table(run(users, cat, bands, ablation_scorers(cat)), "motor")}
    elif args.step == "person":
        out = person_step(users, cat, bands)
    elif args.step == "scenes":
        out = scenes_step(users, cat, bands)
    elif args.step == "famgrid":
        out = famgrid_step(users, cat, bands)
    elif args.step == "calib":
        out = calib_step(users, cat, bands, args.exports_dir, args.show)
    elif args.step == "roles":
        out = roles_step(users, cat, bands)
    elif args.step == "themes":
        out = themes_step(users, cat, bands, args.data_dir)
    elif args.step == "svd":
        out = svd_step(cat, bands, args.data_dir)
    elif args.step == "baselines2":
        out = baselines2_step(cat, bands, args.data_dir, chosen=args.chosen)
    elif args.step in ("calib3", "calib3-report"):
        out = calib3_step(cat, bands, args.data_dir, report=args.step == "calib3-report", chosen=args.chosen)
    elif args.step == "releases":
        out = releases_step(cat, bands, args.data_dir, args.eval_dir, limit=args.limit)
    elif args.step == "releases_content":
        out = releases_content_step(cat, limit=args.limit)
    elif args.step == "releases_wiki_alts":
        out = releases_wiki_alts_step(cat, limit=args.limit)
    elif args.step == "final":
        out = final_step(users, cat, bands, args.data_dir, args.eval_dir)
    else:
        out = calib2_step(users, cat, bands, args.exports_dir, args.show)
    bar = {"calib3": "D-146", "calib3-report": "D-146", "baselines2": "D-149", "releases_content": "D-169", "releases_wiki_alts": "D-171"}.get(args.step, "D-133")
    out = {"step": args.step, "users": out.get("n_users", len(users)), "bar": bar, **out}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.out.read_text("utf-8")) if args.out.exists() else {}
    report[args.step] = out
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"usuarios: {len(users)}   pct = percentil en la franja · kl · dlv = Δ mediana log votos · ndcg10_liked")
    if args.step == "baselines2":
        print(f"usuarios: {out['n_users']}   famosos: {out['celebrities']}   calibración: {out['calibration']}")
        for name, r in out["rows"].items():
            d = r.get("pct_vs_motor")
            print(f"  {name:46s} pct {r['pct']:.4f}  ndcg {r['ndcg']:.4f}  kl20 {r['kl20']:.3f}  "
                  f"famosos {r['celebrity_hits100']:.2f}  votos {r['median_votes_top10']:,}  votos famosos {r['celebrity_median_votes_top10']:,}"
                  + (f"  Δpct {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]" if d else ""))
        return
    if args.step.startswith("calib3"):
        print(f"elegida: {out['chosen']}   usuarios: {out['n_users']} ({out['split']})")
        for name, r in out["rows"].items():
            d = r.get("kl20_vs_current")
            print(f"  {name:14s} ndcg {r['ndcg']:.4f} ({r['ndcg_change']:+.1%})  kl20 {r['kl20']:.3f}"
                  + (f"  Δkl20 {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]" if d else "")
                  + f"  mediana votos top10 {r['median_votes_top10']:,}")
        return
    if args.step == "releases":
        print(f"decisión (D-145): {out['decision']}")
        d = out["union_vs_opt20"]
        ml = out["movielens"]
        v = out["variant"]
        vd = v["union_vs_opt20"]
        print(f"famosos ({out['celebrities']}): opt20 {out['hits_opt20']:.3f}  opt10+estrenos10 {out['hits_union']:.3f}"
              f"  Δ {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
              f"  jaccard {out['jaccard']:.4f} (votos {out['jaccard_votes']:.4f})")
        print(f"movielens ({ml['users']}): pct {ml['pct_old']:.4f} → {ml['pct_new']:.4f}"
              f"  ndcg {ml['ndcg_old']:.4f} → {ml['ndcg_new']:.4f}")
        print(f"variante (pop 0.15, fam 0.45): opt10+estrenos10 {v['hits_union']:.3f}"
              f"  Δ {vd['diff']:+.3f} [{vd['ci_low']:+.3f}, {vd['ci_high']:+.3f}]"
              f"  jaccard {v['jaccard']:.4f}")
        d179 = out["optimal_excludes_new_releases"]
        bd = d179["b_vs_a"]
        print(f"D-181 (optimal sin 2023+): {d179['decision']}  "
              f"A {d179['hits_union_a']:.3f} → B {d179['hits_union_b']:.3f}  "
              f"Δ {bd['diff']:+.3f} [{bd['ci_low']:+.3f}, {bd['ci_high']:+.3f}]  "
              f"jaccard {d179['jaccard_nr_a']:.4f} → {d179['jaccard_nr_b']:.4f}  "
              f"opt_pct {d179['optimal_pct_a']:.4f} → {d179['optimal_pct_b']:.4f}  "
              f"opt_ndcg10 {d179['optimal_ndcg10_a']:.4f} → {d179['optimal_ndcg10_b']:.4f}")
        return
    if args.step == "releases_content":
        sel = out["selected"]
        rep = out["report"]
        print(f"passes_d169: {out['passes_d169']}   selected: {sel['key']}   gates: {out['gates_d169']}")
        for label in ("baseline", "winner", "shuffled"):
            r = rep[label]
            d_pct = r.get("pct_vs_baseline")
            d_shuf = r.get("pct_vs_shuffled")
            print(
                f"  {label:10s} pct {r['pct_new_releases']:.5f}  hits_nr {r['hits_new_releases']:.4f}"
                f"  hits_union {r['hits_union']:.4f}  jaccard {r['jaccard']:.4f}  n_rel {r['n_celebs_with_rel']}"
                + (f"  Δbase {d_pct['diff']:+.5f} [{d_pct['ci_low']:+.5f}, {d_pct['ci_high']:+.5f}]" if d_pct else "")
                + (f"  Δshuf {d_shuf['diff']:+.5f} [{d_shuf['ci_low']:+.5f}, {d_shuf['ci_high']:+.5f}]" if d_shuf else "")
            )
        return
    if args.step == "releases_wiki_alts":
        rep = out["report"]
        b = rep["baseline"]
        ri = out["ridge_imputer"]
        print(f"significant_families_count: {out['significant_families_count']}   ridge alpha={ri['best_alpha']} oof_cos={ri['oof_cosine']:.5f}")
        print(f"  baseline   pct {b['pct_new_releases']:.5f}  hits_nr {b['hits_new_releases']:.4f}  hits_union {b['hits_union']:.4f}  jaccard {b['jaccard']:.4f}")
        for fam in ("A", "B", "C", "D"):
            r = rep["families"][fam]
            db = r["pct_vs_baseline"]
            ds = r["pct_vs_shuffled"]
            print(
                f"  Fam {fam} ({r['selected_key']})  pct {r['pct_new_releases']:.5f}  hits_union {r['hits_union']:.4f}"
                f"  jaccard {r['jaccard']:.4f}  Δbase {db['diff']:+.5f} (p_holm={r['p_holm_vs_baseline']:.5f})"
                f"  Δshuf {ds['diff']:+.5f} (p_holm={r['p_holm_vs_shuffled']:.5f})  sig={r['significant_after_holm']}"
            )
        return
    if args.step == "svd":
        print(f"w2 elegido en ajuste: {out['w2']}   entra: {out['enters']}")
        print(json.dumps(out["celebrities"], ensure_ascii=False))
        for part in ("tuning", "rows"):
            print(part)
            for name, r in out[part].items():
                d = r.get("pct_vs_M")
                print(f"  {name:10s} pct {r['pct']:.4f}  ndcg {r['ndcg']:.4f}  kl20 {r['kl20']:.3f}"
                      + (f"  Δpct {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]" if d else "")
                      + f"  franjas {r['pct_by_band']}")
        return
    if args.step == "final":
        print(json.dumps(out["movielens_rule"], ensure_ascii=False))
        print(f"relevantes por franja: {out['band_counts']}")
    if args.step in ("themes", "final"):
        if "best" in out:
            print(f"mejor: {out['best']}   entra: {out['enters']}   relevantes por franja: {out['band_counts']}")
        for name, r in out["rows"].items():
            d = r.get("pct_vs_motor")
            print(f"  {name:38s} pct {r['pct']:.4f}  ndcg {r['ndcg']:.4f}  kl20 {r['kl20']:.3f}"
                  + (f"  Δpct {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]" if d else "")
                  + f"  franjas {r['pct_by_band']}")
        return
    if args.step == "calib2":
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False))
        for name, r in out["rows"].items():
            print(f"  {name:24s} {json.dumps(r, ensure_ascii=False)}")
        return
    for name, r in out["rows"].items():
        if "famosos" in r:
            d = r.get("kl_vs_ref", {})
            print(f"  {name:34s} pct {r['pct']:.4f}  kl {r['kl']:.3f}  dlv {r['dlv']:+.2f}  ndcg {r['ndcg']:.4f}  "
                  f"famosos {r['famosos']}  wl {r['watchlists']}" + (f"  Δkl {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]" if d else ""))
            continue
        extra = ""
        if "pct_vs_ref" in r:
            d = r["pct_vs_ref"]
            extra = f"  Δpct {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"
        print(f"  {name:34s} pct {r['pct']:.4f}  kl {r['kl']:.3f}  dlv {r['dlv']:+.2f}  ndcg {r['ndcg']:.4f}{extra}")
    if "coverage_by_band" in out:
        print("cobertura dir/guion vistos por franja (relevantes | candidatas):")
        c = out["coverage_by_band"]
        print("  " + "  ".join(f"{a:.2f}|{b:.2f}" for a, b in zip(c["relevant"], c["candidates"])))


if __name__ == "__main__":
    main()
