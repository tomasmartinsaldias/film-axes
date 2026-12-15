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
SEED = 42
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
               "solo persona actual": lambda u: hs.person_affinity(u.vector, cat)}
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
    # coverage by band: share of relevant films with any director/writer seen before, against candidates
    cov = {"relevant": np.zeros(BANDS), "relevant_n": np.zeros(BANDS), "cand": np.zeros(BANDS), "cand_n": np.zeros(BANDS)}
    for u in users:
        has = combo(u, "fam", dw) > 0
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

    path = cache_dir / f"scenes_crew_r{resolution:g}_n{W.shape[0]}.npy"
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
    return {"rows": table(res, "motor"), "rows_vs_fam": table(res, "motor + 0.1 fam")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="ablation", choices=["ablation", "person", "scenes", "famgrid"])
    ap.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    ap.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--out", type=Path, default=Path("reports/stratified.json"))
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    cat = load_catalog(args.data_dir)
    base = base_candidates(cat)
    bands = Bands(cat, base)
    users = tuning_users(cat, args.eval_dir, base)
    if args.step == "ablation":
        out = {"rows": table(run(users, cat, bands, ablation_scorers(cat)), "motor")}
    elif args.step == "person":
        out = person_step(users, cat, bands)
    elif args.step == "scenes":
        out = scenes_step(users, cat, bands)
    else:
        out = famgrid_step(users, cat, bands)
    out = {"step": args.step, "users": len(users), "bar": "D-133", **out}
    report = json.loads(args.out.read_text("utf-8")) if args.out.exists() else {}
    report[args.step] = out
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"usuarios: {len(users)}   pct = percentil en la franja · kl · dlv = Δ mediana log votos · ndcg10_liked")
    for name, r in out["rows"].items():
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
