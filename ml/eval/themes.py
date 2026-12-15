"""Phase 0 of issue #82: do NMF themes of the Tag Genome beat the current engine? Bar fixed in D-130.

    python -m ml.eval.themes --data-dir data/artifacts --exports-dir data/raw/letterboxd

Candidates for every method: unseen, >= 5,000 votes, real Genome and a MovieLens id. Rankings are plain top-k by
score (no MMR), the same for every method, except the MovieLens control, which uses the app's `harness.top_k`.
Variants, k, half-life and lambda are picked on the tuning half of the celebrities (seed 42) and reported once on the
other half. Writes only aggregates to reports/themes_phase0.json; titles and lanes of personal exports are printed
locally with --show and never written.
"""

import argparse
import glob
import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import HistoryItem, UserVector
from ml.engine import hybrid_scorer as hs
from ml.engine import letterboxd_parser as lp
from ml.engine.catalog import Catalog, load_catalog

from .harness import Evaluator, load_users, ndcg, paired, split_users, top_k

SEED = 42
MIN_VOTES = 5000
TOP = 100
KS = (20, 30, 40)
HALF_LIVES = (6, 12, 21)  # months
PROFILES = ("perfil", "carriles", "item")
KNN_MODES = ("none", "core0.5", "core1", "anchors0.5", "anchors1")
MOTOR_W1 = (0.3, 0.55)
SHRINK = 10.0
LOVED_STARS = 4.5
MAX_LANES = 3
MIN_PER_LANE = 5
ITEM_TOP = 3
MIN_RATED, MIN_RELEVANT = 50, 3
GAIN, CI_LEVEL = 0.05, 0.0
WATCHLIST_FLOOR, ML_FLOOR = -0.10, -0.10
MIN_WATCHLIST = 50
MONTH = 30.44


# --- themes ---------------------------------------------------------------------------------------------------------

def fit_themes(cat: Catalog, data_dir: Path, k: int, cache_dir: Path) -> tuple[np.ndarray, list[list[str]]]:
    """(N, k) L2-normalized theme vectors (zeros without Genome) and the 8 top tags of each theme."""
    cache = cache_dir / f"themes_nmf_k{k}.npz"
    g = pl.read_parquet(data_dir / "genome_pre2019.parquet")
    tags = pl.read_csv(data_dir / "genome_tags.csv")["tag"].to_list()
    keep = [i for i, t in enumerate(g["tconst"]) if t in cat.idx]
    rows = np.array([cat.idx[t] for t in g["tconst"].gather(keep)])
    key = np.array(g["tconst"].gather(keep).to_list())
    z = np.load(cache) if cache.exists() else None
    if z is not None and "tconst" in z.files and np.array_equal(z["tconst"], key):
        W, H = z["W"], z["H"]
    else:  # missing, or built on another catalog or Genome
        from sklearn.decomposition import NMF

        X = g.drop("tconst").to_numpy().astype(np.float32)[keep]
        X = np.maximum(0, X - np.median(X, axis=0))
        model = NMF(k, init="nndsvda", random_state=SEED, max_iter=500)
        W = model.fit_transform(X)
        H = model.components_
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache, W=W, H=H, tconst=key)
    T = np.zeros((cat.df.height, k), np.float32)
    T[rows] = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
    names = [[tags[j] for j in np.argsort(-H[c])[:8]] for c in range(k)]
    return T, names


# --- loved core and theme scores ------------------------------------------------------------------------------------

def recency(items: list[HistoryItem], half_life_months: float) -> np.ndarray:
    previous = lp.HALF_LIFE_DAYS
    lp.HALF_LIFE_DAYS = half_life_months * MONTH
    try:
        return lp._recency_weights(items)
    finally:
        lp.HALF_LIFE_DAYS = previous


def loved_mask(items: list[HistoryItem]) -> np.ndarray:
    """4.5 stars or more (or the own 80th percentile if higher), or a heart. No IMDb."""
    stars = np.array([h.rating if h.rating is not None else np.nan for h in items])
    bar = LOVED_STARS
    if np.isfinite(stars).any():
        bar = max(bar, float(np.nanquantile(stars, 0.8)))
    return np.array([(h.rating is not None and h.rating >= bar) or h.liked for h in items])


@dataclass
class Profile:
    rows: np.ndarray  # catalog rows of the seen films with themes
    w: np.ndarray  # recency weights
    loved: np.ndarray  # bool over rows
    core: list[str] = field(default_factory=list)  # loved tconsts (all history), most recent first


def profile(items: list[HistoryItem], cat: Catalog, has: np.ndarray, half_life: float) -> Profile:
    known = [h for h in items if h.tconst in cat.idx]
    w_all = recency(known, half_life)
    loved_all = loved_mask(known)
    core = [known[i].tconst for i in np.argsort(-w_all, kind="stable") if loved_all[i]]
    keep = np.array([has[cat.idx[h.tconst]] for h in known])
    rows = np.array([cat.idx[h.tconst] for h in known], dtype=int)
    return Profile(rows[keep], w_all[keep], loved_all[keep], core)


def theme_score(kind: str, p: Profile, T: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, dict]:
    """(N,) theme similarity (only meaningful on candidates) and diagnostics (lanes)."""
    out = np.zeros(len(T))
    if not p.loved.any():
        return out, {}
    L, wl = T[p.rows[p.loved]], p.w[p.loved]
    if kind == "perfil":
        n = len(L)
        vec = (wl @ L / wl.sum() - p.w @ T[p.rows] / p.w.sum()) * n / (n + SHRINK)
        out[cand] = T[cand] @ vec / (np.linalg.norm(vec) + 1e-9)
        return out, {"vec": vec}
    if kind == "carriles":
        labels = lanes(L)
        centers = np.stack([wl[labels == c] @ L[labels == c] / wl[labels == c].sum() for c in np.unique(labels)])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-9
        sims = T[cand] @ centers.T
        out[cand] = sims.max(1)
        return out, {"labels": labels, "centers": centers, "lane_of": sims.argmax(1)}
    # item: mean of the ITEM_TOP highest recency-scaled cosines against the loved films
    sims = (T[cand] @ L.T) * (0.5 + 0.5 * wl)
    k = min(ITEM_TOP, sims.shape[1])
    out[cand] = np.partition(sims, -k, axis=1)[:, -k:].mean(1)
    return out, {}


def lanes(L: np.ndarray) -> np.ndarray:
    """GMM with BIC, k from 1 to MAX_LANES, at least MIN_PER_LANE loved films per lane."""
    from sklearn.mixture import GaussianMixture

    best, best_bic = np.zeros(len(L), int), np.inf
    for k in range(1, MAX_LANES + 1):
        if len(L) < k * MIN_PER_LANE:
            break
        gm = GaussianMixture(k, covariance_type="diag", random_state=SEED, reg_covar=1e-3).fit(L)
        labels = gm.predict(L)
        if k > 1 and np.bincount(labels, minlength=k).min() < MIN_PER_LANE:
            continue
        if (bic := gm.bic(L)) < best_bic:
            best, best_bic = labels, bic
    return best


def z(s: np.ndarray, cand: np.ndarray) -> np.ndarray:
    return (s - s[cand].mean()) / (s[cand].std() + 1e-9)


def knn_signal(user: UserVector, pool: list[str], cat: Catalog) -> np.ndarray:
    sig = hs.collaborative(user.model_copy(update={"anchors_pool": pool}), cat)
    return np.zeros(len(cat.idx)) if sig is None else sig


# --- per-person evaluation ------------------------------------------------------------------------------------------

@dataclass
class Person:
    name: str
    items: list[HistoryItem]
    relevant: set[int]
    cand: np.ndarray


def all_scores(person: Person, cat: Catalog, themes: dict, has: np.ndarray,
               only: set[str] | None = None) -> dict[str, np.ndarray]:
    """Every method's (N,) scores for one person (or only the named theme variants)."""
    cand = person.cand
    user = lp.user_from_history(person.items, [], cat)
    out = {f"motor_w1={w1}": hs.score(user, cat, weights={**hs.WEIGHTS, "w1": w1}) for w1 in MOTOR_W1}
    out["popularidad"] = cat.df["num_votes"].to_numpy().astype(float)
    knn_anchors = z(knn_signal(user, user.anchors_pool, cat), cand)
    out["knn_anclas"] = knn_anchors  # diagnostics: item-KNN alone, never picked
    for hl in HALF_LIVES:
        if only is not None and not any(f"|hl={hl}|" in o for o in only):
            continue
        p = profile(person.items, cat, has, hl)
        knn_core = z(knn_signal(user, p.core, cat), cand) if p.core else knn_anchors
        out[f"knn_nucleo|hl={hl}"] = knn_core
        for k, (T, _) in themes.items():
            for kind in PROFILES:
                if only is not None and not any(o.startswith(f"{kind}|k={k}|hl={hl}|") for o in only):
                    continue
                th = z(theme_score(kind, p, T, cand)[0], cand)
                for mode in KNN_MODES:
                    name = f"{kind}|k={k}|hl={hl}|{mode}"
                    if mode == "none":
                        out[name] = th
                    else:
                        lam = float(mode.removeprefix("core").removeprefix("anchors"))
                        out[name] = th + lam * (knn_core if mode.startswith("core") else knn_anchors)
    return out


def hits(scores: np.ndarray, person: Person, votes: np.ndarray, median: float) -> tuple[int, int, int, float]:
    s = np.where(person.cand, scores, -np.inf)
    top = np.argpartition(-s, TOP)[:TOP]
    top = top[np.argsort(-s[top], kind="stable")]
    hit = np.array([r in person.relevant for r in top])
    return int(hit[:12].sum()), int(hit.sum()), int((hit & (votes[top] < median)).sum()), float(np.median(votes[top]))


def evaluate(people: list[Person], cat: Catalog, themes: dict, has: np.ndarray) -> dict[str, np.ndarray]:
    """{method: (people, 4) array of hits@12, hits@100, long-tail hits@100, median votes of the top 100}."""
    votes = cat.df["num_votes"].to_numpy()
    res: dict[str, list] = {}
    for person in people:
        median = float(np.median(votes[person.cand]))
        for name, s in all_scores(person, cat, themes, has).items():
            res.setdefault(name, []).append(hits(s, person, votes, median))
    return {k: np.array(v, dtype=float) for k, v in res.items()}


# --- populations ----------------------------------------------------------------------------------------------------

def base_candidates(cat: Catalog, has: np.ndarray) -> np.ndarray:
    return (cat.df["num_votes"].to_numpy() >= MIN_VOTES) & has & cat.df["movie_id"].is_not_null().to_numpy()


CELEBRITIES = Path("data/curated/public_profiles/fameboxd_entries.parquet")


def celebrities(cat: Catalog, base: np.ndarray, path: Path = CELEBRITIES) -> list[Person]:
    """Hide the most recent 20 % of rated entries; relevant = hidden with max(4.5, own p80) or more (cap 5).

    The profile keeps every rated entry before the cut and unrated entries dated before it; hidden films never
    reach the profile and are only candidates if unseen otherwise.
    """
    e = pl.read_parquet(path).filter(
        pl.col("date").is_not_null() & pl.col("tconst").is_in(list(cat.idx)))
    people = []
    for (user,), grp in sorted(e.group_by("username"), key=lambda x: x[0][0]):
        rated = grp.filter(pl.col("rating").is_not_null()).sort("date", "tconst")
        if rated.height < MIN_RATED:
            continue
        cut = int(rated.height * 0.8)
        cut_date = rated["date"][cut]
        bar = min(max(LOVED_STARS, float(np.quantile(rated["rating"].to_numpy(), 0.8))), 5.0)
        future = rated[cut:]
        hidden = set(future["tconst"])
        before = grp.filter(~pl.col("tconst").is_in(list(hidden))
                            & (pl.col("rating").is_not_null() | (pl.col("date") < cut_date)))
        items = [HistoryItem(tconst=t, rating=None if r is None else float(r),
                             watched_date=date.fromisoformat(d[:10]), review=None,
                             logged_date=date.fromisoformat(d[:10]))
                 for t, r, d in before.unique("tconst", keep="first").select("tconst", "rating", "date").iter_rows()]
        cand = base.copy()
        cand[[cat.idx[h.tconst] for h in items]] = False
        rel = {cat.idx[t] for t, r in future.select("tconst", "rating").iter_rows() if r >= bar}
        rel = {r for r in rel if cand[r]}
        if len(rel) >= MIN_RELEVANT:
            people.append(Person(user, items, rel, cand))
    return people


def exports(cat: Catalog, base: np.ndarray, exports_dir: Path, owner: str | None = None) -> list[Person]:
    people = []
    for i, path in enumerate(sorted(glob.glob(str(exports_dir / "*.zip"))), 1):
        items, wl, _ = lp.parse_letterboxd_zip(Path(path).read_bytes(), cat)
        cand = base.copy()
        cand[[cat.idx[h.tconst] for h in items if h.tconst in cat.idx]] = False
        rel = {cat.idx[w.tconst] for w in wl if w.tconst in cat.idx and cand[cat.idx[w.tconst]]}
        tag = "owner" if owner and owner in Path(path).name else f"export_{i}"
        if len(rel) >= MIN_WATCHLIST or tag == "owner":
            people.append(Person(tag, items, rel, cand))
    return people


# --- decision -------------------------------------------------------------------------------------------------------

def mean_table(res: dict[str, np.ndarray]) -> dict[str, list[float]]:
    return {k: [round(float(x), 3) for x in v.mean(0)] for k, v in res.items()}


def pick(res: dict[str, np.ndarray]) -> tuple[str, str]:
    """Best theme variant and best motor on the tuning half, by mean hits@100 (long-tail hits break ties)."""
    key = lambda k: (res[k][:, 1].mean(), res[k][:, 2].mean())
    theme = max((k for k in res if "|" in k), key=key)
    motor = max((k for k in res if k.startswith("motor")), key=key)
    return theme, motor


def compare(res: dict[str, np.ndarray], new: str, old: str) -> dict:
    d = paired(res[new][:, 1], res[old][:, 1])
    base = res[old][:, 1].mean()
    tail = float(res[new][:, 2].mean() - res[old][:, 2].mean())
    return {"hits100_new": round(float(res[new][:, 1].mean()), 3), "hits100_old": round(float(base), 3),
            "rel_gain": round(d["diff"] / base, 4) if base else None, **d, "long_tail_diff": round(tail, 3),
            "wins": bool(base and d["diff"] / base >= GAIN and d["ci_low"] > CI_LEVEL and tail >= 0)}


def movielens_control(cat: Catalog, eval_dir: Path, base: np.ndarray, themes: dict, has: np.ndarray,
                      theme: str, motor: str) -> dict:
    tuning, _ = split_users(pl.read_parquet(eval_dir / "profile.parquet")["user_id"].unique().to_list())
    users = load_users(cat, eval_dir, tuning)
    out = {theme: [], motor: []}
    for u in users:
        cand = base.copy()
        cand[u.ratings[0]] = False
        liked = u.liked[cand[u.liked]]
        if not len(liked):
            continue
        person = Person(str(u.user_id), u.items, set(), cand)
        scores = all_scores(person, cat, themes, has, {theme})
        for name in out:
            out[name].append(ndcg(top_k(cat, scores[name], cand), liked))
    a, b = np.array(out[theme]), np.array(out[motor])
    d = paired(a, b)
    return {"users": len(a), "ndcg10_liked_new": round(float(a.mean()), 5), "ndcg10_liked_old": round(float(b.mean()), 5),
            "rel": round(float(a.mean() / b.mean() - 1), 4), **d,
            "holds": bool(a.mean() / b.mean() - 1 >= ML_FLOOR)}


def critics_control(cat: Catalog, base: np.ndarray, themes: dict, has: np.ndarray, theme: str, motor: str) -> dict:
    from .critics import _rank_metrics, _zip_critic
    out = {}
    for pdir in sorted(Path("data/curated/critics_profiles").iterdir()):
        if not pdir.is_dir():
            continue
        items, _, _ = lp.parse_letterboxd_zip(_zip_critic(pdir), cat)
        cand = base.copy()
        cand[[cat.idx[h.tconst] for h in items if h.tconst in cat.idx]] = False
        favs = [cat.idx[t] for t in pl.read_csv(pdir / "favorites.csv")["tconst"] if t in cat.idx and cand[cat.idx[t]]]
        scores = all_scores(Person(pdir.name, items, set(favs), cand), cat, themes, has, {theme})
        out[pdir.name] = {"favorites": len(favs),
                          **{name: _rank_metrics(scores[name], cand, favs)["recall50"] for name in (theme, motor)}}
    return out


def show(person: Person, cat: Catalog, themes: dict, has: np.ndarray, theme: str) -> None:
    """Local only: lanes, top themes and top 12 of one export."""
    kind, k, hl, _ = theme.split("|")
    k, hl = int(k[2:]), int(hl[3:])
    T, names = themes[k]
    p = profile(person.items, cat, has, hl)
    titles = cat.df["title"].to_list()
    _, diag = theme_score("carriles", p, T, person.cand)
    loved_rows = p.rows[p.loved]
    for c, center in enumerate(diag["centers"]):
        members = loved_rows[diag["labels"] == c]
        print(f"\n carril {c + 1} ({len(members)} amadas): " + " | ".join(
            " · ".join(names[j][:4]) for j in np.argsort(-center)[:3]))
        print("   ej.: " + ", ".join(titles[r] for r in members[np.argsort(-(T[members] @ center))[:6]]))
    vec = theme_score("perfil", p, T, person.cand)[1]["vec"]
    print("\n temas del perfil (+): " + " || ".join(" · ".join(names[j][:5]) for j in np.argsort(-vec)[:5]))
    scores = all_scores(person, cat, themes, has, {theme})
    for name in (theme, "motor_w1=0.3"):
        s = np.where(person.cand, scores[name], -np.inf)
        print(f"\n [{name}] " + ", ".join(titles[r] for r in np.argsort(-s)[:12]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    ap.add_argument("--exports-dir", type=Path, default=Path("data/raw/letterboxd"))
    ap.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--out", type=Path, default=Path("reports/themes_phase0.json"))
    ap.add_argument("--show", metavar="OWNER", help="print the lanes and top 12 of the export whose file name "
                    "contains OWNER (local only)")
    args = ap.parse_args()
    logging.disable(logging.WARNING)

    cat = load_catalog(args.data_dir)
    themes = {k: fit_themes(cat, args.data_dir, k, args.data_dir / "probes") for k in KS}
    has = np.linalg.norm(themes[KS[0]][0], axis=1) > 0
    base = base_candidates(cat, has)

    celebs = celebrities(cat, base)
    order = np.random.default_rng(SEED).permutation(len(celebs))
    tune_idx, report_idx = np.sort(order[: len(celebs) // 2]), np.sort(order[len(celebs) // 2:])
    res = evaluate(celebs, cat, themes, has)
    tune = {k: v[tune_idx] for k, v in res.items()}
    report = {k: v[report_idx] for k, v in res.items()}
    theme, motor = pick(tune)
    print(f"famosos: {len(celebs)} ({len(tune_idx)} ajuste / {len(report_idx)} reporte); elegidas: {theme} vs {motor}")

    exp = [p for p in exports(cat, base, args.exports_dir) if len(p.relevant) >= MIN_WATCHLIST]
    wl = evaluate(exp, cat, themes, has)
    wl_rel = wl[theme][:, 1].mean() / wl[motor][:, 1].mean() - 1

    out = {
        "bar": "D-130", "candidates": int(base.sum()), "picked": {"themes": theme, "motor": motor},
        "celebrities": {"n": len(celebs), "tuning": len(tune_idx), "report": len(report_idx),
                        "tuning_top": dict(sorted(((k, v) for k, v in mean_table(tune).items()),
                                                  key=lambda kv: -kv[1][1])[:25]),
                        "tuning_motor": {k: v for k, v in mean_table(tune).items() if "|" not in k},
                        "report_means": {k: mean_table(report)[k] for k in (theme, motor, "popularidad")},
                        "report_vs_motor": compare(report, theme, motor),
                        "all_means_diagnostic": {k: v for k, v in mean_table(res).items()
                                                 if "|k=30|hl=6|" in k or "|" not in k or k.startswith("knn")},
                        "tuning_vs_motor": compare(tune, theme, motor)},
        "watchlists": {"n": len(exp), "means": {k: mean_table(wl)[k] for k in (theme, motor, "popularidad")},
                       "rel": round(float(wl_rel), 4), "holds": bool(wl_rel >= WATCHLIST_FLOOR)},
        "columns": ["hits_12", "hits_100", "long_tail_hits_100", "median_votes_top100"],
    }
    out["critics"] = critics_control(cat, base, themes, has, theme, motor)
    if args.eval_dir.exists():
        out["movielens"] = movielens_control(cat, args.eval_dir, base, themes, has, theme, motor)
    out["themes"] = {k: [" · ".join(n[:8]) for n in names] for k, (_, names) in themes.items()}
    out["wins"] = bool(out["celebrities"]["report_vs_motor"]["wins"] and out["watchlists"]["holds"]
                       and out.get("movielens", {}).get("holds", True))
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("themes",)}, ensure_ascii=False, indent=1)[:6000])

    if args.show:
        owner = [p for p in exports(cat, base, args.exports_dir, args.show) if p.name == "owner"]
        if owner:
            show(owner[0], cat, themes, has, theme)


if __name__ == "__main__":
    main()
