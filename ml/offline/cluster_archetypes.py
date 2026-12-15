"""Population statistics and audience archetypes (contracts.md §4.2, doc 2 §2.3, doc 4 §4.1-4.2).

Every MovieLens train user (the 2,000 hold-out users are never read) goes through the engine's
user_from_history, the same code that serves an import, so sigma0 and the clusters live in the space of the
vectors they are compared with.

Writes sigma0.npy, pop_mean.npy and archetypes_gmm.json to --out (the artifacts folder by default), and
reports/archetypes_selection.json with the numbers behind the choice of k. Cluster names and descriptions are
hand written in data/curated/archetypes.yaml, matched to the clusters by centroid. The exemplars of a cluster are
the films its users rate high more often than the rest do: films nearest to a centroid are all middle-of-the-road,
because centroids are small.

A vector from the duels is shrunk toward zero and noisy, so it does not follow the mixture fitted on histories:
the small, far clusters were almost never picked. With a duel bank present, each archetype also gets "coldstart":
where the duel results of its own users fall, learned by simulating the duels (doc 4 §4.2) on train users with the
real engine. Run again whenever the bank or the duel model changes.

Usage:
    python -m ml.offline.cluster_archetypes [--artifacts data/artifacts] [--eval data/eval] [--out DIR]
"""

import argparse
import io
import json
import zipfile
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from scipy.optimize import linear_sum_assignment

from contracts.schemas import AXES, HistoryItem
from ml.engine import cold_start_bayes as duels
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history

ROOT = Path(__file__).resolve().parents[2]
NAMES_PATH = ROOT / "data" / "curated" / "archetypes.yaml"
CRITICS_DIR = ROOT / "data" / "curated" / "critics_profiles"
REPORT_PATH = ROOT / "reports" / "archetypes_selection.json"

SEED = 42
K_RANGE = range(8, 9)  # fixed at 8 (D-104): with 10 duels more archetypes are recovered worse, and BIC never stops falling
MIN_HISTORY = 10  # fewer films than the import needs to build a profile (doc 4 §4.1)
SILHOUETTE_SAMPLE = 10_000
EXEMPLARS = 3
EXEMPLAR_MIN_VOTES = 100_000  # same bar as the duels: titles people recognize
EXEMPLAR_MIN_SHARE = 0.05  # of the cluster's users liked it: a high lift on a handful of them is noise
LIKED_RATING = 4.0
MAX_NAME_DISTANCE = 0.1
SIMULATED_USERS = 8_000  # train users who take the duels to fit the cold start view


def population_mean(ratings: pl.DataFrame, cat: Catalog) -> np.ndarray:
    """Mean m over every rating (a film counts as many times as it was rated)."""
    counts = ratings.group_by("tconst").len()
    rows = [cat.idx[t] for t in counts["tconst"]]
    weights = counts["len"].to_numpy().astype(np.float64)
    return (weights @ cat.M[rows].astype(np.float64) / weights.sum()).astype(np.float32)


def histories(ratings: pl.DataFrame) -> Iterator[tuple[int, list[HistoryItem]]]:
    """One history per user with MIN_HISTORY or more ratings. The rating day stands for the watch date."""
    ratings = ratings.sort("user_id", "timestamp", "tconst")
    users = ratings["user_id"].to_numpy()
    days = (ratings["timestamp"].to_numpy() // 86_400 + date(1970, 1, 1).toordinal()).tolist()
    values, films = ratings["rating"].to_list(), ratings["tconst"].to_list()
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True])
    for start, end in zip(starts[:-1].tolist(), starts[1:].tolist()):
        if end - start >= MIN_HISTORY:
            items = [HistoryItem(films[i], values[i], date.fromordinal(days[i]), None) for i in range(start, end)]
            yield int(users[start]), items


def population_vectors(ratings: pl.DataFrame, cat: Catalog) -> tuple[np.ndarray, np.ndarray]:
    """User ids and (users, 7) with the u the engine would give each of them. cat.pop_mean must be set."""
    pairs = [(user, user_from_history(items, [], cat).u) for user, items in histories(ratings)]
    return np.array([user for user, _ in pairs]), np.array([u for _, u in pairs])


def fit_mixtures(U: np.ndarray, k_range: range = K_RANGE) -> tuple[object, dict]:
    """Full-covariance GMM for each k; the lowest BIC wins. Silhouette and K-Means are reported, not decisive."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture

    sample = np.random.default_rng(SEED).choice(len(U), min(SILHOUETTE_SAMPLE, len(U)), replace=False)
    models, table = {}, {}
    for k in k_range:
        model = GaussianMixture(k, covariance_type="full", n_init=3, max_iter=300, random_state=SEED).fit(U)
        kmeans = KMeans(k, n_init=10, random_state=SEED).fit(U)
        models[k] = model
        table[k] = {
            "bic": float(model.bic(U)),
            "silhouette_gmm": float(silhouette_score(U[sample], model.predict(U[sample]))),
            "silhouette_kmeans": float(silhouette_score(U[sample], kmeans.labels_[sample])),
            "converged": bool(model.converged_),
        }
        print(k, table[k], flush=True)
    best = min(table, key=lambda k: table[k]["bic"])
    return models[best], {"k": best, "by_k": table}


def exemplars(ratings: pl.DataFrame, users: np.ndarray, labels: np.ndarray, cat: Catalog,
              n: int = EXEMPLARS) -> dict[int, list[str]]:
    """Per cluster, well-known films with the highest lift in likes over all users, at most one per director."""
    known = cat.df.filter(pl.col("num_votes") >= EXEMPLAR_MIN_VOTES)["tconst"]
    cluster = pl.DataFrame({"user_id": users, "cluster": labels}, schema_overrides={"user_id": ratings["user_id"].dtype})
    liked = ratings.filter(pl.col("rating") >= LIKED_RATING, pl.col("tconst").is_in(known.implode())) \
        .join(cluster, on="user_id")
    table = (liked.group_by("cluster", "tconst").len()
             .join(cluster.group_by("cluster").len(name="size"), on="cluster")
             .join(liked.group_by("tconst").len(name="all"), on="tconst")
             .filter(pl.col("len") >= EXEMPLAR_MIN_SHARE * pl.col("size"))
             .with_columns(lift=pl.col("len") / pl.col("size") / (pl.col("all") / len(users)))
             .sort("lift", "tconst", descending=[True, False]))
    directors = cat.df["director_names"]
    out = {}
    for k in np.unique(labels).tolist():
        chosen, used = [], set()
        for tconst in table.filter(pl.col("cluster") == k)["tconst"]:
            names = directors[cat.idx[tconst]]
            if used.isdisjoint(names):
                chosen.append(tconst)
                used.update(names)
            if len(chosen) == n:
                break
        out[k] = chosen
    return out


def assign_names(means: np.ndarray, named: list[dict]) -> list[dict]:
    """One hand-written entry per cluster, by nearest centroid. Fails if the clusters changed."""
    if len(named) != len(means):
        raise ValueError(f"{len(named)} names for {len(means)} clusters")
    distance = np.linalg.norm(means[:, None] - np.array([entry["mean"] for entry in named])[None], axis=2)
    rows, cols = linear_sum_assignment(distance)
    if distance[rows, cols].max() > MAX_NAME_DISTANCE:
        raise ValueError("clusters moved since they were named: review data/curated/archetypes.yaml")
    return [named[j] for j in cols[np.argsort(rows)]]


def critic_vector(folder: Path, cat: Catalog) -> dict:
    """A critic's export through the same parser and vector as any import. favorites.csv stays held out."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in ("ratings.csv", "reviews.csv"):
            archive.write(folder / name, name)
    history, watchlist, stats = parse_letterboxd_zip(buffer.getvalue(), cat)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    print(f"{meta['slug']}: {stats.matched} matched, {stats.unmatched} unmatched")
    return {"slug": meta["slug"], "name": meta["name"], "u": user_from_history(history, watchlist, cat).u}


def simulate_duels(U: np.ndarray, cat: Catalog, seed: int = SEED) -> np.ndarray:
    """The duel result of users whose true vector is U: each answer follows the model the engine assumes."""
    rng = np.random.default_rng(seed)
    difference = {pair: cat.M[cat.idx[a]].astype(np.float64) - cat.M[cat.idx[b]]
                  for pair, a, b in cat.bank.select("pair_id", "tconst_a", "tconst_b").iter_rows()}
    out = []
    for u in U:
        state = duels.cold_start_init(cat)
        while (pair := duels.cold_start_next(state, cat)) is not None:
            x = difference[pair] @ u + rng.normal(0, duels.NOISE_STD)
            choice = "a" if x > duels.DRAW_MARGIN else "b" if x < -duels.DRAW_MARGIN else "both"
            state = duels.cold_start_update(state, pair, choice, [], cat)
        out.append(duels.cold_start_result(state).u)
    return np.array(out)


def cold_start_view(responsibilities: np.ndarray, estimates: np.ndarray) -> list[dict]:
    """Per archetype, the Gaussian of its users' duel results; a user counts as much as they belong to it."""
    size = responsibilities.sum(0)
    out = []
    for k, n in enumerate(size):
        mean = responsibilities[:, k] @ estimates / n
        d = estimates - mean
        cov = (d * responsibilities[:, [k]]).T @ d / n + 1e-4 * np.eye(estimates.shape[1])
        out.append({"weight": float(n / size.sum()), "mean": mean.tolist(), "cov": cov.tolist()})
    return out


def build_artifact(model, films: dict[int, list[str]], named: list[dict], critics: list[dict],
                   coldstart: list[dict] | None = None) -> dict:
    """archetypes_gmm.json, largest cluster first (ids a1, a2, ...)."""
    order = np.argsort(-model.weights_, kind="stable")
    means = model.means_[order]
    archetypes = [
        {
            "id": f"a{position + 1}",
            "name": entry["name"],
            "description": entry["description"],
            "weight": float(model.weights_[k]),
            "mean": model.means_[k].tolist(),
            "cov": model.covariances_[k].tolist(),
            "exemplar_tconsts": films.get(int(k), []),
        }
        for position, (k, entry) in enumerate(zip(order, assign_names(means, named)))
    ]
    for archetype, k in zip(archetypes, order):
        if coldstart:
            archetype["coldstart"] = coldstart[k]
    return {"version": "1.0.0", "k": len(archetypes), "archetypes": archetypes, "critics": critics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data" / "artifacts")
    parser.add_argument("--eval", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--out", type=Path, help="where to write; defaults to --artifacts")
    args = parser.parse_args()
    out = args.out or args.artifacts
    out.mkdir(parents=True, exist_ok=True)

    ratings = pl.read_parquet(args.eval / "ml_ratings_train.parquet",
                              columns=["user_id", "tconst", "rating", "timestamp"])
    holdout = pl.read_parquet(args.eval / "holdout_users.parquet")["user_id"]
    if ratings["user_id"].is_in(holdout.implode()).any():
        raise ValueError("hold-out users in ml_ratings_train")

    cat = load_catalog(args.artifacts)
    ratings = ratings.filter(pl.col("tconst").is_in(cat.df["tconst"].implode()))
    cat.pop_mean = population_mean(ratings, cat)
    users, U = population_vectors(ratings, cat)
    # neither depends on the mixture: saved now so that a failure in the naming step does not lose them
    cat.sigma0 = np.cov(U, rowvar=False)  # also the prior of the simulated duels
    np.save(out / "pop_mean.npy", cat.pop_mean)
    np.save(out / "sigma0.npy", cat.sigma0)
    print(f"{len(U):,} users, mean u {U.mean(0).round(3).tolist()}")

    model, selection = fit_mixtures(U)
    named = yaml.safe_load(NAMES_PATH.read_text(encoding="utf-8"))["archetypes"]
    critics = [critic_vector(folder, cat) for folder in sorted(CRITICS_DIR.iterdir()) if folder.is_dir()]
    films = exemplars(ratings, users, model.predict(U), cat)
    coldstart = None
    if cat.bank.height:
        sample = U[np.random.default_rng(SEED).choice(len(U), min(SIMULATED_USERS, len(U)), replace=False)]
        coldstart = cold_start_view(model.predict_proba(sample), simulate_duels(sample, cat))
    artifact = build_artifact(model, films, named, critics, coldstart)

    (out / "archetypes_gmm.json").write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "users": len(U), "ratings": ratings.height, "seed": SEED,
        "axes": list(AXES), "u_mean": U.mean(0).round(4).tolist(), "u_std": U.std(0).round(4).tolist(),
        "pop_mean": cat.pop_mean.round(4).tolist(), **selection,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"k = {artifact['k']}; artifacts written to {out}")


if __name__ == "__main__":
    main()
