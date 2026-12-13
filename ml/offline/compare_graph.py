"""Two more variants for the Ridge on the Gold Standard (fixed before looking at results).

* Anchors + whole text embedding together.
* Genome inherited through a film graph: a film gets the average genome of the OTHER films that share its
  director, writer, cinematographer, editor or composer. Its own genome is never used, so it works for any film.

Each block of features has its own weight, picked with alpha by the inner CV.
Usage: python ml/offline/compare_graph.py   (after compare_doc_text.py)
"""

import gzip
from collections import defaultdict
from itertools import product

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from compare_doc_text import CACHE, MODEL, ROOT, director_groups
from compare_layer2 import genome_matrix
from compare_text_variants import embeddings
from contracts.schemas import AXES

CREW = ("cinematographer", "editor", "composer")
ALPHAS = np.logspace(-3, 3, 19)


def crew_of(tconsts: set[str]) -> pl.DataFrame:
    """(tconst, person) for the crew roles that only title.principals has; cached because the file is large."""
    path = CACHE / "principals_crew.csv"
    if not path.exists():
        with gzip.open(ROOT / "data/raw/imdb/title.principals.tsv.gz", "rt", encoding="utf-8") as source:
            rows = []
            for line in source:
                tconst, _, person, category, _ = line.split("\t", 4)
                if category in CREW and tconst in tconsts:
                    rows.append((tconst, person, category))
        pl.DataFrame(rows, schema=["tconst", "person", "role"], orient="row").write_csv(path)
    return pl.read_csv(path)


def inherited_genome(catalog: pl.DataFrame, targets: list[str], genome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(len(targets), tags) average genome of the neighbors, and how many neighbors each target has.

    A neighbor counts once per person and role it shares. Targets without neighbors get the catalog mean.
    """
    people: dict[str, set] = defaultdict(set)
    for column, role in (("director_ids", "director"), ("writer_ids", "writer")):
        for tconst, ids in catalog.select("tconst", column).iter_rows():
            people[tconst].update((role, p) for p in ids or [])
    for tconst, person, role in crew_of(set(catalog["tconst"])).iter_rows():
        people[tconst].add((role, person))

    tconsts = catalog["tconst"].to_list()
    has = ~np.isnan(genome).any(1)
    films_of = defaultdict(list)
    for i, tconst in enumerate(tconsts):
        if has[i]:
            for key in people[tconst]:
                films_of[key].append(i)
    position = {t: i for i, t in enumerate(tconsts)}
    mean = genome[has].mean(0)
    out, counts = np.tile(mean, (len(targets), 1)), np.zeros(len(targets))
    for row, tconst in enumerate(targets):
        neighbors = [i for key in people[tconst] for i in films_of[key] if i != position[tconst]]
        if neighbors:
            out[row], counts[row] = genome[neighbors].mean(0), len(set(neighbors))
    return out, counts


def ridge_path(k_train, k_test, y_train):
    """Predictions of a kernel ridge with intercept for every alpha, from one eigendecomposition."""
    columns, total = k_train.mean(0), k_train.mean()
    centered = k_train - columns[None, :] - columns[:, None] + total
    test = k_test - k_test.mean(1)[:, None] - columns[None, :] + total
    values, vectors = np.linalg.eigh(centered)
    projected = vectors.T @ (y_train - y_train.mean())
    weights = projected[:, None] / (np.clip(values, 0, None)[:, None] + ALPHAS[None, :])
    return test @ (vectors @ weights) + y_train.mean()


def nested_cv(blocks: list[np.ndarray], block_weights: list[list[float]], y, groups) -> np.ndarray:
    kernels = [sum(w * (b @ b.T) for w, b in zip(combo, blocks)) for combo in product(*block_weights)]
    predictions = np.zeros(len(y))
    for train, held in GroupKFold(5).split(y, y, groups):
        errors = np.zeros((len(kernels), len(ALPHAS)))
        for a, b in GroupKFold(5).split(train, train, groups[train]):
            fit, val = train[a], train[b]
            for i, k in enumerate(kernels):
                out = ridge_path(k[np.ix_(fit, fit)], k[np.ix_(val, fit)], y[fit])
                errors[i] += ((out - y[val][:, None]) ** 2).sum(0)
        i, j = np.unravel_index(errors.argmin(), errors.shape)
        predictions[held] = ridge_path(kernels[i][np.ix_(train, train)], kernels[i][np.ix_(held, train)], y[train])[:, j]
    return predictions


def main() -> None:
    from sentence_transformers import SentenceTransformer

    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    gold = pl.read_csv(ROOT / "data/curated/gold_standard_250.csv")
    films = gold.join(catalog.select("tconst", "director_ids", "num_votes"), on="tconst", how="left",
                      maintain_order="left")
    genome = genome_matrix(catalog["movie_id"].to_list())
    graph, counts = inherited_genome(catalog, films["tconst"].to_list(), genome)

    low = catalog.filter(pl.col("num_votes_quartile") <= 2)["tconst"].to_list()
    low_counts = inherited_genome(catalog, low, genome)[1]
    print(f"films with at least one neighbor with genome: gold {np.mean(counts > 0):.0%}, "
          f"less voted half of the catalog {np.mean(low_counts > 0):.0%} (median neighbors {np.median(low_counts):.0f})",
          flush=True)

    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    poles = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    vectors = embeddings("actual")
    cos = vectors @ SentenceTransformer(MODEL).encode(poles, normalize_embeddings=True).T
    layer1 = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])

    anchor_weights, graph_weights = [0.3, 1, 3, 10, 30], [0.03, 0.1, 0.3, 1]
    variants = {
        "anclas": ([layer1], [[1]]),
        "vector": ([vectors], [[1]]),
        "vector+anclas": ([vectors, layer1], [[1], anchor_weights]),
        "anclas+grafo": ([layer1, graph], [[1], graph_weights]),
        "vector+grafo": ([vectors, graph], [[1], graph_weights]),
        "vector+anclas+grafo": ([vectors, layer1, graph], [[1], anchor_weights, graph_weights]),
    }
    groups = director_groups(films["director_ids"].to_list())
    rows = []
    for axis in AXES:
        y = films[f"ax_{axis}"].to_numpy()
        rows.append({"axis": axis} | {
            name: float(spearmanr(nested_cv(blocks, weights, y, groups), y).statistic)
            for name, (blocks, weights) in variants.items()})
        print(f"done {axis}", flush=True)
    table = pl.DataFrame(rows)
    table = pl.concat([table, pl.DataFrame([{"axis": "media"} | {c: float(table[c].mean()) for c in table.columns[1:]}])])
    for column in table.columns[1:]:
        print(f"{column:22s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(table["axis"], table[column])))
    table.write_csv(CACHE / "review" / "compare_graph.csv")


if __name__ == "__main__":
    main()
