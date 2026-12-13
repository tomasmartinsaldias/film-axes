"""Ways of inheriting genome through the film graph, judged by how well they recover hidden genome.

20% of the films with genome get it hidden and must be predicted from the graph. The Gold Standard is not used.
Usage: python ml/offline/compare_graph_methods.py
"""

from collections import defaultdict

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.linear_model import Ridge

from compare_doc_text import CACHE, ROOT
from compare_graph import crew_of
from compare_layer2 import genome_matrix

ROLES = ("director", "writer", "cinematographer", "editor", "composer")


def incidence(catalog: pl.DataFrame) -> dict[str, sp.csr_matrix]:
    """One films x people matrix per role."""
    row = {t: i for i, t in enumerate(catalog["tconst"])}
    pairs = defaultdict(set)
    for column, role in (("director_ids", "director"), ("writer_ids", "writer")):
        for tconst, ids in catalog.select("tconst", column).iter_rows():
            pairs[role].update((row[tconst], p) for p in ids or [])
    for tconst, person, role in crew_of(set(row)).iter_rows():
        pairs[role].add((row[tconst], person))
    out = {}
    for role in ROLES:
        people = {p: j for j, p in enumerate({p for _, p in pairs[role]})}
        i, j = zip(*((i, people[p]) for i, p in pairs[role]))
        out[role] = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(row), len(people)))
    return out


def adjacency(matrices, rare_counts_more: bool) -> sp.csr_matrix:
    total = 0
    for b in matrices:
        if rare_counts_more:  # a person with hundreds of credits says little about a film
            degree = np.asarray(b.sum(0)).ravel()
            b = b @ sp.diags(1 / np.log1p(degree))
        total = total + b @ b.T
    total = sp.csr_matrix(total)
    total.setdiag(0)
    total.eliminate_zeros()
    return total


def neighbor_mean(w, values, known, fallback):
    """Weighted mean of the known neighbors; also returns which rows had any."""
    weights = w @ known.astype(float)
    mean = (w @ np.where(known[:, None], values, 0)) / np.where(weights > 0, weights, 1)[:, None]
    return np.where(weights[:, None] > 0, mean, fallback), weights > 0


def propagate(w, values, known, fallback, steps: int):
    """Repeated neighbor averaging with the known films clamped, so films without direct neighbors get reached."""
    current = np.where(known[:, None], values, fallback)
    degree = np.asarray(w.sum(1)).ravel()
    for _ in range(steps):
        average = (w @ current) / np.where(degree > 0, degree, 1)[:, None]
        average = np.where(degree[:, None] > 0, average, fallback)
        current = np.where(known[:, None], values, average)
    return current


def main() -> None:
    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    genome = genome_matrix(catalog["movie_id"].to_list())
    has = ~np.isnan(genome).any(1)
    values = np.nan_to_num(genome)
    rng = np.random.default_rng(0)
    held = has & (rng.random(len(has)) < 0.2)
    known = has & ~held
    mean = values[known].mean(0)
    low = held & (catalog["num_votes"].to_numpy() < 5000)

    b = incidence(catalog)
    plain, rare = adjacency(b.values(), False), adjacency(b.values(), True)
    predictions = {
        "vecinos": neighbor_mean(plain, values, known, mean)[0],
        "vecinos_ponderados": neighbor_mean(rare, values, known, mean)[0],
        "propagacion_3_pasos": propagate(rare, values, known, mean, 3),
    }
    # learned weights: one neighbor mean per role, combined by a ridge fitted on the known films
    blocks = []
    for role in ROLES:
        average, found = neighbor_mean(adjacency([b[role]], True), values, known, mean)
        blocks += [average - mean, found[:, None].astype(float)]
    features = np.hstack(blocks)
    predictions["pesos_aprendidos"] = Ridge(alpha=1).fit(features[known], values[known]).predict(features)

    def r2(prediction, rows):
        residual = ((prediction[rows] - values[rows]) ** 2).sum(0)
        total = ((values[rows] - values[rows].mean(0)) ** 2).sum(0)
        return float((1 - residual / total).mean())

    rows = [{"metodo": n, "r2_todas": r2(p, held), "r2_menos_5000_votos": r2(p, low)} for n, p in predictions.items()]
    print(f"hidden films: {held.sum()} ({low.sum()} with fewer than 5000 votes)")
    for row in rows:
        print(f"{row['metodo']:22s} R2={row['r2_todas']:.3f}  R2(<5000 votos)={row['r2_menos_5000_votos']:.3f}")
    pl.DataFrame(rows).write_csv(CACHE / "review" / "compare_graph_methods.csv")


if __name__ == "__main__":
    main()
