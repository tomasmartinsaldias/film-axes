"""Genome imputer from text, graph, or both, plus film communities and a graph embedding.

Judged by recovering the hidden genome of the same held-out films (those with cached TMDB text). No Gold Standard.
Usage: python ml/offline/compare_imputers.py   (after compare_layer2.py)
"""

import networkx as nx
import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from compare_doc_text import CACHE, ROOT, director_groups
from compare_graph_methods import ROLES, adjacency, incidence, neighbor_mean
from compare_layer2 import genome_matrix, pool_tconsts
from compare_text_variants import embeddings


def main() -> None:
    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    genome = genome_matrix(catalog["movie_id"].to_list())
    has = ~np.isnan(genome).any(1)
    values = np.nan_to_num(genome)

    # the rows of the cached pool-tmdb embeddings, built as in compare_layer2
    gold = pl.read_csv(ROOT / "data/curated/gold_standard_250.csv")["tconst"].to_list()
    cached = pool_tconsts()
    pool = catalog.filter(pl.col("tconst").is_in(cached) & ~pl.col("tconst").is_in(gold))
    position = {t: i for i, t in enumerate(catalog["tconst"])}
    rows = np.array([position[t] for t in pool["tconst"]])
    rows = rows[has[rows]]
    text = embeddings("pool-tmdb")
    assert len(rows) == len(text)

    b = incidence(catalog)
    rare = adjacency(b.values(), True)
    print("finding communities", flush=True)
    communities = nx.community.louvain_communities(nx.from_scipy_sparse_array(rare), weight="weight", seed=0)
    label = np.zeros(catalog.height, dtype=int)
    for k, members in enumerate(communities):
        label[list(members)] = k
    degree = np.asarray(rare.sum(1)).ravel()
    half = sp_diag(1 / np.sqrt(np.where(degree > 0, degree, 1)))
    embedding = TruncatedSVD(64, random_state=0).fit_transform(half @ rare @ half)
    print(f"{len(communities)} communities", flush=True)

    predictions: dict[str, np.ndarray] = {}
    held_order = []
    groups = director_groups(catalog["director_ids"].to_list())[rows]
    for train, test in GroupKFold(5).split(rows, rows, groups):
        known = has.copy()
        known[rows[test]] = False
        mean = values[known].mean(0)
        graph = []
        for role in ROLES:
            average, found = neighbor_mean(adjacency([b[role]], True), values, known, mean)
            graph += [average - mean, found[:, None].astype(float)]
        graph = np.hstack(graph)
        # genome of the other known films of the same community
        total = np.zeros((label.max() + 1, values.shape[1]))
        count = np.zeros(label.max() + 1)
        np.add.at(total, label[known], values[known])
        np.add.at(count, label[known], 1)
        others = count[label] - known
        community = (total[label] - values * known[:, None]) / np.where(others > 0, others, 1)[:, None]
        community = np.where(others[:, None] > 0, community - mean, 0)

        features = {
            "texto": [text],
            "grafo": [graph[rows]],
            "texto+grafo": [text, graph[rows]],
            "texto+grafo+comunidad": [text, graph[rows], community[rows]],
            "texto+grafo+embedding": [text, graph[rows], embedding[rows]],
        }
        for name, parts in features.items():
            x = np.hstack(parts)
            model = Ridge(alpha=1).fit(x[train], values[rows[train]])
            predictions.setdefault(name, np.zeros((len(rows), values.shape[1])))[test] = model.predict(x[test])
        held_order += list(test)
        print("fold done", flush=True)

    truth = values[rows]
    low = catalog["num_votes"].to_numpy()[rows] < 25000
    result = []
    for name, p in predictions.items():
        def r2(mask):
            return float((1 - ((p[mask] - truth[mask]) ** 2).sum(0) / ((truth[mask] - truth[mask].mean(0)) ** 2).sum(0)).mean())
        result.append({"imputador": name, "r2": r2(np.ones(len(rows), bool)), "r2_menos_25000_votos": r2(low)})
        print(f"{name:24s} R2={result[-1]['r2']:.3f}  R2(<25000 votos)={result[-1]['r2_menos_25000_votos']:.3f}")
    print(f"films: {len(rows)}, with fewer than 25000 votes: {low.sum()}, min votes {catalog['num_votes'].to_numpy()[rows].min()}")
    pl.DataFrame(result).write_csv(CACHE / "review" / "compare_imputers.csv")


def sp_diag(values):
    import scipy.sparse as sp

    return sp.diags(values)


if __name__ == "__main__":
    main()
