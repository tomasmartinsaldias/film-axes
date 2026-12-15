"""Baselines of doc 7 §7.2. Each one returns `scorer(user) -> (N,) scores`."""

from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from ml.engine.catalog import Catalog

from .harness import SEED, EvalUser


def popularity(cat: Catalog):
    scores = cat.df["imdb_z"].to_numpy().astype(np.float64)
    return lambda user: scores


def _tfidf(cat: Catalog, columns: tuple[str, ...]) -> sp.csr_matrix:
    """(N, terms) L2-normalized TF-IDF of list columns."""
    terms: dict[str, int] = {}
    rows, cols = [], []
    for column in columns:
        for i, values in enumerate(cat.df[column].to_list()):
            for value in dict.fromkeys(values or []):
                rows.append(i)
                cols.append(terms.setdefault(f"{column}:{value.lower()}", len(terms)))
    X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(cat.df.height, len(terms)))
    X = X @ sp.diags(np.log(cat.df.height / np.bincount(cols, minlength=len(terms))) + 1)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    return (sp.diags(1 / np.where(norm > 0, norm, 1)) @ X).tocsr()


def content(cat: Catalog, columns: tuple[str, ...] = ("genres", "tmdb_keywords")):
    """Cosine to the centroid of the user's anchors. Ties (frequent with genres only) are broken at random."""
    X = _tfidf(cat, columns)
    jitter = np.random.default_rng(SEED).random(cat.df.height) * 1e-9

    def scorer(user: EvalUser) -> np.ndarray:
        anchors = [cat.idx[t] for t in user.vector.anchors_pool]
        centroid = np.asarray(X[anchors].mean(axis=0)).ravel()
        norm = np.linalg.norm(centroid)
        return X @ (centroid / norm if norm else centroid) + jitter

    return scorer


def train_matrix(cat: Catalog, eval_dir: Path) -> sp.csr_matrix:
    """(train users, N) raw ratings, hold-out users excluded."""
    train = pl.read_parquet(eval_dir / "ml_ratings_train.parquet", columns=["user_id", "tconst", "rating"])
    films = pl.DataFrame({"tconst": list(cat.idx), "row": list(cat.idx.values())})
    train = train.join(films, on="tconst", how="inner")
    _, users = np.unique(train["user_id"].to_numpy(), return_inverse=True)
    data = train["rating"].to_numpy().astype(np.float32)
    return sp.csr_matrix((data, (users, train["row"].to_numpy())), shape=(users.max() + 1, cat.df.height))


def item_factors(ratings: sp.csr_matrix, factors: int) -> np.ndarray:
    """(N, factors) right singular vectors (PureSVD: missing ratings count as 0)."""
    from sklearn.utils.extmath import randomized_svd

    _, _, Vt = randomized_svd(ratings, n_components=factors, n_iter=4, random_state=SEED)
    return Vt.T.astype(np.float32)


def svd(V: np.ndarray):
    def scorer(user: EvalUser) -> np.ndarray:
        rows, values = user.ratings
        return (V @ (values @ V[rows])).astype(np.float64)

    return scorer


KNN_NEIGHBORS = 5  # item-KNN of the engine before D-144 (c3aebbd), kept only for the baseline rows of D-124


def knn_signal(vector, cat: Catalog) -> np.ndarray | None:
    """(N,) the engine's former item-KNN signal in [-1, 1]: per film, mean of its KNN_NEIGHBORS best similarities
    in the neighbor lists of the anchors (a missing neighbor counts as 0); None without neighbors."""
    anchors = [cat.idx[t] for t in dict.fromkeys(vector.anchors_pool) if t in cat.idx]
    if not anchors:
        return None
    rows = cat.knn[anchors].tocoo()
    if not rows.nnz:
        return None
    order = np.lexsort((-rows.data, rows.col))  # by film, best similarity first
    films, values = rows.col[order], rows.data[order]
    rank = np.arange(len(films)) - np.searchsorted(films, films)
    best = rank < KNN_NEIGHBORS
    total = np.bincount(films[best], weights=values[best], minlength=len(cat.idx))
    return np.clip(total / min(KNN_NEIGHBORS, len(anchors)), -1, 1)
