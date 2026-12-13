"""Text variants that reuse the embeddings cached by compare_doc_text.py (fixed before looking at results).

1. Ridge on the whole text embedding instead of the 14 anchor similarities.
2. Text dropout: train every film with its long and its short text, test on the short one.

Usage: python ml/offline/compare_text_variants.py
"""

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from compare_doc_text import CACHE, ROOT, director_groups
from contracts.schemas import AXES

ALPHAS = np.logspace(-2, 3, 11)


def embeddings(name: str) -> np.ndarray:
    paths = list((CACHE / "embeddings").glob(f"{name}-*.npy"))
    assert len(paths) == 1, paths
    return np.load(paths[0])


def nested_cv(train_sets: list[np.ndarray], test: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions on `test`; the rows of every training set share the labels."""
    def fit(rows, alpha):
        return Ridge(alpha=alpha).fit(np.vstack([x[rows] for x in train_sets]), np.tile(y[rows], len(train_sets)))

    predictions = np.zeros(len(y))
    for train, held in GroupKFold(5).split(y, y, groups):
        def error(alpha):
            return sum(((fit(train[a], alpha).predict(test[train[b]]) - y[train[b]]) ** 2).sum()
                       for a, b in GroupKFold(5).split(train, train, groups[train]))

        predictions[held] = fit(train, min(ALPHAS, key=error)).predict(test[held])
    return predictions


def main() -> None:
    films = pl.read_csv(ROOT / "data/curated/gold_standard_250.csv").join(
        pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet").select("tconst", "director_ids"),
        on="tconst", how="left", maintain_order="left")
    groups = director_groups(films["director_ids"].to_list())
    long, short = embeddings("actual"), embeddings("tmdb")
    variants = {
        "vector_largo": ([long], long),
        "vector_corto": ([short], short),
        "largo_a_corto": ([long], short),
        "ambos_a_corto": ([long, short], short),
        "ambos_a_largo": ([long, short], long),
    }
    rows = []
    for axis in AXES:
        y = films[f"ax_{axis}"].to_numpy()
        rows.append({"axis": axis} | {
            name: float(spearmanr(nested_cv(train, test, y, groups), y).statistic)
            for name, (train, test) in variants.items()})
        print(f"done {axis}", flush=True)
    table = pl.DataFrame(rows)
    table = pl.concat([table, pl.DataFrame([{"axis": "media"} | {c: float(table[c].mean()) for c in table.columns[1:]}])])
    for column in table.columns[1:]:
        print(f"{column:16s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(table["axis"], table[column])))
    table.write_csv(CACHE / "review" / "compare_text_variants.csv")


if __name__ == "__main__":
    main()
