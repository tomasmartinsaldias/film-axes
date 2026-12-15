"""Fit the per-axis Ridge that reads the axes from a MiniLM embedding (contracts.md §4.2, D-113).

Trained on the doc_text of the Gold Standard, encoded with the online encoder (without valuation tags, D-75). The
reported r2 and Spearman are out of fold, grouped by director. Writes minilm_calibrator.json.

Usage: python ml/offline/calibrate_minilm.py [--artifacts data/artifacts] [--force]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from compare_doc_text import director_groups
from contracts.schemas import AXES
from ml.engine.text_encoder_onnx import encode_texts
from train_axes_ridge import without_valuation

ROOT = Path(__file__).resolve().parents[2]
GOLD = ("gold_standard_250", "gold_extra_250_labels")  # the same 500 the axes are trained on (D-74)
ALPHAS = np.logspace(-3, 2, 16)


def gold_films(artifacts: Path) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """(films with director_ids, embeddings of their doc_text, labels (n, 7)); DATA_DIR must be `artifacts`."""
    labels = ["tconst", *[f"ax_{a}" for a in AXES]]
    gold = pl.concat([pl.read_csv(ROOT / f"data/curated/{name}.csv").select(labels) for name in GOLD])
    catalog = pl.read_parquet(artifacts / "catalog_base.parquet").select("tconst", "doc_text", "director_ids")
    films = gold.join(catalog, on="tconst", how="left", maintain_order="left")
    x = encode_texts([without_valuation(t) for t in films["doc_text"].to_list()])
    return films, x, films.select(labels[1:]).to_numpy()


def fit_ridge(x: np.ndarray, y: np.ndarray) -> list:
    return [RidgeCV(alphas=ALPHAS).fit(x, y[:, k]) for k in range(len(AXES))]


def predict(models: list, x: np.ndarray) -> np.ndarray:
    return np.clip(np.column_stack([m.predict(x) for m in models]), -1, 1)


def out_of_fold(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    predicted = np.zeros(y.shape)
    for train, held in GroupKFold(5).split(x, y, groups):
        predicted[held] = predict(fit_ridge(x[train], y[train]), x[held])
    r2 = 1 - ((y - predicted) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    return {axis: {"r2": round(float(r2[k]), 4),
                   "spearman": round(float(spearmanr(predicted[:, k], y[:, k]).statistic), 4)}
            for k, axis in enumerate(AXES)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data/artifacts")
    parser.add_argument("--force", action="store_true", help="overwrite an existing calibrator")
    args = parser.parse_args()
    out = args.artifacts / "minilm_calibrator.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force to overwrite it")
    os.environ["DATA_DIR"] = str(args.artifacts)

    films, x, y = gold_films(args.artifacts)
    fit = out_of_fold(x, y, director_groups(films["director_ids"].to_list()))
    axes = {axis: {"coef": [round(float(c), 6) for c in m.coef_], "intercept": round(float(m.intercept_), 6)}
            for axis, m in zip(AXES, fit_ridge(x, y))}
    out.write_text(json.dumps({"version": "2.0.0", "method": "ridge", "axes": axes, "clip": [-1, 1],
                               "fit": fit, "n": films.height}), encoding="utf-8")
    for axis in AXES:
        print(f"{axis:10s} r2={fit[axis]['r2']:.3f} rho={fit[axis]['spearman']:.3f}")
    print(f"wrote {out} (N = {films.height})")


if __name__ == "__main__":
    main()
