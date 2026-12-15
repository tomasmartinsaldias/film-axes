"""Fit the per-axis affine map from raw MiniLM projections to the scale of the axes (contracts.md §4.2).

The bridge is the Gold Standard: its doc_text is encoded with the online encoder (without valuation tags, D-75) and
each axis gets m_gold = a * z + b. Reported r2 and Spearman are those of the fit. Writes minilm_calibrator.json.

Usage: python ml/offline/calibrate_minilm.py [--artifacts data/artifacts] [--force]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from contracts.schemas import AXES
from ml.engine.text_encoder_onnx import encode_texts, raw_projections
from train_axes_ridge import without_valuation

ROOT = Path(__file__).resolve().parents[2]
GOLD = ("gold_standard_250", "gold_extra_250_labels")  # the same 500 the axes are trained on (D-74)


def fit_axes(z: np.ndarray, y: np.ndarray) -> tuple[dict, dict]:
    """Least squares y_k = a_k z_k + b_k for each column, with the r2 and Spearman of each fit."""
    axes, fit = {}, {}
    for k, axis in enumerate(AXES):
        a, b = np.polyfit(z[:, k], y[:, k], 1)
        predicted = np.clip(a * z[:, k] + b, -1, 1)
        r2 = 1 - ((y[:, k] - predicted) ** 2).sum() / ((y[:, k] - y[:, k].mean()) ** 2).sum()
        axes[axis] = {"a": round(float(a), 6), "b": round(float(b), 6)}
        fit[axis] = {"r2": round(float(r2), 4), "spearman": round(float(spearmanr(z[:, k], y[:, k]).statistic), 4)}
    return axes, fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data/artifacts")
    parser.add_argument("--force", action="store_true", help="overwrite an existing calibrator")
    args = parser.parse_args()
    out = args.artifacts / "minilm_calibrator.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force to overwrite it")
    os.environ["DATA_DIR"] = str(args.artifacts)

    labels = ["tconst", *[f"ax_{a}" for a in AXES]]
    gold = pl.concat([pl.read_csv(ROOT / f"data/curated/{name}.csv").select(labels) for name in GOLD])
    catalog = pl.read_parquet(args.artifacts / "catalog_base.parquet").select("tconst", "doc_text")
    films = gold.join(catalog, on="tconst", how="left", maintain_order="left")
    texts = [without_valuation(t) for t in films["doc_text"].to_list()]
    anchors = np.load(args.artifacts / "models/anchors_minilm.npy")

    z = raw_projections(encode_texts(texts), anchors)
    axes, fit = fit_axes(z, films.select(labels[1:]).to_numpy())
    out.write_text(json.dumps({"version": "1.0.0", "method": "linear", "axes": axes, "clip": [-1, 1],
                               "fit": fit, "n": films.height}, indent=1), encoding="utf-8")
    for axis in AXES:
        print(f"{axis:10s} a={axes[axis]['a']:7.3f} b={axes[axis]['b']:6.3f} "
              f"r2={fit[axis]['r2']:.3f} rho={fit[axis]['spearman']:.3f}")
    print(f"wrote {out} (N = {films.height})")


if __name__ == "__main__":
    main()
