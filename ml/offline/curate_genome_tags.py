"""Curate Tag Genome tags for theme search using data-driven rules (D-183, #119).

No manual tag lists are used. Starting from the 1,128 tags in `genome_full.npz`,
tags are filtered by:
  (a) Reliability on unseen/short-metadata films: `oof_pearson_short >= 0.45`.
  (b) Praise / opinion / award leakage: `|corr(tag, imdb_z)| < 0.45` across catalog.
  (c) Proper names / concentrated mass: fewer than 3 of the tag's top-10 real films
      mention the tag in `director_names`, and at least 25 real films reach `>= 0.50`.

Usage:
    python -m ml.offline.curate_genome_tags --data-dir data/artifacts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

MIN_OOF_PEARSON_SHORT = 0.45
MAX_ABS_IMDB_CORR = 0.45
MAX_DIRECTOR_HITS_TOP10 = 2
MIN_REAL_FILMS_HALF = 25


def curate_tags(
    tags: np.ndarray,
    values: np.ndarray,
    has_real: np.ndarray,
    oof_pearson_short: np.ndarray,
    imdb_z: np.ndarray,
    director_names: list[list[str] | None],
) -> dict:
    """Apply data-driven curation rules and return summary + curated tag list."""
    vals = values.astype(np.float32, copy=False)
    imdb = imdb_z.astype(np.float32, copy=False)
    imdb_c = imdb - imdb.mean()
    vals_c = vals - vals.mean(axis=0, keepdims=True)
    denom = np.maximum(np.linalg.norm(vals_c, axis=0) * np.linalg.norm(imdb_c), 1e-12)
    corr_imdb = (vals_c.T @ imdb_c) / denom

    real_idx = np.flatnonzero(has_real).tolist()
    vals_r = vals[real_idx]
    dirs_r = [" ".join(director_names[i] or []).lower() for i in real_idx]
    n_above_half = (vals_r >= 0.50).sum(axis=0)
    dir_hits = np.array(
        [
            sum(1 for r in np.argsort(-vals_r[:, j])[:10] if str(tags[j]).lower() in dirs_r[r])
            for j in range(len(tags))
        ],
        dtype=np.int32,
    )

    rule_a = oof_pearson_short >= MIN_OOF_PEARSON_SHORT
    rule_b = np.abs(corr_imdb) < MAX_ABS_IMDB_CORR
    rule_c1 = dir_hits <= MAX_DIRECTOR_HITS_TOP10
    rule_c2 = n_above_half >= MIN_REAL_FILMS_HALF

    keep = rule_a & rule_b & rule_c1 & rule_c2
    curated = [str(t) for t in tags[keep].tolist()]

    rng = np.random.default_rng(42)
    sample_accepted = rng.choice(curated, size=min(30, len(curated)), replace=False).tolist()
    dropped_a = [str(t) for t in tags[~rule_a].tolist()]
    dropped_b = [str(t) for t in tags[rule_a & ~rule_b].tolist()]
    dropped_c1 = [str(t) for t in tags[rule_a & rule_b & ~rule_c1].tolist()]
    dropped_c2 = [str(t) for t in tags[rule_a & rule_b & rule_c1 & ~rule_c2].tolist()]

    return {
        "version": "1.0.0",
        "rules": {
            "min_oof_pearson_short": MIN_OOF_PEARSON_SHORT,
            "max_abs_imdb_corr": MAX_ABS_IMDB_CORR,
            "max_director_hits_top10": MAX_DIRECTOR_HITS_TOP10,
            "min_real_films_half": MIN_REAL_FILMS_HALF,
        },
        "counts": {
            "total": int(len(tags)),
            "oof_short_ge_040": int((oof_pearson_short >= 0.40).sum()),
            "oof_short_ge_045": int(rule_a.sum()),
            "oof_short_ge_050": int((oof_pearson_short >= 0.50).sum()),
            "after_b_imdb_corr": int((rule_a & rule_b).sum()),
            "after_c1_director": int((rule_a & rule_b & rule_c1).sum()),
            "final": int(keep.sum()),
            "dropped_a": int((~rule_a).sum()),
            "dropped_b": int((rule_a & ~rule_b).sum()),
            "dropped_c1": int((rule_a & rule_b & ~rule_c1).sum()),
            "dropped_c2": int((rule_a & rule_b & rule_c1 & ~rule_c2).sum()),
        },
        "tags": curated,
        "sample_accepted_30": sample_accepted,
        "dropped_samples": {
            "rule_a_sample": dropped_a[:15],
            "rule_b_all": dropped_b,
            "rule_c1_all": dropped_c1,
            "rule_c2_all": dropped_c2,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate Tag Genome tags for theme search.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--out", type=Path, default=Path("data/curated/genome_theme_tags.json"))
    args = parser.parse_args()

    with np.load(args.data_dir / "genome_full.npz", allow_pickle=False) as g:
        tags = g["tags"]
        values = g["values"]
        has_real = g["has_real"]
        oof_short = g["oof_pearson_short"]
        g_tconst = g["tconst"]

    df = pl.read_parquet(args.data_dir / "catalog_7axes.parquet", columns=["tconst", "imdb_z", "director_names"])
    if not (df["tconst"].to_numpy() == g_tconst).all():
        raise ValueError("tconst order mismatch between catalog_7axes.parquet and genome_full.npz")

    result = curate_tags(
        tags=tags,
        values=values,
        has_real=has_real,
        oof_pearson_short=oof_short,
        imdb_z=df["imdb_z"].to_numpy(),
        director_names=df["director_names"].to_list(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: {result['counts']['final']} / {result['counts']['total']} tags")


if __name__ == "__main__":
    main()
