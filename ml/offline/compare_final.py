"""Whole text embedding + genome + metadata (+ graph) together on the Gold Standard.

Usage: python ml/offline/compare_final.py   (after compare_layer2.py)
"""

import json

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from compare_doc_text import CACHE, MODEL, ROOT, director_groups
from compare_graph import inherited_genome, nested_cv
from compare_layer2 import DROPOUT, genome_matrix, metadata, pool_tconsts
from compare_text_variants import embeddings
from contracts.schemas import AXES


def main() -> None:
    from sentence_transformers import SentenceTransformer

    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    gold = pl.read_csv(ROOT / "data/curated/gold_standard_250.csv")
    films = gold.join(catalog.select("tconst", "movie_id", "genres", "runtime_minutes", "director_ids"), on="tconst",
                      how="left", maintain_order="left")
    tmdb = [json.loads((CACHE / "tmdb" / f"{t}.json").read_text(encoding="utf-8")) for t in films["tconst"]]

    # imputer fitted as in compare_layer2 (same pool, same alpha grid picked there on held-out films)
    cached = pool_tconsts()
    pool = catalog.filter(pl.col("tconst").is_in(cached) & ~pl.col("tconst").is_in(gold["tconst"].to_list()))
    pool_genome = genome_matrix(pool["movie_id"].to_list())
    pool_genome = pool_genome[~np.isnan(pool_genome).any(1)]
    imputed = Ridge(alpha=1).fit(embeddings("pool-tmdb"), pool_genome).predict(embeddings("tmdb"))

    real = genome_matrix(films["movie_id"].to_list())
    has = ~np.isnan(real).any(1)
    genome = np.where(has[:, None], real, imputed)
    swap = has & (np.random.default_rng(0).random(len(has)) < DROPOUT)
    dropped = np.where(swap[:, None], imputed, genome)

    graph = inherited_genome(catalog, films["tconst"].to_list(), genome_matrix(catalog["movie_id"].to_list()))[0]
    meta = metadata(films, tmdb)
    meta = (meta - meta.mean(0)) / np.where(meta.std(0) > 0, meta.std(0), 1)  # columns have very different scales

    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    poles = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    vectors = embeddings("actual")
    cos = vectors @ SentenceTransformer(MODEL).encode(poles, normalize_embeddings=True).T
    layer1 = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])

    anchor_w, genome_w, meta_w = [1, 10], [0.1, 0.3, 1, 3], [0.003, 0.01, 0.03]
    base = [vectors, layer1]
    base_w = [[1], anchor_w]
    variants = {  # name: (blocks, weights). "real" uses the film's own genome when it exists, imputed otherwise
        "sin_genome_propio": (base + [imputed, meta], base_w + [genome_w, meta_w]),
        "sin_propio+grafo": (base + [imputed, meta, graph], base_w + [genome_w, meta_w, genome_w]),
        "con_genome_real": (base + [dropped, meta], base_w + [genome_w, meta_w]),
        "con_real+grafo": (base + [dropped, meta, graph], base_w + [genome_w, meta_w, genome_w]),
    }
    groups = director_groups(films["director_ids"].to_list())
    rows = []
    for axis in AXES:
        y = films[f"ax_{axis}"].to_numpy()
        row = {"axis": axis}
        for name, (blocks, weights) in variants.items():
            row[name] = float(spearmanr(nested_cv(blocks, weights, y, groups), y).statistic)
        rows.append(row)
        print(f"done {axis}", flush=True)
    table = pl.DataFrame(rows)
    table = pl.concat([table, pl.DataFrame([{"axis": "media"} | {c: float(table[c].mean()) for c in table.columns[1:]}])])
    for column in table.columns[1:]:
        print(f"{column:20s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(table["axis"], table[column])))
    table.write_csv(CACHE / "review" / "compare_final.csv")


if __name__ == "__main__":
    main()
