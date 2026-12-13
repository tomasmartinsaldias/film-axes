"""Last round, one harness for every candidate: what should the Ridge use?

Rule fixed beforehand: films without their own genome decide, and among candidates within 0.02 of the best mean the
simplest wins. Usage: python ml/offline/compare_selection.py
"""

import json

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from compare_doc_text import CACHE, MODEL, ROOT, director_groups
from compare_graph import inherited_genome, nested_cv
from compare_graph_methods import ROLES, adjacency, incidence, neighbor_mean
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
    position = {t: i for i, t in enumerate(catalog["tconst"])}
    gold_rows = np.array([position[t] for t in gold["tconst"]])

    genome_all = genome_matrix(catalog["movie_id"].to_list())
    has_all = ~np.isnan(genome_all).any(1)
    values = np.nan_to_num(genome_all)

    cached = pool_tconsts()
    pool = catalog.filter(pl.col("tconst").is_in(cached) & ~pl.col("tconst").is_in(gold["tconst"].to_list()))
    pool_rows = np.array([position[t] for t in pool["tconst"]])
    pool_rows = pool_rows[has_all[pool_rows]]

    # per-role neighbor averages; a film is never its own neighbor
    mean = values[has_all].mean(0)
    b = incidence(catalog)
    graph_features = []
    for role in ROLES:
        average, found = neighbor_mean(adjacency([b[role]], True), values, has_all, mean)
        graph_features += [average - mean, found[:, None].astype(float)]
    graph_features = np.hstack(graph_features)

    by_text = Ridge(alpha=1).fit(embeddings("pool-tmdb"), values[pool_rows]).predict(embeddings("tmdb"))
    by_both = Ridge(alpha=1).fit(np.hstack([embeddings("pool-tmdb"), graph_features[pool_rows]]), values[pool_rows]).predict(
        np.hstack([embeddings("tmdb"), graph_features[gold_rows]]))

    has = has_all[gold_rows]
    swap = has & (np.random.default_rng(0).random(len(has)) < DROPOUT)

    def with_real(imputed):
        return np.where((has & ~swap)[:, None], values[gold_rows], imputed)

    graph = inherited_genome(catalog, films["tconst"].to_list(), genome_all)[0]
    meta = metadata(films, tmdb)
    meta = (meta - meta.mean(0)) / np.where(meta.std(0) > 0, meta.std(0), 1)

    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    poles = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    vectors = embeddings("actual")
    cos = vectors @ SentenceTransformer(MODEL).encode(poles, normalize_embeddings=True).T
    layer1 = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])

    anchor_w, genome_w, meta_w = [1, 10, 100], [0.1, 0.3, 1, 3], [0.003, 0.01, 0.03]
    variants = {}
    for label, genome_of in (("sin_propio", lambda x: x), ("con_real", with_real)):
        for name, imputed, use_graph, use_vector in (
            ("A_texto", by_text, False, False),
            ("B_texto+grafo_aparte", by_text, True, False),
            ("C_imputador_conjunto", by_both, False, False),
            ("D_B+vector", by_text, True, True),
        ):
            blocks = [layer1, genome_of(imputed), meta]
            weights = [anchor_w, genome_w, meta_w]
            if use_graph:
                blocks, weights = blocks + [graph], weights + [genome_w]
            if use_vector:
                blocks, weights = blocks + [vectors], weights + [[0.3, 1]]
            variants[f"{label}:{name}"] = (blocks, weights)

    groups = director_groups(films["director_ids"].to_list())
    rows = []
    for axis in AXES:
        y = films[f"ax_{axis}"].to_numpy()
        rows.append({"axis": axis} | {name: float(spearmanr(nested_cv(bl, w, y, groups), y).statistic)
                                      for name, (bl, w) in variants.items()})
        print(f"done {axis}", flush=True)
    table = pl.DataFrame(rows)
    table = pl.concat([table, pl.DataFrame([{"axis": "media"} | {c: float(table[c].mean()) for c in table.columns[1:]}])])
    for column in table.columns[1:]:
        print(f"{column:32s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(table["axis"], table[column])))
    table.write_csv(CACHE / "review" / "compare_selection.csv")


if __name__ == "__main__":
    main()
