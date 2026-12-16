"""Full 1,128-tag Tag Genome for the whole catalog: real where MovieLens has it, I3-imputed elsewhere (D-180).

Separate artifact for #119: it does not touch catalog_7axes.parquet nor the axes. The imputer is the production I3
(D-177, D-178): same inputs as train_axes_ridge (short + long doc text, Wikipedia style/reception orthogonal to
imdb_z, OPUS subtitles, crew graph on the 60 axis tags), but the targets are all 1,128 tags. As in the axes
(D-39), Gold films never enter the imputer fit nor the orthogonalisation.

Per tag it also stores the out-of-fold Pearson r on the films with real Genome (GroupKFold(5) by director):
  - oof_pearson: with every input, as the catalog is imputed (raw predictions; `values` is clipped to [0, 1]);
  - oof_pearson_short: same folds, but the held-out films lose Wikipedia style/reception and subtitles (as a
    2024+ release, which has neither), keeping short/long text and the crew graph.

Writes <out>/genome_full.npz with tconst, tags, values (float16, rows in catalog_7axes.parquet order), has_real,
oof_pearson and oof_pearson_short.

Usage:
    python -m ml.offline.build_genome_full [--data-dir data] [--out DIR]
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import polars as pl

from contracts.schemas import AXES

ROOT = Path(__file__).resolve().parents[2]
N_FOLDS = 5


def full_genome(movie_ids: list[int | None], raw_dir: Path) -> tuple[np.ndarray, list[str]]:
    """(n, 1128) relevance in tagId order; NaN rows for films without Genome."""
    ml_dir = raw_dir / "ml-25m"
    tags = pl.read_csv(ml_dir / "genome-tags.csv").sort("tagId")
    column = {tid: j for j, tid in enumerate(tags["tagId"].to_list())}
    row = {mid: i for i, mid in enumerate(movie_ids) if mid is not None}
    out = np.full((len(movie_ids), len(column)), np.nan, dtype=np.float32)
    scores = pl.scan_csv(ml_dir / "genome-scores.csv").filter(pl.col("movieId").is_in(list(row))).collect()
    out[[row[m] for m in scores["movieId"].to_list()], [column[t] for t in scores["tagId"].to_list()]] = (
        scores["relevance"].to_numpy())
    return out, tags["tag"].to_list()


def mask_style_and_subs(x: np.ndarray, rows: np.ndarray, d_text: int, d_subs: int) -> np.ndarray:
    """Copy of an I3 matrix where `rows` lose wiki_sr_perp, has_wiki_sr, subs_z and has_sub (set to 0).

    I3 layout: [short (d_text), long (d_text), wiki_sr_perp (d_text), has_wiki_sr, subs_z (d_subs), has_sub, graph].
    Zero is exactly how a film without those sources is encoded.
    """
    out = x.copy()
    start, stop = 2 * d_text, 3 * d_text + 1 + d_subs + 1
    out[np.ix_(rows, np.arange(start, stop))] = 0.0
    return out


def pearson_per_column(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Pearson r per column; NaN where either side is constant."""
    p = pred - pred.mean(0)
    t = truth - truth.mean(0)
    denom = np.sqrt((p ** 2).sum(0) * (t ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (p * t).sum(0) / denom, np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=None, help="output folder; defaults to <data-dir>/artifacts")
    args = parser.parse_args()
    data_dir = args.data_dir
    out_dir = args.out or (data_dir / "artifacts")

    offline_dir = str(Path(__file__).resolve().parent)
    if offline_dir not in sys.path:
        sys.path.insert(0, offline_dir)

    from compare_doc_text import build_texts, director_groups
    import compare_graph
    from compare_graph_methods import ROLES, adjacency, incidence
    from compare_layer2 import genome_matrix
    from probe_axes_style_reception import fit_ridge_pool
    from sentence_transformers import SentenceTransformer
    from sklearn.model_selection import GroupKFold
    from train_axes_ridge import MODEL, encode, imputer_inputs, imputer_matrix, load_subs, without_valuation
    from train_genome_imputer import graph_features

    compare_graph.ROOT = data_dir.parent
    compare_graph.CACHE = data_dir / "cache"

    order = pl.read_parquet(data_dir / "artifacts" / "catalog_7axes.parquet", columns=["tconst"])["tconst"]
    base = pl.read_parquet(data_dir / "artifacts" / "catalog_base.parquet")
    assert order.n_unique() == len(order) == base.height and set(order) == set(base["tconst"]), (
        "catalog_base and catalog_7axes must hold the same films, once each")
    catalog = order.to_frame().join(base, on="tconst", how="left", maintain_order="left")
    tconsts = catalog["tconst"].to_list()
    n = catalog.height

    labels = ["tconst", *[f"ax_{a}" for a in AXES]]
    gold = pl.concat([pl.read_csv(ROOT / f"data/curated/{name}.csv").select(labels)
                      for name in ("gold_standard_250", "gold_extra_250_labels")])
    position = {t: i for i, t in enumerate(tconsts)}
    in_gold = np.zeros(n, bool)
    in_gold[[position[t] for t in gold["tconst"]]] = True

    model = SentenceTransformer(MODEL)
    cache_dir = data_dir / "cache"
    long = encode("cat-long", [without_valuation(t) for t in catalog["doc_text"].to_list()], model, cache_dir=cache_dir)
    short_texts = [build_texts(r, {"overview": r["overview"],
                                   "keywords": {"keywords": [{"name": k} for k in r["tmdb_keywords"]]}}, "")["tmdb"]
                   for r in catalog.iter_rows(named=True)]
    short = encode("cat-short", short_texts, model, cache_dir=cache_dir)

    # inputs exactly as the production I3 imputer (graph on the 60 axis tags)
    genome60 = genome_matrix(catalog["movie_id"].to_list(), raw_dir=data_dir / "raw")
    has60 = ~np.isnan(genome60).any(1)
    values60 = np.nan_to_num(genome60)
    matrices = [adjacency([incidence(catalog)[role]], True) for role in ROLES]
    sub_all, has_sub_all = load_subs(data_dir, tconsts)
    wiki_sr_perp, has_wiki_sr = imputer_inputs(
        long, tconsts, catalog["average_rating"].to_numpy().astype(np.float64), in_gold, data_dir, model, cache_dir)

    genome, tags = full_genome(catalog["movie_id"].to_list(), data_dir / "raw")
    has_real = ~np.isnan(genome).any(1)
    assert (has_real == has60).all(), "films with the 60 axis tags must be the films with the full Genome"
    target = np.nan_to_num(genome).astype(np.float64)
    groups_all = director_groups(catalog["director_ids"].to_list())
    pool = np.flatnonzero(has_real & ~in_gold)
    d_text, d_subs = short.shape[1], sub_all.shape[1]

    oof = np.zeros((len(pool), len(tags)))
    oof_short = np.zeros_like(oof)
    for fold, (train, held) in enumerate(GroupKFold(N_FOLDS).split(pool, pool, groups_all[pool])):
        known = has60.copy()
        known[pool[held]] = False
        hidden = imputer_matrix(short, long, wiki_sr_perp, has_wiki_sr, sub_all, has_sub_all,
                                graph_features(matrices, values60, known), pool[train])
        ridge, alpha = fit_ridge_pool(hidden[pool[train]], target[pool[train]], groups_all[pool[train]])
        oof[held] = ridge.predict(hidden[pool[held]])
        held_x = hidden[pool[held]]
        oof_short[held] = ridge.predict(mask_style_and_subs(held_x, np.arange(len(held)), d_text, d_subs))
        print(f"fold {fold + 1}/{N_FOLDS}: alpha {alpha}", flush=True)
    oof_pearson = pearson_per_column(oof, target[pool])
    oof_pearson_short = pearson_per_column(oof_short, target[pool])

    x = imputer_matrix(short, long, wiki_sr_perp, has_wiki_sr, sub_all, has_sub_all,
                       graph_features(matrices, values60, has60), pool)
    ridge, alpha = fit_ridge_pool(x[pool], target[pool], groups_all[pool])
    values = np.where(has_real[:, None], target, np.clip(ridge.predict(x), 0.0, 1.0)).astype(np.float16)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "genome_full.npz"
    np.savez_compressed(path, tconst=np.array(tconsts), tags=np.array(tags), values=values, has_real=has_real,
                        oof_pearson=oof_pearson.astype(np.float32),
                        oof_pearson_short=oof_pearson_short.astype(np.float32))
    print(f"imputer: {len(pool)} films, final alpha {alpha}; OOF Pearson mean {np.nanmean(oof_pearson):.4f} "
          f"(style+subs hidden {np.nanmean(oof_pearson_short):.4f}); {has_real.sum()}/{n} real; wrote {path}",
          flush=True)


if __name__ == "__main__":
    main()
