"""Train on the first 250, test on the second 250 (D-74).

Candidates fixed before looking at the test: candidate C (anchors + genome + metadata) on our text or on the pipeline's
doc_text, with paragraph or single-phrase anchors, and with the imputer trained on the old pool or on every film with genome. No imputer is
fitted on the test films (their genome still counts as a graph neighbor; removing it leaves rho unchanged to 0.01).
Usage: python ml/offline/compare_holdout.py   (after train_genome_imputer.py and import_gold_extra)
"""

import json
import re
from itertools import product

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from compare_doc_text import CACHE, MODEL, ROOT, build_texts, cached_embed, director_groups, fetch_wiki
from compare_graph import ALPHAS, nested_cv, ridge_path
from compare_graph_methods import ROLES, adjacency, incidence
from compare_layer2 import DROPOUT, genome_matrix, metadata
from compare_text_variants import embeddings
from contracts.schemas import AXES
from train_genome_imputer import CHUNK, fit, graph_features


def held_out(blocks, weights, y, groups, n_train):
    """Weights and alpha picked by director-grouped CV on the first n_train rows; predicts the rest."""
    train, test = np.arange(n_train), np.arange(n_train, len(blocks[0]))
    kernels = [sum(w * (b @ b.T) for w, b in zip(combo, blocks)) for combo in product(*weights)]
    errors = np.zeros((len(kernels), len(ALPHAS)))
    for a, b in GroupKFold(5).split(train, train, groups):
        for i, k in enumerate(kernels):
            out = ridge_path(k[np.ix_(a, a)], k[np.ix_(b, a)], y[a])
            errors[i] += ((out - y[b][:, None]) ** 2).sum(0)
    i, j = np.unravel_index(errors.argmin(), errors.shape)
    return ridge_path(kernels[i][np.ix_(train, train)], kernels[i][np.ix_(test, train)], y)[:, j]


def main() -> None:
    from sentence_transformers import SentenceTransformer

    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    first = pl.read_csv(ROOT / "data/curated/gold_standard_250.csv")
    second = pl.read_csv(ROOT / "data/curated/gold_extra_250_labels.csv")
    labels = ["tconst", *[f"ax_{a}" for a in AXES]]
    films = pl.concat([first.select(labels), second.select(labels)]).join(
        catalog, on="tconst", how="left", maintain_order="left")
    n = first.height
    tmdb = [json.loads((CACHE / "tmdb" / f"{t}.json").read_text(encoding="utf-8")) for t in films["tconst"]]
    wiki = fetch_wiki(films["tconst"].to_list())
    texts = [build_texts(r, t, wiki[r["tconst"]]) for r, t in zip(films.iter_rows(named=True), tmdb)]
    model = SentenceTransformer(MODEL)
    long = np.vstack([embeddings("actual"), cached_embed("actual2", [t["actual"] for t in texts[n:]], model)])
    short = np.vstack([embeddings("tmdb"), cached_embed("tmdb2", [t["tmdb"] for t in texts[n:]], model)])

    # Rol 1's doc_text, which is what exists for the whole catalog
    theirs = np.vstack([cached_embed("franco1", films["doc_text"][:n].to_list(), model),
                        cached_embed("franco2", films["doc_text"][n:].to_list(), model)])

    genome_all = genome_matrix(catalog["movie_id"].to_list())
    has_all = ~np.isnan(genome_all).any(1)
    values = np.nan_to_num(genome_all)
    position = {t: i for i, t in enumerate(catalog["tconst"])}
    rows = np.array([position[t] for t in films["tconst"]])
    matrices = [adjacency([incidence(catalog)[role]], True) for role in ROLES]
    graph = graph_features(matrices, values, has_all)

    # imputers: neither the first 250 nor the test films are in their training rows
    gold1, tested = set(first["tconst"]), set(second["tconst"])
    pool_all = [t for i, t in enumerate(catalog["tconst"]) if has_all[i] and t not in gold1]
    small = set((CACHE / "review" / "imputer_small_pool.txt").read_text().split())
    text_all = np.vstack([np.load(next((CACHE / "embeddings").glob(f"pool-full-{s:05d}-*.npy")))
                          for s in range(0, len(pool_all), CHUNK)])
    pool_small = [t for t in pool_all if t in small]
    text_small = embeddings("pool-tmdb")
    assert len(text_all) == len(pool_all) and len(text_small) == len(pool_small)
    groups_all = director_groups(catalog["director_ids"].to_list())
    imputed = {}
    for name, pool, text in (("anterior", pool_small, text_small), ("completo", pool_all, text_all)):
        keep = np.array([t not in tested for t in pool])
        where = np.array([position[t] for t in pool])[keep]
        x, y = np.hstack([text[keep], graph[where]]), values[where]
        fitted = fit(x, y, groups_all[where])[0] if name == "completo" else Ridge(alpha=1).fit(x, y)
        imputed[name] = fitted.predict(np.hstack([short, graph[rows]]))
        print(f"imputer {name}: {keep.sum()} films", flush=True)

    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    paragraphs = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    encoded = model.encode(paragraphs, normalize_embeddings=True)
    phrases = [p.strip(" .") for text in paragraphs for p in re.split(r"[,:;]", text) if p.strip(" .")]
    by_phrase = model.encode(phrases, normalize_embeddings=True)
    layer1 = {}
    for source, vectors in (("propio", long), ("franco", theirs)):
        cos = vectors @ encoded.T
        layer1[f"{source}+parrafo"] = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])
        layer1[f"{source}+frases"] = vectors @ by_phrase.T

    meta = metadata(films, tmdb)
    spread = meta[:n].std(0)
    meta = (meta - meta[:n].mean(0)) / np.where(spread > 0, spread, 1)
    has = has_all[rows]
    drop = np.random.default_rng(0).random(len(rows)) < DROPOUT
    drop[n:] = False  # test films use their own genome whenever they have it

    anchor_w, genome_w, meta_w = [1, 10, 100], [0.1, 0.3, 1, 3], [0.003, 0.01, 0.03]
    variants = {f"anclas_solas:{a}": ([x], [[1]]) for a, x in layer1.items()}
    for (a, x), (imp, g), real in product(layer1.items(), imputed.items(), (False, True)):
        genome = np.where((has & ~drop)[:, None], values[rows], g) if real else g
        variants[f"C:{a}:{imp}:{'con_real' if real else 'sin_propio'}"] = ([x, genome, meta], [anchor_w, genome_w, meta_w])

    groups = director_groups(films["director_ids"].to_list()[:n])
    results = []
    for axis in AXES:
        y = films[f"ax_{axis}"].to_numpy()
        for name, (blocks, weights) in variants.items():
            train_blocks = [b[:n] for b in blocks]
            prediction = held_out(blocks, weights, y[:n], groups, n)
            results.append({
                "variant": name, "axis": axis,
                "cv_first": float(spearmanr(nested_cv(train_blocks, weights, y[:n], groups), y[:n]).statistic),
                "test_second": float(spearmanr(prediction, y[n:]).statistic)})
        print(f"done {axis}", flush=True)

    table = pl.DataFrame(results)
    table.write_csv(CACHE / "review" / "compare_holdout.csv")
    for column in ("cv_first", "test_second"):
        print(f"\n{column}")
        for name in variants:
            part = table.filter(pl.col("variant") == name)
            print(f"{name:44s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(part["axis"], part[column]))
                  + f" media={part[column].mean():+.2f}")
    print(f"\ntest films with their own genome: {int(has[n:].sum())} of {len(has) - n}")


if __name__ == "__main__":
    main()
