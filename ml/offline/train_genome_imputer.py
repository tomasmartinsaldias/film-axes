"""Train the genome imputer on every film that has Tag Genome (text from TMDB + film graph).

Downloads the missing TMDB records into data/cache/tmdb/, compares training on the old cached pool against training
on everything (same held-out films), and saves the final weights to data/cache/genome_imputer.npz.
Usage: python ml/offline/train_genome_imputer.py
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from build_gold_sample import api_key, fetch_movie
from compare_doc_text import CACHE, MODEL, ROOT, build_texts, cached_embed, director_groups
from compare_graph_methods import ROLES, adjacency, incidence, neighbor_mean
from compare_layer2 import TAGS, genome_matrix

ALPHAS = (0.3, 1.0, 3.0, 10.0)
CHUNK = 500


def graph_features(matrices, values, known) -> np.ndarray:
    """Per role, the mean genome of the known neighbors and whether there is any."""
    mean = values[known].mean(0)
    blocks = []
    for matrix in matrices:
        average, found = neighbor_mean(matrix, values, known, mean)
        blocks += [average - mean, found[:, None].astype(float)]
    return np.hstack(blocks)


def fit(x, y, groups) -> tuple[Ridge, float]:
    """Alpha picked on one director-grouped fifth of the training rows."""
    inner, held = next(GroupKFold(5).split(x, y, groups))
    alpha = min(ALPHAS, key=lambda a: ((Ridge(alpha=a).fit(x[inner], y[inner]).predict(x[held]) - y[held]) ** 2).sum())
    return Ridge(alpha=alpha).fit(x, y), alpha


def r2(prediction, truth, mask) -> float:
    residual = ((prediction[mask] - truth[mask]) ** 2).sum(0)
    total = ((truth[mask] - truth[mask].mean(0)) ** 2).sum(0)
    return float((1 - residual / total).mean())


def main() -> None:
    from sentence_transformers import SentenceTransformer

    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    genome = genome_matrix(catalog["movie_id"].to_list())
    has = ~np.isnan(genome).any(1)
    values = np.nan_to_num(genome)
    gold = set(pl.read_csv(ROOT / "data/curated/gold_standard_250.csv")["tconst"])
    rows = np.array([i for i, t in enumerate(catalog["tconst"]) if has[i] and t not in gold])

    # the pool the previous imputer was trained on, frozen before downloading anything new
    small_path = CACHE / "review" / "imputer_small_pool.txt"
    if not small_path.exists():
        small_path.parent.mkdir(parents=True, exist_ok=True)
        cached = {p.stem for p in (CACHE / "tmdb").glob("*.json")}
        small_path.write_text("\n".join(catalog["tconst"][int(i)] for i in rows if catalog["tconst"][int(i)] in cached))
    small = set(small_path.read_text().split())

    links = pl.read_csv(ROOT / "data/raw/ml-25m/links.csv").select(
        movie_id=pl.col("movieId").cast(pl.Int32), tmdb_id="tmdbId")
    films = catalog[rows.tolist()].join(links, on="movie_id", how="left", maintain_order="left").to_dicts()
    missing = sum(not (CACHE / "tmdb" / f"{f['tconst']}.json").exists() for f in films)
    print(f"films with genome: {len(films)} (previous pool {len(small)}), to download: {missing}", flush=True)
    key = api_key()
    records = []
    with ThreadPoolExecutor(8) as executor:
        for i, record in enumerate(executor.map(lambda f: fetch_movie(f, key), films)):
            records.append(record)
            if i % 1000 == 999:
                print(f"tmdb {i + 1}/{len(films)}", flush=True)
    print(f"without TMDB record: {sum(not r for r in records)}", flush=True)

    texts = [build_texts(f, r, "")["tmdb"] for f, r in zip(films, records)]
    model = SentenceTransformer(MODEL)
    vectors = []
    for start in range(0, len(texts), CHUNK):
        vectors.append(cached_embed(f"pool-full-{start:05d}", texts[start:start + CHUNK], model))
        print(f"encoded {min(start + CHUNK, len(texts))}/{len(texts)}", flush=True)
    text = np.vstack(vectors)

    matrices = [adjacency([b], True) for b in (incidence(catalog)[role] for role in ROLES)]
    groups = director_groups(catalog["director_ids"].to_list())[rows]
    truth = values[rows]
    in_small = np.array([f["tconst"] in small for f in films])
    predictions = {(size, kind): np.zeros_like(truth) for size in ("previous", "all") for kind in ("text", "text+graph")}
    for train, test in GroupKFold(5).split(rows, rows, groups):
        known = has.copy()
        known[rows[test]] = False
        graph = graph_features(matrices, values, known)[rows]
        for (size, kind), out in predictions.items():
            x = text if kind == "text" else np.hstack([text, graph])
            used = train[in_small[train]] if size == "previous" else train
            fitted, alpha = fit(x[used], truth[used], groups[used])
            out[test] = fitted.predict(x[test])
            print(f"fold {size:8s} {kind:10s} n={len(used)} alpha={alpha}", flush=True)

    votes = catalog["num_votes"].to_numpy()[rows]
    bands = {"previous_pool": in_small, "from_5000": votes >= 5000, "5000_to_25000": (votes >= 5000) & (votes < 25000),
             "under_5000": votes < 5000}
    result = []
    for (size, kind), out in predictions.items():
        row = {"train": size, "features": kind} | {name: r2(out, truth, mask) for name, mask in bands.items()}
        result.append(row)
        print(f"{size:8s} {kind:10s} " + " ".join(f"{n}={row[n]:.3f}" for n in bands), flush=True)
    print({name: int(mask.sum()) for name, mask in bands.items()})
    pl.DataFrame(result).write_csv(CACHE / "review" / "genome_imputer_full.csv")

    known = has.copy()
    x = np.hstack([text, graph_features(matrices, values, known)[rows]])
    final, alpha = fit(x, truth, groups)
    np.savez(CACHE / "genome_imputer.npz", coef=final.coef_, intercept=final.intercept_, alpha=alpha,
             tags=np.array(TAGS))
    print(f"saved final imputer (alpha={alpha}) trained on {len(rows)} films")


if __name__ == "__main__":
    main()
