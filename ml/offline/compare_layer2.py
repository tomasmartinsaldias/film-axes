"""Does Layer 2 (Tag Genome and metadata) improve the Ridge on the 250 Gold Standard films?

Films without genome get it imputed from the text embedding (doc 3 §3.2). The imputer is trained on TMDB-cached
films that have genome and are not in the Gold Standard, with the same text variant at training and inference.

Usage: python ml/offline/compare_layer2.py   (after compare_doc_text.py)
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, train_test_split

from compare_doc_text import CACHE, MODEL, ROOT, build_texts, cached_embed, director_groups
from contracts.schemas import AXES

# Form and tone only, chosen before looking at any result. No awards, quality or popularity tags.
TAGS = [
    "stylized", "stylish", "visually stunning", "visually appealing", "cinematography", "artistic", "surreal",
    "dreamlike", "magic realism", "atmospheric", "gritty", "realistic", "documentary", "film noir", "neo-noir",
    "nonlinear", "multiple storylines", "plot twist", "twist ending", "enigmatic", "thought-provoking",
    "cerebral", "philosophical", "allegory", "mythology", "religion", "god", "redemption", "social commentary",
    "political", "satire", "parody", "black comedy", "comedy", "absurd", "quirky", "ironic", "dark", "bleak",
    "melancholy", "emotional", "sentimental", "touching", "heartwarming", "meditative", "slow", "talky",
    "dialogue driven", "intimate", "epic", "action", "action packed", "suspense", "tense", "mystery",
    "violence", "brutality", "story", "storytelling", "moral ambiguity",
]
ALPHAS = np.logspace(-1, 4, 16)
DROPOUT = 0.4  # share of training films whose real genome is replaced by the imputed one


def pool_tconsts() -> list[str]:
    """Films the imputer comparisons train on: the list frozen by train_genome_imputer.py if it exists, so rerunning
    them after more TMDB records were cached gives the same pool; otherwise everything cached."""
    frozen = CACHE / "review" / "imputer_small_pool.txt"
    return frozen.read_text().split() if frozen.exists() else [p.stem for p in (CACHE / "tmdb").glob("*.json")]


def genome_matrix(movie_ids: list[int], raw_dir: Path | None = None) -> np.ndarray:
    """(n, len(TAGS)) relevance; NaN rows for films without genome."""
    ml_dir = (raw_dir or ROOT / "data" / "raw") / "ml-25m"
    tags = pl.read_csv(ml_dir / "genome-tags.csv").filter(pl.col("tag").is_in(TAGS))
    assert tags.height == len(TAGS), set(TAGS) - set(tags["tag"])
    column = {tag_id: TAGS.index(tag) for tag_id, tag in tags.iter_rows()}
    row = {movie: i for i, movie in enumerate(movie_ids) if movie is not None}
    out = np.full((len(movie_ids), len(TAGS)), np.nan)
    scores = (pl.scan_csv(ml_dir / "genome-scores.csv")
              .filter(pl.col("movieId").is_in(list(row)) & pl.col("tagId").is_in(list(column)))
              .collect())
    for movie, tag_id, relevance in scores.iter_rows():
        out[row[movie], column[tag_id]] = relevance
    return out


def metadata(films: pl.DataFrame, tmdb: list[dict]) -> np.ndarray:
    genres = sorted({g for row in films["genres"].to_list() for g in row})
    one_hot = np.array([[g in row for g in genres] for row in films["genres"].to_list()], dtype=float)
    runtime = films["runtime_minutes"].fill_null(films["runtime_minutes"].median()).to_numpy()
    budget = np.array([np.log1p(t.get("budget") or 0) for t in tmdb])
    return np.column_stack([one_hot, runtime, budget, budget == 0])


def fit_predict(x_train, y_train, x_test, alpha):
    mean, std = x_train.mean(0), x_train.std(0)
    std[std < 1e-9] = 1
    model = Ridge(alpha=alpha).fit((x_train - mean) / std, y_train)
    return model.predict((x_test - mean) / std)


def nested_cv(train_x, test_x, y, groups) -> np.ndarray:
    """Out-of-fold predictions; alpha is picked inside each training fold, scaling too."""
    predictions = np.zeros(len(y))
    for train, test in GroupKFold(5).split(y, y, groups):
        def error(alpha):
            return sum(((fit_predict(train_x[train][a], y[train][a], test_x[train][b], alpha) - y[train][b]) ** 2).sum()
                       for a, b in GroupKFold(5).split(train, train, groups[train]))
        best = min(ALPHAS, key=error)
        predictions[test] = fit_predict(train_x[train], y[train], test_x[test], best)
    return predictions


def main() -> None:
    from sentence_transformers import SentenceTransformer

    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    columns = ["tconst", "movie_id", "title", "year", "genres", "runtime_minutes", "director_ids", "director_names"]
    gold = pl.read_csv(ROOT / "data/curated/gold_standard_250.csv")
    films = gold.join(catalog.select(columns), on="tconst", how="left", maintain_order="left", suffix="_base")
    cached = pool_tconsts()
    pool = catalog.select(columns).filter(pl.col("tconst").is_in(cached) & ~pl.col("tconst").is_in(gold["tconst"].to_list()))

    def tmdb_of(tconst):
        return json.loads((CACHE / "tmdb" / f"{tconst}.json").read_text(encoding="utf-8"))

    pool_genome = genome_matrix(pool["movie_id"].to_list())
    with_genome = ~np.isnan(pool_genome).any(1)
    pool, pool_genome = pool.filter(with_genome), pool_genome[with_genome]
    wiki = json.loads((CACHE / "wiki_gold.json").read_text(encoding="utf-8"))
    gold_tmdb = [tmdb_of(t) for t in films["tconst"]]
    gold_texts = [build_texts(r, t, wiki[r["tconst"]]) for r, t in zip(films.iter_rows(named=True), gold_tmdb)]
    pool_texts = [build_texts(r, tmdb_of(r["tconst"]), "")["tmdb"] for r in pool.iter_rows(named=True)]

    model = SentenceTransformer(MODEL)
    print(f"imputer: {pool.height} films", flush=True)
    pool_vectors = cached_embed("pool-tmdb", pool_texts, model)
    short = cached_embed("tmdb", [t["tmdb"] for t in gold_texts], model)
    full = cached_embed("actual", [t["actual"] for t in gold_texts], model)

    fit, held = train_test_split(np.arange(pool.height), test_size=0.2, random_state=0)
    alphas = [0.1, 0.3, 1, 3, 10]
    r2 = {}
    for alpha in alphas:
        predicted = Ridge(alpha=alpha).fit(pool_vectors[fit], pool_genome[fit]).predict(pool_vectors[held])
        residual = ((predicted - pool_genome[held]) ** 2).sum(0)
        total = ((pool_genome[held] - pool_genome[held].mean(0)) ** 2).sum(0)
        r2[alpha] = 1 - residual / total
    best = max(alphas, key=lambda a: r2[a].mean())
    print(f"imputer R2 on held-out films: mean {r2[best].mean():.2f}, median {np.median(r2[best]):.2f}", flush=True)
    imputed = Ridge(alpha=best).fit(pool_vectors, pool_genome).predict(short)

    real = genome_matrix(films["movie_id"].to_list())
    has = ~np.isnan(real).any(1)
    genome = np.where(has[:, None], real, imputed)
    swap = has & (np.random.default_rng(0).random(len(has)) < DROPOUT)
    dropped = np.where(swap[:, None], imputed, genome)

    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    poles = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    cos = full @ model.encode(poles, normalize_embeddings=True).T
    layer1 = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])
    meta = metadata(films, gold_tmdb)

    variants = {  # name: (training features, test features)
        "capa1": (layer1, layer1),
        "genome": (np.hstack([layer1, dropped]), np.hstack([layer1, genome])),
        "genome_imputado": (np.hstack([layer1, imputed]), np.hstack([layer1, imputed])),
        "metadata": (np.hstack([layer1, meta]), np.hstack([layer1, meta])),
        "todo": (np.hstack([layer1, meta, dropped]), np.hstack([layer1, meta, genome])),
    }
    groups = director_groups(films["director_ids"].to_list())
    rows, subset = [], []
    for axis in AXES:
        y = films[f"ax_{axis}"].to_numpy()
        predictions = {name: nested_cv(a, b, y, groups) for name, (a, b) in variants.items()}
        rows.append({"axis": axis} | {n: float(spearmanr(p, y).statistic) for n, p in predictions.items()})
        subset.append({"axis": axis} | {n: float(spearmanr(p[has], y[has]).statistic) for n, p in predictions.items()})
        print(f"done {axis}", flush=True)

    for label, table in (("all 250", rows), (f"{has.sum()} with real genome", subset)):
        frame = pl.DataFrame(table)
        frame = pl.concat([frame, pl.DataFrame([{"axis": "media"} | {c: float(frame[c].mean()) for c in frame.columns[1:]}])])
        print(f"\nSpearman rho, {label}")
        for column in frame.columns[1:]:
            print(f"{column:18s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(frame["axis"], frame[column])))
        frame.write_csv(CACHE / "review" / f"compare_layer2_{len(table and label.split()) and label.split()[0]}.csv")


if __name__ == "__main__":
    main()
