"""Train the 7 axis Ridge models on the Gold Standard and project the whole catalog (contracts.md §4.1).

Inputs per film (D-73, D-77): 14 anchor similarities + 7 differences on doc_text, 60 Tag Genome tags (real, or imputed
from the overview and the crew graph) and metadata. Writes data/artifacts/catalog_7axes.parquet, axes_report.json and
reports/axes_bias.csv. Embeddings are cached in data/cache/embeddings/.

Usage: python ml/offline/train_axes_ridge.py
"""

import hashlib
import json
import re
from itertools import product

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from compare_doc_text import CACHE, MODEL, ROOT, build_texts, director_groups, embed
from compare_graph_methods import ROLES, adjacency, incidence
from compare_layer2 import DROPOUT, genome_matrix, metadata
from contracts.schemas import AXES
from train_genome_imputer import fit, graph_features, r2

ALPHAS = np.logspace(-3, 3, 19)
WEIGHTS = ([1, 10, 100], [0.1, 0.3, 1, 3], [0.003, 0.01, 0.03])  # anchors, genome, metadata
CHUNK = 1000
# Tags that say how much a film is liked or awarded, not what it is like (D-75)
VALUATION = re.compile(
    r"^(oscar\b.*|potential oscar nom|imdb.*|golden palm|saturn award.*|afi.*|criterion|movielens top pick|best .*"
    r"|masterpiece|classic|cult classic|great( (acting|ending|movie|music|soundtrack|cinematography|dialogue))?"
    r"|good( (soundtrack|action|sequel|music|acting|dialogue|romantic comedies))?|very good|excellent.*|perfect"
    r"|bad|bad (plot|acting|cgi|ending|script|sequel|science)|boring!?|overrated|underrated|so bad.*|sad but good"
    r"|not as good as the first|beautiful( scenery)?|beautifully filmed|amazing .*|awesome .*|stupid.*|stupidity"
    r"|dumb.*|predictable|funniest movies|feel good movie|awful|horrible|idiotic|pointless|lame|entertaining"
    r"|(very )?interesting|original|cool|stunning|breathtaking|crappy sequel|better than .*|book was better"
    r"|exceptional acting|guilty pleasure|plot holes|unfunny|too (long|short)|suprisingly clever)$", re.IGNORECASE)


def without_valuation(doc_text: str) -> str:
    def clean(match):
        kept = [t for t in (x.strip() for x in match.group(1).split(",")) if not VALUATION.match(t)]
        return f"| Tags: {', '.join(kept)} " if kept else ""

    return re.sub(r"\| Tags: ([^|]*)", clean, doc_text)


def text_key(text: str) -> str:
    return hashlib.sha1(f"{MODEL}\n{text}".encode()).hexdigest()


def encode(name: str, texts: list[str], model) -> np.ndarray:
    """Embeddings cached per text, so a later run only encodes the films whose text changed."""
    folder = CACHE / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    store = {}
    for shard in sorted(folder.glob(f"{name}-store-*.npz")):
        with np.load(shard) as data:
            store |= dict(zip(data["keys"].tolist(), data["vectors"]))
    keys = [text_key(t) for t in texts]
    missing = list({k: t for k, t in zip(keys, texts) if k not in store}.items())
    print(f"{name}: {len(missing)} of {len(texts)} texts to encode", flush=True)
    for start in range(0, len(missing), CHUNK):
        part = missing[start:start + CHUNK]
        new_keys, vectors = [k for k, _ in part], embed([t for _, t in part], model)
        shard = folder / f"{name}-store-{hashlib.sha1(''.join(new_keys).encode()).hexdigest()[:12]}.npz"
        partial = folder / f"partial-{name}.npz"  # renamed when complete, so a cut run leaves no broken shard
        np.savez(partial, keys=np.array(new_keys), vectors=vectors)
        partial.replace(shard)
        store |= dict(zip(new_keys, vectors))
        print(f"{name} {start + len(part)}/{len(missing)}", flush=True)
    return np.vstack([store[k] for k in keys])


class Kernels:
    """One linear kernel per block, mixed with each combination of block weights.

    The last block is metadata, which is standardised with the mean and spread of the rows being fitted (doc 3 §3.2).
    """

    def __init__(self, train_blocks, eval_blocks):
        self.train = [b @ b.T for b in train_blocks[:-1]]
        self.cross = [e @ t.T for e, t in zip(eval_blocks[:-1], train_blocks[:-1])]
        self.train_meta, self.eval_meta = train_blocks[-1], eval_blocks[-1]
        self.combos = list(product(*WEIGHTS))

    def predict(self, combo, fit_rows, eval_rows, y) -> np.ndarray:
        """(len(eval_rows), len(ALPHAS)) kernel ridge predictions with intercept."""
        fitted = self.train_meta[fit_rows]
        mean, spread = fitted.mean(0), fitted.std(0)
        spread = np.where(spread > 0, spread, 1)
        z_fit, z_eval = (fitted - mean) / spread, (self.eval_meta[eval_rows] - mean) / spread
        k_train = sum(w * k[np.ix_(fit_rows, fit_rows)] for w, k in zip(combo, self.train))
        k_eval = sum(w * k[np.ix_(eval_rows, fit_rows)] for w, k in zip(combo, self.cross))
        k_train = k_train + combo[-1] * z_fit @ z_fit.T
        k_eval = k_eval + combo[-1] * z_eval @ z_fit.T
        columns, total = k_train.mean(0), k_train.mean()
        centered = k_train - columns[None, :] - columns[:, None] + total
        test = k_eval - k_eval.mean(1)[:, None] - columns[None, :] + total
        values, vectors = np.linalg.eigh(centered)
        projected = vectors.T @ (y[fit_rows] - y[fit_rows].mean())
        weights = projected[:, None] / (np.clip(values, 0, None)[:, None] + ALPHAS[None, :])
        return test @ (vectors @ weights) + y[fit_rows].mean()


def select(kernels: Kernels, rows, y, groups) -> tuple[tuple, int, np.ndarray]:
    """Block weights and alpha by director-grouped CV inside `rows`, and the out-of-fold predictions of that choice."""
    out = np.zeros((len(kernels.combos), len(rows), len(ALPHAS)))
    for a, b in GroupKFold(5).split(rows, rows, groups[rows]):
        for i, combo in enumerate(kernels.combos):
            out[i, b] = kernels.predict(combo, rows[a], rows[b], y)
    errors = ((out - y[rows][None, :, None]) ** 2).sum(1)
    i, j = np.unravel_index(errors.argmin(), errors.shape)
    return kernels.combos[i], j, out[i, :, j]


def stretch(prediction, mean, gain):
    return np.clip(mean + gain * (prediction - mean), -1, 1)


def nested_oof(kernels: Kernels, y, groups) -> np.ndarray:
    """Out-of-fold predictions, stretched with the mean and gain of each training fold only (doc 3 §3.2)."""
    rows = np.arange(len(y))
    out = np.zeros(len(y))
    for train, held in GroupKFold(5).split(rows, rows, groups):
        combo, alpha, inner = select(kernels, train, y, groups)
        gain = y[train].std() / inner.std()
        out[held] = stretch(kernels.predict(combo, train, held, y)[:, alpha], y[train].mean(), gain)
    return out


def main() -> None:
    from sentence_transformers import SentenceTransformer

    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    n = catalog.height
    labels = ["tconst", *[f"ax_{a}" for a in AXES]]
    gold = pl.concat([pl.read_csv(ROOT / f"data/curated/{name}.csv").select(labels)
                      for name in ("gold_standard_250", "gold_extra_250_labels")])
    position = {t: i for i, t in enumerate(catalog["tconst"])}
    rows = np.array([position[t] for t in gold["tconst"]])
    model = SentenceTransformer(MODEL)

    long = encode("cat-long", [without_valuation(t) for t in catalog["doc_text"].to_list()], model)
    short_texts = [build_texts(r, {"overview": r["overview"],
                                   "keywords": {"keywords": [{"name": k} for k in r["tmdb_keywords"]]}}, "")["tmdb"]
                   for r in catalog.iter_rows(named=True)]
    short = encode("cat-short", short_texts, model)

    # genome: real where it exists, imputed from text + crew graph elsewhere; the imputer never sees the gold films
    genome = genome_matrix(catalog["movie_id"].to_list())
    has = ~np.isnan(genome).any(1)
    values = np.nan_to_num(genome)
    matrices = [adjacency([incidence(catalog)[role]], True) for role in ROLES]
    graph = graph_features(matrices, values, has)
    x = np.hstack([short, graph])
    groups_all = director_groups(catalog["director_ids"].to_list())
    pool = np.array([i for i in np.flatnonzero(has) if i not in set(rows)])
    imputed_pool = np.zeros((len(pool), values.shape[1]))
    for train, held in GroupKFold(5).split(pool, pool, groups_all[pool]):
        known = has.copy()
        known[pool[held]] = False
        hidden = np.hstack([short, graph_features(matrices, values, known)])
        imputed_pool[held] = fit(hidden[pool[train]], values[pool[train]], groups_all[pool[train]])[0].predict(
            hidden[pool[held]])
    imputation_r2 = r2(imputed_pool, values[pool], np.ones(len(pool), bool))
    imputer, _ = fit(x[pool], values[pool], groups_all[pool])
    imputed = imputer.predict(x)
    print(f"imputer: {len(pool)} films, out-of-fold R2 {imputation_r2:.3f}", flush=True)

    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    poles = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    cos = long @ model.encode(poles, normalize_embeddings=True).T
    layer1 = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])
    meta = metadata(catalog, [{"budget": b} for b in catalog["budget_usd_adj"].to_list()])

    used = np.where(has[:, None], values, imputed)
    # modality dropout: some training films get the imputed genome so both regimes stay calibrated
    drop = has[rows] & (np.random.default_rng(0).random(len(rows)) < DROPOUT)
    train_genome = np.where(drop[:, None], imputed[rows], used[rows])
    train_blocks = [layer1[rows], train_genome, meta[rows]]
    kernels = Kernels(train_blocks, [layer1[rows], used[rows], meta[rows]])
    without_own = Kernels(train_blocks, [layer1[rows], imputed[rows], meta[rows]])
    groups = groups_all[rows]
    everything = [layer1, used, meta]

    axes = np.zeros((n, len(AXES)), dtype=np.float32)
    per_axis, oof = {}, {}
    for k, axis in enumerate(AXES):
        y = gold[f"ax_{axis}"].to_numpy()
        prediction = nested_oof(kernels, y, groups)
        rho = float(spearmanr(prediction, y).statistic)
        assert rho > 0, f"{axis} failed: rho {rho}"
        imputed_rho = float(spearmanr(nested_oof(without_own, y, groups), y).statistic)
        per_axis[axis] = {"rho": rho, "rmse": float(np.sqrt(((prediction - y) ** 2).mean())),
                          "rho_imputed": imputed_rho}
        oof[axis] = prediction

        everyone = np.arange(len(y))
        combo, alpha, out = select(kernels, everyone, y, groups)
        # project the catalog in slices: the full cross kernel would not fit comfortably in memory
        raw = np.zeros(n)
        for start in range(0, n, 4000):
            part = Kernels(train_blocks, [b[start:start + 4000] for b in everything])
            raw[start:start + 4000] = part.predict(combo, everyone, np.arange(len(part.eval_meta)), y)[:, alpha]
        axes[:, k] = stretch(raw, y.mean(), y.std() / out.std())
        print(f"{axis}: rho {rho:.3f} (without own genome {imputed_rho:.3f}) weights {combo}", flush=True)

    out = catalog.drop("doc_text").with_columns(
        *[pl.Series(f"ax_{a}", axes[:, k]) for k, a in enumerate(AXES)],
        polarization=pl.Series((np.linalg.norm(axes, axis=1) / np.sqrt(len(AXES))).astype(np.float32)),
        axes_source=pl.Series(np.where(has, "genome", "imputed")),
    )
    out.write_parquet(ROOT / "data/artifacts/catalog_7axes.parquet")
    values_pca = np.linalg.eigvalsh(np.cov(axes.T))[::-1]
    report = {"per_axis": per_axis, "rho_mean": float(np.mean([v["rho"] for v in per_axis.values()])),
              "corr_matrix": np.corrcoef(axes.T).round(3).tolist(),
              "pca_explained_variance": (values_pca / values_pca.sum()).round(4).tolist(),
              "imputation_r2": imputation_r2}
    (ROOT / "data/artifacts/axes_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # year and rating are not features (D-39); check they did not leak in through the text or the genome
    films = catalog[rows.tolist()]
    bias = []
    for name, group in (("decade", (films["year"] // 10 * 10).to_numpy()),
                        ("rating", films["average_rating"].floor().to_numpy())):
        for value in np.unique(group):
            mask = group == value
            bias.append({"by": name, "value": int(value), "films": int(mask.sum())} | {
                a: round(float((oof[a] - gold[f"ax_{a}"].to_numpy())[mask].mean()), 3) for a in AXES})
    (ROOT / "reports").mkdir(exist_ok=True)
    pl.DataFrame(bias).write_csv(ROOT / "reports/axes_bias.csv")
    print(f"rho mean {report['rho_mean']:.3f}; wrote catalog_7axes.parquet ({n} films), axes_report.json")


if __name__ == "__main__":
    main()
