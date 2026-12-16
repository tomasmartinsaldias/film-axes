"""Train the 7 axis Ridge models on the Gold Standard and project the whole catalog (contracts.md §4.1).

Inputs per film (D-73, D-77, D-162): 14 anchor similarities + 7 differences on doc_text, 60 Tag Genome tags (real,
or imputed from the overview and the crew graph), metadata, and 64-d OPUS subtitle TF-IDF+SVD vectors.
Writes <out_dir>/catalog_7axes.parquet, <out_dir>/axes_report.json and <reports_dir>/axes_bias.csv.
Embeddings are cached in <data_dir>/cache/embeddings/.

Usage:
    python -m ml.offline.train_axes_ridge [--data-dir data] [--out-dir DIR] [--reports-dir DIR] [--no-subs]
"""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np
import polars as pl
from scipy.stats import spearmanr
import yaml

from contracts.schemas import AXES

ROOT = Path(__file__).resolve().parents[2]
MODEL = "BAAI/bge-large-en-v1.5"
ALPHAS = np.logspace(-3, 3, 19)
WEIGHTS = ([1, 10, 100], [0.1, 0.3, 1, 3], [0.003, 0.01, 0.03])  # anchors, genome, metadata
W4 = [0.0, 0.01, 0.05, 0.2, 1.0]  # OPUS subtitle TF-IDF+SVD64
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


def encode(name: str, texts: list[str], model, cache_dir: Path | None = None) -> np.ndarray:
    """Embeddings cached per text, so a later run only encodes the films whose text changed."""
    from compare_doc_text import CACHE, embed

    folder = (cache_dir or CACHE) / "embeddings"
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


def load_subs(data_dir: Path, catalog_tconsts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load <data_dir>/cache/subs_tfidf_svd64.npz aligned to `catalog_tconsts`."""
    subs_path = data_dir / "cache" / "subs_tfidf_svd64.npz"
    if not subs_path.exists():
        raise FileNotFoundError(
            f"missing {subs_path}; run: python -m ml.offline.build_subs_svd --data-dir {data_dir}"
        )
    with np.load(subs_path) as data:
        file_tconsts = data["tconsts"].tolist()
        vectors = data["vectors"]
        has_sub = data["has_sub"].astype(bool)
    if file_tconsts == catalog_tconsts:
        return vectors, has_sub
    pos = {t: i for i, t in enumerate(file_tconsts)}
    missing = [t for t in catalog_tconsts if t not in pos]
    if missing:
        raise ValueError(f"{subs_path} is missing {len(missing)} catalog tconsts (e.g. {missing[:3]})")
    order = [pos[t] for t in catalog_tconsts]
    return vectors[order], has_sub[order]


class Kernels:
    """One linear kernel per block, mixed with each combination of block weights.

    Block 3 (last in train_blocks/eval_blocks) is metadata, standardised with the mean and spread of the
    rows being fitted (doc 3 §3.2). Optional block 4 is OPUS subtitle TF-IDF+SVD64, standardised using
    only fit_rows that have subtitles, zeroed elsewhere, and scaled by 1/sqrt(d) for unit-trace kernel.
    """

    def __init__(self, train_blocks, eval_blocks,
                 sub_train: np.ndarray | None = None,
                 sub_eval: np.ndarray | None = None,
                 has_sub_train: np.ndarray | None = None,
                 has_sub_eval: np.ndarray | None = None):
        self.train = [b @ b.T for b in train_blocks[:-1]]
        self.cross = [e @ t.T for e, t in zip(eval_blocks[:-1], train_blocks[:-1])]
        self.train_meta, self.eval_meta = train_blocks[-1], eval_blocks[-1]
        self.has_subs = sub_train is not None
        if self.has_subs:
            assert sub_eval is not None and has_sub_train is not None and has_sub_eval is not None
            self.sub_train = np.asarray(sub_train, dtype=np.float64)
            self.sub_eval = np.asarray(sub_eval, dtype=np.float64)
            self.has_sub_train = np.asarray(has_sub_train, dtype=bool)
            self.has_sub_eval = np.asarray(has_sub_eval, dtype=bool)
            self.combos = list(product(*WEIGHTS, W4))
        else:
            self.sub_train = self.sub_eval = None
            self.has_sub_train = self.has_sub_eval = None
            self.combos = list(product(*WEIGHTS))

    def _meta_z(self, fit_rows, eval_rows) -> tuple[np.ndarray, np.ndarray]:
        fitted = self.train_meta[fit_rows]
        mean, spread = fitted.mean(0), fitted.std(0)
        spread = np.where(spread > 0, spread, 1.0)
        return (fitted - mean) / spread, (self.eval_meta[eval_rows] - mean) / spread

    def _sub_z(self, fit_rows, eval_rows) -> tuple[np.ndarray, np.ndarray]:
        s_fit = self.sub_train[fit_rows]
        s_eval = self.sub_eval[eval_rows]
        fit_mask = self.has_sub_train[fit_rows]
        eval_mask = self.has_sub_eval[eval_rows]
        d = s_fit.shape[1]
        if not fit_mask.any():
            return np.zeros_like(s_fit), np.zeros_like(s_eval)
        mean = s_fit[fit_mask].mean(0)
        spread = s_fit[fit_mask].std(0)
        spread = np.where(spread > 0, spread, 1.0)
        scale = spread * np.sqrt(d)
        z_fit = np.where(fit_mask[:, None], (s_fit - mean) / scale, 0.0)
        z_eval = np.where(eval_mask[:, None], (s_eval - mean) / scale, 0.0)
        return z_fit, z_eval

    def predict(self, combo, fit_rows, eval_rows, y) -> np.ndarray:
        """(len(eval_rows), len(ALPHAS)) kernel ridge predictions with intercept."""
        z_fit, z_eval = self._meta_z(fit_rows, eval_rows)
        k_train = sum(w * k[np.ix_(fit_rows, fit_rows)] for w, k in zip(combo, self.train))
        k_eval = sum(w * k[np.ix_(eval_rows, fit_rows)] for w, k in zip(combo, self.cross))
        k_train = k_train + combo[2] * (z_fit @ z_fit.T)
        k_eval = k_eval + combo[2] * (z_eval @ z_fit.T)
        if self.has_subs and combo[3] != 0.0:
            z_sub_fit, z_sub_eval = self._sub_z(fit_rows, eval_rows)
            k_train = k_train + combo[3] * (z_sub_fit @ z_sub_fit.T)
            k_eval = k_eval + combo[3] * (z_sub_eval @ z_sub_fit.T)
        columns, total = k_train.mean(0), k_train.mean()
        centered = k_train - columns[None, :] - columns[:, None] + total
        test = k_eval - k_eval.mean(1)[:, None] - columns[None, :] + total
        values, vectors = np.linalg.eigh(centered)
        projected = vectors.T @ (y[fit_rows] - y[fit_rows].mean())
        weights = projected[:, None] / (np.clip(values, 0, None)[:, None] + ALPHAS[None, :])
        return test @ (vectors @ weights) + y[fit_rows].mean()

    def predict_all(self, fit_rows, eval_rows, y) -> np.ndarray:
        """(len(self.combos), len(eval_rows), len(ALPHAS)) predictions; uses CUDA batch eigh if available."""
        try:
            import torch
            use_cuda = torch.cuda.is_available()
        except ImportError:
            use_cuda = False
        if not use_cuda:
            return np.array([self.predict(combo, fit_rows, eval_rows, y) for combo in self.combos])

        z_fit, z_eval = self._meta_z(fit_rows, eval_rows)
        train_blocks = [k[np.ix_(fit_rows, fit_rows)] for k in self.train] + [z_fit @ z_fit.T]
        eval_blocks = [k[np.ix_(eval_rows, fit_rows)] for k in self.cross] + [z_eval @ z_fit.T]
        if self.has_subs:
            z_sub_fit, z_sub_eval = self._sub_z(fit_rows, eval_rows)
            train_blocks.append(z_sub_fit @ z_sub_fit.T)
            eval_blocks.append(z_sub_eval @ z_sub_fit.T)

        device = torch.device("cuda")
        k_tr = torch.as_tensor(np.stack(train_blocks, axis=0), dtype=torch.float64, device=device)
        k_ev = torch.as_tensor(np.stack(eval_blocks, axis=0), dtype=torch.float64, device=device)
        w = torch.as_tensor(self.combos, dtype=torch.float64, device=device)
        y_fit = torch.as_tensor(y[fit_rows], dtype=torch.float64, device=device)
        alphas = torch.as_tensor(ALPHAS, dtype=torch.float64, device=device)

        k_train = torch.einsum("cb,bij->cij", w, k_tr)
        k_eval = torch.einsum("cb,bij->cij", w, k_ev)
        cols = k_train.mean(dim=1)  # (C, n_fit)
        total = k_train.mean(dim=(1, 2))  # (C,)
        centered = k_train - cols[:, None, :] - cols[:, :, None] + total[:, None, None]
        test = k_eval - k_eval.mean(dim=2, keepdim=True) - cols[:, None, :] + total[:, None, None]

        values, vectors = torch.linalg.eigh(centered)
        y_mean = y_fit.mean()
        projected = torch.einsum("cji,j->ci", vectors, y_fit - y_mean)
        weights = projected[:, :, None] / (values.clamp(min=0.0)[:, :, None] + alphas[None, None, :])
        dual = torch.einsum("cij,cja->cia", vectors, weights)
        preds = torch.einsum("cej,cja->cea", test, dual) + y_mean
        return preds.cpu().numpy()


def select(kernels: Kernels, rows, y, groups) -> tuple[tuple, int, np.ndarray]:
    """Block weights and alpha by director-grouped CV inside `rows`, and the out-of-fold predictions of that choice."""
    from sklearn.model_selection import GroupKFold

    out = np.zeros((len(kernels.combos), len(rows), len(ALPHAS)))
    for a, b in GroupKFold(5).split(rows, rows, groups[rows]):
        out[:, b] = kernels.predict_all(rows[a], rows[b], y)
    errors = ((out - y[rows][None, :, None]) ** 2).sum(1)
    i, j = np.unravel_index(errors.argmin(), errors.shape)
    return kernels.combos[i], int(j), out[i, :, j]


def stretch(prediction, mean, gain):
    return np.clip(mean + gain * (prediction - mean), -1, 1)


def nested_oof(kernels: Kernels, y, groups) -> np.ndarray:
    """Out-of-fold predictions, stretched with the mean and gain of each training fold only (doc 3 §3.2)."""
    from sklearn.model_selection import GroupKFold

    rows = np.arange(len(y))
    out = np.zeros(len(y))
    for train, held in GroupKFold(5).split(rows, rows, groups):
        combo, alpha, inner = select(kernels, train, y, groups)
        gain = y[train].std() / inner.std()
        out[held] = stretch(kernels.predict(combo, train, held, y)[:, alpha], y[train].mean(), gain)
    return out


def imputer_inputs(long, tconsts, avg_rating, in_gold, data_dir, model, cache_dir):
    """Catalog-wide I3 blocks (D-164, D-177): wiki style/reception orthogonal to imdb_z, fitted outside the Gold (D-39)."""
    from probe_axes_style_reception import load_wiki_sr_texts, orthogonalize_against

    texts, has_wiki_sr = load_wiki_sr_texts(data_dir / "cache" / "wiki.sqlite", tconsts)
    emb = np.zeros((len(tconsts), long.shape[1]), dtype=np.float64)
    present = np.flatnonzero(has_wiki_sr)
    if len(present):
        emb[present] = encode("cat-style-rec", [texts[i] for i in present], model, cache_dir=cache_dir)
    imdb_z = (avg_rating - avg_rating.mean()) / avg_rating.std()
    wiki_sr_perp, *_ = orthogonalize_against(emb, imdb_z, has_wiki_sr & ~in_gold, has_wiki_sr)
    return wiki_sr_perp, has_wiki_sr


def imputer_matrix(short, long, wiki_sr_perp, has_wiki_sr, sub_all, has_sub_all, graph, fit_rows):
    """I3 = [short, long, wiki_sr_perp, has_wiki_sr, subs_z, has_sub, graph]; subs_z standardized on `fit_rows` only."""
    from probe_axes_style_reception import build_imputer_matrix, standardize_masked_block

    _, subs_z = standardize_masked_block(sub_all[fit_rows], sub_all, has_sub_all[fit_rows], has_sub_all)
    return build_imputer_matrix("I3", short, long, wiki_sr_perp, has_wiki_sr, subs_z, has_sub_all, None, None, graph)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--no-subs", action="store_true", help="omit 4th OPUS subtitle block (baseline)")
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir or (data_dir / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = args.reports_dir

    offline_dir = str(Path(__file__).resolve().parent)
    if offline_dir not in sys.path:
        sys.path.insert(0, offline_dir)

    from compare_doc_text import build_texts, director_groups
    import compare_graph
    from compare_graph_methods import ROLES, adjacency, incidence
    from compare_layer2 import DROPOUT, genome_matrix, metadata
    from sentence_transformers import SentenceTransformer
    from sklearn.model_selection import GroupKFold
    from probe_axes_style_reception import fit_ridge_pool as fit  # imputer alphas of the probe (D-177)
    from train_genome_imputer import graph_features, r2

    compare_graph.ROOT = data_dir.parent
    compare_graph.CACHE = data_dir / "cache"

    catalog = pl.read_parquet(data_dir / "artifacts" / "catalog_base.parquet")
    n = catalog.height
    labels = ["tconst", *[f"ax_{a}" for a in AXES]]
    gold = pl.concat([pl.read_csv(ROOT / f"data/curated/{name}.csv").select(labels)
                      for name in ("gold_standard_250", "gold_extra_250_labels")])
    position = {t: i for i, t in enumerate(catalog["tconst"])}
    rows = np.array([position[t] for t in gold["tconst"]])
    model = SentenceTransformer(MODEL)

    cache_dir = data_dir / "cache"
    long = encode("cat-long", [without_valuation(t) for t in catalog["doc_text"].to_list()], model, cache_dir=cache_dir)
    short_texts = [build_texts(r, {"overview": r["overview"],
                                   "keywords": {"keywords": [{"name": k} for k in r["tmdb_keywords"]]}}, "")["tmdb"]
                   for r in catalog.iter_rows(named=True)]
    short = encode("cat-short", short_texts, model, cache_dir=cache_dir)

    # genome: real where it exists, imputed from text + crew graph elsewhere; the imputer never sees the gold films
    genome = genome_matrix(catalog["movie_id"].to_list(), raw_dir=data_dir / "raw")
    has = ~np.isnan(genome).any(1)
    values = np.nan_to_num(genome)
    matrices = [adjacency([incidence(catalog)[role]], True) for role in ROLES]
    graph = graph_features(matrices, values, has)
    groups_all = director_groups(catalog["director_ids"].to_list())
    in_gold = np.zeros(n, bool)
    in_gold[rows] = True
    pool = np.flatnonzero(has & ~in_gold)
    # I3 imputer (D-177); with --no-subs the subtitle columns stay empty (has_sub = 0)
    if args.no_subs:
        sub_all, has_sub_all = np.zeros((n, 64)), np.zeros(n, bool)
    else:
        sub_all, has_sub_all = load_subs(data_dir, catalog["tconst"].to_list())
    wiki_sr_perp, has_wiki_sr = imputer_inputs(
        long, catalog["tconst"].to_list(), catalog["average_rating"].to_numpy().astype(np.float64), in_gold,
        data_dir, model, cache_dir)
    imputed_pool = np.zeros((len(pool), values.shape[1]))
    for train, held in GroupKFold(5).split(pool, pool, groups_all[pool]):
        known = has.copy()
        known[pool[held]] = False
        hidden = imputer_matrix(short, long, wiki_sr_perp, has_wiki_sr, sub_all, has_sub_all,
                                graph_features(matrices, values, known), pool[train])
        imputed_pool[held] = fit(hidden[pool[train]], values[pool[train]], groups_all[pool[train]])[0].predict(
            hidden[pool[held]])
    imputation_r2 = r2(imputed_pool, values[pool], np.ones(len(pool), bool))
    x = imputer_matrix(short, long, wiki_sr_perp, has_wiki_sr, sub_all, has_sub_all, graph, pool)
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
    groups = groups_all[rows]
    everything = [layer1, used, meta]

    if args.no_subs:
        sub_all = has_sub_all = sub_rows = has_sub_rows = None
    else:
        sub_rows, has_sub_rows = sub_all[rows], has_sub_all[rows]
        print(f"subs: {int(has_sub_all.sum())}/{n} catalog films, {int(has_sub_rows.sum())}/{len(rows)} gold films",
              flush=True)

    kernels = Kernels(train_blocks, [layer1[rows], used[rows], meta[rows]],
                      sub_rows, sub_rows, has_sub_rows, has_sub_rows)
    without_own = Kernels(train_blocks, [layer1[rows], imputed[rows], meta[rows]],
                          sub_rows, sub_rows, has_sub_rows, has_sub_rows)

    axes = np.zeros((n, len(AXES)), dtype=np.float32)
    per_axis, oof = {}, {}
    for k, axis in enumerate(AXES):
        y = gold[f"ax_{axis}"].to_numpy()
        prediction = nested_oof(kernels, y, groups)
        rho = float(spearmanr(prediction, y).statistic)
        assert rho > 0, f"{axis} failed: rho {rho}"
        imputed_rho = float(spearmanr(nested_oof(without_own, y, groups), y).statistic)

        everyone = np.arange(len(y))
        combo, alpha, out = select(kernels, everyone, y, groups)
        axis_entry = {
            "rho": rho,
            "rmse": float(np.sqrt(((prediction - y) ** 2).mean())),
            "rho_imputed": imputed_rho,
            "weights": [float(w) for w in combo],
        }
        if not args.no_subs:
            axis_entry["w4"] = float(combo[3])
        per_axis[axis] = axis_entry
        oof[axis] = prediction

        # project the catalog in slices: the full cross kernel would not fit comfortably in memory
        raw = np.zeros(n)
        for start in range(0, n, 4000):
            s_slice = sub_all[start:start + 4000] if sub_all is not None else None
            h_slice = has_sub_all[start:start + 4000] if has_sub_all is not None else None
            part = Kernels(train_blocks, [b[start:start + 4000] for b in everything],
                           sub_rows, s_slice, has_sub_rows, h_slice)
            raw[start:start + 4000] = part.predict(combo, everyone, np.arange(len(part.eval_meta)), y)[:, alpha]
        axes[:, k] = stretch(raw, y.mean(), y.std() / out.std())
        print(f"{axis}: rho {rho:.3f} (without own genome {imputed_rho:.3f}) weights {combo}", flush=True)

    out_df = catalog.drop("doc_text").with_columns(
        *[pl.Series(f"ax_{a}", axes[:, k]) for k, a in enumerate(AXES)],
        polarization=pl.Series((np.linalg.norm(axes, axis=1) / np.sqrt(len(AXES))).astype(np.float32)),
        axes_source=pl.Series(np.where(has, "genome", "imputed")),
    )
    out_df.write_parquet(out_dir / "catalog_7axes.parquet")
    values_pca = np.linalg.eigvalsh(np.cov(axes.T))[::-1]
    report = {
        "per_axis": per_axis,
        "rho_mean": float(np.mean([v["rho"] for v in per_axis.values()])),
        "corr_matrix": np.corrcoef(axes.T).round(3).tolist(),
        "pca_explained_variance": (values_pca / values_pca.sum()).round(4).tolist(),
        "imputation_r2": imputation_r2,
        "imputer_variant": "I3",
        "subs_block": None if args.no_subs else "tfidf_svd64",
        "subs_coverage": 0 if args.no_subs else int(has_sub_all.sum()),
    }
    (out_dir / "axes_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # year and rating are not features (D-39); check they did not leak in through the text or the genome
    films = catalog[rows.tolist()]
    bias = []
    for name, group in (("decade", (films["year"] // 10 * 10).to_numpy()),
                        ("rating", films["average_rating"].floor().to_numpy())):
        for value in np.unique(group):
            mask = group == value
            bias.append({"by": name, "value": int(value), "films": int(mask.sum())} | {
                a: round(float((oof[a] - gold[f"ax_{a}"].to_numpy())[mask].mean()), 3) for a in AXES})
    reports_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(bias).write_csv(reports_dir / "axes_bias.csv")
    print(f"rho mean {report['rho_mean']:.3f}; wrote {out_dir / 'catalog_7axes.parquet'} ({n} films), axes_report.json")


if __name__ == "__main__":
    main()
