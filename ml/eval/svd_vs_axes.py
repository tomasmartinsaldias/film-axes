"""Diagnose what collaborative SVD factors capture beyond the 7 axes and metadata (issue #63, step 4).

    python -m ml.eval.svd_vs_axes --data-dir <artifacts> --eval-dir <eval>

Computes PureSVD(64) item factors on ml_ratings_train, keeps recommendable films with movie_id, rotates the
first 20 factors via varimax, measures 5-fold CV R2 from (a) 7 axes, (b) non-axis controls and (c) both, and
characterizes dimensions with R2(c) < 0.2 by their extreme films and top correlated Genome tags / TMDB keywords.
Writes reports/svd_vs_axes.json.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from ml.engine.catalog import Catalog, load_catalog
from ml.engine.reranker_explainer import MIN_VOTES

from . import baselines
from .harness import SEED

SVD_COMPONENTS = 64
ROTATED_DIMS = 20
CV_FOLDS = 5
LOW_R2_THRESHOLD = 0.2
EXTREME_FILMS = 15
TOP_CORRELATED = 10
MIN_KEYWORD_DF = 20


def varimax(Phi: np.ndarray, gamma: float = 1.0, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Orthogonal varimax rotation of (n_samples, n_factors) loadings, oriented by max-abs loading."""
    X = np.asarray(Phi, dtype=np.float64)
    p, k = X.shape
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        Lambda = X @ R
        u, s, vh = np.linalg.svd(
            X.T @ (Lambda**3 - (gamma / p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda)))
        )
        R = u @ vh
        d = float(s.sum())
        if d_old != 0.0 and d / d_old < 1.0 + tol:
            break
    rotated = X @ R
    signs = np.sign(rotated[np.argmax(np.abs(rotated), axis=0), np.arange(k)])
    signs[signs == 0] = 1.0
    return rotated * signs


def build_controls(df_sub: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Non-axis control features: imdb_z, log1p(num_votes), year and one-hot genres."""
    imdb_z = df_sub["imdb_z"].fill_null(0.0).to_numpy().astype(np.float64)
    log_votes = np.log1p(df_sub["num_votes"].fill_null(0).to_numpy().astype(np.float64))
    year = df_sub["year"].fill_null(df_sub["year"].median() or 2000).to_numpy().astype(np.float64)
    genres_list = df_sub["genres"].to_list()
    vocab = sorted({g for row in genres_list for g in (row or [])})
    g_idx = {g: j for j, g in enumerate(vocab)}
    one_hot = np.zeros((len(genres_list), len(vocab)), dtype=np.float64)
    for i, row in enumerate(genres_list):
        for g in row or []:
            one_hot[i, g_idx[g]] = 1.0
    X_ctrl = np.column_stack([imdb_z, log_votes, year, one_hot]) if vocab else np.column_stack([imdb_z, log_votes, year])
    return X_ctrl, ["imdb_z", "log_votes", "year", *[f"genre:{g}" for g in vocab]]


def cv_oof_r2(X: np.ndarray, y: np.ndarray, n_splits: int = CV_FOLDS, seed: int = SEED) -> tuple[float, np.ndarray]:
    """Out-of-fold R2 and predictions using standardized RidgeCV across KFold splits."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    alphas = np.logspace(-2, 4, 13)
    oof = np.empty(len(y), dtype=np.float64)
    for train_idx, val_idx in kf.split(X):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        model.fit(X[train_idx], y[train_idx])
        oof[val_idx] = model.predict(X[val_idx])
    ss_res = float(np.sum((y - oof) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return r2, oof


def _load_genome_aligned(
    data_dir: Path, tconsts: list[str]
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, str]]] | None:
    """Return (sub_positions, G_matrix, [(tag_id, tag_name), ...]) aligned to `tconsts`, or None."""
    g_path = data_dir / "genome_pre2019.parquet"
    t_path = data_dir / "genome_tags.csv"
    if not (g_path.is_file() and t_path.is_file()):
        return None
    tags_df = pl.read_csv(t_path)
    tag_map = dict(zip(tags_df["tag_id"].to_list(), tags_df["tag"].to_list()))
    gdf = pl.read_parquet(g_path)
    pos_map = {t: i for i, t in enumerate(tconsts)}
    gdf = gdf.filter(pl.col("tconst").is_in(list(pos_map)))
    if not gdf.height:
        return None
    sub_pos = np.array([pos_map[t] for t in gdf["tconst"].to_list()], dtype=int)
    cols = [c for c in gdf.columns if c.startswith("g_")]
    tag_meta = [(int(c[2:]), tag_map.get(int(c[2:]), c)) for c in cols]
    G = gdf.select(cols).to_numpy().astype(np.float64)
    return sub_pos, G, tag_meta


def _build_keyword_matrix(df_sub: pl.DataFrame, min_df: int) -> tuple[sp.csr_matrix, list[str], np.ndarray]:
    """Sparse (n_films, n_keywords) 0/1 matrix for TMDB keywords with document frequency >= min_df."""
    kw_lists = df_sub["tmdb_keywords"].to_list() if "tmdb_keywords" in df_sub.columns else [[] for _ in range(df_sub.height)]
    counts = Counter(kw for row in kw_lists for kw in set(row or []))
    vocab = sorted(kw for kw, c in counts.items() if c >= min_df)
    if not vocab:
        return sp.csr_matrix((df_sub.height, 0), dtype=np.float64), [], np.empty(0, dtype=np.float64)
    k_idx = {kw: j for j, kw in enumerate(vocab)}
    rows, cols = [], []
    for i, row in enumerate(kw_lists):
        for kw in set(row or []):
            if kw in k_idx:
                rows.append(i)
                cols.append(k_idx[kw])
    K = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(df_sub.height, len(vocab)))
    df_counts = np.array([counts[kw] for kw in vocab], dtype=np.float64)
    return K, vocab, df_counts


def top_genome_correlations(
    residual: np.ndarray,
    genome_data: tuple[np.ndarray, np.ndarray, list[tuple[int, str]]] | None,
    top_n: int = TOP_CORRELATED,
) -> list[dict]:
    """Top `top_n` Genome tags by |Pearson r| against `residual`."""
    if genome_data is None:
        return []
    sub_pos, G, tag_meta = genome_data
    r = residual[sub_pos] - residual[sub_pos].mean()
    r_norm = float(np.linalg.norm(r))
    if r_norm == 0.0:
        return []
    Gc = G - G.mean(axis=0)
    g_norms = np.linalg.norm(Gc, axis=0)
    denom = g_norms * r_norm
    corrs = np.divide(Gc.T @ r, denom, out=np.zeros(G.shape[1]), where=denom > 0)
    order = np.argsort(-np.abs(corrs), kind="stable")[:top_n]
    return [{"tag_id": tag_meta[j][0], "tag": tag_meta[j][1], "r": round(float(corrs[j]), 5)} for j in order]


def top_keyword_correlations(
    residual: np.ndarray,
    K: sp.csr_matrix,
    vocab: list[str],
    df_counts: np.ndarray,
    top_n: int = TOP_CORRELATED,
) -> list[dict]:
    """Top `top_n` TMDB keywords by |Pearson r| against `residual`."""
    if not vocab:
        return []
    n = len(residual)
    r = residual - residual.mean()
    r_norm = float(np.linalg.norm(r))
    if r_norm == 0.0:
        return []
    k_norms = np.sqrt(np.maximum(0.0, df_counts - (df_counts**2) / n))
    denom = k_norms * r_norm
    dots = np.asarray(K.T @ r).ravel()
    corrs = np.divide(dots, denom, out=np.zeros(len(vocab)), where=denom > 0)
    order = np.argsort(-np.abs(corrs), kind="stable")[:top_n]
    return [{"keyword": vocab[j], "count": int(df_counts[j]), "r": round(float(corrs[j]), 5)} for j in order]


def analyze_svd_vs_axes(
    cat: Catalog,
    V_full: np.ndarray,
    data_dir: Path | None = None,
    *,
    n_rotated: int = ROTATED_DIMS,
    cv_folds: int = CV_FOLDS,
    min_keyword_df: int | None = None,
) -> dict:
    """Rotate SVD factors and explain each dimension with axes vs non-axis controls."""
    mask = (cat.df["movie_id"].is_not_null() & (cat.df["num_votes"] >= MIN_VOTES)).to_numpy()
    df_sub = cat.df.filter(pl.Series(mask))
    n_films = df_sub.height
    k_dims = min(n_rotated, V_full.shape[1])
    rotated = varimax(V_full[mask, :k_dims])

    X_axes = cat.M[mask].astype(np.float64)
    X_ctrl, ctrl_names = build_controls(df_sub)
    X_both = np.hstack([X_axes, X_ctrl])

    tconsts = df_sub["tconst"].to_list()
    titles = df_sub["title"].to_list()
    years = df_sub["year"].to_list()
    imdbs = df_sub["average_rating"].to_list()
    votes = df_sub["num_votes"].to_list()

    genome_data = _load_genome_aligned(data_dir, tconsts) if data_dir is not None else None
    kw_df = max(2, min(MIN_KEYWORD_DF, n_films // 20)) if min_keyword_df is None else min_keyword_df
    K_kw, kw_vocab, kw_counts = _build_keyword_matrix(df_sub, kw_df)

    dimensions = []
    for d in range(k_dims):
        y = rotated[:, d]
        r2_axes, _ = cv_oof_r2(X_axes, y, n_splits=cv_folds)
        r2_ctrl, _ = cv_oof_r2(X_ctrl, y, n_splits=cv_folds)
        r2_both, oof_both = cv_oof_r2(X_both, y, n_splits=cv_folds)
        entry: dict = {
            "dim": d,
            "r2_axes": round(r2_axes, 5),
            "r2_controls": round(r2_ctrl, 5),
            "r2_both": round(r2_both, 5),
            "axes_delta_r2": round(r2_both - r2_ctrl, 5),
        }
        if r2_both < LOW_R2_THRESHOLD:
            res = y - oof_both
            order = np.argsort(res, kind="stable")
            n_ext = min(EXTREME_FILMS, n_films)
            def _film(idx: int) -> dict:
                return {
                    "tconst": tconsts[idx],
                    "title": titles[idx],
                    "year": int(years[idx]),
                    "average_rating": round(float(imdbs[idx]), 2),
                    "num_votes": int(votes[idx]),
                    "loading": round(float(y[idx]), 5),
                    "residual": round(float(res[idx]), 5),
                }

            entry["low_r2_characterization"] = {
                "top_positive": [_film(int(i)) for i in order[-n_ext:][::-1]],
                "top_negative": [_film(int(i)) for i in order[:n_ext]],
                "top_genome_tags": top_genome_correlations(res, genome_data),
                "top_tmdb_keywords": top_keyword_correlations(res, K_kw, kw_vocab, kw_counts),
            }
        dimensions.append(entry)
        print(
            f"dim={d:2d} r2_axes={r2_axes:.4f} r2_ctrl={r2_ctrl:.4f} r2_both={r2_both:.4f} delta={r2_both - r2_ctrl:+.4f}",
            flush=True,
        )

    low_r2_dims = [d["dim"] for d in dimensions if d["r2_both"] < LOW_R2_THRESHOLD]
    return {
        "n_films": n_films,
        "svd_components": int(V_full.shape[1]),
        "rotated_dims": k_dims,
        "cv_folds": cv_folds,
        "low_r2_threshold": LOW_R2_THRESHOLD,
        "control_features": ctrl_names,
        "has_genome": genome_data is not None,
        "n_tmdb_keywords": len(kw_vocab),
        "low_r2_dims": low_r2_dims,
        "mean_r2_axes": round(float(np.mean([d["r2_axes"] for d in dimensions])), 5),
        "mean_r2_controls": round(float(np.mean([d["r2_controls"] for d in dimensions])), 5),
        "mean_r2_both": round(float(np.mean([d["r2_both"] for d in dimensions])), 5),
        "mean_axes_delta_r2": round(float(np.mean([d["axes_delta_r2"] for d in dimensions])), 5),
        "dimensions": dimensions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--out", type=Path, default=Path("reports/svd_vs_axes.json"))
    args = parser.parse_args()

    cat = load_catalog(args.data_dir)
    train = baselines.train_matrix(cat, args.eval_dir)
    V = baselines.item_factors(train, SVD_COMPONENTS)
    report = analyze_svd_vs_axes(cat, V, args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), "utf-8")


if __name__ == "__main__":
    main()
