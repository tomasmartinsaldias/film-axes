"""Preregistered D-164 probe for #111 (style/reception block) and #119 (Tag Genome imputer).

Read-only with respect to catalog_7axes.parquet and axes_report.json: writes only to
<reports-dir>/probe_axes_style_reception.json (plus cat-style-rec embedding shards in
<data-dir>/cache/embeddings/ for the probe subset).

Usage:
    python -m ml.offline.probe_axes_style_reception --data-dir C:\\dev\\austral\\film-axes\\data
"""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np
import polars as pl
from scipy.stats import binomtest, pearsonr, spearmanr
import yaml

from contracts.schemas import AXES

ROOT = Path(__file__).resolve().parents[2]
ALPHAS_AXIS = np.logspace(-3, 3, 19)
ALPHAS_IMPUTER = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
WEIGHTS_BASE = ([1, 10, 100], [0.1, 0.3, 1, 3], [0.003, 0.01, 0.03])
W4_SUBS = [0.0, 0.01, 0.05, 0.2, 1.0]
W5_SINGLE = [0.0, 0.05, 0.2, 1.0]
W5_B4 = [0.0, 0.1, 0.5]
W6_B4 = [0.0, 0.1, 0.5]
CUDA_BATCH_COMBOS = 180

WIKI_INCLUDE_RE = re.compile(
    r"theme|style|analysis|interpretation|cinematograph|visual|aesthetic|"
    r"critical|reception|legacy|influence|music|soundtrack|direction|editing",
    re.IGNORECASE,
)
WIKI_EXCLUDE_RE = re.compile(
    r"box office|viewership|sales|gross|home media|release|marketing|accolades|awards|nominations",
    re.IGNORECASE,
)
WIKI_ANALYTICAL_RE = re.compile(
    r"theme|style|analysis|interpretation|cinematograph|visual|aesthetic|"
    r"direction|editing|music|soundtrack",
    re.IGNORECASE,
)
WIKI_RECEPTION_RE = re.compile(r"critical|reception|legacy|influence", re.IGNORECASE)
AGGREGATOR_RE = re.compile(
    r"\bRotten Tomatoes\b|\bMetacritic\b|\bCinemaScore\b|\d+\s*%|"
    r"\d+(?:\.\d+)?\s*/\s*(?:10|5|4|100)|\baverage rating\b|\bapproval rating\b",
    re.IGNORECASE,
)

SHOWCASE_FILMS = [
    ("tt0133093", "The Matrix"),
    ("tt1375666", "Inception"),
    ("tt0482571", "The Prestige"),
    ("tt0816692", "Interstellar"),
    ("tt4772188", "Flow"),
    ("tt7282468", "Burning"),
    ("tt9243804", "The Green Knight"),
]


def clean_aggregator_mentions(text: str) -> str:
    """Drop sentences or semicolon-delimited clauses containing rating/aggregator mentions (D-39)."""
    if not text:
        return ""
    kept: list[str] = []
    for seg in re.split(r"(?<=[.!?])\s+|;\s+|\n+", text.strip()):
        seg = seg.strip()
        if seg and not AGGREGATOR_RE.search(seg):
            kept.append(seg)
    return " ".join(kept).strip()


def extract_wiki_style_rec(sections: dict[str, str], max_chars: int = 3500) -> str:
    """Select analytical/formal and reception sections from Wikipedia, excluding commercial/awards."""
    if not sections:
        return ""
    analytical: list[str] = []
    reception: list[str] = []
    for title, body in sections.items():
        if not body or not body.strip():
            continue
        if WIKI_EXCLUDE_RE.search(title):
            continue
        if not WIKI_INCLUDE_RE.search(title):
            continue
        cleaned = clean_aggregator_mentions(body)
        if not cleaned:
            continue
        if WIKI_ANALYTICAL_RE.search(title):
            analytical.append(cleaned)
        elif WIKI_RECEPTION_RE.search(title):
            reception.append(cleaned)
    combined = " ".join(analytical + reception).strip()
    if len(combined) <= max_chars:
        return combined
    return combined[:max_chars].rsplit(" ", 1)[0].strip()


def load_wiki_sr_texts(sqlite_path: Path, tconsts: list[str]) -> tuple[list[str], np.ndarray]:
    """Load and clean Wikipedia style/reception texts aligned to `tconsts`."""
    con = sqlite3.connect(str(sqlite_path))
    rows = con.execute(
        "SELECT l.tconst, a.sections_json "
        "FROM wiki_links l "
        "JOIN wiki_articles a ON l.wiki_title = a.wiki_title "
        "WHERE l.status = 'ok' AND a.status = 'ok' AND a.sections_json IS NOT NULL"
    ).fetchall()
    con.close()
    by_tconst: dict[str, str] = {}
    for tc, sj in rows:
        try:
            sections = json.loads(sj)
        except json.JSONDecodeError:
            continue
        if isinstance(sections, dict):
            txt = extract_wiki_style_rec(sections)
            if txt:
                by_tconst[tc] = txt
    texts = [by_tconst.get(tc, "") for tc in tconsts]
    has_wiki_sr = np.array([bool(t) for t in texts], dtype=bool)
    return texts, has_wiki_sr


def l2_normalize_rows(arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """L2-normalize non-zero rows; zero rows (or ~mask) remain 0."""
    out = np.zeros_like(arr, dtype=np.float64)
    if mask is None:
        mask = np.linalg.norm(arr, axis=1) > 0
    norms = np.linalg.norm(arr[mask], axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    idx = np.flatnonzero(mask)[nonzero]
    out[idx] = arr[idx] / norms[nonzero]
    return out


def orthogonalize_against(
    emb: np.ndarray,
    target: np.ndarray,
    fit_mask: np.ndarray,
    valid_mask: np.ndarray,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Project out the linear target direction fitted on `fit_mask` (D-39), then L2-renormalize."""
    from sklearn.linear_model import RidgeCV

    reg = RidgeCV(alphas=list(alphas)).fit(emb[fit_mask], target[fit_mask])
    coef = np.asarray(reg.coef_, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(coef))
    if norm == 0.0:
        raise ValueError("RidgeCV returned zero coefficient vector")
    w = coef / norm
    r_raw = float(pearsonr(emb[fit_mask] @ w, target[fit_mask]).statistic)

    proj = np.zeros_like(emb, dtype=np.float64)
    proj[valid_mask] = emb[valid_mask] - (emb[valid_mask] @ w)[:, None] * w[None, :]
    proj = l2_normalize_rows(proj, valid_mask)

    after = proj[fit_mask] @ w
    if float(np.std(after)) < 1e-12:
        r_perp = 0.0
    else:
        r_perp = float(pearsonr(after, target[fit_mask]).statistic)
    return proj, w, r_raw, r_perp


def load_rt_perp(
    data_dir: Path,
    tconsts: list[str],
    in_gold: np.ndarray,
    imdb_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load RT MiniLM aggregate embeddings (cnt >= 5) and orthogonalize against RT mean rating (D-39)."""
    from sklearn.linear_model import RidgeCV

    with np.load(data_dir / "cache" / "rt_full" / "minilm_agg.npz") as npz:
        sum_emb = npz["sum_emb"].astype(np.float64)
        cnt = npz["cnt"].astype(np.int64)
    assert len(cnt) == len(tconsts), f"RT count {len(cnt)} != catalog {len(tconsts)}"
    has_rt = cnt >= 5
    rt_emb = np.zeros_like(sum_emb, dtype=np.float64)
    rt_emb[has_rt] = sum_emb[has_rt] / cnt[has_rt, None]
    rt_emb = l2_normalize_rows(rt_emb, has_rt)

    rt_means = (
        pl.read_parquet(data_dir / "cache" / "rt_full" / "rt_matched.parquet")
        .group_by("tconst")
        .agg(pl.col("rating_5").mean().alias("rt_mean"))
    )
    mean_map = dict(zip(rt_means["tconst"].to_list(), rt_means["rt_mean"].to_list()))
    rt_mean = np.array([mean_map.get(tc, np.nan) for tc in tconsts], dtype=np.float64)

    fit_mask = (~in_gold) & has_rt & np.isfinite(rt_mean)
    rt_perp, _, r_raw_rt, r_perp_rt = orthogonalize_against(rt_emb, rt_mean, fit_mask, has_rt)

    imdb_probe = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]).fit(rt_perp[fit_mask], imdb_z[fit_mask])
    r_perp_imdb_z = float(pearsonr(imdb_probe.predict(rt_perp[fit_mask]), imdb_z[fit_mask]).statistic)
    stats = {
        "n_has_rt": int(has_rt.sum()),
        "n_fit_non_gold": int(fit_mask.sum()),
        "r_raw_rt_mean": r_raw_rt,
        "r_perp_rt_mean": r_perp_rt,
        "r_perp_imdb_z_probe": r_perp_imdb_z,
    }
    return rt_perp, has_rt, stats


def standardize_masked_block(
    arr_fit: np.ndarray,
    arr_eval: np.ndarray,
    mask_fit: np.ndarray,
    mask_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize a block using only `mask_fit` rows, scale by 1/sqrt(d), zero elsewhere."""
    d = arr_fit.shape[1]
    if not mask_fit.any():
        return np.zeros_like(arr_fit, dtype=np.float64), np.zeros_like(arr_eval, dtype=np.float64)
    mean = arr_fit[mask_fit].mean(0)
    spread = arr_fit[mask_fit].std(0)
    spread = np.where(spread > 0, spread, 1.0)
    scale = spread * np.sqrt(d)
    z_fit = np.where(mask_fit[:, None], (arr_fit - mean) / scale, 0.0)
    z_eval = np.where(mask_eval[:, None], (arr_eval - mean) / scale, 0.0)
    return z_fit, z_eval


class ProbeKernels:
    """Multi-block linear kernel ridge supporting arbitrary extra masked standardized blocks."""

    def __init__(
        self,
        dense_train: list[np.ndarray],
        dense_eval: list[np.ndarray],
        meta_train: np.ndarray,
        meta_eval: np.ndarray,
        masked_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        weight_grids: list[list[float]],
    ):
        self.train = [b @ b.T for b in dense_train]
        self.cross = [e @ t.T for e, t in zip(dense_eval, dense_train)]
        self.train_meta = np.asarray(meta_train, dtype=np.float64)
        self.eval_meta = np.asarray(meta_eval, dtype=np.float64)
        self.masked = [
            (
                np.asarray(tr, dtype=np.float64),
                np.asarray(ev, dtype=np.float64),
                np.asarray(mtr, dtype=bool),
                np.asarray(mev, dtype=bool),
            )
            for tr, ev, mtr, mev in masked_blocks
        ]
        self.combos = list(product(*weight_grids))

    def _meta_z(self, fit_rows: np.ndarray, eval_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fitted = self.train_meta[fit_rows]
        mean, spread = fitted.mean(0), fitted.std(0)
        spread = np.where(spread > 0, spread, 1.0)
        return (fitted - mean) / spread, (self.eval_meta[eval_rows] - mean) / spread

    def _build_fold_blocks(
        self, fit_rows: np.ndarray, eval_rows: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        z_fit, z_eval = self._meta_z(fit_rows, eval_rows)
        tr_blocks = [k[np.ix_(fit_rows, fit_rows)] for k in self.train] + [z_fit @ z_fit.T]
        ev_blocks = [k[np.ix_(eval_rows, fit_rows)] for k in self.cross] + [z_eval @ z_fit.T]
        for arr_tr, arr_ev, m_tr, m_ev in self.masked:
            zf, ze = standardize_masked_block(
                arr_tr[fit_rows], arr_ev[eval_rows], m_tr[fit_rows], m_ev[eval_rows]
            )
            tr_blocks.append(zf @ zf.T)
            ev_blocks.append(ze @ zf.T)
        return tr_blocks, ev_blocks

    def predict(self, combo: tuple[float, ...], fit_rows: np.ndarray, eval_rows: np.ndarray, y: np.ndarray) -> np.ndarray:
        """(len(eval_rows), len(ALPHAS_AXIS)) kernel ridge predictions with intercept."""
        tr_blocks, ev_blocks = self._build_fold_blocks(fit_rows, eval_rows)
        k_train = sum(w * b for w, b in zip(combo, tr_blocks))
        k_eval = sum(w * b for w, b in zip(combo, ev_blocks))
        columns, total = k_train.mean(0), k_train.mean()
        centered = k_train - columns[None, :] - columns[:, None] + total
        test = k_eval - k_eval.mean(1)[:, None] - columns[None, :] + total
        values, vectors = np.linalg.eigh(centered)
        y_mean = y[fit_rows].mean()
        projected = vectors.T @ (y[fit_rows] - y_mean)
        weights = projected[:, None] / (np.clip(values, 0, None)[:, None] + ALPHAS_AXIS[None, :])
        return test @ (vectors @ weights) + y_mean

    def predict_all(
        self,
        fit_rows: np.ndarray,
        eval_rows: np.ndarray,
        y: np.ndarray,
        batch_size: int = CUDA_BATCH_COMBOS,
        force_cpu: bool = False,
    ) -> np.ndarray:
        """(len(self.combos), len(eval_rows), len(ALPHAS_AXIS)) predictions; chunked for 4 GB VRAM."""
        use_cuda = False
        if not force_cpu:
            try:
                import torch
                use_cuda = torch.cuda.is_available()
            except ImportError:
                use_cuda = False
        if not use_cuda:
            return np.array([self.predict(combo, fit_rows, eval_rows, y) for combo in self.combos])

        import torch

        tr_blocks, ev_blocks = self._build_fold_blocks(fit_rows, eval_rows)
        device = torch.device("cuda")
        k_tr = torch.as_tensor(np.stack(tr_blocks, axis=0), dtype=torch.float64, device=device)
        k_ev = torch.as_tensor(np.stack(ev_blocks, axis=0), dtype=torch.float64, device=device)
        y_fit = torch.as_tensor(y[fit_rows], dtype=torch.float64, device=device)
        y_mean = y_fit.mean()
        alphas = torch.as_tensor(ALPHAS_AXIS, dtype=torch.float64, device=device)
        w_all = torch.as_tensor(self.combos, dtype=torch.float64, device=device)

        chunks: list[np.ndarray] = []
        for start in range(0, len(self.combos), batch_size):
            w = w_all[start:start + batch_size]
            k_train = torch.einsum("cb,bij->cij", w, k_tr)
            k_eval = torch.einsum("cb,bij->cij", w, k_ev)
            cols = k_train.mean(dim=1)
            total = k_train.mean(dim=(1, 2))
            centered = k_train - cols[:, None, :] - cols[:, :, None] + total[:, None, None]
            test = k_eval - k_eval.mean(dim=2, keepdim=True) - cols[:, None, :] + total[:, None, None]

            values, vectors = torch.linalg.eigh(centered)
            projected = torch.einsum("cji,j->ci", vectors, y_fit - y_mean)
            weights = projected[:, :, None] / (values.clamp(min=0.0)[:, :, None] + alphas[None, None, :])
            dual = torch.einsum("cij,cja->cia", vectors, weights)
            preds = torch.einsum("cej,cja->cea", test, dual) + y_mean
            chunks.append(preds.cpu().numpy())
        return np.concatenate(chunks, axis=0)


def select_combo(kernels: ProbeKernels, rows: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[tuple, int, np.ndarray]:
    from sklearn.model_selection import GroupKFold

    out = np.zeros((len(kernels.combos), len(rows), len(ALPHAS_AXIS)))
    for a, b in GroupKFold(5).split(rows, rows, groups[rows]):
        out[:, b] = kernels.predict_all(rows[a], rows[b], y)
    errors = ((out - y[rows][None, :, None]) ** 2).sum(1)
    i, j = np.unravel_index(errors.argmin(), errors.shape)
    return kernels.combos[i], int(j), out[i, :, j]


def stretch(prediction: np.ndarray, mean: float, gain: float) -> np.ndarray:
    return np.clip(mean + gain * (prediction - mean), -1.0, 1.0)


def nested_oof(kernels: ProbeKernels, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    from sklearn.model_selection import GroupKFold

    rows = np.arange(len(y))
    out = np.zeros(len(y))
    for train, held in GroupKFold(5).split(rows, rows, groups):
        combo, alpha, inner = select_combo(kernels, train, y, groups)
        gain = y[train].std() / inner.std()
        out[held] = stretch(kernels.predict(combo, train, held, y)[:, alpha], y[train].mean(), gain)
    return out


def fit_ridge_pool(x: np.ndarray, y: np.ndarray, groups: np.ndarray):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    inner, held = next(GroupKFold(5).split(x, y, groups))
    alpha = min(
        ALPHAS_IMPUTER,
        key=lambda a: ((Ridge(alpha=a).fit(x[inner], y[inner]).predict(x[held]) - y[held]) ** 2).sum(),
    )
    return Ridge(alpha=alpha).fit(x, y), float(alpha)


def r2_score_multi(pred: np.ndarray, truth: np.ndarray) -> float:
    residual = ((pred - truth) ** 2).sum(0)
    total = ((truth - truth.mean(0)) ** 2).sum(0)
    return float((1.0 - residual / total).mean())


def load_full_genome_for_pool(movie_ids: list[int], raw_dir: Path) -> np.ndarray:
    """Load all 1,128 Tag Genome scores for `movie_ids` (assumed all present in genome)."""
    ml_dir = raw_dir / "ml-25m"
    tags = pl.read_csv(ml_dir / "genome-tags.csv").sort("tagId")
    tag_ids = tags["tagId"].to_list()
    col_map = {tid: j for j, tid in enumerate(tag_ids)}
    row_map = {mid: i for i, mid in enumerate(movie_ids)}
    out = np.zeros((len(movie_ids), len(tag_ids)), dtype=np.float32)
    scores = (
        pl.scan_csv(ml_dir / "genome-scores.csv")
        .filter(pl.col("movieId").is_in(list(row_map)))
        .collect()
    )
    m_arr = scores["movieId"].to_numpy()
    t_arr = scores["tagId"].to_numpy()
    r_arr = scores["relevance"].to_numpy()
    for mid, tid, rel in zip(m_arr, t_arr, r_arr):
        out[row_map[int(mid)], col_map[int(tid)]] = rel
    return out


def build_imputer_matrix(
    variant: str,
    short: np.ndarray,
    long: np.ndarray,
    wiki_sr_perp: np.ndarray,
    has_wiki_sr: np.ndarray,
    subs_z: np.ndarray,
    has_sub: np.ndarray,
    rt_perp: np.ndarray,
    has_rt: np.ndarray,
    graph: np.ndarray,
) -> np.ndarray:
    if variant == "I0":
        return np.hstack([short, graph])
    if variant == "I1":
        return np.hstack([short, long, graph])
    if variant == "I2":
        return np.hstack([short, long, wiki_sr_perp, has_wiki_sr[:, None].astype(np.float64), graph])
    if variant == "I3":
        return np.hstack([
            short, long, wiki_sr_perp, has_wiki_sr[:, None].astype(np.float64),
            subs_z, has_sub[:, None].astype(np.float64), graph,
        ])
    if variant in ("I4", "I4_drop"):
        return np.hstack([
            short, long, wiki_sr_perp, has_wiki_sr[:, None].astype(np.float64),
            subs_z, has_sub[:, None].astype(np.float64),
            rt_perp, has_rt[:, None].astype(np.float64), graph,
        ])
    raise ValueError(f"Unknown imputer variant: {variant}")


def benchmark_imputers(
    pool: np.ndarray,
    groups_all: np.ndarray,
    has: np.ndarray,
    values: np.ndarray,
    matrices: list,
    graph_full: np.ndarray,
    short: np.ndarray,
    long: np.ndarray,
    wiki_sr_perp: np.ndarray,
    has_wiki_sr: np.ndarray,
    sub_all: np.ndarray,
    has_sub_all: np.ndarray,
    rt_perp: np.ndarray,
    has_rt: np.ndarray,
    catalog: pl.DataFrame,
    raw_dir: Path,
) -> tuple[dict, str, np.ndarray]:
    """Run GroupKFold(5) imputer benchmark on `pool` (zero Gold peeking)."""
    from sklearn.model_selection import GroupKFold
    from train_genome_imputer import graph_features

    folds = list(GroupKFold(5).split(pool, pool, groups_all[pool]))
    variants = ["I0", "I1", "I2", "I3", "I4", "I4_drop"]
    oof_preds: dict[str, dict[str, np.ndarray]] = {}
    alphas_used: dict[str, list[float]] = {v: [] for v in variants}

    for v in variants:
        if v in ("I4", "I4_drop"):
            oof_preds[v] = {
                "with_rt": np.zeros((len(pool), values.shape[1]), dtype=np.float64),
                "no_rt": np.zeros((len(pool), values.shape[1]), dtype=np.float64),
            }
        else:
            oof_preds[v] = {"no_rt": np.zeros((len(pool), values.shape[1]), dtype=np.float64)}

    rng_drop = np.random.default_rng(42)
    zero_rt = np.zeros_like(rt_perp)
    false_rt = np.zeros_like(has_rt, dtype=bool)

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        tr_rows, te_rows = pool[tr_idx], pool[te_idx]
        known = has.copy()
        known[te_rows] = False
        graph_fold = graph_features(matrices, values, known)

        subs_z_tr, subs_z_te = standardize_masked_block(
            sub_all[tr_rows], sub_all[te_rows], has_sub_all[tr_rows], has_sub_all[te_rows]
        )
        subs_z_fold = np.zeros_like(sub_all, dtype=np.float64)
        subs_z_fold[tr_rows] = subs_z_tr
        subs_z_fold[te_rows] = subs_z_te

        drop_mask = rng_drop.random(len(tr_rows)) < 0.5
        rt_tr_drop = np.where(drop_mask[:, None], 0.0, rt_perp[tr_rows])
        has_rt_tr_drop = np.where(drop_mask, False, has_rt[tr_rows])

        for v in variants:
            if v == "I4_drop":
                x_tr = np.hstack([
                    short[tr_rows], long[tr_rows], wiki_sr_perp[tr_rows],
                    has_wiki_sr[tr_rows, None].astype(np.float64),
                    subs_z_fold[tr_rows], has_sub_all[tr_rows, None].astype(np.float64),
                    rt_tr_drop, has_rt_tr_drop[:, None].astype(np.float64), graph_fold[tr_rows],
                ])
            else:
                x_tr = build_imputer_matrix(
                    v, short[tr_rows], long[tr_rows], wiki_sr_perp[tr_rows], has_wiki_sr[tr_rows],
                    subs_z_fold[tr_rows], has_sub_all[tr_rows], rt_perp[tr_rows], has_rt[tr_rows],
                    graph_fold[tr_rows],
                )
            model, alpha = fit_ridge_pool(x_tr, values[tr_rows], groups_all[tr_rows])
            alphas_used[v].append(alpha)

            if v in ("I4", "I4_drop"):
                x_te_rt = build_imputer_matrix(
                    v, short[te_rows], long[te_rows], wiki_sr_perp[te_rows], has_wiki_sr[te_rows],
                    subs_z_fold[te_rows], has_sub_all[te_rows], rt_perp[te_rows], has_rt[te_rows],
                    graph_fold[te_rows],
                )
                x_te_nort = build_imputer_matrix(
                    v, short[te_rows], long[te_rows], wiki_sr_perp[te_rows], has_wiki_sr[te_rows],
                    subs_z_fold[te_rows], has_sub_all[te_rows], zero_rt[te_rows], false_rt[te_rows],
                    graph_fold[te_rows],
                )
                oof_preds[v]["with_rt"][te_idx] = model.predict(x_te_rt)
                oof_preds[v]["no_rt"][te_idx] = model.predict(x_te_nort)
            else:
                x_te = build_imputer_matrix(
                    v, short[te_rows], long[te_rows], wiki_sr_perp[te_rows], has_wiki_sr[te_rows],
                    subs_z_fold[te_rows], has_sub_all[te_rows], rt_perp[te_rows], has_rt[te_rows],
                    graph_fold[te_rows],
                )
                oof_preds[v]["no_rt"][te_idx] = model.predict(x_te)

    results: dict[str, dict] = {}
    truth_pool = values[pool]
    for v in variants:
        entry: dict[str, object] = {
            "r2_no_rt": r2_score_multi(oof_preds[v]["no_rt"], truth_pool),
            "alphas": alphas_used[v],
        }
        if "with_rt" in oof_preds[v]:
            entry["r2_with_rt"] = r2_score_multi(oof_preds[v]["with_rt"], truth_pool)
        results[v] = entry
        msg = f"imputer {v:7s}: OOF R2 (no_rt)={entry['r2_no_rt']:.4f}"
        if "r2_with_rt" in entry:
            msg += f", (with_rt)={entry['r2_with_rt']:.4f}"
        print(msg, flush=True)

    best_imputer = max(variants, key=lambda v: float(results[v]["r2_no_rt"]))
    print(f"Selected preregistered I*: {best_imputer}", flush=True)

    # Extra diagnostic for #119: 1,128 full Tag Genome tags on pool
    print("Computing 1,128-tag Genome diagnostic on pool...", flush=True)
    pool_mids = [int(catalog["movie_id"][int(i)]) for i in pool]
    full_genome_pool = load_full_genome_for_pool(pool_mids, raw_dir)

    def mean_pearson_1128(variant_name: str, use_rt_test: bool = False) -> float:
        oof_1128 = np.zeros_like(full_genome_pool, dtype=np.float32)
        rng_d = np.random.default_rng(42)
        for tr_idx, te_idx in folds:
            tr_rows, te_rows = pool[tr_idx], pool[te_idx]
            known = has.copy()
            known[te_rows] = False
            graph_fold = graph_features(matrices, values, known)
            subs_z_tr, subs_z_te = standardize_masked_block(
                sub_all[tr_rows], sub_all[te_rows], has_sub_all[tr_rows], has_sub_all[te_rows]
            )
            subs_z_fold = np.zeros_like(sub_all, dtype=np.float64)
            subs_z_fold[tr_rows] = subs_z_tr
            subs_z_fold[te_rows] = subs_z_te
            drop_mask = rng_d.random(len(tr_rows)) < 0.5
            if variant_name == "I4_drop":
                x_tr = np.hstack([
                    short[tr_rows], long[tr_rows], wiki_sr_perp[tr_rows],
                    has_wiki_sr[tr_rows, None].astype(np.float64),
                    subs_z_fold[tr_rows], has_sub_all[tr_rows, None].astype(np.float64),
                    np.where(drop_mask[:, None], 0.0, rt_perp[tr_rows]),
                    np.where(drop_mask, False, has_rt[tr_rows])[:, None].astype(np.float64),
                    graph_fold[tr_rows],
                ])
            else:
                x_tr = build_imputer_matrix(
                    variant_name, short[tr_rows], long[tr_rows], wiki_sr_perp[tr_rows], has_wiki_sr[tr_rows],
                    subs_z_fold[tr_rows], has_sub_all[tr_rows], rt_perp[tr_rows], has_rt[tr_rows],
                    graph_fold[tr_rows],
                )
            x_te = build_imputer_matrix(
                variant_name, short[te_rows], long[te_rows], wiki_sr_perp[te_rows], has_wiki_sr[te_rows],
                subs_z_fold[te_rows], has_sub_all[te_rows],
                rt_perp[te_rows] if use_rt_test else zero_rt[te_rows],
                has_rt[te_rows] if use_rt_test else false_rt[te_rows],
                graph_fold[te_rows],
            )
            model, _ = fit_ridge_pool(x_tr, full_genome_pool[tr_idx], groups_all[tr_rows])
            oof_1128[te_idx] = model.predict(x_te)
        rs = []
        for j in range(full_genome_pool.shape[1]):
            t_col, p_col = full_genome_pool[:, j], oof_1128[:, j]
            if np.std(t_col) > 1e-12 and np.std(p_col) > 1e-12:
                rs.append(float(pearsonr(p_col, t_col).statistic))
        return float(np.mean(rs))

    diag_1128 = {
        "I0_mean_r": mean_pearson_1128("I0", use_rt_test=False),
        f"{best_imputer}_no_rt_mean_r": mean_pearson_1128(best_imputer, use_rt_test=False),
        "I4_drop_with_rt_mean_r": mean_pearson_1128("I4_drop", use_rt_test=True),
    }
    print(f"1128-tag diagnostic: {diag_1128}", flush=True)

    # Fit final I* on all pool (zero Gold) to produce imputed_star for all films
    subs_z_pool, subs_z_all = standardize_masked_block(
        sub_all[pool], sub_all, has_sub_all[pool], has_sub_all
    )
    if best_imputer == "I4_drop":
        drop_full = np.random.default_rng(42).random(len(pool)) < 0.5
        x_pool = np.hstack([
            short[pool], long[pool], wiki_sr_perp[pool],
            has_wiki_sr[pool, None].astype(np.float64),
            subs_z_pool, has_sub_all[pool, None].astype(np.float64),
            np.where(drop_full[:, None], 0.0, rt_perp[pool]),
            np.where(drop_full, False, has_rt[pool])[:, None].astype(np.float64),
            graph_full[pool],
        ])
    else:
        x_pool = build_imputer_matrix(
            best_imputer, short[pool], long[pool], wiki_sr_perp[pool], has_wiki_sr[pool],
            subs_z_pool, has_sub_all[pool], rt_perp[pool], has_rt[pool], graph_full[pool],
        )
    final_star, final_alpha = fit_ridge_pool(x_pool, values[pool], groups_all[pool])
    x_all = build_imputer_matrix(
        best_imputer, short, long, wiki_sr_perp, has_wiki_sr,
        subs_z_all, has_sub_all, rt_perp, has_rt, graph_full,
    )
    imputed_star = final_star.predict(x_all)
    return {"variants": results, "best": best_imputer, "final_alpha": final_alpha, "diag_1128": diag_1128}, best_imputer, imputed_star


def paired_bootstrap_delta(
    pred_cand: np.ndarray,
    pred_base: np.ndarray,
    y: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap of Spearman rho difference (cand - base) across 500 Gold films."""
    rng = np.random.default_rng(seed)
    n = len(y)
    rho_cand = float(spearmanr(pred_cand, y).statistic)
    rho_base = float(spearmanr(pred_base, y).statistic)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[b] = spearmanr(pred_cand[idx], y[idx]).statistic - spearmanr(pred_base[idx], y[idx]).statistic
    return {
        "rho_cand": rho_cand,
        "rho_base": rho_base,
        "delta": rho_cand - rho_base,
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "_deltas": deltas,
    }


def evaluate_pairs(
    pred_matrix: np.ndarray,
    tconst_to_pos: dict[str, int],
    pairs: pl.DataFrame,
) -> np.ndarray:
    """Boolean array of pair accuracy on 175 human-decided pairs."""
    axis_idx = {a: k for k, a in enumerate(AXES)}
    correct = np.zeros(pairs.height, dtype=bool)
    for i, row in enumerate(pairs.iter_rows(named=True)):
        k = axis_idx[row["axis"]]
        va = pred_matrix[tconst_to_pos[row["tconst_a"]], k]
        vb = pred_matrix[tconst_to_pos[row["tconst_b"]], k]
        pred = "a" if va > vb else "b"
        correct[i] = pred == row["answer_1"]
    return correct


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    data_dir = args.data_dir
    reports_dir = args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    offline_dir = str(Path(__file__).resolve().parent)
    if offline_dir not in sys.path:
        sys.path.insert(0, offline_dir)

    from compare_doc_text import build_texts, director_groups
    import compare_graph
    from compare_graph_methods import ROLES, adjacency, incidence
    from compare_layer2 import DROPOUT, genome_matrix, metadata
    from sentence_transformers import SentenceTransformer
    from sklearn.model_selection import GroupKFold
    from train_axes_ridge import encode, load_subs, without_valuation
    from train_genome_imputer import fit, graph_features

    compare_graph.ROOT = data_dir.parent
    compare_graph.CACHE = data_dir / "cache"

    catalog = pl.read_parquet(data_dir / "artifacts" / "catalog_base.parquet")
    n = catalog.height
    tconsts = catalog["tconst"].to_list()
    position = {t: i for i, t in enumerate(tconsts)}

    labels = ["tconst", *[f"ax_{a}" for a in AXES]]
    gold = pl.concat([
        pl.read_csv(ROOT / f"data/curated/{name}.csv").select(labels)
        for name in ("gold_standard_250", "gold_extra_250_labels")
    ])
    rows = np.array([position[t] for t in gold["tconst"]], dtype=np.int64)
    in_gold = np.zeros(n, dtype=bool)
    in_gold[rows] = True

    pairs_all = pl.read_csv(ROOT / "data/curated/gold_pairs_210.csv")
    pairs_175 = pairs_all.filter(pl.col("answer_1").is_in(["a", "b"]))
    pair_positions = {position[t] for t in (pairs_all["tconst_a"].to_list() + pairs_all["tconst_b"].to_list())}
    showcase_positions = {position[tc] for tc, _ in SHOWCASE_FILMS}
    assert len(set(rows.tolist()) & pair_positions) == 0, "Overlap between 500 Gold and pairs!"

    model = SentenceTransformer("BAAI/bge-large-en-v1.5")
    cache_dir = data_dir / "cache"
    long = encode("cat-long", [without_valuation(t) for t in catalog["doc_text"].to_list()], model, cache_dir=cache_dir)
    short_texts = [
        build_texts(
            r,
            {"overview": r["overview"], "keywords": {"keywords": [{"name": k} for k in r["tmdb_keywords"]]}},
            "",
        )["tmdb"]
        for r in catalog.iter_rows(named=True)
    ]
    short = encode("cat-short", short_texts, model, cache_dir=cache_dir)

    genome = genome_matrix(catalog["movie_id"].to_list(), raw_dir=data_dir / "raw")
    has = ~np.isnan(genome).any(1)
    values = np.nan_to_num(genome)
    matrices = [adjacency([incidence(catalog)[role]], True) for role in ROLES]
    graph = graph_features(matrices, values, has)
    groups_all = director_groups(catalog["director_ids"].to_list())
    pool = np.array([i for i in np.flatnonzero(has) if i not in set(rows.tolist())], dtype=np.int64)

    sub_all, has_sub_all = load_subs(data_dir, tconsts)

    # (A) Wikipedia Style/Themes/Reception (D-39 safe) on needed subset
    needed_set = set(pool.tolist()) | set(rows.tolist()) | pair_positions | showcase_positions
    wiki_texts, has_wiki_sr = load_wiki_sr_texts(data_dir / "cache" / "wiki.sqlite", tconsts)
    needed_nonempty = [i for i in sorted(needed_set) if has_wiki_sr[i]]
    print(f"wiki_sr needed nonempty: {len(needed_nonempty)} / {len(needed_set)}", flush=True)
    wiki_sr_emb = np.zeros((n, long.shape[1]), dtype=np.float64)
    if needed_nonempty:
        encoded_sr = encode("cat-style-rec", [wiki_texts[i] for i in needed_nonempty], model, cache_dir=cache_dir)
        wiki_sr_emb[needed_nonempty] = encoded_sr

    avg_rating = catalog["average_rating"].to_numpy().astype(np.float64)
    imdb_z = (avg_rating - avg_rating.mean()) / avg_rating.std()
    needed_mask = np.zeros(n, dtype=bool)
    needed_mask[list(needed_set)] = True
    wiki_fit_mask = needed_mask & (~in_gold) & has_wiki_sr
    wiki_sr_perp, _, r_raw_wiki, r_perp_wiki = orthogonalize_against(
        wiki_sr_emb, imdb_z, wiki_fit_mask, needed_mask & has_wiki_sr
    )
    wiki_stats = {
        "n_needed": len(needed_set),
        "n_needed_has_wiki_sr": int((needed_mask & has_wiki_sr).sum()),
        "n_gold_has_wiki_sr": int((in_gold & has_wiki_sr).sum()),
        "n_fit_non_gold": int(wiki_fit_mask.sum()),
        "r_raw_imdb_z": r_raw_wiki,
        "r_perp_imdb_z": r_perp_wiki,
    }
    print(f"wiki_sr_perp D-39: {wiki_stats}", flush=True)

    # (B) RT MiniLM aggregate (D-39 safe)
    rt_perp, has_rt, rt_stats = load_rt_perp(data_dir, tconsts, in_gold, imdb_z)
    print(f"rt_perp D-39: {rt_stats}", flush=True)

    # Part 1: Imputer Benchmark
    imputer_report, best_imputer, imputed_star = benchmark_imputers(
        pool, groups_all, has, values, matrices, graph, short, long,
        wiki_sr_perp, has_wiki_sr, sub_all, has_sub_all, rt_perp, has_rt, catalog, data_dir / "raw",
    )

    # Baseline I0 imputer (exact train_axes_ridge.py)
    x_i0 = np.hstack([short, graph])
    imputer_i0, _ = fit(x_i0[pool], values[pool], groups_all[pool])
    imputed_i0 = imputer_i0.predict(x_i0)

    # Layer 1 + meta
    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    poles = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    cos = long @ model.encode(poles, normalize_embeddings=True).T
    layer1 = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])
    meta = metadata(catalog, [{"budget": b} for b in catalog["budget_usd_adj"].to_list()])

    drop_gold = has[rows] & (np.random.default_rng(0).random(len(rows)) < DROPOUT)
    groups_gold = groups_all[rows]

    def make_kernels(imp_arr: np.ndarray, variant: str):
        used = np.where(has[:, None], values, imp_arr)
        train_genome = np.where(drop_gold[:, None], imp_arr[rows], used[rows])
        dense_tr = [layer1[rows], train_genome]
        dense_ev_real = [layer1[rows], used[rows]]
        dense_ev_imp = [layer1[rows], imp_arr[rows]]

        masked = [(sub_all[rows], sub_all[rows], has_sub_all[rows], has_sub_all[rows])]
        grids = [*WEIGHTS_BASE, W4_SUBS]
        if variant == "B2":
            masked.append((wiki_sr_perp[rows], wiki_sr_perp[rows], has_wiki_sr[rows], has_wiki_sr[rows]))
            grids.append(W5_SINGLE)
        elif variant == "B3":
            masked.append((rt_perp[rows], rt_perp[rows], has_rt[rows], has_rt[rows]))
            grids.append(W5_SINGLE)
        elif variant == "B4":
            masked.append((wiki_sr_perp[rows], wiki_sr_perp[rows], has_wiki_sr[rows], has_wiki_sr[rows]))
            masked.append((rt_perp[rows], rt_perp[rows], has_rt[rows], has_rt[rows]))
            grids.extend([W5_B4, W6_B4])

        k_real = ProbeKernels(dense_tr, dense_ev_real, meta[rows], meta[rows], masked, grids)
        k_imp = ProbeKernels(dense_tr, dense_ev_imp, meta[rows], meta[rows], masked, grids)
        return k_real, k_imp

    # Part 2: 7-Axis Nested GroupKFold(5) Benchmark
    axis_variants = ["B0", "B1", "B2", "B3", "B4"]
    oof_real_all: dict[str, np.ndarray] = {}
    oof_imp_all: dict[str, np.ndarray] = {}
    axes_report: dict[str, dict] = {}

    for bv in axis_variants:
        imp_arr = imputed_i0 if bv == "B0" else imputed_star
        k_real, k_imp = make_kernels(imp_arr, bv)
        oof_r = np.zeros((len(rows), len(AXES)), dtype=np.float64)
        oof_i = np.zeros((len(rows), len(AXES)), dtype=np.float64)
        per_axis = {}
        for k, axis in enumerate(AXES):
            y = gold[f"ax_{axis}"].to_numpy()
            pred_r = nested_oof(k_real, y, groups_gold)
            pred_i = nested_oof(k_imp, y, groups_gold)
            oof_r[:, k] = pred_r
            oof_i[:, k] = pred_i
            per_axis[axis] = {
                "rho": float(spearmanr(pred_r, y).statistic),
                "rho_imputed": float(spearmanr(pred_i, y).statistic),
            }
        oof_real_all[bv] = oof_r
        oof_imp_all[bv] = oof_i
        rho_mean = float(np.mean([v["rho"] for v in per_axis.values()]))
        rho_imp_mean = float(np.mean([v["rho_imputed"] for v in per_axis.values()]))
        axes_report[bv] = {
            "per_axis": per_axis,
            "rho_mean": rho_mean,
            "rho_imputed_mean": rho_imp_mean,
        }
        print(f"{bv}: rho_mean={rho_mean:.4f}, rho_imputed_mean={rho_imp_mean:.4f}", flush=True)

    # Paired bootstrap vs B0 (10,000 replicates, seed=42)
    y_gold = np.column_stack([gold[f"ax_{a}"].to_numpy() for a in AXES])
    bootstrap_report: dict[str, dict] = {}
    for bv in ["B1", "B2", "B3", "B4"]:
        per_ax_boot = {}
        deltas_r_mean = np.zeros(10000, dtype=np.float64)
        deltas_i_mean = np.zeros(10000, dtype=np.float64)
        for k, axis in enumerate(AXES):
            br = paired_bootstrap_delta(oof_real_all[bv][:, k], oof_real_all["B0"][:, k], y_gold[:, k])
            bi = paired_bootstrap_delta(oof_imp_all[bv][:, k], oof_imp_all["B0"][:, k], y_gold[:, k])
            deltas_r_mean += br.pop("_deltas") / len(AXES)
            deltas_i_mean += bi.pop("_deltas") / len(AXES)
            per_ax_boot[axis] = {"rho": br, "rho_imputed": bi}
        delta_r_mean = float(axes_report[bv]["rho_mean"] - axes_report["B0"]["rho_mean"])
        delta_i_mean = float(axes_report[bv]["rho_imputed_mean"] - axes_report["B0"]["rho_imputed_mean"])
        ci_r_low, ci_r_high = float(np.percentile(deltas_r_mean, 2.5)), float(np.percentile(deltas_r_mean, 97.5))
        ci_i_low, ci_i_high = float(np.percentile(deltas_i_mean, 2.5)), float(np.percentile(deltas_i_mean, 97.5))
        passes_gate = (ci_i_low > 0.0) and (delta_r_mean >= -0.003)
        bootstrap_report[bv] = {
            "delta_rho_mean": delta_r_mean,
            "delta_rho_mean_ci95": [ci_r_low, ci_r_high],
            "delta_rho_imputed_mean": delta_i_mean,
            "delta_rho_imputed_mean_ci95": [ci_i_low, ci_i_high],
            "passes_d164_gate": passes_gate,
            "per_axis": per_ax_boot,
        }
        print(
            f"{bv} vs B0: d_rho_imp={delta_i_mean:+.4f} [{ci_i_low:+.4f}, {ci_i_high:+.4f}], "
            f"d_rho={delta_r_mean:+.4f} [{ci_r_low:+.4f}, {ci_r_high:+.4f}], gate={passes_gate}",
            flush=True,
        )

    # Tie-breaker & best candidate B*
    passing = [bv for bv in ["B1", "B2", "B3", "B4"] if bootstrap_report[bv]["passes_d164_gate"]]
    if passing:
        best_rho_imp = max(axes_report[bv]["rho_imputed_mean"] for bv in passing)
        b_star = next(bv for bv in ["B1", "B2", "B3", "B4"] if bv in passing and axes_report[bv]["rho_imputed_mean"] >= best_rho_imp - 0.003)
        verdict = "PROMOTE"
    else:
        b_star = max(["B1", "B2", "B3", "B4"], key=lambda bv: axes_report[bv]["rho_imputed_mean"])
        verdict = "REJECT"
    print(f"D-164 verdict: {verdict}, B*={b_star}", flush=True)

    # Check B: Missing modality subgroups on Gold
    subgroups = {
        "gold_no_genome": ~has[rows],
        "no_wiki_sr": ~has_wiki_sr[rows],
        "no_rt": ~has_rt[rows],
    }
    check_b: dict[str, dict] = {}
    for sg_name, sg_mask in subgroups.items():
        check_b[sg_name] = {"n": int(sg_mask.sum())}
        for label, bv in [("B0", "B0"), ("B_star", b_star)]:
            p_imp = oof_imp_all[bv][sg_mask]
            y_sg = y_gold[sg_mask]
            rhos = [float(spearmanr(p_imp[:, k], y_sg[:, k]).statistic) for k in range(len(AXES))]
            check_b[sg_name][label] = {
                "pred_imp_mean": float(p_imp.mean()),
                "pred_imp_std": float(p_imp.std()),
                "rho_imputed_mean": float(np.mean(rhos)),
                "rho_imputed_per_axis": {a: rhos[k] for k, a in enumerate(AXES)},
            }

    # Check C: D-39 rating and decade leakage
    films_gold = catalog[rows.tolist()]
    rating_vals = films_gold["average_rating"].to_numpy().astype(np.float64)
    year_vals = films_gold["year"].to_numpy().astype(np.float64)
    rating_buckets = np.floor(rating_vals).astype(int)
    decade_buckets = (films_gold["year"].to_numpy() // 10 * 10).astype(int)

    check_c: dict[str, dict] = {}
    for label, bv in [("B0", "B0"), ("B_star", b_star)]:
        res = oof_real_all[bv] - y_gold
        r_rating = {a: float(pearsonr(res[:, k], rating_vals).statistic) for k, a in enumerate(AXES)}
        r_year = {a: float(pearsonr(res[:, k], year_vals).statistic) for k, a in enumerate(AXES)}
        max_bias_rating = max(
            abs(float(res[rating_buckets == b, k].mean()))
            for b in np.unique(rating_buckets)
            for k in range(len(AXES))
        )
        max_bias_decade = max(
            abs(float(res[decade_buckets == d, k].mean()))
            for d in np.unique(decade_buckets)
            for k in range(len(AXES))
        )
        check_c[label] = {
            "resid_corr_rating": r_rating,
            "resid_corr_year": r_year,
            "max_abs_bias_rating_bucket": max_bias_rating,
            "max_abs_bias_decade_bucket": max_bias_decade,
        }

    # Check D: 175 human pairs + 7 showcase films (train on all 500 Gold, predict only eval_indices)
    eval_indices = np.array(sorted(pair_positions | showcase_positions), dtype=np.int64)
    eval_pos_map = {tconsts[idx]: i for i, idx in enumerate(eval_indices)}

    def predict_eval_set(bv: str) -> np.ndarray:
        imp_arr = imputed_i0 if bv == "B0" else imputed_star
        used = np.where(has[:, None], values, imp_arr)
        train_genome = np.where(drop_gold[:, None], imp_arr[rows], used[rows])
        dense_tr = [layer1[rows], train_genome]
        dense_ev = [layer1[eval_indices], used[eval_indices]]
        masked = [(sub_all[rows], sub_all[eval_indices], has_sub_all[rows], has_sub_all[eval_indices])]
        grids = [*WEIGHTS_BASE, W4_SUBS]
        if bv == "B2":
            masked.append((wiki_sr_perp[rows], wiki_sr_perp[eval_indices], has_wiki_sr[rows], has_wiki_sr[eval_indices]))
            grids.append(W5_SINGLE)
        elif bv == "B3":
            masked.append((rt_perp[rows], rt_perp[eval_indices], has_rt[rows], has_rt[eval_indices]))
            grids.append(W5_SINGLE)
        elif bv == "B4":
            masked.append((wiki_sr_perp[rows], wiki_sr_perp[eval_indices], has_wiki_sr[rows], has_wiki_sr[eval_indices]))
            masked.append((rt_perp[rows], rt_perp[eval_indices], has_rt[rows], has_rt[eval_indices]))
            grids.extend([W5_B4, W6_B4])
        k_sel = ProbeKernels(dense_tr, [layer1[rows], used[rows]], meta[rows], meta[rows],
                             [(sub_all[rows], sub_all[rows], has_sub_all[rows], has_sub_all[rows])] + masked[1:], grids)
        k_eval = ProbeKernels(dense_tr, dense_ev, meta[rows], meta[eval_indices], masked, grids)
        everyone = np.arange(len(rows))
        ev_idx = np.arange(len(eval_indices))
        preds = np.zeros((len(eval_indices), len(AXES)), dtype=np.float64)
        for k, axis in enumerate(AXES):
            y = gold[f"ax_{axis}"].to_numpy()
            combo, alpha, out = select_combo(k_sel, everyone, y, groups_gold)
            raw = k_eval.predict(combo, everyone, ev_idx, y)[:, alpha]
            preds[:, k] = stretch(raw, y.mean(), y.std() / out.std())
        return preds

    preds_b0 = predict_eval_set("B0")
    preds_bs = predict_eval_set(b_star)
    c_b0 = evaluate_pairs(preds_b0, eval_pos_map, pairs_175)
    c_bs = evaluate_pairs(preds_bs, eval_pos_map, pairs_175)
    n01 = int((~c_b0 & c_bs).sum())
    n10 = int((c_b0 & ~c_bs).sum())
    mcnemar_p = float(binomtest(n01, n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0

    showcase_out = {}
    for tc, title in SHOWCASE_FILMS:
        i_ev = eval_pos_map[tc]
        showcase_out[title] = {
            "tconst": tc,
            "B0": {a: round(float(preds_b0[i_ev, k]), 4) for k, a in enumerate(AXES)},
            "B_star": {a: round(float(preds_bs[i_ev, k]), 4) for k, a in enumerate(AXES)},
        }

    check_d = {
        "n_pairs": int(pairs_175.height),
        "B0_correct": int(c_b0.sum()),
        "B0_accuracy": float(c_b0.mean()),
        "B_star_correct": int(c_bs.sum()),
        "B_star_accuracy": float(c_bs.mean()),
        "mcnemar_b0_wrong_bstar_right": n01,
        "mcnemar_b0_right_bstar_wrong": n10,
        "mcnemar_p_exact": mcnemar_p,
        "showcase_films": showcase_out,
    }

    report = {
        "d39_checks": {"wiki_sr_perp": wiki_stats, "rt_perp": rt_stats},
        "imputer_benchmark": imputer_report,
        "axes_benchmark": axes_report,
        "bootstrap_vs_B0": bootstrap_report,
        "verdict": {"decision": verdict, "B_star": b_star, "I_star": best_imputer},
        "check_b_missing_modalities": check_b,
        "check_c_bias": check_c,
        "check_d_pairs": check_d,
    }
    out_path = reports_dir / "probe_axes_style_reception.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
