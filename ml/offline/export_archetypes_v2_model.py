"""Reproducible export of the archetypes v2 clustering model (D-188, D-189, D-197).

Replays the exact v2 PCA-32 + K-Means (k=8, spherical, 0.40 motifs + 0.60 collab)
pipeline with SEED=42 on `ml_ratings_train` (hold-out free), verifies exact
consistency with `archetypes_v2.json` (`a1..a8`, T=0.1186), and saves:
  - `data/artifacts/archetypes_v2_model.npz`
  - `data/artifacts/archetypes_v2_model.json`

Usage:
    python -m ml.offline.export_archetypes_v2_model \
        --data-dir C:/dev/austral/film-axes/data/artifacts \
        --eval C:/dev/austral/film-axes/data/eval \
        --out-dir C:/dev/austral/film-axes/data/artifacts
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from ml.engine.catalog import Catalog, load_catalog
from ml.engine.taste_profile import (
    MIN_OOF_PEARSON_SHORT,
    batch_taste_profiles,
    get_context_index,
    get_genome_bank,
)
from ml.offline.cluster_archetypes_v2 import (
    FIT_SAMPLE_SIZE,
    PCA_DIMS,
    SEED,
    WEIGHT_COLLAB,
    WEIGHT_MOTIFS,
    _calibrate_temperature,
    _combine_motifs_collab,
    _l2_normalize,
    _load_movielens_arrays,
)

V2_K = 8


def _compute_motif_regime_stats(
    data_dir: Path,
    cat: Catalog,
    kept_tags: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Compute real/imputed motif standardization mean/std matching `load_genome_bank`."""
    path = data_dir / "genome_full.npz"
    with np.load(path, allow_pickle=False) as data:
        oof_short = np.asarray(data["oof_pearson_short"], dtype=np.float32)
        keep_oof = oof_short >= MIN_OOF_PEARSON_SHORT
        tags_oof = [str(t) for t in data["tags"][keep_oof]]
        g_tconsts = data["tconst"].tolist()
        raw_has_real = np.asarray(data["has_real"], dtype=bool)
        raw_vals = np.asarray(data["values"][:, keep_oof], dtype=np.float32)

    n_cat = cat.df.height
    cat_tconsts = cat.df["tconst"].to_list()
    if g_tconsts == cat_tconsts:
        vals = raw_vals
        has_real = raw_has_real
    else:
        vals = np.zeros((n_cat, raw_vals.shape[1]), dtype=np.float32)
        has_real = np.zeros(n_cat, dtype=bool)
        pairs = [(i, cat.idx[t]) for i, t in enumerate(g_tconsts) if t in cat.idx]
        if pairs:
            src, dst = zip(*pairs)
            vals[np.asarray(dst, dtype=int)] = raw_vals[np.asarray(src, dtype=int)]
            has_real[np.asarray(dst, dtype=int)] = raw_has_real[np.asarray(src, dtype=int)]

    tag_to_col = {t: i for i, t in enumerate(tags_oof)}
    col_idx = [tag_to_col[t] for t in kept_tags]
    vals_kept = vals[:, col_idx].astype(np.float64)

    imdb_z = cat.df["imdb_z"].to_numpy().astype(np.float64)
    iz_c = imdb_z - imdb_z.mean()
    iz_var = float(iz_c @ iz_c)
    if iz_var > 0 and vals_kept.shape[1] > 0:
        vk_c = vals_kept - vals_kept.mean(axis=0, keepdims=True)
        slopes = (iz_c @ vk_c) / iz_var
        vals_kept = vals_kept - np.outer(iz_c, slopes)

    real_sub = vals_kept[has_real]
    imp_sub = vals_kept[~has_real]
    return {
        "motifs_real_mean": real_sub.mean(axis=0) if len(real_sub) else np.zeros(len(kept_tags)),
        "motifs_real_std": real_sub.std(axis=0) if len(real_sub) else np.ones(len(kept_tags)),
        "motifs_imputed_mean": imp_sub.mean(axis=0) if len(imp_sub) else np.zeros(len(kept_tags)),
        "motifs_imputed_std": imp_sub.std(axis=0) if len(imp_sub) else np.ones(len(kept_tags)),
        "n_real_films": np.array(int(has_real.sum()), dtype=np.int64),
        "n_imputed_films": np.array(int((~has_real).sum()), dtype=np.int64),
    }


def export_model(
    data_dir: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    reference_json: Path | None = None,
) -> dict:
    """Fit v2 model with exact v2 seed/data and save npz + metadata json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_data_dir = os.environ.get("DATA_DIR")
    os.environ["DATA_DIR"] = str(data_dir)
    try:
        cat = load_catalog(data_dir)
        bank = get_genome_bank(cat)
        if bank is None:
            raise RuntimeError(f"genome_full.npz not found in {data_dir}")
        ctx = get_context_index(cat)

        _, user_ids, row_idx, rating_vals, days = _load_movielens_arrays(eval_dir, cat)
        profiles = batch_taste_profiles(
            user_ids, row_idx, rating_vals, days, cat, genome=bank, context_index=ctx
        )
        n_users = len(profiles.user_ids)

        rng = np.random.default_rng(SEED)
        fit_idx = rng.choice(n_users, size=min(FIT_SAMPLE_SIZE, n_users), replace=False)

        pca = PCA(n_components=PCA_DIMS, random_state=SEED)
        pca.fit(profiles.motifs[fit_idx].astype(np.float64))
        motifs_pca = pca.transform(profiles.motifs.astype(np.float64))

        X_mc = _combine_motifs_collab(motifs_pca, profiles.collab.astype(np.float64))
        km = KMeans(n_clusters=V2_K, n_init=10, random_state=SEED)
        km.fit(X_mc[fit_idx])
        labels = km.predict(X_mc)

        counts = np.bincount(labels, minlength=V2_K)
        order = np.argsort(-counts, kind="stable")
        centroids_ordered = _l2_normalize(km.cluster_centers_[order])
        archetype_ids = [f"a{i + 1}" for i in range(V2_K)]

        T_opt, cal_report, _ = _calibrate_temperature(cat, bank, pca, centroids_ordered)
        motif_stats = _compute_motif_regime_stats(data_dir, cat, bank.tags)
    finally:
        if prev_data_dir is None:
            os.environ.pop("DATA_DIR", None)
        else:
            os.environ["DATA_DIR"] = prev_data_dir
    collab_dim = int(profiles.collab.shape[1])
    collab_mean = np.zeros(collab_dim, dtype=np.float64)
    collab_std = np.ones(collab_dim, dtype=np.float64)

    verification: dict = {"verified_against_reference": False}
    if reference_json is not None and reference_json.exists():
        ref = json.loads(reference_json.read_text(encoding="utf-8"))
        ref_archs = ref["archetypes"]
        if len(ref_archs) != V2_K:
            raise ValueError(f"Expected {V2_K} archetypes in {reference_json}, got {len(ref_archs)}")
        max_share_diff = 0.0
        max_axes_diff = 0.0
        for rank_idx, orig_cluster in enumerate(order):
            mask = labels == orig_cluster
            size = int(mask.sum())
            share = float(size / n_users)
            axes_mean = profiles.axes[mask].mean(axis=0)
            ref_a = ref_archs[rank_idx]
            if ref_a["id"] != archetype_ids[rank_idx] or int(ref_a["size"]) != size:
                raise ValueError(
                    f"Cluster mismatch at {archetype_ids[rank_idx]}: "
                    f"got size={size}, ref size={ref_a['size']}"
                )
            max_share_diff = max(max_share_diff, abs(share - float(ref_a["share"])))
            max_axes_diff = max(
                max_axes_diff,
                float(np.max(np.abs(axes_mean - np.asarray(ref_a["axes_mean"], dtype=np.float64)))),
            )
        ref_T = float(ref["calibration"]["T"])
        if abs(round(T_opt, 4) - ref_T) > 1e-4:
            raise ValueError(f"Temperature mismatch: got {T_opt:.6f}, ref {ref_T:.4f}")
        verification = {
            "verified_against_reference": True,
            "reference_path": str(reference_json),
            "max_share_diff": round(max_share_diff, 6),
            "max_axes_mean_diff": round(max_axes_diff, 6),
            "ref_T": ref_T,
            "computed_T": round(T_opt, 6),
        }

    npz_path = out_dir / "archetypes_v2_model.npz"
    np.savez(
        npz_path,
        archetype_ids=np.asarray(archetype_ids),
        centroids=centroids_ordered.astype(np.float64),
        pca_components=pca.components_.astype(np.float64),
        pca_mean=pca.mean_.astype(np.float64),
        pca_explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float64),
        motif_tags=np.asarray(bank.tags),
        motifs_real_mean=motif_stats["motifs_real_mean"].astype(np.float64),
        motifs_real_std=motif_stats["motifs_real_std"].astype(np.float64),
        motifs_imputed_mean=motif_stats["motifs_imputed_mean"].astype(np.float64),
        motifs_imputed_std=motif_stats["motifs_imputed_std"].astype(np.float64),
        collab_mean=collab_mean,
        collab_std=collab_std,
        weight_motifs=np.asarray(WEIGHT_MOTIFS, dtype=np.float64),
        weight_collab=np.asarray(WEIGHT_COLLAB, dtype=np.float64),
        temperature=np.asarray(T_opt, dtype=np.float64),
        cluster_sizes=counts[order].astype(np.int64),
        cluster_shares=(counts[order] / n_users).astype(np.float64),
    )

    meta = {
        "version": "2.0.0",
        "decision": "D-189 / D-197",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "k": V2_K,
        "archetype_ids": archetype_ids,
        "space": {
            "name": "motifs+collab",
            "pca_dims": PCA_DIMS,
            "n_motif_tags": len(bank.tags),
            "collab_dim": collab_dim,
            "weight_motifs": WEIGHT_MOTIFS,
            "weight_collab": WEIGHT_COLLAB,
            "motifs_standardization": "per-regime (real vs imputed) after imdb_z residualization",
            "collab_standardization": "l2_normalize only (mean=0, std=1)",
            "pca_explained_variance_sum": round(float(pca.explained_variance_ratio_.sum()), 4),
        },
        "temperature": round(T_opt, 6),
        "calibration": cal_report,
        "population": {
            "n_users": n_users,
            "fit_sample": len(fit_idx),
            "n_real_films": int(motif_stats["n_real_films"]),
            "n_imputed_films": int(motif_stats["n_imputed_films"]),
        },
        "cluster_sizes": {aid: int(counts[order[i]]) for i, aid in enumerate(archetype_ids)},
        "cluster_shares": {aid: round(float(counts[order[i]] / n_users), 4) for i, aid in enumerate(archetype_ids)},
        "verification": verification,
    }
    meta_path = out_dir / "archetypes_v2_model.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export archetypes v2 model artifact (.npz + .json)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--eval", type=Path, default=Path("data/eval"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--reference-json", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else args.data_dir
    ref_json = args.reference_json
    if ref_json is None:
        candidate = args.data_dir / "probes" / "archetypes_v2" / "archetypes_v2.json"
        if candidate.exists():
            ref_json = candidate

    meta = export_model(args.data_dir, args.eval, out_dir, reference_json=ref_json)
    print(f"Saved {out_dir / 'archetypes_v2_model.npz'} and .json")
    print(f"T = {meta['temperature']}, verification = {meta['verification']}")


if __name__ == "__main__":
    main()
