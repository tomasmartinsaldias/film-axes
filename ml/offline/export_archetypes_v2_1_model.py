"""Export archetypes v2.1 model (B1+B2, D-206) and build inspection packages + trener2603 top-3.

Saves:
  - `<out-dir>/archetypes_v2_1_model.npz`
  - `<out-dir>/archetypes_v2_1_model.json`
  - `<probe-dir>/archetypes_v2_1_packages.json`
  - `<probe-dir>/trener_top3.json` (if --trener-zip is provided and exists; personal data, gitignored)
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

from ml.engine.archetypes import (
    ArchetypesV2Model,
    assign_archetypes_v2_1_from_history,
    load_archetypes_v2_1_model,
    load_archetypes_v2_model,
)
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.taste_profile import (
    BatchTasteProfiles,
    batch_taste_profiles,
    contrast_taste_profile,
    get_context_index,
    get_genome_bank,
    taste_profile,
)
from ml.eval.twin_profile import load_population
from ml.offline.archetypes_v3_paso1 import (
    COHORT_YEAR_PRIMARY,
    FIXED_K,
    _compute_max_decade_delta_pp,
    compute_contrast_only_batch,
    compute_user_medians,
)
from ml.offline.archetypes_v3_paso1b import _eval_people_and_coldstart_v1b, _filter_cohort
from ml.offline.cluster_archetypes_v2 import (
    FIT_SAMPLE_SIZE,
    MIN_HISTORY,
    PCA_DIMS,
    SEED,
    WEIGHT_COLLAB,
    WEIGHT_MOTIFS,
    _combine_motifs_collab,
    _compute_archetype_packages,
    _evaluative_motif_mask,
    _l2_normalize,
    _load_movielens_arrays,
    _softmax_membership,
)
from ml.offline.export_archetypes_v2_model import _compute_motif_regime_stats

VERSION_STR = "v2.1"


def _project_films(rows: np.ndarray, cat: Catalog, bank, pca: PCA) -> np.ndarray:
    m_pca = pca.transform(bank.Z[rows].astype(np.float64))
    c_raw = cat.svd[rows].astype(np.float64)
    return _combine_motifs_collab(m_pca, c_raw)


def _compute_v2_comparison(
    v2_model: ArchetypesV2Model,
    v2_1_labels: np.ndarray,
    v2_1_ids: list[str],
    prof_cohort: BatchTasteProfiles,
    people: list,
    cat: Catalog,
    bank,
    pca_v2_1: PCA,
    cent_v2_1: np.ndarray,
) -> dict:
    # Assign ML >= 2012 cohort under v2 (blended taste profiles)
    m_v2 = (prof_cohort.motifs.astype(np.float64) - v2_model.pca_mean) @ v2_model.pca_components.T
    X_v2_cohort = _combine_motifs_collab(m_v2, prof_cohort.collab.astype(np.float64))
    v2_labels_cohort = np.argmax(X_v2_cohort @ v2_model.centroids.T, axis=1)

    ml_transitions: dict[str, dict[str, int]] = {}
    for i, old_id in enumerate(v2_model.archetype_ids):
        mask = v2_labels_cohort == i
        counts = np.bincount(v2_1_labels[mask], minlength=FIXED_K)
        ml_transitions[old_id] = {v2_1_ids[j]: int(counts[j]) for j in range(FIXED_K)}

    # Assign 111 people under v2 vs v2.1
    ppl_v2_top1 = []
    ppl_v21_top1 = []
    for p in people:
        tp_v2 = taste_profile(p.items, cat, genome=bank)
        m2 = (tp_v2.motifs.astype(np.float64) - v2_model.pca_mean) @ v2_model.pca_components.T
        x2 = _combine_motifs_collab(m2[None, :], tp_v2.collab[None, :].astype(np.float64))[0]
        ppl_v2_top1.append(int(np.argmax(x2 @ v2_model.centroids.T)))

        tp_v21 = contrast_taste_profile(p.items, cat, genome=bank, coldstart_fallback="none")
        m21 = pca_v2_1.transform(tp_v21.motifs[None, :].astype(np.float64))
        x21 = _combine_motifs_collab(m21, tp_v21.collab[None, :].astype(np.float64))[0]
        ppl_v21_top1.append(int(np.argmax(x21 @ cent_v2_1.T)))

    ppl_v2_arr = np.asarray(ppl_v2_top1, dtype=int)
    ppl_v21_arr = np.asarray(ppl_v21_top1, dtype=int)
    ppl_transitions: dict[str, dict[str, int]] = {}
    for i, old_id in enumerate(v2_model.archetype_ids):
        mask = ppl_v2_arr == i
        counts = np.bincount(ppl_v21_arr[mask], minlength=FIXED_K)
        ppl_transitions[old_id] = {v2_1_ids[j]: int(counts[j]) for j in range(FIXED_K)}

    return {
        "ml_cohort_transitions": ml_transitions,
        "people_111_transitions": ppl_transitions,
    }


def export_v2_1(
    data_dir: Path,
    eval_dir: Path,
    out_dir: Path,
    probe_dir: Path,
    trener_zip: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)
    prev_data_dir = os.environ.get("DATA_DIR")
    os.environ["DATA_DIR"] = str(data_dir)
    try:
        cat = load_catalog(data_dir)
        bank = get_genome_bank(cat)
        if bank is None:
            raise RuntimeError(f"genome_full.npz not found in {data_dir}")
        ctx = get_context_index(cat)
        people = load_population(cat)

        ratings_all, _, _, _, _ = _load_movielens_arrays(eval_dir, cat)
        ratings_c, uids_c, ridx_c, rvals_c, days_c, n_users = _filter_cohort(ratings_all, COHORT_YEAR_PRIMARY)
        prof_c = batch_taste_profiles(uids_c, ridx_c, rvals_c, days_c, cat, genome=bank, context_index=ctx)
        motifs_c, collab_c = compute_contrast_only_batch(uids_c, ridx_c, rvals_c, days_c, cat, bank)

        rng = np.random.default_rng(SEED)
        fit_idx = rng.choice(n_users, size=min(FIT_SAMPLE_SIZE, n_users), replace=False)

        pca = PCA(n_components=PCA_DIMS, random_state=SEED)
        pca.fit(motifs_c[fit_idx].astype(np.float64))
        motifs_pca = pca.transform(motifs_c.astype(np.float64))
        X_mc = _combine_motifs_collab(motifs_pca, collab_c.astype(np.float64))

        km = KMeans(n_clusters=FIXED_K, n_init=10, random_state=SEED)
        km.fit(X_mc[fit_idx])
        raw_labels = km.predict(X_mc)

        counts = np.bincount(raw_labels, minlength=FIXED_K)
        order = np.argsort(-counts, kind="stable")
        inv_order = np.empty(FIXED_K, dtype=int)
        inv_order[order] = np.arange(FIXED_K)
        labels_ordered = inv_order[raw_labels]
        centroids_ordered = _l2_normalize(km.cluster_centers_[order])
        archetype_ids = [f"a{i + 1}" for i in range(FIXED_K)]

        cal_res = _eval_people_and_coldstart_v1b(
            people, cat, bank, pca, centroids_ordered, contrast_only=True
        )
        T_opt = float(cal_res["T"])
        motif_stats = _compute_motif_regime_stats(data_dir, cat, bank.tags)

        collab_dim = int(collab_c.shape[1])
        collab_mean = np.zeros(collab_dim, dtype=np.float64)
        collab_std = np.ones(collab_dim, dtype=np.float64)

        npz_path = out_dir / "archetypes_v2_1_model.npz"
        np.savez(
            npz_path,
            version=np.asarray(VERSION_STR),
            profile_mode=np.asarray("contrast_only"),
            cohort_min_year=np.asarray(COHORT_YEAR_PRIMARY, dtype=np.int64),
            min_history=np.asarray(MIN_HISTORY, dtype=np.int64),
            seed=np.asarray(SEED, dtype=np.int64),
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
            "version": VERSION_STR,
            "decision": "D-206 / D-207",
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "k": FIXED_K,
            "cohort_min_year": COHORT_YEAR_PRIMARY,
            "min_history": MIN_HISTORY,
            "profile_mode": "contrast_only (pop_mean fallback for <10 rated or zero-contrast)",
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
            "calibration": cal_res,
            "population": {
                "n_users": n_users,
                "fit_sample": len(fit_idx),
                "n_real_films": int(motif_stats["n_real_films"]),
                "n_imputed_films": int(motif_stats["n_imputed_films"]),
            },
            "cluster_sizes": {aid: int(counts[order[i]]) for i, aid in enumerate(archetype_ids)},
            "cluster_shares": {aid: round(float(counts[order[i]] / n_users), 4) for i, aid in enumerate(archetype_ids)},
        }
        (out_dir / "archetypes_v2_1_model.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Build people records for packages
        people_records = []
        for p in people:
            tp = contrast_taste_profile(p.items, cat, genome=bank, coldstart_fallback="none")
            x = _combine_motifs_collab(pca.transform(tp.motifs[None, :].astype(np.float64)), tp.collab[None, :].astype(np.float64))
            probs = _softmax_membership(x, centroids_ordered, T_opt)[0]
            people_records.append({
                "slug": p.slug,
                "source": p.source,
                "n_films": len(p.items),
                "probs": probs.tolist(),
            })

        # Contrast-only BatchTasteProfiles wrapper for motif lifts + real context
        contrast_profiles = BatchTasteProfiles(
            user_ids=prof_c.user_ids,
            axes=prof_c.axes,
            motifs=motifs_c,
            collab=collab_c,
            context=prof_c.context,
        )
        eval_mask, _ = _evaluative_motif_mask(bank)
        packages = _compute_archetype_packages(
            order,
            raw_labels,
            ratings_c,
            uids_c,
            ridx_c,
            contrast_profiles,
            cat,
            bank,
            ctx,
            people_records,
            describable_extra_mask=eval_mask,
        )

        # Enrich each package with rating-year stats and max |Δ década|
        med_rate_yr, _ = compute_user_medians(ratings_c, cat, prof_c.user_ids)
        _, dec_per_cluster = _compute_max_decade_delta_pp(prof_c.context, labels_ordered, ctx)
        for idx_c, pkg in enumerate(packages):
            c_mask = labels_ordered == idx_c
            yr_sub = med_rate_yr[c_mask]
            yr_valid = yr_sub[np.isfinite(yr_sub)]
            pkg["median_rating_year"] = round(float(np.median(yr_valid)), 1) if len(yr_valid) else None
            pkg["pct_users_lt_2005"] = round(float(np.mean(yr_valid < 2005.0)) * 100.0, 2) if len(yr_valid) else 0.0
            pkg["max_decade_delta_pp"] = round(abs(float(dec_per_cluster[idx_c]["delta_pp"])), 2)
            pkg["max_decade_signed_pp"] = float(dec_per_cluster[idx_c]["delta_pp"])
            pkg["max_decade_label"] = str(dec_per_cluster[idx_c]["decade"])
            pkg["people_top1_count"] = int(cal_res["people_top1_counts"][idx_c])

        v2_comp = None
        v2_path = data_dir / "archetypes_v2_model.npz"
        if v2_path.exists():
            v2_model = load_archetypes_v2_model(data_dir)
            v2_comp = _compute_v2_comparison(
                v2_model, labels_ordered, archetype_ids, prof_c, people, cat, bank, pca, centroids_ordered
            )

        pkg_artifact = {
            "version": VERSION_STR,
            "calibration": cal_res,
            "archetypes": packages,
            "v2_comparison": v2_comp,
        }
        (probe_dir / "archetypes_v2_1_packages.json").write_text(
            json.dumps(pkg_artifact, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Trener2603 top-3 (personal, kept only in probe_dir)
        if trener_zip is not None and trener_zip.exists():
            v2_1_model = load_archetypes_v2_1_model(out_dir)
            items, _, stats = parse_letterboxd_zip(trener_zip.read_bytes(), cat)
            top3 = assign_archetypes_v2_1_from_history(items, cat, k=3, genome=bank, model=v2_1_model)
            all8 = assign_archetypes_v2_1_from_history(items, cat, k=FIXED_K, genome=bank, model=v2_1_model)

            # 3 most aligned films watched by trener2603 per archetype
            watched_rows = []
            seen_t = set()
            for h in items:
                if h.tconst in cat.idx and h.tconst not in seen_t:
                    seen_t.add(h.tconst)
                    watched_rows.append((h.tconst, cat.idx[h.tconst], h.rating, h.liked))
            row_arr = np.array([r for _, r, _, _ in watched_rows], dtype=np.int32)
            film_vecs = _project_films(row_arr, cat, bank, pca)
            film_sims = film_vecs @ centroids_ordered.T  # (n_watched, 8)
            aligned_by_arch: dict[str, list[dict]] = {}
            for c_idx, aid in enumerate(archetype_ids):
                best_idx = np.argsort(-film_sims[:, c_idx], kind="stable")[:3]
                aligned_by_arch[aid] = [
                    {
                        "tconst": watched_rows[int(bi)][0],
                        "title": str(cat.df["title"][watched_rows[int(bi)][1]]),
                        "year": int(cat.df["year"][watched_rows[int(bi)][1]]),
                        "rating": watched_rows[int(bi)][2],
                        "liked": watched_rows[int(bi)][3],
                        "cosine_sim": round(float(film_sims[int(bi), c_idx]), 4),
                    }
                    for bi in best_idx
                ]
            trener_out = {
                "version": VERSION_STR,
                "matched_films": stats.matched if hasattr(stats, "matched") else len(watched_rows),
                "top3": [{"id": aid, "pct": pct} for aid, pct in top3],
                "all": [{"id": aid, "pct": pct} for aid, pct in all8],
                "most_aligned_films_per_archetype": aligned_by_arch,
            }
            (probe_dir / "trener_top3.json").write_text(
                json.dumps(trener_out, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        return meta
    finally:
        if prev_data_dir is None:
            os.environ.pop("DATA_DIR", None)
        else:
            os.environ["DATA_DIR"] = prev_data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export archetypes v2.1 model (.npz + .json) and packages.")
    parser.add_argument("--data-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/eval"))
    parser.add_argument("--out-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/artifacts"))
    parser.add_argument("--probe-dir", type=Path, default=Path("data/artifacts/probes/archetypes_v2_1"))
    parser.add_argument(
        "--trener-zip",
        type=Path,
        default=Path("C:/dev/austral/film-axes/data/raw/letterboxd/letterboxd-trener2603-2026-12-12-16-04-utc.zip"),
    )
    args = parser.parse_args()
    meta = export_v2_1(args.data_dir, args.eval_dir, args.out_dir, args.probe_dir, args.trener_zip)
    print(f"Exported {args.out_dir / 'archetypes_v2_1_model.npz'} (T={meta['temperature']})", flush=True)


if __name__ == "__main__":
    main()
