"""Preregistered evaluation of taste_profile motifs (v2, D-188) in new_releases and off_radar (D-191, #120).

    python -m ml.eval.probe_motifs_lanes --data-dir C:\\dev\\austral\\film-axes\\data\\artifacts --eval-dir C:\\dev\\austral\\film-axes\\data\\eval
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from contracts.schemas import Filters, HistoryItem, UserVector
from ml.engine import hybrid_scorer as hs
from ml.engine import letterboxd_parser as lp
from ml.engine import reranker_explainer as re
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.taste_profile import GenomeBank, load_genome_bank, motif_similarity, motif_vector

from . import baselines
from .harness import ild, ndcg, paired
from .stratified import (
    HOLDOUT2_EVAL,
    SVD_FACTORS,
    Bands,
    _mean_jaccard,
    _U,
    band_percentile,
    base_candidates,
    tuning_users,
)
from .themes import celebrities

SEED = 42
RELEASES_WEIGHT_GRID = (0.05, 0.10, 0.20)
OFF_RADAR_WEIGHT_GRID = (0.05, 0.10, 0.15, 0.20)
OUT_DIR = Path("data/artifacts/probes/motifs_lanes")


def _derangement(n: int, seed: int = SEED) -> np.ndarray:
    """Return a permutation of 0..n-1 with no fixed points (for n >= 2)."""
    if n < 2:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return perm


def _ci_above_zero(p: dict[str, float]) -> bool:
    return float(p["ci_low"]) > 0.0


def _eval_releases_split(
    states: list[dict],
    indices: np.ndarray,
    w_m: float,
    motif_sims: list[np.ndarray] | None,
    votes_all: np.ndarray,
) -> dict:
    """Evaluate new_releases(10) on a celebrity index subset."""
    n = len(indices)
    pct_nr = np.full(n, np.nan, dtype=np.float64)
    hits_nr = np.zeros(n, dtype=np.float64)
    hits_union = np.zeros(n, dtype=np.float64)
    med_votes = np.zeros(n, dtype=np.float64)
    lists_nr: list[list[int]] = []

    w = re.NEW_RELEASES_WEIGHTS
    scale = 1.0 - w_m
    always_w = scale * (w["votes"] + w["familiarity"] + w["quality"] + w["axes"]) + w_m
    w_svd_eff = scale * w["svd"]

    for pos, idx in enumerate(indices):
        st = states[idx]
        rows = st["rows"]
        base_always = scale * (
            w["votes"] * st["p_votes"]
            + w["familiarity"] * st["p_fam"]
            + w["quality"] * st["p_qual"]
            + w["axes"] * st["p_axes"]
        )
        if w_m > 0.0 and motif_sims is not None:
            p_m = re._percentile(motif_sims[pos][rows])
            base_always = base_always + w_m * p_m

        has_svd = st["has_svd"]
        num = base_always + np.where(has_svd, w_svd_eff * st["p_svd"], 0.0)
        den = always_w + np.where(has_svd, w_svd_eff, 0.0)
        scores = num / den

        rel10 = rows[np.argsort(-scores, kind="stable")[:10]].tolist()
        lists_nr.append(rel10)
        rel = st["rel"]
        hits_nr[pos] = sum(r in rel for r in rel10)
        hits_union[pos] = sum(r in rel for r in (set(st["opt10"]) | set(rel10)))
        med_votes[pos] = float(np.median(votes_all[rel10])) if rel10 else np.nan
        rel_pos = st["rel_pos"]
        if rel_pos:
            pct_nr[pos] = float(
                np.mean([np.mean(scores < scores[p]) + 0.5 * np.mean(scores == scores[p]) for p in rel_pos])
            )

    return {
        "pct_nr": pct_nr,
        "hits_nr": hits_nr,
        "hits_union": hits_union,
        "med_votes": med_votes,
        "jaccard": _mean_jaccard(lists_nr),
        "n_celebs": n,
        "n_with_rel": int(np.isfinite(pct_nr).sum()),
    }


def _summarize_releases(res: dict, base: dict | None = None, shuf: dict | None = None) -> dict:
    out = {
        "n_celebs": res["n_celebs"],
        "n_with_rel": res["n_with_rel"],
        "hits_nr": round(float(res["hits_nr"].mean()), 4),
        "hits_union": round(float(res["hits_union"].mean()), 4),
        "pct_nr": round(float(np.nanmean(res["pct_nr"])), 5),
        "jaccard": round(float(res["jaccard"]), 4),
        "median_votes": round(float(np.nanmedian(res["med_votes"])), 1),
    }
    if base is not None:
        out["hits_nr_vs_base"] = paired(res["hits_nr"], base["hits_nr"], seed=SEED)
        out["hits_union_vs_base"] = paired(res["hits_union"], base["hits_union"], seed=SEED)
        out["pct_nr_vs_base"] = paired(res["pct_nr"], base["pct_nr"], seed=SEED)
    if shuf is not None:
        out["hits_nr_vs_shuf"] = paired(res["hits_nr"], shuf["hits_nr"], seed=SEED)
        out["hits_union_vs_shuf"] = paired(res["hits_union"], shuf["hits_union"], seed=SEED)
        out["pct_nr_vs_shuf"] = paired(res["pct_nr"], shuf["pct_nr"], seed=SEED)
    return out


def run_new_releases_probe(cat: Catalog, bank: GenomeBank) -> dict:
    """Prueba 1: 81 celebrities, 40 tune / 41 report (seed=42), zero leakage."""
    years = cat.df["year"].to_numpy()
    votes = cat.df["num_votes"].to_numpy()
    has_movie_id = cat.df["movie_id"].is_not_null().to_numpy()
    imdb_z = cat.df["imdb_z"].to_numpy().astype(np.float64)
    fit_mask = (votes >= hs.MIN_VOTES) | ((years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES))

    celebs = celebrities(cat, fit_mask)
    z_norms = np.linalg.norm(bank.Z, axis=1).astype(np.float64)
    z_unit = np.where(z_norms[:, None] > 1e-12, bank.Z.astype(np.float64) / np.where(z_norms[:, None] > 1e-12, z_norms[:, None], 1.0), 0.0)

    states: list[dict] = []
    for person in celebs:
        u = _U(person, cat)
        rel = set(u.liked.tolist())
        lanes = re.rank_candidates(u.vector, cat, k=10)
        opt10 = [cat.idx[c.film.tconst] for c in lanes.optimal]
        mask = re._mask(u.vector, cat, Filters())
        free = np.ones(cat.df.height, dtype=bool)
        free[opt10] = False
        cand = mask & free & (years >= re.NEW_RELEASES_MIN_YEAR) & (votes >= re.NEW_RELEASES_MIN_VOTES)
        rows = np.flatnonzero(cand)

        row_years = years[rows]
        log_votes = np.log(np.maximum(votes[rows], 1))
        p_votes = np.empty(len(rows), dtype=np.float64)
        for yr in np.unique(row_years):
            in_yr = row_years == yr
            p_votes[in_yr] = re._percentile(log_votes[in_yr])

        p_fam = re._percentile(hs.familiarity(u.vector, cat)[rows])
        p_qual = re._percentile(imdb_z[rows])
        p_axes = re._percentile(hs.axis_affinity(u.vector, cat)[rows])

        sig = hs.collaborative(u.vector, cat)
        has_svd = (sig is not None) & has_movie_id[rows]
        p_svd = np.zeros(len(rows), dtype=np.float64)
        if has_svd.any():
            p_svd[has_svd] = re._percentile(sig[rows][has_svd])

        u_motifs = motif_vector(person.items, cat, genome=bank).astype(np.float64)
        u_norm = float(np.linalg.norm(u_motifs))
        sim_motifs = (z_unit @ (u_motifs / u_norm)) if u_norm > 1e-12 else np.zeros(cat.df.height, dtype=np.float64)

        states.append({
            "rows": rows,
            "opt10": opt10,
            "rel": rel,
            "rel_pos": [pos for pos, r in enumerate(rows) if r in rel],
            "p_votes": p_votes,
            "p_fam": p_fam,
            "p_qual": p_qual,
            "p_axes": p_axes,
            "has_svd": has_svd,
            "p_svd": p_svd,
            "sim_motifs": sim_motifs,
        })

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(celebs))
    tune_idx = perm[: len(celebs) // 2]
    report_idx = perm[len(celebs) // 2 :]

    tune_sims = [states[i]["sim_motifs"] for i in tune_idx]
    tune_base = _eval_releases_split(states, tune_idx, 0.0, None, votes)
    tune_results = {"base": _summarize_releases(tune_base)}
    best_w = RELEASES_WEIGHT_GRID[0]
    best_key = (-np.inf, -np.inf)
    for w_m in RELEASES_WEIGHT_GRID:
        r = _eval_releases_split(states, tune_idx, w_m, tune_sims, votes)
        tune_results[f"w={w_m:.2f}"] = _summarize_releases(r, base=tune_base)
        key = (float(r["hits_nr"].mean()), float(np.nanmean(r["pct_nr"])))
        if key > best_key:
            best_key = key
            best_w = w_m

    rep_sims = [states[i]["sim_motifs"] for i in report_idx]
    shuf_perm = _derangement(len(report_idx), seed=SEED)
    rep_sims_shuf = [rep_sims[j] for j in shuf_perm]

    rep_base = _eval_releases_split(states, report_idx, 0.0, None, votes)
    rep_var = _eval_releases_split(states, report_idx, best_w, rep_sims, votes)
    rep_shuf = _eval_releases_split(states, report_idx, best_w, rep_sims_shuf, votes)

    var_summary = _summarize_releases(rep_var, base=rep_base, shuf=rep_shuf)
    enters = _ci_above_zero(var_summary["hits_nr_vs_base"]) and _ci_above_zero(var_summary["hits_nr_vs_shuf"])

    return {
        "n_total": len(celebs),
        "n_tune": len(tune_idx),
        "n_report": len(report_idx),
        "chosen_weight": best_w,
        "enters": enters,
        "tune": tune_results,
        "report": {
            "base": _summarize_releases(rep_base),
            "variant": var_summary,
            "shuffled": _summarize_releases(rep_shuf, base=rep_base),
        },
    }


def _prepare_off_radar_states(
    users: list,
    cat: Catalog,
    V: np.ndarray,
    bank: GenomeBank,
    z_unit: np.ndarray,
) -> list[dict]:
    """Precompute per-user off_radar candidate pool and base/svd/subs/motifs percentiles."""
    votes = cat.df["num_votes"].to_numpy()
    log_votes = np.log(np.maximum(votes, 1))
    imdb_z = cat.df["imdb_z"].to_numpy()
    recommendable = re._recommendable(cat)
    floor = np.quantile(imdb_z[recommendable], re.OFF_RADAR_QUALITY_QUANTILE)
    lowest = np.quantile(votes[recommendable], re.OFF_RADAR_VOTES_QUANTILE)
    has_movie_id = cat.df["movie_id"].is_not_null().to_numpy()
    svd_nz = np.linalg.norm(V, axis=1) > 0

    states: list[dict] = []
    for u in users:
        vec: UserVector = u.vector
        history = [cat.idx[t] for t in dict.fromkeys(vec.seen) if t in cat.idx]
        threshold = max(np.median(votes[history]), lowest)
        cand_off = u.candidates & recommendable & (votes < threshold) & (imdb_z >= floor)
        liked_off = u.liked[cand_off[u.liked]]
        if not cand_off.any() or not len(liked_off):
            continue

        key_base = hs.axis_affinity(vec, cat).astype(np.float64) + re.NOVELTY_WEIGHT * re._rarity(cat, history)
        p_base = re._bin_percentile(key_base, cand_off, log_votes)

        avail_svd = np.zeros(len(votes), dtype=bool)
        p_svd = np.zeros(len(votes), dtype=np.float64)
        rows_svd, vals_svd = hs.svd_inputs(vec, cat)
        if len(rows_svd):
            u_vec = vals_svd @ V[rows_svd]
            if float(np.linalg.norm(u_vec)) > 1e-12:
                raw_svd = (V @ u_vec).astype(np.float64)
                raw_svd[rows_svd] = 0.0
                avail_svd = cand_off & svd_nz & has_movie_id
                p_svd = re._bin_percentile(raw_svd, cand_off, log_votes, sub_pool=avail_svd)

        avail_sub = np.zeros(len(votes), dtype=bool)
        p_sub = np.zeros(len(votes), dtype=np.float64)
        if cat.has_sub.any():
            loved = re._loved_sub_rows(vec, cat)
            if len(loved):
                u_sub = (cat.subs[loved] - cat.subs_mean).mean(axis=0)
                norm_sub = float(np.linalg.norm(u_sub))
                if norm_sub > 1e-12:
                    raw_sub = (cat.subs @ (u_sub / norm_sub)).astype(np.float64)
                    avail_sub = cand_off & cat.has_sub
                    p_sub = re._bin_percentile(raw_sub, cand_off, log_votes, sub_pool=avail_sub)

        u_motifs = motif_vector(u.items, cat, genome=bank).astype(np.float64)
        u_norm = float(np.linalg.norm(u_motifs))
        raw_motifs = (z_unit @ (u_motifs / u_norm)) if u_norm > 1e-12 else np.zeros(len(votes), dtype=np.float64)
        p_motifs = re._bin_percentile(raw_motifs, cand_off, log_votes)

        states.append({
            "user": u,
            "cand_off": cand_off,
            "liked_off": liked_off,
            "log_votes": log_votes,
            "p_base": p_base,
            "avail_svd": avail_svd,
            "p_svd": p_svd,
            "avail_sub": avail_sub,
            "p_sub": p_sub,
            "raw_motifs": raw_motifs,
            "p_motifs": p_motifs,
        })
    return states


def _eval_off_radar_states(
    states: list[dict],
    cat: Catalog,
    bands: Bands,
    w_m: float,
    p_motifs_list: list[np.ndarray] | None,
    *,
    compute_top10: bool = True,
) -> dict:
    w = re.OFF_RADAR_WEIGHTS
    scale = 1.0 - w_m
    w_base = scale * w["base"]
    w_svd = scale * w["svd"]
    w_subs = scale * w["subs"]
    votes = cat.df["num_votes"].to_numpy()
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9

    n = len(states)
    pct = np.full(n, np.nan, dtype=np.float64)
    ndcg10 = np.full(n, np.nan, dtype=np.float64)
    ild10 = np.full(n, np.nan, dtype=np.float64)
    med_votes = np.full(n, np.nan, dtype=np.float64)

    for i, st in enumerate(states):
        cand = st["cand_off"]
        num = (
            w_base * st["p_base"]
            + w_svd * np.where(st["avail_svd"], st["p_svd"], 0.0)
            + w_subs * np.where(st["avail_sub"], st["p_sub"], 0.0)
        )
        den = w_base + w_svd * st["avail_svd"] + w_subs * st["avail_sub"]
        if w_m > 0.0 and p_motifs_list is not None:
            num = num + w_m * p_motifs_list[i]
            den = den + w_m
        key = np.where(cand, num / den, 0.0) + jitter

        pct[i] = band_percentile(key, cand, st["liked_off"], bands)
        if compute_top10:
            picked = re._mmr(cat, re._ranked(key, cand), key, 10)
            ndcg10[i] = ndcg(picked, st["liked_off"])
            ild10[i] = ild(cat.M, picked)
            med_votes[i] = float(np.median(votes[picked])) if picked else np.nan

    return {
        "n_users": n,
        "pct": pct,
        "ndcg": ndcg10,
        "ild": ild10,
        "med_votes": med_votes,
    }


def _summarize_off_radar(res: dict, base: dict | None = None, shuf: dict | None = None) -> dict:
    out = {
        "n_users": res["n_users"],
        "pct_band": round(float(np.nanmean(res["pct"])), 5),
        "ndcg10_liked": round(float(np.nanmean(res["ndcg"])), 5),
        "ild10": round(float(np.nanmean(res["ild"])), 5),
        "median_votes": round(float(np.nanmedian(res["med_votes"])), 1),
    }
    if base is not None:
        out["pct_vs_base"] = paired(res["pct"], base["pct"], seed=SEED)
        out["ndcg_vs_base"] = paired(res["ndcg"], base["ndcg"], seed=SEED)
    if shuf is not None:
        out["pct_vs_shuf"] = paired(res["pct"], shuf["pct"], seed=SEED)
        out["ndcg_vs_shuf"] = paired(res["ndcg"], shuf["ndcg"], seed=SEED)
    return out


def _eval_coldstart_descriptive(
    report_users: list,
    cat: Catalog,
    bands: Bands,
    bank: GenomeBank,
    z_unit: np.ndarray,
    w_m: float,
) -> dict:
    """Descriptive: coldstart off_radar with motif profile from 5 random loved films."""
    rng = np.random.default_rng(SEED)
    votes = cat.df["num_votes"].to_numpy()
    log_votes = np.log(np.maximum(votes, 1))
    imdb_z = cat.df["imdb_z"].to_numpy()
    recommendable = re._recommendable(cat)
    floor = np.quantile(imdb_z[recommendable], re.OFF_RADAR_QUALITY_QUANTILE)
    threshold_upper = max(float(np.quantile(votes[recommendable], 0.75)), re.COLDSTART_OFF_RADAR_MIN_VOTES * 2)
    jitter = np.random.default_rng(0).random(cat.df.height) * 1e-9

    cold_items: list[dict] = []
    for u in report_users:
        loved_items = [h for h in u.items if h.rating is not None and h.rating >= 4.0 and h.tconst in cat.idx]
        if len(loved_items) < 5:
            rated = sorted([h for h in u.items if h.rating is not None and h.tconst in cat.idx], key=lambda h: -h.rating)
            loved_items = rated[:5]
        if not loved_items:
            continue
        pick_idx = rng.choice(len(loved_items), size=min(5, len(loved_items)), replace=False)
        favs = [loved_items[int(j)] for j in pick_idx]
        fav_vecs = [HistoryItem(tconst=h.tconst, rating=5.0, watched_date=h.watched_date, review=None, logged_date=h.logged_date) for h in favs]
        vec_cold = lp.user_from_history(fav_vecs, [], cat).model_copy(
            update={
                "anchors_pool": [h.tconst for h in fav_vecs],
                "seen": u.vector.seen,  # exclude full seen history from candidates
                "ratings": {h.tconst: 5.0 for h in fav_vecs},
                "source": "coldstart",
            }
        )
        cand_cold = (
            u.candidates
            & recommendable
            & (votes >= re.COLDSTART_OFF_RADAR_MIN_VOTES)
            & (votes < threshold_upper)
            & (imdb_z >= floor)
        )
        liked_cold = u.liked[cand_cold[u.liked]]
        if not cand_cold.any() or not len(liked_cold):
            continue

        key_base = hs.axis_affinity(vec_cold, cat).astype(np.float64)
        p_base = re._bin_percentile(key_base, cand_cold, log_votes)
        u_motifs = motif_vector(fav_vecs, cat, genome=bank).astype(np.float64)
        u_norm = float(np.linalg.norm(u_motifs))
        raw_motifs = (z_unit @ (u_motifs / u_norm)) if u_norm > 1e-12 else np.zeros(len(votes), dtype=np.float64)
        cold_items.append({
            "cand": cand_cold,
            "liked": liked_cold,
            "key_base": key_base,
            "p_base": p_base,
            "raw_motifs": raw_motifs,
        })

    shuf_perm = _derangement(len(cold_items), seed=SEED)
    n = len(cold_items)
    pct_b, pct_v, pct_s = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ndcg_b, ndcg_v, ndcg_s = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)

    for i, it in enumerate(cold_items):
        cand, liked = it["cand"], it["liked"]
        kb = it["key_base"] + jitter
        pm = re._bin_percentile(it["raw_motifs"], cand, log_votes)
        pm_s = re._bin_percentile(cold_items[shuf_perm[i]]["raw_motifs"], cand, log_votes)
        kv = np.where(cand, (1.0 - w_m) * it["p_base"] + w_m * pm, 0.0) + jitter
        ks = np.where(cand, (1.0 - w_m) * it["p_base"] + w_m * pm_s, 0.0) + jitter

        pct_b[i] = band_percentile(kb, cand, liked, bands)
        pct_v[i] = band_percentile(kv, cand, liked, bands)
        pct_s[i] = band_percentile(ks, cand, liked, bands)
        ndcg_b[i] = ndcg(re._mmr(cat, re._ranked(kb, cand), kb, 10), liked)
        ndcg_v[i] = ndcg(re._mmr(cat, re._ranked(kv, cand), kv, 10), liked)
        ndcg_s[i] = ndcg(re._mmr(cat, re._ranked(ks, cand), ks, 10), liked)

    return {
        "n_users": n,
        "w_m": w_m,
        "base_pct_band": round(float(np.nanmean(pct_b)), 5),
        "var_pct_band": round(float(np.nanmean(pct_v)), 5),
        "shuf_pct_band": round(float(np.nanmean(pct_s)), 5),
        "base_ndcg10": round(float(np.nanmean(ndcg_b)), 5),
        "var_ndcg10": round(float(np.nanmean(ndcg_v)), 5),
        "shuf_ndcg10": round(float(np.nanmean(ndcg_s)), 5),
        "pct_vs_base": paired(pct_v, pct_b, seed=SEED),
        "pct_vs_shuf": paired(pct_v, pct_s, seed=SEED),
        "ndcg_vs_base": paired(ndcg_v, ndcg_b, seed=SEED),
    }


def run_off_radar_probe(cat: Catalog, bank: GenomeBank, data_dir: Path, eval_dir: Path) -> dict:
    """Prueba 2: holdout2 MovieLens (tune/report), zero leakage, import + coldstart descriptive."""
    holdout2 = eval_dir / "holdout2" if (eval_dir / "holdout2").exists() else HOLDOUT2_EVAL
    V = baselines.item_factors(baselines.train_matrix(cat, holdout2), SVD_FACTORS)
    base_ml = base_candidates(cat, data_dir)
    bands = Bands(cat, base_ml)

    z_norms = np.linalg.norm(bank.Z, axis=1).astype(np.float64)
    z_unit = np.where(z_norms[:, None] > 1e-12, bank.Z.astype(np.float64) / np.where(z_norms[:, None] > 1e-12, z_norms[:, None], 1.0), 0.0)

    tune_users = tuning_users(cat, holdout2, base_ml, report=False)
    tune_states = _prepare_off_radar_states(tune_users, cat, V, bank, z_unit)
    tune_pm = [st["p_motifs"] for st in tune_states]

    tune_base = _eval_off_radar_states(tune_states, cat, bands, 0.0, None, compute_top10=True)
    tune_results = {"base": _summarize_off_radar(tune_base)}
    best_w = OFF_RADAR_WEIGHT_GRID[0]
    best_pct = -np.inf
    for w_m in OFF_RADAR_WEIGHT_GRID:
        r = _eval_off_radar_states(tune_states, cat, bands, w_m, tune_pm, compute_top10=True)
        tune_results[f"w={w_m:.2f}"] = _summarize_off_radar(r, base=tune_base)
        mean_pct = float(np.nanmean(r["pct"]))
        if mean_pct > best_pct:
            best_pct = mean_pct
            best_w = w_m

    report_users = tuning_users(cat, holdout2, base_ml, report=True)
    rep_states = _prepare_off_radar_states(report_users, cat, V, bank, z_unit)
    rep_pm = [st["p_motifs"] for st in rep_states]

    shuf_perm = _derangement(len(rep_states), seed=SEED)
    rep_pm_shuf = [
        re._bin_percentile(rep_states[shuf_perm[i]]["raw_motifs"], rep_states[i]["cand_off"], rep_states[i]["log_votes"])
        for i in range(len(rep_states))
    ]

    rep_base = _eval_off_radar_states(rep_states, cat, bands, 0.0, None, compute_top10=True)
    rep_var = _eval_off_radar_states(rep_states, cat, bands, best_w, rep_pm, compute_top10=True)
    rep_shuf = _eval_off_radar_states(rep_states, cat, bands, best_w, rep_pm_shuf, compute_top10=True)

    var_summary = _summarize_off_radar(rep_var, base=rep_base, shuf=rep_shuf)
    enters = _ci_above_zero(var_summary["pct_vs_base"]) and _ci_above_zero(var_summary["pct_vs_shuf"])

    cold_desc = _eval_coldstart_descriptive(report_users, cat, bands, bank, z_unit, best_w)

    return {
        "n_tune_users": len(tune_users),
        "n_tune_with_off_liked": len(tune_states),
        "n_report_users": len(report_users),
        "n_report_with_off_liked": len(rep_states),
        "chosen_weight": best_w,
        "enters": enters,
        "tune": tune_results,
        "report": {
            "base": _summarize_off_radar(rep_base),
            "variant": var_summary,
            "shuffled": _summarize_off_radar(rep_shuf, base=rep_base),
        },
        "coldstart_descriptive": cold_desc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/artifacts"))
    parser.add_argument("--eval-dir", type=Path, default=Path("C:/dev/austral/film-axes/data/eval"))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    print(f"Loading catalog from {args.data_dir}...")
    cat = load_catalog(args.data_dir)
    print(f"Loading genome bank (D-188 v2)...")
    bank = load_genome_bank(args.data_dir, cat)
    assert bank is not None and len(bank.tags) > 0, "genome_full.npz missing or empty"
    print(f"Loaded {len(bank.tags)} motif tags.")

    print("\n=== Prueba 1: Estrenos para vos (new_releases) ===")
    res_releases = run_new_releases_probe(cat, bank)
    print(json.dumps(res_releases, indent=2))

    print("\n=== Prueba 2: off_radar (holdout2 import + coldstart descriptive) ===")
    res_off_radar = run_off_radar_probe(cat, bank, args.data_dir, args.eval_dir)
    print(json.dumps(res_off_radar, indent=2))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "results.json"
    out_file.write_text(json.dumps({"new_releases": res_releases, "off_radar": res_off_radar}, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    main()
