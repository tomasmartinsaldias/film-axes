"""Preregistered twin test and diagnostics for multi-layer taste profiles (D-185, D-186).

    python -m ml.eval.twin_profile --data-dir data/artifacts
"""

import argparse
import io
import json
import os
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import HistoryItem
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.taste_profile import GenomeBank, TasteProfile, load_genome_bank, taste_profile, top_motifs

SEED = 42
MIN_CATALOG_FILMS = 100
BOOTSTRAP_REPS = 2000
SUBSAMPLE_SIZES = (10, 25, 50)
BLOCKS = ("axes", "motifs", "collab", "context")
COMBOS = {
    "motifs+collab": ("motifs", "collab"),
    "axes+motifs+collab": ("axes", "motifs", "collab"),
    "all": ("axes", "motifs", "collab", "context"),
}


@dataclass
class PersonEntry:
    slug: str
    source: str
    items: list[HistoryItem]


def _zip_critic(critic_dir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(critic_dir / "ratings.csv", "ratings.csv")
        zf.write(critic_dir / "reviews.csv", "reviews.csv")
    return buf.getvalue()


def _parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def load_population(
    cat: Catalog,
    public_dir: Path = Path("data/curated/public_profiles"),
    critics_dir: Path = Path("data/curated/critics_profiles"),
    min_films: int = MIN_CATALOG_FILMS,
) -> list[PersonEntry]:
    """Load Fameboxd users with >= `min_films` in catalog plus the 4 reference critics."""
    people: list[PersonEntry] = []

    entries_path = public_dir / "fameboxd_entries.parquet"
    if entries_path.exists():
        df = pl.read_parquet(entries_path).filter(pl.col("tconst").is_in(list(cat.idx)))
        # Keep rated entries over unrated when a user logged the same film multiple times.
        df = df.sort(["username", "tconst", "rating"], descending=[False, False, True], nulls_last=True)
        df = df.unique(subset=["username", "tconst"], keep="first")
        for (username,), grp in sorted(df.group_by("username"), key=lambda x: x[0][0]):
            if grp.height < min_films:
                continue
            items = [
                HistoryItem(
                    tconst=tconst,
                    rating=None if rating is None else float(rating),
                    watched_date=_parse_date(d),
                    review=None,
                    liked=False,
                    logged_date=_parse_date(d),
                )
                for tconst, rating, d in grp.select("tconst", "rating", "date").iter_rows()
            ]
            people.append(PersonEntry(slug=str(username), source="fameboxd", items=items))

    if critics_dir.exists():
        for pdir in sorted(critics_dir.iterdir()):
            if not pdir.is_dir():
                continue
            items, _, _ = parse_letterboxd_zip(_zip_critic(pdir), cat)
            known = [h for h in items if h.tconst in cat.idx]
            if len(known) >= min_films:
                people.append(PersonEntry(slug=pdir.name, source="critic", items=known))

    return people


def _normalize_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    out = np.zeros_like(mat, dtype=np.float64)
    out[nonzero] = mat[nonzero] / norms[nonzero]
    return out, nonzero


def _twin_ranks(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rank (1-indexed) of each person's own B among all B's by cosine similarity."""
    n = A.shape[0]
    An, nz_a = _normalize_rows(A)
    Bn, nz_b = _normalize_rows(B)
    sim = An @ Bn.T
    ranks = np.full(n, n, dtype=np.int32)
    for i in range(n):
        if not nz_a[i] or not nz_b[i]:
            continue
        order = np.argsort(-sim[i], kind="mergesort")
        ranks[i] = int(np.where(order == i)[0][0]) + 1
    return ranks


def _metrics_from_ranks(ranks: np.ndarray) -> dict[str, float]:
    rr = 1.0 / ranks
    return {
        "mrr": round(float(rr.mean()), 5),
        "top1": round(float((ranks == 1).mean()), 5),
        "top5": round(float((ranks <= 5).mean()), 5),
    }


def _paired_bootstrap_ci(
    ranks_a: np.ndarray,
    ranks_b: np.ndarray,
    *,
    reps: int = BOOTSTRAP_REPS,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for MRR(a) - MRR(b) over people."""
    diff = (1.0 / ranks_a) - (1.0 / ranks_b)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(reps, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return round(float(diff.mean()), 5), round(float(lo), 5), round(float(hi), 5)


def _simplex_grid(k: int, step: float = 0.05) -> list[tuple[float, ...]]:
    steps = int(round(1.0 / step))
    out: list[tuple[float, ...]] = []

    def rec(rem: int, left: int, cur: list[int]) -> None:
        if left == 1:
            out.append(tuple((c * step) for c in [*cur, rem]))
            return
        for v in range(rem + 1):
            rec(rem - v, left - 1, [*cur, v])

    rec(steps, k, [])
    return out


def _combine_blocks(
    profiles: list[TasteProfile],
    blocks: tuple[str, ...],
    weights: tuple[float, ...],
) -> np.ndarray:
    parts = []
    for b, w in zip(blocks, weights):
        mat = np.stack([getattr(p, b) for p in profiles]).astype(np.float64)
        normed, _ = _normalize_rows(mat)
        parts.append(w * normed)
    return np.hstack(parts)


def _split_random(items: list[HistoryItem], rng: np.random.Generator) -> tuple[list[HistoryItem], list[HistoryItem]]:
    ordered = sorted(items, key=lambda h: h.tconst)
    perm = rng.permutation(len(ordered))
    mid = len(ordered) // 2
    a = [ordered[i] for i in perm[:mid]]
    b = [ordered[i] for i in perm[mid:]]
    return a, b


def _split_temporal(items: list[HistoryItem]) -> tuple[list[HistoryItem], list[HistoryItem]] | None:
    dated = [h for h in items if h.watched_date is not None]
    if len(dated) < 20:
        return None
    dated.sort(key=lambda h: (h.watched_date, h.tconst))
    mid = len(dated) // 2
    return dated[:mid], dated[mid:]


def _popularity_hist(items: list[HistoryItem], cat: Catalog, edges: np.ndarray) -> np.ndarray:
    rows = [cat.idx[h.tconst] for h in items if h.tconst in cat.idx]
    if not rows:
        return np.zeros(len(edges) - 1, dtype=np.float64)
    log_votes = np.log1p(cat.df["num_votes"].to_numpy()[rows].astype(np.float64))
    hist, _ = np.histogram(log_votes, bins=edges)
    return hist.astype(np.float64)


def _build_halves(
    people: list[PersonEntry],
    cat: Catalog,
    genome: GenomeBank | None,
    *,
    seed: int = SEED,
    temporal: bool = False,
    subsample_k: int | None = None,
) -> tuple[list[PersonEntry], list[TasteProfile], list[TasteProfile], list[list[HistoryItem]], list[list[HistoryItem]]]:
    rng = np.random.default_rng(seed)
    kept_people: list[PersonEntry] = []
    prof_a: list[TasteProfile] = []
    prof_b: list[TasteProfile] = []
    items_a: list[list[HistoryItem]] = []
    items_b: list[list[HistoryItem]] = []

    for person in people:
        if temporal:
            split = _split_temporal(person.items)
            if split is None:
                continue
            ha, hb = split
        else:
            ha, hb = _split_random(person.items, rng)

        if subsample_k is not None:
            if len(ha) < subsample_k or len(hb) < subsample_k:
                continue
            ia = rng.choice(len(ha), size=subsample_k, replace=False)
            ib = rng.choice(len(hb), size=subsample_k, replace=False)
            ha = [ha[i] for i in ia]
            hb = [hb[i] for i in ib]

        try:
            pa = taste_profile(ha, cat, genome=genome)
            pb = taste_profile(hb, cat, genome=genome)
        except ValueError:
            continue

        kept_people.append(person)
        prof_a.append(pa)
        prof_b.append(pb)
        items_a.append(ha)
        items_b.append(hb)

    return kept_people, prof_a, prof_b, items_a, items_b


def run_evaluation(data_dir: Path, out_path: Path | None = None) -> dict:
    os.environ["DATA_DIR"] = str(data_dir)
    cat = load_catalog(data_dir)
    genome = load_genome_bank(data_dir, cat)
    if genome is None:
        raise RuntimeError(f"genome_full.npz not found in {data_dir}")

    people = load_population(cat)
    kept, prof_a, prof_b, items_a, items_b = _build_halves(people, cat, genome, seed=SEED)

    n = len(kept)
    rng = np.random.default_rng(SEED)
    perm_people = rng.permutation(n)
    half_n = n // 2
    tune_idx = np.sort(perm_people[:half_n])
    report_idx = np.sort(perm_people[half_n:])

    def eval_single(block: str, idx: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        A = np.stack([getattr(prof_a[i], block) for i in idx]).astype(np.float64)
        B = np.stack([getattr(prof_b[i], block) for i in idx]).astype(np.float64)
        ranks = _twin_ranks(A, B)
        return ranks, _metrics_from_ranks(ranks)

    report_ranks: dict[str, np.ndarray] = {}
    results: dict[str, dict] = {}
    for block in BLOCKS:
        _, m_tune = eval_single(block, tune_idx)
        r_rep, m_rep = eval_single(block, report_idx)
        report_ranks[block] = r_rep
        results[block] = {"tune": m_tune, "report": m_rep}

    chosen_weights: dict[str, dict[str, float]] = {}
    for name, blocks in COMBOS.items():
        step = 0.05 if len(blocks) <= 3 else 0.1
        grid = _simplex_grid(len(blocks), step=step)
        best_w = grid[0]
        best_mrr = -1.0
        tune_a = [prof_a[i] for i in tune_idx]
        tune_b = [prof_b[i] for i in tune_idx]
        for w in grid:
            A = _combine_blocks(tune_a, blocks, w)
            B = _combine_blocks(tune_b, blocks, w)
            mrr = float((1.0 / _twin_ranks(A, B)).mean())
            if mrr > best_mrr:
                best_mrr = mrr
                best_w = w
        chosen_weights[name] = {b: round(float(w), 4) for b, w in zip(blocks, best_w)}

        rep_a = [prof_a[i] for i in report_idx]
        rep_b = [prof_b[i] for i in report_idx]
        r_tune = _twin_ranks(_combine_blocks(tune_a, blocks, best_w), _combine_blocks(tune_b, blocks, best_w))
        r_rep = _twin_ranks(_combine_blocks(rep_a, blocks, best_w), _combine_blocks(rep_b, blocks, best_w))
        report_ranks[name] = r_rep
        results[name] = {
            "weights": chosen_weights[name],
            "tune": _metrics_from_ranks(r_tune),
            "report": _metrics_from_ranks(r_rep),
        }

    axes_ranks = report_ranks["axes"]
    for space, info in results.items():
        if space == "axes":
            info["delta_vs_axes"] = {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "beats_axes_95": False}
        else:
            diff, lo, hi = _paired_bootstrap_ci(report_ranks[space], axes_ranks)
            info["delta_vs_axes"] = {
                "diff": diff,
                "ci_low": lo,
                "ci_high": hi,
                "beats_axes_95": bool(lo > 0.0),
            }

    # Popularity control
    all_log_votes = np.log1p(cat.df["num_votes"].to_numpy().astype(np.float64))
    edges = np.linspace(float(all_log_votes.min()), float(all_log_votes.max()), 21)
    pop_a = np.stack([_popularity_hist(items_a[i], cat, edges) for i in report_idx])
    pop_b = np.stack([_popularity_hist(items_b[i], cat, edges) for i in report_idx])
    pop_ranks = _twin_ranks(pop_a, pop_b)
    pop_metrics = _metrics_from_ranks(pop_ranks)

    # Winner according to D-185
    best_space = max(results, key=lambda k: results[k]["report"]["mrr"])
    rich_enters = bool(best_space != "axes" and results[best_space]["delta_vs_axes"]["beats_axes_95"])

    # Extra diagnostics (descriptive)
    # 1) Temporal split
    t_kept, t_pa, t_pb, _, _ = _build_halves(people, cat, genome, seed=SEED, temporal=True)
    t_idx_map = {p.slug: idx for idx, p in enumerate(t_kept)}
    t_rep_idx = [t_idx_map[kept[i].slug] for i in report_idx if kept[i].slug in t_idx_map]
    temporal_diag: dict[str, dict[str, float]] = {}
    if t_rep_idx:
        for b in BLOCKS:
            A = np.stack([getattr(t_pa[i], b) for i in t_rep_idx]).astype(np.float64)
            B = np.stack([getattr(t_pb[i], b) for i in t_rep_idx]).astype(np.float64)
            temporal_diag[b] = _metrics_from_ranks(_twin_ranks(A, B))
        for name, blocks in COMBOS.items():
            w = tuple(chosen_weights[name][b] for b in blocks)
            A = _combine_blocks([t_pa[i] for i in t_rep_idx], blocks, w)
            B = _combine_blocks([t_pb[i] for i in t_rep_idx], blocks, w)
            temporal_diag[name] = _metrics_from_ranks(_twin_ranks(A, B))

    # 2) Subsampling curve (10, 25, 50)
    subsample_diag: dict[int, dict] = {}
    for k in SUBSAMPLE_SIZES:
        s_kept, s_pa, s_pb, _, _ = _build_halves(people, cat, genome, seed=SEED, subsample_k=k)
        s_idx_map = {p.slug: idx for idx, p in enumerate(s_kept)}
        s_rep_idx = [s_idx_map[kept[i].slug] for i in report_idx if kept[i].slug in s_idx_map]
        entry: dict[str, dict[str, float] | int] = {"n_report": len(s_rep_idx)}
        if s_rep_idx:
            for b in BLOCKS:
                A = np.stack([getattr(s_pa[i], b) for i in s_rep_idx]).astype(np.float64)
                B = np.stack([getattr(s_pb[i], b) for i in s_rep_idx]).astype(np.float64)
                entry[b] = _metrics_from_ranks(_twin_ranks(A, B))
            for name, blocks in COMBOS.items():
                w = tuple(chosen_weights[name][b] for b in blocks)
                A = _combine_blocks([s_pa[i] for i in s_rep_idx], blocks, w)
                B = _combine_blocks([s_pb[i] for i in s_rep_idx], blocks, w)
                entry[name] = _metrics_from_ranks(_twin_ranks(A, B))
        subsample_diag[k] = entry

    # 3) Top 8 motifs for 5 random people (one per synonym group, visible filter applied)
    sample_people_idx = sorted(rng.choice(n, size=min(5, n), replace=False).tolist())
    sample_motifs = []
    for idx in sample_people_idx:
        person = kept[idx]
        full_prof = taste_profile(person.items, cat, genome=genome)
        top_list = top_motifs(full_prof, cat, genome=genome, k=8)
        sample_motifs.append({
            "slug": person.slug,
            "source": person.source,
            "n_films": len(person.items),
            "n_rated": sum(1 for h in person.items if h.rating is not None),
            "top_motifs": [
                {"tag": tag, "score": round(float(score), 4)}
                for tag, score in top_list
            ],
        })

    report = {
        "tag_bank": {
            "n_kept": len(genome.tags),
            "n_discarded_by_imdb_r2": len(genome.discarded_by_corr),
            "discarded_examples_20": [
                {"tag": t, "corr_imdb_z": round(c, 4), "r2_imdb_z": round(c * c, 4), "oof_pearson_short": round(o, 4)}
                for t, c, o in genome.discarded_by_corr[:20]
            ],
        },
        "population": {
            "n_total": n,
            "n_fameboxd": sum(1 for p in kept if p.source == "fameboxd"),
            "n_critics": sum(1 for p in kept if p.source == "critic"),
            "n_zero_rated": sum(1 for p in kept if all(h.rating is None and not h.liked for h in p.items)),
            "n_tune": len(tune_idx),
            "n_report": len(report_idx),
        },
        "spaces": results,
        "decision_d185": {
            "chosen_space": best_space,
            "rich_space_enters": rich_enters,
        },
        "popularity_control_report": pop_metrics,
        "diagnostics": {
            "temporal_split": {"n_report": len(t_rep_idx), "metrics": temporal_diag},
            "subsample_curve": subsample_diag,
            "sample_motifs_5_people": sample_motifs,
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/artifacts/probes/twin_profile.json"),
    )
    args = parser.parse_args()
    report = run_evaluation(args.data_dir, args.out)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
