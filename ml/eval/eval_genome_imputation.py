"""Quality of the I3-imputed Genome tags in genome_full.npz (A4, parts 1-3).

The imputed tags come from `ml/offline/build_genome_full.py` (production I3 imputer, D-177/D-178/D-180): a ridge on
[short, long, wiki style/reception, subtitles, crew graph] fit on the films with real MovieLens Genome. That script
computes out-of-fold (OOF) predictions with GroupKFold(5) by director but only stores the per-tag Pearson r
(`oof_pearson`, `oof_pearson_short`), not the predictions. (`data/cache/genome_imputer.npz` is an older 60-tag model.)

1. Retention: top-10 overlap of tag-based rankings on films with real Genome, real tags vs OOF-imputed tags. It only
   runs if the npz carries `oof_values` (N, K) float16 with NaN outside the OOF pool; the current artifact does not,
   and the report says so (re-imputing needs ml-25m, the encoders and ~1 h of CPU: see build_genome_full.py).
2. Reliability: distribution of `oof_pearson` over the curated tags and a suggested threshold.
3. Face validity: top-10 tags of popular 2020-2023 films without real Genome, for human review.

Usage:
    python -m ml.eval.eval_genome_imputation --data-dir data/artifacts [--out-dir reports]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
CURATED = ROOT / "data" / "curated" / "genome_theme_tags.json"
QUANTILES = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0)
THRESHOLDS = (0.4, 0.5, 0.55, 0.6, 0.7)
FACE_YEARS = (2020, 2023)
FACE_FILMS = 10
FACE_TAGS = 10


def load_genome(data_dir: Path, curated: set[str] | None) -> dict:
    """Curated-tag view of genome_full.npz (same selection as Catalog._load_genome_theme)."""
    with np.load(data_dir / "genome_full.npz", allow_pickle=False) as g:
        tags = [str(t) for t in g["tags"].tolist()]
        keep = [i for i, t in enumerate(tags) if curated is None or t in curated]
        out = {
            "tconst": [str(t) for t in g["tconst"].tolist()],
            "tags": [tags[i] for i in keep],
            "values": g["values"][:, keep].astype(np.float32),
            "has_real": np.asarray(g["has_real"], dtype=bool),
            "oof_pearson": g["oof_pearson"][keep].astype(np.float64),
            "oof_pearson_short": g["oof_pearson_short"][keep].astype(np.float64),
            "oof_values": g["oof_values"][:, keep].astype(np.float32) if "oof_values" in g.files else None,
        }
    return out


def zscore_by_group(values: np.ndarray, has_real: np.ndarray) -> np.ndarray:
    """Per-tag z-scores, real and imputed films standardized separately (as the catalog does)."""
    z = np.zeros_like(values, dtype=np.float32)
    for grp in (has_real, ~has_real):
        if grp.sum() >= 2:
            sub = values[grp]
            z[grp] = np.clip((sub - sub.mean(0)) / np.maximum(sub.std(0), 1e-6), -8.0, 8.0)
    return z


def reliability_summary(oof: np.ndarray) -> dict:
    r = oof[~np.isnan(oof)]
    return {
        "n": int(r.size),
        "quantiles": {f"q{int(q * 100):02d}": float(np.quantile(r, q)) for q in QUANTILES},
        "mean": float(r.mean()),
        "below": {str(t): int((r < t).sum()) for t in THRESHOLDS},
    }


def suggest_threshold(oof: np.ndarray, floor: float = 0.5) -> float:
    """Round-number cut near the lower tail: the lowest of 0.5/0.55/0.6 that leaves at least 90% of tags."""
    r = oof[~np.isnan(oof)]
    for t in (floor, 0.55, 0.6):
        if (r >= t).mean() >= 0.90:
            return t
    return 0.6


def tag_reliability(oof: np.ndarray, lo: float = 0.45, hi: float = 0.75) -> np.ndarray:
    """Proposed mapping for `ThematicIndex.tag_reliability`: linear ramp of OOF r in [0, 1]."""
    return np.clip((np.nan_to_num(oof, nan=lo) - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def retention(values: np.ndarray, oof_values: np.ndarray | None, has_real: np.ndarray, tags: list[str],
              tag_queries: list[list[str]], k: int = 10) -> dict:
    """Mean Jaccard of top-k lists scored with real vs OOF tags (sum of z over the query tags), real-Genome films."""
    if oof_values is None:
        return {"available": False,
                "reason": ("genome_full.npz has no OOF predictions (only oof_pearson per tag); "
                           "re-imputing requires data/raw/ml-25m + encoders (build_genome_full.py)")}
    pool = np.flatnonzero(has_real & ~np.isnan(oof_values).any(1))
    col = {t: i for i, t in enumerate(tags)}
    jac = []
    for q in tag_queries:
        cols = [col[t] for t in q if t in col]
        if not cols or len(pool) < k:
            continue
        a = values[pool][:, cols].sum(1)
        b = oof_values[pool][:, cols].sum(1)
        top_a, top_b = set(np.argsort(-a)[:k].tolist()), set(np.argsort(-b)[:k].tolist())
        jac.append(len(top_a & top_b) / len(top_a | top_b))
    return {"available": True, "n_films": int(len(pool)), "mean_jaccard": float(np.mean(jac)) if jac else None,
            "per_query": jac}


def face_validity(data_dir: Path, g: dict, n_films: int = FACE_FILMS, n_tags: int = FACE_TAGS) -> list[dict]:
    """The most-voted films of 2020-2023 without real Genome, with their top tags by within-imputed z-score."""
    df = pl.read_parquet(data_dir / "catalog_7axes.parquet",
                         columns=["tconst", "title", "year", "num_votes", "genres", "overview"])
    row = {t: i for i, t in enumerate(g["tconst"])}
    z = zscore_by_group(g["values"], g["has_real"])
    cand = (df.filter(pl.col("year").is_between(*FACE_YEARS) & pl.col("tconst").is_in(list(row)))
            .sort("num_votes", descending=True))
    films = []
    for r in cand.iter_rows(named=True):
        i = row[r["tconst"]]
        if g["has_real"][i]:
            continue
        top = np.argsort(-z[i])[:n_tags]
        films.append({**r, "tags": [{"tag": g["tags"][j], "z": float(z[i, j]), "value": float(g["values"][i, j]),
                                     "oof_pearson": float(g["oof_pearson_short"][j])} for j in top]})
        if len(films) == n_films:
            break
    return films


def render_face(films: list[dict]) -> str:
    lines = ["# Validez de cara de los tags imputados (2020-2023, sin Genome real)", "",
             "Las 10 peliculas mas votadas de 2020-2023 sin Genome real (sin seleccion a mano). Para cada una, los 10 tags "
             "con mayor z-score dentro del grupo imputado, sobre los 811 tags curados. `r` es el `oof_pearson_short` del "
             "tag (sin estilo/recepcion de Wikipedia ni subtitulos, como un estreno nuevo). Tomas: marcar los que no "
             "encajan.", ""]
    for f in films:
        lines += [f"## {f['title']} ({f['year']}) - {f['tconst']} - {f['num_votes']:,} votos",
                  f"Generos: {', '.join(f['genres'] or [])}. {(f['overview'] or '')[:220]}", "",
                  "| tag | z | valor | r |", "|---|---|---|---|"]
        lines += [f"| {t['tag']} | {t['z']:.1f} | {t['value']:.2f} | {t['oof_pearson']:.2f} |" for t in f["tags"]]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "artifacts")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    curated = set(json.loads(CURATED.read_text("utf-8"))["tags"]) if CURATED.exists() else None
    g = load_genome(args.data_dir, curated)
    summary = {
        "n_tags": len(g["tags"]),
        "n_real": int(g["has_real"].sum()),
        "n_imputed": int((~g["has_real"]).sum()),
        "retention": retention(g["values"], g["oof_values"], g["has_real"], g["tags"],
                               [["obsession", "identity", "dreamlike", "surreal"], ["paranoia", "conspiracy"]]),
        "oof_pearson": reliability_summary(g["oof_pearson"]),
        "oof_pearson_short": reliability_summary(g["oof_pearson_short"]),
        "suggested_threshold": suggest_threshold(g["oof_pearson"]),
        "suggested_threshold_short": suggest_threshold(g["oof_pearson_short"]),
        "reliability_ramp": {"lo": 0.45, "hi": 0.75},
    }
    worst = np.argsort(np.nan_to_num(g["oof_pearson"], nan=-1))[:15]
    summary["lowest_tags"] = [(g["tags"][i], float(g["oof_pearson"][i])) for i in worst]
    films = face_validity(args.data_dir, g)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "genome_imputation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    (args.out_dir / "genome_imputation_face.md").write_text(render_face(films), "utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "lowest_tags"}, indent=2, ensure_ascii=False))
    print(f"face validity: {len(films)} films -> {args.out_dir / 'genome_imputation_face.md'}")


if __name__ == "__main__":
    main()
