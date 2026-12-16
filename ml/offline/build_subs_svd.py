"""Build 64-d TF-IDF + TruncatedSVD vectors from OPUS OpenSubtitles v2024 (D-162).

Fits TfidfVectorizer + TruncatedSVD on the top 3,000 most-voted catalog films with subtitles
excluding the 500 Gold Standard films (zero leakage), transforms all catalog films with a
subtitle file, L2-normalizes non-zero rows, and caches <data_dir>/cache/subs_tfidf_svd64.npz.

Usage:
    python -m ml.offline.build_subs_svd [--data-dir data] [--force]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import html
import json
from pathlib import Path
import re

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
CURATED = ROOT / "data" / "curated"

_SENTENCE_RE = re.compile(r"<s\b[^>]*>(.*?)</s>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_SDH_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|♪[^♪]*♪?")
_SPACE_RE = re.compile(r"\s+")

FIT_TOP_K = 3000
N_COMPONENTS = 64
MAX_FEATURES = 15000
MIN_DF = 10
MAX_DF = 0.85
RANDOM_STATE = 42


def extract_subtitle_text(raw_xml: str) -> str:
    """Extract clean dialogue text from an OPUS OpenSubtitles XML string."""
    body = raw_xml.split("<meta", 1)[0]
    parts: list[str] = []
    for match in _SENTENCE_RE.finditer(body):
        text = _TAG_RE.sub(" ", match.group(1))
        text = html.unescape(text)
        text = _SDH_RE.sub(" ", text)
        text = _SPACE_RE.sub(" ", text).strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def read_opus_gz(path: Path) -> str:
    """Read and clean an OPUS .xml.gz subtitle file; returns '' if missing or unreadable."""
    if not path.exists():
        return ""
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return extract_subtitle_text(fh.read())
    except (OSError, EOFError):
        return ""


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    out = vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    out[nonzero] /= norms[nonzero]
    out[~nonzero] = 0.0
    return out


def build_subs_svd(data_dir: Path, force: bool = False) -> Path:
    out_path = data_dir / "cache" / "subs_tfidf_svd64.npz"
    if out_path.exists() and not force:
        artifact_path = data_dir / "artifacts" / "subs_tfidf_svd64.npz"
        if not artifact_path.exists():
            export_subs_artifact(out_path, data_dir / "artifacts")
        print(f"exists: {out_path} (pass --force to rebuild)", flush=True)
        return out_path

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    catalog = pl.read_parquet(data_dir / "artifacts" / "catalog_base.parquet").select("tconst", "num_votes")
    gold_tconsts: set[str] = set()
    for name in ("gold_standard_250.csv", "gold_extra_250_labels.csv"):
        gold_tconsts.update(pl.read_csv(CURATED / name, columns=["tconst"])["tconst"].to_list())

    subs_dir = data_dir / "cache" / "subs_opus2024"
    tconsts = catalog["tconst"].to_list()
    paths = [subs_dir / f"{t}.xml.gz" for t in tconsts]
    exists = [p.exists() for p in paths]

    fit_df = (
        catalog.with_columns(pl.Series("has_file", exists))
        .filter(pl.col("has_file") & ~pl.col("tconst").is_in(list(gold_tconsts)))
        .sort(["num_votes", "tconst"], descending=[True, False])
        .head(FIT_TOP_K)
    )
    fit_set = set(fit_df["tconst"].to_list())
    fit_indices = [i for i, t in enumerate(tconsts) if t in fit_set]

    print(f"parsing {sum(exists)}/{len(tconsts)} OPUS subtitle files...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        texts = list(pool.map(lambda p: read_opus_gz(p) if p.exists() else "", paths))

    has_sub = np.array([bool(t) for t in texts], dtype=bool)
    fit_texts = [texts[i] for i in fit_indices if texts[i]]
    print(f"fitting TF-IDF + SVD({N_COMPONENTS}) on {len(fit_texts)} non-Gold films...", flush=True)

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        max_df=MAX_DF,
        sublinear_tf=True,
        stop_words="english",
    )
    x_fit = vectorizer.fit_transform(fit_texts)
    svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
    svd.fit(x_fit)

    vectors = np.zeros((len(tconsts), N_COMPONENTS), dtype=np.float32)
    sub_indices = np.flatnonzero(has_sub)
    if len(sub_indices):
        x_all = vectorizer.transform([texts[i] for i in sub_indices])
        vectors[sub_indices] = _l2_normalize(svd.transform(x_all))

    meta = {
        "n_catalog": len(tconsts),
        "n_subs": int(has_sub.sum()),
        "n_fit": len(fit_texts),
        "n_components": N_COMPONENTS,
        "max_features": MAX_FEATURES,
        "min_df": MIN_DF,
        "max_df": MAX_DF,
        "sublinear_tf": True,
        "stop_words": "english",
        "random_state": RANDOM_STATE,
        "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.npz")
    np.savez_compressed(
        tmp_path,
        tconsts=np.array(tconsts),
        vectors=vectors,
        has_sub=has_sub,
        meta_json=np.array(json.dumps(meta)),
    )
    tmp_path.replace(out_path)
    export_subs_artifact(out_path, data_dir / "artifacts")
    print(f"wrote {out_path}: {vectors.shape}, coverage {int(has_sub.sum())}/{len(tconsts)}", flush=True)
    return out_path


def export_subs_artifact(cache_path: Path, artifacts_dir: Path) -> Path:
    """Export a compact float16 L2-normalized copy of the subtitle SVD cache to artifacts."""
    with np.load(cache_path) as data:
        tconsts = np.asarray(data["tconsts"])
        vectors = _l2_normalize(np.asarray(data["vectors"])).astype(np.float16)
        has_sub = np.asarray(data["has_sub"], dtype=bool)
    vectors[~has_sub] = np.float16(0.0)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_dir / "subs_tfidf_svd64.npz"
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.npz")
    np.savez_compressed(tmp_path, tconsts=tconsts, vectors=vectors, has_sub=has_sub)
    tmp_path.replace(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_subs_svd(args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
