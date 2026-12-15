"""Build review_background.json with per-language document frequencies of review words (issue #82, step 6.1).

Sources:
- Curated critic reviews in `data/curated/critics_profiles/*/reviews.csv` (forced to `en`).
- Letterboxd exports (`*.zip`) parsed with `parse_letterboxd_zip`, routed by `detect_language`.

Words with document frequency < min_df (default 2) are dropped to keep the artifact compact.

Usage:
    python -m ml.offline.build_review_background \
        --artifacts C:/dev/austral/film-axes/data/artifacts \
        --exports-dir C:/dev/austral/film-axes/data/raw/letterboxd
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ml.engine.catalog import Catalog, load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.review_words import detect_language, tokenize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CRITICS_DIR = ROOT / "data" / "curated" / "critics_profiles"


def build_background(
    critics_dir: Path,
    exports_dir: Path | None,
    cat: Catalog | None,
    min_df: int = 2,
) -> dict:
    """Compute per-language document frequencies and document counts."""
    counts: dict[str, Counter[str]] = {"es": Counter(), "en": Counter()}
    docs: dict[str, int] = {"es": 0, "en": 0}

    for csv_path in sorted(critics_dir.glob("*/reviews.csv")):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                review = (row.get("Review") or "").strip()
                if not review:
                    continue
                tokens = set(tokenize(review))
                if not tokens:
                    continue
                counts["en"].update(tokens)
                docs["en"] += 1

    if exports_dir is not None and exports_dir.exists() and cat is not None:
        for zip_path in sorted(exports_dir.glob("*.zip")):
            items, _, _ = parse_letterboxd_zip(zip_path.read_bytes(), cat)
            for item in items:
                if not item.review or not item.review.strip():
                    continue
                tokens = set(tokenize(item.review))
                if not tokens:
                    continue
                lang = detect_language(item.review)
                counts[lang].update(tokens)
                docs[lang] += 1

    return {
        "es": {w: df for w, df in sorted(counts["es"].items()) if df >= min_df},
        "en": {w: df for w, df in sorted(counts["en"].items()) if df >= min_df},
        "docs": docs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data" / "artifacts")
    parser.add_argument("--exports-dir", type=Path, default=ROOT / "data" / "raw" / "letterboxd")
    parser.add_argument("--critics-dir", type=Path, default=DEFAULT_CRITICS_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-df", type=int, default=2)
    args = parser.parse_args()

    out = args.out or (args.artifacts / "review_background.json")
    cat = load_catalog(args.artifacts)
    payload = build_background(args.critics_dir, args.exports_dir, cat, min_df=args.min_df)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(
        f"wrote {out}: docs(es={payload['docs']['es']}, en={payload['docs']['en']}), "
        f"vocab(es={len(payload['es'])}, en={len(payload['en'])})"
    )


if __name__ == "__main__":
    main()
