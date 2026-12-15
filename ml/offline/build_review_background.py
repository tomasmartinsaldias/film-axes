"""Build review_background.json with per-language document frequencies of review words (issue #82, step 6.1).

Sources:
- Curated critic reviews in `data/curated/critics_profiles/*/reviews.csv` (forced to `en`).
- Letterboxd exports (`*.zip`) parsed with `parse_letterboxd_zip`, routed by `detect_language`.

Words with document frequency < min_df (default 2) are dropped to keep the artifact compact.

Usage:
    python -m ml.offline.build_review_background --artifacts data/artifacts --exports-dir data/raw/letterboxd
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ml.engine.catalog import Catalog, load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.review_words import detect_language, reviews_fingerprint, tokenize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CRITICS_DIR = ROOT / "data" / "curated" / "critics_profiles"


def build_background(
    critics_dir: Path,
    exports_dir: Path | None,
    cat: Catalog | None,
    min_df: int = 2,
) -> dict:
    """Compute per-source, per-language document frequencies and document counts."""
    raw_sources: dict[str, tuple[dict[str, Counter[str]], dict[str, int]]] = {}

    critic_counts: dict[str, Counter[str]] = {"es": Counter(), "en": Counter()}
    critic_docs: dict[str, int] = {"es": 0, "en": 0}
    for csv_path in sorted(critics_dir.glob("*/reviews.csv")):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                review = (row.get("Review") or "").strip()
                if not review:
                    continue
                tokens = set(tokenize(review))
                if not tokens:
                    continue
                critic_counts["en"].update(tokens)
                critic_docs["en"] += 1
    if critic_docs["en"] > 0 or critic_docs["es"] > 0:
        raw_sources["critics"] = (critic_counts, critic_docs)

    if exports_dir is not None and exports_dir.exists() and cat is not None:
        for zip_path in sorted(exports_dir.glob("*.zip")):
            items, _, _ = parse_letterboxd_zip(zip_path.read_bytes(), cat)
            fp = reviews_fingerprint(item.review for item in items)
            counts: dict[str, Counter[str]] = {"es": Counter(), "en": Counter()}
            docs: dict[str, int] = {"es": 0, "en": 0}
            for item in items:
                if not item.review or not item.review.strip():
                    continue
                tokens = set(tokenize(item.review))
                if not tokens:
                    continue
                lang = detect_language(item.review)
                counts[lang].update(tokens)
                docs[lang] += 1
            if docs["es"] > 0 or docs["en"] > 0:
                raw_sources[fp] = (counts, docs)

    global_df: dict[str, Counter[str]] = {"es": Counter(), "en": Counter()}
    for counts, _ in raw_sources.values():
        global_df["es"].update(counts["es"])
        global_df["en"].update(counts["en"])

    sources_out: dict[str, dict] = {}
    for source_id, (counts, docs) in raw_sources.items():
        sources_out[source_id] = {
            "lang": {
                lang: {
                    w: df
                    for w, df in sorted(counts[lang].items())
                    if global_df[lang][w] >= min_df
                }
                for lang in ("es", "en")
            },
            "docs": docs,
        }

    return {"sources": sources_out}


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
    total_es = sum(s["docs"]["es"] for s in payload["sources"].values())
    total_en = sum(s["docs"]["en"] for s in payload["sources"].values())
    print(
        f"wrote {out}: sources={len(payload['sources'])}, "
        f"docs(es={total_es}, en={total_en})"
    )


if __name__ == "__main__":
    main()
