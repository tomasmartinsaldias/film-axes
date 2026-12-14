"""Tests for the 4 Sanity Profile Check critic profiles in data/curated/critics_profiles/."""

import csv
import io
import json
import statistics
import zipfile
from pathlib import Path

from ml.engine.catalog import load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip

CRITICS_DIR = Path(__file__).resolve().parents[1] / "data" / "curated" / "critics_profiles"
MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"
EXPECTED_SLUGS = {"brussat", "eric_lurio", "rob_gonsalves", "tony_medley"}


def test_critics_profiles_structure_and_holdout() -> None:
    dirs = {p.name: p for p in CRITICS_DIR.iterdir() if p.is_dir()}
    assert set(dirs.keys()) == EXPECTED_SLUGS

    for slug, pdir in dirs.items():
        for fname in ("ratings.csv", "reviews.csv", "favorites.csv", "meta.json"):
            assert (pdir / fname).is_file(), f"Missing {fname} in {slug}"

        meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
        assert meta["slug"] == slug
        assert isinstance(meta["name"], str) and meta["name"]
        assert isinstance(meta["sensibility"], str) and meta["sensibility"]
        assert isinstance(meta["source_urls"], list) and len(meta["source_urls"]) >= 1

        with (pdir / "ratings.csv").open(encoding="utf-8") as f:
            rat_rows = list(csv.DictReader(f))
        assert len(rat_rows) >= 500
        ratings = [float(r["Rating"]) for r in rat_rows]
        assert all(0.5 <= r <= 5.0 for r in ratings)
        assert statistics.stdev(ratings) >= 0.90
        rat_keys = {(r["Name"], r["Year"]) for r in rat_rows}

        with (pdir / "reviews.csv").open(encoding="utf-8") as f:
            rev_rows = list(csv.DictReader(f))
        assert len(rev_rows) == len(rat_rows)
        assert all(r["Review"].strip() for r in rev_rows)
        rev_keys = {(r["Name"], r["Year"]) for r in rev_rows}

        with (pdir / "favorites.csv").open(encoding="utf-8") as f:
            fav_rows = list(csv.DictReader(f))
        assert len(fav_rows) >= 10
        assert all(r["tconst"].startswith("tt") for r in fav_rows)
        fav_keys = {(r["Name"], r["Year"]) for r in fav_rows}

        assert fav_keys.isdisjoint(rat_keys), f"Hold-out leak in {slug}/ratings.csv"
        assert fav_keys.isdisjoint(rev_keys), f"Hold-out leak in {slug}/reviews.csv"


def test_critics_profiles_parse_with_letterboxd_parser() -> None:
    cat = load_catalog(MOCKS_DIR)
    for slug in sorted(EXPECTED_SLUGS):
        pdir = CRITICS_DIR / slug
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.write(pdir / "ratings.csv", "ratings.csv")
            zf.write(pdir / "reviews.csv", "reviews.csv")
        hist, watchlist, stats = parse_letterboxd_zip(buf.getvalue(), cat)
        assert stats.matched >= 5, f"Too few matches against mock catalog for {slug}: {stats.matched}"
        assert len(hist) == stats.matched
        assert watchlist == []
