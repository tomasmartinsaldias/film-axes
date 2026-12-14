"""Unit tests for public profile download and sanitization (pipeline 00 / 05)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import polars as pl

from ml.engine.copilot_session import normalize_title

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dl_mod = _load_module("dl_public_profiles", ROOT / "pipeline" / "00_download_public_profiles.py")
san_mod = _load_module("sanitize_public_profiles", ROOT / "pipeline" / "05_sanitize_public_profiles.py")


def _build_fixture_catalog(tmp_path: Path) -> tuple[Path, Path]:
    cat = pl.DataFrame({
        "tconst": ["tt14539740", "tt0060176", "tt0353969", "tt0107157", "tt0466893", "tt9999991"],
        "title": [
            "Godzilla X Kong: The New Empire",
            "Blow-Up",
            "Memories of Murder",
            "The Puppetmaster",
            "Margaret",
            "Never Let Go",
        ],
        "original_title": [
            "Godzilla X Kong: The New Empire",
            "Blow-Up",
            "Salinui chueok",
            "Xi meng ren sheng",
            "Margaret",
            "Never Let Go",
        ],
        "year": [2024, 1966, 2003, 1993, 2011, 2024],
        "director_names": [
            ["Adam Wingard"],
            ["Michelangelo Antonioni"],
            ["Bong Joon Ho"],
            ["Hsiao-Hsien Hou"],
            ["Kenneth Lonergan"],
            ["Alexandre Aja"],
        ],
        "num_votes": [100000, 70000, 220000, 12000, 35000, 15000],
    })
    lookup = pl.DataFrame({
        "title_norm": [
            normalize_title("Godzilla X Kong: The New Empire"),
            normalize_title("Blow-Up"),
            normalize_title("Memories of Murder"),
            normalize_title("Salinui chueok"),
            normalize_title("The Puppetmaster"),
            normalize_title("Xi meng ren sheng"),
            normalize_title("Margaret"),
            normalize_title("Never Let Go"),
            normalize_title("Motherland"),  # AKA in year 2024
        ],
        "year": [2024, 1966, 2003, 2003, 1993, 1993, 2011, 2024, 2024],
        "tconst": [
            "tt14539740",
            "tt0060176",
            "tt0353969",
            "tt0353969",
            "tt0107157",
            "tt0107157",
            "tt0466893",
            "tt9999991",
            "tt9999991",
        ],
        "source": ["primary", "primary", "primary", "original", "primary", "original", "primary", "primary", "aka"],
    })
    cat_path = tmp_path / "catalog_base.parquet"
    lookup_path = tmp_path / "title_lookup.parquet"
    cat.write_parquet(cat_path)
    lookup.write_parquet(lookup_path)
    return cat_path, lookup_path


def test_matcher_conservative_rules(tmp_path: Path) -> None:
    cat_path, lookup_path = _build_fixture_catalog(tmp_path)
    matcher = san_mod.CatalogMatcher(cat_path, lookup_path)

    # Stage 1 char normalization ('×' -> 'x')
    tc, st = matcher.match_title_strict("Godzilla × Kong: The New Empire", 2024)
    assert tc == "tt14539740" and st == "stage1_char"

    # Stage 1 nospace requires exact year & primary/original (not year ± 1)
    tc, st = matcher.match_title_strict("Blowup", 1966)
    assert tc == "tt0060176" and st == "stage1_nospace_exactyr"
    tc_miss, _ = matcher.match_title_strict("Blowup", 1967)
    assert tc_miss is None

    # Stage 2 director-anchored: fuzzy AKA + East Asian reversed name + year ± 4
    tc, st = matcher.match_with_director("Sarineui Chueok", 2003, "Bong Joon-ho")
    assert tc == "tt0353969" and st == "stage2_dir_fuzzy_aka"
    tc, st = matcher.match_with_director("Margaret", 2008, "Kenneth Lonergan")
    assert tc == "tt0466893" and st == "stage2_dir_exact_year4"

    # Surname-only collision must NOT match
    tc_wrong, _ = matcher.match_with_director("Some Unrelated Film", 2003, "Other Ho")
    assert tc_wrong is None


def test_process_fameboxd_and_ss_excludes_overlap(tmp_path: Path) -> None:
    cat_path, lookup_path = _build_fixture_catalog(tmp_path)
    matcher = san_mod.CatalogMatcher(cat_path, lookup_path)

    # Build minimal Fameboxd fixture
    fb_data = tmp_path / "fameboxd" / "src" / "data"
    (fb_data / "people").mkdir(parents=True)
    (fb_data / "films.json").write_text(json.dumps({
        "blowup": ["Blowup", 1966],
        "memories": ["Memories of Murder", 2003],
    }), encoding="utf-8")
    (fb_data / "people.json").write_text(json.dumps([
        {"username": "celeb1", "name": "Jane Doe", "description": "Actor", "tags": ["actor"], "followers": 100},
        {"username": "bong", "name": "Bong Joon Ho", "description": "Director", "tags": ["director"], "followers": 500},
    ]), encoding="utf-8")
    (fb_data / "people" / "celeb1.json").write_text(json.dumps({
        "entries": [
            {"s": "blowup", "d": "2024-01-01", "r": 3.5},
            {"s": "blowup", "d": "2025-02-01", "r": 4.5},  # newer rewatch wins
            {"s": "memories", "d": "2024-05-01", "r": None},
        ]
    }), encoding="utf-8")
    (fb_data / "people" / "bong.json").write_text(json.dumps({
        "entries": [{"s": "memories", "d": "2024-01-01", "r": 5.0}]
    }), encoding="utf-8")

    # Build minimal S&S 2022 fixture (headerless CSVs)
    ss_raw = tmp_path / "ss" / "2022" / "csv_raw_data"
    ss_raw.mkdir(parents=True)
    (ss_raw / "voters_2022.csv").write_text(
        "bong-joon-ho,Bong Joon-ho,bong joon ho,director,South Korea,https://example.com\n"
        "some-critic,Some Critic,some critic,critic,UK,https://example.com\n",
        encoding="utf-8",
    )
    (ss_raw / "votes_2022.csv").write_text(
        "bong-joon-ho,Director,10,Blowup,blowup,1966,Michelangelo Antonioni,michelangelo antonioni\n"
        "bong-joon-ho,Director,10,Blow-Up,blow up,1966,Michelangelo Antonioni,michelangelo antonioni\n"
        "some-critic,Critic,10,Margaret,margaret,2011,Kenneth Lonergan,kenneth lonergan\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ss_names = san_mod.load_ss_voter_names(tmp_path / "ss")
    fb_rep = san_mod.process_fameboxd(matcher, tmp_path / "fameboxd", ss_names, out_dir=out_dir)
    ss_rep = san_mod.process_sight_and_sound(matcher, tmp_path / "ss", out_dir=out_dir)
    san_mod.verify_outputs(matcher, out_dir=out_dir)

    assert fb_rep["people_kept"] == 1
    assert fb_rep["excluded_ss_overlap_count"] == 1
    entries = pl.read_parquet(out_dir / "fameboxd_entries.parquet")
    assert len(entries) == 2
    assert entries.filter(pl.col("tconst") == "tt0060176")["rating"].item() == 4.5

    assert ss_rep["matched_director_votes"] == 1  # deduplicated + critic excluded
    ss_df = pl.read_parquet(out_dir / "sight_and_sound_2022_directors.parquet")
    assert len(ss_df) == 1 and ss_df["tconst"].item() == "tt0060176"


def test_sync_repo_skips_only_valid_git_dir(tmp_path: Path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(dl_mod, "OUT_DIR", tmp_path)
    monkeypatch.setattr(dl_mod.subprocess, "run", lambda cmd, check: calls.append(cmd))

    # Partial dir without .git should be removed and re-cloned
    (tmp_path / "fameboxd").mkdir()
    dl_mod.sync_repo("fameboxd", "https://example.com/repo.git", force=False)
    assert len(calls) == 1

    # Valid dir with .git should be skipped
    (tmp_path / "fameboxd" / ".git").mkdir(parents=True)
    dl_mod.sync_repo("fameboxd", "https://example.com/repo.git", force=False)
    assert len(calls) == 1
