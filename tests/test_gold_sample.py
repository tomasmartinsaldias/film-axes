"""Checks on the committed Gold Standard sample and comparison pairs (rubric quotas)."""

from collections import Counter
from pathlib import Path

import polars as pl

from contracts.schemas import AXES
from ml.offline.build_gold_sample import CELLS

CURATED = Path(__file__).resolve().parents[1] / "data" / "curated"


def test_sample_quotas():
    sample = pl.read_csv(CURATED / "gold_sample_250.csv")
    assert sample.height == sample["tconst"].n_unique() == 250
    assert sample.filter(pl.col("language") != "en").height >= 60
    assert sample.filter((pl.col("average_rating") < 6.0) & (pl.col("num_votes") >= 20_000)).height >= 35
    assert sample["num_votes"].min() >= 5000
    assert sample["year"].max() <= 2024
    assert 55 <= sample["in_tops"].sum() <= 60
    assert sample.filter(pl.col("average_rating").is_between(6.0, 6.9)).height >= 60
    types = Counter(s.split(":")[1] for s in sample["stratum"])
    for kind in ("absurd_comedy", "clockwork_thriller", "contemplative", "classic_melodrama",
                 "documentary", "expository_blockbuster"):
        assert types[kind] >= 10, kind
    for kind in ("stylized_chamber", "naturalist_epic", "mythic_comedy", "open_thriller"):
        assert types[kind] >= 8, kind


def test_no_country_fills_an_era():
    sample = pl.read_csv(CURATED / "gold_sample_250.csv")
    counts = Counter((r["country"], r["stratum"].split(":")[0]) for r in sample.iter_rows(named=True))
    assert not {k: n for k, n in counts.items() if k[0] not in ("US", "GB", None, "") and n > 5}


def test_pairs_are_disjoint_from_sample():
    sample = set(pl.read_csv(CURATED / "gold_sample_250.csv")["tconst"])
    pairs = pl.read_csv(CURATED / "gold_pairs_210.csv")
    films = set(pairs["tconst_a"]) | set(pairs["tconst_b"])
    assert not films & sample
    assert Counter(pairs["axis"]) == {axis: 30 for axis in AXES}
    assert pairs.filter(pl.col("double")).height == 35
    assert len({frozenset(p) for p in zip(pairs["axis"], pairs["tconst_a"], pairs["tconst_b"])}) == 210


def test_era_and_vote_cells():
    sample = pl.read_csv(CURATED / "gold_sample_250.csv")
    cells = Counter(
        (r["stratum"].split(":")[0], 1 if r["num_votes"] < 20_000 else 2 if r["num_votes"] < 100_000 else 3)
        for r in sample.iter_rows(named=True)
    )
    for cell, target in CELLS.items():
        assert abs(cells[cell] - target) <= 5, cell


def test_replacements_match_the_sample():
    sample = set(pl.read_csv(CURATED / "gold_sample_250.csv")["tconst"])
    swaps = pl.read_csv(CURATED / "gold_replacements.csv")
    assert set(swaps["in_tconst"]) <= sample
    assert not set(swaps["out_tconst"]) & sample
