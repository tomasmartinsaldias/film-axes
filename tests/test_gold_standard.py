import polars as pl

from contracts.schemas import AXES
from ml.offline.build_gold_sample import CURATED


def test_gold_standard_covers_the_sample_within_range():
    gold = pl.read_csv(CURATED / "gold_standard_250.csv")
    sample = pl.read_csv(CURATED / "gold_sample_250.csv")
    assert gold.columns == ["tconst", "title", "year", "stratum", *[f"ax_{a}" for a in AXES], "notes"]
    assert gold["tconst"].to_list() == sample["tconst"].to_list()
    for axis in AXES:
        assert gold[f"ax_{axis}"].null_count() == 0
        assert gold[f"ax_{axis}"].min() >= -1 and gold[f"ax_{axis}"].max() <= 1
