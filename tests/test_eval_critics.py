"""Tests for the Sanity Profile Check evaluation (ml/eval/critics.py)."""

from pathlib import Path

from ml.engine.catalog import load_catalog
from ml.eval.critics import evaluate_critics

MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"
CRITICS_DIR = Path(__file__).resolve().parents[1] / "data" / "curated" / "critics_profiles"


def test_evaluate_critics_on_mocks() -> None:
    cat = load_catalog(MOCKS_DIR)
    summary, detail = evaluate_critics(cat, CRITICS_DIR)
    assert set(summary) == {"brussat", "eric_lurio", "rob_gonsalves", "tony_medley"}
    for metrics in summary.values():
        assert 0.0 <= metrics["recall50"] <= 1.0
        assert 0.0 <= metrics["mean_rank_pct"] <= 1.0
    assert len(detail["pairwise_cosine"]) == 6
