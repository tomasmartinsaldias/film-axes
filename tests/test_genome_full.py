import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml" / "offline"))

from build_genome_full import mask_style_and_subs, pearson_per_column  # noqa: E402
from probe_axes_style_reception import build_imputer_matrix  # noqa: E402


def test_mask_zeroes_only_style_and_subs_of_given_rows():
    d_text, d_subs, d_graph, n = 3, 2, 4, 4
    blocks = {"short": 1.0, "long": 2.0, "wiki": 3.0, "subs": 5.0, "graph": 7.0}
    x = build_imputer_matrix(
        "I3", np.full((n, d_text), blocks["short"]), np.full((n, d_text), blocks["long"]),
        np.full((n, d_text), blocks["wiki"]), np.ones(n, bool), np.full((n, d_subs), blocks["subs"]),
        np.ones(n, bool), None, None, np.full((n, d_graph), blocks["graph"]))
    out = mask_style_and_subs(x, np.array([1, 3]), d_text, d_subs)
    masked = out[[1, 3]]
    assert set(np.unique(masked)) == {0.0, blocks["short"], blocks["long"], blocks["graph"]}
    assert (masked == blocks["short"]).sum() == 2 * d_text and (masked == blocks["graph"]).sum() == 2 * d_graph
    np.testing.assert_array_equal(out[[0, 2]], x[[0, 2]])  # other rows untouched
    assert (x != 0).all()  # input not modified


def test_pearson_per_column_matches_numpy_and_flags_constant():
    rng = np.random.default_rng(0)
    truth = rng.random((50, 3))
    pred = truth + rng.normal(0, 0.1, (50, 3))
    pred[:, 2] = 0.5
    r = pearson_per_column(pred, truth)
    for k in range(2):
        assert np.isclose(r[k], np.corrcoef(pred[:, k], truth[:, k])[0, 1])
    assert np.isnan(r[2])
