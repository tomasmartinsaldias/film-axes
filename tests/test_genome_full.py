import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml" / "offline"))

from build_genome_full import mask_style_and_subs, pearson_per_column  # noqa: E402


def test_mask_zeroes_only_style_and_subs_of_given_rows():
    d_text, d_subs, d_graph = 3, 2, 4
    width = 3 * d_text + 1 + d_subs + 1 + d_graph
    x = np.arange(4 * width, dtype=float).reshape(4, width) + 1.0
    out = mask_style_and_subs(x, np.array([1, 3]), d_text, d_subs)
    start, stop = 2 * d_text, 3 * d_text + 1 + d_subs + 1
    assert (out[[1, 3], start:stop] == 0).all()
    np.testing.assert_array_equal(out[[1, 3], :start], x[[1, 3], :start])  # short and long kept
    np.testing.assert_array_equal(out[[1, 3], stop:], x[[1, 3], stop:])  # crew graph kept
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
