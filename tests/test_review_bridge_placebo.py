"""Synthetic unit tests for ml.eval.review_bridge_placebo."""

from __future__ import annotations

import numpy as np

from ml.eval.review_bridge_full import mean_percentile
from ml.eval.review_bridge_placebo import (
    _evaluate_arm,
    _normalize,
    _normalize_rows,
    _paired_contrast,
    _pearson,
    _spearman,
)


def test_orthogonal_projection_and_normalization() -> None:
    u = _normalize(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert abs(float(np.linalg.norm(u)) - 1.0) < 1e-6

    mat = np.array(
        [
            [2.0, 1.0, 0.5, 3.0],
            [-1.0, 4.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    proj = mat - np.outer(mat @ u, u)
    normed = _normalize_rows(proj)

    for row_idx in (0, 1):
        assert abs(float(normed[row_idx] @ u)) < 1e-6
        assert abs(float(np.linalg.norm(normed[row_idx])) - 1.0) < 1e-6
    assert float(np.linalg.norm(normed[2])) == 0.0


def test_pearson_and_spearman_monotonic_and_tied() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_inc = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    y_dec = np.array([10.0, 8.0, 6.0, 4.0, 2.0])

    assert abs(_pearson(x, y_inc) - 1.0) < 1e-6
    assert abs(_pearson(x, y_dec) - (-1.0)) < 1e-6
    assert abs(_spearman(x, y_inc) - 1.0) < 1e-6
    assert abs(_spearman(x, y_dec) - (-1.0)) < 1e-6

    x_tied = np.array([1.0, 2.0, 2.0, 4.0])
    y_tied = np.array([10.0, 20.0, 20.0, 40.0])
    assert abs(_spearman(x_tied, y_tied) - 1.0) < 1e-6
    assert np.isnan(_pearson(np.ones(4), np.arange(4, dtype=float)))


def test_paired_contrast_sign_n_positive_and_ci() -> None:
    a = [0.05, 0.04, 0.06, 0.03, -0.01]
    b = [0.01, 0.01, 0.02, 0.01, 0.00]
    res = _paired_contrast(a, b)
    assert res["mean_diff"] > 0.0
    assert res["n_positive"] == 4
    assert res["n_critics"] == 5
    lo, hi = res["ci95"]
    assert lo <= res["mean_diff"] <= hi


def test_evaluate_arm_mean_bridge_only_is_percentile() -> None:
    motor_mat = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], dtype=np.float32)
    # Raw scores are large (> 10.0) so raw mean cannot be confused with a [0, 1] percentile.
    bridge_mat = np.array([[10.0, 20.0, 30.0, 40.0], [10.0, 40.0, 20.0, 30.0]], dtype=np.float32)
    covered_mask = [
        np.array([True, True, True, True], dtype=bool),
        np.array([True, True, True, True], dtype=bool),
    ]
    cov_fav_rows = [[2, 3], [1]]

    arm = _evaluate_arm(
        motor_mat,
        bridge_mat,
        covered_mask,
        cov_fav_rows,
        ["critic_00", "critic_01"],
        w=0.10,
    )
    expected_0 = mean_percentile(bridge_mat[0], covered_mask[0], cov_fav_rows[0])
    expected_1 = mean_percentile(bridge_mat[1], covered_mask[1], cov_fav_rows[1])
    expected_mean = 0.5 * (expected_0 + expected_1)

    for idx, expected in enumerate((expected_0, expected_1)):
        val = arm["per_critic"][idx]["mean_bridge_only"]
        assert 0.0 <= val <= 1.0
        assert abs(val - round(expected, 6)) < 1e-6

    assert 0.0 <= arm["mean_bridge_only"] <= 1.0
    assert abs(arm["mean_bridge_only"] - round(expected_mean, 6)) < 1e-6
