"""Unit tests for ml/eval/review_bridge_full.py (no network, no GPU, no real artifacts)."""

from __future__ import annotations

import numpy as np
import pytest

from ml.eval.review_bridge_full import (
    bootstrap_ci,
    build_contrastive_user_vector,
    loo_centered_movie_vectors,
    match_unique_titles,
    mean_percentile,
    passes_d161,
)


def test_passes_d161_and_bootstrap_ci() -> None:
    # Passes: mean >= 0.005 and lower bound > 0
    passing = [0.008 + 0.001 * (i % 3) for i in range(30)]
    res_pass = passes_d161(passing)
    assert res_pass["passes_d161"] is True
    assert res_pass["mean_delta_covered"] >= 0.005
    assert res_pass["ci95"][0] > 0.0

    # Fails: CI > 0 but mean < 0.005
    too_small = [0.002, 0.003] * 15
    res_small = passes_d161(too_small)
    assert res_small["passes_d161"] is False
    assert res_small["ci95"][0] > 0.0
    assert res_small["mean_delta_covered"] < 0.005

    # Fails: mean >= 0.005 but CI crosses 0
    noisy = [-0.03] * 10 + [0.03] * 20
    res_noisy = passes_d161(noisy)
    assert res_noisy["mean_delta_covered"] >= 0.005
    lo, hi = bootstrap_ci(noisy)
    assert lo <= 0.0 < hi
    assert res_noisy["passes_d161"] is False


def test_loo_centered_movie_vectors_excludes_critic_and_centers() -> None:
    # 3 movies, 2D embeddings; critic reviewed movie 0 and movie 1
    sum_emb = np.array(
        [
            [6.0, 2.0],  # 6 reviews (1 from critic: [1.0, 2.0], 5 from others: sum [5.0, 0.0] -> mean [1.0, 0.0])
            [1.0, 6.0],  # 6 reviews (1 from critic: [1.0, 1.0], 5 from others: sum [0.0, 5.0] -> mean [0.0, 1.0])
            [5.0, 5.0],  # 5 reviews (0 from critic -> mean [1.0, 1.0])
        ],
        dtype=np.float32,
    )
    cnt = np.array([6, 6, 5], dtype=np.int32)
    critic_row_idx = np.array([0, 1], dtype=np.int32)
    critic_embs = np.array([[1.0, 2.0], [1.0, 1.0]], dtype=np.float32)
    covered_mask = np.array([True, True, True])

    v_loo, mu = loo_centered_movie_vectors(sum_emb, cnt, critic_row_idx, critic_embs, covered_mask)
    expected_means = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    expected_mu = expected_means.mean(axis=0)
    np.testing.assert_allclose(mu, expected_mu, atol=1e-6)

    expected_centered = expected_means - expected_mu
    expected_normed = expected_centered / np.linalg.norm(expected_centered, axis=1, keepdims=True)
    np.testing.assert_allclose(v_loo, expected_normed, atol=1e-6)
    # Every vector in v_loo must be L2-normalized
    np.testing.assert_allclose(np.linalg.norm(v_loo, axis=1), np.ones(3), atol=1e-6)


def test_build_contrastive_user_vector_other_vs_fallback() -> None:
    mu_movies = np.array([0.0, 1.0], dtype=np.float32)
    loved = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    other_many = np.array([[0.0, 1.0]] * 10, dtype=np.float32)

    # With >= 10 other reviews: v_loved - mean(other) = [1, -1] normalized
    embs_many = np.vstack([loved, other_many])
    flags_many = [True, True] + [False] * 10
    v_many = build_contrastive_user_vector(embs_many, flags_many, mu_movies, min_other=10)
    assert v_many is not None
    np.testing.assert_allclose(v_many, np.array([1.0, -1.0]) / np.sqrt(2.0), atol=1e-6)

    # With < 10 other reviews: fallback to v_loved - mu_movies
    other_few = np.array([[0.5, 0.5]] * 3, dtype=np.float32)
    embs_few = np.vstack([loved, other_few])
    flags_few = [True, True] + [False] * 3
    v_few = build_contrastive_user_vector(embs_few, flags_few, np.array([0.0, 2.0], dtype=np.float32), min_other=10)
    assert v_few is not None
    expected = np.array([1.0, -2.0], dtype=np.float32)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(v_few, expected, atol=1e-6)


def test_match_unique_titles_discards_homonyms() -> None:
    titles = ["The Matrix", "Suspiria", "Suspiria", "Stalker", None]
    tconsts = ["tt0133093", "tt0076786", "tt1034415", "tt0079944", "tt9999999"]
    mapping = match_unique_titles(titles, tconsts, lambda s: s.strip().lower())
    assert mapping == {"the matrix": "tt0133093", "stalker": "tt0079944"}
    assert "suspiria" not in mapping


def test_mean_percentile_random_and_perfect() -> None:
    mask = np.array([True, True, True, True])
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    # Top item: 3 items < 0.4, 1 tie (self) -> 3/4 + 0.5/4 = 0.875
    assert mean_percentile(scores, mask, [3]) == pytest.approx(0.875)
    # Average over all items equals 0.5
    assert mean_percentile(scores, mask, [0, 1, 2, 3]) == pytest.approx(0.5)
