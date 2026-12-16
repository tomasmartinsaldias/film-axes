"""Unit tests for vectorized batch_taste_profiles and ml/offline/cluster_archetypes_v2.py."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from contracts.schemas import HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.taste_profile import batch_taste_profiles, load_genome_bank, taste_profile
from ml.offline.cluster_archetypes_v2 import (
    _combine_motifs_collab,
    _select_k_and_fit,
    _softmax_membership,
    build_review_html,
)
from tests.test_taste_profile import N, synth_dir  # noqa: F401


def test_batch_taste_profiles_matches_single_user(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None

    rng = np.random.default_rng(123)
    user_ids = []
    row_idx = []
    ratings = []
    days = []
    single_profiles = []

    for uid in (10, 20, 30):
        chosen_rows = sorted(rng.choice(N, size=12, replace=False).tolist())
        items = []
        for idx_in_u, r in enumerate(chosen_rows):
            rating = float(rng.choice([2.0, 3.0, 4.0, 4.5, 5.0]))
            d = date(2024, 1, 1 + idx_in_u)
            user_ids.append(uid)
            row_idx.append(r)
            ratings.append(rating)
            days.append(d.toordinal())
            items.append(HistoryItem(tconst=cat.df["tconst"][r], rating=rating, watched_date=d, review=None))
        single_profiles.append(taste_profile(items, cat, genome=bank))

    batch = batch_taste_profiles(
        np.array(user_ids, dtype=np.int64),
        np.array(row_idx, dtype=np.int32),
        np.array(ratings, dtype=np.float32),
        np.array(days, dtype=np.int64),
        cat,
        genome=bank,
        chunk_size=2,
    )

    assert batch.user_ids.tolist() == [10, 20, 30]
    for i, sp in enumerate(single_profiles):
        np.testing.assert_allclose(batch.axes[i], sp.axes, atol=1e-5)
        np.testing.assert_allclose(batch.motifs[i], sp.motifs, atol=1e-5)
        np.testing.assert_allclose(batch.collab[i], sp.collab, atol=1e-5)
        np.testing.assert_allclose(batch.context[i], sp.context, atol=1e-5)


def test_softmax_membership_and_select_k(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    centers = rng.normal(size=(4, 16))
    X_m = np.vstack([centers[i % 4] + rng.normal(scale=0.1, size=16) for i in range(400)])
    X_c = rng.normal(size=(400, 8))
    X = _combine_motifs_collab(X_m, X_c)

    monkeypatch.setattr("ml.offline.cluster_archetypes_v2.K_RANGE", range(3, 5))
    monkeypatch.setattr("ml.offline.cluster_archetypes_v2.FIT_SAMPLE_SIZE", 200)
    monkeypatch.setattr("ml.offline.cluster_archetypes_v2.STABILITY_REPS", 3)

    fit_idx = np.arange(200)
    model, labels, sel = _select_k_and_fit(X, fit_idx, np.random.default_rng(42))
    assert sel["chosen_k"] in (3, 4)
    assert len(labels) == 400
    assert model.cluster_centers_.shape[0] == sel["chosen_k"]

    p = _softmax_membership(X[:10], model.cluster_centers_, T=0.2)
    assert p.shape == (10, sel["chosen_k"])
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)


def test_build_review_html_self_contained() -> None:
    artifact = {
        "archetypes": [
            {
                "id": "a1",
                "size": 1000,
                "share": 0.25,
                "name": "Cine de Prueba",
                "description": "Primera frase. Segunda frase.",
                "motifs": [{"tag": "noir", "lift": 0.42}],
                "typical_films": [
                    {"title": "Film A", "year": 1995, "language": "en", "lift": 2.5, "poster_url": None}
                ],
                "varied_films": [
                    {"title": "Film B", "year": 1962, "language": "ja", "lift": 2.1, "poster_url": None}
                ],
                "context": {
                    "top_decades": [{"label": "1990", "delta": 0.05}],
                    "top_languages": [{"label": "en", "delta": 0.03}],
                },
                "personas": [{"slug": "critic_1", "membership": 0.41}],
            }
        ]
    }
    page = build_review_html(artifact)
    assert "localStorage.getItem" in page
    assert "try {" in page
    assert "Copiar respuestas" in page
    assert "Cine de Prueba" in page
