"""Unit tests for vectorized batch_taste_profiles and ml/offline/cluster_archetypes_v2.py."""

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("sklearn")

from contracts.schemas import HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.taste_profile import batch_taste_profiles, get_context_index, load_genome_bank, taste_profile
from ml.eval.twin_profile import PersonEntry
from ml.offline.cluster_archetypes_v2 import (
    _WeightedPCA,
    _combine_motifs_collab,
    _compute_archetype_packages,
    _compute_decade_weights,
    _epoch_motif_mask,
    _evaluative_motif_mask,
    _select_k_and_fit,
    _softmax_membership,
    _warmstart_centroids_from_v2b,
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


def test_batch_taste_profiles_empty_and_single_film(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None

    empty = batch_taste_profiles(
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.int64),
        cat,
        genome=bank,
    )
    assert empty.user_ids.shape == (0,)
    assert empty.axes.shape == (0, 7)

    single_item = [HistoryItem(tconst=cat.df["tconst"][0], rating=4.0, watched_date=date(2024, 1, 1), review=None)]
    sp = taste_profile(single_item, cat, genome=bank)
    batch = batch_taste_profiles(
        np.array([99], dtype=np.int64),
        np.array([0], dtype=np.int32),
        np.array([4.0], dtype=np.float32),
        np.array([date(2024, 1, 1).toordinal()], dtype=np.int64),
        cat,
        genome=bank,
    )
    np.testing.assert_allclose(batch.axes[0], sp.axes, atol=1e-5)
    np.testing.assert_allclose(batch.motifs[0], sp.motifs, atol=1e-5)


def test_compute_archetype_packages_preserves_personas_order(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None
    ctx = get_context_index(cat)

    user_ids = np.array([1, 1, 2, 2], dtype=np.int64)
    row_idx = np.array([0, 1, 2, 3], dtype=np.int32)
    ratings_arr = np.array([4.5, 4.0, 4.5, 4.0], dtype=np.float32)
    days = np.array([738886, 738887, 738886, 738887], dtype=np.int64)
    profiles = batch_taste_profiles(user_ids, row_idx, ratings_arr, days, cat, genome=bank, context_index=ctx)
    ratings_df = pl.DataFrame({
        "user_id": user_ids,
        "tconst": [cat.df["tconst"][int(i)] for i in row_idx],
        "rating": ratings_arr,
        "timestamp": [1_700_000_000] * 4,
    })

    # Non-identity order: [1, 0] (cluster 1 -> a1, cluster 0 -> a2)
    order = np.array([1, 0])
    labels = np.array([0, 1])
    people_records = [
        {"slug": "person_for_a1", "source": "critic", "n_films": 100, "probs": [0.95, 0.05]},
        {"slug": "person_for_a2", "source": "critic", "n_films": 100, "probs": [0.05, 0.95]},
    ]
    pkgs = _compute_archetype_packages(
        order, labels, ratings_df, user_ids, row_idx, profiles, cat, bank, ctx, people_records
    )
    assert pkgs[0]["id"] == "a1"
    assert pkgs[0]["personas"][0]["slug"] == "person_for_a1"
    assert pkgs[1]["id"] == "a2"
    assert pkgs[1]["personas"][0]["slug"] == "person_for_a2"


def test_weighted_pca_and_epoch_filter(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None

    # Epoch filter: make a modified Z where column 0 is perfectly correlated with year
    from dataclasses import replace
    Z_mod = bank.Z.copy()
    years = cat.df["year"].to_numpy().astype(np.float32)
    Z_mod[:, 0] = (years - years.mean()) / max(float(years.std()), 1.0)
    bank_mod = replace(bank, Z=Z_mod)

    keep_epoch, excluded = _epoch_motif_mask(cat, bank_mod, max_abs_corr=0.30)
    assert not keep_epoch[0]
    assert any(e["tag"] == bank.tags[0] for e in excluded)

    # Weighted PCA matches unweighted shape and variance sum <= 1
    rng = np.random.default_rng(11)
    X = rng.normal(size=(50, 12))
    w = rng.uniform(0.5, 2.0, size=50)
    wpca = _WeightedPCA(n_components=4).fit(X, sample_weight=w)
    Xt = wpca.transform(X)
    assert Xt.shape == (50, 4)
    assert 0.0 < float(wpca.explained_variance_ratio_.sum()) <= 1.0001


def test_compute_decade_weights_matches_target(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    years = cat.df["year"].to_numpy()
    old_rows = np.where(years < 2000)[0][:4]
    new_rows = np.where(years >= 2000)[0][:4]
    if len(old_rows) == 0 or len(new_rows) == 0:
        pytest.skip("synthetic catalog lacks both pre-2000 and post-2000 films")

    # 3 MovieLens users: 2 old, 1 new
    user_ids = np.array([1, 2, 3], dtype=np.int64)
    row_idx = np.array([old_rows[0], old_rows[0], new_rows[0]], dtype=np.int32)
    # 2 Fameboxd people: 1 old, 1 new (50/50)
    people = [
        PersonEntry("fb_old", "fameboxd", [HistoryItem(tconst=cat.df["tconst"][int(old_rows[0])], rating=4.0, watched_date=None, review=None)]),
        PersonEntry("fb_new", "fameboxd", [HistoryItem(tconst=cat.df["tconst"][int(new_rows[0])], rating=4.0, watched_date=None, review=None)]),
    ]
    weights, report = _compute_decade_weights(user_ids, row_idx, cat, people)
    assert weights.shape == (3,)
    # Old users (2/3 -> 1/2) should get half the weight of new user (1/3 -> 1/2)
    assert np.isclose(weights[0], weights[1])
    assert weights[2] > weights[0]
    for dec, d_info in report["decades"].items():
        assert np.isclose(d_info["fameboxd_target"], d_info["movielens_after"], atol=1e-3)


def test_select_k_and_fit_people_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(19)
    centers = np.eye(4, 16)
    X = np.vstack([centers[i % 4] + rng.normal(scale=0.05, size=16) for i in range(300)])
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    # People cover clusters 0, 1, 2 (2 each) but NOT cluster 3 -> k=4 fails min_people_top1=2, k=3 passes!
    people_X = np.vstack([centers[0], centers[0], centers[1], centers[1], centers[2], centers[2]])

    monkeypatch.setattr("ml.offline.cluster_archetypes_v2.K_RANGE", range(3, 5))
    monkeypatch.setattr("ml.offline.cluster_archetypes_v2.FIT_SAMPLE_SIZE", 150)
    monkeypatch.setattr("ml.offline.cluster_archetypes_v2.STABILITY_REPS", 3)

    fit_idx = np.arange(150)
    _, _, sel = _select_k_and_fit(X, fit_idx, np.random.default_rng(42), people_X=people_X, min_people_top1=2)
    assert sel["by_k"][4]["eligible_people"] is False
    assert sel["chosen_k"] == 3


def test_evaluative_motif_mask_empty_discarded(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None
    keep, exc = _evaluative_motif_mask(bank)
    assert keep.shape == (len(bank.tags),)
    assert isinstance(exc, list)


def test_decade_weights_capped_at_max_ratio(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    years = cat.df["year"].to_numpy()
    # Pick one row from early decade and many from late decade to force a large ratio
    early_rows = np.where(years < 1995)[0]
    late_rows = np.where(years >= 2010)[0]
    if len(early_rows) == 0 or len(late_rows) == 0:
        pytest.skip("synth catalog lacks decade spread")

    # 19 users in early decade, 1 user in late decade; Fameboxd target 100% late -> raw ratio 20x
    user_ids = np.arange(1, 21, dtype=np.int64)
    row_idx = np.concatenate([
        np.full(19, int(early_rows[0]), dtype=np.int32),
        np.array([int(late_rows[0])], dtype=np.int32),
    ])
    early_tconst = str(cat.df["tconst"][int(early_rows[0])])
    fb_tconst = str(cat.df["tconst"][int(late_rows[0])])
    people = [
        PersonEntry(
            slug="fb_early",
            source="fameboxd",
            items=[HistoryItem(tconst=early_tconst, rating=4.5, watched_date=date(2024, 1, 1), review=None)],
        ),
        *[
            PersonEntry(
                slug=f"fb_late_{i}",
                source="fameboxd",
                items=[HistoryItem(tconst=fb_tconst, rating=4.5, watched_date=date(2024, 1, 1), review=None)],
            )
            for i in range(19)
        ],
    ]
    # Add one user in late decade? No, user 20 is in late decade -> raw weight is 20.0
    w_uncapped, _ = _compute_decade_weights(user_ids, row_idx, cat, people)
    assert w_uncapped.max() / w_uncapped.mean() > 5.0

    w_capped, rep = _compute_decade_weights(user_ids, row_idx, cat, people, max_weight_ratio=5.0)
    assert w_capped.max() / w_capped.mean() <= 5.0 + 1e-6
    assert rep["max_weight_ratio_cap"] == 5.0
    assert rep["max_weight_ratio_actual"] <= 5.0 + 1e-4


def test_warmstart_centroids_drops_selected_clusters() -> None:
    rng = np.random.default_rng(11)
    X_fit = rng.normal(size=(140, 16))
    X_fit = X_fit / np.linalg.norm(X_fit, axis=1, keepdims=True)
    v2b_labels = np.repeat(np.arange(14), 10)
    weights = np.ones(140, dtype=np.float64)

    centroids = _warmstart_centroids_from_v2b(X_fit, v2b_labels, weights, drop_clusters=(5, 11))
    assert centroids.shape == (12, 16)
    np.testing.assert_allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-6)


def test_combine_motifs_collab_weight_zero_is_motifs_only() -> None:
    rng = np.random.default_rng(3)
    m = rng.normal(size=(10, 8))
    c = rng.normal(size=(10, 16))
    out0 = _combine_motifs_collab(m, c, weight_collab=0.0)
    assert out0.shape == (10, 8)
    np.testing.assert_allclose(np.linalg.norm(out0, axis=1), 1.0, atol=1e-6)

    out20 = _combine_motifs_collab(m, c, weight_collab=0.20)
    assert out20.shape == (10, 24)
    np.testing.assert_allclose(np.linalg.norm(out20, axis=1), 1.0, atol=1e-6)
