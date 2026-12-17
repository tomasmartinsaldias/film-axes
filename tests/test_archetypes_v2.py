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


def test_assign_archetypes_synthetic_and_missing(synth_dir: Path, tmp_path: Path) -> None:
    from ml.engine.archetypes import assign_archetypes

    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None

    items = [
        HistoryItem(tconst=cat.df["tconst"][i], rating=4.5 if i % 2 == 0 else 2.5, watched_date=date(2024, 1, 1 + i), review=None)
        for i in range(10)
    ]
    prof = taste_profile(items, cat, genome=bank)

    with pytest.raises(FileNotFoundError, match="archetypes_v2_model.npz"):
        assign_archetypes(prof, k=3, data_dir=tmp_path)

    rng = np.random.default_rng(7)
    n_tags = len(bank.tags)
    pca_dims = 8
    collab_dim = prof.collab.shape[0]
    pca_comp = rng.normal(size=(pca_dims, n_tags))
    pca_comp /= np.linalg.norm(pca_comp, axis=1, keepdims=True)
    centroids = rng.normal(size=(8, pca_dims + collab_dim))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    np.savez(
        tmp_path / "archetypes_v2_model.npz",
        archetype_ids=np.array([f"a{i}" for i in range(1, 9)]),
        centroids=centroids,
        pca_components=pca_comp,
        pca_mean=np.zeros(n_tags, dtype=np.float64),
        motif_tags=np.array(bank.tags),
        weight_motifs=np.array(0.40, dtype=np.float64),
        weight_collab=np.array(0.60, dtype=np.float64),
        temperature=np.array(0.1186, dtype=np.float64),
    )

    top3 = assign_archetypes(prof, k=3, data_dir=tmp_path)
    assert len(top3) == 3
    assert all(isinstance(aid, str) and 0.0 <= pct <= 100.0 for aid, pct in top3)
    assert sum(pct for _, pct in top3) <= 100.0
    assert [pct for _, pct in top3] == sorted((pct for _, pct in top3), reverse=True)

    all8 = assign_archetypes(prof, k=8, data_dir=tmp_path)
    assert len(all8) == 8
    assert 99.9 <= sum(pct for _, pct in all8) <= 100.0

    assert assign_archetypes(prof, k=0, data_dir=tmp_path) == []

    from dataclasses import replace

    # Reordered motif_tags produce identical assignment
    perm = np.arange(n_tags)[::-1]
    reordered_prof = replace(
        prof,
        motifs=prof.motifs[perm],
        motif_tags=tuple(prof.motif_tags[i] for i in perm),
    )
    assert assign_archetypes(reordered_prof, k=3, data_dir=tmp_path) == top3

    # Edge cases: empty motifs, no motif overlap, zero-norm profile, collab dimension mismatch
    with pytest.raises(ValueError, match="empty"):
        assign_archetypes(replace(prof, motifs=np.empty(0, dtype=np.float32), motif_tags=()), data_dir=tmp_path)
    with pytest.raises(ValueError, match="No overlap"):
        assign_archetypes(replace(prof, motif_tags=tuple(f"__other_{i}" for i in range(n_tags))), data_dir=tmp_path)
    with pytest.raises(ValueError, match="zero norm"):
        assign_archetypes(
            replace(prof, motifs=np.zeros(n_tags, dtype=np.float32), collab=np.zeros(collab_dim, dtype=np.float32)),
            data_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="Collab dimension mismatch"):
        assign_archetypes(replace(prof, collab=np.zeros(collab_dim + 1, dtype=np.float32)), data_dir=tmp_path)


def test_archetypes_v2_yaml_structure() -> None:
    import yaml

    yaml_path = Path(__file__).resolve().parents[1] / "data" / "curated" / "archetypes_v2.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    archs = data["archetypes"]
    assert [a["id"] for a in archs] == [f"a{i}" for i in range(1, 9)]
    by_id = {a["id"]: a for a in archs}
    for aid in ("a6", "a8"):
        assert "con fuerte sesgo hacia películas de los 90" in by_id[aid]["description"]
    for a in archs:
        assert a["name"]
        assert a["description"]
        assert len(a["motifs"]) > 0


def test_assign_archetypes_reproduces_d189_calibration() -> None:
    import json
    import os
    from ml.engine.archetypes import assign_archetypes, load_archetypes_v2_model
    from ml.eval.twin_profile import _build_halves, load_population

    candidates = [
        Path(os.getenv("DATA_DIR")) if os.getenv("DATA_DIR") else None,
        Path(__file__).resolve().parents[1] / "data" / "artifacts",
        Path(__file__).resolve().parents[1] / "data" / "artifacts",
    ]
    data_dir = next((p for p in candidates if p is not None and (p / "archetypes_v2_model.npz").exists()), None)
    if data_dir is None:
        pytest.skip("data/artifacts/archetypes_v2_model.npz not available")
    ref_path = data_dir / "probes" / "archetypes_v2" / "archetypes_v2.json"
    if not ref_path.exists():
        pytest.skip("archetypes_v2.json reference not available")

    cat = load_catalog(data_dir)
    bank = load_genome_bank(data_dir, cat)
    assert bank is not None
    model = load_archetypes_v2_model(data_dir)
    ref = json.loads(ref_path.read_text(encoding="utf-8"))

    # Fixed subset: people referenced in archetypes_v2.json personas + full N=111 twin calibration
    pop = load_population(cat)
    pop_by_slug = {p.slug: p for p in pop}
    ref_pairs: list[tuple[str, str, float]] = [
        (p["slug"], a["id"], float(p["membership"]))
        for a in ref["archetypes"]
        for p in a["personas"]
    ]
    assert len(ref_pairs) > 0
    for slug, aid, ref_mem in ref_pairs:
        full_prof = taste_profile(pop_by_slug[slug].items, cat, genome=bank)
        assigned = dict(assign_archetypes(full_prof, k=8, model=model))
        # Tolerance 0.02 pp accounts only for 4-decimal JSON rounding in archetypes_v2.json
        # and 2-decimal percentage rounding in assign_archetypes.
        assert abs(assigned[aid] - ref_mem * 100.0) <= 0.02

    # Reproduce D-189 twin calibration metrics on the full N=111 population
    kept, prof_a, prof_b, _, _ = _build_halves(pop, cat, bank, seed=42)
    assert len(kept) == int(ref["calibration"]["n_people"])
    top1_agree = 0
    top3_agree = 0
    p_a_on_top_b: list[float] = []
    for pa, pb in zip(prof_a, prof_b):
        all_a = dict(assign_archetypes(pa, k=8, model=model))
        top3_a = [aid for aid, _ in assign_archetypes(pa, k=3, model=model)]
        top1_b = assign_archetypes(pb, k=1, model=model)[0][0]
        if top3_a[0] == top1_b:
            top1_agree += 1
        if top1_b in top3_a:
            top3_agree += 1
        p_a_on_top_b.append(all_a[top1_b] / 100.0)

    assert abs(top1_agree / len(kept) - float(ref["calibration"]["top1_agreement"])) <= 1e-3
    assert abs(top3_agree / len(kept) - float(ref["calibration"]["top3_agreement"])) <= 1e-3
    assert abs(float(np.mean(p_a_on_top_b)) - float(ref["calibration"]["mean_pA_on_topB"])) <= 1e-3


def test_profile_view_v2_synthetic_and_fallbacks(synth_dir: Path) -> None:
    import yaml
    from contracts.schemas import ProfileView
    from ml.engine.archetypes import profile_view
    from ml.engine.letterboxd_parser import user_from_history

    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None

    items = [
        HistoryItem(
            tconst=cat.df["tconst"][i],
            rating=4.5 if i % 2 == 0 else 2.5,
            watched_date=date(2018 + i % 7, 1, 1 + i),
            review=None,
            liked=(i % 3 == 0),
        )
        for i in range(12)
    ]
    user = user_from_history(items, [], cat)

    # Without archetypes_v2_model.npz -> smooth fallback to GMM (stub)
    gmm_view = profile_view(user, cat, history=items)
    assert isinstance(gmm_view, ProfileView)
    assert gmm_view.archetype.id == "stub"

    # Write synthetic archetypes_v2_model.npz into synth_dir
    rng = np.random.default_rng(11)
    n_tags = len(bank.tags)
    pca_dims = 8
    collab_dim = cat.svd.shape[1]
    pca_comp = rng.normal(size=(pca_dims, n_tags))
    pca_comp /= np.linalg.norm(pca_comp, axis=1, keepdims=True)
    centroids = rng.normal(size=(8, pca_dims + collab_dim))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    np.savez(
        synth_dir / "archetypes_v2_model.npz",
        archetype_ids=np.array([f"a{i}" for i in range(1, 9)]),
        centroids=centroids,
        pca_components=pca_comp,
        pca_mean=np.zeros(n_tags, dtype=np.float64),
        motif_tags=np.array(bank.tags),
        weight_motifs=np.array(0.40, dtype=np.float64),
        weight_collab=np.array(0.60, dtype=np.float64),
        temperature=np.array(0.1186, dtype=np.float64),
    )

    pv_hist = profile_view(user, cat, history=items)
    assert isinstance(pv_hist, ProfileView)
    assert set(pv_hist.archetype.membership.keys()) == {f"a{i}" for i in range(1, 9)}
    assert sum(pv_hist.archetype.membership.values()) == pytest.approx(1.0, abs=1e-6)
    assert pv_hist.archetype.id == max(pv_hist.archetype.membership, key=pv_hist.archetype.membership.__getitem__)

    yaml_raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "data" / "curated" / "archetypes_v2.yaml").read_text(encoding="utf-8")
    )
    by_id = {a["id"]: a for a in yaml_raw["archetypes"]}
    assert pv_hist.archetype.name == by_id[pv_hist.archetype.id]["name"]
    assert pv_hist.archetype.description == by_id[pv_hist.archetype.id]["description"]

    # History assignment ignores recency (weights=1 even when watched_date spans years)
    items_undated = [
        HistoryItem(tconst=h.tconst, rating=h.rating, watched_date=None, review=None, liked=h.liked)
        for h in items
    ]
    pv_undated = profile_view(user, cat, history=items_undated)
    for aid in pv_hist.archetype.membership:
        assert pv_hist.archetype.membership[aid] == pytest.approx(pv_undated.archetype.membership[aid], abs=1e-6)

    # UserVector-only path (no history) also returns valid v2 ProfileView
    pv_user = profile_view(user, cat)
    assert isinstance(pv_user, ProfileView)
    assert set(pv_user.archetype.membership.keys()) == {f"a{i}" for i in range(1, 9)}
    assert sum(pv_user.archetype.membership.values()) == pytest.approx(1.0, abs=1e-6)

    # Missing SVD factors -> fallback to GMM
    cat_no_svd = load_catalog(synth_dir)
    cat_no_svd.svd[:] = 0.0
    assert profile_view(user, cat_no_svd, history=items).archetype.id == "stub"

    # Missing genome_full.npz -> fallback to GMM
    (synth_dir / "genome_full.npz").unlink()
    cat_no_genome = load_catalog(synth_dir)
    assert profile_view(user, cat_no_genome, history=items).archetype.id == "stub"


def test_profile_view_v2_real_artifact() -> None:
    import os
    from contracts.schemas import ProfileView
    from ml.engine.archetypes import profile_view
    from ml.engine.letterboxd_parser import user_from_history

    candidates = [
        Path(os.getenv("DATA_DIR")) if os.getenv("DATA_DIR") else None,
        Path(__file__).resolve().parents[1] / "data" / "artifacts",
        Path(__file__).resolve().parents[1] / "data" / "artifacts",
    ]
    data_dir = next((p for p in candidates if p is not None and (p / "archetypes_v2_model.npz").exists()), None)
    if data_dir is None:
        pytest.skip("data/artifacts/archetypes_v2_model.npz not available")

    cat = load_catalog(data_dir)
    tconsts = cat.df.filter(cat.df["num_votes"] >= 50_000)["tconst"].head(30).to_list()
    history = [
        HistoryItem(
            tconst=t,
            rating=4.5 if i % 3 == 0 else 3.0,
            watched_date=date(2021, 1, 1),
            review=None,
            liked=(i % 3 == 0),
        )
        for i, t in enumerate(tconsts)
    ]
    user = user_from_history(history, [], cat)

    for pv in (profile_view(user, cat, history=history), profile_view(user, cat)):
        assert isinstance(pv, ProfileView)
        assert set(pv.archetype.membership.keys()) == {f"a{i}" for i in range(1, 9)}
        assert sum(pv.archetype.membership.values()) == pytest.approx(1.0, abs=1e-6)
