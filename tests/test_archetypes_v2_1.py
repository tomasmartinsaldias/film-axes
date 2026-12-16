"""Tests for archetypes v2.1 (B1+B2, D-206): contrast profile, cold-start fallback, and model calibration."""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path

import numpy as np
import pytest

from contracts.schemas import HistoryItem, ProfileView, UserVector
from ml.engine.archetypes import (
    ArchetypesV2Model,
    assign_archetypes,
    assign_archetypes_v2_1,
    assign_archetypes_v2_1_from_history,
    load_archetypes_v2_1_model,
    membership_all,
    profile_from_user,
    profile_view,
    profile_view_v2_1,
)
from ml.engine.catalog import load_catalog
from ml.engine.taste_profile import contrast_taste_profile, get_genome_bank, taste_profile
from ml.offline.archetypes_v3_paso1 import contrast_only_person_vectors
from tests.test_taste_profile import N, synth_dir  # noqa: F401


def _synthetic_v2_1_model(dir_path: Path, tags: tuple[str, ...], n_svd: int) -> Path:
    rng = np.random.default_rng(42)
    pca_components = rng.normal(size=(4, len(tags)))
    pca_mean = np.zeros(len(tags), dtype=np.float64)
    centroids = rng.normal(size=(4, 4 + n_svd))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    path = dir_path / "archetypes_v2_1_model.npz"
    np.savez(
        path,
        version=np.asarray("v2.1"),
        profile_mode=np.asarray("contrast_only"),
        cohort_min_year=np.asarray(2012, dtype=np.int64),
        min_history=np.asarray(10, dtype=np.int64),
        seed=np.asarray(42, dtype=np.int64),
        archetype_ids=np.asarray(["a1", "a2", "a3", "a4"]),
        centroids=centroids,
        pca_components=pca_components,
        pca_mean=pca_mean,
        motif_tags=np.asarray(tags),
        weight_motifs=np.asarray(0.4, dtype=np.float64),
        weight_collab=np.asarray(0.6, dtype=np.float64),
        temperature=np.asarray(0.24, dtype=np.float64),
    )
    return path


def test_contrast_taste_profile_matches_offline_and_handles_few_films(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = get_genome_bank(cat)
    assert bank is not None

    # 12 rated films with variance -> exact match with contrast_only_person_vectors
    ratings = [2.0, 4.5, 3.0, 5.0, 2.5, 4.0, 3.5, 5.0, 1.5, 4.5, 3.0, 4.0]
    items_12 = [
        HistoryItem(tconst=cat.df["tconst"][i], rating=ratings[i], watched_date=date(2024, 1, 1 + i), review=None)
        for i in range(12)
    ]
    tp = contrast_taste_profile(items_12, cat, genome=bank, coldstart_fallback="pop_mean")
    m_off, c_off = contrast_only_person_vectors(items_12, cat, bank)
    np.testing.assert_allclose(tp.motifs, m_off, atol=1e-6)
    np.testing.assert_allclose(tp.collab, c_off, atol=1e-6)

    # 5 all-positive unrated favorites -> coldstart_fallback="none" degenerates to zeros,
    # while "pop_mean" produces a valid non-zero vector
    favs_5 = [
        HistoryItem(tconst=cat.df["tconst"][i], rating=None, liked=True, watched_date=date(2024, 2, 1 + i), review=None)
        for i in range(5)
    ]
    tp_none = contrast_taste_profile(favs_5, cat, genome=bank, coldstart_fallback="none")
    assert float(np.linalg.norm(tp_none.motifs)) == 0.0
    assert float(np.linalg.norm(tp_none.collab)) == 0.0

    tp_pop = contrast_taste_profile(favs_5, cat, genome=bank, coldstart_fallback="pop_mean")
    assert float(np.linalg.norm(tp_pop.motifs)) > 0.0
    assert float(np.linalg.norm(tp_pop.collab)) > 0.0


def test_assign_archetypes_v2_1_does_not_break_v2_and_handles_coldstart(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = get_genome_bank(cat)
    assert bank is not None
    _synthetic_v2_1_model(synth_dir, bank.tags, cat.svd.shape[1])

    m = load_archetypes_v2_1_model(synth_dir)
    assert isinstance(m, ArchetypesV2Model)
    assert m.version == "v2.1"
    assert m.cohort_min_year == 2012

    # 5 all-positive favorites via assign_archetypes_v2_1_from_history
    favs_5 = [
        HistoryItem(tconst=cat.df["tconst"][i], rating=None, liked=True, watched_date=date(2024, 2, 1 + i), review=None)
        for i in range(5)
    ]
    top3 = assign_archetypes_v2_1_from_history(favs_5, cat, k=3, genome=bank, data_dir=synth_dir)
    assert len(top3) == 3
    assert abs(sum(pct for _, pct in assign_archetypes_v2_1_from_history(favs_5, cat, k=4, genome=bank, data_dir=synth_dir)) - 100.0) < 0.1

    # Explicit v2.1 via assign_archetypes
    tp_12 = contrast_taste_profile(
        [
            HistoryItem(tconst=cat.df["tconst"][i], rating=2.0 + (i % 4), watched_date=date(2024, 1, 1 + i), review=None)
            for i in range(12)
        ],
        cat,
        genome=bank,
    )
    res_a = assign_archetypes(tp_12, k=3, data_dir=synth_dir, version="v2.1")
    res_b = assign_archetypes_v2_1(tp_12, k=3, data_dir=synth_dir)
    assert res_a == res_b

    # Missing v2 model still raises FileNotFoundError; missing v2.1 model returns None softly
    with pytest.raises(FileNotFoundError):
        assign_archetypes(taste_profile(favs_5, cat, genome=bank), k=3, data_dir=synth_dir)

    empty_dir = synth_dir / "missing_v21"
    empty_dir.mkdir(exist_ok=True)
    assert load_archetypes_v2_1_model(empty_dir) is None


def test_profile_view_v2_1_with_mocks_user_vector_and_fallback(synth_dir: Path) -> None:
    import json

    cat = load_catalog(synth_dir)
    bank = get_genome_bank(cat)
    assert bank is not None

    mocks_user_path = Path("data/mocks/user_sample.json")
    if mocks_user_path.exists():
        raw_u = json.loads(mocks_user_path.read_text(encoding="utf-8"))
        # Map mock tconsts onto synth_dir catalog tconsts so the test is self-contained
        cat_tconsts = cat.df["tconst"].to_list()
        seen_mapped = cat_tconsts[: max(5, min(12, len(cat_tconsts)))]
        user = UserVector(
            u=raw_u["u"],
            source=raw_u.get("source", "import"),
            anchors_pool=seen_mapped[:3],
            seen=seen_mapped,
            ratings={t: 4.0 + (i % 2) * 0.5 for i, t in enumerate(seen_mapped)},
        )
    else:
        cat_tconsts = cat.df["tconst"].to_list()
        user = UserVector(
            u=[0.1] * 7,
            source="coldstart",
            anchors_pool=cat_tconsts[:5],
            seen=cat_tconsts[:5],
            ratings={},
        )

    # 1. Fallback to GMM when archetypes_v2_1_model.npz is absent
    empty_dir = synth_dir / "no_v21"
    empty_dir.mkdir(exist_ok=True)
    fallback_view = profile_view_v2_1(user, cat, data_dir=empty_dir)
    gmm_view = profile_view(user, cat)
    assert fallback_view.archetype.id == gmm_view.archetype.id
    assert fallback_view.archetype.membership == gmm_view.archetype.membership

    # 2. With v2.1 model present -> returns valid ProfileView with 8-or-4 membership summing to 1.0
    _synthetic_v2_1_model(synth_dir, bank.tags, cat.svd.shape[1])
    prof = profile_from_user(user, cat)
    m_all = membership_all(prof, data_dir=synth_dir, version="v2_1")
    assert abs(sum(m_all.values()) - 1.0) < 1e-6

    view = profile_view_v2_1(user, cat, data_dir=synth_dir)
    validated = ProfileView.model_validate(view.model_dump())
    assert validated.archetype.id in m_all
    assert abs(sum(validated.archetype.membership.values()) - 1.0) < 1e-6
    assert validated.critics == gmm_view.critics

    # 3. Cold-start UserVector where `seen` includes lost duel films outside `anchors_pool`
    cat_tconsts = cat.df["tconst"].to_list()
    cs_user = UserVector(
        u=[0.1] * 7,
        source="coldstart",
        anchors_pool=cat_tconsts[:3],
        seen=cat_tconsts[:10],
        ratings={},
    )
    cs_prof = profile_from_user(cs_user, cat)
    cs_expected = contrast_taste_profile(
        [HistoryItem(tconst=t, rating=None, liked=True, watched_date=None, review=None) for t in cat_tconsts[:3]],
        cat,
        genome=bank,
        coldstart_fallback="pop_mean",
    )
    np.testing.assert_allclose(cs_prof.motifs, cs_expected.motifs, atol=1e-6)


def test_v2_1_artifact_reproduces_paso1b_calibration() -> None:
    data_dir = Path(os.getenv("DATA_DIR") or "C:/dev/austral/film-axes/data/artifacts")
    model_path = data_dir / "archetypes_v2_1_model.npz"
    if not model_path.exists() or not (data_dir / "genome_full.npz").exists():
        pytest.skip("Real archetypes_v2_1_model.npz or genome_full.npz not present; skipping calibration check.")

    from ml.eval.twin_profile import _build_halves, load_population
    from ml.offline.archetypes_v3_paso1b import cohen_kappa_stats

    m = load_archetypes_v2_1_model(data_dir)
    assert m.version == "v2.1"
    assert abs(m.temperature - 0.23753) < 0.01

    cat = load_catalog(data_dir)
    bank = get_genome_bank(cat)
    assert bank is not None
    people = load_population(cat)
    kept, _, _, items_a, items_b = _build_halves(people, cat, bank, seed=42)

    top_a = [assign_archetypes_v2_1(contrast_taste_profile(it, cat, genome=bank, coldstart_fallback="none"), k=1, model=m)[0][0] for it in items_a]
    top_b = [assign_archetypes_v2_1(contrast_taste_profile(it, cat, genome=bank, coldstart_fallback="none"), k=1, model=m)[0][0] for it in items_b]
    id_to_idx = {aid: i for i, aid in enumerate(m.archetype_ids)}
    y_a = np.array([id_to_idx[x] for x in top_a], dtype=np.int64)
    y_b = np.array([id_to_idx[x] for x in top_b], dtype=np.int64)

    kappa, p_o, _ = cohen_kappa_stats(y_a, y_b, len(m.archetype_ids))
    assert abs(p_o * 100.0 - 65.77) < 0.5
    assert abs(kappa - 0.4347) < 0.01

    full_top = [assign_archetypes_v2_1_from_history(p.items, cat, k=1, genome=bank, model=m)[0][0] for p in kept]
    assert len(set(full_top)) == 8
