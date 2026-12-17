"""Unit tests for ml/engine/taste_profile.py."""

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, HistoryItem
from ml.engine.catalog import SVD_FACTORS, load_catalog
from ml.engine.hybrid_scorer import collaborative, svd_user_vector
from ml.engine.taste_profile import load_genome_bank, taste_profile, top_motifs

N = 30


@pytest.fixture
def synth_dir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    tconsts = [f"tt{i:07d}" for i in range(N)]
    imdb_z = rng.normal(size=N).astype(np.float32)

    pl.DataFrame({
        "tconst": tconsts,
        "title": [f"Film {i}" for i in range(N)],
        "year": [1970 + (i % 6) * 10 for i in range(N)],
        "runtime_minutes": [100] * N,
        "genres": [["Drama", "Thriller"] if i % 2 == 0 else ["Comedy"] for i in range(N)],
        "director_names": [["Dir"]] * N,
        "original_language": ["en" if i < 20 else "fr" for i in range(N)],
        "poster_path": [None] * N,
        "providers": [["netflix"]] * N,
        "average_rating": (6.5 + 0.5 * imdb_z).tolist(),
        "num_votes": [10000 + i * 100 for i in range(N)],
        "movie_id": list(range(1, N + 1)),
        "num_votes_quartile": [1 + i % 4 for i in range(N)],
        **{f"ax_{a}": rng.uniform(-1, 1, N).astype(np.float32) for a in AXES},
        "imdb_z": imdb_z,
    }).write_parquet(tmp_path / "catalog_7axes.parquet")

    np.save(tmp_path / "pop_mean.npy", np.zeros(7, dtype=np.float32))

    # SVD factors
    V = rng.normal(scale=0.1, size=(N, SVD_FACTORS)).astype(np.float32)
    np.savez(tmp_path / "svd_item_factors.npz", V=V)
    (tmp_path / "svd_item_index.json").write_text(
        "[" + ", ".join(f'"{t}"' for t in tconsts) + "]",
        encoding="utf-8",
    )

    # Synthetic genome_full.npz:
    # tag_0: high oof_short, low corr with imdb_z -> kept
    # tag_1: low oof_short (0.30) -> discarded by oof_short
    # tag_2: high oof_short, high corr with imdb_z -> discarded by corr
    # tag_3: high oof_short, low corr, different scale in has_real vs ~has_real -> kept & standardized per regime
    has_real = np.array([i < 15 for i in range(N)], dtype=bool)
    t0 = rng.normal(0.5, 0.1, size=N)
    t0 = t0 - np.dot(t0 - t0.mean(), imdb_z - imdb_z.mean()) / (np.sum((imdb_z - imdb_z.mean()) ** 2) + 1e-9) * (imdb_z - imdb_z.mean())
    t1 = rng.normal(0.5, 0.1, size=N)
    # R² >> 0.25 -> discarded
    t2 = 0.5 + 0.5 * imdb_z + rng.normal(0, 0.01, size=N)
    t3 = np.where(has_real, rng.normal(0.8, 0.05, size=N), rng.normal(0.2, 0.05, size=N))
    t3 = t3 - np.dot(t3 - t3.mean(), imdb_z - imdb_z.mean()) / (np.sum((imdb_z - imdb_z.mean()) ** 2) + 1e-9) * (imdb_z - imdb_z.mean())

    values = np.stack([t0, t1, t2, t3], axis=1).astype(np.float16)
    np.savez(
        tmp_path / "genome_full.npz",
        tconst=np.array(tconsts),
        tags=np.array(["kept_a", "low_oof", "high_imdb_corr", "kept_b"]),
        values=values,
        has_real=has_real,
        oof_pearson=np.array([0.60, 0.35, 0.70, 0.55], dtype=np.float32),
        oof_pearson_short=np.array([0.55, 0.30, 0.65, 0.50], dtype=np.float32),
    )
    return tmp_path


def _sample_history() -> list[HistoryItem]:
    return [
        HistoryItem(
            tconst=f"tt{i:07d}",
            rating=4.5 if i % 2 == 0 else 2.0,
            watched_date=date(2024, 1, 1 + i),
            review=None,
            liked=(i % 4 == 0),
        )
        for i in range(12)
    ]


def test_taste_profile_shapes_determinism_and_no_nans(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None
    assert bank.tags == ("kept_a", "kept_b")
    assert bank.Z.shape == (N, 2)
    assert len(bank.discarded_by_corr) == 1
    assert bank.discarded_by_corr[0][0] == "high_imdb_corr"

    # Separate standardization in real vs imputed subsets: mean ~0 and std ~1 in each
    real_mask = np.array([i < 15 for i in range(N)])
    assert np.allclose(bank.Z[real_mask].mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(bank.Z[~real_mask].mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(bank.Z[real_mask].std(axis=0), 1.0, atol=1e-4)
    assert np.allclose(bank.Z[~real_mask].std(axis=0), 1.0, atol=1e-4)

    items = _sample_history()
    p1 = taste_profile(items, cat)
    p2 = taste_profile(items, cat)

    assert p1.axes.shape == (7,)
    assert p1.motifs.shape == (2,)
    assert p1.collab.shape == (SVD_FACTORS,)
    assert p1.context.ndim == 1 and p1.context.size > 0
    assert len(p1.context_labels) == p1.context.size

    for vec in (p1.axes, p1.motifs, p1.collab, p1.context):
        assert np.all(np.isfinite(vec))

    assert np.allclose(p1.axes, p2.axes)
    assert np.allclose(p1.motifs, p2.motifs)
    assert np.allclose(p1.collab, p2.collab)
    assert np.allclose(p1.context, p2.context)

    # Collab helper consistency with collaborative()
    u_svd = svd_user_vector(p1.user, cat)
    assert u_svd is not None and np.allclose(p1.collab, u_svd)
    assert collaborative(p1.user, cat) is not None


def test_taste_profile_mocks_without_genome_returns_empty_motifs() -> None:
    mocks_dir = Path("data/mocks")
    cat = load_catalog(mocks_dir)
    tconsts = cat.df["tconst"].to_list()[:10]
    items = [
        HistoryItem(
            tconst=t,
            rating=4.5 if i < 5 else 1.5,
            watched_date=date(2024, 2, 1 + i),
            review=None,
        )
        for i, t in enumerate(tconsts)
    ]
    prof = taste_profile(items, cat)
    assert prof.motifs.shape == (0,)
    assert prof.motif_tags == ()
    assert prof.axes.shape == (7,)
    assert prof.collab.shape == (SVD_FACTORS,)
    assert prof.context.ndim == 1 and prof.context.size > 0
    assert np.all(np.isfinite(prof.axes))
    assert np.all(np.isfinite(prof.collab))
    assert np.all(np.isfinite(prof.context))


def test_taste_profile_unrated_history_uses_choice_no_nans(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    items = [HistoryItem(tconst=f"tt{i:07d}", rating=None, watched_date=None, review=None) for i in range(6)]
    prof = taste_profile(items, cat)
    assert np.all(np.isfinite(prof.axes))
    assert np.all(np.isfinite(prof.motifs))
    assert np.all(np.isfinite(prof.context))
    assert np.linalg.norm(prof.motifs) > 0
    assert np.linalg.norm(prof.context) > 0


def test_top_motifs_dedup_synonyms_and_judgment_r2_filter(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    rng = np.random.default_rng(11)
    imdb_z = cat.df["imdb_z"].to_numpy().astype(np.float64)
    has_real = np.array([i < 15 for i in range(N)], dtype=bool)

    base = rng.normal(0.0, 1.0, size=N)
    # Two near-identical tags (corr > 0.80) -> only one should appear in top_motifs
    syn_a = base
    syn_b = base + rng.normal(0.0, 0.05, size=N)
    # Judgment tag with exact R² ~ 0.16 (< 0.25, >= 0.10) -> kept in bank, excluded from top_motifs
    iz = (imdb_z - imdb_z.mean()) / (np.std(imdb_z) + 1e-9)
    noise = rng.normal(0.0, 1.0, size=N)
    noise = noise - (np.dot(noise, iz) / N) * iz
    noise = (noise - noise.mean()) / (np.std(noise) + 1e-9)
    bad_hi = 0.40 * iz + np.sqrt(1.0 - 0.40**2) * noise
    # Sequel tag with R² < 0.10 -> kept in bank AND allowed in top_motifs
    seq_lo = rng.normal(0.0, 1.0, size=N)
    seq_lo = seq_lo - np.dot(seq_lo, imdb_z - imdb_z.mean()) / (np.sum((imdb_z - imdb_z.mean()) ** 2) + 1e-9) * (imdb_z - imdb_z.mean())

    values = np.stack([syn_a, syn_b, bad_hi, seq_lo], axis=1).astype(np.float16)
    np.savez(
        synth_dir / "genome_full.npz",
        tconst=np.array([f"tt{i:07d}" for i in range(N)]),
        tags=np.array(["teen", "teens", "bad acting", "sequel"]),
        values=values,
        has_real=has_real,
        oof_pearson=np.array([0.6, 0.6, 0.6, 0.6], dtype=np.float32),
        oof_pearson_short=np.array([0.55, 0.55, 0.55, 0.55], dtype=np.float32),
    )

    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None
    assert "bad acting" in bank.tags
    assert bank.r2_imdb[bank.tags.index("bad acting")] >= 0.10

    items = _sample_history()
    prof = taste_profile(items, cat, genome=bank)
    # Force high positive scores on syn_a, syn_b, bad_hi, seq_lo to verify ordering & filtering
    forced = prof.__class__(
        user=prof.user,
        axes=prof.axes,
        motifs=np.array([0.9, 0.85, 0.95, 0.7], dtype=np.float32),
        collab=prof.collab,
        context=prof.context,
        motif_tags=bank.tags,
        context_labels=prof.context_labels,
    )
    top = [t for t, _ in top_motifs(forced, cat, genome=bank, k=8)]
    assert "bad acting" not in top
    assert "teen" in top
    assert "teens" not in top
    assert "sequel" in top


def test_taste_profile_recency_flag(synth_dir: Path) -> None:
    cat = load_catalog(synth_dir)
    bank = load_genome_bank(synth_dir, cat)
    assert bank is not None

    items_dated = _sample_history()
    items_undated = [
        HistoryItem(
            tconst=h.tconst,
            rating=h.rating,
            watched_date=None,
            review=h.review,
            liked=h.liked,
            logged_date=h.logged_date,
        )
        for h in items_dated
    ]

    p_default = taste_profile(items_dated, cat, genome=bank)
    p_rec_true = taste_profile(items_dated, cat, genome=bank, recency=True)
    np.testing.assert_allclose(p_default.motifs, p_rec_true.motifs)
    np.testing.assert_allclose(p_default.context, p_rec_true.context)

    p_no_rec_dated = taste_profile(items_dated, cat, genome=bank, recency=False)
    p_no_rec_undated = taste_profile(items_undated, cat, genome=bank, recency=False)
    np.testing.assert_allclose(p_no_rec_dated.motifs, p_no_rec_undated.motifs)
    np.testing.assert_allclose(p_no_rec_dated.context, p_no_rec_undated.context)
    assert not np.allclose(p_default.motifs, p_no_rec_dated.motifs)
