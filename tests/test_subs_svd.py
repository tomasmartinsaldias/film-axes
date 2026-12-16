"""Tests for OPUS subtitle TF-IDF+SVD block and 4-block Kernels (D-162)."""

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ml.offline.build_subs_svd import extract_subtitle_text
from ml.offline.train_axes_ridge import ALPHAS, Kernels


def test_extract_subtitle_text_strips_tags_sdh_and_meta():
    raw = """<?xml version="1.0" encoding="utf-8"?>
<document id="1">
  <s id="1">
    <time id="T1S" value="00:00:01,000" />
    [SIGHS] Hello &amp; welcome.
  </s>
  <s id="2">
    (LAUGHING) ♪ Soft music ♪ No, wait!
    <time id="T1E" value="00:00:04,000" />
  </s>
  <s id="3">
    ♪ Unclosed note
  </s>
  <meta>
    <subtitle><blocks>3</blocks></subtitle>
  </meta>
  <s id="99">Should not be included</s>
</document>"""
    cleaned = extract_subtitle_text(raw)
    assert cleaned == "Hello & welcome. No, wait!"
    assert "SIGHS" not in cleaned
    assert "LAUGHING" not in cleaned
    assert "Soft music" not in cleaned
    assert "Should not be included" not in cleaned


def _make_synthetic_blocks(n: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    b1 = rng.normal(size=(n, 21))
    b2 = rng.normal(size=(n, 60))
    b3 = rng.normal(size=(n, 10))
    sub = rng.normal(size=(n, 16))
    has_sub = np.array([i % 3 != 0 for i in range(n)], dtype=bool)
    y = rng.uniform(-1, 1, size=n)
    return [b1, b2, b3], sub, has_sub, y


def test_kernels_w4_zero_matches_baseline():
    blocks, sub, has_sub, y = _make_synthetic_blocks()
    fit_rows = np.arange(8)
    eval_rows = np.arange(8, 12)

    k_base = Kernels(blocks, blocks)
    k_subs = Kernels(blocks, blocks, sub, sub, has_sub, has_sub)

    pred_base = k_base.predict((10.0, 0.3, 0.01), fit_rows, eval_rows, y)
    pred_subs_zero = k_subs.predict((10.0, 0.3, 0.01, 0.0), fit_rows, eval_rows, y)

    assert pred_base.shape == (len(eval_rows), len(ALPHAS))
    assert np.allclose(pred_base, pred_subs_zero, atol=1e-12)


def test_kernels_missing_mask_zeroes_sub_values():
    blocks, sub, has_sub, y = _make_synthetic_blocks()
    fit_rows = np.arange(8)
    eval_rows = np.arange(8, 12)

    sub_perturbed = sub.copy()
    sub_perturbed[~has_sub] = 9999.0

    k1 = Kernels(blocks, blocks, sub, sub, has_sub, has_sub)
    k2 = Kernels(blocks, blocks, sub_perturbed, sub_perturbed, has_sub, has_sub)

    p1 = k1.predict((10.0, 0.3, 0.01, 0.2), fit_rows, eval_rows, y)
    p2 = k2.predict((10.0, 0.3, 0.01, 0.2), fit_rows, eval_rows, y)
    assert np.allclose(p1, p2, atol=1e-12)


def test_kernels_fold_only_standardization():
    blocks, sub, has_sub, y = _make_synthetic_blocks(n=14, seed=7)
    fit_rows = np.arange(8)
    eval_rows = np.arange(8, 11)
    outside_rows = np.arange(11, 14)

    sub_perturbed = sub.copy()
    sub_perturbed[outside_rows] = 12345.0  # outside fit_rows and eval_rows

    k1 = Kernels(blocks, blocks, sub, sub, has_sub, has_sub)
    k2 = Kernels(blocks, blocks, sub_perturbed, sub_perturbed, has_sub, has_sub)

    p1 = k1.predict((1.0, 1.0, 0.01, 1.0), fit_rows, eval_rows, y)
    p2 = k2.predict((1.0, 1.0, 0.01, 1.0), fit_rows, eval_rows, y)
    assert np.allclose(p1, p2, atol=1e-12)


def test_kernels_all_missing_subs_in_fold_no_nan():
    blocks, sub, has_sub, y = _make_synthetic_blocks(n=10, seed=3)
    has_sub[:] = False
    fit_rows = np.arange(6)
    eval_rows = np.arange(6, 10)

    k_subs = Kernels(blocks, blocks, sub, sub, has_sub, has_sub)
    pred = k_subs.predict((10.0, 0.3, 0.01, 1.0), fit_rows, eval_rows, y)
    assert np.isfinite(pred).all()


def test_build_subs_svd_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("sklearn")
    import ml.offline.build_subs_svd as mod

    data_dir = tmp_path / "data"
    (data_dir / "artifacts").mkdir(parents=True)
    subs_dir = data_dir / "cache" / "subs_opus2024"
    subs_dir.mkdir(parents=True)

    curated = tmp_path / "curated"
    curated.mkdir()
    pl.DataFrame({"tconst": ["tt0001"]}).write_csv(curated / "gold_standard_250.csv")
    pl.DataFrame({"tconst": ["tt0002"]}).write_csv(curated / "gold_extra_250_labels.csv")

    tconsts = [f"tt{i:04d}" for i in range(1, 13)]
    votes = [1000 - i * 10 for i in range(12)]
    pl.DataFrame({"tconst": tconsts, "num_votes": votes}).write_parquet(
        data_dir / "artifacts" / "catalog_base.parquet"
    )

    vocab_lines = [
        "cinema camera lens light shadow frame",
        "dialogue silence room window street night",
        "memory dream mirror time water ocean",
        "city train station rain coat coffee",
        "music piano stage theater curtain voice",
        "forest river mountain wind fire stone",
    ]
    for i, t in enumerate(tconsts[:-2]):  # last 2 have no subtitle file
        line = vocab_lines[i % len(vocab_lines)]
        xml = f'<document><s id="1">{line} {t}</s><meta /></document>'
        with gzip.open(subs_dir / f"{t}.xml.gz", "wt", encoding="utf-8") as fh:
            fh.write(xml)

    monkeypatch.setattr(mod, "CURATED", curated)
    monkeypatch.setattr(mod, "MIN_DF", 1)
    monkeypatch.setattr(mod, "N_COMPONENTS", 4)
    monkeypatch.setattr(mod, "FIT_TOP_K", 8)

    out_path = mod.build_subs_svd(data_dir, force=True)
    assert out_path.exists()

    with np.load(out_path) as data:
        assert data["tconsts"].tolist() == tconsts
        vectors = data["vectors"]
        has_sub = data["has_sub"]
        meta = json.loads(str(data["meta_json"]))

    assert vectors.dtype == np.float32
    assert vectors.shape == (12, 4)
    assert has_sub.dtype == bool
    assert has_sub.sum() == 10
    assert not has_sub[-1] and not has_sub[-2]
    assert np.allclose(vectors[~has_sub], 0.0)
    norms = np.linalg.norm(vectors[has_sub], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert meta["n_fit"] == 8  # excluded tt0001 and tt0002 from the 10 available
