"""Unit tests for ml/offline/probe_axes_style_reception.py (D-164)."""

import subprocess
import sys

import numpy as np
import pytest

from ml.offline.probe_axes_style_reception import (
    ProbeKernels,
    clean_aggregator_mentions,
    extract_wiki_style_rec,
    orthogonalize_against,
)


def test_clean_aggregator_mentions():
    text = (
        "The film uses long tracking shots. "
        "On Rotten Tomatoes, it holds an approval rating of 94% based on 200 reviews. "
        "Metacritic assigned a weighted average score of 82 out of 100. "
        "Audiences polled by CinemaScore gave it an A-. "
        "It received an 8.5/10 average rating in Sight & Sound. "
        "Critics praised its austere pacing and chiaroscuro lighting."
    )
    cleaned = clean_aggregator_mentions(text)
    assert "tracking shots" in cleaned
    assert "chiaroscuro lighting" in cleaned
    assert "Rotten Tomatoes" not in cleaned
    assert "Metacritic" not in cleaned
    assert "CinemaScore" not in cleaned
    assert "94%" not in cleaned
    assert "8.5/10" not in cleaned
    assert "average rating" not in cleaned
    assert "approval rating" not in cleaned


def test_extract_wiki_style_rec_ordering_and_exclusions():
    sections = {
        "Plot": "A plot summary that should not be included.",
        "Box office": "It grossed $500 million worldwide.",
        "Awards and nominations": "Won 3 Oscars.",
        "Critical reception": "Critics praised the slow burn. Rotten Tomatoes gave it 88%.",
        "Themes and style": "The cinematography evokes German Expressionism.",
    }
    out = extract_wiki_style_rec(sections)
    assert "Plot" not in out
    assert "$500 million" not in out
    assert "Oscars" not in out
    assert "88%" not in out
    assert out.index("German Expressionism") < out.index("slow burn")


def test_orthogonalize_against_d39():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    n, d = 120, 32
    emb = rng.normal(size=(n, d))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    target = 2.0 * emb[:, 0] - 1.5 * emb[:, 1] + 0.1 * rng.normal(size=n)
    fit_mask = np.zeros(n, dtype=bool)
    fit_mask[:80] = True
    valid_mask = np.ones(n, dtype=bool)
    valid_mask[-10:] = False
    emb[~valid_mask] = 0.0

    proj, w, r_raw, r_perp = orthogonalize_against(emb, target, fit_mask, valid_mask)
    assert r_raw > 0.5
    assert abs(r_perp) < 1e-6
    assert np.allclose(proj[~valid_mask], 0.0)
    norms = np.linalg.norm(proj[valid_mask], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert np.all(np.abs(proj[valid_mask] @ w) < 1e-6)


def test_probe_kernels_chunking_matches_predict():
    rng = np.random.default_rng(123)
    n_fit, n_eval = 25, 10
    n_tot = n_fit + n_eval
    b1 = rng.normal(size=(n_tot, 8))
    b2 = rng.normal(size=(n_tot, 6))
    meta = rng.normal(size=(n_tot, 4))
    sub = rng.normal(size=(n_tot, 5))
    has_sub = rng.random(n_tot) > 0.3
    y = rng.normal(size=n_tot)

    fit_rows = np.arange(n_fit)
    eval_rows = np.arange(n_fit, n_tot)
    kernels = ProbeKernels(
        dense_train=[b1, b2],
        dense_eval=[b1, b2],
        meta_train=meta,
        meta_eval=meta,
        masked_blocks=[(sub, sub, has_sub, has_sub)],
        weight_grids=[[1.0, 10.0], [0.5], [0.01], [0.0, 0.2, 1.0]],
    )
    assert len(kernels.combos) == 6
    preds_chunk2 = kernels.predict_all(fit_rows, eval_rows, y, batch_size=2)
    preds_cpu = kernels.predict_all(fit_rows, eval_rows, y, batch_size=2, force_cpu=True)
    assert preds_chunk2.shape == (6, n_eval, 19)
    assert np.allclose(preds_chunk2, preds_cpu, atol=1e-8)
    for idx, combo in enumerate(kernels.combos):
        single = kernels.predict(combo, fit_rows, eval_rows, y)
        assert np.allclose(preds_chunk2[idx], single, atol=1e-8)


def test_lazy_imports_no_heavy_modules_on_import():
    code = (
        "import sys; import ml.offline.probe_axes_style_reception; "
        "loaded = [m for m in ('torch', 'sklearn', 'sentence_transformers') if m in sys.modules]; "
        "assert not loaded, f'Heavy modules loaded at import: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
