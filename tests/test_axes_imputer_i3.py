"""I3 imputer matrix of train_axes_ridge (D-177): column layout and D-39 (Gold never fits the orthogonalization)."""

import numpy as np
import pytest

pytest.importorskip("sentence_transformers")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml" / "offline"))

from ml.offline.train_axes_ridge import imputer_matrix  # noqa: E402
from probe_axes_style_reception import orthogonalize_against  # noqa: E402


def test_imputer_matrix_has_i3_columns():
    rng = np.random.default_rng(0)
    n, ds, dl, dsub, dg = 12, 5, 6, 4, 3
    short, long = rng.normal(size=(n, ds)), rng.normal(size=(n, dl))
    wiki, has_wiki = rng.normal(size=(n, dl)), rng.random(n) > 0.3
    sub, has_sub = rng.normal(size=(n, dsub)), rng.random(n) > 0.3
    graph = rng.normal(size=(n, dg))
    x = imputer_matrix(short, long, wiki, has_wiki, sub, has_sub, graph, np.arange(8))
    assert x.shape == (n, ds + dl + dl + 1 + dsub + 1 + dg)
    assert np.allclose(x[:, :ds], short)
    assert np.allclose(x[:, ds + dl:ds + 2 * dl], wiki)
    assert np.array_equal(x[:, ds + 2 * dl], has_wiki)
    assert np.array_equal(x[:, ds + 2 * dl + 1 + dsub], has_sub)
    assert np.allclose(x[~has_sub, ds + 2 * dl + 1:ds + 2 * dl + 1 + dsub], 0)
    assert np.allclose(x[:, -dg:], graph)


def test_gold_rows_do_not_fit_the_orthogonalization():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(40, 8))
    target = rng.normal(size=40)
    valid = np.ones(40, bool)
    in_gold = np.zeros(40, bool)
    in_gold[:10] = True
    base, w, *_ = orthogonalize_against(emb, target, valid & ~in_gold, valid)
    emb2, target2 = emb.copy(), target.copy()
    emb2[in_gold] += 5.0
    target2[in_gold] = -target2[in_gold] * 9
    _, w2, *_ = orthogonalize_against(emb2, target2, valid & ~in_gold, valid)
    assert np.allclose(w, w2)
