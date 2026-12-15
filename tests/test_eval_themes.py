from datetime import date

import numpy as np
import pytest

from contracts.schemas import HistoryItem
from ml.eval.themes import Profile, compare, lanes, loved_mask, theme_score


def _item(rating, liked=False):
    return HistoryItem(tconst="tt1", rating=rating, watched_date=date(2024, 1, 1), review=None, liked=liked)


def test_loved_mask_uses_own_scale_and_hearts():
    items = [_item(5.0), _item(4.5), _item(4.0), _item(3.0), _item(3.0), _item(2.0), _item(2.0), _item(None, liked=True), _item(None)]
    assert loved_mask(items).tolist() == [True, True, False, False, False, False, False, True, False]  # p80 < 4.5
    generous = [_item(5.0)] * 8 + [_item(4.5), _item(4.5)]  # p80 = 5: 4.5 no longer counts
    assert loved_mask(generous).tolist() == [True] * 8 + [False, False]


def test_lanes_split_separate_groups_and_respect_minimum():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal([1, 0, 0], 0.05, (10, 3)))
    b = np.abs(rng.normal([0, 0, 1], 0.05, (10, 3)))
    labels = lanes(np.vstack([a, b]))
    assert len(set(labels[:10])) == 1 and len(set(labels[10:])) == 1 and labels[0] != labels[10]
    assert set(lanes(a[:6])) == {0}  # fewer than 2 x MIN_PER_LANE: one lane


def test_theme_scores_rank_the_loved_theme_first():
    pytest.importorskip("sklearn")  # carriles fits a GMM
    T = np.eye(3, dtype=np.float32)
    p = Profile(rows=np.array([0, 1]), w=np.ones(2), loved=np.array([True, False]))
    cand = np.ones(3, bool)
    for kind in ("perfil", "carriles", "item"):
        s, _ = theme_score(kind, p, T, cand)
        assert s.argmax() == 0


def test_compare_needs_gain_ci_and_long_tail():
    old = np.array([[0, 4, 1, 0]] * 20, dtype=float)
    new = old + [0, 1, 0, 0]
    assert compare({"n": new, "o": old}, "n", "o")["wins"]
    new_tail = new - [0, 0, 1, 0]
    assert not compare({"n": new_tail, "o": old}, "n", "o")["wins"]
