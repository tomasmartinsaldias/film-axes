from datetime import timedelta

import numpy as np

from ml.engine.viewer_evidence import build_viewer_evidence, history_as_of
from ml.engine.viewer_evidence.cut import cut_fact, detect_cut
from tests.test_viewer_evidence_cut import START, cat, make_history  # noqa: F401  (cat is a fixture)


def _planted(cat):
    return make_history(cat, np.random.default_rng(1), 300, cut=150, year_drop=1, rating_shift=0.7)


def test_accepted_cut_feeds_stage_and_fact(cat):
    ev = build_viewer_evidence(_planted(cat), [], cat, n_boot=50)
    assert ev.cut_date is not None and ev.cut_confirmed is False
    assert [f.id for f in ev.facts[:2]] == ["E0.summary", "E2.cut"]
    assert ev.facts[0].values["stage_rule"] == "cut"
    assert ev.facts[0].values["stage_start"] == ev.cut_date.isoformat()
    assert ev.facts[1].values["accepted"] is True and len(ev.facts) <= 120


def test_no_cut_falls_back_but_keeps_fact(cat):
    ev = build_viewer_evidence(make_history(cat, np.random.default_rng(6), 90), [], cat, n_boot=50)
    assert ev.cut_date is None
    assert ev.facts[0].values["stage_rule"] == "fallback_18m"
    assert ev.facts[1].id == "E2.cut" and ev.facts[1].values["accepted"] is False


def test_habit_only_does_not_move_stage(cat):
    h = make_history(cat, np.random.default_rng(5), 300, cut=150, stop_logging=True)
    ev = build_viewer_evidence(h, [], cat, n_boot=50)
    assert ev.cut_date is None and ev.facts[0].values["stage_rule"] == "fallback_18m"
    assert ev.facts[1].values["reason"] == "habit_only"


def test_as_of_before_cut_sees_no_future(cat):
    history = _planted(cat)
    as_of = START + timedelta(days=120)
    ev = build_viewer_evidence(history, [], cat, as_of=as_of, n_boot=50)
    assert ev.cut_date is None
    future = {h.tconst for h in history if h.watched_date and h.watched_date > as_of}
    for f in ev.facts:
        assert not future & {x.tconst for x in f.films}
        assert all(x.watched_date is None or x.watched_date <= as_of for x in f.films)
    assert len(ev.facts) <= 120
    expected = cut_fact(detect_cut(history_as_of(history, as_of), cat), history_as_of(history, as_of))
    assert ev.facts[1] == expected  # the cut was searched only in the truncated history
    assert all(c["date"] is None or c["date"] <= as_of.isoformat() for c in ev.facts[1].values.get("candidates", []))


def test_as_of_after_cut_still_finds_it(cat):
    history = _planted(cat)
    full = build_viewer_evidence(history, [], cat, n_boot=50)
    as_of = full.cut_date + timedelta(days=600)
    ev = build_viewer_evidence(history, [], cat, as_of=as_of, n_boot=50)
    assert ev.cut_date is not None and ev.cut_date <= as_of
    assert ev.facts[0].values["stage_rule"] == "cut"


def test_taste_facts_are_appended(cat):
    ev = build_viewer_evidence(_planted(cat), [], cat, n_boot=50)
    assert any(f.id.startswith("E5.taste") for f in ev.facts)
