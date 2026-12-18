import dataclasses
from datetime import timedelta
from pathlib import Path

import numpy as np

from ml.engine.review_words import load_background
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


MOCKS = Path(__file__).resolve().parents[1] / "data" / "mocks"
REVIEW = "Una mirada llena de esperanza y poesía sobre el alma, con ternura y asombro ante la vida y el tiempo. "


def _with_reviews(cat, n_loved=20):
    history = make_history(cat, np.random.default_rng(2), 90)
    return [dataclasses.replace(h, rating=5.0, review=REVIEW * 2, liked=True) if i < n_loved
            else dataclasses.replace(h, rating=2.0, review=None, liked=False) for i, h in enumerate(history)]


def test_e9_words_with_background(cat):
    ev = build_viewer_evidence(_with_reviews(cat), [], cat, n_boot=50, review_background=load_background(MOCKS))
    (fact,) = [f for f in ev.facts if f.id.startswith("E9.")]
    assert fact.id == "E9.words" and fact.kind == "words" and fact.values["unit"] == "film"
    assert fact.values["words"] and fact.values["quotes"] and fact.n == len(fact.values["words"])
    assert {f.tconst for f in fact.films} == {q["tconst"] for q in fact.values["quotes"]}


def test_e9_insufficient_without_background_or_reviews(cat):
    no_bg = build_viewer_evidence(_with_reviews(cat), [], cat, n_boot=50, review_background=load_background(Path("nowhere")))
    assert [f.values["reason"] for f in no_bg.facts if f.id == "E9.insufficient"] == ["no_review_background"]
    few = build_viewer_evidence(_with_reviews(cat, 3), [], cat, n_boot=50, review_background=load_background(MOCKS))
    assert [f.values["reason"] for f in few.facts if f.id == "E9.insufficient"] == ["too_few_loved_reviews"]


def test_e9_respects_as_of(cat):
    history = _with_reviews(cat)
    ev = build_viewer_evidence(history, [], cat, as_of=START + timedelta(days=5), n_boot=50,
                               review_background=load_background(MOCKS))
    assert [f.values["reason"] for f in ev.facts if f.id == "E9.insufficient"] == ["too_few_loved_reviews"]


def test_pipeline_includes_crew_fact(cat):
    ev = build_viewer_evidence(make_history(cat, np.random.default_rng(6), 90), [], cat, n_boot=50)
    assert any(f.id.startswith("E11.") and f.kind == "crew" for f in ev.facts)  # this catalog has no credits: E11.insufficient
