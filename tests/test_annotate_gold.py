import random
from collections import Counter

from contracts.schemas import AXES
from ml.offline.annotate_gold import bws_groups, bws_scores, direct_prompt, summarize_direct


def test_bws_groups_are_balanced():
    for n in (250, 150):
        groups = bws_groups(n, random.Random(0))
        assert len(groups) == 2 * n
        assert all(len(set(g)) == 4 for g in groups)
        assert set(Counter(i for g in groups for i in g).values()) == {8}


def test_bws_scores_are_bounded():
    groups = [[0, 1, 2, 3]] * 2
    answers = [{a: {"most": 1, "least": 4} for a in AXES}] * 2
    scores = bws_scores(4, groups, answers)
    assert scores["epic"] == [1.0, 0.0, 0.0, -1.0]


def test_doubtful_when_passes_disagree_or_unsure():
    base = {a: 0.0 for a in AXES}
    agree = {"x": {**base, "unsure": [], "notes": ""}, "y": {**base, "unsure": [], "notes": ""}}
    other = {"x": {**base, "epic": 0.5, "unsure": []}, "y": {**base, "unsure": ["myth"]}}
    calm = {"x": {**base, "unsure": []}, "y": {**base, "unsure": []}}
    summary = summarize_direct([agree, other, calm])
    assert summary["x"]["doubtful"] and summary["y"]["doubtful"]
    assert not summarize_direct([agree, calm, calm])["x"]["doubtful"]


def test_prompt_shows_no_sampling_or_evaluation_sections():
    prompt = direct_prompt(["Film (2000), dir. Someone"])
    assert "## Escala" in prompt and "Vertigo" in prompt
    assert "Eje 7" in prompt and "(ej." not in prompt
    for leaked in ("## Muestra", "stratum", "McNemar", "Moonage", "quien audita", "se reemplaza"):
        assert leaked not in prompt
