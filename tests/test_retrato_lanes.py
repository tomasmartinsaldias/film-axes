"""Portrait lanes (D-266): current firm facts only, no seen films, no repeats."""

from pathlib import Path

import numpy as np

from contracts.schemas import EvidenceFact, ViewerEvidence
from ml.engine import retrato_lanes as rl
from ml.engine import retrato_picks as rp
from ml.engine.catalog import load_catalog

MOCKS = Path(__file__).resolve().parents[1] / "data" / "mocks"


def _choice(i: int, **values) -> EvidenceFact:
    return EvidenceFact(id=f"E5.choice.c{i}", kind="choice", values={"d": 0.5, "component": i, **values})


def test_lanes_skip_seen_repeats_rejected_and_previous_stage(monkeypatch):
    cat = load_catalog(MOCKS)
    for name, value in (("MIN_VOTES", 0), ("MIN_LANE", 1), ("LANE_SIZE", 3)):
        monkeypatch.setattr(rl, name, value)
    monkeypatch.setattr(rp, "OUTSIDE_MIN_VOTES", 0)
    asked = []

    def fake_scores(cat, fact):
        asked.append(fact.id)
        return np.linspace(2.0, 1.0, cat.df.height)

    monkeypatch.setattr(rl, "facet_scores", fake_scores)
    ids = cat.df["tconst"].to_list()
    facts = [_choice(0), _choice(1), _choice(2, scope="all"), _choice(3)]
    lanes = rl.build_lanes(cat, ViewerEvidence(n_history=9, facts=facts), seen=ids[:2], watchlist=ids[:6],
                           rejected=["E5.choice.c3"], stage_history=ids[:2])
    used = [t for lane in lanes for t in lane.tconsts]
    assert {lane.id for lane in lanes} >= {"retrato-c0", "retrato-c1", "retrato-watchlist"}
    assert "retrato-c2" not in {lane.id for lane in lanes} and "retrato-c3" not in {lane.id for lane in lanes}
    assert len(used) == len(set(used)) and not set(used) & set(ids[:2])
    assert set(asked) == {"E5.choice.c0", "E5.choice.c1"}
    assert all(lane.why for lane in lanes)


def test_crew_lane_needs_firm_people_with_enough_unseen_films():
    cat = load_catalog(MOCKS)
    tentative = EvidenceFact(id="E11.crew.nm1", kind="crew", values={"person_id": "nm1", "tier": "probable", "direction": "above"})
    lanes = rl.build_lanes(cat, ViewerEvidence(n_history=1, facts=[tentative]), seen=[])
    assert lanes == []


def test_crew_lane_skips_people_who_are_mostly_one_franchise(monkeypatch):
    cat = load_catalog(MOCKS)
    monkeypatch.setattr(rl, "CREW_MIN_UNSEEN", 1)
    monkeypatch.setattr(rl, "MIN_LANE", 1)
    monkeypatch.setattr(rl, "MIN_VOTES", 0)
    if not cat.credits:
        return
    role, m = next(iter(cat.credits.items()))
    pid = str(cat.credit_people[role][int(np.asarray(m.sum(axis=0)).ravel().argmax())])
    for share, expected in ((0.2, ["retrato-equipo"]), (0.5, [])):
        fact = EvidenceFact(id=f"E11.crew.{pid}", kind="crew", values={
            "person_id": pid, "tier": "firm", "direction": "above", "top_franchise_share": share})
        lanes = rl.build_lanes(cat, ViewerEvidence(n_history=1, facts=[fact]), seen=[])
        assert [lane.id for lane in lanes] == expected
