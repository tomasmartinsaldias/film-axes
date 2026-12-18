"""Portrait lanes (D-266): current firm facts only, no seen films, no repeats."""

from pathlib import Path

from contracts.schemas import EvidenceFact, ViewerEvidence
from ml.engine import retrato_lanes as rl
from ml.engine.catalog import load_catalog

MOCKS = Path(__file__).resolve().parents[1] / "data" / "mocks"


def _choice(i: int, **values) -> EvidenceFact:
    return EvidenceFact(id=f"E5.choice.c{i}", kind="choice", values={"d": 0.5, "terms_toward": [f"tag{i}"], **values})


def test_lanes_skip_seen_repeats_rejected_and_previous_stage(monkeypatch):
    cat = load_catalog(MOCKS)
    for name, value in (("MIN_VOTES", 0), ("MIN_LANE", 1), ("LANE_SIZE", 3), ("OUTSIDE_MIN_VOTES", 0)):
        monkeypatch.setattr(rl, name, value)
    monkeypatch.setattr(rl, "tag_category", lambda *a, **k: "theme")
    asked = []

    def fake_search(cat, ix, *, candidates, soft_tags, limit):
        asked.append(soft_tags)
        return {"results": [{"tconst": str(cat.df["tconst"][int(i)])} for i in candidates[:limit]]}

    monkeypatch.setattr(rl, "thematic_search", fake_search)
    ids = cat.df["tconst"].to_list()
    facts = [_choice(0), _choice(1), _choice(2, scope="all"), _choice(3)]
    lanes = rl.build_lanes(cat, None, ViewerEvidence(n_history=9, facts=facts), seen=ids[:2], watchlist=ids[:6],
                           rejected=["E5.choice.c3"], stage_history=ids[:2])
    used = [t for lane in lanes for t in lane.tconsts]
    assert {lane.id for lane in lanes} >= {"retrato-c0", "retrato-c1", "retrato-watchlist"}
    assert "retrato-c2" not in {lane.id for lane in lanes} and "retrato-c3" not in {lane.id for lane in lanes}
    assert len(used) == len(set(used)) and not set(used) & set(ids[:2])
    assert all(not {"tag2", "tag3"} & set(tags) for tags in asked)
    assert all(lane.why for lane in lanes)


def test_crew_lane_needs_firm_people_with_enough_unseen_films():
    cat = load_catalog(MOCKS)
    tentative = EvidenceFact(id="E11.crew.nm1", kind="crew", values={"person_id": "nm1", "tier": "probable", "direction": "above"})
    lanes = rl.build_lanes(cat, None, ViewerEvidence(n_history=1, facts=[tentative]), seen=[])
    assert lanes == []
