import pytest
from pydantic import ValidationError

from contracts.schemas import (
    AXES,
    ArchetypeMatch,
    BayesState,
    CopilotDelta,
    Filters,
    ProfileView,
    ReviewQuote,
    ReviewVoice,
    UserVector,
)


def test_axes_order():
    assert AXES == ("artifice", "myth", "traction", "opacity", "catharsis", "ludic", "epic")


def test_vectors_are_bounded():
    with pytest.raises(ValidationError):
        CopilotDelta(delta=[1.5] + [0.0] * 6, filters=Filters())
    with pytest.raises(ValidationError):
        CopilotDelta(delta=[0.0] * 6, filters=Filters())


def test_posterior_mean_is_unbounded():
    state = BayesState(mu=[1.5] + [0.0] * 6, sigma=[[0.0] * 7] * 7, asked=[], liked=[])
    assert state.mu[0] == 1.5
    with pytest.raises(ValidationError):
        BayesState(mu=[0.0] * 7, sigma=[[1.0]], asked=[], liked=[])


def test_profile_view_review_voice_optional():
    user = UserVector(u=[0.0] * 7, source="import", anchors_pool=[], seen=[])
    archetype = ArchetypeMatch(id="a", name="A", description="D", membership={"a": 1.0})

    pv_none = ProfileView(user=user, archetype=archetype, critics=[])
    assert pv_none.review_voice is None

    voice = ReviewVoice(
        words=["esperanza", "mirada"],
        quotes=[ReviewQuote(tconst="tt0000001", text="Una mirada llena de esperanza.", words=["esperanza", "mirada"])],
    )
    pv_filled = ProfileView(user=user, archetype=archetype, critics=[], review_voice=voice)
    assert pv_filled.review_voice is not None
    assert pv_filled.review_voice.words == ["esperanza", "mirada"]
    assert pv_filled.review_voice.quotes[0].tconst == "tt0000001"

    with pytest.raises(ValidationError):
        ReviewQuote(tconst="tt0000001", text="x" * 241, words=[])


def test_copilot_agent_request_viewer_context():
    from backend.models import CopilotAgentRequest

    messages = [{"role": "user", "content": "hola"}]
    viewer = {"evidence": {"n_history": 3}, "portrait": {"summary": "ok"}}
    req = CopilotAgentRequest.model_validate({"messages": messages, "viewer": viewer})
    assert req.viewer.evidence.n_history == 3 and req.viewer.portrait.source == "template"
    assert CopilotAgentRequest.model_validate({"messages": messages}).viewer is None
    with pytest.raises(ValidationError):
        CopilotAgentRequest.model_validate({"messages": messages, "viewer": {**viewer, "portrait": {"summary": "x" * 801}}})
    with pytest.raises(ValidationError):
        CopilotAgentRequest.model_validate({"messages": messages, "viewer": {**viewer, "corrections": ["x" * 501]}})


def test_viewer_context_bounds():
    from contracts.schemas import EvidenceFact, EvidenceFilm, ViewerPortrait

    with pytest.raises(ValidationError):
        EvidenceFilm(tconst="tt0000001", rating=42)
    with pytest.raises(ValidationError):
        EvidenceFact(id="E1", kind="calibration", ci=(0.9, 0.1))
    with pytest.raises(ValidationError):
        EvidenceFact(id="E1", kind="calibration", values={"x": "y" * 5000})
    with pytest.raises(ValidationError):
        ViewerPortrait(vocabulary=["w"] * 51)
    item = {"name": "n", "description": "d"}
    with pytest.raises(ValidationError):
        ViewerPortrait(facets=[item] * 13)
    assert EvidenceFact(id="E1", kind="calibration", ci=(0.1, 0.9)).ci == (0.1, 0.9)
