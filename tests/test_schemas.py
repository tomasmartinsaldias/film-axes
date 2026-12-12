import pytest
from pydantic import ValidationError

from contracts.schemas import AXES, BayesState, CopilotDelta, Filters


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
