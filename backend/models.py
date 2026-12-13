"""HTTP request/response wrappers built on top of contracts.schemas."""

from typing import Literal

from pydantic import BaseModel, Field

from contracts.schemas import BayesState, DuelPair, FilmCard, Filters, ProfileView, UserVector


class AxisMeta(BaseModel):
    key: str
    pos_label: str
    neg_label: str


class ColdStartAnswer(BaseModel):
    pair_id: str
    choice: Literal["a", "b", "both", "neither", "skip"]
    seen: list[str] = []


class ColdStartStepRequest(BaseModel):
    state: BayesState | None = None
    answer: ColdStartAnswer | None = None


class ColdStartStepResponse(BaseModel):
    state: BayesState
    duel: DuelPair | None = None
    result: ProfileView | None = None


class ImportLetterboxdResponse(BaseModel):
    result: ProfileView
    matched: int
    unmatched: int
    unmatched_sample: list[str]
    unmatched_watchlist: list[str]


class ProfileViewRequest(BaseModel):
    user: UserVector


class RecommendRequest(BaseModel):
    user: UserVector
    filters: Filters | None = None
    k: int = Field(default=10, ge=1, le=50)


class SurpriseRequest(BaseModel):
    user: UserVector
    filters: Filters | None = None
    seed: int | None = None
    mode: Literal["affine", "stretch"] = "affine"


class FilmDetail(FilmCard):
    overview: str | None = None
