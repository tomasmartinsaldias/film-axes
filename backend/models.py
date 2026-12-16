"""HTTP request/response wrappers built on top of contracts.schemas."""

from typing import Literal

from pydantic import BaseModel, Field

from contracts.schemas import (
    BayesState,
    CopilotDelta,
    DuelPair,
    FilmCard,
    Filters,
    Lanes,
    ProfileView,
    UserVector,
    Vec7,
)


class AxisMeta(BaseModel):
    key: str
    pos_label: str
    neg_label: str


class FilterOptionsResponse(BaseModel):
    genres: list[str]
    providers: list[str]


class ColdStartAnswer(BaseModel):
    pair_id: str
    choice: Literal["a", "b", "both", "neither", "skip"]
    seen: list[str] = []


class ColdStartStepRequest(BaseModel):
    state: BayesState | None = None
    answer: ColdStartAnswer | None = None
    max_duels: int | None = Field(default=10, ge=1, le=200)
    finish: bool = False


class ColdStartStepResponse(BaseModel):
    state: BayesState
    duel: DuelPair | None = None
    result: ProfileView | None = None
    uncertainty: float | None = None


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


class CopilotChatRequest(BaseModel):
    user: UserVector
    message: str = Field(min_length=1, max_length=600)
    filters: Filters | None = None


class CopilotChatResponse(BaseModel):
    copilot: CopilotDelta
    references: list[FilmCard]
    u_session: Vec7
    lanes: Lanes
    narrative: str
    fallback: bool


class WatchProviderLink(BaseModel):
    name: str
    url: str


class FilmSearchResult(BaseModel):
    film: FilmCard
    matched_alias: str | None = None


class FilmDetail(FilmCard):
    overview: str | None = None
    backdrop_url: str | None = None
    image_urls: list[str] = []
    trailer_key: str | None = None
    trailer_search_url: str | None = None
    watch_link: str | None = None
    providers: list[WatchProviderLink] = []
    similar_films: list[FilmCard] = []
