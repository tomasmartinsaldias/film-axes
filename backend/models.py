"""HTTP request/response wrappers built on top of contracts.schemas."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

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


class CopilotAgentMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)

    @field_validator("content")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El mensaje no puede estar vacío.")
        return cleaned


class CopilotAgentRequest(BaseModel):
    messages: list[CopilotAgentMessage] = Field(min_length=1, max_length=40)
    user: UserVector | None = None
    filters: Filters | None = None
    lanes: Lanes | None = None


class LoggedFilmEntry(BaseModel):
    tconst: str
    title: str
    year: int | None = None
    rating: float = Field(ge=0.0, le=5.0)
    review: str | None = None
    logged_at: str | None = None
    film: FilmCard | None = None


class CopilotAgentResponse(BaseModel):
    reply: str
    fallback: bool
    films: dict[str, FilmCard] = Field(default_factory=dict)
    logged_films: list[LoggedFilmEntry] = Field(default_factory=list)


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


class AuthRegisterRequest(BaseModel):
    username: str
    password: str
    state: dict[str, Any] = Field(default_factory=dict)


class AuthLoginRequest(BaseModel):
    username: str
    password: str


class AuthResponse(BaseModel):
    token: str
    username: str
    state: dict[str, Any]
    updated_at: str


class AuthMeResponse(BaseModel):
    username: str
    state: dict[str, Any]
    updated_at: str


class AuthStateUpdateRequest(BaseModel):
    state: dict[str, Any]


class AuthStateUpdateResponse(BaseModel):
    username: str
    updated_at: str
