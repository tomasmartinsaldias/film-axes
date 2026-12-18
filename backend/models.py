"""HTTP request/response wrappers built on top of contracts.schemas."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from contracts.schemas import (
    FilmCard,
    Filters,
    Lanes,
    UserVector,
    ViewerContext,
)


class AxisMeta(BaseModel):
    key: str
    pos_label: str
    neg_label: str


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


MEMORY_MAX_ITEMS = 20
MEMORY_MAX_CHARS = 240


def _clean_memory_str(value: object, max_len: int) -> str:
    cleaned = " ".join(str(value or "").split())
    if not cleaned:
        raise ValueError("El campo de memoria no puede estar vacío.")
    return cleaned[:max_len]


class MemoryItem(BaseModel):
    id: str = Field(min_length=1, max_length=24)
    text: str = Field(min_length=1, max_length=MEMORY_MAX_CHARS)

    @field_validator("id", mode="before")
    @classmethod
    def _clean_id(cls, value: object) -> str:
        return _clean_memory_str(value, 24)

    @field_validator("text", mode="before")
    @classmethod
    def _clean_text(cls, value: object) -> str:
        return _clean_memory_str(value, MEMORY_MAX_CHARS)


class MemoryOp(BaseModel):
    op: Literal["add", "overwrite"]
    id: str = Field(min_length=1, max_length=24)
    text: str = Field(min_length=1, max_length=MEMORY_MAX_CHARS)


class CopilotAgentRequest(BaseModel):
    messages: list[CopilotAgentMessage] = Field(min_length=1, max_length=40)
    user: UserVector | None = None
    filters: Filters | None = None
    lanes: Lanes | None = None
    viewer: ViewerContext | None = None
    memory: list[MemoryItem] = Field(default_factory=list, max_length=MEMORY_MAX_ITEMS)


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
    memory_ops: list[MemoryOp] = Field(default_factory=list)


class WatchProviderLink(BaseModel):
    name: str
    url: str


class FilmDetail(FilmCard):
    overview: str | None = None
    backdrop_url: str | None = None
    image_urls: list[str] = []
    trailer_key: str | None = None
    trailer_search_url: str | None = None
    watch_link: str | None = None
    providers: list[WatchProviderLink] = []
    similar_films: list[FilmCard] = []
