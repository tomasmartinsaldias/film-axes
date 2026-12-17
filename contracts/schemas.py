"""Shared models. Source of truth: contracts.md §5 and §6."""

from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Any, Literal

from annotated_types import Len
from pydantic import BaseModel, Field

AXES = ("artifice", "myth", "traction", "opacity", "catharsis", "ludic", "epic")

# AXES order, every value in [-1, 1]
Vec7 = Annotated[list[Annotated[float, Field(ge=-1, le=1)]], Len(7, 7)]
# AXES order, unbounded: the cold start posterior mean can leave [-1, 1]
Mean7 = Annotated[list[float], Len(7, 7)]


@dataclass
class HistoryItem:
    tconst: str
    rating: float | None  # [0.5, 5]; None = watched but not rated
    watched_date: date | None
    review: str | None
    liked: bool = False  # Letterboxd heart
    logged_date: date | None = None  # when the film first appears in the profile
    rewatch: bool = False  # diary marks a rewatch, or the film is logged 2+ times
    tags: tuple[str, ...] = ()  # the person's own diary tags, deduplicated, in first-seen order


@dataclass
class ParseStats:
    matched: int
    unmatched: int
    unmatched_sample: list[str] = field(default_factory=list)
    unmatched_watchlist: list[str] = field(default_factory=list)  # "Name (Year)" of watchlist films not in the catalog


class FilmCard(BaseModel):
    tconst: str
    title: str
    year: int
    runtime_minutes: int | None
    genres: list[str]
    director_names: list[str]
    poster_url: str | None
    average_rating: float
    num_votes: int
    m: Vec7


class Filters(BaseModel):
    runtime_min: int | None = None
    runtime_max: int | None = None
    year_min: int | None = None
    year_max: int | None = None
    genres_include: list[str] = []  # AND, IMDb names in English
    genres_exclude: list[str] = []  # none of them
    providers: list[str] = []  # OR
    languages: list[str] = []  # ISO 639-1 lowercase, OR over original_language
    countries: list[str] = []  # ISO 3166-1 alpha-2 uppercase or macro-regions, OR over countries
    directors: list[str] = []  # director names, OR by normalized tokens over director_names
    actors: list[str] = []  # actor names, OR over resolved filmography or catalog cast_names
    theme: str | None = None  # free-text plot or theme


class WatchlistItem(BaseModel):
    tconst: str
    added: date | None = None


class UserVector(BaseModel):
    u: Vec7
    source: Literal["import", "coldstart"]
    anchors_pool: list[str]  # tconsts with delta > 0.5, or hearted with delta > 0 (import); or picked in duels (coldstart)
    seen: list[str]
    watchlist: list[WatchlistItem] = []
    ratings: dict[str, float] = {}  # tconst -> stars in [0.5, 5.0]


class BayesState(BaseModel):
    mu: Mean7
    sigma: Annotated[list[Mean7], Len(7, 7)]  # 7x7
    asked: list[str]  # answered pair_ids (a/b/both/neither)
    skipped: list[str] = []
    liked: list[str]  # picked tconsts
    seen: list[str] = []


class DuelPair(BaseModel):
    pair_id: str
    target_axis: str
    a: FilmCard
    b: FilmCard
    step: int
    total: int  # maximum (10); it can end earlier


class ArchetypeMatch(BaseModel):
    id: str
    name: str
    description: str
    membership: dict[str, float]


class CriticMatch(BaseModel):
    slug: str
    name: str
    similarity: float
    divergent_axis: str
    u: Vec7


class ReviewQuote(BaseModel):
    tconst: str
    text: str = Field(max_length=240)
    words: list[str]


class ReviewVoice(BaseModel):
    words: list[str]
    quotes: list[ReviewQuote]


class ProfileView(BaseModel):
    user: UserVector
    archetype: ArchetypeMatch
    critics: list[CriticMatch]
    review_voice: ReviewVoice | None = None


class ReleaseNote(BaseModel):
    year: int
    role: str | None = None
    person: str | None = None
    via: FilmCard | None = None


class Explanation(BaseModel):
    contributions: dict[str, float]  # axis key -> % (adds up to ~100; all 0 if none matches)
    anchors: list[FilmCard]  # up to 3
    consensus_deviation: bool  # IMDb < 7.2 and high alignment
    contrasts: list[str] = []  # axis keys that clash with the profile, strongest first
    release: ReleaseNote | None = None  # D-145: new release provenance ("Estreno {year} · del {role} de {via}, que viste")
    shared_motifs: list[str] = []  # D-168: up to 3 shared credits / rare TMDB keywords vs anchors


class RecommendationCard(BaseModel):
    film: FilmCard
    score: float
    explanation: Explanation


class Lanes(BaseModel):
    optimal: list[RecommendationCard]
    off_radar: list[RecommendationCard]
    stretch: list[RecommendationCard]  # one step out
    watchlist: list[RecommendationCard] = []  # empty without a watchlist
    new_releases: list[RecommendationCard] = []  # D-145: 2023+ releases for you


class CopilotDelta(BaseModel):
    delta: Vec7
    filters: Filters
    reference_titles: list[str] = []  # as typed by the user; resolved by the engine, never by the LLM


class EvidenceFilm(BaseModel):
    tconst: str
    rating: float | None = None
    watched_date: date | None = None
    quote: str | None = None


class EvidenceFact(BaseModel):
    id: str  # e.g. "E1.calibration.current"
    kind: str  # calibration, cut, extremes, drift, taste, surprise, consensus, obsession, words, watchlist, own_tags
    values: dict[str, Any] = Field(default_factory=dict)
    n: int = Field(default=0, ge=0)
    ci: tuple[float, float] | None = None
    films: list[EvidenceFilm] = Field(default_factory=list, max_length=50)


class ViewerEvidence(BaseModel):
    version: int = 1
    n_history: int = Field(ge=0)
    cut_date: date | None = None
    cut_confirmed: bool = False
    facts: list[EvidenceFact] = Field(default_factory=list, max_length=200)  # bounded: it travels in every request


class PortraitItem(BaseModel):
    name: str
    description: str
    evidence_ids: list[str] = Field(default_factory=list)
    films: list[str] = Field(default_factory=list)  # tconsts
    strength: float | None = Field(default=None, ge=0, le=1)


class PortraitDrift(BaseModel):
    toward: list[PortraitItem] = Field(default_factory=list)
    away: list[PortraitItem] = Field(default_factory=list)


class ViewerPortrait(BaseModel):
    summary: str = Field(default="", max_length=800)
    facets: list[PortraitItem] = Field(default_factory=list)
    repels: list[PortraitItem] = Field(default_factory=list)
    drift: PortraitDrift = Field(default_factory=PortraitDrift)
    blind_spots: list[PortraitItem] = Field(default_factory=list)
    vocabulary: list[str] = Field(default_factory=list)
    source: Literal["llm", "template"] = "template"


class ViewerContext(BaseModel):
    evidence: ViewerEvidence
    portrait: ViewerPortrait | None = None
    corrections: list[Annotated[str, Field(max_length=500)]] = Field(default_factory=list, max_length=20)
