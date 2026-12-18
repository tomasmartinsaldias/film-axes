"""Shared models. Source of truth: contracts.md §5 and §6."""

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Any, Literal

from annotated_types import Len
from pydantic import BaseModel, Field, model_validator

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


# Viewer portrait: it travels in every agent request, so every client-sent string and list is bounded
Tconst = Annotated[str, Field(max_length=12)]
ShortText = Annotated[str, Field(max_length=80)]
MAX_FACT_VALUES_CHARS = 4000


class EvidenceFilm(BaseModel):
    tconst: Tconst
    rating: float | None = Field(default=None, ge=0.5, le=5)
    watched_date: date | None = None
    quote: str | None = Field(default=None, max_length=280)


class EvidenceFact(BaseModel):
    id: ShortText  # e.g. "E1.calibration.current"
    kind: ShortText  # summary, calibration, cut, extremes, drift, choice, taste, surprise, consensus, obsession, words (E9.words / E9.insufficient, D-247), crew (E11.crew.<nmid> / E11.summary / E11.insufficient, D-250), watchlist
    values: dict[str, Any] = Field(default_factory=dict)  # serialized size capped by MAX_FACT_VALUES_CHARS
    n: int = Field(default=0, ge=0)
    ci: tuple[float, float] | None = None  # (low, high)
    films: list[EvidenceFilm] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def _check(self) -> "EvidenceFact":
        if self.ci is not None and self.ci[0] > self.ci[1]:
            raise ValueError("ci must be (low, high)")
        if len(json.dumps(self.values, default=str)) > MAX_FACT_VALUES_CHARS:
            raise ValueError(f"values exceed {MAX_FACT_VALUES_CHARS} serialized characters")
        return self


class ViewerEvidence(BaseModel):
    version: int = 1
    n_history: int = Field(ge=0)
    cut_date: date | None = None
    cut_confirmed: bool = False
    facts: list[EvidenceFact] = Field(default_factory=list, max_length=120)


class PortraitItem(BaseModel):
    name: ShortText
    description: str = Field(max_length=400)
    evidence_ids: list[ShortText] = Field(default_factory=list, max_length=10)
    films: list[Tconst] = Field(default_factory=list, max_length=10)
    strength: float | None = Field(default=None, ge=0, le=1)
    tentative: bool = False  # set by code, never by the LLM: cites an E11 person of tier probable/hint


PortraitItems = Annotated[list[PortraitItem], Field(default_factory=list, max_length=12)]


class PortraitDrift(BaseModel):
    toward: PortraitItems
    away: PortraitItems


class ViewerPortrait(BaseModel):
    summary: str = Field(default="", max_length=800)
    facets: PortraitItems
    repels: PortraitItems
    choices: PortraitItems  # what they choose to watch (vs. facets: what they like among what they watch)
    drift: PortraitDrift = Field(default_factory=PortraitDrift)
    blind_spots: PortraitItems
    vocabulary: list[Annotated[str, Field(max_length=40)]] = Field(default_factory=list, max_length=50)
    archetype: PortraitItem | None = None  # free name + justification the LLM defines from firm evidence only (D-258); None if it fails validation
    source: Literal["llm", "template"] = "template"  # "llm" iff archetype is set


class ViewerContext(BaseModel):
    evidence: ViewerEvidence
    portrait: ViewerPortrait | None = None
    corrections: list[Annotated[str, Field(max_length=500)]] = Field(default_factory=list, max_length=20)
    rejected: tuple[Annotated[str, Field(max_length=200)], ...] = Field(default=(), max_length=100)  # evidence ids the user said "no" to
    # tconst -> Letterboxd stars. Only fit_check reads it: never goes into the prompt nor viewer_profile.
    ratings: dict[Tconst, Annotated[float, Field(ge=0.5, le=5)]] = Field(default_factory=dict, max_length=5000)


# Viewer history view (D-262): what the Retrato screen draws. It is NOT part of ViewerContext and never reaches the agent.
class HistoryFilm(BaseModel):
    title: str = Field(max_length=300)
    year: int | None = None


class TimelineYear(BaseModel):
    year: int  # year of the diary date
    n: int = Field(ge=1)
    n_rated: int = Field(ge=0)
    mean_rating: float | None = Field(default=None, ge=0.5, le=5)
    share_liked: float = Field(ge=0, le=1)
    median_release_year: float | None = None
    share_pre_1980: float | None = Field(default=None, ge=0, le=1)
    films: list[Tconst] = Field(default_factory=list, max_length=6)  # best rated of that year


class EpochStats(BaseModel):
    n: int = Field(ge=0)  # films with a diary date inside the window
    n_rated: int = Field(ge=0)
    mean_rating: float | None = Field(default=None, ge=0.5, le=5)
    share_liked: float = Field(ge=0, le=1)
    franchise_share: float | None = Field(default=None, ge=0, le=1)
    imdb_spearman: float | None = Field(default=None, ge=-1, le=1)


class HistoryEpoch(BaseModel):
    key: Literal["before", "since"]  # relative to the accepted cut
    start: date  # first and last diary date of the window
    end: date
    stats: EpochStats
    portrait: ViewerPortrait  # template only, computed with the window's films
    not_enough_data: list[Literal["taste", "choice", "crew", "words"]] = Field(default_factory=list, max_length=4)


class EpochChange(BaseModel):
    section: Literal["facets", "repels", "choices", "blind_spots", "vocabulary"]  # items by name; vocabulary by word
    appeared: list[ShortText] = Field(default_factory=list, max_length=50)  # only since the cut
    gone: list[ShortText] = Field(default_factory=list, max_length=50)  # only before it
    kept: list[ShortText] = Field(default_factory=list, max_length=50)


class ViewerHistoryView(BaseModel):
    version: int = 1
    cut_date: date | None = None
    n_dated: int = Field(ge=0)
    n_undated: int = Field(ge=0)  # no diary date: in neither the timeline nor the epochs
    timeline: list[TimelineYear] = Field(default_factory=list, max_length=200)  # ascending
    epochs: list[HistoryEpoch] = Field(default_factory=list, max_length=2)  # [before, since]; empty without a cut
    changes: list[EpochChange] = Field(default_factory=list, max_length=5)
    films: dict[Tconst, HistoryFilm] = Field(default_factory=dict, max_length=3000)  # every tconst the view references
