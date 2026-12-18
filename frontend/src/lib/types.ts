/** Shared TypeScript contracts mirroring contracts/schemas.py and backend/models.py. */

export const AXES = [
  "artifice",
  "myth",
  "traction",
  "opacity",
  "catharsis",
  "ludic",
  "epic",
] as const;

export type AxisKey = (typeof AXES)[number];
export type Vec7 = [number, number, number, number, number, number, number];
export type Mean7 = [number, number, number, number, number, number, number];

export interface FilmCard {
  tconst: string;
  title: string;
  year: number;
  runtime_minutes: number | null;
  genres: string[];
  director_names: string[];
  poster_url: string | null;
  average_rating: number;
  num_votes: number;
  m: Vec7;
}

export interface WatchProviderLink {
  name: string;
  url: string;
}

export interface FilmDetail extends FilmCard {
  overview: string | null;
  backdrop_url?: string | null;
  image_urls?: string[];
  trailer_key?: string | null;
  trailer_search_url?: string | null;
  watch_link?: string | null;
  providers?: WatchProviderLink[];
  similar_films?: FilmCard[];
}

export interface BayesState {
  mu: Mean7;
  sigma: number[][];
  asked: string[];
  skipped: string[];
  liked: string[];
  seen: string[];
}

export interface ReleaseNote {
  year: number;
  role?: string | null;
  person?: string | null;
  via?: FilmCard | null;
}

export interface Explanation {
  contributions: Record<string, number>;
  anchors: FilmCard[];
  consensus_deviation: boolean;
  contrasts: AxisKey[];
  release?: ReleaseNote | null;
  shared_motifs?: string[];
}

export interface RecommendationCard {
  film: FilmCard;
  score: number;
  explanation: Explanation;
}

export interface LoggedFilmEntry {
  tconst: string;
  title: string;
  year?: number | null;
  rating?: number | null;
  review?: string | null;
  logged_at?: string | null;
  film?: FilmCard | null;
}

export interface MemoryItem {
  id: string;
  text: string;
}

export interface MemoryOp {
  op: "add" | "overwrite";
  id: string;
  text: string;
}

export interface CopilotAgentMessage {
  role: "user" | "assistant";
  content: string;
  films?: Record<string, FilmCard>;
  loggedFilms?: LoggedFilmEntry[];
}

export interface CopilotAgentResponse {
  reply: string;
  fallback: boolean;
  films?: Record<string, FilmCard>;
  logged_films?: LoggedFilmEntry[];
  memory_ops?: MemoryOp[];
}

export interface FilmSearchResult {
  film: FilmCard;
  matched_alias?: string | null;
}

export interface OnboardingCategory {
  key: string;
  label: string;
  description: string;
  count: number;
  featured?: boolean;
}

export interface OnboardingCandidate {
  film: FilmCard;
  kind: "category" | "contrast";
  matched_category?: string | null;
}

export interface OnboardingCandidatesResponse {
  candidates: OnboardingCandidate[];
}

export interface ConsolidatedTopicResult {
  id: string;
  title: string;
  genres: string[];
  keywords: string[];
  anchor_titles: string[];
  agent_prompt: string;
  reply: string;
  films: Record<string, FilmCard>;
  recommendations: FilmCard[];
  fallback: boolean;
}

export interface OnboardingConsolidateResponse {
  source?: "guided" | "letterboxd";
  selected_categories: string[];
  selected_anchors: FilmCard[];
  topics: ConsolidatedTopicResult[];
  matched?: number;
  unmatched?: number;
  total_seen?: number;
  watchlist_count?: number;
  viewer?: Record<string, unknown> | null;
  seen_tconsts?: string[];
  watchlist_tconsts?: string[];
  history_view?: ViewerHistoryView | null;
}

export interface PortraitItem {
  name: string;
  description: string;
  evidence_ids: string[];
  films: string[];
  strength?: number | null;
  tentative?: boolean;
}

export interface ViewerPortrait {
  summary: string;
  facets: PortraitItem[];
  repels: PortraitItem[];
  choices: PortraitItem[];
  drift?: { toward: PortraitItem[]; away: PortraitItem[] };
  blind_spots: PortraitItem[];
  vocabulary: string[];
  archetype?: PortraitItem | null;
}

export interface EvidenceFact {
  id: string;
  kind: string;
  values: Record<string, unknown>;
  n: number;
  films: { tconst: string; rating?: number | null }[];
}

export type EpochDataGap = "taste" | "choice" | "crew" | "words";

export interface HistoryEpoch {
  key: "before" | "since";
  start: string;
  end: string;
  portrait: ViewerPortrait;
  not_enough_data: EpochDataGap[];
}

export interface TimelineYear {
  year: number;
  n: number;
  mean_rating: number | null;
  share_liked: number;
  median_release_year: number | null;
  films: string[];
}

export interface EpochChange {
  section: "facets" | "repels" | "choices" | "blind_spots" | "vocabulary";
  appeared: string[];
  gone: string[];
  kept: string[];
}

/** D-262: what the Retrato screen draws. It never reaches the agent. */
export interface ViewerHistoryView {
  version: number;
  cut_date: string | null;
  n_dated: number;
  n_undated: number;
  timeline: TimelineYear[];
  epochs: HistoryEpoch[];
  changes: EpochChange[];
  films: Record<string, { title: string; year: number | null }>;
}

export type OnboardingLetterboxdResponse = OnboardingConsolidateResponse;

export type FilmFeedbackStatus = "seen" | "like" | "dislike";

export interface WatchedFilmEntry {
  film: FilmCard;
  status: FilmFeedbackStatus;
  updatedAt: string;
}

export interface UserLibraryState {
  saved: FilmCard[];
  watched: Record<string, WatchedFilmEntry>;
}
