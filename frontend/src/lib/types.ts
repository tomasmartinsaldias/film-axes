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

export interface AxisMeta {
  key: AxisKey;
  pos_label: string;
  neg_label: string;
}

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

export interface FilmSearchResult {
  film: FilmCard;
  matched_alias?: string | null;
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

export interface Filters {
  runtime_min?: number | null;
  runtime_max?: number | null;
  year_min?: number | null;
  year_max?: number | null;
  genres_include?: string[];
  genres_exclude?: string[];
  providers?: string[];
  languages?: string[];
  countries?: string[];
  directors?: string[];
  actors?: string[];
  theme?: string | null;
}

export interface WatchlistItem {
  tconst: string;
  added?: string | null;
}

export interface UserVector {
  u: Vec7;
  source: "import" | "coldstart";
  anchors_pool: string[];
  seen: string[];
  watchlist: WatchlistItem[];
  ratings?: Record<string, number>;
}

export interface BayesState {
  mu: Mean7;
  sigma: number[][];
  asked: string[];
  skipped: string[];
  liked: string[];
  seen: string[];
}

export interface DuelPair {
  pair_id: string;
  target_axis: AxisKey;
  a: FilmCard;
  b: FilmCard;
  step: number;
  total: number;
}

export interface ArchetypeMatch {
  id: string;
  name: string;
  description: string;
  membership: Record<string, number>;
}

export interface CriticMatch {
  slug: string;
  name: string;
  similarity: number;
  divergent_axis: AxisKey;
  u: Vec7;
}

export interface ReviewQuote {
  tconst: string;
  text: string;
  words: string[];
}

export interface ReviewVoice {
  words: string[];
  quotes: ReviewQuote[];
}

export interface ProfileView {
  user: UserVector;
  archetype: ArchetypeMatch;
  critics: CriticMatch[];
  review_voice?: ReviewVoice | null;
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

export interface Lanes {
  optimal: RecommendationCard[];
  off_radar: RecommendationCard[];
  stretch: RecommendationCard[];
  watchlist: RecommendationCard[];
  new_releases?: RecommendationCard[];
}

export interface CopilotDelta {
  delta: Vec7;
  filters: Filters;
  reference_titles: string[];
}

export interface CopilotChatResponse {
  copilot: CopilotDelta;
  references: FilmCard[];
  u_session: Vec7;
  lanes: Lanes;
  narrative: string;
  fallback: boolean;
}

export interface LoggedFilmEntry {
  tconst: string;
  title: string;
  year?: number | null;
  rating: number;
  review?: string | null;
  logged_at?: string | null;
  film?: FilmCard | null;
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
}

export interface FilterOptions {
  genres: string[];
  providers: string[];
}

export interface ImportStatsSummary {
  matched: number;
  unmatched: number;
  unmatched_sample: string[];
}

export type DuelChoice = "a" | "b" | "both" | "neither" | "skip";

export interface ColdStartAnswer {
  pair_id: string;
  choice: DuelChoice;
  seen: string[];
}

export interface ColdStartStepResponse {
  state: BayesState;
  duel: DuelPair | null;
  result: ProfileView | null;
  uncertainty?: number | null;
}

export interface ImportLetterboxdResponse {
  result: ProfileView;
  matched: number;
  unmatched: number;
  unmatched_sample: string[];
  unmatched_watchlist: string[];
}

export interface AccountMetrics {
  likedCount: number;
  dislikedCount: number;
  seenCount: number;
  wishlistCount: number;
  duelsAnswered: number;
  descubriteReviewed: number;
  copilotQueries: number;
  surprisesOpened: number;
  filmDetailsOpened: number;
  lastActiveAt: string;
}

export interface AccountStatePayload {
  profile?: ProfileView | null;
  lastBayesState?: BayesState | null;
  coldStartSession?: { state: BayesState; duel: DuelPair | null } | null;
  importStats?: ImportStatsSummary | null;
  unmatchedWatchlist?: string[];
  feedbackHistory?: unknown[];
  wishlistFilms?: FilmCard[];
  descubriteSeen?: string[];
  coldStartFavorites?: FilmCard[];
  likedTconsts?: string[];
  dislikedTconsts?: string[];
  seenTconsts?: string[];
  wishlistTconsts?: string[];
  metrics?: AccountMetrics;
  theme?: string | null;
}

export interface AuthSession {
  token: string;
  username: string;
}

export interface AuthResponse {
  token: string;
  username: string;
  state: AccountStatePayload;
  updated_at: string;
}

export interface AuthMeResponse {
  username: string;
  state: AccountStatePayload;
  updated_at: string;
}

export interface AuthStateUpdateResponse {
  username: string;
  updated_at: string;
}
