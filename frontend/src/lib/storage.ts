import { DEFAULT_THEME, THEMES, type ThemeId } from "@/themes/registry";
import type { FeedbackEntry } from "./feedback";
import type {
  AccountMetrics,
  AccountStatePayload,
  AuthSession,
  BayesState,
  CopilotAgentMessage,
  DuelPair,
  FilmCard,
  ImportStatsSummary,
  Lanes,
  LoggedFilmEntry,
  ProfileView,
} from "./types";

const KEYS = {
  theme: "film-axes:theme",
  bayes: "film-axes:bayes",
  lastBayes: "film-axes:last-bayes",
  profile: "film-axes:profile",
  lanes: "film-axes:lanes",
  unmatchedWatchlist: "film-axes:unmatched-watchlist",
  importStats: "film-axes:import-stats",
  feedbackHistory: "film-axes:feedback-history",
  wishlistFilms: "film-axes:wishlist-films",
  descubriteSeen: "film-axes:descubrite-seen",
  coldStartFavorites: "film-axes:coldstart-favorites",
  copilotChat: "film-axes:copilot-chat",
  filmReviews: "film-axes:film-reviews",
  authSession: "film-axes:auth-session",
  accountMetrics: "film-axes:account-metrics",
} as const;

export interface StoredCopilotChat {
  bootId: string | null;
  messages: CopilotAgentMessage[];
}

export interface ActivityCounters {
  copilotQueries: number;
  surprisesOpened: number;
  filmDetailsOpened: number;
}

export interface StoredColdStart {
  state: BayesState;
  duel: DuelPair | null;
}

function readJson<T>(key: string): T | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    return null;
  }
}

function writeJson<T>(key: string, value: T | null): void {
  if (typeof window === "undefined") return;
  try {
    if (value === null) {
      window.localStorage.removeItem(key);
    } else {
      window.localStorage.setItem(key, JSON.stringify(value));
    }
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export function loadStoredTheme(): ThemeId {
  if (typeof window === "undefined") return DEFAULT_THEME;
  try {
    const saved = window.localStorage.getItem(KEYS.theme);
    if (saved && saved in THEMES) {
      return saved as ThemeId;
    }
  } catch {
    // Ignore storage errors
  }
  return DEFAULT_THEME;
}

export function saveStoredTheme(theme: ThemeId): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(KEYS.theme, theme);
  } catch {
    // Ignore storage errors
  }
}

export function loadColdStartSession(): StoredColdStart | null {
  return readJson<StoredColdStart>(KEYS.bayes);
}

export function saveColdStartSession(session: StoredColdStart | null): void {
  writeJson(KEYS.bayes, session);
}

export function loadProfileView(): ProfileView | null {
  return readJson<ProfileView>(KEYS.profile);
}

export function saveProfileView(profile: ProfileView | null): void {
  writeJson(KEYS.profile, profile);
}

export function loadLanes(): Lanes | null {
  return readJson<Lanes>(KEYS.lanes);
}

export function saveLanes(lanes: Lanes | null): void {
  writeJson(KEYS.lanes, lanes);
}

export function loadUnmatchedWatchlist(): string[] {
  return readJson<string[]>(KEYS.unmatchedWatchlist) ?? [];
}

export function saveUnmatchedWatchlist(items: string[] | null): void {
  writeJson(KEYS.unmatchedWatchlist, items);
}

export function loadLastBayesState(): BayesState | null {
  return readJson<BayesState>(KEYS.lastBayes);
}

export function saveLastBayesState(state: BayesState | null): void {
  writeJson(KEYS.lastBayes, state);
}

export function loadImportStats(): ImportStatsSummary | null {
  return readJson<ImportStatsSummary>(KEYS.importStats);
}

export function saveImportStats(stats: ImportStatsSummary | null): void {
  writeJson(KEYS.importStats, stats);
}

export function loadFeedbackHistory(): FeedbackEntry[] {
  return readJson<FeedbackEntry[]>(KEYS.feedbackHistory) ?? [];
}

export function saveFeedbackHistory(items: FeedbackEntry[] | null): void {
  writeJson(KEYS.feedbackHistory, items);
}

export function upsertFeedbackEntry(
  entries: FeedbackEntry[],
  entry: FeedbackEntry,
): FeedbackEntry[] {
  return [entry, ...entries.filter((item) => item.tconst !== entry.tconst)].slice(0, 100);
}

export function loadWishlistFilms(): FilmCard[] {
  return readJson<FilmCard[]>(KEYS.wishlistFilms) ?? [];
}

export function saveWishlistFilms(items: FilmCard[] | null): void {
  writeJson(KEYS.wishlistFilms, items);
}

export function toggleWishlistEntry(
  items: FilmCard[],
  film: FilmCard,
): { next: FilmCard[]; added: boolean } {
  const exists = items.some((item) => item.tconst === film.tconst);
  if (exists) {
    return { next: items.filter((item) => item.tconst !== film.tconst), added: false };
  }
  return { next: [film, ...items], added: true };
}

export function loadDescubriteSeen(): string[] {
  const raw = readJson<string[]>(KEYS.descubriteSeen);
  return Array.isArray(raw) ? raw.filter((id): id is string => typeof id === "string" && id.length > 0) : [];
}

export function saveDescubriteSeen(ids: string[] | null): void {
  writeJson(KEYS.descubriteSeen, ids);
}

export function appendDescubriteSeen(
  existing: string[],
  tconst: string,
  maxItems = 500,
): string[] {
  const next = [tconst, ...existing.filter((id) => id !== tconst)];
  return next.slice(0, maxItems);
}

export function loadColdStartFavorites(): FilmCard[] {
  return readJson<FilmCard[]>(KEYS.coldStartFavorites) ?? [];
}

export function saveColdStartFavorites(items: FilmCard[] | null): void {
  writeJson(KEYS.coldStartFavorites, items);
}

export function loadCopilotChatSession(): StoredCopilotChat | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.sessionStorage.getItem(KEYS.copilotChat);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredCopilotChat> | null;
    if (!parsed || !Array.isArray(parsed.messages)) return null;
    return {
      bootId: typeof parsed.bootId === "string" ? parsed.bootId : null,
      messages: parsed.messages,
    };
  } catch {
    return null;
  }
}

export function saveCopilotChatSession(session: StoredCopilotChat | null): void {
  if (typeof window === "undefined") return;
  try {
    if (session === null || session.messages.length === 0) {
      window.sessionStorage.removeItem(KEYS.copilotChat);
    } else {
      window.sessionStorage.setItem(KEYS.copilotChat, JSON.stringify(session));
    }
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export function loadFilmReviews(): Record<string, LoggedFilmEntry[]> {
  const raw = readJson<Record<string, LoggedFilmEntry | LoggedFilmEntry[]>>(KEYS.filmReviews);
  if (!raw || typeof raw !== "object") return {};
  const normalized: Record<string, LoggedFilmEntry[]> = {};
  for (const [tconst, val] of Object.entries(raw)) {
    if (Array.isArray(val)) {
      if (val.length > 0) normalized[tconst] = val;
    } else if (val && typeof val === "object") {
      normalized[tconst] = [val];
    }
  }
  return normalized;
}

function ratingToFeedbackStatus(rating: number): FeedbackEntry["status"] {
  if (rating >= 3.5) return "like";
  if (rating <= 2.0) return "dislike";
  return "seen";
}

export function applyLoggedFilmsToProfile(entries: LoggedFilmEntry[]): void {
  if (!entries.length) return;
  const reviews = loadFilmReviews();
  let feedback = loadFeedbackHistory();

  for (const entry of entries) {
    const datedEntry: LoggedFilmEntry = {
      ...entry,
      logged_at: entry.logged_at ?? new Date().toISOString(),
    };
    const existingList = reviews[entry.tconst] ?? [];
    reviews[entry.tconst] = [datedEntry, ...existingList];
    feedback = upsertFeedbackEntry(feedback, {
      tconst: entry.tconst,
      title: entry.title,
      year: entry.year ?? entry.film?.year ?? 0,
      m: entry.film?.m ?? [0, 0, 0, 0, 0, 0, 0],
      status: ratingToFeedbackStatus(entry.rating),
    });
  }
  writeJson(KEYS.filmReviews, reviews);
  saveFeedbackHistory(feedback);

  const profile = loadProfileView();
  if (!profile) return;

  const nextSeen = Array.from(new Set([...profile.user.seen, ...entries.map((e) => e.tconst)]));
  const nextRatings = { ...profile.user.ratings };
  for (const entry of entries) {
    nextRatings[entry.tconst] = entry.rating;
  }
  saveProfileView({
    ...profile,
    user: {
      ...profile.user,
      seen: nextSeen,
      ratings: nextRatings,
    },
  });
}

export function undoLoggedFilmFromProfile(tconst: string, loggedAt?: string | null): void {
  if (!tconst) return;
  const reviews = loadFilmReviews();
  const list = reviews[tconst] ?? [];
  let remaining: LoggedFilmEntry[] = [];
  if (list.length > 0) {
    if (loggedAt) {
      let removed = false;
      remaining = list.filter((item) => {
        if (!removed && item.logged_at === loggedAt) {
          removed = true;
          return false;
        }
        return true;
      });
    } else {
      remaining = list.slice(1);
    }
    if (remaining.length > 0) {
      reviews[tconst] = remaining;
    } else {
      delete reviews[tconst];
    }
    writeJson(KEYS.filmReviews, Object.keys(reviews).length > 0 ? reviews : null);
  }

  let feedback = loadFeedbackHistory();
  if (remaining.length > 0) {
    const latest = remaining[0];
    feedback = upsertFeedbackEntry(feedback, {
      tconst,
      title: latest.title,
      year: latest.year ?? latest.film?.year ?? 0,
      m: latest.film?.m ?? [0, 0, 0, 0, 0, 0, 0],
      status: ratingToFeedbackStatus(latest.rating),
    });
  } else {
    feedback = feedback.filter((item) => item.tconst !== tconst);
  }
  saveFeedbackHistory(feedback.length > 0 ? feedback : null);

  const profile = loadProfileView();
  if (!profile) return;

  const nextRatings = { ...profile.user.ratings };
  if (remaining.length > 0) {
    nextRatings[tconst] = remaining[0].rating;
  } else {
    delete nextRatings[tconst];
  }
  saveProfileView({
    ...profile,
    user: {
      ...profile.user,
      seen:
        remaining.length > 0
          ? profile.user.seen
          : profile.user.seen.filter((id) => id !== tconst),
      ratings: nextRatings,
    },
  });
}

export function loadAuthSession(): AuthSession | null {
  const raw = readJson<AuthSession>(KEYS.authSession);
  if (!raw || typeof raw.token !== "string" || typeof raw.username !== "string") {
    return null;
  }
  return raw;
}

export function saveAuthSession(session: AuthSession | null): void {
  writeJson(KEYS.authSession, session);
}

export function loadActivityCounters(): ActivityCounters {
  const raw = readJson<Partial<ActivityCounters>>(KEYS.accountMetrics);
  return {
    copilotQueries: typeof raw?.copilotQueries === "number" ? raw.copilotQueries : 0,
    surprisesOpened: typeof raw?.surprisesOpened === "number" ? raw.surprisesOpened : 0,
    filmDetailsOpened: typeof raw?.filmDetailsOpened === "number" ? raw.filmDetailsOpened : 0,
  };
}

export function saveActivityCounters(counters: ActivityCounters | null): void {
  writeJson(KEYS.accountMetrics, counters);
}

export function extractAccountSetsAndMetrics(params: {
  profile: ProfileView | null;
  lastBayesState: BayesState | null;
  feedbackHistory: FeedbackEntry[];
  wishlistFilms: FilmCard[];
  descubriteSeen: string[];
  counters: ActivityCounters;
}): {
  likedTconsts: string[];
  dislikedTconsts: string[];
  seenTconsts: string[];
  wishlistTconsts: string[];
  metrics: AccountMetrics;
} {
  const { profile, lastBayesState, feedbackHistory, wishlistFilms, descubriteSeen, counters } =
    params;
  const likedSet = new Set<string>();
  const dislikedSet = new Set<string>();
  const seenSet = new Set<string>(profile?.user.seen ?? []);

  for (const [tc, rating] of Object.entries(profile?.user.ratings ?? {})) {
    if (rating >= 4.0) likedSet.add(tc);
    else if (rating <= 1.5) dislikedSet.add(tc);
    seenSet.add(tc);
  }
  for (const entry of feedbackHistory) {
    seenSet.add(entry.tconst);
    if (entry.status === "like") {
      likedSet.add(entry.tconst);
      dislikedSet.delete(entry.tconst);
    } else if (entry.status === "dislike") {
      dislikedSet.add(entry.tconst);
      likedSet.delete(entry.tconst);
    }
  }

  const wishlistSet = new Set<string>(wishlistFilms.map((f) => f.tconst));
  for (const item of profile?.user.watchlist ?? []) {
    if (item.tconst) wishlistSet.add(item.tconst);
  }

  return {
    likedTconsts: Array.from(likedSet),
    dislikedTconsts: Array.from(dislikedSet),
    seenTconsts: Array.from(seenSet),
    wishlistTconsts: Array.from(wishlistSet),
    metrics: {
      likedCount: likedSet.size,
      dislikedCount: dislikedSet.size,
      seenCount: seenSet.size,
      wishlistCount: wishlistSet.size,
      duelsAnswered: lastBayesState?.asked.length ?? 0,
      descubriteReviewed: descubriteSeen.length,
      copilotQueries: counters.copilotQueries,
      surprisesOpened: counters.surprisesOpened,
      filmDetailsOpened: counters.filmDetailsOpened,
      lastActiveAt: new Date().toISOString(),
    },
  };
}

export function exportLocalAccountState(): AccountStatePayload {
  const profile = loadProfileView();
  const lastBayesState = loadLastBayesState();
  const feedbackHistory = loadFeedbackHistory();
  const wishlistFilms = loadWishlistFilms();
  const descubriteSeen = loadDescubriteSeen();
  const counters = loadActivityCounters();
  const derived = extractAccountSetsAndMetrics({
    profile,
    lastBayesState,
    feedbackHistory,
    wishlistFilms,
    descubriteSeen,
    counters,
  });

  return {
    profile,
    lastBayesState,
    coldStartSession: loadColdStartSession(),
    importStats: loadImportStats(),
    unmatchedWatchlist: loadUnmatchedWatchlist(),
    feedbackHistory,
    wishlistFilms,
    descubriteSeen,
    coldStartFavorites: loadColdStartFavorites(),
    likedTconsts: derived.likedTconsts,
    dislikedTconsts: derived.dislikedTconsts,
    seenTconsts: derived.seenTconsts,
    wishlistTconsts: derived.wishlistTconsts,
    metrics: derived.metrics,
    theme: loadStoredTheme(),
  };
}

export function applyAccountStateToLocal(state: AccountStatePayload): void {
  saveProfileView(state.profile ?? null);
  saveLastBayesState(state.lastBayesState ?? null);
  saveColdStartSession(state.coldStartSession ?? null);
  saveImportStats(state.importStats ?? null);
  saveUnmatchedWatchlist(
    Array.isArray(state.unmatchedWatchlist) && state.unmatchedWatchlist.length > 0
      ? state.unmatchedWatchlist
      : null,
  );
  saveFeedbackHistory(
    Array.isArray(state.feedbackHistory) && state.feedbackHistory.length > 0
      ? (state.feedbackHistory as FeedbackEntry[])
      : null,
  );
  saveWishlistFilms(
    Array.isArray(state.wishlistFilms) && state.wishlistFilms.length > 0
      ? state.wishlistFilms
      : null,
  );
  saveDescubriteSeen(
    Array.isArray(state.descubriteSeen) && state.descubriteSeen.length > 0
      ? state.descubriteSeen
      : null,
  );
  saveColdStartFavorites(
    Array.isArray(state.coldStartFavorites) && state.coldStartFavorites.length > 0
      ? state.coldStartFavorites
      : null,
  );
  if (state.metrics) {
    saveActivityCounters({
      copilotQueries: state.metrics.copilotQueries ?? 0,
      surprisesOpened: state.metrics.surprisesOpened ?? 0,
      filmDetailsOpened: state.metrics.filmDetailsOpened ?? 0,
    });
  }
  if (state.theme && state.theme in THEMES) {
    saveStoredTheme(state.theme as ThemeId);
  }
}
