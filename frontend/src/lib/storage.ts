import { DEFAULT_THEME, THEMES, type ThemeId } from "@/themes/registry";
import type { FeedbackEntry } from "./feedback";
import type {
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
} as const;

export interface StoredCopilotChat {
  bootId: string | null;
  messages: CopilotAgentMessage[];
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
