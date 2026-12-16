import { DEFAULT_THEME, THEMES, type ThemeId } from "@/themes/registry";
import type { FeedbackEntry } from "./feedback";
import type { BayesState, DuelPair, FilmCard, ImportStatsSummary, ProfileView } from "./types";

const KEYS = {
  theme: "film-axes:theme",
  bayes: "film-axes:bayes",
  lastBayes: "film-axes:last-bayes",
  profile: "film-axes:profile",
  unmatchedWatchlist: "film-axes:unmatched-watchlist",
  importStats: "film-axes:import-stats",
  feedbackHistory: "film-axes:feedback-history",
  wishlistFilms: "film-axes:wishlist-films",
  descubriteSeen: "film-axes:descubrite-seen",
  coldStartFavorites: "film-axes:coldstart-favorites",
} as const;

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
