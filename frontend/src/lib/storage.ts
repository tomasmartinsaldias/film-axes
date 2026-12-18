import { DEFAULT_THEME, THEMES, type ThemeId } from "@/themes/registry";
import type {
  CopilotAgentMessage,
  LoggedFilmEntry,
  MemoryItem,
  MemoryOp,
  OnboardingConsolidateResponse,
  UserLibraryState,
  ViewerHistoryView,
} from "./types";

const KEYS = {
  theme: "film-axes:theme",
  copilotChat: "film-axes:copilot-chat",
  copilotMemory: "film-axes:copilot-memory",
  filmReviews: "film-axes:film-reviews",
  historyView: "film-axes:history-view",
  onboardingResult: "film-axes:onboarding-result",
  userLibrary: "film-axes:user-library",
  viewerContext: "film-axes:viewer-context",
} as const;

export interface StoredViewerProfile {
  viewer: Record<string, unknown> | null;
  seenTconsts: string[];
  watchlistTconsts: string[];
}

export const MEMORY_MAX_ITEMS = 20;

export interface StoredCopilotChat {
  bootId: string | null;
  messages: CopilotAgentMessage[];
}

export interface StoredCopilotMemory {
  bootId: string | null;
  items: MemoryItem[];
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

export function loadCopilotMemorySession(): StoredCopilotMemory | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.sessionStorage.getItem(KEYS.copilotMemory);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredCopilotMemory> | null;
    if (!parsed || !Array.isArray(parsed.items)) return null;
    const items = parsed.items.filter(
      (item): item is MemoryItem =>
        Boolean(item) && typeof item.id === "string" && typeof item.text === "string" && item.text.trim().length > 0,
    );
    return {
      bootId: typeof parsed.bootId === "string" ? parsed.bootId : null,
      items: items.slice(-MEMORY_MAX_ITEMS),
    };
  } catch {
    return null;
  }
}

export function saveCopilotMemorySession(session: StoredCopilotMemory | null): void {
  if (typeof window === "undefined") return;
  try {
    if (session === null || session.items.length === 0) {
      window.sessionStorage.removeItem(KEYS.copilotMemory);
    } else {
      window.sessionStorage.setItem(KEYS.copilotMemory, JSON.stringify({
        bootId: session.bootId,
        items: session.items.slice(-MEMORY_MAX_ITEMS),
      }));
    }
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export function applyMemoryOps(
  current: MemoryItem[],
  ops: MemoryOp[],
  maxItems: number = MEMORY_MAX_ITEMS,
): MemoryItem[] {
  if (!ops.length) return current;
  const next = current.map((item) => ({ ...item }));
  for (const op of ops) {
    const cleanText = op.text.trim();
    if (!cleanText || !op.id) continue;
    if (op.op === "overwrite") {
      const idx = next.findIndex((item) => item.id === op.id);
      if (idx >= 0) {
        next[idx] = { id: op.id, text: cleanText };
        continue;
      }
    }
    const existingIdx = next.findIndex((item) => item.id === op.id);
    if (existingIdx >= 0) {
      next[existingIdx] = { id: op.id, text: cleanText };
    } else {
      next.push({ id: op.id, text: cleanText });
    }
  }
  return next.length > maxItems ? next.slice(next.length - maxItems) : next;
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

export function applyLoggedFilmsToProfile(entries: LoggedFilmEntry[]): void {
  if (!entries.length) return;
  const reviews = loadFilmReviews();
  for (const entry of entries) {
    const datedEntry: LoggedFilmEntry = {
      ...entry,
      logged_at: entry.logged_at ?? new Date().toISOString(),
    };
    reviews[entry.tconst] = [datedEntry, ...(reviews[entry.tconst] ?? [])];
  }
  writeJson(KEYS.filmReviews, reviews);
}

export function undoLoggedFilmFromProfile(tconst: string, loggedAt?: string | null): void {
  if (!tconst) return;
  const reviews = loadFilmReviews();
  const list = reviews[tconst] ?? [];
  if (list.length === 0) return;
  let remaining: LoggedFilmEntry[];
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

export function loadOnboardingResult(): OnboardingConsolidateResponse | null {
  if (typeof window === "undefined") return null;
  try {
    const raw =
      window.localStorage.getItem(KEYS.onboardingResult) ??
      window.sessionStorage.getItem(KEYS.onboardingResult);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as OnboardingConsolidateResponse | null;
    if (!parsed || !Array.isArray(parsed.topics)) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function loadViewerProfile(): StoredViewerProfile | null {
  const raw = readJson<StoredViewerProfile>(KEYS.viewerContext);
  if (!raw || typeof raw !== "object") return null;
  return {
    viewer: raw.viewer ?? null,
    seenTconsts: Array.isArray(raw.seenTconsts) ? raw.seenTconsts : [],
    watchlistTconsts: Array.isArray(raw.watchlistTconsts) ? raw.watchlistTconsts : [],
  };
}

export function saveViewerProfile(profile: StoredViewerProfile | null): void {
  writeJson(KEYS.viewerContext, profile);
}

export function loadHistoryView(): ViewerHistoryView | null {
  const raw = readJson<ViewerHistoryView>(KEYS.historyView);
  return raw && Array.isArray(raw.timeline) && Array.isArray(raw.epochs) ? raw : null;
}

export function saveHistoryView(view: ViewerHistoryView | null): void {
  writeJson(KEYS.historyView, view);
}

export function saveOnboardingResult(result: OnboardingConsolidateResponse | null): void {
  if (typeof window === "undefined") return;
  try {
    if (result === null) {
      window.localStorage.removeItem(KEYS.onboardingResult);
      window.sessionStorage.removeItem(KEYS.onboardingResult);
      saveViewerProfile(null);
      saveHistoryView(null);
    } else {
      // The viewer and the history view have their own keys: don't store them twice.
      const { viewer, history_view: historyView, ...rest } = result;
      const encoded = JSON.stringify(rest);
      window.localStorage.setItem(KEYS.onboardingResult, encoded);
      window.sessionStorage.setItem(KEYS.onboardingResult, encoded);
      if (viewer || result.seen_tconsts?.length || result.watchlist_tconsts?.length) {
        saveViewerProfile({
          viewer: viewer ?? null,
          seenTconsts: result.seen_tconsts ?? [],
          watchlistTconsts: result.watchlist_tconsts ?? [],
        });
        saveHistoryView(historyView ?? null);
      } else if (result.source === "letterboxd") {
        saveViewerProfile(null);
        saveHistoryView(null);
      }
      // A guided run carries no Letterboxd data and must not erase an imported profile.
    }
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export function clearOnboardingResult(): void {
  saveOnboardingResult(null);
}

export function loadUserLibrary(): UserLibraryState {
  const parsed = readJson<Partial<UserLibraryState>>(KEYS.userLibrary);
  if (!parsed || typeof parsed !== "object") {
    return { saved: [], watched: {} };
  }
  return {
    saved: Array.isArray(parsed.saved) ? parsed.saved : [],
    watched:
      parsed.watched && typeof parsed.watched === "object" ? parsed.watched : {},
  };
}

export function saveUserLibrary(library: UserLibraryState): void {
  writeJson(KEYS.userLibrary, library);
}
