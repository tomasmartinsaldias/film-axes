import { DEFAULT_THEME, THEMES, type ThemeId } from "@/themes/registry";
import type { CopilotAgentMessage, LoggedFilmEntry } from "./types";

const KEYS = {
  theme: "film-axes:theme",
  copilotChat: "film-axes:copilot-chat",
  filmReviews: "film-axes:film-reviews",
} as const;

export interface StoredCopilotChat {
  bootId: string | null;
  messages: CopilotAgentMessage[];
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
