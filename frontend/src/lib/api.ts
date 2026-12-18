import { loadFilmReviews, loadUserLibrary, loadViewerProfile } from "./storage";
import type {
  FilmCard,
  CopilotAgentMessage,
  CopilotAgentResponse,
  FilmDetail,
  MemoryItem,
  FilmSearchResult,
  OnboardingCandidatesResponse,
  OnboardingCategory,
  OnboardingConsolidateResponse,
  OnboardingLetterboxdResponse,
} from "./types";

const DEFAULT_API_URL = "http://localhost:8000";

export function getApiBaseUrl(): string {
  return (process.env.NEXT_PUBLIC_API_URL || DEFAULT_API_URL).replace(/\/$/, "");
}

export class ApiClientError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, detail: string) {
    super(detail);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${getApiBaseUrl()}${path}`;
  const response = await fetch(url, init);
  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }

  if (!response.ok) {
    const errObj =
      parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
    const code = typeof errObj.error === "string" ? errObj.error : `http_${response.status}`;
    const detail =
      typeof errObj.detail === "string"
        ? errObj.detail
        : `Error ${response.status} al consultar ${path}.`;
    throw new ApiClientError(response.status, code, detail);
  }

  return parsed as T;
}

export interface HealthResponse {
  status: string;
  catalog_size: number;
  boot_id?: string;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function getFilmDetail(tconst: string): Promise<FilmDetail> {
  return requestJson<FilmDetail>(`/films/${encodeURIComponent(tconst)}`);
}

export interface CopilotQuotaStatus {
  state: "green" | "yellow" | "red";
  model: string;
  calls_last_60s: number;
  errors_429_last_60s: number;
  seconds_since_429: number | null;
  daily_remaining: number | null;
  reason: string;
}

export function fetchCopilotQuotaStatus(): Promise<CopilotQuotaStatus> {
  return requestJson<CopilotQuotaStatus>("/copilot/quota-status");
}

export function searchFilms(q: string, limit = 8): Promise<FilmSearchResult[]> {
  const params = new URLSearchParams({ q, limit: String(limit) });
  return requestJson<FilmSearchResult[]>(`/films/search?${params.toString()}`);
}

export function getOnboardingCategories(): Promise<OnboardingCategory[]> {
  return requestJson<OnboardingCategory[]>("/onboarding/categories");
}

export function getOnboardingCandidates(
  categories: string[],
  excludeTconsts: string[] = [],
  limit = 8,
): Promise<OnboardingCandidatesResponse> {
  return requestJson<OnboardingCandidatesResponse>("/onboarding/candidates", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      categories,
      exclude_tconsts: excludeTconsts,
      limit,
    }),
  });
}

export function consolidateOnboarding(payload: {
  categories: string[];
  anchor_tconsts: string[];
  contrast_tconsts?: string[];
}): Promise<OnboardingConsolidateResponse> {
  return requestJson<OnboardingConsolidateResponse>("/onboarding/consolidate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      categories: payload.categories,
      anchor_tconsts: payload.anchor_tconsts,
      contrast_tconsts: payload.contrast_tconsts ?? [],
    }),
  });
}

export function uploadLetterboxdOnboarding(
  file: File,
): Promise<OnboardingLetterboxdResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<OnboardingLetterboxdResponse>("/onboarding/letterboxd", {
    method: "POST",
    body: formData,
  });
}

function buildAgentPayload(
  messages: CopilotAgentMessage[],
  memory?: MemoryItem[],
) {
  const wireMessages = messages.map(({ role, content }) => ({
    role,
    content: content.slice(0, 7800),
  }));
  const viewerProfile = loadViewerProfile();
  const seen = Array.from(
    new Set([
      ...Object.keys(loadFilmReviews()),
      // Marked as watched on a card; "dislike" may mean "not interested", so it does not count.
      ...Object.entries(loadUserLibrary().watched)
        .filter(([, entry]) => entry.status !== "dislike")
        .map(([tconst]) => tconst),
      ...(viewerProfile?.seenTconsts ?? []),
    ]),
  );
  const watchlist = viewerProfile?.watchlistTconsts ?? [];
  return {
    messages: wireMessages,
    ...(seen.length > 0 ? { seen } : {}),
    ...(watchlist.length > 0 ? { watchlist } : {}),
    ...(viewerProfile?.viewer ? { viewer: viewerProfile.viewer } : {}),
    ...(memory && memory.length > 0
      ? { memory: memory.map(({ id, text }) => ({ id, text })) }
      : {}),
  };
}

export function copilotAgent(
  messages: CopilotAgentMessage[],
  memory?: MemoryItem[],
): Promise<CopilotAgentResponse> {
  const payload = buildAgentPayload(messages, memory);
  return requestJson<CopilotAgentResponse>("/copilot/agent", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

const explanations = new Map<string, string>();

/** Why a lane brought this film: one agent call, only when asked, kept in memory (D-267). */
export async function explainFilm(film: FilmCard, why: string): Promise<string> {
  const key = `${film.tconst}|${why}`;
  const cached = explanations.get(key);
  if (cached) return cached;
  const res = await copilotAgent([
    {
      role: "user",
      content: `¿Por qué me recomendás ${film.title} (${film.year}) [${film.tconst}]? Salió en un carril armado así: ${why} Explicámelo en dos o tres líneas, solo sobre esta película.`,
    },
  ]);
  const text = res.reply
    .replace(/\[\[film:tt\d+\|([^\[\]|]+?)\]\]/gi, "$1")
    .replace(/\*\*/g, "")
    .trim();
  if (!text) throw new Error("empty_reply");
  if (!res.fallback) explanations.set(key, text);
  return text;
}

export async function copilotAgentStream(
  messages: CopilotAgentMessage[],
  onStatus?: (message: string) => void,
  memory?: MemoryItem[],
): Promise<CopilotAgentResponse> {
  const payload = buildAgentPayload(messages, memory);
  const url = `${getApiBaseUrl()}/copilot/agent/stream`;
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const text = await response.text();
    let parsed: { detail?: string; error?: string; message?: string } | null = null;
    try {
      parsed = text ? (JSON.parse(text) as { detail?: string; error?: string; message?: string }) : null;
    } catch {
      parsed = null;
    }
    throw new ApiClientError(
      response.status,
      parsed?.error || "request_failed",
      parsed?.detail || parsed?.message || response.statusText || "Request failed",
    );
  }

  if (!response.body) {
    return copilotAgent(messages, memory);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult: CopilotAgentResponse | null = null;

  const processBlock = (block: string) => {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    const rawData = dataLines.join("\n");
    if (!rawData) return;
    const parsed = JSON.parse(rawData) as Record<string, unknown>;
    if (eventName === "status" && typeof parsed.message === "string") {
      onStatus?.(parsed.message);
    } else if (eventName === "done") {
      finalResult = parsed as unknown as CopilotAgentResponse;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !done });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        if (part.trim()) processBlock(part);
      }
    }
    if (done) {
      if (buffer.trim()) processBlock(buffer);
      break;
    }
  }

  if (!finalResult) {
    throw new ApiClientError(500, "stream_incomplete", "No se recibió respuesta del Copiloto.");
  }
  return finalResult;
}

