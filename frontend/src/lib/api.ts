import type {
  AxisMeta,
  BayesState,
  ColdStartAnswer,
  ColdStartStepResponse,
  CopilotChatResponse,
  FilmDetail,
  FilmSearchResult,
  FilterOptions,
  Filters,
  ImportLetterboxdResponse,
  Lanes,
  ProfileView,
  RecommendationCard,
  UserVector,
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

export function getAxesMeta(): Promise<AxisMeta[]> {
  return requestJson<AxisMeta[]>("/meta/axes");
}

export function getFilterOptions(): Promise<FilterOptions> {
  return requestJson<FilterOptions>("/meta/filters");
}

export function coldStartStep(
  state: BayesState | null,
  answer: ColdStartAnswer | null,
  maxDuels?: number | null,
  finish?: boolean,
): Promise<ColdStartStepResponse> {
  const payload: Record<string, unknown> = { state, answer };
  if (maxDuels !== undefined) {
    payload.max_duels = maxDuels;
  }
  if (finish === true) {
    payload.finish = true;
  }
  return requestJson<ColdStartStepResponse>("/cold-start/step", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function importLetterboxd(file: File): Promise<ImportLetterboxdResponse> {
  const form = new FormData();
  form.append("file", file);
  return requestJson<ImportLetterboxdResponse>("/import/letterboxd", {
    method: "POST",
    body: form,
  });
}

export function getProfileView(user: UserVector): Promise<ProfileView> {
  return requestJson<ProfileView>("/profile/view", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user }),
  });
}

export function getRecommendations(
  user: UserVector,
  filters: Filters | null = null,
  k = 10,
): Promise<Lanes> {
  return requestJson<Lanes>("/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user, filters, k }),
  });
}

export function getSurprise(
  user: UserVector,
  filters: Filters | null = null,
  seed: number | null = null,
  mode: "affine" | "stretch" = "affine",
): Promise<RecommendationCard> {
  return requestJson<RecommendationCard>("/surprise", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user, filters, seed, mode }),
  });
}

export function searchFilms(query: string, limit = 6): Promise<FilmSearchResult[]> {
  const params = new URLSearchParams({ q: query, limit: String(limit) });
  return requestJson<FilmSearchResult[]>(`/films/search?${params.toString()}`);
}

export function getFilmDetail(tconst: string): Promise<FilmDetail> {
  return requestJson<FilmDetail>(`/films/${encodeURIComponent(tconst)}`);
}

export function copilotChat(
  user: UserVector,
  message: string,
  filters: Filters | null = null,
): Promise<CopilotChatResponse> {
  return requestJson<CopilotChatResponse>("/copilot/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user, message, filters }),
  });
}
