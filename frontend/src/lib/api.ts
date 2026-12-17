import type {
  AccountStatePayload,
  AuthMeResponse,
  AuthResponse,
  AuthStateUpdateResponse,
  AxisMeta,
  BayesState,
  ColdStartAnswer,
  ColdStartStepResponse,
  CopilotAgentMessage,
  CopilotAgentResponse,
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

export interface HealthResponse {
  status: string;
  catalog_size: number;
  boot_id?: string;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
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

export function copilotAgent(
  messages: CopilotAgentMessage[],
  user?: UserVector | null,
  lanes?: Lanes | null,
): Promise<CopilotAgentResponse> {
  const wireMessages = messages.map(({ role, content }) => ({ role, content }));
  const payload: { messages: typeof wireMessages; user?: UserVector; lanes?: Lanes } = {
    messages: wireMessages,
  };
  if (user) {
    payload.user = user;
  }
  if (lanes) {
    payload.lanes = lanes;
  }
  return requestJson<CopilotAgentResponse>("/copilot/agent", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function copilotAgentStream(
  messages: CopilotAgentMessage[],
  onStatus?: (message: string) => void,
  user?: UserVector | null,
  lanes?: Lanes | null,
): Promise<CopilotAgentResponse> {
  const wireMessages = messages.map(({ role, content }) => ({ role, content }));
  const payload: { messages: typeof wireMessages; user?: UserVector; lanes?: Lanes } = {
    messages: wireMessages,
  };
  if (user) {
    payload.user = user;
  }
  if (lanes) {
    payload.lanes = lanes;
  }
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
    return copilotAgent(messages, user, lanes);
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

export function authRegister(
  username: string,
  password: string,
  state: AccountStatePayload = {},
): Promise<AuthResponse> {
  return requestJson<AuthResponse>("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password, state }),
  });
}

export function authLogin(username: string, password: string): Promise<AuthResponse> {
  return requestJson<AuthResponse>("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
}

export function authMe(token: string): Promise<AuthMeResponse> {
  return requestJson<AuthMeResponse>("/auth/me", {
    headers: { Authorization: `Bearer ${token}` },
  });
}

export function authSaveState(
  token: string,
  state: AccountStatePayload,
): Promise<AuthStateUpdateResponse> {
  return requestJson<AuthStateUpdateResponse>("/auth/state", {
    method: "PUT",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ state }),
  });
}
