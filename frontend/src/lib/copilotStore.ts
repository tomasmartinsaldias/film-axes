import { ApiClientError, copilotAgentStream, getHealth } from "@/lib/api";
import {
  applyLoggedFilmsToProfile,
  loadCopilotChatSession,
  saveCopilotChatSession,
  undoLoggedFilmFromProfile,
} from "@/lib/storage";
import type { CopilotAgentMessage, CopilotAgentResponse } from "@/lib/types";

export interface CopilotStoreState {
  messages: CopilotAgentMessage[];
  busy: boolean;
  statusText: string;
  errorMsg: string | null;
  fallbackActive: boolean;
  streamingMsgIndex: number | null;
  bootId: string | null;
  hydrated: boolean;
}

const INITIAL_STATE: CopilotStoreState = {
  messages: [],
  busy: false,
  statusText: "Escribiendo...",
  errorMsg: null,
  fallbackActive: false,
  streamingMsgIndex: null,
  bootId: null,
  hydrated: false,
};

let state: CopilotStoreState = { ...INITIAL_STATE };
const listeners = new Set<() => void>();
let healthCheckSeq = 0;

function emit(): void {
  for (const listener of listeners) {
    listener();
  }
}

function setState(updater: (prev: CopilotStoreState) => CopilotStoreState): void {
  state = updater(state);
  emit();
}

function persistMessages(messages: CopilotAgentMessage[], bootId: string | null): void {
  saveCopilotChatSession(messages.length > 0 ? { bootId, messages } : null);
}

export function getCopilotStoreState(): CopilotStoreState {
  return state;
}

export function subscribeCopilotStore(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/**
 * Hydrates store from sessionStorage on first mount (or after external storage clear)
 * and validates server boot_id without interrupting an in-flight request.
 */
export function hydrateCopilotStore(): void {
  const stored = loadCopilotChatSession();

  // If sessionStorage was cleared externally (e.g. between tests) while idle, reset store.
  if (!state.busy && state.messages.length > 0 && stored === null) {
    state = { ...INITIAL_STATE };
    healthCheckSeq += 1;
  }

  if (!state.hydrated) {
    const initialMessages = stored?.messages ?? [];
    const initialBootId = stored?.bootId ?? null;
    state = {
      ...state,
      messages: initialMessages,
      bootId: initialBootId,
      hydrated: true,
    };
    emit();
  }

  if (state.busy) return;

  const seq = ++healthCheckSeq;
  getHealth()
    .then((health) => {
      if (seq !== healthCheckSeq || !health?.boot_id) return;
      const serverBootId = health.boot_id;
      const currentStored = loadCopilotChatSession();
      if (currentStored?.bootId && currentStored.bootId !== serverBootId && !state.busy) {
        state = {
          ...state,
          bootId: serverBootId,
          messages: [],
          streamingMsgIndex: null,
        };
        saveCopilotChatSession(null);
        emit();
        return;
      }
      if (state.bootId !== serverBootId) {
        state = { ...state, bootId: serverBootId };
        if (state.messages.length > 0) {
          persistMessages(state.messages, serverBootId);
        }
        emit();
      }
    })
    .catch(() => {
      // Keep sessionStorage messages when health check is unavailable
    });
}

function commitCopilotResponse(
  res: CopilotAgentResponse,
  userMessageToAppend?: string,
): void {
  const loggedFilms = res.logged_films?.length ? res.logged_films : undefined;
  if (loggedFilms) {
    applyLoggedFilmsToProfile(loggedFilms);
  }

  const assistantMessage: CopilotAgentMessage = {
    role: "assistant",
    content: res.reply,
    films: res.films,
    ...(loggedFilms ? { loggedFilms } : {}),
  };

  const prefersReducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Only animate typewriter reveal if CopilotChatView is currently mounted.
  const shouldStream =
    listeners.size > 0 && !prefersReducedMotion && res.reply.trim().length > 0;

  let updatedMessages: CopilotAgentMessage[] = [];
  setState((prev) => {
    const baseMessages = userMessageToAppend
      ? [...prev.messages, { role: "user" as const, content: userMessageToAppend }]
      : prev.messages;
    const assistantIndex = baseMessages.length;
    updatedMessages = [...baseMessages, assistantMessage];
    return {
      ...prev,
      fallbackActive: res.fallback,
      messages: updatedMessages,
      streamingMsgIndex: shouldStream ? assistantIndex : null,
    };
  });
  persistMessages(updatedMessages, state.bootId);
}

export function setCopilotVoiceStatus(busy: boolean, statusText = "Escuchando..."): void {
  setState((prev) => ({
    ...prev,
    busy,
    statusText,
    ...(busy ? { errorMsg: null } : {}),
  }));
}

export function setCopilotError(message: string | null): void {
  setState((prev) => ({
    ...prev,
    busy: false,
    errorMsg: message,
  }));
}

export function commitVoiceCopilotTurn(
  transcript: string,
  response: CopilotAgentResponse,
): void {
  const cleanTranscript = transcript.trim() || "[Mensaje de voz]";
  commitCopilotResponse(response, cleanTranscript);
  setState((prev) => ({ ...prev, busy: false }));
}

export async function sendCopilotMessage(rawText: string): Promise<boolean> {
  const clean = rawText.trim();
  if (!clean || state.busy) return false;

  const nextMessages: CopilotAgentMessage[] = [
    ...state.messages,
    { role: "user", content: clean },
  ];

  setState((prev) => ({
    ...prev,
    streamingMsgIndex: null,
    messages: nextMessages,
    errorMsg: null,
    statusText: "Escribiendo...",
    busy: true,
  }));
  persistMessages(nextMessages, state.bootId);

  try {
    const onStatus = (nextStatus: string) => {
      setState((prev) => ({ ...prev, statusText: nextStatus }));
    };

    const res = await copilotAgentStream(nextMessages, onStatus);
    commitCopilotResponse(res);
    return true;
  } catch (err) {
    const detail =
      err instanceof ApiClientError
        ? err.message
        : "No pudimos conectar con el Copiloto. Intentá de nuevo.";
    setState((prev) => ({ ...prev, errorMsg: detail }));
    return false;
  } finally {
    setState((prev) => ({ ...prev, busy: false }));
  }
}

export function clearCopilotStreamingIndex(idx: number): void {
  if (state.streamingMsgIndex !== idx) return;
  setState((prev) => (prev.streamingMsgIndex === idx ? { ...prev, streamingMsgIndex: null } : prev));
}

export function undoCopilotLoggedFilm(
  msgIndex: number,
  tconst: string,
  loggedAt?: string | null,
): void {
  undoLoggedFilmFromProfile(tconst, loggedAt);
  let updatedMessages: CopilotAgentMessage[] = [];
  setState((prev) => {
    updatedMessages = prev.messages.map((m, idx) => {
      if (idx !== msgIndex || !m.loggedFilms) return m;
      const remaining = m.loggedFilms.filter((entry) =>
        loggedAt
          ? !(entry.tconst === tconst && entry.logged_at === loggedAt)
          : entry.tconst !== tconst,
      );
      return remaining.length > 0
        ? { ...m, loggedFilms: remaining }
        : { role: m.role, content: m.content, films: m.films };
    });
    return { ...prev, messages: updatedMessages };
  });
  persistMessages(updatedMessages, state.bootId);
}

export function resetCopilotChat(): void {
  if (state.busy) return;
  setState((prev) => ({
    ...prev,
    streamingMsgIndex: null,
    messages: [],
    errorMsg: null,
    fallbackActive: false,
  }));
  saveCopilotChatSession(null);
}

export function resetCopilotStoreForTests(): void {
  state = { ...INITIAL_STATE };
  healthCheckSeq += 1;
  emit();
}
