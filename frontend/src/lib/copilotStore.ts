import {
  ApiClientError,
  consolidateOnboarding,
  copilotAgentStream,
  getHealth,
  uploadLetterboxdOnboarding,
} from "@/lib/api";
import {
  MEMORY_MAX_ITEMS,
  applyLoggedFilmsToProfile,
  applyMemoryOps,
  loadCopilotChatSession,
  loadCopilotMemorySession,
  loadOnboardingResult,
  loadViewerProfile,
  saveCopilotChatSession,
  saveCopilotMemorySession,
  saveOnboardingResult,
  undoLoggedFilmFromProfile,
} from "@/lib/storage";
import type {
  CopilotAgentMessage,
  CopilotAgentResponse,
  FilmCard,
  MemoryItem,
  OnboardingConsolidateResponse,
} from "@/lib/types";

export interface CopilotStoreState {
  messages: CopilotAgentMessage[];
  memory: MemoryItem[];
  busy: boolean;
  statusText: string;
  errorMsg: string | null;
  fallbackActive: boolean;
  streamingMsgIndex: number | null;
  bootId: string | null;
  hydrated: boolean;
}

const GENRE_LABELS_ES: Record<string, string> = {
  Action: "Acción",
  Adventure: "Aventura",
  Animation: "Animación",
  Biography: "Biografía",
  Comedy: "Comedia",
  Crime: "Policial y crimen",
  Documentary: "Documental",
  Drama: "Drama",
  Family: "Familiar",
  Fantasy: "Fantasía",
  "Film-Noir": "Cine negro",
  History: "Historia",
  Horror: "Terror",
  Music: "Música",
  Musical: "Musical",
  Mystery: "Misterio",
  Romance: "Romance",
  "Sci-Fi": "Ciencia ficción",
  Sport: "Deporte",
  Thriller: "Thriller",
  War: "Bélico",
  Western: "Western",
};

function capMemoryText(text: string, maxChars = 160): string {
  const clean = text.trim();
  return clean.length > maxChars ? `${clean.slice(0, maxChars - 1).trim()}…` : clean;
}

export function buildOnboardingMemoryItems(result: OnboardingConsolidateResponse): MemoryItem[] {
  const items: MemoryItem[] = [];

  if (result.selected_categories.length > 0) {
    const labels = result.selected_categories.map((g) => GENRE_LABELS_ES[g] ?? g).join(", ");
    items.push({
      id: "onb-genres",
      text: capMemoryText(`Géneros calibrados por el usuario: ${labels}`),
    });
  }

  if (result.selected_anchors.length > 0) {
    const anchorsText = result.selected_anchors
      .slice(0, 6)
      .map((a) => `${a.title} (${a.year})`)
      .join(", ");
    items.push({
      id: "onb-anchors",
      text: capMemoryText(`Películas favoritas / ancla del usuario (ya vistas): ${anchorsText}`),
    });
  }

  const allKeywords = Array.from(
    new Set(result.topics.flatMap((t) => t.keywords ?? []).filter(Boolean)),
  ).slice(0, 6);
  const topicTitles = result.topics.map((t) => t.title).slice(0, 3).join(" · ");
  const topicSummary = allKeywords.length > 0 ? `${topicTitles} (${allKeywords.join(", ")})` : topicTitles;
  if (topicSummary.trim()) {
    items.push({
      id: "onb-topics",
      text: capMemoryText(`Motivos y climas del perfil inicial: ${topicSummary}`),
    });
  }

  return items;
}

export function mergeOnboardingMemory(
  existing: MemoryItem[],
  result: OnboardingConsolidateResponse,
): MemoryItem[] {
  const customItems = existing.filter((item) => !item.id.startsWith("onb-"));
  const seeded = buildOnboardingMemoryItems(result);
  const customCap = Math.max(0, MEMORY_MAX_ITEMS - seeded.length);
  return [...seeded, ...customItems.slice(-customCap)].slice(0, MEMORY_MAX_ITEMS);
}

const INITIAL_STATE: CopilotStoreState = {
  messages: [],
  memory: [],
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

function persistMemory(items: MemoryItem[], bootId: string | null): void {
  saveCopilotMemorySession(items.length > 0 ? { bootId, items } : null);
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
  const storedMemory = loadCopilotMemorySession();

  // If sessionStorage was cleared externally (e.g. between tests) while idle, reset store.
  if (!state.busy && (state.messages.length > 0 || state.memory.length > 0) && stored === null && storedMemory === null) {
    state = { ...INITIAL_STATE };
    healthCheckSeq += 1;
  }

  if (!state.hydrated) {
    const initialMessages = stored?.messages ?? [];
    let initialMemory = storedMemory?.items ?? [];
    const storedOnboarding = loadOnboardingResult();
    if (storedOnboarding && !initialMemory.some((item) => item.id.startsWith("onb-"))) {
      initialMemory = mergeOnboardingMemory(initialMemory, storedOnboarding);
    }
    const initialBootId = stored?.bootId ?? storedMemory?.bootId ?? null;
    state = {
      ...state,
      messages: initialMessages,
      memory: initialMemory,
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
      const currentStoredMemory = loadCopilotMemorySession();
      const storedBootId = currentStored?.bootId ?? currentStoredMemory?.bootId;
      if (storedBootId && storedBootId !== serverBootId && !state.busy) {
        const storedOnb = loadOnboardingResult();
        const preservedMemory = storedOnb ? buildOnboardingMemoryItems(storedOnb) : [];
        state = {
          ...state,
          bootId: serverBootId,
          messages: [],
          memory: preservedMemory,
          streamingMsgIndex: null,
        };
        saveCopilotChatSession(null);
        persistMemory(preservedMemory, serverBootId);
        emit();
        return;
      }
      if (state.bootId !== serverBootId) {
        state = { ...state, bootId: serverBootId };
        if (state.messages.length > 0) {
          persistMessages(state.messages, serverBootId);
        }
        if (state.memory.length > 0) {
          persistMemory(state.memory, serverBootId);
        }
        emit();
      }
    })
    .catch(() => {
      // Keep sessionStorage messages when health check is unavailable
    });
}

export function setCopilotError(message: string | null): void {
  setState((prev) => ({
    ...prev,
    busy: false,
    errorMsg: message,
  }));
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

    const res =
      state.memory.length > 0
        ? await copilotAgentStream(nextMessages, onStatus, state.memory)
        : await copilotAgentStream(nextMessages, onStatus);

    const loggedFilms = res.logged_films?.length ? res.logged_films : undefined;
    if (loggedFilms) {
      applyLoggedFilmsToProfile(loggedFilms);
    }

    const memoryOps = res.memory_ops?.length ? res.memory_ops : undefined;
    const nextMemory = memoryOps ? applyMemoryOps(state.memory, memoryOps) : state.memory;
    if (memoryOps) {
      persistMemory(nextMemory, state.bootId);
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
      const assistantIndex = prev.messages.length;
      updatedMessages = [...prev.messages, assistantMessage];
      return {
        ...prev,
        fallbackActive: res.fallback,
        messages: updatedMessages,
        memory: nextMemory,
        streamingMsgIndex: shouldStream ? assistantIndex : null,
      };
    });
    persistMessages(updatedMessages, state.bootId);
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

export function formatConsolidatedTopicsReply(result: OnboardingConsolidateResponse): {
  reply: string;
  films: Record<string, FilmCard>;
} {
  const mergedFilms: Record<string, FilmCard> = {};
  const sections: string[] = [];

  if (result.source === "letterboxd") {
    const count = result.matched ?? result.total_seen ?? 0;
    sections.push(
      `Leí tu exportación de Letterboxd (**${count}** películas reconocidas, todas excluidas de las recomendaciones) y armé estos tópicos para vos:`,
    );
  } else {
    sections.push(
      "Consolidé tus categorías y películas ancla en estos tópicos concretos para vos:",
    );
  }

  for (const topic of result.topics) {
    for (const [tc, card] of Object.entries(topic.films ?? {})) {
      mergedFilms[tc.toLowerCase()] = card;
    }
    for (const card of topic.recommendations ?? []) {
      mergedFilms[card.tconst.toLowerCase()] = card;
    }

    const lines: string[] = [`## ${topic.title}`];
    if (topic.keywords.length > 0) {
      lines.push(`*Etiquetas del catálogo: ${topic.keywords.join(", ")}*`);
    }
    lines.push(topic.reply.trim());
    if (!topic.reply.includes("[[film:")) {
      lines.push(
        (topic.recommendations ?? [])
          .slice(0, 5)
          .map((card) => `- [[film:${card.tconst}|${card.title}]]`)
          .join("\n"),
      );
    }
    sections.push(lines.join("\n\n"));
  }

  return {
    reply: sections.join("\n\n"),
    films: mergedFilms,
  };
}

async function executeOnboardingConsolidation(
  userSummary: string,
  statusText: string,
  runner: () => Promise<OnboardingConsolidateResponse>,
): Promise<boolean> {
  if (state.busy) return false;
  const userMessage: CopilotAgentMessage = { role: "user", content: userSummary.trim() };

  setState((prev) => ({
    ...prev,
    messages: [userMessage],
    busy: true,
    statusText,
    errorMsg: null,
    fallbackActive: false,
    streamingMsgIndex: null,
    hydrated: true,
  }));
  persistMessages([userMessage], state.bootId);

  try {
    const consolidated = await runner();
    // A new export replaces the imported one: nothing remembered about it may carry over.
    const replacesImport = consolidated.source === "letterboxd" && loadViewerProfile() !== null;
    saveOnboardingResult(consolidated);
    const nextMemory = mergeOnboardingMemory(replacesImport ? [] : state.memory, consolidated);
    persistMemory(nextMemory, state.bootId);
    const { reply, films } = formatConsolidatedTopicsReply(consolidated);
    const assistantMessage: CopilotAgentMessage = {
      role: "assistant",
      content: reply,
      films,
    };
    const nextMessages = [userMessage, assistantMessage];
    setState((prev) => ({
      ...prev,
      messages: nextMessages,
      memory: nextMemory,
      fallbackActive: consolidated.topics.some((t) => t.fallback),
      streamingMsgIndex: null,
    }));
    persistMessages(nextMessages, state.bootId);
    return true;
  } catch (err) {
    const detail =
      err instanceof ApiClientError
        ? err.message
        : "No pudimos consolidar tus preferencias con el Copiloto. Intentá de nuevo.";
    setState((prev) => ({ ...prev, errorMsg: detail }));
    return false;
  } finally {
    setState((prev) => ({ ...prev, busy: false }));
  }
}

export function runOnboardingInCopilot(payload: {
  categories: string[];
  categoryLabels: string[];
  anchors: FilmCard[];
  contrastTconsts: string[];
}): Promise<boolean> {
  const catsText = payload.categoryLabels.join(", ");
  const anchorsText = payload.anchors.map((a) => `${a.title} (${a.year})`).join(", ");
  const userSummary = `Elegí mis categorías (${catsText}) y estas películas ancla: ${anchorsText}. ¿Qué tópicos y películas me recomendás?`;

  return executeOnboardingConsolidation(
    userSummary,
    "Consolidando tus etiquetas en tópicos...",
    () =>
      consolidateOnboarding({
        categories: payload.categories,
        anchor_tconsts: payload.anchors.map((a) => a.tconst),
        contrast_tconsts: payload.contrastTconsts,
      }),
  );
}

export function runLetterboxdOnboardingInCopilot(file: File): Promise<boolean> {
  const userSummary = `Subí mi exportación de Letterboxd (${file.name}) para armar recomendaciones por tópico sin repetir películas que ya vi.`;
  return executeOnboardingConsolidation(
    userSummary,
    "Leyendo tu historial de Letterboxd y armando cada tópico...",
    () => uploadLetterboxdOnboarding(file),
  );
}

export function seedCopilotConversation(
  userPrompt: string,
  response: Pick<CopilotAgentResponse, "reply" | "fallback" | "films">,
): void {
  const cleanPrompt = userPrompt.trim();
  const cleanReply = response.reply.trim();
  if (!cleanPrompt || !cleanReply) return;

  const seededMessages: CopilotAgentMessage[] = [
    { role: "user", content: cleanPrompt },
    {
      role: "assistant",
      content: cleanReply,
      films: response.films,
    },
  ];
  state = {
    ...state,
    busy: false,
    errorMsg: null,
    fallbackActive: Boolean(response.fallback),
    streamingMsgIndex: null,
    messages: seededMessages,
    hydrated: true,
  };
  persistMessages(seededMessages, state.bootId);
  emit();
}

export function resetCopilotChat(): void {
  if (state.busy) return;
  const storedOnboarding = loadOnboardingResult();
  const nextMemory =
    state.memory.length === 0 && storedOnboarding
      ? mergeOnboardingMemory([], storedOnboarding)
      : state.memory;
  setState((prev) => ({
    ...prev,
    streamingMsgIndex: null,
    messages: [],
    memory: nextMemory,
    errorMsg: null,
    fallbackActive: false,
  }));
  saveCopilotChatSession(null);
}

/**
 * Drops everything derived from the guided or imported profile, on disk and in memory.
 * Saved and watched films and chat-logged reviews are the user's own and stay.
 * Refuses while a request is in flight, since its answer would write the data back.
 */
export function deleteProfile(): boolean {
  if (state.busy) return false;
  saveOnboardingResult(null);
  saveCopilotChatSession(null);
  saveCopilotMemorySession(null);
  healthCheckSeq += 1;
  state = { ...INITIAL_STATE };
  emit();
  return true;
}

export function resetCopilotStoreForTests(): void {
  state = { ...INITIAL_STATE };
  healthCheckSeq += 1;
  emit();
}
