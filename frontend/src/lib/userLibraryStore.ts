import { loadUserLibrary, saveUserLibrary } from "@/lib/storage";
import type { FilmCard, FilmFeedbackStatus, UserLibraryState } from "@/lib/types";

export interface UserLibraryStoreSnapshot extends UserLibraryState {
  hydrated: boolean;
}

const EMPTY_SNAPSHOT: UserLibraryStoreSnapshot = {
  saved: [],
  watched: {},
  hydrated: false,
};

let state: UserLibraryStoreSnapshot = { ...EMPTY_SNAPSHOT };
const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function subscribeUserLibrary(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getUserLibraryState(): UserLibraryStoreSnapshot {
  return state;
}

export function hydrateUserLibrary(): void {
  const stored = loadUserLibrary();
  state = {
    saved: stored.saved,
    watched: stored.watched,
    hydrated: true,
  };
  emit();
}

export function toggleSavedFilm(film: FilmCard): void {
  const base = state.hydrated ? state : { ...loadUserLibrary(), hydrated: true };
  const exists = base.saved.some((item) => item.tconst === film.tconst);
  const nextSaved = exists
    ? base.saved.filter((item) => item.tconst !== film.tconst)
    : [film, ...base.saved];
  const nextLib: UserLibraryState = { saved: nextSaved, watched: base.watched };
  state = { ...nextLib, hydrated: true };
  saveUserLibrary(nextLib);
  emit();
}

export function removeSavedFilm(tconst: string): void {
  const base = state.hydrated ? state : { ...loadUserLibrary(), hydrated: true };
  const nextSaved = base.saved.filter((item) => item.tconst !== tconst);
  const nextLib: UserLibraryState = { saved: nextSaved, watched: base.watched };
  state = { ...nextLib, hydrated: true };
  saveUserLibrary(nextLib);
  emit();
}

export function setFilmFeedback(film: FilmCard, status: FilmFeedbackStatus): void {
  const base = state.hydrated ? state : { ...loadUserLibrary(), hydrated: true };
  const nextWatched = {
    ...base.watched,
    [film.tconst]: {
      film,
      status,
      updatedAt: new Date().toISOString(),
    },
  };
  const nextLib: UserLibraryState = { saved: base.saved, watched: nextWatched };
  state = { ...nextLib, hydrated: true };
  saveUserLibrary(nextLib);
  emit();
}

export function resetUserLibraryForTests(): void {
  state = { ...EMPTY_SNAPSHOT };
  emit();
}
