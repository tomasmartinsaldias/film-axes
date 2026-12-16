"use client";

import { ArrowRight, Check, Film, Loader2, Plus, Search, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiClientError, searchFilms } from "@/lib/api";
import type { FilmCard, FilmSearchResult } from "@/lib/types";
import { MobileBottomNav } from "./MobileBottomNav";

interface ColdStartFavoritesStepProps {
  selected?: FilmCard[];
  initialSelected?: FilmCard[];
  busy?: boolean;
  onSelectedChange?: (favorites: FilmCard[]) => void;
  onContinue: (favorites: FilmCard[]) => void;
  onSkip: () => void;
  onGoHome?: () => void;
  onOpenImport?: () => void;
}

const MAX_FAVORITES = 5;
const IDEAL_MIN = 3;
const EMPTY_SELECTED: FilmCard[] = [];

const STARTER_QUERIES = [
  "El padrino",
  "Parasite",
  "El viaje de Chihiro",
  "Pulp Fiction",
  "Nueve reinas",
  "In the Mood for Love",
  "Blade Runner",
  "Mad Max",
  "Whiplash",
  "Eternal Sunshine",
] as const;

export function ColdStartFavoritesStep({
  selected: selectedProp,
  initialSelected = EMPTY_SELECTED,
  busy = false,
  onSelectedChange,
  onContinue,
  onSkip,
  onGoHome,
  onOpenImport,
}: ColdStartFavoritesStepProps) {
  const [internalSelected, setInternalSelected] = useState<FilmCard[]>(() =>
    initialSelected.slice(0, MAX_FAVORITES),
  );
  const selected = selectedProp ? selectedProp.slice(0, MAX_FAVORITES) : internalSelected;
  const selectedRef = useRef<FilmCard[]>(selected);
  selectedRef.current = selected;

  const [query, setQuery] = useState("");
  const [results, setResults] = useState<FilmSearchResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);

  const updateSelection = useCallback(
    (next: FilmCard[]) => {
      if (selectedProp === undefined) {
        setInternalSelected(next);
      }
      onSelectedChange?.(next);
    },
    [onSelectedChange, selectedProp],
  );

  const selectedIds = useMemo(
    () => new Set(selected.map((film) => film.tconst)),
    [selected],
  );
  const atLimit = selected.length >= MAX_FAVORITES;

  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setResults([]);
      setSearching(false);
      setSearchError(null);
      setHasSearched(false);
      return;
    }

    let cancelled = false;
    setSearching(true);
    setSearchError(null);

    const timer = window.setTimeout(() => {
      searchFilms(trimmed, 8)
        .then((hits) => {
          if (cancelled) return;
          setResults(hits);
          setHasSearched(true);
        })
        .catch((err) => {
          if (cancelled) return;
          setResults([]);
          setHasSearched(true);
          setSearchError(
            err instanceof ApiClientError
              ? err.message
              : "No pudimos buscar en el catálogo. Probá de nuevo.",
          );
        })
        .finally(() => {
          if (!cancelled) setSearching(false);
        });
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [query]);

  const toggleFilm = useCallback(
    (film: FilmCard) => {
      const prev = selectedRef.current;
      const exists = prev.some((item) => item.tconst === film.tconst);
      if (exists) {
        updateSelection(prev.filter((item) => item.tconst !== film.tconst));
      } else if (prev.length < MAX_FAVORITES) {
        updateSelection([...prev, film]);
      }
    },
    [updateSelection],
  );

  const removeFilm = useCallback(
    (tconst: string) => {
      const prev = selectedRef.current;
      const next = prev.filter((item) => item.tconst !== tconst);
      if (next.length !== prev.length) {
        updateSelection(next);
      }
    },
    [updateSelection],
  );

  const guidanceText =
    selected.length >= MAX_FAVORITES
      ? "Llegaste al máximo de 5 favoritas."
      : selected.length >= IDEAL_MIN
        ? "Buen punto de partida: podés sumar hasta 5 o pasar a los duelos."
        : "Elegí entre 3 y 5 para activar afinidad colaborativa (época, idioma y género).";

  return (
    <section
      aria-label="Elegir películas favoritas opcionales"
      className="mx-auto flex w-full max-w-4xl flex-col gap-5 pb-20 md:pb-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span
          className="font-medium uppercase tracking-wider"
          style={{ color: "var(--color-text-muted)", fontFamily: "var(--font-mono)" }}
        >
          Paso previo opcional · Antes de los duelos
        </span>
        <div className="flex items-center gap-3">
          {onGoHome && (
            <button
              type="button"
              onClick={onGoHome}
              className="underline-offset-4 hover:underline"
              style={{ color: "var(--color-text-muted)" }}
            >
              Volver al inicio
            </button>
          )}
          {onOpenImport && (
            <button
              type="button"
              onClick={onOpenImport}
              className="underline-offset-4 hover:underline"
              style={{ color: "var(--color-text-muted)" }}
            >
              Importar Letterboxd
            </button>
          )}
        </div>
      </div>

      <div
        className="space-y-5 border p-5 sm:p-7"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <div className="space-y-2">
          <h1
            className="text-2xl font-semibold tracking-tight sm:text-3xl"
            style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
          >
            Elegí 3 a 5 películas que te encanten
          </h1>
          <p
            className="max-w-2xl text-sm leading-relaxed"
            style={{ color: "var(--color-text-muted)" }}
          >
            Con eso el motor combina tus 7 ejes estéticos con afinidad real por época, idioma y
            estilo desde la primera recomendación. Si preferís ir directo al test, podés omitir
            este paso.
          </p>
        </div>

        <div className="space-y-2.5">
          <div
            className="flex flex-wrap items-center justify-between gap-2 text-xs"
            style={{ color: "var(--color-text-muted)" }}
          >
            <span>{guidanceText}</span>
            <span
              className="tabular-nums font-medium"
              style={{
                fontFamily: "var(--font-mono)",
                color: selected.length > 0 ? "var(--color-text)" : "var(--color-text-muted)",
              }}
            >
              {selected.length}/{MAX_FAVORITES} elegidas
            </span>
          </div>

          {selected.length > 0 && (
            <ul
              aria-label="Películas favoritas elegidas"
              className="flex flex-wrap gap-2"
            >
              {selected.map((film) => (
                <li
                  key={film.tconst}
                  className="flex items-center gap-2 border py-1.5 pl-1.5 pr-2.5 text-xs"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-accent)",
                    borderRadius: "var(--radius-md)",
                    color: "var(--color-text)",
                  }}
                >
                  <div
                    className="aspect-[2/3] w-6 shrink-0 overflow-hidden border"
                    style={{
                      backgroundColor: "var(--color-background)",
                      borderColor: "var(--color-border)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    {film.poster_url ? (
                      /* eslint-disable-next-line @next/next/no-img-element */
                      <img
                        src={film.poster_url}
                        alt=""
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full w-full items-center justify-center">
                        <Film className="h-3 w-3" style={{ color: "var(--color-text-muted)" }} />
                      </div>
                    )}
                  </div>
                  <span className="max-w-[12rem] truncate font-medium">
                    {film.title}
                  </span>
                  <span
                    className="tabular-nums"
                    style={{ color: "var(--color-text-muted)", fontFamily: "var(--font-mono)" }}
                  >
                    {film.year}
                  </span>
                  <button
                    type="button"
                    onClick={() => removeFilm(film.tconst)}
                    aria-label={`Quitar ${film.title}`}
                    className="inline-flex h-5 w-5 items-center justify-center rounded transition-opacity hover:opacity-80"
                    style={{ color: "var(--color-text-muted)" }}
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="space-y-3">
          <div className="relative">
            <Search
              aria-hidden="true"
              className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2"
              style={{ color: "var(--color-text-muted)" }}
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Buscá por título (castellano o inglés), parecido o tema (ej: El padrino, intereselar, viajes en el tiempo)"
              aria-label="Buscar películas favoritas"
              className="w-full border py-3 pl-10 pr-10 text-sm outline-none transition-colors"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-md)",
                color: "var(--color-text)",
              }}
            />
            {searching && (
              <Loader2
                aria-label="Buscando películas"
                className="absolute right-3.5 top-1/2 h-4 w-4 -translate-y-1/2 animate-spin"
                style={{ color: "var(--color-accent)" }}
              />
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-xs" style={{ color: "var(--color-text-muted)" }}>
              Sugerencias rápidas:
            </span>
            {STARTER_QUERIES.map((title) => (
              <button
                key={title}
                type="button"
                onClick={() => setQuery(title)}
                className="border px-2.5 py-1 text-xs transition-colors hover:opacity-90"
                style={{
                  backgroundColor:
                    query.trim().toLowerCase() === title.toLowerCase()
                      ? "var(--color-surface-raised)"
                      : "transparent",
                  borderColor:
                    query.trim().toLowerCase() === title.toLowerCase()
                      ? "var(--color-accent)"
                      : "var(--color-border)",
                  borderRadius: "var(--radius-sm)",
                  color: "var(--color-text)",
                }}
              >
                {title}
              </button>
            ))}
          </div>
        </div>

        {searchError && (
          <p role="alert" className="text-xs" style={{ color: "var(--color-text)" }}>
            {searchError}
          </p>
        )}

        {results.length > 0 && (
          <div
            aria-label="Resultados de búsqueda"
            className="grid grid-cols-1 gap-2.5 sm:grid-cols-2"
          >
            {results.map(({ film, matched_alias }) => {
              const isSelected = selectedIds.has(film.tconst);
              const disabledAdd = !isSelected && atLimit;
              const directors = film.director_names.slice(0, 2).join(", ");
              const genres = film.genres.slice(0, 2).join(" · ");
              const showAlias =
                Boolean(matched_alias) &&
                matched_alias?.trim().toLowerCase() !== film.title.trim().toLowerCase();

              return (
                <button
                  key={film.tconst}
                  type="button"
                  disabled={disabledAdd}
                  aria-pressed={isSelected}
                  aria-label={
                    isSelected
                      ? `Quitar ${film.title} (${film.year})`
                      : `Elegir ${film.title} (${film.year})`
                  }
                  onClick={() => toggleFilm(film)}
                  className="flex items-center gap-3 border p-2.5 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50"
                  style={{
                    backgroundColor: isSelected
                      ? "var(--color-surface-raised)"
                      : "var(--color-background)",
                    borderColor: isSelected ? "var(--color-accent)" : "var(--color-border)",
                    borderRadius: "var(--radius-md)",
                    color: "var(--color-text)",
                  }}
                >
                  <div
                    className="aspect-[2/3] w-11 shrink-0 overflow-hidden border"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    {film.poster_url ? (
                      /* eslint-disable-next-line @next/next/no-img-element */
                      <img
                        src={film.poster_url}
                        alt=""
                        loading="lazy"
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full w-full flex-col items-center justify-center gap-0.5 p-1 text-center">
                        <Film className="h-3.5 w-3.5" style={{ color: "var(--color-text-muted)" }} />
                        <span
                          className="text-[10px] tabular-nums"
                          style={{ color: "var(--color-text-muted)", fontFamily: "var(--font-mono)" }}
                        >
                          {film.year}
                        </span>
                      </div>
                    )}
                  </div>
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex items-baseline gap-1.5">
                      <span className="truncate text-sm font-medium">{film.title}</span>
                      <span
                        className="shrink-0 text-xs tabular-nums"
                        style={{
                          color: "var(--color-text-muted)",
                          fontFamily: "var(--font-mono)",
                        }}
                      >
                        {film.year}
                      </span>
                    </div>
                    {showAlias && (
                      <p
                        className="truncate text-[11px]"
                        style={{ color: "var(--color-text-muted)" }}
                      >
                        {matched_alias === "Por similitud"
                          ? "Por similitud"
                          : `También: ${matched_alias}`}
                      </p>
                    )}
                    <p
                      className="truncate text-xs"
                      style={{ color: "var(--color-text-muted)" }}
                    >
                      {[directors, genres].filter(Boolean).join(" · ")}
                    </p>
                  </div>
                  <span
                    className="inline-flex h-7 w-7 shrink-0 items-center justify-center border"
                    style={{
                      backgroundColor: isSelected
                        ? "var(--color-accent)"
                        : "var(--color-surface-raised)",
                      borderColor: isSelected
                        ? "var(--color-accent)"
                        : "var(--color-border)",
                      color: isSelected
                        ? "var(--color-accent-contrast)"
                        : "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    {isSelected ? <Check className="h-4 w-4" /> : <Plus className="h-4 w-4" />}
                  </span>
                </button>
              );
            })}
          </div>
        )}

        {hasSearched && !searching && !searchError && results.length === 0 && (
          <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
            No encontramos ese título en el catálogo. Probá con el título original o elegí otra
            película.
          </p>
        )}

        <div
          className="flex flex-col-reverse gap-2.5 border-t pt-4 sm:flex-row sm:items-center sm:justify-between"
          style={{ borderColor: "var(--color-border)" }}
        >
          <button
            type="button"
            disabled={busy}
            onClick={onSkip}
            className="border px-4 py-2.5 text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
            style={{
              backgroundColor: "transparent",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
              color: "var(--color-text)",
            }}
          >
            Omitir y pasar a los duelos
          </button>

          <button
            type="button"
            disabled={busy || selected.length === 0}
            onClick={() => onContinue(selected)}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {busy ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Preparando duelos...
              </>
            ) : selected.length > 0 ? (
              <>
                Seguir con {selected.length}{" "}
                {selected.length === 1 ? "favorita" : "favoritas"}
                <ArrowRight className="h-4 w-4" />
              </>
            ) : (
              "Elegí al menos 1 película"
            )}
          </button>
        </div>
      </div>

      <div className="fixed inset-x-0 bottom-0 z-30 md:hidden">
        <MobileBottomNav variant="duel" onGoHome={onGoHome} onOpenImport={onOpenImport} />
      </div>
    </section>
  );
}
