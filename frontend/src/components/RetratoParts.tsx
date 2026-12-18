"use client";

import { ChevronDown } from "lucide-react";
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { getFilmDetail } from "@/lib/api";
import type { FilmCard, FilmDetail, ViewerHistoryView } from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

export type Films = ViewerHistoryView["films"];

export const muted = { color: "var(--color-text-muted)" };
export const surface = { backgroundColor: "var(--color-surface)", borderColor: "var(--color-border)" };
export const surfaceRaised = { backgroundColor: "var(--color-surface-raised)", borderColor: "var(--color-border)" };
export const cardClass = "rounded-[var(--radius-md)] border p-4 sm:p-5";

export const rating = (value: number) => value.toLocaleString("es-AR", { maximumFractionDigits: 2 });
export const percent = (share: number) => `${Math.round(share * 100)} %`;

const RetratoFilmSelectContext = createContext<((film: FilmCard) => void) | null>(null);

export function RetratoFilmSelectProvider({
  onSelect,
  children,
}: {
  onSelect: (film: FilmCard) => void;
  children: ReactNode;
}) {
  return (
    <RetratoFilmSelectContext.Provider value={onSelect}>
      {children}
    </RetratoFilmSelectContext.Provider>
  );
}

export function useRetratoFilmSelect() {
  return useContext(RetratoFilmSelectContext);
}

const filmDetailCache = new Map<string, FilmDetail>();
const filmDetailFailed = new Set<string>();

export function buildFallbackCard(
  tconst: string,
  info?: { title: string; year: number | null },
  averageRating = 0,
): FilmCard {
  return {
    tconst,
    title: info?.title ?? "Película sin título",
    year: info?.year ?? 0,
    runtime_minutes: null,
    genres: [],
    director_names: [],
    poster_url: null,
    average_rating: averageRating,
    num_votes: 0,
    m: [0, 0, 0, 0, 0, 0, 0],
  };
}

export function useHydratedFilmCards(
  ids: string[],
  films: Films,
  fallbackMeta?: Record<string, { title?: string; year?: number | null; imdb?: number }>,
): Record<string, FilmCard> {
  const [tick, setTick] = useState(0);
  const idKey = ids.join(",");

  useEffect(() => {
    let cancelled = false;
    const missing = ids.filter(
      (id) => (films[id] || fallbackMeta?.[id]?.title) && !filmDetailCache.has(id) && !filmDetailFailed.has(id),
    );
    if (!missing.length) return;

    Promise.allSettled(
      missing.slice(0, 18).map(async (id) => {
        try {
          const detail = await getFilmDetail(id);
          filmDetailCache.set(id, detail);
        } catch {
          filmDetailFailed.add(id);
        }
      }),
    ).then(() => {
      if (!cancelled) setTick((t) => t + 1);
    });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idKey]);

  return useMemo(() => {
    void tick;
    const out: Record<string, FilmCard> = {};
    for (const id of ids) {
      const cached = filmDetailCache.get(id);
      if (cached) {
        out[id] = cached;
      } else {
        const info = films[id] ?? (fallbackMeta?.[id]?.title ? { title: fallbackMeta[id].title!, year: fallbackMeta[id].year ?? null } : undefined);
        if (info) {
          out[id] = buildFallbackCard(id, info, fallbackMeta?.[id]?.imdb ?? 0);
        }
      }
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idKey, films, tick]);
}

export function Heading({ children, id }: { children: ReactNode; id?: string }) {
  return (
    <h2 id={id} className="text-xl font-semibold tracking-tight" style={{ fontFamily: "var(--font-display)" }}>
      {children}
    </h2>
  );
}

/** Visual poster strip for films in the Retrato view, hydrating TMDB posters lazily and opening FilmDetailModal on click. */
export function FilmList({
  ids,
  films,
  note,
  fallbackMeta,
}: {
  ids: string[];
  films: Films;
  note?: (id: string) => string | undefined;
  fallbackMeta?: Record<string, { title?: string; year?: number | null; imdb?: number }>;
}) {
  const onSelect = useRetratoFilmSelect();
  const known = useMemo(
    () => ids.filter((id) => Boolean(films[id] || fallbackMeta?.[id]?.title)),
    [ids, films, fallbackMeta],
  );
  const cards = useHydratedFilmCards(known, films, fallbackMeta);

  if (!ids.length) return null;
  const unknown = ids.length - known.length;

  return (
    <div className="mt-3">
      {known.length > 0 && (
        <ul className="flex snap-x snap-mandatory gap-3 overflow-x-auto pb-1">
          {known.map((id) => {
            const card = cards[id];
            if (!card) return null;
            const noteText = note?.(id);
            const yearLabel = card.year > 0 ? String(card.year) : null;
            return (
              <li key={id} className="w-[6.75rem] shrink-0 snap-start sm:w-[7.5rem]">
                <button
                  type="button"
                  onClick={() => onSelect?.(card)}
                  disabled={!onSelect}
                  aria-label={`Ver ficha de ${card.title}${yearLabel ? ` (${yearLabel})` : ""}`}
                  className="group block w-full cursor-pointer text-left transition-transform duration-200 hover:-translate-y-0.5 disabled:cursor-default disabled:hover:translate-y-0"
                >
                  <FilmPoster film={card} compact />
                  <p className="mt-1.5 line-clamp-2 text-xs font-semibold leading-snug" style={{ color: "var(--color-text)" }}>
                    {card.title}
                  </p>
                  {(yearLabel || noteText) && (
                    <p className="mt-0.5 tabular-nums text-[11px] leading-tight" style={muted}>
                      {[yearLabel, noteText].filter(Boolean).join(" · ")}
                    </p>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      )}
      {unknown > 0 && (
        <p className="mt-2 text-xs" style={muted}>
          {unknown === 1 ? "1 película sin título disponible" : `${unknown} películas sin título disponible`}
        </p>
      )}
    </div>
  );
}

/** Lazy disclosure wrapper so collapsed film strips only mount and fetch posters when opened. */
export function ExpandableFilmList({
  summary,
  ids,
  films,
  note,
}: {
  summary: string;
  ids: string[];
  films: Films;
  note?: (id: string) => string | undefined;
}) {
  const [open, setOpen] = useState(false);
  return (
    <details
      className="group mt-3"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary
        className="inline-flex cursor-pointer list-none items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold transition-colors hover:opacity-85"
        style={{
          borderColor: "var(--color-border)",
          backgroundColor: "var(--color-surface-raised)",
          color: "var(--color-lette-orange-text)",
        }}
      >
        <span>{summary}</span>
        <ChevronDown
          className="h-3.5 w-3.5 transition-transform duration-200 group-open:rotate-180"
          aria-hidden="true"
        />
      </summary>
      {open && <FilmList ids={ids} films={films} note={note} />}
    </details>
  );
}
