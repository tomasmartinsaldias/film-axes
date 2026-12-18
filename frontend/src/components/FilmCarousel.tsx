"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import type { FilmCard } from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

export interface CarouselItem {
  key: string;
  film: FilmCard;
  body: ReactNode;
}

const GEL_VARS = ["--gel-amber", "--gel-sky", "--gel-magenta", "--gel-green", "--gel-congo"] as const;

const ARROW_CLASS =
  "absolute top-[35%] z-10 flex h-10 w-10 cursor-pointer items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] text-[var(--color-text)] shadow-md transition-transform duration-200 hover:scale-105";

/**
 * Películas recomendadas en el chat: pósters grandes en fila, cada uno con su porqué debajo.
 * Las barras de scroll están ocultas en toda la app, así que con mouse se avanza con las flechas.
 */
export function FilmCarousel({
  items,
  onSelect,
}: {
  items: CarouselItem[];
  onSelect: (film: FilmCard) => void;
}) {
  const trackRef = useRef<HTMLUListElement | null>(null);
  const [edges, setEdges] = useState({ prev: false, next: false });

  const updateEdges = useCallback(() => {
    const el = trackRef.current;
    if (!el) return;
    const prev = el.scrollLeft > 4;
    const next = el.scrollLeft + el.clientWidth < el.scrollWidth - 4;
    setEdges((cur) => (cur.prev === prev && cur.next === next ? cur : { prev, next }));
  }, []);

  useEffect(() => {
    updateEdges();
    const el = trackRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(updateEdges);
    observer.observe(el);
    return () => observer.disconnect();
  }, [items.length, updateEdges]);

  const scrollByPage = (direction: 1 | -1) => {
    const el = trackRef.current;
    el?.scrollBy({ left: direction * el.clientWidth * 0.8, behavior: "smooth" });
  };

  return (
    <div className="relative my-4">
      <ul
        ref={trackRef}
        onScroll={updateEdges}
        className="flex snap-x snap-mandatory gap-5 overflow-x-auto pb-2"
      >
        {items.map((item, index) => (
          <li key={item.key} className="w-[clamp(10rem,62%,15.5rem)] shrink-0 snap-start">
            <button
              type="button"
              onClick={() => onSelect(item.film)}
              aria-label={`Ver ficha de ${item.film.title} (${item.film.year})`}
              className="film-gel animate-poster-in relative block w-full cursor-pointer overflow-hidden rounded-[var(--radius-sm)] shadow-sm focus-visible:outline-offset-4"
            >
              <FilmPoster film={item.film} resolution="w780" className="w-full" />
              <span
                aria-hidden="true"
                className="film-gel-layer"
                style={{ backgroundColor: `var(${GEL_VARS[index % GEL_VARS.length]})` }}
              />
            </button>
            <div className="mt-3 whitespace-pre-wrap text-[15px] leading-[1.65] text-[var(--color-text)]">
              {item.body}
            </div>
          </li>
        ))}
      </ul>
      {edges.prev && (
        <button
          type="button"
          onClick={() => scrollByPage(-1)}
          aria-label="Ver películas anteriores"
          className={`${ARROW_CLASS} left-1`}
        >
          <ChevronLeft className="h-5 w-5" aria-hidden="true" />
        </button>
      )}
      {edges.next && (
        <button
          type="button"
          onClick={() => scrollByPage(1)}
          aria-label="Ver más películas"
          className={`${ARROW_CLASS} right-1`}
        >
          <ChevronRight className="h-5 w-5" aria-hidden="true" />
        </button>
      )}
    </div>
  );
}
