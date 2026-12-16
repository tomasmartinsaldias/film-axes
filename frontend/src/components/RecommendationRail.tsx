"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";
import { useRef } from "react";
import type { AxisMeta, FilmCard, RecommendationCard as RecommendationCardData } from "@/lib/types";
import { RecommendationCard } from "./RecommendationCard";

interface RecommendationRailProps {
  title: string;
  subtitle: string;
  items: RecommendationCardData[];
  axesMeta: AxisMeta[];
  onSelectCard: (card: RecommendationCardData) => void;
  laneKey?: string;
  onLikeFilm?: (film: FilmCard) => void;
  onDislikeFilm?: (film: FilmCard) => void;
  wishlistIds?: Set<string>;
  onToggleWishlist?: (film: FilmCard) => void;
  feedbackMap?: Record<string, "seen" | "like" | "dislike">;
  emptyMessage?: string;
  unmatchedTitles?: string[];
  onLoadMore?: () => void;
  loadingMore?: boolean;
}

export function RecommendationRail({
  title,
  subtitle,
  items,
  axesMeta,
  onSelectCard,
  laneKey,
  onLikeFilm,
  onDislikeFilm,
  wishlistIds,
  onToggleWishlist,
  feedbackMap,
  emptyMessage,
  unmatchedTitles = [],
  onLoadMore,
  loadingMore = false,
}: RecommendationRailProps) {
  const scrollerRef = useRef<HTMLDivElement | null>(null);

  const scrollByAmount = (direction: -1 | 1) => {
    const el = scrollerRef.current;
    if (!el) return;
    el.scrollBy({ left: direction * 420, behavior: "smooth" });
  };

  return (
    <section className="space-y-3" aria-label={title}>
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <h2
              className="text-xl font-semibold tracking-tight sm:text-2xl"
              style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
            >
              {title}
            </h2>
            <span
              className="border px-2 py-0.5 text-xs tabular-nums"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                color: "var(--color-text-muted)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              {items.length}
            </span>
          </div>
          <p className="text-xs sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
            {subtitle}
          </p>
        </div>

        {items.length > 0 && (
          <div className="hidden items-center gap-1.5 sm:flex">
            <button
              type="button"
              onClick={() => scrollByAmount(-1)}
              aria-label={`Desplazar ${title} a la izquierda`}
              className="border p-1.5 transition-colors hover:opacity-80"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => scrollByAmount(1)}
              aria-label={`Desplazar ${title} a la derecha`}
              className="border p-1.5 transition-colors hover:opacity-80"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        )}
      </div>

      {items.length > 0 ? (
        <div
          ref={scrollerRef}
          onScroll={() => {
            if (!onLoadMore || loadingMore) return;
            const el = scrollerRef.current;
            if (!el) return;
            if (el.scrollLeft + el.clientWidth >= el.scrollWidth - 280) {
              onLoadMore();
            }
          }}
          className="flex snap-x gap-4 overflow-x-auto py-2"
        >
          {items.map((card) => (
            <RecommendationCard
              key={card.film.tconst}
              card={card}
              axesMeta={axesMeta}
              onSelect={onSelectCard}
              laneKey={laneKey}
              onLikeFilm={onLikeFilm}
              onDislikeFilm={onDislikeFilm}
              inWishlist={wishlistIds ? wishlistIds.has(card.film.tconst) : false}
              onToggleWishlist={onToggleWishlist}
              feedbackStatus={feedbackMap?.[card.film.tconst]}
            />
          ))}
        </div>
      ) : (
        emptyMessage && (
          <div
            className="border p-4 text-sm"
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              color: "var(--color-text-muted)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {emptyMessage}
          </div>
        )
      )}

      {unmatchedTitles.length > 0 && (
        <details
          className="border p-3 text-xs"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <summary className="cursor-pointer font-medium" style={{ color: "var(--color-text)" }}>
            Sin puntuar en nuestro catálogo ({unmatchedTitles.length})
          </summary>
          <p className="mt-1.5" style={{ color: "var(--color-text-muted)" }}>
            Estas películas de tu watchlist todavía no están en el catálogo procesado:
          </p>
          <ul className="mt-2 flex flex-wrap gap-1.5">
            {unmatchedTitles.map((name) => (
              <li
                key={name}
                className="border px-2 py-0.5"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {name}
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
