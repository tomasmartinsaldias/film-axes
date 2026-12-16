"use client";

import { Compass, ExternalLink, Eye, Play, Tv } from "lucide-react";
import { useEffect, useState } from "react";
import { getFilmDetail } from "@/lib/api";
import { buildJustWatchUrl, buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmDetail,
  type RecommendationCard,
} from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

interface StreamingHeroProps {
  card: RecommendationCard;
  axesMeta: AxisMeta[];
  onOpenDetail: (card: RecommendationCard) => void;
  onOpenTrailerFeed: () => void;
  onMarkSeen?: (tconst: string) => void;
}

export function StreamingHero({
  card,
  axesMeta,
  onOpenDetail,
  onOpenTrailerFeed,
  onMarkSeen,
}: StreamingHeroProps) {
  const [detail, setDetail] = useState<FilmDetail | null>(null);
  const { film, explanation } = card;
  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  useEffect(() => {
    let cancelled = false;
    setDetail(null);
    getFilmDetail(film.tconst)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch(() => {
        if (!cancelled) setDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [film.tconst]);

  const topAxes = AXES.map((key, idx) => ({
    key,
    pct: explanation.contributions[key] ?? 0,
    filmVal: film.m[idx] ?? 0,
  }))
    .filter((item) => item.pct >= 1)
    .sort((a, b) => b.pct - a.pct)
    .slice(0, 2);

  const atmosphericUrl = detail?.image_urls?.[0] || detail?.backdrop_url || film.poster_url;
  const providers = detail?.providers ?? [];
  const lesserKnown = isLesserKnown(film, "optimal");
  const reasonBadges = buildReasonBadges(card, "optimal").filter((b) => b.kind !== "discovery");

  return (
    <section
      aria-label="Destacado en tu Zona Óptima"
      className="relative overflow-hidden border"
      style={{
        backgroundColor: "var(--color-surface)",
        borderColor: "var(--color-border)",
        borderRadius: "var(--radius-lg)",
      }}
    >
      {/* Full-bleed atmospheric artwork blended smoothly into the surface */}
      {atmosphericUrl && (
        <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={atmosphericUrl}
            alt=""
            referrerPolicy="no-referrer"
            className="h-full w-full scale-105 object-cover opacity-35"
          />
          <div
            className="absolute inset-0"
            style={{
              background:
                "linear-gradient(95deg, var(--color-surface) 28%, color-mix(in srgb, var(--color-surface) 82%, transparent) 62%, color-mix(in srgb, var(--color-surface) 35%, transparent) 100%)",
            }}
          />
          <div
            className="absolute inset-0"
            style={{
              background:
                "linear-gradient(to top, var(--color-surface) 8%, transparent 55%)",
            }}
          />
        </div>
      )}

      <div className="relative z-10 grid items-center gap-6 p-5 sm:p-7 md:grid-cols-[175px_1fr]">
        {/* 1. Imagen */}
        <div className="mx-auto w-40 sm:w-44 md:w-full">
          <FilmPoster film={film} resolution="w780" />
        </div>

        <div className="space-y-3.5">
          {/* 2. Título */}
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span
                className="border px-2 py-0.5 font-semibold"
                style={{
                  backgroundColor: "var(--color-accent)",
                  borderColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Tu mejor coincidencia
              </span>
              {lesserKnown && (
                <span
                  className="border px-2 py-0.5 font-semibold"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-accent)",
                    color: "var(--color-accent)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  Quizás no la conozcas
                </span>
              )}
              <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                {film.year}
                {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                {` · IMDb ${film.average_rating.toFixed(1)}`}
                {film.genres.length > 0 ? ` · ${film.genres.slice(0, 3).join(", ")}` : ""}
                {film.director_names.length > 0 ? ` · ${film.director_names.join(", ")}` : ""}
              </span>
            </div>

            <h2
              className="text-2xl leading-tight font-semibold tracking-tight sm:text-4xl"
              style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
            >
              {film.title}
            </h2>
          </div>

          {/* 3. Descripción */}
          <p
            className="line-clamp-2 max-w-2xl text-sm leading-relaxed"
            style={{ color: "var(--color-text)" }}
          >
            {detail?.overview || `${film.title} (${film.year}) — ${film.genres.join(", ")}.`}
          </p>

          {/* 4. Dónde verla */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span
              className="inline-flex items-center gap-1 font-medium"
              style={{ color: "var(--color-text-muted)" }}
            >
              <Tv className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
              Dónde verla:
            </span>
            {providers.length > 0 ? (
              providers.slice(0, 5).map((provider) => (
                <a
                  key={provider.name}
                  href={provider.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 border px-2.5 py-1 font-medium transition-opacity hover:opacity-85"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {provider.name}
                  <ExternalLink className="h-3 w-3" style={{ color: "var(--color-text-muted)" }} />
                </a>
              ))
            ) : (
              <a
                href={buildJustWatchUrl(film.title, film.year)}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 border px-2.5 py-1 font-medium transition-opacity hover:opacity-85"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Buscar dónde verla en JustWatch
                <ExternalLink className="h-3 w-3" style={{ color: "var(--color-text-muted)" }} />
              </a>
            )}
          </div>

          {/* 5. Por qué te la recomendamos */}
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {reasonBadges.map((badge) => (
              <span
                key={badge.id}
                className="border px-2.5 py-1 font-medium"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {badge.label}
              </span>
            ))}

            {topAxes.map((item) => {
              const meta = metaMap[item.key];
              const label = meta
                ? item.filmVal >= 0
                  ? meta.pos_label
                  : meta.neg_label
                : item.key;
              const dotColor =
                item.filmVal >= 0 ? "var(--color-pole-positive)" : "var(--color-pole-negative)";
              return (
                <span
                  key={item.key}
                  className="inline-flex items-center gap-1.5 border px-2.5 py-1 font-medium"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  <span
                    className="inline-block h-2 w-2 rounded-full"
                    style={{ backgroundColor: dotColor }}
                    aria-hidden="true"
                  />
                  {label}
                  <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                    {Math.round(item.pct)}%
                  </span>
                </span>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            <button
              type="button"
              onClick={() => onOpenDetail(card)}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-semibold transition-opacity hover:opacity-90"
              style={{
                backgroundColor: "var(--color-accent)",
                color: "var(--color-accent-contrast)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Play className="h-4 w-4" />
              Ver tráiler y ficha
            </button>

            <button
              type="button"
              onClick={onOpenTrailerFeed}
              className="inline-flex items-center gap-2 border px-4 py-2 text-sm font-medium transition-colors hover:opacity-90"
              style={{
                backgroundColor: "var(--color-surface-raised)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Compass className="h-4 w-4" style={{ color: "var(--color-accent)" }} />
              Ir a Descubrite
            </button>

            {onMarkSeen && (
              <button
                type="button"
                onClick={() => onMarkSeen(film.tconst)}
                className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-medium transition-colors hover:opacity-90"
                style={{
                  backgroundColor: "transparent",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Eye className="h-3.5 w-3.5" />
                Ya la vi
              </button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
