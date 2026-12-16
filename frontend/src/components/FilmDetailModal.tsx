"use client";

import { ExternalLink, Eye, Play, Tv, X } from "lucide-react";
import { useEffect, useState } from "react";
import { getFilmDetail } from "@/lib/api";
import { buildJustWatchUrl, buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmDetail,
  type RecommendationCard,
  type Vec7,
} from "@/lib/types";
import { DivergingBarChart } from "./DivergingBarChart";
import { FilmPoster } from "./FilmPoster";
import { formatReleaseNote } from "./RecommendationCard";

interface FilmDetailModalProps {
  card: RecommendationCard;
  userVector: Vec7;
  axesMeta: AxisMeta[];
  onClose: () => void;
  onMarkSeen: (tconst: string) => void;
}

export function FilmDetailModal({
  card,
  userVector,
  axesMeta,
  onClose,
  onMarkSeen,
}: FilmDetailModalProps) {
  const [detail, setDetail] = useState<FilmDetail | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(true);

  const { film, explanation } = card;
  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  useEffect(() => {
    let cancelled = false;
    setLoadingOverview(true);
    setDetail(null);
    getFilmDetail(film.tconst)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch(() => {
        if (!cancelled) setDetail(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingOverview(false);
      });
    return () => {
      cancelled = true;
    };
  }, [film.tconst]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const contrastDescriptions = explanation.contrasts.map((axisKey) => {
    const idx = AXES.indexOf(axisKey);
    const meta = metaMap[axisKey];
    if (!meta || idx < 0) return axisKey;
    const pole = (film.m[idx] ?? 0) >= 0 ? meta.pos_label : meta.neg_label;
    return `${meta.neg_label} / ${meta.pos_label}: tira hacia ${pole}`;
  });

  const providers = detail?.providers ?? [];
  const lesserKnown = isLesserKnown(film);
  const reasonBadges = buildReasonBadges(card).filter((b) => b.kind !== "discovery");

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: "rgba(0, 0, 0, 0.72)" }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="film-detail-title"
        className="max-h-[90vh] w-full max-w-3xl overflow-y-auto border p-5 sm:p-7"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
          color: "var(--color-text)",
        }}
      >
        <div className="flex items-center justify-end pb-2">
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar detalle"
            className="border p-2 transition-colors hover:opacity-80"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-5">
          {/* 1. Imagen o tráiler */}
          {detail?.trailer_key ? (
            <div
              className="aspect-video w-full overflow-hidden border"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <iframe
                title={`Tráiler de ${film.title}`}
                src={`https://www.youtube-nocookie.com/embed/${detail.trailer_key}?rel=0&modestbranding=1&playsinline=1`}
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowFullScreen
                className="h-full w-full"
              />
            </div>
          ) : detail?.backdrop_url ? (
            <div
              className="aspect-video w-full overflow-hidden border"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={detail.backdrop_url}
                alt={`Escena de ${film.title}`}
                referrerPolicy="no-referrer"
                className="h-full w-full object-cover"
              />
            </div>
          ) : (
            <div className="mx-auto w-44 sm:w-52">
              <FilmPoster film={film} resolution="w780" compact />
            </div>
          )}

          {/* 2. Título */}
          <div className="space-y-2 border-b pb-4" style={{ borderColor: "var(--color-border)" }}>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h2
                    id="film-detail-title"
                    className="text-2xl font-semibold tracking-tight sm:text-3xl"
                    style={{ fontFamily: "var(--font-display)" }}
                  >
                    {film.title}
                  </h2>
                  {lesserKnown && (
                    <span
                      className="border px-2 py-0.5 text-xs font-semibold"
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
                </div>
                <p className="text-sm tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                  {film.year}
                  {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                  {film.director_names.length > 0 ? ` · ${film.director_names.join(", ")}` : ""}
                  {` · ★ ${film.average_rating.toFixed(1)} (${film.num_votes.toLocaleString("es-AR")} votos)`}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {detail?.trailer_search_url && !detail?.trailer_key && (
                  <a
                    href={detail.trailer_search_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                    style={{
                      backgroundColor: "var(--color-accent)",
                      color: "var(--color-accent-contrast)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <Play className="h-3.5 w-3.5" />
                    Buscar tráiler en YouTube
                  </a>
                )}

                <button
                  type="button"
                  onClick={() => {
                    onMarkSeen(film.tconst);
                    onClose();
                  }}
                  className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-colors hover:opacity-90"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <Eye className="h-3.5 w-3.5" />
                  Ya la vi (ocultar)
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {film.genres.map((g) => (
                <span
                  key={g}
                  className="border px-2 py-0.5 text-xs"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text-muted)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {g}
                </span>
              ))}
            </div>
          </div>

          {/* 3. Descripción */}
          <div className="space-y-1.5">
            <h3 className="text-xs font-semibold uppercase tracking-wide" style={{ color: "var(--color-text-muted)" }}>
              Descripción
            </h3>
            {loadingOverview ? (
              <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                Cargando sinopsis y opciones para ver...
              </p>
            ) : detail?.overview ? (
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
                {detail.overview}
              </p>
            ) : (
              <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                Sin sinopsis disponible en la ficha del catálogo.
              </p>
            )}
          </div>

          {/* 4. Dónde verla */}
          <div
            className="space-y-2 border p-3.5 text-xs"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span
                className="inline-flex items-center gap-1.5 font-semibold"
                style={{ color: "var(--color-text)" }}
              >
                <Tv className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                Dónde verla
              </span>
              {detail?.watch_link && (
                <a
                  href={detail.watch_link}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 underline"
                  style={{ color: "var(--color-text-muted)" }}
                >
                  Ver disponibilidad en TMDB / JustWatch
                  <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {providers.length > 0 ? (
                providers.map((provider) => (
                  <a
                    key={provider.name}
                    href={provider.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 border px-2.5 py-1 font-medium transition-opacity hover:opacity-85"
                    style={{
                      backgroundColor: "var(--color-surface)",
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
                    backgroundColor: "var(--color-surface)",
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
          </div>

          {/* 5. Por qué te la recomendamos */}
          <div className="space-y-4 border-t pt-4" style={{ borderColor: "var(--color-border)" }}>
            <h3 className="text-base font-semibold" style={{ fontFamily: "var(--font-display)" }}>
              Por qué te la recomendamos
            </h3>

            <div className="flex flex-wrap gap-1.5 text-xs">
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
            </div>

            {explanation.release && (
              <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                {formatReleaseNote(explanation.release)}
              </p>
            )}

            <DivergingBarChart
              axesMeta={axesMeta}
              vector={userVector}
              compareVector={film.m}
              compareLabel={film.title}
            />

            <div className="grid gap-1.5 sm:grid-cols-2">
              {AXES.map((key, idx) => {
                const pct = explanation.contributions[key] ?? 0;
                const meta = metaMap[key];
                const label = meta ? ((film.m[idx] ?? 0) >= 0 ? meta.pos_label : meta.neg_label) : key;
                return (
                  <div
                    key={key}
                    className="flex items-center justify-between border px-2.5 py-1.5 text-xs"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <span className="truncate" style={{ color: "var(--color-text-muted)" }}>
                      {label}
                    </span>
                    <span className="font-semibold tabular-nums" style={{ color: "var(--color-text)" }}>
                      {Math.round(pct)}%
                    </span>
                  </div>
                );
              })}
            </div>

            {contrastDescriptions.length > 0 && (
              <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                <strong style={{ color: "var(--color-text)" }}>Dónde rompe con vos:</strong>{" "}
                {contrastDescriptions.join(" · ")}.
              </p>
            )}

            {explanation.anchors.length > 0 && (
              <div className="space-y-2.5 pt-2">
                <h4 className="text-sm font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                  Películas ancla de tu historial
                </h4>
                <div className="grid grid-cols-3 gap-3">
                  {explanation.anchors.slice(0, 3).map((anchor) => (
                    <div key={anchor.tconst} className="space-y-1">
                      <FilmPoster film={anchor} compact />
                      <p className="line-clamp-1 text-xs font-medium" style={{ color: "var(--color-text)" }}>
                        {anchor.title}
                      </p>
                      <p className="text-[11px] tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                        {anchor.year}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
