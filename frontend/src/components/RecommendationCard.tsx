"use client";

import { Bookmark, BookmarkCheck, ChevronDown, ChevronUp, Eye, Film, Heart, ThumbsDown } from "lucide-react";
import { useState } from "react";
import { buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmCard,
  type RecommendationCard as RecommendationCardData,
  type ReleaseNote,
} from "@/lib/types";

interface RecommendationCardProps {
  card: RecommendationCardData;
  axesMeta: AxisMeta[];
  onSelect: (card: RecommendationCardData) => void;
  laneKey?: string;
  onMarkSeen?: (tconst: string) => void;
  onLikeFilm?: (film: FilmCard) => void;
  onDislikeFilm?: (film: FilmCard) => void;
  inWishlist?: boolean;
  onToggleWishlist?: (film: FilmCard) => void;
  feedbackStatus?: "seen" | "like" | "dislike";
}

const ROLE_LABELS: Record<string, string> = {
  director: "de dirección",
  writer: "de guion",
  cinematographer: "de fotografía",
  editor: "de montaje",
  composer: "de música",
};

export function formatReleaseNote(release: ReleaseNote): string {
  if (!release.via) {
    return `Estreno ${release.year}`;
  }
  const roleKey = release.role ?? "";
  if (roleKey === "director" && release.person) {
    return `Estreno ${release.year} · de ${release.person} (${release.via.title}, que viste)`;
  }
  const roleLabel = ROLE_LABELS[roleKey] ?? "del equipo";
  return `Estreno ${release.year} · mismo equipo ${roleLabel} que ${release.via.title}`;
}

export function RecommendationCard({
  card,
  axesMeta,
  onSelect,
  laneKey,
  onMarkSeen,
  onLikeFilm,
  onDislikeFilm,
  inWishlist = false,
  onToggleWishlist,
  feedbackStatus,
}: RecommendationCardProps) {
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const { film, explanation } = card;
  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  const topContributions = AXES.map((key, idx) => ({
    key,
    pct: explanation.contributions[key] ?? 0,
    filmVal: film.m[idx] ?? 0,
  }))
    .filter((item) => item.pct >= 1)
    .sort((a, b) => b.pct - a.pct)
    .slice(0, 2);

  const contrastLabels = explanation.contrasts.slice(0, 2).map((axisKey) => {
    const idx = AXES.indexOf(axisKey);
    const meta = metaMap[axisKey];
    if (!meta || idx < 0) return axisKey;
    return (film.m[idx] ?? 0) >= 0 ? meta.pos_label : meta.neg_label;
  });

  const lesserKnown = isLesserKnown(film, laneKey);
  const socialBadge = buildReasonBadges(card, laneKey).find((b) => b.kind === "social");
  const posterUrl = film.poster_url
    ? film.poster_url.replace("/t/p/w342/", "/t/p/w500/")
    : null;

  const isLiked = feedbackStatus === "like";
  const isDisliked = feedbackStatus === "dislike";
  const isSeen = feedbackStatus === "seen" || isLiked || isDisliked;

  return (
    <article
      className={`group relative aspect-[4/5] w-[260px] shrink-0 snap-start overflow-hidden border transition-all duration-300 sm:w-[288px] sm:hover:z-10 sm:hover:scale-[1.02] ${
        isDisliked ? "opacity-60 hover:opacity-100" : ""
      }`}
      style={{
        backgroundColor: "var(--color-surface)",
        borderColor: isLiked ? "var(--color-accent)" : "var(--color-border)",
        borderRadius: "var(--radius-lg)",
      }}
    >
      {/* Full-bleed background poster artwork */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true">
        {posterUrl ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={posterUrl}
            alt={`Póster de ${film.title} (${film.year})`}
            loading="lazy"
            referrerPolicy="no-referrer"
            className="h-full w-full object-cover object-top transition-transform duration-500 sm:group-hover:scale-105"
          />
        ) : (
          <div
            className="flex h-full w-full flex-col justify-between p-4"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              color: "var(--color-text-muted)",
            }}
          >
            <span className="text-[11px] uppercase tracking-wider">{film.year}</span>
            <p
              className="line-clamp-3 text-lg leading-tight font-semibold"
              style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
            >
              {film.title}
            </p>
          </div>
        )}
      </div>

      {/* Resting bottom scrim */}
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            "linear-gradient(to top, var(--color-media-scrim) 0%, var(--color-media-scrim-mid) 44%, transparent 78%)",
        }}
        aria-hidden="true"
      />

      {/* Deeper scrim when hovered/focused on desktop or expanded on mobile */}
      <div
        className={`pointer-events-none absolute inset-0 transition-opacity duration-300 ${
          mobileExpanded
            ? "opacity-100"
            : "opacity-0 sm:group-hover:opacity-100 sm:group-focus-within:opacity-100"
        }`}
        style={{
          background:
            "linear-gradient(to top, var(--color-media-scrim) 15%, var(--color-media-scrim-mid) 62%, rgba(10, 10, 12, 0.34) 100%)",
        }}
        aria-hidden="true"
      />

      {/* Stretched primary click surface (no nested buttons) */}
      <button
        type="button"
        onClick={() => onSelect(card)}
        aria-label={`Ver explicación de ${film.title} (${film.year})`}
        className="absolute inset-0 z-10 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-[-2px]"
      />

      {/* Top badges over image */}
      <div className="pointer-events-none absolute inset-x-3 top-3 z-20 flex items-center justify-between gap-2">
        <span
          className="border px-2 py-0.5 text-[11px] font-semibold tabular-nums backdrop-blur-xs"
          style={{
            backgroundColor: "var(--color-media-pill-bg)",
            borderColor: "var(--color-media-pill-border)",
            color: "var(--color-media-text)",
            borderRadius: "var(--radius-sm)",
          }}
        >
          IMDb {film.average_rating.toFixed(1)}
        </span>
        {lesserKnown && (
          <span
            className="border px-2 py-0.5 text-[10px] font-semibold backdrop-blur-xs"
            style={{
              backgroundColor: "var(--color-media-pill-bg)",
              borderColor: "var(--color-accent)",
              color: "var(--color-media-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            Quizás no la conozcas
          </span>
        )}
      </div>

      {/* Overlay typography + hover/mobile details + action buttons */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 flex flex-col justify-end p-3.5">
        <div className="space-y-1">
          <h3
            className="line-clamp-2 text-lg leading-tight font-semibold drop-shadow-xs"
            style={{ fontFamily: "var(--font-display)", color: "var(--color-media-text)" }}
          >
            {film.title}
          </h3>
          <p className="line-clamp-1 text-xs tabular-nums" style={{ color: "var(--color-media-text-muted)" }}>
            {film.year}
            {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
            {film.genres.length > 0 ? ` · ${film.genres.slice(0, 2).join(", ")}` : ""}
          </p>
        </div>

        {/* Detail & why-recommended block revealed on desktop hover/focus or mobile "+ Info" */}
        <div
          className={`overflow-hidden transition-all duration-300 ${
            mobileExpanded
              ? "mt-2.5 max-h-64 opacity-100"
              : "max-h-0 opacity-0 sm:group-hover:mt-2.5 sm:group-hover:max-h-64 sm:group-hover:opacity-100 sm:group-focus-within:mt-2.5 sm:group-focus-within:max-h-64 sm:group-focus-within:opacity-100"
          }`}
        >
          <div className="space-y-2 border-t pt-2 text-[11px]" style={{ borderColor: "var(--color-media-pill-border)" }}>
            {film.director_names[0] && (
              <p className="line-clamp-1" style={{ color: "var(--color-media-text-muted)" }}>
                Dir. {film.director_names[0]}
              </p>
            )}

            {topContributions.length > 0 ? (
              <ul className="space-y-1">
                {topContributions.map((item) => {
                  const meta = metaMap[item.key];
                  const label = meta
                    ? item.filmVal >= 0
                      ? meta.pos_label
                      : meta.neg_label
                    : item.key;
                  const barColor =
                    item.filmVal >= 0
                      ? "var(--color-pole-positive)"
                      : "var(--color-pole-negative)";
                  return (
                    <li key={item.key} className="space-y-0.5">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="truncate font-medium" style={{ color: "var(--color-media-text)" }}>
                          {label}
                        </span>
                        <span
                          className="shrink-0 font-semibold tabular-nums"
                          style={{ color: "var(--color-media-text)" }}
                        >
                          {Math.round(item.pct)}%
                        </span>
                      </div>
                      <div
                        className="h-1 w-full overflow-hidden"
                        style={{
                          backgroundColor: "rgba(255, 255, 255, 0.16)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        <div
                          className="h-full"
                          style={{
                            width: `${Math.min(100, Math.round(item.pct))}%`,
                            backgroundColor: barColor,
                          }}
                        />
                      </div>
                    </li>
                  );
                })}
              </ul>
            ) : (
              <p style={{ color: "var(--color-media-text-muted)" }}>A otras personas les gustó</p>
            )}

            {explanation.anchors.length > 0 && (
              <p className="line-clamp-2 leading-snug" style={{ color: "var(--color-media-text-muted)" }}>
                <span className="font-medium" style={{ color: "var(--color-media-text)" }}>
                  Porque te gustó{" "}
                </span>
                {explanation.anchors
                  .slice(0, 2)
                  .map((a) => a.title)
                  .join(", ")}
              </p>
            )}

            {explanation.release && (
              <p className="line-clamp-2 leading-snug" style={{ color: "var(--color-media-text-muted)" }}>
                {formatReleaseNote(explanation.release)}
              </p>
            )}

            <div className="flex flex-wrap gap-1">
              {socialBadge && (
                <span
                  className="border px-1.5 py-0.5 text-[10px]"
                  style={{
                    backgroundColor: "var(--color-media-pill-bg)",
                    borderColor: "var(--color-media-pill-border)",
                    color: "var(--color-media-text-muted)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {socialBadge.label}
                </span>
              )}
              {explanation.consensus_deviation && (
                <span
                  className="border px-1.5 py-0.5 text-[10px] font-medium"
                  style={{
                    backgroundColor: "var(--color-media-pill-bg)",
                    borderColor: "var(--color-accent)",
                    color: "var(--color-media-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  Desvío del consenso
                </span>
              )}
              {contrastLabels.length > 0 && (
                <span
                  className="line-clamp-1 border px-1.5 py-0.5 text-[10px]"
                  style={{
                    backgroundColor: "var(--color-media-pill-bg)",
                    borderColor: "var(--color-media-pill-border)",
                    color: "var(--color-media-text-muted)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  Rompe en: {contrastLabels.join(" · ")}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Action buttons placed cleanly over the image */}
        <div
          className={`pointer-events-auto relative z-30 mt-2.5 flex items-center gap-1.5 transition-opacity duration-200 ${
            mobileExpanded
              ? "opacity-100"
              : "opacity-100 sm:opacity-0 sm:group-hover:opacity-100 sm:group-focus-within:opacity-100"
          }`}
        >
          <button
            type="button"
            onClick={() => onSelect(card)}
            className="inline-flex flex-1 items-center justify-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <Film className="h-3 w-3" />
            Ver ficha
          </button>

          {onMarkSeen && (
            <button
              type="button"
              aria-pressed={isSeen}
              onClick={() => onMarkSeen(film.tconst)}
              className="inline-flex items-center justify-center gap-1 border px-2 py-1.5 text-[11px] font-medium backdrop-blur-xs transition-opacity hover:opacity-90"
              style={{
                backgroundColor: "var(--color-media-pill-bg)",
                borderColor: isSeen ? "var(--color-accent)" : "var(--color-media-pill-border)",
                color: "var(--color-media-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <Eye className="h-3 w-3" />
              Ya la vi
            </button>
          )}

          {onToggleWishlist && (
            <button
              type="button"
              onClick={() => onToggleWishlist(film)}
              aria-label={
                inWishlist
                  ? `Quitar de Mi lista: ${film.title}`
                  : `Quiero ver ${film.title}`
              }
              aria-pressed={inWishlist}
              title={inWishlist ? "En Mi lista (quitar)" : "Quiero ver (guardar en Mi lista)"}
              className="inline-flex items-center justify-center border p-1.5 backdrop-blur-xs transition-opacity hover:opacity-90"
              style={{
                backgroundColor: inWishlist ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                borderColor: inWishlist ? "var(--color-accent)" : "var(--color-media-pill-border)",
                color: inWishlist ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              {inWishlist ? <BookmarkCheck className="h-3.5 w-3.5" /> : <Bookmark className="h-3.5 w-3.5" />}
            </button>
          )}

          {onLikeFilm && (
            <button
              type="button"
              aria-pressed={isLiked}
              onClick={() => onLikeFilm(film)}
              aria-label={`Me gustó ${film.title}`}
              title="Ya la vi · Me gustó"
              className="inline-flex items-center justify-center border p-1.5 backdrop-blur-xs transition-opacity hover:opacity-90"
              style={{
                backgroundColor: isLiked ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                borderColor: isLiked ? "var(--color-accent)" : "var(--color-media-pill-border)",
                color: isLiked ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <Heart className="h-3.5 w-3.5" />
            </button>
          )}

          {onDislikeFilm && (
            <button
              type="button"
              aria-pressed={isDisliked}
              onClick={() => onDislikeFilm(film)}
              aria-label={`No me interesa ${film.title}`}
              title="No me interesa"
              className="inline-flex items-center justify-center border p-1.5 backdrop-blur-xs transition-opacity hover:opacity-90"
              style={{
                backgroundColor: "var(--color-media-pill-bg)",
                borderColor: isDisliked ? "var(--color-accent)" : "var(--color-media-pill-border)",
                color: "var(--color-media-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <ThumbsDown className="h-3.5 w-3.5" />
            </button>
          )}

          <button
            type="button"
            aria-expanded={mobileExpanded}
            aria-label={mobileExpanded ? `Ocultar detalle de ${film.title}` : `Más info de ${film.title}`}
            onClick={() => setMobileExpanded((prev) => !prev)}
            className="inline-flex items-center justify-center border px-2 py-1.5 text-[11px] font-medium backdrop-blur-xs sm:hidden"
            style={{
              backgroundColor: "var(--color-media-pill-bg)",
              borderColor: "var(--color-media-pill-border)",
              color: "var(--color-media-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            {mobileExpanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>
    </article>
  );
}
