"use client";

import { Bookmark, BookmarkCheck, ExternalLink, Film, Heart, ThumbsDown, Tv } from "lucide-react";
import { useEffect, useState } from "react";
import { getFilmDetail } from "@/lib/api";
import { buildJustWatchUrl, buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  type AxisMeta,
  type FilmCard,
  type FilmDetail,
  type RecommendationCard,
} from "@/lib/types";

interface StreamingHeroProps {
  card: RecommendationCard;
  axesMeta: AxisMeta[];
  onOpenDetail: (card: RecommendationCard) => void;
  onOpenTrailerFeed?: () => void;
  onMarkSeen?: (tconst: string) => void;
  onLikeFilm?: (film: FilmCard) => void;
  onDislikeFilm?: (film: FilmCard) => void;
  feedbackStatus?: "seen" | "like" | "dislike";
  inWishlist?: boolean;
  onToggleWishlist?: (film: FilmCard) => void;
}

export function StreamingHero({
  card,
  onOpenDetail,
  onLikeFilm,
  onDislikeFilm,
  feedbackStatus,
  inWishlist = false,
  onToggleWishlist,
}: StreamingHeroProps) {
  const [detail, setDetail] = useState<FilmDetail | null>(null);
  const { film } = card;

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

  const upgradedPoster = film.poster_url
    ? film.poster_url.replace("/t/p/w500/", "/t/p/w1280/").replace("/t/p/w342/", "/t/p/w1280/")
    : null;
  const artworkUrl = detail?.image_urls?.[0] || detail?.backdrop_url || upgradedPoster;
  const providers = detail?.providers ?? [];
  const lesserKnown = isLesserKnown(film, "optimal");
  const reasonBadges = buildReasonBadges(card, "optimal").filter((b) => b.kind !== "discovery");

  const overMedia = Boolean(artworkUrl);
  const isLiked = feedbackStatus === "like";
  const isDisliked = feedbackStatus === "dislike";
  const textPrimary = overMedia ? "var(--color-media-text)" : "var(--color-text)";
  const textSecondary = overMedia ? "var(--color-media-text-muted)" : "var(--color-text-muted)";
  const pillBg = overMedia ? "var(--color-media-pill-bg)" : "var(--color-surface-raised)";
  const pillBorder = overMedia ? "var(--color-media-pill-border)" : "var(--color-border)";

  return (
    <section
      aria-label="Destacado en tu Zona Óptima"
      className="relative flex min-h-[430px] w-full items-end overflow-hidden sm:min-h-[510px] lg:min-h-[570px]"
      style={{
        backgroundColor: "var(--color-background)",
      }}
    >
      {/* Full-bleed 100vw artwork dissolving smoothly into canvas */}
      {artworkUrl && (
        <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={artworkUrl}
            alt={`Imagen de ${film.title}`}
            referrerPolicy="no-referrer"
            className="h-full w-full object-cover object-[center_22%]"
          />
          <div
            className="absolute inset-0"
            style={{
              background:
                "linear-gradient(to top, var(--color-background) 0%, var(--color-media-scrim) 18%, var(--color-media-scrim-mid) 48%, transparent 84%)",
            }}
          />
          <div
            className="absolute inset-0"
            style={{
              background:
                "linear-gradient(90deg, var(--color-media-scrim) 0%, var(--color-media-scrim-mid) 36%, transparent 72%)",
            }}
          />
        </div>
      )}

      {/* Minimalist overlaid editorial info aligned to the 1600px home grid */}
      <div className="relative z-10 mx-auto w-full max-w-[1600px] px-4 pt-24 pb-8 sm:px-8 sm:pb-12 lg:px-10">
        <div className="max-w-2xl space-y-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span
              className="px-2 py-0.5 font-semibold"
              style={{
                backgroundColor: "var(--color-accent)",
                color: "var(--color-accent-contrast)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              Tu mejor coincidencia
            </span>
            {lesserKnown && (
              <span
                className="border px-2 py-0.5 font-semibold backdrop-blur-xs"
                style={{
                  backgroundColor: pillBg,
                  borderColor: "var(--color-accent)",
                  color: textPrimary,
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Quizás no la conozcas
              </span>
            )}
            <span className="tabular-nums" style={{ color: textSecondary }}>
              {film.year}
              {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
              {` · IMDb ${film.average_rating.toFixed(1)}`}
              {film.genres.length > 0 ? ` · ${film.genres.slice(0, 3).join(", ")}` : ""}
            </span>
          </div>

          <h2
            className="text-3xl leading-[1.04] font-semibold tracking-tight sm:text-5xl lg:text-6xl"
            style={{ fontFamily: "var(--font-display)", color: textPrimary }}
          >
            {film.title}
          </h2>

          <p
            className="line-clamp-2 max-w-xl text-sm leading-relaxed sm:text-base"
            style={{ color: textSecondary }}
          >
            {detail?.overview || `${film.title} (${film.year}) — ${film.genres.join(", ")}.`}
          </p>

          {/* Compact watch providers + 1 primary reason cue */}
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {providers.length > 0 ? (
              providers.slice(0, 2).map((provider) => (
                <a
                  key={provider.name}
                  href={provider.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 border px-2.5 py-1 font-medium backdrop-blur-md transition-opacity hover:opacity-85"
                  style={{
                    backgroundColor: pillBg,
                    borderColor: pillBorder,
                    color: textPrimary,
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  <Tv className="h-3 w-3" style={{ color: "var(--color-accent)" }} />
                  {provider.name}
                  <ExternalLink className="h-2.5 w-2.5" style={{ color: textSecondary }} />
                </a>
              ))
            ) : (
              <a
                href={buildJustWatchUrl(film.title, film.year)}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 border px-2.5 py-1 font-medium backdrop-blur-md transition-opacity hover:opacity-85"
                style={{
                  backgroundColor: pillBg,
                  borderColor: pillBorder,
                  color: textPrimary,
                  borderRadius: "var(--radius-sm)",
                }}
              >
                <Tv className="h-3 w-3" style={{ color: "var(--color-accent)" }} />
                Dónde verla en JustWatch
                <ExternalLink className="h-2.5 w-2.5" style={{ color: textSecondary }} />
              </a>
            )}

            {reasonBadges.slice(0, 1).map((badge) => (
              <span
                key={badge.id}
                className="border px-2.5 py-1 font-medium backdrop-blur-md"
                style={{
                  backgroundColor: pillBg,
                  borderColor: pillBorder,
                  color: textPrimary,
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {badge.label}
              </span>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <button
              type="button"
              onClick={() => onOpenDetail(card)}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90"
              style={{
                backgroundColor: "var(--color-accent)",
                color: "var(--color-accent-contrast)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Film className="h-4 w-4" />
              Ver ficha
            </button>

            {onToggleWishlist && (
              <button
                type="button"
                aria-pressed={inWishlist}
                aria-label={inWishlist ? `Quitar de Mi lista: ${film.title}` : `Quiero ver ${film.title}`}
                title={inWishlist ? "En Mi lista (quitar)" : "Quiero ver (guardar en Mi lista)"}
                onClick={() => onToggleWishlist(film)}
                className="inline-flex h-10 w-10 items-center justify-center border backdrop-blur-md transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: inWishlist ? "var(--color-accent)" : pillBg,
                  borderColor: inWishlist ? "var(--color-accent)" : pillBorder,
                  color: inWishlist ? "var(--color-accent-contrast)" : textPrimary,
                  borderRadius: "var(--radius-md)",
                }}
              >
                {inWishlist ? (
                  <BookmarkCheck className="h-4 w-4" />
                ) : (
                  <Bookmark className="h-4 w-4" />
                )}
              </button>
            )}

            {onLikeFilm && (
              <button
                type="button"
                aria-pressed={isLiked}
                onClick={() => onLikeFilm(film)}
                aria-label={`Me gustó ${film.title}`}
                title={isLiked ? "Quitar «Me gustó»" : "Ya la vi y me gustó"}
                className="inline-flex h-10 w-10 items-center justify-center border backdrop-blur-md transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: isLiked ? "var(--color-accent)" : pillBg,
                  borderColor: isLiked ? "var(--color-accent)" : pillBorder,
                  color: isLiked ? "var(--color-accent-contrast)" : textPrimary,
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Heart className="h-4 w-4" />
              </button>
            )}

            {onDislikeFilm && (
              <button
                type="button"
                aria-pressed={isDisliked}
                onClick={() => onDislikeFilm(film)}
                aria-label={`No me interesa ${film.title}`}
                title={isDisliked ? "Quitar «No me interesa»" : "No me interesa"}
                className="inline-flex h-10 w-10 items-center justify-center border backdrop-blur-md transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: isDisliked
                    ? "color-mix(in srgb, var(--color-accent) 28%, var(--color-media-pill-bg))"
                    : pillBg,
                  borderColor: isDisliked ? "var(--color-accent)" : pillBorder,
                  color: isDisliked ? textPrimary : textSecondary,
                  borderRadius: "var(--radius-md)",
                }}
              >
                <ThumbsDown className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
