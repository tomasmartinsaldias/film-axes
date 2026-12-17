"use client";

import {
  ArrowLeft,
  Bookmark,
  BookmarkCheck,
  Compass,
  ExternalLink,
  Eye,
  Heart,
  Play,
  ThumbsDown,
  Tv,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { getFilmDetail } from "@/lib/api";
import { FILM_PIVOT_PRESETS, type FilmPivotPreset } from "@/lib/copilotSession";
import { buildJustWatchUrl, buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmCard,
  type FilmDetail,
  type RecommendationCard,
  type Vec7,
} from "@/lib/types";
import { useIsMobile } from "@/lib/useIsMobile";
import { DivergingBarChart } from "./DivergingBarChart";
import { FilmPoster } from "./FilmPoster";
import { formatReleaseNote } from "./RecommendationCard";

interface FilmDetailModalProps {
  card: RecommendationCard;
  userVector: Vec7;
  axesMeta: AxisMeta[];
  variant?: "modal" | "drawer";
  onClose: () => void;
  onMarkSeen: (tconst: string) => void;
  onLikeFilm?: (film: FilmCard) => void;
  onDislikeFilm?: (film: FilmCard) => void;
  getFeedbackStatus?: (tconst: string) => "seen" | "like" | "dislike" | undefined;
  isInWishlist?: (tconst: string) => boolean;
  onToggleWishlist?: (film: FilmCard) => void;
  onPivotFromFilm?: (film: FilmCard, preset: FilmPivotPreset) => void;
}

function buildAnchorCard(anchor: FilmCard, userVector: Vec7): RecommendationCard {
  const raw = AXES.map((_axis, idx) =>
    Math.max(0, (userVector[idx] ?? 0) * (anchor.m[idx] ?? 0)),
  );
  const total = raw.reduce((sum, val) => sum + val, 0);
  const contributions: Record<string, number> = {};
  AXES.forEach((key, idx) => {
    contributions[key] = total > 0 ? Math.round((raw[idx] / total) * 100) : 0;
  });
  return {
    film: anchor,
    score: 0,
    explanation: {
      contributions,
      anchors: [],
      consensus_deviation: false,
      contrasts: [],
      release: null,
    },
  };
}

export function FilmDetailModal({
  card,
  userVector,
  axesMeta,
  variant = "modal",
  onClose,
  onMarkSeen,
  onLikeFilm,
  onDislikeFilm,
  getFeedbackStatus,
  isInWishlist,
  onToggleWishlist,
  onPivotFromFilm,
}: FilmDetailModalProps) {
  const isMobile = useIsMobile();
  const [activeCard, setActiveCard] = useState<RecommendationCard>(card);
  const [historyStack, setHistoryStack] = useState<RecommendationCard[]>([]);
  const [showTrailer, setShowTrailer] = useState(false);
  const [detail, setDetail] = useState<FilmDetail | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(true);
  const dialogRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setActiveCard(card);
    setHistoryStack([]);
    setShowTrailer(false);
  }, [card]);

  const { film, explanation } = activeCard;
  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  useEffect(() => {
    let cancelled = false;
    setLoadingOverview(true);
    setDetail(null);
    setShowTrailer(false);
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

  const scrollDialogTop = () => {
    const el = dialogRef.current;
    if (!el) return;
    if (typeof el.scrollTo === "function") {
      el.scrollTo({ top: 0, behavior: "smooth" });
    } else {
      el.scrollTop = 0;
    }
  };

  const openAnchorFilm = (anchor: FilmCard) => {
    setHistoryStack((prev) => [...prev, activeCard]);
    setActiveCard(buildAnchorCard(anchor, userVector));
    setShowTrailer(false);
    scrollDialogTop();
  };

  const handleBack = () => {
    if (historyStack.length === 0) return;
    const previousCard = historyStack[historyStack.length - 1];
    setHistoryStack((prev) => prev.slice(0, -1));
    setActiveCard(previousCard);
    setShowTrailer(false);
    scrollDialogTop();
  };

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
  const similarFilms = detail?.similar_films ?? [];
  const lesserKnown = isLesserKnown(film);
  const reasonBadges = buildReasonBadges(activeCard).filter((b) => b.kind !== "discovery");
  const heroBackdrop = detail?.image_urls?.[1] || detail?.backdrop_url || film.poster_url;
  const isShowingTrailer = Boolean(showTrailer && detail?.trailer_key);
  const savedInWishlist = isInWishlist ? isInWishlist(film.tconst) : false;
  const feedbackStatus = getFeedbackStatus ? getFeedbackStatus(film.tconst) : undefined;
  const isLiked = feedbackStatus === "like";
  const isDisliked = feedbackStatus === "dislike";

  const isDrawer = variant === "drawer";

  return (
    <div
      className={
        isDrawer
          ? "fixed inset-0 z-[60] flex items-stretch justify-end p-0"
          : "fixed inset-0 z-[60] flex items-end justify-center p-0 md:items-center md:p-4"
      }
      style={{ backgroundColor: "rgba(0, 0, 0, 0.78)" }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="film-detail-title"
        className={
          isDrawer
            ? "h-[100dvh] max-h-[100dvh] w-screen max-w-none overflow-y-auto md:w-full md:max-w-xl md:border-l"
            : "h-[100dvh] max-h-[100dvh] w-screen max-w-none overflow-y-auto md:h-auto md:max-h-[92dvh] md:w-full md:max-w-4xl md:border md:rounded-[var(--radius-lg)]"
        }
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          color: "var(--color-text)",
          ...(isMobile ? { width: "100vw", maxWidth: "100vw" } : {}),
        }}
      >
        {/* 1. Imagen (y tráiler grande edge-to-edge solo al pulsar "Ver tráiler") */}
        <div
          className="relative w-full overflow-hidden border-b"
          style={{
            width: "100%",
            backgroundColor: "var(--color-background)",
            borderColor: "var(--color-border)",
          }}
        >
          {!isShowingTrailer && historyStack.length > 0 && (
            <button
              type="button"
              onClick={handleBack}
              className="absolute top-3 left-3 z-30 inline-flex items-center gap-1.5 border px-2.5 py-1.5 text-xs font-medium backdrop-blur-md transition-opacity hover:opacity-85"
              style={{
                backgroundColor: "var(--color-media-pill-bg)",
                borderColor: "var(--color-media-pill-border)",
                color: "var(--color-media-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Volver a «{historyStack[historyStack.length - 1].film.title}»
            </button>
          )}

          {!isShowingTrailer && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Cerrar detalle"
              className="absolute top-3 right-3 z-30 border p-2 transition-colors hover:opacity-80"
              style={{
                backgroundColor: "color-mix(in srgb, var(--color-background) 82%, transparent)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <X className="h-4 w-4" />
            </button>
          )}

          {isShowingTrailer && detail?.trailer_key ? (
            <div className="w-full" style={{ width: "100%" }}>
              <div
                className="flex w-full items-center justify-between gap-2 border-b px-3 py-2.5 sm:px-4"
                style={{
                  width: "100%",
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                }}
              >
                <div className="flex min-w-0 items-center gap-2">
                  {historyStack.length > 0 && (
                    <button
                      type="button"
                      onClick={handleBack}
                      aria-label={`Volver a «${historyStack[historyStack.length - 1].film.title}»`}
                      className="inline-flex shrink-0 items-center gap-1 border px-2 py-1 text-xs font-medium"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <ArrowLeft className="h-3.5 w-3.5" />
                      Volver
                    </button>
                  )}
                  <span
                    className="truncate text-xs font-semibold sm:text-sm"
                    style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
                  >
                    {film.title}
                  </span>
                </div>

                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setShowTrailer(false)}
                    className="border px-2.5 py-1 text-xs font-medium"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Ocultar tráiler
                  </button>
                  <a
                    href={`https://www.youtube.com/watch?v=${detail.trailer_key}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 border px-2.5 py-1 text-xs font-medium"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    YouTube
                    <ExternalLink className="h-3 w-3" />
                  </a>
                  <button
                    type="button"
                    onClick={onClose}
                    aria-label="Cerrar detalle"
                    className="border p-1.5 transition-colors hover:opacity-80"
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
              </div>

              <div
                className="relative aspect-video w-full overflow-hidden"
                style={{
                  position: "relative",
                  width: "100%",
                  aspectRatio: "16 / 9",
                  overflow: "hidden",
                  backgroundColor: "var(--color-background)",
                }}
              >
                <iframe
                  title={`Tráiler de ${film.title}`}
                  src={`https://www.youtube-nocookie.com/embed/${detail.trailer_key}?autoplay=1&rel=0&modestbranding=1&playsinline=1`}
                  width="100%"
                  height="100%"
                  allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                  allowFullScreen
                  className="absolute inset-0 block aspect-video h-full w-full border-0"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    border: 0,
                    display: "block",
                  }}
                />
              </div>
            </div>
          ) : (
            <div className="relative flex min-h-[240px] items-end p-5 pt-14 sm:min-h-[290px] sm:p-7 sm:pt-14">
              {heroBackdrop && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={heroBackdrop}
                  alt=""
                  referrerPolicy="no-referrer"
                  className="absolute inset-0 h-full w-full object-cover opacity-45"
                />
              )}
              <div
                className="pointer-events-none absolute inset-0"
                style={{
                  background:
                    "linear-gradient(to top, var(--color-surface) 6%, color-mix(in srgb, var(--color-surface) 78%, transparent) 48%, transparent 100%)",
                }}
              />
              <div className="relative z-10 flex w-full items-end gap-5">
                <div className="hidden w-28 shrink-0 sm:block">
                  <FilmPoster film={film} resolution="w780" compact />
                </div>
                <div className="min-w-0 flex-1 space-y-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {lesserKnown && (
                      <span
                        className="border px-2 py-0.5 text-[11px] font-semibold"
                        style={{
                          backgroundColor: "var(--color-surface)",
                          borderColor: "var(--color-accent)",
                          color: "var(--color-accent)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        Quizás no la conozcas
                      </span>
                    )}
                    {film.genres.map((g) => (
                      <span
                        key={g}
                        className="border px-2 py-0.5 text-[11px]"
                        style={{
                          backgroundColor: "var(--color-surface)",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text-muted)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        {g}
                      </span>
                    ))}
                  </div>
                  <h2
                    id="film-detail-title"
                    className="text-2xl leading-tight font-semibold tracking-tight sm:text-3xl"
                    style={{ fontFamily: "var(--font-display)" }}
                  >
                    {film.title}
                  </h2>
                  <p className="text-xs tabular-nums sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
                    {film.year}
                    {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                    {` · IMDb ${film.average_rating.toFixed(1)} (${film.num_votes.toLocaleString("es-AR")} votos)`}
                    {film.director_names.length > 0 ? ` · ${film.director_names.join(", ")}` : ""}
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="space-y-5 p-5 sm:p-7">
          {/* 2. Título & acciones (cuando el tráiler está abierto arriba) */}
          {isShowingTrailer && detail?.trailer_key && (
            <div className="space-y-2 border-b pb-4" style={{ borderColor: "var(--color-border)" }}>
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
              <p className="text-xs tabular-nums sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
                {film.year}
                {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                {` · IMDb ${film.average_rating.toFixed(1)} (${film.num_votes.toLocaleString("es-AR")} votos)`}
                {film.director_names.length > 0 ? ` · ${film.director_names.join(", ")}` : ""}
              </p>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            {detail?.trailer_key ? (
              <button
                type="button"
                aria-pressed={showTrailer}
                onClick={() =>
                  setShowTrailer((prev) => {
                    const next = !prev;
                    if (next) scrollDialogTop();
                    return next;
                  })
                }
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Play className="h-3.5 w-3.5" />
                {showTrailer ? "Ocultar tráiler" : "Ver tráiler"}
              </button>
            ) : detail?.trailer_search_url ? (
              <a
                href={detail.trailer_search_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Play className="h-3.5 w-3.5" />
                Buscar tráiler en YouTube
              </a>
            ) : null}

            {onToggleWishlist && (
              <button
                type="button"
                aria-pressed={savedInWishlist}
                onClick={() => onToggleWishlist(film)}
                className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-medium transition-colors hover:opacity-90"
                style={{
                  backgroundColor: savedInWishlist ? "var(--color-accent)" : "var(--color-surface-raised)",
                  borderColor: savedInWishlist ? "var(--color-accent)" : "var(--color-border)",
                  color: savedInWishlist ? "var(--color-accent-contrast)" : "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {savedInWishlist ? (
                  <BookmarkCheck className="h-3.5 w-3.5" />
                ) : (
                  <Bookmark className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                )}
                {savedInWishlist ? "En Mi lista" : "Quiero ver"}
              </button>
            )}

            <button
              type="button"
              onClick={() => {
                onMarkSeen(film.tconst);
                onClose();
              }}
              className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-medium transition-colors hover:opacity-90"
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

            {onLikeFilm && (
              <button
                type="button"
                aria-pressed={isLiked}
                title={isLiked ? "Quitar «Me gustó»" : "Ya la vi · Me gustó"}
                onClick={() => onLikeFilm(film)}
                className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-medium transition-colors hover:opacity-90"
                style={{
                  backgroundColor: isLiked ? "var(--color-accent)" : "var(--color-surface-raised)",
                  borderColor: isLiked ? "var(--color-accent)" : "var(--color-border)",
                  color: isLiked ? "var(--color-accent-contrast)" : "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Heart
                  className="h-3.5 w-3.5"
                  style={{ color: isLiked ? "var(--color-accent-contrast)" : "var(--color-accent)" }}
                />
                Me gustó
              </button>
            )}

            {onDislikeFilm && (
              <button
                type="button"
                aria-pressed={isDisliked}
                title={isDisliked ? "Quitar «No me interesa»" : "No me interesa"}
                onClick={() => onDislikeFilm(film)}
                className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-medium transition-colors hover:opacity-90"
                style={{
                  backgroundColor: isDisliked
                    ? "color-mix(in srgb, var(--color-accent) 22%, var(--color-surface-raised))"
                    : "var(--color-surface-raised)",
                  borderColor: isDisliked ? "var(--color-accent)" : "var(--color-border)",
                  color: isDisliked ? "var(--color-text)" : "var(--color-text-muted)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <ThumbsDown className="h-3.5 w-3.5" />
                No me interesa
              </button>
            )}
          </div>

          {/* 3. Descripción */}
          <div className="space-y-1">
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
          <div className="space-y-2 border-t pt-4 text-xs" style={{ borderColor: "var(--color-border)" }}>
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
              <div className="space-y-2.5 pt-1">
                <div className="flex items-baseline justify-between gap-2">
                  <h4 className="text-sm font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                    Películas ancla de tu historial
                  </h4>
                  <span className="text-[11px]" style={{ color: "var(--color-text-muted)" }}>
                    Tocá una para abrir su ficha
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-3">
                  {explanation.anchors.slice(0, 3).map((anchor) => (
                    <button
                      key={anchor.tconst}
                      type="button"
                      onClick={() => openAnchorFilm(anchor)}
                      aria-label={`Abrir ficha de ${anchor.title} (${anchor.year})`}
                      className="group space-y-1 text-left transition-transform hover:scale-[1.02]"
                    >
                      <FilmPoster film={anchor} compact />
                      <p
                        className="line-clamp-1 text-xs font-medium group-hover:underline"
                        style={{ color: "var(--color-text)" }}
                      >
                        {anchor.title}
                      </p>
                      <p className="text-[11px] tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                        {anchor.year} · Ver ficha
                      </p>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {onPivotFromFilm && (
              <div
                className="space-y-2.5 border-t pt-4"
                style={{ borderColor: "var(--color-border)" }}
              >
                <div className="flex items-center gap-1.5">
                  <Compass className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                  <h4 className="text-sm font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                    Explorar con el Copiloto desde esta película
                  </h4>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {FILM_PIVOT_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => onPivotFromFilm(film, preset.id)}
                      className="border px-3 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {(loadingOverview || similarFilms.length > 0) && (
              <div
                className="space-y-2.5 border-t pt-4"
                style={{ borderColor: "var(--color-border)" }}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <h4 className="text-sm font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                    Películas similares
                  </h4>
                  {similarFilms.length > 0 && (
                    <span className="text-[11px]" style={{ color: "var(--color-text-muted)" }}>
                      Tocá una para ver su ficha
                    </span>
                  )}
                </div>
                {loadingOverview && similarFilms.length === 0 ? (
                  <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                    Buscando películas similares...
                  </p>
                ) : (
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    {similarFilms.slice(0, 6).map((sim) => (
                      <button
                        key={sim.tconst}
                        type="button"
                        onClick={() => openAnchorFilm(sim)}
                        aria-label={`Abrir similar ${sim.title} (${sim.year})`}
                        className="group space-y-1 text-left transition-transform hover:scale-[1.02]"
                      >
                        <FilmPoster film={sim} compact />
                        <p
                          className="line-clamp-1 text-xs font-medium group-hover:underline"
                          style={{ color: "var(--color-text)" }}
                        >
                          {sim.title}
                        </p>
                        <p className="text-[11px] tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                          {sim.year} · IMDb {sim.average_rating.toFixed(1)}
                        </p>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
