"use client";

import {
  Bookmark,
  BookmarkCheck,
  Check,
  Compass,
  Eye,
  Film,
  Heart,
  RotateCcw,
  SkipForward,
  ThumbsDown,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { getFilmDetail } from "@/lib/api";
import { buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmCard,
  type FilmDetail,
  type RecommendationCard,
} from "@/lib/types";
import { useIsMobile } from "@/lib/useIsMobile";
import { FilmPoster } from "./FilmPoster";

interface DiscoveryCardDeckProps {
  items: RecommendationCard[];
  axesMeta: AxisMeta[];
  loading?: boolean;
  isInWishlist?: (tconst: string) => boolean;
  onLike: (film: FilmCard, watched: boolean) => void;
  onDislike: (film: FilmCard) => void;
  onToggleWishlist: (film: FilmCard) => void;
  onSkip: (tconst: string) => void;
  onOpenDetail: (card: RecommendationCard) => void;
  onNeedMore: () => void;
  onRestartDuels: () => void;
  onGoExplore: () => void;
}

const SWIPE_THRESHOLD_PX = 65;

function upgradeArtwork(url: string | null): string | null {
  if (!url) return null;
  return url
    .replace("/t/p/w342/", "/t/p/w780/")
    .replace("/t/p/w500/", "/t/p/w780/");
}

export function DiscoveryCardDeck({
  items,
  axesMeta,
  loading = false,
  isInWishlist,
  onLike,
  onDislike,
  onToggleWishlist,
  onSkip,
  onOpenDetail,
  onNeedMore,
  onRestartDuels,
  onGoExplore,
}: DiscoveryCardDeckProps) {
  const isMobile = useIsMobile();
  const [index, setIndex] = useState(0);
  const [seenToggle, setSeenToggle] = useState(false);
  const [dragOffset, setDragOffset] = useState(0);
  const [detailMap, setDetailMap] = useState<Record<string, FilmDetail>>({});
  const swipeStartRef = useRef<{ x: number; y: number } | null>(null);
  const prefetchRequestedRef = useRef(0);

  const safeIndex = Math.min(index, Math.max(0, items.length - 1));
  const active = items[safeIndex] ?? null;

  useEffect(() => {
    setSeenToggle(false);
    setDragOffset(0);
  }, [active?.film.tconst]);

  useEffect(() => {
    if (loading) return;
    const remaining = items.length - safeIndex;
    if (remaining <= 3 && prefetchRequestedRef.current !== items.length) {
      prefetchRequestedRef.current = items.length;
      onNeedMore();
    }
  }, [items.length, safeIndex, loading, onNeedMore]);

  useEffect(() => {
    if (!active) return;
    const id = active.film.tconst;
    if (detailMap[id]) return;
    let cancelled = false;
    getFilmDetail(id)
      .then((res) => {
        if (!cancelled) {
          setDetailMap((prev) => ({ ...prev, [id]: res }));
        }
      })
      .catch(() => {
        // Optional enrichment
      });
    return () => {
      cancelled = true;
    };
  }, [active, detailMap]);

  const advance = useCallback(() => {
    setIndex((prev) => prev + 1);
  }, []);

  const handleLikeAction = useCallback(() => {
    if (!active) return;
    onLike(active.film, seenToggle);
    advance();
  }, [active, onLike, seenToggle, advance]);

  const handleDislikeAction = useCallback(() => {
    if (!active) return;
    onDislike(active.film);
    advance();
  }, [active, onDislike, advance]);

  const handleSkipAction = useCallback(() => {
    if (!active) return;
    onSkip(active.film.tconst);
    advance();
  }, [active, onSkip, advance]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isMobile || !active || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) {
        return;
      }
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (event.key === "ArrowLeft" || event.key === "1") {
        event.preventDefault();
        handleDislikeAction();
      } else if (event.key === "ArrowRight" || event.key === "2") {
        event.preventDefault();
        handleLikeAction();
      } else if (event.key === "w" || event.key === "W") {
        event.preventDefault();
        onToggleWishlist(active.film);
      } else if (event.key === "s" || event.key === "S") {
        event.preventDefault();
        handleSkipAction();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isMobile, active, handleDislikeAction, handleLikeAction, handleSkipAction, onToggleWishlist]);

  if (!active || index >= items.length) {
    return (
      <section
        className="mx-auto flex h-[calc(100dvh-6.25rem)] max-h-[calc(100dvh-6.25rem)] max-w-2xl flex-col items-center justify-center gap-4 border p-6 text-center"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <Compass className="h-8 w-8" style={{ color: "var(--color-accent)" }} />
        <h2
          className="text-2xl font-semibold tracking-tight"
          style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
        >
          {loading ? "Buscando más películas para vos..." : "Ya exploraste este lote completo"}
        </h2>
        <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
          Tus votos siguen ajustando tu perfil. Podés cargar otro lote del catálogo o volver a los duelos.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            disabled={loading}
            onClick={onNeedMore}
            className="px-4 py-2 text-sm font-semibold disabled:opacity-50"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-md)",
            }}
          >
            Cargar más películas
          </button>
          <button
            type="button"
            onClick={onGoExplore}
            className="border px-4 py-2 text-sm font-medium"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            Ir a Explorar
          </button>
          <button
            type="button"
            onClick={onRestartDuels}
            className="border px-4 py-2 text-sm font-medium"
            style={{
              backgroundColor: "transparent",
              borderColor: "var(--color-border)",
              color: "var(--color-text-muted)",
              borderRadius: "var(--radius-md)",
            }}
          >
            Reiniciar duelos
          </button>
        </div>
      </section>
    );
  }

  const { film, explanation } = active;
  const detail = detailMap[film.tconst] ?? null;
  const inWishlist = isInWishlist ? isInWishlist(film.tconst) : false;
  const lesserKnown = isLesserKnown(film);
  const badges = buildReasonBadges(active).slice(0, 2);
  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;
  const topAxes = AXES.map((key, idx) => ({
    key,
    pct: explanation.contributions[key] ?? 0,
    filmVal: film.m[idx] ?? 0,
  }))
    .filter((item) => item.pct >= 1)
    .sort((a, b) => b.pct - a.pct)
    .slice(0, 3);

  const bgUrl =
    detail?.image_urls?.[0] || detail?.backdrop_url || upgradeArtwork(film.poster_url);

  if (isMobile) {
    const swipeIntent: "like" | "dislike" | null =
      dragOffset >= SWIPE_THRESHOLD_PX
        ? "like"
        : dragOffset <= -SWIPE_THRESHOLD_PX
          ? "dislike"
          : null;

    return (
      <section
        aria-label="Descubrite continuo"
        data-testid="mobile-continuous-descubrite"
        className="fixed inset-0 z-40 flex h-[100dvh] max-h-[100dvh] flex-col overflow-hidden"
        style={{ backgroundColor: "var(--color-background)", color: "var(--color-text)" }}
      >
        <div
          data-testid="mobile-discovery-stage"
          className="relative flex min-h-0 flex-1 flex-col justify-end overflow-hidden"
          onTouchStart={(event) => {
            const touch = event.touches[0];
            if (touch) swipeStartRef.current = { x: touch.clientX, y: touch.clientY };
          }}
          onTouchMove={(event) => {
            const start = swipeStartRef.current;
            const touch = event.touches[0];
            if (!start || !touch) return;
            const dx = touch.clientX - start.x;
            const dy = touch.clientY - start.y;
            if (Math.abs(dx) > Math.abs(dy)) {
              setDragOffset(Math.max(-140, Math.min(140, dx)));
            }
          }}
          onTouchEnd={(event) => {
            const start = swipeStartRef.current;
            const touch = event.changedTouches[0];
            swipeStartRef.current = null;
            setDragOffset(0);
            if (!start || !touch) return;
            const dx = touch.clientX - start.x;
            const dy = touch.clientY - start.y;
            if (Math.abs(dx) > Math.abs(dy) && Math.abs(dx) >= SWIPE_THRESHOLD_PX) {
              if (dx > 0) handleLikeAction();
              else handleDislikeAction();
            }
          }}
        >
          {bgUrl ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={bgUrl}
              alt={`Póster de ${film.title} (${film.year})`}
              referrerPolicy="no-referrer"
              className="absolute inset-0 h-full w-full object-cover transition-transform duration-150"
              style={dragOffset ? { transform: `translateX(${Math.round(dragOffset * 0.35)}px)` } : undefined}
            />
          ) : (
            <div
              className="absolute inset-0 flex items-center justify-center p-8"
              style={{ backgroundColor: "var(--color-surface-raised)" }}
            >
              <div className="w-56">
                <FilmPoster film={film} resolution="w780" />
              </div>
            </div>
          )}

          <div
            className="pointer-events-none absolute inset-0"
            style={{
              background:
                "linear-gradient(to top, var(--color-media-scrim) 16%, var(--color-media-scrim-mid) 52%, transparent 100%)",
            }}
          />

          {swipeIntent && (
            <div
              role="status"
              className="absolute top-6 left-1/2 z-20 -translate-x-1/2 border px-4 py-1.5 text-sm font-semibold"
              style={{
                backgroundColor: "var(--color-media-pill-bg)",
                borderColor: "var(--color-accent)",
                color: "var(--color-media-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {swipeIntent === "like" ? "Me gusta" : "No me interesa"}
            </div>
          )}

          <div className="relative z-10 space-y-3 p-4 pb-20">
            <div className="flex flex-wrap items-center gap-1.5">
              {badges.map((badge) => (
                <span
                  key={badge.id}
                  className="border px-2 py-0.5 text-[11px] font-medium"
                  style={{
                    backgroundColor: "var(--color-media-pill-bg)",
                    borderColor: "var(--color-media-pill-border)",
                    color: "var(--color-media-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {badge.label}
                </span>
              ))}
              {lesserKnown && (
                <span
                  className="border px-2 py-0.5 text-[11px] font-semibold"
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

            <div className="space-y-1">
              <h1
                className="text-2xl leading-tight font-semibold tracking-tight"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-media-text)" }}
              >
                {film.title}
              </h1>
              <p className="text-xs tabular-nums" style={{ color: "var(--color-media-text-muted)" }}>
                {film.year}
                {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                {` · IMDb ${film.average_rating.toFixed(1)}`}
                {film.genres.length > 0 ? ` · ${film.genres.slice(0, 2).join(", ")}` : ""}
              </p>
            </div>

            {detail?.overview && (
              <p className="line-clamp-2 text-xs leading-relaxed" style={{ color: "var(--color-media-text)" }}>
                {detail.overview}
              </p>
            )}

            <div className="grid grid-cols-5 gap-1.5 pt-1">
              <button
                type="button"
                onClick={handleDislikeAction}
                aria-label={`No me interesa ${film.title}`}
                className="col-span-2 inline-flex items-center justify-center gap-1 border py-3 text-xs font-semibold"
                style={{
                  backgroundColor: "var(--color-media-pill-bg)",
                  borderColor: "var(--color-media-pill-border)",
                  color: "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <ThumbsDown className="h-3.5 w-3.5" />
                No
              </button>

              <button
                type="button"
                aria-pressed={seenToggle}
                onClick={() => setSeenToggle((v) => !v)}
                aria-label="Ya la vi"
                className="inline-flex items-center justify-center border py-3 text-xs font-medium"
                style={{
                  backgroundColor: seenToggle ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                  borderColor: seenToggle ? "var(--color-accent)" : "var(--color-media-pill-border)",
                  color: seenToggle ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {seenToggle ? <Check className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>

              <button
                type="button"
                onClick={handleLikeAction}
                aria-label={`Me gusta ${film.title}`}
                className="col-span-2 inline-flex items-center justify-center gap-1 py-3 text-xs font-semibold"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Heart className="h-3.5 w-3.5" />
                Me gusta
              </button>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                aria-pressed={inWishlist}
                onClick={() => onToggleWishlist(film)}
                className="inline-flex flex-1 items-center justify-center gap-1.5 border py-2 text-xs font-medium"
                style={{
                  backgroundColor: inWishlist ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                  borderColor: inWishlist ? "var(--color-accent)" : "var(--color-media-pill-border)",
                  color: inWishlist ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {inWishlist ? <BookmarkCheck className="h-3.5 w-3.5" /> : <Bookmark className="h-3.5 w-3.5" />}
                {inWishlist ? "En Mi lista" : "Quiero ver"}
              </button>
              <button
                type="button"
                onClick={() => onOpenDetail(active)}
                className="inline-flex flex-1 items-center justify-center gap-1.5 border py-2 text-xs font-medium"
                style={{
                  backgroundColor: "var(--color-media-pill-bg)",
                  borderColor: "var(--color-media-pill-border)",
                  color: "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Film className="h-3.5 w-3.5" />
                Ver ficha
              </button>
            </div>
          </div>
        </div>
      </section>
    );
  }

  return (
    <section
      aria-label="Descubrite continuo"
      data-testid="discovery-deck-stage"
      className="mx-auto flex h-[calc(100dvh-6.25rem)] max-h-[calc(100dvh-6.25rem)] max-w-5xl flex-col justify-between gap-4 overflow-hidden"
    >
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <h1
            className="text-2xl font-semibold tracking-tight sm:text-3xl"
            style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
          >
            Descubrite · Exploración continua
          </h1>
          <p className="text-xs sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
            Completaste los duelos curados: seguí opinando película por película o guardalas en Mi lista.
          </p>
        </div>

        <button
          type="button"
          onClick={onRestartDuels}
          className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            color: "var(--color-text-muted)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reiniciar duelos
        </button>
      </div>

      <div
        className="grid min-h-0 flex-1 grid-cols-[240px_1fr] gap-6 overflow-hidden border p-5 sm:grid-cols-[280px_1fr] sm:p-6"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <div className="flex min-h-0 items-center justify-center overflow-hidden">
          <FilmPoster film={film} resolution="w780" fitHeight />
        </div>

        <div className="flex min-h-0 flex-col justify-between gap-4 overflow-y-auto">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              {badges.map((badge) => (
                <span
                  key={badge.id}
                  className="border px-2 py-0.5 font-medium"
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
              {lesserKnown && (
                <span
                  className="border px-2 py-0.5 font-semibold"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-accent)",
                    color: "var(--color-accent)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  Quizás no la conozcas
                </span>
              )}
            </div>

            <div>
              <h2
                className="text-2xl leading-tight font-semibold tracking-tight sm:text-3xl"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
              >
                {film.title}
              </h2>
              <p className="mt-1 text-xs tabular-nums sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
                {film.year}
                {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                {` · IMDb ${film.average_rating.toFixed(1)}`}
                {film.genres.length > 0 ? ` · ${film.genres.join(", ")}` : ""}
                {film.director_names[0] ? ` · Dir. ${film.director_names[0]}` : ""}
              </p>
            </div>

            <p className="line-clamp-4 text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
              {detail?.overview || `${film.title} (${film.year}) — ${film.genres.join(", ")}.`}
            </p>

            {topAxes.length > 0 && (
              <div className="flex flex-wrap gap-2 text-xs">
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
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1"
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
                      {label}{" "}
                      <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                        {Math.round(item.pct)}%
                      </span>
                    </span>
                  );
                })}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t pt-4" style={{ borderColor: "var(--color-border)" }}>
            <button
              type="button"
              onClick={handleLikeAction}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
              style={{
                backgroundColor: "var(--color-accent)",
                color: "var(--color-accent-contrast)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Heart className="h-3.5 w-3.5" />
              Me gusta (2)
            </button>

            <button
              type="button"
              onClick={handleDislikeAction}
              className="inline-flex items-center gap-1.5 border px-4 py-2 text-xs font-semibold transition-colors hover:opacity-90"
              style={{
                backgroundColor: "var(--color-surface-raised)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <ThumbsDown className="h-3.5 w-3.5" />
              No me interesa (1)
            </button>

            <button
              type="button"
              aria-pressed={inWishlist}
              onClick={() => onToggleWishlist(film)}
              className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-medium transition-colors hover:opacity-90"
              style={{
                backgroundColor: inWishlist ? "var(--color-accent)" : "var(--color-surface-raised)",
                borderColor: inWishlist ? "var(--color-accent)" : "var(--color-border)",
                color: inWishlist ? "var(--color-accent-contrast)" : "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {inWishlist ? <BookmarkCheck className="h-3.5 w-3.5" /> : <Bookmark className="h-3.5 w-3.5" />}
              {inWishlist ? "En Mi lista" : "Quiero ver (W)"}
            </button>

            <button
              type="button"
              aria-pressed={seenToggle}
              onClick={() => setSeenToggle((v) => !v)}
              className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-colors"
              style={{
                backgroundColor: seenToggle ? "var(--color-surface-raised)" : "transparent",
                borderColor: seenToggle ? "var(--color-accent)" : "var(--color-border)",
                color: seenToggle ? "var(--color-text)" : "var(--color-text-muted)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {seenToggle ? <Check className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              Ya la vi
            </button>

            <button
              type="button"
              onClick={() => onOpenDetail(active)}
              className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium"
              style={{
                backgroundColor: "transparent",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Film className="h-3.5 w-3.5" />
              Ver ficha
            </button>

            <button
              type="button"
              onClick={handleSkipAction}
              className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium"
              style={{
                backgroundColor: "transparent",
                borderColor: "var(--color-border)",
                color: "var(--color-text-muted)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <SkipForward className="h-3.5 w-3.5" />
              Saltar (S)
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
