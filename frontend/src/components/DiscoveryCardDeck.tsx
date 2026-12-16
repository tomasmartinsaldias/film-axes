"use client";

import {
  Bookmark,
  BookmarkCheck,
  Check,
  Compass,
  ExternalLink,
  Eye,
  Film,
  Heart,
  Loader2,
  Play,
  RotateCcw,
  SkipForward,
  ThumbsDown,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  onRestartDuels?: () => void;
  onGoExplore: () => void;
}

const SWIPE_X_THRESHOLD = 65;
const SWIPE_UP_THRESHOLD = 65;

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
  const [consumedIds, setConsumedIds] = useState<Set<string>>(() => new Set());
  const [seenToggle, setSeenToggle] = useState(false);
  const [seenPromptOpen, setSeenPromptOpen] = useState(false);
  const [showTrailer, setShowTrailer] = useState(false);
  const [pendingTrailer, setPendingTrailer] = useState(false);
  const [dragOffset, setDragOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [detailMap, setDetailMap] = useState<Record<string, FilmDetail>>({});
  const swipeStartRef = useRef<{ x: number; y: number } | null>(null);
  const prefetchRequestedRef = useRef<number>(-1);
  const inFlightIdsRef = useRef<Set<string>>(new Set());
  const failedIdsRef = useRef<Set<string>>(new Set());
  const detailMapRef = useRef<Record<string, FilmDetail>>(detailMap);
  detailMapRef.current = detailMap;
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const visibleItems = useMemo(
    () => items.filter((item) => !consumedIds.has(item.film.tconst)),
    [items, consumedIds],
  );
  const active = visibleItems[0] ?? null;
  const nextItem = visibleItems[1] ?? null;
  const activeIdRef = useRef<string | null>(null);
  activeIdRef.current = active?.film.tconst ?? null;
  const pendingTrailerForRef = useRef<string | null>(null);

  useEffect(() => {
    const activeIds = new Set(items.map((item) => item.film.tconst));
    setConsumedIds((prev) => {
      let changed = false;
      const next = new Set<string>();
      for (const id of prev) {
        if (activeIds.has(id)) next.add(id);
        else changed = true;
      }
      return changed ? next : prev;
    });
  }, [items]);

  useEffect(() => {
    setSeenToggle(false);
    setSeenPromptOpen(false);
    setShowTrailer(false);
    setPendingTrailer(false);
    pendingTrailerForRef.current = null;
    setDragOffset({ x: 0, y: 0 });
  }, [active?.film.tconst]);

  // Keep detailMap pruned to at most the active and immediate next film to keep RAM flat.
  useEffect(() => {
    const keepIds = new Set(
      [active?.film.tconst, nextItem?.film.tconst].filter((id): id is string => Boolean(id)),
    );
    setDetailMap((prev) => {
      const keys = Object.keys(prev);
      if (keys.every((k) => keepIds.has(k))) return prev;
      const pruned: Record<string, FilmDetail> = {};
      for (const k of keys) {
        if (keepIds.has(k)) pruned[k] = prev[k];
      }
      return pruned;
    });
  }, [active?.film.tconst, nextItem?.film.tconst]);

  useEffect(() => {
    if (loading) return;
    if (visibleItems.length <= 3 && prefetchRequestedRef.current !== visibleItems.length) {
      prefetchRequestedRef.current = visibleItems.length;
      onNeedMore();
    }
  }, [visibleItems.length, loading, onNeedMore]);

  const fetchFilmDetailNow = useCallback((id: string, openTrailerOnResolve = false) => {
    const existing = detailMapRef.current[id];
    if (existing) {
      if (openTrailerOnResolve && activeIdRef.current === id) {
        pendingTrailerForRef.current = null;
        if (existing.trailer_key) setShowTrailer(true);
        setPendingTrailer(false);
      }
      return;
    }
    if (openTrailerOnResolve) {
      failedIdsRef.current.delete(id);
      pendingTrailerForRef.current = id;
      setPendingTrailer(true);
    }
    if (inFlightIdsRef.current.has(id) || failedIdsRef.current.has(id)) return;
    inFlightIdsRef.current.add(id);
    getFilmDetail(id)
      .then((res) => {
        if (!mountedRef.current) return;
        setDetailMap((prev) => ({ ...prev, [id]: res }));
        if (
          (openTrailerOnResolve || pendingTrailerForRef.current === id) &&
          activeIdRef.current === id
        ) {
          pendingTrailerForRef.current = null;
          if (res.trailer_key) {
            setShowTrailer(true);
          }
        }
      })
      .catch(() => {
        failedIdsRef.current.add(id);
      })
      .finally(() => {
        inFlightIdsRef.current.delete(id);
        if (mountedRef.current && activeIdRef.current === id) {
          pendingTrailerForRef.current = null;
          setPendingTrailer(false);
        }
      });
  }, []);

  // Prefetch JSON metadata only (never iframes) for the active and immediate next film.
  useEffect(() => {
    const targets = [active?.film.tconst, nextItem?.film.tconst].filter(
      (id): id is string => Boolean(id),
    );
    for (const id of targets) {
      fetchFilmDetailNow(id, false);
    }
  }, [active?.film.tconst, nextItem?.film.tconst, fetchFilmDetailNow]);

  const activeDetail = active ? detailMap[active.film.tconst] ?? null : null;

  useEffect(() => {
    if (!pendingTrailer || !activeDetail) return;
    if (activeDetail.trailer_key) {
      setShowTrailer(true);
    }
    setPendingTrailer(false);
  }, [pendingTrailer, activeDetail]);

  const markLocalConsumed = useCallback((tconst: string) => {
    setConsumedIds((prev) => {
      const next = new Set(prev);
      next.add(tconst);
      return next;
    });
  }, []);

  const handleLikeAction = useCallback(
    (watchedOverride?: boolean) => {
      if (!active) return;
      const watched = watchedOverride ?? seenToggle;
      markLocalConsumed(active.film.tconst);
      onLike(active.film, watched);
    },
    [active, onLike, seenToggle, markLocalConsumed],
  );

  const handleDislikeAction = useCallback(() => {
    if (!active) return;
    markLocalConsumed(active.film.tconst);
    onDislike(active.film);
  }, [active, onDislike, markLocalConsumed]);

  const handleSkipAction = useCallback(() => {
    if (!active) return;
    markLocalConsumed(active.film.tconst);
    onSkip(active.film.tconst);
  }, [active, onSkip, markLocalConsumed]);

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

  if (!active) {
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
          {loading ? "Buscando más películas para vos..." : "¡Terminaste!"}
        </h2>
        <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
          Ya vimos todas las películas de este lote. Podés cargar más o ir a Explorar para ver tus recomendaciones actualizadas.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            onClick={onGoExplore}
            className="px-5 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-md)",
            }}
          >
            Ir a Explorar
          </button>
          <button
            type="button"
            disabled={loading}
            onClick={onNeedMore}
            className="border px-4 py-2 text-sm font-medium disabled:opacity-50"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            Cargar más
          </button>
        </div>
      </section>
    );
  }

  const { film, explanation } = active;
  const detail = activeDetail;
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
    const swipeIntent: "like" | "dislike" | "skip" | null =
      dragOffset.x <= -SWIPE_X_THRESHOLD
        ? "like"
        : dragOffset.x >= SWIPE_X_THRESHOLD
          ? "dislike"
          : dragOffset.y <= -SWIPE_UP_THRESHOLD
            ? "skip"
            : null;

    const topBadgeLabel = lesserKnown
      ? "Quizás no la conozcas"
      : badges[0]?.label ?? null;

    const isTrailerOpen = Boolean(showTrailer && detail?.trailer_key);

    return (
      <section
        aria-label="Descubrite"
        data-testid="mobile-continuous-descubrite"
        className="fixed inset-0 z-40 flex h-[100dvh] max-h-[100dvh] flex-col overflow-hidden"
        style={{ backgroundColor: "var(--color-background)", color: "var(--color-text)" }}
      >
        <div
          data-testid="mobile-discovery-stage"
          className="relative flex min-h-0 flex-1 flex-col justify-between overflow-hidden"
          onTouchStart={(event) => {
            if (isTrailerOpen || seenPromptOpen) return;
            const touch = event.touches[0];
            if (touch) swipeStartRef.current = { x: touch.clientX, y: touch.clientY };
          }}
          onTouchMove={(event) => {
            if (isTrailerOpen || seenPromptOpen) return;
            const start = swipeStartRef.current;
            const touch = event.touches[0];
            if (!start || !touch) return;
            const dx = touch.clientX - start.x;
            const dy = touch.clientY - start.y;
            if (Math.abs(dx) > Math.abs(dy)) {
              setDragOffset({ x: Math.max(-140, Math.min(140, dx)), y: 0 });
            } else if (dy < 0) {
              setDragOffset({ x: 0, y: Math.max(-120, dy) });
            } else {
              setDragOffset({ x: 0, y: 0 });
            }
          }}
          onTouchEnd={(event) => {
            if (isTrailerOpen || seenPromptOpen) return;
            const start = swipeStartRef.current;
            const touch = event.changedTouches[0];
            swipeStartRef.current = null;
            setDragOffset({ x: 0, y: 0 });
            if (!start || !touch) return;
            const dx = touch.clientX - start.x;
            const dy = touch.clientY - start.y;
            if (Math.abs(dx) > Math.abs(dy) && Math.abs(dx) >= SWIPE_X_THRESHOLD) {
              if (dx < 0) handleLikeAction(false);
              else handleDislikeAction();
            } else if (Math.abs(dy) > Math.abs(dx) && dy <= -SWIPE_UP_THRESHOLD) {
              handleSkipAction();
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
              style={
                dragOffset.x || dragOffset.y
                  ? {
                      transform: `translate(${Math.round(dragOffset.x * 0.35)}px, ${Math.round(
                        dragOffset.y * 0.25,
                      )}px)`,
                    }
                  : undefined
              }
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
              background: isTrailerOpen
                ? "linear-gradient(to top, var(--color-media-scrim) 24%, color-mix(in srgb, var(--color-background) 88%, transparent) 100%)"
                : "linear-gradient(to top, var(--color-media-scrim) 18%, var(--color-media-scrim-mid) 54%, color-mix(in srgb, var(--color-media-scrim) 45%, transparent) 100%)",
            }}
          />

          {/* Top overlay bar: max 1 concise badge on the left + Wishlist & Ficha on the right */}
          <div className="relative z-20 flex items-center justify-between gap-2 px-4 pt-4">
            <div className="min-w-0">
              {topBadgeLabel && (
                <span
                  className="inline-block max-w-full truncate border px-2.5 py-1 text-[11px] font-medium backdrop-blur-md"
                  style={{
                    backgroundColor: "var(--color-media-pill-bg)",
                    borderColor: lesserKnown ? "var(--color-accent)" : "var(--color-media-pill-border)",
                    color: "var(--color-media-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {topBadgeLabel}
                </span>
              )}
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                aria-pressed={inWishlist}
                aria-label={inWishlist ? `Quitar ${film.title} de Mi lista` : `Quiero ver ${film.title}`}
                onClick={() => onToggleWishlist(film)}
                className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs font-medium backdrop-blur-md"
                style={{
                  backgroundColor: inWishlist ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                  borderColor: inWishlist ? "var(--color-accent)" : "var(--color-media-pill-border)",
                  color: inWishlist ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {inWishlist ? <BookmarkCheck className="h-3.5 w-3.5" /> : <Bookmark className="h-3.5 w-3.5" />}
                {inWishlist ? "En lista" : "Quiero ver"}
              </button>

              <button
                type="button"
                aria-label={`Ver ficha de ${film.title}`}
                onClick={() => onOpenDetail(active)}
                className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs font-medium backdrop-blur-md"
                style={{
                  backgroundColor: "var(--color-media-pill-bg)",
                  borderColor: "var(--color-media-pill-border)",
                  color: "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Film className="h-3.5 w-3.5" />
                Ficha
              </button>
            </div>
          </div>

          {swipeIntent && (
            <div
              role="status"
              className="pointer-events-none absolute top-16 left-1/2 z-30 -translate-x-1/2 border px-4 py-1.5 text-sm font-semibold"
              style={{
                backgroundColor: "var(--color-media-pill-bg)",
                borderColor: "var(--color-accent)",
                color: "var(--color-media-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {swipeIntent === "like"
                ? "Me interesa"
                : swipeIntent === "dislike"
                  ? "No me interesa"
                  : "Saltar"}
            </div>
          )}

          {/* Center trailer trigger or single active YouTube iframe */}
          <div
            className={`relative z-10 flex min-h-0 flex-1 items-center justify-center ${
              isTrailerOpen ? "py-1" : "px-4 py-2"
            }`}
          >
            {isTrailerOpen && detail?.trailer_key ? (
              <div
                role="dialog"
                aria-modal="true"
                aria-label={`Tráiler de ${film.title}`}
                onTouchStart={(e) => e.stopPropagation()}
                className="fixed inset-0 z-50 flex w-screen flex-col justify-center gap-3"
                style={{ backgroundColor: "var(--color-background)" }}
              >
                <div className="flex w-full items-center justify-between gap-2 px-4">
                  <a
                    href={`https://www.youtube.com/watch?v=${detail.trailer_key}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 border px-2.5 py-1 text-xs font-medium"
                    style={{
                      backgroundColor: "var(--color-surface)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <ExternalLink className="h-3 w-3" />
                    Abrir en YouTube
                  </a>

                  <button
                    type="button"
                    aria-label="Cerrar tráiler"
                    onClick={() => setShowTrailer(false)}
                    className="inline-flex items-center gap-1 border px-2.5 py-1 text-xs font-semibold"
                    style={{
                      backgroundColor: "var(--color-surface)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <X className="h-3.5 w-3.5" />
                    Cerrar tráiler
                  </button>
                </div>

                <div
                  className="relative aspect-video min-h-[260px] max-h-[75dvh] w-screen shrink-0 overflow-hidden border-y"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                  }}
                >
                  <iframe
                    key={detail.trailer_key}
                    title={`Tráiler de ${film.title}`}
                    src={`https://www.youtube-nocookie.com/embed/${detail.trailer_key}?autoplay=1&playsinline=1&rel=0&modestbranding=1`}
                    width="100%"
                    height="100%"
                    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                    allowFullScreen
                    className="absolute inset-0 block h-full w-full border-0"
                  />
                </div>

                <p className="px-4 text-xs font-medium" style={{ color: "var(--color-text-muted)" }}>
                  {film.title} ({film.year})
                </p>
              </div>
            ) : detail && !detail.trailer_key && detail.trailer_search_url ? (
              <a
                href={detail.trailer_search_url}
                target="_blank"
                rel="noopener noreferrer"
                aria-label={`Ver tráiler de ${film.title} en YouTube`}
                onTouchStart={(e) => e.stopPropagation()}
                className="inline-flex items-center gap-2 border px-4 py-2.5 text-xs font-semibold backdrop-blur-md transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-media-pill-bg)",
                  borderColor: "var(--color-media-pill-border)",
                  color: "var(--color-media-text)",
                  borderRadius: "9999px",
                }}
              >
                <Play className="h-4 w-4 fill-current" />
                Ver en YouTube
              </a>
            ) : (
              <button
                type="button"
                aria-label={`Ver tráiler de ${film.title}`}
                disabled={pendingTrailer}
                onTouchStart={(e) => e.stopPropagation()}
                onClick={() => fetchFilmDetailNow(film.tconst, true)}
                className="inline-flex h-16 w-16 items-center justify-center rounded-full border backdrop-blur-md transition-transform active:scale-95 disabled:opacity-70"
                style={{
                  backgroundColor: "var(--color-media-pill-bg)",
                  borderColor: "var(--color-media-pill-border)",
                  color: "var(--color-media-text)",
                }}
              >
                {pendingTrailer ? (
                  <Loader2 className="h-7 w-7 animate-spin" />
                ) : (
                  <Play className="ml-0.5 h-7 w-7 fill-current" />
                )}
              </button>
            )}
          </div>

          {/* Bottom info + Ya la vi inline prompt + Tinder/Reels actions */}
          <div className="relative z-20 space-y-2.5 p-4 pb-20">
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

            {detail?.overview && !isTrailerOpen && (
              <p className="line-clamp-2 text-xs leading-relaxed" style={{ color: "var(--color-media-text)" }}>
                {detail.overview}
              </p>
            )}

            {seenPromptOpen && (
              <div
                role="region"
                aria-label={`¿Te gustó ${film.title}?`}
                className="space-y-2 border p-3 backdrop-blur-md"
                style={{
                  backgroundColor: "var(--color-media-pill-bg)",
                  borderColor: "var(--color-accent)",
                  color: "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <p className="text-xs font-semibold">
                    ¿Te gustó «{film.title}»?
                  </p>
                  <button
                    type="button"
                    aria-label="Cancelar"
                    onClick={() => setSeenPromptOpen(false)}
                    className="p-1 opacity-80 hover:opacity-100"
                    style={{ color: "var(--color-media-text-muted)" }}
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    aria-label={`Me gustó ${film.title}`}
                    onClick={() => handleLikeAction(true)}
                    className="inline-flex items-center justify-center gap-1.5 py-2 text-xs font-semibold"
                    style={{
                      backgroundColor: "var(--color-accent)",
                      color: "var(--color-accent-contrast)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <Heart className="h-3.5 w-3.5" />
                    Me gustó
                  </button>
                  <button
                    type="button"
                    aria-label={`No me gustó ${film.title}`}
                    onClick={handleDislikeAction}
                    className="inline-flex items-center justify-center gap-1.5 border py-2 text-xs font-semibold"
                    style={{
                      backgroundColor: "transparent",
                      borderColor: "var(--color-media-pill-border)",
                      color: "var(--color-media-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <ThumbsDown className="h-3.5 w-3.5" />
                    No me gustó
                  </button>
                </div>
              </div>
            )}

            {!isTrailerOpen && (
              <div className="flex items-center justify-between gap-2 text-[11px]" style={{ color: "var(--color-media-text-muted)" }}>
                <span>← Me interesa · ↑ Saltar · No me interesa →</span>
                <button
                  type="button"
                  onClick={handleSkipAction}
                  aria-label={`Saltar ${film.title}`}
                  className="inline-flex shrink-0 items-center gap-1 underline-offset-4 hover:underline"
                  style={{ color: "var(--color-media-text)" }}
                >
                  <SkipForward className="h-3 w-3" />
                  Saltar
                </button>
              </div>
            )}

            <div className="grid grid-cols-5 gap-1.5 pt-0.5">
              <button
                type="button"
                onClick={() => handleLikeAction(false)}
                aria-label={`Me interesa ${film.title}`}
                className="col-span-2 inline-flex items-center justify-center gap-1 py-3 text-xs font-semibold"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Heart className="h-3.5 w-3.5" />
                Me interesa
              </button>

              <button
                type="button"
                aria-expanded={seenPromptOpen}
                onClick={() => setSeenPromptOpen((v) => !v)}
                aria-label="Ya la vi"
                className="inline-flex items-center justify-center gap-1 border py-3 text-xs font-medium"
                style={{
                  backgroundColor: seenPromptOpen ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                  borderColor: seenPromptOpen ? "var(--color-accent)" : "var(--color-media-pill-border)",
                  color: seenPromptOpen ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Eye className="h-4 w-4" />
                <span className="sr-only">Ya la vi</span>
              </button>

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
                No me interesa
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

        {onRestartDuels && (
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
        )}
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
              onClick={() => handleLikeAction()}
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
