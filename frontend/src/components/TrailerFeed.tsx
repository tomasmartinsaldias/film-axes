"use client";

import {
  ArrowDown,
  ArrowUp,
  Check,
  ExternalLink,
  Eye,
  Heart,
  Info,
  Play,
  ThumbsDown,
  Tv,
  Volume2,
  VolumeX,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { getFilmDetail } from "@/lib/api";
import { buildJustWatchUrl, buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmDetail,
  type Lanes,
  type RecommendationCard,
} from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

interface FeedItem {
  laneKey: string;
  laneLabel: string;
  card: RecommendationCard;
}

interface TrailerFeedProps {
  lanes: Lanes;
  axesMeta: AxisMeta[];
  onLikeFilm: (tconst: string) => void;
  onDismissFilm: (tconst: string) => void;
  onMarkSeen: (tconst: string) => void;
  onOpenDetail: (card: RecommendationCard) => void;
}

const SWIPE_THRESHOLD_PX = 65;

function buildFeedItems(lanes: Lanes): FeedItem[] {
  const groups: Array<[string, string, RecommendationCard[]]> = [
    ["optimal", "En tu Zona Óptima", lanes.optimal],
    ["new_releases", "Estrenos para vos", lanes.new_releases ?? []],
    ["off_radar", "Fuera de tu Radar", lanes.off_radar],
    ["stretch", "Un Paso Afuera", lanes.stretch],
    ["watchlist", "Tu Watchlist Ordenada", lanes.watchlist],
  ];
  const seen = new Set<string>();
  const out: FeedItem[] = [];
  for (const [laneKey, laneLabel, list] of groups) {
    for (const card of list) {
      if (!seen.has(card.film.tconst)) {
        seen.add(card.film.tconst);
        out.push({ laneKey, laneLabel, card });
      }
    }
  }
  return out;
}

export function TrailerFeed({
  lanes,
  axesMeta,
  onLikeFilm,
  onDismissFilm,
  onMarkSeen,
  onOpenDetail,
}: TrailerFeedProps) {
  const items = useMemo(() => buildFeedItems(lanes), [lanes]);
  const [index, setIndex] = useState(0);
  const [autoplay, setAutoplay] = useState(true);
  const [muted, setMuted] = useState(true);
  const [dragOffsetX, setDragOffsetX] = useState(0);
  const [feedbackBanner, setFeedbackBanner] = useState<string | null>(null);
  const [markedSeen, setMarkedSeen] = useState<Record<string, boolean>>({});
  const [detailMap, setDetailMap] = useState<Record<string, FilmDetail>>({});
  const touchStartRef = useRef<{ x: number; y: number } | null>(null);

  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  useEffect(() => {
    if (typeof window !== "undefined" && window.matchMedia) {
      const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (reduced) setAutoplay(false);
    }
  }, []);

  useEffect(() => {
    if (index >= items.length && items.length > 0) {
      setIndex(0);
    }
  }, [index, items.length]);

  const current = items[index] ?? null;
  const nextItem = items[index + 1] ?? null;

  useEffect(() => {
    if (!current) return;
    const targets = [current.card.film.tconst, nextItem?.card.film.tconst].filter(
      (id): id is string => Boolean(id),
    );
    for (const tconst of targets) {
      if (detailMap[tconst]) continue;
      getFilmDetail(tconst)
        .then((res) => {
          setDetailMap((prev) => ({ ...prev, [tconst]: res }));
        })
        .catch(() => {
          // Ignore individual media lookup failure
        });
    }
  }, [current, nextItem, detailMap]);

  const goPrev = () => setIndex((i) => Math.max(0, i - 1));
  const goNext = () => setIndex((i) => Math.min(items.length - 1, i + 1));

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (event.key === "ArrowDown" || event.key === "j") {
        event.preventDefault();
        setIndex((i) => Math.min(items.length - 1, i + 1));
      } else if (event.key === "ArrowUp" || event.key === "k") {
        event.preventDefault();
        setIndex((i) => Math.max(0, i - 1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [items.length]);

  if (!current) {
    return (
      <div
        className="mx-auto max-w-2xl border p-6 text-center text-sm"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          color: "var(--color-text-muted)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        No hay películas disponibles para el feed con los filtros actuales.
      </div>
    );
  }

  const { card, laneKey, laneLabel } = current;
  const { film, explanation } = card;
  const detail = detailMap[film.tconst] ?? null;
  const providers = detail?.providers ?? [];
  const lesserKnown = isLesserKnown(film, laneKey);
  const reasonBadges = buildReasonBadges(card, laneKey).filter((b) => b.kind !== "discovery");

  const topAxes = AXES.map((key, idx) => ({
    key,
    pct: explanation.contributions[key] ?? 0,
    filmVal: film.m[idx] ?? 0,
  }))
    .filter((item) => item.pct >= 1)
    .sort((a, b) => b.pct - a.pct)
    .slice(0, 2);

  const triggerLike = () => {
    onLikeFilm(film.tconst);
    setFeedbackBanner(`Guardada en tu lista: ${film.title}`);
    goNext();
  };

  const triggerDismiss = () => {
    onDismissFilm(film.tconst);
    setFeedbackBanner(`Descartada de tus sugerencias: ${film.title}`);
    goNext();
  };

  const triggerSeen = () => {
    onMarkSeen(film.tconst);
    setMarkedSeen((prev) => ({ ...prev, [film.tconst]: true }));
    setFeedbackBanner(`Marcada como vista: ${film.title}. Ahora elegí si te gustó o no.`);
  };

  const isMarkedSeen = Boolean(markedSeen[film.tconst]);

  const swipeIntent: "like" | "dislike" | null =
    dragOffsetX >= SWIPE_THRESHOLD_PX
      ? "like"
      : dragOffsetX <= -SWIPE_THRESHOLD_PX
        ? "dislike"
        : null;

  return (
    <section
      aria-label="Feed de Tráilers"
      data-testid="trailer-feed-stage"
      className="mx-auto max-w-3xl space-y-4"
      onTouchStart={(e) => {
        const t = e.touches[0];
        if (t) touchStartRef.current = { x: t.clientX, y: t.clientY };
      }}
      onTouchMove={(e) => {
        const start = touchStartRef.current;
        const t = e.touches[0];
        if (!start || !t) return;
        const dx = t.clientX - start.x;
        const dy = t.clientY - start.y;
        if (Math.abs(dx) > Math.abs(dy)) {
          setDragOffsetX(Math.max(-130, Math.min(130, dx)));
        }
      }}
      onTouchEnd={(e) => {
        const start = touchStartRef.current;
        const t = e.changedTouches[0];
        touchStartRef.current = null;
        setDragOffsetX(0);
        if (!start || !t) return;
        const dx = t.clientX - start.x;
        const dy = t.clientY - start.y;
        if (Math.abs(dx) > Math.abs(dy) && Math.abs(dx) >= SWIPE_THRESHOLD_PX) {
          if (dx > 0) {
            triggerLike();
          } else {
            triggerDismiss();
          }
        } else if (Math.abs(dy) > Math.abs(dx) && Math.abs(dy) > 55) {
          if (dy < 0) goNext();
          else goPrev();
        }
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className="border px-2.5 py-1 font-semibold"
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              color: "var(--color-accent)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            {laneLabel}
          </span>
          <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
            {index + 1} / {items.length} · Deslizá derecha («Me gusta») o izquierda («No»)
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setAutoplay((v) => !v)}
            aria-pressed={autoplay}
            className="border px-2.5 py-1 font-medium"
            style={{
              backgroundColor: autoplay ? "var(--color-surface-raised)" : "transparent",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            Autoplay: {autoplay ? "sí" : "no"}
          </button>

          {detail?.trailer_key && (
            <button
              type="button"
              onClick={() => setMuted((m) => !m)}
              aria-label={muted ? "Activar sonido" : "Silenciar"}
              className="inline-flex items-center gap-1 border px-2.5 py-1 font-medium"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
              {muted ? "Silenciado" : "Con sonido"}
            </button>
          )}
        </div>
      </div>

      {swipeIntent && (
        <div
          role="status"
          className="border px-3 py-1.5 text-center text-xs font-semibold"
          style={{
            backgroundColor: "var(--color-surface-raised)",
            borderColor: "var(--color-accent)",
            color: "var(--color-accent)",
            borderRadius: "var(--radius-sm)",
          }}
        >
          {swipeIntent === "like" ? `Me gusta: ${film.title}` : `No me interesa: ${film.title}`}
        </div>
      )}

      {feedbackBanner && (
        <p className="text-xs font-medium" style={{ color: "var(--color-accent)" }}>
          {feedbackBanner}
        </p>
      )}

      {/* Fixed vertical card order: 1. Imagen/Tráiler -> 2. Título -> 3. Descripción -> 4. Dónde verla -> 5. Por qué te la recomendamos */}
      <article
        className="overflow-hidden border transition-transform duration-150"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: swipeIntent ? "var(--color-accent)" : "var(--color-border)",
          borderRadius: "var(--radius-lg)",
          transform: dragOffsetX ? `translateX(${Math.round(dragOffsetX * 0.28)}px)` : undefined,
        }}
      >
        {/* 1. Imagen o tráiler */}
        <div
          className="relative flex min-h-[280px] items-center justify-center border-b sm:min-h-[360px]"
          style={{
            backgroundColor: "var(--color-background)",
            borderColor: "var(--color-border)",
          }}
        >
          {detail?.trailer_key ? (
            <iframe
              key={`${film.tconst}-${autoplay}-${muted}`}
              title={`Tráiler de ${film.title}`}
              src={`https://www.youtube-nocookie.com/embed/${detail.trailer_key}?autoplay=${
                autoplay ? 1 : 0
              }&mute=${muted ? 1 : 0}&playsinline=1&rel=0&modestbranding=1`}
              allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
              allowFullScreen
              className="aspect-video w-full"
            />
          ) : (
            <div className="relative flex w-full flex-col items-center justify-center p-6">
              {detail?.backdrop_url && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={detail.backdrop_url}
                  alt=""
                  referrerPolicy="no-referrer"
                  className="absolute inset-0 h-full w-full object-cover opacity-30"
                />
              )}
              <div className="relative z-10 w-44 sm:w-52">
                <FilmPoster film={film} resolution="w780" />
              </div>
              {detail?.trailer_search_url && (
                <a
                  href={detail.trailer_search_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="relative z-10 mt-4 inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: "var(--color-accent)",
                    color: "var(--color-accent-contrast)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <Play className="h-3.5 w-3.5" />
                  Ver tráiler en YouTube
                </a>
              )}
            </div>
          )}
        </div>

        <div className="space-y-4 p-5 sm:p-6">
          {/* 2. Título */}
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <h2
                className="text-2xl leading-tight font-semibold tracking-tight sm:text-3xl"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
              >
                {film.title}
              </h2>
              {lesserKnown && (
                <span
                  className="border px-2 py-0.5 text-[11px] font-semibold"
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
            <p className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
              {film.year}
              {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
              {` · ★ ${film.average_rating.toFixed(1)}`}
              {film.genres.length > 0 ? ` · ${film.genres.slice(0, 3).join(", ")}` : ""}
              {film.director_names.length > 0 ? ` · Dir. ${film.director_names.join(", ")}` : ""}
            </p>
          </div>

          {/* 3. Descripción */}
          <p className="text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
            {detail?.overview || `${film.title} (${film.year}) — ${film.genres.join(", ")}.`}
          </p>

          {/* 4. Dónde verla */}
          <div className="space-y-1.5 text-xs">
            <p
              className="inline-flex items-center gap-1.5 font-semibold"
              style={{ color: "var(--color-text-muted)" }}
            >
              <Tv className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
              Dónde verla
            </p>
            <div className="flex flex-wrap gap-1.5">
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
          </div>

          {/* 5. Por qué te la recomendamos */}
          <div
            className="space-y-2 border-t pt-3 text-xs"
            style={{ borderColor: "var(--color-border)" }}
          >
            <p className="font-semibold" style={{ color: "var(--color-text-muted)" }}>
              Por qué te la recomendamos
            </p>
            <div className="flex flex-wrap gap-1.5">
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
                    className="inline-flex items-center gap-1.5 border px-2 py-1 font-medium"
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
          </div>

          {/* Tinder actions + Ya la vi + Detail + Nav */}
          <div
            className="flex flex-wrap items-center justify-between gap-2 border-t pt-4"
            style={{ borderColor: "var(--color-border)" }}
          >
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={triggerDismiss}
                className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-semibold"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <ThumbsDown className="h-3.5 w-3.5" />
                No me interesa
              </button>

              <button
                type="button"
                onClick={triggerLike}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Heart className="h-3.5 w-3.5" />
                Me gusta
              </button>

              <button
                type="button"
                aria-pressed={isMarkedSeen}
                onClick={triggerSeen}
                className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium"
                style={{
                  backgroundColor: isMarkedSeen ? "var(--color-surface-raised)" : "transparent",
                  borderColor: isMarkedSeen ? "var(--color-accent)" : "var(--color-border)",
                  color: isMarkedSeen ? "var(--color-accent)" : "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {isMarkedSeen ? <Check className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                {isMarkedSeen ? "Vista" : "Ya la vi"}
              </button>

              <button
                type="button"
                onClick={() => onOpenDetail(card)}
                className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium"
                style={{
                  backgroundColor: "transparent",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Info className="h-3.5 w-3.5" />
                Ficha completa
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={index === 0}
                onClick={goPrev}
                aria-label="Anterior"
                className="inline-flex items-center gap-1 border px-2.5 py-2 text-xs font-medium disabled:opacity-40"
                style={{
                  backgroundColor: "transparent",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <ArrowUp className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                disabled={index >= items.length - 1}
                onClick={goNext}
                aria-label="Siguiente"
                className="inline-flex items-center gap-1 border px-2.5 py-2 text-xs font-medium disabled:opacity-40"
                style={{
                  backgroundColor: "transparent",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <ArrowDown className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      </article>
    </section>
  );
}
