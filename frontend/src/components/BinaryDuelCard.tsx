"use client";

import {
  Check,
  CheckCheck,
  ExternalLink,
  Eye,
  Heart,
  Info,
  Minus,
  Play,
  SkipForward,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { getFilmDetail } from "@/lib/api";
import { computeRelativeCertaintyPct, getColdStartStage } from "@/lib/coldStartProgress";
import { isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisMeta,
  type DuelChoice,
  type DuelPair,
  type FilmCard,
  type FilmDetail,
} from "@/lib/types";
import { useIsMobile } from "@/lib/useIsMobile";
import { FilmPoster } from "./FilmPoster";
import { MobileBottomNav } from "./MobileBottomNav";
import { MobileTrailerModal } from "./MobileTrailerModal";

interface BinaryDuelCardProps {
  duel: DuelPair;
  busy?: boolean;
  onAnswer: (choice: DuelChoice, seen: string[]) => void;
  axesMeta?: AxisMeta[];
  onGoHome?: () => void;
  onOpenImport?: () => void;
  mode?: "onboarding" | "descubrite";
  hideMobileNav?: boolean;
  answeredCount?: number;
  uncertainty?: number | null;
  onFinish?: () => void;
  minToFinish?: number;
}

const SWIPE_THRESHOLD_PX = 65;

function upgradePoster(url: string | null): string | null {
  if (!url) return null;
  return url.includes("/t/p/w500/") ? url.replace("/t/p/w500/", "/t/p/w780/") : url;
}

function buildDuelReasonLabel(
  film: FilmCard,
  targetAxis: DuelPair["target_axis"],
  axesMeta: AxisMeta[],
): string {
  const axisIdx = AXES.indexOf(targetAxis);
  const meta = axesMeta.find((m) => m.key === targetAxis);
  if (meta && axisIdx >= 0) {
    const val = film.m[axisIdx] ?? 0;
    const pole = val >= 0 ? meta.pos_label : meta.neg_label;
    return `Explora tu gusto: ${pole}`;
  }
  return film.num_votes >= 100_000 ? "Clásico reconocido para calibrar" : "Propuesta para calibrar";
}

function buildFilmVibeTags(film: FilmCard, axesMeta: AxisMeta[]): string[] {
  if (axesMeta.length === 0) return [];
  return AXES.map((key, idx) => ({
    key,
    val: film.m[idx] ?? 0,
  }))
    .filter((item) => Math.abs(item.val) >= 0.2)
    .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
    .slice(0, 3)
    .map((item) => {
      const meta = axesMeta.find((m) => m.key === item.key);
      if (!meta) return item.key;
      return item.val >= 0 ? meta.pos_label : meta.neg_label;
    });
}

export function BinaryDuelCard({
  duel,
  busy = false,
  onAnswer,
  axesMeta = [],
  onGoHome,
  onOpenImport,
  mode = "onboarding",
  hideMobileNav = false,
  answeredCount,
  uncertainty = null,
  onFinish,
  minToFinish = 7,
}: BinaryDuelCardProps) {
  const isMobile = useIsMobile();
  const [seenSet, setSeenSet] = useState<Record<string, boolean>>({});
  const [dragOffset, setDragOffset] = useState(0);
  const [mobileIndex, setMobileIndex] = useState<0 | 1>(0);
  const [firstVote, setFirstVote] = useState<"like" | "dislike" | null>(null);
  const [detailMap, setDetailMap] = useState<Record<string, FilmDetail>>({});
  const [openInfoId, setOpenInfoId] = useState<string | null>(null);
  const [loadingInfoId, setLoadingInfoId] = useState<string | null>(null);
  const [playingTrailerId, setPlayingTrailerId] = useState<string | null>(null);
  const swipeStartRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    setSeenSet({});
    setDragOffset(0);
    setMobileIndex(0);
    setFirstVote(null);
    setOpenInfoId(null);
    setLoadingInfoId(null);
    setPlayingTrailerId(null);
  }, [duel.pair_id]);

  const toggleInfo = useCallback(
    (tconst: string) => {
      if (openInfoId === tconst) {
        setOpenInfoId(null);
        setPlayingTrailerId(null);
        return;
      }
      setOpenInfoId(tconst);
      setPlayingTrailerId(null);
      if (detailMap[tconst]) return;
      setLoadingInfoId(tconst);
      getFilmDetail(tconst)
        .then((res) => {
          setDetailMap((prev) => ({ ...prev, [tconst]: res }));
        })
        .catch(() => {
          // Optional enrichment: fallback metadata stays visible
        })
        .finally(() => {
          setLoadingInfoId((curr) => (curr === tconst ? null : curr));
        });
    },
    [detailMap, openInfoId],
  );

  useEffect(() => {
    if (!isMobile) return;
    const active = mobileIndex === 0 ? duel.a : duel.b;
    if (detailMap[active.tconst]) return;
    let cancelled = false;
    getFilmDetail(active.tconst)
      .then((res) => {
        if (!cancelled) {
          setDetailMap((prev) => ({ ...prev, [active.tconst]: res }));
        }
      })
      .catch(() => {
        // Optional enrichment on mobile onboarding cards
      });
    return () => {
      cancelled = true;
    };
  }, [isMobile, mobileIndex, duel.a, duel.b, detailMap]);

  const toggleSeen = (tconst: string) => {
    setSeenSet((prev) => ({ ...prev, [tconst]: !prev[tconst] }));
  };

  const submit = useCallback(
    (choice: DuelChoice) => {
      if (busy) return;
      const seen = Object.entries(seenSet)
        .filter(([, checked]) => checked)
        .map(([tconst]) => tconst);
      onAnswer(choice, seen);
    },
    [busy, onAnswer, seenSet],
  );

  const handleMobileVote = useCallback(
    (vote: "like" | "dislike") => {
      if (busy) return;
      if (mobileIndex === 0) {
        setFirstVote(vote);
        setMobileIndex(1);
        setDragOffset(0);
        setOpenInfoId(null);
        return;
      }
      const first = firstVote ?? "dislike";
      if (first === "like" && vote === "dislike") {
        submit("a");
      } else if (first === "dislike" && vote === "like") {
        submit("b");
      } else if (first === "like" && vote === "like") {
        submit("both");
      } else {
        submit("neither");
      }
    },
    [busy, mobileIndex, firstVote, submit],
  );

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && openInfoId) {
        event.preventDefault();
        setOpenInfoId(null);
        return;
      }
      if (busy || isMobile || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) {
        return;
      }
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (event.key === "ArrowLeft" || event.key === "1") {
        event.preventDefault();
        submit("a");
      } else if (event.key === "ArrowRight" || event.key === "2") {
        event.preventDefault();
        submit("b");
      } else if (event.key === "b" || event.key === "B") {
        event.preventDefault();
        submit("both");
      } else if (event.key === "n" || event.key === "N") {
        event.preventDefault();
        submit("neither");
      } else if (event.key === "s" || event.key === "S") {
        event.preventDefault();
        submit("skip");
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [busy, isMobile, openInfoId, submit]);

  const progressPct = Math.min(100, Math.round((duel.step / duel.total) * 100));
  const precisionPct = computeRelativeCertaintyPct(uncertainty);
  const answered = answeredCount ?? Math.max(0, duel.step - 1);
  const stage = getColdStartStage(answered);
  const canFinish = answered >= minToFinish;
  const remainingToFinish = Math.max(0, minToFinish - answered);
  const barPct =
    precisionPct !== null
      ? precisionPct
      : onFinish
        ? Math.min(100, Math.round((answered / Math.max(1, minToFinish)) * 100))
        : progressPct;

  if (isMobile) {
    const activeFilm = mobileIndex === 0 ? duel.a : duel.b;
    const isSeen = Boolean(seenSet[activeFilm.tconst]);
    const detail = detailMap[activeFilm.tconst] ?? null;
    const infoOpen = openInfoId === activeFilm.tconst;
    const infoLoading = loadingInfoId === activeFilm.tconst;
    const vibeTags = buildFilmVibeTags(activeFilm, axesMeta);
    const bgUrl = detail?.backdrop_url || upgradePoster(activeFilm.poster_url);
    const reasonLabel = buildDuelReasonLabel(activeFilm, duel.target_axis, axesMeta);
    const lesserKnown = isLesserKnown(activeFilm);
    const mobileSwipeIntent: "like" | "dislike" | null =
      dragOffset >= SWIPE_THRESHOLD_PX
        ? "like"
        : dragOffset <= -SWIPE_THRESHOLD_PX
          ? "dislike"
          : null;

    return (
      <section
        aria-busy={busy}
        aria-label="Descubrimiento rápido"
        data-testid="mobile-duel-screen"
        className="fixed inset-0 z-40 flex h-[100dvh] max-h-[100dvh] flex-col overflow-hidden"
        style={{ backgroundColor: "var(--color-background)", color: "var(--color-text)" }}
      >
        {/* Subtle top progress bar without duel text */}
        <div
          className="h-1 w-full shrink-0"
          style={{ backgroundColor: "var(--color-surface-raised)" }}
          role="progressbar"
          aria-label={precisionPct !== null ? "Precisión del perfil" : "Progreso del test"}
          aria-valuenow={precisionPct !== null ? precisionPct : duel.step}
          aria-valuemin={precisionPct !== null ? 0 : 1}
          aria-valuemax={precisionPct !== null ? 100 : duel.total}
        >
          <div
            className="h-full transition-all duration-300"
            style={{ width: `${barPct}%`, backgroundColor: "var(--color-accent)" }}
          />
        </div>

        {/* Full-screen single-card Tinder stage */}
        <div
          data-testid="mobile-duel-stage"
          className="relative flex min-h-0 flex-1 flex-col justify-end overflow-hidden"
          onTouchStart={(event) => {
            if (busy || infoOpen) return;
            const touch = event.touches[0];
            if (touch) swipeStartRef.current = { x: touch.clientX, y: touch.clientY };
          }}
          onTouchMove={(event) => {
            if (infoOpen) return;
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
            if (infoOpen) return;
            const start = swipeStartRef.current;
            const touch = event.changedTouches[0];
            swipeStartRef.current = null;
            setDragOffset(0);
            if (!start || !touch || busy) return;
            const dx = touch.clientX - start.x;
            const dy = touch.clientY - start.y;
            if (Math.abs(dx) > Math.abs(dy) && Math.abs(dx) >= SWIPE_THRESHOLD_PX) {
              handleMobileVote(dx > 0 ? "like" : "dislike");
            }
          }}
        >
          {bgUrl ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={bgUrl}
              alt={`Póster de ${activeFilm.title} (${activeFilm.year})`}
              referrerPolicy="no-referrer"
              className="absolute inset-0 h-full w-full object-cover transition-transform duration-150"
              style={
                dragOffset
                  ? { transform: `translateX(${Math.round(dragOffset * 0.35)}px)` }
                  : undefined
              }
            />
          ) : (
            <div
              className="absolute inset-0 flex items-center justify-center p-8"
              style={{ backgroundColor: "var(--color-surface-raised)" }}
            >
              <div className="w-56">
                <FilmPoster film={activeFilm} resolution="w780" />
              </div>
            </div>
          )}

          {/* Theme-token gradient scrim */}
          <div
            className="pointer-events-none absolute inset-0"
            style={{
              background:
                "linear-gradient(to top, var(--color-background) 18%, color-mix(in srgb, var(--color-background) 84%, transparent) 48%, color-mix(in srgb, var(--color-background) 20%, transparent) 100%)",
            }}
          />

          {onFinish ? (
            <button
              type="button"
              disabled={busy || !canFinish}
              onClick={onFinish}
              className="absolute top-4 left-4 z-20 inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold backdrop-blur-md transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60"
              style={{
                backgroundColor: canFinish ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                borderColor: canFinish ? "var(--color-accent)" : "var(--color-media-pill-border)",
                color: canFinish ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {canFinish
                ? "Ver mis recomendaciones"
                : `Faltan ${remainingToFinish}${precisionPct !== null && precisionPct > 0 ? ` · ${precisionPct}%` : " para tu perfil"}`}
            </button>
          ) : (
            mode === "onboarding" &&
            duel.total > 0 && (
              <span
                className="tabular-nums absolute top-4 left-4 z-20 inline-flex items-center border px-2.5 py-1.5 text-xs font-medium backdrop-blur-md"
                style={{
                  backgroundColor: "var(--color-media-pill-bg)",
                  borderColor: "var(--color-media-pill-border)",
                  color: "var(--color-media-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                Duelo {duel.step}/{duel.total}
              </span>
            )
          )}

          {/* Non-intrusive top-right "Conocer" trigger for unfamiliar films */}
          <button
            type="button"
            disabled={busy}
            aria-expanded={infoOpen}
            aria-label={`Conocer ${activeFilm.title}`}
            title="¿No la conocés? Ver sinopsis y estilo"
            onClick={() => toggleInfo(activeFilm.tconst)}
            className="absolute top-4 right-4 z-20 inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium backdrop-blur-md transition-opacity hover:opacity-90 disabled:opacity-50"
            style={{
              backgroundColor: "var(--color-media-pill-bg)",
              borderColor: "var(--color-media-pill-border)",
              color: "var(--color-media-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <Info className="h-3.5 w-3.5" />
            Conocer
          </button>

          {infoOpen && (
            <div
              role="dialog"
              aria-label={`Sobre ${activeFilm.title}`}
              className={`absolute inset-0 z-30 flex flex-col justify-between overflow-y-auto p-5 backdrop-blur-md ${hideMobileNav ? "pb-20" : "pb-6"}`}
              style={{
                backgroundColor: "color-mix(in srgb, var(--color-background) 95%, transparent)",
                color: "var(--color-text)",
              }}
            >
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div className="space-y-1">
                    <span
                      className="inline-block text-[11px] font-semibold uppercase tracking-wide"
                      style={{ color: "var(--color-accent)" }}
                    >
                      ¿No la conocés?
                    </span>
                    <h2
                      className="text-2xl leading-tight font-semibold"
                      style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
                    >
                      {activeFilm.title}
                    </h2>
                    <p className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                      {activeFilm.year}
                      {activeFilm.runtime_minutes ? ` · ${activeFilm.runtime_minutes} min` : ""}
                      {` · IMDb ${activeFilm.average_rating.toFixed(1)}`}
                    </p>
                  </div>
                  <button
                    type="button"
                    aria-label={`Cerrar detalle de ${activeFilm.title}`}
                    onClick={() => {
                      setOpenInfoId(null);
                      setPlayingTrailerId(null);
                    }}
                    className="border p-2"
                    style={{
                      backgroundColor: "var(--color-surface)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                {(activeFilm.director_names[0] || activeFilm.genres.length > 0) && (
                  <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                    {activeFilm.director_names[0] ? `Dir. ${activeFilm.director_names[0]}` : ""}
                    {activeFilm.director_names[0] && activeFilm.genres.length > 0 ? " · " : ""}
                    {activeFilm.genres.join(", ")}
                  </p>
                )}

                {vibeTags.length > 0 && (
                  <div className="space-y-1.5">
                    <p
                      className="text-[11px] font-semibold uppercase tracking-wide"
                      style={{ color: "var(--color-text-muted)" }}
                    >
                      Cómo se siente
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {vibeTags.map((tag) => (
                        <span
                          key={tag}
                          className="border px-2.5 py-1 text-xs font-medium"
                          style={{
                            backgroundColor: "var(--color-surface)",
                            borderColor: "var(--color-border)",
                            color: "var(--color-text)",
                            borderRadius: "var(--radius-sm)",
                          }}
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                <div className="space-y-1.5">
                  <p
                    className="text-[11px] font-semibold uppercase tracking-wide"
                    style={{ color: "var(--color-text-muted)" }}
                  >
                    Sinopsis
                  </p>
                  <p className="text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
                    {infoLoading
                      ? "Cargando sinopsis..."
                      : detail?.overview ||
                        `${activeFilm.title} (${activeFilm.year})${activeFilm.genres.length > 0 ? ` — ${activeFilm.genres.join(", ")}` : ""}.`}
                  </p>
                </div>

                {detail?.providers && detail.providers.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 text-xs">
                    <span style={{ color: "var(--color-text-muted)" }}>Disponible en:</span>
                    {detail.providers.slice(0, 3).map((p) => (
                      <span
                        key={p.name}
                        className="border px-2 py-0.5 font-medium"
                        style={{
                          backgroundColor: "var(--color-surface)",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        {p.name}
                      </span>
                    ))}
                  </div>
                )}

                {playingTrailerId === activeFilm.tconst && detail?.trailer_key ? (
                  isMobile ? (
                    <MobileTrailerModal
                      trailerKey={detail.trailer_key}
                      title={activeFilm.title}
                      year={activeFilm.year}
                      onClose={() => setPlayingTrailerId(null)}
                    />
                  ) : (
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <a
                          href={`https://www.youtube.com/watch?v=${detail.trailer_key}`}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-xs font-medium underline-offset-4 hover:underline"
                          style={{ color: "var(--color-text-muted)" }}
                        >
                          <ExternalLink className="h-3 w-3" />
                          Abrir en YouTube
                        </a>
                        <button
                          type="button"
                          onClick={() => setPlayingTrailerId(null)}
                          className="inline-flex items-center gap-1 border px-2 py-1 text-xs font-medium"
                          style={{
                            backgroundColor: "var(--color-surface)",
                            borderColor: "var(--color-border)",
                            color: "var(--color-text)",
                            borderRadius: "var(--radius-sm)",
                          }}
                        >
                          <X className="h-3 w-3" />
                          Ocultar tráiler
                        </button>
                      </div>
                      <div
                        className="relative aspect-video w-full overflow-hidden border-y"
                        style={{
                          position: "relative",
                          width: "100%",
                          aspectRatio: "16 / 9",
                          overflow: "hidden",
                          backgroundColor: "var(--color-background)",
                          borderColor: "var(--color-border)",
                        }}
                      >
                        <iframe
                          key={detail.trailer_key}
                          title={`Tráiler de ${activeFilm.title}`}
                          src={`https://www.youtube-nocookie.com/embed/${detail.trailer_key}?autoplay=1&playsinline=1&rel=0&modestbranding=1`}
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
                  )
                ) : detail?.trailer_key ? (
                  <div>
                    <button
                      type="button"
                      onClick={() => setPlayingTrailerId(activeFilm.tconst)}
                      className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-surface)",
                        borderColor: "var(--color-accent)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <Play className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                      Ver tráiler
                    </button>
                  </div>
                ) : !infoLoading && detail?.trailer_search_url ? (
                  <div>
                    <a
                      href={detail.trailer_search_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-opacity hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-surface)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <Play className="h-3.5 w-3.5" />
                      Buscar tráiler en YouTube
                      <ExternalLink className="h-3 w-3" style={{ color: "var(--color-text-muted)" }} />
                    </a>
                  </div>
                ) : null}
              </div>

              <div className="flex items-center gap-2 pt-4">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    setOpenInfoId(null);
                    setPlayingTrailerId(null);
                    submit("skip");
                  }}
                  className="inline-flex flex-1 items-center justify-center gap-1.5 border py-2.5 text-xs font-medium disabled:opacity-50"
                  style={{
                    backgroundColor: "var(--color-surface)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text-muted)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <SkipForward className="h-3.5 w-3.5" />
                  No la conozco · Saltar
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setOpenInfoId(null);
                    setPlayingTrailerId(null);
                  }}
                  className="px-4 py-2.5 text-xs font-semibold"
                  style={{
                    backgroundColor: "var(--color-accent)",
                    color: "var(--color-accent-contrast)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  Volver
                </button>
              </div>
            </div>
          )}

          {mobileSwipeIntent && (
            <div
              role="status"
              className="absolute top-6 left-1/2 z-20 -translate-x-1/2 border px-4 py-1.5 text-sm font-semibold"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-accent)",
                color: "var(--color-accent)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {mobileSwipeIntent === "like" ? "Me gusta" : "No"}
            </div>
          )}

          {/* Fixed-order film info + Tinder actions */}
          <div className={`relative z-10 space-y-3 p-4 ${hideMobileNav ? "pb-20" : "pb-5"}`}>
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className="border px-2 py-0.5 text-[11px] font-medium"
                  style={{
                    backgroundColor: "var(--color-surface)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-accent)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {reasonLabel}
                </span>
                {lesserKnown && (
                  <span
                    className="border px-2 py-0.5 text-[11px] font-semibold"
                    style={{
                      backgroundColor: "var(--color-surface)",
                      borderColor: "var(--color-accent)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Quizás no la conozcas
                  </span>
                )}
              </div>

              <h1
                className="text-2xl leading-tight font-semibold tracking-tight"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
              >
                {activeFilm.title}
              </h1>

              <p className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                {activeFilm.year}
                {activeFilm.runtime_minutes ? ` · ${activeFilm.runtime_minutes} min` : ""}
                {` · IMDb ${activeFilm.average_rating.toFixed(1)}`}
                {activeFilm.genres.length > 0 ? ` · ${activeFilm.genres.slice(0, 2).join(", ")}` : ""}
                {activeFilm.director_names[0] ? ` · ${activeFilm.director_names[0]}` : ""}
              </p>
            </div>

            {detail?.overview && (
              <p className="line-clamp-2 text-xs leading-relaxed" style={{ color: "var(--color-text)" }}>
                {detail.overview}
              </p>
            )}

            {duel.step === 1 && mobileIndex === 0 && (
              <p className="text-[11px]" style={{ color: "var(--color-text-muted)" }}>
                Deslizá ← No · → Me gusta · si ya la viste, tocá «Ya la vi» y elegí igual.
              </p>
            )}

            <div className="flex items-center justify-between gap-2 pt-1">
              <button
                type="button"
                disabled={busy}
                onClick={() => handleMobileVote("dislike")}
                aria-label={`No me gusta ${activeFilm.title}`}
                className="inline-flex flex-1 items-center justify-center gap-1.5 border py-3 text-sm font-semibold disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <X className="h-4 w-4" />
                No
              </button>

              <button
                type="button"
                disabled={busy}
                aria-pressed={isSeen}
                onClick={() => toggleSeen(activeFilm.tconst)}
                className="inline-flex items-center justify-center gap-1 border px-3 py-3 text-xs font-medium disabled:opacity-50"
                style={{
                  backgroundColor: isSeen ? "var(--color-surface-raised)" : "var(--color-surface)",
                  borderColor: isSeen ? "var(--color-accent)" : "var(--color-border)",
                  color: isSeen ? "var(--color-accent)" : "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {isSeen ? <Check className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                {isSeen ? "Vista" : "Ya la vi"}
              </button>

              <button
                type="button"
                disabled={busy}
                onClick={() => handleMobileVote("like")}
                aria-label={`Me gusta ${activeFilm.title}`}
                className="inline-flex flex-1 items-center justify-center gap-1.5 py-3 text-sm font-semibold disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Heart className="h-4 w-4" />
                Me gusta
              </button>

              <button
                type="button"
                disabled={busy}
                onClick={() => submit("skip")}
                aria-label="Saltar"
                className="inline-flex items-center justify-center border p-3 disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <SkipForward className="h-4 w-4" />
              </button>
            </div>
          </div>
        </div>

        {!hideMobileNav && (
          <MobileBottomNav variant="duel" onGoHome={onGoHome} onOpenImport={onOpenImport} />
        )}
      </section>
    );
  }

  // Desktop view: viewport-locked height (zero scroll), side-by-side comparison
  const swipeSide: "a" | "b" | null =
    dragOffset <= -SWIPE_THRESHOLD_PX ? "a" : dragOffset >= SWIPE_THRESHOLD_PX ? "b" : null;

  const renderSide = (film: FilmCard, side: "a" | "b", shortcut: string) => {
    const isSeen = Boolean(seenSet[film.tconst]);
    const isSwipeHighlighted = swipeSide === side;
    const infoOpen = openInfoId === film.tconst;
    const infoLoading = loadingInfoId === film.tconst;
    const detail = detailMap[film.tconst] ?? null;
    const vibeTags = buildFilmVibeTags(film, axesMeta);
    return (
      <div
        className="relative flex h-full min-h-0 flex-col justify-between gap-2 overflow-hidden border p-3 transition-colors"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: isSwipeHighlighted ? "var(--color-accent)" : "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <button
          type="button"
          disabled={busy}
          onClick={() => submit(side)}
          aria-label={`Elegir ${film.title}`}
          className="group flex min-h-0 flex-1 flex-col gap-2 overflow-hidden text-left transition-opacity hover:opacity-95 disabled:cursor-wait disabled:opacity-60"
        >
          <div className="flex min-h-0 flex-1 w-full items-center justify-center overflow-hidden">
            <FilmPoster key={film.tconst} film={film} resolution="w780" fitHeight />
          </div>

          <div className="flex w-full shrink-0 items-center justify-between gap-2 pt-0.5">
            <div className="min-w-0">
              <p
                className="line-clamp-1 text-base leading-tight font-semibold"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
              >
                {film.title}
              </p>
              <p className="mt-0.5 text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                {film.year}
                {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
              </p>
              {(film.genres.length > 0 || film.director_names.length > 0) && (
                <p className="line-clamp-1 text-[11px]" style={{ color: "var(--color-text-muted)" }}>
                  {film.genres.slice(0, 2).join(" · ")}
                  {film.director_names[0] ? ` · ${film.director_names[0]}` : ""}
                </p>
              )}
            </div>
            <span
              className="shrink-0 border px-2.5 py-1 text-xs font-semibold transition-colors group-hover:opacity-90"
              style={{
                backgroundColor: "var(--color-accent)",
                color: "var(--color-accent-contrast)",
                borderColor: "var(--color-accent)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              Elegir ({shortcut})
            </span>
          </div>
        </button>

        <div
          className="flex shrink-0 items-center justify-between gap-2 border-t pt-2"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={busy}
              aria-pressed={isSeen}
              onClick={() => toggleSeen(film.tconst)}
              className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors"
              style={{
                borderRadius: "var(--radius-sm)",
                borderColor: isSeen ? "var(--color-accent)" : "var(--color-border)",
                backgroundColor: isSeen ? "var(--color-surface-raised)" : "transparent",
                color: isSeen ? "var(--color-text)" : "var(--color-text-muted)",
              }}
            >
              {isSeen ? <Check className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              Ya la vi
            </button>

            <button
              type="button"
              disabled={busy}
              aria-expanded={infoOpen}
              aria-label={`Conocer ${film.title}`}
              title="¿No la conocés? Ver sinopsis y estilo"
              onClick={() => toggleInfo(film.tconst)}
              className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors"
              style={{
                borderRadius: "var(--radius-sm)",
                borderColor: infoOpen ? "var(--color-accent)" : "var(--color-border)",
                backgroundColor: infoOpen ? "var(--color-surface-raised)" : "transparent",
                color: infoOpen ? "var(--color-text)" : "var(--color-text-muted)",
              }}
            >
              <Info className="h-3.5 w-3.5" />
              Conocer
            </button>
          </div>
          <span className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
            {film.num_votes.toLocaleString("es-AR")} votos
          </span>
        </div>

        {infoOpen && (
          <div
            role="dialog"
            aria-label={`Sobre ${film.title}`}
            className="absolute inset-0 z-20 flex flex-col justify-between overflow-y-auto p-4 backdrop-blur-md"
            style={{
              backgroundColor: "color-mix(in srgb, var(--color-surface) 97%, transparent)",
              color: "var(--color-text)",
            }}
          >
            <div className="space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0 space-y-0.5">
                  <span
                    className="block text-[11px] font-semibold uppercase tracking-wide"
                    style={{ color: "var(--color-accent)" }}
                  >
                    ¿No la conocés?
                  </span>
                  <h3
                    className="text-lg leading-tight font-semibold"
                    style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
                  >
                    {film.title}
                  </h3>
                  <p className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                    {film.year}
                    {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                    {` · IMDb ${film.average_rating.toFixed(1)}`}
                  </p>
                </div>
                <button
                  type="button"
                  aria-label={`Cerrar detalle de ${film.title}`}
                  onClick={() => {
                    setOpenInfoId(null);
                    setPlayingTrailerId(null);
                  }}
                  className="shrink-0 border p-1.5"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>

              {(film.director_names[0] || film.genres.length > 0) && (
                <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                  {film.director_names[0] ? `Dir. ${film.director_names[0]}` : ""}
                  {film.director_names[0] && film.genres.length > 0 ? " · " : ""}
                  {film.genres.join(", ")}
                </p>
              )}

              {vibeTags.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {vibeTags.map((tag) => (
                    <span
                      key={tag}
                      className="border px-2 py-0.5 text-[11px] font-medium"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              )}

              <p className="text-xs leading-relaxed sm:text-sm" style={{ color: "var(--color-text)" }}>
                {infoLoading
                  ? "Cargando sinopsis..."
                  : detail?.overview ||
                    `${film.title} (${film.year})${film.genres.length > 0 ? ` — ${film.genres.join(", ")}` : ""}.`}
              </p>

              {detail?.providers && detail.providers.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                  <span style={{ color: "var(--color-text-muted)" }}>En:</span>
                  {detail.providers.slice(0, 3).map((p) => (
                    <span
                      key={p.name}
                      className="border px-2 py-0.5 font-medium"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      {p.name}
                    </span>
                  ))}
                </div>
              )}

              {playingTrailerId === film.tconst && detail?.trailer_key ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <a
                      href={`https://www.youtube.com/watch?v=${detail.trailer_key}`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-[11px] font-medium underline-offset-4 hover:underline"
                      style={{ color: "var(--color-text-muted)" }}
                    >
                      <ExternalLink className="h-3 w-3" />
                      Abrir en YouTube
                    </a>
                    <button
                      type="button"
                      onClick={() => setPlayingTrailerId(null)}
                      className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <X className="h-3 w-3" />
                      Ocultar tráiler
                    </button>
                  </div>
                  <div
                    className="relative aspect-video w-full overflow-hidden border"
                    style={{
                      position: "relative",
                      width: "100%",
                      aspectRatio: "16 / 9",
                      overflow: "hidden",
                      backgroundColor: "var(--color-background)",
                      borderColor: "var(--color-border)",
                      borderRadius: "var(--radius-md)",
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
              ) : detail?.trailer_key ? (
                <div>
                  <button
                    type="button"
                    onClick={() => setPlayingTrailerId(film.tconst)}
                    className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
                    style={{
                      backgroundColor: "var(--color-background)",
                      borderColor: "var(--color-accent)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <Play className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                    Ver tráiler
                  </button>
                </div>
              ) : !infoLoading && detail?.trailer_search_url ? (
                <div>
                  <a
                    href={detail.trailer_search_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-opacity hover:opacity-90"
                    style={{
                      backgroundColor: "var(--color-background)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <Play className="h-3.5 w-3.5" />
                    Buscar tráiler en YouTube
                    <ExternalLink className="h-3 w-3" style={{ color: "var(--color-text-muted)" }} />
                  </a>
                </div>
              ) : null}
            </div>

            <div className="flex flex-wrap items-center gap-2 border-t pt-3" style={{ borderColor: "var(--color-border)" }}>
              <button
                type="button"
                disabled={busy}
                onClick={() => submit(side)}
                className="flex-1 px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Elegir esta ({shortcut})
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  setOpenInfoId(null);
                  setPlayingTrailerId(null);
                  submit("skip");
                }}
                className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs font-medium disabled:opacity-50"
                style={{
                  backgroundColor: "transparent",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                <SkipForward className="h-3 w-3" />
                No la conozco
              </button>
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <section
      className="mx-auto flex h-[calc(100dvh-6.25rem)] max-h-[calc(100dvh-6.25rem)] max-w-5xl flex-col justify-between gap-3 overflow-hidden"
      aria-busy={busy}
      data-testid="duel-stage"
    >
      <div className="shrink-0 space-y-2">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h1
            className="text-2xl font-semibold tracking-tight sm:text-3xl"
            style={{ fontFamily: "var(--font-display)" }}
          >
            {mode === "descubrite" ? "Descubrite" : "¿Con cuál te quedás?"}
          </h1>
          <span className="text-sm tabular-nums" style={{ color: "var(--color-text-muted)" }}>
            {mode === "descubrite"
              ? `Duelo ${duel.step}${precisionPct !== null ? ` · Precisión ${precisionPct}%` : ""}`
              : onFinish
                ? answered < minToFinish
                  ? `Duelo ${duel.step} · ${stage.label} (${answered}/${minToFinish})${precisionPct !== null ? ` · Precisión ${precisionPct}%` : ""}`
                  : `Duelo ${duel.step} · ${stage.label}${precisionPct !== null ? ` · Precisión ${precisionPct}%` : ""}`
                : `Duelo ${duel.step} de ${duel.total}${precisionPct !== null ? ` · Precisión ${precisionPct}%` : ""}`}
          </span>
        </div>

        <p className="text-xs sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
          La hayas visto o no, elegí la que te tira más. Si ya viste alguna, marcala para que no te
          la recomendemos después.
        </p>

        <div
          className="h-1.5 w-full overflow-hidden"
          style={{
            backgroundColor: "var(--color-surface-raised)",
            borderRadius: "var(--radius-sm)",
          }}
          role="progressbar"
          aria-label={precisionPct !== null ? "Precisión del perfil" : "Progreso del test"}
          aria-valuenow={precisionPct !== null ? precisionPct : duel.step}
          aria-valuemin={precisionPct !== null ? 0 : 1}
          aria-valuemax={precisionPct !== null ? 100 : duel.total}
        >
          <div
            className="h-full transition-all duration-300"
            style={{
              width: `${barPct}%`,
              backgroundColor: "var(--color-accent)",
            }}
          />
        </div>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 overflow-hidden sm:grid-cols-2">
        {renderSide(duel.a, "a", "1")}
        {renderSide(duel.b, "b", "2")}
      </div>

      <div className="flex shrink-0 flex-wrap items-center justify-center gap-3">
        <button
          type="button"
          disabled={busy}
          onClick={() => submit("both")}
          className="inline-flex items-center gap-2 border px-4 py-1.5 text-sm font-medium transition-colors disabled:opacity-50"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            color: "var(--color-text)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <CheckCheck className="h-4 w-4" />
          Las dos
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() => submit("neither")}
          className="inline-flex items-center gap-2 border px-4 py-1.5 text-sm font-medium transition-colors disabled:opacity-50"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            color: "var(--color-text)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <Minus className="h-4 w-4" />
          Ninguna
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() => submit("skip")}
          className="inline-flex items-center gap-2 border px-4 py-1.5 text-sm font-medium transition-colors disabled:opacity-50"
          style={{
            backgroundColor: "transparent",
            borderColor: "var(--color-border)",
            color: "var(--color-text-muted)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <SkipForward className="h-4 w-4" />
          Saltar duelo
        </button>

        {onFinish && (
          <button
            type="button"
            disabled={busy || !canFinish}
            onClick={onFinish}
            title={
              canFinish
                ? "Ver tus recomendaciones con el perfil actual"
                : `Respondé ${remainingToFinish} duelo${remainingToFinish === 1 ? "" : "s"} más para cubrir los 7 ejes`
            }
            className="inline-flex items-center gap-2 border px-4 py-1.5 text-sm font-semibold transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            style={{
              backgroundColor: canFinish ? "var(--color-accent)" : "var(--color-surface)",
              borderColor: canFinish ? "var(--color-accent)" : "var(--color-border)",
              color: canFinish ? "var(--color-accent-contrast)" : "var(--color-text-muted)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {canFinish
              ? "Ver mis recomendaciones"
              : `Faltan ${remainingToFinish} para tu perfil`}
          </button>
        )}
      </div>
    </section>
  );
}
