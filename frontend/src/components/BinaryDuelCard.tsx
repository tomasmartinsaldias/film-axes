"use client";

import {
  Check,
  CheckCheck,
  Eye,
  Heart,
  Minus,
  SkipForward,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { getFilmDetail } from "@/lib/api";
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

interface BinaryDuelCardProps {
  duel: DuelPair;
  busy?: boolean;
  onAnswer: (choice: DuelChoice, seen: string[]) => void;
  axesMeta?: AxisMeta[];
  onGoHome?: () => void;
  onOpenImport?: () => void;
  mode?: "onboarding" | "descubrite";
  hideMobileNav?: boolean;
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

export function BinaryDuelCard({
  duel,
  busy = false,
  onAnswer,
  axesMeta = [],
  onGoHome,
  onOpenImport,
  mode = "onboarding",
  hideMobileNav = false,
}: BinaryDuelCardProps) {
  const isMobile = useIsMobile();
  const [seenSet, setSeenSet] = useState<Record<string, boolean>>({});
  const [dragOffset, setDragOffset] = useState(0);
  const [mobileIndex, setMobileIndex] = useState<0 | 1>(0);
  const [firstVote, setFirstVote] = useState<"like" | "dislike" | null>(null);
  const [detailMap, setDetailMap] = useState<Record<string, FilmDetail>>({});
  const swipeStartRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    setSeenSet({});
    setDragOffset(0);
    setMobileIndex(0);
    setFirstVote(null);
  }, [duel.pair_id]);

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
  }, [busy, isMobile, submit]);

  const progressPct = Math.min(100, Math.round((duel.step / duel.total) * 100));

  if (isMobile) {
    const activeFilm = mobileIndex === 0 ? duel.a : duel.b;
    const isSeen = Boolean(seenSet[activeFilm.tconst]);
    const detail = detailMap[activeFilm.tconst] ?? null;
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
          aria-valuenow={duel.step}
          aria-valuemin={1}
          aria-valuemax={duel.total}
        >
          <div
            className="h-full transition-all duration-300"
            style={{ width: `${progressPct}%`, backgroundColor: "var(--color-accent)" }}
          />
        </div>

        {/* Full-screen single-card Tinder stage */}
        <div
          data-testid="mobile-duel-stage"
          className="relative flex min-h-0 flex-1 flex-col justify-end overflow-hidden"
          onTouchStart={(event) => {
            if (busy) return;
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
    return (
      <div
        className="flex h-full min-h-0 flex-col justify-between gap-2 overflow-hidden border p-3 transition-colors"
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
          className="flex shrink-0 items-center justify-between border-t pt-2"
          style={{ borderColor: "var(--color-border)" }}
        >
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
          <span className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
            {film.num_votes.toLocaleString("es-AR")} votos
          </span>
        </div>
      </div>
    );
  };

  return (
    <section
      className={
        mode === "descubrite"
          ? "mx-auto flex h-[calc(100dvh-10.75rem)] max-h-[calc(100dvh-10.75rem)] max-w-5xl flex-col justify-between gap-3 overflow-hidden"
          : "mx-auto flex h-[calc(100dvh-6.25rem)] max-h-[calc(100dvh-6.25rem)] max-w-5xl flex-col justify-between gap-3 overflow-hidden"
      }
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
            {mode === "descubrite" ? `Duelo ${duel.step}` : `Duelo ${duel.step} de ${duel.total}`}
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
          aria-valuenow={duel.step}
          aria-valuemin={1}
          aria-valuemax={duel.total}
        >
          <div
            className="h-full transition-all duration-300"
            style={{
              width: `${progressPct}%`,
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
      </div>
    </section>
  );
}
