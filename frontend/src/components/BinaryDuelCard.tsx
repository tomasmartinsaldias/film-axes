"use client";

import { Check, CheckCheck, Eye, Minus, SkipForward } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { DuelChoice, DuelPair, FilmCard } from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

interface BinaryDuelCardProps {
  duel: DuelPair;
  busy?: boolean;
  onAnswer: (choice: DuelChoice, seen: string[]) => void;
}

const SWIPE_THRESHOLD_PX = 65;

export function BinaryDuelCard({ duel, busy = false, onAnswer }: BinaryDuelCardProps) {
  const [seenSet, setSeenSet] = useState<Record<string, boolean>>({});
  const [dragOffset, setDragOffset] = useState(0);
  const swipeStartRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    setSeenSet({});
    setDragOffset(0);
  }, [duel.pair_id]);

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

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (busy || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (event.key === "ArrowLeft" || event.key === "1") {
        event.preventDefault();
        submit("a");
      } else if (event.key === "ArrowRight" || event.key === "2") {
        event.preventDefault();
        submit("b");
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [busy, submit]);

  const progressPct = Math.min(100, Math.round((duel.step / duel.total) * 100));
  const swipeSide: "a" | "b" | null =
    dragOffset <= -SWIPE_THRESHOLD_PX ? "a" : dragOffset >= SWIPE_THRESHOLD_PX ? "b" : null;

  const renderSide = (film: FilmCard, side: "a" | "b", shortcut: string) => {
    const isSeen = Boolean(seenSet[film.tconst]);
    const isSwipeHighlighted = swipeSide === side;
    return (
      <div
        className="flex flex-col gap-3 border p-4 transition-colors"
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
          className="group flex flex-col gap-3 text-left transition-opacity hover:opacity-95 disabled:cursor-wait disabled:opacity-60"
        >
          <FilmPoster key={film.tconst} film={film} resolution="w780" />
          <div className="flex items-center justify-between gap-2 pt-1">
            <div>
              <p
                className="text-base font-semibold leading-tight sm:text-lg"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
              >
                {film.title}
              </p>
              <p className="mt-0.5 text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                {film.year}
                {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
              </p>
              {(film.genres.length > 0 || film.director_names.length > 0) && (
                <p className="mt-0.5 line-clamp-1 text-[11px]" style={{ color: "var(--color-text-muted)" }}>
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
          className="flex items-center justify-between border-t pt-3"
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
      className="mx-auto max-w-4xl space-y-6"
      aria-busy={busy}
      data-testid="duel-stage"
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
          setDragOffset(Math.max(-120, Math.min(120, dx)));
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
          submit(dx < 0 ? "a" : "b");
        }
      }}
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h1
            className="text-2xl font-semibold tracking-tight sm:text-3xl"
            style={{ fontFamily: "var(--font-display)" }}
          >
            ¿Con cuál te quedás?
          </h1>
          <span className="text-sm tabular-nums" style={{ color: "var(--color-text-muted)" }}>
            Duelo {duel.step} de {duel.total}
          </span>
        </div>

        <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
          La hayas visto o no, elegí la que te tira más. Si ya viste alguna, marcala para que no te
          la recomendemos después.
        </p>

        <p className="text-xs sm:hidden" style={{ color: "var(--color-accent)" }}>
          En el celu: deslizá a la izquierda para elegir {duel.a.title}, a la derecha para {duel.b.title}, o tocá una tarjeta.
        </p>

        {swipeSide && (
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
            Elegís: {swipeSide === "a" ? duel.a.title : duel.b.title}
          </div>
        )}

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

      <div
        className="grid gap-5 transition-transform duration-150 sm:grid-cols-2"
        style={dragOffset ? { transform: `translateX(${Math.round(dragOffset * 0.25)}px)` } : undefined}
      >
        {renderSide(duel.a, "a", "1")}
        {renderSide(duel.b, "b", "2")}
      </div>

      <div className="flex flex-wrap items-center justify-center gap-3 pt-1">
        <button
          type="button"
          disabled={busy}
          onClick={() => submit("both")}
          className="inline-flex items-center gap-2 border px-4 py-2 text-sm font-medium transition-colors disabled:opacity-50"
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
          className="inline-flex items-center gap-2 border px-4 py-2 text-sm font-medium transition-colors disabled:opacity-50"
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
          className="inline-flex items-center gap-2 border px-4 py-2 text-sm font-medium transition-colors disabled:opacity-50"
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
