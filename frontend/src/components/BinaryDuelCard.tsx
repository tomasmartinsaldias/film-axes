"use client";

import { Check, CheckCheck, Eye, Minus, SkipForward } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import type { DuelChoice, DuelPair, FilmCard } from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

interface BinaryDuelCardProps {
  duel: DuelPair;
  busy?: boolean;
  onAnswer: (choice: DuelChoice, seen: string[]) => void;
}

export function BinaryDuelCard({ duel, busy = false, onAnswer }: BinaryDuelCardProps) {
  const [seenSet, setSeenSet] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setSeenSet({});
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

  const renderSide = (film: FilmCard, side: "a" | "b", shortcut: string) => {
    const isSeen = Boolean(seenSet[film.tconst]);
    return (
      <div
        className="flex flex-col gap-3 border p-4"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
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
          <FilmPoster key={film.tconst} film={film} />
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
    <section className="mx-auto max-w-4xl space-y-6" aria-busy={busy}>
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

      <div className="grid gap-5 sm:grid-cols-2">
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
