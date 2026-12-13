"use client";

import { RotateCcw, Users } from "lucide-react";
import { useState } from "react";
import type { AxisMeta, CriticMatch, ProfileView } from "@/lib/types";
import { DivergingBarChart } from "./DivergingBarChart";

interface IdentityCardProps {
  profile: ProfileView;
  axesMeta: AxisMeta[];
  onRestart: () => void;
}

export function IdentityCard({ profile, axesMeta, onRestart }: IdentityCardProps) {
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const selectedCritic: CriticMatch | null =
    profile.critics.find((c) => c.slug === selectedSlug) ?? null;

  const axisLabels = Object.fromEntries(axesMeta.map((a) => [a.key, `${a.neg_label} / ${a.pos_label}`]));

  return (
    <section className="mx-auto max-w-4xl space-y-6">
      <div
        className="space-y-6 border p-6 sm:p-8"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <div className="flex flex-wrap items-start justify-between gap-4 border-b pb-5" style={{ borderColor: "var(--color-border)" }}>
          <div className="max-w-2xl space-y-2">
            <h1
              className="text-3xl font-semibold tracking-tight sm:text-4xl"
              style={{ fontFamily: "var(--font-display)" }}
            >
              {profile.archetype.name}
            </h1>
            <p className="text-sm leading-relaxed sm:text-base" style={{ color: "var(--color-text-muted)" }}>
              {profile.archetype.description}
            </p>
          </div>

          <button
            type="button"
            onClick={onRestart}
            className="inline-flex items-center gap-2 border px-3.5 py-2 text-xs font-medium transition-colors"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Hacer los duelos de nuevo
          </button>
        </div>

        <DivergingBarChart
          axesMeta={axesMeta}
          vector={profile.user.u}
          compareVector={selectedCritic?.u ?? null}
          compareLabel={selectedCritic?.name ?? null}
        />

        {profile.critics.length > 0 && (
          <div className="space-y-3 border-t pt-5" style={{ borderColor: "var(--color-border)" }}>
            <div className="flex items-center justify-between gap-2">
              <h2
                className="inline-flex items-center gap-2 text-base font-semibold"
                style={{ fontFamily: "var(--font-display)" }}
              >
                <Users className="h-4 w-4" style={{ color: "var(--color-accent)" }} />
                Críticos de referencia
              </h2>
              <span className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                Tocá uno para comparar sobre tus barras
              </span>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-2">
              {profile.critics.map((critic) => {
                const active = critic.slug === selectedSlug;
                const simPct = Math.round(critic.similarity * 100);
                return (
                  <button
                    key={critic.slug}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setSelectedSlug(active ? null : critic.slug)}
                    className="flex items-start justify-between gap-3 border p-3 text-left transition-colors"
                    style={{
                      borderRadius: "var(--radius-md)",
                      borderColor: active ? "var(--color-accent)" : "var(--color-border)",
                      backgroundColor: active ? "var(--color-surface-raised)" : "transparent",
                    }}
                  >
                    <div className="space-y-0.5">
                      <p className="text-sm font-semibold" style={{ color: "var(--color-text)" }}>
                        {critic.name}
                      </p>
                      <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                        Mayor contraste: {axisLabels[critic.divergent_axis] ?? critic.divergent_axis}
                      </p>
                    </div>
                    <span
                      className="shrink-0 text-xs font-semibold tabular-nums"
                      style={{ color: "var(--color-text)" }}
                    >
                      {simPct}% afinidad
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>

      <p className="text-center text-xs" style={{ color: "var(--color-text-muted)" }}>
        Tu perfil quedó guardado en este navegador. En el próximo paso sumamos la importación de
        Letterboxd y los 3 carriles de recomendación.
      </p>
    </section>
  );
}
