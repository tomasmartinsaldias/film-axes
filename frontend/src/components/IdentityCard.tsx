"use client";

import { MessageSquareQuote, RotateCcw, Sliders, Smartphone, Upload, Users } from "lucide-react";
import { useState, type ReactNode } from "react";
import type { AxisMeta, BayesState, CriticMatch, ImportStatsSummary, ProfileView } from "@/lib/types";
import { DivergingBarChart } from "./DivergingBarChart";

interface IdentityCardProps {
  profile: ProfileView;
  axesMeta: AxisMeta[];
  onRestart: () => void;
  bayesState?: BayesState | null;
  onRefine?: () => void;
  onImportNew?: () => void;
  importStats?: ImportStatsSummary | null;
  busy?: boolean;
}

function computeConfidenceBands(bayesState?: BayesState | null): Array<[number, number]> | null {
  if (!bayesState || !Array.isArray(bayesState.sigma) || bayesState.sigma.length !== 7) {
    return null;
  }
  return bayesState.mu.map((mean, k) => {
    const variance = Math.max(0, bayesState.sigma[k]?.[k] ?? 0);
    const halfWidth = 1.645 * Math.sqrt(variance);
    return [Math.max(-1, mean - halfWidth), Math.min(1, mean + halfWidth)];
  });
}

function highlightReviewWords(text: string, words: string[]): ReactNode {
  if (!words.length) return text;
  const escaped = words
    .map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .filter(Boolean);
  if (!escaped.length) return text;
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(regex);
  return parts.map((part, idx) =>
    idx % 2 === 1 ? (
      <strong key={`${part}-${idx}`} style={{ color: "var(--color-accent)" }}>
        {part}
      </strong>
    ) : (
      part
    ),
  );
}

export function IdentityCard({
  profile,
  axesMeta,
  onRestart,
  bayesState = null,
  onRefine,
  onImportNew,
  importStats = null,
  busy = false,
}: IdentityCardProps) {
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [verticalMode, setVerticalMode] = useState(false);

  const selectedCritic: CriticMatch | null =
    profile.critics.find((c) => c.slug === selectedSlug) ?? null;
  const axisLabels = Object.fromEntries(
    axesMeta.map((a) => [a.key, `${a.neg_label} / ${a.pos_label}`]),
  );

  const confidenceBands =
    profile.user.source === "coldstart" ? computeConfidenceBands(bayesState) : null;
  const canRefine =
    profile.user.source === "coldstart" &&
    Boolean(bayesState) &&
    (bayesState?.asked.length ?? 0) < 20 &&
    Boolean(onRefine);

  const reviewVoice = profile.review_voice;

  return (
    <section className={verticalMode ? "mx-auto max-w-md space-y-4" : "mx-auto max-w-6xl space-y-4"}>
      <div
        className="space-y-5 border p-5 sm:p-6"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <div
          className="flex flex-wrap items-start justify-between gap-4 border-b pb-4"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="max-w-2xl space-y-1.5">
            <h1
              className="text-2xl font-semibold tracking-tight sm:text-3xl"
              style={{ fontFamily: "var(--font-display)" }}
            >
              {profile.archetype.name}
            </h1>
            <p className="text-xs leading-relaxed sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
              {profile.archetype.description}
            </p>
            {importStats && (
              <p className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                Historial importado: <strong style={{ color: "var(--color-text)" }}>{importStats.matched}</strong>{" "}
                películas reconocidas
                {importStats.unmatched > 0 ? ` · ${importStats.unmatched} sin match` : ""}
              </p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setVerticalMode((v) => !v)}
              aria-pressed={verticalMode}
              className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors"
              style={{
                backgroundColor: verticalMode ? "var(--color-accent)" : "var(--color-surface-raised)",
                borderColor: verticalMode ? "var(--color-accent)" : "var(--color-border)",
                color: verticalMode ? "var(--color-accent-contrast)" : "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Smartphone className="h-3.5 w-3.5" />
              Formato vertical
            </button>

            {canRefine && onRefine && (
              <button
                type="button"
                disabled={busy}
                onClick={onRefine}
                className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-accent)",
                  borderColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Sliders className="h-3.5 w-3.5" />
                Seguir afinando ({bayesState?.asked.length ?? 0}/20)
              </button>
            )}

            {onImportNew && (
              <button
                type="button"
                disabled={busy}
                onClick={onImportNew}
                className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Upload className="h-3.5 w-3.5" />
                Importar Letterboxd
              </button>
            )}

            <button
              type="button"
              disabled={busy}
              onClick={onRestart}
              className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50"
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
        </div>

        <div className={verticalMode ? "space-y-5" : "grid gap-6 lg:grid-cols-[1.1fr_0.9fr]"}>
          <div className="space-y-3">
            <DivergingBarChart
              axesMeta={axesMeta}
              vector={profile.user.u}
              compareVector={selectedCritic?.u ?? null}
              compareLabel={selectedCritic?.name ?? null}
              confidenceBands={confidenceBands}
            />

            {confidenceBands && (
              <p className="text-[11px]" style={{ color: "var(--color-text-muted)" }}>
                Franja sombreada: confianza del 90% tras {bayesState?.asked.length ?? 0} duelos («abierto» indica ejes por definir).
              </p>
            )}
          </div>

          <div className="space-y-4">
            {profile.critics.length > 0 && (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <h2
                    className="inline-flex items-center gap-2 text-sm font-semibold"
                    style={{ fontFamily: "var(--font-display)" }}
                  >
                    <Users className="h-4 w-4" style={{ color: "var(--color-accent)" }} />
                    Críticos de referencia
                  </h2>
                  <span className="text-[11px]" style={{ color: "var(--color-text-muted)" }}>
                    Tocá uno para comparar
                  </span>
                </div>

                <div className={verticalMode ? "grid gap-2" : "grid gap-2 sm:grid-cols-2 lg:grid-cols-1"}>
                  {profile.critics.map((critic) => {
                    const active = critic.slug === selectedSlug;
                    const simPct = Math.round(critic.similarity * 100);
                    return (
                      <button
                        key={critic.slug}
                        type="button"
                        aria-pressed={active}
                        onClick={() => setSelectedSlug(active ? null : critic.slug)}
                        className="flex items-start justify-between gap-3 border p-2.5 text-left transition-colors"
                        style={{
                          borderRadius: "var(--radius-md)",
                          borderColor: active ? "var(--color-accent)" : "var(--color-border)",
                          backgroundColor: active ? "var(--color-surface-raised)" : "transparent",
                        }}
                      >
                        <div className="space-y-0.5">
                          <p className="text-xs font-semibold sm:text-sm" style={{ color: "var(--color-text)" }}>
                            {critic.name}
                          </p>
                          <p className="text-[11px]" style={{ color: "var(--color-text-muted)" }}>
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

            {reviewVoice && reviewVoice.words.length > 0 && (
              <div className="space-y-2.5 border-t pt-4" style={{ borderColor: "var(--color-border)" }}>
                <h2
                  className="inline-flex items-center gap-2 text-sm font-semibold"
                  style={{ fontFamily: "var(--font-display)" }}
                >
                  <MessageSquareQuote className="h-4 w-4" style={{ color: "var(--color-accent)" }} />
                  Tu voz en reseñas
                </h2>
                <div className="flex flex-wrap gap-1.5">
                  {reviewVoice.words.map((word) => (
                    <span
                      key={word}
                      className="border px-2 py-0.5 text-xs font-medium"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      {word}
                    </span>
                  ))}
                </div>
                {reviewVoice.quotes.length > 0 && (
                  <div className="space-y-2">
                    {reviewVoice.quotes.map((quote) => (
                      <blockquote
                        key={`${quote.tconst}-${quote.text.slice(0, 16)}`}
                        className="border p-2.5 text-xs leading-relaxed"
                        style={{
                          backgroundColor: "var(--color-background)",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text-muted)",
                          borderRadius: "var(--radius-md)",
                        }}
                      >
                        «{highlightReviewWords(quote.text, quote.words)}»
                      </blockquote>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
