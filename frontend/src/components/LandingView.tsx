"use client";

import { ArrowRight, Compass, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { AXES, type AxisMeta } from "@/lib/types";

interface LandingViewProps {
  axesMeta: AxisMeta[];
  hasSavedProfile: boolean;
  busy?: boolean;
  onStartColdStart: () => void;
  onOpenImport: () => void;
  onContinueExplore: () => void;
}

const PREVIEW_PRESETS: Array<{ label: string; vec: number[] }> = [
  {
    label: "Formalista de laberintos",
    vec: [0.82, 0.35, -0.25, 0.78, -0.35, -0.2, 0.15],
  },
  {
    label: "Observador del cotidiano",
    vec: [-0.78, -0.45, -0.62, 0.28, 0.42, -0.1, -0.75],
  },
  {
    label: "Épica de alto pulso",
    vec: [0.32, 0.68, 0.84, -0.45, 0.82, -0.35, 0.88],
  },
];

const FALLBACK_LABELS: Record<string, [string, string]> = {
  artifice: ["Naturalismo", "Artificio"],
  myth: ["Materialismo", "Mito"],
  traction: ["Deriva", "Tracción"],
  opacity: ["Claridad", "Opacidad"],
  catharsis: ["Lucidez", "Catarsis"],
  ludic: ["Solemnidad", "Lúdico"],
  epic: ["Íntima", "Épica"],
};

export function LandingView({
  axesMeta,
  hasSavedProfile,
  busy = false,
  onStartColdStart,
  onOpenImport,
  onContinueExplore,
}: LandingViewProps) {
  const [presetIdx, setPresetIdx] = useState(0);

  useEffect(() => {
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      return;
    }
    const timer = window.setInterval(() => {
      setPresetIdx((idx) => (idx + 1) % PREVIEW_PRESETS.length);
    }, 3400);
    return () => window.clearInterval(timer);
  }, []);

  const preset = PREVIEW_PRESETS[presetIdx];

  return (
    <section
      aria-label="Bienvenida"
      className="mx-auto flex min-h-[calc(100dvh-5.5rem)] max-w-6xl items-center lg:h-[calc(100dvh-5.5rem)] lg:max-h-[calc(100dvh-5.5rem)] lg:overflow-hidden"
    >
      <div className="grid w-full items-center gap-8 lg:grid-cols-[1.08fr_0.92fr] lg:gap-12">
        <div className="space-y-6">
          <div className="space-y-3">
            <h1
              className="text-3xl leading-[1.08] font-semibold tracking-tight sm:text-5xl"
              style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.03em" }}
            >
              Elegí películas por cómo se sienten, no por lo que está de moda.
            </h1>
            <p
              className="max-w-xl text-sm leading-relaxed sm:text-base"
              style={{ color: "var(--color-text-muted)" }}
            >
              Mapeamos tu gusto en siete ejes estéticos y te explicamos exactamente por qué aparece
              cada película, dónde verla y qué te puede sorprender.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={busy}
              onClick={onStartColdStart}
              className="inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold transition-opacity hover:opacity-90 disabled:cursor-wait disabled:opacity-60"
              style={{
                backgroundColor: "var(--color-accent)",
                color: "var(--color-accent-contrast)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Compass className="h-4 w-4" />
              {busy ? "Preparando duelos..." : "Test rápido de 30 segundos"}
              <ArrowRight className="h-4 w-4" />
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={onOpenImport}
              className="inline-flex items-center gap-2 border px-5 py-3 text-sm font-medium transition-colors hover:opacity-90 disabled:opacity-50"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Upload className="h-4 w-4" />
              Importar exportación de Letterboxd
            </button>
          </div>

          {hasSavedProfile && (
            <div>
              <button
                type="button"
                onClick={onContinueExplore}
                className="inline-flex items-center gap-1.5 text-xs font-semibold underline-offset-4 hover:underline"
                style={{ color: "var(--color-accent)" }}
              >
                Ya tenés un perfil guardado: seguir explorando
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
            Sin login ni base de datos personal: tu perfil vive solo en tu navegador.
          </p>
        </div>

        {/* Authored animated 7-axis preview */}
        <div
          className="space-y-4 border p-5 sm:p-6"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-lg)",
          }}
        >
          <div className="flex items-baseline justify-between gap-3 border-b pb-3" style={{ borderColor: "var(--color-border)" }}>
            <span
              className="text-lg font-semibold tracking-tight"
              style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
            >
              {preset.label}
            </span>
            <span className="text-[11px] tabular-nums" style={{ color: "var(--color-text-muted)" }}>
              7 ejes en vivo
            </span>
          </div>

          <ul className="space-y-2.5" aria-label="Vista previa animada de los 7 ejes">
            {AXES.map((key, idx) => {
              const meta = axesMeta.find((m) => m.key === key);
              const [fallbackNeg, fallbackPos] = FALLBACK_LABELS[key];
              const negLabel = meta?.neg_label ?? fallbackNeg;
              const posLabel = meta?.pos_label ?? fallbackPos;
              const val = preset.vec[idx] ?? 0;
              const pct = Math.abs(val) * 50;
              const isPos = val >= 0;

              return (
                <li key={key} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span
                      className="truncate"
                      style={{ color: val < -0.15 ? "var(--color-text)" : "var(--color-text-muted)" }}
                    >
                      {negLabel}
                    </span>
                    <span
                      className="truncate text-right"
                      style={{ color: val > 0.15 ? "var(--color-text)" : "var(--color-text-muted)" }}
                    >
                      {posLabel}
                    </span>
                  </div>
                  <div
                    className="relative h-2 w-full overflow-hidden border"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <div
                      className="absolute top-0 bottom-0 left-1/2 w-px -translate-x-1/2"
                      style={{ backgroundColor: "var(--color-text-muted)", opacity: 0.45 }}
                    />
                    <div
                      className="absolute top-0 bottom-0 transition-all duration-700 ease-out"
                      style={{
                        left: isPos ? "50%" : `${50 - pct}%`,
                        width: `${pct}%`,
                        backgroundColor: isPos
                          ? "var(--color-pole-positive)"
                          : "var(--color-pole-negative)",
                      }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </section>
  );
}
