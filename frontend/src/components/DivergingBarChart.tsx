"use client";

import type { AxisMeta, Vec7 } from "@/lib/types";

interface DivergingBarChartProps {
  axesMeta: AxisMeta[];
  vector: Vec7;
  compareVector?: Vec7 | null;
  compareLabel?: string | null;
  confidenceBands?: Array<[number, number]> | null;
}

function clampAxis(value: number): number {
  return Math.max(-1, Math.min(1, value));
}

function formatAxisScore(value: number): string {
  const fixed = clampAxis(value).toFixed(2);
  if (fixed === "-0.00" || fixed === "0.00") return "0.00";
  return value > 0 ? `+${fixed}` : fixed;
}

export function DivergingBarChart({
  axesMeta,
  vector,
  compareVector = null,
  compareLabel = null,
  confidenceBands = null,
}: DivergingBarChartProps) {
  return (
    <div className="space-y-4">
      {compareVector && compareLabel && (
        <div
          className="flex flex-wrap items-center justify-end gap-4 text-xs"
          style={{ color: "var(--color-text-muted)" }}
        >
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-4"
              style={{ backgroundColor: "var(--color-pole-positive)", borderRadius: "2px" }}
            />
            <span
              className="inline-block h-2.5 w-4"
              style={{ backgroundColor: "var(--color-pole-negative)", borderRadius: "2px" }}
            />
            Tu perfil
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rotate-45 border"
              style={{
                backgroundColor: "var(--color-text)",
                borderColor: "var(--color-background)",
              }}
            />
            {compareLabel}
          </span>
        </div>
      )}

      <ul className="space-y-3.5" aria-label="Perfil en 7 ejes">
        {axesMeta.map((axis, idx) => {
          const val = clampAxis(vector[idx] ?? 0);
          const pct = Math.abs(val) * 50;
          const isPositive = val >= 0;
          const compareVal = compareVector ? clampAxis(compareVector[idx] ?? 0) : null;
          const compareLeftPct = compareVal !== null ? ((compareVal + 1) / 2) * 100 : null;
          const band = confidenceBands?.[idx] ?? null;
          const bandLow = band ? clampAxis(band[0]) : null;
          const bandHigh = band ? clampAxis(band[1]) : null;
          const bandLeftPct = bandLow !== null ? ((bandLow + 1) / 2) * 100 : null;
          const bandWidthPct =
            bandLow !== null && bandHigh !== null ? Math.max(0, ((bandHigh - bandLow) / 2) * 100) : null;
          const crossesZero = bandLow !== null && bandHigh !== null && bandLow < 0 && bandHigh > 0;

          return (
            <li key={axis.key} className="space-y-1.5">
              <div className="flex items-baseline justify-between gap-3 text-xs sm:text-sm">
                <span
                  className="font-medium"
                  style={{
                    color: val < -0.15 ? "var(--color-text)" : "var(--color-text-muted)",
                  }}
                >
                  {axis.neg_label}
                </span>
                <span
                  className="inline-flex shrink-0 items-center gap-1.5 text-xs font-semibold tabular-nums"
                  style={{ color: "var(--color-text)" }}
                >
                  {formatAxisScore(val)}
                  {crossesZero && (
                    <span
                      className="border px-1.5 py-0 text-[10px] font-normal"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text-muted)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      abierto
                    </span>
                  )}
                </span>
                <span
                  className="text-right font-medium"
                  style={{
                    color: val > 0.15 ? "var(--color-text)" : "var(--color-text-muted)",
                  }}
                >
                  {axis.pos_label}
                </span>
              </div>

              <div
                className="relative h-3 w-full overflow-visible border"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {/* Optional 90% confidence band from BayesState.sigma */}
                {bandLeftPct !== null && bandWidthPct !== null && (
                  <div
                    data-testid={`confidence-band-${axis.key}`}
                    className="absolute top-0 bottom-0"
                    style={{
                      left: `${bandLeftPct}%`,
                      width: `${bandWidthPct}%`,
                      backgroundColor: "var(--color-text-muted)",
                      opacity: 0.22,
                    }}
                    aria-hidden="true"
                  />
                )}

                {/* Center 0 baseline */}
                <div
                  className="absolute top-0 bottom-0 left-1/2 w-px -translate-x-1/2"
                  style={{ backgroundColor: "var(--color-text-muted)", opacity: 0.55 }}
                  aria-hidden="true"
                />

                {/* Diverging bar from center 0 */}
                {pct > 0 && (
                  <div
                    className="absolute top-0.5 bottom-0.5 transition-all duration-500"
                    style={{
                      left: isPositive ? "50%" : `${50 - pct}%`,
                      width: `${pct}%`,
                      backgroundColor: isPositive
                        ? "var(--color-pole-positive)"
                        : "var(--color-pole-negative)",
                      borderRadius: "2px",
                    }}
                  />
                )}

                {/* Optional comparison overlay marker */}
                {compareLeftPct !== null && (
                  <div
                    data-testid={`compare-marker-${axis.key}`}
                    title={`${compareLabel ?? "Comparación"}: ${formatAxisScore(compareVal ?? 0)}`}
                    className="absolute top-1/2 z-10 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rotate-45 border"
                    style={{
                      left: `${compareLeftPct}%`,
                      backgroundColor: "var(--color-text)",
                      borderColor: "var(--color-background)",
                    }}
                  />
                )}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
