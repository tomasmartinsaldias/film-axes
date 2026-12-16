"use client";

import { Eye } from "lucide-react";
import { buildReasonBadges, isLesserKnown } from "@/lib/reasonBadges";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type RecommendationCard as RecommendationCardData,
  type ReleaseNote,
} from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

interface RecommendationCardProps {
  card: RecommendationCardData;
  axesMeta: AxisMeta[];
  onSelect: (card: RecommendationCardData) => void;
  laneKey?: string;
  onMarkSeen?: (tconst: string) => void;
}

const ROLE_LABELS: Record<string, string> = {
  director: "de dirección",
  writer: "de guion",
  cinematographer: "de fotografía",
  editor: "de montaje",
  composer: "de música",
};

export function formatReleaseNote(release: ReleaseNote): string {
  if (!release.via) {
    return `Estreno ${release.year}`;
  }
  const roleKey = release.role ?? "";
  if (roleKey === "director" && release.person) {
    return `Estreno ${release.year} · de ${release.person} (${release.via.title}, que viste)`;
  }
  const roleLabel = ROLE_LABELS[roleKey] ?? "del equipo";
  return `Estreno ${release.year} · mismo equipo ${roleLabel} que ${release.via.title}`;
}

export function RecommendationCard({
  card,
  axesMeta,
  onSelect,
  laneKey,
  onMarkSeen,
}: RecommendationCardProps) {
  const { film, explanation } = card;
  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  const topContributions = AXES.map((key, idx) => ({
    key,
    pct: explanation.contributions[key] ?? 0,
    filmVal: film.m[idx] ?? 0,
  }))
    .filter((item) => item.pct >= 1)
    .sort((a, b) => b.pct - a.pct)
    .slice(0, 2);

  const contrastLabels = explanation.contrasts.slice(0, 2).map((axisKey) => {
    const idx = AXES.indexOf(axisKey);
    const meta = metaMap[axisKey];
    if (!meta || idx < 0) return axisKey;
    return (film.m[idx] ?? 0) >= 0 ? meta.pos_label : meta.neg_label;
  });

  const lesserKnown = isLesserKnown(film, laneKey);
  const socialBadge = buildReasonBadges(card, laneKey).find((b) => b.kind === "social");

  return (
    <div
      className="group relative flex w-56 shrink-0 snap-start flex-col justify-between overflow-hidden border transition-colors sm:w-60"
      style={{
        backgroundColor: "var(--color-surface)",
        borderColor: "var(--color-border)",
        borderRadius: "var(--radius-lg)",
      }}
    >
      <button
        type="button"
        onClick={() => onSelect(card)}
        aria-label={`Ver explicación de ${film.title} (${film.year})`}
        className="flex flex-1 flex-col text-left transition-opacity hover:opacity-95"
      >
        {/* Blended visual poster header fading seamlessly into surface */}
        <div className="relative w-full overflow-hidden">
          <FilmPoster film={film} compact className="rounded-none border-0" />
          <div
            className="pointer-events-none absolute inset-x-0 bottom-0 h-24"
            style={{
              background:
                "linear-gradient(to top, var(--color-surface) 0%, color-mix(in srgb, var(--color-surface) 78%, transparent) 48%, transparent 100%)",
            }}
            aria-hidden="true"
          />
          <div className="absolute inset-x-2.5 bottom-1.5 flex items-end justify-between gap-2">
            <span
              className="border px-1.5 py-0.5 text-[11px] font-semibold tabular-nums"
              style={{
                backgroundColor: "color-mix(in srgb, var(--color-background) 85%, transparent)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              IMDb {film.average_rating.toFixed(1)}
            </span>
            {lesserKnown && (
              <span
                className="border px-1.5 py-0.5 text-[10px] font-semibold"
                style={{
                  backgroundColor: "color-mix(in srgb, var(--color-background) 85%, transparent)",
                  borderColor: "var(--color-accent)",
                  color: "var(--color-accent)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Quizás no la conozcas
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-1 flex-col justify-between gap-2.5 px-3 pt-1 pb-3">
          <div className="space-y-1">
            <h3
              className="line-clamp-2 text-base leading-snug font-semibold"
              style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
            >
              {film.title}
            </h3>
            <p className="text-xs tabular-nums" style={{ color: "var(--color-text-muted)" }}>
              {film.year}
              {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
              {film.genres.length > 0 ? ` · ${film.genres.slice(0, 2).join(", ")}` : ""}
            </p>
            {film.director_names[0] && (
              <p className="line-clamp-1 text-[11px]" style={{ color: "var(--color-text-muted)" }}>
                Dir. {film.director_names[0]}
              </p>
            )}
          </div>

          <div className="space-y-2 border-t pt-2 text-xs" style={{ borderColor: "var(--color-border)" }}>
            {topContributions.length > 0 ? (
              <ul className="space-y-1">
                {topContributions.map((item) => {
                  const meta = metaMap[item.key];
                  const label = meta
                    ? item.filmVal >= 0
                      ? meta.pos_label
                      : meta.neg_label
                    : item.key;
                  const barColor =
                    item.filmVal >= 0
                      ? "var(--color-pole-positive)"
                      : "var(--color-pole-negative)";
                  return (
                    <li key={item.key} className="space-y-0.5">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="truncate" style={{ color: "var(--color-text)" }}>
                          {label}
                        </span>
                        <span
                          className="shrink-0 font-semibold tabular-nums"
                          style={{ color: "var(--color-text)" }}
                        >
                          {Math.round(item.pct)}%
                        </span>
                      </div>
                      <div
                        className="h-1 w-full overflow-hidden"
                        style={{
                          backgroundColor: "var(--color-surface-raised)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        <div
                          className="h-full"
                          style={{
                            width: `${Math.min(100, Math.round(item.pct))}%`,
                            backgroundColor: barColor,
                          }}
                        />
                      </div>
                    </li>
                  );
                })}
              </ul>
            ) : (
              <p style={{ color: "var(--color-text-muted)" }}>A otras personas les gustó</p>
            )}

            {explanation.anchors.length > 0 && (
              <p className="line-clamp-2 leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                <span className="font-medium" style={{ color: "var(--color-text)" }}>
                  Porque te gustó{" "}
                </span>
                {explanation.anchors
                  .slice(0, 2)
                  .map((a) => a.title)
                  .join(", ")}
              </p>
            )}

            {explanation.release && (
              <p className="line-clamp-2 leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                {formatReleaseNote(explanation.release)}
              </p>
            )}
          </div>

          <div className="flex flex-wrap gap-1">
            {socialBadge && (
              <span
                className="border px-2 py-0.5 text-[10px]"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {socialBadge.label}
              </span>
            )}
            {explanation.consensus_deviation && (
              <span
                className="border px-2 py-0.5 text-[10px] font-medium"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-accent)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Desvío del consenso
              </span>
            )}
            {contrastLabels.length > 0 && (
              <span
                className="line-clamp-1 border px-2 py-0.5 text-[10px]"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Rompe en: {contrastLabels.join(" · ")}
              </span>
            )}
          </div>
        </div>
      </button>

      {onMarkSeen && (
        <div className="border-t px-3 py-2" style={{ borderColor: "var(--color-border)" }}>
          <button
            type="button"
            onClick={() => onMarkSeen(film.tconst)}
            className="inline-flex w-full items-center justify-center gap-1.5 py-1 text-[11px] font-medium transition-opacity hover:opacity-80"
            style={{ color: "var(--color-text-muted)" }}
          >
            <Eye className="h-3 w-3" />
            Ya la vi
          </button>
        </div>
      )}
    </div>
  );
}
