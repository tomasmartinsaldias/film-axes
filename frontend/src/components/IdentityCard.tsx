"use client";

import { Bookmark, Heart, MessageSquareQuote, RotateCcw, Sliders, Smartphone, ThumbsDown, Trash2, Upload, Users } from "lucide-react";
import { useState, type ReactNode } from "react";
import type { FeedbackEntry, FilmFeedbackKind } from "@/lib/feedback";
import type { AccountMetrics, AxisMeta, BayesState, CriticMatch, FilmCard, ImportStatsSummary, ProfileView } from "@/lib/types";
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
  feedbackHistory?: FeedbackEntry[];
  onFeedbackFilm?: (
    film: Pick<FilmCard, "tconst" | "title" | "year" | "m">,
    kind: FilmFeedbackKind,
  ) => void;
  metrics?: AccountMetrics | null;
  wishlistFilms?: FilmCard[];
  onOpenFilm?: (film: FilmCard) => void;
  onRemoveWishlist?: (tconst: string) => void;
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
  feedbackHistory = [],
  onFeedbackFilm,
  metrics = null,
  wishlistFilms = [],
  onOpenFilm,
  onRemoveWishlist,
}: IdentityCardProps) {
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [verticalMode, setVerticalMode] = useState(false);
  const [feedbackFilter, setFeedbackFilter] = useState<"all" | "like" | "dislike" | "seen">("all");

  const filteredFeedback = feedbackHistory.filter((entry) =>
    feedbackFilter === "all" ? true : entry.status === feedbackFilter,
  );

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
                Seguir afinando ({bayesState?.asked.length ?? 0} duelos)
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

            {metrics && (
              <div className="space-y-2 border-t pt-4" style={{ borderColor: "var(--color-border)" }}>
                <h2
                  className="text-sm font-semibold"
                  style={{ fontFamily: "var(--font-display)" }}
                >
                  Tu actividad y métricas
                </h2>
                <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
                  {[
                    { label: "Me gustó", value: metrics.likedCount },
                    { label: "No me interesa", value: metrics.dislikedCount },
                    { label: "Vistas", value: metrics.seenCount },
                    { label: "Para ver luego", value: metrics.wishlistCount },
                    { label: "Duelos", value: metrics.duelsAnswered },
                    { label: "Copiloto", value: metrics.copilotQueries },
                  ].map((stat) => (
                    <div
                      key={stat.label}
                      className="border px-2.5 py-2"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <p className="text-base font-semibold tabular-nums" style={{ color: "var(--color-text)" }}>
                        {stat.value}
                      </p>
                      <p className="text-[10px]" style={{ color: "var(--color-text-muted)" }}>
                        {stat.label}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {wishlistFilms.length > 0 && (
              <div className="space-y-2 border-t pt-4" style={{ borderColor: "var(--color-border)" }}>
                <div className="flex items-center justify-between gap-2">
                  <h2
                    className="inline-flex items-center gap-1.5 text-sm font-semibold"
                    style={{ fontFamily: "var(--font-display)" }}
                  >
                    <Bookmark className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                    Para ver luego
                  </h2>
                  <span className="text-[11px] tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                    {wishlistFilms.length} guardadas
                  </span>
                </div>
                <ul className="max-h-40 space-y-1.5 overflow-y-auto pr-1">
                  {wishlistFilms.map((film) => (
                    <li
                      key={`wish-${film.tconst}`}
                      className="flex items-center justify-between gap-2 border px-2.5 py-1.5 text-xs"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      {onOpenFilm ? (
                        <button
                          type="button"
                          onClick={() => onOpenFilm(film)}
                          className="min-w-0 flex-1 truncate text-left hover:underline"
                          style={{ color: "var(--color-text)" }}
                        >
                          {film.title}{" "}
                          <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                            ({film.year})
                          </span>
                        </button>
                      ) : (
                        <span className="min-w-0 flex-1 truncate" style={{ color: "var(--color-text)" }}>
                          {film.title}{" "}
                          <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                            ({film.year})
                          </span>
                        </span>
                      )}
                      <div className="flex shrink-0 items-center gap-1">
                        {onFeedbackFilm && (
                          <button
                            type="button"
                            onClick={() => onFeedbackFilm(film, "like")}
                            aria-label={`Me gustó ${film.title}`}
                            className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium"
                            style={{
                              backgroundColor: "var(--color-surface)",
                              borderColor: "var(--color-border)",
                              color: "var(--color-text)",
                              borderRadius: "var(--radius-sm)",
                            }}
                          >
                            <Heart className="h-3 w-3" />
                            Me gustó
                          </button>
                        )}
                        {onRemoveWishlist && (
                          <button
                            type="button"
                            onClick={() => onRemoveWishlist(film.tconst)}
                            aria-label={`Quitar ${film.title} de Para ver luego`}
                            className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium"
                            style={{
                              backgroundColor: "var(--color-surface)",
                              borderColor: "var(--color-border)",
                              color: "var(--color-text-muted)",
                              borderRadius: "var(--radius-sm)",
                            }}
                          >
                            <Trash2 className="h-3 w-3" />
                            Quitar
                          </button>
                        )}
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {feedbackHistory.length > 0 && onFeedbackFilm && (
              <div className="space-y-2 border-t pt-4" style={{ borderColor: "var(--color-border)" }}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2
                    className="text-sm font-semibold"
                    style={{ fontFamily: "var(--font-display)" }}
                  >
                    Películas vistas y feedback
                  </h2>
                  <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filtrar historial">
                    {(
                      [
                        { id: "all", label: "Todas" },
                        { id: "like", label: "Me gustó" },
                        { id: "dislike", label: "No me interesa" },
                        { id: "seen", label: "Vistas" },
                      ] as const
                    ).map((opt) => {
                      const active = feedbackFilter === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setFeedbackFilter(opt.id)}
                          className="border px-2 py-0.5 text-[11px] font-medium transition-colors"
                          style={{
                            backgroundColor: active ? "var(--color-accent)" : "var(--color-surface)",
                            borderColor: active ? "var(--color-accent)" : "var(--color-border)",
                            color: active ? "var(--color-accent-contrast)" : "var(--color-text-muted)",
                            borderRadius: "var(--radius-sm)",
                          }}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
                {filteredFeedback.length === 0 ? (
                  <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                    No hay películas en esta categoría todavía.
                  </p>
                ) : (
                  <ul className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                    {filteredFeedback.map((entry) => {
                    const liked = entry.status === "like";
                    const disliked = entry.status === "dislike";
                    return (
                      <li
                        key={entry.tconst}
                        className="flex items-center justify-between gap-2 border px-2.5 py-1.5 text-xs"
                        style={{
                          backgroundColor: "var(--color-background)",
                          borderColor: "var(--color-border)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        <span className="min-w-0 truncate" style={{ color: "var(--color-text)" }}>
                          {entry.title}{" "}
                          <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                            ({entry.year})
                          </span>
                        </span>
                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            aria-label={`Me gustó ${entry.title}`}
                            aria-pressed={liked}
                            title={liked ? "Quitar «Me gustó»" : "Marcar que me gustó"}
                            onClick={() => onFeedbackFilm(entry, "like")}
                            className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium transition-colors"
                            style={{
                              backgroundColor: liked ? "var(--color-accent)" : "var(--color-surface)",
                              borderColor: liked ? "var(--color-accent)" : "var(--color-border)",
                              color: liked ? "var(--color-accent-contrast)" : "var(--color-text)",
                              borderRadius: "var(--radius-sm)",
                            }}
                          >
                            <Heart className="h-3 w-3" />
                            Me gustó
                          </button>
                          <button
                            type="button"
                            aria-label={`No me interesa ${entry.title}`}
                            aria-pressed={disliked}
                            title={disliked ? "Quitar «No me interesa»" : "Marcar que no me interesa"}
                            onClick={() => onFeedbackFilm(entry, "dislike")}
                            className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium transition-colors"
                            style={{
                              backgroundColor: disliked ? "var(--color-surface-raised)" : "var(--color-surface)",
                              borderColor: disliked ? "var(--color-accent)" : "var(--color-border)",
                              color: disliked ? "var(--color-text)" : "var(--color-text-muted)",
                              borderRadius: "var(--radius-sm)",
                            }}
                          >
                            <ThumbsDown className="h-3 w-3" />
                            No
                          </button>
                        </div>
                      </li>
                    );
                  })}
                  </ul>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
