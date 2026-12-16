"use client";

import { BarChart2, Film, MessageSquare, RotateCcw, Send, X } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiClientError, getRecommendations } from "@/lib/api";
import {
  buildSessionUser,
  computeSessionVector,
  type CopilotAppliedSession,
} from "@/lib/copilotSession";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmCard,
  type Filters,
  type RecommendationCard,
  type UserVector,
  type Vec7,
} from "@/lib/types";
import { DivergingBarChart } from "./DivergingBarChart";

interface CopilotCommandBarProps {
  user: UserVector;
  axesMeta: AxisMeta[];
  session: CopilotAppliedSession | null;
  onSessionChange: (session: CopilotAppliedSession | null) => void;
  onSelectCard: (card: RecommendationCard) => void;
  onClearQuery?: () => void;
  errorMsg?: string | null;
}

export function CopilotSessionPanel({
  user,
  axesMeta,
  session,
  onSessionChange,
  onSelectCard,
  onClearQuery,
  errorMsg = null,
}: CopilotCommandBarProps) {
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [showAxisDiff, setShowAxisDiff] = useState(false);

  useEffect(() => {
    if (!session) {
      setShowAxisDiff(false);
      setLocalError(null);
    }
  }, [session]);

  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  const recomputeDeterministic = async (
    nextDelta: Vec7,
    nextFilters: Filters,
    nextRefs: FilmCard[],
  ) => {
    if (!session || busy) return;
    setBusy(true);
    setLocalError(null);
    const nextU = computeSessionVector(user.u, nextDelta, nextRefs);
    const sessionUser = buildSessionUser(user, nextU, nextRefs);
    try {
      const updatedLanes = await getRecommendations(sessionUser, nextFilters, 10);
      onSessionChange({
        ...session,
        uSession: nextU,
        delta: nextDelta,
        filters: nextFilters,
        references: nextRefs,
        lanes: updatedLanes,
      });
    } catch (err) {
      setLocalError(
        err instanceof ApiClientError
          ? err.message
          : "No se pudieron recalcular los carriles con esos cambios.",
      );
    } finally {
      setBusy(false);
    }
  };

  const shownError = errorMsg || localError;
  if (!session && !shownError) return null;

  const activeFilters = session?.filters ?? {};
  const axisShiftChips = session
    ? AXES.map((key, idx) => ({
        key,
        idx,
        val: session.delta[idx] ?? 0,
      })).filter((item) => Math.abs(item.val) >= 0.05)
    : [];

  const hasAnyChip = Boolean(
    session &&
      (session.references.length > 0 ||
        axisShiftChips.length > 0 ||
        Boolean(activeFilters.theme) ||
        Boolean(activeFilters.runtime_min) ||
        Boolean(activeFilters.runtime_max) ||
        Boolean(activeFilters.year_min) ||
        Boolean(activeFilters.year_max) ||
        Boolean(activeFilters.genres_include?.length) ||
        Boolean(activeFilters.genres_exclude?.length) ||
        Boolean(activeFilters.providers?.length)),
  );

  const quickPickCards: RecommendationCard[] = session
    ? [
        ...session.lanes.optimal,
        ...(session.lanes.new_releases ?? []),
        ...session.lanes.off_radar,
        ...session.lanes.stretch,
      ]
        .filter((card, idx, arr) => arr.findIndex((c) => c.film.tconst === card.film.tconst) === idx)
        .slice(0, 5)
    : [];

  return (
    <div className="space-y-3">
      {shownError && (
        <div
          role="alert"
          className="border p-3 text-xs"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-accent)",
            color: "var(--color-text)",
            borderRadius: "var(--radius-md)",
          }}
        >
          {shownError}
        </div>
      )}

      {session && (
        <div
          role="status"
          aria-label="Sesión del Copiloto activa"
          className="space-y-3 border p-4"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-accent)",
            borderRadius: "var(--radius-lg)",
          }}
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="max-w-4xl space-y-1">
              <p
                className="text-[11px] font-semibold uppercase tracking-wide"
                style={{ color: "var(--color-accent)" }}
              >
                Sesión del Copiloto activa{" "}
                {session.fallback ? "(modo determinista)" : ""}
              </p>
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
                {session.narrative}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                aria-expanded={showAxisDiff}
                onClick={() => setShowAxisDiff((prev) => !prev)}
                className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
                style={{
                  backgroundColor: showAxisDiff
                    ? "var(--color-surface-raised)"
                    : "var(--color-background)",
                  borderColor: showAxisDiff ? "var(--color-accent)" : "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                <BarChart2 className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                Ver impacto en tus 7 ejes
              </button>

              <button
                type="button"
                onClick={() => {
                  onClearQuery?.();
                  onSessionChange(null);
                }}
                className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Volver a mi perfil habitual
              </button>
            </div>
          </div>

          {quickPickCards.length > 0 && (
            <div className="space-y-1.5">
              <p className="text-[11px] font-medium" style={{ color: "var(--color-text-muted)" }}>
                Recomendadas por el Copiloto (tocá para abrir ficha):
              </p>
              <div className="flex flex-wrap gap-1.5">
                {quickPickCards.map((card) => (
                  <button
                    key={card.film.tconst}
                    type="button"
                    onClick={() => onSelectCard(card)}
                    aria-label={`Abrir película recomendada: ${card.film.title} (${card.film.year})`}
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors hover:opacity-90"
                    style={{
                      backgroundColor: "var(--color-background)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <Film className="h-3 w-3 shrink-0" style={{ color: "var(--color-accent)" }} />
                    <span>{card.film.title}</span>
                    <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                      ({card.film.year})
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {hasAnyChip && (
            <div className="space-y-1.5">
              <p className="text-[11px] font-medium" style={{ color: "var(--color-text-muted)" }}>
                Qué entendió el Copiloto (tocá para quitar sin gastar consultas):
              </p>
              <div className="flex flex-wrap gap-1.5">
                {session.references.map((ref) => (
                  <button
                    key={ref.tconst}
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        activeFilters,
                        session.references.filter((r) => r.tconst !== ref.tconst),
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-accent)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Ref: {ref.title} ({ref.year})
                    <X className="h-3 w-3" />
                  </button>
                ))}

                {axisShiftChips.map((item) => {
                  const meta = metaMap[item.key];
                  const poleLabel = meta
                    ? item.val >= 0
                      ? meta.pos_label
                      : meta.neg_label
                    : item.key;
                  return (
                    <button
                      key={item.key}
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        const nextDelta = [...session.delta] as Vec7;
                        nextDelta[item.idx] = 0;
                        void recomputeDeterministic(
                          nextDelta,
                          activeFilters,
                          session.references,
                        );
                      }}
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      Más {poleLabel} (
                      <span className="tabular-nums">
                        {item.val >= 0 ? `+${item.val.toFixed(2)}` : item.val.toFixed(2)}
                      </span>
                      )
                      <X className="h-3 w-3" />
                    </button>
                  );
                })}

                {activeFilters.theme && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        { ...activeFilters, theme: null },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Tema: «{activeFilters.theme}»
                    <X className="h-3 w-3" />
                  </button>
                )}

                {activeFilters.runtime_max && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        { ...activeFilters, runtime_max: null },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs tabular-nums"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Hasta {activeFilters.runtime_max} min
                    <X className="h-3 w-3" />
                  </button>
                )}

                {activeFilters.runtime_min && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        { ...activeFilters, runtime_min: null },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs tabular-nums"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Desde {activeFilters.runtime_min} min
                    <X className="h-3 w-3" />
                  </button>
                )}

                {activeFilters.year_min && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        { ...activeFilters, year_min: null },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs tabular-nums"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Desde {activeFilters.year_min}
                    <X className="h-3 w-3" />
                  </button>
                )}

                {activeFilters.year_max && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        { ...activeFilters, year_max: null },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs tabular-nums"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Hasta {activeFilters.year_max}
                    <X className="h-3 w-3" />
                  </button>
                )}

                {activeFilters.genres_include?.map((genre) => (
                  <button
                    key={`inc-${genre}`}
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        {
                          ...activeFilters,
                          genres_include: (activeFilters.genres_include ?? []).filter(
                            (g) => g !== genre,
                          ),
                        },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Género: {genre}
                    <X className="h-3 w-3" />
                  </button>
                ))}

                {activeFilters.genres_exclude?.map((genre) => (
                  <button
                    key={`exc-${genre}`}
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        {
                          ...activeFilters,
                          genres_exclude: (activeFilters.genres_exclude ?? []).filter(
                            (g) => g !== genre,
                          ),
                        },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    Sin {genre}
                    <X className="h-3 w-3" />
                  </button>
                ))}

                {activeFilters.providers?.map((prov) => (
                  <button
                    key={`prov-${prov}`}
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void recomputeDeterministic(
                        session.delta,
                        {
                          ...activeFilters,
                          providers: (activeFilters.providers ?? []).filter((p) => p !== prov),
                        },
                        session.references,
                      )
                    }
                    className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    En {prov}
                    <X className="h-3 w-3" />
                  </button>
                ))}
              </div>
            </div>
          )}

          {showAxisDiff && axesMeta.length > 0 && (
            <div
              className="border p-3.5 sm:p-4"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <DivergingBarChart
                axesMeta={axesMeta}
                vector={user.u}
                compareVector={session.uSession}
                compareLabel="Sesión actual"
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

interface MobileCopilotPillProps {
  query: string;
  busy: boolean;
  active: boolean;
  onQueryChange: (value: string) => void;
  onSubmit: (prompt: string) => void;
  onClear: () => void;
}

export function MobileCopilotPill({
  query,
  busy,
  active,
  onQueryChange,
  onSubmit,
  onClear,
}: MobileCopilotPillProps) {
  return (
    <div className="px-4 pt-3 md:hidden">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (!query.trim() || busy) return;
          onSubmit(query);
        }}
        className="flex h-10 items-center gap-1.5 border px-3"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: active ? "var(--color-accent)" : "var(--color-border)",
          borderRadius: "var(--radius-md)",
        }}
      >
        <MessageSquare className="h-3.5 w-3.5 shrink-0" style={{ color: "var(--color-accent)" }} />
        <input
          type="text"
          value={query}
          onChange={(e) => onQueryChange(e.target.value)}
          aria-label="Pedir al Copiloto en mobile"
          placeholder="Pedile al Copiloto qué querés ver..."
          className="min-w-0 flex-1 bg-transparent text-xs outline-none"
          style={{ color: "var(--color-text)" }}
        />
        {(query || active) && (
          <button
            type="button"
            aria-label="Limpiar Copiloto mobile"
            onClick={onClear}
            className="p-0.5"
            style={{ color: "var(--color-text-muted)" }}
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
        <button
          type="submit"
          disabled={busy || !query.trim()}
          aria-label="Enviar al Copiloto mobile"
          className="inline-flex h-7 w-7 shrink-0 items-center justify-center disabled:opacity-40"
          style={{
            backgroundColor: "var(--color-accent)",
            color: "var(--color-accent-contrast)",
            borderRadius: "var(--radius-sm)",
          }}
        >
          <Send className="h-3 w-3" />
        </button>
      </form>
    </div>
  );
}
