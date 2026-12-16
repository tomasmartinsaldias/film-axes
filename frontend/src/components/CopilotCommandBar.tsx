"use client";

import { BarChart2, MessageSquare, RotateCcw, Send, X } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiClientError, copilotChat, getRecommendations } from "@/lib/api";
import {
  buildPresetPayload,
  buildSessionUser,
  computeSessionVector,
  HOME_COPILOT_PRESETS,
  type CopilotAppliedSession,
  type HomeCopilotPresetId,
} from "@/lib/copilotSession";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmCard,
  type Filters,
  type UserVector,
  type Vec7,
} from "@/lib/types";
import { DivergingBarChart } from "./DivergingBarChart";

interface CopilotCommandBarProps {
  user: UserVector;
  baseFilters: Filters;
  axesMeta: AxisMeta[];
  session: CopilotAppliedSession | null;
  onSessionChange: (session: CopilotAppliedSession | null) => void;
}

export function CopilotCommandBar({
  user,
  baseFilters,
  axesMeta,
  session,
  onSessionChange,
}: CopilotCommandBarProps) {
  const [query, setQuery] = useState(session?.prompt ?? "");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showAxisDiff, setShowAxisDiff] = useState(false);

  useEffect(() => {
    if (session?.prompt !== undefined) {
      setQuery(session.prompt);
    } else if (!session) {
      setShowAxisDiff(false);
    }
  }, [session]);

  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  const submitFreeText = async (text: string) => {
    const clean = text.trim();
    if (!clean || busy) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await copilotChat(user, clean, baseFilters);
      onSessionChange({
        uSession: resp.u_session,
        delta: resp.copilot.delta,
        filters: resp.copilot.filters,
        references: resp.references,
        lanes: resp.lanes,
        narrative: resp.narrative,
        fallback: resp.fallback,
        prompt: clean,
      });
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No pudimos consultar al Copiloto. Intentá de nuevo.",
      );
    } finally {
      setBusy(false);
    }
  };

  const applyPreset = async (presetId: HomeCopilotPresetId) => {
    if (busy) return;
    const payload = buildPresetPayload(presetId, baseFilters);
    const nextU = computeSessionVector(user.u, payload.delta, payload.references);
    const sessionUser = buildSessionUser(user, nextU, payload.references);
    setBusy(true);
    setErrorMsg(null);
    try {
      const lanes = await getRecommendations(sessionUser, payload.filters, 10);
      setQuery(payload.label);
      onSessionChange({
        uSession: nextU,
        delta: payload.delta,
        filters: payload.filters,
        references: payload.references,
        lanes,
        narrative: payload.narrative,
        fallback: false,
        prompt: payload.label,
      });
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No pudimos ajustar los carriles para ese modo.",
      );
    } finally {
      setBusy(false);
    }
  };

  const recomputeDeterministic = async (
    nextDelta: Vec7,
    nextFilters: Filters,
    nextRefs: FilmCard[],
  ) => {
    if (!session || busy) return;
    setBusy(true);
    setErrorMsg(null);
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
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No se pudieron recalcular los carriles con esos cambios.",
      );
    } finally {
      setBusy(false);
    }
  };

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

  return (
    <section
      aria-label="Copiloto en vivo"
      className="mx-auto w-full max-w-[1600px] px-4 pt-4 sm:px-8 lg:px-10"
    >
      <div
        className="space-y-3 border p-3.5 sm:p-4"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: session ? "var(--color-accent)" : "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void submitFreeText(query);
          }}
          className="flex flex-col gap-2 sm:flex-row sm:items-center"
        >
          <div className="relative flex flex-1 items-center">
            <MessageSquare
              className="pointer-events-none absolute left-3 h-4 w-4 shrink-0"
              style={{ color: "var(--color-accent)" }}
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Pedir al Copiloto"
              placeholder="¿Qué tenés ganas de ver hoy? Ej: «algo como Drive pero más contemplativo» o «un robo planeado»..."
              className="w-full border py-2.5 pr-9 pl-9 text-sm"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            />
            {query && (
              <button
                type="button"
                aria-label="Limpiar pedido del Copiloto"
                onClick={() => setQuery("")}
                className="absolute right-2.5 p-1 transition-opacity hover:opacity-80"
                style={{ color: "var(--color-text-muted)" }}
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <button
            type="submit"
            disabled={busy || !query.trim()}
            className="inline-flex shrink-0 items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <Send className="h-3.5 w-3.5" />
            {busy ? "Buscando..." : "Pedir al Copiloto"}
          </button>
        </form>

        {/* Zero-token quick mood shortcuts */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className="mr-1 text-[11px] font-medium"
            style={{ color: "var(--color-text-muted)" }}
          >
            Atajos rápidos:
          </span>
          {HOME_COPILOT_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              disabled={busy}
              onClick={() => void applyPreset(preset.id)}
              className="border px-2.5 py-1 text-xs font-medium transition-colors hover:opacity-90 disabled:opacity-50"
              style={{
                backgroundColor: "var(--color-surface-raised)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        {errorMsg && (
          <div
            role="alert"
            className="border p-2.5 text-xs"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-accent)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {errorMsg}
          </div>
        )}

        {session && (
          <div
            role="status"
            className="space-y-3 border-t pt-3"
            style={{ borderColor: "var(--color-border)" }}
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
                    setQuery("");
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

            {hasAnyChip && (
              <div className="space-y-1.5">
                <p
                  className="text-[11px] font-medium"
                  style={{ color: "var(--color-text-muted)" }}
                >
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
    </section>
  );
}
