"use client";

import { AlertTriangle, ArrowRight, Loader2, MessageSquare, Send, X } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiClientError, copilotChat, getRecommendations } from "@/lib/api";
import {
  computeSessionVector,
  type CopilotAppliedSession,
} from "@/lib/copilotSession";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmCard,
  type Filters,
  type Lanes,
  type RecommendationCard as RecommendationCardData,
  type UserVector,
  type Vec7,
} from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

export type { CopilotAppliedSession };

interface CopilotDrawerProps {
  open: boolean;
  modalOpen?: boolean;
  user: UserVector;
  baseFilters: Filters;
  axesMeta: AxisMeta[];
  onClose: () => void;
  onApplySession: (session: CopilotAppliedSession) => void;
  onSelectCard: (card: RecommendationCardData) => void;
}

const EXAMPLE_PROMPTS = [
  "Hoy estoy cansado, algo de menos de 110 minutos con ritmo ágil",
  "Algo como Drive pero más contemplativo",
  "Una película sobre un robo planeado, nada de terror",
  "Drama íntimo y lúcido de los últimos diez años",
];

export function CopilotDrawer({
  open,
  modalOpen = false,
  user,
  baseFilters,
  axesMeta,
  onClose,
  onApplySession,
  onSelectCard,
}: CopilotDrawerProps) {
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [delta, setDelta] = useState<Vec7>([0, 0, 0, 0, 0, 0, 0]);
  const [activeFilters, setActiveFilters] = useState<Filters>({});
  const [references, setReferences] = useState<FilmCard[]>([]);
  const [uSession, setUSession] = useState<Vec7>(user.u);
  const [lanes, setLanes] = useState<Lanes | null>(null);
  const [narrative, setNarrative] = useState<string>("");
  const [fallback, setFallback] = useState(false);
  const [hasResult, setHasResult] = useState(false);

  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  useEffect(() => {
    if (!open || modalOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, modalOpen, onClose]);

  if (!open) return null;

  const submitPrompt = async (promptText: string) => {
    const clean = promptText.trim();
    if (!clean || busy) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await copilotChat(user, clean, baseFilters);
      setDelta(resp.copilot.delta);
      setActiveFilters(resp.copilot.filters);
      setReferences(resp.references);
      setUSession(resp.u_session);
      setLanes(resp.lanes);
      setNarrative(resp.narrative);
      setFallback(resp.fallback);
      setHasResult(true);
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No pudimos consultar el copiloto. Intentá de nuevo.",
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
    setBusy(true);
    setErrorMsg(null);
    const nextU = computeSessionVector(user.u, nextDelta, nextRefs);
    const refIds = nextRefs.map((r) => r.tconst);
    const seen = Array.from(new Set([...user.seen, ...refIds]));
    const strongDelta = nextDelta.some((v) => Math.abs(v) >= 0.25);
    const sessionUser: UserVector = refIds.length > 0 && strongDelta
      ? {
          ...user,
          u: nextU,
          source: "coldstart",
          ratings: {},
          anchors_pool: refIds,
          seen,
        }
      : refIds.length > 0
        ? {
            ...user,
            u: nextU,
            ratings: Object.fromEntries(refIds.map((t) => [t, 5.0])),
            anchors_pool: refIds,
            seen,
          }
        : strongDelta
          ? {
              ...user,
              u: nextU,
              source: "coldstart",
              ratings: {},
              seen,
            }
          : {
              ...user,
              u: nextU,
              seen,
            };
    try {
      const updatedLanes = await getRecommendations(sessionUser, nextFilters, 10);
      setDelta(nextDelta);
      setActiveFilters(nextFilters);
      setReferences(nextRefs);
      setUSession(nextU);
      setLanes(updatedLanes);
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

  const removeReference = (tconst: string) => {
    const nextRefs = references.filter((r) => r.tconst !== tconst);
    void recomputeDeterministic(delta, activeFilters, nextRefs);
  };

  const zeroAxisShift = (idx: number) => {
    const nextDelta = [...delta] as Vec7;
    nextDelta[idx] = 0;
    void recomputeDeterministic(nextDelta, activeFilters, references);
  };

  const removeFilterChip = (updater: (prev: Filters) => Filters) => {
    const nextFilters = updater(activeFilters);
    void recomputeDeterministic(delta, nextFilters, references);
  };

  const previewCards = lanes
    ? [...lanes.optimal, ...lanes.off_radar, ...(lanes.new_releases ?? []), ...lanes.stretch].slice(0, 6)
    : [];

  const axisShiftChips = AXES.map((key, idx) => ({
    key,
    idx,
    val: delta[idx] ?? 0,
  })).filter((item) => Math.abs(item.val) >= 0.05);

  const hasAnyChip =
    references.length > 0 ||
    axisShiftChips.length > 0 ||
    Boolean(activeFilters.theme) ||
    Boolean(activeFilters.runtime_min) ||
    Boolean(activeFilters.runtime_max) ||
    Boolean(activeFilters.year_min) ||
    Boolean(activeFilters.year_max) ||
    Boolean(activeFilters.genres_include?.length) ||
    Boolean(activeFilters.genres_exclude?.length) ||
    Boolean(activeFilters.providers?.length) ||
    Boolean(activeFilters.languages?.length) ||
    Boolean(activeFilters.countries?.length) ||
    Boolean(activeFilters.directors?.length) ||
    Boolean(activeFilters.actors?.length);

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      style={{ backgroundColor: "rgba(0, 0, 0, 0.65)" }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="copilot-drawer-title"
        className="flex h-full w-full max-w-xl flex-col overflow-y-auto border-l p-5 sm:p-6"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          color: "var(--color-text)",
        }}
      >
        <div
          className="flex items-start justify-between gap-4 border-b pb-4"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="space-y-1">
            <h2
              id="copilot-drawer-title"
              className="inline-flex items-center gap-2 text-2xl font-semibold tracking-tight"
              style={{ fontFamily: "var(--font-display)" }}
            >
              <MessageSquare className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              Copiloto
            </h2>
            <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
              Traduce tu pedido a ejes y filtros reales del catálogo: nunca inventa títulos fuera de stock.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar Copiloto"
            className="border p-2 transition-colors hover:opacity-80"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form
          onSubmit={(event) => {
            event.preventDefault();
            void submitPrompt(message);
          }}
          className="mt-4 space-y-3"
        >
          <label className="block space-y-1.5 text-xs">
            <span className="font-medium" style={{ color: "var(--color-text-muted)" }}>
              ¿Qué tenés ganas de ver hoy?
            </span>
            <textarea
              rows={3}
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              placeholder="Ej: Hoy quiero algo corto, con ritmo ágil y menos solemne que mi perfil..."
              className="w-full border p-3 text-sm"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            />
          </label>

          <div className="flex flex-wrap gap-1.5">
            {EXAMPLE_PROMPTS.map((example) => (
              <button
                key={example}
                type="button"
                disabled={busy}
                onClick={() => {
                  setMessage(example);
                  void submitPrompt(example);
                }}
                className="border px-2.5 py-1 text-left text-[11px] transition-colors hover:opacity-85 disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {example}
              </button>
            ))}
          </div>

          <button
            type="submit"
            disabled={busy || !message.trim()}
            className="inline-flex w-full items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            {busy ? "Ajustando el motor..." : "Buscar en el catálogo"}
          </button>
        </form>

        {busy && (
          <div
            role="status"
            aria-live="polite"
            className="mt-4 flex items-center gap-2.5 border p-3 text-xs font-medium"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-accent)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <Loader2 className="h-4 w-4 shrink-0 animate-spin" style={{ color: "var(--color-accent)" }} />
            <span>El Copiloto está analizando tu pedido...</span>
          </div>
        )}

        {errorMsg && (
          <div
            role="alert"
            className="mt-4 border p-3 text-xs"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-accent)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {errorMsg}
          </div>
        )}

        {hasResult && (
          <div className="mt-5 space-y-5 border-t pt-5" style={{ borderColor: "var(--color-border)" }}>
            {fallback && (
              <div
                role="status"
                className="flex items-start gap-2 border p-3 text-xs"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-accent)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" style={{ color: "var(--color-accent)" }} />
                <div>
                  <p className="font-semibold" style={{ color: "var(--color-text)" }}>
                    Modo determinista de respaldo
                  </p>
                  <p style={{ color: "var(--color-text-muted)" }}>
                    El modelo de lenguaje no respondió a tiempo o no está configurado: calculamos los carriles con tu perfil y filtros vigentes.
                  </p>
                </div>
              </div>
            )}

            {/* Editable chips showing what the Copilot understood BEFORE showing results */}
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide" style={{ color: "var(--color-text-muted)" }}>
                  Qué entendió el copiloto (tocá para quitar)
                </h3>
              </div>

              {hasAnyChip ? (
                <div className="flex flex-wrap gap-1.5">
                  {references.map((ref) => (
                    <button
                      key={ref.tconst}
                      type="button"
                      disabled={busy}
                      onClick={() => removeReference(ref.tconst)}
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
                        onClick={() => zeroAxisShift(item.idx)}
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
                      onClick={() => removeFilterChip((prev) => ({ ...prev, theme: null }))}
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
                      onClick={() => removeFilterChip((prev) => ({ ...prev, runtime_max: null }))}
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
                      onClick={() => removeFilterChip((prev) => ({ ...prev, runtime_min: null }))}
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
                      onClick={() => removeFilterChip((prev) => ({ ...prev, year_min: null }))}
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
                      onClick={() => removeFilterChip((prev) => ({ ...prev, year_max: null }))}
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
                        removeFilterChip((prev) => ({
                          ...prev,
                          genres_include: (prev.genres_include ?? []).filter((g) => g !== genre),
                        }))
                      }
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      Con {genre}
                      <X className="h-3 w-3" />
                    </button>
                  ))}

                  {activeFilters.genres_exclude?.map((genre) => (
                    <button
                      key={`exc-${genre}`}
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        removeFilterChip((prev) => ({
                          ...prev,
                          genres_exclude: (prev.genres_exclude ?? []).filter((g) => g !== genre),
                        }))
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
                        removeFilterChip((prev) => ({
                          ...prev,
                          providers: (prev.providers ?? []).filter((p) => p !== prov),
                        }))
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

                  {activeFilters.languages?.map((lang) => (
                    <button
                      key={`lang-${lang}`}
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        removeFilterChip((prev) => ({
                          ...prev,
                          languages: (prev.languages ?? []).filter((l) => l !== lang),
                        }))
                      }
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      Idioma: {lang.toUpperCase()}
                      <X className="h-3 w-3" />
                    </button>
                  ))}

                  {activeFilters.countries?.map((country) => (
                    <button
                      key={`country-${country}`}
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        removeFilterChip((prev) => ({
                          ...prev,
                          countries: (prev.countries ?? []).filter((c) => c !== country),
                        }))
                      }
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      País: {country}
                      <X className="h-3 w-3" />
                    </button>
                  ))}

                  {activeFilters.directors?.map((dir) => (
                    <button
                      key={`dir-${dir}`}
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        removeFilterChip((prev) => ({
                          ...prev,
                          directors: (prev.directors ?? []).filter((d) => d !== dir),
                        }))
                      }
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      Dirección: {dir}
                      <X className="h-3 w-3" />
                    </button>
                  ))}

                  {activeFilters.actors?.map((actor) => (
                    <button
                      key={`actor-${actor}`}
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        removeFilterChip((prev) => ({
                          ...prev,
                          actors: (prev.actors ?? []).filter((a) => a !== actor),
                        }))
                      }
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      Actuación: {actor}
                      <X className="h-3 w-3" />
                    </button>
                  ))}
                </div>
              ) : (
                <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                  Sin filtros ni desvíos adicionales: usando tu perfil base.
                </p>
              )}
            </div>

            {narrative && (
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
                {narrative}
              </p>
            )}

            {lanes && previewCards.length > 0 && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-3">
                  {previewCards.map((card) => (
                    <button
                      key={card.film.tconst}
                      type="button"
                      onClick={() => onSelectCard(card)}
                      aria-label={`Ver ficha de ${card.film.title} (${card.film.year})`}
                      className="group space-y-1.5 border p-2.5 text-left transition-colors hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      <FilmPoster film={card.film} compact />
                      <p className="line-clamp-1 text-xs font-semibold group-hover:underline" style={{ color: "var(--color-text)" }}>
                        {card.film.title}
                      </p>
                      <div className="flex items-center justify-between gap-2 text-[11px] tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                        <span>{card.film.year} · IMDb {card.film.average_rating.toFixed(1)}</span>
                        <span className="font-medium" style={{ color: "var(--color-accent)" }}>Ver ficha</span>
                      </div>
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => {
                    onApplySession({
                      uSession,
                      delta,
                      filters: activeFilters,
                      references,
                      lanes,
                      narrative,
                      fallback,
                      prompt: message.trim() || undefined,
                    });
                    onClose();
                  }}
                  className="inline-flex w-full items-center justify-center gap-2 border px-4 py-2.5 text-xs font-semibold transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-accent)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <ArrowRight className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                  Ver en los carriles principales
                </button>
              </div>
            )}
          </div>
        )}
      </aside>
    </div>
  );
}
