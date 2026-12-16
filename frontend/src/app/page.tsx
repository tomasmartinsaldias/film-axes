"use client";

import {
  AlertCircle,
  ArrowRight,
  Compass,
  Film,
  Filter,
  MessageSquare,
  Play,
  RefreshCw,
  Shuffle,
  SlidersHorizontal,
  Upload,
  User,
  X,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { BinaryDuelCard } from "@/components/BinaryDuelCard";
import { CopilotDrawer, type CopilotAppliedSession } from "@/components/CopilotDrawer";
import { FilmDetailModal } from "@/components/FilmDetailModal";
import { IdentityCard } from "@/components/IdentityCard";
import { MobileBottomNav } from "@/components/MobileBottomNav";
import { PilotPanel } from "@/components/PilotPanel";
import { RecommendationRail } from "@/components/RecommendationRail";
import { StreamingHero } from "@/components/StreamingHero";
import { SurpriseModal } from "@/components/SurpriseModal";
import { TrailerFeed } from "@/components/TrailerFeed";
import { ZipDropzone } from "@/components/ZipDropzone";
import {
  ApiClientError,
  coldStartStep,
  getAxesMeta,
  getFilterOptions,
  getRecommendations,
} from "@/lib/api";
import {
  loadColdStartSession,
  loadImportStats,
  loadLastBayesState,
  loadProfileView,
  loadUnmatchedWatchlist,
  saveColdStartSession,
  saveImportStats,
  saveLastBayesState,
  saveProfileView,
  saveUnmatchedWatchlist,
} from "@/lib/storage";
import type {
  AxisMeta,
  BayesState,
  DuelChoice,
  DuelPair,
  FilterOptions,
  Filters,
  ImportLetterboxdResponse,
  ImportStatsSummary,
  Lanes,
  ProfileView,
  RecommendationCard,
} from "@/lib/types";

type ViewMode = "landing" | "duel" | "import" | "profile";
type ProfileTab = "explore" | "feed" | "identity";

function hasActiveFilters(filters: Filters): boolean {
  return Boolean(
    filters.runtime_max ||
      filters.year_min ||
      (filters.genres_include && filters.genres_include.length > 0) ||
      (filters.genres_exclude && filters.genres_exclude.length > 0) ||
      (filters.providers && filters.providers.length > 0) ||
      (filters.theme && filters.theme.trim()),
  );
}

export default function HomePage() {
  const [axesMeta, setAxesMeta] = useState<AxisMeta[]>([]);
  const [filterOptions, setFilterOptions] = useState<FilterOptions>({ genres: [], providers: [] });
  const [mode, setMode] = useState<ViewMode>("landing");
  const [bayesState, setBayesState] = useState<BayesState | null>(null);
  const [lastBayesState, setLastBayesState] = useState<BayesState | null>(null);
  const [duelMax, setDuelMax] = useState<number>(10);
  const [duel, setDuel] = useState<DuelPair | null>(null);
  const [profile, setProfile] = useState<ProfileView | null>(null);
  const [importStats, setImportStats] = useState<ImportStatsSummary | null>(null);
  const [unmatchedWatchlist, setUnmatchedWatchlist] = useState<string[]>([]);

  const [filters, setFilters] = useState<Filters>({});
  const [themeDraft, setThemeDraft] = useState("");
  const [lanes, setLanes] = useState<Lanes | null>(null);
  const [railsBusy, setRailsBusy] = useState(false);
  const [railsError, setRailsError] = useState<string | null>(null);
  const [selectedCard, setSelectedCard] = useState<RecommendationCard | null>(null);
  const [copilotOpen, setCopilotOpen] = useState(false);
  const [surpriseOpen, setSurpriseOpen] = useState(false);
  const [copilotSession, setCopilotSession] = useState<CopilotAppliedSession | null>(null);
  const [pilotEnabled, setPilotEnabled] = useState(false);
  const [profileTab, setProfileTab] = useState<ProfileTab>("explore");

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadMeta = useCallback(async () => {
    try {
      setErrorMsg(null);
      const axes = await getAxesMeta();
      setAxesMeta(axes);
    } catch (err) {
      const detail =
        err instanceof ApiClientError
          ? err.message
          : "No pudimos conectar con el backend. Levantá `uvicorn backend.app:app --reload` en la raíz del repo.";
      setErrorMsg(detail);
    }
    try {
      const opts = await getFilterOptions();
      setFilterOptions(opts);
    } catch {
      // Optional metadata; manual filter inputs remain usable without preloaded options
    }
  }, []);

  useEffect(() => {
    void loadMeta();
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      setPilotEnabled(params.get("pilot") === "1");
    }
    const savedProfile = loadProfileView();
    if (savedProfile) {
      setProfile(savedProfile);
      setLastBayesState(loadLastBayesState());
      setImportStats(loadImportStats());
      setUnmatchedWatchlist(loadUnmatchedWatchlist());
      setMode("profile");
      return;
    }
    const savedColdStart = loadColdStartSession();
    if (savedColdStart?.duel) {
      setBayesState(savedColdStart.state);
      setDuel(savedColdStart.duel);
      setDuelMax(savedColdStart.duel.total || 10);
      setMode("duel");
    }
  }, [loadMeta]);

  useEffect(() => {
    if (mode !== "profile" || !profile) return;
    let cancelled = false;
    setRailsBusy(true);
    setRailsError(null);
    const activeFilters = hasActiveFilters(filters) ? filters : null;
    getRecommendations(profile.user, activeFilters, 10)
      .then((res) => {
        if (!cancelled) setLanes(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setRailsError(
            err instanceof ApiClientError
              ? err.message
              : "No se pudieron cargar las recomendaciones.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setRailsBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [mode, profile, filters]);

  const startColdStart = async () => {
    setBusy(true);
    setErrorMsg(null);
    setDuelMax(10);
    try {
      const resp = await coldStartStep(null, null, 10);
      setBayesState(resp.state);
      setDuel(resp.duel);
      setProfile(resp.result);
      if (resp.result) {
        saveProfileView(resp.result);
        saveLastBayesState(resp.state);
        setLastBayesState(resp.state);
        saveColdStartSession(null);
        saveImportStats(null);
        saveUnmatchedWatchlist(null);
        setImportStats(null);
        setUnmatchedWatchlist([]);
        setMode("profile");
      } else {
        saveProfileView(null);
        saveLastBayesState(null);
        setLastBayesState(null);
        saveColdStartSession({ state: resp.state, duel: resp.duel });
        setMode("duel");
      }
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No se pudo iniciar el test. Verificá que el backend esté corriendo.",
      );
    } finally {
      setBusy(false);
    }
  };

  const continueRefining = async () => {
    const baseState = lastBayesState ?? bayesState;
    if (!baseState) return;
    setBusy(true);
    setErrorMsg(null);
    setDuelMax(20);
    try {
      const resp = await coldStartStep(baseState, null, 20);
      if (resp.duel) {
        setBayesState(resp.state);
        setDuel(resp.duel);
        saveColdStartSession({ state: resp.state, duel: resp.duel });
        setMode("duel");
      } else if (resp.result) {
        setProfile(resp.result);
        setLastBayesState(resp.state);
        saveProfileView(resp.result);
        saveLastBayesState(resp.state);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError ? err.message : "No se pudieron cargar más duelos.",
      );
    } finally {
      setBusy(false);
    }
  };

  const handleAnswer = async (choice: DuelChoice, seen: string[]) => {
    if (!bayesState || !duel) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await coldStartStep(
        bayesState,
        { pair_id: duel.pair_id, choice, seen },
        duelMax,
      );
      setBayesState(resp.state);
      setDuel(resp.duel);
      if (resp.result) {
        setProfile(resp.result);
        setLastBayesState(resp.state);
        saveProfileView(resp.result);
        saveLastBayesState(resp.state);
        saveColdStartSession(null);
        saveImportStats(null);
        saveUnmatchedWatchlist(null);
        setImportStats(null);
        setUnmatchedWatchlist([]);
        setMode("profile");
      } else {
        saveColdStartSession({ state: resp.state, duel: resp.duel });
      }
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "Falló el envío de la respuesta. Intentá de nuevo.",
      );
    } finally {
      setBusy(false);
    }
  };

  const handleImportSuccess = (response: ImportLetterboxdResponse) => {
    const stats: ImportStatsSummary = {
      matched: response.matched,
      unmatched: response.unmatched,
      unmatched_sample: response.unmatched_sample,
    };
    setProfile(response.result);
    setImportStats(stats);
    setUnmatchedWatchlist(response.unmatched_watchlist);
    setLastBayesState(null);
    setBayesState(null);
    setDuel(null);
    setLanes(null);
    setCopilotSession(null);
    saveProfileView(response.result);
    saveImportStats(stats);
    saveUnmatchedWatchlist(response.unmatched_watchlist);
    saveLastBayesState(null);
    saveColdStartSession(null);
    setMode("profile");
  };

  const handleRestart = () => {
    saveProfileView(null);
    saveColdStartSession(null);
    saveLastBayesState(null);
    saveImportStats(null);
    saveUnmatchedWatchlist(null);
    setProfile(null);
    setBayesState(null);
    setLastBayesState(null);
    setDuel(null);
    setLanes(null);
    setCopilotSession(null);
    setImportStats(null);
    setUnmatchedWatchlist([]);
    setMode("landing");
    void startColdStart();
  };

  const handleMarkSeen = (tconst: string) => {
    if (!profile) return;
    if (profile.user.seen.includes(tconst)) return;
    const updatedProfile: ProfileView = {
      ...profile,
      user: {
        ...profile.user,
        seen: [...profile.user.seen, tconst],
      },
    };
    setProfile(updatedProfile);
    saveProfileView(updatedProfile);
  };

  const handleLikeFilm = (tconst: string) => {
    if (!profile) return;
    const hasWatchlist = profile.user.watchlist.some((w) => w.tconst === tconst);
    const hasAnchor = profile.user.anchors_pool.includes(tconst);
    if (hasWatchlist && hasAnchor) return;
    const today = new Date().toISOString().slice(0, 10);
    const updatedProfile: ProfileView = {
      ...profile,
      user: {
        ...profile.user,
        anchors_pool: hasAnchor ? profile.user.anchors_pool : [...profile.user.anchors_pool, tconst],
        watchlist: hasWatchlist
          ? profile.user.watchlist
          : [...profile.user.watchlist, { tconst, added: today }],
      },
    };
    setProfile(updatedProfile);
    saveProfileView(updatedProfile);
  };

  const resetFilters = () => {
    setFilters({});
    setThemeDraft("");
    setCopilotSession(null);
  };

  const displayedLanes = copilotSession ? copilotSession.lanes : lanes;
  const displayedVector = copilotSession ? copilotSession.uSession : profile?.user.u;
  const heroCard =
    displayedLanes?.optimal[0] ??
    displayedLanes?.new_releases?.[0] ??
    displayedLanes?.off_radar[0] ??
    null;

  return (
    <div className="space-y-8">
      {errorMsg && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 border p-4 text-sm"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-md)",
            color: "var(--color-text)",
          }}
        >
          <span className="inline-flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" style={{ color: "var(--color-accent)" }} />
            {errorMsg}
          </span>
          <button
            type="button"
            onClick={() => void loadMeta()}
            className="inline-flex items-center gap-1.5 border px-3 py-1 text-xs font-medium"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Reintentar
          </button>
        </div>
      )}

      {mode === "duel" && duel && (
        <BinaryDuelCard
          duel={duel}
          busy={busy}
          onAnswer={handleAnswer}
          axesMeta={axesMeta}
          onGoHome={() => setMode("landing")}
          onOpenImport={() => setMode("import")}
        />
      )}

      {mode === "import" && (
        <ZipDropzone
          onSuccess={handleImportSuccess}
          onStartColdStart={() => void startColdStart()}
          onBack={() => setMode(profile ? "profile" : "landing")}
        />
      )}

      {mode === "profile" && profile && axesMeta.length > 0 && (
        <div className="mx-auto max-w-6xl space-y-6 pb-20 md:pb-0">
          {/* Compact streaming navigation + archetype banner */}
          <div
            className="flex flex-wrap items-center justify-between gap-4 border p-4 sm:px-6"
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-lg)",
            }}
          >
            <div className="space-y-0.5">
              <p
                className="text-lg font-semibold tracking-tight sm:text-xl"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
              >
                {profile.archetype.name}
              </p>
              <p className="line-clamp-1 text-xs" style={{ color: "var(--color-text-muted)" }}>
                {profile.archetype.description}
              </p>
            </div>

            <div className="hidden flex-wrap items-center gap-2 md:flex">
              <div
                role="tablist"
                aria-label="Vistas del recomendador"
                className="inline-flex border p-0.5"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={profileTab === "explore"}
                  onClick={() => setProfileTab("explore")}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-colors"
                  style={{
                    borderRadius: "var(--radius-sm)",
                    backgroundColor:
                      profileTab === "explore" ? "var(--color-accent)" : "transparent",
                    color:
                      profileTab === "explore"
                        ? "var(--color-accent-contrast)"
                        : "var(--color-text-muted)",
                  }}
                >
                  <Film className="h-3.5 w-3.5" />
                  Explorar
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={profileTab === "feed"}
                  onClick={() => setProfileTab("feed")}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-colors"
                  style={{
                    borderRadius: "var(--radius-sm)",
                    backgroundColor:
                      profileTab === "feed" ? "var(--color-accent)" : "transparent",
                    color:
                      profileTab === "feed"
                        ? "var(--color-accent-contrast)"
                        : "var(--color-text-muted)",
                  }}
                >
                  <Play className="h-3.5 w-3.5" />
                  Feed de Tráilers
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={profileTab === "identity"}
                  onClick={() => setProfileTab("identity")}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-colors"
                  style={{
                    borderRadius: "var(--radius-sm)",
                    backgroundColor:
                      profileTab === "identity" ? "var(--color-accent)" : "transparent",
                    color:
                      profileTab === "identity"
                        ? "var(--color-accent-contrast)"
                        : "var(--color-text-muted)",
                  }}
                >
                  <User className="h-3.5 w-3.5" />
                  Tu Perfil
                </button>
              </div>

              <button
                type="button"
                onClick={() => setCopilotOpen(true)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <MessageSquare className="h-3.5 w-3.5" />
                Copiloto
              </button>

              <button
                type="button"
                onClick={() => setSurpriseOpen(true)}
                className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-semibold transition-colors hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Shuffle className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                Sorprendeme
              </button>
            </div>
          </div>

          {profileTab === "identity" && (
            <IdentityCard
              profile={profile}
              axesMeta={axesMeta}
              bayesState={lastBayesState}
              importStats={importStats}
              busy={busy}
              onRestart={handleRestart}
              onRefine={() => void continueRefining()}
              onImportNew={() => setMode("import")}
            />
          )}

          {profileTab === "feed" && (
            displayedLanes ? (
              <TrailerFeed
                lanes={displayedLanes}
                axesMeta={axesMeta}
                onLikeFilm={handleLikeFilm}
                onDismissFilm={handleMarkSeen}
                onMarkSeen={handleMarkSeen}
                onOpenDetail={setSelectedCard}
              />
            ) : (
              <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                Cargando tráilers recomendados...
              </p>
            )
          )}

          {profileTab === "explore" && (
            <section className="space-y-8" aria-label="Recomendaciones">
              {heroCard && (
                <StreamingHero
                  card={heroCard}
                  axesMeta={axesMeta}
                  onOpenDetail={setSelectedCard}
                  onOpenTrailerFeed={() => setProfileTab("feed")}
                  onMarkSeen={handleMarkSeen}
                />
              )}

              {copilotSession && (
                <div
                  role="status"
                  className="flex flex-wrap items-start justify-between gap-3 border p-4 text-sm"
                  style={{
                    backgroundColor: "var(--color-surface)",
                    borderColor: "var(--color-accent)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <div className="max-w-3xl space-y-1">
                    <p className="text-xs font-semibold uppercase tracking-wide" style={{ color: "var(--color-accent)" }}>
                      Sesión del Copiloto activa {copilotSession.fallback ? "(modo determinista)" : ""}
                    </p>
                    <p className="text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
                      {copilotSession.narrative}
                    </p>
                    {copilotSession.references.length > 0 && (
                      <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                        Referencias tomadas como base:{" "}
                        {copilotSession.references.map((r) => `${r.title} (${r.year})`).join(", ")}
                      </p>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => setCopilotSession(null)}
                    className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <X className="h-3.5 w-3.5" />
                    Volver a mi perfil habitual
                  </button>
                </div>
              )}

              <div
                className="space-y-3 border p-4"
                style={{
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                  borderRadius: "var(--radius-lg)",
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span
                    className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wide"
                    style={{ color: "var(--color-text-muted)" }}
                  >
                    <Filter className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                    Filtrar carriles
                  </span>
                  {hasActiveFilters(filters) && (
                    <button
                      type="button"
                      onClick={resetFilters}
                      className="inline-flex items-center gap-1 text-xs font-medium hover:underline"
                      style={{ color: "var(--color-accent)" }}
                    >
                      <X className="h-3.5 w-3.5" />
                      Limpiar filtros
                    </button>
                  )}
                </div>

                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  <label className="space-y-1 text-xs">
                    <span style={{ color: "var(--color-text-muted)" }}>Tema o trama</span>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={themeDraft}
                        onChange={(e) => setThemeDraft(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            setFilters((prev) => ({
                              ...prev,
                              theme: themeDraft.trim() || null,
                            }));
                          }
                        }}
                        placeholder="Ej. robo, soledad..."
                        className="w-full border px-2.5 py-1.5 text-xs"
                        style={{
                          backgroundColor: "var(--color-background)",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      />
                      <button
                        type="button"
                        onClick={() =>
                          setFilters((prev) => ({ ...prev, theme: themeDraft.trim() || null }))
                        }
                        className="shrink-0 border px-2.5 py-1.5 text-xs font-medium"
                        style={{
                          backgroundColor: "var(--color-surface-raised)",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        Buscar
                      </button>
                    </div>
                  </label>

                  <label className="space-y-1 text-xs">
                    <span style={{ color: "var(--color-text-muted)" }}>Género</span>
                    <select
                      aria-label="Filtrar por género"
                      value={filters.genres_include?.[0] ?? ""}
                      onChange={(e) => {
                        const val = e.target.value;
                        setFilters((prev) => ({ ...prev, genres_include: val ? [val] : [] }));
                      }}
                      className="w-full border px-2.5 py-1.5 text-xs"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <option value="">Todos los géneros</option>
                      {filterOptions.genres.map((g) => (
                        <option key={g} value={g}>
                          {g}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-xs">
                    <span style={{ color: "var(--color-text-muted)" }}>Plataforma</span>
                    <select
                      aria-label="Filtrar por plataforma"
                      value={filters.providers?.[0] ?? ""}
                      onChange={(e) => {
                        const val = e.target.value;
                        setFilters((prev) => ({ ...prev, providers: val ? [val] : [] }));
                      }}
                      className="w-full border px-2.5 py-1.5 text-xs"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <option value="">Todas las plataformas</option>
                      {filterOptions.providers.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-xs">
                    <span style={{ color: "var(--color-text-muted)" }}>Duración máxima</span>
                    <select
                      aria-label="Duración máxima"
                      value={filters.runtime_max ? String(filters.runtime_max) : ""}
                      onChange={(e) => {
                        const val = e.target.value;
                        setFilters((prev) => ({
                          ...prev,
                          runtime_max: val ? Number(val) : null,
                        }));
                      }}
                      className="w-full border px-2.5 py-1.5 text-xs tabular-nums"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <option value="">Cualquier duración</option>
                      <option value="100">Hasta 100 min</option>
                      <option value="120">Hasta 120 min</option>
                      <option value="150">Hasta 150 min</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-xs">
                    <span style={{ color: "var(--color-text-muted)" }}>Desde el año</span>
                    <select
                      aria-label="Año mínimo"
                      value={filters.year_min ? String(filters.year_min) : ""}
                      onChange={(e) => {
                        const val = e.target.value;
                        setFilters((prev) => ({
                          ...prev,
                          year_min: val ? Number(val) : null,
                        }));
                      }}
                      className="w-full border px-2.5 py-1.5 text-xs tabular-nums"
                      style={{
                        backgroundColor: "var(--color-background)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <option value="">Cualquier época</option>
                      <option value="2020">2020 en adelante</option>
                      <option value="2010">2010 en adelante</option>
                      <option value="2000">2000 en adelante</option>
                      <option value="1990">1990 en adelante</option>
                    </select>
                  </label>
                </div>
              </div>

              {railsBusy && !lanes && (
                <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                  Calculando tus carriles...
                </p>
              )}

              {railsError && (
                <div
                  className="border p-4 text-sm"
                  style={{
                    backgroundColor: "var(--color-surface)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text-muted)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  {railsError}
                </div>
              )}

              {displayedLanes && (
                <div className="space-y-10">
                  <RecommendationRail
                    title="En tu Zona Óptima"
                    subtitle="Máxima afinidad directa con tu perfil, calibrada al nivel de exposición de lo que solés ver."
                    items={displayedLanes.optimal}
                    axesMeta={axesMeta}
                    onSelectCard={setSelectedCard}
                    laneKey="optimal"
                    onMarkSeen={handleMarkSeen}
                    emptyMessage="Ninguna película de tu zona óptima cumple todos los filtros activos."
                  />

                  {(displayedLanes.new_releases?.length ?? 0) > 0 && (
                    <RecommendationRail
                      title="Estrenos para vos"
                      subtitle="Películas de 2023 en adelante combinando familiaridad con tu equipo favorito y perfil."
                      items={displayedLanes.new_releases ?? []}
                      axesMeta={axesMeta}
                      onSelectCard={setSelectedCard}
                      laneKey="new_releases"
                      onMarkSeen={handleMarkSeen}
                    />
                  )}

                  <RecommendationRail
                    title="Fuera de tu Radar"
                    subtitle="Obras menos masivas que tu mediana habitual, en décadas y géneros que exploraste menos."
                    items={displayedLanes.off_radar}
                    axesMeta={axesMeta}
                    onSelectCard={setSelectedCard}
                    laneKey="off_radar"
                    onMarkSeen={handleMarkSeen}
                    emptyMessage="No quedaron joyas ocultas bajo los filtros actuales."
                  />

                  <RecommendationRail
                    title="Un Paso Afuera"
                    subtitle="Comparten dos rasgos fuertes con vos y contradicen al menos uno a propósito, sin bajar la vara."
                    items={displayedLanes.stretch}
                    axesMeta={axesMeta}
                    onSelectCard={setSelectedCard}
                    laneKey="stretch"
                    onMarkSeen={handleMarkSeen}
                    emptyMessage="Ninguna película cumple la regla de contraste con tus filtros o con un perfil casi neutro: no rellenamos este carril con más de lo mismo."
                  />

                  {(displayedLanes.watchlist.length > 0 || unmatchedWatchlist.length > 0) && (
                    <RecommendationRail
                      title="Tu Watchlist Ordenada"
                      subtitle="Tus pendientes priorizados por afinidad y por lo que agregaste más recientemente."
                      items={displayedLanes.watchlist}
                      axesMeta={axesMeta}
                      onSelectCard={setSelectedCard}
                      laneKey="watchlist"
                      onMarkSeen={handleMarkSeen}
                      unmatchedTitles={unmatchedWatchlist}
                    />
                  )}
                </div>
              )}
            </section>
          )}

          {pilotEnabled && <PilotPanel profile={profile} lanes={displayedLanes} />}

          <MobileBottomNav
            variant="app"
            activeTab={profileTab}
            onSelectTab={setProfileTab}
            onOpenCopilot={() => setCopilotOpen(true)}
            onOpenSurprise={() => setSurpriseOpen(true)}
          />
        </div>
      )}

      {mode === "profile" && profile && axesMeta.length === 0 && !errorMsg && (
        <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
          Cargando etiquetas de los ejes...
        </p>
      )}

      {mode === "landing" && (
        <div className="space-y-10">
          <section className="max-w-3xl space-y-5">
            <h1
              className="text-4xl leading-tight font-semibold tracking-tight sm:text-5xl"
              style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.025em" }}
            >
              Elegí películas por tu sensibilidad, no por lo que está de moda.
            </h1>
            <p className="text-base leading-relaxed sm:text-lg" style={{ color: "var(--color-text-muted)" }}>
              En lugar de encerrarte en géneros planos o rankings de popularidad, ubicamos tu gusto
              en siete ejes estéticos y narrativos y te explicamos exactamente por qué aparece cada
              título.
            </p>

            <div className="flex flex-wrap gap-3 pt-2">
              <button
                type="button"
                disabled={busy}
                onClick={() => void startColdStart()}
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
                onClick={() => setMode("import")}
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
          </section>

          <section className="grid gap-4 md:grid-cols-3">
            <article
              className="space-y-2 border p-5"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-lg)",
              }}
            >
              <SlidersHorizontal className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                7 ejes interpretables
              </h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                Artificio, mito, tracción, opacidad, catarsis, tono lúdico y escala. Ningún polo es
                mejor que otro: miden tu forma de mirar cine.
              </p>
            </article>

            <article
              className="space-y-2 border p-5"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-lg)",
              }}
            >
              <Compass className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                Tres carriles de descubrimiento
              </h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                Zona óptima, fuera de tu radar para rescatar joyas ocultas y un paso afuera para
                abrir tu mapa sin perder afinidad.
              </p>
            </article>

            <article
              className="space-y-2 border p-5"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-lg)",
              }}
            >
              <Upload className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                Privacidad sin login
              </h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                Tu perfil vive en tu navegador. Si importás Letterboxd, el zip se procesa en
                memoria y se descarta en el acto.
              </p>
            </article>
          </section>
        </div>
      )}

      {selectedCard && profile && displayedVector && (
        <FilmDetailModal
          card={selectedCard}
          userVector={displayedVector}
          axesMeta={axesMeta}
          onClose={() => setSelectedCard(null)}
          onMarkSeen={handleMarkSeen}
        />
      )}

      {profile && (
        <>
          <CopilotDrawer
            open={copilotOpen}
            user={profile.user}
            baseFilters={filters}
            axesMeta={axesMeta}
            onClose={() => setCopilotOpen(false)}
            onApplySession={(session) => setCopilotSession(session)}
            onSelectCard={(card) => setSelectedCard(card)}
          />

          <SurpriseModal
            open={surpriseOpen}
            user={profile.user}
            filters={filters}
            axesMeta={axesMeta}
            onClose={() => setSurpriseOpen(false)}
            onMarkSeen={handleMarkSeen}
            onOpenDetail={(card) => setSelectedCard(card)}
          />
        </>
      )}
    </div>
  );
}
