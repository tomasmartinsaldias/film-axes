"use client";

import {
  AlertCircle,
  Compass,
  Film,
  Filter,
  Heart,
  MessageSquare,
  RefreshCw,
  Shuffle,
  SlidersHorizontal,
  ThumbsDown,
  User,
  X,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { BinaryDuelCard } from "@/components/BinaryDuelCard";
import { CopilotDrawer, type CopilotAppliedSession } from "@/components/CopilotDrawer";
import { FilmDetailModal } from "@/components/FilmDetailModal";
import { IdentityCard } from "@/components/IdentityCard";
import { LandingView } from "@/components/LandingView";
import { MobileBottomNav, type AppNavTab } from "@/components/MobileBottomNav";
import { PilotPanel } from "@/components/PilotPanel";
import { RecommendationRail } from "@/components/RecommendationRail";
import { StreamingHero } from "@/components/StreamingHero";
import { SurpriseModal } from "@/components/SurpriseModal";
import { ZipDropzone } from "@/components/ZipDropzone";
import {
  ApiClientError,
  coldStartStep,
  getAxesMeta,
  getFilterOptions,
  getProfileView,
  getRecommendations,
} from "@/lib/api";
import {
  applyFilmFeedback,
  calibrateBayesForDescubrite,
  capAxisStep,
  type FeedbackEntry,
  type FilmFeedbackKind,
} from "@/lib/feedback";
import {
  loadColdStartSession,
  loadFeedbackHistory,
  loadImportStats,
  loadLastBayesState,
  loadProfileView,
  loadUnmatchedWatchlist,
  saveColdStartSession,
  saveFeedbackHistory,
  saveImportStats,
  saveLastBayesState,
  saveProfileView,
  saveUnmatchedWatchlist,
  upsertFeedbackEntry,
} from "@/lib/storage";
import type {
  AxisMeta,
  BayesState,
  DuelChoice,
  DuelPair,
  FilmCard,
  FilterOptions,
  Filters,
  ImportLetterboxdResponse,
  ImportStatsSummary,
  Lanes,
  ProfileView,
  RecommendationCard,
  UserVector,
} from "@/lib/types";

export type AppRoute =
  | "landing"
  | "onboarding"
  | "import"
  | "explore"
  | "descubrite"
  | "profile";

interface AppShellProps {
  initialRoute?: AppRoute;
}

const ROUTE_PATHS: Record<AppRoute, string> = {
  landing: "/",
  onboarding: "/onboarding",
  import: "/importar",
  explore: "/explorar",
  descubrite: "/descubrite",
  profile: "/perfil",
};

function pathToRoute(pathname: string): AppRoute {
  const clean = pathname.replace(/\/+$/, "") || "/";
  if (clean === "/onboarding") return "onboarding";
  if (clean === "/importar") return "import";
  if (clean === "/explorar") return "explore";
  if (clean === "/descubrite") return "descubrite";
  if (clean === "/perfil") return "profile";
  return "landing";
}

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

export function AppShell({ initialRoute = "landing" }: AppShellProps) {
  const [route, setRoute] = useState<AppRoute>(initialRoute);
  const [axesMeta, setAxesMeta] = useState<AxisMeta[]>([]);
  const [filterOptions, setFilterOptions] = useState<FilterOptions>({ genres: [], providers: [] });
  const [bayesState, setBayesState] = useState<BayesState | null>(null);
  const [lastBayesState, setLastBayesState] = useState<BayesState | null>(null);
  const [duelMax, setDuelMax] = useState<number>(10);
  const [duel, setDuel] = useState<DuelPair | null>(null);
  const [profile, setProfile] = useState<ProfileView | null>(null);
  const [importStats, setImportStats] = useState<ImportStatsSummary | null>(null);
  const [unmatchedWatchlist, setUnmatchedWatchlist] = useState<string[]>([]);

  const [filtersOpen, setFiltersOpen] = useState(false);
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

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [descubriteState, setDescubriteState] = useState<BayesState | null>(null);
  const [descubriteDuel, setDescubriteDuel] = useState<DuelPair | null>(null);
  const [descubriteBusy, setDescubriteBusy] = useState(false);
  const [descubriteDone, setDescubriteDone] = useState(false);
  const [descubriteError, setDescubriteError] = useState<string | null>(null);
  const [descubriteMaxDuels, setDescubriteMaxDuels] = useState<number>(60);
  const [feedbackHistory, setFeedbackHistory] = useState<FeedbackEntry[]>([]);
  const [feedbackPrompt, setFeedbackPrompt] = useState<{
    film: Pick<FilmCard, "tconst" | "title" | "year" | "m">;
    notice?: string;
  } | null>(null);

  const navigate = useCallback((nextRoute: AppRoute, replace = false) => {
    setRoute(nextRoute);
    if (typeof window === "undefined" || !window.history) return;
    const targetPath = ROUTE_PATHS[nextRoute];
    const search = window.location.search || "";
    const currentPath = window.location.pathname.replace(/\/+$/, "") || "/";
    if (currentPath !== targetPath) {
      const fn = replace ? window.history.replaceState : window.history.pushState;
      fn.call(window.history, { route: nextRoute }, "", `${targetPath}${search}`);
    }
  }, []);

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
      // Optional metadata
    }
  }, []);

  const startColdStart = useCallback(async () => {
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
        saveFeedbackHistory(null);
        setImportStats(null);
        setUnmatchedWatchlist([]);
        setFeedbackHistory([]);
        setFeedbackPrompt(null);
        setDescubriteState(null);
        setDescubriteDuel(null);
        setDescubriteDone(false);
        setDescubriteError(null);
        navigate("explore");
      } else {
        saveProfileView(null);
        saveLastBayesState(null);
        setLastBayesState(null);
        saveColdStartSession({ state: resp.state, duel: resp.duel });
        navigate("onboarding");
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
  }, [navigate]);

  useEffect(() => {
    void loadMeta();
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      setPilotEnabled(params.get("pilot") === "1");
    }

    const savedProfile = loadProfileView();
    setFeedbackHistory(loadFeedbackHistory());
    if (savedProfile) {
      setProfile(savedProfile);
      setLastBayesState(loadLastBayesState());
      setImportStats(loadImportStats());
      setUnmatchedWatchlist(loadUnmatchedWatchlist());
      if (initialRoute === "landing") {
        navigate("explore", true);
        return;
      }
    }

    const savedColdStart = loadColdStartSession();
    if (savedColdStart?.duel) {
      setBayesState(savedColdStart.state);
      setDuel(savedColdStart.duel);
      setDuelMax(savedColdStart.duel.total || 10);
      if (initialRoute === "landing" || initialRoute === "onboarding") {
        navigate("onboarding", true);
        return;
      }
    }

    if (initialRoute === "onboarding" && !savedColdStart?.duel) {
      void startColdStart();
    } else if (
      (initialRoute === "explore" || initialRoute === "descubrite" || initialRoute === "profile") &&
      !savedProfile
    ) {
      navigate("landing", true);
    }
  }, [initialRoute, loadMeta, navigate, startColdStart]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onPopState = () => {
      const target = pathToRoute(window.location.pathname);
      if ((target === "explore" || target === "descubrite" || target === "profile") && !loadProfileView()) {
        setRoute("landing");
        return;
      }
      if (target === "onboarding" && !duel && !loadColdStartSession()?.duel) {
        setRoute("landing");
        return;
      }
      setRoute(target);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [duel]);

  const isAppRoute = route === "explore" || route === "descubrite" || route === "profile";

  useEffect(() => {
    if (!isAppRoute || !profile) return;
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
  }, [isAppRoute, profile, filters]);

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
        navigate("onboarding");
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
        saveFeedbackHistory(null);
        setImportStats(null);
        setUnmatchedWatchlist([]);
        setFeedbackHistory([]);
        setFeedbackPrompt(null);
        setDescubriteState(null);
        setDescubriteDuel(null);
        setDescubriteDone(false);
        setDescubriteError(null);
        navigate("explore");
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
    setDescubriteState(null);
    setDescubriteDuel(null);
    setDescubriteDone(false);
    setDescubriteError(null);
    saveFeedbackHistory(null);
    setFeedbackHistory([]);
    setFeedbackPrompt(null);
    saveProfileView(response.result);
    saveImportStats(stats);
    saveUnmatchedWatchlist(response.unmatched_watchlist);
    saveLastBayesState(null);
    saveColdStartSession(null);
    navigate("explore");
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
    setDescubriteState(null);
    setDescubriteDuel(null);
    setDescubriteDone(false);
    setDescubriteError(null);
    saveFeedbackHistory(null);
    setFeedbackHistory([]);
    setFeedbackPrompt(null);
    navigate("landing");
    void startColdStart();
  };

  const stepDescubrite = useCallback(
    async (
      state: BayesState | null,
      answer: { pair_id: string; choice: DuelChoice; seen: string[] } | null,
      cap: number,
    ) => {
      try {
        return await coldStartStep(state, answer, cap);
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 422 && cap > 20) {
          setDescubriteMaxDuels(20);
          const fallbackState =
            state && answer === null && state.asked.length >= 20
              ? { ...state, asked: [], skipped: [] }
              : state;
          return await coldStartStep(fallbackState, answer, 20);
        }
        throw err;
      }
    },
    [],
  );

  const loadDescubriteDuel = useCallback(async () => {
    if (!profile || descubriteBusy) return;
    setDescubriteBusy(true);
    setDescubriteError(null);
    setErrorMsg(null);
    try {
      const existing = descubriteState ?? lastBayesState;
      const syncedInput = existing ? calibrateBayesForDescubrite(existing, profile.user) : null;
      const resp = await stepDescubrite(syncedInput, null, descubriteMaxDuels);
      const calibrated = calibrateBayesForDescubrite(resp.state, profile.user);
      setDescubriteState(calibrated);
      setDescubriteDuel(resp.duel);
      setDescubriteDone(!resp.duel);
    } catch (err) {
      const detail =
        err instanceof ApiClientError
          ? err.message
          : "No pudimos cargar los duelos de Descubrite.";
      setDescubriteError(detail);
      setErrorMsg(detail);
    } finally {
      setDescubriteBusy(false);
    }
  }, [descubriteBusy, descubriteMaxDuels, descubriteState, lastBayesState, profile, stepDescubrite]);

  useEffect(() => {
    if (
      route === "descubrite" &&
      profile &&
      !descubriteDuel &&
      !descubriteDone &&
      !descubriteBusy &&
      !descubriteError
    ) {
      void loadDescubriteDuel();
    }
  }, [
    route,
    profile,
    descubriteDuel,
    descubriteDone,
    descubriteBusy,
    descubriteError,
    loadDescubriteDuel,
  ]);

  const handleDescubriteAnswer = async (choice: DuelChoice, seen: string[]) => {
    if (!profile || !descubriteState || !descubriteDuel) return;
    const currentDuel = descubriteDuel;
    setDescubriteBusy(true);
    setDescubriteError(null);
    setErrorMsg(null);
    try {
      const syncedInput = calibrateBayesForDescubrite(descubriteState, profile.user);
      // Avoid cold_start_bayes zeroing established preferences when user skips/both/neither on mobile Tinder.
      const apiChoice: DuelChoice =
        choice === "both" || choice === "neither" ? "skip" : choice;
      const resp = await stepDescubrite(
        syncedInput,
        { pair_id: currentDuel.pair_id, choice: apiChoice, seen },
        descubriteMaxDuels,
      );

      setDescubriteDuel(resp.duel);
      setDescubriteDone(!resp.duel);

      let updatedUser: UserVector = profile.user;
      let nextHistory = feedbackHistory;

      if (choice === "skip") {
        if (seen.length > 0) {
          updatedUser = {
            ...profile.user,
            seen: Array.from(new Set([...profile.user.seen, ...resp.state.seen, ...seen])),
          };
        }
      } else if (choice === "both") {
        const markASeen = seen.includes(currentDuel.a.tconst);
        const markBSeen = seen.includes(currentDuel.b.tconst);
        let uNext = applyFilmFeedback(profile.user, currentDuel.a, "like", {
          markSeen: markASeen,
        });
        uNext = applyFilmFeedback(uNext, currentDuel.b, "like", { markSeen: markBSeen });
        updatedUser = {
          ...uNext,
          seen: Array.from(new Set([...uNext.seen, ...seen])),
        };
        nextHistory = upsertFeedbackEntry(nextHistory, {
          tconst: currentDuel.a.tconst,
          title: currentDuel.a.title,
          year: currentDuel.a.year,
          m: currentDuel.a.m,
          status: "like",
        });
        nextHistory = upsertFeedbackEntry(nextHistory, {
          tconst: currentDuel.b.tconst,
          title: currentDuel.b.title,
          year: currentDuel.b.year,
          m: currentDuel.b.m,
          status: "like",
        });
      } else if (choice === "neither") {
        let uNext = applyFilmFeedback(profile.user, currentDuel.a, "dislike", {
          markSeen: true,
        });
        uNext = applyFilmFeedback(uNext, currentDuel.b, "dislike", { markSeen: true });
        updatedUser = {
          ...uNext,
          seen: Array.from(new Set([...uNext.seen, ...seen])),
        };
        nextHistory = upsertFeedbackEntry(nextHistory, {
          tconst: currentDuel.a.tconst,
          title: currentDuel.a.title,
          year: currentDuel.a.year,
          m: currentDuel.a.m,
          status: "dislike",
        });
        nextHistory = upsertFeedbackEntry(nextHistory, {
          tconst: currentDuel.b.tconst,
          title: currentDuel.b.title,
          year: currentDuel.b.year,
          m: currentDuel.b.m,
          status: "dislike",
        });
      } else {
        const winner = choice === "a" ? currentDuel.a : currentDuel.b;
        const loser = choice === "a" ? currentDuel.b : currentDuel.a;
        const nextU = capAxisStep(profile.user.u, resp.state.mu, 0.25);
        const nextRatings = { ...(profile.user.ratings ?? {}) };
        if (Object.keys(nextRatings).length === 0 && profile.user.anchors_pool.length > 0) {
          for (const anchorId of profile.user.anchors_pool) {
            nextRatings[anchorId] = 4.5;
          }
        }
        nextRatings[winner.tconst] = 5.0;
        nextRatings[loser.tconst] = 0.5;

        const nextAnchors = Array.from(
          new Set([
            ...profile.user.anchors_pool.filter((id) => id !== loser.tconst),
            winner.tconst,
          ]),
        );
        const nextSeen = Array.from(
          new Set([...profile.user.seen, ...resp.state.seen, ...seen, loser.tconst]),
        );
        const nextWatchlist = profile.user.watchlist.filter(
          (w) => w.tconst !== loser.tconst && (!seen.includes(winner.tconst) || w.tconst !== winner.tconst),
        );

        updatedUser = {
          ...profile.user,
          u: nextU,
          anchors_pool: nextAnchors,
          seen: nextSeen,
          watchlist: nextWatchlist,
          ratings: nextRatings,
        };
        nextHistory = upsertFeedbackEntry(nextHistory, {
          tconst: loser.tconst,
          title: loser.title,
          year: loser.year,
          m: loser.m,
          status: "dislike",
        });
        nextHistory = upsertFeedbackEntry(nextHistory, {
          tconst: winner.tconst,
          title: winner.title,
          year: winner.year,
          m: winner.m,
          status: "like",
        });
      }

      const nextBayesState = calibrateBayesForDescubrite(resp.state, updatedUser);
      setDescubriteState(nextBayesState);
      saveLastBayesState(nextBayesState);
      setLastBayesState(nextBayesState);

      if (nextHistory !== feedbackHistory) {
        setFeedbackHistory(nextHistory);
        saveFeedbackHistory(nextHistory);
      }

      if (choice !== "skip" || seen.length > 0) {
        const optimisticProfile: ProfileView = { ...profile, user: updatedUser };
        setProfile(optimisticProfile);
        saveProfileView(optimisticProfile);
        try {
          const refreshed = await getProfileView(updatedUser);
          setProfile(refreshed);
          saveProfileView(refreshed);
        } catch {
          // Optimistic profile already saved and triggers updated recommendations.
        }
      }
    } catch (err) {
      const detail =
        err instanceof ApiClientError
          ? err.message
          : "No pudimos guardar tu elección en Descubrite.";
      setDescubriteError(detail);
      setErrorMsg(detail);
    } finally {
      setDescubriteBusy(false);
    }
  };

  const restartDescubriteDuels = () => {
    if (!profile) return;
    const baseState = descubriteState ?? lastBayesState;
    const resetState: BayesState | null = baseState
      ? {
          ...baseState,
          asked: [],
          skipped: [],
          mu: [...profile.user.u],
          seen: [...profile.user.seen],
        }
      : null;
    setDescubriteState(resetState);
    setDescubriteDuel(null);
    setDescubriteDone(false);
    setDescubriteError(null);
  };

  useEffect(() => {
    if (!feedbackPrompt?.notice) return;
    const timer = window.setTimeout(() => {
      setFeedbackPrompt((prev) => (prev?.notice ? null : prev));
    }, 4500);
    return () => window.clearTimeout(timer);
  }, [feedbackPrompt]);

  const findFilmInCurrentViews = (
    tconst: string,
  ): Pick<FilmCard, "tconst" | "title" | "year" | "m"> | null => {
    const laneSets = [lanes, copilotSession?.lanes].filter((l): l is Lanes => Boolean(l));
    for (const ls of laneSets) {
      const cards = [
        ...ls.optimal,
        ...ls.off_radar,
        ...ls.stretch,
        ...ls.watchlist,
        ...(ls.new_releases ?? []),
      ];
      const match = cards.find((c) => c.film.tconst === tconst);
      if (match) return match.film;
    }
    if (selectedCard?.film.tconst === tconst) return selectedCard.film;
    if (descubriteDuel?.a.tconst === tconst) return descubriteDuel.a;
    if (descubriteDuel?.b.tconst === tconst) return descubriteDuel.b;
    if (duel?.a.tconst === tconst) return duel.a;
    if (duel?.b.tconst === tconst) return duel.b;
    return feedbackHistory.find((entry) => entry.tconst === tconst) ?? null;
  };

  const handleFilmFeedback = async (
    film: Pick<FilmCard, "tconst" | "title" | "year" | "m">,
    kind: FilmFeedbackKind,
  ) => {
    if (!profile) return;
    const updatedUser = applyFilmFeedback(profile.user, film, kind, { markSeen: true });
    const nextHistory = upsertFeedbackEntry(feedbackHistory, {
      tconst: film.tconst,
      title: film.title,
      year: film.year,
      m: film.m,
      status: kind,
    });
    setFeedbackHistory(nextHistory);
    saveFeedbackHistory(nextHistory);

    const optimisticProfile: ProfileView = { ...profile, user: updatedUser };
    setProfile(optimisticProfile);
    saveProfileView(optimisticProfile);
    setFeedbackPrompt({
      film,
      notice:
        kind === "like"
          ? `Ajustamos tu algoritmo: más como «${film.title}»`
          : `Ajustamos tu algoritmo: menos como «${film.title}»`,
    });

    try {
      const refreshed = await getProfileView(updatedUser);
      setProfile(refreshed);
      saveProfileView(refreshed);
    } catch {
      // Optimistic profile already applied and triggers updated recommendations.
    }
  };

  const handleMarkSeen = (tconst: string) => {
    if (!profile) return;
    if (!profile.user.seen.includes(tconst)) {
      const updatedProfile: ProfileView = {
        ...profile,
        user: {
          ...profile.user,
          seen: [...profile.user.seen, tconst],
        },
      };
      setProfile(updatedProfile);
      saveProfileView(updatedProfile);
    }
    const found = findFilmInCurrentViews(tconst);
    if (found) {
      const existing = feedbackHistory.find((entry) => entry.tconst === tconst);
      if (!existing) {
        const nextHistory = upsertFeedbackEntry(feedbackHistory, {
          tconst: found.tconst,
          title: found.title,
          year: found.year,
          m: found.m,
          status: "seen",
        });
        setFeedbackHistory(nextHistory);
        saveFeedbackHistory(nextHistory);
      }
      setFeedbackPrompt({ film: found });
    }
  };

  const resetFilters = () => {
    setFilters({});
    setThemeDraft("");
    setCopilotSession(null);
  };

  const selectTab = (tab: AppNavTab) => {
    if (tab === "explore") navigate("explore");
    else if (tab === "feed") navigate("descubrite");
    else navigate("profile");
  };

  const activeTab: AppNavTab =
    route === "descubrite" ? "feed" : route === "profile" ? "identity" : "explore";

  const displayedLanes = copilotSession ? copilotSession.lanes : lanes;
  const displayedVector = copilotSession ? copilotSession.uSession : profile?.user.u;
  const heroCard =
    displayedLanes?.optimal[0] ??
    displayedLanes?.new_releases?.[0] ??
    displayedLanes?.off_radar[0] ??
    null;

  return (
    <div className="space-y-4">
      {errorMsg && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 border p-3.5 text-sm"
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

      {route === "onboarding" && duel && (
        <BinaryDuelCard
          duel={duel}
          busy={busy}
          onAnswer={handleAnswer}
          axesMeta={axesMeta}
          onGoHome={() => navigate("landing")}
          onOpenImport={() => navigate("import")}
        />
      )}

      {route === "import" && (
        <ZipDropzone
          onSuccess={handleImportSuccess}
          onStartColdStart={() => void startColdStart()}
          onBack={() => navigate(profile ? "explore" : "landing")}
        />
      )}

      {isAppRoute && profile && axesMeta.length > 0 && (
        <div className="mx-auto max-w-6xl space-y-5 pb-20 md:pb-2">
          {/* Sleek navigation bar */}
          <div
            className={`${route === "descubrite" ? "hidden md:flex" : "flex"} flex-wrap items-center justify-between gap-3 border px-4 py-2.5`}
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-lg)",
            }}
          >
            <div className="min-w-0 space-y-0.5">
              <p
                className="truncate text-base font-semibold tracking-tight sm:text-lg"
                style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
              >
                {profile.archetype.name}
              </p>
              <p className="line-clamp-1 text-[11px]" style={{ color: "var(--color-text-muted)" }}>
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
                  aria-selected={route === "explore"}
                  onClick={() => navigate("explore")}
                  className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-semibold transition-colors"
                  style={{
                    borderRadius: "var(--radius-sm)",
                    backgroundColor: route === "explore" ? "var(--color-accent)" : "transparent",
                    color:
                      route === "explore"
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
                  aria-selected={route === "descubrite"}
                  onClick={() => navigate("descubrite")}
                  className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-semibold transition-colors"
                  style={{
                    borderRadius: "var(--radius-sm)",
                    backgroundColor: route === "descubrite" ? "var(--color-accent)" : "transparent",
                    color:
                      route === "descubrite"
                        ? "var(--color-accent-contrast)"
                        : "var(--color-text-muted)",
                  }}
                >
                  <Compass className="h-3.5 w-3.5" />
                  Descubrite
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={route === "profile"}
                  onClick={() => navigate("profile")}
                  className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-semibold transition-colors"
                  style={{
                    borderRadius: "var(--radius-sm)",
                    backgroundColor: route === "profile" ? "var(--color-accent)" : "transparent",
                    color:
                      route === "profile"
                        ? "var(--color-accent-contrast)"
                        : "var(--color-text-muted)",
                  }}
                >
                  <User className="h-3.5 w-3.5" />
                  Tu Perfil
                </button>
              </div>

              {route === "explore" && (
                <button
                  type="button"
                  aria-expanded={filtersOpen}
                  onClick={() => setFiltersOpen((o) => !o)}
                  className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium"
                  style={{
                    backgroundColor:
                      filtersOpen || hasActiveFilters(filters)
                        ? "var(--color-surface-raised)"
                        : "transparent",
                    borderColor: hasActiveFilters(filters)
                      ? "var(--color-accent)"
                      : "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <Filter className="h-3.5 w-3.5" />
                  Filtros
                </button>
              )}

              <button
                type="button"
                onClick={() => setCopilotOpen(true)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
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
                className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold transition-colors hover:opacity-90"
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

          {route === "profile" && (
            <IdentityCard
              profile={profile}
              axesMeta={axesMeta}
              bayesState={lastBayesState}
              importStats={importStats}
              busy={busy}
              onRestart={handleRestart}
              onRefine={() => void continueRefining()}
              onImportNew={() => navigate("import")}
              feedbackHistory={feedbackHistory}
              onFeedbackFilm={(film, kind) => void handleFilmFeedback(film, kind)}
            />
          )}

          {route === "descubrite" && (
            descubriteDuel ? (
              <BinaryDuelCard
                duel={descubriteDuel}
                busy={descubriteBusy}
                onAnswer={handleDescubriteAnswer}
                axesMeta={axesMeta}
                mode="descubrite"
                hideMobileNav
              />
            ) : descubriteDone ? (
              <section
                className="mx-auto flex h-[calc(100dvh-10.75rem)] max-h-[calc(100dvh-10.75rem)] max-w-2xl flex-col items-center justify-center gap-4 border p-6 text-center"
                style={{
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                  borderRadius: "var(--radius-lg)",
                }}
              >
                <h2
                  className="text-2xl font-semibold tracking-tight"
                  style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
                >
                  Completaste todos los duelos disponibles
                </h2>
                <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                  Tus recomendaciones y tu perfil ya incorporaron todas tus elecciones.
                </p>
                <div className="flex flex-wrap items-center justify-center gap-3">
                  <button
                    type="button"
                    onClick={() => navigate("explore")}
                    className="px-4 py-2 text-sm font-semibold"
                    style={{
                      backgroundColor: "var(--color-accent)",
                      color: "var(--color-accent-contrast)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    Ver recomendaciones
                  </button>
                  <button
                    type="button"
                    onClick={restartDescubriteDuels}
                    className="border px-4 py-2 text-sm font-medium"
                    style={{
                      backgroundColor: "var(--color-surface-raised)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    Volver a empezar duelos
                  </button>
                </div>
              </section>
            ) : descubriteError ? (
              <section
                className="mx-auto flex max-w-xl flex-col items-start gap-3 border p-5"
                style={{
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                  borderRadius: "var(--radius-lg)",
                }}
              >
                <p className="text-sm" style={{ color: "var(--color-text)" }}>
                  {descubriteError}
                </p>
                <button
                  type="button"
                  onClick={() => void loadDescubriteDuel()}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold"
                  style={{
                    backgroundColor: "var(--color-accent)",
                    color: "var(--color-accent-contrast)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Reintentar
                </button>
              </section>
            ) : (
              <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                Cargando duelos de Descubrite...
              </p>
            )
          )}

          {route === "explore" && (
            <section className="space-y-7" aria-label="Recomendaciones">
              {/* Mobile filter trigger */}
              <div className="flex items-center justify-between md:hidden">
                <button
                  type="button"
                  aria-expanded={filtersOpen}
                  onClick={() => setFiltersOpen((o) => !o)}
                  className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium"
                  style={{
                    backgroundColor: "var(--color-surface)",
                    borderColor: hasActiveFilters(filters)
                      ? "var(--color-accent)"
                      : "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  Filtros
                </button>
              </div>

              {filtersOpen && (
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
              )}

              {heroCard && (
                <StreamingHero
                  card={heroCard}
                  axesMeta={axesMeta}
                  onOpenDetail={setSelectedCard}
                  onOpenTrailerFeed={() => navigate("descubrite")}
                  onMarkSeen={handleMarkSeen}
                  onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                  onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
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
                    <p
                      className="text-xs font-semibold uppercase tracking-wide"
                      style={{ color: "var(--color-accent)" }}
                    >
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
                <div className="space-y-9">
                  <RecommendationRail
                    title="En tu Zona Óptima"
                    subtitle="Máxima afinidad directa con tu perfil, calibrada al nivel de exposición de lo que solés ver."
                    items={displayedLanes.optimal}
                    axesMeta={axesMeta}
                    onSelectCard={setSelectedCard}
                    laneKey="optimal"
                    onMarkSeen={handleMarkSeen}
                    onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                    onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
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
                      onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                      onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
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
                    onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                    onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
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
                    onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                    onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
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
                      onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                      onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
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
            activeTab={activeTab}
            onSelectTab={selectTab}
            onOpenCopilot={() => setCopilotOpen(true)}
            onOpenSurprise={() => setSurpriseOpen(true)}
          />
        </div>
      )}

      {isAppRoute && profile && axesMeta.length === 0 && !errorMsg && (
        <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
          Cargando etiquetas de los ejes...
        </p>
      )}

      {route === "landing" && (
        <LandingView
          axesMeta={axesMeta}
          hasSavedProfile={Boolean(profile)}
          busy={busy}
          onStartColdStart={() => void startColdStart()}
          onOpenImport={() => navigate("import")}
          onContinueExplore={() => navigate("explore")}
        />
      )}

      {selectedCard && profile && displayedVector && (
        <FilmDetailModal
          card={selectedCard}
          userVector={displayedVector}
          axesMeta={axesMeta}
          onClose={() => setSelectedCard(null)}
          onMarkSeen={handleMarkSeen}
          onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
          onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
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
            onApplySession={(session) => {
              setCopilotSession(session);
              navigate("explore");
            }}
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
            onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
            onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
          />
        </>
      )}

      {feedbackPrompt && profile && (
        <div
          role="status"
          className="fixed right-4 bottom-20 left-4 z-40 mx-auto flex max-w-lg flex-wrap items-center justify-between gap-3 border p-3.5 shadow-lg md:bottom-5"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-accent)",
            borderRadius: "var(--radius-lg)",
            color: "var(--color-text)",
          }}
        >
          {feedbackPrompt.notice ? (
            <p className="text-xs font-medium sm:text-sm">{feedbackPrompt.notice}</p>
          ) : (
            <div className="flex flex-wrap items-center gap-2.5">
              <p className="text-xs font-medium sm:text-sm">
                ¿Te gustó <strong>«{feedbackPrompt.film.title}»</strong>? Sumala para mejorar tus recomendaciones:
              </p>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void handleFilmFeedback(feedbackPrompt.film, "like")}
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-semibold"
                  style={{
                    backgroundColor: "var(--color-accent)",
                    color: "var(--color-accent-contrast)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  <Heart className="h-3 w-3" />
                  Me gustó
                </button>
                <button
                  type="button"
                  onClick={() => void handleFilmFeedback(feedbackPrompt.film, "dislike")}
                  className="inline-flex items-center gap-1 border px-2.5 py-1 text-xs font-medium"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text-muted)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  <ThumbsDown className="h-3 w-3" />
                  No me gustó
                </button>
              </div>
            </div>
          )}
          <button
            type="button"
            aria-label="Cerrar aviso"
            onClick={() => setFeedbackPrompt(null)}
            className="border p-1"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text-muted)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}
