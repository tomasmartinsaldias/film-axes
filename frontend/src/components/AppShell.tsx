"use client";

import {
  AlertCircle,
  Compass,
  Filter,
  Heart,
  RefreshCw,
  ThumbsDown,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AppHeader } from "@/components/AppHeader";
import { AccountModal } from "@/components/AccountModal";
import { BinaryDuelCard } from "@/components/BinaryDuelCard";
import { ColdStartFavoritesStep } from "@/components/ColdStartFavoritesStep";
import { DiscoveryCardDeck } from "@/components/DiscoveryCardDeck";
import { FilmDetailModal } from "@/components/FilmDetailModal";
import { IdentityCard } from "@/components/IdentityCard";
import { LandingView } from "@/components/LandingView";
import { MobileBottomNav, type AppNavTab } from "@/components/MobileBottomNav";
import { PilotPanel } from "@/components/PilotPanel";
import { RecommendationRail } from "@/components/RecommendationRail";
import { StreamingHero } from "@/components/StreamingHero";
import { SurpriseModal } from "@/components/SurpriseModal";
import { WishlistDrawer } from "@/components/WishlistDrawer";
import { ZipDropzone } from "@/components/ZipDropzone";
import {
  ApiClientError,
  authMe,
  authSaveState,
  coldStartStep,
  getAxesMeta,
  getFilterOptions,
  getProfileView,
  getRecommendations,
} from "@/lib/api";
import {
  COLD_START_MIN_DUELS,
  computeRelativeCertaintyPct,
  getReachedMilestone,
  type ColdStartMilestone,
} from "@/lib/coldStartProgress";
import {
  applyColdStartFavorites,
  applyFilmFeedback,
  calibrateBayesForDescubrite,
  capAxisStep,
  toggleFilmFeedback,
  type FeedbackEntry,
  type FilmFeedbackKind,
} from "@/lib/feedback";
import {
  appendDescubriteSeen,
  applyAccountStateToLocal,
  extractAccountSetsAndMetrics,
  exportLocalAccountState,
  loadActivityCounters,
  loadAuthSession,
  loadColdStartFavorites,
  loadColdStartSession,
  loadDescubriteSeen,
  loadFeedbackHistory,
  loadImportStats,
  loadLastBayesState,
  loadProfileView,
  loadUnmatchedWatchlist,
  loadWishlistFilms,
  saveActivityCounters,
  saveAuthSession,
  saveColdStartFavorites,
  saveColdStartSession,
  saveDescubriteSeen,
  saveFeedbackHistory,
  saveImportStats,
  saveLanes,
  saveLastBayesState,
  saveProfileView,
  saveUnmatchedWatchlist,
  saveWishlistFilms,
  toggleWishlistEntry,
  upsertFeedbackEntry,
  type ActivityCounters,
} from "@/lib/storage";
import { useIsMobile } from "@/lib/useIsMobile";
import {
  AXES,
  type AccountStatePayload,
  type AuthResponse,
  type AuthSession,
  type AxisMeta,
  type BayesState,
  type DuelChoice,
  type DuelPair,
  type FilmCard,
  type FilterOptions,
  type Filters,
  type ImportLetterboxdResponse,
  type ImportStatsSummary,
  type Lanes,
  type ProfileView,
  type RecommendationCard,
  type UserVector,
  type Vec7,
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
    filters.runtime_min ||
      filters.runtime_max ||
      filters.year_min ||
      filters.year_max ||
      (filters.genres_include && filters.genres_include.length > 0) ||
      (filters.genres_exclude && filters.genres_exclude.length > 0) ||
      (filters.providers && filters.providers.length > 0) ||
      (filters.languages && filters.languages.length > 0) ||
      (filters.countries && filters.countries.length > 0) ||
      (filters.directors && filters.directors.length > 0) ||
      (filters.actors && filters.actors.length > 0) ||
      (filters.theme && filters.theme.trim()),
  );
}

function shuffleInPlace<T>(items: T[]): T[] {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

function buildFavoriteFeedbackEntries(favorites: FilmCard[]): FeedbackEntry[] {
  return favorites.map((film) => ({
    tconst: film.tconst,
    title: film.title,
    year: film.year,
    m: film.m,
    status: "like",
  }));
}

export function AppShell({ initialRoute = "landing" }: AppShellProps) {
  const [route, setRoute] = useState<AppRoute>(initialRoute);
  const [axesMeta, setAxesMeta] = useState<AxisMeta[]>([]);
  const [filterOptions, setFilterOptions] = useState<FilterOptions>({ genres: [], providers: [] });
  const [bayesState, setBayesState] = useState<BayesState | null>(null);
  const [lastBayesState, setLastBayesState] = useState<BayesState | null>(null);
  const [duelUncertainty, setDuelUncertainty] = useState<number | null>(null);
  const [duel, setDuel] = useState<DuelPair | null>(null);
  const [milestoneStage, setMilestoneStage] = useState<ColdStartMilestone | null>(null);
  const [dismissedMilestones, setDismissedMilestones] = useState<number[]>([]);
  const [onboardingPhase, setOnboardingPhase] = useState<"favorites" | "duels">("favorites");
  const [coldStartFavorites, setColdStartFavorites] = useState<FilmCard[]>([]);
  const [profile, setProfile] = useState<ProfileView | null>(null);
  const [importStats, setImportStats] = useState<ImportStatsSummary | null>(null);
  const [unmatchedWatchlist, setUnmatchedWatchlist] = useState<string[]>([]);

  const [filtersOpen, setFiltersOpen] = useState(false);
  const [filters, setFilters] = useState<Filters>({});
  const [themeDraft, setThemeDraft] = useState("");
  const [actorDraft, setActorDraft] = useState("");
  const [lanes, setLanes] = useState<Lanes | null>(null);
  const [railsBusy, setRailsBusy] = useState(false);
  const [railsError, setRailsError] = useState<string | null>(null);
  const [selectedCard, setSelectedCard] = useState<RecommendationCard | null>(null);
  const [surpriseOpen, setSurpriseOpen] = useState(false);
  const [pilotEnabled, setPilotEnabled] = useState(false);

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [descubriteState, setDescubriteState] = useState<BayesState | null>(null);
  const [descubriteDuel, setDescubriteDuel] = useState<DuelPair | null>(null);
  const [descubriteBusy, setDescubriteBusy] = useState(false);
  const [descubriteDone, setDescubriteDone] = useState(false);
  const [descubriteError, setDescubriteError] = useState<string | null>(null);
  const [descubriteMaxDuels, setDescubriteMaxDuels] = useState<number | null>(null);
  const [descubriteUncertainty, setDescubriteUncertainty] = useState<number | null>(null);
  const [feedbackHistory, setFeedbackHistory] = useState<FeedbackEntry[]>([]);
  const [wishlistOpen, setWishlistOpen] = useState(false);
  const [wishlistFilms, setWishlistFilms] = useState<FilmCard[]>([]);
  const [lanesDirty, setLanesDirty] = useState(false);
  const [railsRefreshNonce, setRailsRefreshNonce] = useState(0);
  const [railsK, setRailsK] = useState(10);
  const [loadingMoreRails, setLoadingMoreRails] = useState(false);
  const [discoveryQueue, setDiscoveryQueue] = useState<RecommendationCard[]>([]);
  const [discoveryBusy, setDiscoveryBusy] = useState(false);
  const [discoveryEmpty, setDiscoveryEmpty] = useState(false);
  const [descubriteSeenIds, setDescubriteSeenIds] = useState<string[]>([]);
  const [feedbackPrompt, setFeedbackPrompt] = useState<{
    film: Pick<FilmCard, "tconst" | "title" | "year" | "m">;
    notice?: string;
  } | null>(null);
  const [authSession, setAuthSession] = useState<AuthSession | null>(null);
  const [accountOpen, setAccountOpen] = useState(false);
  const [syncStatus, setSyncStatus] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [activityCounters, setActivityCounters] = useState<ActivityCounters>({
    copilotQueries: 0,
    surprisesOpened: 0,
    filmDetailsOpened: 0,
  });
  const skipNextSyncRef = useRef(false);
  const isMobile = useIsMobile();
  const profileRef = useRef<ProfileView | null>(profile);
  profileRef.current = profile;
  const coldStartFavoritesRef = useRef<FilmCard[]>(coldStartFavorites);
  coldStartFavoritesRef.current = coldStartFavorites;
  const feedbackHistoryRef = useRef<FeedbackEntry[]>(feedbackHistory);
  feedbackHistoryRef.current = feedbackHistory;
  const discoveryQueueRef = useRef<RecommendationCard[]>(discoveryQueue);
  discoveryQueueRef.current = discoveryQueue;
  const descubriteSeenIdsRef = useRef<string[]>(descubriteSeenIds);
  descubriteSeenIdsRef.current = descubriteSeenIds;
  const discoverySeenRef = useRef<Set<string>>(new Set());

  const navigate = useCallback((nextRoute: AppRoute, replace = false) => {
    setRoute(nextRoute);
    if (nextRoute === "descubrite") {
      setFeedbackPrompt(null);
    }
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

  const openColdStartFavorites = useCallback(() => {
    setErrorMsg(null);
    setDuel(null);
    setBayesState(null);
    setMilestoneStage(null);
    setDismissedMilestones([]);
    saveColdStartSession(null);
    setColdStartFavorites([]);
    coldStartFavoritesRef.current = [];
    saveColdStartFavorites([]);
    setOnboardingPhase("favorites");
    navigate("onboarding");
  }, [navigate]);

  const completeColdStart = useCallback(
    (finalState: BayesState, finalProfile: ProfileView, fresh = false) => {
      const isRefining = !fresh && Boolean(profileRef.current);
      const pendingFavs = coldStartFavoritesRef.current;
      const mergedUser = applyColdStartFavorites(
        finalProfile.user,
        pendingFavs,
        isRefining ? profileRef.current?.user : undefined,
      );
      const mergedProfile: ProfileView = { ...finalProfile, user: mergedUser };
      setProfile(mergedProfile);
      setLastBayesState(finalState);
      setMilestoneStage(null);
      setDismissedMilestones([]);
      saveProfileView(mergedProfile);
      saveLastBayesState(finalState);
      saveColdStartSession(null);
      saveColdStartFavorites(null);
      setColdStartFavorites([]);
      coldStartFavoritesRef.current = [];
      if (!isRefining) {
        const seededFeedback = buildFavoriteFeedbackEntries(pendingFavs);
        saveImportStats(null);
        saveUnmatchedWatchlist(null);
        saveFeedbackHistory(seededFeedback.length > 0 ? seededFeedback : null);
        setImportStats(null);
        setUnmatchedWatchlist([]);
        setFeedbackHistory(seededFeedback);
        setFeedbackPrompt(null);
        setDescubriteState(null);
        setDescubriteDuel(null);
        setDescubriteDone(false);
        setDescubriteError(null);
        setDescubriteUncertainty(null);
        setDiscoveryQueue([]);
        setDiscoveryEmpty(false);
        discoverySeenRef.current.clear();
        setDescubriteSeenIds([]);
        saveDescubriteSeen(null);
      }
      setLanes(null);
      saveLanes(null);
      setLanesDirty(false);
      setRailsRefreshNonce((n) => n + 1);
      navigate("explore");
    },
    [navigate],
  );


  const beginColdStartDuels = useCallback(
    async (favorites: FilmCard[]) => {
      setBusy(true);
      setErrorMsg(null);
      setMilestoneStage(null);
      setDismissedMilestones([]);
      setColdStartFavorites(favorites);
      coldStartFavoritesRef.current = favorites;
      saveColdStartFavorites(favorites);
      try {
        const resp = await coldStartStep(null, null, null);
        setBayesState(resp.state);
        setDuel(resp.duel);
        setDuelUncertainty(resp.uncertainty ?? null);
        if (resp.result) {
          completeColdStart(resp.state, resp.result, true);
        } else {
          setProfile(null);
          saveProfileView(null);
          saveLastBayesState(null);
          setLastBayesState(null);
          saveColdStartSession({ state: resp.state, duel: resp.duel });
          setOnboardingPhase("duels");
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
    },
    [completeColdStart, navigate],
  );

  const bumpActivity = useCallback((key: keyof ActivityCounters) => {
    setActivityCounters((prev) => {
      const next = { ...prev, [key]: (prev[key] ?? 0) + 1 };
      saveActivityCounters(next);
      return next;
    });
  }, []);

  const openDetailCard = useCallback(
    (card: RecommendationCard) => {
      setSelectedCard(card);
      bumpActivity("filmDetailsOpened");
    },
    [bumpActivity],
  );

  const openSurpriseModal = useCallback(() => {
    setSurpriseOpen(true);
    bumpActivity("surprisesOpened");
  }, [bumpActivity]);

  const hydrateFromAccountState = useCallback(
    (state: AccountStatePayload) => {
      skipNextSyncRef.current = true;
      applyAccountStateToLocal(state);
      const nextFeedback = Array.isArray(state.feedbackHistory)
        ? (state.feedbackHistory as FeedbackEntry[])
        : [];
      const nextWishlist = Array.isArray(state.wishlistFilms) ? state.wishlistFilms : [];
      const nextSeen = Array.isArray(state.descubriteSeen) ? state.descubriteSeen : [];
      const nextFavs = Array.isArray(state.coldStartFavorites) ? state.coldStartFavorites : [];
      const nextUnmatched = Array.isArray(state.unmatchedWatchlist)
        ? state.unmatchedWatchlist
        : [];

      setFeedbackHistory(nextFeedback);
      setWishlistFilms(nextWishlist);
      setDescubriteSeenIds(nextSeen);
      setColdStartFavorites(nextFavs);
      coldStartFavoritesRef.current = nextFavs;
      setLastBayesState(state.lastBayesState ?? null);
      setImportStats(state.importStats ?? null);
      setUnmatchedWatchlist(nextUnmatched);
      if (state.metrics) {
        setActivityCounters({
          copilotQueries: state.metrics.copilotQueries ?? 0,
          surprisesOpened: state.metrics.surprisesOpened ?? 0,
          filmDetailsOpened: state.metrics.filmDetailsOpened ?? 0,
        });
      }
      if (state.coldStartSession?.duel) {
        setBayesState(state.coldStartSession.state);
        setDuel(state.coldStartSession.duel);
      }

      if (state.profile) {
        saveLanes(null);
        setLanes(null);
        setProfile(state.profile);
        setRailsRefreshNonce((n) => n + 1);
        navigate("explore", true);
      }
    },
    [navigate],
  );

  useEffect(() => {
    void loadMeta();
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      setPilotEnabled(params.get("pilot") === "1");
    }

    setActivityCounters(loadActivityCounters());

    const savedAuth = loadAuthSession();
    if (savedAuth) {
      setAuthSession(savedAuth);
      authMe(savedAuth.token)
        .then((me) => {
          setSyncStatus("saved");
          if (me.state && (me.state.profile || me.state.feedbackHistory?.length || me.state.wishlistFilms?.length)) {
            hydrateFromAccountState(me.state);
          }
        })
        .catch((err) => {
          if (err instanceof ApiClientError && err.status === 401) {
            saveAuthSession(null);
            setAuthSession(null);
            setSyncStatus("idle");
          }
        });
    }

    const savedProfile = loadProfileView();
    const savedFavorites = loadColdStartFavorites();
    setColdStartFavorites(savedFavorites);
    coldStartFavoritesRef.current = savedFavorites;
    setFeedbackHistory(loadFeedbackHistory());
    setWishlistFilms(loadWishlistFilms());
    setDescubriteSeenIds(loadDescubriteSeen());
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
      setMilestoneStage(null);
      setDismissedMilestones([]);
      setOnboardingPhase("duels");
      if (initialRoute === "landing" || initialRoute === "onboarding") {
        navigate("onboarding", true);
        return;
      }
    }

    if (initialRoute === "onboarding" && !savedColdStart?.duel) {
      setOnboardingPhase("favorites");
    } else if (
      (initialRoute === "explore" || initialRoute === "descubrite" || initialRoute === "profile") &&
      !savedProfile
    ) {
      navigate("landing", true);
    }
  }, [initialRoute, loadMeta, navigate, hydrateFromAccountState]);

  const accountDerived = useMemo(
    () =>
      extractAccountSetsAndMetrics({
        profile,
        lastBayesState,
        feedbackHistory,
        wishlistFilms,
        descubriteSeen: descubriteSeenIds,
        counters: activityCounters,
      }),
    [profile, lastBayesState, feedbackHistory, wishlistFilms, descubriteSeenIds, activityCounters],
  );

  const currentAccountPayload = useMemo<AccountStatePayload>(
    () => ({
      profile,
      lastBayesState,
      importStats,
      unmatchedWatchlist,
      feedbackHistory,
      wishlistFilms,
      descubriteSeen: descubriteSeenIds,
      coldStartFavorites,
      likedTconsts: accountDerived.likedTconsts,
      dislikedTconsts: accountDerived.dislikedTconsts,
      seenTconsts: accountDerived.seenTconsts,
      wishlistTconsts: accountDerived.wishlistTconsts,
      metrics: accountDerived.metrics,
    }),
    [
      profile,
      lastBayesState,
      importStats,
      unmatchedWatchlist,
      feedbackHistory,
      wishlistFilms,
      descubriteSeenIds,
      coldStartFavorites,
      accountDerived,
    ],
  );

  useEffect(() => {
    if (!authSession) return;
    if (skipNextSyncRef.current) {
      skipNextSyncRef.current = false;
      return;
    }
    const timer = window.setTimeout(() => {
      setSyncStatus("saving");
      authSaveState(authSession.token, exportLocalAccountState())
        .then(() => setSyncStatus("saved"))
        .catch(() => setSyncStatus("error"));
    }, 1200);
    return () => window.clearTimeout(timer);
  }, [authSession, currentAccountPayload]);

  const handleAuthSuccess = (resp: AuthResponse, mode: "login" | "register") => {
    const nextSession: AuthSession = { token: resp.token, username: resp.username };
    saveAuthSession(nextSession);
    setAuthSession(nextSession);
    setSyncStatus("saved");

    if (mode === "login" && resp.state?.profile) {
      hydrateFromAccountState(resp.state);
    } else if (!resp.state?.profile && profile) {
      setSyncStatus("saving");
      authSaveState(resp.token, exportLocalAccountState())
        .then(() => setSyncStatus("saved"))
        .catch(() => setSyncStatus("error"));
    }
  };

  const handleLogout = () => {
    saveAuthSession(null);
    setAuthSession(null);
    setSyncStatus("idle");
  };

  const handleManualSync = () => {
    if (!authSession) return;
    setSyncStatus("saving");
    authSaveState(authSession.token, exportLocalAccountState())
      .then(() => setSyncStatus("saved"))
      .catch(() => setSyncStatus("error"));
  };

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onPopState = () => {
      const target = pathToRoute(window.location.pathname);
      if ((target === "explore" || target === "descubrite" || target === "profile") && !loadProfileView()) {
        setRoute("landing");
        return;
      }
      if (
        target === "onboarding" &&
        onboardingPhase !== "favorites" &&
        !duel &&
        !loadColdStartSession()?.duel
      ) {
        setRoute("landing");
        return;
      }
      setRoute(target);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [duel, onboardingPhase]);

  const isAppRoute = route === "explore" || route === "descubrite" || route === "profile";
  const hasProfile = Boolean(profile);

  useEffect(() => {
    if (!isAppRoute || !hasProfile || !profileRef.current) return;
    let cancelled = false;
    setRailsBusy(true);
    setRailsError(null);
    setRailsK(10);
    const activeFilters = hasActiveFilters(filters) ? filters : null;
    getRecommendations(profileRef.current.user, activeFilters, 10)
      .then((res) => {
        if (!cancelled) {
          setLanes(res);
          saveLanes(res);
          setLanesDirty(false);
        }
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
  }, [isAppRoute, hasProfile, filters, railsRefreshNonce]);

  const prevFiltersRef = useRef<Filters>(filters);
  useEffect(() => {
    if (prevFiltersRef.current !== filters) {
      prevFiltersRef.current = filters;
    }
  }, [filters]);

  const prevRouteRef = useRef<AppRoute>(route);
  useEffect(() => {
    const prevRoute = prevRouteRef.current;
    prevRouteRef.current = route;
    if (route === "explore" && prevRoute !== "explore" && lanesDirty) {
      setLanesDirty(false);
      setRailsRefreshNonce((n) => n + 1);
    }
  }, [route, lanesDirty]);

  const continueRefining = async () => {
    const baseState = lastBayesState ?? bayesState;
    if (!baseState) return;
    setBusy(true);
    setErrorMsg(null);
    setMilestoneStage(null);
    setDismissedMilestones([]);
    try {
      const resp = await coldStartStep(baseState, null, null);
      setDuelUncertainty(resp.uncertainty ?? null);
      if (resp.duel) {
        setBayesState(resp.state);
        setDuel(resp.duel);
        setOnboardingPhase("duels");
        saveColdStartSession({ state: resp.state, duel: resp.duel });
        navigate("onboarding");
      } else if (resp.result) {
        const mergedUser = applyColdStartFavorites(
          resp.result.user,
          [],
          profileRef.current?.user,
        );
        const mergedProfile: ProfileView = { ...resp.result, user: mergedUser };
        setProfile(mergedProfile);
        setLastBayesState(resp.state);
        saveProfileView(mergedProfile);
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
    const prevAnswered = bayesState.asked.length;
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await coldStartStep(
        bayesState,
        { pair_id: duel.pair_id, choice, seen },
        null,
      );
      setBayesState(resp.state);
      setDuel(resp.duel);
      setDuelUncertainty(resp.uncertainty ?? null);
      if (resp.result) {
        completeColdStart(resp.state, resp.result);
      } else {
        saveColdStartSession({ state: resp.state, duel: resp.duel });
        const reached = getReachedMilestone(
          prevAnswered,
          resp.state.asked.length,
          dismissedMilestones,
        );
        if (reached && resp.duel) {
          setMilestoneStage(reached);
        }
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

  const finishColdStart = async () => {
    if (!bayesState) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await coldStartStep(bayesState, null, null, true);
      setDuelUncertainty(resp.uncertainty ?? null);
      let finalResult = resp.result;
      if (!finalResult) {
        const fallbackUser: UserVector = {
          u: bayesState.mu.map((v) => Math.max(-1, Math.min(1, v))) as Vec7,
          source: "coldstart",
          anchors_pool: bayesState.liked,
          seen: bayesState.seen,
          watchlist: [],
        };
        finalResult = await getProfileView(fallbackUser);
      }
      setMilestoneStage(null);
      setBayesState(resp.state);
      setDuel(null);
      completeColdStart(resp.state, finalResult);
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No se pudo finalizar el test. Intentá de nuevo.",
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
    setMilestoneStage(null);
    setDismissedMilestones([]);
    setLanes(null);
    saveLanes(null);
    setDescubriteState(null);
    setDescubriteDuel(null);
    setDescubriteDone(false);
    setDescubriteError(null);
    saveFeedbackHistory(null);
    setFeedbackHistory([]);
    setFeedbackPrompt(null);
    setLanesDirty(false);
    setDiscoveryQueue([]);
    setDiscoveryEmpty(false);
    discoverySeenRef.current.clear();
    setDescubriteSeenIds([]);
    saveDescubriteSeen(null);
    setRailsRefreshNonce((n) => n + 1);
    saveProfileView(response.result);
    saveImportStats(stats);
    saveUnmatchedWatchlist(response.unmatched_watchlist);
    saveLastBayesState(null);
    saveColdStartSession(null);
    saveColdStartFavorites(null);
    setColdStartFavorites([]);
    coldStartFavoritesRef.current = [];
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
    setMilestoneStage(null);
    setDismissedMilestones([]);
    setLanes(null);
    saveLanes(null);
    setImportStats(null);
    setUnmatchedWatchlist([]);
    setDescubriteState(null);
    setDescubriteDuel(null);
    setDescubriteDone(false);
    setDescubriteError(null);
    saveFeedbackHistory(null);
    saveWishlistFilms(null);
    setFeedbackHistory([]);
    setWishlistFilms([]);
    setWishlistOpen(false);
    setLanesDirty(false);
    setDiscoveryQueue([]);
    setDiscoveryEmpty(false);
    discoverySeenRef.current.clear();
    setDescubriteSeenIds([]);
    saveDescubriteSeen(null);
    setFeedbackPrompt(null);
    openColdStartFavorites();
  };

  const stepDescubrite = useCallback(
    async (
      state: BayesState | null,
      answer: { pair_id: string; choice: DuelChoice; seen: string[] } | null,
      cap: number | null,
    ) => {
      try {
        return await coldStartStep(state, answer, cap);
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 422 && (cap === null || cap > 20)) {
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
      setDescubriteUncertainty(resp.uncertainty ?? null);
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
    const isNarrowViewport =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(max-width: 767px)").matches;
    if (
      route === "descubrite" &&
      !isMobile &&
      !isNarrowViewport &&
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
    isMobile,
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
      setDescubriteUncertainty(resp.uncertainty ?? null);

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
        setLanesDirty(true);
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
    setDescubriteUncertainty(null);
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
    const laneSets = [lanes].filter((l): l is Lanes => Boolean(l));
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
    options?: { markSeen?: boolean; silent?: boolean; allowToggleOff?: boolean },
  ) => {
    if (!profile) return;
    const result = toggleFilmFeedback(profile.user, feedbackHistory, film, kind, {
      markSeen: options?.markSeen ?? true,
      allowToggleOff: options?.allowToggleOff ?? true,
    });
    const updatedUser = result.user;
    const nextHistory = result.history;
    setFeedbackHistory(nextHistory);
    saveFeedbackHistory(nextHistory.length > 0 ? nextHistory : null);

    // If newly marked as disliked or seen, remove from Mi lista cleanly.
    if (result.action === "applied" && (kind === "dislike" || options?.markSeen !== false)) {
      const nextWishlist = wishlistFilms.filter((w) => w.tconst !== film.tconst);
      if (nextWishlist.length !== wishlistFilms.length) {
        setWishlistFilms(nextWishlist);
        saveWishlistFilms(nextWishlist);
      }
    }

    const optimisticProfile: ProfileView = { ...profile, user: updatedUser };
    setProfile(optimisticProfile);
    saveProfileView(optimisticProfile);
    setLanesDirty(true);
    if (!options?.silent && route !== "descubrite") {
      const notice =
        result.action === "reverted"
          ? kind === "like"
            ? `Quitamos «Me gustó» de «${film.title}»`
            : `Quitamos «No me interesa» de «${film.title}»`
          : kind === "like"
            ? `Ajustamos tu algoritmo: más como «${film.title}»`
            : `Ajustamos tu algoritmo: menos como «${film.title}»`;
      setFeedbackPrompt({ film, notice });
    }

    try {
      const refreshed = await getProfileView(updatedUser);
      setProfile(refreshed);
      saveProfileView(refreshed);
    } catch {
      // Optimistic profile already applied; rails stay stable while browsing.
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
          watchlist: profile.user.watchlist.filter((w) => w.tconst !== tconst),
        },
      };
      setProfile(updatedProfile);
      saveProfileView(updatedProfile);
      setLanesDirty(true);
    }
    const nextWishlist = wishlistFilms.filter((w) => w.tconst !== tconst);
    if (nextWishlist.length !== wishlistFilms.length) {
      setWishlistFilms(nextWishlist);
      saveWishlistFilms(nextWishlist);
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
          wasSeenBefore: true,
        });
        setFeedbackHistory(nextHistory);
        saveFeedbackHistory(nextHistory);
      }
      setFeedbackPrompt({ film: found });
    }
  };

  const handleToggleWishlist = (film: FilmCard) => {
    if (!profile) return;
    const { next, added } = toggleWishlistEntry(wishlistFilms, film);
    setWishlistFilms(next);
    saveWishlistFilms(next);

    const today = new Date().toISOString().slice(0, 10);
    const nextWatchlist = added
      ? profile.user.watchlist.some((w) => w.tconst === film.tconst)
        ? profile.user.watchlist
        : [{ tconst: film.tconst, added: today }, ...profile.user.watchlist]
      : profile.user.watchlist.filter((w) => w.tconst !== film.tconst);

    const updatedProfile: ProfileView = {
      ...profile,
      user: {
        ...profile.user,
        watchlist: nextWatchlist,
      },
    };
    setProfile(updatedProfile);
    saveProfileView(updatedProfile);
    setLanes((prev) => {
      if (!prev) return prev;
      if (!added) {
        return {
          ...prev,
          watchlist: prev.watchlist.filter((c) => c.film.tconst !== film.tconst),
        };
      }
      if (prev.watchlist.some((c) => c.film.tconst === film.tconst)) {
        return prev;
      }
      const existingCard =
        prev.optimal.find((c) => c.film.tconst === film.tconst) ??
        prev.off_radar.find((c) => c.film.tconst === film.tconst) ??
        prev.stretch.find((c) => c.film.tconst === film.tconst) ??
        prev.new_releases?.find((c) => c.film.tconst === film.tconst) ??
        (selectedCard?.film.tconst === film.tconst ? selectedCard : null);
      const cardToInsert: RecommendationCard = existingCard ?? {
        film,
        score: 0.5,
        explanation: {
          contributions: {},
          anchors: [],
          contrasts: [],
          consensus_deviation: false,
        },
      };
      return {
        ...prev,
        watchlist: [cardToInsert, ...prev.watchlist],
      };
    });
    if (route !== "descubrite") {
      setFeedbackPrompt({
        film,
        notice: added
          ? `Guardada en Mi lista: «${film.title}»`
          : `Quitada de Mi lista: «${film.title}»`,
      });
    }
  };

  const handleRemoveWishlist = (tconst: string) => {
    const next = wishlistFilms.filter((w) => w.tconst !== tconst);
    setWishlistFilms(next);
    saveWishlistFilms(next);
    if (profile) {
      const updatedProfile: ProfileView = {
        ...profile,
        user: {
          ...profile.user,
          watchlist: profile.user.watchlist.filter((w) => w.tconst !== tconst),
        },
      };
      setProfile(updatedProfile);
      saveProfileView(updatedProfile);
      setLanes((prev) =>
        prev
          ? {
              ...prev,
              watchlist: prev.watchlist.filter((c) => c.film.tconst !== tconst),
            }
          : prev,
      );
    }
  };

  const handleLoadMoreRails = useCallback(async () => {
    const currentProfile = profileRef.current;
    if (!currentProfile || loadingMoreRails || railsK >= 50) return;
    const nextK = Math.min(50, railsK + 10);
    setLoadingMoreRails(true);
    try {
      const activeFilters = hasActiveFilters(filters) ? filters : null;
      const res = await getRecommendations(currentProfile.user, activeFilters, nextK);
      const appendUnique = (
        existing: RecommendationCard[],
        incoming: RecommendationCard[],
      ): RecommendationCard[] => {
        const seenIds = new Set(existing.map((c) => c.film.tconst));
        const extra = incoming.filter((c) => !seenIds.has(c.film.tconst));
        return extra.length > 0 ? [...existing, ...extra] : existing;
      };
      setLanes((prev) =>
        prev
          ? {
              optimal: appendUnique(prev.optimal, res.optimal),
              off_radar: appendUnique(prev.off_radar, res.off_radar),
              stretch: appendUnique(prev.stretch, res.stretch),
              watchlist: prev.watchlist,
              new_releases: appendUnique(prev.new_releases ?? [], res.new_releases ?? []),
            }
          : res,
      );
      setRailsK(nextK);
    } catch {
      // Keep existing rails intact on transient load-more failure
    } finally {
      setLoadingMoreRails(false);
    }
  }, [filters, loadingMoreRails, railsK]);

  const markDescubriteConsumed = useCallback((tconst: string) => {
    discoverySeenRef.current.add(tconst);
    setDescubriteSeenIds((prev) => {
      const next = appendDescubriteSeen(prev, tconst);
      saveDescubriteSeen(next);
      return next;
    });
    setDiscoveryQueue((prev) => prev.filter((item) => item.film.tconst !== tconst));
  }, []);

  const loadMoreDiscovery = useCallback(async () => {
    const currentProfile = profileRef.current;
    if (!currentProfile || discoveryBusy) return;
    setDiscoveryBusy(true);
    setDiscoveryEmpty(false);
    try {
      const excludedIds = new Set<string>([
        ...currentProfile.user.seen,
        ...Object.keys(currentProfile.user.ratings ?? {}),
        ...feedbackHistoryRef.current.map((entry) => entry.tconst),
        ...descubriteSeenIdsRef.current,
        ...Array.from(discoverySeenRef.current),
        ...discoveryQueueRef.current.map((c) => c.film.tconst),
      ]);
      const queryUser: UserVector = {
        ...currentProfile.user,
        seen: Array.from(excludedIds),
      };
      const res = await getRecommendations(queryUser, null, 20);
      const buckets = shuffleInPlace([
        shuffleInPlace(res.optimal),
        shuffleInPlace(res.off_radar),
        shuffleInPlace(res.stretch),
        shuffleInPlace(res.new_releases ?? []),
      ]);
      const fresh: RecommendationCard[] = [];
      const maxLen = Math.max(0, ...buckets.map((b) => b.length));
      for (let i = 0; i < maxLen && fresh.length < 16; i += 1) {
        for (const bucket of buckets) {
          const item = bucket[i];
          if (!item || excludedIds.has(item.film.tconst)) continue;
          excludedIds.add(item.film.tconst);
          fresh.push(item);
          if (fresh.length >= 16) break;
        }
      }
      if (fresh.length > 0) {
        setDiscoveryQueue((prev) => [...prev, ...fresh]);
      } else {
        setDiscoveryEmpty(true);
      }
    } catch {
      setDiscoveryEmpty(true);
    } finally {
      setDiscoveryBusy(false);
    }
  }, [discoveryBusy]);

  useEffect(() => {
    if (route !== "descubrite") {
      setDiscoveryEmpty(false);
    }
  }, [route]);

  useEffect(() => {
    if (
      route === "descubrite" &&
      ((isMobile && hasProfile) || (!isMobile && descubriteDone && hasProfile)) &&
      discoveryQueue.length === 0 &&
      !discoveryBusy &&
      !discoveryEmpty
    ) {
      void loadMoreDiscovery();
    }
  }, [
    route,
    isMobile,
    descubriteDone,
    hasProfile,
    discoveryQueue.length,
    discoveryBusy,
    discoveryEmpty,
    loadMoreDiscovery,
  ]);

  const resetFilters = () => {
    setFilters({});
    setThemeDraft("");
    setActorDraft("");
  };

  const selectTab = (tab: AppNavTab) => {
    if (tab === "explore") navigate("explore");
    else if (tab === "feed") navigate("descubrite");
    else navigate("profile");
  };

  const activeTab: AppNavTab =
    route === "descubrite" ? "feed" : route === "profile" ? "identity" : "explore";

  const displayedLanes = lanes;
  const displayedVector = profile?.user.u;
  const heroCard =
    displayedLanes?.optimal[0] ??
    displayedLanes?.new_releases?.[0] ??
    displayedLanes?.off_radar[0] ??
    null;

  const combinedWishlist = useMemo(() => {
    const ids = new Set(wishlistFilms.map((f) => f.tconst));
    const extras = (lanes?.watchlist ?? [])
      .map((c) => c.film)
      .filter((f) => !ids.has(f.tconst));
    return [...wishlistFilms, ...extras];
  }, [wishlistFilms, lanes?.watchlist]);

  const wishlistIds = useMemo(
    () => new Set(combinedWishlist.map((f) => f.tconst)),
    [combinedWishlist],
  );

  const feedbackMap = useMemo(
    () => Object.fromEntries(feedbackHistory.map((e) => [e.tconst, e.status])) as Record<
      string,
      "seen" | "like" | "dislike"
    >,
    [feedbackHistory],
  );

  const openCopilotPage = useCallback(() => {
    bumpActivity("copilotQueries");
    if (typeof window !== "undefined") {
      window.location.assign("/copiloto");
    }
  }, [bumpActivity]);

  const openFilmModalFromFilm = (film: FilmCard) => {
    const existing = [
      ...(displayedLanes?.optimal ?? []),
      ...(displayedLanes?.new_releases ?? []),
      ...(displayedLanes?.off_radar ?? []),
      ...(displayedLanes?.stretch ?? []),
      ...(displayedLanes?.watchlist ?? []),
      ...discoveryQueue,
    ].find((c) => c.film.tconst === film.tconst);

    if (existing) {
      openDetailCard(existing);
      return;
    }

    const userVec: Vec7 = displayedVector ?? [0, 0, 0, 0, 0, 0, 0];
    const raw = AXES.map((_axis, idx) =>
      Math.max(0, (userVec[idx] ?? 0) * (film.m[idx] ?? 0)),
    );
    const total = raw.reduce((s, v) => s + v, 0);
    const contributions: Record<string, number> = {};
    AXES.forEach((key, idx) => {
      contributions[key] = total > 0 ? Math.round((raw[idx] / total) * 100) : 0;
    });
    openDetailCard({
      film,
      score: 0,
      explanation: {
        contributions,
        anchors: [],
        consensus_deviation: false,
        contrasts: [],
        release: null,
      },
    });
  };

  return (
    <div className="min-h-screen w-full">
      <AppHeader
        activeRoute={route}
        hasProfile={Boolean(profile && isAppRoute)}
        archetypeName={profile?.archetype.name ?? null}
        onNavigate={(target) => navigate(target)}
        filtersOpen={filtersOpen}
        hasActiveFilters={hasActiveFilters(filters)}
        onToggleFilters={() => setFiltersOpen((o) => !o)}
        onOpenCopilot={openCopilotPage}
        onOpenSurprise={openSurpriseModal}
        wishlistCount={combinedWishlist.length}
        onOpenWishlist={() => setWishlistOpen(true)}
        hideOnMobile={route === "onboarding" || route === "descubrite"}
        onSelectSearchFilm={openFilmModalFromFilm}
        username={authSession?.username ?? null}
        onOpenAccount={() => setAccountOpen(true)}
      />

      {route === "explore" && profile && filtersOpen && (
        <div
          aria-label="Barra de filtros"
          className="sticky top-16 z-40 w-full border-b shadow-md backdrop-blur-md"
          style={{
            backgroundColor: "color-mix(in srgb, var(--color-surface) 96%, transparent)",
            borderColor: "var(--color-border)",
          }}
        >
          <div className="mx-auto w-full max-w-[1600px] space-y-3 px-4 py-4 sm:px-8 lg:px-10">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span
                className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wide"
                style={{ color: "var(--color-text-muted)" }}
              >
                <Filter className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                Filtrar carriles
              </span>
              <div className="flex items-center gap-3">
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
                <button
                  type="button"
                  onClick={() => setFiltersOpen(false)}
                  aria-label="Cerrar filtros"
                  className="inline-flex items-center gap-1 border px-2.5 py-1 text-xs font-medium"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  <X className="h-3.5 w-3.5" />
                  Cerrar
                </button>
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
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
                <span style={{ color: "var(--color-text-muted)" }}>Actor / Actriz</span>
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    value={actorDraft}
                    onChange={(e) => setActorDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        const clean = actorDraft.trim();
                        setFilters((prev) => ({
                          ...prev,
                          actors: clean ? [clean] : [],
                        }));
                      }
                    }}
                    placeholder="Ej. Ricardo Darín..."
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
                    onClick={() => {
                      const clean = actorDraft.trim();
                      setFilters((prev) => ({ ...prev, actors: clean ? [clean] : [] }));
                    }}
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
        </div>
      )}

      {errorMsg && (
        <div className="mx-auto w-full max-w-[1600px] px-4 pt-4 sm:px-8 lg:px-10">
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
        </div>
      )}

      {route === "onboarding" && (
        <div className="mx-auto w-full max-w-[1600px] px-4 py-4 sm:px-8 lg:px-10">
          {onboardingPhase === "duels" && duel ? (
            milestoneStage ? (() => {
              const answeredTotal = bayesState?.asked.length ?? milestoneStage.count;
              const precisionPct = computeRelativeCertaintyPct(duelUncertainty);
              return (
                <section
                  role="region"
                  aria-label={milestoneStage.title}
                  data-testid="coldstart-milestone-card"
                  className="mx-auto my-6 max-w-xl space-y-5 border p-6 sm:my-12 sm:p-8"
                  style={{
                    backgroundColor: "var(--color-surface)",
                    borderColor: "var(--color-border)",
                    borderRadius: "var(--radius-lg)",
                    color: "var(--color-text)",
                  }}
                >
                  <div className="space-y-1.5">
                    <h2
                      className="text-2xl font-semibold tracking-tight sm:text-3xl"
                      style={{ fontFamily: "var(--font-display)" }}
                    >
                      {milestoneStage.title}
                    </h2>
                    <p
                      className="text-xs font-medium tabular-nums sm:text-sm"
                      style={{ color: "var(--color-text-muted)" }}
                    >
                      {milestoneStage.label} · {answeredTotal} duelos respondidos
                    </p>
                  </div>

                  <p className="text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
                    {milestoneStage.description}
                  </p>

                  {precisionPct !== null && (
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs tabular-nums">
                        <span style={{ color: "var(--color-text-muted)" }}>
                          Precisión del perfil
                        </span>
                        <span className="font-semibold" style={{ color: "var(--color-text)" }}>
                          {precisionPct}%
                        </span>
                      </div>
                      <div
                        className="h-1.5 w-full overflow-hidden"
                        style={{
                          backgroundColor: "var(--color-surface-raised)",
                          borderRadius: "var(--radius-sm)",
                        }}
                        role="progressbar"
                        aria-label="Precisión del perfil"
                        aria-valuenow={precisionPct}
                        aria-valuemin={0}
                        aria-valuemax={100}
                      >
                        <div
                          className="h-full transition-all duration-300"
                          style={{
                            width: `${precisionPct}%`,
                            backgroundColor: "var(--color-accent)",
                          }}
                        />
                      </div>
                    </div>
                  )}

                  <div className="flex flex-col gap-2.5 pt-1 sm:flex-row sm:items-center">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void finishColdStart()}
                      className="px-5 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
                      style={{
                        backgroundColor: "var(--color-accent)",
                        color: "var(--color-accent-contrast)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      {busy ? "Armando tu perfil..." : "Ver mis recomendaciones"}
                    </button>

                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        const stageCount = milestoneStage.count;
                        setDismissedMilestones((prev) =>
                          prev.includes(stageCount) ? prev : [...prev, stageCount],
                        );
                        setMilestoneStage(null);
                      }}
                      className="border px-4 py-2.5 text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
                      style={{
                        backgroundColor: "var(--color-surface-raised)",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      {milestoneStage.nextCount
                        ? `Seguir afinando (hasta ${milestoneStage.nextCount})`
                        : "Seguir afinando"}
                    </button>
                  </div>
                </section>
              );
            })() : (
              <BinaryDuelCard
                duel={duel}
                busy={busy}
                onAnswer={handleAnswer}
                axesMeta={axesMeta}
                onGoHome={() => navigate("landing")}
                onOpenImport={() => navigate("import")}
                answeredCount={bayesState?.asked.length ?? 0}
                uncertainty={duelUncertainty}
                onFinish={() => void finishColdStart()}
                minToFinish={profile ? 1 : COLD_START_MIN_DUELS}
              />
            )
          ) : (
            <ColdStartFavoritesStep
              selected={coldStartFavorites}
              busy={busy}
              onSelectedChange={(nextFavs) => {
                setColdStartFavorites(nextFavs);
                coldStartFavoritesRef.current = nextFavs;
                saveColdStartFavorites(nextFavs);
              }}
              onContinue={(favs) => void beginColdStartDuels(favs)}
              onSkip={() => void beginColdStartDuels([])}
              onGoHome={() => navigate("landing")}
              onOpenImport={() => navigate("import")}
            />
          )}
        </div>
      )}

      {route === "import" && (
        <div className="mx-auto w-full max-w-[1600px] px-4 py-4 sm:px-8 lg:px-10">
          <ZipDropzone
            onSuccess={handleImportSuccess}
            onStartColdStart={openColdStartFavorites}
            onBack={() => navigate(profile ? "explore" : "landing")}
          />
        </div>
      )}

      {isAppRoute && profile && axesMeta.length > 0 && (
        <div className="w-full pb-20 md:pb-6">
          {route === "profile" && (
            <div className="mx-auto w-full max-w-[1600px] px-4 py-5 sm:px-8 lg:px-10">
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
                metrics={accountDerived.metrics}
                wishlistFilms={combinedWishlist}
                onOpenFilm={openFilmModalFromFilm}
                onRemoveWishlist={handleRemoveWishlist}
              />
            </div>
          )}

          {route === "descubrite" && (
            <div className="mx-auto w-full max-w-[1600px] px-4 py-4 sm:px-8 lg:px-10">
              {isMobile ? (
                <DiscoveryCardDeck
                  items={discoveryQueue}
                  axesMeta={axesMeta}
                  loading={discoveryBusy}
                  isInWishlist={(id) => wishlistIds.has(id)}
                  onLike={(film, watched) => {
                    markDescubriteConsumed(film.tconst);
                    void handleFilmFeedback(film, "like", {
                      markSeen: watched,
                      silent: true,
                      allowToggleOff: false,
                    });
                  }}
                  onDislike={(film) => {
                    markDescubriteConsumed(film.tconst);
                    void handleFilmFeedback(film, "dislike", {
                      markSeen: true,
                      silent: true,
                      allowToggleOff: false,
                    });
                  }}
                  onToggleWishlist={handleToggleWishlist}
                  onSkip={(tconst) => {
                    markDescubriteConsumed(tconst);
                  }}
                  onOpenDetail={setSelectedCard}
                  onNeedMore={() => void loadMoreDiscovery()}
                  onGoExplore={() => navigate("explore")}
                />
              ) : descubriteDuel ? (
                <BinaryDuelCard
                  duel={descubriteDuel}
                  busy={descubriteBusy}
                  onAnswer={handleDescubriteAnswer}
                  axesMeta={axesMeta}
                  mode="descubrite"
                  hideMobileNav
                  uncertainty={descubriteUncertainty}
                />
              ) : descubriteDone ? (
                <section
                  aria-label="Descubrite terminado"
                  className="mx-auto flex h-[calc(100dvh-6.25rem)] max-h-[calc(100dvh-6.25rem)] max-w-2xl flex-col items-center justify-center gap-4 border p-6 text-center"
                  style={{
                    backgroundColor: "var(--color-surface)",
                    borderColor: "var(--color-border)",
                    borderRadius: "var(--radius-lg)",
                  }}
                >
                  <Compass className="h-8 w-8" style={{ color: "var(--color-accent)" }} />
                  <h2
                    className="text-2xl font-semibold tracking-tight"
                    style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
                  >
                    ¡Terminaste!
                  </h2>
                  <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                    Ya calibramos tu perfil con estos duelos. Andá a Explorar para ver tus recomendaciones actualizadas.
                  </p>
                  <div className="flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      type="button"
                      onClick={() => navigate("explore")}
                      className="px-5 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-accent)",
                        color: "var(--color-accent-contrast)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      Ir a Explorar
                    </button>
                    <button
                      type="button"
                      onClick={restartDescubriteDuels}
                      className="border px-4 py-2 text-sm font-medium"
                      style={{
                        backgroundColor: "transparent",
                        borderColor: "var(--color-border)",
                        color: "var(--color-text-muted)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      Reiniciar duelos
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
              )}
            </div>
          )}

          {route === "explore" && (
            <section className="w-full space-y-6" aria-label="Recomendaciones">
              {/* Full-bleed 100vw streaming hero flush beneath header */}
              {heroCard && (
                <StreamingHero
                  card={heroCard}
                  axesMeta={axesMeta}
                  onOpenDetail={openDetailCard}
                  onOpenTrailerFeed={() => navigate("descubrite")}
                  onMarkSeen={handleMarkSeen}
                  onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                  onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
                  feedbackStatus={feedbackMap[heroCard.film.tconst]}
                  inWishlist={wishlistIds.has(heroCard.film.tconst)}
                  onToggleWishlist={handleToggleWishlist}
                />
              )}

              <div className="mx-auto w-full max-w-[1600px] space-y-8 px-4 sm:px-8 lg:px-10">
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
                    onSelectCard={openDetailCard}
                    laneKey="optimal"
                    onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                    onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
                    wishlistIds={wishlistIds}
                    onToggleWishlist={handleToggleWishlist}
                    feedbackMap={feedbackMap}
                    emptyMessage="Ninguna película de tu zona óptima cumple todos los filtros activos."
                    onLoadMore={() => void handleLoadMoreRails()}
                    loadingMore={loadingMoreRails}
                  />

                  {(displayedLanes.new_releases?.length ?? 0) > 0 && (
                    <RecommendationRail
                      title="Estrenos para vos"
                      subtitle="Películas de 2023 en adelante combinando familiaridad con tu equipo favorito y perfil."
                      items={displayedLanes.new_releases ?? []}
                      axesMeta={axesMeta}
                      onSelectCard={openDetailCard}
                      laneKey="new_releases"
                      onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                      onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
                      wishlistIds={wishlistIds}
                      onToggleWishlist={handleToggleWishlist}
                      feedbackMap={feedbackMap}
                      onLoadMore={() => void handleLoadMoreRails()}
                      loadingMore={loadingMoreRails}
                    />
                  )}

                  <RecommendationRail
                    title="Fuera de tu Radar"
                    subtitle="Obras menos masivas que tu mediana habitual, en décadas y géneros que exploraste menos."
                    items={displayedLanes.off_radar}
                    axesMeta={axesMeta}
                    onSelectCard={openDetailCard}
                    laneKey="off_radar"
                    onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                    onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
                    wishlistIds={wishlistIds}
                    onToggleWishlist={handleToggleWishlist}
                    feedbackMap={feedbackMap}
                    emptyMessage="No quedaron joyas ocultas bajo los filtros actuales."
                    onLoadMore={() => void handleLoadMoreRails()}
                    loadingMore={loadingMoreRails}
                  />

                  <RecommendationRail
                    title="Un Paso Afuera"
                    subtitle="Comparten dos rasgos fuertes con vos y contradicen al menos uno a propósito, sin bajar la vara."
                    items={displayedLanes.stretch}
                    axesMeta={axesMeta}
                    onSelectCard={openDetailCard}
                    laneKey="stretch"
                    onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                    onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
                    wishlistIds={wishlistIds}
                    onToggleWishlist={handleToggleWishlist}
                    feedbackMap={feedbackMap}
                    emptyMessage="Ninguna película cumple la regla de contraste con tus filtros o con un perfil casi neutro: no rellenamos este carril con más de lo mismo."
                    onLoadMore={() => void handleLoadMoreRails()}
                    loadingMore={loadingMoreRails}
                  />

                  {(displayedLanes.watchlist.length > 0 || unmatchedWatchlist.length > 0) && (
                    <RecommendationRail
                      title="Tu Watchlist Ordenada"
                      subtitle="Tus pendientes priorizados por afinidad y por lo que agregaste más recientemente."
                      items={displayedLanes.watchlist}
                      axesMeta={axesMeta}
                      onSelectCard={openDetailCard}
                      laneKey="watchlist"
                      onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
                      onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
                      wishlistIds={wishlistIds}
                      onToggleWishlist={handleToggleWishlist}
                      feedbackMap={feedbackMap}
                      unmatchedTitles={unmatchedWatchlist}
                    />
                  )}
                </div>
              )}
              </div>
            </section>
          )}

          {pilotEnabled && (
            <div className="mx-auto w-full max-w-[1600px] px-4 sm:px-8 lg:px-10">
              <PilotPanel profile={profile} lanes={displayedLanes} />
            </div>
          )}

          <MobileBottomNav
            variant="app"
            activeTab={activeTab}
            onSelectTab={selectTab}
            onOpenCopilot={openCopilotPage}
            onOpenSurprise={openSurpriseModal}
          />
        </div>
      )}

      {isAppRoute && profile && axesMeta.length === 0 && !errorMsg && (
        <div className="mx-auto w-full max-w-[1600px] px-4 py-4 sm:px-8 lg:px-10">
          <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
            Cargando etiquetas de los ejes...
          </p>
        </div>
      )}

      {route === "landing" && (
        <div className="mx-auto w-full max-w-[1600px] px-4 py-4 sm:px-8 lg:px-10">
          <LandingView
            axesMeta={axesMeta}
            hasSavedProfile={Boolean(profile)}
            busy={busy}
            onStartColdStart={openColdStartFavorites}
            onOpenImport={() => navigate("import")}
            onContinueExplore={() => navigate("explore")}
          />
        </div>
      )}

      {profile && (
        <>
          <SurpriseModal
            open={surpriseOpen}
            user={profile.user}
            filters={filters}
            axesMeta={axesMeta}
            onClose={() => setSurpriseOpen(false)}
            onMarkSeen={handleMarkSeen}
            onOpenDetail={(card) => openDetailCard(card)}
            onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
            onDislikeFilm={(film) => void handleFilmFeedback(film, "dislike")}
            isInWishlist={(id) => wishlistIds.has(id)}
            onToggleWishlist={handleToggleWishlist}
          />

          <WishlistDrawer
            open={wishlistOpen}
            items={combinedWishlist}
            onClose={() => setWishlistOpen(false)}
            onOpenFilm={(film) => {
              setWishlistOpen(false);
              openFilmModalFromFilm(film);
            }}
            onRemove={handleRemoveWishlist}
            onMarkSeen={handleMarkSeen}
            onLikeFilm={(film) => void handleFilmFeedback(film, "like")}
          />
        </>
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
          getFeedbackStatus={(id) => feedbackMap[id]}
          isInWishlist={(id) => wishlistIds.has(id)}
          onToggleWishlist={handleToggleWishlist}
        />
      )}

      {feedbackPrompt && profile && route !== "descubrite" && (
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
            <div className="flex flex-wrap items-center gap-2.5">
              <p className="text-xs font-medium sm:text-sm">{feedbackPrompt.notice}</p>
              {route === "explore" && lanesDirty && (
                <button
                  type="button"
                  onClick={() => {
                    setLanesDirty(false);
                    setRailsRefreshNonce((n) => n + 1);
                    setFeedbackPrompt(null);
                  }}
                  className="border px-2.5 py-1 text-[11px] font-semibold"
                  style={{
                    backgroundColor: "var(--color-surface-raised)",
                    borderColor: "var(--color-accent)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  Actualizar filas
                </button>
              )}
            </div>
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
      <AccountModal
        open={accountOpen}
        username={authSession?.username ?? null}
        syncStatus={syncStatus}
        localState={currentAccountPayload}
        onClose={() => setAccountOpen(false)}
        onAuthSuccess={handleAuthSuccess}
        onLogout={handleLogout}
        onManualSync={handleManualSync}
      />
    </div>
  );
}
