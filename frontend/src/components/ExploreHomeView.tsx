"use client";

import {
  Bookmark,
  BookmarkCheck,
  ChevronRight,
  Compass,
  Eye,
  Film,
  Heart,
  Maximize2,
  MessageSquare,
  Play,
  SkipForward,
  ThumbsDown,
  X,
} from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { getFilmDetail } from "@/lib/api";
import {
  getCopilotStoreState,
  hydrateCopilotStore,
  subscribeCopilotStore,
} from "@/lib/copilotStore";
import { loadOnboardingResult } from "@/lib/storage";
import {
  getUserLibraryState,
  hydrateUserLibrary,
  setFilmFeedback,
  subscribeUserLibrary,
  toggleSavedFilm,
} from "@/lib/userLibraryStore";
import {
  AXES,
  type AxisMeta,
  type ConsolidatedTopicResult,
  type FilmCard,
  type FilmDetail,
  type OnboardingConsolidateResponse,
  type RecommendationCard,
} from "@/lib/types";
import { useButterflyIdentity } from "@/lib/useButterflyIdentity";
import { CopilotChatView } from "./CopilotChatView";
import { FilmDetailModal } from "./FilmDetailModal";
import { FilmPoster } from "./FilmPoster";
import { LetteButterfly } from "./LetteButterfly";
import { LetteMetamorphosisLoader } from "./LetteMetamorphosisLoader";

type ExploreTab = "lanes" | "interact";

interface InteractItem {
  film: FilmCard;
  reason: string;
  topicTitle: string;
}

const DEFAULT_AXES_META: AxisMeta[] = [
  { key: "artifice", pos_label: "Artificio / Formalismo", neg_label: "Naturalismo Observacional" },
  { key: "myth", pos_label: "Gravedad Mítica / Trascendencia", neg_label: "Materialismo / Escepticismo" },
  { key: "traction", pos_label: "Ingeniería / Tracción Narrativa", neg_label: "Deriva / Atmósfera" },
  { key: "opacity", pos_label: "Sugerencia / Opacidad", neg_label: "Claridad / Dialéctica Explícita" },
  { key: "catharsis", pos_label: "Catarsis / Pulso Emocional", neg_label: "Contención / Lucidez Analítica" },
  { key: "ludic", pos_label: "Lúdico / Irónico", neg_label: "Solemnidad / Gravedad" },
  { key: "epic", pos_label: "Escala Épica / Espectáculo", neg_label: "Escala Íntima / Cámara" },
];

function buildModalCard(film: FilmCard): RecommendationCard {
  const contributions: Record<string, number> = {};
  AXES.forEach((key) => {
    contributions[key] = 0;
  });
  return {
    film,
    score: 0,
    explanation: {
      contributions,
      anchors: [],
      consensus_deviation: false,
      contrasts: [],
      release: null,
    },
  };
}

function extractFilmReason(film: FilmCard, topic: ConsolidatedTopicResult): string {
  const lines = (topic.reply || "").split(/\r?\n/);
  const tcLower = film.tconst.toLowerCase();
  const titleLower = film.title.toLowerCase();
  for (const line of lines) {
    const low = line.toLowerCase();
    if (low.includes(tcLower) || low.includes(titleLower)) {
      const cleaned = line
        .replace(/\[\[film:tt\d{5,10}\|([^\[\]|]+?)\]\]/gi, "$1")
        .replace(/^[-*\d.\s]+/, "")
        .replace(/\*\*/g, "")
        .trim();
      if (cleaned.length > 0) {
        return cleaned.length > 150 ? `${cleaned.slice(0, 147).trim()}…` : cleaned;
      }
    }
  }
  if (topic.anchor_titles.length > 0 && topic.keywords.length > 0) {
    return `Afinidad con ${topic.anchor_titles[0]} · ${topic.keywords.slice(0, 2).join(", ")}`;
  }
  if (topic.keywords.length > 0) {
    return `Por ${topic.keywords.slice(0, 3).join(", ")} · ${topic.title}`;
  }
  return `Relacionada con ${topic.anchor_titles.slice(0, 2).join(" y ")}`;
}

function topicFilmList(topic: ConsolidatedTopicResult): FilmCard[] {
  const out: FilmCard[] = [];
  const seen = new Set<string>();
  const primary = topic.recommendations ?? [];
  if (primary.length > 0) {
    for (const f of primary) {
      if (!seen.has(f.tconst)) {
        seen.add(f.tconst);
        out.push(f);
      }
    }
    return out;
  }
  for (const f of Object.values(topic.films ?? {})) {
    if (!seen.has(f.tconst)) {
      seen.add(f.tconst);
      out.push(f);
    }
  }
  return out;
}

export function ExploreHomeView() {
  const copilotState = useSyncExternalStore(
    subscribeCopilotStore,
    getCopilotStoreState,
    getCopilotStoreState,
  );
  const library = useSyncExternalStore(
    subscribeUserLibrary,
    getUserLibraryState,
    getUserLibraryState,
  );
  const butterflyIdentity = useButterflyIdentity();

  const [tab, setTab] = useState<ExploreTab>("lanes");
  const [onboardingResult, setOnboardingResult] =
    useState<OnboardingConsolidateResponse | null>(null);
  const [hydratedStorage, setHydratedStorage] = useState(false);
  const [mobileChatOpen, setMobileChatOpen] = useState(false);
  const [selectedCard, setSelectedCard] = useState<RecommendationCard | null>(null);

  const [heroDetail, setHeroDetail] = useState<FilmDetail | null>(null);
  const [interactQueue, setInteractQueue] = useState<InteractItem[]>([]);
  const [interactIdx, setInteractIdx] = useState(0);
  const [interactDetail, setInteractDetail] = useState<FilmDetail | null>(null);
  const [loadingInteractDetail, setLoadingInteractDetail] = useState(false);
  const [showInteractTrailer, setShowInteractTrailer] = useState(false);

  useEffect(() => {
    hydrateCopilotStore();
    hydrateUserLibrary();
    setOnboardingResult(loadOnboardingResult());
    setHydratedStorage(true);
  }, []);

  useEffect(() => {
    if (!mobileChatOpen || typeof document === "undefined") return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = prevOverflow;
    };
  }, [mobileChatOpen]);

  // Refresh stored onboarding result once an in-flight copilot onboarding finishes
  useEffect(() => {
    if (!copilotState.busy) {
      const latest = loadOnboardingResult();
      if (latest) {
        setOnboardingResult(latest);
      }
    }
  }, [copilotState.busy, copilotState.messages.length]);

  const topics = useMemo(() => onboardingResult?.topics ?? [], [onboardingResult]);

  const heroEntry = useMemo(() => {
    for (const topic of topics) {
      const list = topicFilmList(topic);
      if (list.length > 0) {
        return {
          film: list[0],
          topic,
          reason: extractFilmReason(list[0], topic),
        };
      }
    }
    return null;
  }, [topics]);

  useEffect(() => {
    if (!heroEntry?.film.tconst) {
      setHeroDetail(null);
      return;
    }
    let cancelled = false;
    getFilmDetail(heroEntry.film.tconst)
      .then((res) => {
        if (!cancelled) setHeroDetail(res);
      })
      .catch(() => {
        if (!cancelled) setHeroDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [heroEntry?.film.tconst]);

  const topicsSignature = useMemo(
    () =>
      topics
        .map(
          (t) =>
            `${t.id}:${topicFilmList(t)
              .map((f) => f.tconst)
              .join(",")}`,
        )
        .join("|"),
    [topics],
  );

  // Seed/refresh interactive deck whenever consolidated topics change
  useEffect(() => {
    if (topics.length === 0) return;
    const seeded: InteractItem[] = [];
    const seen = new Set<string>();
    for (const topic of topics) {
      for (const film of topicFilmList(topic)) {
        if (seen.has(film.tconst)) continue;
        seen.add(film.tconst);
        seeded.push({
          film,
          reason: extractFilmReason(film, topic),
          topicTitle: topic.title,
        });
      }
    }
    setInteractQueue(seeded);
    setInteractIdx(0);
  }, [topics, topicsSignature]);

  const currentInteract = interactQueue[interactIdx] ?? null;

  useEffect(() => {
    if (tab !== "interact" || !currentInteract) return;
    let cancelled = false;
    setLoadingInteractDetail(true);
    setShowInteractTrailer(false);
    setInteractDetail(null);
    getFilmDetail(currentInteract.film.tconst)
      .then((res) => {
        if (!cancelled) setInteractDetail(res);
      })
      .catch(() => {
        if (!cancelled) setInteractDetail(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingInteractDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [tab, currentInteract]);

  const isSaved = useCallback(
    (tconst: string) => library.saved.some((item) => item.tconst === tconst),
    [library.saved],
  );
  const getFeedback = useCallback(
    (tconst: string) => library.watched[tconst]?.status,
    [library.watched],
  );

  const advanceInteract = useCallback(
    (likeSeed?: FilmDetail | null) => {
      if (likeSeed?.similar_films?.length) {
        setInteractQueue((prev) => {
          const existing = new Set(prev.map((item) => item.film.tconst));
          const extra: InteractItem[] = [];
          for (const sim of likeSeed.similar_films ?? []) {
            if (existing.has(sim.tconst) || library.watched[sim.tconst]) continue;
            existing.add(sim.tconst);
            extra.push({
              film: sim,
              reason: `Afinidad directa con ${likeSeed.title} (${likeSeed.year})`,
              topicTitle: "Por lo que te gustó recién",
            });
          }
          return extra.length > 0 ? [...prev, ...extra] : prev;
        });
      }
      setInteractIdx((prev) => prev + 1);
      setShowInteractTrailer(false);
    },
    [library.watched],
  );

  const handleInteractLike = () => {
    if (!currentInteract) return;
    setFilmFeedback(currentInteract.film, "like");
    advanceInteract(interactDetail);
  };

  const handleInteractSeen = () => {
    if (!currentInteract) return;
    setFilmFeedback(currentInteract.film, "seen");
    advanceInteract(null);
  };

  const handleInteractDislike = () => {
    if (!currentInteract) return;
    setFilmFeedback(currentInteract.film, "dislike");
    advanceInteract(null);
  };

  const handleInteractSave = () => {
    if (!currentInteract) return;
    toggleSavedFilm(currentInteract.film);
  };

  const heroArtwork =
    heroDetail?.backdrop_url ??
    heroDetail?.poster_url ??
    heroEntry?.film.poster_url ??
    null;

  return (
    <div
      className="min-h-[calc(100vh-4rem)] w-full overflow-x-clip px-4 py-6 sm:px-8 lg:px-10"
      style={{ backgroundColor: "var(--color-background)" }}
    >
      <div className="mx-auto w-full max-w-[1600px]">
        {/* Sub-navigation bar: Para vos (streaming + chat) | Interactuar (deck + trailers) */}
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
          <div
            role="tablist"
            aria-label="Modo de exploración"
            className="inline-flex gap-1 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] p-1"
          >
            <button
              type="button"
              role="tab"
              aria-selected={tab === "lanes"}
              onClick={() => setTab("lanes")}
              className="inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-xs font-semibold transition-colors sm:text-sm"
              style={{
                backgroundColor:
                  tab === "lanes" ? "var(--color-accent)" : "transparent",
                color:
                  tab === "lanes"
                    ? "var(--color-accent-contrast)"
                    : "var(--color-text-muted)",
              }}
            >
              <Film className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Para vos</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "interact"}
              onClick={() => setTab("interact")}
              className="inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-xs font-semibold transition-colors sm:text-sm"
              style={{
                backgroundColor:
                  tab === "interact" ? "var(--color-accent)" : "transparent",
                color:
                  tab === "interact"
                    ? "var(--color-accent-contrast)"
                    : "var(--color-text-muted)",
              }}
            >
              <Compass className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Interactuar</span>
            </button>
          </div>

          <div className="flex items-center gap-2">
            {butterflyIdentity.totalSignals > 0 && (
              <Link
                href="/perfil"
                title={`Tu mariposa · ${butterflyIdentity.stageLabel} (${butterflyIdentity.totalSignals} señales)`}
                className="hidden items-center gap-2 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-3 py-1 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)] sm:inline-flex"
              >
                <LetteButterfly
                  identity={butterflyIdentity}
                  animatedWings={false}
                  className="h-6 w-8 shrink-0"
                />
                <span>{butterflyIdentity.stageLabel}</span>
              </Link>
            )}
            <button
              type="button"
              onClick={() => setMobileChatOpen((prev) => !prev)}
              aria-expanded={mobileChatOpen}
              className="inline-flex items-center gap-1.5 rounded-full bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-accent-contrast)] lg:hidden"
            >
              <MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{mobileChatOpen ? "Ocultar Copiloto" : "Abrir Copiloto"}</span>
            </button>
          </div>
        </div>

        {/* STREAMING + EMBEDDED COPILOT */}
        {tab === "lanes" && (
          <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_380px] xl:grid-cols-[minmax(0,1fr)_420px] lg:items-start">
            <div className="min-w-0 space-y-8">
              {/* Loading state while consolidating */}
              {copilotState.busy &&
              (topics.length === 0 ||
                copilotState.statusText.toLowerCase().includes("tópico")) ? (
                <LetteMetamorphosisLoader
                  variant="inline"
                  identity={butterflyIdentity}
                  label="Armando tus recomendaciones automáticas..."
                  sublabel="Lette está absorbiendo tus gustos y buscando películas reales en el catálogo."
                />
              ) : hydratedStorage && topics.length === 0 ? (
                <div className="rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)] p-7">
                  <h1
                    className="text-2xl font-semibold tracking-tight text-[var(--color-text)]"
                    style={{ fontFamily: "var(--font-display)" }}
                  >
                    Todavía no calibraste tus carriles
                  </h1>
                  <p className="mt-2 max-w-[58ch] text-sm text-[var(--color-text-muted)]">
                    Elegí 3 géneros y un par de películas ancla (o subí tu Letterboxd) para ver recomendaciones automáticas acá, o hablá directo con el Copiloto.
                  </p>
                  <div className="mt-5 flex flex-wrap gap-3">
                    <Link
                      href="/onboarding"
                      className="rounded-full bg-[var(--color-accent)] px-5 py-2.5 text-xs font-semibold text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)]"
                    >
                      Calibrar en 2 pasos
                    </Link>
                    <Link
                      href="/onboarding?mode=expert"
                      className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-5 py-2.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)]"
                    >
                      Traer Letterboxd
                    </Link>
                  </div>
                </div>
              ) : (
                <>
                  {/* Hero Recommendation (compact & clickable) */}
                  {heroEntry && (
                    <section
                      aria-label="Recomendación destacada para vos"
                      onClick={() => setSelectedCard(buildModalCard(heroEntry.film))}
                      className="relative cursor-pointer overflow-hidden rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)] transition-shadow hover:border-[var(--color-lette-orange)] hover:shadow-md"
                    >
                      <div className="grid sm:grid-cols-[200px_minmax(0,1fr)] md:grid-cols-[230px_minmax(0,1fr)]">
                        <div className="relative h-[150px] overflow-hidden bg-[var(--color-surface-raised)] sm:h-full sm:max-h-[195px]">
                          {heroArtwork ? (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img
                              src={heroArtwork}
                              alt={`Escena de ${heroEntry.film.title}`}
                              referrerPolicy="no-referrer"
                              className="h-full w-full object-cover"
                            />
                          ) : (
                            <div className="flex h-full items-center justify-center p-4">
                              <FilmPoster film={heroEntry.film} compact className="max-w-[105px]" />
                            </div>
                          )}
                          <div
                            aria-hidden="true"
                            className="pointer-events-none absolute inset-0"
                            style={{
                              background:
                                "linear-gradient(to top, rgba(23,22,20,0.8) 0%, rgba(23,22,20,0.16) 60%, transparent 100%)",
                            }}
                          />
                          <div className="absolute right-3 bottom-3 left-3 flex flex-wrap items-center gap-1.5">
                            <span
                              className="max-w-full truncate rounded-full border px-2.5 py-0.5 text-[11px] font-semibold backdrop-blur-sm"
                              style={{
                                backgroundColor: "var(--color-media-pill-bg)",
                                borderColor: "var(--color-media-pill-border)",
                                color: "var(--color-media-text)",
                              }}
                            >
                              {heroEntry.topic.title}
                            </span>
                          </div>
                        </div>

                        <div className="flex flex-col justify-between gap-3 p-4 sm:p-5">
                          <div className="space-y-1.5">
                            <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--color-text-muted)]">
                              <span className="tabular-nums font-semibold text-[var(--color-lette-orange-text)]">
                                Destacada para vos
                              </span>
                              <span>·</span>
                              <span className="tabular-nums">
                                {heroEntry.film.year} · IMDb{" "}
                                {heroEntry.film.average_rating.toFixed(1)}
                              </span>
                            </div>
                            <h2
                              className="text-xl leading-tight font-semibold tracking-tight text-[var(--color-text)] sm:text-2xl"
                              style={{ fontFamily: "var(--font-display)" }}
                            >
                              {heroEntry.film.title}
                            </h2>
                            <p className="line-clamp-2 text-sm leading-relaxed text-[var(--color-text)]">
                              {heroEntry.reason}
                            </p>
                          </div>

                          <div className="flex flex-wrap items-center gap-2 pt-1">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setSelectedCard(buildModalCard(heroEntry.film));
                              }}
                              className="inline-flex items-center gap-1.5 rounded-full bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)]"
                            >
                              <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                              <span>Ver tráiler y ficha</span>
                            </button>

                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                toggleSavedFilm(heroEntry.film);
                              }}
                              aria-pressed={isSaved(heroEntry.film.tconst)}
                              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-3 py-1.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)]"
                            >
                              {isSaved(heroEntry.film.tconst) ? (
                                <>
                                  <BookmarkCheck className="h-3.5 w-3.5 text-[var(--color-lette-orange-text)]" />
                                  <span>Guardada</span>
                                </>
                              ) : (
                                <>
                                  <Bookmark className="h-3.5 w-3.5" />
                                  <span>Guardar</span>
                                </>
                              )}
                            </button>

                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setFilmFeedback(heroEntry.film, "like");
                              }}
                              aria-pressed={getFeedback(heroEntry.film.tconst) === "like"}
                              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-3 py-1.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)]"
                            >
                              <Heart
                                className={`h-3.5 w-3.5 ${
                                  getFeedback(heroEntry.film.tconst) === "like"
                                    ? "fill-[var(--color-lette-orange)] text-[var(--color-lette-orange)]"
                                    : ""
                                }`}
                              />
                              <span>Me gustó</span>
                            </button>

                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setFilmFeedback(heroEntry.film, "seen");
                              }}
                              aria-pressed={getFeedback(heroEntry.film.tconst) === "seen"}
                              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-3 py-1.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)]"
                            >
                              <Eye className="h-3.5 w-3.5" />
                              <span>Ya la vi</span>
                            </button>
                          </div>
                        </div>
                      </div>
                    </section>
                  )}

                  {/* Streaming lanes per consolidated topic */}
                  {topics.map((topic) => {
                    const films = topicFilmList(topic);
                    if (films.length === 0) return null;
                    return (
                      <section key={topic.id} className="space-y-3.5">
                        <div className="flex flex-wrap items-end justify-between gap-2">
                          <div>
                            <h2
                              className="text-xl font-semibold tracking-tight text-[var(--color-text)] sm:text-2xl"
                              style={{ fontFamily: "var(--font-display)" }}
                            >
                              {topic.title}
                            </h2>
                            <p className="text-xs text-[var(--color-text-muted)]">
                              Por tus anclas: {topic.anchor_titles.join(" · ")}
                            </p>
                          </div>
                          {topic.keywords.length > 0 && (
                            <div className="flex flex-wrap gap-1.5">
                              {topic.keywords.slice(0, 4).map((kw) => (
                                <span
                                  key={`${topic.id}-${kw}`}
                                  className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-0.5 text-[11px] text-[var(--color-text-muted)]"
                                  style={{ fontFamily: "var(--font-mono)" }}
                                >
                                  {kw}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>

                        <div className="flex gap-4 overflow-x-auto pb-2 snap-x">
                          {films.map((film) => {
                            const saved = isSaved(film.tconst);
                            const feedback = getFeedback(film.tconst);
                            const reason = extractFilmReason(film, topic);
                            return (
                              <article
                                key={`${topic.id}-${film.tconst}`}
                                onClick={() => setSelectedCard(buildModalCard(film))}
                                className="flex w-[220px] shrink-0 cursor-pointer snap-start flex-col justify-between rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-3 transition-shadow hover:border-[var(--color-lette-orange)] hover:shadow-md sm:w-[238px]"
                              >
                                <div>
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setSelectedCard(buildModalCard(film));
                                    }}
                                    className="group w-full text-left"
                                  >
                                    <FilmPoster film={film} compact />
                                    <p className="mt-2.5 line-clamp-1 text-sm font-semibold text-[var(--color-text)] transition-colors group-hover:text-[var(--color-lette-orange-text)]">
                                      {film.title}
                                    </p>
                                    <p className="tabular-nums text-[11px] text-[var(--color-text-muted)]">
                                      {film.year} · IMDb {film.average_rating.toFixed(1)}
                                    </p>
                                  </button>

                                  <p className="mt-2 line-clamp-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
                                    {reason}
                                  </p>
                                </div>

                                <div className="mt-3 flex items-center justify-between gap-1.5 border-t border-[var(--color-border)] pt-2.5">
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      toggleSavedFilm(film);
                                    }}
                                    aria-label={saved ? `Quitar ${film.title} de guardadas` : `Guardar ${film.title}`}
                                    aria-pressed={saved}
                                    className="inline-flex items-center gap-1 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text)] hover:border-[var(--color-lette-orange)]"
                                  >
                                    {saved ? (
                                      <BookmarkCheck className="h-3 w-3 text-[var(--color-lette-orange-text)]" />
                                    ) : (
                                      <Bookmark className="h-3 w-3" />
                                    )}
                                    <span>{saved ? "Guardada" : "Guardar"}</span>
                                  </button>

                                  <div className="flex items-center gap-1">
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setFilmFeedback(film, "like");
                                      }}
                                      aria-label={`Me gustó ${film.title}`}
                                      aria-pressed={feedback === "like"}
                                      className="inline-flex h-7 w-7 items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] text-[var(--color-text)] hover:border-[var(--color-lette-orange)]"
                                    >
                                      <Heart
                                        className={`h-3 w-3 ${
                                          feedback === "like"
                                            ? "fill-[var(--color-lette-orange)] text-[var(--color-lette-orange)]"
                                            : ""
                                        }`}
                                      />
                                    </button>
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setFilmFeedback(film, "seen");
                                      }}
                                      aria-label={`Ya vi ${film.title}`}
                                      aria-pressed={feedback === "seen"}
                                      className="inline-flex h-7 w-7 items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] text-[var(--color-text)] hover:border-[var(--color-lette-orange)]"
                                    >
                                      <Eye
                                        className={`h-3 w-3 ${
                                          feedback === "seen"
                                            ? "text-[var(--color-lette-orange-text)]"
                                            : ""
                                        }`}
                                      />
                                    </button>
                                  </div>
                                </div>
                              </article>
                            );
                          })}
                        </div>
                      </section>
                    );
                  })}
                </>
              )}
            </div>

            {/* Fixed/sticky Copilot chat panel on desktop */}
            <aside
              aria-label="Chat del Copiloto integrado"
              className="hidden lg:sticky lg:top-20 lg:flex lg:h-[calc(100dvh-6rem)] lg:max-h-[calc(100dvh-6rem)] lg:flex-col lg:overflow-hidden rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4"
            >
              <div className="mb-2 flex shrink-0 items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[var(--color-text-muted)]">
                  Tu Copiloto en vivo
                </span>
                <Link
                  href="/copiloto"
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--color-border)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-lette-orange)] hover:text-[var(--color-text)]"
                >
                  <Maximize2 className="h-3 w-3" aria-hidden="true" />
                  <span>Pantalla completa</span>
                </Link>
              </div>

              <div className="min-h-0 flex-1 overflow-hidden">
                <CopilotChatView embedded />
              </div>
            </aside>
          </div>
        )}

        {/* INTERACT MODE (one-by-one card deck with trailer player + reasons) */}
        {tab === "interact" && (
          <div className="mx-auto max-w-4xl">
            {!currentInteract ? (
              <div className="rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)] p-8 text-center">
                <h2
                  className="text-2xl font-semibold text-[var(--color-text)]"
                  style={{ fontFamily: "var(--font-display)" }}
                >
                  {interactQueue.length === 0
                    ? "Todavía no hay tarjetas para explorar"
                    : "Recorriste toda esta tanda"}
                </h2>
                <p className="mx-auto mt-2 max-w-md text-sm text-[var(--color-text-muted)]">
                  {interactQueue.length === 0
                    ? "Calibrá tus gustos o subí tu Letterboxd para armar el mazo de exploración."
                    : "Podés volver al inicio del mazo, mirar tus guardadas en Tu perfil o seguir pidiendo en el Copiloto."}
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-3">
                  {interactQueue.length > 0 ? (
                    <button
                      type="button"
                      onClick={() => setInteractIdx(0)}
                      className="rounded-full bg-[var(--color-accent)] px-5 py-2.5 text-xs font-semibold text-[var(--color-accent-contrast)]"
                    >
                      Volver a empezar el mazo
                    </button>
                  ) : (
                    <Link
                      href="/onboarding"
                      className="rounded-full bg-[var(--color-accent)] px-5 py-2.5 text-xs font-semibold text-[var(--color-accent-contrast)]"
                    >
                      Ir a calibrar
                    </Link>
                  )}
                  <Link
                    href="/perfil"
                    className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-5 py-2.5 text-xs font-semibold text-[var(--color-text)]"
                  >
                    Ver Tu perfil
                  </Link>
                </div>
              </div>
            ) : (
              <article className="overflow-hidden rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)]">
                <div className="grid md:grid-cols-[0.9fr_1.1fr]">
                  {/* Left: Poster or inline 16:9 trailer */}
                  <div className="flex flex-col justify-center bg-[var(--color-surface-raised)] p-5">
                    {showInteractTrailer && interactDetail?.trailer_key ? (
                      <div className="space-y-2">
                        <div className="aspect-video w-full overflow-hidden rounded-2xl bg-black">
                          <iframe
                            src={`https://www.youtube.com/embed/${interactDetail.trailer_key}?autoplay=1&rel=0`}
                            title={`Tráiler de ${currentInteract.film.title}`}
                            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                            allowFullScreen
                            className="h-full w-full border-0"
                          />
                        </div>
                        <button
                          type="button"
                          onClick={() => setShowInteractTrailer(false)}
                          className="text-xs font-semibold text-[var(--color-text-muted)] underline"
                        >
                          Volver al póster
                        </button>
                      </div>
                    ) : (
                      <div className="relative mx-auto w-full max-w-[260px]">
                        <button
                          type="button"
                          onClick={() => setSelectedCard(buildModalCard(currentInteract.film))}
                          aria-label={`Abrir ficha de ${currentInteract.film.title}`}
                          className="block w-full text-left transition-transform hover:scale-[1.01]"
                        >
                          <FilmPoster film={currentInteract.film} />
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            if (interactDetail?.trailer_key) {
                              setShowInteractTrailer(true);
                            } else {
                              setSelectedCard(buildModalCard(currentInteract.film));
                            }
                          }}
                          className="mt-3 flex w-full items-center justify-center gap-2 rounded-full bg-[var(--color-accent)] px-4 py-2.5 text-xs font-semibold text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)]"
                        >
                          <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                          <span>
                            {loadingInteractDetail
                              ? "Cargando tráiler..."
                              : interactDetail?.trailer_key
                                ? "Ver tráiler acá"
                                : "Abrir ficha y tráiler"}
                          </span>
                        </button>
                      </div>
                    )}
                  </div>

                  {/* Right: Reason + synopsis + interaction actions */}
                  <div className="flex flex-col justify-between gap-5 p-6">
                    <div className="space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
                        <span className="rounded-full bg-[var(--color-surface-raised)] px-3 py-1 font-medium text-[var(--color-text)]">
                          {currentInteract.topicTitle}
                        </span>
                        <span className="tabular-nums" style={{ fontFamily: "var(--font-mono)" }}>
                          {interactIdx + 1} / {interactQueue.length}
                        </span>
                      </div>

                      <button
                        type="button"
                        onClick={() => setSelectedCard(buildModalCard(currentInteract.film))}
                        className="group block text-left"
                      >
                        <h2
                          className="text-2xl font-semibold tracking-tight text-[var(--color-text)] transition-colors group-hover:text-[var(--color-lette-orange-text)] sm:text-3xl"
                          style={{ fontFamily: "var(--font-display)" }}
                        >
                          {currentInteract.film.title}
                        </h2>
                      </button>

                      <p className="tabular-nums text-xs text-[var(--color-text-muted)]">
                        {currentInteract.film.year}
                        {currentInteract.film.runtime_minutes
                          ? ` · ${currentInteract.film.runtime_minutes} min`
                          : ""}
                        {` · IMDb ${currentInteract.film.average_rating.toFixed(1)}`}
                        {currentInteract.film.director_names[0]
                          ? ` · Dir. ${currentInteract.film.director_names[0]}`
                          : ""}
                      </p>

                      <div className="rounded-2xl border border-[var(--color-border)] bg-[var(--color-background)] p-3.5">
                        <p className="text-xs font-semibold text-[var(--color-lette-orange-text)]">
                          Por qué te la mostramos
                        </p>
                        <p className="mt-1 text-sm leading-relaxed text-[var(--color-text)]">
                          {currentInteract.reason}
                        </p>
                      </div>

                      {interactDetail?.overview && (
                        <p className="line-clamp-4 text-sm leading-relaxed text-[var(--color-text-muted)]">
                          {interactDetail.overview}
                        </p>
                      )}
                    </div>

                    <div className="space-y-3 border-t border-[var(--color-border)] pt-4">
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                        <button
                          type="button"
                          onClick={handleInteractLike}
                          className="inline-flex items-center justify-center gap-1.5 rounded-full bg-[var(--color-accent)] px-3 py-2.5 text-xs font-semibold text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)]"
                        >
                          <Heart className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Me gustó</span>
                        </button>
                        <button
                          type="button"
                          onClick={handleInteractSave}
                          aria-pressed={isSaved(currentInteract.film.tconst)}
                          className="inline-flex items-center justify-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-3 py-2.5 text-xs font-semibold text-[var(--color-text)] hover:border-[var(--color-lette-orange)]"
                        >
                          {isSaved(currentInteract.film.tconst) ? (
                            <BookmarkCheck className="h-3.5 w-3.5 text-[var(--color-lette-orange-text)]" />
                          ) : (
                            <Bookmark className="h-3.5 w-3.5" />
                          )}
                          <span>{isSaved(currentInteract.film.tconst) ? "Guardada" : "Guardar"}</span>
                        </button>
                        <button
                          type="button"
                          onClick={handleInteractSeen}
                          className="inline-flex items-center justify-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-3 py-2.5 text-xs font-semibold text-[var(--color-text)] hover:border-[var(--color-lette-orange)]"
                        >
                          <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Ya la vi</span>
                        </button>
                        <button
                          type="button"
                          onClick={handleInteractDislike}
                          className="inline-flex items-center justify-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-3 py-2.5 text-xs font-semibold text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                        >
                          <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>No es para mí</span>
                        </button>
                      </div>

                      <div className="flex items-center justify-between text-xs text-[var(--color-text-muted)]">
                        <button
                          type="button"
                          onClick={() => setSelectedCard(buildModalCard(currentInteract.film))}
                          className="inline-flex items-center gap-1 font-medium text-[var(--color-text)] underline underline-offset-4 hover:text-[var(--color-lette-orange-text)]"
                        >
                          <span>Ver ficha completa y similares</span>
                          <ChevronRight className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => advanceInteract(null)}
                          className="inline-flex items-center gap-1 font-medium hover:text-[var(--color-text)]"
                        >
                          <SkipForward className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Saltar</span>
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </article>
            )}
          </div>
        )}
      </div>

      {mobileChatOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/50 backdrop-blur-[2px] lg:hidden"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMobileChatOpen(false);
          }}
        >
          <aside
            role="dialog"
            aria-modal="true"
            aria-label="Chat del Copiloto"
            className="flex h-[100dvh] w-full max-w-md flex-col bg-[var(--color-surface)] p-4 shadow-2xl"
          >
            <div className="mb-2 flex shrink-0 items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[var(--color-text-muted)]">
                Tu Copiloto en vivo
              </span>
              <div className="flex items-center gap-2">
                <Link
                  href="/copiloto"
                  onClick={() => setMobileChatOpen(false)}
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--color-border)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-lette-orange)] hover:text-[var(--color-text)]"
                >
                  <Maximize2 className="h-3 w-3" aria-hidden="true" />
                  <span>Pantalla completa</span>
                </Link>
                <button
                  type="button"
                  onClick={() => setMobileChatOpen(false)}
                  className="inline-flex h-8 w-8 items-center justify-center rounded-full border border-[var(--color-border)] text-[var(--color-text)]"
                  aria-label="Cerrar panel de Copiloto"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <div className="min-h-0 flex-1 overflow-hidden">
              <CopilotChatView embedded />
            </div>
          </aside>
        </div>
      )}

      {selectedCard && (
        <FilmDetailModal
          variant="drawer"
          card={selectedCard}
          userVector={[0, 0, 0, 0, 0, 0, 0]}
          axesMeta={DEFAULT_AXES_META}
          onClose={() => setSelectedCard(null)}
          onMarkSeen={() => setFilmFeedback(selectedCard.film, "seen")}
          onLikeFilm={(film) => setFilmFeedback(film, "like")}
          onDislikeFilm={(film) => setFilmFeedback(film, "dislike")}
          getFeedbackStatus={(tc) => getFeedback(tc)}
          isInWishlist={(tc) => isSaved(tc)}
          onToggleWishlist={(film) => toggleSavedFilm(film)}
        />
      )}
    </div>
  );
}
