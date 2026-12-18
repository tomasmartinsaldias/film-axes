"use client";

import { Bookmark, Eye, Film, Heart, MessageSquare, Star, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { seedCopilotConversation } from "@/lib/copilotStore";
import { loadFilmReviews, loadOnboardingResult } from "@/lib/storage";
import {
  getUserLibraryState,
  hydrateUserLibrary,
  removeSavedFilm,
  setFilmFeedback,
  subscribeUserLibrary,
  toggleSavedFilm,
} from "@/lib/userLibraryStore";
import {
  AXES,
  type AxisMeta,
  type ConsolidatedTopicResult,
  type FilmCard,
  type LoggedFilmEntry,
  type OnboardingConsolidateResponse,
  type RecommendationCard,
} from "@/lib/types";
import { useButterflyIdentity } from "@/lib/useButterflyIdentity";
import { FilmDetailModal } from "./FilmDetailModal";
import { FilmPoster } from "./FilmPoster";
import { LetteButterfly } from "./LetteButterfly";

const DEFAULT_AXES_META: AxisMeta[] = [
  { key: "artifice", pos_label: "Artificio / Formalismo", neg_label: "Naturalismo Observacional" },
  { key: "myth", pos_label: "Gravedad Mítica / Trascendencia", neg_label: "Materialismo / Escepticismo" },
  { key: "traction", pos_label: "Ingeniería / Tracción Narrativa", neg_label: "Deriva / Atmósfera" },
  { key: "opacity", pos_label: "Sugerencia / Opacidad", neg_label: "Claridad / Dialéctica Explícita" },
  { key: "catharsis", pos_label: "Catarsis / Pulso Emocional", neg_label: "Contención / Lucidez Analítica" },
  { key: "ludic", pos_label: "Lúdico / Irónico", neg_label: "Solemnidad / Gravedad" },
  { key: "epic", pos_label: "Escala Épica / Espectáculo", neg_label: "Escala Íntima / Cámara" },
];

const GENRE_LABELS_ES: Record<string, string> = {
  Action: "Acción",
  Adventure: "Aventura",
  Animation: "Animación",
  Biography: "Biografía",
  Comedy: "Comedia",
  Crime: "Policial y crimen",
  Documentary: "Documental",
  Drama: "Drama",
  Family: "Familiar",
  Fantasy: "Fantasía",
  "Film-Noir": "Cine negro",
  History: "Historia",
  Horror: "Terror",
  Music: "Música",
  Musical: "Musical",
  Mystery: "Misterio",
  Romance: "Romance",
  "Sci-Fi": "Ciencia ficción",
  Sport: "Deporte",
  Thriller: "Thriller",
  War: "Bélico",
  Western: "Western",
};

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

export function ProfileView() {
  const router = useRouter();
  const library = useSyncExternalStore(
    subscribeUserLibrary,
    getUserLibraryState,
    getUserLibraryState,
  );
  const [onboardingResult, setOnboardingResult] =
    useState<OnboardingConsolidateResponse | null>(null);
  const [reviews, setReviews] = useState<Record<string, LoggedFilmEntry[]>>({});
  const [selectedCard, setSelectedCard] = useState<RecommendationCard | null>(null);
  const [highlightedGenre, setHighlightedGenre] = useState<string | null>(null);
  const identity = useButterflyIdentity();

  useEffect(() => {
    hydrateUserLibrary();
    setOnboardingResult(loadOnboardingResult());
    setReviews(loadFilmReviews());
  }, []);

  const allKeywords = useMemo(() => {
    const out: string[] = [];
    const seen = new Set<string>();
    for (const topic of onboardingResult?.topics ?? []) {
      for (const kw of topic.keywords) {
        if (!seen.has(kw)) {
          seen.add(kw);
          out.push(kw);
        }
      }
    }
    return out;
  }, [onboardingResult]);

  const watchedEntries = useMemo(() => {
    const items: Array<{
      tconst: string;
      film: FilmCard;
      badge: string;
      note?: string | null;
    }> = [];
    const seen = new Set<string>();

    for (const entry of Object.values(library.watched)) {
      seen.add(entry.film.tconst);
      items.push({
        tconst: entry.film.tconst,
        film: entry.film,
        badge:
          entry.status === "like"
            ? "Me gustó"
            : entry.status === "dislike"
              ? "No es para mí"
              : "Ya la vi",
      });
    }

    for (const [tc, list] of Object.entries(reviews)) {
      const latest = list[0];
      if (!latest?.film) continue;
      if (seen.has(tc)) continue;
      seen.add(tc);
      items.push({
        tconst: tc,
        film: latest.film,
        badge: latest.rating != null ? `${latest.rating} ★ en Copiloto` : "Vista en Copiloto",
        note: latest.review,
      });
    }

    for (const anchor of onboardingResult?.selected_anchors ?? []) {
      if (seen.has(anchor.tconst)) continue;
      seen.add(anchor.tconst);
      items.push({
        tconst: anchor.tconst,
        film: anchor,
        badge:
          onboardingResult?.source === "letterboxd"
            ? "Favorita de Letterboxd"
            : "Ancla inicial",
      });
    }

    return items;
  }, [library.watched, reviews, onboardingResult]);

  const handleOpenTopicInCopilot = (topic: ConsolidatedTopicResult) => {
    seedCopilotConversation(topic.agent_prompt, {
      reply: topic.reply,
      fallback: topic.fallback,
      films: topic.films,
    });
    router.push("/copiloto");
  };

  const hasProfile = Boolean(onboardingResult);

  const activeTrait = useMemo(
    () =>
      highlightedGenre
        ? identity.traits.find((t) => t.key === highlightedGenre) ?? null
        : null,
    [highlightedGenre, identity.traits],
  );

  const edgeModeLabel =
    activeTrait?.edgeMode === "fractured"
      ? "Bordes fracturados"
      : activeTrait?.edgeMode === "organic"
        ? "Bordes orgánicos"
        : "Facetas rectas";

  return (
    <div
      className="min-h-[calc(100vh-4rem)] w-full px-4 py-8 sm:px-8 lg:px-10"
      style={{ backgroundColor: "var(--color-background)" }}
    >
      <div className="mx-auto w-full max-w-6xl space-y-10">
        {/* Section 1: What we know about you + Living Voronoi Butterfly Identity */}
        <section
          aria-label="Lo que sabemos de vos"
          className="rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6 sm:p-8"
        >
          <div className="flex flex-col justify-between gap-6 border-b border-[var(--color-border)] pb-6 lg:flex-row lg:items-center">
            <div className="flex flex-col items-start gap-5 sm:flex-row sm:items-center">
              <div
                aria-label={`Mariposa de identidad · ${identity.stageLabel}`}
                className="flex w-full shrink-0 flex-col items-center gap-2.5 rounded-3xl border border-[var(--color-border)] bg-[var(--color-background)] px-5 py-4 sm:w-[272px]"
              >
                <LetteButterfly
                  tinted={hasProfile}
                  identity={identity}
                  highlightedGenre={highlightedGenre}
                  animatedWings
                  interactive
                  onHoverGenre={setHighlightedGenre}
                  onSelectGenre={(g) =>
                    setHighlightedGenre((prev) => (prev === g ? null : g))
                  }
                  className="h-36 w-52 text-[var(--color-text)] sm:h-40 sm:w-56"
                />

                {activeTrait ? (
                  <div className="w-full space-y-1.5 border-t border-[var(--color-border)] pt-2 text-[11px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--color-text)]">
                        <span
                          aria-hidden="true"
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: activeTrait.color }}
                        />
                        {activeTrait.label}
                      </span>
                      <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-2 py-0.5 text-[10px] font-medium text-[var(--color-text-muted)]">
                        {edgeModeLabel}
                      </span>
                    </div>
                    <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-surface-raised)]">
                      <span
                        title="Inicio"
                        style={{
                          width: `${Math.round(activeTrait.breakdown.coldStart * 100)}%`,
                          backgroundColor: activeTrait.highlight,
                        }}
                      />
                      <span
                        title="Interacciones"
                        style={{
                          width: `${Math.round(activeTrait.breakdown.interactions * 100)}%`,
                          backgroundColor: activeTrait.color,
                        }}
                      />
                      <span
                        title="Agenda"
                        style={{
                          width: `${Math.round(activeTrait.breakdown.agenda * 100)}%`,
                          backgroundColor: activeTrait.ring,
                        }}
                      />
                    </div>
                    <div className="flex justify-between tabular-nums text-[10px] text-[var(--color-text-muted)]">
                      <span>Inicio {Math.round(activeTrait.breakdown.coldStart * 100)}%</span>
                      <span>Int. {Math.round(activeTrait.breakdown.interactions * 100)}%</span>
                      <span>Agenda {Math.round(activeTrait.breakdown.agenda * 100)}%</span>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-wrap items-center justify-center gap-2 text-[11px]">
                    <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-0.5 font-semibold text-[var(--color-text)]">
                      {identity.stageLabel}
                    </span>
                    <span
                      className="tabular-nums text-[var(--color-text-muted)]"
                      style={{ fontFamily: "var(--font-mono)" }}
                    >
                      {identity.totalSignals} señales
                    </span>
                    {identity.voronoiCells.length > 0 && (
                      <span className="tabular-nums text-[var(--color-text-muted)]">
                        · {identity.voronoiCells.length} celdas
                      </span>
                    )}
                  </div>
                )}
              </div>

              <div className="space-y-2.5">
                <h1
                  className="text-2xl font-semibold tracking-tight text-[var(--color-text)] sm:text-3xl"
                  style={{ fontFamily: "var(--font-display)" }}
                >
                  Lo que sabemos de vos
                </h1>
                <p className="max-w-[60ch] text-sm text-[var(--color-text-muted)]">
                  {hasProfile || identity.totalSignals > 0
                    ? onboardingResult?.source === "letterboxd"
                      ? `Tu mariposa se nutre de tu exportación de Letterboxd (${onboardingResult.matched ?? onboardingResult.total_seen ?? 0} películas excluidas), tus interacciones y tu agenda.`
                      : "Tu mariposa evoluciona en color y tamaño de manchas a medida que sumás calibración inicial, interacciones y películas en tu agenda."
                    : "Todavía no calibraste tus gustos iniciales. Elegí 3 categorías o subí tu Letterboxd para darle color a tu mariposa."}
                </p>

                {/* 3 nutrition sources */}
                <div className="flex flex-wrap gap-1.5 pt-0.5">
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-background)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text)] tabular-nums">
                    Inicio · {identity.sources.coldStart}
                  </span>
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-background)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text)] tabular-nums">
                    Interacciones · {identity.sources.interactions}
                  </span>
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-background)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text)] tabular-nums">
                    Agenda y diario · {identity.sources.agenda}
                  </span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap gap-2.5">
              <Link
                href={hasProfile ? "/onboarding?recalibrate=1" : "/onboarding"}
                className="rounded-full bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)]"
              >
                {hasProfile ? "Recalibrar gustos" : "Calibrar en 2 pasos"}
              </Link>
              <Link
                href="/onboarding?mode=expert"
                className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-4 py-2 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)]"
              >
                Traer Letterboxd
              </Link>
            </div>
          </div>

          {identity.traits.length > 0 && (
            <div className="mt-5 border-b border-[var(--color-border)] pb-5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-xs font-semibold tracking-wider text-[var(--color-text-muted)] uppercase">
                  Paleta de tus alas
                </h2>
                <span className="text-[11px] text-[var(--color-text-muted)]">
                  Pasá o tocá un pigmento para resaltarlo en tu mariposa
                </span>
              </div>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {identity.traits.map((trait) => {
                  const active = highlightedGenre === trait.key;
                  const swatchPx = Math.round(8 + trait.dotScale * 8);
                  return (
                    <button
                      key={trait.key}
                      type="button"
                      onMouseEnter={() => setHighlightedGenre(trait.key)}
                      onMouseLeave={() => setHighlightedGenre(null)}
                      onClick={() =>
                        setHighlightedGenre((prev) =>
                          prev === trait.key ? null : trait.key,
                        )
                      }
                      aria-pressed={active}
                      className="inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold transition-colors"
                      style={{
                        backgroundColor: active
                          ? "var(--color-surface-raised)"
                          : "var(--color-background)",
                        borderColor: active ? trait.color : "var(--color-border)",
                        color: "var(--color-text)",
                      }}
                    >
                      <span
                        aria-hidden="true"
                        className="inline-block shrink-0 rounded-full"
                        style={{
                          width: `${swatchPx}px`,
                          height: `${swatchPx}px`,
                          backgroundColor: trait.color,
                        }}
                      />
                      <span>{trait.label}</span>
                      <span
                        className="tabular-nums text-[11px] text-[var(--color-text-muted)]"
                        style={{ fontFamily: "var(--font-mono)" }}
                      >
                        {Math.round(trait.share * 100)}%
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {hasProfile && onboardingResult && (
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <div className="space-y-4">
                <div>
                  <h2 className="text-xs font-semibold tracking-wider text-[var(--color-text-muted)] uppercase">
                    Categorías elegidas
                  </h2>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {onboardingResult.selected_categories.map((cat) => (
                      <span
                        key={cat}
                        className="rounded-full border border-[var(--color-lette-orange)] bg-[var(--color-background)] px-3 py-1 text-xs font-semibold text-[var(--color-text)]"
                      >
                        {GENRE_LABELS_ES[cat] ?? cat}
                      </span>
                    ))}
                  </div>
                </div>

                {allKeywords.length > 0 && (
                  <div>
                    <h2 className="text-xs font-semibold tracking-wider text-[var(--color-text-muted)] uppercase">
                      Motivos y etiquetas detectadas
                    </h2>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {allKeywords.map((kw) => (
                        <span
                          key={kw}
                          className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-2.5 py-0.5 text-xs text-[var(--color-text-muted)]"
                          style={{ fontFamily: "var(--font-mono)" }}
                        >
                          {kw}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="space-y-2.5">
                <h2 className="text-xs font-semibold tracking-wider text-[var(--color-text-muted)] uppercase">
                  Tus tópicos activos ({onboardingResult.topics.length})
                </h2>
                <div className="space-y-2">
                  {onboardingResult.topics.map((topic) => (
                    <div
                      key={topic.id}
                      className="flex items-center justify-between gap-3 rounded-2xl border border-[var(--color-border)] bg-[var(--color-background)] px-4 py-3"
                    >
                      <div className="min-w-0">
                        <p className="truncate text-sm font-semibold text-[var(--color-text)]">
                          {topic.title}
                        </p>
                        <p className="truncate text-xs text-[var(--color-text-muted)]">
                          Anclas: {topic.anchor_titles.join(" · ")}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleOpenTopicInCopilot(topic)}
                        className="inline-flex shrink-0 items-center gap-1 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-3 py-1.5 text-xs font-semibold text-[var(--color-text)] hover:border-[var(--color-lette-orange)] hover:text-[var(--color-lette-orange-text)]"
                      >
                        <MessageSquare className="h-3 w-3" aria-hidden="true" />
                        <span>Charlar</span>
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Section 2: Saved films */}
        <section aria-label="Películas que guardaste" className="space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Bookmark className="h-4 w-4 text-[var(--color-lette-orange-text)]" aria-hidden="true" />
              <h2
                className="text-xl font-semibold tracking-tight text-[var(--color-text)] sm:text-2xl"
                style={{ fontFamily: "var(--font-display)" }}
              >
                Películas que guardaste ({library.saved.length})
              </h2>
            </div>
            <Link
              href="/explorar"
              className="text-xs font-semibold text-[var(--color-lette-orange-text)] underline underline-offset-4"
            >
              Seguir explorando
            </Link>
          </div>

          {library.saved.length === 0 ? (
            <div className="rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6 text-sm text-[var(--color-text-muted)]">
              Todavía no guardaste películas. Usá el botón <strong>Guardar</strong> en Explorar o en la ficha de cualquier película del chat.
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 lg:grid-cols-5">
              {library.saved.map((film) => (
                <article
                  key={`saved-${film.tconst}`}
                  onClick={() => setSelectedCard(buildModalCard(film))}
                  className="flex cursor-pointer flex-col justify-between rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-2.5 transition-shadow hover:border-[var(--color-lette-orange)] hover:shadow-md"
                >
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setSelectedCard(buildModalCard(film));
                    }}
                    className="group text-left"
                  >
                    <FilmPoster film={film} compact />
                    <p className="mt-2 line-clamp-1 text-sm font-semibold text-[var(--color-text)] group-hover:text-[var(--color-lette-orange-text)]">
                      {film.title}
                    </p>
                    <p className="tabular-nums text-xs text-[var(--color-text-muted)]">
                      {film.year} · IMDb {film.average_rating.toFixed(1)}
                    </p>
                  </button>

                  <div className="mt-2.5 flex items-center justify-between gap-1 border-t border-[var(--color-border)] pt-2">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setFilmFeedback(film, "seen");
                        removeSavedFilm(film.tconst);
                      }}
                      className="inline-flex items-center gap-1 rounded-full bg-[var(--color-surface-raised)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text)] hover:text-[var(--color-lette-orange-text)]"
                    >
                      <Eye className="h-3 w-3" />
                      <span>Ya la vi</span>
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        removeSavedFilm(film.tconst);
                      }}
                      aria-label={`Quitar ${film.title} de guardadas`}
                      className="inline-flex h-7 w-7 items-center justify-center rounded-full text-[var(--color-text-muted)] hover:bg-[var(--color-surface-raised)] hover:text-[var(--color-text)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>

        {/* Section 3: Watched films (interactions + Copiloto reviews + anchors) */}
        <section aria-label="Películas que viste" className="space-y-4">
          <div className="flex items-center gap-2">
            <Film className="h-4 w-4 text-[var(--color-lette-orange-text)]" aria-hidden="true" />
            <h2
              className="text-xl font-semibold tracking-tight text-[var(--color-text)] sm:text-2xl"
              style={{ fontFamily: "var(--font-display)" }}
            >
              Películas que viste ({watchedEntries.length})
            </h2>
          </div>

          {watchedEntries.length === 0 ? (
            <div className="rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6 text-sm text-[var(--color-text-muted)]">
              Cuando marques películas como vistas, te gusten en Explorar o registres una reseña en el Copiloto, van a aparecer acá.
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 lg:grid-cols-5">
              {watchedEntries.map((item) => (
                <article
                  key={`watched-${item.tconst}`}
                  onClick={() => setSelectedCard(buildModalCard(item.film))}
                  className="flex cursor-pointer flex-col rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-2.5 transition-shadow hover:border-[var(--color-lette-orange)] hover:shadow-md"
                >
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setSelectedCard(buildModalCard(item.film));
                    }}
                    className="group text-left"
                  >
                    <FilmPoster film={item.film} compact />
                    <p className="mt-2 line-clamp-1 text-sm font-semibold text-[var(--color-text)] group-hover:text-[var(--color-lette-orange-text)]">
                      {item.film.title}
                    </p>
                    <p className="tabular-nums text-xs text-[var(--color-text-muted)]">
                      {item.film.year} · IMDb {item.film.average_rating.toFixed(1)}
                    </p>
                  </button>

                  <div className="mt-2 flex items-center gap-1.5">
                    <span className="inline-flex items-center gap-1 rounded-full bg-[var(--color-surface-raised)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text)]">
                      {item.badge.includes("Me gustó") ? (
                        <Heart className="h-3 w-3 fill-[var(--color-lette-orange)] text-[var(--color-lette-orange)]" />
                      ) : item.badge.includes("★") ? (
                        <Star className="h-3 w-3 fill-[var(--color-lette-orange)] text-[var(--color-lette-orange)]" />
                      ) : (
                        <Eye className="h-3 w-3 text-[var(--color-text-muted)]" />
                      )}
                      <span>{item.badge}</span>
                    </span>
                  </div>
                  {item.note && (
                    <p className="mt-1.5 line-clamp-2 text-[11px] italic text-[var(--color-text-muted)]">
                      &ldquo;{item.note}&rdquo;
                    </p>
                  )}
                </article>
              ))}
            </div>
          )}
        </section>
      </div>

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
          getFeedbackStatus={(tc) => library.watched[tc]?.status}
          isInWishlist={(tc) => library.saved.some((f) => f.tconst === tc)}
          onToggleWishlist={(film) => toggleSavedFilm(film)}
        />
      )}
    </div>
  );
}
