"use client";

import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  FileArchive,
  Loader2,
  Lock,
  MessageSquare,
  Plus,
  RefreshCw,
  Search,
  Upload,
  X,
} from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiClientError,
  getOnboardingCandidates,
  getOnboardingCategories,
  searchFilms,
} from "@/lib/api";
import {
  runLetterboxdOnboardingInCopilot,
  runOnboardingInCopilot,
} from "@/lib/copilotStore";
import type {
  FilmCard,
  FilmSearchResult,
  OnboardingCandidate,
  OnboardingCategory,
} from "@/lib/types";
import { FilmPoster } from "./FilmPoster";
import { LetteLogo } from "./LetteLogo";

type OnboardingMode = "guided" | "expert";
type OnboardingStep = "categories" | "anchors";

const MIN_CATEGORIES = 3;
const GRID_LIMIT = 8;
const MAX_ZIP_BYTES = 20 * 1024 * 1024;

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

function genreLabelEs(genre: string): string {
  return GENRE_LABELS_ES[genre] ?? genre;
}

export function OnboardingFlowView() {
  const router = useRouter();
  const [mode, setMode] = useState<OnboardingMode>("guided");
  const [step, setStep] = useState<OnboardingStep>("categories");

  const [categories, setCategories] = useState<OnboardingCategory[]>([]);
  const [catsLoading, setCatsLoading] = useState(true);
  const [catsError, setCatsError] = useState<string | null>(null);
  const [selectedCategories, setSelectedCategories] = useState<string[]>([]);

  const [candidates, setCandidates] = useState<OnboardingCandidate[]>([]);
  const [candsLoading, setCandsLoading] = useState(false);
  const [candsError, setCandsError] = useState<string | null>(null);
  const [seenCandidateIds, setSeenCandidateIds] = useState<string[]>([]);

  const [selectedAnchors, setSelectedAnchors] = useState<FilmCard[]>([]);
  const [contrastAnchorIds, setContrastAnchorIds] = useState<string[]>([]);

  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<FilmSearchResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  const [zipDragging, setZipDragging] = useState(false);
  const [zipFileName, setZipFileName] = useState<string | null>(null);
  const [zipError, setZipError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const searchAbortRef = useRef(0);
  const zipInputRef = useRef<HTMLInputElement | null>(null);

  const fetchCategories = useCallback(async () => {
    setCatsLoading(true);
    setCatsError(null);
    try {
      const data = await getOnboardingCategories();
      setCategories(data);
    } catch (err) {
      setCatsError(
        err instanceof ApiClientError
          ? err.message
          : "No pudimos cargar las categorías del catálogo.",
      );
    } finally {
      setCatsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      if (params.get("mode") === "expert") {
        setMode("expert");
      }
    }
    void fetchCategories();
  }, [fetchCategories]);

  const fetchCandidates = useCallback(
    async (cats: string[], excludeIds: string[] = []) => {
      setCandsLoading(true);
      setCandsError(null);
      try {
        const res = await getOnboardingCandidates(cats, excludeIds, GRID_LIMIT);
        setCandidates(res.candidates);
        setSeenCandidateIds((prev) =>
          Array.from(new Set([...prev, ...res.candidates.map((c) => c.film.tconst)])),
        );
      } catch (err) {
        setCandsError(
          err instanceof ApiClientError
            ? err.message
            : "No pudimos armar la grilla de películas.",
        );
      } finally {
        setCandsLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    if (step !== "anchors" || mode !== "guided") return;
    const trimmed = searchQuery.trim();
    if (trimmed.length < 2) {
      setSearchResults([]);
      setSearching(false);
      setSearchError(null);
      return;
    }

    const seq = ++searchAbortRef.current;
    setSearching(true);
    setSearchError(null);

    const timer = window.setTimeout(async () => {
      try {
        const hits = await searchFilms(trimmed, 6);
        if (seq !== searchAbortRef.current) return;
        setSearchResults(hits);
      } catch (err) {
        if (seq !== searchAbortRef.current) return;
        setSearchError(
          err instanceof ApiClientError
            ? err.message
            : "No pudimos buscar títulos en este momento.",
        );
      } finally {
        if (seq === searchAbortRef.current) {
          setSearching(false);
        }
      }
    }, 250);

    return () => window.clearTimeout(timer);
  }, [searchQuery, step, mode]);

  const selectedAnchorSet = useMemo(
    () => new Set(selectedAnchors.map((f) => f.tconst)),
    [selectedAnchors],
  );

  const toggleCategory = (key: string) => {
    setSelectedCategories((prev) =>
      prev.includes(key) ? prev.filter((item) => item !== key) : [...prev, key],
    );
  };

  const toggleAnchor = (film: FilmCard, isContrast = false) => {
    const exists = selectedAnchorSet.has(film.tconst);
    if (exists) {
      setSelectedAnchors((prev) => prev.filter((item) => item.tconst !== film.tconst));
      setContrastAnchorIds((prev) => prev.filter((id) => id !== film.tconst));
      return;
    }
    setSelectedAnchors((prev) => [...prev, film]);
    if (isContrast) {
      setContrastAnchorIds((prev) =>
        prev.includes(film.tconst) ? prev : [...prev, film.tconst],
      );
    }
  };

  const handleContinueToAnchors = () => {
    if (selectedCategories.length < MIN_CATEGORIES) return;
    setStep("anchors");
    setSeenCandidateIds([]);
    void fetchCandidates(selectedCategories, []);
  };

  const handleRefreshCandidates = () => {
    void fetchCandidates(selectedCategories, seenCandidateIds);
  };

  const handleSendToCopilot = () => {
    if (
      submitting ||
      selectedCategories.length < MIN_CATEGORIES ||
      selectedAnchors.length === 0
    ) {
      return;
    }
    setSubmitting(true);
    const labelMap = new Map(categories.map((c) => [c.key, c.label]));
    const categoryLabels = selectedCategories.map(
      (key) => labelMap.get(key) ?? genreLabelEs(key),
    );
    void runOnboardingInCopilot({
      categories: selectedCategories,
      categoryLabels,
      anchors: selectedAnchors,
      contrastTconsts: contrastAnchorIds,
    });
    router.push("/copiloto");
  };

  const handleZipFile = (file: File | null) => {
    if (!file || submitting) return;
    setZipError(null);

    if (!file.name.toLowerCase().endsWith(".zip")) {
      setZipError(
        "Necesitamos el archivo .zip completo tal como lo descarga Letterboxd (no un CSV suelto).",
      );
      return;
    }
    if (file.size > MAX_ZIP_BYTES) {
      setZipError("El archivo supera el límite de 20 MB.");
      return;
    }

    setZipFileName(file.name);
    setSubmitting(true);
    void runLetterboxdOnboardingInCopilot(file);
    router.push("/copiloto");
  };

  const categoriesReady = selectedCategories.length >= MIN_CATEGORIES;
  const anchorsReady = selectedAnchors.length >= 1;

  return (
    <section
      aria-label="Configuración inicial de gustos"
      className="mx-auto flex min-h-dvh w-full max-w-6xl flex-col px-4 py-4 sm:px-8 sm:py-6"
      style={{ backgroundColor: "var(--color-background)" }}
    >
      {/* Compact inline bar without global navbar */}
      <div className="mb-4 flex items-center justify-between gap-3">
        <Link
          href="/"
          className="inline-flex items-center gap-2 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)] sm:text-sm"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <LetteLogo className="h-5 w-9 shrink-0" />
          <span
            className="font-semibold text-[var(--color-text)]"
            style={{ fontFamily: "var(--font-display)" }}
          >
            Lette
          </span>
        </Link>

        <Link
          href="/copiloto"
          className="inline-flex shrink-0 items-center gap-2 border border-[var(--color-border)] bg-[var(--color-surface)] px-3.5 py-2 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)] hover:text-[var(--color-lette-orange-text)]"
          style={{ borderRadius: "var(--radius-sm)" }}
        >
          <MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Saltar e ir directo al chat</span>
        </Link>
      </div>

      {/* Compact headline + mode switcher on one band */}
      <header className="mb-5 flex flex-col gap-3 border-b border-[var(--color-border)] pb-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl space-y-1">
          <h1
            className="text-xl leading-tight font-semibold tracking-tight text-[var(--color-text)] sm:text-3xl"
            style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.025em" }}
          >
            Dejanos mostrarte lo que querés antes de que lo quieras
          </h1>
          <p className="text-xs leading-relaxed text-[var(--color-text-muted)] sm:text-sm">
            {mode === "expert"
              ? "Modo experto · Subí tu archivo .zip de Letterboxd para que el Copiloto responda en el chat."
              : step === "categories"
                ? "Paso 1 de 2 · Elegí al menos 3 categorías principales."
                : "Paso 2 de 2 · Marcá tus películas ancla entre búsqueda y grilla (incluye contraste fuera de tu selección)."}
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Modo de configuración"
          className="inline-flex shrink-0 gap-1 self-start border border-[var(--color-border)] bg-[var(--color-surface)] p-1 lg:self-end"
          style={{ borderRadius: "var(--radius-md)" }}
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === "guided"}
            onClick={() => setMode("guided")}
            className="px-3.5 py-1.5 text-xs font-semibold transition-colors"
            style={{
              backgroundColor:
                mode === "guided" ? "var(--color-accent)" : "transparent",
              color:
                mode === "guided"
                  ? "var(--color-accent-contrast)"
                  : "var(--color-text-muted)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            Modo guiado
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "expert"}
            onClick={() => {
              setMode("expert");
              setZipError(null);
            }}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold transition-colors"
            style={{
              backgroundColor:
                mode === "expert" ? "var(--color-accent)" : "transparent",
              color:
                mode === "expert"
                  ? "var(--color-accent-contrast)"
                  : "var(--color-text-muted)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <FileArchive className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Modo experto · Letterboxd</span>
          </button>
        </div>
      </header>

      {/* EXPERT MODE */}
      {mode === "expert" && (
        <div className="animate-script-cue flex flex-1 flex-col justify-between gap-4">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setZipDragging(true);
            }}
            onDragLeave={() => setZipDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setZipDragging(false);
              handleZipFile(e.dataTransfer.files?.[0] ?? null);
            }}
            className="flex flex-col items-center justify-center gap-3.5 border-2 border-dashed px-6 py-9 text-center transition-colors"
            style={{
              backgroundColor: zipDragging
                ? "color-mix(in srgb, var(--color-lette-orange) 8%, var(--color-surface))"
                : "var(--color-surface)",
              borderColor: zipDragging
                ? "var(--color-lette-orange)"
                : "var(--color-border)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <div
              className="flex h-11 w-11 items-center justify-center border"
              style={{
                backgroundColor: "var(--color-surface-raised)",
                borderColor: "var(--color-border)",
                color: "var(--color-lette-orange-text)",
                borderRadius: "var(--radius-sm)",
              }}
              aria-hidden="true"
            >
              <Upload className="h-5 w-5" />
            </div>

            <div className="max-w-md space-y-1">
              <h2
                className="text-lg font-semibold text-[var(--color-text)] sm:text-xl"
                style={{ fontFamily: "var(--font-display)" }}
              >
                Subí tu exportación de Letterboxd (.zip)
              </h2>
              <p className="text-xs leading-relaxed text-[var(--color-text-muted)] sm:text-sm">
                {zipFileName
                  ? `Archivo seleccionado: ${zipFileName}`
                  : "Arrastrá el archivo .zip completo acá o elegilo desde tu dispositivo (máx. 20 MB)."}
              </p>
            </div>

            <input
              ref={zipInputRef}
              type="file"
              accept=".zip,application/zip"
              aria-label="Seleccionar archivo .zip de Letterboxd"
              className="sr-only"
              onChange={(e) => handleZipFile(e.target.files?.[0] ?? null)}
            />

            <button
              type="button"
              disabled={submitting}
              onClick={() => zipInputRef.current?.click()}
              className="inline-flex items-center gap-2 bg-[var(--color-accent)] px-5 py-2.5 text-xs font-semibold tracking-wide text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)] disabled:opacity-40"
              style={{ borderRadius: "var(--radius-sm)" }}
            >
              <FileArchive className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Elegir archivo .zip</span>
            </button>

            <p className="inline-flex items-center gap-1.5 text-xs text-[var(--color-text-muted)]">
              <Lock className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Se procesa en memoria, no se guarda y abre directo el chat.</span>
            </p>
          </div>

          {zipError && (
            <div
              role="alert"
              className="flex items-start gap-2.5 border border-[var(--color-lette-orange)] bg-[var(--color-surface)] p-3.5 text-sm text-[var(--color-lette-orange-text)]"
              style={{ borderRadius: "var(--radius-sm)" }}
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{zipError}</span>
            </div>
          )}

          <div
            className="grid gap-4 border p-4 sm:grid-cols-3"
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <div className="space-y-0.5">
              <p className="text-xs font-semibold text-[var(--color-lette-orange-text)]">
                1 · Exportá tus datos
              </p>
              <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">
                Letterboxd →{" "}
                <span className="font-medium text-[var(--color-text)]">
                  Settings → Import &amp; Export → Export your data
                </span>
                .
              </p>
            </div>
            <div className="space-y-0.5">
              <p className="text-xs font-semibold text-[var(--color-lette-orange-text)]">
                2 · Tomamos tus favoritas
              </p>
              <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">
                Usamos tus mejor puntuadas, corazones y rewatches como anclas del catálogo.
              </p>
            </div>
            <div className="space-y-0.5">
              <p className="text-xs font-semibold text-[var(--color-lette-orange-text)]">
                3 · Respuesta en el chat
              </p>
              <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">
                El Copiloto arma tus tópicos sin repetir películas que ya viste.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* GUIDED STEP 1: CATEGORIES (compact 1-screen grid) */}
      {mode === "guided" && step === "categories" && (
        <div className="animate-script-cue flex flex-1 flex-col justify-between gap-4">
          {catsLoading ? (
            <div className="flex items-center gap-3 py-10 text-sm text-[var(--color-text-muted)]">
              <Loader2 className="h-4 w-4 animate-spin text-[var(--color-lette-orange-text)]" />
              <span>Cargando categorías del catálogo...</span>
            </div>
          ) : catsError ? (
            <div className="border border-[var(--color-lette-orange)] bg-[var(--color-surface)] p-5">
              <p className="text-sm text-[var(--color-text)]">{catsError}</p>
              <button
                type="button"
                onClick={() => void fetchCategories()}
                className="mt-3 inline-flex items-center gap-2 bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-[var(--color-accent-contrast)]"
              >
                Reintentar
              </button>
            </div>
          ) : (
            <>
              <div
                role="group"
                aria-label="Categorías principales"
                className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4"
              >
                {categories.map((cat) => {
                  const selected = selectedCategories.includes(cat.key);
                  return (
                    <button
                      key={cat.key}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => toggleCategory(cat.key)}
                      className="flex flex-col justify-between gap-1.5 border p-3 text-left transition-colors duration-150"
                      style={{
                        backgroundColor: selected
                          ? "color-mix(in srgb, var(--color-lette-orange) 10%, var(--color-surface))"
                          : "var(--color-surface)",
                        borderColor: selected
                          ? "var(--color-lette-orange)"
                          : "var(--color-border)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-[var(--color-text)] sm:text-[15px]">
                          {cat.label}
                        </span>
                        <span
                          className="flex h-4 w-4 shrink-0 items-center justify-center border transition-colors"
                          style={{
                            borderColor: selected
                              ? "var(--color-lette-orange)"
                              : "var(--color-border)",
                            backgroundColor: selected
                              ? "var(--color-lette-orange)"
                              : "transparent",
                            color: selected
                              ? "var(--color-accent-contrast)"
                              : "transparent",
                            borderRadius: "var(--radius-sm)",
                          }}
                          aria-hidden="true"
                        >
                          <Check className="h-3 w-3" />
                        </span>
                      </div>

                      <p className="line-clamp-1 text-xs text-[var(--color-text-muted)]">
                        {cat.description}
                      </p>

                      <span
                        className="tabular-nums text-[11px] text-[var(--color-text-muted)]"
                        style={{ fontFamily: "var(--font-mono)" }}
                      >
                        {cat.count.toLocaleString("es-AR")} títulos
                      </span>
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-col items-stretch justify-between gap-3 border-t border-[var(--color-border)] pt-4 sm:flex-row sm:items-center">
                <p className="tabular-nums text-xs text-[var(--color-text-muted)] sm:text-sm">
                  {categoriesReady
                    ? `${selectedCategories.length} categorías elegidas · listo para continuar`
                    : `Elegí al menos ${MIN_CATEGORIES} categorías (${selectedCategories.length}/${MIN_CATEGORIES})`}
                </p>

                <button
                  type="button"
                  disabled={!categoriesReady}
                  onClick={handleContinueToAnchors}
                  className="inline-flex items-center justify-center gap-2 bg-[var(--color-accent)] px-5 py-2.5 text-xs font-semibold tracking-wide text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)] disabled:cursor-not-allowed disabled:opacity-35 sm:text-sm"
                  style={{ borderRadius: "var(--radius-sm)" }}
                >
                  <span>Elegir películas ancla</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            </>
          )}
        </div>
      )}

      {/* GUIDED STEP 2: COMPACT SEARCH + 2x4 FILM GRID (minimal scroll) */}
      {mode === "guided" && step === "anchors" && (
        <div className="animate-script-cue flex flex-1 flex-col justify-between gap-4">
          {/* Compact row: catalog search with floating dropdown + inline selected chips */}
          <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-start">
            <div className="relative">
              <label htmlFor="anchor-search-input" className="sr-only">
                Buscá tus películas favoritas en el catálogo
              </label>
              <div className="relative">
                <Search
                  className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--color-text-muted)]"
                  aria-hidden="true"
                />
                <input
                  id="anchor-search-input"
                  type="search"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Sumá una favorita por título (ej.: Drive, Parasite, Nueve reinas...)"
                  className="w-full border border-[var(--color-border)] border-b-2 border-b-[var(--color-lette-orange)] bg-[var(--color-surface)] py-2.5 pr-9 pl-10 text-sm text-[var(--color-text)] placeholder:text-[var(--color-text-muted)] focus:outline-none"
                />
                {searching && (
                  <Loader2
                    className="absolute top-1/2 right-3 h-4 w-4 -translate-y-1/2 animate-spin text-[var(--color-lette-orange-text)]"
                    aria-label="Buscando películas"
                  />
                )}
              </div>

              {searchError && (
                <p role="alert" className="mt-1 text-xs text-[var(--color-lette-orange-text)]">
                  {searchError}
                </p>
              )}

              {/* Floating dropdown so it doesn't push the grid down */}
              {searchQuery.trim().length >= 2 && (searchResults.length > 0 || (!searching && !searchError)) && (
                <div
                  className="absolute right-0 left-0 z-20 mt-1 max-h-64 overflow-y-auto border border-[var(--color-border)] bg-[var(--color-surface)]"
                  style={{
                    borderRadius: "var(--radius-md)",
                    boxShadow: "0 14px 28px -12px rgba(23, 22, 20, 0.25)",
                  }}
                >
                  {searchResults.length === 0 ? (
                    <p className="p-3 text-xs text-[var(--color-text-muted)]">
                      No encontramos coincidencias exactas para &ldquo;{searchQuery.trim()}&rdquo;.
                    </p>
                  ) : (
                    <div className="divide-y divide-[var(--color-border)]">
                      {searchResults.map(({ film, matched_alias }) => {
                        const picked = selectedAnchorSet.has(film.tconst);
                        const isOutOfCategory =
                          film.genres.length > 0 &&
                          !film.genres.some((g) => selectedCategories.includes(g));
                        return (
                          <div
                            key={film.tconst}
                            className="flex items-center justify-between gap-3 px-3 py-2"
                          >
                            <div className="flex min-w-0 items-center gap-2.5">
                              <div className="w-8 shrink-0">
                                <FilmPoster film={film} compact />
                              </div>
                              <div className="min-w-0">
                                <p className="truncate text-xs font-semibold text-[var(--color-text)] sm:text-sm">
                                  {film.title}{" "}
                                  <span className="tabular-nums font-normal text-[var(--color-text-muted)]">
                                    ({film.year})
                                  </span>
                                </p>
                                <p className="truncate text-[11px] text-[var(--color-text-muted)]">
                                  {film.genres.slice(0, 3).map(genreLabelEs).join(" · ")}
                                  {matched_alias ? ` · ${matched_alias}` : ""}
                                </p>
                              </div>
                            </div>

                            <button
                              type="button"
                              onClick={() => {
                                toggleAnchor(film, isOutOfCategory);
                                setSearchQuery("");
                                setSearchResults([]);
                              }}
                              className="inline-flex shrink-0 items-center gap-1 border px-2.5 py-1 text-xs font-semibold transition-colors"
                              style={{
                                borderColor: picked
                                  ? "var(--color-lette-orange)"
                                  : "var(--color-border)",
                                backgroundColor: picked
                                  ? "var(--color-lette-orange)"
                                  : "var(--color-surface-raised)",
                                color: picked
                                  ? "var(--color-accent-contrast)"
                                  : "var(--color-text)",
                                borderRadius: "var(--radius-sm)",
                              }}
                            >
                              {picked ? (
                                <>
                                  <Check className="h-3 w-3" />
                                  <span>Elegida</span>
                                </>
                              ) : (
                                <>
                                  <Plus className="h-3 w-3" />
                                  <span>Agregar</span>
                                </>
                              )}
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 lg:max-w-md lg:justify-end">
              {selectedAnchors.length === 0 ? (
                <span className="py-2 text-xs text-[var(--color-text-muted)]">
                  Elegí al menos 1 película ancla
                </span>
              ) : (
                selectedAnchors.map((film) => {
                  const isContrast = contrastAnchorIds.includes(film.tconst);
                  return (
                    <span
                      key={film.tconst}
                      className="inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium text-[var(--color-text)]"
                      style={{
                        backgroundColor: "var(--color-surface)",
                        borderColor: isContrast
                          ? "var(--color-lette-blue)"
                          : "var(--color-lette-orange)",
                        borderRadius: "var(--radius-sm)",
                      }}
                    >
                      <span className="max-w-[140px] truncate">{film.title}</span>
                      <button
                        type="button"
                        onClick={() => toggleAnchor(film)}
                        aria-label={`Quitar ${film.title}`}
                        className="text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </span>
                  );
                })
              )}
            </div>
          </div>

          {/* 8-film grid (2 rows x 4 on desktop) */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-[var(--color-text-muted)]">
                Selección de tus categorías más{" "}
                <span className="font-semibold text-[var(--color-lette-blue)]">Contraste</span>{" "}
                fuera de ellas para calibrar el perfil.
              </p>

              <button
                type="button"
                disabled={candsLoading}
                onClick={handleRefreshCandidates}
                className="inline-flex items-center gap-1.5 border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)] disabled:opacity-40"
                style={{ borderRadius: "var(--radius-sm)" }}
              >
                <RefreshCw
                  className={`h-3 w-3 ${candsLoading ? "animate-spin" : ""}`}
                  aria-hidden="true"
                />
                <span>Renovar grilla</span>
              </button>
            </div>

            {candsLoading && candidates.length === 0 ? (
              <div className="flex items-center gap-3 py-10 text-sm text-[var(--color-text-muted)]">
                <Loader2 className="h-4 w-4 animate-spin text-[var(--color-lette-orange-text)]" />
                <span>Buscando películas representativas...</span>
              </div>
            ) : candsError ? (
              <div className="border border-[var(--color-lette-orange)] bg-[var(--color-surface)] p-4 text-sm">
                <p className="text-[var(--color-text)]">{candsError}</p>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {candidates.map((item) => {
                  const { film, kind } = item;
                  const picked = selectedAnchorSet.has(film.tconst);
                  const isContrast = kind === "contrast";
                  return (
                    <button
                      key={film.tconst}
                      type="button"
                      aria-pressed={picked}
                      onClick={() => toggleAnchor(film, isContrast)}
                      className="group relative flex flex-col border p-2 text-left transition-colors duration-150"
                      style={{
                        backgroundColor: picked
                          ? "color-mix(in srgb, var(--color-lette-orange) 10%, var(--color-surface))"
                          : "var(--color-surface)",
                        borderColor: picked
                          ? "var(--color-lette-orange)"
                          : "var(--color-border)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      <div className="relative w-full">
                        <FilmPoster film={film} compact className="max-h-48 sm:max-h-52" />

                        {isContrast && (
                          <span
                            className="absolute top-1.5 left-1.5 border px-1.5 py-0.5 text-[10px] font-bold tracking-wider uppercase backdrop-blur-sm"
                            style={{
                              backgroundColor: "var(--color-media-pill-bg)",
                              borderColor: "var(--color-lette-blue)",
                              color: "var(--color-media-text)",
                              borderRadius: "var(--radius-sm)",
                            }}
                          >
                            Contraste
                          </span>
                        )}

                        <span
                          className="absolute top-1.5 right-1.5 flex h-5 w-5 items-center justify-center border transition-colors"
                          style={{
                            backgroundColor: picked
                              ? "var(--color-lette-orange)"
                              : "var(--color-media-pill-bg)",
                            borderColor: picked
                              ? "var(--color-lette-orange)"
                              : "var(--color-media-pill-border)",
                            color: picked
                              ? "var(--color-accent-contrast)"
                              : "var(--color-media-text)",
                            borderRadius: "var(--radius-sm)",
                          }}
                          aria-hidden="true"
                        >
                          {picked ? <Check className="h-3 w-3" /> : <Plus className="h-3 w-3" />}
                        </span>
                      </div>

                      <div className="mt-2 space-y-0.5 px-0.5">
                        <p className="truncate text-xs leading-snug font-semibold text-[var(--color-text)] sm:text-sm">
                          {film.title}
                        </p>
                        <p className="truncate tabular-nums text-[11px] text-[var(--color-text-muted)]">
                          {film.year} · {film.genres.slice(0, 2).map(genreLabelEs).join(" · ")}
                        </p>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="flex flex-col-reverse items-stretch justify-between gap-3 border-t border-[var(--color-border)] pt-4 sm:flex-row sm:items-center">
            <button
              type="button"
              onClick={() => setStep("categories")}
              className="inline-flex items-center justify-center gap-2 border border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-2.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-text-muted)] sm:text-sm"
              style={{ borderRadius: "var(--radius-sm)" }}
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Volver a categorías</span>
            </button>

            <button
              type="button"
              disabled={!anchorsReady || submitting}
              onClick={handleSendToCopilot}
              className="inline-flex items-center justify-center gap-2 bg-[var(--color-accent)] px-5 py-2.5 text-xs font-semibold tracking-wide text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)] disabled:cursor-not-allowed disabled:opacity-35 sm:text-sm"
              style={{ borderRadius: "var(--radius-sm)" }}
            >
              <span>Ver recomendaciones en el Copiloto</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
