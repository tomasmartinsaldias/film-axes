"use client";

import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  Loader2,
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
import { loadOnboardingResult } from "@/lib/storage";
import type {
  FilmCard,
  FilmSearchResult,
  OnboardingCandidate,
  OnboardingCategory,
} from "@/lib/types";
import { FilmPoster } from "./FilmPoster";
import { LetteLogo } from "./LetteLogo";
import { LetteMetamorphosisLoader } from "./LetteMetamorphosisLoader";
import { LetterboxdFlowAnimation } from "./LetterboxdFlowAnimation";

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
  const routerRef = useRef(router);
  routerRef.current = router;
  const [mode, setMode] = useState<OnboardingMode>("guided");
  const [step, setStep] = useState<OnboardingStep>("categories");

  const [categories, setCategories] = useState<OnboardingCategory[]>([]);
  const [catsLoading, setCatsLoading] = useState(true);
  const [catsError, setCatsError] = useState<string | null>(null);
  const [selectedCategories, setSelectedCategories] = useState<string[]>([]);
  const [catFilterQuery, setCatFilterQuery] = useState("");
  const [showExtraCats, setShowExtraCats] = useState(false);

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
  const [redirectingToExplore, setRedirectingToExplore] = useState(false);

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
      const modeParam = params.get("mode");
      const recalibrate = params.get("recalibrate") === "1";
      const storedProfile = loadOnboardingResult();
      if (storedProfile && !recalibrate && modeParam !== "expert") {
        setRedirectingToExplore(true);
        routerRef.current.push("/explorar");
        return;
      }
      if (modeParam === "expert") {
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

  const featuredCategories = useMemo(
    () => categories.filter((c) => c.featured !== false),
    [categories],
  );
  const extraCategories = useMemo(
    () => categories.filter((c) => c.featured === false),
    [categories],
  );
  const filteredExtraCategories = useMemo(() => {
    const q = catFilterQuery.trim().toLowerCase();
    if (!q) return extraCategories;
    return categories.filter(
      (c) =>
        c.label.toLowerCase().includes(q) ||
        c.key.toLowerCase().includes(q) ||
        c.description.toLowerCase().includes(q),
    );
  }, [catFilterQuery, categories, extraCategories]);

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

  const handleSendToExplore = () => {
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
    router.push("/explorar");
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
    router.push("/explorar");
  };

  const categoriesReady = selectedCategories.length >= MIN_CATEGORIES;
  const anchorsReady = selectedAnchors.length >= 1;

  const progressPct =
    mode === "expert"
      ? zipFileName
        ? 100
        : 50
      : step === "categories"
        ? Math.min(50, 15 + Math.round((selectedCategories.length / MIN_CATEGORIES) * 35))
        : Math.min(100, 55 + Math.min(selectedAnchors.length, 3) * 15);

  const selectedExtraChips = categories.filter(
    (c) => c.featured === false && selectedCategories.includes(c.key),
  );

  if (redirectingToExplore) {
    return (
      <section
        aria-label="Redirigiendo a tus recomendaciones"
        className="mx-auto flex min-h-dvh w-full max-w-6xl items-center justify-center px-4 py-8"
        style={{ backgroundColor: "var(--color-background)" }}
      >
        <LetteMetamorphosisLoader
          label="Ya tenés tu perfil calibrado"
          sublabel="Abriendo tus recomendaciones..."
        />
      </section>
    );
  }

  const onboardingLoadingLabel = submitting
    ? mode === "expert"
      ? "Leyendo tu exportación de Letterboxd..."
      : "Consolidando tus gustos para el Copiloto..."
    : catsLoading
      ? "Cargando categorías del catálogo..."
      : candsLoading && candidates.length === 0
        ? "Buscando películas ancla para vos..."
        : null;

  return (
    <section
      aria-label="Configuración inicial de gustos"
      className="mx-auto flex min-h-dvh w-full max-w-6xl flex-col px-4 py-4 sm:px-8 sm:py-6"
      style={{ backgroundColor: "var(--color-background)" }}
    >
      {onboardingLoadingLabel && (
        <LetteMetamorphosisLoader
          label={onboardingLoadingLabel}
          sublabel={
            submitting
              ? "Esto puede tardar unos segundos mientras armamos tus tópicos"
              : undefined
          }
        />
      )}
      {/* Lightweight inline bar without global navbar */}
      <div className="mb-3 flex items-center justify-between gap-3">
        <Link
          href="/"
          className="inline-flex items-center gap-2 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)] sm:text-sm"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <LetteLogo className="h-4 w-7 shrink-0" />
          <span
            className="font-semibold text-[var(--color-text)]"
            style={{ fontFamily: "var(--font-display)" }}
          >
            Lette
          </span>
        </Link>

        <Link
          href="/copiloto"
          className="inline-flex shrink-0 items-center gap-2 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-1.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)] hover:text-[var(--color-lette-orange-text)] sm:text-sm"
        >
          <MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Saltar e ir directo al chat</span>
        </Link>
      </div>

      {/* Animated Spotify-like progress bar */}
      <div className="mb-4 space-y-1.5">
        <div className="flex items-center justify-between text-[11px] font-medium text-[var(--color-text-muted)]">
          <span>
            {mode === "expert"
              ? "Importación rápida · Letterboxd"
              : step === "categories"
                ? "Paso 1 de 2 · Tus géneros"
                : "Paso 2 de 2 · Películas ancla"}
          </span>
          <span className="tabular-nums" style={{ fontFamily: "var(--font-mono)" }}>
            {progressPct}%
          </span>
        </div>
        <div
          role="progressbar"
          aria-label="Progreso de calibración"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={progressPct}
          className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-surface-raised)]"
        >
          <div
            className="h-full rounded-full bg-[var(--color-lette-orange)] transition-all duration-500 ease-out"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </div>

      {/* Compact headline + mode tabs */}
      <header className="mb-4 flex flex-col gap-3 border-b border-[var(--color-border)] pb-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl space-y-1">
          <h1
            className="text-xl leading-tight font-semibold tracking-tight text-[var(--color-text)] sm:text-3xl"
            style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.025em" }}
          >
            Dejanos mostrarte lo que querés antes de que lo quieras
          </h1>
          <p className="text-xs leading-relaxed text-[var(--color-text-muted)] sm:text-sm">
            {mode === "expert"
              ? "Subí tu historial y en segundos tenés carriles personalizados + chat sin repetir películas vistas."
              : step === "categories"
                ? "Elegí al menos 3 categorías que disfrutes ver. Podés sumar géneros extra si querés."
                : "Marcá tus favoritas y algún contraste para que Lette entienda tu perfil."}
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Modo de configuración"
          className="inline-flex shrink-0 gap-1 self-start rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] p-1 lg:self-end"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === "guided"}
            onClick={() => setMode("guided")}
            className="rounded-full px-4 py-1.5 text-xs font-semibold transition-colors"
            style={{
              backgroundColor:
                mode === "guided" ? "var(--color-accent)" : "transparent",
              color:
                mode === "guided"
                  ? "var(--color-accent-contrast)"
                  : "var(--color-text-muted)",
            }}
          >
            Calibrar en 2 pasos
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "expert"}
            onClick={() => {
              setMode("expert");
              setZipError(null);
            }}
            className="rounded-full px-4 py-1.5 text-xs font-semibold transition-colors"
            style={{
              backgroundColor:
                mode === "expert" ? "var(--color-accent)" : "transparent",
              color:
                mode === "expert"
                  ? "var(--color-accent-contrast)"
                  : "var(--color-text-muted)",
            }}
          >
            Tengo Letterboxd
          </button>
        </div>
      </header>

      {/* EXPERT MODE (clean, marketing-friendly, animated explainer, no weird icons) */}
      {mode === "expert" && (
        <div className="animate-script-cue flex flex-1 flex-col justify-between gap-4">
          <LetterboxdFlowAnimation />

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
            className="flex flex-col items-center justify-center gap-3.5 rounded-3xl border-2 border-dashed px-6 py-8 text-center transition-colors"
            style={{
              backgroundColor: zipDragging
                ? "color-mix(in srgb, var(--color-lette-orange) 8%, var(--color-surface))"
                : "var(--color-surface)",
              borderColor: zipDragging
                ? "var(--color-lette-orange)"
                : "var(--color-border)",
            }}
          >
            <div
              className="flex h-11 w-11 items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-surface-raised)] text-[var(--color-lette-orange-text)]"
              aria-hidden="true"
            >
              <Upload className="h-5 w-5" />
            </div>

            <div className="max-w-lg space-y-1">
              <h2
                className="text-lg font-semibold text-[var(--color-text)] sm:text-xl"
                style={{ fontFamily: "var(--font-display)" }}
              >
                Traé tu cuenta de Letterboxd
              </h2>
              <p className="text-xs leading-relaxed text-[var(--color-text-muted)] sm:text-sm">
                {zipFileName
                  ? `Archivo elegido: ${zipFileName}`
                  : "Bajalo desde Letterboxd (Settings → Data → Export your data) y soltá el .zip acá."}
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
              className="inline-flex items-center gap-2 rounded-full bg-[var(--color-accent)] px-6 py-2.5 text-xs font-semibold tracking-wide text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)] disabled:opacity-40 sm:text-sm"
            >
              <span>Subir archivo .zip</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>

            <p className="text-xs text-[var(--color-text-muted)]">
              Se procesa en memoria y no se guarda en ningún servidor.
            </p>
          </div>

          {zipError && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-2xl border border-[var(--color-lette-orange)] bg-[var(--color-surface)] p-3.5 text-sm text-[var(--color-lette-orange-text)]"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{zipError}</span>
            </div>
          )}
        </div>
      )}

      {/* GUIDED STEP 1: SPOTIFY-STYLE CATEGORIES + NON-INVASIVE EXTRA GENRE SEARCH */}
      {mode === "guided" && step === "categories" && (
        <div className="animate-script-cue flex flex-1 flex-col justify-between gap-4">
          {catsLoading ? (
            <div className="flex items-center gap-3 py-10 text-sm text-[var(--color-text-muted)]">
              <Loader2 className="h-4 w-4 animate-spin text-[var(--color-lette-orange-text)]" />
              <span>Cargando categorías del catálogo...</span>
            </div>
          ) : catsError ? (
            <div className="rounded-2xl border border-[var(--color-lette-orange)] bg-[var(--color-surface)] p-5">
              <p className="text-sm text-[var(--color-text)]">{catsError}</p>
              <button
                type="button"
                onClick={() => void fetchCategories()}
                className="mt-3 inline-flex items-center gap-2 rounded-full bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-[var(--color-accent-contrast)]"
              >
                Reintentar
              </button>
            </div>
          ) : (
            <div className="space-y-3">
              <div
                role="group"
                aria-label="Categorías principales"
                className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4"
              >
                {featuredCategories.map((cat) => {
                  const selected = selectedCategories.includes(cat.key);
                  return (
                    <button
                      key={cat.key}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => toggleCategory(cat.key)}
                      className="flex flex-col justify-between gap-1 rounded-2xl border p-3 text-left transition-all duration-150 active:scale-[0.98]"
                      style={{
                        backgroundColor: selected
                          ? "color-mix(in srgb, var(--color-lette-orange) 11%, var(--color-surface))"
                          : "var(--color-surface)",
                        borderColor: selected
                          ? "var(--color-lette-orange)"
                          : "var(--color-border)",
                      }}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-[var(--color-text)] sm:text-[15px]">
                          {cat.label}
                        </span>
                        <span
                          className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border transition-colors"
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
                          }}
                          aria-hidden="true"
                        >
                          <Check className="h-3 w-3" />
                        </span>
                      </div>

                      <p className="line-clamp-1 text-xs text-[var(--color-text-muted)]">
                        {cat.description}
                      </p>
                    </button>
                  );
                })}
              </div>

              {/* Non-invasive searchable drawer for extra genres */}
              <div className="flex flex-wrap items-center gap-2">
                {extraCategories.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowExtraCats((prev) => !prev)}
                    aria-expanded={showExtraCats}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)] hover:text-[var(--color-lette-orange-text)]"
                  >
                    <Search className="h-3 w-3" aria-hidden="true" />
                    <span>
                      {showExtraCats ? "Ocultar géneros extra" : "Buscar más categorías"}
                    </span>
                  </button>
                )}

                {selectedExtraChips.map((cat) => (
                  <button
                    key={cat.key}
                    type="button"
                    onClick={() => toggleCategory(cat.key)}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-lette-orange)] bg-[var(--color-surface)] px-3 py-1 text-xs font-semibold text-[var(--color-text)]"
                  >
                    <span>{cat.label}</span>
                    <X className="h-3 w-3 text-[var(--color-text-muted)]" />
                  </button>
                ))}
              </div>

              {showExtraCats && (
                <div className="rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-3">
                  <div className="relative mb-2.5">
                    <Search
                      className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[var(--color-text-muted)]"
                      aria-hidden="true"
                    />
                    <input
                      type="search"
                      value={catFilterQuery}
                      onChange={(e) => setCatFilterQuery(e.target.value)}
                      placeholder="Filtrar géneros (ej.: Aventura, Western, Cine negro, Bélico...)"
                      aria-label="Buscar más categorías"
                      className="w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-background)] py-1.5 pr-3 pl-8 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-muted)] focus:border-[var(--color-lette-orange)] focus:outline-none"
                    />
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {filteredExtraCategories.map((cat) => {
                      const selected = selectedCategories.includes(cat.key);
                      return (
                        <button
                          key={cat.key}
                          type="button"
                          aria-pressed={selected}
                          onClick={() => toggleCategory(cat.key)}
                          className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors"
                          style={{
                            backgroundColor: selected
                              ? "var(--color-accent)"
                              : "var(--color-surface-raised)",
                            borderColor: selected
                              ? "var(--color-accent)"
                              : "var(--color-border)",
                            color: selected
                              ? "var(--color-accent-contrast)"
                              : "var(--color-text)",
                          }}
                        >
                          <span>{cat.label}</span>
                          {selected && <Check className="h-3 w-3" aria-hidden="true" />}
                        </button>
                      );
                    })}
                    {filteredExtraCategories.length === 0 && (
                      <p className="text-xs text-[var(--color-text-muted)]">
                        No encontramos otro género con ese nombre.
                      </p>
                    )}
                  </div>
                </div>
              )}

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
                  className="inline-flex items-center justify-center gap-2 rounded-full bg-[var(--color-accent)] px-6 py-2.5 text-xs font-semibold tracking-wide text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)] disabled:cursor-not-allowed disabled:opacity-35 sm:text-sm"
                >
                  <span>Elegir películas ancla</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* GUIDED STEP 2: COMPACT SEARCH + 2x4 ROUNDED FILM GRID */}
      {mode === "guided" && step === "anchors" && (
        <div className="animate-script-cue flex flex-1 flex-col justify-between gap-4">
          <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-start">
            <div className="relative">
              <label htmlFor="anchor-search-input" className="sr-only">
                Buscá tus películas favoritas en el catálogo
              </label>
              <div className="relative">
                <Search
                  className="pointer-events-none absolute top-1/2 left-4 h-4 w-4 -translate-y-1/2 text-[var(--color-text-muted)]"
                  aria-hidden="true"
                />
                <input
                  id="anchor-search-input"
                  type="search"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Sumá una favorita por título (ej.: Drive, Parasite, Nueve reinas...)"
                  className="w-full rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] py-2.5 pr-9 pl-10 text-sm text-[var(--color-text)] placeholder:text-[var(--color-text-muted)] focus:border-[var(--color-lette-orange)] focus:outline-none"
                />
                {searching && (
                  <Loader2
                    className="absolute top-1/2 right-3.5 h-4 w-4 -translate-y-1/2 animate-spin text-[var(--color-lette-orange-text)]"
                    aria-label="Buscando películas"
                  />
                )}
              </div>

              {searchError && (
                <p role="alert" className="mt-1 text-xs text-[var(--color-lette-orange-text)]">
                  {searchError}
                </p>
              )}

              {searchQuery.trim().length >= 2 && (searchResults.length > 0 || (!searching && !searchError)) && (
                <div
                  className="absolute right-0 left-0 z-20 mt-1.5 max-h-64 overflow-y-auto rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)]"
                  style={{
                    boxShadow: "0 18px 32px -12px rgba(23, 22, 20, 0.25)",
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
                              className="inline-flex shrink-0 items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold transition-colors"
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
                      className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium text-[var(--color-text)]"
                      style={{
                        backgroundColor: "var(--color-surface)",
                        borderColor: isContrast
                          ? "var(--color-lette-blue)"
                          : "var(--color-lette-orange)",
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

          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-[var(--color-text-muted)]">
                Selección fiel a tus géneros más{" "}
                <span className="font-semibold text-[var(--color-lette-blue)]">Contraste</span>{" "}
                para afinar tu perfil.
              </p>

              <button
                type="button"
                disabled={candsLoading}
                onClick={handleRefreshCandidates}
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-3 py-1.5 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-lette-orange)] disabled:opacity-40"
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
              <div className="rounded-2xl border border-[var(--color-lette-orange)] bg-[var(--color-surface)] p-4 text-sm">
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
                      className="group relative flex flex-col rounded-2xl border p-2 text-left transition-all duration-150 active:scale-[0.98]"
                      style={{
                        backgroundColor: picked
                          ? "color-mix(in srgb, var(--color-lette-orange) 10%, var(--color-surface))"
                          : "var(--color-surface)",
                        borderColor: picked
                          ? "var(--color-lette-orange)"
                          : "var(--color-border)",
                      }}
                    >
                      <div className="relative w-full">
                        <FilmPoster film={film} compact className="max-h-48 sm:max-h-52" />

                        {isContrast && (
                          <span
                            className="absolute top-1.5 left-1.5 rounded-full border px-2 py-0.5 text-[10px] font-bold tracking-wider uppercase backdrop-blur-sm"
                            style={{
                              backgroundColor: "var(--color-media-pill-bg)",
                              borderColor: "var(--color-lette-blue)",
                              color: "var(--color-media-text)",
                            }}
                          >
                            Contraste
                          </span>
                        )}

                        <span
                          className="absolute top-1.5 right-1.5 flex h-6 w-6 items-center justify-center rounded-full border transition-colors"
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
              className="inline-flex items-center justify-center gap-2 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-5 py-2.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-text-muted)] sm:text-sm"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Volver a categorías</span>
            </button>

            <button
              type="button"
              disabled={!anchorsReady || submitting}
              onClick={handleSendToExplore}
              className="inline-flex items-center justify-center gap-2 rounded-full bg-[var(--color-accent)] px-6 py-2.5 text-xs font-semibold tracking-wide text-[var(--color-accent-contrast)] transition-colors hover:bg-[var(--color-lette-orange-text)] disabled:cursor-not-allowed disabled:opacity-35 sm:text-sm"
            >
              <span>Armar mis recomendaciones</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
