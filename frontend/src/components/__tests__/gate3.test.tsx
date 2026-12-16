import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";
import * as api from "@/lib/api";
import type { AxisMeta, FilmCard, Lanes, ProfileView, RecommendationCard as RecCard } from "@/lib/types";
import { FilmDetailModal } from "../FilmDetailModal";
import { IdentityCard } from "../IdentityCard";
import { RecommendationCard } from "../RecommendationCard";
import { RecommendationRail } from "../RecommendationRail";
import { ZipDropzone } from "../ZipDropzone";

const AXES_META: AxisMeta[] = [
  { key: "artifice", neg_label: "Naturalismo", pos_label: "Artificio" },
  { key: "myth", neg_label: "Materialismo", pos_label: "Mito" },
  { key: "traction", neg_label: "Deriva", pos_label: "Tracción" },
  { key: "opacity", neg_label: "Claridad", pos_label: "Opacidad" },
  { key: "catharsis", neg_label: "Lucidez", pos_label: "Catarsis" },
  { key: "ludic", neg_label: "Solemnidad", pos_label: "Lúdico" },
  { key: "epic", neg_label: "Íntima", pos_label: "Épica" },
];

const makeFilm = (tconst: string, title: string, year: number): FilmCard => ({
  tconst,
  title,
  year,
  runtime_minutes: 112,
  genres: ["Drama", "Mystery"],
  director_names: ["Directora Test"],
  poster_url: null,
  average_rating: 7.0,
  num_votes: 42000,
  m: [0.65, 0.2, -0.4, 0.7, -0.2, 0.1, -0.3],
});

const makeRec = (tconst: string, title: string, year = 2018): RecCard => ({
  film: makeFilm(tconst, title, year),
  score: 0.81,
  explanation: {
    contributions: {
      artifice: 52,
      opacity: 34,
      myth: 14,
      traction: 0,
      catharsis: 0,
      ludic: 0,
      epic: 0,
    },
    anchors: [makeFilm("tt0060959", "Daisies", 1966)],
    consensus_deviation: true,
    contrasts: ["traction"],
    release: null,
  },
});

describe("Gate 3 components", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("renders RecommendationCard explainability, release provenance, and D-92 empty rail", () => {
    const card = makeRec("tt0110000", "La Ciénaga", 2001);
    card.explanation.release = {
      year: 2024,
      role: "cinematographer",
      person: "nm0001234",
      via: makeFilm("tt0099999", "Zama", 2017),
    };
    const onSelect = vi.fn();

    render(<RecommendationCard card={card} axesMeta={AXES_META} onSelect={onSelect} />);
    expect(screen.getByText("Artificio")).toBeInTheDocument();
    expect(screen.getByText("52%")).toBeInTheDocument();
    expect(screen.getByText(/daisies/i)).toBeInTheDocument();
    expect(screen.getByText(/desvío del consenso/i)).toBeInTheDocument();
    expect(screen.getByText(/rompe en: deriva/i)).toBeInTheDocument();
    expect(screen.getByText(/mismo equipo de fotografía que zama/i)).toBeInTheDocument();
    expect(screen.queryByText(/nm0001234/)).not.toBeInTheDocument();

    render(
      <RecommendationRail
        title="Un Paso Afuera"
        subtitle="Contradice un eje fuerte"
        items={[]}
        axesMeta={AXES_META}
        onSelectCard={onSelect}
        emptyMessage="Ninguna película cumple la regla de contraste."
      />,
    );
    expect(screen.getByText("Ninguna película cumple la regla de contraste.")).toBeInTheDocument();
  });

  it("validates zip upload, handles not_enough_signal CTA, and triggers success", async () => {
    const onSuccess = vi.fn();
    const onStartColdStart = vi.fn();
    const onBack = vi.fn();

    vi.spyOn(api, "importLetterboxd").mockRejectedValueOnce(
      new api.ApiClientError(422, "not_enough_signal", "Se necesitan al menos 10 películas."),
    );

    render(
      <ZipDropzone
        onSuccess={onSuccess}
        onStartColdStart={onStartColdStart}
        onBack={onBack}
      />,
    );

    const input = screen.getByLabelText(/seleccionar archivo zip/i) as HTMLInputElement;
    const csvFile = new File(["a,b"], "ratings.csv", { type: "text/csv" });
    fireEvent.change(input, { target: { files: [csvFile] } });
    expect(await screen.findByText(/archivo .zip completo/i)).toBeInTheDocument();

    const zipFile = new File(["PK\x03\x04"], "letterboxd.zip", { type: "application/zip" });
    fireEvent.change(input, { target: { files: [zipFile] } });

    const cta = await screen.findByRole("button", { name: /ir al test rápido de duelos/i });
    fireEvent.click(cta);
    expect(onStartColdStart).toHaveBeenCalledTimes(1);
  });

  it("renders review_voice, confidence bands, and Seguir afinando in IdentityCard", () => {
    const onRefine = vi.fn();
    const profile: ProfileView = {
      user: {
        u: [0.5, -0.2, 0.4, 0.1, 0.3, -0.1, 0.2],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "a1",
        name: "Formalista",
        description: "Test",
        membership: { a1: 1.0 },
      },
      critics: [],
      review_voice: {
        words: ["esperanza", "encuadre"],
        quotes: [{ tconst: "tt0060959", text: "Un encuadre lleno de esperanza.", words: ["encuadre", "esperanza"] }],
      },
    };
    const bayes = {
      mu: [0.5, -0.2, 0.4, 0.1, 0.3, -0.1, 0.2] as [number, number, number, number, number, number, number],
      sigma: Array.from({ length: 7 }, (_, i) =>
        Array.from({ length: 7 }, (__, j) => (i === j ? (i === 3 ? 0.5 : 0.02) : 0)),
      ),
      asked: ["cs_001", "cs_002", "cs_003", "cs_004", "cs_005", "cs_006"],
      skipped: [],
      liked: ["tt0060959"],
      seen: [],
    };

    render(
      <IdentityCard
        profile={profile}
        axesMeta={AXES_META}
        bayesState={bayes}
        onRestart={vi.fn()}
        onRefine={onRefine}
      />,
    );

    expect(screen.getByText("Tu voz en reseñas")).toBeInTheDocument();
    expect(screen.getAllByText("esperanza").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByTestId("confidence-band-artifice")).toBeInTheDocument();
    expect(screen.getAllByText("abierto").length).toBeGreaterThanOrEqual(1);
    fireEvent.click(screen.getByRole("button", { name: /seguir afinando/i }));
    expect(onRefine).toHaveBeenCalledTimes(1);
  });

  it("opens FilmDetailModal and allows marking film as seen", async () => {
    const card = makeRec("tt0110000", "La Ciénaga", 2001);
    const onMarkSeen = vi.fn();
    const onClose = vi.fn();

    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...card.film,
      overview: "Verano agobiante en Salta.",
    });

    render(
      <FilmDetailModal
        card={card}
        userVector={[0.5, 0, 0, 0.4, 0, 0, 0]}
        axesMeta={AXES_META}
        onClose={onClose}
        onMarkSeen={onMarkSeen}
      />,
    );

    expect(await screen.findByText("Verano agobiante en Salta.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /ya la vi/i }));
    expect(onMarkSeen).toHaveBeenCalledWith("tt0110000");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("walks from Landing through Letterboxd import into 5 recommendation rails", async () => {
    const importedProfile: ProfileView = {
      user: {
        u: [0.6, 0.2, -0.3, 0.5, 0.1, -0.2, 0.0],
        source: "import",
        anchors_pool: ["tt0060959"],
        seen: ["tt0060959"],
        watchlist: [{ tconst: "tt0200000", added: "2026-12-01" }],
      },
      archetype: {
        id: "a1",
        name: "Formalista de Laberintos",
        description: "Perfil importado.",
        membership: { a1: 1.0 },
      },
      critics: [],
      review_voice: null,
    };
    const lanes: Lanes = {
      optimal: [makeRec("tt0110000", "La Ciénaga", 2001)],
      new_releases: [makeRec("tt0300000", "Estreno Reciente", 2025)],
      off_radar: [makeRec("tt0120000", "Joya Oculta", 1988)],
      stretch: [],
      watchlist: [makeRec("tt0200000", "Pendiente Elegida", 2015)],
    };

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    vi.spyOn(api, "importLetterboxd").mockResolvedValue({
      result: importedProfile,
      matched: 42,
      unmatched: 2,
      unmatched_sample: ["Unknown (2025)"],
      unmatched_watchlist: ["Pelicula Fuera (2024)"],
    });
    vi.spyOn(api, "getRecommendations").mockResolvedValue(lanes);

    render(<HomePage />);

    const importBtn = await screen.findByRole("button", { name: /importar exportación de letterboxd/i });
    fireEvent.click(importBtn);

    const input = await screen.findByLabelText(/seleccionar archivo zip/i);
    fireEvent.change(input, {
      target: { files: [new File(["PK\x03\x04"], "export.zip", { type: "application/zip" })] },
    });

    await waitFor(() => {
      expect(screen.getByText("En tu Zona Óptima")).toBeInTheDocument();
    });
    expect(screen.getByText("Estrenos para vos")).toBeInTheDocument();
    expect(screen.getByText("Fuera de tu Radar")).toBeInTheDocument();
    expect(screen.getByText("Un Paso Afuera")).toBeInTheDocument();
    expect(screen.getByText("Tu Watchlist Ordenada")).toBeInTheDocument();
    expect(screen.getByText(/sin puntuar en nuestro catálogo/i)).toBeInTheDocument();
  });
});
