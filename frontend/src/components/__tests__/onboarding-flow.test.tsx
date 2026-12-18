import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api";
import { getCopilotStoreState, resetCopilotStoreForTests } from "@/lib/copilotStore";
import { saveOnboardingResult } from "@/lib/storage";
import { resetUserLibraryForTests } from "@/lib/userLibraryStore";
import type {
  FilmCard,
  OnboardingCandidate,
  OnboardingCategory,
  OnboardingConsolidateResponse,
} from "@/lib/types";
import { ExploreHomeView } from "../ExploreHomeView";
import { LANDING_TRIGGER_PLACEHOLDERS, LandingHeroView } from "../LandingHeroView";
import { OnboardingFlowView } from "../OnboardingFlowView";
import { ProfileView } from "../ProfileView";

const pushMock = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock }),
  usePathname: () => "/explorar",
}));

function makeFilm(
  tconst: string,
  title: string,
  year: number,
  genres: string[],
): FilmCard {
  return {
    tconst,
    title,
    year,
    runtime_minutes: 110,
    genres,
    director_names: ["Director Demo"],
    poster_url: null,
    average_rating: 7.8,
    num_votes: 120000,
    m: [0, 0, 0, 0, 0, 0, 0],
  };
}

const SAMPLE_CATEGORIES: OnboardingCategory[] = [
  { key: "Drama", label: "Drama", description: "Conflictos humanos", count: 200, featured: true },
  { key: "Thriller", label: "Thriller", description: "Tensión sostenida", count: 140, featured: true },
  { key: "Sci-Fi", label: "Ciencia ficción", description: "Futuros y tecnología", count: 90, featured: true },
  { key: "Comedy", label: "Comedia", description: "Ironía y humor", count: 110, featured: true },
  { key: "Adventure", label: "Aventura", description: "Viajes y búsquedas", count: 80, featured: false },
];

const SAMPLE_CANDIDATES: OnboardingCandidate[] = [
  {
    film: makeFilm("tt0048021", "Rififi", 1955, ["Crime", "Thriller"]),
    kind: "category",
    matched_category: "Thriller",
  },
  {
    film: makeFilm("tt0079944", "Stalker", 1979, ["Drama", "Sci-Fi"]),
    kind: "category",
    matched_category: "Sci-Fi",
  },
  {
    film: makeFilm("tt0060959", "Daisies", 1966, ["Comedy"]),
    kind: "contrast",
    matched_category: null,
  },
];

const SAMPLE_CONSOLIDATED: OnboardingConsolidateResponse = {
  source: "guided",
  selected_categories: ["Drama", "Thriller", "Sci-Fi"],
  selected_anchors: [
    makeFilm("tt0780504", "Drive", 2011, ["Action", "Drama"]),
    makeFilm("tt0060959", "Daisies", 1966, ["Comedy"]),
  ],
  topics: [
    {
      id: "topic-1",
      title: "Drama y thriller · neo-noir, heist",
      genres: ["Drama", "Thriller"],
      keywords: ["neo-noir", "heist"],
      anchor_titles: ["Drive (2011)"],
      agent_prompt: "Buscá 5 películas para Drama y Thriller con neo-noir, heist.",
      reply:
        "Te recomiendo [[film:tt0069947|The Day of the Jackal]] por su tensión seca y pulso cronometrado.",
      films: {
        tt0069947: makeFilm("tt0069947", "The Day of the Jackal", 1973, [
          "Crime",
          "Drama",
          "Thriller",
        ]),
      },
      recommendations: [
        makeFilm("tt0069947", "The Day of the Jackal", 1973, [
          "Crime",
          "Drama",
          "Thriller",
        ]),
      ],
      fallback: false,
    },
    {
      id: "topic-2",
      title: "Comedia · surrealism, satire",
      genres: ["Comedy"],
      keywords: ["surrealism", "satire"],
      anchor_titles: ["Daisies (1966)"],
      agent_prompt: "Buscá 5 películas para Comedia con surrealism, satire.",
      reply: "Probá con [[film:tt0023969|Duck Soup]] si querés sátira irreverente.",
      films: {
        tt0023969: makeFilm("tt0023969", "Duck Soup", 1933, ["Comedy", "Musical"]),
      },
      recommendations: [
        makeFilm("tt0023969", "Duck Soup", 1933, ["Comedy", "Musical"]),
      ],
      fallback: false,
    },
  ],
};

describe("Lette Landing, Onboarding, Explore & Profile", () => {
  beforeEach(() => {
    pushMock.mockReset();
    window.sessionStorage.clear();
    window.localStorage.clear();
    resetCopilotStoreForTests();
    resetUserLibraryForTests();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders metamorphosis emblem, 2-step copy, marketing Letterboxd link, and rotates placeholders on LandingHeroView", () => {
    vi.useFakeTimers();
    render(<LandingHeroView />);

    expect(screen.getByTestId("lette-metamorphosis-hero")).toBeInTheDocument();
    expect(screen.getByText(/2 pasos para calibrar tus gustos/i)).toBeInTheDocument();

    const placeholderEl = screen.getByTestId("animated-placeholder");
    expect(placeholderEl).toHaveTextContent(LANDING_TRIGGER_PLACEHOLDERS[0]);

    act(() => {
      vi.advanceTimersByTime(3500);
    });
    expect(screen.getByTestId("animated-placeholder")).toHaveTextContent(
      LANDING_TRIGGER_PLACEHOLDERS[1],
    );

    const triggerBtn = screen.getByRole("button", {
      name: /abrir configuración de gustos/i,
    });
    fireEvent.click(triggerBtn);
    expect(pushMock).toHaveBeenCalledWith("/onboarding");

    expect(
      screen.getByRole("link", { name: /¿usás letterboxd\? traé tu historial/i }),
    ).toHaveAttribute("href", "/onboarding?mode=expert");
    expect(
      screen.getByRole("link", { name: /ir directo al chat/i }),
    ).toHaveAttribute("href", "/copiloto");
  });

  it("shows progress bar, supports searching extra categories, uses 8-film grid, and routes to /explorar feeding copilotStore", async () => {
    vi.spyOn(api, "getOnboardingCategories").mockResolvedValue(SAMPLE_CATEGORIES);
    const candsSpy = vi.spyOn(api, "getOnboardingCandidates").mockResolvedValue({
      candidates: SAMPLE_CANDIDATES,
    });
    const searchSpy = vi.spyOn(api, "searchFilms").mockResolvedValue([
      {
        film: makeFilm("tt0780504", "Drive", 2011, ["Action", "Drama"]),
        matched_alias: null,
      },
    ]);
    const consolidateSpy = vi
      .spyOn(api, "consolidateOnboarding")
      .mockResolvedValue(SAMPLE_CONSOLIDATED);

    render(<OnboardingFlowView />);

    const progress = screen.getByRole("progressbar", { name: /progreso de calibración/i });
    expect(progress).toHaveAttribute("aria-valuenow", "15");

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /drama/i })).toBeInTheDocument();
    });

    // Expand non-invasive extra categories search and pick Aventura
    fireEvent.click(screen.getByRole("button", { name: /buscar más categorías/i }));
    const catFilter = screen.getByLabelText(/buscar más categorías/i);
    fireEvent.change(catFilter, { target: { value: "Aventura" } });
    fireEvent.click(screen.getByRole("button", { name: /aventura/i }));

    fireEvent.click(screen.getByRole("button", { name: /drama/i }));
    fireEvent.click(screen.getByRole("button", { name: /thriller/i }));
    expect(progress).toHaveAttribute("aria-valuenow", "50");

    const continueBtn = screen.getByRole("button", { name: /elegir películas ancla/i });
    expect(continueBtn).toBeEnabled();
    fireEvent.click(continueBtn);

    await waitFor(() => {
      expect(candsSpy).toHaveBeenCalledWith(["Adventure", "Drama", "Thriller"], [], 8);
      expect(screen.getByRole("button", { name: /Rififi/i })).toBeInTheDocument();
    });
    expect(screen.getAllByText(/Contraste/i).length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByRole("button", { name: /daisies/i }));

    const searchInput = screen.getByPlaceholderText(/sumá una favorita por título/i);
    fireEvent.change(searchInput, { target: { value: "Drive" } });

    await waitFor(() => {
      expect(searchSpy).toHaveBeenCalledWith("Drive", 6);
      expect(screen.getByRole("button", { name: /agregar/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /agregar/i }));

    fireEvent.click(
      screen.getByRole("button", { name: /armar mis recomendaciones/i }),
    );
    expect(pushMock).toHaveBeenCalledWith("/explorar");

    await waitFor(() => {
      expect(consolidateSpy).toHaveBeenCalled();
      const store = getCopilotStoreState();
      expect(store.busy).toBe(false);
      expect(store.messages).toHaveLength(2);
      expect(store.messages[1].content).toContain("Drama y thriller · neo-noir, heist");
      expect(store.memory.some((m) => m.id === "onb-genres")).toBe(true);
      expect(store.memory.some((m) => m.id === "onb-anchors")).toBe(true);
      expect(store.memory.some((m) => m.id === "onb-topics")).toBe(true);
    });
  });

  it("renders Letterboxd animated explainer in expert mode and routes zip upload to /explorar", async () => {
    vi.spyOn(api, "getOnboardingCategories").mockResolvedValue(SAMPLE_CATEGORIES);
    const uploadSpy = vi.spyOn(api, "uploadLetterboxdOnboarding").mockResolvedValue({
      ...SAMPLE_CONSOLIDATED,
      source: "letterboxd",
      matched: 42,
      total_seen: 42,
    });

    render(<OnboardingFlowView />);

    fireEvent.click(screen.getByRole("tab", { name: /tengo letterboxd/i }));
    expect(screen.getByTestId("letterboxd-flow-animation")).toBeInTheDocument();

    const fileInput = screen.getByLabelText(/seleccionar archivo \.zip de letterboxd/i);
    const zipFile = new File(["PK\x03\x04"], "letterboxd-export.zip", {
      type: "application/zip",
    });
    fireEvent.change(fileInput, { target: { files: [zipFile] } });

    expect(pushMock).toHaveBeenCalledWith("/explorar");
    await waitFor(() => {
      expect(uploadSpy).toHaveBeenCalledWith(zipFile);
      expect(getCopilotStoreState().messages[1].content).toContain("42");
    });
  });

  it("redirects /onboarding to /explorar when profile is already calibrated without recalibrate flag", async () => {
    saveOnboardingResult(SAMPLE_CONSOLIDATED);
    render(<OnboardingFlowView />);

    await waitFor(() => {
      expect(pushMock).toHaveBeenCalledWith("/explorar");
    });
  });

  it("opens FilmDetailModal without diverging axis chart when clicking a movie card, and opens mobile Copilot drawer", async () => {
    saveOnboardingResult(SAMPLE_CONSOLIDATED);
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...SAMPLE_CONSOLIDATED.topics[0].recommendations[0],
      overview: "Sinopsis de prueba para The Day of the Jackal.",
      trailer_key: "abc123",
      similar_films: [],
      providers: [],
    });

    render(<ExploreHomeView />);

    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: /the day of the jackal/i }),
      ).toBeInTheDocument();
    });

    // Clicking the outer movie card article opens the FilmDetailModal drawer without broken axis metrics
    const duckSoupArticle = screen
      .getAllByText("Duck Soup")
      .map((el) => el.closest("article"))
      .find((el): el is HTMLElement => el !== null);
    expect(duckSoupArticle).toBeDefined();
    fireEvent.click(duckSoupArticle!);

    await waitFor(() => {
      expect(screen.getByRole("dialog")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /cerrar detalle/i })).toBeInTheDocument();
    });
    expect(screen.queryByText(/por qué te la recomendamos/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /cerrar detalle/i }));

    // Responsive mobile Copilot drawer opens cleanly outside the grid
    fireEvent.click(screen.getByRole("button", { name: /abrir copiloto/i }));
    expect(screen.getByRole("dialog", { name: /chat del copiloto/i })).toBeInTheDocument();
  });

  it("renders streaming lanes with reasons, supports Interactuar mode, and syncs saved/watched films into ProfileView", async () => {
    saveOnboardingResult(SAMPLE_CONSOLIDATED);
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...SAMPLE_CONSOLIDATED.topics[0].recommendations[0],
      overview: "Sinopsis de prueba para The Day of the Jackal.",
      trailer_key: "abc123",
      similar_films: [],
      providers: [],
    });

    const { unmount } = render(<ExploreHomeView />);

    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: /the day of the jackal/i }),
      ).toBeInTheDocument();
    });
    expect(
      screen.getByRole("heading", { name: /drama y thriller · neo-noir, heist/i }),
    ).toBeInTheDocument();
    expect(
      screen.getAllByText(/^por neo-noir, heist.*, a partir de/i).length,
    ).toBeGreaterThanOrEqual(1);

    // Save a film from the lane and switch to Interactuar
    fireEvent.click(
      screen.getByRole("button", { name: /guardar the day of the jackal/i }),
    );
    fireEvent.click(screen.getByRole("tab", { name: /interactuar/i }));

    await waitFor(() => {
      expect(screen.getByText(/por qué te la mostramos/i)).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /me gustó/i }));

    unmount();

    const { container } = render(<ProfileView />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /lo que sabemos de vos/i })).toBeInTheDocument();
      expect(screen.getByRole("heading", { name: /películas que guardaste \(1\)/i })).toBeInTheDocument();
      expect(screen.getByRole("heading", { name: /películas que viste/i })).toBeInTheDocument();
      expect(screen.getAllByText(/the day of the jackal/i).length).toBeGreaterThanOrEqual(2);
      expect(screen.getByText(/paleta de tus alas/i)).toBeInTheDocument();
      expect(screen.getByText(/inicio ·/i)).toBeInTheDocument();
      expect(screen.getByText(/interacciones ·/i)).toBeInTheDocument();
      expect(screen.getByText(/agenda y diario ·/i)).toBeInTheDocument();
    });
    const butterflySvg = container.querySelector("svg[data-tinted='true']");
    expect(butterflySvg).not.toBeNull();
    expect(Number(butterflySvg?.getAttribute("data-spot-count") ?? "0")).toBeGreaterThan(0);
    expect(Number(butterflySvg?.getAttribute("data-voronoi-cells") ?? "0")).toBeGreaterThan(0);
    expect(Number(butterflySvg?.getAttribute("data-fractal-facets") ?? "0")).toBeGreaterThan(0);
  });
});
