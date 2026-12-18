import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api";
import { getCopilotStoreState, resetCopilotStoreForTests } from "@/lib/copilotStore";
import type {
  FilmCard,
  OnboardingCandidate,
  OnboardingCategory,
  OnboardingConsolidateResponse,
} from "@/lib/types";
import { LANDING_TRIGGER_PLACEHOLDERS, LandingHeroView } from "../LandingHeroView";
import { OnboardingFlowView } from "../OnboardingFlowView";

const pushMock = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock }),
  usePathname: () => "/",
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
  { key: "Drama", label: "Drama", description: "Conflictos humanos", count: 200 },
  { key: "Thriller", label: "Thriller", description: "Tensión sostenida", count: 140 },
  { key: "Sci-Fi", label: "Ciencia ficción", description: "Futuros y tecnología", count: 90 },
  { key: "Comedy", label: "Comedia", description: "Ironía y humor", count: 110 },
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

describe("LandingHeroView & OnboardingFlowView", () => {
  beforeEach(() => {
    pushMock.mockReset();
    window.sessionStorage.clear();
    window.localStorage.clear();
    resetCopilotStoreForTests();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders metamorphosis emblem, rotates placeholders on LandingHeroView, and navigates to /onboarding", () => {
    vi.useFakeTimers();
    render(<LandingHeroView />);

    expect(screen.getByTestId("lette-metamorphosis-hero")).toBeInTheDocument();

    const placeholderEl = screen.getByTestId("animated-placeholder");
    expect(placeholderEl).toHaveTextContent(LANDING_TRIGGER_PLACEHOLDERS[0]);

    act(() => {
      vi.advanceTimersByTime(3500);
    });
    expect(screen.getByTestId("animated-placeholder")).toHaveTextContent(
      LANDING_TRIGGER_PLACEHOLDERS[1],
    );

    act(() => {
      vi.advanceTimersByTime(3500);
    });
    expect(screen.getByTestId("animated-placeholder")).toHaveTextContent(
      LANDING_TRIGGER_PLACEHOLDERS[2],
    );

    const triggerBtn = screen.getByRole("button", {
      name: /abrir configuración de gustos/i,
    });
    fireEvent.click(triggerBtn);
    expect(pushMock).toHaveBeenCalledWith("/onboarding");

    expect(
      screen.getByRole("link", { name: /modo experto: subí tu \.zip de letterboxd/i }),
    ).toHaveAttribute("href", "/onboarding?mode=expert");
    expect(
      screen.getByRole("link", { name: /ir directo al chat/i }),
    ).toHaveAttribute("href", "/copiloto");
  });

  it("enforces >= 3 categories, uses 8-film grid + search, routes to /copiloto and delivers topics in chat", async () => {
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
    const consolidateResponse: OnboardingConsolidateResponse = {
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
          agent_prompt: "Buscá 4 películas para Drama y Thriller con neo-noir, heist.",
          reply: "Te recomiendo [[film:tt0069947|The Day of the Jackal]] por su tensión seca.",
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
          agent_prompt: "Buscá 4 películas para Comedia con surrealism, satire.",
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
    const consolidateSpy = vi
      .spyOn(api, "consolidateOnboarding")
      .mockResolvedValue(consolidateResponse);

    render(<OnboardingFlowView />);

    expect(
      screen.getByRole("heading", {
        name: /dejanos mostrarte lo que querés antes de que lo quieras/i,
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /saltar e ir directo al chat/i }),
    ).toHaveAttribute("href", "/copiloto");

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /drama/i })).toBeInTheDocument();
    });

    const continueBtn = screen.getByRole("button", { name: /elegir películas ancla/i });
    expect(continueBtn).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: /drama/i }));
    fireEvent.click(screen.getByRole("button", { name: /thriller/i }));
    expect(continueBtn).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: /ciencia ficción/i }));
    expect(continueBtn).toBeEnabled();
    fireEvent.click(continueBtn);

    await waitFor(() => {
      expect(candsSpy).toHaveBeenCalledWith(["Drama", "Thriller", "Sci-Fi"], [], 8);
      expect(screen.getByRole("button", { name: /Rififi/i })).toBeInTheDocument();
    });
    expect(screen.getAllByText(/Contraste/i).length).toBeGreaterThanOrEqual(1);

    // Pick a contrast film from the grid
    fireEvent.click(screen.getByRole("button", { name: /daisies/i }));

    // Search and add a favorite from catalog
    const searchInput = screen.getByPlaceholderText(/sumá una favorita por título/i);
    fireEvent.change(searchInput, { target: { value: "Drive" } });

    await waitFor(() => {
      expect(searchSpy).toHaveBeenCalledWith("Drive", 6);
      expect(screen.getByRole("button", { name: /agregar/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /agregar/i }));

    const sendBtn = screen.getByRole("button", {
      name: /ver recomendaciones en el copiloto/i,
    });
    fireEvent.click(sendBtn);

    expect(pushMock).toHaveBeenCalledWith("/copiloto");

    await waitFor(() => {
      expect(consolidateSpy).toHaveBeenCalledWith({
        categories: ["Drama", "Thriller", "Sci-Fi"],
        anchor_tconsts: ["tt0060959", "tt0780504"],
        contrast_tconsts: ["tt0060959"],
      });
      const store = getCopilotStoreState();
      expect(store.busy).toBe(false);
      expect(store.messages).toHaveLength(2);
      expect(store.messages[1].content).toContain("Drama y thriller · neo-noir, heist");
      expect(store.messages[1].content).toContain("Comedia · surrealism, satire");
      expect(store.messages[1].films?.tt0069947?.title).toBe("The Day of the Jackal");
      expect(store.messages[1].films?.tt0023969?.title).toBe("Duck Soup");
    });
  });

  it("supports expert mode Letterboxd zip upload, validates extension, and delivers topics inside Copilot chat", async () => {
    vi.spyOn(api, "getOnboardingCategories").mockResolvedValue(SAMPLE_CATEGORIES);
    const uploadSpy = vi.spyOn(api, "uploadLetterboxdOnboarding").mockResolvedValue({
      source: "letterboxd",
      matched: 42,
      unmatched: 3,
      total_seen: 42,
      watchlist_count: 10,
      selected_categories: ["Crime", "Thriller", "Sci-Fi"],
      selected_anchors: [
        makeFilm("tt0048021", "Rififi", 1955, ["Crime", "Thriller"]),
      ],
      topics: [
        {
          id: "topic-1",
          title: "Policial y crimen · heist, neo-noir",
          genres: ["Crime", "Thriller"],
          keywords: ["heist", "neo-noir"],
          anchor_titles: ["Rififi (1955)"],
          agent_prompt: "Buscá 4 películas para Policial y Thriller con heist, neo-noir.",
          reply: "Probá [[film:tt0069947|The Day of the Jackal]] por su precisión.",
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
      ],
    });

    render(<OnboardingFlowView />);

    const expertTab = screen.getByRole("tab", { name: /modo experto · letterboxd/i });
    fireEvent.click(expertTab);

    expect(
      screen.getByRole("heading", { name: /subí tu exportación de letterboxd/i }),
    ).toBeInTheDocument();

    const fileInput = screen.getByLabelText(/seleccionar archivo \.zip de letterboxd/i);
    const badFile = new File(["csv"], "ratings.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    expect(screen.getByRole("alert")).toHaveTextContent(/archivo \.zip completo/i);
    expect(uploadSpy).not.toHaveBeenCalled();

    const zipFile = new File(["PK\x03\x04"], "letterboxd-export.zip", {
      type: "application/zip",
    });
    fireEvent.change(fileInput, { target: { files: [zipFile] } });

    expect(pushMock).toHaveBeenCalledWith("/copiloto");

    await waitFor(() => {
      expect(uploadSpy).toHaveBeenCalledWith(zipFile);
      const store = getCopilotStoreState();
      expect(store.busy).toBe(false);
      expect(store.messages).toHaveLength(2);
      expect(store.messages[1].content).toContain("42");
      expect(store.messages[1].content).toContain("Policial y crimen · heist, neo-noir");
      expect(store.messages[1].films?.tt0069947?.title).toBe("The Day of the Jackal");
    });
  });
});
