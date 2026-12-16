import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";
import * as api from "@/lib/api";
import { applyColdStartFavorites } from "@/lib/feedback";
import type {
  AxisMeta,
  BayesState,
  DuelPair,
  FilmCard,
  FilmSearchResult,
  Lanes,
  ProfileView,
  UserVector,
} from "@/lib/types";
import { ColdStartFavoritesStep } from "../ColdStartFavoritesStep";

const AXES_META: AxisMeta[] = [
  { key: "artifice", neg_label: "Naturalismo", pos_label: "Artificio" },
  { key: "myth", neg_label: "Materialismo", pos_label: "Mito" },
  { key: "traction", neg_label: "Deriva", pos_label: "Tracción" },
  { key: "opacity", neg_label: "Claridad", pos_label: "Opacidad" },
  { key: "catharsis", neg_label: "Lucidez", pos_label: "Catarsis" },
  { key: "ludic", neg_label: "Solemnidad", pos_label: "Lúdico" },
  { key: "epic", neg_label: "Íntima", pos_label: "Épica" },
];

const makeFilm = (tconst: string, title: string, year = 2001): FilmCard => ({
  tconst,
  title,
  year,
  runtime_minutes: 120,
  genres: ["Drama", "Mystery"],
  director_names: ["Directora Test"],
  poster_url: null,
  average_rating: 8.2,
  num_votes: 180_000,
  m: [0.4, -0.1, 0.3, 0.2, -0.2, 0.1, 0.0],
});

describe("applyColdStartFavorites", () => {
  const baseUser: UserVector = {
    u: [0.6, 0.1, -0.3, 0.5, -0.2, 0.0, 0.1],
    source: "coldstart",
    anchors_pool: ["tt0060959"],
    seen: ["tt0060959", "tt0073486"],
    watchlist: [],
  };

  it("keeps empty ratings when no favorites are selected", () => {
    const out = applyColdStartFavorites(baseUser, []);
    expect(out.u).toEqual(baseUser.u);
    expect(out.ratings).toEqual({});
    expect(out.anchors_pool).toEqual(["tt0060959"]);
    expect(out.seen).toEqual(["tt0060959", "tt0073486"]);
  });

  it("sets 5.0 ratings, prepends anchors_pool and appends seen without altering u", () => {
    const favs = [makeFilm("tt0068646", "The Godfather", 1972), makeFilm("tt0245429", "Spirited Away", 2001), makeFilm("tt0060959", "Daisies", 1966)];
    const out = applyColdStartFavorites(baseUser, favs);

    expect(out.u).toEqual(baseUser.u);
    expect(out.ratings).toEqual({
      tt0068646: 5.0,
      tt0245429: 5.0,
      tt0060959: 5.0,
    });
    expect(out.anchors_pool).toEqual(["tt0068646", "tt0245429", "tt0060959"]);
    expect(out.seen).toEqual(["tt0060959", "tt0073486", "tt0068646", "tt0245429"]);
  });

  it("preserves prior ratings and watchlist when refining existing user", () => {
    const prev = {
      ratings: { tt0110912: 5.0 },
      anchors_pool: ["tt0110912"],
      seen: ["tt0110912"],
      watchlist: [{ tconst: "tt0245429", added: "2026-12-01" }],
    };
    const out = applyColdStartFavorites(baseUser, [], prev);
    expect(out.ratings).toEqual({ tt0110912: 5.0 });
    expect(out.anchors_pool).toEqual(["tt0110912", "tt0060959"]);
    expect(out.seen).toEqual(["tt0060959", "tt0073486", "tt0110912"]);
    expect(out.watchlist).toEqual([{ tconst: "tt0245429", added: "2026-12-01" }]);
  });
});

describe("ColdStartFavoritesStep", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("searches with Spanish aliases, selects up to 5 films, allows removal, and submits", async () => {
    const hits: FilmSearchResult[] = [
      { film: makeFilm("tt0068646", "The Godfather", 1972), matched_alias: "El padrino" },
      { film: makeFilm("tt0245429", "Spirited Away", 2001), matched_alias: "El viaje de Chihiro" },
      { film: makeFilm("tt0110912", "Pulp Fiction", 1994) },
      { film: makeFilm("tt6751668", "Parasite", 2019), matched_alias: "Parásitos" },
      { film: makeFilm("tt0247586", "Nueve reinas", 2000) },
      { film: makeFilm("tt0118694", "In the Mood for Love", 2000) },
    ];
    const searchSpy = vi.spyOn(api, "searchFilms").mockResolvedValue(hits);
    const onContinue = vi.fn();
    const onSkip = vi.fn();

    render(<ColdStartFavoritesStep onContinue={onContinue} onSkip={onSkip} />);

    // Does not call searchFilms on mount
    expect(searchSpy).not.toHaveBeenCalled();

    // Starter chip fills query and triggers search
    fireEvent.click(screen.getByRole("button", { name: "El padrino" }));

    await waitFor(() => {
      expect(searchSpy).toHaveBeenCalledWith("El padrino", 8);
    });

    await screen.findByRole("button", { name: /elegir the godfather/i });
    expect(screen.getByText(/también: el padrino/i)).toBeInTheDocument();

    // Select 5 films
    fireEvent.click(screen.getByRole("button", { name: /elegir the godfather/i }));
    fireEvent.click(screen.getByRole("button", { name: /elegir spirited away/i }));
    fireEvent.click(screen.getByRole("button", { name: /elegir pulp fiction/i }));
    fireEvent.click(screen.getByRole("button", { name: /elegir parasite/i }));
    fireEvent.click(screen.getByRole("button", { name: /elegir nueve reinas/i }));

    expect(screen.getByText("5/5 elegidas")).toBeInTheDocument();
    // 6th film button is disabled at limit 5
    const sixthBtn = screen.getByRole("button", { name: /elegir in the mood for love/i });
    expect(sixthBtn).toBeDisabled();

    // Remove one film via tray button
    fireEvent.click(screen.getByRole("button", { name: "Quitar Pulp Fiction" }));
    expect(screen.getByText("4/5 elegidas")).toBeInTheDocument();

    const submitBtn = screen.getByRole("button", { name: /seguir con 4 favoritas/i });
    fireEvent.click(submitBtn);
    expect(onContinue).toHaveBeenCalledTimes(1);
    expect(onContinue.mock.calls[0][0].map((f: FilmCard) => f.tconst)).toEqual([
      "tt0068646",
      "tt0245429",
      "tt6751668",
      "tt0247586",
    ]);

    fireEvent.click(screen.getByRole("button", { name: /omitir y pasar a los duelos/i }));
    expect(onSkip).toHaveBeenCalledTimes(1);
  });

  it("shows honest empty state and API error state when searching", async () => {
    const searchSpy = vi
      .spyOn(api, "searchFilms")
      .mockResolvedValueOnce([])
      .mockRejectedValueOnce(new Error("network down"));

    render(<ColdStartFavoritesStep onContinue={vi.fn()} onSkip={vi.fn()} />);

    const input = screen.getByRole("searchbox", { name: /buscar películas favoritas/i });
    fireEvent.change(input, { target: { value: "pelicula inexistente" } });

    await screen.findByText(/no encontramos ese título en el catálogo/i);
    expect(searchSpy).toHaveBeenCalledTimes(1);

    fireEvent.change(input, { target: { value: "otra busqueda" } });
    await screen.findByText(/no pudimos buscar en el catálogo/i);
  });
});

describe("HomePage Cold Start with favorites integration", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("carries chosen favorite films into UserVector ratings, anchors_pool, and seen after duels", async () => {
    const emptyState: BayesState = {
      mu: [0, 0, 0, 0, 0, 0, 0],
      sigma: Array.from({ length: 7 }, () => Array(7).fill(0)),
      asked: [],
      skipped: [],
      liked: [],
      seen: [],
    };
    const duel: DuelPair = {
      pair_id: "cs_001",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies", 1966),
      b: makeFilm("tt0073486", "Cuckoo's Nest", 1975),
      step: 1,
      total: 10,
    };
    const finalProfile: ProfileView = {
      user: {
        u: [0.6, 0.1, -0.3, 0.5, -0.2, 0.0, 0.1],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "a1",
        name: "Formalista de Laberintos",
        description: "Buscás puesta en escena estilizada.",
        membership: { a1: 1.0 },
      },
      critics: [],
    };
    const emptyLanes: Lanes = {
      optimal: [],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    };

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "searchFilms").mockResolvedValue([
      { film: makeFilm("tt0068646", "The Godfather", 1972), matched_alias: "El padrino" },
    ]);
    const stepSpy = vi.spyOn(api, "coldStartStep")
      .mockResolvedValueOnce({ state: emptyState, duel, result: null })
      .mockResolvedValueOnce({
        state: { ...emptyState, asked: ["cs_001"] },
        duel: null,
        result: finalProfile,
      });
    const recSpy = vi.spyOn(api, "getRecommendations").mockResolvedValue(emptyLanes);

    render(<HomePage />);

    fireEvent.click(await screen.findByRole("button", { name: /test rápido de 30 segundos/i }));

    const searchInput = await screen.findByRole("searchbox", { name: /buscar películas favoritas/i });
    fireEvent.change(searchInput, { target: { value: "El padrino" } });

    const godfatherBtn = await screen.findByRole("button", { name: /elegir the godfather/i });
    fireEvent.click(godfatherBtn);
    fireEvent.click(screen.getByRole("button", { name: /seguir con 1 favorita/i }));

    const pickA = await screen.findByRole("button", { name: /elegir daisies/i });
    expect(stepSpy).toHaveBeenCalledWith(null, null, 7);
    fireEvent.click(pickA);

    await waitFor(() => {
      expect(recSpy).toHaveBeenCalled();
    });

    const recommendedUser = recSpy.mock.calls[0][0];
    expect(recommendedUser.ratings).toEqual({ tt0068646: 5.0 });
    expect(recommendedUser.anchors_pool).toEqual(["tt0068646", "tt0060959"]);
    expect(recommendedUser.seen).toContain("tt0068646");
  });
});
