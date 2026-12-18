import { describe, expect, it } from "vitest";
import { computeButterflyIdentity, GENRE_PALETTE } from "@/lib/butterflyIdentity";
import type { FilmCard, OnboardingConsolidateResponse } from "@/lib/types";

function makeFilm(tconst: string, title: string, genres: string[]): FilmCard {
  return {
    tconst,
    title,
    year: 2014,
    runtime_minutes: 110,
    genres,
    director_names: ["Dir"],
    poster_url: null,
    average_rating: 7.9,
    num_votes: 80000,
    m: [0, 0, 0, 0, 0, 0, 0],
  };
}

describe("computeButterflyIdentity", () => {
  it("stays unpainted with 0 spots and 0 Voronoi cells when all sources are empty", () => {
    const identity = computeButterflyIdentity({
      onboarding: null,
      library: { saved: [], watched: {} },
      memory: [],
      reviews: {},
    });
    expect(identity.stage).toBe("unpainted");
    expect(identity.totalSignals).toBe(0);
    expect(identity.spots).toHaveLength(0);
    expect(identity.voronoiCells).toHaveLength(0);
    expect(identity.traits).toHaveLength(0);
  });

  it("grows spot count, radii, and Voronoi power dominance across cold start, interactions, and agenda", () => {
    const onboarding: OnboardingConsolidateResponse = {
      source: "guided",
      selected_categories: ["Sci-Fi", "Thriller", "Drama"],
      selected_anchors: [makeFilm("tt001", "Blade Runner", ["Sci-Fi"])],
      topics: [],
    };

    const base = computeButterflyIdentity({
      onboarding,
      library: { saved: [], watched: {} },
      memory: [],
      reviews: {},
    });

    const evolved = computeButterflyIdentity({
      onboarding,
      library: {
        saved: [
          makeFilm("tt002", "Arrival", ["Sci-Fi"]),
          makeFilm("tt003", "Ex Machina", ["Sci-Fi"]),
        ],
        watched: {
          tt004: {
            film: makeFilm("tt004", "Solaris", ["Sci-Fi"]),
            status: "like",
            updatedAt: "2026-12-18T00:00:00.000Z",
          },
          tt005: {
            film: makeFilm("tt005", "Some Horror", ["Horror"]),
            status: "dislike",
            updatedAt: "2026-12-18T00:00:00.000Z",
          },
        },
      },
      memory: [{ id: "m1", text: "Me encanta la ciencia ficción lenta y atmosférica" }],
      reviews: {
        tt006: [
          {
            tconst: "tt006",
            title: "Stalker",
            year: 1979,
            rating: 5,
            film: makeFilm("tt006", "Stalker", ["Sci-Fi"]),
          },
        ],
      },
    });

    expect(evolved.sources.coldStart).toBeGreaterThan(0);
    expect(evolved.sources.interactions).toBeGreaterThanOrEqual(2);
    expect(evolved.sources.agenda).toBeGreaterThanOrEqual(3);
    expect(evolved.totalSignals).toBeGreaterThan(base.totalSignals);
    expect(evolved.voronoiCells.length).toBeGreaterThanOrEqual(6);

    const sciFiBaseSpots = base.spots.filter((s) => s.genreKey === "Sci-Fi");
    const sciFiEvolvedSpots = evolved.spots.filter((s) => s.genreKey === "Sci-Fi");
    const maxRadiusBase = Math.max(...sciFiBaseSpots.map((s) => s.r));
    const maxRadiusEvolved = Math.max(...sciFiEvolvedSpots.map((s) => s.r));

    expect(sciFiEvolvedSpots.length).toBeGreaterThanOrEqual(sciFiBaseSpots.length);
    expect(maxRadiusEvolved).toBeGreaterThan(maxRadiusBase);
    expect(evolved.traits[0].key).toBe("Sci-Fi");
    expect(evolved.traits[0].color).toBe(GENRE_PALETTE["Sci-Fi"].color);
    expect(evolved.traits.every((t) => t.score >= 0)).toBe(true);

    // Weighted Voronoi: dominant Sci-Fi trait exerts larger powerWeight and commands more wing area than minor traits
    const sciFiCells = evolved.voronoiCells.filter((c) => c.genreKey === "Sci-Fi");
    const dramaCells = evolved.voronoiCells.filter((c) => c.genreKey === "Drama");
    const sciFiArea = sciFiCells.reduce((s, c) => s + c.area, 0);
    const dramaArea = dramaCells.reduce((s, c) => s + c.area, 0);
    expect(sciFiCells[0].powerWeight).toBeGreaterThan(dramaCells[0].powerWeight);
    expect(sciFiArea).toBeGreaterThan(dramaArea);

    // Fractal internal subdivision: every Voronoi cell carries Level 1 & Level 2 sub-facets
    expect(sciFiCells[0].subFacets.some((f) => f.level === 1)).toBe(true);
    expect(sciFiCells[0].subFacets.some((f) => f.level === 2)).toBe(true);
  });

  it("governs edge geometry (straight, organic, fractured) from data dispersion and intensity", () => {
    // 1. Single-source moderate -> "straight"
    const straightProfile = computeButterflyIdentity({
      onboarding: {
        source: "guided",
        selected_categories: ["Drama", "Thriller", "Crime"],
        selected_anchors: [],
        topics: [],
      },
      library: { saved: [], watched: {} },
      memory: [],
      reviews: {},
    });
    expect(straightProfile.traits.every((t) => t.edgeMode === "straight")).toBe(true);

    // 2. Balanced multi-source moderate -> "organic" (curved Bezier Q paths)
    const organicProfile = computeButterflyIdentity({
      onboarding: {
        source: "guided",
        selected_categories: ["Documentary", "Comedy", "Drama"],
        selected_anchors: [],
        topics: [],
      },
      library: {
        saved: [makeFilm("tt020", "Doc", ["Documentary"])],
        watched: {
          tt021: {
            film: makeFilm("tt021", "Doc 2", ["Documentary"]),
            status: "like",
            updatedAt: "2026-12-18T00:00:00.000Z",
          },
        },
      },
      memory: [],
      reviews: {},
    });
    const docTrait = organicProfile.traits.find((t) => t.key === "Documentary");
    const docCell = organicProfile.voronoiCells.find((c) => c.genreKey === "Documentary");
    expect(docTrait?.edgeMode).toBe("organic");
    expect(docCell?.pathD).toContain("Q");

    // 3. Intense passion -> "fractured"
    const fracturedProfile = computeButterflyIdentity({
      onboarding: {
        source: "guided",
        selected_categories: ["Action", "Thriller", "Crime"],
        selected_anchors: [
          makeFilm("tt030", "A1", ["Action"]),
          makeFilm("tt031", "A2", ["Action"]),
        ],
        topics: [],
      },
      library: {
        saved: [makeFilm("tt032", "A3", ["Action"])],
        watched: {
          tt033: {
            film: makeFilm("tt033", "A4", ["Action"]),
            status: "like",
            updatedAt: "2026-12-18T00:00:00.000Z",
          },
        },
      },
      memory: [],
      reviews: {},
    });
    const actionTrait = fracturedProfile.traits.find((t) => t.key === "Action");
    expect(actionTrait?.edgeMode).toBe("fractured");
  });

  it("generates distinct deterministic seeds and palettes for different profiles", () => {
    const a = computeButterflyIdentity({
      onboarding: {
        source: "guided",
        selected_categories: ["Comedy", "Romance", "Musical"],
        selected_anchors: [makeFilm("tt010", "Singin in the Rain", ["Comedy", "Romance", "Musical"])],
        topics: [],
      },
      library: { saved: [], watched: {} },
      memory: [],
      reviews: {},
    });

    const b = computeButterflyIdentity({
      onboarding: {
        source: "guided",
        selected_categories: ["Horror", "Crime", "Mystery"],
        selected_anchors: [makeFilm("tt011", "Se7en", ["Crime", "Mystery"])],
        topics: [],
      },
      library: { saved: [], watched: {} },
      memory: [],
      reviews: {},
    });

    expect(a.seed).not.toBe(b.seed);
    expect(a.wingWashes.foreLeft).not.toBe(b.wingWashes.foreLeft);
  });
});
