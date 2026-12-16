import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";
import * as api from "@/lib/api";
import { BinaryDuelCard } from "../BinaryDuelCard";
import { DivergingBarChart } from "../DivergingBarChart";
import { IdentityCard } from "../IdentityCard";
import type { AxisMeta, BayesState, DuelPair, FilmCard, ProfileView } from "@/lib/types";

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
  runtime_minutes: 110,
  genres: ["Drama"],
  director_names: ["Directora Test"],
  poster_url: null,
  average_rating: 7.9,
  num_votes: 120000,
  m: [0.5, -0.25, 0.75, 0, -0.5, 0.25, -0.25],
});

describe("Gate 2 components", () => {
  it("renders all 7 axes and comparison markers in DivergingBarChart", () => {
    render(
      <DivergingBarChart
        axesMeta={AXES_META}
        vector={[0.75, -0.5, 0, 0.25, -0.8, 0.4, -0.1]}
        compareVector={[-0.6, 0.3, 0.2, -0.4, 0.5, -0.2, 0.8]}
        compareLabel="Elena Vance"
      />,
    );

    for (const axis of AXES_META) {
      expect(screen.getByText(axis.neg_label)).toBeInTheDocument();
      expect(screen.getByText(axis.pos_label)).toBeInTheDocument();
      expect(screen.getByTestId(`compare-marker-${axis.key}`)).toBeInTheDocument();
    }
    expect(screen.getByText("+0.75")).toBeInTheDocument();
    expect(screen.getByText("-0.80")).toBeInTheDocument();
    expect(screen.getByText("Elena Vance")).toBeInTheDocument();
  });

  it("handles choices and seen toggles in BinaryDuelCard", () => {
    const onAnswer = vi.fn();
    const duel: DuelPair = {
      pair_id: "cs_001",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies", 1966),
      b: makeFilm("tt0073486", "One Flew Over the Cuckoo's Nest", 1975),
      step: 2,
      total: 10,
    };

    render(<BinaryDuelCard duel={duel} onAnswer={onAnswer} />);

    expect(screen.getByText("Duelo 2 de 10")).toBeInTheDocument();
    const seenButtons = screen.getAllByRole("button", { name: /ya la vi/i });
    fireEvent.click(seenButtons[0]);
    fireEvent.click(screen.getByRole("button", { name: /elegir daisies/i }));

    expect(onAnswer).toHaveBeenCalledWith("a", ["tt0060959"]);

    fireEvent.click(screen.getByRole("button", { name: /las dos/i }));
    expect(onAnswer).toHaveBeenCalledWith("both", ["tt0060959"]);

    fireEvent.click(screen.getByRole("button", { name: /ninguna/i }));
    expect(onAnswer).toHaveBeenCalledWith("neither", ["tt0060959"]);

    fireEvent.click(screen.getByRole("button", { name: /saltar duelo/i }));
    expect(onAnswer).toHaveBeenCalledWith("skip", ["tt0060959"]);

    onAnswer.mockClear();
    fireEvent.keyDown(window, { key: "ArrowLeft", altKey: true });
    expect(onAnswer).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(onAnswer).toHaveBeenCalledWith("b", ["tt0060959"]);
  });

  it("renders archetype, toggles critic comparison, and restarts in IdentityCard", () => {
    const onRestart = vi.fn();
    const profile: ProfileView = {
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
        membership: { a1: 0.7 },
      },
      critics: [
        {
          slug: "elena-formal",
          name: "Elena Vance",
          similarity: 0.88,
          divergent_axis: "epic",
          u: [0.7, 0.2, -0.2, 0.6, -0.3, -0.1, 0.8],
        },
      ],
    };

    render(<IdentityCard profile={profile} axesMeta={AXES_META} onRestart={onRestart} />);

    expect(screen.getByText("Formalista de Laberintos")).toBeInTheDocument();
    const criticBtn = screen.getByRole("button", { name: /elena vance/i });
    fireEvent.click(criticBtn);
    expect(screen.getByTestId("compare-marker-artifice")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /hacer los duelos de nuevo/i }));
    expect(onRestart).toHaveBeenCalledTimes(1);
  });
});

describe("HomePage Cold Start integration", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("walks from landing through a duel into IdentityCard", async () => {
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

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "coldStartStep")
      .mockResolvedValueOnce({ state: emptyState, duel, result: null })
      .mockResolvedValueOnce({ state: { ...emptyState, asked: ["cs_001"] }, duel: null, result: finalProfile });

    render(<HomePage />);

    const startBtn = await screen.findByRole("button", { name: /test rápido de 30 segundos/i });
    fireEvent.click(startBtn);

    const skipBtn = await screen.findByRole("button", { name: /omitir y pasar a los duelos/i });
    fireEvent.click(skipBtn);

    const pickA = await screen.findByRole("button", { name: /elegir daisies/i });
    fireEvent.click(pickA);

    await waitFor(() => {
      expect(screen.getByText("Formalista de Laberintos")).toBeInTheDocument();
    });
  });
});
