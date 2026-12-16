import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api";
import type { AxisMeta, FilmCard, Lanes, RecommendationCard, UserVector } from "@/lib/types";
import { CopilotDrawer } from "../CopilotDrawer";
import { buildPilotCsv, buildPilotVectorsCsv } from "../PilotPanel";
import { SurpriseModal } from "../SurpriseModal";

const AXES_META: AxisMeta[] = [
  { key: "artifice", neg_label: "Naturalismo", pos_label: "Artificio" },
  { key: "myth", neg_label: "Materialismo", pos_label: "Mito" },
  { key: "traction", neg_label: "Deriva", pos_label: "Tracción" },
  { key: "opacity", neg_label: "Claridad", pos_label: "Opacidad" },
  { key: "catharsis", neg_label: "Lucidez", pos_label: "Catarsis" },
  { key: "ludic", neg_label: "Solemnidad", pos_label: "Lúdico" },
  { key: "epic", neg_label: "Íntima", pos_label: "Épica" },
];

const USER: UserVector = {
  u: [0.4, -0.2, 0.3, 0.1, 0.0, -0.1, 0.2],
  source: "coldstart",
  anchors_pool: ["tt0060959"],
  seen: [],
  watchlist: [],
};

const makeFilm = (tconst: string, title: string): FilmCard => ({
  tconst,
  title,
  year: 2011,
  runtime_minutes: 100,
  genres: ["Drama", "Thriller"],
  director_names: ["Nicolas Winding Refn"],
  poster_url: null,
  average_rating: 7.8,
  num_votes: 600000,
  m: [0.6, 0.1, 0.5, 0.2, -0.3, -0.4, 0.0],
});

const makeRec = (tconst: string, title: string): RecommendationCard => ({
  film: makeFilm(tconst, title),
  score: 0.77,
  explanation: {
    contributions: { artifice: 60, traction: 40, myth: 0, opacity: 0, catharsis: 0, ludic: 0, epic: 0 },
    anchors: [makeFilm("tt0060959", "Daisies")],
    consensus_deviation: false,
    contrasts: [],
    release: null,
  },
});

const SAMPLE_LANES: Lanes = {
  optimal: [makeRec("tt0110000", "Thief")],
  off_radar: [],
  stretch: [],
  watchlist: [],
  new_releases: [],
};

describe("Gate 5 & 6 components", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders CopilotDrawer chips before results, removes chips cleanly, and handles fallback", async () => {
    const onApply = vi.fn();
    vi.spyOn(api, "copilotChat")
      .mockResolvedValueOnce({
        copilot: {
          delta: [0, 0, -0.4, 0, 0, 0, 0],
          filters: {
            runtime_max: 110,
            genres_include: ["Thriller"],
            genres_exclude: [],
            providers: [],
            theme: "robo nocturno",
          },
          reference_titles: ["Drive (2011)"],
        },
        references: [makeFilm("tt0780504", "Drive")],
        u_session: [0.6, 0.1, 0.1, 0.2, -0.3, -0.4, 0.0],
        lanes: SAMPLE_LANES,
        narrative: "Te proponemos Thief (2011).",
        fallback: false,
      })
      .mockResolvedValueOnce({
        copilot: {
          delta: [0, 0, 0, 0, 0, 0, 0],
          filters: { genres_include: [], genres_exclude: [], providers: [] },
          reference_titles: [],
        },
        references: [],
        u_session: USER.u,
        lanes: SAMPLE_LANES,
        narrative: "Modo determinista: usamos tu perfil base.",
        fallback: true,
      });

    const recSpy = vi.spyOn(api, "getRecommendations").mockResolvedValue(SAMPLE_LANES);

    render(
      <CopilotDrawer
        open
        user={USER}
        baseFilters={{}}
        axesMeta={AXES_META}
        onClose={vi.fn()}
        onApplySession={onApply}
        onSelectCard={vi.fn()}
      />,
    );

    const textarea = screen.getByPlaceholderText(/hoy quiero algo corto/i);
    fireEvent.change(textarea, { target: { value: "algo como Drive más lento" } });
    fireEvent.click(screen.getByRole("button", { name: /buscar en el catálogo/i }));

    expect(await screen.findByText(/ref: drive \(2011\)/i)).toBeInTheDocument();
    expect(screen.getByText(/hasta 110 min/i)).toBeInTheDocument();
    expect(screen.getByText(/tema: «robo nocturno»/i)).toBeInTheDocument();

    // Remove the runtime filter chip and verify deterministic recomputation
    fireEvent.click(screen.getByRole("button", { name: /hasta 110 min/i }));
    await waitFor(() => {
      expect(recSpy).toHaveBeenCalledTimes(1);
    });

    fireEvent.click(screen.getByRole("button", { name: /ver en los carriles principales/i }));
    expect(onApply).toHaveBeenCalledTimes(1);

    // Trigger fallback prompt
    fireEvent.change(textarea, { target: { value: "otra consulta" } });
    fireEvent.click(screen.getByRole("button", { name: /buscar en el catálogo/i }));
    expect(await screen.findByText(/modo determinista de respaldo/i)).toBeInTheDocument();
  });

  it("runs SurpriseModal without repeating films and handles 404 no_candidates", async () => {
    const surpriseSpy = vi
      .spyOn(api, "getSurprise")
      .mockResolvedValueOnce(makeRec("tt0110000", "Thief"))
      .mockResolvedValueOnce(makeRec("tt0120000", "Heat"))
      .mockRejectedValueOnce(new api.ApiClientError(404, "no_candidates", "Sin candidatas."));

    render(
      <SurpriseModal
        open
        user={USER}
        filters={{}}
        axesMeta={AXES_META}
        onClose={vi.fn()}
        onMarkSeen={vi.fn()}
        onOpenDetail={vi.fn()}
      />,
    );

    expect(await screen.findByRole("heading", { name: "Thief" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /otra sorpresa/i }));
    expect(await screen.findByRole("heading", { name: "Heat" })).toBeInTheDocument();
    expect(surpriseSpy.mock.calls[1][0].seen).toContain("tt0110000");

    fireEvent.click(screen.getByRole("button", { name: /sacame de mi zona/i }));
    expect(await screen.findByText(/ninguna película disponible contradice/i)).toBeInTheDocument();
  });

  it("formats pilot.csv and pilot_vectors.csv strictly matching contracts.md §4.3", () => {
    const pilotCsv = buildPilotCsv([
      {
        participant_id: "p01",
        mode: "import",
        face_validity: 5,
        archetype_ok: true,
        lane: "optimal",
        tconst: "tt0110000",
        want_to_watch: true,
      },
    ]);
    expect(pilotCsv).toBe(
      "participant_id,mode,face_validity,archetype_ok,lane,tconst,want_to_watch\n" +
        "p01,import,5,true,optimal,tt0110000,true\n",
    );

    const vectorsCsv = buildPilotVectorsCsv([
      {
        participant_id: "p01",
        source: "coldstart",
        u: [0.1, -0.2, 0.3, 0, 0.4, -0.5, 0.6],
      },
    ]);
    expect(vectorsCsv).toBe(
      "participant_id,source,artifice,myth,traction,opacity,catharsis,ludic,epic\n" +
        "p01,coldstart,0.100000,-0.200000,0.300000,0.000000,0.400000,-0.500000,0.600000\n",
    );
  });
});
